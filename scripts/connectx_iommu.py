"""Inspect and switch ConnectX-7 NIC IOMMU domain modes on DGX Spark (#1754).

On the two-node DGX Spark (GB10) cluster with `iommu.passthrough=0`, the four
ConnectX-7 PCIe functions (`15b3:1021`) default to translated `DMA-FQ` domains
behind `arm-smmu-v3.0`. Default NCCL opens 64 channels with 4–4.69 MiB host
staging buffers mapped as 4 KiB SMMU PTEs, triggering ~23–24 M TCU page-table
walks per 1 GiB all-reduce gate and Ethernet pause frames. The 1 GiB gate
degrades from ~195 Gb/s to ~172 Gb/s without a reboot.

Switching only the four ConnectX-7 singleton IOMMU groups to `identity`
eliminates NIC SMMU TLB misses and pause frames, restores the unmodified 1 GiB
all-reduce to ~203 Gb/s at zero memory cost, and holds across model server
launches while leaving the GPU, LAN interface, and every other device on
translated IOMMU domains.

Run on each Spark (connect to the worker over the separate LAN interface, not
the ConnectX fabric link, because unbinding `mlx5_core` drops each fabric link
in turn for ~2 s; some path is down for ~15 s per node):

    uv run python scripts/connectx_iommu.py status
    sudo uv run python scripts/connectx_iommu.py set --mode identity
    sudo uv run python scripts/connectx_iommu.py set --mode DMA-FQ   # revert
    sudo uv run python scripts/connectx_iommu.py reset               # DMA-FQ cycle

A reboot returns the cards to `DMA-FQ`. `connectx-iommu-identity.service` (in
`hardware/Cortex-X925-128GB-GB10-x2/systemd/`) sets `identity` at each boot. It
runs a copy of this file with `python3 -I`, so keep the imports to the stdlib.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import pathlib
import signal
import sys
import time
from collections.abc import Callable, Iterator, Sequence

CONNECTX7_VENDOR = "0x15b3"
CONNECTX7_DEVICE = "0x1021"
MLX5_DRIVER = "mlx5_core"
VALID_MODES = ("identity", "DMA-FQ", "DMA")
DEFAULT_EXPECTED_MTU = 9000
DEFAULT_EXPECTED_SPEED_MBPS = 200000
DEFAULT_GID_INDEX = 3
BIND_RETRY_SECONDS = 2.0
SWITCH_SIGNALS = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)


@dataclasses.dataclass(frozen=True)
class NicState:
    """Observed sysfs state of one ConnectX-7 PCIe function."""

    pci_addr: str
    driver: str | None
    iommu_group: str | None
    iommu_type: str | None
    group_device_count: int
    dma_mask_bits: int | None
    netdev: str | None
    operstate: str | None
    mtu: int | None
    speed_mbps: int | None
    hca: str | None
    gid_type: str | None

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def _read_text(path: pathlib.Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _read_int(path: pathlib.Path) -> int | None:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _first_child_name(directory: pathlib.Path) -> str | None:
    if not directory.is_dir():
        return None
    names = sorted(p.name for p in directory.iterdir())
    return names[0] if names else None


def read_sec_page_tables_kb(
    meminfo: pathlib.Path = pathlib.Path("/proc/meminfo"),
) -> int | None:
    """Return `SecPageTables` in KiB from `/proc/meminfo`, or None if absent."""
    text = _read_text(meminfo)
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("SecPageTables:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return None
    return None


def discover_connectx7_devices(
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
    vendor: str = CONNECTX7_VENDOR,
    device: str = CONNECTX7_DEVICE,
) -> list[str]:
    """Find PCI addresses matching ConnectX-7 vendor/device IDs under sysfs.

    Matching by PCI vendor/device ID avoids ever touching the separate LAN NIC
    or GPU even if bus numbers differ across machines.
    """
    pci_devices = sysfs_root / "bus" / "pci" / "devices"
    if not pci_devices.is_dir():
        return []
    found: list[str] = []
    want_vendor = vendor.lower()
    want_device = device.lower()
    for dev_dir in sorted(pci_devices.iterdir(), key=lambda p: p.name):
        v = (_read_text(dev_dir / "vendor") or "").lower()
        d = (_read_text(dev_dir / "device") or "").lower()
        if v == want_vendor and d == want_device:
            found.append(dev_dir.name)
    return found


def read_nic_state(
    pci_addr: str,
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
    gid_index: int = DEFAULT_GID_INDEX,
) -> NicState:
    """Read IOMMU, DMA mask, link, and RoCE GID state for one PCI device."""
    dev_dir = sysfs_root / "bus" / "pci" / "devices" / pci_addr
    driver_link = dev_dir / "driver"
    driver = driver_link.resolve().name if driver_link.exists() else None

    iommu_link = dev_dir / "iommu_group"
    iommu_group: str | None = None
    iommu_type: str | None = None
    group_device_count = 0
    if iommu_link.exists():
        group_dir = iommu_link.resolve()
        iommu_group = group_dir.name
        iommu_type = _read_text(group_dir / "type")
        devs_dir = group_dir / "devices"
        if devs_dir.is_dir():
            group_device_count = sum(1 for _ in devs_dir.iterdir())

    dma_mask_bits = _read_int(dev_dir / "dma_mask_bits")

    netdev = _first_child_name(dev_dir / "net")
    operstate: str | None = None
    mtu: int | None = None
    speed_mbps: int | None = None
    if netdev is not None:
        net_dir = dev_dir / "net" / netdev
        operstate = _read_text(net_dir / "operstate")
        mtu = _read_int(net_dir / "mtu")
        speed_mbps = _read_int(net_dir / "speed")

    hca = _first_child_name(dev_dir / "infiniband")
    gid_type: str | None = None
    if hca is not None:
        gid_path = (
            dev_dir
            / "infiniband"
            / hca
            / "ports"
            / "1"
            / "gid_attrs"
            / "types"
            / str(gid_index)
        )
        gid_type = _read_text(gid_path)

    return NicState(
        pci_addr=pci_addr,
        driver=driver,
        iommu_group=iommu_group,
        iommu_type=iommu_type,
        group_device_count=group_device_count,
        dma_mask_bits=dma_mask_bits,
        netdev=netdev,
        operstate=operstate,
        mtu=mtu,
        speed_mbps=speed_mbps,
        hca=hca,
        gid_type=gid_type,
    )


def safety_errors(state: NicState, target_mode: str) -> list[str]:
    """Return reasons why switching this device is unsafe, or an empty list.

    Two guards enforce the safety invariants from #1754:
    - Singleton IOMMU group: writing `type` affects every device in the group,
      so refuse any shared group to avoid changing unrelated PCIe devices.
    - 64-bit DMA mask for `identity`: passthrough bypasses IOMMU address
      translation, so the device must address all physical RAM directly.
    """
    errors: list[str] = []
    if state.iommu_group is None:
        errors.append(f"{state.pci_addr}: no IOMMU group")
    elif state.group_device_count != 1:
        errors.append(
            f"{state.pci_addr}: IOMMU group {state.iommu_group} has "
            f"{state.group_device_count} devices (expected singleton group)"
        )
    if target_mode == "identity" and state.dma_mask_bits != 64:
        errors.append(
            f"{state.pci_addr}: dma_mask_bits={state.dma_mask_bits} (expected 64 for identity mode)"
        )
    if state.driver is not None and state.driver != MLX5_DRIVER:
        errors.append(
            f"{state.pci_addr}: bound to {state.driver!r}, expected {MLX5_DRIVER!r}"
        )
    return errors


def verify_restored(
    state: NicState,
    expected_mode: str,
    *,
    check_link: bool = True,
    expected_mtu: int = DEFAULT_EXPECTED_MTU,
    min_speed_mbps: int = DEFAULT_EXPECTED_SPEED_MBPS,
) -> list[str]:
    """Verify read-back state after switching IOMMU mode and rebinding."""
    errors: list[str] = []
    if state.iommu_type != expected_mode:
        errors.append(
            f"{state.pci_addr}: iommu_type={state.iommu_type!r}, expected {expected_mode!r}"
        )
    if state.driver != MLX5_DRIVER:
        errors.append(
            f"{state.pci_addr}: driver={state.driver!r}, expected {MLX5_DRIVER!r}"
        )
    if check_link:
        if state.netdev is None:
            errors.append(f"{state.pci_addr}: no netdev after rebind")
        else:
            if state.operstate != "up":
                errors.append(
                    f"{state.pci_addr} ({state.netdev}): operstate={state.operstate!r}, expected 'up'"
                )
            if state.mtu != expected_mtu:
                errors.append(
                    f"{state.pci_addr} ({state.netdev}): mtu={state.mtu}, expected {expected_mtu}"
                )
            if state.speed_mbps is None or state.speed_mbps < min_speed_mbps:
                errors.append(
                    f"{state.pci_addr} ({state.netdev}): speed={state.speed_mbps} Mb/s, expected >= {min_speed_mbps}"
                )
        if state.hca is None:
            errors.append(f"{state.pci_addr}: no RDMA HCA after rebind")
        elif state.gid_type != "RoCE v2":
            errors.append(
                f"{state.pci_addr} ({state.hca}): gid_type={state.gid_type!r}, expected 'RoCE v2'"
            )
    return errors


def rdma_holder_pids(
    proc_root: pathlib.Path = pathlib.Path("/proc"),
    dev_prefix: str = "/dev/infiniband/",
) -> list[str]:
    """Return the PIDs that hold an RDMA device open, containers included.

    Unbinding `mlx5_core` while an engine or NCCL job holds an RDMA handle can
    hang or abort that job. `fuser /dev/infiniband/*` cannot see a container:
    `docker --device` makes a new device node there, with its own inode, and
    `fuser` matches inodes. It read idle while a gate container held all four
    uverbs devices (#1754). The fd link target is the same path in both.

    Raises PermissionError when another user's fds cannot be read, so a check
    that could not look does not pass as idle.
    """
    holders: list[str] = []
    for proc in sorted(proc_root.iterdir(), key=lambda p: p.name):
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                except FileNotFoundError:
                    continue  # closed since the listing
                if target.startswith(dev_prefix):
                    holders.append(proc.name)
                    break
        except (FileNotFoundError, ProcessLookupError):
            continue  # the process ended
    return holders


@contextlib.contextmanager
def ignore_signals(*signums: signal.Signals) -> Iterator[None]:
    """Ignore `signums` inside the block, then put the old handlers back."""
    previous = {s: signal.signal(s, signal.SIG_IGN) for s in signums}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _write_sysfs(path: pathlib.Path, value: str) -> None:
    path.write_text(f"{value}\n")


def _bind(pci_addr: str, sysfs_root: pathlib.Path) -> None:
    """Bind `mlx5_core`, and try once more after a failure."""
    bind_path = sysfs_root / "bus" / "pci" / "drivers" / MLX5_DRIVER / "bind"
    try:
        _write_sysfs(bind_path, pci_addr)
    except OSError:
        # The kernel also refuses a bind when the unbind failed and the driver
        # is still there. That card needs no second try.
        if read_nic_state(pci_addr, sysfs_root=sysfs_root).driver == MLX5_DRIVER:
            return
        time.sleep(BIND_RETRY_SECONDS)
        _write_sysfs(bind_path, pci_addr)


def switch_device_mode(
    state: NicState,
    mode_sequence: Sequence[str],
    *,
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
    dry_run: bool = False,
    actions: list[str] | None = None,
) -> list[str]:
    """Unbind `mlx5_core`, write each IOMMU mode in order, and rebind.

    Returns the list of actions performed (or planned under `dry_run`). A caller
    that passes `actions` also sees the completed ones when a write fails.
    """
    actions = [] if actions is None else actions
    pci_addr = state.pci_addr
    if not mode_sequence:
        raise ValueError("mode_sequence must not be empty")
    for mode in mode_sequence:
        if mode not in VALID_MODES:
            raise ValueError(
                f"unsupported IOMMU mode {mode!r}; expected one of {VALID_MODES}"
            )
        errs = safety_errors(state, mode)
        if errs:
            raise RuntimeError("; ".join(errs))

    assert state.iommu_group is not None
    drv_dir = sysfs_root / "bus" / "pci" / "drivers" / MLX5_DRIVER
    type_path = sysfs_root / "kernel" / "iommu_groups" / state.iommu_group / "type"

    # A signal between the unbind and the bind would leave the card with no
    # driver. Bind again even when a write fails, for the same reason.
    with ignore_signals(*SWITCH_SIGNALS):
        try:
            if state.driver == MLX5_DRIVER:
                if not dry_run:
                    _write_sysfs(drv_dir / "unbind", pci_addr)
                actions.append(f"unbind {pci_addr} from {MLX5_DRIVER}")
            for mode in mode_sequence:
                if not dry_run:
                    _write_sysfs(type_path, mode)
                actions.append(
                    f"set iommu_group {state.iommu_group} ({pci_addr}) -> {mode}"
                )
        finally:
            if not dry_run:
                _bind(pci_addr, sysfs_root)
            actions.append(f"bind {pci_addr} to {MLX5_DRIVER}")

    return actions


def needs_switch(state: NicState, target_mode: str) -> bool:
    """Return True if a `set` to `target_mode` must unbind or bind this device."""
    return state.iommu_type != target_mode or state.driver != MLX5_DRIVER


def apply_mode(
    initial_states: Sequence[NicState],
    mode_sequence: Sequence[str],
    *,
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
    dry_run: bool = False,
    force_when_already_set: bool = False,
    wait_seconds: float = 8.0,
    poll_interval: float = 0.5,
    check_link: bool = True,
    expected_mtu: int = DEFAULT_EXPECTED_MTU,
    min_speed_mbps: int = DEFAULT_EXPECTED_SPEED_MBPS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[str], list[NicState], list[str]]:
    """Apply `mode_sequence` to the devices and verify read-back state.

    The caller passes the states that it used for the RDMA guard. A second read
    here could pick a device for a switch that the guard did not see.
    """
    devices = [st.pci_addr for st in initial_states]
    target_mode = mode_sequence[-1]
    all_actions: list[str] = []

    # Validate every target device before mutating any of them.
    pre_errors: list[str] = []
    for st in initial_states:
        for mode in mode_sequence:
            pre_errors.extend(safety_errors(st, mode))
    if pre_errors:
        return [], list(initial_states), pre_errors

    changed_any = False
    for st in initial_states:
        if (
            not force_when_already_set
            and len(mode_sequence) == 1
            and not needs_switch(st, target_mode)
        ):
            all_actions.append(f"skip {st.pci_addr}: already {target_mode}")
            continue
        try:
            switch_device_mode(
                st,
                mode_sequence,
                sysfs_root=sysfs_root,
                dry_run=dry_run,
                actions=all_actions,
            )
        except OSError as failed:
            # Stop here: do not take down the next link after a failure.
            now = [read_nic_state(d, sysfs_root=sysfs_root) for d in devices]
            card = next(s for s in now if s.pci_addr == st.pci_addr)
            error = (
                f"{st.pci_addr}: switch to {target_mode} failed: {failed}. "
                f"Now driver={card.driver}, iommu_type={card.iommu_type}; "
                "the cards after it were not changed."
            )
            return all_actions, now, [error]
        changed_any = True

    if dry_run:
        return all_actions, list(initial_states), []

    deadline = time.monotonic() + (wait_seconds if changed_any else 0.0)
    while True:
        final_states = [read_nic_state(d, sysfs_root=sysfs_root) for d in devices]
        verify_errors: list[str] = []
        for st in final_states:
            verify_errors.extend(
                verify_restored(
                    st,
                    target_mode,
                    check_link=check_link,
                    expected_mtu=expected_mtu,
                    min_speed_mbps=min_speed_mbps,
                )
            )
        if not verify_errors or time.monotonic() >= deadline:
            return all_actions, final_states, verify_errors
        sleep_fn(poll_interval)


def _format_table(states: Sequence[NicState], sec_pt_kb: int | None) -> str:
    lines: list[str] = []
    if sec_pt_kb is not None:
        lines.append(f"SecPageTables: {sec_pt_kb} kB ({sec_pt_kb / 1024:.2f} MiB)")
    header = f"{'PCI':<13} {'GROUP':<6} {'TYPE':<9} {'DMA':<4} {'DRIVER':<10} {'NETDEV':<14} {'LINK':<16} {'HCA':<13} {'GID3'}"
    lines.append(header)
    for st in states:
        link = (
            f"{st.operstate or '?'}/{st.speed_mbps or '?'}M/mtu{st.mtu or '?'}"
            if st.netdev is not None
            else "-"
        )
        lines.append(
            f"{st.pci_addr:<13} {st.iommu_group or '-':<6} {st.iommu_type or '-':<9} "
            f"{st.dma_mask_bits or '-'!s:<4} {st.driver or '-':<10} "
            f"{st.netdev or '-':<14} {link:<16} {st.hca or '-':<13} {st.gid_type or '-'}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--sysfs-root",
        type=pathlib.Path,
        default=pathlib.Path("/sys"),
        help="Sysfs mount root (default: /sys).",
    )
    p.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Explicit PCI addresses to manage (default: auto-discover 15b3:1021 ConnectX-7).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser(
        "status", help="Show ConnectX-7 IOMMU groups, link state, and SecPageTables."
    )
    p_status.add_argument(
        "--json", action="store_true", help="Emit JSON instead of a table."
    )

    p_set = sub.add_parser(
        "set", help="Switch ConnectX-7 IOMMU group type and verify link restoration."
    )
    p_set.add_argument(
        "--mode", choices=VALID_MODES, required=True, help="Target IOMMU group type."
    )
    p_set.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate guards and print actions without writing sysfs.",
    )
    p_set.add_argument(
        "--wait-seconds",
        type=float,
        default=8.0,
        help="Seconds to wait for links to restore (default: 8).",
    )
    p_set.add_argument(
        "--skip-link-verify",
        action="store_true",
        help="Verify IOMMU mode and driver only, not link/MTU/GID3.",
    )
    p_set.add_argument(
        "--expect-devices",
        type=int,
        default=None,
        metavar="N",
        help="Fail before any write unless N devices are found (default: no check).",
    )
    p_set.add_argument(
        "--allow-busy-rdma",
        action="store_true",
        help="Proceed even if processes hold /dev/infiniband/*.",
    )

    p_reset = sub.add_parser(
        "reset",
        help="Cycle DMA-FQ -> DMA -> DMA-FQ to clear accumulated L3 IOMMU page tables.",
    )
    p_reset.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate guards and print actions without writing sysfs.",
    )
    p_reset.add_argument(
        "--wait-seconds",
        type=float,
        default=8.0,
        help="Seconds to wait for links to restore (default: 8).",
    )
    p_reset.add_argument(
        "--skip-link-verify",
        action="store_true",
        help="Verify IOMMU mode and driver only, not link/MTU/GID3.",
    )
    p_reset.add_argument(
        "--expect-devices",
        type=int,
        default=None,
        metavar="N",
        help="Fail before any write unless N devices are found (default: no check).",
    )
    p_reset.add_argument(
        "--allow-busy-rdma",
        action="store_true",
        help="Proceed even if processes hold /dev/infiniband/*.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    devices: list[str] = (
        list(dict.fromkeys(args.devices))
        if args.devices is not None
        else discover_connectx7_devices(sysfs_root=args.sysfs_root)
    )
    # A card function that does not enumerate is absent here, not an error. A boot
    # service would then report success with a cable missing.
    expected: int | None = getattr(args, "expect_devices", None)
    if expected is not None and len(devices) != expected:
        source = "found" if args.devices is None else "--devices names"
        print(
            f"Refusing to switch: {source} {len(devices)} ConnectX-7 PCI "
            f"device(s), expected {expected}.",
            file=sys.stderr,
        )
        return 1
    if not devices:
        print("No ConnectX-7 PCI devices (15b3:1021) found.", file=sys.stderr)
        return 1

    if args.cmd == "status":
        states = [read_nic_state(d, sysfs_root=args.sysfs_root) for d in devices]
        sec_pt = read_sec_page_tables_kb()
        if args.json:
            print(
                json.dumps(
                    {
                        "sec_page_tables_kb": sec_pt,
                        "devices": [st.to_dict() for st in states],
                    },
                    indent=2,
                )
            )
        else:
            print(_format_table(states, sec_pt))
        return 0

    # A `set` that changes nothing unbinds nothing, so it is safe under a live
    # engine: the boot service can run again without a stop.
    initial_states = [read_nic_state(d, sysfs_root=args.sysfs_root) for d in devices]
    will_switch = args.cmd == "reset" or any(
        needs_switch(st, args.mode) for st in initial_states
    )
    if will_switch and not args.dry_run and not args.allow_busy_rdma:
        try:
            busy_pids = rdma_holder_pids()
        except PermissionError as denied:
            print(
                f"Refusing to unbind mlx5_core: cannot read {denied.filename}, so "
                "RDMA holders are unknown. Run as root.",
                file=sys.stderr,
            )
            return 1
        if busy_pids:
            print(
                f"Refusing to unbind mlx5_core: /dev/infiniband/* held by PID(s) {', '.join(busy_pids)}. "
                "Stop RDMA/model processes first (or pass --allow-busy-rdma).",
                file=sys.stderr,
            )
            return 1

    before_pt = read_sec_page_tables_kb()
    mode_seq: tuple[str, ...] = (
        ("DMA", "DMA-FQ") if args.cmd == "reset" else (args.mode,)
    )
    # An SSH session over the fabric drops at the first unbind. Its SIGHUP must
    # not stop the run between two cards.
    with ignore_signals(signal.SIGHUP):
        actions, final_states, errors = apply_mode(
            initial_states,
            mode_seq,
            sysfs_root=args.sysfs_root,
            dry_run=args.dry_run,
            force_when_already_set=(args.cmd == "reset"),
            wait_seconds=args.wait_seconds,
            check_link=not args.skip_link_verify,
        )
    for act in actions:
        prefix = "[dry-run] " if args.dry_run else ""
        print(f"{prefix}{act}")

    after_pt = read_sec_page_tables_kb()
    if not args.dry_run and before_pt is not None and after_pt is not None:
        print(
            f"SecPageTables: {before_pt} kB -> {after_pt} kB ({(after_pt - before_pt) / 1024:+.2f} MiB)"
        )
    print(_format_table(final_states, after_pt))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
