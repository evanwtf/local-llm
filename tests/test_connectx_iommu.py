"""Unit tests for scripts/connectx_iommu.py (#1754)."""

from __future__ import annotations

import json
import os
import pathlib
import signal
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

import connectx_iommu


def _make_fake_sysfs(
    root: pathlib.Path,
    *,
    devices: list[tuple[str, str, str, str, str, int, str]],
) -> None:
    """Create a minimal synthetic sysfs tree for ConnectX-7 PCI/IOMMU tests.

    Each tuple in `devices` is:
    `(pci_addr, group, iommu_type, netdev, hca, dma_bits, driver)`.
    """
    drv_dir = root / "bus" / "pci" / "drivers" / "mlx5_core"
    drv_dir.mkdir(parents=True, exist_ok=True)
    (drv_dir / "unbind").write_text("")
    (drv_dir / "bind").write_text("")

    for pci_addr, group, iommu_type, netdev, hca, dma_bits, driver in devices:
        grp_dir = root / "kernel" / "iommu_groups" / group
        (grp_dir / "devices").mkdir(parents=True, exist_ok=True)
        (grp_dir / "type").write_text(f"{iommu_type}\n")

        dev_dir = root / "bus" / "pci" / "devices" / pci_addr
        dev_dir.mkdir(parents=True, exist_ok=True)
        (dev_dir / "vendor").write_text("0x15b3\n")
        (dev_dir / "device").write_text("0x1021\n")
        (dev_dir / "dma_mask_bits").write_text(f"{dma_bits}\n")
        (dev_dir / "iommu_group").symlink_to(grp_dir)
        (grp_dir / "devices" / pci_addr).symlink_to(dev_dir)

        actual_drv = root / "bus" / "pci" / "drivers" / driver
        actual_drv.mkdir(parents=True, exist_ok=True)
        (dev_dir / "driver").symlink_to(actual_drv)

        net_dir = dev_dir / "net" / netdev
        net_dir.mkdir(parents=True, exist_ok=True)
        (net_dir / "operstate").write_text("up\n")
        (net_dir / "mtu").write_text("9000\n")
        (net_dir / "speed").write_text("200000\n")

        gid_dir = dev_dir / "infiniband" / hca / "ports" / "1" / "gid_attrs" / "types"
        gid_dir.mkdir(parents=True, exist_ok=True)
        (gid_dir / "3").write_text("RoCE v2\n")


def _states(root: pathlib.Path, *devices: str) -> list[connectx_iommu.NicState]:
    return [connectx_iommu.read_nic_state(d, sysfs_root=root) for d in devices]


def test_discover_ignores_non_connectx7(tmp_path: pathlib.Path) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            (
                "0000:01:00.0",
                "7",
                "DMA-FQ",
                "enp1s0f0np0",
                "rocep1s0f0",
                64,
                "mlx5_core",
            ),
            (
                "0002:01:00.1",
                "11",
                "DMA-FQ",
                "enP2p1s0f1np1",
                "roceP2p1s0f1",
                64,
                "mlx5_core",
            ),
        ],
    )
    # Add an unrelated LAN NIC and GPU; discovery must ignore both.
    gpu_dir = tmp_path / "bus" / "pci" / "devices" / "000f:01:00.0"
    gpu_dir.mkdir(parents=True)
    (gpu_dir / "vendor").write_text("0x10de\n")
    (gpu_dir / "device").write_text("0x2e12\n")
    lan_dir = tmp_path / "bus" / "pci" / "devices" / "0007:01:00.0"
    lan_dir.mkdir(parents=True)
    (lan_dir / "vendor").write_text("0x10ec\n")
    (lan_dir / "device").write_text("0x8125\n")

    assert connectx_iommu.discover_connectx7_devices(tmp_path) == [
        "0000:01:00.0",
        "0002:01:00.1",
    ]


def test_safety_refuses_shared_iommu_group_and_non_64bit_dma(
    tmp_path: pathlib.Path,
) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            (
                "0000:01:00.0",
                "7",
                "DMA-FQ",
                "enp1s0f0np0",
                "rocep1s0f0",
                32,
                "mlx5_core",
            ),
        ],
    )
    # Put a second device in group 7.
    (
        tmp_path / "kernel" / "iommu_groups" / "7" / "devices" / "0000:01:00.9"
    ).write_text("")

    st = connectx_iommu.read_nic_state("0000:01:00.0", sysfs_root=tmp_path)
    errs = connectx_iommu.safety_errors(st, "identity")
    assert any("expected singleton group" in e for e in errs)
    assert any("dma_mask_bits=32" in e for e in errs)


def test_apply_mode_switches_and_verifies_readback(tmp_path: pathlib.Path) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            (
                "0000:01:00.0",
                "7",
                "DMA-FQ",
                "enp1s0f0np0",
                "rocep1s0f0",
                64,
                "mlx5_core",
            ),
            (
                "0000:01:00.1",
                "8",
                "identity",
                "enp1s0f1np1",
                "rocep1s0f1",
                64,
                "mlx5_core",
            ),
        ],
    )
    actions, states, errors = connectx_iommu.apply_mode(
        _states(tmp_path, "0000:01:00.0", "0000:01:00.1"),
        ("identity",),
        sysfs_root=tmp_path,
        wait_seconds=0.0,
    )
    assert errors == []
    assert any("set iommu_group 7 (0000:01:00.0) -> identity" in a for a in actions)
    assert any("skip 0000:01:00.1: already identity" in a for a in actions)
    assert [s.iommu_type for s in states] == ["identity", "identity"]
    assert (
        tmp_path / "kernel" / "iommu_groups" / "7" / "type"
    ).read_text().strip() == "identity"


def test_apply_mode_dry_run_does_not_write_sysfs(tmp_path: pathlib.Path) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            (
                "0000:01:00.0",
                "7",
                "DMA-FQ",
                "enp1s0f0np0",
                "rocep1s0f0",
                64,
                "mlx5_core",
            ),
        ],
    )
    actions, _, errors = connectx_iommu.apply_mode(
        _states(tmp_path, "0000:01:00.0"),
        ("identity",),
        sysfs_root=tmp_path,
        dry_run=True,
    )
    assert errors == []
    assert len(actions) == 3
    assert (
        tmp_path / "kernel" / "iommu_groups" / "7" / "type"
    ).read_text().strip() == "DMA-FQ"


def test_verify_restored_catches_mtu_and_link_regressions(
    tmp_path: pathlib.Path,
) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            (
                "0000:01:00.0",
                "7",
                "identity",
                "enp1s0f0np0",
                "rocep1s0f0",
                64,
                "mlx5_core",
            ),
        ],
    )
    (
        tmp_path
        / "bus"
        / "pci"
        / "devices"
        / "0000:01:00.0"
        / "net"
        / "enp1s0f0np0"
        / "mtu"
    ).write_text("1500\n")
    (
        tmp_path
        / "bus"
        / "pci"
        / "devices"
        / "0000:01:00.0"
        / "net"
        / "enp1s0f0np0"
        / "operstate"
    ).write_text("down\n")

    st = connectx_iommu.read_nic_state("0000:01:00.0", sysfs_root=tmp_path)
    errs = connectx_iommu.verify_restored(st, "identity")
    assert any("mtu=1500" in e for e in errs)
    assert any("operstate='down'" in e for e in errs)


def test_cli_status_json_and_reset(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            (
                "0000:01:00.0",
                "7",
                "DMA-FQ",
                "enp1s0f0np0",
                "rocep1s0f0",
                64,
                "mlx5_core",
            ),
        ],
    )
    rc = connectx_iommu.main(["--sysfs-root", str(tmp_path), "status", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["devices"]) == 1
    assert payload["devices"][0]["iommu_type"] == "DMA-FQ"

    rc = connectx_iommu.main(
        [
            "--sysfs-root",
            str(tmp_path),
            "reset",
            "--allow-busy-rdma",
            "--wait-seconds",
            "0",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "-> DMA" in out
    assert "-> DMA-FQ" in out
    assert (
        tmp_path / "kernel" / "iommu_groups" / "7" / "type"
    ).read_text().strip() == "DMA-FQ"


def test_read_sec_page_tables_kb(tmp_path: pathlib.Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemFree:        120000000 kB\nSecPageTables:     14056 kB\n")
    assert connectx_iommu.read_sec_page_tables_kb(meminfo) == 14056


def _fake_proc(root: pathlib.Path, fds: dict[str, list[str]]) -> pathlib.Path:
    proc = root / "proc"
    for pid, targets in fds.items():
        (proc / pid / "fd").mkdir(parents=True)
        for n, target in enumerate(targets):
            (proc / pid / "fd" / str(n)).symlink_to(target)
    (proc / "meminfo").write_text("")
    return proc


def test_rdma_holders_match_on_path_not_inode(tmp_path: pathlib.Path) -> None:
    """A container's uverbs node has another inode; only the path matches."""
    proc = _fake_proc(
        tmp_path,
        {
            "10": ["/dev/null", "/dev/infiniband/uverbs0", "/dev/infiniband/uverbs1"],
            "11": ["/dev/null", "/home/x/dev/infiniband/uverbs0"],
        },
    )
    assert connectx_iommu.rdma_holder_pids(proc) == ["10"]


def test_rdma_holders_refuse_to_guess_without_permission(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _fake_proc(tmp_path, {"10": ["/dev/null"]})

    def deny(path: str | os.PathLike[str]) -> str:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(os, "readlink", deny)
    with pytest.raises(PermissionError):
        connectx_iommu.rdma_holder_pids(proc)


def test_set_refuses_while_rdma_is_held(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            ("0000:01:00.0", "7", "DMA-FQ", "eth0", "rocep1s0f0", 64, "mlx5_core")
        ],
    )
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", lambda: ["4242"])
    args = ["--sysfs-root", str(tmp_path), "set", "--mode", "identity"]
    assert connectx_iommu.main(args) == 1
    assert "4242" in capsys.readouterr().err
    group_type = tmp_path / "kernel" / "iommu_groups" / "7" / "type"
    assert group_type.read_text().strip() == "DMA-FQ"


def test_failed_mode_write_still_rebinds(tmp_path: pathlib.Path) -> None:
    _make_fake_sysfs(
        tmp_path,
        devices=[
            ("0000:01:00.0", "7", "DMA-FQ", "eth0", "rocep1s0f0", 64, "mlx5_core")
        ],
    )
    group_type = tmp_path / "kernel" / "iommu_groups" / "7" / "type"
    group_type.unlink()
    group_type.mkdir()  # the write now fails, as an EBUSY from the kernel would
    with pytest.raises(OSError):
        connectx_iommu.switch_device_mode(
            _states(tmp_path, "0000:01:00.0")[0], ("identity",), sysfs_root=tmp_path
        )
    bind = tmp_path / "bus" / "pci" / "drivers" / "mlx5_core" / "bind"
    assert bind.read_text().strip() == "0000:01:00.0"


NicSpec = tuple[str, str, str, str, str, int, str]


def _nic(index: int, iommu_type: str) -> NicSpec:
    return (
        f"0000:01:00.{index}",
        str(7 + index),
        iommu_type,
        f"eth{index}",
        f"rocep1s0f{index}",
        64,
        "mlx5_core",
    )


def _sysfs_writes(root: pathlib.Path) -> str:
    """Return all that was written to the fake driver's bind and unbind files."""
    drv = root / "bus" / "pci" / "drivers" / "mlx5_core"
    return (drv / "unbind").read_text() + (drv / "bind").read_text()


def _group_types(root: pathlib.Path) -> list[str]:
    groups = sorted((root / "kernel" / "iommu_groups").iterdir())
    return [(group / "type").read_text().strip() for group in groups]


@pytest.mark.parametrize("command", [["set", "--mode", "identity"], ["reset"]])
@pytest.mark.parametrize("found", [0, 1, 5])
def test_device_count_mismatch_writes_nothing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    found: int,
) -> None:
    """A card function that did not enumerate must not read as success."""
    _make_fake_sysfs(tmp_path, devices=[_nic(i, "DMA-FQ") for i in range(found)])
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", list)
    args = ["--sysfs-root", str(tmp_path), *command, "--expect-devices", "4"]
    assert connectx_iommu.main(args) == 1
    err = capsys.readouterr().err
    assert f"found {found} " in err
    assert "expected 4" in err
    assert _sysfs_writes(tmp_path) == ""
    if found:
        assert _group_types(tmp_path) == ["DMA-FQ"] * found


def test_device_count_match_proceeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "DMA-FQ"), _nic(1, "DMA-FQ")])
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", list)
    args = ["--sysfs-root", str(tmp_path), "set", "--mode", "identity"]
    assert connectx_iommu.main([*args, "--expect-devices", "2"]) == 0
    assert _group_types(tmp_path) == ["identity", "identity"]


def test_noop_set_succeeds_while_rdma_is_held(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The boot service must be safe to run again under a live engine."""
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "identity"), _nic(1, "identity")])
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", lambda: ["4242"])
    args = ["--sysfs-root", str(tmp_path), "set", "--mode", "identity"]
    assert connectx_iommu.main(args) == 0
    assert "skip 0000:01:00.0: already identity" in capsys.readouterr().out
    assert _sysfs_writes(tmp_path) == ""


def test_noop_set_still_verifies_the_link(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "identity")])
    net = tmp_path / "bus" / "pci" / "devices" / "0000:01:00.0" / "net" / "eth0"
    (net / "mtu").write_text("1500\n")
    args = ["--sysfs-root", str(tmp_path), "set", "--mode", "identity"]
    assert connectx_iommu.main(args) == 1
    assert "mtu=1500" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["mode", "driver"])
def test_one_device_to_change_still_refuses_while_rdma_is_held(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: str,
) -> None:
    second = "DMA-FQ" if change == "mode" else "identity"
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "identity"), _nic(1, second)])
    if change == "driver":
        (tmp_path / "bus/pci/devices/0000:01:00.1/driver").unlink()
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", lambda: ["4242"])
    args = ["--sysfs-root", str(tmp_path), "set", "--mode", "identity"]
    assert connectx_iommu.main(args) == 1
    assert "4242" in capsys.readouterr().err
    assert _sysfs_writes(tmp_path) == ""
    assert _group_types(tmp_path) == ["identity", second]


def test_switch_refuses_when_holders_are_unreadable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deny() -> list[str]:
        raise PermissionError(13, "Permission denied", "/proc/1/fd")

    _make_fake_sysfs(tmp_path, devices=[_nic(0, "DMA-FQ")])
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", deny)
    args = ["--sysfs-root", str(tmp_path), "set", "--mode", "identity"]
    assert connectx_iommu.main(args) == 1
    assert _sysfs_writes(tmp_path) == ""


def test_reset_refuses_while_rdma_is_held(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "DMA-FQ")])
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", lambda: ["4242"])
    assert connectx_iommu.main(["--sysfs-root", str(tmp_path), "reset"]) == 1
    assert _sysfs_writes(tmp_path) == ""


def test_boot_unit_command_parses() -> None:
    """A renamed flag must fail here, not at the next boot."""
    unit = (
        pathlib.Path(__file__).resolve().parent.parent
        / "hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service"
    )
    (line,) = [
        text for text in unit.read_text().splitlines() if text.startswith("ExecStart=")
    ]
    command, _, script_args = line.partition("/usr/local/sbin/connectx_iommu.py ")
    assert command == "ExecStart=/usr/bin/python3 -I "
    args = connectx_iommu.build_parser().parse_args(script_args.split())
    assert (args.cmd, args.mode, args.expect_devices) == ("set", "identity", 4)
    assert args.skip_link_verify is True
    assert args.allow_busy_rdma is False
    settings = unit.read_text().splitlines()
    assert "After=NetworkManager.service" in settings
    assert "Before=docker.service" in settings
    assert not [text for text in settings if text.startswith("ExecStop")]


class FakeDriver:
    """Stand in for the kernel: a bind or unbind write moves the driver link."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.bind_failures = 0
        self.unbind_fails = False
        self.signal: signal.Signals | None = None

    def link(self, pci_addr: str) -> pathlib.Path:
        return self.root / "bus" / "pci" / "devices" / pci_addr / "driver"

    def write(self, path: pathlib.Path, value: str) -> None:
        if path.name == "unbind":
            if self.unbind_fails:
                raise OSError(19, "No such device")
            self.link(value).unlink()
        elif path.name == "bind":
            if self.link(value).is_symlink():
                raise OSError(16, "Device or resource busy")
            if self.bind_failures:
                self.bind_failures -= 1
                raise OSError(5, "Input/output error")
            self.link(value).symlink_to(path.parent)
        else:
            path.write_text(f"{value}\n")
        if self.signal is not None:
            signal.raise_signal(self.signal)

    def bound(self) -> list[bool]:
        devices = sorted((self.root / "bus" / "pci" / "devices").iterdir())
        return [(d / "driver").is_symlink() for d in devices]


@pytest.fixture
def fake_driver(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> FakeDriver:
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "DMA-FQ"), _nic(1, "DMA-FQ")])
    fake = FakeDriver(tmp_path)
    monkeypatch.setattr(connectx_iommu, "_write_sysfs", fake.write)
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", list)
    monkeypatch.setattr(connectx_iommu, "BIND_RETRY_SECONDS", 0.0)
    return fake


SET_IDENTITY = ["set", "--mode", "identity", "--wait-seconds", "0"]


@pytest.mark.parametrize("signum", [signal.SIGHUP, signal.SIGTERM, signal.SIGINT])
def test_signal_during_a_switch_leaves_every_card_bound(
    fake_driver: FakeDriver, signum: signal.Signals
) -> None:
    received: list[int] = []

    def handler(number: int, _frame: object) -> None:
        received.append(number)

    fake_driver.signal = signum
    before = signal.signal(signum, handler)
    try:
        rc = connectx_iommu.main(["--sysfs-root", str(fake_driver.root), *SET_IDENTITY])
        assert signal.getsignal(signum) is handler  # restored, not leaked
    finally:
        signal.signal(signum, before)
    assert rc == 0
    assert received == []
    assert fake_driver.bound() == [True, True]
    assert _group_types(fake_driver.root) == ["identity", "identity"]


def test_bind_is_tried_once_more(fake_driver: FakeDriver) -> None:
    fake_driver.bind_failures = 1
    args = ["--sysfs-root", str(fake_driver.root), *SET_IDENTITY]
    assert connectx_iommu.main(args) == 0
    assert fake_driver.bound() == [True, True]


def test_failed_bind_reports_the_card_and_stops(
    fake_driver: FakeDriver, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_driver.bind_failures = 2
    args = ["--sysfs-root", str(fake_driver.root), *SET_IDENTITY]
    assert connectx_iommu.main(args) == 1
    out, err = capsys.readouterr()
    assert "unbind 0000:01:00.0 from mlx5_core" in out
    assert "bind 0000:01:00.0 to mlx5_core" not in out
    (line,) = err.splitlines()
    assert line.startswith("ERROR: 0000:01:00.0: switch to identity failed")
    assert "driver=None" in line
    assert fake_driver.bound() == [False, True]
    assert _group_types(fake_driver.root) == ["identity", "DMA-FQ"]


def test_failed_unbind_reports_the_unbind_error(
    fake_driver: FakeDriver, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bind that follows also fails; it must not hide the first error."""
    fake_driver.unbind_fails = True
    args = ["--sysfs-root", str(fake_driver.root), *SET_IDENTITY]
    assert connectx_iommu.main(args) == 1
    assert "No such device" in capsys.readouterr().err
    assert fake_driver.bound() == [True, True]


def test_state_change_after_the_guard_does_not_unbind(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "identity")])
    real_read = connectx_iommu.read_nic_state

    def read_then_change(
        pci_addr: str, sysfs_root: pathlib.Path
    ) -> connectx_iommu.NicState:
        state = real_read(pci_addr, sysfs_root=sysfs_root)
        (tmp_path / "kernel/iommu_groups/7/type").write_text("DMA-FQ\n")
        return state

    monkeypatch.setattr(connectx_iommu, "read_nic_state", read_then_change)
    monkeypatch.setattr(connectx_iommu, "rdma_holder_pids", lambda: ["4242"])
    args = ["--sysfs-root", str(tmp_path), *SET_IDENTITY]
    assert connectx_iommu.main(args) == 1  # the read-back sees the wrong mode
    assert _sysfs_writes(tmp_path) == ""


def test_explicit_devices_are_counted_once(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_fake_sysfs(tmp_path, devices=[_nic(0, "DMA-FQ")])
    root = ["--sysfs-root", str(tmp_path)]
    devices = ["--devices", "0000:01:00.0", "0000:01:00.0"]
    # An option must follow `--devices`, or its nargs takes the subcommand too.
    args = [*devices, *root, "set", "--mode", "identity", "--expect-devices", "2"]
    assert connectx_iommu.main(args) == 1
    assert "--devices names 1 " in capsys.readouterr().err
    assert _sysfs_writes(tmp_path) == ""
