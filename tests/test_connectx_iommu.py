"""Unit tests for scripts/connectx_iommu.py (#1754)."""

from __future__ import annotations

import json
import os
import pathlib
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
        ["0000:01:00.0", "0000:01:00.1"],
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
        ["0000:01:00.0"],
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
            "0000:01:00.0", ("identity",), sysfs_root=tmp_path
        )
    bind = tmp_path / "bus" / "pci" / "drivers" / "mlx5_core" / "bind"
    assert bind.read_text().strip() == "0000:01:00.0"
