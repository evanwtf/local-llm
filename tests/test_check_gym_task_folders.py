"""Tests for scripts/check_gym_task_folders.py (#1600)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_gym_task_folders as chk


def _make_folder(
    root: pathlib.Path,
    name: str,
    *,
    platform: str | None = "linux/arm64",
    with_solution: bool = True,
) -> pathlib.Path:
    folder = root / name
    (folder / "environment").mkdir(parents=True)
    (folder / "tests").mkdir()
    meta = f'build_platform = "{platform}"\n' if platform is not None else ""
    (folder / "task.toml").write_text(f"[metadata]\n{meta}")
    if with_solution:
        (folder / "solution").mkdir()
        (folder / "solution" / "solve.sh").write_text("#!/bin/sh\nexit 0\n")
    return folder


@pytest.mark.parametrize(
    ("row", "want"),
    [
        ({"built": True, "start_reward": "0", "oracle_reward": "1"}, True),
        ({"built": False, "start_reward": "0", "oracle_reward": "1"}, False),
        ({"built": True, "start_reward": "1", "oracle_reward": "1"}, False),
        ({"built": True, "start_reward": None, "oracle_reward": "1"}, False),
        ({"built": True, "start_reward": "0", "oracle_reward": "0"}, False),
        ({"built": True, "start_reward": "0"}, False),
        ({"task": "t", "skipped": "budget"}, False),
    ],
)
def test_ok_pass_rule_positive_and_negative(row: dict[str, Any], want: bool) -> None:
    assert chk.ok(row) is want


def test_platform_of_reads_metadata_and_defaults(tmp_path: pathlib.Path) -> None:
    f1 = _make_folder(tmp_path, "a", platform="linux/amd64")
    f2 = _make_folder(tmp_path, "b", platform=None)
    assert chk.platform_of(f1) == "linux/amd64"
    assert chk.platform_of(f2) == "linux/arm64"


def test_read_reward_handles_present_and_missing_files(tmp_path: pathlib.Path) -> None:
    assert chk.read_reward(tmp_path) == (None, {})
    (tmp_path / "reward.txt").write_text("1\n")
    (tmp_path / "reward.json").write_text(
        json.dumps({"visible_passed": 3, "visible_total": 3})
    )
    assert chk.read_reward(tmp_path) == ("1", {"visible_passed": 3, "visible_total": 3})


def test_counts_and_table_format_ok_fail_and_skipped() -> None:
    assert chk.counts({}) == "-"
    assert chk.counts({"visible_passed": 2, "visible_total": 3}) == "2/3"
    assert (
        chk.counts(
            {
                "visible_passed": 2,
                "visible_total": 2,
                "hidden_passed": 1,
                "hidden_total": 2,
            }
        )
        == "2/2, hidden 1/2"
    )
    lines = chk.table(
        [
            {
                "task": "t-ok",
                "built": True,
                "build_s": 5,
                "opencode": "2.4.3",
                "start_reward": "0",
                "start": {"visible_passed": 0, "visible_total": 2},
                "oracle_reward": "1",
                "oracle": {"visible_passed": 2, "visible_total": 2},
            },
            {"task": "t-fail", "built": False, "build_s": 2, "why": "control passed"},
            {"task": "t-skip", "skipped": "budget"},
        ]
    )
    assert "| t-ok | yes | 5 | 2.4.3 |" in lines[2]
    assert lines[2].endswith("| ok |")
    assert "| t-fail | no | 2 |  | control passed |  | FAIL |" == lines[3]
    assert "| t-skip | not run (budget) | | | | | |" == lines[4]


def test_check_handles_build_failure_and_oracle_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f_ok = _make_folder(tmp_path, "task-ok")
    f_bad = _make_folder(tmp_path, "task-bad")
    f_nosol = _make_folder(tmp_path, "task-nosol", with_solution=False)

    rm_calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["docker", "build"]:
            if str(f_bad / "environment") in argv:
                return subprocess.CompletedProcess(
                    argv, 1, stdout="", stderr="boom\ncontrol passed\n"
                )
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if argv[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(argv, 0, stdout="2.4.3\n", stderr="")
        if argv[:3] == ["docker", "image", "rm"]:
            rm_calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected argv: {argv}")

    def fake_in_image(
        _img: str, _folder: pathlib.Path, _script: str, with_solution: bool
    ) -> tuple[str | None, dict[str, Any], str]:
        if with_solution:
            return "1", {"visible_passed": 2, "visible_total": 2}, "passed"
        return "0", {"visible_passed": 0, "visible_total": 2}, "failed"

    monkeypatch.setattr(chk.subprocess, "run", fake_run)
    monkeypatch.setattr(chk, "run_in_image", fake_in_image)

    row_bad = chk.check(f_bad, keep=False)
    assert row_bad["built"] is False
    assert row_bad["why"] == "control passed"
    assert not chk.ok(row_bad)
    assert rm_calls == []

    row_ok = chk.check(f_ok, keep=False)
    assert chk.ok(row_ok)
    assert row_ok["opencode"] == "2.4.3"
    assert len(rm_calls) == 1

    # keep=True retains the built image; missing solve.sh fails chk.ok.
    row_nosol = chk.check(f_nosol, keep=True)
    assert row_nosol["built"] is True
    assert "oracle_reward" not in row_nosol
    assert not chk.ok(row_nosol)
    assert len(rm_calls) == 1


def test_main_exits_nonzero_on_skips_unless_allow_skips(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1600: --budget-min skipping tasks must exit non-zero by default."""
    _make_folder(tmp_path, "a")
    _make_folder(tmp_path, "b")

    # First monotonic call sets deadline = 0.0 + 0.0 = 0.0; first loop check
    # sees 0.0 (runs `a`); second loop check sees 1.0 > 0.0 (skips `b`).
    ticks = iter([0.0, 0.0, 1.0])
    monkeypatch.setattr(chk.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(
        chk,
        "check",
        lambda folder, _keep: {
            "task": folder.name,
            "built": True,
            "build_s": 1,
            "start_reward": "0",
            "oracle_reward": "1",
        },
    )

    out_json = tmp_path / "rows.json"
    rc = chk.main([str(tmp_path), "--budget-min", "0", "--json", str(out_json)])
    assert rc == 1
    rows = json.loads(out_json.read_text())
    assert [r["task"] for r in rows] == ["a", "b"]
    assert rows[1]["skipped"] == "budget"

    # With --allow-skips, a passing run with budget skips exits 0.
    ticks2 = iter([0.0, 0.0, 1.0])
    monkeypatch.setattr(chk.time, "monotonic", lambda: next(ticks2))
    assert chk.main([str(tmp_path), "--budget-min", "0", "--allow-skips"]) == 0

    # With --allow-skips, a real failure on a checked task still exits 1.
    ticks3 = iter([0.0, 0.0, 1.0])
    monkeypatch.setattr(chk.time, "monotonic", lambda: next(ticks3))
    monkeypatch.setattr(
        chk,
        "check",
        lambda folder, _keep: {
            "task": folder.name,
            "built": True,
            "build_s": 1,
            "start_reward": "1",
            "oracle_reward": "1",
        },
    )
    assert chk.main([str(tmp_path), "--budget-min", "0", "--allow-skips"]) == 1
