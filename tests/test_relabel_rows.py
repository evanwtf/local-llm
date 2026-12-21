"""A relabel moves one series to a new backend name and changes no other byte."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import exclude_rows
import relabel_rows

OLD, NEW = "old", "oldhigh"
REAL_KNOWN_BACKENDS = relabel_rows.known_backends
WINDOW = {"since": "2026-12-18T03:37:00+0000", "until": "2026-12-18T16:47:00+0000"}


def _row(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "task": "t",
        "backend": OLD,
        "client_version": "opencode v2.6.3",
        "started": "2026-12-18T04:00:00+0000",
        "passed": True,
        "client_log": f"/logs/t-{OLD}-opencode.jsonl",
        "env": {"server_argv": "serve --reasoning-effort high"},
    }
    return base | kw


def _ledger(tmp_path: pathlib.Path, rows: list[dict[str, Any]]) -> pathlib.Path:
    p = tmp_path / "results.jsonl"
    # Non-default spacing: the relabel must keep it, not re-serialize.
    p.write_text("".join(json.dumps(r, separators=(",", ":  ")) + "\n" for r in rows))
    return p


@pytest.fixture(autouse=True)
def _no_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exclude_rows, "_harness_running", lambda: False)
    monkeypatch.setattr(relabel_rows, "known_backends", lambda: {OLD, NEW})


def _main(p: pathlib.Path, *extra: str) -> int:
    return relabel_rows.main(
        [str(p), "--backend", OLD, "--to", NEW, "--since", WINDOW["since"]]
        + ["--until", WINDOW["until"], *extra]
    )


def test_it_moves_only_the_series_and_keeps_every_other_byte(tmp_path):
    rows = [
        _row(task="in"),
        _row(task="other-version", client_version="opencode v2.6.6"),
        _row(task="before", started="2026-12-18T03:00:00+0000"),
        _row(task="after", started="2026-12-18T16:47:00+0000"),
        _row(task="other-backend", backend="x"),
        {"record": "machine-header", "v": 1, "at": "2026-12-18T00:00:00+0000"},
    ]
    p = _ledger(tmp_path, rows)
    before = p.read_text().splitlines()
    assert (
        _main(p, "--client-version", "opencode v2.6.3", "--expect", "1", "--apply") == 0
    )
    after = p.read_text().splitlines()
    assert len(after) == len(before)
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert changed == [0]
    assert after[0] == before[0].replace(f'"backend":  "{OLD}"', f'"backend":  "{NEW}"')
    moved = json.loads(after[0])
    assert moved["backend"] == NEW
    assert moved["client_log"] == f"/logs/t-{OLD}-opencode.jsonl"


def test_a_wrong_count_refuses_and_writes_nothing(tmp_path):
    p = _ledger(tmp_path, [_row(), _row(task="b")])
    text = p.read_text()
    assert _main(p, "--expect", "3", "--apply") == 2
    assert p.read_text() == text


def test_apply_needs_expect(tmp_path):
    p = _ledger(tmp_path, [_row()])
    text = p.read_text()
    assert _main(p, "--apply") == 2
    assert p.read_text() == text


def test_a_dry_run_writes_nothing(tmp_path):
    p = _ledger(tmp_path, [_row()])
    text = p.read_text()
    assert _main(p, "--expect", "1") == 0
    assert p.read_text() == text


def test_an_unknown_target_backend_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(relabel_rows, "known_backends", lambda: {OLD})
    p = _ledger(tmp_path, [_row()])
    assert _main(p, "--expect", "1", "--apply") == 2


def test_a_bound_without_an_offset_refuses(tmp_path):
    p = _ledger(tmp_path, [_row()])
    code = relabel_rows.main(
        [str(p), "--backend", OLD, "--to", NEW, "--since", "2026-12-18T03:37:00"]
        + ["--until", WINDOW["until"], "--expect", "1", "--apply"]
    )
    assert code == 2


def test_a_running_harness_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(exclude_rows, "_harness_running", lambda: True)
    p = _ledger(tmp_path, [_row()])
    text = p.read_text()
    assert _main(p, "--expect", "1", "--apply") == 2
    assert p.read_text() == text


def test_a_second_run_moves_nothing(tmp_path):
    p = _ledger(tmp_path, [_row()])
    assert _main(p, "--expect", "1", "--apply") == 0
    text = p.read_text()
    assert _main(p, "--expect", "0", "--apply") == 0
    assert p.read_text() == text


def test_a_line_with_two_backend_tokens_refuses():
    line = json.dumps({"backend": OLD, "env": {"backend": OLD}})
    with pytest.raises(ValueError, match="found 2"):
        relabel_rows.relabel_line(line, OLD, NEW)


def test_the_target_must_differ(tmp_path):
    p = _ledger(tmp_path, [_row()])
    code = relabel_rows.main(
        [str(p), "--backend", OLD, "--to", OLD, "--since", WINDOW["since"]]
        + ["--until", WINDOW["until"], "--expect", "1", "--apply"]
    )
    assert code == 2


def test_known_backends_reads_tasks_toml():
    names = REAL_KNOWN_BACKENDS(relabel_rows.TASKS)
    assert "dsv41f1214v3tfmiaaidual2xrc" in names
