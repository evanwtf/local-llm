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
REAL_BACKEND_SPECS = relabel_rows.backend_specs
SPECS: dict[str, dict[str, Any]] = {OLD: {"server_effort": "low"}, NEW: {}}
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


def _ledger(tmp_path: pathlib.Path, rows: list[Any]) -> pathlib.Path:
    """Rows as JSON with non-default spacing; a str entry is written as is."""
    p = tmp_path / "results.jsonl"
    p.write_text(
        "".join(
            (r if isinstance(r, str) else json.dumps(r, separators=(",", ":  "))) + "\n"
            for r in rows
        )
    )
    return p


@pytest.fixture(autouse=True)
def _no_harness(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    monkeypatch.setattr(exclude_rows, "harness_running", lambda: False)
    specs = {k: dict(v) for k, v in SPECS.items()}
    monkeypatch.setattr(relabel_rows, "backend_specs", lambda: specs)
    return specs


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
    code = _main(p, "--client-version", "opencode v2.6.3", "--expect", "1", "--apply")
    assert code == 0
    after = p.read_text().splitlines()
    assert len(after) == len(before)
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert changed == [0]
    assert after[0] == before[0].replace(f'"backend":  "{OLD}"', f'"backend":  "{NEW}"')
    moved = json.loads(after[0])
    assert moved["backend"] == NEW
    assert moved["client_log"] == f"/logs/t-{OLD}-opencode.jsonl"


def test_a_row_exactly_at_since_moves(tmp_path):
    p = _ledger(tmp_path, [_row(started="2026-12-17T22:37:00-0500")])
    assert _main(p, "--expect", "1", "--apply") == 0
    assert json.loads(p.read_text())["backend"] == NEW


def test_blank_and_non_json_lines_are_kept_byte_for_byte(tmp_path):
    p = _ledger(tmp_path, ["", "not json {", _row(), "   ", "[1, 2]"])
    before = p.read_text().splitlines()
    assert _main(p, "--expect", "1", "--apply") == 0
    after = p.read_text().splitlines()
    assert [after[i] for i in (0, 1, 3, 4)] == [before[i] for i in (0, 1, 3, 4)]
    assert json.loads(after[2])["backend"] == NEW


def test_a_selected_row_with_a_naive_started_refuses(tmp_path):
    p = _ledger(tmp_path, [_row(started="2026-12-18T04:00:00")])
    text = p.read_text()
    assert _main(p, "--expect", "1", "--apply") == 2
    assert p.read_text() == text


def test_the_time_key_selects_abort_records(tmp_path):
    """screening-aborts.jsonl has `when`, not `started`."""
    abort = {"when": "2026-12-18T06:27:08+0000", "backend": OLD, "state": "x"}
    late = dict(abort, when="2026-12-19T00:00:00+0000")
    p = _ledger(tmp_path, [abort, late])
    assert _main(p, "--expect", "0") == 0  # no `started`: nothing selected
    assert _main(p, "--time-key", "when", "--expect", "1", "--apply") == 0
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    assert [r["backend"] for r in rows] == [NEW, OLD]


def test_a_row_at_another_effort_than_the_target_declares_refuses(
    tmp_path, _no_harness
):
    _no_harness[NEW]["server_effort"] = "low"
    p = _ledger(tmp_path, [_row()])  # argv says high
    text = p.read_text()
    assert _main(p, "--expect", "1", "--apply") == 2
    assert p.read_text() == text


def test_a_row_at_the_declared_effort_moves(tmp_path, _no_harness):
    _no_harness[NEW]["server_effort"] = "high"
    p = _ledger(tmp_path, [_row(), _row(task="no-argv", env={})])
    assert _main(p, "--expect", "2", "--apply") == 0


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


def test_an_unknown_target_backend_refuses(tmp_path, _no_harness):
    del _no_harness[NEW]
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
    monkeypatch.setattr(exclude_rows, "harness_running", lambda: True)
    p = _ledger(tmp_path, [_row()])
    text = p.read_text()
    assert _main(p, "--expect", "1", "--apply") == 2
    assert p.read_text() == text


def test_a_second_run_refuses_and_expect_zero_confirms(tmp_path):
    p = _ledger(tmp_path, [_row()])
    assert _main(p, "--expect", "1", "--apply") == 0
    text = p.read_text()
    assert _main(p, "--expect", "1", "--apply") == 2
    assert _main(p, "--expect", "0", "--apply") == 0
    assert p.read_text() == text


def test_a_line_with_two_backend_pairs_refuses():
    line = json.dumps({"backend": OLD, "env": {"backend": OLD}})
    with pytest.raises(ValueError, match="found 2"):
        relabel_rows.relabel_line(line, OLD, NEW)


def test_a_line_with_no_backend_pair_refuses():
    with pytest.raises(ValueError, match="found 0"):
        relabel_rows.relabel_line(json.dumps({"backend": "x"}), OLD, NEW)


def test_a_rewrite_that_changes_more_than_the_backend_refuses():
    # A duplicate key: the parse keeps the last value, so the rewrite of the
    # first pair leaves the parsed backend unchanged.
    line = f'{{"backend": "{OLD}", "backend": "z"}}'
    with pytest.raises(ValueError, match="changes more than the backend"):
        relabel_rows.relabel_line(line, OLD, NEW)


def test_the_target_must_differ(tmp_path):
    p = _ledger(tmp_path, [_row()])
    code = relabel_rows.main(
        [str(p), "--backend", OLD, "--to", OLD, "--since", WINDOW["since"]]
        + ["--until", WINDOW["until"], "--expect", "1", "--apply"]
    )
    assert code == 2


def test_backend_specs_reads_tasks_toml():
    specs = REAL_BACKEND_SPECS(relabel_rows.TASKS)
    assert specs["dsv41f1214v3tfmiaaidual2xrchigh"]["server_effort"] == "high"
