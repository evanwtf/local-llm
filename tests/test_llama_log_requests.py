"""Tests for the llama-server log summer (#1599).

The fixture is an excerpt of a real llama-server log: the five requests of one
NeMo Gym rollout (prove-plus-comm, 2026-11-30). Gym's own record of that
rollout gives the values pinned here: 5 calls, 35,899 input tokens and 285
output tokens. So these tests check the parser against a second, independent
count, not against numbers read off the parser itself.
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import llama_log_requests as llr

FIXTURE = ROOT / "tests" / "fixtures" / "logs" / "llama-server-five-requests.log"
#: The real server's process start, read from /proc while it ran.
START = 1796066529.81
#: Gym's recorded rollout: first call start, last call end.
ROLLOUT = llr.Window(1796068988.5388718, 1796069004.26, "prove-plus-comm")


def lines() -> list[str]:
    return FIXTURE.read_text().splitlines()


def test_parses_every_request_of_the_real_excerpt() -> None:
    reqs = llr.parse(lines(), START)
    assert [r.task for r in reqs] == [19138, 19176, 19207, 19344, 19396]
    assert all(r.finished for r in reqs)
    first = reqs[0]
    assert (first.prompt_n, first.prompt_ms) == (628, 1895.93)
    assert (first.eval_n, first.eval_ms) == (34, 1305.03)
    assert first.ctx_tokens == 6889
    # 40.59.344.309 after the process start.
    assert first.start == pytest.approx(START + 40 * 60 + 59.344309)


def test_the_progress_line_is_not_read_as_decode_time() -> None:
    # Task 19207 prints `n_gen = 100, tg = 25.44 t/s` mid-decode.
    reqs = {r.task: r for r in llr.parse(lines(), START)}
    assert (reqs[19207].eval_n, reqs[19207].eval_ms) == (135, 5258.62)


def test_window_totals_match_gyms_independent_count() -> None:
    out = llr.summarize(llr.parse(lines(), START), ROLLOUT, slack=1.0)
    assert out["requests"] == 5
    assert out["prompt_tokens_incl_cache"] == 35899  # Gym input_tokens
    assert out["generated_tokens"] == 285  # Gym output_tokens
    assert out["prompt_tokens_evaluated"] == 992
    assert out["prompt_eval_ms"] == pytest.approx(3275.87)
    assert out["decode_ms"] == pytest.approx(11040.01)
    assert (out["straddling"], out["unfinished"]) == (0, 0)


def test_a_window_with_no_matching_task_is_empty() -> None:
    out = llr.summarize(llr.parse(lines(), START), llr.Window(START, START + 60), 1.0)
    assert out["requests"] == 0
    assert out["generated_tokens"] == 0
    assert out["decode_ms"] == 0


def test_a_log_with_no_task_yields_no_requests() -> None:
    assert (
        llr.parse(["0.00.310.832 W some unrelated warning", "no timestamp"], START)
        == []
    )


def test_a_task_cut_by_the_window_edge_is_straddling_not_summed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reqs = llr.parse(lines(), START)
    third = next(r for r in reqs if r.task == 19207)
    assert third.end is not None
    # End the window halfway through task 19207.
    win = llr.Window(ROLLOUT.start, (third.start + third.end) / 2, "cut")
    with caplog.at_level(logging.WARNING):
        out = llr.summarize(reqs, win, slack=0.0)
    assert out["requests"] == 2
    assert out["straddling"] == 1
    assert out["generated_tokens"] == 34 + 29
    assert "straddling" in caplog.text


def test_a_log_cut_mid_request_reports_it_unfinished() -> None:
    cut = lines()[:-1]  # drop the last release line
    out = llr.summarize(llr.parse(cut, START), ROLLOUT, slack=1.0)
    assert out["requests"] == 4
    assert out["unfinished"] == 1
    assert out["generated_tokens"] == 285 - 37


def test_an_unparseable_timing_line_leaves_its_task_unfinished(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broken = [
        line.replace("1305.03 ms", "n/a ms")
        if "task 19138" in line and "  eval time" in line
        else line
        for line in lines()
    ]
    with caplog.at_level(logging.WARNING):
        out = llr.summarize(llr.parse(broken, START), ROLLOUT, slack=1.0)
    assert out["requests"] == 4
    assert out["unfinished"] == 1
    assert "unparseable timing line for task 19138" in caplog.text


def test_relative_seconds_rejects_a_line_without_the_prefix() -> None:
    assert llr.relative_seconds("I slot launch_slot_: id 0 | task 5 |") is None
    assert llr.relative_seconds("1.02.003.004 I x") == pytest.approx(62.003004)


def test_windows_file_and_cli_print_one_json_line_per_window(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    wfile = tmp_path / "w.jsonl"
    wfile.write_text(
        json.dumps({"start": ROLLOUT.start, "end": ROLLOUT.end, "label": "t1"})
        + "\n\n"
        + json.dumps({"start": START, "end": START + 1})
        + "\n"
    )
    with caplog.at_level(logging.INFO):
        rc = llr.main(
            [str(FIXTURE), "--start-epoch", str(START), "--windows", str(wfile)]
        )
    assert rc == 0
    rows = [
        json.loads(r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith("{")
    ]
    assert [(r["label"], r["requests"]) for r in rows] == [("t1", 5), (None, 0)]


def test_a_windows_line_without_end_is_refused(tmp_path: pathlib.Path) -> None:
    wfile = tmp_path / "w.jsonl"
    wfile.write_text(json.dumps({"start": 1.0}) + "\n")
    with pytest.raises(ValueError, match="needs start and end"):
        llr.read_windows(wfile)


def test_no_window_is_a_usage_error() -> None:
    with pytest.raises(SystemExit):
        llr.main([str(FIXTURE), "--start-epoch", str(START)])
