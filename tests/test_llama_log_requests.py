"""Tests for the llama-server log summer (#1599).

The fixture is an excerpt of a real llama-server log (lines 1058-1098 of the
pilot's log): task 19024, which the client cancelled when a Gym rollout hit its
timeout, then the five requests of the next rollout (prove-plus-comm,
2026-11-30). Gym's own record of that rollout gives the values pinned here: 5
calls, 35,899 input tokens and 285 output tokens. So these tests check the
parser against a second, independent count, not against numbers read off the
parser itself.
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

FIXTURE = ROOT / "tests" / "fixtures" / "logs" / "llama-server-cancel-and-five.log"
#: The log's true time origin, found by the #1599 review. The first version
#: read 1796066529.81 from /proc/stat's whole-second btime: 0.25 s early.
START = 1796066530.06
#: Gym's recorded rollout: first call start, last call end.
ROLLOUT = llr.Window(1796068988.5388718, 1796069004.2443838, "prove-plus-comm")
FIVE = [19138, 19176, 19207, 19344, 19396]


def lines() -> list[str]:
    return FIXTURE.read_text().splitlines()


def parsed(text: list[str] | None = None) -> llr.Log:
    return llr.parse(lines() if text is None else text, START)


def test_parses_every_request_of_the_real_excerpt() -> None:
    reqs = parsed().requests
    assert [r.task for r in reqs] == [19024, *FIVE]
    assert not reqs[0].finished
    assert all(r.finished for r in reqs[1:])
    first = reqs[1]
    assert (first.prompt_n, first.prompt_ms) == (628, 1895.93)
    assert (first.eval_n, first.eval_ms) == (34, 1305.03)
    assert first.ctx_tokens == 6889
    # 40.59.344.309 after the log's origin.
    assert first.start == pytest.approx(START + 40 * 60 + 59.344309)


def test_the_progress_line_is_not_read_as_decode_time() -> None:
    # Task 19207 prints `n_gen = 100, tg = 25.44 t/s` mid-decode.
    reqs = {r.task: r for r in parsed().requests}
    assert (reqs[19207].eval_n, reqs[19207].eval_ms) == (135, 5258.62)


def test_window_totals_match_gyms_independent_count() -> None:
    out = llr.summarize(parsed(), ROLLOUT, slack=1.0)
    assert out["requests"] == 5
    assert out["prompt_tokens_incl_cache"] == 35899  # Gym input_tokens
    assert out["generated_tokens"] == 285  # Gym output_tokens
    assert out["prompt_tokens_evaluated"] == 992
    assert out["prompt_eval_ms"] == pytest.approx(3275.87)
    assert out["decode_ms"] == pytest.approx(11040.01)
    assert (out["straddling"], out["unfinished"]) == (0, 0)


def test_with_the_true_origin_the_requests_fit_a_tight_window() -> None:
    # With the corrected origin the five requests sit inside Gym's own call
    # window with 0.1 s to spare; the first version needed about 0.3 s.
    assert llr.summarize(parsed(), ROLLOUT, slack=0.1)["requests"] == 5


def test_the_cancelled_call_is_unfinished_with_its_wall_time() -> None:
    log = parsed()
    cancelled = log.requests[0]
    assert cancelled.end is not None  # a release line, but no timing block
    win = llr.Window(START + 40 * 60 + 20, START + 40 * 60 + 30, "cancel")
    out = llr.summarize(log, win, slack=0.0)
    assert out["requests"] == 0
    assert out["unfinished"] == 1
    assert out["unfinished_tasks"] == [19024]
    # 40.22.470.667 launch to 40.28.502.104 release.
    assert out["unfinished_wall_ms"] == pytest.approx(6031.44, abs=0.01)
    assert out["generated_tokens"] == 0


def test_a_log_cut_mid_request_counts_to_its_last_stamp() -> None:
    cut = lines()[:-1]  # drop the last release line
    out = llr.summarize(parsed(cut), ROLLOUT, slack=1.0)
    assert out["requests"] == 4
    assert out["unfinished_tasks"] == [19396]
    # Launch 41.12.443.602 to the last stamp left, 41.14.150.409.
    assert out["unfinished_wall_ms"] == pytest.approx(1706.81, abs=0.01)
    assert out["generated_tokens"] == 285 - 37


def test_a_half_written_release_line_does_not_count() -> None:
    text = lines()
    text[-1] = text[-1].split(", truncated")[0]  # the writer stopped mid-line
    out = llr.summarize(parsed(text), ROLLOUT, slack=1.0)
    assert (out["requests"], out["unfinished"]) == (4, 1)


def test_two_lifetimes_in_one_log_are_refused_then_picked_apart() -> None:
    first = lines()
    # The same server started again: its own header, stamps from zero, and
    # task IDs that restart. Real lines, with one number changed so the two
    # lifetimes can be told apart.
    again = [line.replace("628 tokens", "629 tokens") for line in first[5:]]
    shift = 40 * 60 + 58
    restarted = [
        "launch 2026-11-30T16:00:00-05:00",
        *[
            f"{int((llr.relative_seconds(x) or 0) - shift) // 60}."
            f"{int((llr.relative_seconds(x) or 0) - shift) % 60:02d}{x[5:]}"
            for x in again
        ],
    ]
    both = first + restarted
    assert len(llr.split_segments(both)) == 2
    with pytest.raises(llr.LogError, match="2 server lifetimes"):
        llr.parse(both, START)
    one = llr.parse(both, START, segment=0)
    two = llr.parse(both, START, segment=1)
    assert one.segments == two.segments == 2
    assert [r.prompt_n for r in one.requests if r.task == 19138] == [628]
    assert [r.prompt_n for r in two.requests if r.task == 19138] == [629]
    with pytest.raises(llr.LogError, match="no segment 2"):
        llr.parse(both, START, segment=2)


def test_a_step_backward_without_a_header_also_splits() -> None:
    assert len(llr.split_segments(lines() + lines())) == 2


def test_a_window_with_no_matching_task_is_empty() -> None:
    out = llr.summarize(parsed(), llr.Window(START + 2500, START + 2560), 1.0)
    assert out["requests"] == 0
    assert out["generated_tokens"] == 0
    assert out["decode_ms"] == 0


def test_a_window_outside_the_log_span_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        llr.summarize(parsed(), llr.Window(START, START + 60), 1.0)
    assert "WARNING window" in caplog.text
    assert "outside the log's span" in caplog.text


def test_a_window_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(ValueError, match="ends before it starts"):
        llr.Window(10.0, 5.0)


def test_a_log_with_no_task_yields_no_requests() -> None:
    log = llr.parse(["0.00.310.832 W some unrelated warning", "no timestamp"], START)
    assert log.requests == []


def test_a_task_line_with_no_launch_warns(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        log = parsed(lines()[2:])  # the launch of 19024 is cut off
    assert [r.task for r in log.requests] == FIVE
    assert "WARNING task 19024 has lines but no launch" in caplog.text


def test_a_task_cut_by_the_window_edge_is_straddling_not_summed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = parsed()
    third = next(r for r in log.requests if r.task == 19207)
    assert third.end is not None
    win = llr.Window(ROLLOUT.start, (third.start + third.end) / 2, "cut")
    with caplog.at_level(logging.WARNING):
        out = llr.summarize(log, win, slack=0.0)
    assert out["requests"] == 2
    assert out["straddling"] == 1
    assert out["generated_tokens"] == 34 + 29
    assert "straddling" in caplog.text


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
        out = llr.summarize(parsed(broken), ROLLOUT, slack=1.0)
    assert out["requests"] == 4
    assert out["unfinished_tasks"] == [19138]
    assert "WARNING unparseable timing line for task 19138" in caplog.text


def test_relative_seconds_rejects_a_line_without_the_prefix() -> None:
    assert llr.relative_seconds("I slot launch_slot_: id 0 | task 5 |") is None
    assert llr.relative_seconds("1.02.003.004 I x") == pytest.approx(62.003004)


def test_cli_writes_json_to_out_and_keeps_warnings_apart(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    wfile = tmp_path / "w.jsonl"
    wfile.write_text(
        json.dumps({"start": ROLLOUT.start, "end": ROLLOUT.end, "label": "t1"})
        + "\n\n"
        + json.dumps({"start": START + 2500, "end": START + 2501})
        + "\n"
    )
    out = tmp_path / "out.jsonl"
    with caplog.at_level(logging.INFO):
        rc = llr.main(
            [
                str(FIXTURE),
                "--start-epoch",
                str(START),
                "--windows",
                str(wfile),
                "--out",
                str(out),
            ]
        )
    assert rc == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["label"], r["requests"]) for r in rows] == [("t1", 5), (None, 0)]
    assert all(
        r.getMessage().startswith("WARNING")
        for r in caplog.records
        if r.levelno >= logging.WARNING
    )


def test_cli_refuses_a_two_lifetime_log_without_segment(tmp_path: pathlib.Path) -> None:
    log = tmp_path / "two.log"
    log.write_text("\n".join(lines() + lines()) + "\n")
    argv = [
        str(log),
        "--start-epoch",
        str(START),
        "--window",
        str(ROLLOUT.start),
        str(ROLLOUT.end),
    ]
    assert llr.main(argv) == 1
    assert llr.main([*argv, "--segment", "1"]) == 0


def test_cli_exits_non_zero_on_a_log_with_no_launch(tmp_path: pathlib.Path) -> None:
    log = tmp_path / "empty.log"
    log.write_text("0.00.310.832 W nothing here\n")
    assert llr.main([str(log), "--start-epoch", "0", "--window", "0", "1"]) == 1


def test_cli_refuses_a_backward_window(tmp_path: pathlib.Path) -> None:
    wfile = tmp_path / "w.jsonl"
    wfile.write_text(json.dumps({"start": 5, "end": 1}) + "\n")
    assert (
        llr.main([str(FIXTURE), "--start-epoch", str(START), "--windows", str(wfile)])
        == 2
    )


def test_a_windows_line_without_end_is_refused(tmp_path: pathlib.Path) -> None:
    wfile = tmp_path / "w.jsonl"
    wfile.write_text(json.dumps({"start": 1.0}) + "\n")
    with pytest.raises(ValueError, match="needs start and end"):
        llr.read_windows(wfile)


def test_no_window_is_a_usage_error() -> None:
    with pytest.raises(SystemExit):
        llr.main([str(FIXTURE), "--start-epoch", str(START)])


def test_process_start_epoch_of_this_process_is_recent() -> None:
    import os
    import time

    started = llr.process_start_epoch(os.getpid())
    assert time.time() - 3600 < started <= time.time()
