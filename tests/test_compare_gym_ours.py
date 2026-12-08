"""Tests for the #1599 head-to-head driver and summary.

The result rows are cut from real rows (tests/fixtures/compare_gym_ours), and
the engine log is the real llama-server excerpt the log parser is tested on.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import pathlib
import shutil
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_gym_ours as cmp
import llama_log_requests as llr

FX = ROOT / "tests" / "fixtures" / "compare_gym_ours"
LOG = ROOT / "tests" / "fixtures" / "logs" / "llama-server-cancel-and-five.log"
START = 1796066530.06
#: The window of the Gym rollout whose five requests the log excerpt holds.
WINDOW = (1796068988.5388718, 1796069004.2443838)


def rows(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (FX / name).read_text().splitlines()]


def gym_pass() -> dict[str, Any]:
    return rows("gym-rollouts.jsonl")[0]


def gym_timeout() -> dict[str, Any]:
    return rows("gym-rollouts.jsonl")[1]


# --- the plan ---------------------------------------------------------------


def test_plan_covers_every_trial_once_and_alternates_the_first_arm() -> None:
    tasks = [f"t{i}" for i in range(17)]
    p = cmp.plan(tasks, rounds=3, seed=1599)
    assert len(p) == 17 * 2 * 3
    assert len({t.key for t in p}) == len(p)
    for r in (1, 2, 3):
        firsts = [t.arm for t in p if t.round == r and t.first]
        assert firsts[0::2] == [firsts[0]] * len(firsts[0::2])
        assert all(a != b for a, b in itertools.pairwise(firsts))
    # Each round flips the arm that opens it.
    assert [next(t.arm for t in p if t.round == r and t.first) for r in (1, 2, 3)] == [
        "gym",
        "ours",
        "gym",
    ]


def test_plan_is_reproducible_from_the_seed_and_shuffles_per_round() -> None:
    tasks = [f"t{i}" for i in range(17)]
    assert cmp.plan(tasks, 3, 7) == cmp.plan(list(reversed(tasks)), 3, 7)
    r1 = [t.task for t in cmp.plan(tasks, 3, 7) if t.round == 1 and t.first]
    r2 = [t.task for t in cmp.plan(tasks, 3, 7) if t.round == 2 and t.first]
    assert sorted(r1) == sorted(r2) == sorted(tasks)
    assert r1 != r2


# --- the timeout rule and scoring -------------------------------------------


def test_a_completed_gym_pass_scores_1() -> None:
    s = cmp.score("gym", gym_pass())
    assert (s["passed"], s["raw"], s["note"]) == (True, 1.0, None)


def test_status_incomplete_alone_scores_0_even_with_reward_1() -> None:
    row = gym_pass()
    row["response"]["status"] = "incomplete"
    s = cmp.score("gym", row)
    assert (s["passed"], s["raw"]) == (False, 1.0)
    assert s["note"] == "status incomplete"


def test_error_type_timeout_alone_scores_0() -> None:
    row = gym_pass()
    row["ng_trajectory"]["invocations"][0]["error_type"] = "timeout"
    s = cmp.score("gym", row)
    assert (s["passed"], s["note"]) == (False, "error_type timeout")


def test_agent_time_at_the_limit_alone_scores_0() -> None:
    row = gym_pass()
    row["ng_trajectory"]["invocations"][0]["duration_ms"] = 900_000.0  # limit 900.0
    s = cmp.score("gym", row)
    assert (s["passed"], s["note"]) == (False, "agent time reached the timeout")
    row["ng_trajectory"]["invocations"][0]["duration_ms"] = 899_999.0
    assert cmp.score("gym", row)["passed"] is True


def test_the_real_timeout_row_shows_two_signs() -> None:
    assert cmp.gym_timed_out(gym_timeout()) == [
        "status incomplete",
        "error_type timeout",
    ]


def test_a_non_timeout_fail_is_a_plain_fail() -> None:
    row = gym_pass()
    row["reward"] = 0.0
    s = cmp.score("gym", row)
    assert (s["passed"], s["raw"], s["note"]) == (False, 0.0, None)


def test_a_gym_row_with_no_status_is_unscored() -> None:
    row = gym_pass()
    del row["response"]["status"]
    s = cmp.score("gym", row)
    assert s["passed"] is None
    assert s["note"] == "Gym row has no response status"


def test_gym_hidden_share_comes_from_reward_json() -> None:
    row = gym_pass()
    row["verifier_rewards"] = {"reward": 1, "hidden_passed": 7, "hidden_total": 8}
    assert cmp.score("gym", row)["hidden"] == (7, 8)


def test_our_rows_score_by_passed_and_count_hidden_tests() -> None:
    plain, hard = rows("ours-results.jsonl")
    assert cmp.score("ours", plain) == {
        "passed": True,
        "raw": True,
        "hidden": None,
        "note": None,
    }
    assert cmp.score("ours", hard)["hidden"] == (7, 8)


def test_a_missing_result_row_is_unscored() -> None:
    assert cmp.score("ours", None)["note"] == "result row missing"
    assert cmp.load_result(None) is None
    assert cmp.load_result({"path": "/nonexistent/results.jsonl", "line": 1}) is None


def test_load_result_reads_the_named_line(tmp_path: pathlib.Path) -> None:
    ledger = tmp_path / "results.jsonl"
    ledger.write_text((FX / "ours-results.jsonl").read_text())
    got = cmp.load_result({"path": str(ledger), "line": 2})
    assert got is not None
    assert got["task"] == "replay-gmail-api-sources-hidden"
    assert cmp.load_result({"path": str(ledger), "line": 3}) is None


# --- the join and the report ------------------------------------------------


def trial(
    arm: str, start: float, end: float, result: dict[str, Any] | None
) -> dict[str, Any]:
    return {"arm": arm, "task": "t", "round": 1, "order": 0, "arm_first": arm == "gym",
            "seed": 1, "start": start, "end": end, "exit": 0, "result": result}  # fmt: skip


def test_join_takes_engine_totals_from_the_window(tmp_path: pathlib.Path) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(json.dumps(gym_pass()) + "\n")
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    (j,) = cmp.join(
        [trial("gym", *WINDOW, {"path": str(rollouts), "line": 1})], reqs, 1.0
    )
    assert j["engine"]["requests"] == 5
    assert j["engine"]["generated_tokens"] == 285
    assert j["model_s"] == pytest.approx((3275.87 + 11040.01) / 1000)
    assert j["wall_s"] == pytest.approx(WINDOW[1] - WINDOW[0])
    assert j["overhead_s"] == pytest.approx(j["wall_s"] - j["model_s"])
    assert j["score"]["passed"] is True


def test_a_window_with_no_requests_is_warned_and_has_zero_model_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    with caplog.at_level(logging.WARNING):
        (j,) = cmp.join([trial("ours", START, START + 30, None)], reqs, 1.0)
    assert (j["engine"]["requests"], j["model_s"]) == (0, 0)
    assert j["score"]["note"] == "result row missing"
    assert "no engine request in the window" in caplog.text


def test_report_cells_totals_and_pairs(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    timeout = gym_timeout()
    timeout["reward"] = 1.0  # a timed-out run the verifier passed: raw 1, scored 0
    rollouts.write_text(json.dumps(timeout) + "\n")
    ledger = tmp_path / "results.jsonl"
    ledger.write_text((FX / "ours-results.jsonl").read_text())
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    gym_wall = WINDOW[1] - WINDOW[0]
    # Our window follows Gym's, 5 s later, as the driver runs them.
    ours_start = WINDOW[1] + 5.0
    joined = cmp.join(
        [
            trial("gym", *WINDOW, {"path": str(rollouts), "line": 1}),
            trial(
                "ours", ours_start, ours_start + 25.0, {"path": str(ledger), "line": 1}
            ),
        ],
        reqs,
        1.0,
    )
    with caplog.at_level(logging.INFO):
        out = cmp.report(joined)
    g, o = out["cells"]["t|gym"], out["cells"]["t|ours"]
    assert (g["passes"], g["raw_passes"], o["passes"]) == (0, 1, 1)
    assert (g["scored"], o["scored"]) == (1, 1)
    assert g["wall_median"] == pytest.approx(gym_wall)
    assert o["wall_median"] == pytest.approx(25.0)
    # The five requests of the log excerpt are Gym's: 285 generated tokens.
    assert (g["requests_median"], g["generated_median"]) == (5, 285)
    assert o["requests_median"] == 0
    assert out["paired"] == [("t", pytest.approx(gym_wall), pytest.approx(25.0), -1)]
    assert out["totals"]["gym"]["wall_total"] == pytest.approx(gym_wall)
    assert (
        f"{100 * gym_wall / 25.0:.0f}% of the time: {gym_wall:.1f} s against 25.0 s"
        in caplog.text
    )
    assert caplog.text.count("PARITY ") == len(cmp.PARITY)


# --- timeouts that leave no ordinary result row ------------------------------

FAIL_FX = FX / "gym-failure-timeout"


def failure_trial(tmp_path: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The real r1-05 Gym trial, copied under tmp_path, and its failure row."""
    art = tmp_path / "art"
    shutil.copytree(FAIL_FX, art)
    t = json.loads((art / "trial.json").read_text())
    t["log"] = str(art / "driver.log")
    failure = cmp.gym_failure(t)
    assert failure is not None
    return t, failure


def test_our_real_timeout_row_scores_0_as_a_timeout() -> None:
    (row,) = rows("ours-timeout.jsonl")
    assert "passed" not in row
    sc = cmp.score("ours", row)
    assert sc["passed"] is False
    assert sc["note"] == "timeout (wall-clock)"


def test_the_real_gym_timeout_failure_scores_0_by_its_abort_signature(
    tmp_path: pathlib.Path,
) -> None:
    t, failure = failure_trial(tmp_path)
    assert t["result"] is None and t["exit"] == 75
    limit = cmp.gym_agent_timeout(t)
    assert limit == 1800.0
    sc = cmp.score_gym_failure(t, failure, startup_s=15.8, limit=limit)
    assert sc["passed"] is False
    info = sc["gym_failure"]
    assert info["class"] == "environment_server_failed"
    # The failure's own calls span 1688.5 s: the call Gym aborted is not in
    # them, so only the abort signature fires.
    assert info["agent_s"] == pytest.approx(1688.48, abs=0.01)
    assert info["agent_s_source"] == "failure timestamps"
    assert info["triggers"] == ["abort signature (MessageAbortedError)"]


def test_agent_time_at_the_limit_alone_scores_a_failure_0(
    tmp_path: pathlib.Path,
) -> None:
    t, failure = failure_trial(tmp_path)
    plain = {**failure, "_ng_failure_message": "502 Bad Gateway", "error": None,
             "_ng_failure_events": {}}  # fmt: skip
    sc = cmp.score_gym_failure(t, plain, startup_s=None, limit=1600.0)
    assert sc["passed"] is False
    assert sc["gym_failure"]["triggers"] == ["agent time 1688.5 s reached 1600 s"]


def test_with_no_timestamps_agent_time_is_the_window_less_start_up(
    tmp_path: pathlib.Path,
) -> None:
    t, _failure = failure_trial(tmp_path)
    bare = {"_ng_failure_class": "environment_server_failed",
            "_ng_failure_message": "502 Bad Gateway"}  # fmt: skip
    window = t["end"] - t["start"]  # 1817.8 s
    sc = cmp.score_gym_failure(t, bare, startup_s=15.0, limit=1800.0)
    assert sc["gym_failure"]["agent_s"] == pytest.approx(window - 15.0)
    assert sc["gym_failure"]["agent_s_source"].startswith("trial window less 15.0 s")
    assert sc["passed"] is False
    # More start-up puts the agent under the limit: unscored, not a fail.
    assert cmp.score_gym_failure(t, bare, 30.0, 1800.0)["passed"] is None


@pytest.mark.parametrize(
    "text",
    [
        "MessageAbortedError",
        "Step interrupted",
        '{"type": "aborted"}',
        '{\\"type\\": \\"aborted\\"}',
    ],
)
def test_each_part_of_the_abort_signature_fires(text: str) -> None:
    assert cmp.ABORT_SIGNATURE.search(text)


@pytest.mark.parametrize(
    "text", ["docker build aborted", "sandbox failed to start", "aborted"]
)
def test_a_bare_aborted_is_not_the_signature(text: str) -> None:
    assert not cmp.ABORT_SIGNATURE.search(text)


def test_a_non_timeout_gym_failure_stays_unscored_and_is_listed(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    t, failure = failure_trial(tmp_path)
    other = {**failure, "_ng_failure_class": "environment_sandbox_failed",
             "_ng_failure_message": "sandbox failed to start: image not found",
             "error": None, "_ng_failure_events": {}, "ng_trajectory": {}}  # fmt: skip
    art = pathlib.Path(t["log"]).parent / "gym-results" / "rollouts_failures.jsonl"
    art.write_text(json.dumps(other) + "\n")
    t["end"] = t["start"] + 40.0  # failed early: far from the limit
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    (j,) = cmp.join([t], reqs, 1.0)
    assert j["score"]["passed"] is None
    assert j["score"]["note"].startswith(
        "Gym failure, unscored: environment_sandbox_failed: sandbox failed"
    )
    with caplog.at_level(logging.INFO):
        out = cmp.report([j])
    assert (
        "GYM UNSCORED replay-gmail-api-sources-hidden r1: environment_sandbox_failed"
        in caplog.text
    )
    assert out["totals"]["gym"]["scored"] == 0


def test_join_scores_the_real_failure_0_and_gym_own_drops_it(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    t, _failure = failure_trial(tmp_path)
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(json.dumps(gym_pass()) + "\n")
    passed = {**trial("gym", *WINDOW, {"path": str(rollouts), "line": 1}),
              "task": "replay-gmail-api-sources-hidden", "round": 2}  # fmt: skip
    ledger = tmp_path / "results.jsonl"
    ledger.write_text((FX / "ours-timeout.jsonl").read_text())
    ours = {**trial("ours", t["start"] - 1900, t["start"] - 50, {"path": str(ledger), "line": 1}),
            "task": "mbox-quoting-both-halves"}  # fmt: skip
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    joined = cmp.join([ours, t, passed], reqs, 1.0)
    by = {(j["arm"], j["round"]): j for j in joined}
    assert by[("ours", 1)]["score"]["passed"] is False
    assert by[("gym", 1)]["score"]["passed"] is False
    assert by[("gym", 1)]["gym_own"] is None
    assert by[("gym", 2)]["gym_own"] == 1.0
    with caplog.at_level(logging.INFO):
        out = cmp.report(joined)
    assert out["totals"]["gym_own"] == {"passes": 1, "scored": 1, "dropped": 1}
    assert (out["totals"]["gym"]["passes"], out["totals"]["gym"]["scored"]) == (1, 2)
    assert (out["totals"]["ours"]["passes"], out["totals"]["ours"]["scored"]) == (0, 1)
    assert "GYM OWN: 1/1 pass" in caplog.text
    assert "here Gym scores 1/2" in caplog.text
    assert (
        "GYM TIMEOUT replay-gmail-api-sources-hidden r1: abort signature" in caplog.text
    )


# --- first prompts, tool lists, repetition ----------------------------------

LOOP_FX = FX / "gym-capture-loop"


def req(task: int, start: float, prompt: int, gen: int) -> llr.Request:
    """A finished request whose prompt, cache included, is `prompt` tokens."""
    return llr.Request(task, start, start + 1, 4, 1.0, gen, 1.0, prompt + gen - 1)


def test_first_prompts_skip_the_probes_and_the_title_request() -> None:
    # Our r1-00 window in the full run: three run.py probes, OpenCode's title
    # request, then the agent's first call (528 evaluated + 6,171 cached, as
    # its first step_finish says).
    log = llr.Log(
        requests=[req(1, 106.7, 58, 23), req(2, 107.9, 91, 81), req(3, 111.2, 90, 108),
                  req(4, 127.4, 499, 10), req(5, 128.2, 6699, 60), req(6, 131.9, 11578, 45)],
        first=100.0, last=200.0, segments=1,
    )  # fmt: skip
    got = cmp.first_prompts(log, {"start": 100.0, "end": 140.0}, 1.0)
    assert got == {"first": 58, "agent": 6699}


def test_first_prompts_of_gym_is_its_first_request() -> None:
    # Gym's r1-09: its capture's first usage.prompt_tokens is 3,226.
    (first,) = [json.loads(line) for line in
                (LOOP_FX / "capture" / "0-0.capture.jsonl").read_text().splitlines()[:1]]  # fmt: skip
    assert first["response"]["usage"]["prompt_tokens"] == 3226
    log = llr.Log(requests=[req(1, 116.3, 3226, 75), req(2, 122.4, 5019, 35)],
                  first=100.0, last=200.0, segments=1)  # fmt: skip
    assert cmp.first_prompts(log, {"start": 100.0, "end": 140.0}, 1.0) == {
        "first": 3226,
        "agent": 3226,
    }


def test_no_request_in_the_window_gives_none() -> None:
    log = llr.Log(requests=[], first=None, last=None, segments=1)
    assert cmp.first_prompts(log, {"start": 0.0, "end": 1.0}, 1.0) == {
        "first": None,
        "agent": None,
    }


def test_gym_tools_and_its_real_repetition_loop() -> None:
    capture = cmp.gym_capture({"result": {"capture": str(LOOP_FX / "capture")}})
    assert len(capture) == 121
    assert cmp.gym_tools(capture) == [
        "edit", "glob", "grep", "question", "read", "shell", "subagent", "write",
    ]  # fmt: skip
    calls = cmp.gym_calls(capture)
    # The last 8 calls alternate two shell calls: a run of 1 each, so the
    # loop shows in the repeat count, not the run length.
    assert calls[-1] == calls[-3] == calls[-5] == calls[-7] != calls[-2]
    assert cmp.repetition(calls) == {"calls": 121, "longest_run": 2, "repeats": 47}


def test_gym_capture_falls_back_to_the_dir_beside_the_driver_log(
    tmp_path: pathlib.Path,
) -> None:
    shutil.copytree(LOOP_FX, tmp_path / "art")
    trial_row = {"result": None, "log": str(tmp_path / "art" / "driver.log")}
    assert len(cmp.gym_capture(trial_row)) == 121
    assert cmp.gym_capture({"result": None, "log": str(tmp_path / "none" / "x")}) == []


def test_our_calls_from_the_client_stream_of_the_same_task(
    tmp_path: pathlib.Path,
) -> None:
    name = "ours-stream-parser-mbox-quoting.stdout.jsonl"
    shutil.copy(FX / name, tmp_path / name)
    result = {"client_log": f"/root/bench-logs/{name}"}
    stream = cmp.ours_stream(result, tmp_path)
    assert stream == tmp_path / name
    calls = cmp.ours_calls(stream)
    assert calls[0][0] == "read"
    assert cmp.repetition(calls) == {"calls": 16, "longest_run": 1, "repeats": 0}
    assert cmp.ours_stream(result, tmp_path / "missing") is None
    assert cmp.ours_stream({"client_log": None}, tmp_path) is None


def test_our_tool_list_from_the_smoke_proxy_capture() -> None:
    assert cmp.proxy_tools(FX / "ours-smoke-tools.jsonl") == [
        "edit", "glob", "grep", "question", "read", "shell", "skill", "subagent",
        "webfetch", "websearch", "write", "execute",
    ]  # fmt: skip


def test_canonical_args_match_a_json_string_and_a_dict() -> None:
    assert cmp.canonical_args('{"b": 1, "a": 2}') == cmp.canonical_args(
        {"a": 2, "b": 1}
    )
    assert cmp.canonical_args("not json") == "not json"


@pytest.mark.parametrize(
    ("calls", "want"),
    [
        ([], {"calls": 0, "longest_run": 0, "repeats": 0}),
        ([("a", "1")], {"calls": 1, "longest_run": 1, "repeats": 0}),
        ([("a", "1")] * 3 + [("b", "1")], {"calls": 4, "longest_run": 3, "repeats": 2}),
        (
            [("a", "1"), ("a", "2"), ("a", "1")],
            {"calls": 3, "longest_run": 1, "repeats": 1},
        ),
    ],
)
def test_repetition_counts_runs_and_repeats(
    calls: list[tuple[str, str]], want: dict[str, int]
) -> None:
    assert cmp.repetition(calls) == want


def test_report_prints_both_tool_lists_and_their_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def joined_row(
        arm: str, tools: list[str] | None, calls: dict[str, Any] | None
    ) -> dict[str, Any]:
        return {**trial(arm, 0.0, 10.0, None), "wall_s": 10.0, "model_s": 5.0,
                "overhead_s": 5.0, "engine": {"requests": 1, "prompt_tokens_incl_cache": 1,
                "generated_tokens": 1, "unfinished": 0, "unfinished_wall_ms": 0},
                "score": cmp.score(arm, None), "gym_own": None,
                "first_prompt": {"first": 58 if arm == "ours" else 3226,
                                 "agent": 6699 if arm == "ours" else 3226},
                "tools": tools, "calls": calls}  # fmt: skip

    gym_tools = ["edit", "read", "shell"]
    rows = [
        joined_row("gym", gym_tools, {"calls": 3, "longest_run": 1, "repeats": 1}),
        joined_row("ours", None, None),
    ]
    with caplog.at_level(logging.INFO):
        out = cmp.report(
            rows, (["shell", "read", "edit", "webfetch"], "from the smoke")
        )
    assert out["tools_ours"] == ["edit", "read", "shell", "webfetch"]
    assert out["first_prompt_ours"] == 6699 and out["first_prompt_gym"] == 3226
    assert "TOOLS only ours: webfetch; only gym: none" in caplog.text
    assert "TOOLS ours (from the smoke)" in caplog.text
    assert "REPEAT one-sided: only gym has a per-call record" in caplog.text


# --- disturbed trials -------------------------------------------------------

#: The run's own notes file, as written to the full run's DISTURBED.txt.
NOTES = """# Trials whose timing a check on the engine host (the head) may have disturbed (#1599).
# One per line: TASK:ROUND:ARM=REASON. Pass with: summarize --disturbed-file DISTURBED.txt
replay-web-auth-hidden:1:gym=the full pytest suite ran on the head 2026-11-30T18:54:55-0500 to 18:57:54 (179.6 s)
replay-relative-dates-hidden:1:ours=pytest -m fast ran on the head 2026-11-30T20:37:20-0500 to 20:37:28 (7.8 s)
"""


def test_the_notes_file_parses_to_two_marks(tmp_path: pathlib.Path) -> None:
    notes = tmp_path / "DISTURBED.txt"
    notes.write_text(NOTES)
    marks = cmp.read_disturbances(notes)
    assert [m[0] for m in marks] == [
        ("replay-web-auth-hidden", 1, "gym"),
        ("replay-relative-dates-hidden", 1, "ours"),
    ]
    assert marks[1][1].endswith("20:37:28 (7.8 s)")


@pytest.mark.parametrize(
    "text",
    [
        "t:1:gym",  # no reason
        "t:1:gym=",  # an empty reason
        "t:1=why",  # no arm
        "t:one:gym=why",  # round not a number
        "t:1:both=why",  # not an arm
        ":1:gym=why",  # no task
    ],
)
def test_a_malformed_disturbed_value_is_refused(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cmp.disturbance(text)


def joined_trial(
    arm: str, task: str, rnd: int, wall: float, passed: bool
) -> dict[str, Any]:
    return {**trial(arm, 0.0, wall, None), "task": task, "round": rnd, "wall_s": wall,
            "model_s": wall / 2, "overhead_s": wall / 2,
            "engine": {"requests": 1, "prompt_tokens_incl_cache": 1, "generated_tokens": 1,
                       "unfinished": 0, "unfinished_wall_ms": 0},
            "score": {"passed": passed, "raw": passed, "hidden": None, "note": None},
            "gym_own": None, "first_prompt": {"first": None, "agent": None},
            "tools": None, "calls": None}  # fmt: skip


def test_report_prints_totals_and_pairs_with_and_without_the_disturbed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    joined = [
        joined_trial("ours", "a", 1, 100.0, True),
        joined_trial("gym", "a", 1, 50.0, True),
        joined_trial("ours", "b", 1, 200.0, True),
        joined_trial("gym", "b", 1, 1800.0, False),
    ]
    marks = [cmp.disturbance("b:1:gym=pytest ran on the head")]
    assert cmp.mark_disturbed(joined, marks) == []
    assert joined[3]["disturbed"] == "pytest ran on the head"
    assert "disturbed" not in joined[2]
    with caplog.at_level(logging.INFO):
        out = cmp.report(joined)
    assert out["totals"]["gym"]["wall_total"] == 1850.0
    assert out["totals_undisturbed"]["gym"]["wall_total"] == 50.0
    assert out["totals_undisturbed"]["ours"]["wall_total"] == 300.0
    assert [p[0] for p in out["paired"]] == ["a", "b"]
    assert [p[0] for p in out["paired_undisturbed"]] == ["a"]
    assert "TOTAL (all trials) gym: 1/2 pass" in caplog.text
    assert "TOTAL (without 1 disturbed) gym: 1/1 pass" in caplog.text
    assert "PAIRED (without 1 disturbed) over 1 task(s)" in caplog.text


def test_with_nothing_disturbed_the_totals_print_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    joined = [
        joined_trial("ours", "a", 1, 100.0, True),
        joined_trial("gym", "a", 1, 50.0, True),
    ]
    with caplog.at_level(logging.INFO):
        out = cmp.report(joined)
    assert out["totals_undisturbed"] is None and out["paired_undisturbed"] is None
    assert "without" not in caplog.text.replace("without bwrap", "")


def test_summarize_marks_rows_and_refuses_a_mark_that_names_no_trial(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    trials = tmp_path / "t.jsonl"
    trials.write_text(json.dumps(trial("ours", *WINDOW, None)) + "\n")
    out = tmp_path / "s.json"
    argv = ["summarize", "--trials", str(trials), "--llama-log", str(LOG),
            "--start-epoch", str(START), "--json", str(out)]  # fmt: skip
    with caplog.at_level(logging.INFO):
        assert cmp.main([*argv, "--disturbed", "t:1:ours=a check ran"]) == 0
    assert json.loads(out.read_text())["trials"][0]["disturbed"] == "a check ran"
    assert "DISTURBED t r1 ours: a check ran" in caplog.text
    # A typo in the task, round or arm must not leave the trial in the clean totals.
    assert cmp.main([*argv, "--disturbed", "t:2:ours=a check ran"]) == 2
    notes = tmp_path / "DISTURBED.txt"
    notes.write_text(NOTES)
    assert cmp.main([*argv, "--disturbed-file", str(notes)]) == 2


def test_pairs_match_by_task_and_round_and_drop_only_unmatched_rows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The full run's shape: replay-defang-hidden has pairs in r1 and r2 and a
    # lone Gym r3; replay-span-web-ui has a pair in r2 and a lone Gym r1 (our
    # r1 was lost). Each task keeps its complete pairs.
    joined = [
        joined_trial("ours", "defang", 1, 700.0, True),
        joined_trial("gym", "defang", 1, 1800.0, False),
        joined_trial("ours", "defang", 2, 1400.0, True),
        joined_trial("gym", "defang", 2, 900.0, True),
        joined_trial("gym", "defang", 3, 1800.0, False),
        joined_trial("gym", "span", 1, 1800.0, False),
        joined_trial("ours", "span", 2, 1825.0, False),
        joined_trial("gym", "span", 2, 1817.0, False),
    ]
    with caplog.at_level(logging.INFO):
        _totals, paired = cmp.totals_and_pairs(joined, "all trials")
    by = {p[0]: p for p in paired}
    assert sorted(by) == ["defang", "span"]
    # defang: Gym median of r1 and r2 only (1800, 900), not of r3 too.
    assert by["defang"][1:] == (1350.0, 1050.0, -1)  # passes: Gym 1, ours 2
    assert by["span"][1:] == (1817.0, 1825.0, 0)
    assert "unpaired: defang r3 gym; span r1 gym" in caplog.text


def test_dropping_a_disturbed_trial_drops_only_its_own_pair(
    caplog: pytest.LogCaptureFixture,
) -> None:
    joined = [
        joined_trial("ours", "a", 1, 100.0, True),
        joined_trial("gym", "a", 1, 50.0, True),
        joined_trial("ours", "a", 2, 120.0, True),
        joined_trial("gym", "a", 2, 70.0, True),
    ]
    assert cmp.mark_disturbed(joined, [cmp.disturbance("a:2:gym=a check ran")]) == []
    with caplog.at_level(logging.INFO):
        out = cmp.report(joined)
    # Without the disturbed r2 Gym row, round 2 has no pair; round 1 still does.
    assert out["paired_undisturbed"] == [("a", 50.0, 100.0, 0)]
    assert "unpaired: a r2 ours" in caplog.text


# --- scoring through the harness's own verdict (M1) and timeouts' hidden counts (H1)


def test_our_pass_that_touched_the_tests_scores_0() -> None:
    row = {**rows("ours-results.jsonl")[0], "passed": True, "touched_tests": True}
    sc = cmp.score("ours", row)
    assert sc["passed"] is False
    assert "verdict" in sc["note"]


def test_our_excluded_row_is_unscored_with_its_reason() -> None:
    row = {**rows("ours-results.jsonl")[0], "passed": False, "excluded": True,
           "exclusion_reason": "client killed at the memory cap"}  # fmt: skip
    sc = cmp.score("ours", row)
    assert sc["passed"] is None
    assert sc["note"] == "excluded: client killed at the memory cap"


def test_our_timeout_drops_its_hidden_counts() -> None:
    (row,) = rows("ours-timeout.jsonl")
    row = {**row, "hidden": {"counts": {"passed": 3, "failed": 5}}}
    sc = cmp.score("ours", row)
    assert (sc["passed"], sc["hidden"]) == (False, None)


def test_a_gym_rollout_timeout_drops_its_hidden_counts() -> None:
    timeout = {**gym_timeout(), "reward": 1.0,
               "verifier_rewards": {"hidden_passed": 6, "hidden_total": 10}}  # fmt: skip
    sc = cmp.score("gym", timeout)
    assert sc["passed"] is False
    assert sc["hidden"] is None
    passed = {
        **gym_pass(),
        "verifier_rewards": {"hidden_passed": 6, "hidden_total": 10},
    }
    assert cmp.score("gym", passed)["hidden"] == (6, 10)


# --- artifacts never mix (M2) ---------------------------------------------------


def test_a_gym_trial_refuses_a_leftover_results_dir(tmp_path: pathlib.Path) -> None:
    s, _trials = setup(tmp_path)
    leftover = s.gym_dir / "results" / "harbor" / s.out.name
    leftover.mkdir(parents=True)
    calls: list[list[str]] = []

    def runner(argv: list[str], *_a: Any) -> int:
        calls.append(argv)
        return 0

    with pytest.raises(cmp.ArtifactClash, match="already exists"):
        cmp.run_trial(s, cmp.Trial(1, 0, "a", "gym", True), 3, runner=runner)
    assert calls == []


def test_a_rerun_into_an_existing_artifact_dir_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    s, _trials = setup(tmp_path)
    t = cmp.Trial(1, 0, "a", "gym", True)
    _calls, runner = fake_runner(s)
    cmp.run_trial(s, t, 3, runner=runner)  # the first run moves its results in
    calls2, runner2 = fake_runner(s)
    with pytest.raises(cmp.ArtifactClash, match="gym-results"):
        cmp.run_trial(s, t, 3, runner=runner2)
    assert calls2 == []


def test_run_stops_on_an_artifact_clash_and_records_nothing(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    s, trials = setup(tmp_path)
    (s.gym_dir / "results" / "harbor" / s.out.name).mkdir(parents=True)
    calls, runner = fake_runner(s)
    args = args_for(s, trials)
    args.task = ["a"]
    with caplog.at_level(logging.ERROR):
        assert cmp.run(args, runner=runner, probe=lambda _b: True) == 1
    assert "REFUSED" in caplog.text
    # The plan may put either arm first; no Gym trial ran, and no Gym row exists.
    assert not any("--only-tasks" in c for c in calls)
    assert all(r["arm"] == "ours" for r in cmp.read_rows(trials))


def test_a_restart_skips_a_recorded_row_whose_result_is_null(
    tmp_path: pathlib.Path,
) -> None:
    s, trials = setup(tmp_path)
    lost = {"arm": "gym", "task": "a", "round": 1, "order": 0, "arm_first": True,
            "seed": 3, "start": 0.0, "end": 1.0, "exit": 1, "result": None, "log": "x"}  # fmt: skip
    cmp.append_row(trials, lost)
    calls, runner = fake_runner(s)
    assert cmp.run(args_for(s, trials), runner=runner, probe=lambda _b: True) == 0
    # The null-result row counts as done: a rerun needs the row moved aside.
    assert len(calls) == 3
    assert ("a", "gym") not in {
        (c[c.index("--only-tasks") + 1], "gym") for c in calls if "--only-tasks" in c
    }


def test_load_result_matches_the_gym_row_by_task_id(tmp_path: pathlib.Path) -> None:
    f = tmp_path / "rollouts.jsonl"
    other = {**gym_pass(), "_ng_task_id": {"task_id": "b"}}
    mine = {**gym_pass(), "_ng_task_id": {"task_id": "a"}}
    f.write_text(json.dumps(other) + "\n" + json.dumps(mine) + "\n")
    assert cmp.load_result({"path": str(f), "line": 1}, task="a") == mine
    assert cmp.load_result({"path": str(f), "line": 1}, task="c") is None
    # A row with no task id (the older fixtures) is taken by its line.
    plain = tmp_path / "plain.jsonl"
    plain.write_text(json.dumps(gym_pass()) + "\n")
    assert cmp.load_result({"path": str(plain), "line": 1}, task="a") == gym_pass()


# --- notes, duplicates, the abort rule, windows, provenance (L3-L6) -----------


def summarize_argv(trials: pathlib.Path, out: pathlib.Path) -> list[str]:
    return ["summarize", "--trials", str(trials), "--llama-log", str(LOG),
            "--start-epoch", str(START), "--json", str(out)]  # fmt: skip


def test_a_malformed_notes_line_exits_2_without_a_traceback(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    trials = tmp_path / "t.jsonl"
    trials.write_text(json.dumps(trial("ours", *WINDOW, None)) + "\n")
    notes = tmp_path / "DISTURBED.txt"
    notes.write_text("# fine\nt:1:ours=ok\nt:one:gym=bad round\n")
    with caplog.at_level(logging.ERROR):
        rc = cmp.main([*summarize_argv(trials, tmp_path / "s.json"),
                       "--disturbed-file", str(notes)])  # fmt: skip
    assert rc == 2
    assert "DISTURBED.txt line 3" in caplog.text
    assert "Traceback" not in caplog.text


def test_duplicate_trial_keys_are_refused(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    trials = tmp_path / "t.jsonl"
    row = json.dumps(trial("ours", *WINDOW, None))
    trials.write_text(row + "\n" + row + "\n")
    with caplog.at_level(logging.ERROR):
        assert cmp.main(summarize_argv(trials, tmp_path / "s.json")) == 2
    assert "t r1 ours" in caplog.text


def test_the_abort_signature_alone_needs_the_wall_to_reach_the_limit(
    tmp_path: pathlib.Path,
) -> None:
    t, failure = failure_trial(tmp_path)
    short = {**t, "end": t["start"] + 600.0}
    sc = cmp.score_gym_failure(short, failure, startup_s=15.8, limit=1800.0)
    assert sc["passed"] is None
    assert "600.0 s" in sc["note"] and "1800 s" in sc["note"]
    # The real row: 1,817.8 s of wall, over the limit, scores 0.
    assert cmp.score_gym_failure(t, failure, 15.8, 1800.0)["passed"] is False


def test_adjacent_windows_never_count_one_request_twice() -> None:
    # The full run's tightest gap between trials: 0.013 s.
    a_end, b_start = 100.0, 100.013
    # Starts in the gap, nearer B, and ends 0.5 s later: inside A's old 1 s
    # slack and inside B, so the old code counted it in both windows.
    near_b = llr.Request(7, b_start - 0.002, b_start + 0.498, 4, 1.0, 10, 1.0, 909)
    log = llr.Log(requests=[req(1, 50.0, 500, 10), near_b, req(9, 120.0, 800, 10)],
                  first=0.0, last=300.0, segments=1)  # fmt: skip
    rows_ = [{**trial("gym", 40.0, a_end, None), "task": "x"},
             {**trial("ours", b_start, 150.0, None), "task": "y"}]  # fmt: skip
    joined = cmp.join(rows_, log, 1.0)
    assert [j["engine"]["requests"] for j in joined] == [1, 2]
    assert joined[0]["slack_s"] == pytest.approx(0.0065)
    assert joined[1]["slack_s"] == pytest.approx(0.0065)


def test_overlapping_windows_are_warned_and_get_no_slack(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = llr.Log(requests=[req(1, 50.0, 500, 10)], first=0.0, last=300.0, segments=1)
    rows_ = [trial("gym", 40.0, 100.0, None), trial("ours", 99.0, 150.0, None)]
    with caplog.at_level(logging.WARNING):
        joined = cmp.join(rows_, log, 1.0)
    assert [j["slack_s"] for j in joined] == [0.0, 0.0]
    assert "overlap" in caplog.text


def test_the_json_records_t0_slack_and_segment(tmp_path: pathlib.Path) -> None:
    trials = tmp_path / "t.jsonl"
    trials.write_text(json.dumps(trial("ours", *WINDOW, None)) + "\n")
    out = tmp_path / "s.json"
    assert cmp.main([*summarize_argv(trials, out), "--slack", "0.5"]) == 0
    got = json.loads(out.read_text())["provenance"]
    assert got == {"t0": START, "slack": 0.5, "segment": None,
                   "llama_log": str(LOG)}  # fmt: skip


def test_parity_notes_name_gyms_output_limit_and_count_failure_timeouts() -> None:
    text = " ".join(cmp.PARITY)
    assert "max_completion_tokens 131,072" in text
    assert "Gym sends no max_tokens" not in text
    assert "failure-row timeout counts, as 0" in text


# --- what the decision needs (H1-H3) -------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "p"),
    [
        (4, 1, 0.375),
        (0, 0, 1.0),
        (5, 0, 0.0625),
        (3, 3, 1.0),
        (2, 1, 1.0),
        (10, 0, 2 / 1024),
    ],
)
def test_sign_test_p_is_exact_and_two_sided(a: int, b: int, p: float) -> None:
    assert cmp.sign_test_p(a, b) == pytest.approx(p)
    assert cmp.sign_test_p(b, a) == pytest.approx(p)


def test_percentile_interpolates_between_ranks() -> None:
    xs = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert cmp.percentile(xs, 0.5) == 300.0
    assert cmp.percentile(xs, 0.9) == pytest.approx(460.0)
    assert cmp.percentile([7.0], 0.9) == 7.0
    assert cmp.percentile([], 0.9) is None


def decided_trial(arm: str, task: str, rnd: int, passed: bool, hidden: tuple[int, int] | None,
                  wall: float, *, has_hidden: bool = False,
                  ttft: list[float] | None = None) -> dict[str, Any]:  # fmt: skip
    t = joined_trial(arm, task, rnd, wall, passed)
    t["score"] = {
        **t["score"],
        "hidden": hidden,
        "has_hidden": has_hidden or hidden is not None,
    }
    t["cancelled_s"] = 0.0
    t["ttft_ms"] = ttft
    return t


def test_decision_counts_pairs_rounds_discordance_hidden_time_and_ttft(
    caplog: pytest.LogCaptureFixture,
) -> None:
    j = [
        # h1 r1: both pass, both with counts (the only "both finished" pair).
        decided_trial("ours", "h1", 1, True, (8, 10), 100.0),
        decided_trial("gym", "h1", 1, True, (6, 10), 50.0, ttft=[100.0, 200.0]),
        # h1 r2: ours passes; Gym times out with no counts.
        decided_trial("ours", "h1", 2, True, (9, 10), 300.0),
        decided_trial("gym", "h1", 2, False, None, 1800.0, has_hidden=True),
        # h2 r1: both time out; no trial ever reported h2's suite size.
        decided_trial("ours", "h2", 1, False, None, 1800.0, has_hidden=True),
        decided_trial("gym", "h2", 1, False, None, 1800.0, has_hidden=True),
        # p: no held-out tests; one discordant pair each way.
        decided_trial("ours", "p", 1, False, None, 80.0),
        decided_trial("gym", "p", 1, True, None, 60.0, ttft=[300.0, 400.0, 500.0]),
        decided_trial("ours", "p", 2, True, None, 70.0),
        decided_trial("gym", "p", 2, False, None, 90.0),
        # A lone Gym round: no pair, but it counts in its round.
        decided_trial("gym", "h1", 3, False, None, 1800.0, has_hidden=True),
    ]
    with caplog.at_level(logging.INFO):
        d = cmp.decision(j, "all trials", cmp.hidden_sizes(j))
    assert d["pairs"] == 5
    assert d["paired_passes"] == {"ours": 3, "gym": 2}
    assert d["per_round"] == {"ours": {"1": (1, 3), "2": (2, 2)},
                              "gym": {"1": (2, 3), "2": (0, 2), "3": (0, 1)}}  # fmt: skip
    assert d["discordant"]["ours_only"] == ["h1 r2", "p r2"]
    assert d["discordant"]["gym_only"] == ["p r1"]
    assert d["discordant"]["sign_test_p"] == pytest.approx(1.0)
    # 3/5 at 95%: Wilson 23.1%-88.2%, worked by hand from z = 1.96.
    lo, hi = d["wilson"]["ours"]
    assert (lo, hi) == (
        pytest.approx(0.2307, abs=1e-3),
        pytest.approx(0.8824, abs=1e-3),
    )
    assert d["hidden_both_finished"] == {"pairs": 1, "ours": (8, 10), "gym": (6, 10)}
    # Arm-level totals: only trials that finished with counts add to them.
    assert cmp.cell([t for t in j if t["arm"] == "ours"])["hidden"] == (17, 20)
    assert cmp.cell([t for t in j if t["arm"] == "gym"])["hidden"] == (6, 10)
    hb = d["hidden_timeouts_as_zero"]
    assert (hb["pairs"], hb["ours"], hb["gym"], hb["unsized"]) == (
        2,
        (17, 20),
        (6, 20),
        ["h2"],
    )
    bp = d["both_passed_time"]
    assert bp["pairs"] == 1
    assert bp["wall_s"] == {"gym": 50.0, "ours": 100.0}
    assert d["ttft_ms"]["gym"] == {
        "median": 300.0,
        "p90": pytest.approx(460.0),
        "calls": 5,
    }
    assert d["ttft_ms"]["ours"] is None
    text = caplog.text
    assert "ours 3/5 = 60.0% (95% Wilson 23.1%-88.2%)" in text
    assert "passes per round: ours r1 1/3, r2 2/2; gym r1 2/3, r2 0/2, r3 0/1" in text
    assert "HIDDEN (all trials) (a) both finished, 1 pairs: ours 8/10; Gym 6/10" in text
    assert "ours 17/20; Gym 6/20; dropped, no suite size seen: h2" in text
    assert (
        "TIME (all trials) both passed, 1 pairs: wall Gym took 50% of the time: 50.0 s against 100.0 s"
        in text
    )
    assert "ours not recorded" in text


def test_decision_reads_ours_client_ttft_fields_when_present(
    caplog: pytest.LogCaptureFixture,
) -> None:
    t1 = decided_trial("ours", "h1", 1, True, None, 100.0)
    t1["client_ttft"] = {"median": 120.0, "p90": 300.0, "calls": 5}
    t2 = decided_trial("ours", "h1", 2, True, None, 110.0)
    t2["client_ttft"] = {"median": 180.0, "p90": 400.0, "calls": 7}
    g1 = decided_trial("gym", "h1", 1, True, None, 90.0, ttft=[100.0, 200.0])
    with caplog.at_level(logging.INFO):
        d = cmp.decision([t1, t2, g1], "all trials", cmp.hidden_sizes([t1, t2, g1]))
    assert d["ttft_ms"]["ours"] == {"median": 150.0, "p90": 350.0, "calls": 12}
    assert "ours median 150.0 ms, p90 350.0 ms over 12 calls" in caplog.text


def test_join_reads_client_ttft_from_ours_result_file(tmp_path: pathlib.Path) -> None:
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    ours_res = tmp_path / "ours-result.json"
    ours_res.write_text(
        json.dumps(
            {
                "passed": True,
                "hidden": None,
                "client_ttft_ms_median": 210.5,
                "client_ttft_ms_p90": 480.2,
                "client_ttft_calls": 9,
            }
        )
    )
    rows = [trial("ours", *WINDOW, {"path": str(ours_res), "line": 1})]
    joined = cmp.join(rows, reqs, 1.0)
    assert joined[0]["client_ttft"] == {
        "median": 210.5,
        "p90": 480.2,
        "calls": 9,
    }


def test_join_marks_held_out_tasks_by_a_nonzero_gym_total(
    tmp_path: pathlib.Path,
) -> None:
    reqs = llr.parse(LOG.read_text().splitlines(), START)
    marks = []
    for total in (0.0, 10.0):
        f = tmp_path / f"r{int(total)}.jsonl"
        f.write_text(
            json.dumps({**gym_pass(), "verifier_rewards": {"hidden_total": total}})
            + "\n"
        )
        (j,) = cmp.join([trial("gym", *WINDOW, {"path": str(f), "line": 1})], reqs, 1.0)
        marks.append(j["score"]["has_hidden"])
    assert marks == [False, True]


def test_cancelled_time_is_its_own_column_not_overhead() -> None:
    # A finished call of 1 s and a cancelled one launched at 30 s with no release.
    cancelled = llr.Request(2, 30.0, None)
    log = llr.Log(
        requests=[req(1, 10.0, 500, 10), cancelled], first=0.0, last=500.0, segments=1
    )
    (j,) = cmp.join([trial("gym", 5.0, 40.0, None)], log, 1.0)
    # Held from 30 s to the window's end plus its slack: 11 s, not to the log's end.
    assert j["cancelled_s"] == pytest.approx(11.0)
    assert j["overhead_s"] == pytest.approx(35.0 - j["model_s"] - 11.0)


def test_pct_never_gives_a_share_alone() -> None:
    assert cmp.pct(50, 100) == "50% of the time: 50.0 s against 100.0 s"
    assert cmp.pct(5, 0) == "5.0 s against 0.0 s"


# --- the driver: restart, idle wait, result lookup --------------------------


def setup(tmp_path: pathlib.Path) -> tuple[cmp.Setup, pathlib.Path]:
    out = tmp_path / "export"
    for t in ("a", "b"):
        (out / t).mkdir(parents=True)
        (out / t / "task.toml").write_text("")
    (out / "notatask").mkdir()
    repo = tmp_path / "repo"
    (repo / "hardware" / "X").mkdir(parents=True)
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "X"}))
    gym = tmp_path / "gym"
    gym.mkdir()
    s = cmp.Setup(
        out,
        tmp_path / "art",
        repo,
        tmp_path / "home",
        facts,
        "10.0.0.1",
        gym,
        "http://h:1/v1",
    )
    return s, tmp_path / "trials.jsonl"


def fake_runner(s: cmp.Setup) -> tuple[list[list[str]], cmp.Runner]:
    calls: list[list[str]] = []

    def runner(
        argv: list[str], cwd: pathlib.Path, env: dict[str, str], log: pathlib.Path
    ) -> int:
        calls.append(argv)
        task = (
            argv[-1]
            if "client_container.py" in argv[3]
            else argv[argv.index("--only-tasks") + 1]
        )
        if "client_container.py" in argv[3]:
            with cmp.ours_results(s).open("a") as fh:
                fh.write(
                    json.dumps({"task": task, "backend": cmp.BACKEND, "passed": True})
                    + "\n"
                )
        else:
            d = s.gym_dir / "results" / "harbor" / s.out.name
            d.mkdir(parents=True)
            (d / "rollouts.jsonl").write_text(json.dumps(gym_pass()) + "\n")
        return 0

    return calls, runner


def args_for(s: cmp.Setup, trials: pathlib.Path) -> Any:
    import argparse

    return argparse.Namespace(
        out=s.out, artifacts=s.artifacts, ours_repo=s.ours_repo, ours_home=s.ours_home, facts=s.facts,
        server=s.server, model_url=s.model_url, gym_dir=s.gym_dir, rounds=1, seed=3, task=[],
        idle_deadline=0.0, trials=trials, stop_at=None, proxy_check=None,
    )  # fmt: skip


def test_run_records_each_trial_and_a_restart_skips_them(
    tmp_path: pathlib.Path,
) -> None:
    s, trials = setup(tmp_path)
    calls, runner = fake_runner(s)
    assert cmp.run(args_for(s, trials), runner=runner, probe=lambda _b: True) == 0
    recorded = cmp.read_rows(trials)
    assert len(recorded) == 4 == len(calls)
    assert {(r["task"], r["arm"]) for r in recorded} == {
        ("a", "ours"),
        ("a", "gym"),
        ("b", "ours"),
        ("b", "gym"),
    }
    assert all(r["result"] for r in recorded)
    ours_lines = sorted(r["result"]["line"] for r in recorded if r["arm"] == "ours")
    assert ours_lines == [1, 2]
    # A restart with one row lost runs exactly that trial again, once its old
    # artifacts are moved aside (M2 refuses to run over them).
    trials.write_text("\n".join(json.dumps(r) for r in recorded[:3]) + "\n")
    old = pathlib.Path(recorded[3]["log"]).parent / "gym-results"
    if old.exists():
        old.rename(old.with_name("gym-results.moved"))
    calls2, runner2 = fake_runner(s)
    assert cmp.run(args_for(s, trials), runner=runner2, probe=lambda _b: True) == 0
    assert len(calls2) == 1
    assert len(cmp.read_rows(trials)) == 4


def test_run_stops_when_the_server_stays_busy(tmp_path: pathlib.Path) -> None:
    s, trials = setup(tmp_path)
    calls, runner = fake_runner(s)
    assert cmp.run(args_for(s, trials), runner=runner, probe=lambda _b: False) == 1
    assert calls == []
    assert cmp.read_rows(trials) == []


# --- the driver: --stop-at and --proxy-check -----------------------------------

STOP = "2026-12-01T07:00:00-05:00"


def test_stop_at_parses_a_time_with_an_offset() -> None:
    when = cmp.stop_at(STOP)
    assert when.timestamp() == 1796126400.0  # 12:00 UTC


@pytest.mark.parametrize("text", ["2026-12-01T07:00:00", "2026-12-01", "7am"])
def test_stop_at_refuses_a_time_without_an_offset(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cmp.stop_at(text)


def test_the_cli_refuses_a_stop_at_without_an_offset(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        cmp.main(["run", "--out", "o", "--trials", "t", "--artifacts", "a",
                  "--ours-repo", "r", "--ours-home", "h", "--facts", "f",
                  "--gym-dir", "g", "--seed", "1", "--stop-at", "2026-12-01T07:00:00"])  # fmt: skip
    assert exc.value.code == 2
    assert "no UTC offset" in capsys.readouterr().err


def test_run_starts_no_trial_after_stop_at_and_lets_the_one_in_flight_finish(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    s, trials = setup(tmp_path)
    calls, inner = fake_runner(s)
    deadline = cmp.stop_at(STOP)
    now = [deadline.timestamp() - 60]

    def runner(
        argv: list[str], cwd: pathlib.Path, env: dict[str, str], log: pathlib.Path
    ) -> int:
        rc = inner(argv, cwd, env, log)
        now[0] = deadline.timestamp() + 600  # the first trial ends past the time
        return rc

    args = args_for(s, trials)
    args.stop_at = deadline
    with caplog.at_level(logging.INFO):
        assert (
            cmp.run(args, runner=runner, probe=lambda _b: True, clock=lambda: now[0])
            == 0
        )
    assert len(calls) == 1 == len(cmp.read_rows(trials))
    assert "stopped on time" in caplog.text
    assert "3 trial(s) not started" in caplog.text


def test_run_checks_the_clock_again_after_the_idle_wait(
    tmp_path: pathlib.Path,
) -> None:
    s, trials = setup(tmp_path)
    calls, runner = fake_runner(s)
    deadline = cmp.stop_at(STOP)
    now = [deadline.timestamp() - 1]

    def probe(_b: str) -> bool:
        now[0] = deadline.timestamp()  # exactly at the time: no new trial
        return True

    args = args_for(s, trials)
    args.stop_at = deadline
    assert cmp.run(args, runner=runner, probe=probe, clock=lambda: now[0]) == 0
    assert calls == []


def write_first(d: pathlib.Path, ours: bytes, gym: bytes) -> pathlib.Path:
    d.mkdir(exist_ok=True)
    (d / "ours-first-user.txt").write_bytes(ours)
    (d / "gym-first-user.txt").write_bytes(gym)
    return d


def test_proxy_check_passes_same_bytes_apart_from_a_trailing_newline(
    tmp_path: pathlib.Path,
) -> None:
    d = write_first(tmp_path / "chk", b"Implement it.", b"Implement it.\n")
    assert cmp.first_messages_differ(d) is None
    s, trials = setup(tmp_path)
    calls, runner = fake_runner(s)
    args = args_for(s, trials)
    args.proxy_check = d
    assert cmp.run(args, runner=runner, probe=lambda _b: True) == 0
    assert len(calls) == 4


@pytest.mark.parametrize(
    ("ours", "gym"),
    [
        # The real #1599 case: Gym's instruction.md wrapped the prompt in quotes.
        (b"Implement it.", b'"Implement it."'),
        (b"Implement it.", b"Implement it. "),
        (b"Implement it.\n", b"Implement it.\n\n"),
        (b"Implement it.", b""),
    ],
)
def test_proxy_check_refuses_any_other_difference(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    ours: bytes,
    gym: bytes,
) -> None:
    d = write_first(tmp_path / "chk", ours, gym)
    s, trials = setup(tmp_path)
    calls, runner = fake_runner(s)
    args = args_for(s, trials)
    args.proxy_check = d
    assert cmp.run(args, runner=runner, probe=lambda _b: True) == 1
    assert calls == []
    assert not trials.exists()
    assert "REFUSED" in caplog.text


def test_proxy_check_refuses_a_missing_file(tmp_path: pathlib.Path) -> None:
    d = tmp_path / "chk"
    d.mkdir()
    (d / "gym-first-user.txt").write_text("x")
    why = cmp.first_messages_differ(d)
    assert why is not None
    assert "ours-first-user.txt is missing" in why


def test_a_trial_that_writes_no_result_is_recorded_as_missing(
    tmp_path: pathlib.Path,
) -> None:
    s, _trials = setup(tmp_path)
    row = cmp.run_trial(s, cmp.Trial(1, 0, "a", "gym", True), 3, runner=lambda *_a: 2)
    assert (row["result"], row["exit"]) == (None, 2)


def test_wait_idle_polls_until_idle_or_deadline() -> None:
    seen = iter([False, False, True])
    slept: list[float] = []
    assert cmp.wait_idle(
        "b", probe=lambda _b: next(seen), deadline_s=10, poll_s=2, sleep=slept.append
    )
    assert slept == [2, 2]
    assert not cmp.wait_idle(
        "b", probe=lambda _b: False, deadline_s=4, poll_s=2, sleep=lambda _s: None
    )


def test_gym_argv_carries_the_overrides_file_and_the_capture(
    tmp_path: pathlib.Path,
) -> None:
    s, _ = setup(tmp_path)
    argv = cmp.gym_argv(s, cmp.Trial(1, 0, "a", "gym", True), tmp_path / "cap")
    assert argv[argv.index("--config") + 1] == str(s.out / cmp.OVERRIDES_FILE)
    assert argv[argv.index("--only-tasks") + 1] == "a"
    assert argv[argv.index("--concurrency") + 1] == "1"
    assert f"++model_call_capture_dir={tmp_path / 'cap'}" in argv


def test_exported_tasks_lists_only_task_folders(tmp_path: pathlib.Path) -> None:
    s, _ = setup(tmp_path)
    assert cmp.exported_tasks(s.out) == ["a", "b"]


def test_new_result_line_ignores_rows_written_before(tmp_path: pathlib.Path) -> None:
    ledger = tmp_path / "r.jsonl"
    row = {"task": "a", "backend": cmp.BACKEND}
    ledger.write_text(
        json.dumps(row)
        + "\n"
        + json.dumps({**row, "task": "b"})
        + "\n"
        + json.dumps(row)
        + "\n"
    )
    assert cmp.new_result_line(ledger, 1, "a") == 3
    assert cmp.new_result_line(ledger, 3, "a") is None
    assert cmp.new_result_line(tmp_path / "none.jsonl", 0, "a") is None


def test_a_cancelled_call_is_reported_apart_from_model_time() -> None:
    # Task 19024: launched 40.22.470667 after the origin, cancelled when the
    # Gym rollout before prove-plus-comm hit its timeout, released 6.031 s on.
    log = llr.parse(LOG.read_text().splitlines(), START)
    start = START + 40 * 60 + 20
    (j,) = cmp.join([trial("gym", start, start + 10, None)], log, 0.5)
    assert j["model_s"] == 0
    assert j["engine"]["unfinished_tasks"] == [19024]
    c = cmp.cell([j])
    assert c["unfinished"] == 1
    assert c["unfinished_wall_total"] == pytest.approx(6.03144, abs=1e-4)


def test_summarize_refuses_a_two_lifetime_log(tmp_path: pathlib.Path) -> None:
    trials = tmp_path / "t.jsonl"
    trials.write_text(json.dumps(trial("ours", *WINDOW, None)) + "\n")
    two = tmp_path / "two.log"
    two.write_text(LOG.read_text() * 2)
    argv = [
        "summarize",
        "--trials",
        str(trials),
        "--llama-log",
        str(two),
        "--start-epoch",
        str(START),
    ]
    assert cmp.main(argv) == 1
    assert cmp.main([*argv, "--segment", "0"]) == 0


def test_a_trial_with_no_result_is_left_out_of_times_and_pairs(
    tmp_path: pathlib.Path,
) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(json.dumps(gym_pass()) + "\n")
    log = llr.parse(LOG.read_text().splitlines(), START)
    joined = cmp.join(
        [
            trial("gym", *WINDOW, {"path": str(rollouts), "line": 1}),
            trial("ours", WINDOW[1] + 30, WINDOW[1] + 36, None),  # refused in 6 s
        ],
        log,
        1.0,
    )
    out = cmp.report(joined)
    o = out["cells"]["t|ours"]
    assert (o["trials"], o["scored"], o["wall_median"]) == (1, 0, None)
    assert out["paired"] == []


def test_run_process_appends_to_the_log_and_returns_the_status(
    tmp_path: pathlib.Path,
) -> None:
    log = tmp_path / "logs" / "trial.log"
    log.parent.mkdir()
    log.write_text("before\n")
    rc = cmp.run_process(
        ["sh", "-c", 'echo "$CMP_X"; exit 3'], tmp_path, {"CMP_X": "hi"}, log
    )
    assert rc == 3
    assert log.read_text() == "before\nhi\n"


def test_run_records_series_started_at_and_passes_it_through_restarts(
    tmp_path: pathlib.Path,
) -> None:
    """#1608: a long series stamps series_started_at on each trial row, passes
    --series-started-at to client_container.py, and reuses the original start on
    restart so a trial at hour 7 with fresh hour-0 facts is not refused."""
    import sys

    sys.path.insert(
        0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
    )
    import currency

    t0 = 1_764_540_000.0  # 2025-11-30T22:00:00+00:00
    s, trials = setup(tmp_path)
    s.facts.write_text(
        json.dumps(
            {
                "directory": "X",
                "currency": {"backend": cmp.BACKEND, "passed_at": t0 - 1800},
            }
        )
    )
    calls, runner = fake_runner(s)
    assert (
        cmp.run(
            args_for(s, trials),
            runner=runner,
            probe=lambda _b: True,
            clock=lambda: t0,
        )
        == 0
    )
    recorded = cmp.read_rows(trials)
    want_start = "2025-11-30T22:00:00+00:00"
    assert all(r["series_started_at"] == want_start for r in recorded)
    ours_calls = [c for c in calls if "client_container.py" in c[3]]
    assert ours_calls
    for argv in ours_calls:
        idx = argv.index("--series-started-at")
        assert argv[idx + 1] == want_start
        assert idx < argv.index("--")

    # Simulate a restart at hour 7 with the last ours trial missing.
    kept = [r for r in recorded if not (r["arm"] == "ours" and r["task"] == "b")]
    trials.write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    calls2, runner2 = fake_runner(s)
    hour_7 = t0 + 7 * 3600
    assert (
        cmp.run(
            args_for(s, trials),
            runner=runner2,
            probe=lambda _b: True,
            clock=lambda: hour_7,
        )
        == 0
    )
    assert len(calls2) == 1
    passed_start = calls2[0][calls2[0].index("--series-started-at") + 1]
    assert passed_start == want_start
    facts = json.loads(s.facts.read_text())
    assert (
        currency.check_facts(
            facts, cmp.BACKEND, now=hour_7, series_started_at=passed_start
        )
        is None
    )


def test_retry_missing_skips_without_flag_and_moves_and_reruns_with_flag(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#1609: a row with an empty result is skipped by default; --retry-missing
    moves it to trials-lost.jsonl, logs its key, and reruns only that trial."""
    s, trials = setup(tmp_path)
    _calls, runner = fake_runner(s)
    assert cmp.run(args_for(s, trials), runner=runner, probe=lambda _b: True) == 0
    recorded = cmp.read_rows(trials)
    assert len(recorded) == 4

    # Corrupt one ours row so it has no result (e.g. refused on stale facts).
    lost_idx = next(
        i for i, r in enumerate(recorded) if r["arm"] == "ours" and r["task"] == "b"
    )
    lost_row = {**recorded[lost_idx], "exit": 1, "result": None}
    recorded[lost_idx] = lost_row
    trials.write_text("\n".join(json.dumps(r) for r in recorded) + "\n")
    assert len(cmp.done_keys(recorded)) == 4
    assert len(cmp.done_keys(recorded, retry_missing=True)) == 3

    # Without --retry-missing, restart skips the missing-result row.
    calls_skip, runner_skip = fake_runner(s)
    assert cmp.run(args_for(s, trials), runner=runner_skip, probe=lambda _b: True) == 0
    assert calls_skip == []
    assert not trials.with_name(cmp.LOST_TRIALS_FILE).exists()

    # With --retry-missing, move the lost row to trials-lost.jsonl, log it, and rerun it.
    calls_retry, runner_retry = fake_runner(s)
    args = args_for(s, trials)
    args.retry_missing = True
    with caplog.at_level(logging.INFO):
        assert cmp.run(args, runner=runner_retry, probe=lambda _b: True) == 0
    assert len(calls_retry) == 1
    assert calls_retry[0][-1] == "b"
    assert "r1 b ours" in caplog.text

    lost_rows = cmp.read_rows(trials.with_name(cmp.LOST_TRIALS_FILE))
    assert lost_rows == [lost_row]
    after = cmp.read_rows(trials)
    assert len(after) == 4
    retried = [r for r in after if r["arm"] == "ours" and r["task"] == "b"]
    assert len(retried) == 1 and retried[0]["result"] is not None


@pytest.mark.parametrize("second_result", [None, {"path": "x", "line": 1}])
def test_retry_missing_refuses_duplicate_key_with_exit_2(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    second_result: dict[str, Any] | None,
) -> None:
    """#1609: a key to retry with more than one row exits 2 without editing files."""
    s, trials = setup(tmp_path)
    row1 = {
        "arm": "ours",
        "task": "a",
        "round": 1,
        "order": 0,
        "arm_first": True,
        "seed": 3,
        "start": 10.0,
        "end": 12.0,
        "exit": 1,
        "result": None,
        "log": "l1",
    }
    row2 = {**row1, "exit": 0 if second_result else 1, "result": second_result}
    original = json.dumps(row1) + "\n" + json.dumps(row2) + "\n"
    trials.write_text(original)

    calls, runner = fake_runner(s)
    args = args_for(s, trials)
    args.retry_missing = True
    with caplog.at_level(logging.ERROR):
        assert cmp.run(args, runner=runner, probe=lambda _b: True) == 2
    assert calls == []
    assert "r1 a ours" in caplog.text
    assert trials.read_text() == original
    assert not trials.with_name(cmp.LOST_TRIALS_FILE).exists()
