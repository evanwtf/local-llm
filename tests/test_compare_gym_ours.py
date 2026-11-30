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
    joined = cmp.join(
        [
            trial("ours", WINDOW[0], WINDOW[1] + 10, {"path": str(ledger), "line": 1}),
            trial("gym", *WINDOW, {"path": str(rollouts), "line": 1}),
        ],
        reqs,
        1.0,
    )
    with caplog.at_level(logging.INFO):
        out = cmp.report(joined)
    g, o = out["cells"]["t|gym"], out["cells"]["t|ours"]
    assert (g["passes"], g["raw_passes"], o["passes"]) == (0, 1, 1)
    assert len(out["paired"]) == 1
    assert "% of the time:" in caplog.text and " s against " in caplog.text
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
    # A restart with one row lost runs exactly that trial again.
    trials.write_text("\n".join(json.dumps(r) for r in recorded[:3]) + "\n")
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
