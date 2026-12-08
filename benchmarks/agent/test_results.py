"""Tests for the results schema.

A results row is the only durable evidence a trial ever ran. These tests exist
because four different keys once meant "do not trust this row", and an analysis
that knew about one of them silently counted the other fifteen.
"""

from __future__ import annotations

import json
import pathlib

import pytest
from results import (
    LEGACY_EXCLUSION_KEYS,
    LOCAL_CLIENT,
    REQUIRED,
    REQUIRED_WITH_VERDICT,
    SCHEMA_VERSION,
    client_identity,
    client_label,
    clients_in,
    default_path,
    graph_flags,
    is_excluded,
    load,
    new_row,
    normalize,
    rows_with_transcripts,
    server_argv_compatible,
    trials,
    validate,
    verdict,
    write_row,
)

REAL_RESULTS = default_path()


def good_row(**over):
    row = new_row(
        task="mbox-scan",
        backend="ds4anthropic",
        client="codex",
        trial=1,
        model="deepseek-v4-flash",
        context_tokens=100000,
        effort=None,
        env={"machine": "Apple M5 Max"},
    )
    row.update(
        finished="2026-08-28T00:10:00",
        passed=True,
        wall_seconds=147.1,
        pytest="16 passed in 0.10s",
        touched_tests=False,
        source_repo_intact=True,
        control_fails_as_expected=True,
        removed_lines=33,
        client_log="/Users/x/bench-logs/a.jsonl",
    )
    row.update(over)
    return row


# --- the schema itself ---------------------------------------------------


def test_a_complete_row_validates_clean():
    assert validate(good_row()) == []


def test_new_row_stamps_the_schema_version():
    assert (
        new_row(
            task="t",
            backend="b",
            client="codex",
            trial=1,
            model="m",
            context_tokens=1,
            effort=None,
            env={},
        )["schema_version"]
        == SCHEMA_VERSION
    )


def test_new_row_starts_unexcluded_with_an_explicit_null_reason():
    """Absent is not the same as false. Both keys are always present."""
    row = new_row(
        task="t",
        backend="b",
        client="codex",
        trial=1,
        model="m",
        context_tokens=1,
        effort=None,
        env={},
    )
    assert row["excluded"] is False
    assert row["exclusion_reason"] is None


def test_new_row_labels_its_target_layout_legacy():
    """#146: every row says which checkout it was built from. "legacy" is
    what the harness has always done, so it is the default."""
    assert (
        new_row(
            task="t",
            backend="b",
            client="codex",
            trial=1,
            model="m",
            context_tokens=1,
            effort=None,
            env={},
        )["target_layout"]
        == "legacy"
    )


def test_a_sandbox_row_says_so():
    """Legacy and sandbox rows must never pool by accident: the field travels
    with the row from birth."""
    assert (
        new_row(
            task="t",
            backend="b",
            client="codex",
            trial=1,
            model="m",
            context_tokens=1,
            effort=None,
            env={},
            target_layout="sandbox",
        )["target_layout"]
        == "sandbox"
    )


@pytest.mark.parametrize(
    "missing",
    [
        "task",
        "backend",
        "client",
        "trial",
        "started",
        "finished",
        "env",
        "excluded",
        "exclusion_reason",
        "schema_version",
    ],
)
def test_a_missing_required_field_is_a_violation(missing):
    row = good_row()
    del row[missing]
    assert any(missing in v for v in validate(row))


def test_a_verdict_row_must_carry_its_verdict():
    """passed/wall_seconds are required once a trial actually produced one."""
    row = good_row()
    del row["wall_seconds"]
    assert any("wall_seconds" in v for v in validate(row))


def test_wrong_types_are_violations():
    assert validate(good_row(trial="1")) != []
    assert validate(good_row(passed="yes")) != []
    assert validate(good_row(excluded="no")) != []


def test_the_legacy_exclusion_keys_are_banned_going_forward():
    """The whole point. A v2 row may never reintroduce them."""
    for key in LEGACY_EXCLUSION_KEYS:
        if key == "excluded":
            continue
        assert any(key in v for v in validate(good_row(**{key: "because"}))), key


# --- writing -------------------------------------------------------------


def test_a_bad_row_is_still_written_but_flagged(tmp_path):
    """A 30-minute trial is never thrown away; the defect is made loud."""
    path = tmp_path / "r.jsonl"
    row = good_row()
    del row["wall_seconds"]
    write_row(row, path)
    got = json.loads(path.read_text())
    assert got["schema_valid"] is False
    assert any("wall_seconds" in e for e in got["schema_errors"])


def test_a_good_row_is_marked_valid(tmp_path):
    path = tmp_path / "r.jsonl"
    write_row(good_row(), path)
    got = json.loads(path.read_text())
    assert got["schema_valid"] is True
    assert got["schema_errors"] == []


def test_writing_appends_and_never_overwrites(tmp_path):
    path = tmp_path / "r.jsonl"
    write_row(good_row(task="a"), path)
    write_row(good_row(task="b"), path)
    assert [json.loads(x)["task"] for x in path.read_text().splitlines()] == ["a", "b"]


# --- reading legacy rows -------------------------------------------------


@pytest.mark.parametrize(
    "legacy",
    [
        {"excluded": True},
        {"exclude_reason": "ran at context_tokens=65536"},
        {"excluded_reason": "contaminated duplicate"},
        {"contaminated": "operator probed the server mid-trial"},
        {"confound": "OpenCode reached ds4-server over /v1/chat/completions"},
    ],
)
def test_every_legacy_exclusion_key_is_honoured_on_read(tmp_path, legacy):
    """The regression test for the bug that started this."""
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"task": "t", "backend": "b", **legacy}) + "\n")
    assert is_excluded(load(path)[0]) is True


def test_a_timeout_is_an_outcome_not_an_exclusion(tmp_path):
    """`error: timeout` means the run failed, not that the row is untrustworthy."""
    path = tmp_path / "r.jsonl"
    path.write_text(
        json.dumps({"task": "t", "backend": "b", "error": "timeout"}) + "\n"
    )
    assert is_excluded(load(path)[0]) is False


def test_legacy_rows_default_to_the_claude_client(tmp_path):
    """`client` was added later; rows without it predate the other clients."""
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"task": "t", "backend": "b"}) + "\n")
    assert load(path)[0]["client"] == "claude"


def test_legacy_rows_are_version_1(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"task": "t", "backend": "b"}) + "\n")
    assert load(path)[0]["schema_version"] == 1


def test_load_does_not_rewrite_the_file(tmp_path):
    """Normalisation happens in memory. The file on disk is evidence."""
    path = tmp_path / "r.jsonl"
    raw = json.dumps({"task": "t", "backend": "b", "confound": "x"}) + "\n"
    path.write_text(raw)
    load(path)
    assert path.read_text() == raw


def test_the_real_results_file_has_no_unknown_exclusion_keys():
    """Guards against a sixth variant appearing without anyone noticing."""
    real = REAL_RESULTS
    if not real.exists():
        pytest.skip("results.jsonl not present")
    known = set(LEGACY_EXCLUSION_KEYS)
    suspicious = set()
    for row in load(real):
        for k in row:
            if (
                "exclud" in k or "confound" in k or "contaminat" in k
            ) and k not in known:
                suspicious.add(k)
    assert suspicious == set()


# --- verdicts -------------------------------------------------------------
#
# A trial that timed out writes a row with `error` and no `passed` key. The
# obvious idiom for reading verdicts -- `if "passed" in row` -- drops those
# rows instead of counting them, which silently turned a 13/16 backend into a
# 13/13 one in a published table. `verdict()` and `trials()` exist so that
# cannot happen again.


def test_verdict_is_false_when_the_trial_timed_out():
    row = good_row()
    del row["passed"]
    row["error"] = "timeout"
    assert verdict(row) is False


def test_verdict_is_false_when_there_is_no_passed_key_at_all():
    row = good_row()
    del row["passed"]
    assert verdict(row) is False


def test_verdict_is_false_when_the_agent_edited_the_tests():
    assert verdict(good_row(passed=True, touched_tests=True)) is False


def test_verdict_is_false_when_the_control_did_not_fail():
    assert verdict(good_row(passed=True, control_fails_as_expected=False)) is False


def test_verdict_is_false_when_the_agent_escaped_the_sandbox():
    assert verdict(good_row(passed=True, source_repo_intact=False)) is False


def test_verdict_is_true_for_a_clean_pass():
    assert verdict(good_row()) is True


def test_a_dry_run_has_no_verdict_to_give():
    with pytest.raises(ValueError):
        verdict(good_row(dry_run=True))


def test_trials_drops_dry_runs_and_exclusions_but_keeps_timeouts(tmp_path):
    path = tmp_path / "r.jsonl"
    timed_out = good_row(trial=2)
    del timed_out["passed"]
    timed_out["error"] = "timeout"
    rows = [
        good_row(trial=1),
        timed_out,
        good_row(trial=3, dry_run=True),
        good_row(trial=4, excluded=True, exclusion_reason="ran during a download"),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    got = trials(path)
    assert [r["trial"] for r in got] == [1, 2]
    assert [verdict(r) for r in got] == [True, False]


def test_trials_agrees_with_summarize_on_the_real_results_file():
    """The two readers of results.jsonl must not disagree about the denominator."""
    if not REAL_RESULTS.exists():
        pytest.skip("results.jsonl not present")
    import summarize

    mine = trials(REAL_RESULTS)
    theirs, _discarded, _retired, _cheats = summarize.load(REAL_RESULTS)
    assert len(mine) == len(theirs)
    assert sum(verdict(r) for r in mine) == sum(bool(r.get("passed")) for r in theirs)


#: The ledger that holds the qwen38fnq2 timeouts. Named explicitly rather than
#: derived from the machine: this asserts a fact about a specific body of rows,
#: and those rows are committed, so the guard should hold when the suite runs
#: anywhere. Keyed on `default_path()` it silently became a test of whichever
#: machine ran it, and on the DGX Spark -- whose ledger has no timeouts and, on
#: day one, no trials at all -- it failed claiming the Mac's rows had gone
#: missing.
CORPUS_RESULTS = (
    pathlib.Path(__file__).resolve().parents[2]
    / "hardware"
    / "MacBook-Pro-M5-Max-128GB-Z1MZ0002NLL_A"
    / "results.jsonl"
)


def test_the_real_results_file_counts_its_timeouts_as_failures():
    if not CORPUS_RESULTS.exists():
        pytest.skip(f"corpus ledger not present at {CORPUS_RESULTS}")
    rows = trials(CORPUS_RESULTS)
    timed_out = [r for r in rows if "passed" not in r]
    assert timed_out, "expected the known qwen38fnq2 timeouts to still be present"
    assert all(verdict(r) is False for r in timed_out)


def test_a_crashed_client_is_excluded_automatically() -> None:
    """agent_error means no model attempt was made -- never a task failure.

    Counted as failures three times on 2026-08-31: 16 opus5 rows made the
    hosted reference read 28/44 (64%) against a real 28/29, and an OpenCode row
    that died in 0.7s with "UnknownError: Unexpected server error" would have
    joined a genuine 0/9 as a tenth failure. The field existed; nothing used it.
    """
    row = normalize({"task": "t", "agent_error": True, "passed": False})
    assert row["excluded"] is True
    assert "never ran" in row["exclusion_reason"]


def test_a_client_that_errored_after_the_model_worked_is_a_failure() -> None:
    """agent_error alone does not mean the client never ran.

    unreal_parse sets it when any response failed, after real turns, and
    Claude Code sets is_error on a run that hit its turn limit. A model that
    produced tokens made an attempt, and a failed attempt belongs in the pass
    rate. Excluding it would drop a real failure from the denominator.
    """
    row = normalize(
        {
            "task": "t",
            "agent_error": True,
            "passed": False,
            "num_turns": 11,
            "output_tokens": 2282,
        }
    )
    assert row["excluded"] is False


def test_tool_calls_alone_are_a_model_attempt() -> None:
    row = normalize(
        {"task": "t", "agent_error": True, "passed": False, "tool_items": 3}
    )
    assert row["excluded"] is False


def test_a_client_that_died_with_no_output_is_still_excluded() -> None:
    """The 2026-08-30 opus5 rows: one turn, zero output tokens."""
    row = normalize(
        {
            "task": "t",
            "agent_error": True,
            "passed": False,
            "num_turns": 1,
            "output_tokens": 0,
        }
    )
    assert row["excluded"] is True


def test_a_client_that_errored_but_still_passed_is_kept() -> None:
    """If the oracle passed, the trial produced a real result."""
    row = normalize({"task": "t", "agent_error": True, "passed": True})
    assert row["excluded"] is False


def test_a_genuine_failure_is_not_excluded() -> None:
    """The guard must not swallow real failures -- that is the whole record."""
    row = normalize({"task": "t", "agent_error": False, "passed": False})
    assert row["excluded"] is False


def test_a_timeout_is_still_a_real_outcome() -> None:
    """`error` is deliberately not an exclusion: the trial genuinely failed."""
    row = normalize({"task": "t", "error": "timeout", "passed": False})
    assert row["excluded"] is False


def test_the_row_names_the_version_of_the_client_that_ran():
    """#131: the client version must be readable without a join.

    `env` carries a version for every client installed, so a reader had to
    know to look up `env[row["client"]]`. #104's finding -- OpenCode
    1.18.26 -> 1.18.27 roughly doubling median turns -- cannot be applied to a
    single row that way.
    """
    row = new_row(
        task="t",
        backend="b",
        client="opencode",
        trial=1,
        model="m",
        context_tokens=8192,
        effort=None,
        env={"opencode": "1.18.27", "codex": "codex-cli 0.152.0"},
    )
    assert row["client_version"] == "1.18.27"


def test_the_version_is_stored_exactly_as_the_tool_printed_it():
    """Normalising would invent a format and lose what the tool said."""
    row = new_row(
        task="t",
        backend="b",
        client="codex",
        trial=1,
        model="m",
        context_tokens=8192,
        effort=None,
        env={"opencode": "1.18.27", "codex": "codex-cli 0.152.0"},
    )
    assert row["client_version"] == "codex-cli 0.152.0"


def test_an_unestablished_client_version_is_none_not_a_guess():
    """Absent means "not established", never "same as now"."""
    row = new_row(
        task="t",
        backend="b",
        client="aider",
        trial=1,
        model="m",
        context_tokens=8192,
        effort=None,
        env={"opencode": "1.18.27"},
    )
    assert row["client_version"] is None


def test_a_blank_version_string_is_none_rather_than_empty():
    row = new_row(
        task="t",
        backend="b",
        client="opencode",
        trial=1,
        model="m",
        context_tokens=8192,
        effort=None,
        env={"opencode": "   "},
    )
    assert row["client_version"] is None


def test_client_version_is_not_required_so_existing_rows_still_validate():
    """979 rows predate this field and `validate` runs on read (#131)."""
    assert "client_version" not in REQUIRED
    assert "client_version" not in REQUIRED_WITH_VERDICT


def test_the_row_records_where_it_sat_in_the_running_order():
    """#130: a row that does not say where it sat cannot be checked for
    positional bias afterwards, and none of the existing rows can be."""
    row = new_row(
        task="t",
        backend="b",
        client="opencode",
        trial=2,
        model="m",
        context_tokens=8192,
        effort=None,
        env={},
        run_position=2,
        run_arms=3,
    )
    assert row["run_position"] == 2
    assert row["run_arms"] == 3


def test_an_unrecorded_running_order_is_none_not_first():
    """Every row written before #130 has no order. Defaulting to 1 would
    claim they all ran first, which is exactly the bias being looked for."""
    row = new_row(
        task="t",
        backend="b",
        client="opencode",
        trial=1,
        model="m",
        context_tokens=8192,
        effort=None,
        env={},
    )
    assert row["run_position"] is None
    assert row["run_arms"] is None


def test_run_position_is_not_required_so_existing_rows_still_validate():
    assert "run_position" not in REQUIRED
    assert "run_arms" not in REQUIRED


# ---------------------------------------------------------------------------
# #131: nothing pins the client any more, so recording the version is the only
# thing making a comparison recoverable. It cannot rest on discipline.


def test_a_new_row_with_no_client_version_is_excluded_at_write(tmp_path):
    """With no pin, an unrecorded client version is an unusable row."""
    path = tmp_path / "results.jsonl"
    row = good_row()
    row["client_version"] = None
    written = write_row(row, path)
    assert written["excluded"] is True
    assert "client_version" in str(written.get("exclusion_reason", ""))


def test_the_row_is_still_written_so_an_expensive_trial_is_not_lost(tmp_path):
    path = tmp_path / "results.jsonl"
    row = good_row()
    row["client_version"] = None
    write_row(row, path)
    assert len(path.read_text().strip().splitlines()) == 1


def test_a_row_that_records_its_client_version_is_untouched(tmp_path):
    path = tmp_path / "results.jsonl"
    row = good_row()
    row["client_version"] = "1.18.28"
    written = write_row(row, path)
    assert written["excluded"] is False
    assert "exclusion_reason" not in written or not written["exclusion_reason"]


def test_an_already_excluded_row_keeps_its_own_reason(tmp_path):
    """The client-version guard must not overwrite why a row was excluded."""
    path = tmp_path / "results.jsonl"
    row = good_row()
    row["client_version"] = None
    row["excluded"] = True
    row["exclusion_reason"] = "harness fault"
    written = write_row(row, path)
    assert written["exclusion_reason"] == "harness fault"


def test_a_legacy_row_without_the_field_at_all_is_not_condemned(tmp_path):
    """979 rows predate the field. Reading them must stay possible."""
    path = tmp_path / "results.jsonl"
    row = good_row()
    del row["client_version"]
    written = write_row(row, path)
    assert written["excluded"] is True, (
        "a row written now must record the version; only rows already on disk "
        "are grandfathered, and those are never re-written"
    )


# --- rows_with_transcripts: the transcript join analyses must use (#244) -----


def _ledger(tmp_path, rows):
    """Write `rows` as a jsonl ledger and return its path."""
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_rows_with_transcripts_takes_the_path_from_client_log_not_a_guess(tmp_path):
    """The whole point: the row names the file, including a #112 `.2` sibling.

    Two FAIL rows for one (task, backend) share a directory; the collision one
    is `.stdout.2.jsonl`. A constructed or mtime-picked path cannot tell the
    siblings apart -- the `client_log` field can, because it is what the harness
    wrote.
    """
    first = tmp_path / "storage-blob-put-b-opencode-1.stdout.jsonl"
    second = tmp_path / "storage-blob-put-b-opencode-1.stdout.2.jsonl"
    first.write_text("{}\n")
    second.write_text("{}\n")
    ledger = _ledger(
        tmp_path,
        [
            good_row(
                task="storage-blob-put",
                backend="b",
                passed=False,
                client_log=str(first),
                client_log_collision=False,
            ),
            good_row(
                task="storage-blob-put",
                backend="b",
                passed=False,
                client_log=str(second),
                client_log_collision=True,
            ),
        ],
    )
    got = rows_with_transcripts(
        ledger, lambda r: r.get("passed") is False, transcript_root=tmp_path
    )
    assert [p for _row, p in got] == [first, second]


def test_rows_with_transcripts_applies_the_predicate(tmp_path):
    keep = tmp_path / "keep.jsonl"
    drop = tmp_path / "drop.jsonl"
    keep.write_text("{}\n")
    drop.write_text("{}\n")
    ledger = _ledger(
        tmp_path,
        [
            good_row(task="a", backend="b", passed=False, client_log=str(keep)),
            good_row(task="a", backend="b", passed=True, client_log=str(drop)),
        ],
    )
    got = rows_with_transcripts(ledger, lambda r: r.get("passed") is False)
    assert [p for _row, p in got] == [keep]


def test_rows_with_transcripts_refuses_a_matching_row_with_no_client_log(tmp_path):
    ledger = _ledger(
        tmp_path, [good_row(task="a", backend="b", passed=False, client_log=None)]
    )
    with pytest.raises(ValueError, match="no client_log"):
        rows_with_transcripts(ledger, lambda r: r.get("passed") is False)


def test_rows_with_transcripts_refuses_a_missing_transcript(tmp_path):
    gone = tmp_path / "gone.jsonl"
    ledger = _ledger(
        tmp_path, [good_row(task="a", backend="b", passed=False, client_log=str(gone))]
    )
    with pytest.raises(FileNotFoundError, match="transcript missing"):
        rows_with_transcripts(ledger, lambda r: r.get("passed") is False)


def test_rows_with_transcripts_refuses_a_partial_transcript_by_default(tmp_path):
    """A truncated transcript is not evidence of a short trial (#244)."""
    part = tmp_path / "part.jsonl"
    part.write_text("{}\n")
    ledger = _ledger(
        tmp_path,
        [
            good_row(
                task="a",
                backend="b",
                passed=False,
                client_log=str(part),
                client_log_partial=True,
            )
        ],
    )
    with pytest.raises(ValueError, match="partial transcript"):
        rows_with_transcripts(ledger, lambda r: r.get("passed") is False)
    # ...but a forensic caller can opt in.
    got = rows_with_transcripts(
        ledger, lambda r: r.get("passed") is False, allow_partial=True
    )
    assert [p for _row, p in got] == [part]


def test_rows_with_transcripts_refuses_a_path_outside_the_root(tmp_path):
    outside = tmp_path.parent / "escape.jsonl"
    outside.write_text("{}\n")
    ledger = _ledger(
        tmp_path,
        [good_row(task="a", backend="b", passed=False, client_log=str(outside))],
    )
    with pytest.raises(ValueError, match="outside"):
        rows_with_transcripts(
            ledger, lambda r: r.get("passed") is False, transcript_root=tmp_path
        )


# --- vLLM graph/cache flags in the pooling guard (#332) ---------------------

_VLLM_BASE = "python vllm serve /models/X --host 0.0.0.0"


def test_vllm_graph_flags_are_extracted():
    argv = (
        f"{_VLLM_BASE} --gpu-memory-utilization 0.55 --kv-cache-dtype fp8 "
        "--no-enable-prefix-caching --reasoning-parser qwen3 --port 8030"
    )
    gf = graph_flags(argv)
    assert gf["--gpu-memory-utilization"] == "0.55"
    assert gf["--kv-cache-dtype"] == "fp8"
    assert gf["--no-enable-prefix-caching"] == "1"
    assert gf["--reasoning-parser"] == "qwen3"
    assert "--port" not in gf, "a port is a deployment detail, not a graph flag"


def test_vllm_prefix_caching_off_does_not_pool_with_the_default():
    off = {"env": {"server_argv": f"{_VLLM_BASE} --no-enable-prefix-caching"}}
    default = {"env": {"server_argv": _VLLM_BASE}}
    assert not server_argv_compatible(off, default)


def test_vllm_rows_with_the_same_graph_flags_pool_despite_port_and_model():
    a = {
        "env": {
            "server_argv": f"{_VLLM_BASE} --gpu-memory-utilization 0.55 --port 8030"
        }
    }
    b = {
        "env": {
            "server_argv": "python vllm serve /models/Y --host 0.0.0.0 "
            "--gpu-memory-utilization 0.55 --port 8031"
        }
    }
    assert server_argv_compatible(a, b)


def test_vllm_differing_speculative_config_does_not_pool():
    spec = {
        "env": {
            "server_argv": f'{_VLLM_BASE} --speculative-config {{"method":"ngram"}}'
        }
    }
    plain = {"env": {"server_argv": _VLLM_BASE}}
    assert not server_argv_compatible(spec, plain)


def test_tensorfold_thinking_off_does_not_pool_with_thinking_on():
    """#1309: `tensorfold serve --no-thinking` is a different workload."""
    base = "python3 -m tensorfold serve /model --context 262144 --name ling"
    off = {"env": {"server_argv": f"{base} --no-thinking"}}
    on = {"env": {"server_argv": base}}
    assert graph_flags(off["env"]["server_argv"])["--no-thinking"] == "1"
    assert not server_argv_compatible(off, on)
    assert server_argv_compatible(
        off, {"env": {"server_argv": off["env"]["server_argv"] + " --port 9"}}
    )


def test_tensorfold_thinking_on_and_context_are_graph_flags():
    """#1309 review: an explicit --thinking or another --context never pools."""
    base = "python3 -m tensorfold serve /model --context 262144 --no-thinking"
    row = {"env": {"server_argv": base}}
    flipped = {"env": {"server_argv": base + " --thinking"}}
    smaller = {"env": {"server_argv": base.replace("262144", "131072")}}
    assert graph_flags(base)["--context"] == "262144"
    assert graph_flags(base + " --thinking")["--thinking"] == "1"
    assert not server_argv_compatible(row, flipped)
    assert not server_argv_compatible(row, smaller)


def test_tensorfold_drafts_off_does_not_pool_with_drafts_on():
    """#1309: `--no-drafts` decodes serially, a different arm (#680 finding 2)."""
    base = "python3 -m tensorfold serve /model --context 262144 --no-thinking"
    on = {"env": {"server_argv": base}}
    off = {"env": {"server_argv": base + " --no-drafts"}}
    assert graph_flags(off["env"]["server_argv"])["--no-drafts"] == "1"
    assert "--no-drafts" not in graph_flags(base)
    assert not server_argv_compatible(off, on)
    assert server_argv_compatible(
        off, {"env": {"server_argv": off["env"]["server_argv"] + " --port 9"}}
    )


def test_vllm_server_side_reasoning_effort_is_a_graph_flag():
    """#1503: a server without its effort default must not pool with one that sets it."""
    kw = '{"reasoning_effort":"no_think"}'
    set_ = {"env": {"server_argv": f"{_VLLM_BASE} --default-chat-template-kwargs {kw}"}}
    unset = {"env": {"server_argv": _VLLM_BASE}}
    high = {
        "env": {
            "server_argv": f"{_VLLM_BASE} --default-chat-template-kwargs "
            '{"reasoning_effort":"high"}'
        }
    }
    assert graph_flags(set_["env"]["server_argv"])[
        "--default-chat-template-kwargs"
    ] == (kw)
    assert not server_argv_compatible(set_, unset)
    assert not server_argv_compatible(set_, high)
    assert server_argv_compatible(
        set_, {"env": {"server_argv": set_["env"]["server_argv"] + " --port 9"}}
    )


# --- grouping by the machine that ran the trial (#562) ----------------------

_I3 = {
    "arch": "x86_64",
    "os": "Linux 7.0.0-31-generic",
    "cpu": "Intel(R) Core(TM) i3-7100 CPU @ 3.90GHz",
    "cpu_count": 4,
    "memory_gib": 15.0,
    "confinement": "bwrap",
}
_DESKTOP = {
    "arch": "x86_64",
    "cpu": "AMD Ryzen 9 7900X 12-Core Processor",
    "memory_gib": 30.5,
    "confinement": "bwrap",
}


def _remote(machine):
    return {"backend": "b", "env": {"topology": "remote", "client_machine": machine}}


def test_a_row_whose_harness_ran_on_the_server_is_local():
    assert client_identity({"env": {"arch": "aarch64"}}) == LOCAL_CLIENT
    assert client_label({"env": {}}) == "local"


def test_two_client_machines_never_share_a_group():
    """The whole point: same backend, same server, different box."""
    assert client_identity(_remote(_I3)) != client_identity(_remote(_DESKTOP))


def test_a_local_row_never_groups_with_a_remote_one():
    assert client_identity(_remote(_I3)) != client_identity({"env": {}})


def test_the_same_client_groups_with_itself():
    assert client_identity(_remote(_I3)) == client_identity(_remote(dict(_I3)))


def test_the_label_reads_as_the_clients_directory_name():
    assert client_label(_remote(_I3)) == "Corei3-7100-16GB"


def test_clients_in_orders_by_how_many_rows_each_contributed():
    rows = [_remote(_I3)] * 3 + [_remote(_DESKTOP)] * 5 + [{"env": {}}]
    got = clients_in(rows)
    assert got[0] == client_identity(_remote(_DESKTOP))
    assert got[1] == client_identity(_remote(_I3))
    assert LOCAL_CLIENT in got


def test_one_client_means_nothing_to_split():
    assert clients_in([_remote(_I3), _remote(_I3)]) == [client_identity(_remote(_I3))]


def test_a_containerised_row_never_pools_with_a_bare_metal_one():
    """#611: inside the image, arch, cpu, memory and confinement are all the
    host's -- confinement still reads "bwrap" because bwrap is still what
    confines the agent. Only the image distinguishes them."""
    bare = _remote(_I3)
    boxed = _remote(
        {**_I3, "client_image": "opencode=1.18.31 uv=0.12.13 python=3.14.4"}
    )
    assert client_identity(bare) != client_identity(boxed)


def test_two_machines_running_the_same_image_still_differ():
    """The image pins the toolchain; it does not make two CPUs one machine."""
    image = "opencode=1.18.31 uv=0.12.13 python=3.14.4"
    i3 = _remote({**_I3, "client_image": image})
    desktop = _remote({**_DESKTOP, "client_image": image})
    assert client_identity(i3) != client_identity(desktop)


def test_the_label_says_when_a_row_came_from_the_image():
    """Two rows that group apart must also READ apart, or a table shows the
    same name twice with different numbers (#611)."""
    bare = _remote(_I3)
    boxed = _remote(
        {**_I3, "client_image": "opencode=1.18.31 uv=0.12.13 python=3.14.4"}
    )
    assert client_label(bare) == "Corei3-7100-16GB"
    assert client_label(boxed) == "Corei3-7100-16GB+image"


# --- review: a schema-invalid row stays out of every aggregate ---------------
#
# write_row stores a row that fails validation, stamped schema_valid=false, so
# a 30-minute trial is not lost. Nothing then kept it out: usable() ignored the
# flag and verdict() passed a row with passed=true and no touched_tests.


def test_a_schema_invalid_row_is_excluded(tmp_path):
    path = tmp_path / "r.jsonl"
    row = good_row(passed=True, client_version="codex-cli 0.152.0")
    del row["touched_tests"]
    write_row(row, path)
    got = load(path)[0]
    assert got["schema_valid"] is False
    assert got["excluded"] is True
    assert "touched_tests" in got["exclusion_reason"]


def test_a_row_without_the_flag_is_not_excluded_for_it():
    """v1 rows predate the stamp. Absent is not false."""
    row = good_row()
    row.pop("schema_valid", None)
    assert not is_excluded(row)


# --- review: the pooling guard reads every argv spelling --------------------


def test_an_equals_form_flag_is_a_graph_flag():
    a = {"env": {"server_argv": f"{_VLLM_BASE} --max-model-len=4096"}}
    b = {"env": {"server_argv": f"{_VLLM_BASE} --max-model-len=32768"}}
    assert graph_flags(a["env"]["server_argv"]) == {"--max-model-len": "4096"}
    assert not server_argv_compatible(a, b)


def test_the_two_spellings_of_one_value_pool():
    a = {"env": {"server_argv": f"{_VLLM_BASE} --max-model-len=4096"}}
    b = {"env": {"server_argv": f"{_VLLM_BASE} --max-model-len 4096"}}
    assert server_argv_compatible(a, b)


def test_a_spaced_speculative_config_is_read_whole():
    """30 DGX rows carry `{"method": "mtp", "num_speculative_tokens": 2}`:
    ps joins argv with spaces, so the JSON arrives in several tokens."""
    two = '{"method": "mtp", "num_speculative_tokens": 2}'
    three = '{"method": "mtp", "num_speculative_tokens": 3}'
    a = {"env": {"server_argv": f"{_VLLM_BASE} --speculative-config {two} --x"}}
    b = {"env": {"server_argv": f"{_VLLM_BASE} --speculative-config {three} --x"}}
    assert graph_flags(a["env"]["server_argv"])["--speculative-config"] == two
    assert not server_argv_compatible(a, b)


# --- Rewriting a ledger without losing a row (review of b7a366b, 1 and 2) ---


def test_replace_ledger_swaps_in_the_whole_file_and_keeps_its_mode(tmp_path):
    import results

    ledger = tmp_path / "results.jsonl"
    ledger.write_text('{"a": 1}\n')
    ledger.chmod(0o644)
    results.replace_ledger(ledger, '{"a": 1}\n{"b": 2}\n')
    assert ledger.read_text() == '{"a": 1}\n{"b": 2}\n'
    assert ledger.stat().st_mode & 0o777 == 0o644
    assert [p.name for p in tmp_path.iterdir()] == ["results.jsonl"]


@pytest.mark.parametrize("fails", ["fsync", "replace"])
def test_replace_ledger_keeps_the_old_file_when_the_write_fails(
    tmp_path, monkeypatch, fails
):
    """A full disk or an I/O error leaves the old ledger, never half of one."""
    import errno
    import os

    import results

    ledger = tmp_path / "results.jsonl"
    ledger.write_text('{"a": 1}\n')

    def boom(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, fails, boom)
    with pytest.raises(OSError):
        results.replace_ledger(ledger, '{"b": 2}\n')
    monkeypatch.undo()
    assert ledger.read_text() == '{"a": 1}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["results.jsonl"]


def test_write_row_waits_for_a_held_ledger_lock(tmp_path):
    """The append and every rewriter take the same lock, so an append cannot
    land between a rewriter's read and its replace."""
    import threading

    import results

    ledger = tmp_path / "results.jsonl"
    ledger.write_text("")
    with results.ledger_lock(ledger):
        t = threading.Thread(target=write_row, args=(good_row(), ledger), daemon=True)
        t.start()
        t.join(timeout=0.3)
        assert t.is_alive(), "write_row appended while the lock was held"
        assert ledger.read_text() == ""
    t.join(timeout=10)
    assert not t.is_alive()
    assert len(ledger.read_text().splitlines()) == 1


def test_the_lock_file_is_a_sibling_and_is_gitignored(tmp_path):
    """The lock outlives the ledger's inode: os.replace swaps the ledger, so a
    lock on the ledger itself would protect the old file only."""
    import subprocess

    import results

    assert results.lock_path(tmp_path / "results.jsonl") == (
        tmp_path / "results.jsonl.lock"
    )
    repo = pathlib.Path(__file__).resolve().parents[2]
    probe = "hardware/SomeMachine/results.jsonl.lock"
    r = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "-q", probe], check=False
    )
    assert r.returncode == 0, f"{probe} is not ignored; it would be committed"


# --- #1529 item 1: Hyperflare serving flags keep relaunches apart ------------

_FLARE_BASE = "/usr/bin/flare run /m.safetensors --rank 0 --gpus 0 --port 8888"


@pytest.mark.parametrize(
    "extra",
    [
        "--kv-cache-limit context",
        "--memory-limit 0.8",
        "--max-concurrency 2",
        "--mtp-draft-tokens 3",
        "--mtp-verification-token-budget 8",
        "--mtp-max-verification-token-budget 16",
        "--mtp-adaptive-verification-alpha 0.5",
        "--prefix-cache-memory 32GiB",
        "--prefix-cache-disk /var/cache/flare",
        "--prefix-cache-disk-limit 100GiB",
        "--prefix-cache-max-age 24h",
        "--prefix-cache-pool unix:/run/selene.sock",
        "--scheduler-policy throughput",
        "--scheduler-terminal-value 512",
        "--scheduler-terminal-age-price 2",
        "--scheduler-checkpoint-extra-work-fraction 0.1",
        "--history-drafts",
        "--no-history-drafts",
        "--mtp-adaptive-verification",
        "--no-mtp-adaptive-verification",
    ],
)
def test_a_flare_relaunch_with_other_serving_flags_does_not_pool(extra):
    """The issue's case: the same backend name relaunched with another KV
    limit, host prefix cache or number of drafts. Flag names from
    flare-cli/src/cli.rs `RunArgs` and `ServingOptions` at d4a30dc0."""
    changed = {"env": {"server_argv": f"{_FLARE_BASE} {extra}"}}
    default = {"env": {"server_argv": _FLARE_BASE}}
    assert not server_argv_compatible(changed, default)


def test_flare_rows_pool_across_rank_paths_and_port():
    a = {"env": {"server_argv": _FLARE_BASE + " --mtp-draft-tokens 5"}}
    b = {
        "env": {
            "server_argv": "/opt/u/flare-cli/target/release/flare run /n "
            "--rank 0 --gpus 0 --port 8889 --mtp-draft-tokens 5"
        }
    }
    assert server_argv_compatible(a, b)


# --- #1529 item 3: the client's per-request effort is on the row -------------


def test_client_effort_is_an_optional_string():
    assert validate(good_row()) == []
    assert validate(good_row(client_effort="low")) == []
    assert any("client_effort" in v for v in validate(good_row(client_effort=1)))


def test_client_limits_are_optional_ints():
    assert (
        validate(good_row(client_context_limit=262144, client_output_limit=32768)) == []
    )
    assert any(
        "client_context_limit" in v
        for v in validate(good_row(client_context_limit="262144"))
    )
    assert any(
        "client_output_limit" in v for v in validate(good_row(client_output_limit=True))
    )
