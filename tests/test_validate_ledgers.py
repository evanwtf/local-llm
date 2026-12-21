"""The cross-machine ledger validator, scripts/validate_ledgers.py (#394).

CI runs on a Linux box that owns neither the M5 nor the DGX ledger, so the
runner-gated invariant tests never check the committed ledgers there. This
validator does, regardless of runner. These tests drive `validate_ledger`
directly with synthetic ledgers under a REAL registered machine directory
(so `machines.by_directory` resolves) and one fixed `after` set, checking each
invariant fires and a clean ledger passes.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import validate_ledgers as vl

# A registered DGX directory (arch aarch64) so by_directory resolves in tmp.
DGX_DIR = "Cortex-X925-128GB-GB10"
AFTER = {"abc1234"}  # the "post-fix" commit set for is_pre_dir


def _row(**kw):
    row = {
        "task": "t",
        "backend": "b",
        "client": "opencode",
        "trial": 1,
        "started": "2026-09-14T00:00:00",
        "env": {"harness_head": "abc1234", "arch": "aarch64"},
    }
    row.update(kw)
    return row


def _write(tmp_path, rows, directory=DGX_DIR):
    d = tmp_path / directory
    d.mkdir()
    p = d / "results.jsonl"
    p.write_text(
        "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows) + "\n"
    )
    return p


def test_clean_ledger_holds(tmp_path):
    p = _write(
        tmp_path,
        [_row(started="2026-09-14T00:00:01"), _row(started="2026-09-14T00:00:02")],
    )
    assert vl.validate_ledger(p, AFTER, set()) == []


def test_unregistered_directory_is_flagged(tmp_path):
    p = _write(tmp_path, [_row()], directory="Not-A-Machine-Dir")
    assert any("unregistered" in x for x in vl.validate_ledger(p, AFTER, set()))


def test_malformed_json_is_a_violation_not_a_crash(tmp_path):
    p = tmp_path / DGX_DIR
    p.mkdir()
    f = p / "results.jsonl"
    f.write_text(json.dumps(_row()) + "\n{ this is not json\n")
    assert any("malformed JSON" in x for x in vl.validate_ledger(f, AFTER, set()))


def test_duplicate_rows_are_flagged(tmp_path):
    r = _row()
    p = _write(tmp_path, [r, dict(r)])  # identical key
    assert any("duplicate" in x for x in vl.validate_ledger(p, AFTER, set()))


def test_pre_dir_straggler_is_flagged(tmp_path):
    # OpenCode row whose head is NOT in the post-fix set: it belongs in the
    # archive, not the active ledger -- the 2026-09-14 red-main shape.
    straggler = _row(env={"harness_head": "0000000", "arch": "aarch64"})
    p = _write(tmp_path, [straggler])
    assert any(
        "belongs in the archive" in x for x in vl.validate_ledger(p, AFTER, set())
    )


def test_non_opencode_before_row_is_not_a_straggler(tmp_path):
    # is_pre_dir only fires for OpenCode; a codex row with an old head is fine.
    r = _row(client="codex", env={"harness_head": "0000000", "arch": "aarch64"})
    p = _write(tmp_path, [r])
    assert not any(
        "belongs in the archive" in x for x in vl.validate_ledger(p, AFTER, set())
    )


def test_archive_overlap_is_flagged(tmp_path):
    r = _row()
    p = _write(tmp_path, [r])
    archive_keys = {vl._key(r)}
    assert any("overlap" in x for x in vl.validate_ledger(p, AFTER, archive_keys))


def test_arch_mismatch_is_cross_machine_contamination(tmp_path):
    # An arm64 (Mac) row in the DGX (aarch64) ledger.
    r = _row(env={"harness_head": "abc1234", "arch": "arm64"})
    p = _write(tmp_path, [r])
    assert any("cross-machine" in x for x in vl.validate_ledger(p, AFTER, set()))


def test_missing_arch_is_not_punished(tmp_path):
    # Pre-provenance rows carry no arch; silence must not be a violation.
    r = _row(env={"harness_head": "abc1234"})
    p = _write(tmp_path, [r])
    assert not any("cross-machine" in x for x in vl.validate_ledger(p, AFTER, set()))


def test_schema_valid_false_is_flagged(tmp_path):
    r = _row(schema_valid=False)
    p = _write(tmp_path, [r])
    assert any("schema_valid=false" in x for x in vl.validate_ledger(p, AFTER, set()))


def test_the_real_committed_ledgers_hold():
    """The live invariant: every committed hardware/*/results.jsonl passes. This
    is the check CI was blind to -- here it runs regardless of the runner."""
    assert vl.main([]) == 0


def test_a_two_node_row_in_the_single_node_ledger_is_flagged(tmp_path):
    """Both Sparks report aarch64, so the arch check cannot tell one Spark from
    two. A row that names its server machine must name this directory's."""
    row = _row()
    row["env"]["server_machine"] = "Cortex-X925-128GB-GB10-x2"
    got = vl.validate_ledger(_write(tmp_path, [row]), AFTER, set())
    assert any("server_machine" in x and "-x2" in x for x in got), got


def test_a_row_naming_its_own_server_machine_holds(tmp_path):
    row = _row()
    row["env"]["server_machine"] = DGX_DIR
    assert vl.validate_ledger(_write(tmp_path, [row]), AFTER, set()) == []


def test_rows_with_and_without_the_serving_image_hold(tmp_path):
    """#1516 adds `env.serving_image`; older rows lack it. A complete row
    passes the validator and the write-time schema with and without it."""
    sys.path.insert(
        0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
    )
    import results

    node = {
        "id": "sha256:aa",
        "layer_count": 42,
        "layers_sha256": "0" * 64,
        "labels": {"org.local-llm.vllm-pr-sha": "6ca1feee4" + "0" * 31},
    }
    complete = {
        "schema_version": results.SCHEMA_VERSION,
        "finished": "2026-09-14T00:10:00",
        "model": "m",
        "context_tokens": 262144,
        "excluded": False,
        "exclusion_reason": None,
        "passed": True,
        "wall_seconds": 12.5,
        "pytest": "1 passed",
        "touched_tests": False,
        "source_repo_intact": True,
    }
    new = _row(started="2026-09-14T00:00:01", **complete)
    new["env"] = {**new["env"], "serving_image": {"rank0": node, "rank1": node}}
    old = _row(started="2026-09-14T00:00:02", **complete)
    p = _write(tmp_path, [new, old])
    assert vl.validate_ledger(p, AFTER, set()) == []
    assert results.validate(new) == []
    assert results.validate(old) == []


EFFORTS = {"b": "low"}


def _argv_row(effort: str | None, **kw):
    argv = "serve --port 8888" + (f" --reasoning-effort {effort}" if effort else "")
    return _row(
        env={"harness_head": "abc1234", "arch": "aarch64", "server_argv": argv}, **kw
    )


def test_a_row_at_the_declared_effort_holds(tmp_path):
    p = _write(tmp_path, [_argv_row("low")])
    assert vl.validate_ledger(p, AFTER, set(), EFFORTS) == []


def test_a_row_at_another_effort_is_flagged(tmp_path):
    """#1745: 93 rows at high sat under a backend declared low (#1783)."""
    p = _write(tmp_path, [_argv_row("high")])
    v = vl.validate_ledger(p, AFTER, set(), EFFORTS)
    assert len(v) == 1 and "'high' != b's server_effort 'low'" in v[0]


def test_an_argv_with_no_effort_reads_unset_and_is_flagged(tmp_path):
    p = _write(tmp_path, [_argv_row(None)])
    v = vl.validate_ledger(p, AFTER, set(), EFFORTS)
    assert len(v) == 1 and "'unset'" in v[0]


def test_excluded_rows_and_rows_without_an_argv_pass(tmp_path):
    rows = [_argv_row("high", excluded=True, trial=1), _row(trial=2)]
    p = _write(tmp_path, rows)
    assert vl.validate_ledger(p, AFTER, set(), EFFORTS) == []


def test_a_backend_without_a_declaration_is_not_checked(tmp_path):
    p = _write(tmp_path, [_argv_row("high", backend="other")])
    assert vl.validate_ledger(p, AFTER, set(), EFFORTS) == []


def test_declared_efforts_reads_tasks_toml():
    efforts = vl.declared_efforts()
    assert efforts["dsv41f1214v3tfmiaaidual2xrc"] == "low"
    assert efforts["dsv41f1214v3tfmiaaidual2xrchigh"] == "high"
