"""Tests for the evidence verifier (#160).

The verifier re-runs commands written by another agent, which makes it a small
execution engine pointed at this machine. The wrong answer here is a finding
that looks attributed but is not, or a verification that mutates the machine it
is supposed to be reading. So the tests pin the two boundaries: the schema
refuses an unattributed finding, and the argv gate refuses anything that is
not a read.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "lib"))
sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
)

import agent_identity
import preflight

import evidence

REPO = pathlib.Path(__file__).resolve().parents[1]
DOGFOOD = REPO / "evidence" / "0209-stale-not-broken.json"
#: #209: 0078 is DOGFOOD's predecessor, kept as written and marked superseded.
SUPERSEDED = REPO / "evidence" / "0078-stale-not-broken.json"


def _finding(**overrides) -> dict:
    base = {
        "schema": evidence.SCHEMA,
        "task": "t",
        "issue": 1,
        "agent": "opus-llama",
        "agent_model": "claude-opus-5",
        "agent_effort": "high",
        "statement": "s",
        "claims": [],
    }
    base.update(overrides)
    return base


def _write(tmp_path: pathlib.Path, body: dict) -> pathlib.Path:
    p = tmp_path / "finding.json"
    p.write_text(json.dumps(body))
    return p


def test_load_rejects_missing_identity_keys(tmp_path):
    """A finding that cannot say who produced it is not a finding (#160)."""
    for key in ("agent", "agent_model", "agent_effort"):
        body = _finding()
        del body[key]
        with pytest.raises(evidence.Refused, match=key):
            evidence.load_finding(_write(tmp_path, body))


def test_load_rejects_unidentified_agent(tmp_path):
    """An unattributed finding is worth less than no finding."""
    body = _finding(agent="unidentified")
    with pytest.raises(evidence.Refused, match="unattributed"):
        evidence.load_finding(_write(tmp_path, body))


def test_load_rejects_wrong_schema(tmp_path):
    body = _finding(schema="local-llm/evidence-1")
    with pytest.raises(evidence.Refused, match="schema"):
        evidence.load_finding(_write(tmp_path, body))


def test_new_refuses_when_identity_unidentified(tmp_path, monkeypatch):
    """The write path must refuse, not write a blank (#160 amendment 1)."""
    for var in (
        agent_identity.AGENT_VAR,
        agent_identity.MODEL_VAR,
        agent_identity.EFFORT_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    out = tmp_path / "finding.json"
    assert evidence.new_finding(1, "t", out) == 2
    assert not out.exists(), "an unattributed finding must not be written"


def test_new_writes_skeleton_with_identity(tmp_path, monkeypatch):
    """The identity lands in the artifact, taken from the environment."""
    monkeypatch.setenv(agent_identity.AGENT_VAR, "opus-llama")
    monkeypatch.setenv(agent_identity.MODEL_VAR, "claude-opus-5")
    monkeypatch.setenv(agent_identity.EFFORT_VAR, "high")
    out = tmp_path / "finding.json"
    assert evidence.new_finding(158, "A", out) == 0
    got = json.loads(out.read_text())
    assert got["agent"] == "opus-llama"
    assert got["agent_model"] == "claude-opus-5"
    assert got["agent_effort"] == "high"
    assert got["schema"] == evidence.SCHEMA


def test_gate_refuses_denylisted_rm():
    """rm is denylisted even though it is not in the reader allowlist."""
    claim = {"id": "x", "argv": ["rm", "-rf", "/"]}
    with pytest.raises(evidence.Refused, match="denylisted"):
        evidence.gate_argv(claim)


def test_gate_refuses_git_push():
    """git is allowed, but only its read verbs -- push is absent."""
    claim = {"id": "x", "argv": ["git", "push", "origin", "main"]}
    with pytest.raises(evidence.Refused, match="not a read-only verb"):
        evidence.gate_argv(claim)


def test_gate_refuses_gh_entirely():
    """gh is denylisted wholesale: its API verbs blur read and write."""
    claim = {"id": "x", "argv": ["gh", "issue", "view", "1"]}
    with pytest.raises(evidence.Refused, match="denylisted entirely"):
        evidence.gate_argv(claim)


def test_gate_refuses_run_py():
    """run.py is denylisted: a verifier that can launch trials is a runner."""
    claim = {"id": "x", "argv": ["run.py", "--task", "A"]}
    with pytest.raises(evidence.Refused, match="denylisted"):
        evidence.gate_argv(claim)


def test_gate_refuses_a_non_reader():
    """A tool not in the allowlist is refused, not discussed."""
    claim = {"id": "x", "argv": ["python", "-c", "print(1)"]}
    with pytest.raises(evidence.Refused, match="allowlist"):
        evidence.gate_argv(claim)


def test_gate_allows_git_log():
    """A read-only git verb passes the gate."""
    claim = {"id": "x", "argv": ["git", "log", "-1", "35a8f59"]}
    evidence.gate_argv(claim)  # must not raise


def test_dogfood_lints_clean():
    """The dogfood artifact and its superseded predecessor both lint (#209)."""
    finding = evidence.load_finding(DOGFOOD)
    assert finding["schema"] == evidence.SCHEMA
    assert finding["agent"] == "opus"
    original = evidence.load_finding(SUPERSEDED)
    assert original["schema"] == evidence.SCHEMA
    assert original["agent"] == "glm-5.3"
    assert original["superseded_by"] == DOGFOOD.name


def test_verify_dogfood_passes(monkeypatch):
    """The dogfood claims reproduce: the finding is not stale."""
    monkeypatch.setattr(preflight, "read_lock", lambda *a, **k: None)
    assert evidence.verify(evidence.load_finding(DOGFOOD), DOGFOOD, False) == 0


def test_a_superseded_finding_is_reported_and_never_rerun(monkeypatch, caplog):
    import logging

    def rerun(claim, repo):
        raise AssertionError(f"superseded finding re-ran {claim['id']}")

    monkeypatch.setattr(preflight, "read_lock", lambda *a, **k: None)
    monkeypatch.setattr(evidence, "run_claim", rerun)
    finding = evidence.load_finding(SUPERSEDED)
    with caplog.at_level(logging.INFO):
        assert evidence.verify(finding, SUPERSEDED, False) == 0
    assert "SUPERSEDED by 0209-stale-not-broken.json" in caplog.text


def test_superseded_by_must_name_a_finding_beside_it(tmp_path):
    import json

    import pytest

    data = json.loads(SUPERSEDED.read_text())
    data["superseded_by"] = "no-such-finding.json"
    moved = tmp_path / SUPERSEDED.name
    moved.write_text(json.dumps(data))
    with pytest.raises(evidence.Refused, match="superseded_by"):
        evidence.load_finding(moved)


def test_compose_reports_naive_against_aware_instead_of_raising(monkeypatch):
    # #209: a ledger read gained an offset while its operand, a git log with a
    # naive --date format, did not. `<` on those raised TypeError and took the
    # whole verify down; it must be one failed comparison instead.
    stdout = {"row": "2026-09-01T08:15:17-0400", "commit": "2026-09-01T17:42:29"}
    monkeypatch.setattr(
        evidence, "run_claim", lambda claim, repo: {"stdout": stdout[claim["id"]]}
    )
    claim = {"id": "c", "compose": {"lt": [["row", "commit"]]}}
    by_id = {"row": {"id": "row"}, "commit": {"id": "commit"}}
    failures, _ = evidence.run_compose(claim, by_id, REPO)
    assert len(failures) == 1
    assert "offset" in failures[0]


def _command_claim(**overrides) -> dict:
    base = {
        "id": "c",
        "statement": "s",
        "argv": ["git", "rev-parse", "--is-inside-work-tree"],
        # A real directory on any host: a machine-bound claim skips the
        # cwd_repo_rel path and runs this literally, so a hardcoded path
        # from one machine fails everywhere else.
        "cwd": str(pathlib.Path(__file__).resolve().parents[1]),
        "cwd_repo_rel": ".",
        "readonly": True,
        "cost": "cheap",
        "expect": {"exit": 0, "stdout_equals": "true"},
        "observed": {"exit": 0, "stdout": "true"},
        "expect_authored": "post-hoc",
        "falsifier": "f",
    }
    base.update(overrides)
    return base


def test_load_rejects_claim_with_neither_cwd_rel_nor_machine(tmp_path):
    """An absolute cwd with no portable form and no machine marker is refused.

    This is the CI-red defect: a claim whose cwd is machine-absolute, with
    neither a repo-relative form nor a machine it is bound to, cannot be
    verified on any host but its own and does not say which one that is.
    """
    body = _finding(claims=[_command_claim(cwd_repo_rel=None, machine=None)])
    with pytest.raises(
        evidence.Refused, match="neither cwd_repo_rel nor a machine marker"
    ):
        evidence.load_finding(_write(tmp_path, body))


def test_load_rejects_cwd_rel_escaping_repo(tmp_path):
    """cwd_repo_rel must stay inside the repo -- no absolute, no .."""
    for bad in ("/etc", "../outside"):
        body = _finding(claims=[_command_claim(cwd_repo_rel=bad)])
        with pytest.raises(evidence.Refused, match="repo-relative"):
            evidence.load_finding(_write(tmp_path, body))


def test_verify_portable_claim_runs_on_any_host(monkeypatch):
    """A claim with cwd_repo_rel verifies against the verifier's own checkout."""
    monkeypatch.setattr(preflight, "read_lock", lambda *a, **k: None)
    body = _finding(claims=[_command_claim()])
    assert evidence.verify(body, pathlib.Path("/x/finding.json"), False) == 0


def test_verify_machine_bound_skips_off_host(monkeypatch, caplog):
    """A machine-bound claim skips on a host that is not its own, and says so."""
    monkeypatch.setattr(preflight, "read_lock", lambda *a, **k: None)
    monkeypatch.setattr(evidence, "_current_machine", lambda: "this-host")
    claim = _command_claim(
        cwd_repo_rel=None,
        machine="other-host",
        argv=["cat", "/definitely/not/here"],
    )
    body = _finding(claims=[claim])
    with caplog.at_level("INFO", logger="evidence"):
        assert evidence.verify(body, pathlib.Path("/x/finding.json"), False) == 0
    assert any("machine-bound to other-host" in r.getMessage() for r in caplog.records)
    assert any(
        "0 verified, 1 skipped (machine-bound), 0 failed" in r.getMessage()
        for r in caplog.records
    )


def test_verify_machine_bound_runs_on_own_host(monkeypatch):
    """A machine-bound claim runs on its own host."""
    monkeypatch.setattr(preflight, "read_lock", lambda *a, **k: None)
    monkeypatch.setattr(evidence, "_current_machine", lambda: "this-host")
    claim = _command_claim(cwd_repo_rel=None, machine="this-host")
    body = _finding(claims=[claim])
    assert evidence.verify(body, pathlib.Path("/x/finding.json"), False) == 0


def test_lint_rejects_claim_enumerating_more_than_observed_lines(tmp_path):
    """A claim that enumerates more line numbers than its command returns
    lines is conflating predicates -- the #172 defect.

    The rule is a cross-check between two fields of the same claim: the
    declared `enumerates` count must not exceed the line count its own argv
    returns in observed. It only runs when observed is populated.
    """
    observed_lines = "\n".join(f"9ab70534:ds4_metal.m:{n}:x" for n in range(1, 17))
    body = _finding(
        claims=[
            _command_claim(
                statement="20 gates: ds4_metal.m:10000",
                enumerates=[10000 + i for i in range(20)],
                observed={"exit": 0, "stdout": observed_lines},
            )
        ]
    )
    with pytest.raises(evidence.Refused, match="enumerates"):
        evidence.load_finding(_write(tmp_path, body))


def test_lint_requires_enumerates_when_statement_cites_a_source_line(tmp_path):
    """A claim that cites a source line must declare what its command produced.

    The requirement is triggered by the citation, so a claim cannot dodge it by
    staying silent -- the #172 claim cited ds4.c and ds4_metal.m, so it would
    have been required to declare, and its 20 against 16 would have failed.
    """
    body = _finding(
        claims=[
            _command_claim(
                statement="the gate at ds4_metal.m:10000 is pre-M5-only",
                observed={"exit": 0, "stdout": "9ab70534:ds4_metal.m:10000:x"},
            )
        ]
    )
    with pytest.raises(evidence.Refused, match="does not declare enumerates"):
        evidence.load_finding(_write(tmp_path, body))


def test_lint_ignores_bare_numbers_that_are_not_citations(tmp_path):
    """A statement full of numbers but no source citation is not triggered.

    "ctx 65536" and "the year 2026" are numbers, not citations. A rule that
    fires on them makes authors lie in a declaration field to get past it --
    the false-positive class the source-citation trigger exists to exclude.
    """
    body = _finding(
        claims=[
            _command_claim(
                statement=("six context sizes: 2048, 4096, 8192, 16384, 32768, 65536"),
                observed={"exit": 0, "stdout": "x"},
            )
        ]
    )
    # No source citation, so no enumerates required: passes.
    assert evidence.load_finding(_write(tmp_path, body))["schema"] == evidence.SCHEMA


def test_lint_accepts_claim_declaring_enumerates_and_context_lines(tmp_path):
    """A claim declares what its command produced and which citations are
    references. The comparison is against `enumerates`, which is exact.
    """
    observed_lines = "\n".join(f"9ab70534:ds4_metal.m:{n}:x" for n in range(1, 17))
    body = _finding(
        claims=[
            _command_claim(
                statement=(
                    "16 gates: ds4_metal.m:10000, ds4_metal.m:10001, "
                    "ds4_metal.m:10002, ds4_metal.m:10003, ds4_metal.m:10004, "
                    "ds4_metal.m:10005, ds4_metal.m:10006, ds4_metal.m:10007, "
                    "ds4_metal.m:10008, ds4_metal.m:10009, ds4_metal.m:10010, "
                    "ds4_metal.m:10011, ds4_metal.m:10012, ds4_metal.m:10013, "
                    "ds4_metal.m:10014, ds4_metal.m:10015"
                ),
                enumerates=[10000 + i for i in range(16)],
                context_lines=[10016, 10017, 10018, 10019],
                observed={"exit": 0, "stdout": observed_lines},
            )
        ]
    )
    # 16 enumerated == 16 produced: passes.
    assert evidence.load_finding(_write(tmp_path, body))["schema"] == evidence.SCHEMA


# --- #176: every cited line number is declared exactly once ------------------
#
# `enumerates: []` satisfied the count rule by declaring nothing. Each line
# number a citation names must now appear in exactly one of `enumerates` or
# `context_lines`.


def _citing_claim(statement, enumerates, context_lines):
    return _command_claim(
        statement=statement,
        enumerates=enumerates,
        context_lines=context_lines,
        observed={"exit": 0, "stdout": "9ab70534:ds4_metal.m:10000:x"},
    )


def test_lint_rejects_a_cited_line_declared_nowhere(tmp_path):
    body = _finding(
        claims=[_citing_claim("the gate at ds4_metal.m:10000 is pre-M5-only", [], [])]
    )
    with pytest.raises(evidence.Refused, match="10000"):
        evidence.load_finding(_write(tmp_path, body))


def test_lint_rejects_a_cited_line_declared_in_both_fields(tmp_path):
    body = _finding(
        claims=[
            _citing_claim(
                "the gate at ds4_metal.m:10000 is pre-M5-only", [10000], [10000]
            )
        ]
    )
    with pytest.raises(evidence.Refused, match="both"):
        evidence.load_finding(_write(tmp_path, body))


def test_lint_accepts_a_reference_citation_in_context_lines(tmp_path):
    """The 0162-metal-diff.json `hc-fusion-pre-m5` shape."""
    body = _finding(
        claims=[_citing_claim("fused at ds4_metal.m:3599 before M5", [], [3599])]
    )
    assert evidence.load_finding(_write(tmp_path, body))["schema"] == evidence.SCHEMA


def test_lint_accepts_two_reference_citations(tmp_path):
    """The 0162-metal-diff.json `ported-m5-flash-attn` shape."""
    body = _finding(
        claims=[
            _citing_claim(
                "ported from ds4_metal.m:3619 to ds4_metal.m:36769",
                [],
                [3619, 36769],
            )
        ]
    )
    assert evidence.load_finding(_write(tmp_path, body))["schema"] == evidence.SCHEMA


def test_lint_rejects_context_lines_that_are_not_ints(tmp_path):
    """context_lines must be a list of ints -- a string is a silent no-op."""
    body = _finding(
        claims=[
            _command_claim(
                statement="the gate at ds4_metal.m:10000 is pre-M5-only",
                enumerates=[10000],
                context_lines=["10000"],
                observed={"exit": 0, "stdout": "9ab70534:ds4_metal.m:10000:x"},
            )
        ]
    )
    with pytest.raises(evidence.Refused, match="context_lines"):
        evidence.load_finding(_write(tmp_path, body))


def test_0169_taxonomy_lints_clean():
    """The corrected #169 taxonomy passes the enumerated-vs-observed check.

    The bug that motivated the rule was this artifact's first form: it
    enumerated 20 optimizations against a command that returned 16 lines. The
    corrected form, one claim per family with the grep output in observed,
    must pass.
    """
    finding = evidence.load_finding(REPO / "evidence" / "0169-device-gate-table.json")
    assert finding["schema"] == evidence.SCHEMA
