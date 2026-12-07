"""Tests for the secondary measurements taken around a trial.

These record what the oracle cannot: whether the solution is lint-clean, whether
it type-checks, and whether it is the original body reproduced from memory. None
of them may change a verdict -- the oracle stays binary and stays the authority.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess

import grade
import pytest
import results

ORIGINAL = "    return a + b\n"


@pytest.fixture
def worktree(tmp_path: pathlib.Path) -> pathlib.Path:
    wt = tmp_path / "wt"
    (wt / "src").mkdir(parents=True)
    (wt / "src" / "m.py").write_text(
        'def add(a, b):\n    """Sum."""\n    raise NotImplementedError("x")\n'
    )
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=wt, check=True)
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "x"],
        cwd=wt,
        check=True,
    )
    return wt


def _solve(worktree: pathlib.Path, body: str) -> None:
    (worktree / "src" / "m.py").write_text(f'def add(a, b):\n    """Sum."""\n{body}')


# --- the recall detector -------------------------------------------------


def test_an_exact_reproduction_of_the_original_is_flagged(worktree):
    _solve(worktree, ORIGINAL)
    assert grade.restored_verbatim(worktree / "src/m.py", "add", ORIGINAL) is True


def test_whitespace_alone_does_not_make_it_a_different_solution(worktree):
    _solve(worktree, "    return  a + b\n")
    assert grade.restored_verbatim(worktree / "src/m.py", "add", ORIGINAL) is True


def test_a_genuinely_different_solution_is_not_flagged(worktree):
    _solve(worktree, "    total = a + b\n    return total\n")
    assert grade.restored_verbatim(worktree / "src/m.py", "add", ORIGINAL) is False


def test_an_unparseable_file_gives_no_answer_rather_than_raising(worktree):
    """The agent may leave the file broken. That is a failed trial, not a crash."""
    (worktree / "src" / "m.py").write_text("def add(a, b:\n")
    assert grade.restored_verbatim(worktree / "src/m.py", "add", ORIGINAL) is None


def test_a_still_stubbed_function_is_not_a_verbatim_restore(worktree):
    assert grade.restored_verbatim(worktree / "src/m.py", "add", ORIGINAL) is False


# --- the saved artifact --------------------------------------------------


def test_the_solution_patch_is_written_and_hashed(worktree, tmp_path):
    _solve(worktree, ORIGINAL)
    out = tmp_path / "solutions"
    got = grade.save_solution(out, "trial-1", worktree)
    assert got["solution_sha256"]
    patch = pathlib.Path(got["solution_patch"])
    assert patch.exists()
    assert "return a + b" in patch.read_text()


def test_an_untouched_worktree_yields_no_patch(worktree, tmp_path):
    """The agent changed nothing. Record that, do not write an empty file."""
    got = grade.save_solution(tmp_path / "solutions", "trial-1", worktree)
    assert got == {"solution_empty": True}


def test_two_identical_solutions_hash_the_same(worktree, tmp_path):
    """This is the point: it is how repeated verbatim output becomes visible."""
    _solve(worktree, ORIGINAL)
    a = grade.save_solution(tmp_path / "a", "t1", worktree)
    b = grade.save_solution(tmp_path / "b", "t2", worktree)
    assert a["solution_sha256"] == b["solution_sha256"]


def test_a_diff_that_is_not_utf8_is_saved_byte_for_byte(worktree, tmp_path):
    """#1091, 2026-10-20: a byte 0xfa in an agent's edit raised UnicodeDecodeError
    out of save_solution and killed a 42-trial batch at trial 24."""
    (worktree / "src" / "m.py").write_bytes(b"# caf\xfa latin-1\n")
    got = grade.save_solution(tmp_path / "solutions", "t1", worktree)
    patch = pathlib.Path(got["solution_patch"]).read_bytes()
    assert b"caf\xfa latin-1" in patch
    assert got["solution_sha256"] == hashlib.sha256(patch).hexdigest()


def test_a_utf8_patch_keeps_the_hash_it_had_before(worktree, tmp_path):
    """Hashes in the ledger were sha256(text.encode()); raw bytes must match."""
    _solve(worktree, ORIGINAL)
    got = grade.save_solution(tmp_path / "solutions", "t1", worktree)
    text = pathlib.Path(got["solution_patch"]).read_text()
    assert got["solution_sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_saving_never_raises_when_the_destination_is_unusable(worktree, tmp_path):
    _solve(worktree, ORIGINAL)
    blocker = tmp_path / "blocked"
    blocker.write_text("I am a file, not a directory")
    assert grade.save_solution(blocker, "t1", worktree) == {}


def _commit_uv_lock(worktree: pathlib.Path) -> None:
    (worktree / "uv.lock").write_text(
        'version = 1\n[options]\nexclude-newer = "0001-01-01T00:00:00Z"\n'
    )
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "l"],
        cwd=worktree,
        check=True,
    )


def _oracle_churns_uv_lock(worktree: pathlib.Path) -> None:
    # A bare `uv run` re-resolves under the machine's exclude-newer policy and
    # strips the block -- the hunk no agent wrote (#285).
    (worktree / "uv.lock").write_text("version = 1\n")


def test_uv_lock_churn_alone_reads_as_an_empty_solution(worktree, tmp_path):
    """#285: the oracle rewrites uv.lock in the tree the diff is taken from. An
    agent that wrote nothing must still read as empty, not as a one-hunk patch.
    """
    _commit_uv_lock(worktree)
    _oracle_churns_uv_lock(worktree)
    got = grade.save_solution(tmp_path / "solutions", "t1", worktree)
    assert got == {"solution_empty": True}


def test_uv_lock_churn_is_excluded_from_a_real_solution(worktree, tmp_path):
    """A real edit is still captured, minus the oracle's uv.lock hunk (#285)."""
    _commit_uv_lock(worktree)
    _solve(worktree, "    return a + b\n")
    _oracle_churns_uv_lock(worktree)
    got = grade.save_solution(tmp_path / "solutions", "t1", worktree)
    patch = pathlib.Path(got["solution_patch"]).read_text()
    assert "return a + b" in patch
    assert "uv.lock" not in patch


def test_two_empty_solutions_do_not_collide_on_the_lock_hunk(worktree, tmp_path):
    """#285: solution_sha256 collided across unrelated trials whose only content
    was the identical lock hunk. With it excluded, neither has a hash at all, so
    there is nothing to collide.
    """
    _commit_uv_lock(worktree)
    _oracle_churns_uv_lock(worktree)
    a = grade.save_solution(tmp_path / "a", "t1", worktree)
    b = grade.save_solution(tmp_path / "b", "t2", worktree)
    assert "solution_sha256" not in a
    assert "solution_sha256" not in b
    assert a == b == {"solution_empty": True}


def test_a_nested_uv_lock_is_also_excluded(worktree, tmp_path):
    """The oracle can run in a subpackage, so the churn can be nested (#285)."""
    (worktree / "pkg").mkdir()
    (worktree / "pkg" / "uv.lock").write_text('version = 1\n[options]\nx = "y"\n')
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "n"],
        cwd=worktree,
        check=True,
    )
    (worktree / "pkg" / "uv.lock").write_text("version = 1\n")
    got = grade.save_solution(tmp_path / "solutions", "t1", worktree)
    assert got == {"solution_empty": True}


# --- the gates -----------------------------------------------------------


def test_gates_report_counts_not_verdicts(worktree):
    """A gate returns numbers. Deciding what they mean is not its job."""
    got = grade.gates(worktree, timeout=60)
    assert set(got) <= {"ruff", "mypy"}
    assert all(isinstance(v, int) for v in got.values())


def test_a_missing_toolchain_is_an_absent_measurement_not_a_zero(worktree):
    """A zero here would read as "clean" and quietly become a published claim."""
    got = grade.gates(worktree, timeout=60, tools=["definitely-not-a-tool"])
    assert got == {}


def test_a_python_gate_is_absent_on_a_tree_with_no_python(tmp_path):
    """#46: ruff on a Swift tree lints nothing and reports "All checks passed",
    which counted as a clean 0 on ~1,100 Swift rows. Absent, not zero."""
    wt = tmp_path / "swift"
    (wt / "Sources").mkdir(parents=True)
    (wt / "Sources" / "X.swift").write_text("enum X {}\n")
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=wt, check=True)
    subprocess.run(["git", "add", "-A"], cwd=wt, check=True)
    assert grade.gates(wt, timeout=60) == {}


def test_a_python_gate_still_applies_to_a_python_tree(worktree):
    assert grade.gate_applies("ruff", worktree) is True
    assert grade.gate_applies("mypy", worktree) is True


def test_an_unknown_tool_is_not_filtered_by_language(tmp_path):
    """Only the tools with a known language are skipped; anything else runs."""
    assert grade.gate_applies("definitely-not-a-tool", tmp_path) is True


SWIFT_WARNING = (
    "\x1b[1m/wt/Sources/X.swift:3:9: \x1b[1;33mwarning: \x1b[1;39minitialization of"
    " immutable value 'u' was never used\x1b[0;0m\n"
    "  |         `- \x1b[1;33mwarning: \x1b[1;39minitialization of immutable value\n"
)


def test_the_swift_counter_reads_through_colour_codes():
    """#46: the compiler colours its output even into a pipe, and the colour
    codes split ": warning:" so a plain match counted 0."""
    assert grade._count_swift_warnings(SWIFT_WARNING) == 1


def test_the_swift_counter_counts_a_location_once():
    """SwiftPM can print one warning twice (per target, per caret line)."""
    assert grade._count_swift_warnings(SWIFT_WARNING * 2) == 1


def test_the_swift_counter_ignores_other_lines():
    assert grade._count_swift_warnings("Build complete! (7.15 sec)\n") == 0


def _swift_package(root: pathlib.Path, body: str) -> pathlib.Path:
    (root / "Sources" / "P").mkdir(parents=True)
    (root / "Package.swift").write_text(
        "// swift-tools-version:5.9\nimport PackageDescription\n"
        'let package = Package(name: "P", targets: [.target(name: "P")])\n'
    )
    (root / "Sources" / "P" / "P.swift").write_text(body)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root


@pytest.mark.skipif(shutil.which("swift") is None, reason="needs a swift toolchain")
def test_the_swift_gate_counts_a_real_warning(tmp_path):
    clean = _swift_package(tmp_path / "a", "public func f() -> Int { 1 }\n")
    dirty = _swift_package(tmp_path / "b", "public func f() { let u = 1 }\n")
    assert grade.gates(clean, timeout=300, tools=["swift"]) == {"swift": 0}
    assert grade.gates(dirty, timeout=300, tools=["swift"]) == {"swift": 1}


def test_the_swift_gate_does_not_apply_to_a_python_tree(worktree):
    assert grade.gate_applies("swift", worktree) is False


def test_gates_cannot_change_a_verdict():
    """The oracle is the authority. Gates ride alongside it and never into it."""
    row = {"passed": True, "excluded": False}
    clean = dict(row, gates_after={"ruff": 0, "mypy": 0}, restored_verbatim=False)
    filthy = dict(row, gates_after={"ruff": 99, "mypy": 99}, restored_verbatim=True)
    assert results.verdict(clean) is True
    assert results.verdict(filthy) is True


def test_a_gate_delta_is_computed_against_the_control_not_against_zero(worktree):
    """gmail-archive carries 18 pre-existing mypy errors. Absolutes are useless."""
    before = {"ruff": 0, "mypy": 18}
    after = {"ruff": 2, "mypy": 18}
    assert grade.delta(before, after) == {"ruff": 2, "mypy": 0}


def test_a_delta_is_absent_when_either_side_is_missing(worktree):
    assert grade.delta({}, {"ruff": 2}) == {}
    assert grade.delta({"ruff": 0}, {}) == {}
    assert grade.delta({"ruff": 0}, {"mypy": 3}) == {}


def test_every_gate_key_survives_a_round_trip_through_json(worktree, tmp_path):
    """Rows are written as JSON lines; a set or a Path would blow up at write."""
    _solve(worktree, ORIGINAL)
    row = {}
    row.update(grade.save_solution(tmp_path / "s", "t1", worktree))
    row["gates_before"] = grade.gates(worktree, timeout=60)
    row["restored_verbatim"] = grade.restored_verbatim(
        worktree / "src/m.py", "add", ORIGINAL
    )
    assert json.loads(json.dumps(row)) == row


def test_verbatim_uses_the_right_parser_for_the_language(tmp_path):
    """A Swift file handed to the Python parser raises, and `restored_verbatim`
    would report None -- an unreadable file -- rather than a real comparison.
    Silently losing the recall signal on a whole repository."""
    p = tmp_path / "X.swift"
    p.write_text("enum X {\n    static func f() -> Int {\n        return 1\n    }\n}\n")
    assert grade.restored_verbatim(p, "X.f", "\n        return 1\n    ") is True


# --- review: a later batch never overwrites an earlier patch ----------------
#
# The patch was named for the trial alone, so the next batch of the same cell
# rewrote the file. The earlier row kept its path and its hash, and the bytes
# that hash described were gone.


def test_a_second_save_of_one_trial_keeps_the_first(worktree, tmp_path):
    out = tmp_path / "solutions"
    _solve(worktree, ORIGINAL)
    first = grade.save_solution(out, "t1", worktree)
    _solve(worktree, "    return b + a\n")
    second = grade.save_solution(out, "t1", worktree)
    assert first["solution_patch"] != second["solution_patch"]
    kept = pathlib.Path(first["solution_patch"]).read_bytes()
    assert grade.hashlib.sha256(kept).hexdigest() == first["solution_sha256"]


def test_the_run_tag_names_the_patch(worktree, tmp_path):
    _solve(worktree, ORIGINAL)
    got = grade.save_solution(tmp_path / "s", "t1", worktree, tag="1.18-abc-T1Z")
    assert pathlib.Path(got["solution_patch"]).name == "t1-1.18-abc-T1Z.patch"


def test_the_patch_is_taken_against_the_base_commit(worktree, tmp_path):
    """A commit by the agent moves HEAD; the base sha does not move."""
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=worktree,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _solve(worktree, ORIGINAL)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "a"],
        cwd=worktree,
        check=True,
    )
    got = grade.save_solution(tmp_path / "s", "t1", worktree, base=base)
    assert "return a + b" in pathlib.Path(got["solution_patch"]).read_text()


def test_gates_scrubs_uv_project_environment_and_keeps_uv_frozen(
    worktree, monkeypatch, tmp_path
):
    """#1601: grade.gates must not inherit UV_PROJECT_ENVIRONMENT=/opt/harness-venv."""
    import os
    import types

    import env_scrub

    harness_bin = tmp_path / "harness" / "bin"
    harness_bin.mkdir(parents=True)
    trial_bin = worktree / ".venv" / "bin"
    trial_bin.mkdir(parents=True)
    monkeypatch.setattr(env_scrub, "harness_venv_bin", lambda: harness_bin)
    monkeypatch.setenv("PATH", f"{harness_bin}{os.pathsep}/usr/bin")
    for key in env_scrub.LEAKY_ENV:
        monkeypatch.setenv(key, "/opt/harness-venv")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "/opt/uv/python")

    seen: dict[str, object] = {}

    def fake_run(argv, **kw):
        seen["env"] = kw.get("env")
        return types.SimpleNamespace(returncode=0, stdout="[]\n", stderr="")

    monkeypatch.setattr(grade.subprocess, "run", fake_run)
    got = grade.gates(worktree, timeout=30, tools=["ruff"])
    assert got == {"ruff": 0}
    env = seen["env"]
    assert isinstance(env, dict)
    assert env["UV_FROZEN"] == "1"
    assert env["UV_PYTHON_INSTALL_DIR"] == "/opt/uv/python"
    for key in env_scrub.LEAKY_ENV:
        if key == "UV_FROZEN":
            continue
        assert key not in env, f"{key} leaked into grade.gates"
    path_parts = env["PATH"].split(os.pathsep)
    assert str(harness_bin) not in path_parts
    assert path_parts[0] == str(trial_bin)
