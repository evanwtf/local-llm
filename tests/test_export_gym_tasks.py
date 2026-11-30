"""#1599: the Harbor task exporter hands Gym's agent exactly what run.py hands ours.

Each test pins a value, not only a relationship: the prompt text, the oracle
argv, the excised file. Where it can, it also checks the value against run.py's
own function, so a change to the harness breaks the export loudly.
"""

from __future__ import annotations

import inspect
import json
import os
import pathlib
import subprocess
import sys
import tomllib
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks" / "agent"))

import export_gym_tasks as ex
import replay

harness = ex.harness


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return ex.load_config()


def task(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in cfg["task"] if t["name"] == name)


# --- the prompt ---------------------------------------------------------------


def test_excision_instruction_is_run_py_prompt(cfg: dict[str, Any]) -> None:
    t = task(cfg, "mbox-strip-envelope")
    got = ex.prompt_for(t)
    assert got == (
        "`strip_envelope` in src/gmail_archive/mbox.py has been removed and "
        "replaced with a NotImplementedError. Implement it so the existing test "
        "suite passes. Do not modify any test."
    )
    argv = harness.opencode_argv(t, {"opencode_model": "a/b"}, "/w", major=2)
    assert argv[-1] == got


def test_replay_instruction_is_run_py_prompt(cfg: dict[str, Any]) -> None:
    t = task(cfg, "replay-mbox-separator")
    got = ex.prompt_for(t)
    assert got.startswith("An mbox writer puts a blank line before each `From_` line.")
    assert got.endswith("make it pass. Do not modify any test.")
    assert got == t["prompt"]
    argv = harness.opencode_argv(t, {"opencode_model": "a/b"}, "/w", major=2)
    assert argv[-1] == got


def test_hidden_task_prompt_keeps_the_notice(cfg: dict[str, Any]) -> None:
    got = ex.prompt_for(task(cfg, "replay-defang-hidden"))
    assert got.endswith("The check also runs tests you cannot see.")


# --- the oracle ---------------------------------------------------------------


def run_py_oracle_argv(
    monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], t: dict[str, Any]
) -> list[str]:
    """The argv run.tests_pass actually runs for `t`, captured at memcap."""
    seen: list[list[str]] = []

    def fake(cmd: list[str], **_: Any) -> tuple[Any, float, bool]:
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, "", ""), 0.0, False

    monkeypatch.setattr(harness.memcap, "run_capped", fake)
    target = harness.task_target(cfg, t)
    harness.tests_pass("/w", t["tests"], 1, target["test_command"])
    return seen[0]


@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("mbox-strip-envelope", ["uv", "run", "pytest", "-q", "tests/test_mbox.py"]),
        (
            "mbox-quoting-both-halves",
            ["uv", "run", "pytest", "-q", "tests/test_mbox.py", "tests/test_parser.py"],
        ),
        ("replay-defang", ["uv", "run", "pytest", "-q", "tests/test_web_defang.py"]),
    ],
)
def test_oracle_argv_is_tests_pass_argv(
    monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], name: str, want: list[str]
) -> None:
    t = task(cfg, name)
    got = ex.oracle_argv(cfg, t, t["tests"])
    assert got == want
    assert got == run_py_oracle_argv(monkeypatch, cfg, t)


def test_verifier_carries_run_py_source() -> None:
    src = ex.verify_source()
    for fn in (harness.oracle_touched, harness.script_checks, replay.counts):
        assert inspect.getsource(fn) in src
    assert f"ORACLE_PATHSPECS = {harness.ORACLE_PATHSPECS!r}" in src
    compile(src, "verify.py", "exec")


def test_timeouts() -> None:
    assert ex.step_timeout() == 1800
    assert ex.VERIFIER_TIMEOUT_SEC == 900


# --- selection ------------------------------------------------------------------

STANDARD = [
    "mbox-strip-envelope",
    "parser-mbox-quoting",
    "storage-blob-put",
    "parser-date",
    "mbox-scan",
    "parser-mbox-quoting-nodoc",
    "mbox-quoting-both-halves",
    "storage-put-and-sweep",
    "script-reverse",
    "script-transform",
]

REPLAY = [
    "replay-mbox-separator",
    "replay-login-throttle",
    "replay-relative-dates",
    "replay-defang",
    "replay-search-operators",
    "replay-web-auth",
    "replay-gmail-api-sources",
]


def test_standard_set(cfg: dict[str, Any]) -> None:
    assert [t["name"] for t in ex.select(cfg, "standard", [])] == STANDARD


def test_replay_set(cfg: dict[str, Any]) -> None:
    assert [t["name"] for t in ex.select(cfg, "replay", [])] == REPLAY


def test_named_tasks(cfg: dict[str, Any]) -> None:
    got = ex.select(cfg, None, ["replay-defang-hidden", "parser-date"])
    assert [t["name"] for t in got] == ["replay-defang-hidden", "parser-date"]


def test_unknown_task_refuses(cfg: dict[str, Any]) -> None:
    with pytest.raises(SystemExit, match="unknown task.*no-such-task"):
        ex.select(cfg, None, ["no-such-task"])


def test_darwin_task_refuses(cfg: dict[str, Any]) -> None:
    with pytest.raises(SystemExit, match="pinned to platform 'darwin'"):
        ex.select(cfg, None, ["swift-csv-text"])


def test_nothing_selected_refuses(cfg: dict[str, Any]) -> None:
    with pytest.raises(SystemExit, match="name a set"):
        ex.select(cfg, None, [])


def test_missing_checkout_refuses(cfg: dict[str, Any], tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit, match="target checkout .* is missing"):
        ex.source_for(cfg, task(cfg, "parser-date"), tmp_path)


def test_apt_packages_match_the_client_image() -> None:
    text = ex.CLIENT_DOCKERFILE.read_text()
    block = text.split("apt-get install -y --no-install-recommends", 1)[1]
    block = block.split("&& rm -rf", 1)[0]
    assert tuple(block.replace("\\", " ").split()) == ex.APT_PACKAGES


def test_client_pins() -> None:
    pins = ex.client_pins()
    assert pins["BASE"].startswith("ubuntu:")
    assert pins["PYTHON_VERSION"].count(".") == 2


# --- a fake target repository ---------------------------------------------------

MOD_P = "def f():\n    return 0\n"
MOD_C = 'def f():\n    """One."""\n    x = 1\n    return x\n'
TEST_C = (
    "from m import f\n\n\ndef test_a():\n    assert f() == 1\n\n\n"
    "def test_b():\n    assert f() + 1 == 2\n"
)


def git(cwd: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def fake(tmp_path: pathlib.Path) -> dict[str, Any]:
    """A repo with two commits: P (f returns 0, no tests) and C (f and tests)."""
    repo = tmp_path / "work" / "target"
    (repo / "src").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "src" / "m.py").write_text(MOD_P)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "P")
    p = git(repo, "rev-parse", "HEAD")
    (repo / "src" / "m.py").write_text(MOD_C)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_m.py").write_text(TEST_C)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "C")
    c = git(repo, "rev-parse", "HEAD")
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    for name in ("target", f"target@{c[:7]}"):
        subprocess.run(
            ["git", "clone", "-q", str(repo), str(sandbox / name)], check=True
        )
    excise = {
        "name": "fake-excise",
        "file": "src/m.py",
        "symbol": "f",
        "tests": ["tests/test_m.py"],
        "prompt": "Implement f.",
    }
    rep = {
        "name": "fake-replay",
        "kind": "replay",
        "base_commit": c,
        "revert": ["src/m.py"],
        "tests": ["tests/test_m.py"],
        "hidden_tests": ["tests/test_m.py::test_b"],
        "prompt": "Make f return 1. " + replay.HIDDEN_NOTICE,
    }
    cfg = {"repo": str(repo), "base_commit": c, "task": [excise, rep]}
    return {"cfg": cfg, "sandbox": sandbox, "p": p, "c": c, "repo": repo}


def test_excised_file_equals_run_py_excision(
    fake: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    cfg = fake["cfg"]
    t = cfg["task"][0]
    out = tmp_path / "out"
    folder = ex.write_folder(cfg, t, out, "linux/arm64", fake["sandbox"], "0" * 40)
    got = (folder / "environment" / "repo" / "src" / "m.py").read_text()
    # run.one_trial's own steps, on a fresh export.
    fresh = tmp_path / "fresh"
    harness.build_checkout(fake["repo"], fake["c"], fresh)
    harness.exciser_for("src/m.py")(fresh / "src" / "m.py", "f", keep_docstring=True)
    assert got == (fresh / "src" / "m.py").read_text()
    assert "x = 1" not in got
    assert "NotImplementedError" in got
    assert '"""One."""' in got
    # One commit, with run.py's message, and the solution is the original.
    repo = folder / "environment" / "repo"
    assert git(repo, "log", "--format=%s") == "benchmark: f removed"
    assert (folder / "solution" / "files" / "src" / "m.py").read_text() == MOD_C
    assert (folder / "instruction.md").read_bytes() == b"Implement f."
    meta = json.loads((folder / "tests" / "meta.json").read_text())
    assert meta["base"] == git(repo, "rev-parse", "HEAD")
    assert meta["visible_argv"] == ["uv", "run", "pytest", "-q", "tests/test_m.py"]
    assert (
        "#   uv run pytest -q tests/test_m.py\n"
        in (folder / "tests" / "test.sh").read_text()
    )
    toml = tomllib.loads((folder / "task.toml").read_text())
    assert toml["agent"]["timeout_sec"] == 1800.0
    assert toml["environment"]["workdir"] == "/workspace/fake-excise"
    assert toml["metadata"]["build_platform"] == "linux/arm64"
    dockerfile = (folder / "environment" / "Dockerfile").read_text()
    assert "FROM --platform=linux/arm64 ubuntu:" in dockerfile
    assert "RUN uv sync --frozen\n" in dockerfile


def test_replay_tree_hides_and_carries_hidden_tests(
    fake: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    cfg = fake["cfg"]
    t = cfg["task"][1]
    folder = ex.write_folder(
        cfg, t, tmp_path / "out", "linux/amd64", fake["sandbox"], "0" * 40
    )
    repo = folder / "environment" / "repo"
    assert (repo / "src" / "m.py").read_text() == MOD_P
    visible = (repo / "tests" / "test_m.py").read_text()
    assert "def test_a" in visible
    assert "test_b" not in visible
    assert (folder / "tests" / "hidden" / "tests" / "test_m.py").read_text() == TEST_C
    assert (folder / "solution" / "files" / "src" / "m.py").read_text() == MOD_C
    assert git(repo, "log", "--format=%s") == "benchmark: starting state"
    meta = json.loads((folder / "tests" / "meta.json").read_text())
    assert meta["hidden_argv"][-1] == "tests/test_m.py::test_b"
    assert meta["hidden_files"] == ["tests/test_m.py"]


def test_replay_without_its_hidden_tests_refuses(
    fake: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    cfg = fake["cfg"]
    t = {**cfg["task"][1], "hidden_ref": fake["p"]}  # P has no tests/test_m.py
    with pytest.raises(SystemExit, match="hidden tests are missing: tests/test_m.py"):
        ex.write_folder(
            cfg, t, tmp_path / "out", "linux/arm64", fake["sandbox"], "0" * 40
        )


def test_existing_folder_refuses(fake: dict[str, Any], tmp_path: pathlib.Path) -> None:
    cfg = fake["cfg"]
    (tmp_path / "out" / "fake-excise").mkdir(parents=True)
    with pytest.raises(SystemExit, match="exists"):
        ex.write_folder(
            cfg,
            cfg["task"][0],
            tmp_path / "out",
            "linux/arm64",
            fake["sandbox"],
            "0" * 40,
        )


# --- the verifier, run for real on a script task ----------------------------------


def run_verifier(
    folder: pathlib.Path, work: pathlib.Path, logs: pathlib.Path
) -> dict[str, Any]:
    meta_path = folder / "tests" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["workdir"] = str(work)
    meta["verifier_bin"] = str(pathlib.Path(sys.executable).parent)
    meta_path.write_text(json.dumps(meta))
    subprocess.run(
        [sys.executable, "-I", str(folder / "tests" / "verify.py")],
        cwd=work,
        env={**os.environ, "LOCAL_LLM_VERIFIER_LOGS": str(logs)},
        capture_output=True,
        check=True,
    )
    assert (logs / "reward.txt").read_text() in ("0\n", "1\n")
    data: dict[str, Any] = json.loads((logs / "reward.json").read_text())
    return data


def test_script_verifier_scores_the_reference_and_an_empty_dir(
    cfg: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    folder = ex.write_folder(
        cfg,
        task(cfg, "script-reverse"),
        tmp_path / "out",
        "linux/arm64",
        tmp_path,
        "0" * 40,
    )
    assert not (folder / "environment" / "repo").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    got = run_verifier(folder, empty, tmp_path / "logs0")
    assert got["reward"] == 0
    assert (got["visible_passed"], got["visible_total"]) == (0, 3)
    solved = tmp_path / "solved"
    solved.mkdir()
    entry, text = ex.SCRIPT_SOLUTIONS["script-reverse"]
    assert (folder / "solution" / "files" / entry).read_text() == text
    (solved / entry).write_text(text)
    got = run_verifier(folder, solved, tmp_path / "logs1")
    assert got["reward"] == 1
    assert (got["visible_passed"], got["visible_total"]) == (3, 3)


def test_script_transform_reference_passes_run_py_checks(
    cfg: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    t = task(cfg, "script-transform")
    entry, text = ex.SCRIPT_SOLUTIONS["script-transform"]
    (tmp_path / entry).write_text(text)
    passed, summary = harness.script_checks(tmp_path, entry, t["checks"], 30)
    assert passed, summary
    assert summary == "6/6 checks passed"


# --- a real task, from the harness's sandbox clone --------------------------------


@pytest.mark.integration
def test_real_excision_matches_run_py(
    cfg: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    t = task(cfg, "mbox-strip-envelope")
    target = harness.task_target(cfg, t)
    clone = harness.SANDBOX_ROOT / target["sandbox"]
    if not (clone / ".git").exists():
        pytest.skip(f"{clone} not synced (scripts/sync_sandbox_targets.py)")
    folder = ex.write_folder(
        cfg, t, tmp_path / "out", "linux/arm64", harness.SANDBOX_ROOT, "0" * 40
    )
    fresh = tmp_path / "fresh"
    harness.build_checkout(clone, target["base_commit"], fresh)
    path = "src/gmail_archive/mbox.py"
    harness.exciser_for(path)(fresh / path, "strip_envelope", keep_docstring=True)
    got = (folder / "environment" / "repo" / path).read_bytes()
    assert got == (fresh / path).read_bytes()
    assert b"raise NotImplementedError" in got
