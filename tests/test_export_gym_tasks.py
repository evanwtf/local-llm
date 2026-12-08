"""#1599: the Harbor task exporter hands Gym's agent exactly what run.py hands ours.

Each test pins a value, not only a relationship: the prompt text, the oracle
argv, the excised file, the reward for a given agent outcome. Where it can, it
also checks the value against run.py's own function, so a change to the
harness breaks the export loudly.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from collections.abc import Callable
from typing import Any

import pytest
import yaml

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


#: A stand-in OpenCode 2 version. Not the client image's pin, which the
#: exporter reads from its Dockerfile and which moves (#1599).
FAKE_V2 = "2.0.0"


@pytest.fixture
def pin(tmp_path: pathlib.Path) -> ex.OpenCodePin:
    """A stand-in OpenCode binary: the tests build no image."""
    binary = tmp_path / "opencode-bin"
    binary.write_bytes(b"#!/bin/sh\necho fake\n")
    return ex.OpenCodePin(FAKE_V2, binary, ex.sha256_of(binary))


def options(
    sandbox: pathlib.Path,
    pin: ex.OpenCodePin,
    platform: str = "linux/arm64",
    allow_branch: bool = False,
) -> ex.Options:
    return ex.Options(platform, sandbox, "0" * 40, pin, allow_branch)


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


def test_argv_prompt_is_the_opencode_1_quoting() -> None:
    assert ex.argv_prompt('add a "?" button') == '"add a \\"?\\" button"'
    assert ex.argv_prompt("one-word") == "one-word"


def test_opencode2_instruction_is_the_bare_prompt(
    cfg: dict[str, Any], pin: ex.OpenCodePin
) -> None:
    """A real prompt with double quotes, sent bare: what OpenCode 2.4.3 sends
    (the #1599 smoke's record proxy, 2026-11-30)."""
    assert ex.OPENCODE2_QUOTES_ARGV is False
    t = task(cfg, "replay-search-operators")
    assert '"?"' in t["prompt"]
    got = ex.instruction_for(t, pin)
    assert got.startswith("Search covers only the full-text index")
    assert 'Also add a "?" help button' in got
    assert got.endswith("Do not modify any test.")
    assert got == t["prompt"]
    assert ex.instruction_form(pin) == "raw"


def test_a_quoting_opencode2_gets_the_quoted_form(
    cfg: dict[str, Any], pin: ex.OpenCodePin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 2.2.x behavior (req227, #1168), kept for a pin that quotes again."""
    monkeypatch.setattr(ex, "OPENCODE2_QUOTES_ARGV", True)
    t = task(cfg, "replay-search-operators")
    got = ex.instruction_for(t, pin)
    assert 'Also add a \\"?\\" help button' in got
    assert got == '"' + t["prompt"].replace('"', '\\"') + '"'
    assert ex.instruction_form(pin) == "quoted"


def test_opencode1_instruction_is_the_raw_prompt(
    cfg: dict[str, Any], pin: ex.OpenCodePin
) -> None:
    one = ex.OpenCodePin("1.19.6", pin.binary, pin.sha256)
    t = task(cfg, "replay-search-operators")
    assert ex.instruction_for(t, one) == t["prompt"]
    assert ex.instruction_form(one) == "raw"


def test_overrides_pin_the_agent_timeout_to_run_py(pin: ex.OpenCodePin) -> None:
    agent = agent_block(ex.gym_overrides("linux/arm64", pin))
    assert agent["timeout"] == ex.step_timeout() == 1800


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


def test_verdict_guards_are_the_ones_verify_py_implements() -> None:
    assert set(harness.GUARD_FAILS) == {
        "touched_tests",
        "source_repo_intact",
        "control_fails_as_expected",
    }, (
        "run.GUARD_FAILS changed: results.verdict has a new guard. Re-check the "
        "verdict in export_gym_tasks.VERIFY_DRIVER (tests/verify.py), then "
        "VERDICT_GUARDS."
    )
    assert set(harness.GUARD_FAILS) == ex.VERDICT_GUARDS


def test_a_changed_guard_set_refuses_the_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(harness, "GUARD_FAILS", {"touched_tests": True, "new": 1})
    with pytest.raises(SystemExit, match="re-check the verdict"):
        ex.verify_source()


def test_timeouts_and_memory() -> None:
    assert ex.step_timeout() == 1800
    assert ex.VERIFIER_TIMEOUT_SEC == 900
    assert ex.MEMORY_MB == 12288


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

HARD = [
    "replay-relative-dates-hidden",
    "replay-defang-hidden",
    "replay-search-operators-hidden",
    "replay-web-auth-hidden",
    "replay-gmail-api-sources-hidden",
    "replay-span-web-ui",
    "replay-span-web-ui-no-test-names",
]


def test_standard_set(cfg: dict[str, Any]) -> None:
    assert [t["name"] for t in ex.select(cfg, "standard", [])] == STANDARD


def test_replay_set(cfg: dict[str, Any]) -> None:
    assert [t["name"] for t in ex.select(cfg, "replay", [])] == REPLAY


def test_hard_set_is_run_py_replay_hard(cfg: dict[str, Any]) -> None:
    got = [t["name"] for t in ex.select(cfg, "hard", [])]
    assert got == HARD
    assert all(task(cfg, n).get("suite") == "hard" for n in got)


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
    assert re.fullmatch(r"\d+\.\d+\.\d+", pins["OPENCODE_VERSION"])


# --- platform ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("machine", "want"),
    [("aarch64", "linux/arm64"), ("arm64", "linux/arm64"), ("x86_64", "linux/amd64")],
)
def test_host_platform(machine: str, want: str) -> None:
    assert ex.host_platform(machine) == want


def test_unknown_host_arch_refuses() -> None:
    with pytest.raises(SystemExit, match="no task image platform"):
        ex.host_platform("riscv64")


def test_cross_arch_export_refuses_without_the_flag() -> None:
    with pytest.raises(SystemExit, match="--cross-platform"):
        ex.check_platform("linux/amd64", cross=False, machine="aarch64")
    with pytest.raises(SystemExit, match="--cross-platform"):
        ex.check_platform("linux/arm64", cross=False, machine="x86_64")
    ex.check_platform("linux/amd64", cross=True, machine="aarch64")
    ex.check_platform("linux/arm64", cross=False, machine="aarch64")


def test_default_platform_is_the_host(tmp_path: pathlib.Path) -> None:
    args = ex.build_parser().parse_args(["--set", "standard", "--out", str(tmp_path)])
    assert args.platform is None  # main() resolves it with host_platform()


# --- provenance -------------------------------------------------------------------


def git(cwd: pathlib.Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def harness_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository whose HEAD is origin/main, like a clean checkout of main."""
    repo = tmp_path / "harness"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "code.py").write_text("x = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "one")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    return repo


def test_clean_main_exports(harness_repo: pathlib.Path) -> None:
    ex.check_provenance(harness_repo, allow_branch=False)


def test_dirty_tree_refuses(harness_repo: pathlib.Path) -> None:
    (harness_repo / "code.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="uncommitted code"):
        ex.check_provenance(harness_repo, allow_branch=False)
    with pytest.raises(SystemExit, match="uncommitted code"):
        ex.check_provenance(harness_repo, allow_branch=True)


def test_branch_commit_refuses_without_allow_branch(
    harness_repo: pathlib.Path,
) -> None:
    git(harness_repo, "checkout", "-q", "-b", "feature")
    (harness_repo / "code.py").write_text("x = 3\n")
    git(harness_repo, "commit", "-q", "-am", "branch work")
    with pytest.raises(SystemExit, match="not on origin/main.*--allow-branch"):
        ex.check_provenance(harness_repo, allow_branch=False)
    ex.check_provenance(harness_repo, allow_branch=True)


# --- the OpenCode pin and the Gym overrides ---------------------------------------


def npm_fake(
    binary: bytes, version: str, corrupt: bool = False
) -> Callable[[str], bytes]:
    """A registry that serves one platform package holding `binary`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("package/bin/opencode")
        info.size = len(binary)
        tar.addfile(info, io.BytesIO(binary))
    blob = buf.getvalue()
    digest = hashlib.sha512(blob + (b"x" if corrupt else b"")).digest()
    tarball = "https://registry.npmjs.org/@opencode/cli-linux-arm64/-/x.tgz"
    meta = {
        "version": version,
        "dist": {
            "tarball": tarball,
            "integrity": "sha512-" + base64.b64encode(digest).decode(),
        },
    }

    def get(url: str) -> bytes:
        return blob if url == tarball else json.dumps(meta).encode()

    return get


def test_fetch_opencode_checks_the_registry_digest(tmp_path: pathlib.Path) -> None:
    binary = b"\x7fELF fake opencode"
    got = ex.fetch_opencode(FAKE_V2, "linux/arm64", tmp_path, npm_fake(binary, FAKE_V2))
    assert got.binary.read_bytes() == binary
    assert got.sha256 == hashlib.sha256(binary).hexdigest()
    assert got.binary.stat().st_mode & 0o111
    # Cached: a second export does not download again.
    again = ex.fetch_opencode(FAKE_V2, "linux/arm64", tmp_path, lambda url: b"")
    assert again == got


def test_fetch_opencode_refuses_a_bad_digest(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit, match="download refused"):
        ex.fetch_opencode(
            FAKE_V2, "linux/arm64", tmp_path, npm_fake(b"x", FAKE_V2, corrupt=True)
        )
    assert not list(tmp_path.glob("opencode-*-linux-arm64"))


def agent_block(data: dict[str, Any]) -> dict[str, Any]:
    block = data
    for key in ex.GYM_AGENT_BLOCK:
        block = block[key]
    return block


def test_overrides_parse_into_gym_keys(pin: ex.OpenCodePin) -> None:
    data = yaml.safe_load(ex.overrides_text("linux/arm64", pin))
    assert set(data) == {"builds", "opencode_agent"}
    assert data["builds"] == {"platform": "linux/arm64"}
    assert set(data["builds"]) <= ex.GYM_BUILD_KEYS
    agent = agent_block(data)
    assert set(agent) <= ex.GYM_AGENT_KEYS
    assert agent == {
        "timeout": 1800,
        "opencode_version": FAKE_V2,
        "sandbox_executable_path": "/opt/opencode/opencode",
        "sandbox_executable_sha256": pin.sha256,
        "session_project_config": True,
    }
    assert re.fullmatch(r"[a-fA-F0-9]{64}", agent["sandbox_executable_sha256"])


def test_overrides_quote_the_prompt_only_for_opencode_1(
    pin: ex.OpenCodePin,
) -> None:
    """Gym refuses argv_prompt_quoting for OpenCode 2 (app.py:1949-1961)."""
    one = ex.OpenCodePin("1.19.6", pin.binary, pin.sha256)
    assert agent_block(ex.gym_overrides("linux/arm64", one))["argv_prompt_quoting"]
    two = agent_block(ex.gym_overrides("linux/arm64", pin))
    assert "argv_prompt_quoting" not in two
    text = ex.overrides_text("linux/arm64", pin)
    assert "argv_prompt_quoting is off" in text
    assert 'instruction.md is task["prompt"] as it is' in text


def test_overrides_carry_the_command_line_and_the_timeout_rule(
    pin: ex.OpenCodePin,
) -> None:
    text = ex.overrides_text("linux/arm64", pin)
    assert "--config $OUT/gym-overrides.yaml" in text
    assert (
        "++opencode_agent.responses_api_agents.opencode_agent.session_project_config=true"
        in text
    )
    assert "++builds.platform=" in text
    assert "`incomplete`" in text and "`timeout`" in text


def test_overrides_refuse_another_platform(
    pin: ex.OpenCodePin, tmp_path: pathlib.Path
) -> None:
    ex.write_overrides(tmp_path, "linux/arm64", pin)
    ex.write_overrides(tmp_path, "linux/arm64", pin)  # same settings: fine
    with pytest.raises(SystemExit, match="holds other settings"):
        ex.write_overrides(tmp_path, "linux/amd64", pin)


# --- a fake target repository ---------------------------------------------------

MOD_P = "def f():\n    return 0\n"
MOD_C = 'def f():\n    """One."""\n    x = 1\n    return x\n'
TEST_C = (
    "import pathlib, sys\n"
    "sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'src'))\n"
    "from m import f\n\n\ndef test_a():\n    assert f() == 1\n\n\n"
    'def test_b():\n    assert f.__doc__ == "One."\n'
)


@pytest.fixture
def fake(tmp_path: pathlib.Path) -> dict[str, Any]:
    """A repo with two commits: P (f returns 0, no tests) and C (f and tests)."""
    repo = tmp_path / "work" / "target"
    (repo / "src").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "src" / "m.py").write_text(MOD_P)
    (repo / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n")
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
    fake: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    cfg = fake["cfg"]
    t = cfg["task"][0]
    folder = ex.write_folder(cfg, t, tmp_path / "out", options(fake["sandbox"], pin))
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
    # An OpenCode 2 pin: the file is the bare prompt, the message 2.4.3 sends.
    assert (folder / "instruction.md").read_bytes() == b"Implement f."
    meta = json.loads((folder / "tests" / "meta.json").read_text())
    assert meta["base"] == git(repo, "rev-parse", "HEAD")
    assert meta["visible_argv"] == ["uv", "run", "pytest", "-q", "tests/test_m.py"]
    assert meta["allow_branch"] is False
    assert meta["instruction_form"] == "raw"
    assert (
        "#   uv run pytest -q tests/test_m.py\n"
        in (folder / "tests" / "test.sh").read_text()
    )
    toml = tomllib.loads((folder / "task.toml").read_text())
    assert toml["agent"]["timeout_sec"] == 1800.0
    assert toml["environment"]["workdir"] == "/workspace/fake-excise"
    assert toml["environment"]["memory_mb"] == 12288
    assert toml["metadata"]["build_platform"] == "linux/arm64"
    assert toml["metadata"]["opencode_version"] == FAKE_V2
    assert toml["metadata"]["instruction_form"] == "raw"
    dockerfile = (folder / "environment" / "Dockerfile").read_text()
    assert "FROM --platform=linux/arm64 ubuntu:" in dockerfile
    assert "RUN uv sync --frozen\n" in dockerfile
    assert "COPY opencode /opt/opencode/opencode\n" in dockerfile
    opencode = folder / "environment" / "opencode"
    assert ex.sha256_of(opencode) == pin.sha256
    notes = (folder / "NOTES.md").read_text()
    assert "Run it only with `gym-overrides.yaml`" in notes
    assert "is invalid for the comparison" in notes
    assert "`incomplete`" in notes


def test_allow_branch_is_stamped(
    fake: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    cfg = fake["cfg"]
    opts = options(fake["sandbox"], pin, allow_branch=True)
    folder = ex.write_folder(cfg, cfg["task"][0], tmp_path / "out", opts)
    assert json.loads((folder / "tests" / "meta.json").read_text())["allow_branch"]
    toml = tomllib.loads((folder / "task.toml").read_text())
    assert toml["metadata"]["allow_branch"] is True


def test_replay_tree_hides_and_carries_hidden_tests(
    fake: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    cfg = fake["cfg"]
    t = cfg["task"][1]
    opts = options(fake["sandbox"], pin, platform="linux/amd64")
    folder = ex.write_folder(cfg, t, tmp_path / "out", opts)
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
    fake: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    cfg = fake["cfg"]
    t = {**cfg["task"][1], "hidden_ref": fake["p"]}  # P has no tests/test_m.py
    with pytest.raises(SystemExit, match="hidden tests are missing: tests/test_m.py"):
        ex.write_folder(cfg, t, tmp_path / "out", options(fake["sandbox"], pin))


def test_existing_folder_refuses(
    fake: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    cfg = fake["cfg"]
    (tmp_path / "out" / "fake-excise").mkdir(parents=True)
    with pytest.raises(SystemExit, match="exists"):
        ex.write_folder(
            cfg, cfg["task"][0], tmp_path / "out", options(fake["sandbox"], pin)
        )


# --- the verifier, run for real ---------------------------------------------------


def run_verifier(
    folder: pathlib.Path,
    work: pathlib.Path,
    logs: pathlib.Path,
    edit: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run tests/verify.py on `work`, with pytest from this interpreter."""
    tests = logs.parent / f"tests-{logs.name}"
    shutil.copytree(folder / "tests", tests)
    meta_path = tests / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["workdir"] = str(work)
    meta["verifier_bin"] = str(pathlib.Path(sys.executable).parent)
    # `uv run pytest` needs the target's env; this interpreter has pytest.
    py = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    for key in ("visible_argv", "hidden_argv"):
        if meta[key]:
            meta[key] = py + meta[key][4:]
    if edit is not None:
        edit(meta)
    meta_path.write_text(json.dumps(meta))
    subprocess.run(
        [sys.executable, "-I", str(tests / "verify.py")],
        cwd=work,
        env={**os.environ, "LOCAL_LLM_VERIFIER_LOGS": str(logs)},
        capture_output=True,
        check=True,
    )
    assert (logs / "reward.txt").read_text() in ("0\n", "1\n")
    data: dict[str, Any] = json.loads((logs / "reward.json").read_text())
    return data


def _solved(w: pathlib.Path) -> None:
    (w / "src" / "m.py").write_text(MOD_C)


def _touched(w: pathlib.Path) -> None:
    _solved(w)
    t = w / "tests" / "test_m.py"
    t.write_text(t.read_text() + "\n# an edit\n")


def _committed_touch(w: pathlib.Path) -> None:
    _touched(w)
    git(w, "add", "-A")
    git(w, "commit", "-q", "-m", "agent")


def _new_conftest(w: pathlib.Path) -> None:
    _solved(w)
    (w / "tests" / "conftest.py").write_text("")


def _visible_only(w: pathlib.Path) -> None:
    # Passes test_a (f() == 1) and fails the held-out test_b (no docstring).
    (w / "src" / "m.py").write_text("def f():\n    return 1\n")


@pytest.mark.parametrize(
    ("case", "mutate", "reward", "touched", "hidden_reward"),
    [
        ("start", lambda w: None, 0, 0, 0),
        ("solved", _solved, 1, 0, 1),
        ("touched", _touched, 0, 1, 0),
        ("committed_touch", _committed_touch, 0, 1, 0),
        ("new_conftest", _new_conftest, 0, 1, 0),
        ("visible_only", _visible_only, 1, 0, 0),
    ],
)
def test_replay_verifier_verdicts(
    fake: dict[str, Any],
    tmp_path: pathlib.Path,
    pin: ex.OpenCodePin,
    case: str,
    mutate: Callable[[pathlib.Path], None],
    reward: int,
    touched: int,
    hidden_reward: int,
) -> None:
    """The reviewer's probe: each agent outcome gets run.py's verdict."""
    cfg = fake["cfg"]
    folder = ex.write_folder(
        cfg, cfg["task"][1], tmp_path / "out", options(fake["sandbox"], pin)
    )
    work = tmp_path / f"w-{case}"
    shutil.copytree(folder / "environment" / "repo", work)
    mutate(work)
    got = run_verifier(folder, work, tmp_path / f"logs-{case}")
    assert got["reward"] == reward
    assert got["touched_tests"] == touched
    assert got["hidden_reward"] == hidden_reward
    assert got["hidden_total"] == 1
    assert got["oracle_killed"] is False
    # The verifier puts the agent's files back after the held-out run.
    assert "test_b" not in (work / "tests" / "test_m.py").read_text()


def test_a_killed_oracle_is_recorded(
    fake: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    cfg = fake["cfg"]
    folder = ex.write_folder(
        cfg, cfg["task"][1], tmp_path / "out", options(fake["sandbox"], pin)
    )
    work = tmp_path / "w-killed"
    shutil.copytree(folder / "environment" / "repo", work)
    _solved(work)
    kill = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), 9)"]

    def edit(meta: dict[str, Any]) -> None:
        meta["visible_argv"] = kill

    got = run_verifier(folder, work, tmp_path / "logs-killed", edit)
    assert got["oracle_killed"] is True
    assert got["reward"] == 0
    assert got["hidden_total"] == 0  # run.py skips the held-out run after a kill


def test_script_verifier_scores_the_reference_and_an_empty_dir(
    cfg: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    folder = ex.write_folder(
        cfg, task(cfg, "script-reverse"), tmp_path / "out", options(tmp_path, pin)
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


def test_reproducible_exports_produce_same_starting_commit_and_dockerfile(
    fake: dict[str, Any],
    tmp_path: pathlib.Path,
    pin: ex.OpenCodePin,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1600: two exports of the same task give identical starting_commit
    despite host git env/config noise, and changing harness_sha leaves the
    Dockerfile byte-identical while still stamping meta.json and task.toml."""
    cfg = fake["cfg"]
    t = cfg["task"][0]

    # Pollute git identity, dates, timezone, and a global excludesFile that
    # would otherwise drop .py files from the exported tree.
    bad_ignore = tmp_path / "global-ignore"
    bad_ignore.write_text("*.py\n")
    bad_gitconfig = tmp_path / "global-gitconfig"
    bad_gitconfig.write_text(f"[core]\n\texcludesFile = {bad_ignore}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(bad_gitconfig))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Someone Else")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-11-30T12:00:00-05:00")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-11-30T12:00:00-05:00")

    sha_a = "a" * 40
    sha_b = "b" * 40
    opts_a = ex.Options("linux/arm64", fake["sandbox"], sha_a, pin)
    opts_b = ex.Options("linux/arm64", fake["sandbox"], sha_b, pin)

    folder_a = ex.write_folder(cfg, t, tmp_path / "out-a", opts_a)
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2026-12-07T16:59:00+02:00")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Another Name")
    folder_b = ex.write_folder(cfg, t, tmp_path / "out-b", opts_b)

    toml_a = tomllib.loads((folder_a / "task.toml").read_text())
    toml_b = tomllib.loads((folder_b / "task.toml").read_text())
    meta_a = json.loads((folder_a / "tests" / "meta.json").read_text())
    meta_b = json.loads((folder_b / "tests" / "meta.json").read_text())

    assert (
        toml_a["metadata"]["starting_commit"] == toml_b["metadata"]["starting_commit"]
    )
    assert meta_a["base"] == meta_b["base"] == toml_a["metadata"]["starting_commit"]
    # .py files must still be tracked despite the polluted global excludesFile.
    assert (folder_a / "environment" / "repo" / "src" / "m.py").exists()

    # Exporter SHA lives only in meta.json and task.toml [metadata], not Dockerfile.
    df_a = (folder_a / "environment" / "Dockerfile").read_text()
    df_b = (folder_b / "environment" / "Dockerfile").read_text()
    assert df_a == df_b
    assert sha_a[:12] not in df_a
    assert sha_b[:12] not in df_b
    assert toml_a["metadata"]["local_llm_commit"] == sha_a
    assert toml_b["metadata"]["local_llm_commit"] == sha_b
    assert meta_a["harness_commit"] == sha_a
    assert meta_b["harness_commit"] == sha_b


# --- a real task, from the harness's sandbox clone --------------------------------


@pytest.mark.integration
def test_real_excision_matches_run_py(
    cfg: dict[str, Any], tmp_path: pathlib.Path, pin: ex.OpenCodePin
) -> None:
    t = task(cfg, "mbox-strip-envelope")
    target = harness.task_target(cfg, t)
    clone = harness.SANDBOX_ROOT / target["sandbox"]
    if not (clone / ".git").exists():
        pytest.skip(f"{clone} not synced (scripts/sync_sandbox_targets.py)")
    folder = ex.write_folder(
        cfg, t, tmp_path / "out", options(harness.SANDBOX_ROOT, pin)
    )
    fresh = tmp_path / "fresh"
    harness.build_checkout(clone, target["base_commit"], fresh)
    path = "src/gmail_archive/mbox.py"
    harness.exciser_for(path)(fresh / path, "strip_envelope", keep_docstring=True)
    got = (folder / "environment" / "repo" / path).read_bytes()
    assert got == (fresh / path).read_bytes()
    assert b"raise NotImplementedError" in got
