#!/usr/bin/env python3
"""Benchmark local models, and the agent clients that drive them.

Each trial hollows out one function in a real repository, hands the repo to an
agent client running against one backend, and then runs the repository's own
test suite. The suite is the oracle: pass or fail, no rubric, no judge model.

    uv run benchmarks/agent/run.py --trials 3
    uv run benchmarks/agent/run.py --backend qwen --task mbox-strip-envelope
    uv run benchmarks/agent/run.py --dry-run      # verify tasks, run no agent

    # Two clients, interleaved per task so server drift hits both equally:
    uv run benchmarks/agent/run.py --backend ds4 --client claude --client codex

Two axes: `--backend` selects the model and server, `--client` the agent
harness (claude, opencode, codex). They interact -- no client is fastest on
every backend -- so both belong in any conclusion.

Each trial runs in a standalone copy of the pinned commit, exported with
`git archive`, whose only commit is the already-excised state. There is no
shared object store and no path back to the source repo: an agent can neither
recover the original body from history nor reach the operator's checkout.

Results append to results.jsonl. Nothing is overwritten, so runs accumulate.
"""

import argparse
import atexit
import configparser
import functools
import hashlib
import json
import logging
import os
import pathlib
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, ClassVar, cast
from urllib.parse import urlparse

# node_image lives in scripts/, which is not on the default import path
# (#1516); timeout_policy.py reaches gpu_utilization the same way.
_SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import client_ttft
import dirfix
import ds4_route
import engine_identity
import engine_ttft
import env_scrub
import excise
import grade
import machine_header
import memcap
import mtp_timing
import mtplx_trace
import node_image
import opencode_config
import plausibility
import prefill_failures
import preflight
import provenance
import remote
import replay
import results
import runtimes
import screening
import shim_strip
import smoke
import swift_excise
import timeout_policy
import vllm_spec

logger = logging.getLogger("agent-bench")
HERE = pathlib.Path(__file__).parent
RESULTS = results.default_path()
# Outside the repo on purpose: transcripts carry file contents the agent
# read, and this repo does not commit prompts.
DEFAULT_CLIENT_LOG = "~/bench-logs"
DEFAULT_SOLUTIONS = "~/bench-solutions"
# Gates are cheap next to a trial -- ruff is under a second, mypy runs cold in
# a fresh worktree and still finishes in seconds -- but they must never be the
# thing that hangs a run, so they get their own short deadline.
GATE_TIMEOUT = 300
# The oracle's own deadline. A passing excision oracle finishes in about 0.1s
# ("17 passed in 0.09s"), so this is already three orders of magnitude of
# headroom. It previously inherited the agent's --timeout of 1800s, which let a
# runaway test run hold 49 GB for half an hour (#82).
ORACLE_TIMEOUT = 300
# The oracle's memory ceiling. A passing run on these tasks stays well under a
# gigabyte; 8 GiB is generous and would have stopped the 49 GB run in #82 before
# the machine reached swap. A timeout shortens an outage, a cap prevents one.
ORACLE_MEM_CAP_GIB = 8.0

# The AGENT phase's memory ceiling (#379). The oracle has had a cap since #82;
# the client phase did not, and on 2026-09-14 a model-written solution the agent
# executed grew to ~51 GiB and drove a GLOBAL OOM that evicted the model server
# and killed the run. The client (opencode) plus a legitimate task stays in low
# single-digit GiB, so 24 GiB is generous headroom while still catching a runaway
# far below the box's 122 GiB -- a local kill of one trial instead of a box-wide
# outage. Override with LOCAL_LLM_CLIENT_MEM_CAP_GIB (0 disables).
#
# Inside a container with a memory limit the watcher is off by default and
# the kernel enforces the limit (#680, memcap.default_client_cap_gib).
#
# This poll-based cap is a BACKSTOP, not the hard bound: it must be budgeted
# against *free* headroom, not total RAM. With a large model server resident
# in the same box (e.g. Flash-Next ~98 GiB), 24 GiB on top can still exceed
# free memory -- so the authoritative bound is the per-cgroup MemoryMax on
# claude-bg.service plus moving model servers into their own cgroup (the
# config-lane fixes in #379). The watchdog also samples every ~2s while a cap is
# active (DEFAULT_MEM_POLL_SECS), so overshoot past the cap is ~1 GiB, not the
# ~7.5 GiB a 15s poll would allow.
CLIENT_MEM_CAP_GIB = memcap.default_client_cap_gib()

#: The DGX server watcher's floor (`scripts/dgx_server.py MEM_FLOOR_GIB`,
#: #456). Below it the watcher stops the model server, so a trial's cap must
#: leave the pool above it even when the trial spends the whole cap (#485).
SERVER_FLOOR_GIB = 14.0

#: Slack between a capped trial and the server floor. It must be MORE than 3:
#: on 2026-09-17 the headroom was exactly 3 GiB (41 - 24 - 14) and the server
#: watcher still fired 12 s after the client cap, because the memcap polls every
#: ~2 s (about 1 GiB of overshoot) and a private /tmp is a tmpfs whose files are
#: RAM, as is the page cache the trial pulls in. A legitimate trial peaks under
#: 1 GiB, so the cap is the knob to turn, not this.
HEADROOM_MARGIN_GIB = 4.0


def run(
    cmd: Sequence[str],
    cwd: str | pathlib.Path | None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    # stdin must be closed, not inherited. `codex exec` prints "Reading
    # additional input from stdin..." and blocks forever on an inherited stdin
    # that never reaches EOF -- it hung a trial for 11 minutes before this was
    # found. Any agent client may do the same; none of them should be waiting
    # on input here.
    return subprocess.run(  # noqa: PLW1510
        cmd,
        cwd=cwd,
        env=env,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        # Agent output can hold bytes that are not UTF-8. A strict decode
        # raises inside communicate() and ends the batch (#1091, #1189).
        errors="replace",
    )


def git(args: Sequence[str], cwd: str | pathlib.Path) -> str:
    r = run(["git", *args], cwd)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


# The guards results.verdict() checks after the oracle, with the value that
# fails each one.
GUARD_FAILS = {
    "touched_tests": True,
    "source_repo_intact": False,
    "control_fails_as_expected": False,
}


def outcome_word(result: dict[str, Any]) -> str:
    """PASS or FAIL for the per-trial log line, from the verdict.

    The oracle alone is not the verdict: a suite that passed after the agent
    edited its tests is a failure. The log said PASS for one (#1143,
    search-operators #2), so name the guard that failed.
    """
    if result.get("dry_run"):
        return "DRY RUN"
    if results.verdict(result):
        return "PASS"
    if not result.get("passed"):
        return "FAIL"
    failed = [k for k, bad in GUARD_FAILS.items() if result.get(k) is bad]
    return f"FAIL (suite passed; {', '.join(failed)})"


# Which excision implementation reads which language. Dispatching on the file
# extension rather than guessing: handing a .swift file to the Python `ast`
# parser does not crash, it finds nothing -- and a task that excises nothing
# leaves the control check passing, which records a broken task as a valid one.
EXCISERS = {".py": excise, ".swift": swift_excise}


def exciser_for(path: str | pathlib.PurePath) -> Callable[..., Any]:
    """The excision module for a source file, by extension."""
    suffix = pathlib.PurePath(path).suffix
    module = EXCISERS.get(suffix)
    if module is None:
        raise ValueError(f"no excision support for {suffix!r} ({path})")
    return cast(Callable[..., Any], module.excise)


def task_target(cfg: dict[str, Any], task: dict[str, Any]) -> dict[str, str]:
    """Where this task's repo, commit and test command come from.

    A task may name its own; otherwise it inherits the file-level defaults.
    Inheritance matters: 558 recorded rows name tasks defined before this
    existed, and a task name has to keep meaning what it meant.

    `sandbox` names the harness's clone under sandbox/ (#146). Tasks share
    their repository's clone, `sandbox/<name>`, pinned at the one commit
    those tasks agree on. A replay task (#714) pins a commit of its own, so it
    gets its own clone, `sandbox/<name>@<sha7>`: one checkout cannot sit at two
    commits, and keying the replay clones apart leaves every existing task's
    clone, and every client that already synced it, exactly as it was.
    """
    repo = task.get("repo", cfg["repo"])
    commit = task.get("base_commit", cfg["base_commit"])
    name = pathlib.Path(repo).name
    return {
        "repo": repo,
        "base_commit": commit,
        "test_command": task.get(
            "test_command", cfg.get("test_command", "uv run pytest -q")
        ),
        "sandbox": f"{name}@{commit[:7]}" if replay.is_replay(task) else name,
    }


def tasks_missing_targets(
    cfg: dict[str, Any], tasks: Iterable[dict[str, Any]]
) -> dict[str, pathlib.Path]:
    """Tasks whose target repository is not on this machine, name -> path.

    A task names the repository it is excised from, and no machine holds every
    one: the swift-* tasks target ~/git/monitor, which is on the laptop and
    not on the Ryzen box. Before this, an absent target surfaced only when
    preflight ran `git status` inside it -- a FileNotFoundError naming a path
    but not the task that wanted it, raised after the batch was already
    assembled (#269).

    Presence is the test, not readability: a path that exists but is not a
    repository fails later with git's own message, which is the accurate one.
    """
    missing = {}
    for task in tasks:
        repo = pathlib.Path(task_target(cfg, task)["repo"]).expanduser()
        if not repo.is_dir():
            missing[task["name"]] = repo
    return missing


def select_replay(
    tasks: list[dict[str, Any]], cfg: dict[str, Any], args: Any
) -> list[dict[str, Any]]:
    """Apply the replay-task (#714) gate to an already-selected task list.

    Replay tasks are opt-in: out of the default matrix, in with `--replay`
    (all of them) or `--task NAME`. Two reasons. They are a new class whose
    rows must not quietly join the 10-task matrix every existing comparison
    is taken over; and each pins its own commit of a repository the default
    matrix also pins, which only the sandbox layout can serve -- the legacy
    layout parks and resets the operator's one checkout, and one checkout
    cannot be at two commits. So a replay task under `--targets legacy`
    refuses rather than resetting the operator's tree to a feature commit.

    Every selected replay task is validated here too, so a malformed
    definition stops the batch before a trial is spent on it.
    """
    wanted = set(args.task or [])
    # --replay is the #714 set and --replay-hard the #726 one: a batch taken
    # with --replay before the harder tasks existed runs the same tasks now.
    suites = {
        s
        for s, on in (
            ("714", getattr(args, "replay", False)),
            ("hard", getattr(args, "replay_hard", False)),
        )
        if on
    }
    if suites:
        # The replay tasks, plus whatever --task named -- not the default
        # matrix as well, which is what an unfiltered `tasks` holds here.
        tasks = [
            t
            for t in cfg["task"]
            if (replay.is_replay(t) and replay.suite(t) in suites)
            or t["name"] in wanted
        ]
    elif not wanted:
        for t in tasks:
            if replay.is_replay(t):
                logger.info(
                    "skipping task %s: a replay task (#714); select it with "
                    "--replay or --task",
                    t["name"],
                )
        tasks = [t for t in tasks if not replay.is_replay(t)]
    chosen = [t for t in tasks if replay.is_replay(t)]
    for t in chosen:
        if errors := replay.validate(t):
            raise SystemExit("\n".join(errors))
    if chosen and args.targets != "sandbox":
        raise SystemExit(
            "replay tasks need --targets sandbox: each pins its own commit "
            f"({', '.join(t['name'] for t in chosen)}), and the legacy layout "
            "would reset the operator's checkout to it. Sync the clones with "
            "uv run python scripts/sync_sandbox_targets.py"
        )
    return tasks


def script_checks(
    worktree: str | pathlib.Path,
    entrypoint: str,
    checks: Sequence[Sequence[str | Sequence[str]]],
    timeout: float,
) -> tuple[bool, str]:
    """Oracle for a script task: run the thing and look at what it prints.

    Returns (passed, summary), matching tests_pass() so both kinds of task
    share a call site.

    This is a different measurement from the excision tasks. There, the agent
    is handed a repository, a failing suite and a function signature, and has
    only to fill in a body. Here it starts with an empty directory and must
    produce a runnable artifact: the right filename, an argv read, and output
    on stdout. Trivial logic, real boilerplate -- and the boilerplate is the
    part that is never tested when scaffolding already exists.

    Two properties are recorded separately, because conflating them would
    measure formatting compliance as if it were capability:

      * `passed` compares stripped stdout, so a missing trailing newline does
        not fail an otherwise correct script.
      * `exact` notes whether the output matched byte for byte, newline
        included, since the prompt does ask for it.

    The checked inputs are NOT the input shown in the prompt. A script that
    hardcodes the demonstrated case fails here, the same rule the smoke probes
    follow.

    A check's first element is either a single argument or a list of them, so a
    task with flags (`script-transform`) uses the same oracle as one with a
    bare positional (`script-reverse`). It is never shell-interpreted: argv is
    passed as a list, so an input containing a space is one argument.
    """
    script = pathlib.Path(worktree) / entrypoint
    if not script.exists():
        return False, f"{entrypoint} was never created"

    env = clean_env()
    failures = []
    exact = True
    for arg, want in checks:
        argv = [arg] if isinstance(arg, str) else list(arg)
        try:
            proc = subprocess.run(
                ["python3", entrypoint, *argv],
                cwd=worktree,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"{entrypoint} {' '.join(argv)!r} timed out"
        got = proc.stdout
        if proc.returncode != 0:
            # The right stdout from a process that then crashed or exited
            # nonzero is not a working command-line tool. The return code was
            # never read, so a script that printed and raised passed.
            shown = " ".join(argv)
            tail = (proc.stderr.strip().splitlines() or [""])[-1]
            failures.append(f"{shown!r} -> exit {proc.returncode} {tail[:60]!r}")
        elif got.strip() != want:
            detail = (
                (got.strip() or proc.stderr.strip().splitlines()[-1:] or [""])[0]
                if not got.strip()
                else got.strip()
            )
            shown = " ".join(argv)
            failures.append(f"{shown!r} -> {detail[:60]!r} (want {want!r})")
        elif got != want + "\n":
            exact = False

    if failures:
        return False, f"{len(failures)}/{len(checks)} failed: " + "; ".join(
            failures[:2]
        )
    note = "" if exact else " (output not exactly one trailing newline)"
    return True, f"{len(checks)}/{len(checks)} checks passed{note}"


def peak_child_rss_gib() -> float:
    """Peak RSS of any child reaped so far, in GiB.

    Cheap, and it makes a whole failure class visible as data. A correct-but-
    pathological implementation -- one that buffers a file the task says to
    stream -- is invisible to a binary oracle and obvious here. `gemma426`
    wrote a `scan` whose test run reached 49 GB and drove the machine into
    swap; nothing recorded that except the operator noticing (#82).

    ru_maxrss is bytes on macOS and kilobytes on Linux.
    """
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    divisor = 1024**3 if sys.platform == "darwin" else 1024**2
    return round(raw / divisor, 2)


def tests_pass(
    worktree: str | pathlib.Path,
    tests: Sequence[str],
    timeout: float,
    command: str = "uv run pytest -q",
) -> tuple[bool, str, bool]:
    """Run the oracle. Returns (passed, summary_line, killed_for_memory).

    `command` is per-repo: `uv run pytest -q` for Python, `swift test` for a
    SwiftPM package. Test node ids are appended for pytest; a runner that does
    not take them gets none, which is why `tests` may be empty.

    `timeout` is the ORACLE's deadline, not the agent's. It used to be handed
    the agent's `--timeout` -- 1800s by default -- for a step that takes about
    0.1s when it passes: four orders of magnitude of slack, chosen by nobody.
    Script tasks already used GATE_TIMEOUT; only this path did not (#82).

    The third return is item 4 of #82. A memcap kill means the code may well be
    correct and is certainly not runnable; without carrying that flag up, the
    caller sees passed=False and cannot tell it apart from "the model wrote
    wrong code". The row is then excluded rather than pooled with real
    failures. Matching the summary string here would be a fragile substitute
    that any refactor could quietly break.
    """
    # The oracle must not modify the tree it is judging. `uv run` resolves
    # before it runs and will REWRITE uv.lock -- which gmail-archive tracks --
    # whenever the installed uv would resolve differently from the committed
    # lock. That happens on any machine whose uv is newer than the one the lock
    # was written with, and it is silent: the tests still pass.
    #
    # The damage is downstream. The trial's diff is taken as `git diff HEAD`,
    # so a rewritten lock means the diff is never empty, `solution_empty` is
    # never true, and every saved patch carries a uv.lock hunk that the agent
    # did not write -- polluting solution_sha256 and the structural proxies
    # over "lines the agent added". #112's turn-1-death analysis reads
    # solution_empty, so on such a machine it silently measures nothing.
    #
    # UV_FROZEN is set in the environment rather than added to `command`, so
    # the recorded test_command is byte-identical to every row already taken
    # and nothing here changes what is being compared. Harmless to a runner
    # that is not uv: `swift test` never reads it.
    # Start from clean_env() (#1601): in the client container
    # UV_PROJECT_ENVIRONMENT=/opt/harness-venv is set for the harness itself,
    # and passing raw os.environ made `uv run` sync and execute the target
    # project in /opt/harness-venv instead of the trial's own `.venv`.
    env = {**clean_env(), "UV_FROZEN": "1"}
    env["PATH"] = trial_path(env.get("PATH", ""), worktree)
    r, peak, killed = memcap.run_capped(
        [*command.split(), *tests],
        cwd=worktree,
        timeout=timeout,
        cap_gib=ORACLE_MEM_CAP_GIB,
        env=env,
    )
    if killed:
        return (
            False,
            f"oracle memory-killed at {peak:.1f} GiB (cap {ORACLE_MEM_CAP_GIB:.1f} GiB)",
            True,
        )
    return r.returncode == 0, summarize_run(r.stdout, r.stderr), False


#: Everything the visible oracle reads, besides the test files. pytest takes
#: collection hooks from any conftest.py and options from its ini files, so an
#: agent can skip or deselect the tests without editing one. `Tests/` is
#: SwiftPM's spelling of the test directory. Root files are named literally:
#: pytest looks for its config only in the rootdir and the test directories.
ORACLE_PATHSPECS = (
    "tests/",
    "Tests/",
    "conftest.py",
    "pytest.ini",
    ".pytest.ini",
    "pytest.toml",
    ".pytest.toml",
)

#: Shared config files whose pytest section only is part of the oracle. An
#: agent that adds a dependency to pyproject.toml has changed the environment,
#: not the tests, so the rest of the file does not count.
PYTEST_SECTIONS: dict[str, tuple[str, str | tuple[str, ...]]] = {
    "pyproject.toml": ("toml", ("tool", "pytest")),
    "setup.cfg": ("ini", "tool:pytest"),
    "tox.ini": ("ini", "pytest"),
}


def _pytest_section(text: str | None, kind: str, key: str | tuple[str, ...]) -> Any:
    """The pytest section of one config file's text, or None when absent.

    A file that does not parse is compared as raw text, so breaking it counts
    as a change and an unchanged broken file does not.
    """
    if text is None:
        return None
    if kind == "toml":
        try:
            data: Any = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return text
        for part in key:
            data = data.get(part) if isinstance(data, dict) else None
        return data
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(text)
    except configparser.Error:
        return text
    section = str(key)
    return dict(parser[section]) if parser.has_section(section) else None


def oracle_touched(worktree: str | pathlib.Path, base: str) -> bool:
    """Did the agent change anything the visible oracle reads?

    Judged against `base`, the sha of the trial's starting commit, and never
    against HEAD: the agent has a shell in a real repository, and a commit
    moves HEAD. A 2026-09-18 DGX transcript shows an agent commit its work,
    and a test edit committed with it read as touched_tests=false.

    Untracked files count. `git diff` lists none, and before this only a
    replay task registered them, so an excision agent could add
    tests/conftest.py unseen.
    """
    worktree = pathlib.Path(worktree)
    if git(["diff", base, "--stat", "--", *ORACLE_PATHSPECS], worktree):
        return True
    untracked = ["ls-files", "--others", "--exclude-standard", "--"]
    if git([*untracked, *ORACLE_PATHSPECS], worktree):
        return True
    for name, (kind, key) in PYTEST_SECTIONS.items():
        shown = run(["git", "show", f"{base}:{name}"], worktree)
        before = shown.stdout if shown.returncode == 0 else None
        path = worktree / name
        after = path.read_text() if path.is_file() else None
        if _pytest_section(before, kind, key) != _pytest_section(after, kind, key):
            return True
    return False


def register_new_files(
    result: dict[str, Any], worktree: pathlib.Path, name: str
) -> None:
    """Make the agent's new files visible to the diffs, or exclude the row.

    `git add --intent-to-add` can fail -- a stale index.lock is enough -- and
    its return code was discarded, so the saved patch and edited_source
    silently left out every file the agent created. Neither can be trusted
    then, so the row stays out of every aggregate and says why.
    """
    error = replay.track_new_files(worktree)
    if error is None:
        return
    logger.error("%s: could not register the agent's new files: %s", name, error)
    result["excluded"] = True
    if not result.get("exclusion_reason"):
        result["exclusion_reason"] = (
            "git add --intent-to-add failed, so the saved patch and "
            f"edited_source miss the agent's new files: {error[:200]}"
        )


def summarize_run(stdout: str | None, stderr: str | None) -> str:
    """One line describing a test run, preferring stdout but falling back.

    `swift test` writes compile errors to **stderr** and leaves stdout empty, so
    reading only stdout reported `"no output"` for the first Swift failure --
    true, useless, and indistinguishable from a harness fault. The agent had
    written code that did not compile, which is a real and diagnosable failure.
    """
    for stream in (stdout, stderr):
        lines = [ln for ln in (stream or "").splitlines() if ln.strip()]
        if lines:
            return lines[-1][:300]
    return "no output"


# ollama#16471 shipped in 0.33.3-rc0 and changed sampler precedence so that
# model-authored defaults (GGUF KVs, MLX generation_config.json) beat Ollama's
# own built-ins. See #84. The boundary is pinned by a test using these literals.
OLLAMA_MODEL_DEFAULTS_FROM = (0, 33, 3)


def ollama_honors_model_defaults(version: str | None) -> bool | None:
    """True from 0.33.3, False before it, None when the version is unreadable.

    None rather than False on purpose: guessing "old" would let a row taken
    after the upgrade claim the pre-upgrade sampler, which is the silent
    mislabelling this whole guard exists to prevent.
    """
    if not version:
        return None
    head = str(version).strip().lstrip("v").split("-")[0]
    parts = head.split(".")
    try:
        numbers = tuple(int(part) for part in parts[:3])
    except ValueError:
        return None
    if len(numbers) < 3:
        return None
    return numbers >= OLLAMA_MODEL_DEFAULTS_FROM


def model_declared_sampling(show: Any) -> dict[str, Any]:
    """The sampler the GGUF itself declares, from /api/show `model_info` (#84).

    Ollama surfaces the model's own KVs here, so `general.sampling.*` is
    readable without opening the file. Keys are returned with the
    `general.sampling.` prefix stripped, so they line up with the modelfile
    PARAMETER names that occupy the same slot at a higher precedence.
    """
    info = show.get("model_info") if isinstance(show, dict) else None
    if not isinstance(info, dict):
        return {}
    prefix = "general.sampling."
    return {k[len(prefix) :]: v for k, v in info.items() if k.startswith(prefix)}


def parse_ollama_show(show: Any, ollama_version: str | None = None) -> dict[str, Any]:
    """Read the sampler out of an Ollama `/api/show` response.

    Ollama reports a model's *modelfile*, not the sampler actually in force. If
    the modelfile sets no PARAMETER lines the engine's built-in defaults apply
    and the API does not say what they are.

    That silence is the whole reason #28 and #36 happened: `ornith-1.5:35b`
    sets none, so Ollama's defaults (top_p 0.9, repeat_penalty 1.1) applied
    while `llamacpp-up` used 0.95 and never set repeat_penalty. Two backends,
    two different samplers, nothing on either row saying so.

    So an empty modelfile records `engine defaults (unrecorded)` rather than
    nothing at all. A missing key reads as "not checked"; an explicit string
    reads as "checked, and the answer is that we cannot see it".
    """
    modelfile = show.get("modelfile") if isinstance(show, dict) else None
    if not modelfile:
        return {}
    sampling = {}
    for line in modelfile.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].upper() == "PARAMETER":
            sampling[parts[1]] = parts[2]
    if sampling:
        # Precedence 2 still wins after ollama#16471, so these rows keep their
        # meaning across the upgrade.
        return {"sampling": sampling, "sampling_source": "modelfile"}

    # No modelfile parameters: the engine decides, and WHICH engine rule applies
    # changed in 0.33.3. Naming the regime is not the same as reading the
    # resolved values -- it stays "unrecorded" either way -- but it stops one
    # string describing two different samplers.
    honors = ollama_honors_model_defaults(ollama_version)
    # #84's remaining half. /api/show returns `model_info`, which carries the
    # GGUF's own KVs -- including general.sampling.* when the model declares
    # them. So the resolved sampler is readable from the response we already
    # fetch: no GGUF path, no separate header read. NEXT.md had this down as
    # "wire gguf_meta.py into probe_ollama()", which is not needed.
    declared = model_declared_sampling(show)
    if honors is None:
        regime = "engine defaults (unrecorded; ollama version unknown)"
    elif honors:
        if declared:
            # These are the numbers actually in force from 0.33.3 on.
            return {
                "sampling": declared,
                "sampling_source": (
                    "model-authored GGUF defaults, resolved from /api/show "
                    "model_info (ollama >= 0.33.3)"
                ),
            }
        # Absent model_info and empty model_info are different facts. Absent
        # means we could not see what the model declares -- an older ollama, a
        # truncated response -- so the regime is all we can name. Empty means
        # we looked and it declares nothing, so the built-ins apply and saying
        # so is more useful than naming the regime.
        elif isinstance(show.get("model_info"), dict):
            regime = (
                "engine defaults (unrecorded; model declares no sampler, so "
                "ollama built-ins apply even at >= 0.33.3)"
            )
        else:
            regime = (
                "engine defaults (unrecorded; model-authored GGUF/"
                "generation_config defaults honored, ollama >= 0.33.3; "
                "model_info absent so the values could not be read)"
            )
    else:
        # Pre-0.33.3 the built-ins win, so what the model declares is NOT what
        # ran. Recording it anyway would be a lie about this row; naming it as
        # overridden is the useful half, because it says what the same row
        # would get after an upgrade.
        regime = (
            "engine defaults (unrecorded; ollama built-in defaults, ollama <= 0.33.2)"
        )
        if declared:
            regime += f" -- model declares {declared}, overridden at this version"
    return {"sampling": sampling, "sampling_source": regime}


def probe_ollama(backend: dict[str, Any]) -> dict[str, Any]:
    """Ask Ollama what sampler a model declares. Returns {} on any failure."""
    url = backend.get("base_url")
    if not url:
        return {}
    body = json.dumps({"model": backend["model"]}).encode()
    request = urllib.request.Request(
        url.rstrip("/") + "/api/show",
        body,
        {"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as fh:
            # The installed version decides which sampler precedence applies,
            # so the row records the regime rather than a bare "engine
            # defaults" that means two different things either side of 0.33.3.
            return parse_ollama_show(
                json.load(fh),
                ollama_version=provenance.engine_versions().get("ollama"),
            )
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        OSError,
        KeyError,
    ) as exc:
        logger.debug("no /api/show from %s: %s", url, exc)
        return {}


# What ds4 says its sampler is: nothing. `/v1/models` lists the parameters it
# *accepts* and there is no endpoint for the values in force. The source has two
# conflicting sets -- ds4.h defines TOP_P 1.0 / MIN_P 0.05, while ds4_cli.c:520
# overrides to top_p 0.95 / min_p 0.0 for CLI and agent paths -- and which one
# reaches the server cannot be settled by reading it. See #37.
# Trees an agent must never be working in. ~/bench-solutions accumulates one
# complete correct patch per trial, and this repo's tracked results.jsonl
# records their absolute paths -- so grepping either can hand the agent the
# answer. A trial that touched one is confounded (#54).
ANSWER_TREES = {"bench-solutions", "local-llm"}

DS4_SAMPLER_NOTE = "engine defaults (not reported by ds4)"


def sampler_note(engine: str | None) -> str:
    """ "Effective sampling is unreported", naming the engine that did not report it.

    This string is generic -- every OpenAI-compatible server reaches it -- but
    it used to be the ds4 literal above for all of them. The first vLLM rows
    (#320) therefore claimed a ds4 server on a machine where ds4 was not
    running, which is worse than saying nothing: a reader grepping for ds4
    provenance pulls them in, and a reader of one row in isolation concludes
    ds4 served it.

    An unidentified engine says so, in the same word the row uses elsewhere:
    `unknown`. It does not guess a name, and it does not stay silent -- guessing
    is what produced #320, and silence is what let it survive a whole run.
    """
    return f"engine defaults (not reported by {engine or 'unknown engine'})"


def parse_openai_models(
    models: dict[str, Any] | None, backend: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Read what an OpenAI-compatible `/v1/models` can tell us about a backend.

    Every server we run except Ollama answers this endpoint -- ds4, LM Studio,
    MTPLX -- so one parser covers them. It used to match the entry whose id
    contained "ds4" or "deepseek", which silently returned {} for anything
    else: GLM-5.3 is served by ds4 under the id `glm-5.3-flash`, so every
    `glm53ds4` row carries full `ds4_head` provenance and an empty `servers`
    entry, and LM Studio was dropped from `servers` entirely. **A substring
    match against a model name is not a probe.**

    Selection is, in order: the id the backend declares, then the only entry
    if there is exactly one, then a single entry whose id is a PREFIX of the
    declared model -- ds4 forks advertise the loaded model under base aliases
    ("qwen3.8-flash-next") while the backend names a quant suffix the listing
    never carries ("qwen3.8-flash-next-q4"), and the base alias is the one
    entry that prefixes it. Two prefix matches are the ambiguity that stays a
    refusal to guess.

    No match at all is not silence: the advertisement is recorded as
    `advertised_models` next to the `requested_model`, because a server that
    answers has identified itself even when its naming disagrees with the
    backend's -- ds4's glm-dsa builds advertise "glm-5.2" for glm-5.3 weights.
    Resolving one of those entries would attribute its context length to a
    model that may not be the one serving; recording the disagreement leaves
    the judgement to the reader. A row with an `advertised_models` entry is
    stamped, not unstamped: the server talked, and said what it is.

    Records `accepts_sampling` (the parameters the API takes) and an explicit
    note that the effective values are unreported. That distinction is the
    point: #28 and #36 both came from a sampler nobody wrote down, and an
    explicit unknown is a warning where silence is not.
    """
    data = (models or {}).get("data") or []
    if not data:
        return {}
    wanted = (backend or {}).get("model")
    entry = next((d for d in data if str(d.get("id", "")) == wanted), None)
    if entry is None and len(data) == 1:
        entry = data[0]
    if entry is None and wanted:
        prefixed = [
            d
            for d in data
            if str(d.get("id", "")) and str(wanted).startswith(str(d["id"]))
        ]
        if len(prefixed) == 1:
            entry = prefixed[0]
    if entry is None:
        ids = [str(d.get("id")) for d in data if d.get("id")]
        if not wanted or not ids:
            return {}
        return {
            "advertised_models": ids,
            "requested_model": str(wanted),
        }

    got = {
        "sampling": {},
        "sampling_source": sampler_note((backend or {}).get("engine")),
    }
    if entry.get("id"):
        got["served_model_id"] = entry["id"]
    if entry.get("supported_parameters"):
        got["accepts_sampling"] = list(entry["supported_parameters"])
    if entry.get("context_length"):
        got["context_length"] = entry["context_length"]
    # LM Studio's /v1/models carries the fields that actually identify a build.
    for key in ("quantization", "arch", "publisher", "state", "max_context_length"):
        if entry.get(key) is not None:
            got[key] = entry[key]
    return got


# Kept as the old name so callers and tests that predate the generalisation
# keep working; ds4 is now one of several servers this reads.
def parse_ds4_models(models: dict[str, Any] | None) -> dict[str, Any]:
    # The legacy alias is ds4 by name, so it says ds4 -- explicitly now,
    # rather than by falling through to a default that lied for everyone else.
    return parse_openai_models(models, {"engine": "ds4"})


def probe_openai_models(backend: dict[str, Any]) -> dict[str, Any]:
    """Ask an OpenAI-compatible server what it is serving. {} on any failure.

    A backend behind the Claude Code shims names the real server in
    `models_url`: those shims answer POST only, so a GET to `base_url` dies
    against the shim and the row would come out unstamped while the upstream
    was perfectly askable (#78). Same idea as `props_url`, for the same
    GET-blind shims.
    """
    url = backend.get("models_url") or backend.get("base_url")
    if not url:
        return {}
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/models",
        headers={"Authorization": f"Bearer {backend.get('auth_token', '')}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as fh:
            return parse_openai_models(json.load(fh), backend)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.debug("no /v1/models from %s: %s", url, exc)
        return {}


probe_ds4 = probe_openai_models


def probe_server(backend: dict[str, Any]) -> dict[str, Any]:
    """Ask the running server what it is actually serving.

    `/props` answers with the exact GGUF path, the build the binary was made
    from, and -- the reason this exists -- the sampling parameters in force.

    Those parameters were never recorded, and #26 spent its life blaming a KV
    cache for a 1.74x median wall-time spread that is really the model emitting
    1.4x the tokens on an unlucky draw. llama.cpp serves at temperature 1.0,
    top_p 0.95, top_k 40 and a fresh random seed per request, so every trial is
    an independent sample from a wide distribution. That is a legitimate thing
    to measure -- it is what the model does in real use -- but it has to be on
    the row, or the next person reads a median as if it were a measurement.

    A server behind the Claude Code shim does not answer GET, so a backend can
    name `props_url` to point at the real server. Returns {} on any failure:
    this is provenance, and it must never take a trial down with it.
    """
    url = backend.get("props_url") or backend.get("base_url")
    if not url:
        return {}
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/props", timeout=10) as fh:
            props = json.load(fh)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        logger.debug("no /props from %s: %s", url, exc)
        return {}

    got = {}
    for key in ("model_path", "model_alias", "build_info", "total_slots"):
        if props.get(key) is not None:
            got[key] = props[key]
    params = (props.get("default_generation_settings") or {}).get("params") or {}
    sampling = {
        k: params[k]
        for k in ("temperature", "top_p", "top_k", "min_p", "seed", "samplers")
        if k in params
    }
    if sampling:
        got["sampling"] = sampling
    return got


def serving_ds4_root() -> pathlib.Path | None:
    """The tree the *running* ds4-server was launched from, or None.

    `DS4_ROOT` and the `~/git/ds4` default both describe where ds4 is expected
    to live, not where the server actually came from. On 2026-08-31 the engine
    under test was a worktree at `~/git/ds4-main` (upstream/main `ec7642c`)
    while the default pointed at the fork at `399acbb`, so every row would have
    been stamped with an engine that was not running -- and would later have
    been compared against real `399acbb` rows as if they matched.

    Asking the live process removes the operator from the loop. `ds4-server` is
    usually launched as `./ds4-server`, so argv is not enough; the process cwd
    is what identifies the tree.
    """
    try:
        pids = subprocess.run(
            ["pgrep", "-f", "ds4-server"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        ).stdout.split()
        for pid in pids:
            out = subprocess.run(
                ["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"],
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            ).stdout
            for line in out.splitlines():
                if line.startswith("n"):
                    root = pathlib.Path(line[1:])
                    if (root / ".git").exists():
                        return root
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        return None
    return None


def serving_gguf(root: pathlib.Path | None = None) -> dict[str, Any] | None:
    """The weights the running ds4-server actually has open, or None.

    `model` in a row is a server-side alias -- `glm-5.3-flash`, `deepseek-v4-flash`
    -- and ds4 serves whatever GGUF it was started with regardless of the name
    requested. On 2026-08-31 the server advertised `glm-5.2*` aliases while
    holding a GLM-5.3 file. Without the path, a row cannot say which weights
    produced it, and a re-quantised checkpoint at the same filename is
    indistinguishable from the original.

    Returns path, size and mtime. No hash: the file is ~90 GB and hashing it on
    every run is not free. Size plus mtime catches a swapped or re-downloaded
    checkpoint, which is the realistic failure.
    """
    try:
        out = subprocess.run(
            ["ps", "ax", "-o", "command="],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        ).stdout
        for line in out.splitlines():
            if "ds4-server" not in line or "-m" not in line:
                continue
            parts = line.split()
            for i, tok in enumerate(parts):
                if tok in ("-m", "--model") and i + 1 < len(parts):
                    gguf = pathlib.Path(parts[i + 1]).expanduser()
                    if gguf.exists():
                        stat = gguf.stat()
                        return {
                            "gguf_path": str(gguf),
                            "gguf_bytes": stat.st_size,
                            "gguf_mtime": time.strftime(
                                "%Y-%m-%dT%H:%M:%S%z", time.localtime(stat.st_mtime)
                            ),
                            "server_argv": " ".join(parts),
                        }
    except Exception:  # noqa: BLE001 - provenance is best-effort
        return None
    return None


def serving_vllm(backend: dict[str, Any] | None = None) -> dict[str, str] | None:
    """The argv of the running `vllm serve`, for `env['server_argv']` (#332).

    vLLM's behavior is set almost entirely at launch -- prefix caching, KV
    dtype, `--gpu-memory-utilization`, the speculative config, the reasoning
    and tool-call parsers -- and nothing else on a vLLM row records any of it,
    so the #213 pooling guard (which reads `env['server_argv']`) had nothing to
    compare and the reconstruction of `qwen36nvfp4specdgx`'s launch cost real
    work. Mirrors `serving_gguf`: read the running process's command line,
    which is what the kernel was given and cannot drift from what is serving.
    Returns None when no vLLM is up, so a row the harness did not serve records
    nothing rather than a guess.

    With `backend`, the process is the one serving that backend, not the first
    one found: two vLLM servers in one batch stamped the first one's launch on
    both backends' rows. See `_pick_vllm`.
    """
    try:
        out = subprocess.run(
            ["ps", "ax", "-o", "command="],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        ).stdout
    except Exception:  # noqa: BLE001 - provenance is best-effort
        return None
    lines = [" ".join(ln.split()) for ln in out.splitlines() if "vllm serve" in ln]
    line = _pick_vllm(lines, backend)
    return {"server_argv": line} if line else None


def _pick_vllm(lines: list[str], backend: dict[str, Any] | None) -> str | None:
    """The one `vllm serve` command line that serves `backend`, or None.

    One server is unambiguous: a container maps its own port, so its argv can
    say :8000 while the backend reaches :8030, and every vLLM row so far was
    stamped that way. With several, match the served model name, then the
    port; still more than one, or none, is None -- unknown, never a guess.
    """
    if not lines:
        return None
    if backend is None or len(lines) == 1:
        return lines[0]
    named = [ln for ln in lines if backend.get("model") in _vllm_names(ln)]
    pool = named or lines
    if len(pool) == 1:
        return pool[0]
    port = route_query_port(backend)
    on_port = [ln for ln in pool if _vllm_port(ln) == port]
    return on_port[0] if len(on_port) == 1 else None


def _vllm_names(line: str) -> list[str]:
    """The model names a `vllm serve` command line answers to."""
    tokens = line.split()
    names = []
    for i, tok in enumerate(tokens):
        if tok.startswith("--served-model-name="):
            names.append(tok.split("=", 1)[1])
        elif tok == "--served-model-name":
            # nargs="+": every name up to the next flag.
            for name in tokens[i + 1 :]:
                if name.startswith("-"):
                    break
                names.append(name)
    if not names and "serve" in tokens:
        after = tokens.index("serve") + 1
        if after < len(tokens):
            names.append(tokens[after])
    return names


def _vllm_port(line: str) -> int | None:
    """The port a `vllm serve` command line listens on; vLLM's default 8000."""
    tokens = line.split()
    for i, tok in enumerate(tokens):
        value = None
        if tok.startswith("--port="):
            value = tok.split("=", 1)[1]
        elif tok == "--port" and i + 1 < len(tokens):
            value = tokens[i + 1]
        if value is not None:
            return int(value) if value.isdigit() else None
    return 8000


def _sglang_container(
    models: Collection[str], inspect_all: Iterable[tuple[str, str, list[str]]]
) -> tuple[str, str, list[str]] | None:
    """(id, image, command) of the container serving one of `models`, or None.

    `inspect_all` returns `[(id, image_ref, command_list), ...]`. A container
    counts when its command runs SGLang and names one of the backend's models
    as `--served-model-name`, so a second container on the box cannot vouch
    for this backend.
    """
    for cid, image, cmd in inspect_all:
        joined = " ".join(cmd)
        if "sglang" not in joined:
            continue
        for i, tok in enumerate(cmd):
            if (
                tok == "--served-model-name"
                and i + 1 < len(cmd)
                and cmd[i + 1] in models
            ):
                return cid, image, cmd
    return None


def _docker_inspect_full() -> list[dict[str, Any]]:
    """Parsed `docker inspect` JSON dicts for every running container."""
    try:
        ids = subprocess.run(
            ["docker", "ps", "-q"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        ).stdout.split()
        if not ids:
            return []
        out = subprocess.run(
            ["docker", "inspect", "--format", "{{json .}}", *ids],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.splitlines():
        try:
            info = json.loads(line)
        except ValueError:
            continue
        if isinstance(info, dict):
            found.append(info)
    return found


def _container_entry(info: dict[str, Any]) -> tuple[str, str, list[str]]:
    cfg = info.get("Config") or {}
    cmd = [*(cfg.get("Entrypoint") or []), *(cfg.get("Cmd") or [])]
    return (info.get("Id", "")[:12], cfg.get("Image", ""), cmd)


def _container_ports(info: dict[str, Any]) -> set[int]:
    """Host TCP ports published by `info`, or exposed under `--network=host` (#1537)."""
    ports: set[int] = set()
    net_ports = (info.get("NetworkSettings") or {}).get("Ports") or {}
    host_cfg = info.get("HostConfig") or {}
    bindings = host_cfg.get("PortBindings") or {}
    for table in (net_ports, bindings):
        if not isinstance(table, dict):
            continue
        for entries in table.values():
            if not isinstance(entries, list):
                continue
            for item in entries:
                if not isinstance(item, dict):
                    continue
                raw = item.get("HostPort")
                if raw is not None and str(raw).isdigit():
                    ports.add(int(raw))
    # Under `network_mode: host`, container ports bind directly on the host and
    # `Ports`/`PortBindings` stay empty; `EXPOSE` lives in `Config.ExposedPorts`.
    if host_cfg.get("NetworkMode") == "host":
        exposed = (info.get("Config") or {}).get("ExposedPorts") or {}
        if isinstance(exposed, dict):
            for key in exposed:
                head = str(key).split("/", 1)[0]
                if head.isdigit():
                    ports.add(int(head))
    return ports


def _backend_port(backend: dict[str, Any]) -> int | None:
    """Port of `backend['base_url']`, or None."""
    url = backend.get("base_url")
    if not url:
        return None
    try:
        return urlparse(str(url)).port
    except ValueError:
        return None


def _docker_inspect_all() -> list[tuple[str, str, list[str]]]:
    return [_container_entry(info) for info in _docker_inspect_full()]


#: Env prefixes that change how an engine runs (#680, finding 2). The argv was
#: captured, but the #664 flags reached the server as env vars and IPC_LOCK as
#: a capability, so two arms with identical argv read as one.
_ENGINE_ENV_PREFIXES = (
    "VLLM_",
    "NCCL_",
    "SGLANG_",
    "TENSORFOLD_",
    "TF_",
    "ATLAS_",
    "SPARKGLM_",
    "TORCH_",
    "PYTORCH_",
    "CUDA_",
    "TRITON_",
    "FLASHINFER_",
    "OMP_",
    "UCX_",
    "GLOO_",
    # #1791: REXL3's kernel and cache switches (REXL3_DSV41_KV, REXL3_GLM_PDL).
    "REXL3_",
    # #1792: tesserax's settings (TESSERA_READS, TESSERA_P2P) and its
    # model-loader, the only way it reaches peers (MODEL_LOADER_STORE).
    "TESSERA_",
    "MODEL_LOADER",
)
#: The repo is public. A secret is dropped by its name, whatever its prefix
#: (VLLM_API_KEY is a VLLM_ variable, TF_RANK_SECRET_FILE is a TF_ variable).
_SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASS|CREDENTIAL", re.IGNORECASE)
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
#: Fold `/home/<user>` and `/Users/<user>` to `~` before env values reach a
#: public row (#1535: TF_DSV41_ASSETS, TF_DSV41_ENGRAM_DIR, cache dirs).
_HOME_PATH = re.compile(r"(?<![\w.-])/(?:home|Users)/[^/\s:,;\"'()\[\]{}]+")


def container_settings_from(info: dict[str, Any]) -> dict[str, Any]:
    """`server_env`, `server_cap_add` and `autotune_cache` from one inspect.

    The env and capabilities come from `engine_settings_from`. Empty keys are
    left out, so a row says unknown rather than "none".
    """
    got = engine_settings_from(info)
    if (
        cache := autotune_cache_from((info.get("Config") or {}).get("Labels"))
    ) is not None:
        got["autotune_cache"] = cache
    return got


def mask_ipv4(text: str) -> str:
    """`text` with every IPv4 address replaced by `<ipv4>` (#680 finding 19)."""
    return _IPV4.sub("<ipv4>", text)


def mask_home_paths(text: str) -> str:
    """`text` with `/home/<user>` and `/Users/<user>` folded to `~` (#1535)."""
    return _HOME_PATH.sub("~", text)


def engine_settings_from(info: dict[str, Any]) -> dict[str, Any]:
    """`server_env` and `server_cap_add` from one container's inspect.

    Only engine variables, with secrets dropped by name and IPv4 addresses and
    home paths masked, because rows are published (#680 findings 2 and 19,
    #1535). The one filter for the head's container and the worker's
    (`server_facts.py --cluster-peer`). Empty keys are left out.
    """
    got: dict[str, Any] = {}
    # A mapping, not a joined string: values such as TORCH_CUDA_ARCH_LIST
    # ("8.0 8.7 9.0") hold spaces.
    env: dict[str, str] = {}
    for item in (info.get("Config") or {}).get("Env") or []:
        name, _, value = str(item).partition("=")
        if not name.startswith(_ENGINE_ENV_PREFIXES) or _SECRET_NAME.search(name):
            continue
        env[name] = mask_home_paths(mask_ipv4(value))
    if env:
        got["server_env"] = dict(sorted(env.items()))
    caps = (info.get("HostConfig") or {}).get("CapAdd") or []
    if caps:
        got["server_cap_add"] = ",".join(sorted(str(c) for c in caps))
    return got


#: The container labels scripts/vllm_two_node.py writes (#1514).
AUTOTUNE_LABEL = "local-llm.autotune-cache"


def autotune_cache_from(labels: Any) -> dict[str, str] | None:
    """`env.autotune_cache` from a container's labels, or None (#1514).

    `{"key", "rank0", "rank1"}` when the launcher kept FlashInfer's autotune
    cache: the cache directory's key, and per node "found" (a finished
    `*.json` existed before the start) or "new" (it did not). One key does not
    prove one set of kernels: after a failed tune left a partial file, the
    next start tunes the missing shapes, and a file on one node only makes
    both nodes tune again. `{"mode": "off"}` when the cache was turned off,
    so every start tuned afresh; `{"mode": "autotune-disabled"}` when the
    serve arguments turned autotune off. None for a container from any other
    launcher: unknown, never a guessed "off".
    """
    if not isinstance(labels, dict):
        return None
    mode = labels.get(AUTOTUNE_LABEL)
    if mode in ("off", "autotune-disabled"):
        return {"mode": str(mode)}
    key = labels.get(f"{AUTOTUNE_LABEL}.key")
    if not key:
        return None
    return {
        "key": str(key),
        "rank0": str(labels.get(f"{AUTOTUNE_LABEL}.rank0", "unknown")),
        "rank1": str(labels.get(f"{AUTOTUNE_LABEL}.rank1", "unknown")),
    }


def peer_env_unrecorded(facts: dict[str, Any]) -> str | None:
    """The warning for two-node facts that say nothing of the worker's env.

    `server_facts.py --cluster-peer` records `env.cluster.peer.server_env` or
    the reason it has none (`server_env_missing`, #680 finding 2). A facts
    file with neither came from older code, and its rows cannot show a
    treatment that lives on the worker.
    """
    env = facts.get("env")
    cluster = env.get("cluster") if isinstance(env, dict) else None
    if not isinstance(cluster, dict) or cluster.get("nodes") != 2:
        return None
    peer = cluster.get("peer")
    if isinstance(peer, dict) and (
        "server_env" in peer or "server_env_missing" in peer
    ):
        return None
    return (
        "the server facts describe two nodes but record neither the worker's "
        "container env nor why it is missing (#680 finding 2): rerun "
        "scripts/server_facts.py --cluster-peer on the head to record it"
    )


def container_inspect(cid: str) -> dict[str, Any] | None:
    """`docker inspect` of one container on the head, or None if unreadable."""
    try:
        out = subprocess.run(
            ["docker", "inspect", "--format", "{{json .}}", cid],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        ).stdout
        info = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def container_settings(cid: str) -> dict[str, Any]:
    """`container_settings_from` for a running container, or {} if unreadable.

    The head's container only. `server_facts.py --cluster-peer` reads the
    worker's container into `env.cluster.peer` (#680, finding 2).
    """
    info = container_inspect(cid)
    return container_settings_from(info) if info is not None else {}


def serving_sglang(
    models: Collection[str],
    inspect_all: Callable[[], list[tuple[str, str, list[str]]]] = _docker_inspect_all,
) -> dict[str, Any]:
    """The image, SGLang version and launch argv of the serving container.

    Best-effort, like the other `serving_*` probes: an empty dict when no
    matching container is up, so a row records nothing rather than a guess.
    """
    hit = _sglang_container(models, inspect_all())
    if hit is None:
        return {}
    cid, image, cmd = hit
    got = {"sglang_image": image, "server_argv": " ".join(cmd)}
    try:
        version = subprocess.run(
            [
                "docker",
                "exec",
                cid,
                "python3",
                "-c",
                "import sglang; print(sglang.__version__)",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        version = ""
    if version:
        got["sglang"] = version.splitlines()[-1]
    got.update(container_settings(cid))
    return got


def _served_model_name(cmd: list[str]) -> str | None:
    tokens = " ".join(cmd).split()
    for i, tok in enumerate(tokens):
        if tok.startswith("--served-model-name="):
            return tok.split("=", 1)[1]
        if tok == "--served-model-name" and i + 1 < len(tokens):
            return tokens[i + 1]
    return None


def _is_bench_client(cmd: list[str]) -> bool:
    """True for a benchmark client such as `vllm bench serve`, not a server."""
    return "bench" in " ".join(cmd).split()


def _vllm_container(
    models: Collection[str],
    inspect_all: Iterable[tuple[str, str, list[str]]],
    fallback_single: bool = False,
    *,
    images: Iterable[str | None] | None = None,
    ports: Iterable[int | None] | None = None,
    container_ports: Mapping[str, set[int]] | None = None,
) -> tuple[str, str, list[str]] | None:
    """(id, image, command) of the container serving one of `models`, or None.

    A recipe often wraps `vllm serve` in `bash -c "..."`, so the served name is
    looked for in the whitespace-split joined command, not only as its own argv
    entry. With `fallback_single`, the one vLLM container on the box serves
    when no name matches; two or more without a match is None -- unknown,
    never a guess, the rule `_pick_vllm` keeps for bare processes.

    An image whose Dockerfile sets `ENTRYPOINT ["/entrypoint.sh"]` and no CMD
    does not name `vllm` in its command (#1537). When no `vllm`-command
    container matches, match by declared `images` or by published / host-exposed
    `ports` (when unambiguous), still excluding `bench` clients and containers
    that explicitly name another `--served-model-name`.
    """
    vllm = [
        (cid, image, cmd)
        for cid, image, cmd in inspect_all
        if "vllm" in " ".join(cmd) and not _is_bench_client(cmd)
    ]
    for cid, image, cmd in vllm:
        if _served_model_name(cmd) in models:
            return cid, image, cmd
    if fallback_single and len(vllm) == 1:
        return vllm[0]
    want_images = {str(img) for img in (images or ()) if img}
    want_ports = {int(p) for p in (ports or ()) if p is not None}
    if not want_images and not (want_ports and container_ports):
        return None
    candidates = [
        (cid, image, cmd)
        for cid, image, cmd in inspect_all
        if not _is_bench_client(cmd)
        and (
            (served := _served_model_name(cmd)) is None
            or not models
            or served in models
        )
    ]
    if want_images:
        by_image = [c for c in candidates if c[1] in want_images]
        if len(by_image) == 1:
            return by_image[0]
        if len(by_image) > 1 and want_ports and container_ports:
            narrowed = [
                c for c in by_image if (container_ports.get(c[0]) or set()) & want_ports
            ]
            if len(narrowed) == 1:
                return narrowed[0]
    if want_ports and container_ports:
        by_port = [
            c for c in candidates if (container_ports.get(c[0]) or set()) & want_ports
        ]
        if len(by_port) == 1:
            return by_port[0]
    return None


def serving_vllm_container(
    models: Collection[str],
    inspect_all: Callable[[], list[tuple[str, str, list[str]]]] = _docker_inspect_all,
    fallback_single: bool = True,
    *,
    images: Iterable[str | None] | None = None,
    ports: Iterable[int | None] | None = None,
    inspect_full: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """The image, vLLM build and launch argv of the serving container (#904).

    A backend that declares `image` runs vLLM in a container, so the build is
    the `vllm` package inside that image, read with `docker exec`. The head's
    own venv says nothing about it: every two-Spark vLLM row recorded the
    venv's 0.29.0 while the container ran 0.30.0. Best-effort, like
    `serving_sglang`: an empty dict when no container matches, and no
    `vllm` key when the version cannot be read, so the row says unknown
    (`engine_provenance`) rather than carrying the venv's guess.
    """
    by_id: dict[str, dict[str, Any]] = {}
    container_ports: dict[str, set[int]] | None = None
    if inspect_full is not None or inspect_all is _docker_inspect_all:
        full = (inspect_full or _docker_inspect_full)()
        entries = [_container_entry(info) for info in full]
        container_ports = {
            info.get("Id", "")[:12]: _container_ports(info) for info in full
        }
        by_id = {info.get("Id", "")[:12]: info for info in full}
    else:
        entries = inspect_all()
    hit = _vllm_container(
        models,
        entries,
        fallback_single=fallback_single,
        images=images,
        ports=ports,
        container_ports=container_ports,
    )
    if hit is None:
        return {}
    cid, image, cmd = hit
    got: dict[str, Any] = {"vllm_image": image, "server_argv": " ".join(cmd)}
    try:
        probe = subprocess.run(
            [
                "docker",
                "exec",
                cid,
                "python3",
                "-c",
                (
                    "import vllm, torch; print(vllm.__version__, "
                    "torch.__version__, torch.version.cuda or '', sep='|')"
                ),
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        probe = None
    lines = probe.stdout.strip().splitlines() if probe and probe.returncode == 0 else []
    parts = lines[-1].split("|") if lines else []
    for key, value in zip(("vllm", "vllm_torch", "vllm_torch_cuda"), parts):
        if value:
            got[key] = value
    # Reuse the inspect already fetched when available; otherwise inspect `cid`.
    info = by_id.get(cid) if cid in by_id else container_inspect(cid)
    if info is not None:
        got.update(container_settings_from(info))
    head_id = (info or {}).get("Image")
    record = serving_image(
        head_id if isinstance(head_id, str) else None,
        cmd,
        models,
        fallback_single=fallback_single,
    )
    if record is not None:
        got["serving_image"] = record
    return got


def serving_image(
    head_id: str | None,
    cmd: list[str],
    models: Collection[str],
    fallback_single: bool = True,
) -> dict[str, Any] | None:
    """`env.serving_image`: the image each node serves, or None (#1516).

    The tag (`vllm_image`) and `vllm.__version__` cannot tell a local overlay
    from its base nightly, nor an image rebuilt under the same tag, nor a
    stale image on the worker. So a row records, per node, the image ID, the
    `org.local-llm.*` labels (the overlay's PR sha) and a hash of the layer
    list. The IDs differ between the two nodes' image stores; the layers do
    not (`node_image`). `head_id` is the head container's `.Image`. A
    two-node server (`--nnodes 2`) also reads the worker's rank-1 container
    over the fabric; a rank it cannot read is None, with the cause under
    `errors`, and `capture_versions` refuses the run.
    """
    two_node = node_image.is_two_node(cmd)
    errors: dict[str, str] = {}
    head = None
    try:
        head = node_image.inspect_image(0, head_id) if head_id else None
    except node_image.NodeUnreachable as exc:
        errors["rank0"] = str(exc)
    if head is None and "rank0" not in errors:
        errors["rank0"] = "docker inspect of the head's container or image failed"
    worker = None
    worker_container = None
    if two_node:
        names = set(models)
        if served := node_image.flag_value(cmd, "--served-model-name"):
            names.add(served)
        try:
            listed = node_image.running_containers(1)
            if listed is None:
                errors["rank1"] = "docker ps failed on the worker"
            else:
                rank1 = [
                    c
                    for c in listed
                    if node_image.flag_value(c[2], "--node-rank") == "1"
                ]
                hit = _vllm_container(names, rank1, fallback_single=fallback_single)
                if hit is None:
                    errors["rank1"] = (
                        "no rank-1 vLLM container serving "
                        f"{', '.join(sorted(map(str, names)))} on the worker"
                    )
                else:
                    worker_container = hit[0][:12]
                    worker_id = node_image.container_image_id(1, hit[0])
                    worker = (
                        node_image.inspect_image(1, worker_id) if worker_id else None
                    )
                    if worker is None:
                        errors["rank1"] = (
                            f"docker inspect of container {hit[0][:12]} or its "
                            "image failed on the worker"
                        )
        except node_image.NodeUnreachable as exc:
            errors["rank1"] = str(exc)
    if not two_node:
        errors.pop("rank0", None)
    record = node_image.serving_record(head, worker, two_node, errors)
    if record is not None and worker is not None and worker_container:
        # #680 finding 2: server_facts.py reads this container's env, so the
        # image and the env in a row describe the same worker container.
        record["rank1_container"] = worker_container
    return record


def serving_tensorfold(
    models: Collection[str],
    inspect_all: Callable[[], list[tuple[str, str, list[str]]]] = _docker_inspect_all,
) -> dict[str, Any]:
    """The image, TensorFold build and launch argv of the serving container.

    #213/#647: no TensorFold row recorded a `server_argv`, so none said how
    the engine was split (`--tp`) or which patched build served it; rows read
    `tensorfold_version=unknown` (#320). The recipe runs `tensorfold serve`
    in a container named for the model with `--name`. The image tag carries
    the recipe's patch hash, so it is recorded beside the package version.
    An empty dict when no container matches, as `serving_sglang` does.
    """
    hit = None
    for cid, image, cmd in inspect_all():
        if "tensorfold" not in " ".join(cmd) or "serve" not in cmd:
            continue
        for i, tok in enumerate(cmd):
            if tok == "--name" and i + 1 < len(cmd) and cmd[i + 1] in models:
                hit = (cid, image, cmd)
    if hit is None:
        return {}
    cid, image, cmd = hit
    got: dict[str, Any] = {"tensorfold_image": image, "server_argv": " ".join(cmd)}
    try:
        probe = subprocess.run(
            [
                "docker",
                "exec",
                cid,
                "python3",
                "-c",
                "import tensorfold; print(tensorfold.__version__)",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        probe = None
    lines = probe.stdout.strip().splitlines() if probe and probe.returncode == 0 else []
    if lines and lines[-1].strip():
        got["tensorfold"] = lines[-1].strip()
    else:
        # The Zig engine (#919) has no Python package, so the import fails;
        # the recipe stamps its commit on the image instead (#680 finding 22,
        # #1358, #1401).
        labels = _image_labels(cid)
        commit = next(
            (
                v.strip()
                for key in TENSORFOLD_COMMIT_LABELS
                if isinstance(v := labels.get(key), str) and v.strip()
            ),
            None,
        )
        if commit:
            got["tensorfold"] = f"zig@{commit[:12]}"
    got.update(container_settings(cid))
    return got


def serving_tensorfold_native(models: Collection[str]) -> dict[str, Any]:
    """The build and launch argv of a native TensorFold server on the host (#1066).

    The 1.0.x release archive runs `bin/tensorfold-native serve` with no
    container, so `serving_tensorfold` finds nothing and the row would read
    `tensorfold_version=unknown`. The process is matched by its `--alias` or
    `--name`; the build is the running binary's own `--version`. An empty dict
    when no such process serves one of `models`.
    """
    try:
        out = subprocess.run(
            ["ps", "ax", "-o", "command="],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    for line in out.splitlines():
        parts = line.split()
        if (
            not parts
            or not parts[0].endswith("tensorfold-native")
            or "serve" not in parts
        ):
            continue
        names = {
            parts[i + 1]
            for i, tok in enumerate(parts[:-1])
            if tok in ("--alias", "--name")
        }
        if not names & set(models):
            continue
        got = {"server_argv": " ".join(parts)}
        try:
            ver = subprocess.run(
                [parts[0], "--version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                check=False,
            ).stdout.split()
        except (OSError, subprocess.SubprocessError):
            ver = []
        if ver:
            got["tensorfold"] = ver[-1]
        return got
    return {}


def serving_tandemllm(models: Collection[str]) -> dict[str, Any]:
    """The build and launch argv of a TandemLLM server on the host (#1067).

    TandemLLM runs `server/app.py` from its own venv inside a tagged engine
    checkout (`install.sh --ref`). The process is matched by its
    `--served-model`; the build is the checkout's `VERSION` and commit, read
    from the process's working directory. An empty dict when no such process
    serves one of `models`.
    """
    try:
        out = subprocess.run(
            ["ps", "ax", "-o", "pid=,command="],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    for line in out.splitlines():
        pid, _, command = line.strip().partition(" ")
        parts = command.split()
        if "server/app.py" not in parts or "--served-model" not in parts[:-1]:
            continue
        if parts[parts.index("--served-model") + 1] not in models:
            continue
        got = {"server_argv": " ".join(parts)}
        try:
            tree = pathlib.Path(os.readlink(f"/proc/{pid}/cwd"))
            version = (tree / "VERSION").read_text().strip()
        except OSError:
            return got
        try:
            sha = subprocess.run(
                ["git", "-C", str(tree), "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                check=False,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            sha = ""
        got["tandemllm"] = f"{version}@{sha}" if sha else version
        return got
    return {}


#: The label jayleaton/deepseek-v41-tensorfold-spark puts the engine commit in.
TENSORFOLD_ZIG_LABEL = "org.tensorfold.zig-commit"
# Newer jayleaton/deepseek-v41-tensorfold-spark builds stamp it here (#1401).
TENSORFOLD_REVISION_LABEL = "org.tensorfold.revision"
# MiaAI's 1104 recipe stamps the engine commit under this key instead (#1358).
TENSORFOLD_REF_LABEL = "tf.ref"
TENSORFOLD_COMMIT_LABELS = (
    TENSORFOLD_ZIG_LABEL,
    TENSORFOLD_REVISION_LABEL,
    TENSORFOLD_REF_LABEL,
)


def _image_labels(cid: str) -> dict[str, Any]:
    """The labels of a running container's image, or {} if unreadable."""
    try:
        out = subprocess.run(
            ["docker", "inspect", "--format", "{{json .Config.Labels}}", cid],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        ).stdout
        labels = json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    return labels if isinstance(labels, dict) else {}


def _image_label(cid: str, key: str) -> str | None:
    """One label of a running container's image, or None if unreadable."""
    value = _image_labels(cid).get(key)
    return value.strip() or None if isinstance(value, str) else None


#: Launch flags that set how a server splits the model, per engine, mapped to
#: one vocabulary. A store-true flag maps to True; a valued flag to its int.
_PARALLEL_FLAGS = {
    "--tp": "tensor",  # TensorFold, SGLang
    "--tp-size": "tensor",  # SGLang
    "--tensor-parallel-size": "tensor",  # vLLM
    "-tp": "tensor",  # vLLM short form
    "--pipeline-parallel-size": "pipeline",  # vLLM
    "-pp": "pipeline",
    "--pp-size": "pipeline",  # SGLang
    "--data-parallel-size": "data",  # vLLM
    "--dp-size": "data",  # SGLang
    "--ep-size": "expert",  # SGLang: an int
    "--enable-expert-parallel": "expert",  # vLLM: store-true
    "--nnodes": "nodes",  # SGLang
}


def parallelism(argv: str | None) -> dict[str, int | bool]:
    """How the server split the model, read from its own launch argv (#647).

    Only what the command line states: a flag left at its default is absent,
    never filled in as 1, because the default differs by engine and version.
    `{}` for no argv, so a row without one stays visibly unrecorded.
    """
    if not argv:
        return {}
    tokens = argv.split()
    got: dict[str, int | bool] = {}
    for i, tok in enumerate(tokens):
        flag, _, inline = tok.partition("=")
        key = _PARALLEL_FLAGS.get(flag)
        if key is None:
            continue
        value = inline or (tokens[i + 1] if i + 1 < len(tokens) else "")
        if value.isdigit():
            got[key] = int(value)
        elif not inline and (not value or value.startswith("-")):
            got[key] = True
    return got


def vllm_venv_trees(backends: Mapping[str, dict[str, Any]]) -> list[Any]:
    """The venvs to read for the vLLM backends that run bare, not in an image."""
    return [
        b.get("engine_tree")
        for b in backends.values()
        if (b.get("engine") or "").lower() == "vllm" and not b.get("image")
    ]


def vllm_image_models(backends: Mapping[str, dict[str, Any]]) -> set[str]:
    """The served models of the vLLM backends that run from a container image."""
    return {
        str(b["model"])
        for b in backends.values()
        if (b.get("engine") or "").lower() == "vllm"
        and b.get("image")
        and b.get("model")
    }


#: The port llama-server listens on when started without --port.
LLAMACPP_DEFAULT_PORT = 8080

#: Backend port -> the llama-server port behind it. :11500 is the shim that
#: fronts :8020 for Claude Code.
LLAMACPP_PORTS = {8020: 8020, 11500: 8020}


def llamacpp_server_port(backend: Mapping[str, Any]) -> int | None:
    """The llama-server port behind one backend, or None (#213).

    A backend on a port in LLAMACPP_PORTS reaches the server that map names.
    Any other backend that declares `engine = "llama.cpp"` reaches the server
    named by its `engine_url`, else by its own `base_url`: the arms on
    :8021-:8023 and the desktop's :8080 talk to llama-server directly. A shim
    with no `engine_url` then finds no llama-server on its port, so its row
    states no argv rather than another server's.
    """
    port = urlparse(backend.get("base_url") or "").port
    if port in LLAMACPP_PORTS:
        return LLAMACPP_PORTS[port]
    if str(backend.get("engine") or "").lower() != "llama.cpp":
        return None
    return urlparse(backend.get("engine_url") or "").port or port


def llamacpp_port(backends: Mapping[str, Mapping[str, Any]]) -> int | None:
    """The llama-server port the run's llama.cpp backend reaches, or None."""
    for b in backends.values():
        if (port := llamacpp_server_port(b)) is not None:
            return port
    return None


#: Engines whose launch argv `capture_versions` reads (#213): vLLM, SGLang and
#: TensorFold from their containers or processes, llama.cpp, ds4, Hyperflare and
#: SmallTide from the process on the backend's port, TandemLLM from its checkout. The
#: same set as `scripts/server_facts.ARGV_ENGINES`, which applies the rule to
#: remote facts; a test keeps the two equal.
ARGV_ENGINES = frozenset(
    {
        "vllm",
        "tensorfold",
        "sglang",
        "llama.cpp",
        "tandemllm",
        "ds4",
        "hyperflare",
        "smalltide",
        "rexl3",
        "tesserax",
    }
)


def argv_gaps(
    env_for: Mapping[str, dict[str, Any]],
    backends: Mapping[str, Mapping[str, Any]],
    reason: str | None,
) -> list[str]:
    """The refusals for local rows without a launch argv (#213).

    The local half of #1381's rule: a new row carries `server_argv`, or
    `server_argv_missing` with the reason. For an engine in ARGV_ENGINES, no
    argv means the reader missed the server, so the row needs `reason` (the
    `--no-argv-reason` text). An engine with no reader, and a hosted backend,
    record why on their own. A reason already on the env (a remote row's,
    from the server facts) stands. Sets `server_argv_missing` in each env and
    returns one refusal per backend that has neither.
    """
    reason = (reason or "").strip()
    gaps = []
    for name, b in backends.items():
        env = env_for[name]
        if env.get("server_argv") or env.get("server_argv_missing"):
            continue
        engine = str(b.get("engine") or "").lower()
        if not b.get("base_url"):
            env["server_argv_missing"] = "hosted API: no local server process (#213)"
        elif engine not in ARGV_ENGINES:
            env["server_argv_missing"] = reason or (
                f"no launch-argv reader for engine {engine!r} (#213)"
            )
        elif reason:
            env["server_argv_missing"] = reason
        else:
            gaps.append(
                f"no server_argv for backend {name!r}: the {engine} launch-argv "
                "reader found no serving process or container for it (#213). "
                "Check that the server runs on this machine on the backend's "
                "port (a shim must declare engine_url), or pass "
                "--no-argv-reason TEXT to record why the rows carry none."
            )
    return gaps


#: The reasoning effort in a server's argv: `--reasoning-effort low`, and
#: `{"reasoning_effort":"low"}` inside `--default-chat-template-kwargs`.
_ARGV_EFFORT = re.compile(
    r"""reasoning[-_]effort[\\"'=:\s]+([a-z0-9][\w.]*)""", re.IGNORECASE
)

#: What `argv_effort` returns for an argv that names no effort: the server then
#: runs its own default.
EFFORT_UNSET = "unset"


def argv_effort(argv: str) -> str:
    """The reasoning effort a server argv sets, or `EFFORT_UNSET` (#1783)."""
    found = {m.lower() for m in _ARGV_EFFORT.findall(argv)}
    return "+".join(sorted(found)) or EFFORT_UNSET


def server_effort_gaps(
    env_for: Mapping[str, Mapping[str, Any]],
    backends: Mapping[str, Mapping[str, Any]],
    history: Iterable[dict[str, Any]],
    clients: Sequence[str],
) -> list[str]:
    """The refusals for a server whose reasoning effort is the wrong one (#1783).

    A recipe's default can change the effort between two launches, and the rows
    then join the old series under the same name. On #1745, 93 rows at `high`
    joined 258 rows at `low`, and the verdict blamed the recipe and the client.

    A backend's `server_effort` in tasks.toml decides. Without one, the newest
    row of the backend that records an argv does. That second rule only warns
    when OpenCode sends the effort itself (`client_effort`): the server's value
    is then a default that no request uses.

    An effort that an environment variable or a chat template sets is not in
    the argv, so it reads as `EFFORT_UNSET` here.
    """
    recorded: dict[str, str] = {}
    for row in history:
        name = row.get("backend")
        argv = (row.get("env") or {}).get("server_argv")
        # The ledger is append-only, so the last row seen is the newest.
        if name in backends and argv and not results.is_excluded(row):
            recorded[str(name)] = argv_effort(str(argv))
    gaps = []
    for name, b in backends.items():
        argv = env_for[name].get("server_argv")
        declared = b.get("server_effort")
        if not argv:
            if declared:
                logger.warning(
                    "backend %s declares server_effort %r, but its server argv is "
                    "not recorded, so the effort is not checked (#1783)",
                    name,
                    declared,
                )
            continue
        got = argv_effort(str(argv))
        want = declared or recorded.get(name)
        if want is None or got == want:
            continue
        source = (
            "tasks.toml declares server_effort"
            if declared
            else "its newest recorded row has"
        )
        why = (
            f"backend {name!r} runs at server reasoning effort {got!r}, but "
            f"{source} {want!r} (#1783)."
        )
        client_sends = b.get("client_effort") not in (None, EFFORT_UNSET)
        if not declared and client_sends and set(clients) == {"opencode"}:
            logger.warning("%s OpenCode sends its own effort, so the run goes on.", why)
            continue
        gaps.append(
            f"{why} Relaunch the server at {want!r}, or measure the other effort "
            f"under its own backend name. If {got!r} is right for this backend, "
            "declare it as server_effort in tasks.toml."
        )
    return gaps


#: Engines that take the reasoning level per request only (#1790). Their
#: server has no setting for a default level, so the argv check above reads
#: "unset" for every launch and cannot see the effort the trials ran at.
#: SmallTide v0.4.3: with no `reasoning_effort` in the request, the chat
#: encoder picks "high" (`resolve_nemochonk_effort` in
#: crates/smalltide-cli/src/nemochonk_chat.rs at 49959b5c), and so does any
#: value it does not know. Its one server-side reasoning control, a budget, is
#: refused by `smalltide_config_gaps`.
PER_REQUEST_EFFORT_ENGINES = frozenset({"smalltide"})


def per_request_effort_gaps(
    backends: Mapping[str, Mapping[str, Any]],
    history: Iterable[dict[str, Any]],
    clients: Sequence[str],
) -> list[str]:
    """The refusals for an engine whose effort only the client sets (#1790).

    For such a backend the client's effort is the series' effort, so:

    - `client_effort` must name a value. "unset" or no declaration means no
      request carries one, and the server runs its own default (high).
    - `server_effort`, when declared, must be "unset": the argv cannot set one.
    - Only OpenCode runs it. `check_opencode_client_effort` (live batches) and
      `client_container.py` check that OpenCode's entry is configured to send
      `client_effort`. That is the config, not the wire: on 2026-12-21 a
      capture of OpenCode 2.6.6 (`scripts/opencode_request_capture.py`) showed
      `reasoning_effort: "low"` on the chat turn and the title request. No
      other client is checked at all.
    - The newest recorded row's `client_effort` must match, so a changed
      declaration cannot join the old series under the same name.
    """
    recorded: dict[str, str] = {}
    for row in history:
        name = row.get("backend")
        effort = row.get("client_effort")
        # The ledger is append-only, so the last row seen is the newest.
        if name in backends and effort and not results.is_excluded(row):
            recorded[str(name)] = str(effort)
    gaps = []
    for name, b in backends.items():
        engine = str(b.get("engine") or "").lower()
        if engine not in PER_REQUEST_EFFORT_ENGINES:
            continue
        sent = b.get("client_effort")
        if sent in (None, EFFORT_UNSET):
            gaps.append(
                f"backend {name!r} runs on {engine}, which takes the reasoning "
                "effort per request only, but it declares client_effort "
                f"{sent!r}: no request would carry an effort, and the server "
                "would run its default (high). Declare the effort the client "
                'sends, for example client_effort = "low" (#1790).'
            )
            continue
        declared = b.get("server_effort")
        if declared is not None and declared != EFFORT_UNSET:
            gaps.append(
                f"backend {name!r} declares server_effort {declared!r}, but "
                f"{engine} has no server default for the reasoning level. Declare "
                f'server_effort = "unset", and set the effort with '
                "client_effort (#1790)."
            )
        others = sorted(set(clients) - {"opencode"})
        if others:
            gaps.append(
                f"backend {name!r} runs on {engine}, whose effort only the "
                f"client sends, and only OpenCode's entry is checked to send "
                f"client_effort {sent!r}. Clients {others} would send none, "
                "and the server would run at high (#1790)."
            )
        if (was := recorded.get(name)) is not None and was != sent:
            gaps.append(
                f"backend {name!r} declares client_effort {sent!r}, but its "
                f"newest recorded row has {was!r} (#1790). Measure the other "
                "effort under its own backend name."
            )
    return gaps


def series_ledger(
    asked: pathlib.Path, server_facts: dict[str, Any] | None
) -> pathlib.Path:
    """The ledger that holds this batch's earlier rows, for a dry run too.

    A dry run writes to a scratch file (#703), which has no history. `asked` is
    `--results` before that redirect.
    """
    if asked != RESULTS:
        return asked
    if server_facts is None:
        return RESULTS
    return remote.results_path(HERE.parents[1], server_facts)


def llamacpp_argv(ps_text: str, port: int | str) -> str | None:
    """The argv of the llama-server listening on `port`, or None (#213).

    Several llama-servers can run at once (:8020-:8023 are separate arms), so
    the match is on the port, not the first server found. The executable must
    be llama-server itself: a shell that tails its log does not count.
    """
    for line in ps_text.splitlines():
        parts = line.split()
        if not parts or pathlib.Path(parts[0]).name != "llama-server":
            continue
        listens: int | str = LLAMACPP_DEFAULT_PORT
        for i, tok in enumerate(parts):
            if tok == "--port" and i + 1 < len(parts):
                listens = parts[i + 1]
            elif tok.startswith("--port="):
                listens = tok.removeprefix("--port=")
        if str(listens) == str(port):
            return " ".join(parts)
    return None


def hyperflare_argv(ps_text: str, port: int | str) -> str | None:
    """The argv of the `flare run` serving `port`, or None (#1529 item 1).

    Modeled on `llamacpp_argv`. The process must be `flare run` itself
    (`preflight.flare_server`): `flare download`, cloudflared and a wrapper
    such as systemd-run do not count. The port must be explicit: without
    --port, flare takes server.port from the host config, else 8000
    (flare-cli/src/cli.rs `port` at d4a30dc0), so no default is guessed. The
    worker rank has no --port and serves no HTTP, so it never matches.
    """
    for line in ps_text.splitlines():
        parts = line.split()
        if not preflight.flare_server(parts):
            continue
        listens = None
        for i, tok in enumerate(parts):
            if tok == "--port" and i + 1 < len(parts):
                listens = parts[i + 1]
            elif tok.startswith("--port="):
                listens = tok.removeprefix("--port=")
        if listens is not None and str(listens) == str(port):
            return " ".join(parts)
    return None


#: SmallTide's port when neither the env file nor the process sets
#: SMALLTIDE_PORT (the release's README and `.env.*.example` files, v0.4.3).
SMALLTIDE_DEFAULT_PORT = 8000
#: SmallTide config names whose values are not recorded: the run.py-wide
#: `_SECRET_NAME` words, except that TOKEN must be a whole name part, so
#: SMALLTIDE_KV_INITIAL_TOKENS and SMALLTIDE_MAX_TOKENS (sizes) stay.
_SMALLTIDE_SECRET_NAME = re.compile(
    r"KEY|SECRET|PASS|CREDENTIAL|(^|_)TOKEN(_|$)", re.IGNORECASE
)


def parse_env_file(text: str) -> dict[str, str]:
    """`SMALLTIDE_*` settings from an env file, as SmallTide reads it.

    Mirrors `load_dotenv` (crates/smalltide-cli/src/settings.rs at 49959b5c):
    blank and `#` lines skipped, an `export ` prefix dropped, one pair of
    matching quotes removed, else an unquoted ` #` starts a comment. Names
    that look like secrets are dropped (`_SMALLTIDE_SECRET_NAME`).
    """
    got = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ")
        key, eq, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not eq or not key.startswith("SMALLTIDE_"):
            continue
        if _SMALLTIDE_SECRET_NAME.search(key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value[: value.index(" #")].rstrip()
        got[key] = value
    return got


def smalltide_env_file(
    tokens: Sequence[str],
    cwd: pathlib.Path | None,
    environ: Mapping[str, str],
    exe_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """The env file a `smalltide-cli` argv loads, or None if it cannot be told.

    The explicit file from the argv (`preflight.smalltide_split`), then
    SMALLTIDE_ENV, then `.env` in the working directory if it exists, then
    `.env` beside the executable if it exists, else the working directory's
    `.env` (`load_dotenv` in settings.rs at 49959b5c). A relative path is
    resolved against the process's working directory.
    """
    explicit, _ = preflight.smalltide_split(tokens)
    chosen = explicit or environ.get("SMALLTIDE_ENV")
    if chosen:
        path = pathlib.Path(chosen).expanduser()
        if path.is_absolute():
            return path
        return cwd / path if cwd is not None else None
    if cwd is None:
        return None
    if (cwd / ".env").exists():
        return cwd / ".env"
    if exe_dir is not None and (exe_dir / ".env").exists():
        return exe_dir / ".env"
    return cwd / ".env"


def _proc_cwd(pid: int) -> pathlib.Path | None:
    try:
        return pathlib.Path(os.readlink(f"/proc/{pid}/cwd"))
    except OSError:
        return None


def _proc_exe_dir(pid: int) -> pathlib.Path | None:
    try:
        return pathlib.Path(os.readlink(f"/proc/{pid}/exe")).parent
    except OSError:
        return None


def _proc_environ(pid: int) -> dict[str, str]:
    try:
        raw = pathlib.Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return {}
    got = {}
    for item in raw.split(b"\0"):
        key, eq, value = item.decode(errors="replace").partition("=")
        if eq:
            got[key] = value
    return got


def _proc_started(pid: int) -> float | None:
    """The process's start, in epoch seconds, from /proc; None if unreadable."""
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
        boot = next(
            float(line.split()[1])
            for line in pathlib.Path("/proc/stat").read_text().splitlines()
            if line.startswith("btime ")
        )
        # Field 22 (starttime, clock ticks since boot); the name in field 2
        # may hold spaces, so count from after its closing parenthesis.
        ticks = float(stat.rsplit(")", 1)[1].split()[19])
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _mtime(path: pathlib.Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def smalltide_argv(
    ps_text: str,
    port: int | str,
    cwd_of: Callable[[int], pathlib.Path | None] = _proc_cwd,
    environ_of: Callable[[int], dict[str, str]] = _proc_environ,
    exe_dir_of: Callable[[int], pathlib.Path | None] = _proc_exe_dir,
    started_of: Callable[[int], float | None] = _proc_started,
    mtime_of: Callable[[pathlib.Path], float | None] = _mtime,
) -> tuple[str, dict[str, Any]] | None:
    """(argv, config) of the `smalltide-cli serve` on `port`, or None (#1790).

    `ps_text` is `ps ax -o pid=,command=`. SmallTide refuses configuration
    flags (`moved_to_env` in crates/smalltide-cli/src/lib.rs at 49959b5c), so
    its argv names only an env file, and every serving setting is in that file
    or in SMALLTIDE_* variables of the process, which win over the file. The
    config holds `env_file`, its `settings`, the process's own `process_env`,
    secret names dropped, and `env_file_newer_than_process` when the file
    changed after the server started: then the settings may not be the ones
    it runs with. The port comes from SMALLTIDE_PORT in the process env, else
    the file, else `SMALLTIDE_DEFAULT_PORT`. A server whose env file cannot be
    read has no known port and never matches.
    """
    for line in ps_text.splitlines():
        pid_text, _, command = line.strip().partition(" ")
        tokens = command.split()
        if not pid_text.isdigit() or preflight.smalltide_subcommand(tokens) != "serve":
            continue
        pid = int(pid_text)
        environ = environ_of(pid)
        path = smalltide_env_file(tokens, cwd_of(pid), environ, exe_dir_of(pid))
        try:
            settings = parse_env_file(path.read_text()) if path else None
        except OSError:
            settings = None
        if path is None or settings is None:
            continue
        process_env = {
            k: v
            for k, v in environ.items()
            if k.startswith("SMALLTIDE_") and not _SMALLTIDE_SECRET_NAME.search(k)
        }
        listens = (
            process_env.get("SMALLTIDE_PORT")
            or settings.get("SMALLTIDE_PORT")
            or SMALLTIDE_DEFAULT_PORT
        )
        if str(listens) != str(port):
            continue
        config: dict[str, Any] = {"env_file": str(path), "settings": settings}
        if process_env:
            config["process_env"] = process_env
        started, changed = started_of(pid), mtime_of(path)
        if started is None or changed is None:
            config["env_file_newer_than_process"] = "unknown"
        elif changed > started:
            config["env_file_newer_than_process"] = True
        return " ".join(tokens), config
    return None


#: SmallTide settings that do not change what a row measures: where it
#: listens. Every other one does, and `smalltide_config_gaps` compares them.
SMALLTIDE_UNMEASURED_SETTINGS = frozenset({"SMALLTIDE_HOST", "SMALLTIDE_PORT"})
#: SmallTide settings that cap reasoning on the server, and so change the
#: effort the client sends (#1790). SMALLTIDE_REASONING_BUDGET is the budget
#: for a request that sends none, and a budget of 0 turns thinking off
#: (`parse_reasoning_budget` and the chat handler in serving_core.rs at
#: 49959b5c). SMALLTIDE_MAX_THINKING_TOKENS is a soft cap on the thinking
#: block; at 49959b5c only the inkling2 server (server.rs) reads it, but a
#: later build may, so it is refused too.
SMALLTIDE_REASONING_SETTINGS = frozenset(
    {"SMALLTIDE_REASONING_BUDGET", "SMALLTIDE_MAX_THINKING_TOKENS"}
)


def smalltide_effective(config: Mapping[str, Any]) -> dict[str, str]:
    """The settings a SmallTide server runs with: the file's, then the process
    env's, which win (settings.rs `load_dotenv`)."""
    return {
        **dict(config.get("settings") or {}),
        **dict(config.get("process_env") or {}),
    }


def smalltide_config_gaps(
    env_for: Mapping[str, Mapping[str, Any]],
    backends: Mapping[str, Mapping[str, Any]],
    history: Iterable[dict[str, Any]],
) -> list[str]:
    """The refusals for a SmallTide server whose settings are not the series'.

    Its argv is always `smalltide-cli serve <file>`, so the pooling guard
    (results.pool_compatible reads `server_argv`) pools rows with different
    lanes, precision or MTP depth. So, for each SmallTide backend:

    - the live config must be read (`env.smalltide_config`);
    - the env file must not be newer than the server process;
    - no reasoning cap may be set (`SMALLTIDE_REASONING_SETTINGS`);
    - the settings, less `SMALLTIDE_UNMEASURED_SETTINGS`, must equal those of
      the newest non-excluded row of the backend that records a config.
    """
    recorded: dict[str, dict[str, str]] = {}
    for row in history:
        name = row.get("backend")
        config = (row.get("env") or {}).get("smalltide_config")
        # The ledger is append-only, so the last row seen is the newest.
        if (
            name in backends
            and isinstance(config, dict)
            and not results.is_excluded(row)
        ):
            recorded[str(name)] = smalltide_effective(config)
    gaps = []
    for name, b in backends.items():
        if str(b.get("engine") or "").lower() != "smalltide":
            continue
        config = env_for[name].get("smalltide_config")
        if not isinstance(config, dict):
            gaps.append(
                f"backend {name!r}: the SmallTide server's env file was not read, "
                "so its settings are unknown and its rows would pool with any "
                "other launch (#1790). Start the server on the backend's port."
            )
            continue
        if config.get("env_file_newer_than_process"):
            gaps.append(
                f"backend {name!r}: {config.get('env_file')} changed after the "
                "SmallTide server started (or the times cannot be read), so the "
                "recorded settings may not be the running ones. Restart the "
                "server (#1790)."
            )
        live = smalltide_effective(config)
        if capped := sorted(SMALLTIDE_REASONING_SETTINGS & set(live)):
            gaps.append(
                f"backend {name!r}: the SmallTide server sets {capped}, a "
                "server-side reasoning cap, so the trials would not run at the "
                f"client's effort {b.get('client_effort')!r}. Remove it, or "
                "measure it under its own backend name (#1790)."
            )
        if (was := recorded.get(name)) is None:
            continue
        changed = sorted(
            k
            for k in (set(was) | set(live)) - SMALLTIDE_UNMEASURED_SETTINGS
            if was.get(k) != live.get(k)
        )
        if changed:
            gaps.append(
                f"backend {name!r}: the SmallTide server runs with other settings "
                f"than its newest recorded row: {changed} (#1790). Relaunch it "
                "with the recorded settings, or measure it under its own backend "
                "name."
            )
    return gaps


#: REXL3's HTTP port when the argv names none (`Args` default in
#: crates/server/src/main.rs at 5b710c61, #1791).
REXL3_DEFAULT_PORT = 8889


def rexl3_flag(tokens: Sequence[str], name: str) -> str | None:
    """The value of `name` in a `rexl3-serve` argv, or None.

    rexl3-serve takes `--name value` only, and a later flag replaces an
    earlier one (`parse_from` in crates/server/src/main.rs at 5b710c61).
    """
    got = None
    for i, tok in enumerate(tokens[:-1]):
        if tok == name:
            got = tokens[i + 1]
    return got


def rexl3_rank(tokens: Sequence[str], environ: Mapping[str, str]) -> str:
    """The tensor-parallel rank of a `rexl3-serve`: `--tp-rank`, then
    REXL3_TP_RANK, else "0" (`resolve_tp` in main.rs at 5b710c61: a flag
    wins over the variable). Rank 0 serves HTTP; every other rank follows."""
    return rexl3_flag(tokens, "--tp-rank") or environ.get("REXL3_TP_RANK") or "0"


#: Variables that change what a REXL3 launch logs, not what it measures
#: (#1791). The settings checks ignore them, as SmallTide's ignore
#: `SMALLTIDE_UNMEASURED_SETTINGS`. Only NCCL_* of these has a recorded prefix
#: today; the others are listed so that a later prefix cannot make them count.
REXL3_UNMEASURED_ENV = frozenset(
    {
        "NCCL_DEBUG",
        "NCCL_DEBUG_SUBSYS",
        "NCCL_DEBUG_FILE",
        "RUST_LOG",
        "RUST_BACKTRACE",
    }
)


def rexl3_server_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The engine variables of a native REXL3 process, as a row records them.

    The filter is the containers' (`engine_settings_from`): engine prefixes
    only, secrets dropped by name (REXL3_API_KEY), IPv4 addresses and home
    paths masked. The recipe's switches are variables, not flags
    (REXL3_DSV41_SPEC_LEARN, REXL3_DSV41_MOE_TOPP, REXL3_GLM_PDL, NCCL_*), so
    two launches with one argv can differ here. REXL3_DSV41_KV is recorded
    too, but `--kv-dtype` overwrites it at boot (`apply_kv_dtype` in main.rs
    at 5b710c61). REXL3_MALLOC_REEXEC=0 is set by the server itself when it
    re-executes with MALLOC_ARENA_MAX=2 (`reexec_arena_cap` in main.rs).
    """
    info = {"Config": {"Env": [f"{k}={v}" for k, v in environ.items()]}}
    return dict(engine_settings_from(info).get("server_env") or {})


def rexl3_measured_env(env: Mapping[str, Any] | None) -> dict[str, Any]:
    """`env` less `REXL3_UNMEASURED_ENV`: the variables a comparison reads."""
    return {k: v for k, v in (env or {}).items() if k not in REXL3_UNMEASURED_ENV}


#: The flags that differ between the two ranks of one launch, and how many
#: values each takes: where rank 0 listens for HTTP, and the rank (#1791).
REXL3_RANK_FLAGS = {"--host": 1, "--tp-rank": 1, "--allow-keyless-network-bind": 0}


def rexl3_launch(argv: str, *, drop_rank_flags: bool = False) -> str:
    """A `rexl3-serve` argv in the form the settings checks compare (#1791).

    The executable and the `--model` directory become their names, so the
    same release and pack under another home compare equal. With
    `drop_rank_flags`, `REXL3_RANK_FLAGS` and their values are removed too:
    what is left must be the same on both ranks of one launch.
    """
    tokens = argv.split()
    out: list[str] = []
    skip = 0
    for i, tok in enumerate(tokens):
        if skip:
            skip -= 1
            continue
        if drop_rank_flags and tok in REXL3_RANK_FLAGS:
            skip = REXL3_RANK_FLAGS[tok]
            continue
        if i == 0 or (i > 0 and tokens[i - 1] == "--model"):
            tok = pathlib.PurePath(tok).name
        out.append(tok)
    return " ".join(out)


def _rexl3_processes(
    ps_text: str, environ_of: Callable[[int], dict[str, str]]
) -> list[tuple[int, list[str], dict[str, str]]]:
    """(pid, argv tokens, environment) of each REXL3 server in `ps_text`."""
    found = []
    for line in ps_text.splitlines():
        pid_text, _, command = line.strip().partition(" ")
        tokens = command.split()
        if pid_text.isdigit() and preflight.rexl3_server(tokens):
            found.append((int(pid_text), tokens, environ_of(int(pid_text))))
    return found


def rexl3_argv(
    ps_text: str,
    port: int | str,
    environ_of: Callable[[int], dict[str, str]] = _proc_environ,
) -> tuple[str, dict[str, str], int] | None:
    """(argv, server_env, pid) of the rank-0 `rexl3-serve` on `port` (#1791).

    None when there is none. `ps_text` is `ps ax -o pid=,command=`. The
    process must be a server (`preflight.rexl3_server`) of rank 0: a follower
    rank serves no HTTP, so on one node it never matches. The port is
    `--port`, else `REXL3_DEFAULT_PORT`. `server_env` is `rexl3_server_env`.
    """
    for pid, tokens, environ in _rexl3_processes(ps_text, environ_of):
        if rexl3_rank(tokens, environ) != "0":
            continue
        listens = rexl3_flag(tokens, "--port") or REXL3_DEFAULT_PORT
        if str(listens) == str(port):
            return " ".join(tokens), rexl3_server_env(environ), pid
    return None


def rexl3_follower(
    ps_text: str, environ_of: Callable[[int], dict[str, str]] = _proc_environ
) -> tuple[str, dict[str, str], int] | None:
    """(argv, server_env, pid) of the one follower `rexl3-serve` on a node.

    For the worker of a two-Spark group (`server_facts.py --cluster-peer`,
    #1791). A node with no follower, or with more than one, gives None:
    which one serves the head's group cannot be told, so none is guessed.
    """
    found = [
        (" ".join(tokens), rexl3_server_env(environ), pid)
        for pid, tokens, environ in _rexl3_processes(ps_text, environ_of)
        if rexl3_rank(tokens, environ) != "0"
    ]
    return found[0] if len(found) == 1 else None


def sha256_of(path: str | pathlib.Path) -> str | None:
    """The sha256 of the file at `path`, or None if it cannot be read."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def rexl3_exe(pid: int, tree: str | None) -> dict[str, Any]:
    """Which binary the rank-0 process runs (#1791): `env.rexl3_exe`.

    `sha256` is the hash of `/proc/<pid>/exe`, the file the process runs even
    when the path was replaced after it started; None if it cannot be read.
    `engine_tree_binary` is True only when that file is the backend's
    release binary (`engine_identity.release_binary`). Hashed once per batch.
    """
    exe = f"/proc/{pid}/exe"
    same = False
    binary = (
        engine_identity.release_binary("rexl3", pathlib.Path(tree).expanduser())
        if tree
        else None
    )
    if binary is not None:
        try:
            same = os.path.samefile(exe, binary[0])
        except OSError:
            same = False
    return {"sha256": sha256_of(exe), "engine_tree_binary": same}


#: The parts of a REXL3 launch that `rexl3_settings_gaps` compares with the
#: newest recorded row: the head's argv and variables, and the worker rank's
#: (#1791). `results.pool_compatible` reads only the argv flags that change
#: the graph, and REXL3's slots, KV type, drafting, prefix cache and vision
#: flags are not among them, so the whole argv is compared here.
REXL3_SETTINGS = (
    ("server_argv",),
    ("server_env",),
    ("cluster", "peer", "server_argv"),
    ("cluster", "peer", "server_env"),
)


def _dig(env: Mapping[str, Any], path: Sequence[str]) -> Any:
    got: Any = env
    for key in path:
        got = got.get(key) if isinstance(got, Mapping) else None
    return got


def _rexl3_part(path: Sequence[str], value: Any) -> Any:
    """A recorded part in the form `rexl3_settings_gaps` compares."""
    if value is None:
        return None
    if path[-1] == "server_argv":
        return rexl3_launch(str(value))
    if path[-1] == "server_env" and isinstance(value, Mapping):
        return rexl3_measured_env(value)
    return value


def rexl3_pack_dir(b: Mapping[str, Any]) -> str | None:
    """The `--model` directory name a REXL3 backend pins (#1791), or None.

    The backend's `weight_revisions` must hold exactly one Hugging Face repo
    and its full 40-character revision. The directory is then named as this
    repo names a pack under ~/models: `<owner>--<name>-<rev[:10]>`.
    """
    pinned = b.get("weight_revisions")
    if not isinstance(pinned, Mapping) or len(pinned) != 1:
        return None
    key, value = next(iter(pinned.items()))
    repo, rev = str(key), str(value)
    if repo.count("/") != 1 or not re.fullmatch(r"[0-9a-f]{40}", rev):
        return None
    return f"{repo.replace('/', '--')}-{rev[:10]}"


def _rexl3_pack_gaps(
    name: str, b: Mapping[str, Any], env: Mapping[str, Any]
) -> list[str]:
    """The refusals for a REXL3 rank that serves another pack (#1791).

    Two arms share the engine, the recipe, the port and the unit names, and
    differ only in the pack. Without this check a first batch of either arm
    accepts the other arm's `--model`: the settings check compares only with
    rows under the same backend name. So each rank's `--model` directory
    name must be the one `rexl3_pack_dir` derives, and its
    `--served-model-name` must be the backend's `model`.
    """
    want = rexl3_pack_dir(b)
    if want is None:
        return [
            (
                f"backend {name!r} runs on rexl3 and pins no pack: declare "
                "weight_revisions with exactly one repo and its full revision (#1791)."
            )
        ]
    peer = _dig(env, ("cluster", "peer"))
    peer = peer if isinstance(peer, Mapping) else {}
    gaps = []
    ranks = (("0", env.get("server_argv")), ("1", peer.get("server_argv")))
    for rank, argv in ranks:
        if not argv:
            continue
        tokens = str(argv).split()
        model = rexl3_flag(tokens, "--model")
        got = pathlib.PurePath(model).name if model else None
        if got != want:
            gaps.append(
                f"backend {name!r}: REXL3 rank {rank} serves --model {got!r}, but "
                f"weight_revisions pins the pack directory {want!r} (#1791). "
                "Launch this backend's pack, or measure under the backend that "
                "pins this one."
            )
        served = rexl3_flag(tokens, "--served-model-name")
        if served != b.get("model"):
            gaps.append(
                f"backend {name!r}: REXL3 rank {rank} serves the name {served!r}, "
                f"not the backend's model {b.get('model')!r} (#1791)."
            )
    return gaps


def _rexl3_launch_gaps(
    name: str, b: Mapping[str, Any], env: Mapping[str, Any]
) -> list[str]:
    """The refusals for one REXL3 launch that does not hold together (#1791).

    On the two-Spark tier the worker rank must be recorded, both ranks must
    run one argv (less `REXL3_RANK_FLAGS`) and one set of variables (less
    `REXL3_UNMEASURED_ENV`), and both must run the same binary. No variable
    differs between the two nodes in this launch: the fabric interface and
    device names are the same on both, and the NCCL library path is masked
    to `~`. The head must run the backend's release binary, and each rank
    the backend's pack (`_rexl3_pack_gaps`).
    """
    gaps = _rexl3_pack_gaps(name, b, env)
    head_argv = env.get("server_argv")
    exe = env.get("rexl3_exe")
    if head_argv and not (isinstance(exe, Mapping) and exe.get("engine_tree_binary")):
        gaps.append(
            f"backend {name!r}: the REXL3 rank 0 does not run the release binary in "
            f"engine_tree {b.get('engine_tree')!r} (env.rexl3_exe {exe!r}), so its "
            "version is not the one the rows name (#1791). Launch that binary."
        )
    if b.get("tier") != "gb10-spark-x2":
        return gaps
    peer = _dig(env, ("cluster", "peer"))
    peer = peer if isinstance(peer, Mapping) else {}
    peer_argv = peer.get("server_argv")
    if not peer_argv:
        gaps.append(
            f"backend {name!r}: the REXL3 worker rank is not recorded "
            f"({peer.get('server_env_missing') or 'no env.cluster.peer.server_argv'}), "
            "so its settings cannot be checked (#1791). Write the facts with "
            "server_facts.py --cluster-peer while both ranks run."
        )
        return gaps
    if head_argv:
        head_flags = rexl3_launch(str(head_argv), drop_rank_flags=True)
        peer_flags = rexl3_launch(str(peer_argv), drop_rank_flags=True)
        if head_flags != peer_flags:
            gaps.append(
                f"backend {name!r}: the two REXL3 ranks run different flags (#1791): "
                f"rank 0 {head_flags!r}, rank 1 {peer_flags!r}. Relaunch both with "
                "one argv; only --host, --tp-rank and --allow-keyless-network-bind "
                "may differ."
            )
    head_env = rexl3_measured_env(env.get("server_env"))
    peer_env = rexl3_measured_env(peer.get("server_env"))
    if head_env != peer_env:
        changed = sorted(
            k
            for k in set(head_env) | set(peer_env)
            if head_env.get(k) != peer_env.get(k)
        )
        gaps.append(
            f"backend {name!r}: the two REXL3 ranks run different variables {changed} "
            "(#1791). Relaunch both with one set."
        )
    head_sha = exe.get("sha256") if isinstance(exe, Mapping) else None
    peer_sha = peer.get("exe_sha256")
    if not head_sha or head_sha != peer_sha:
        gaps.append(
            f"backend {name!r}: the two REXL3 ranks do not provably run one binary "
            f"(rank 0 sha256 {head_sha!r}, rank 1 {peer_sha!r}) (#1791)."
        )
    return gaps


def rexl3_settings_gaps(
    env_for: Mapping[str, Mapping[str, Any]],
    backends: Mapping[str, Mapping[str, Any]],
    history: Iterable[dict[str, Any]],
) -> list[str]:
    """The refusals for a REXL3 server that is not its series' (#1791).

    - Some side must set the reasoning effort. With no reasoning flag, the
      server's `--default-thinking off` inserts `enable_thinking: false` into
      a request that names no effort (`DefaultThinking::Off` in
      crates/server/src/reasoning_controls.rs at 5b710c61). Under
      `--default-thinking template` the DeepSeek-V4.1 template's own default
      decides, and it does not think (`template_thinks_by_default: false` in
      crates/server/src/formats/deepseek_v41.rs). `--default-reasoning-effort`
      replaces either (main.rs). So a backend whose `server_effort` and
      `client_effort` are both missing or "unset" would measure thinking off
      under a name that says nothing of it.
    - One launch must hold together (`_rexl3_launch_gaps`).
    - Each part in `REXL3_SETTINGS` must equal the newest non-excluded row's
      that records it, in the form `_rexl3_part` gives it. A first row has
      nothing to compare with.
    """
    recorded: dict[str, dict[tuple[str, ...], Any]] = {}
    for row in history:
        name = row.get("backend")
        env = row.get("env") or {}
        if name not in backends or results.is_excluded(row):
            continue
        # The ledger is append-only, so the last row seen is the newest.
        for path in REXL3_SETTINGS:
            if (value := _rexl3_part(path, _dig(env, path))) is not None:
                recorded.setdefault(str(name), {})[path] = value
    gaps = []
    for name, b in backends.items():
        if str(b.get("engine") or "").lower() != "rexl3":
            continue
        if b.get("server_effort") in (None, EFFORT_UNSET) and b.get(
            "client_effort"
        ) in (None, EFFORT_UNSET):
            gaps.append(
                f"backend {name!r} runs on rexl3 and sets no reasoning effort: "
                "a DeepSeek-V4.1 request that names none does not think unless "
                "the server has --default-reasoning-effort. Declare server_effort "
                "and launch with that flag, or declare client_effort (#1791)."
            )
        gaps += _rexl3_launch_gaps(name, b, env_for[name])
        was = recorded.get(name) or {}
        for path in REXL3_SETTINGS:
            live = _rexl3_part(path, _dig(env_for[name], path))
            if live is None or path not in was or was[path] == live:
                continue
            gaps.append(
                f"backend {name!r}: the REXL3 server's {'.'.join(path)} differs "
                f"from its newest recorded row's (#1791): {was[path]!r} then, "
                f"{live!r} now. Relaunch it with the recorded settings, or "
                "measure it under its own backend name."
            )
    return gaps


#: tesserax's HTTP port when the argv names none (`Options::default` in
#: frontend/serve/src/start.rs at 76a511fe, #1792).
TESSERAX_DEFAULT_PORT = 8080

#: The tesserax release binaries an approval covers, by sha256 (#1792), with
#: the release each is. docs/approved-sources.md holds the approval; a new
#: release needs a new approval and a new entry here. The asset name
#: (`tesserax-linux-arm64`) carries no version, so the hash is the version.
TESSERAX_RELEASES = {
    "a660bb8e5454d1598e7066e2355a2449e274e2a3b3ecc0a7ccc0a55c208668e0": "0.8.14",
}

#: Variables that turn peer-to-peer downloads back on (#1792). tesserax uses
#: peers only through a model-loader daemon that `MODEL_LOADER_STORE` names
#: (frontend/settings/src/lib.rs and frontend/recipe/src/magnet.rs at
#: 76a511fe); `--no-p2p` and the refusal of these keep it off.
TESSERAX_PEER_ENV = frozenset(
    {"MODEL_LOADER", "MODEL_LOADER_STORE", "TESSERA_P2P", "TESSERA_P2P_SEED"}
)

#: Where tesserax keeps fetched Hugging Face files:
#: `<cache>/hf/<owner>/<repo>/<40-hex revision>/`. On the head the cache is
#: ~/.cache/tessera/recipes; it does not read HF_HUB_CACHE for recipe weights
#: (seen on the #1792 fetch, 2026-12-21).
_TESSERAX_WEIGHT_PATH = re.compile(r"/hf/([^/\s]+/[^/\s]+)/([0-9a-f]{40})/")


def tesserax_model_flags(tokens: Sequence[str]) -> list[str]:
    """The tesserax argv up to `--` or `--also`, the part tesserax reads as
    its own flags (`split_flags` in frontend/command/src/source.rs at
    76a511fe). What follows goes elsewhere, so no check counts it."""
    out = []
    for tok in tokens:
        if tok in ("--", "--also"):
            break
        out.append(tok)
    return out


def tesserax_flag(tokens: Sequence[str], name: str) -> str | None:
    """The value of the first `name value` before `--` in a tesserax argv.

    The first, because the v2 resolver reads the first (`flag_value` in
    source.rs at 76a511fe). The declared-argv check refuses a repeat anyway.
    """
    own = tesserax_model_flags(tokens)
    for i, tok in enumerate(own[:-1]):
        if tok == name:
            return own[i + 1]
    return None


def tesserax_rank(tokens: Sequence[str]) -> str:
    """The tensor-parallel rank of a tesserax argv: `--rank`, else "0".

    A two-Spark launch passes `--rank 0` on the head and `--rank 1` on the
    worker, with one `--peers` list (#1792, the two-node launch of
    2026-12-22). Rank 0 serves the clients; a one-node launch has no
    `--rank` and is rank 0.
    """
    return tesserax_flag(tokens, "--rank") or "0"


def _tesserax_serves(ps_text: str) -> list[tuple[int, list[str]]]:
    """(pid, argv tokens) of each `tesserax ... serve` in `ps_text`."""
    found = []
    for line in ps_text.splitlines():
        pid_text, _, command = line.strip().partition(" ")
        tokens = command.split()
        if not pid_text.isdigit() or not preflight.tesserax_server(tokens):
            continue
        if "serve" in tesserax_model_flags(tokens)[1:]:
            found.append((int(pid_text), tokens))
    return found


def tesserax_argv(ps_text: str, port: int | str) -> tuple[str, int] | None:
    """(argv, pid) of the rank-0 `tesserax ... serve` on `port`, or None (#1792).

    `ps_text` is `ps ax -o pid=,command=`. The process must be a tesserax
    (`preflight.tesserax_server`) whose verb is `serve`, of rank 0
    (`tesserax_rank`): the clients talk to rank 0, so a follower rank on the
    same node never matches. The port is the `--port`, else
    `TESSERAX_DEFAULT_PORT`.
    """
    for pid, tokens in _tesserax_serves(ps_text):
        if tesserax_rank(tokens) != "0":
            continue
        listens = tesserax_flag(tokens, "--port") or TESSERAX_DEFAULT_PORT
        if str(listens) == str(port):
            return " ".join(tokens), pid
    return None


def tesserax_follower(ps_text: str) -> tuple[str, int] | None:
    """(argv, pid) of the one follower `tesserax ... serve` on a node.

    For the worker of a two-Spark launch (`server_facts.py --cluster-peer`,
    #1792). A node with no follower, or with more than one, gives None:
    which one serves the head's group cannot be told, so none is guessed.
    """
    found = [
        (" ".join(tokens), pid)
        for pid, tokens in _tesserax_serves(ps_text)
        if tesserax_rank(tokens) != "0"
    ]
    return found[0] if len(found) == 1 else None


def tesserax_exe(pid: int) -> dict[str, Any]:
    """Which tesserax binary the server runs (#1792): `env.tesserax_exe`.

    `sha256` is the hash of `/proc/<pid>/exe`, None if it cannot be read;
    `release` is its entry in `TESSERAX_RELEASES`, None for any other binary.
    """
    digest = sha256_of(f"/proc/{pid}/exe")
    return {"sha256": digest, "release": TESSERAX_RELEASES.get(digest or "")}


def tesserax_server_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The TESSERA_* and MODEL_LOADER* variables of a tesserax process, as a
    row records them (#1792): the containers' filter (`engine_settings_from`),
    so secrets are dropped by name and home paths and IPv4 addresses masked."""
    info = {"Config": {"Env": [f"{k}={v}" for k, v in environ.items()]}}
    return dict(engine_settings_from(info).get("server_env") or {})


def _git_text(root: pathlib.Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def tesserax_recipe(
    tokens: Sequence[str],
    recipe_dir: str | None,
    cwd: pathlib.Path | None,
    git: Callable[..., str | None] = _git_text,
) -> dict[str, Any]:
    """Where the server's `--recipe` resolves, on the server (#1792).

    `env.tesserax_recipe`, read where the process runs: the client container
    has another home, so it cannot resolve `~` or the server's links. Both
    paths are resolved (symlinks and `..`), and the recipe folder must be
    inside `recipe_dir`. `head` is the checkout's commit and `dirty` whether
    `git status` lists any change in the checkout. `folder` is the path
    inside the checkout; `why` says what could not be read.
    """
    recipe = tesserax_flag(tokens, "--recipe")
    if (why := tesserax_recipe_unreadable(recipe, recipe_dir)) is not None:
        return {"inside_recipe_dir": False, "why": why}
    assert recipe is not None and recipe_dir  # tesserax_recipe_unreadable
    path = pathlib.Path(recipe).expanduser()
    if not path.is_absolute() and cwd is not None:
        path = cwd / path
    real = pathlib.Path(os.path.realpath(path))
    root = pathlib.Path(os.path.realpath(pathlib.Path(recipe_dir).expanduser()))
    return tesserax_recipe_resolved(real, root, git)


def tesserax_recipe_unreadable(
    recipe: str | None, recipe_dir: str | None
) -> str | None:
    """Why a `--recipe` value cannot be checked against `recipe_dir`, or None.

    The checks that need no file system, shared by the head
    (`tesserax_recipe`) and the worker (`server_facts.peer_tesserax_settings`).
    """
    if recipe is None or not recipe_dir:
        return "no --recipe in the argv, or no recipe_dir on the backend"
    if recipe.startswith(("kindling:", "git+")):
        return f"--recipe {recipe} is read from the network"
    return None


def tesserax_recipe_resolved(
    real: pathlib.PurePath,
    root: pathlib.PurePath,
    git: Callable[..., str | None],
) -> dict[str, Any]:
    """`env.tesserax_recipe` from a resolved recipe folder and checkout root.

    `real` and `root` are already resolved (symlinks and `..`) on the node
    the process runs on. `git(root, *args)` runs git in the checkout there,
    or returns what it printed; None when git failed.
    """
    got: dict[str, Any] = {"inside_recipe_dir": False}
    try:
        folder = real.relative_to(root)
    except ValueError:
        got["why"] = (
            f"--recipe resolves outside recipe_dir ({mask_home_paths(str(real))})"
        )
        return got
    if str(folder) == ".":
        got["why"] = (
            "--recipe names recipe_dir itself, not a recipe folder inside it "
            f"({mask_home_paths(str(real))})"
        )
        return got
    got["inside_recipe_dir"] = True
    got["folder"] = str(folder)
    head = git(root, "rev-parse", "HEAD")
    got["head"] = head.strip() if head else None
    # The whole checkout, not only the folder: tesserax also reads the
    # generated index.v2.json and overlays.v2.json at its root (#1792 review).
    status = git(root, "status", "--porcelain")
    got["dirty"] = None if status is None else bool(status.strip())
    return got


def _proc_paths(pid: int) -> list[str]:
    """The files a process maps or holds open: /proc/<pid>/maps and fd links."""
    paths = []
    try:
        for line in pathlib.Path(f"/proc/{pid}/maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6:
                paths.append(parts[5])
    except OSError:
        pass
    try:
        for fd in pathlib.Path(f"/proc/{pid}/fd").iterdir():
            try:
                paths.append(os.readlink(fd))
            except OSError:
                continue
    except OSError:
        pass
    return paths


def tesserax_weights(paths: Iterable[str]) -> dict[str, list[str]]:
    """Repository -> the revisions among `paths` (#1792): `env.tesserax_weights`.

    tesserax keeps each fetched revision in its own directory
    (`_TESSERAX_WEIGHT_PATH`), so a mapped or open file names the revision it
    reads. Empty when none is open: the server may read with `pread` and close.
    """
    got: dict[str, set[str]] = {}
    for path in paths:
        for repo, rev in _TESSERAX_WEIGHT_PATH.findall(path):
            got.setdefault(repo, set()).add(rev)
    return {repo: sorted(revs) for repo, revs in sorted(got.items())}


def tesserax_launch(argv: str) -> str:
    """A tesserax argv in the form the checks compare (#1792): the executable
    as its name, home paths folded to `~`, so the head's argv and the
    declared one in tasks.toml compare equal."""
    tokens = mask_home_paths(argv).split()
    if tokens:
        tokens[0] = pathlib.PurePath(tokens[0]).name
    return " ".join(tokens)


def tesserax_rank_args(want: Sequence[Any], rank: str) -> list[str] | None:
    """`server_args` with the value of `--rank` replaced by `rank`, or None.

    A two-Spark backend declares rank 0's argv (#1792). The worker runs the
    same argv but for `--rank 1`: `--peers` lists both fabric addresses in
    the same order on both nodes, so no other flag differs. None when the
    declared argv has no `--rank` value.
    """
    args = [str(t) for t in want]
    own = tesserax_model_flags(args)
    for i, tok in enumerate(own[:-1]):
        if tok == "--rank":
            return [*args[: i + 1], rank, *args[i + 2 :]]
    return None


def _tesserax_rank_checks(
    name: str,
    b: Mapping[str, Any],
    who: str,
    want: Sequence[Any] | None,
    rec: Mapping[str, Any],
) -> list[str]:
    """The refusals for one tesserax process, from its own record (#1792).

    `who` names the process in the messages ("server" for rank 0 or a
    one-node launch, "worker rank 1" for the worker of a two-Spark launch).
    `want` is the argv it must run, less the executable. `rec` holds the
    process's `server_argv`, `tesserax_exe`, `tesserax_recipe`, `server_env`
    and `tesserax_weights`, as the head's env or `env.cluster.peer` has them.
    """
    gaps = []
    argv = str(rec.get("server_argv"))
    exe = rec.get("tesserax_exe")
    if not (isinstance(exe, Mapping) and exe.get("release")):
        gaps.append(
            f"backend {name!r}: the tesserax {who} does not run an approved "
            f"release binary (tesserax_exe {exe!r}); TESSERAX_RELEASES lists "
            "the approved sha256s (#1792)."
        )
    have = tesserax_launch(argv).split()[1:]
    if not isinstance(want, list) or have != [str(t) for t in want]:
        gaps.append(
            f"backend {name!r}: the tesserax {who}'s argv is not the one tasks.toml "
            f"declares (#1792): {' '.join(have)!r} runs, "
            f"{' '.join(map(str, want or []))!r} is declared. Launch it with "
            "server_args exactly: no --model, --recipe-overlay, --profile, "
            "--p2p-seed or other --variant/--component, and nothing after --."
        )
    recipe = rec.get("tesserax_recipe")
    recipe = recipe if isinstance(recipe, Mapping) else {}
    pin = str(b.get("recipe_pin") or "")
    if not recipe.get("inside_recipe_dir"):
        gaps.append(
            f"backend {name!r}: the tesserax {who}'s --recipe is not inside "
            f"recipe_dir on its node ({recipe.get('why') or 'tesserax_recipe not recorded'}), "
            "so recipe_pin does not cover it (#1792)."
        )
    elif not str(recipe.get("head") or "").startswith(pin) or not pin:
        gaps.append(
            f"backend {name!r}: the tesserax {who}'s recipe checkout is at "
            f"{recipe.get('head')!r}, not recipe_pin {pin!r} (#1792)."
        )
    elif recipe.get("dirty") is not False:
        gaps.append(
            f"backend {name!r}: the tesserax {who}'s recipe checkout (folder "
            f"{recipe.get('folder')!r}) has local changes (dirty "
            f"{recipe.get('dirty')!r}) (#1792). Restore it."
        )
    server_env = rec.get("server_env")
    peers = sorted(TESSERAX_PEER_ENV & set(server_env or {}))
    if peers:
        gaps.append(
            f"backend {name!r}: the tesserax {who} sets {peers}, which turn peer "
            "downloads on; the approval covers the Hugging Face revisions only (#1792)."
        )
    pinned = b.get("weight_revisions")
    pinned = pinned if isinstance(pinned, Mapping) else {}
    seen = rec.get("tesserax_weights")
    seen = seen if isinstance(seen, Mapping) else {}
    for repo, revs in seen.items():
        if repo not in pinned or list(revs) != [pinned[repo]]:
            gaps.append(
                f"backend {name!r}: the tesserax {who} reads {repo} at {list(revs)}, "
                f"but weight_revisions pins {pinned.get(repo)!r} (#1792)."
            )
    if not any(repo in pinned for repo in seen):
        if b.get("tier") == "gb10-spark-x2":
            # Two ranks: a rank with no pack file open could serve any
            # revision unseen, and nothing else pins the worker's (#1792
            # review). The drafter is never mapped, so it is not required.
            gaps.append(
                f"backend {name!r}: the tesserax {who} maps or holds open no file "
                "of a pinned weight repository, so the revision it serves is "
                "not checked (#1792). Record the facts after the model has loaded."
            )
        else:
            logger.warning(
                "backend %s: no tesserax weight file is mapped or open on the %s, so "
                "the revision it reads is not checked (#1792)",
                name,
                who,
            )
    return gaps


def _tesserax_checks(
    name: str, b: Mapping[str, Any], env: Mapping[str, Any]
) -> list[str]:
    """The refusals for one tesserax launch, from its own record (#1792).

    Rank 0 (the head) is checked against `server_args`. On the two-Spark
    tier the worker rank must be recorded (`env.cluster.peer`, written by
    `server_facts.py --cluster-peer`) and pass the same checks against
    `server_args` with `--rank 1`; both ranks must also run one binary and
    one set of TESSERA_*/MODEL_LOADER* variables.
    """
    want = b.get("server_args")
    gaps = _tesserax_rank_checks(name, b, "server", want, env)
    if b.get("tier") != "gb10-spark-x2":
        return gaps
    if missing := _tesserax_worker_missing(name, env):
        return [*gaps, missing]
    peer = _dig(env, ("cluster", "peer"))
    peer_want = tesserax_rank_args(want, "1") if isinstance(want, list) else None
    if peer_want is None:
        gaps.append(
            f"backend {name!r}: the two-Spark tesserax backend declares no --rank in "
            "server_args, so the worker's argv cannot be derived (#1792)."
        )
    gaps += _tesserax_rank_checks(name, b, "worker rank 1", peer_want, peer)
    head_exe, peer_exe = env.get("tesserax_exe"), peer.get("tesserax_exe")
    head_sha = head_exe.get("sha256") if isinstance(head_exe, Mapping) else None
    peer_sha = peer_exe.get("sha256") if isinstance(peer_exe, Mapping) else None
    if not head_sha or head_sha != peer_sha:
        gaps.append(
            f"backend {name!r}: the two tesserax ranks do not provably run one binary "
            f"(rank 0 sha256 {head_sha!r}, rank 1 {peer_sha!r}) (#1792)."
        )
    head_env = dict(env.get("server_env") or {})
    peer_env = dict(peer.get("server_env") or {})
    if head_env != peer_env:
        changed = sorted(
            k
            for k in set(head_env) | set(peer_env)
            if head_env.get(k) != peer_env.get(k)
        )
        gaps.append(
            f"backend {name!r}: the two tesserax ranks run different variables "
            f"{changed} (#1792). Relaunch both with one set."
        )
    return gaps


def _tesserax_worker_missing(name: str, env: Mapping[str, Any]) -> str | None:
    """The refusal for a two-Spark tesserax batch whose worker rank is not
    recorded, or None. Asked even when the head's argv is not recorded
    (`--no-argv-reason`), as `_rexl3_launch_gaps` asks (#1792 review)."""
    peer = _dig(env, ("cluster", "peer"))
    peer = peer if isinstance(peer, Mapping) else {}
    if peer.get("server_argv"):
        return None
    return (
        f"backend {name!r}: the tesserax worker rank is not recorded "
        f"({peer.get('server_env_missing') or 'no env.cluster.peer.server_argv'}), "
        "so its settings cannot be checked (#1792). Write the facts with "
        "server_facts.py --cluster-peer while both ranks run."
    )


#: The parts of a tesserax launch that `tesserax_settings_gaps` compares with
#: the newest recorded row's (#1792): the head's argv and variables, and on two
#: Sparks the worker rank's.
TESSERAX_SETTINGS = (
    ("server_argv",),
    ("server_env",),
    ("cluster", "peer", "server_argv"),
    ("cluster", "peer", "server_env"),
)


def _tesserax_parts(env: Mapping[str, Any]) -> dict[tuple[str, ...], Any]:
    """The `TESSERAX_SETTINGS` parts of one record, in the form
    `tesserax_settings_gaps` compares. A rank whose argv is recorded but whose
    variables are not ran with none of them: its `server_env` is `{}`, so a
    variable added or removed later is seen (#1792 review). A rank with no
    recorded argv gives its variables only, and only if they are recorded."""
    got: dict[tuple[str, ...], Any] = {}
    for path in TESSERAX_SETTINGS:
        if path[-1] != "server_argv":
            continue
        argv = _dig(env, path)
        server_env = _dig(env, (*path[:-1], "server_env"))
        if argv:
            got[path] = tesserax_launch(str(argv))
            got[(*path[:-1], "server_env")] = dict(server_env or {})
        elif server_env is not None:
            got[(*path[:-1], "server_env")] = dict(server_env)
    return got


def tesserax_settings_gaps(
    env_for: Mapping[str, Mapping[str, Any]],
    backends: Mapping[str, Mapping[str, Any]],
    history: Iterable[dict[str, Any]],
) -> list[str]:
    """The refusals for a tesserax server that is not its series' (#1792).

    From the first row on (`_tesserax_checks`), for rank 0 and, on two
    Sparks, for the worker rank too:
    - the process runs a release binary that an approval covers
      (`tesserax_exe.release`): the asset name carries no version;
    - the argv equals the backend's `server_args`, flag for flag (the worker:
      with `--rank 1`). The recipe sizes slots, KV type and context from the
      memory free at launch, and `--variant`/`--component` pick the weights,
      so all are pinned there;
    - `--recipe` resolves, on that node, inside `recipe_dir`, at
      `recipe_pin`, with no local change (`tesserax_recipe`);
    - no variable turns peer downloads on (`TESSERAX_PEER_ENV`);
    - each weight revision the process maps or holds open is the one
      `weight_revisions` pins; on two Sparks each rank must hold a file of a
      pinned repository open (the drafter is never mapped, so it is not
      checked at runtime).
    On two Sparks the worker rank must be recorded, and both ranks must run
    one binary and one set of variables.
    Then each part in `TESSERAX_SETTINGS` must equal the newest non-excluded
    row's that records it (`_tesserax_parts`: a rank's missing variables are
    `{}`). A backend whose argv is not recorded is checked by `argv_gaps`,
    and here only for a recorded worker rank on two Sparks.
    """
    recorded: dict[str, dict[tuple[str, ...], Any]] = {}
    for row in history:
        name = row.get("backend")
        env = row.get("env") or {}
        if name not in backends or results.is_excluded(row):
            continue
        # The ledger is append-only, so the last row seen is the newest.
        recorded.setdefault(str(name), {}).update(_tesserax_parts(env))
    gaps = []
    for name, b in backends.items():
        if str(b.get("engine") or "").lower() != "tesserax":
            continue
        env = env_for[name]
        if not env.get("server_argv"):
            if b.get("tier") == "gb10-spark-x2" and (
                missing := _tesserax_worker_missing(name, env)
            ):
                gaps.append(missing)
            continue
        gaps += _tesserax_checks(name, b, env)
        was = recorded.get(name) or {}
        live_parts = _tesserax_parts(env)
        for path in TESSERAX_SETTINGS:
            live = live_parts.get(path)
            if live is None or path not in was or was[path] == live:
                continue
            gaps.append(
                f"backend {name!r}: the tesserax server's {'.'.join(path)} differs "
                f"from its newest recorded row's (#1792): {was[path]!r} then, "
                f"{live!r} now. Relaunch it with the recorded settings, or "
                "measure it under its own backend name."
            )
    return gaps


def engine_ports(
    backends: Mapping[str, Mapping[str, Any]], engine: str
) -> dict[str, int]:
    """Backend name -> port, for each backend that declares `engine`."""
    ports = {}
    for name, b in backends.items():
        if str(b.get("engine") or "").lower() != engine:
            continue
        if (port := urlparse(b.get("base_url") or "").port) is not None:
            ports[name] = port
    return ports


def hyperflare_ports(backends: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """Backend name -> port, for each backend that declares Hyperflare."""
    return engine_ports(backends, "hyperflare")


def metal_ceiling_mb() -> int | None:
    """The Metal wired limit. Decides whether a ~90 GiB model loads at all.

    Raised with `sysctl iogpu.wired_limit_mb`. Persisted since 2026-09-01 by
    scripts/install-metal-ceiling.sh; before that a reboot reverted it, so two
    runs a reboot apart could differ on whether a model ran with nothing in the
    row to explain it. Recorded regardless -- a persisted setting can still be
    unloaded.
    """
    try:
        out = subprocess.run(
            ["sysctl", "-n", "iogpu.wired_limit_mb"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        ).stdout.strip()
        return int(out) if out.isdigit() else None
    except Exception:  # noqa: BLE001
        return None


def capture_versions(
    cfg: dict[str, Any],
    backends: dict[str, dict[str, Any]],
    allow_unstamped: bool = False,
    argv_by_backend: dict[str, str] | None = None,
    no_image_check_reason: str | None = None,
) -> dict[str, Any]:
    """Record the software stack, once, into every row of this run.

    Without this, results.jsonl is undated evidence: six months on there is no
    way to attribute a row to a Claude Code version, an Ollama build, or a
    model that has since been re-pushed under the same tag. Prose in a report
    drifts away from the data; this travels with it.

    Refuses (SystemExit) when a backend with a base_url answers no identity
    probe, unless `allow_unstamped` -- see the refusal block below for why the
    escape exists and how it is recorded.

    `argv_by_backend`, when given, is filled with each backend's own launch
    argv. `server_argv` here is one value for the whole batch, and a batch
    with two servers stamped one of them on every row; the caller gives each
    backend's rows their own with `versions_per_backend`.

    Refuses (SystemExit) a vLLM container whose two nodes serve different
    images, or whose PR-sha label contradicts `recipe_pin` (#1516), unless
    `no_image_check_reason` says why; the rows then carry the reason and the
    refusal under `serving_image_unchecked`.
    """
    if argv_by_backend is None:
        argv_by_backend = {}

    def out(cmd: Sequence[str]) -> str | None:
        try:
            r = run(cmd, cwd=None, timeout=30)
            return r.stdout.strip().splitlines()[0] if r.stdout.strip() else None
        # Deliberately blind: identifying the engine must never take a run down.
        except Exception:  # noqa: BLE001
            return None

    env = {
        "claude": out(["claude", "--version"]),
        "opencode": out(["opencode", "--version"]),
        "codex": out(["codex", "--version"]),
        # macos/machine kept for continuity with 979 existing rows; the
        # portable facts arrive below from preflight.machine_facts().
        "macos": out(["sw_vers", "-productVersion"]),
        "machine": out(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "target_commit": cfg["base_commit"],
        # aider is a client like the others; it was the only one not recorded.
        "aider": out(["aider", "--version"]),
        # #84: ollama 0.33.3 changed which sampler a model gets. 343 of 1394
        # rows carry this and the rest do not, so "which ollama" is already
        # unanswerable for most of the corpus. The regime string on the row
        # names the precedence rule; this names the build that applied it,
        # which is what a release note is looked up by.
        "ollama": out(["ollama", "--version"]),
        # #707: the runner has no --version; the build's own vcs stamp names it.
        "unreal": unreal_runner_version(UNREAL_RUNNER),
    }

    # The harness itself: which run.py produced this row. A row that cannot name
    # its own code cannot be re-derived once the code moves on.
    try:
        env["harness_head"] = git(["rev-parse", "--short", "HEAD"], HERE)
        # Ask provenance, which excludes the data files a run appends to.
        # Raw porcelain counts results.jsonl, and every run writes to it -- so
        # this was True on essentially every row ever recorded. That is not a
        # cosmetic inaccuracy: stack_agent_report treats "harness_dirty row
        # present" as a VOID condition, so a pre-registered read-out was
        # guaranteed to void itself for a reason that is always true.
        env["harness_dirty"] = provenance.code_is_dirty(HERE)
    except RuntimeError:
        pass
    # #393: the --dir era, judged now. A later `git log` that cannot reach
    # harness_head (#355) then cannot move the row to the wrong side.
    if (era := dirfix.stamp(HERE)) is not None:
        env[dirfix.STAMP_KEY] = era

    # Decides whether a ~90 GiB model loads at all. Persisted since 2026-09-01.
    ceiling = metal_ceiling_mb()
    if ceiling:
        env["metal_ceiling_mb"] = ceiling

    # #214: a known sampler inside the measurement is declared, not discovered.
    # An empty list means "looked and found none", which absence cannot say.
    # Not `out()`: that keeps only the first line, which here is the header.
    try:
        ps_text = preflight._capture(["ps", "-eo", "pid,rss,etime,command"])
        if ps_text:
            env["samplers"] = preflight.detect_samplers(ps_text)
    except Exception as exc:  # noqa: BLE001 -- a sampler census must never take a run down
        logger.warning("could not list samplers for env.samplers: %s", exc)

    # Interrogate the machine on every run rather than assuming last time's.
    # `macos` and `machine` above are Darwin sysctls and were simply absent on
    # Linux, so a desktop row could not say what hardware produced it. Includes
    # `confinement`, because sandbox-exec is macOS-only and a Linux row's
    # workspace_escapes gate is unenforced -- without it the two rows look
    # identical in results.jsonl while meaning different things (#81).
    env.update(preflight.machine_facts())

    # .get(): a hosted backend has no base_url at all.
    if any((b.get("base_url") or "").endswith(":11434") for b in backends.values()):
        env["ollama"] = out(["ollama", "--version"])
        # A machine without ollama: `out` already returned None, and `ollama
        # list` would raise FileNotFoundError. Degrade instead -- the digests
        # are a nicety, not a requirement, and a missing binary must not crash
        # the whole run.
        if env["ollama"] is not None:
            # A tag can be re-pushed upstream; the digest cannot. Pin it.
            digests = {}
            listing = run(["ollama", "list"], cwd=None, timeout=30).stdout
            for line in listing.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 2:
                    digests[parts[0]] = parts[1]
            for name, b in backends.items():
                if b["model"] in digests:
                    env[f"digest_{name}"] = digests[b["model"]]

    if serves_ds4(backends):
        ds4_root = (
            serving_ds4_root()
            or pathlib.Path(os.environ.get("DS4_ROOT", "~/git/ds4")).expanduser()
        )
        if (ds4_root / ".git").exists():
            try:
                env["ds4_head"] = git(["rev-parse", "--short", "HEAD"], ds4_root)
                # --untracked-files=no: a gguf/ directory of weights is not source drift,
                # and reporting dirty for it trains the reader to ignore the field.
                env["ds4_dirty"] = bool(
                    git(["status", "--porcelain", "--untracked-files=no"], ds4_root)
                )
            except RuntimeError:
                pass
        # #64/#62: the alias in `model` does not identify the weights.
        weights = serving_gguf()
        if weights:
            env.update(weights)
            if weights.get("server_argv"):
                for name, b in backends.items():
                    if route_query_port(b) == 8000:
                        argv_by_backend.setdefault(name, weights["server_argv"])

        server = ds4_root / "ds4-server"
        if server.exists():
            # The binary may predate HEAD. Record when it was actually built.
            env["ds4_server_mtime"] = time.strftime(
                "%Y-%m-%dT%H:%M:%S%z", time.localtime(server.stat().st_mtime)
            )

    # llama.cpp is a source build off a pull request, not a released tag, so
    # "llama.cpp" alone would not identify it. Pin the commit the way ds4_head
    # pins ds4. There is no digest to record for a GGUF -- hashing 79 GB per
    # run is not free -- so the file's name, size and mtime stand in for one.
    # :11500 is the shim that fronts :8020 for Claude Code; either port means
    # this stack is in the run.
    if any(
        (b.get("base_url") or "").endswith((":8020", ":11500"))
        for b in backends.values()
    ):
        lcpp = pathlib.Path(
            os.environ.get("LLAMACPP_ROOT", "~/git/llama.cpp")
        ).expanduser()
        if (lcpp / ".git").exists():
            try:
                env["llamacpp_head"] = git(["rev-parse", "--short", "HEAD"], lcpp)
                env["llamacpp_dirty"] = bool(git(["status", "--porcelain"], lcpp))
            except RuntimeError:
                pass
        server = lcpp / "build" / "bin" / "llama-server"
        if server.exists():
            env["llamacpp_server_mtime"] = time.strftime(
                "%Y-%m-%dT%H:%M:%S%z", time.localtime(server.stat().st_mtime)
            )
    # #213: how llama-server was launched, from the process on the backend's
    # port. Outside the block above: the arms on :8021-:8023 and :8080 are
    # llama.cpp too, and before this they recorded no argv at all.
    # setdefault: a run that also serves ds4 keeps the ds4 argv it has.
    port = llamacpp_port(backends)
    if port is not None:
        # _capture, not out(): out() keeps only the first line.
        ps_text = preflight._capture(["ps", "ax", "-o", "command="])
        argv = llamacpp_argv(ps_text, port)
        if argv:
            env.setdefault("server_argv", argv)
        for name, b in backends.items():
            lport = llamacpp_server_port(b)
            if lport is not None and (own := llamacpp_argv(ps_text, lport)):
                argv_by_backend.setdefault(name, own)
    # #1529 item 1: Hyperflare's `flare run` on the backend's port. Without it
    # rows carried `server_argv_missing`, and a relaunch with other serving
    # flags (KV limit, prefix cache, drafts) pooled with the first rows.
    if flare_ports := hyperflare_ports(backends):
        ps_text = preflight._capture(["ps", "ax", "-o", "command="])
        for name, fport in flare_ports.items():
            if own := hyperflare_argv(ps_text, fport):
                env.setdefault("server_argv", own)
                argv_by_backend.setdefault(name, own)
    # #1790: SmallTide's `smalltide-cli serve <env file>` on the backend's port,
    # and the env file it loaded, which holds every serving setting.
    if st_ports := engine_ports(backends, "smalltide"):
        ps_text = preflight._capture(["ps", "ax", "-o", "pid=,command="])
        for name, sport in st_ports.items():
            # The release's VERSION file, as `env.smalltide`, so a remote row
            # gets the version from the facts and not "unknown" (#320).
            tree = backends[name].get("engine_tree")
            ident = engine_identity.identity("smalltide", tree) if tree else {}
            if ident.get("engine_version"):
                env.setdefault("smalltide", ident["engine_version"])
            if found := smalltide_argv(ps_text, sport):
                own, config = found
                env.setdefault("server_argv", own)
                env.setdefault("smalltide_config", config)
                argv_by_backend.setdefault(name, own)
    # #1791: REXL3's rank-0 `rexl3-serve` on the backend's port, and its
    # engine variables, which hold the recipe's kernel and cache switches.
    if rx_ports := engine_ports(backends, "rexl3"):
        ps_text = preflight._capture(["ps", "ax", "-o", "pid=,command="])
        for name, rport in rx_ports.items():
            # The release asset's name, as `env.rexl3`, so a remote row gets
            # the version from the facts and not "unknown" (#320).
            tree = backends[name].get("engine_tree")
            ident = engine_identity.identity("rexl3", tree) if tree else {}
            if ident.get("engine_version"):
                env.setdefault("rexl3", ident["engine_version"])
            if found_rx := rexl3_argv(ps_text, rport):
                own, server_env, pid = found_rx
                env.setdefault("server_argv", own)
                if server_env:
                    env.setdefault("server_env", server_env)
                # Which binary runs, and its hash: once per batch (#1791).
                env.setdefault("rexl3_exe", rexl3_exe(pid, tree))
                argv_by_backend.setdefault(name, own)
    # #1792: tesserax's `serve` on the backend's port, and the hash of the
    # binary it runs, which is its version (TESSERAX_RELEASES).
    if ts_ports := engine_ports(backends, "tesserax"):
        ps_text = preflight._capture(["ps", "ax", "-o", "pid=,command="])
        for name, tport in ts_ports.items():
            if found_ts := tesserax_argv(ps_text, tport):
                own, pid = found_ts
                env.setdefault("server_argv", own)
                exe = tesserax_exe(pid)
                env.setdefault("tesserax_exe", exe)
                if exe["release"]:
                    env.setdefault("tesserax", exe["release"])
                if server_env := tesserax_server_env(_proc_environ(pid)):
                    env.setdefault("server_env", server_env)
                # Read here, on the server: the client has another home
                # and cannot resolve the recipe path (#1792 review H1).
                env.setdefault(
                    "tesserax_recipe",
                    tesserax_recipe(
                        own.split(), backends[name].get("recipe_dir"), _proc_cwd(pid)
                    ),
                )
                env.setdefault("tesserax_weights", tesserax_weights(_proc_paths(pid)))
                argv_by_backend.setdefault(name, own)
    # vLLM is a wheel, not a checkout, so there is no commit to pin and the
    # ~/git/<engine> shape the two blocks above rely on does not exist. What
    # identifies the build is the wheel version plus the torch underneath it:
    # on GB10 the kernels are JIT-built from PTX for sm_120 against an sm_121
    # device, and torch is what decides that, so it is provenance and not
    # trivia (VERSIONS.md).
    #
    # Keyed on the declared engine rather than a port. The ds4 and llama.cpp
    # blocks match :8000 and :8020/:11500, which is why vLLM on :8030 was
    # stamped by neither and the first NVFP4 rows carried no engine at all
    # (#320). A port is a deployment detail; `engine` is what the backend
    # actually claims to be.
    #
    # A backend that declares `image` is served from a container, and the
    # head's venv says nothing about it (#904); `serving_vllm_container`
    # below reads that build from inside the image instead.
    vllm_trees = vllm_venv_trees(backends)
    if vllm_trees:
        tree = pathlib.Path(vllm_trees[0] or "~/venvs/vllm").expanduser()
        py = tree / "bin" / "python"
        if py.exists():
            probe = out(
                [
                    str(py),
                    "-c",
                    (
                        "import vllm, torch; print(vllm.__version__, "
                        "torch.__version__, torch.version.cuda or '', sep='|')"
                    ),
                ]
            )
            if probe:
                # One line, not three: `out` returns the first line only, so a
                # multi-line probe silently drops everything after the first --
                # which is how torch and its CUDA build went missing from the
                # first row that carried the vllm version.
                parts = probe.split("|")
                if len(parts) >= 1 and parts[0]:
                    env["vllm"] = parts[0]
                if len(parts) >= 2 and parts[1]:
                    env["vllm_torch"] = parts[1]
                if len(parts) >= 3 and parts[2]:
                    env["vllm_torch_cuda"] = parts[2]
        # How it was launched. The version block above is "which build"; this
        # is "how invoked", the half #213 showed is missing on every engine.
        # env-level, next to `server_argv` from the ds4 path, because the
        # pooling guard reads it there.
        for name, b in backends.items():
            if (b.get("engine") or "").lower() != "vllm" or b.get("image"):
                continue
            vllm_argv = serving_vllm(b)
            if vllm_argv:
                env.update(vllm_argv)
                argv_by_backend[name] = vllm_argv["server_argv"]
        # #1537: a vLLM backend that omits `image` in tasks.toml may still run
        # inside a compose/entrypoint container (e.g. ENTRYPOINT ["/entrypoint.sh"]).
        # Probe by published / host-exposed port without `fallback_single`, so a
        # bare-metal venv run stays untouched while a containerized server records
        # its `vllm_image`, container env, and `serving_image` for `--cluster-peer`.
        bare_vllm = [
            (name, b)
            for name, b in backends.items()
            if (b.get("engine") or "").lower() == "vllm" and not b.get("image")
        ]
        bare_ports = {p for _, b in bare_vllm if (p := _backend_port(b)) is not None}
        bare_models = {
            m for _, b in bare_vllm if isinstance((m := b.get("model")), str) and m
        }
        if bare_ports:
            got_bare = serving_vllm_container(
                bare_models, fallback_single=False, ports=bare_ports
            )
            if got_bare:
                # Never keep the host venv's versions once a container matched.
                for key in ("vllm", "vllm_torch", "vllm_torch_cuda"):
                    env.pop(key, None)
                # Keep a richer `vllm serve` argv from host `ps` if the
                # container's own entrypoint is an opaque script (`/entrypoint.sh`).
                existing_argv = env.get("server_argv") or ""
                if "vllm" in existing_argv and "vllm" not in (
                    got_bare.get("server_argv") or ""
                ):
                    got_bare = {**got_bare, "server_argv": existing_argv}
                env.update(got_bare)
                for name, _ in bare_vllm:
                    if name not in argv_by_backend and got_bare.get("server_argv"):
                        argv_by_backend[name] = got_bare["server_argv"]

    # vLLM from a container image (#904): the build and the launch both come
    # from the serving container, the same shape as SGLang below.
    image_models = vllm_image_models(backends)
    if image_models:
        image_backends = [
            (name, b)
            for name, b in backends.items()
            if (b.get("engine") or "").lower() == "vllm" and b.get("image")
        ]
        declared_images = {b["image"] for _, b in image_backends}
        declared_ports = {
            p for _, b in image_backends if (p := _backend_port(b)) is not None
        }
        got_vllm = serving_vllm_container(
            image_models, images=declared_images, ports=declared_ports
        )
        env.update(got_vllm)
        unchecked: list[str] = []
        for name, b in image_backends:
            # With two image models, each backend reads only the container
            # serving its own model: never the lone container by default, so
            # one backend's pin is not checked against another's image.
            own_ports = {p} if (p := _backend_port(b)) is not None else set()
            own_model = {m} if isinstance((m := b.get("model")), str) and m else set()
            own_vllm = (
                got_vllm
                if len(image_models) == 1
                else serving_vllm_container(
                    own_model,
                    fallback_single=False,
                    images={b["image"]},
                    ports=own_ports,
                )
            )
            if own_vllm.get("server_argv"):
                argv_by_backend[name] = own_vllm["server_argv"]
            record = own_vllm.get("serving_image")
            if node_image.two_node_backend(b) and not (
                isinstance(record, dict) and "rank1" in record
            ):
                logger.warning(
                    "backend %r: tier %s but no two-node serving_image record: "
                    "the head found no `--nnodes 2` vLLM container for it, so "
                    "the worker's image is not checked (#1516)",
                    name,
                    b.get("tier"),
                )
            # #1516: a worker on other layers, or an image whose PR-sha label
            # contradicts the pin, would make rows that name the wrong code.
            if why := node_image.serving_refusal(record, b.get("recipe_pin")):
                reason = (no_image_check_reason or "").strip()
                if not reason:
                    raise SystemExit(
                        f"backend {name!r}: {why} (#1516). Fix it, or pass "
                        "--no-image-check-reason TEXT to run anyway and record "
                        "why on every row."
                    )
                logger.warning("backend %r: %s; run anyway: %s", name, why, reason)
                unchecked.append(f"backend {name!r}: {why}")
        if unchecked:
            env["serving_image_unchecked"] = {
                "reason": (no_image_check_reason or "").strip(),
                "refusals": unchecked,
            }

    # TensorFold from the recipe's container (#213, #647): its build and its
    # launch, which carries the tensor split.
    tf_models = {
        m
        for b in backends.values()
        if (b.get("engine") or "").lower() == "tensorfold"
        and isinstance((m := b.get("model")), str)
        and m
    }
    if tf_models:
        got_tf = serving_tensorfold(tf_models) or serving_tensorfold_native(tf_models)
        env.update(got_tf)
        for name, b in backends.items():
            if (b.get("engine") or "").lower() != "tensorfold":
                continue
            tf_model = {m} if isinstance((m := b.get("model")), str) and m else set()
            own_tf = (
                got_tf
                if len(tf_models) == 1
                else serving_tensorfold(tf_model) or serving_tensorfold_native(tf_model)
            )
            if own_tf.get("server_argv"):
                argv_by_backend[name] = own_tf["server_argv"]

    # TandemLLM from its checkout on the host (#1067).
    tandem_models = {
        m
        for b in backends.values()
        if str(b.get("engine") or "").lower() == "tandemllm"
        and isinstance((m := b.get("model")), str)
        and m
    }
    if tandem_models:
        got_tandem = serving_tandemllm(tandem_models)
        env.update(got_tandem)
        for name, b in backends.items():
            if str(b.get("engine") or "").lower() != "tandemllm":
                continue
            tandem_model = (
                {m} if isinstance((m := b.get("model")), str) and m else set()
            )
            own_tandem = (
                got_tandem
                if len(tandem_models) == 1
                else serving_tandemllm(tandem_model)
            )
            if own_tandem.get("server_argv"):
                argv_by_backend[name] = own_tandem["server_argv"]

    # SGLang runs from a container image, not a venv or a checkout, so the
    # build is the image (and the `sglang` package inside it) and the launch
    # is the container's command. Rows before this carried
    # `sglang_version=unknown` and no `server_argv` (#562 first remote run).
    sglang_models = {
        m
        for b in backends.values()
        if str(b.get("engine") or "").lower() == "sglang"
        and isinstance((m := b.get("model")), str)
        and m
    }
    if sglang_models:
        got_sglang = serving_sglang(sglang_models)
        env.update(got_sglang)
        for name, b in backends.items():
            if str(b.get("engine") or "").lower() != "sglang":
                continue
            sglang_model = (
                {m} if isinstance((m := b.get("model")), str) and m else set()
            )
            own_sglang = (
                got_sglang if len(sglang_models) == 1 else serving_sglang(sglang_model)
            )
            if own_sglang.get("server_argv"):
                argv_by_backend[name] = own_sglang["server_argv"]

    # Which GGUF is in service comes from the server itself, below. An earlier
    # revision globbed `GGUF_ROOT/*/*.gguf`, which spans every quant sitting in
    # that directory: rows recorded during the Q3 runs list the Q2 shards too,
    # and `gguf_bytes` sums both quants into a number that describes neither.
    # Those rows are still in results.jsonl; read `servers` instead.

    # LM Studio's version lived only in a tasks.toml `description` string
    # ("LM Studio 0.4.23"), which is prose: it goes stale the next time the app
    # updates itself and nothing notices. `lms --version` reports the CLI's
    # commit, not the app build -- an incomplete answer, recorded under a name
    # that says which one it is rather than implying the app version.
    if any((b.get("base_url") or "").endswith(":1234") for b in backends.values()):
        env["lmstudio_cli"] = out(["lms", "--version"])
        # #78: the app version has no CLI source, but `lms runtime ls` names
        # the runtimes the app selected -- the engine that actually served,
        # llama.cpp and its version among them. That is the identity the app's
        # own version number cannot give, and the one the backend comparison
        # turns on: LM Studio is a wrapper whose runtime is llama.cpp, so the
        # runtime is the build the rows must name. An absence that is written
        # down stops being a gap.
        try:
            listing = run(["lms", "runtime", "ls"], cwd=None, timeout=30).stdout
            selected = [
                line.split("✓")[0].strip()
                for line in listing.splitlines()
                if "✓" in line
            ]
        # Provenance must never take a run down (see `out` above).
        except Exception:  # noqa: BLE001
            selected = []
        if selected:
            env["lmstudio_runtimes"] = ", ".join(selected)

    # #78: `mtplx --version` identifies the engine behind the :8010 backend
    # the way `ollama --version` identifies :11434. The trace files carry no
    # engine version of their own, so without this the rows name a tool that
    # has no build to look up.
    if any(str(b.get("model") or "").startswith("mtplx") for b in backends.values()):
        env["mtplx"] = out(["mtplx", "--version"])

    # One probe per backend, keyed by name, because a run can span several and
    # each row records which one it used.
    servers = {
        name: (probe_server(b) or probe_ollama(b) or probe_openai_models(b))
        for name, b in backends.items()
    }
    servers = {k: v for k, v in servers.items() if v}

    # #149: which Metal kernel route served this row.
    #
    # The fast route flips the first sampled token on long prompts, one failing
    # case is a code audit, and on M5 it **enables itself** -- so the absence of
    # an env var says nothing and two rows on different routes are not
    # comparable. Both #138 arms were verified same-route by hand, which is the
    # check that does not survive contact with the next run.
    #
    # `unrecorded` is a real answer and is written down as one: a server the
    # harness did not start, or a stale record, must not be resolved into a
    # route the row never ran.
    for name, backend in backends.items():
        # #211: for a shim-fronted backend `base_url` is the SHIM's port, and
        # `ds4_serve.py` records the route against the ds4-server's. Asking
        # `route_for` about the shim's port returns `unrecorded` by
        # construction -- which is how the two largest ds4 backends in the
        # corpus, 356 rows between them, never named the route they ran.
        #
        # The fix is the port, not the check. `engine_url` names the server
        # behind the shim; it is the same value the shim is started with
        # (`--upstream`), so the config and the process agree by construction.
        # A shim that declares none still reads `unrecorded`, honestly.
        port = route_query_port(backend)
        if port is None:
            continue
        route = ds4_route.route_for(port)
        if name in servers:
            servers[name]["metal_route"] = route
        if route != ds4_route.UNRECORDED:
            env.setdefault("metal_route", route)
        # #78: which scaffolding-strip arm served this row -- the switch the
        # 112 A/B alternated without recording, leaving the arms separable
        # only by a hand-kept manifest. Same pattern as the route above: the
        # shim writes its arm when it starts, the harness reads it back and
        # refuses to guess. No record for the port means no strip-shim fronts
        # this backend, and the row says nothing at all: a missing key must
        # not read as "unrecorded", which is reserved for a shim whose arm
        # could not be verified.
        strip = shim_strip.strip_for(port)
        if strip is not None and name in servers:
            servers[name]["strip"] = strip
        # #192: which engine build served this row. The backend config names
        # the engine; this resolves its build identity -- sha or --version,
        # tree, dirty, binary mtime. A backend that does not declare an engine
        # gets nothing: an absent key must not read as "unrecorded", which is
        # reserved for a server the harness did not start.
        engine = backend.get("engine")
        if engine and name in servers:
            if backend.get("image"):
                servers[name].update(
                    image_engine_identity(engine, backend["image"], env)
                )
            else:
                servers[name].update(
                    engine_identity.identity(engine, backend.get("engine_tree"))
                )
    routes = {s["metal_route"] for s in servers.values() if s.get("metal_route")} - {
        ds4_route.UNRECORDED
    }
    if len(routes) > 1:
        # Two routes inside one run is not a row-level annotation, it is a
        # voided comparison -- exactly the shape of #137's two client versions
        # in one cell.
        env["metal_route"] = "MIXED"
        logger.warning(
            "two Metal routes in one run (%s) -- rows from these backends are "
            "not comparable (#149)",
            ", ".join(sorted(routes)),
        )

    # #78: every gap in this record arrived the same way -- a backend was added,
    # no probe covered it, and the rows came out unstamped in silence. LM Studio
    # went six backends' worth of comparison with no server identity at all,
    # GLM-5.3 lost its `servers` entry to a substring match, and MTPLX ran 22
    # trials that cannot name their engine. So the run now refuses by default:
    # a row that cannot name the engine that served it must not be published.
    #
    # The escape exists because a refusal that fires on a working
    # configuration gets switched off under time pressure -- #148's rule, and
    # #149's first gate did exactly that to the model we use most. When the
    # escape is used the gap is recorded on the row under
    # `servers_unidentified`: an escape that leaves no trace is the gap
    # wearing a flag. After this change that key can only exist on a row whose
    # run passed --allow-unstamped; on older rows it meant only a warning.
    unstamped = sorted(
        name
        for name, b in backends.items()
        if b.get("base_url") and name not in servers
    )
    if unstamped:
        if not allow_unstamped:
            raise SystemExit(
                f"no server identity for {', '.join(unstamped)} -- refusing to "
                "run (#78). A row that cannot name the engine that served it "
                "must not be published. Start the server, fix the probe it "
                "does not answer, or pass --allow-unstamped to record the gap "
                "on the row instead."
            )
        env["servers_unidentified"] = unstamped
        logger.warning(
            "no server identity for %s -- rows will not name the engine that "
            "served them (#78, --allow-unstamped)",
            ", ".join(unstamped),
        )

    # A hosted backend has no base_url and no build to pin. That is not the same
    # as a local server we failed to probe, and it must not read as one: the
    # hosted model is the reference the task ceilings are set against, so it is
    # the row where an unnoticed change upstream does the most damage.
    hosted = sorted(name for name, b in backends.items() if not b.get("base_url"))
    if hosted:
        env["hosted_unpinned"] = hosted

    # Every engine in the run names its build, or says so.
    #
    # #320: vLLM matched none of the stamping blocks above, so its rows carried
    # no engine version at all -- indistinguishable, on the row, from a run
    # that used no engine. The final filter here drops None, which is what
    # makes an unprobed engine vanish silently rather than loudly.
    #
    # An explicit `unknown` is a warning. An absent key is not. This does not
    # refuse the run: a missing version makes a row weaker, not wrong, and
    # provenance must never take a run down (see `out`).
    for gap in engine_provenance(backends, env):
        logger.warning("provenance: %s", gap)

    if servers:
        env["servers"] = servers
    # #647: the split the server was launched with, from its own argv. A row
    # with no argv gets no key, so "unrecorded" stays distinct from "TP=1".
    if split := parallelism(env.get("server_argv")):
        env["parallelism"] = split
    return {k: v for k, v in env.items() if v is not None}


# Where each engine's build ends up in `env`. An engine absent from this table
# is stamped under its own name, so adding a backend for a new engine records
# `<engine>_version: unknown` until someone teaches capture_versions to probe
# it -- which is the loud failure #320 did not get.
ENGINE_VERSION_KEYS = {
    "ds4": ("ds4_head",),
    "llama.cpp": ("llamacpp_head",),
    "llamacpp": ("llamacpp_head",),
    "ollama": ("ollama",),
    "vllm": ("vllm",),
    "sglang": ("sglang", "sglang_image"),
    "tensorfold": ("tensorfold",),
    "mtplx": ("mtplx",),
    "lmstudio": ("lmstudio_runtimes",),
}


def image_engine_identity(
    engine: str, image: str, env: Mapping[str, Any]
) -> dict[str, Any]:
    """The build identity of an engine served from a container image (#1045).

    The head's engine tree says nothing about a container: a v0.30.0 image row
    once carried engine_version 0.29.0 from ~/venvs/vllm. The version comes
    from the container probe (`env[engine]`, e.g. `env["vllm"]`, #904) or is
    left out -- never read from a tree the server did not run.
    """
    got = {"engine_name": engine, "engine_image": image}
    if env.get(engine):
        got["engine_version"] = env[engine]
    return got


def engine_provenance(
    backends: Mapping[str, Mapping[str, Any]], env: dict[str, Any]
) -> list[str]:
    """Stamp `unknown` for any engine in the run whose build was not recorded.

    Mutates `env`. Returns one complaint per gap, for the caller to log.

    The hosted backend is exempt: it declares no engine and has no build to
    pin, and `hosted_unpinned` already records that it is unpinned on purpose.

    A backend's own server identity also counts (#365). A shim-fronted ds4
    backend (base_url on the shim's port, engine_url on :8000) never gets
    `ds4_head`, which is probed only for a base_url on :8000, but
    `servers[name].engine_version` already holds the HEAD of the tree that
    served it. Only that backend's own entry counts: in a run with two ds4
    backends, one server's build must not vouch for another's tree.
    """
    gaps = []
    servers = env.get("servers") or {}
    for name, backend in sorted(backends.items()):
        engine = str(backend.get("engine") or "").lower()
        if not engine:
            continue
        keys = ENGINE_VERSION_KEYS.get(engine, (engine,))
        if any(env.get(k) for k in keys):
            continue
        if (servers.get(name) or {}).get("engine_version"):
            continue
        env[f"{engine}_version"] = "unknown"
        gaps.append(
            f"{name}: engine {engine!r} recorded no build; "
            f"the row will say {engine}_version=unknown (#320)"
        )
    return gaps


# Re-exported from env_scrub so run.py and grade.py share one list (#1601).
LEAKY_ENV = env_scrub.LEAKY_ENV
harness_venv_bin = env_scrub.harness_venv_bin
clean_env = env_scrub.clean_env


def trial_path(path: str, worktree: str | pathlib.Path | None = None) -> str:
    """PATH for the agent and oracle: harness venv out, trial venv first.

    #579. `uv run` puts the harness's `.venv/bin` first on PATH, and the agent
    inherited it, so `python` meant the HARNESS's interpreter. In the legacy
    layout that happened to work -- the harness venv carries an editable
    install of the target at `~/git/<name>`, which is where the legacy export
    stands -- but in the sandbox layout the trial lives elsewhere, and 52 of 85
    `python -m pytest` calls on a remote client died at collection with
    `No module named 'gmail_archive'`. The agents spent turns finding `uv run
    pytest`, and the topology A/B measured that instead of the server.

    The trial's `.venv` is what `prepare_env` built from the target's own
    lockfile (`uv sync --frozen`), so it is the environment the task is about.
    """
    return env_scrub.scrub_path(path, worktree, harness=harness_venv_bin())


#: #719: `swift` for the agent, first on the trial PATH on macOS. SwiftPM
#: sandboxes its own manifest build with sandbox-exec, which macOS refuses
#: inside the harness's sandbox-exec; the shim adds `--disable-sandbox`.
#:
#: #743: the source lives in the repo (SHIM_SRC), but the agent runs a copy in
#: SHIM_DIR, outside every answer tree. On the PATH, a directory inside this
#: checkout told the agent where the answers are, and `which swift` alone got
#: a genuine FAIL excluded as answer exposure (#54).
SHIM_SRC = HERE.resolve() / "shims"
SHIM_DIR = pathlib.Path.home() / ".local-llm-bench" / "shims"
SWIFT_SHIM = sys.platform == "darwin"


def install_shims(
    src: pathlib.Path = SHIM_SRC, dest: pathlib.Path | None = None
) -> pathlib.Path:
    """Copy every shim in `src` to `dest` (default SHIM_DIR), executable.

    A file is rewritten only when its bytes differ, through a temp file and a
    rename, so a trial never sees a half-written shim.
    """
    dest = SHIM_DIR if dest is None else dest
    dest.mkdir(parents=True, exist_ok=True)
    for shim in sorted(src.iterdir()):
        if not shim.is_file():
            continue
        body = shim.read_bytes()
        target = dest / shim.name
        if target.is_file() and target.read_bytes() == body:
            continue
        tmp = dest / f".{shim.name}.tmp"
        tmp.write_bytes(body)
        tmp.chmod(0o755)
        tmp.replace(target)
    return dest


def with_swift_shim(path: str, worktree: str | pathlib.Path | None = None) -> str:
    """`path` with SHIM_DIR in front, after the trial's own venv if it leads.

    The venv holds no `swift`, so the order between them does not matter for
    the shim; keeping the venv first keeps #579's rule intact.
    """
    parts = [p for p in path.split(os.pathsep) if p and p != str(SHIM_DIR)]
    venv = str(pathlib.Path(worktree) / ".venv" / "bin") if worktree else None
    at = 1 if parts and parts[0] == venv else 0
    parts.insert(at, str(SHIM_DIR))
    return os.pathsep.join(parts)


#: #780: the environment variables a local-backend trial inherits. Everything
#: else in the launching shell is dropped. That shell is often an agent
#: session: it carried the session ID and messaging token, `SSH_AUTH_SOCK`
#: (the operator's SSH keys, through a socket outside $HOME that the sandbox
#: does not cover), and a bot's git identity. The harness then sets what the
#: client needs on top. `OPENCODE_CONFIG` stays because `opencode_config.py`
#: honors it; `DEVELOPER_DIR` and `SDKROOT` pick the Swift toolchain.
TRIAL_ENV_KEEP = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "LANG",
        "TERM",
        "TZ",
        "__CF_USER_TEXT_ENCODING",
        "HOMEBREW_PREFIX",
        "HOMEBREW_CELLAR",
        "HOMEBREW_REPOSITORY",
        "OPENCODE_CONFIG",
        "DEVELOPER_DIR",
        "SDKROOT",
    }
)
TRIAL_ENV_PREFIXES = ("LC_", "UV_")


def trial_env() -> dict[str, str]:
    """`clean_env()` reduced to TRIAL_ENV_KEEP and TRIAL_ENV_PREFIXES (#780)."""
    return {
        key: value
        for key, value in clean_env().items()
        if key in TRIAL_ENV_KEEP or key.startswith(TRIAL_ENV_PREFIXES)
    }


def agent_env(
    backend: Mapping[str, Any], worktree: str | pathlib.Path | None = None
) -> dict[str, str]:
    # A hosted reference arm keeps the whole environment: its login lives
    # there. A local backend gets only what the trial needs (#780).
    env = trial_env() if backend.get("base_url") else clean_env()
    env["PATH"] = trial_path(env.get("PATH", ""), worktree)
    if worktree is not None:
        # #780: the sandbox refuses writes to the shared $TMPDIR, so the
        # trial's tools need their own. It sits beside the worktree and goes
        # when the trial directory does.
        # Recreated empty, so nothing one trial leaves reaches the next.
        private = trial_tmp(worktree)
        shutil.rmtree(private, ignore_errors=True)
        private.mkdir(parents=True)
        env["TMPDIR"] = str(private)
    if SWIFT_SHIM:
        install_shims()
        env["PATH"] = with_swift_shim(env["PATH"], worktree)

    # A backend with no base_url is the hosted API -- the reference point the
    # local backends are measured against. Leave the ambient auth alone and
    # override nothing but the model: pointing ANTHROPIC_BASE_URL at
    # api.anthropic.com and clearing ANTHROPIC_API_KEY would break the normal
    # subscription login.
    if not backend.get("base_url"):
        env["ANTHROPIC_MODEL"] = backend["model"]
        env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = backend["model"]
        return env

    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        ANTHROPIC_BASE_URL=backend["base_url"],
        ANTHROPIC_AUTH_TOKEN=backend["auth_token"],
        ANTHROPIC_MODEL=backend["model"],
        ANTHROPIC_DEFAULT_SONNET_MODEL=backend["model"],
        ANTHROPIC_DEFAULT_OPUS_MODEL=backend["model"],
        ANTHROPIC_DEFAULT_HAIKU_MODEL=backend["model"],
        CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(backend["context_tokens"]),
        # Codex profiles declare `env_key = "CODEX_API_KEY"`. The harness never
        # set it, so every Codex row before 2026-08-28 depended on the operator
        # having exported it in the shell that launched the run. Unattended,
        # Codex exits in 0.7 s with "Missing environment variable" and the row
        # records as a model failure -- indistinguishable, on the row, from the
        # model giving up. Same token as the Anthropic path: both are the local
        # server's non-secret local credential.
        CODEX_API_KEY=backend["auth_token"],
    )
    # #707: Unreal Agent reads its provider, endpoint and model from the
    # environment. Every provider speaks the Responses API under /v1. The
    # `openai` provider (used for mlx-serve) refuses to start without a key,
    # so it gets the server's non-secret local token; `ollama` ignores it.
    if backend.get("unreal_provider"):
        env.update(
            UNREAL_HARNESS_LLM_PROVIDER=backend["unreal_provider"],
            UNREAL_HARNESS_LLM_BASE_URL=backend["base_url"].rstrip("/") + "/v1",
            UNREAL_HARNESS_LLM_MODEL=backend.get("unreal_model", backend["model"]),
            UNREAL_HARNESS_LLM_API_KEY=backend["auth_token"],
        )
    return env


# --- clients --------------------------------------------------------------
# The client is the second axis. Holding the backend fixed and swapping the
# client asks whether the agent harness -- its system prompt, tool definitions
# and loop -- accounts for any of the difference between backends.
#
# Only `passed`, `wall_seconds` and `touched_tests` are strictly comparable
# across clients. Token and turn counts come from each client's own accounting
# and are recorded, not equated: see RESULTS.md.


def row_client_effort(client: str, backend: Mapping[str, Any]) -> Any:
    """The backend's `client_effort` for an OpenCode row, else None (#1529).

    The value lives in OpenCode's config, which `client_container.py` (for
    container batches) and `check_opencode_client_effort` (at `run.py` batch
    start, covering bare-metal runs too) check against the backend before the
    first trial, so another client never sent it.
    """
    if client != "opencode":
        return None
    return backend.get("client_effort")


def row_client_limits(client: str, backend: Mapping[str, Any]) -> dict[str, Any]:
    """OpenCode `limit.context` / `limit.output` declared by `backend`, else {} (#1507).

    `check_opencode_provider` verifies `opencode.json` agrees before the batch
    starts, so rows only stamp verified limits.
    """
    if client != "opencode":
        return {}
    limits = {}
    ctx = backend.get("client_context_limit")
    if ctx is None and "client_output_limit" in backend:
        ctx = backend.get("context_tokens")
    if ctx is not None:
        limits["client_context_limit"] = ctx
    if (out := backend.get("client_output_limit")) is not None:
        limits["client_output_limit"] = out
    return limits


def check_opencode_client_effort(
    backends: Mapping[str, dict[str, Any]],
    clients: Collection[str],
    config_path: str | pathlib.Path | None = None,
    server: str | None = None,
) -> str | None:
    """Refuse a live OpenCode batch whose config disagrees with `client_effort`
    or declared client limits (#1529, #1507).

    `client_container.py` runs `check_opencode_provider` before a containerized
    batch, but a bare-metal `run.py` invocation bypassed it and still stamped
    `client_effort` and limits from `tasks.toml` onto every row. Checking here
    covers both paths so a row never records settings the client did not send.
    """
    if "opencode" not in clients:
        return None
    checked = {
        name: spec
        for name, spec in backends.items()
        if spec.get("opencode_model")
        and (
            "client_effort" in spec
            or "client_output_limit" in spec
            or "client_context_limit" in spec
        )
    }
    if not checked:
        return None
    import client_container

    if config_path is None:
        env_path = os.environ.get("OPENCODE_CONFIG")
        path = (
            pathlib.Path(env_path).expanduser() if env_path else opencode_config.CONFIG
        )
    else:
        path = pathlib.Path(config_path)
    try:
        text = path.read_text()
    except OSError:
        text = None
    for name, spec in checked.items():
        if refusal := client_container.check_opencode_provider(
            name, spec, text, path, server=server
        ):
            return refusal
    return None


def claude_argv(
    task: Mapping[str, Any],
    backend: Mapping[str, Any],
    worktree: str | pathlib.Path | None = None,
) -> list[str]:
    argv = [
        "claude",
        "-p",
        task["prompt"],
        "--output-format",
        "json",
        "--permission-mode",
        "bypassPermissions",
    ]
    # Reasoning effort is a client-side setting, not a server one: it belongs
    # on the command line rather than in the environment. Local backends leave
    # it unset and take the model's own default.
    if backend.get("effort"):
        argv += ["--effort", backend["effort"]]
    return argv


def claude_prompt_tokens(usage: Mapping[str, Any]) -> int | None:
    """Every input token the server had to process, cached or not.

    #74. Claude Code splits input three ways and `input_tokens` counts only the
    UNCACHED remainder:

        "input_tokens": 0,
        "cache_creation_input_tokens": 26494,
        "cache_read_input_tokens": 26636,

    Reading `input_tokens` alone reported **0** against ds4 for a prompt of
    53,130 tokens. Cache reads are cheaper than fresh prefill but they are not
    free, and they are exactly what #64 is about -- so the sum is the number
    that belongs in a row.

    Returns None when the usage block carries none of the three, because absent
    must never be recorded as zero (#29).
    """
    keys = (
        "input_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    present = [v for k in keys if isinstance((v := usage.get(k)), int)]
    return sum(present) if present else None


def claude_parse(stdout: str, **_: Any) -> dict[str, Any]:
    payload = json.loads(stdout)
    usage = payload.get("usage", {})
    return {
        "num_turns": payload.get("num_turns"),
        "stop_reason": payload.get("stop_reason"),
        "api_ms": payload.get("duration_api_ms"),
        "input_tokens": claude_prompt_tokens(usage),
        "uncached_input_tokens": usage.get("input_tokens"),
        "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "agent_error": payload.get("is_error"),
    }


#: The first OpenCode major whose `run` has no --dir (#1086). From 2.0 the
#: client runs in its process's cwd, and a call without --standalone attaches
#: to a background service instead of a private server.
OPENCODE_STANDALONE_MAJOR = 2


@functools.cache
def installed_opencode_major() -> int | None:
    """The major version of the `opencode` on PATH, or None if unreadable."""
    try:
        got = subprocess.run(
            ["opencode", "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"(\d+)\.\d+", (got.stdout or "") + (got.stderr or ""))
    return int(found.group(1)) if found else None


def opencode_major(major: int | str | None = None) -> int:
    """`major` if given, else the installed client's; 1 when neither is known.

    1 because an unreadable version is also a missing binary, which fails
    louder at the first trial than any argv shape would.
    """
    if major is not None:
        return int(major)
    return installed_opencode_major() or 1


def opencode_argv(
    task: Mapping[str, Any],
    backend: Mapping[str, Any],
    worktree: str | pathlib.Path | None = None,
    major: int | str | None = None,
) -> list[str]:
    model = backend.get("opencode_model")
    if not model:
        raise SystemExit(
            f"backend {backend['model']!r} has no opencode_model in tasks.toml"
        )
    # --dir is REQUIRED, not a nicety. `opencode run` attaches to a persistent
    # server ("path on remote server if attaching"), and that server holds the
    # working directory it was started with -- not the cwd of the invoking
    # process, which run.py sets correctly to the worktree.
    #
    # Without it, OpenCode solved script-reverse and wrote the answer to
    # ~/git/local-llm/benchmarks/agent/reverse.py -- run.py's own directory --
    # and scored 0/3 with "reverse.py was never created". The recovered file
    # passed all three checks. #67.
    # Refuse rather than default. A missing --dir does not fail: the client
    # runs, solves the task, writes the answer somewhere else, and the oracle
    # reports a model failure. That silent mode is what voided 64 trials, so
    # the only safe default is no default.
    if worktree is None:
        raise SystemExit(
            "opencode_argv requires a worktree: without --dir the client writes "
            "to the server's directory and every trial scores as a model failure (#67)"
        )
    if opencode_major(major) >= OPENCODE_STANDALONE_MAJOR:
        # #1086: 2.x has no --dir. A run works in its process's cwd, which
        # one_trial sets to the worktree, and the session export proves it
        # afterwards (`opencode_session_check`). The worktree refusal above
        # stays: the cwd is still the thing that must not default.
        #
        # --standalone on EVERY 2.x call. Without it the client attaches to
        # a background `opencode serve --service` that outlives the trial,
        # shares state between trials, and left later runs hanging with no
        # output (measured 2026-10-14).
        return [
            "opencode",
            "run",
            "--standalone",
            "--model",
            model,
            "--format",
            "json",
            "--auto",
            task["prompt"],
        ]
    return [
        "opencode",
        "run",
        "--dir",
        str(worktree),
        "--model",
        model,
        "--format",
        "json",
        "--auto",
        task["prompt"],
    ]


def opencode_contract_flags(major: int | str | None = None) -> list[str]:
    """The flags opencode_argv passes, read from opencode_argv itself (#263).

    Derived rather than listed, so a flag added to the argv is checked by
    opencode_cli_gaps() without anyone remembering to add it there too. Per
    major version, because 1.x and 2.x get different argv (#1086).
    """
    argv = opencode_argv({"prompt": "x"}, {"opencode_model": "p/m"}, "/w", major)
    return [a for a in argv if a.startswith("--")]


def opencode_cli_gaps(help_text: str, major: int | str | None = None) -> list[str]:
    """What opencode_argv passes that `opencode run --help` does not list.

    #263: OpenCode's CLI contract has cost this project more than any engine.
    A dropped --dir voided 130 trials, and it did not fail: the client ran
    and wrote the answer elsewhere (#67). A new major version is where that
    comes back, so check each flag, and the one --format value we parse.
    """
    gaps = [
        flag
        for flag in opencode_contract_flags(major)
        if not re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_text)
    ]
    # 1.x quotes the choices (`[choices: "default", "json"]`); 2.x does not
    # (`(choices: default, json)`).
    json_listed = '"json"' in help_text or re.search(
        r"choices:[^)\]\n]*\bjson\b", help_text
    )
    if "--format" not in gaps and not json_listed:
        gaps.append('--format "json"')
    return gaps


def _opencode_run_help() -> str | None:
    try:
        got = subprocess.run(
            ["opencode", "run", "--help"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (got.stdout or "") + (got.stderr or "")


def opencode_cli_gate(clients: Collection[str]) -> str | None:
    """Why this batch's OpenCode would not honor our argv, or None (#263)."""
    if "opencode" not in clients:
        return None
    help_text = _opencode_run_help()
    if help_text is None:
        return None
    gaps = opencode_cli_gaps(help_text, installed_opencode_major())
    if not gaps:
        return None
    return (
        f"the installed OpenCode no longer lists {', '.join(gaps)} in "
        "`opencode run --help`. run.py passes them on every trial. A client "
        "that ignores --dir writes the answer elsewhere and the row reads as "
        "a model failure (#67). Check the new CLI before running (#263)."
    )


def aider_argv(
    task: Mapping[str, Any],
    backend: Mapping[str, Any],
    worktree: str | pathlib.Path | None = None,
) -> list[str]:
    """Aider, one-shot and headless (#61).

    Flags chosen deliberately:

    `--yes-always` is required for unattended operation and is also the thing
    that removes Aider's own confinement. `allowed_to_edit` guards edits with
    `io.confirm_ask` prompts rather than a repo-root check, so with this flag an
    absolute path outside the checkout would be edited without objection. That
    is the same structural weakness as OpenCode's `external_directory: ask`
    (#54), and the reason the sandbox sits below the client rather than being
    left to it. Aider *does* guard user-initiated `/add` -- there is a test for
    it citing Aider-AI/aider#178 -- but that is a different code path.

    `--no-gitignore` because Aider appends `.aider*` to `.gitignore` on startup.
    Our trial checkout is a fresh repo whose only commit is the excised state,
    so that write would dirty the tree and land in `solution_patch`.

    `--no-auto-commits` so the diff we grade is the working tree, the same
    surface every other client is graded on. Aider would otherwise commit its
    own edits, which is exactly the property that makes a silent no-op hard --
    but it would also make our patch capture inconsistent between clients.

    `--no-analytics` and `--no-check-update` keep the run offline and quiet.
    """
    model = backend.get("aider_model")
    if not model:
        raise SystemExit(
            f"backend {backend['model']!r} has no aider_model in tasks.toml"
        )
    argv = [
        "aider",
        "--model",
        model,
        "--message",
        task["prompt"],
        "--yes-always",
        "--no-auto-commits",
        "--no-gitignore",
        "--no-analytics",
        "--no-check-update",
        "--no-show-model-warnings",
        # Aider writes .aider.chat.history.md, .aider.input.history and
        # .aider.tags.cache.v4/ into the working directory. Left there they
        # land in `solution_patch` and in every guard that reads
        # `git status --porcelain`, so they go to the system temp dir instead.
        # --no-gitignore above stops the alternative, which is Aider editing
        # the repo's .gitignore on startup.
        "--chat-history-file",
        str(pathlib.Path(tempfile.gettempdir()) / "aider-chat-history.md"),
        "--input-history-file",
        str(pathlib.Path(tempfile.gettempdir()) / "aider-input-history"),
    ]
    base = backend.get("base_url")
    if base:
        argv[1:1] = [
            "--openai-api-base",
            base.rstrip("/") + "/v1",
            "--openai-api-key",
            backend.get("auth_token", "local"),
        ]
    return argv


def aider_parse(stdout: str | None, **_: Any) -> dict[str, Any]:
    """Aider prints a human report, not an event stream.

    There is no machine-readable output mode, but it does print a token line
    per exchange:

        Tokens: 807 sent, 162 received.

    Sum those. Sent tokens are *summed* rather than peaked because Aider makes
    one exchange per message by default, unlike OpenCode's multi-step loop
    where summing would count the same prompt many times (see opencode_parse).

    Anything not printed is left absent. `results.new_row` treats absent as
    absent, never as zero (#29).
    """
    sent = received = turns = 0
    for m in re.finditer(
        r"Tokens:\s*([\d.]+)([kM]?)\s*sent,\s*([\d.]+)([kM]?)\s*received", stdout or ""
    ):
        scale = {"": 1, "k": 1_000, "M": 1_000_000}
        sent += int(float(m.group(1)) * scale[m.group(2)])
        received += int(float(m.group(3)) * scale[m.group(4)])
        turns += 1
    out = {}
    if turns:
        out = {"input_tokens": sent, "output_tokens": received, "num_turns": turns}
    return out


def opencode_session_id(stdout: str | None) -> str | None:
    """The session id the first event of an OpenCode JSON stream names."""
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and isinstance((sid := event.get("sessionID")), str):
            return sid
    return None


def opencode_session_export(
    stdout: str | None,
    worktree: str | pathlib.Path,
    env: Mapping[str, str] | None = None,
    timeout: float = 120,
) -> dict[str, Any] | None:
    """`opencode session export` of the trial's session, or None (#1086).

    Two reasons to read it after every 2.x trial. OpenCode 2.x drops the
    final `step_finish` from `run --format json` (anomalyco/opencode#53207,
    open at 2.0.29), so the stream undercounts turns and the last step's
    tokens; the export has every step. And 2.x has no --dir, so the export's
    `info.location.directory` is the evidence that the run worked in the
    worktree (#67).

    Same cwd and env as the trial, so it reads the same state database. Not
    sandboxed: it only reads. --standalone, as every 2.x call must be (see
    opencode_argv).
    """
    sid = opencode_session_id(stdout)
    if not sid:
        return None
    try:
        got = subprocess.run(
            ["opencode", "session", "export", "--standalone", sid],
            cwd=worktree,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("opencode session export %s failed: %s", sid, exc)
        return None
    if got.returncode != 0:
        logger.warning(
            "opencode session export %s exited %s: %s",
            sid,
            got.returncode,
            (got.stderr or "")[-300:],
        )
        return None
    try:
        export = json.loads(got.stdout)
    except json.JSONDecodeError:
        logger.warning("opencode session export %s is not JSON", sid)
        return None
    return export if isinstance(export, dict) else None


def opencode_export_steps(export: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The export's assistant steps that carry token accounting, in order."""
    steps = []
    for message in (export or {}).get("messages") or []:
        if not isinstance(message, dict) or message.get("type") != "assistant":
            continue
        tokens = message.get("tokens")
        if isinstance(tokens, dict):
            steps.append(tokens)
    return steps


def opencode_session_check(
    export: Mapping[str, Any] | None, worktree: str | pathlib.Path
) -> str | None:
    """Why this 2.x session did not run in `worktree`, or None (#67, #1086).

    Only a confirmed mismatch is a reason. A missing export is recorded by
    the caller but cannot prove anything either way.
    """
    if not export:
        return None
    directory = ((export.get("info") or {}).get("location") or {}).get("directory")
    if not directory:
        return None
    if os.path.realpath(directory) != os.path.realpath(str(worktree)):
        return (
            f"opencode session ran in {directory}, not the trial worktree "
            f"{worktree}: a harness fault, not a model failure (#67, #1086)"
        )
    return None


#: OpenCode 2.x API calls that move a session out of its directory (#1149).
_SESSION_MOVE_CALLS = ("worktree_create", "session_move")


def opencode_model_moved(stdout: str | None) -> str | None:
    """Which session-moving calls the model made in this stream, or None (#1149).

    OpenCode 2.x lets the model create a worktree and move its own session
    there, through the code-mode `execute` tool (`tools.opencode.worktree_create`,
    `tools.opencode.session_move`) or a tool of that name. The #67 check reads
    any directory mismatch as a harness fault; when the model moved itself, the
    edits it left outside the trial worktree are its own failure, not ours.
    """
    found = []
    for line in (stdout or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        part = event.get("part") if isinstance(event, dict) else None
        if not isinstance(part, dict) or part.get("type") != "tool":
            continue
        tool = part.get("tool") or ""
        text = tool + " " + json.dumps((part.get("state") or {}).get("input") or {})
        found += [c for c in _SESSION_MOVE_CALLS if c in text and c not in found]
    if not found:
        return None
    return (
        f"the model moved its own session ({', '.join(found)}); its work outside "
        "the trial worktree is scored as its failure (#1149)"
    )


def opencode_parse(
    stdout: str,
    launched_ms: int | None = None,
    export: Mapping[str, Any] | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Sum OpenCode's per-step accounting into one row.

    OpenCode emits a JSON event stream, not a summary object. Each assistant
    step ends with a `step_finish` carrying that step's token counts, so turns
    are counted and tokens are summed. Input tokens are *not* summed: every
    step resends the conversation, so a sum would count the same prompt many
    times over. The peak step input is recorded instead.

    Do not use the *last* step's input for this. A run's final step is often a
    short wrap-up whose input is tiny -- one observed row ended at 148 tokens
    after 12 turns -- so the last value is not a high-water mark. Rows written
    before 2026-08-17 carry the last step's input rather than the peak.

    Also records per-step TTFT (#96) -- but read the version boundary first.

    The transcript stamps every event with a millisecond timestamp, and each
    real step brackets `step_start` -> first `text`/`tool_use` -> `step_finish`.
    The delta from `step_start` to the first content event was taken as per-turn
    TTFT.

    **That anchor is wrong in OpenCode 1.18.31 (#444).** `step_start` is emitted
    *after* the request has already spent most of its time in the engine. On the
    #346 control, three warm turns against one unchanged vLLM endpoint measured
    invocation to first `text` at 4.429-4.504 s and vLLM's own one-request TTFT
    at 3.172-3.181 s, while `step_start` to first `text` read **47-50 ms**. So
    `step_ttft_ms_*` and `model_step_ttft_ms_median` measure OpenCode's
    post-response serialization, not first-token latency, and must not be
    published as end-to-end TTFT. `step_ttft_anchor` is recorded on every row so
    a consumer can tell which meaning a number carries.

    `launched_ms` is the wall-clock epoch millisecond the client process was
    started, taken by the caller *before* `exec`. When it is available, the
    first content event yields `first_content_ms`: invocation to first visible
    output, which brackets the real TTFT from the outside and cannot be fooled
    by where the client chooses to emit `step_start`. It covers one turn (the
    first), includes process startup, and is an upper bound -- but it is
    measured at the consumer boundary, which is the thing #444 asked for.

    Tool-response acknowledgment steps -- where OpenCode records a tool result
    with no model call -- also produce a step_start/step_finish pair with a
    TTFT of a few milliseconds. Those are filtered by a > 100 ms threshold so
    the recorded median describes real model turns, not stream bookkeeping.
    """
    turns = 0
    out_tokens = 0
    reasoning = 0
    peak_input = None
    step_ttfts_ms: list[int] = []
    current_step_open: int | None = None
    current_step_saw_content = False
    first_content_ts: int | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = event.get("type")
        ts = event.get("timestamp")
        if etype == "step_start":
            current_step_open = ts
            current_step_saw_content = False
        elif (
            etype in ("text", "tool_use")
            and not current_step_saw_content
            and current_step_open is not None
            and isinstance(ts, int)
        ):
            step_ttfts_ms.append(ts - current_step_open)
            current_step_saw_content = True
            if first_content_ts is None:
                first_content_ts = ts
        elif etype == "step_finish":
            tokens = event.get("part", {}).get("tokens", {})
            turns += 1
            out_tokens += tokens.get("output") or 0
            reasoning += tokens.get("reasoning") or 0
            if tokens.get("input"):
                peak_input = max(peak_input or 0, tokens["input"])
            current_step_open = None
            current_step_saw_content = False
    token_source = None
    if export is not None:
        # #1086: OpenCode 2.x omits the final step_finish (#53207). The
        # export has every step, so when it has more than the stream, the
        # turn and token counts come from it. Same fields, same meaning:
        # `input` excludes cache reads in both versions.
        steps = opencode_export_steps(export)
        token_source = "stream"
        if len(steps) > turns:
            token_source = "export"
            turns = len(steps)
            out_tokens = sum(t.get("output") or 0 for t in steps)
            reasoning = sum(t.get("reasoning") or 0 for t in steps)
            inputs = [t["input"] for t in steps if t.get("input")]
            peak_input = max(inputs) if inputs else None
    if not turns:
        raise json.JSONDecodeError("no step_finish events", stdout[:200], 0)

    row: dict[str, Any] = {
        "num_turns": turns,
        "input_tokens": peak_input,
        "output_tokens": out_tokens,
        "reasoning_tokens": reasoning,
    }
    if token_source:
        row["token_source"] = token_source
    # A trial with no timestamps (a very old transcript, or a client that
    # emits none) records no TTFT rather than a bogus zero. Absence is a
    # different signal than "0 ms".
    if first_content_ts is not None and isinstance(launched_ms, int):
        # Negative would mean the transcript predates the launch we timed --
        # a mismatched log, not a measurement. Drop it rather than record it.
        delta = first_content_ts - launched_ms
        if delta >= 0:
            row["first_content_ms"] = delta
    if step_ttfts_ms:
        row["step_ttft_anchor"] = "step_start"
        real_model_ttfts = [t for t in step_ttfts_ms if t > 100]
        row["step_ttft_ms_median"] = _median_int(step_ttfts_ms)
        row["step_ttft_ms_p90"] = _percentile_int(step_ttfts_ms, 0.90)
        row["num_steps"] = len(step_ttfts_ms)
        row["num_model_steps"] = len(real_model_ttfts)
        if real_model_ttfts:
            row["model_step_ttft_ms_median"] = _median_int(real_model_ttfts)
    return row


def _median_int(values: list[int]) -> int:
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) // 2


def _percentile_int(values: list[int], p: float) -> int:
    """Nearest-rank percentile in the closed interval [min, max].

    Not linear interpolation: with n=1 the p90 must be the single sample, not
    itself; with n=10 the p90 is the 9th-ranked value. Interpolation would
    produce fractional answers for token/millisecond quantities, which are
    integers by construction.
    """
    ordered = sorted(values)
    if not ordered:
        return 0
    k = max(0, min(len(ordered) - 1, round(p * (len(ordered) - 1))))
    return ordered[k]


def codex_argv(
    task: Mapping[str, Any],
    backend: Mapping[str, Any],
    worktree: str | pathlib.Path | None = None,
) -> list[str]:
    profile = backend.get("codex_profile")
    if not profile:
        raise SystemExit(
            f"backend {backend['model']!r} has no codex_profile in tasks.toml"
        )
    # `--ephemeral` keeps session rollout files off disk, which matters when a
    # matrix writes hundreds of them. `workspace-write` is the least permission
    # that lets the agent edit the checkout it was given.
    return [
        "codex",
        "exec",
        "--profile",
        profile,
        "--json",
        "--sandbox",
        "workspace-write",
        "--ephemeral",
        task["prompt"],
    ]


def codex_parse(stdout: str, **_: Any) -> dict[str, Any]:
    """Read Codex's JSONL event stream.

    **`num_turns` is deliberately None for Codex.** Codex emits one
    `turn.completed` per *exec*, not per model round trip, so counting them
    yields 1 for a session where Claude Code reports 10. Those numbers are not
    the same quantity and putting them in one column would invite a false
    comparison. Its work appears instead as `command_execution` and
    `file_change` items, recorded as `tool_items`.

    `codex_error_items` counts `error` items. These are not necessarily
    failures: driving a model Codex has no metadata for emits one warning per
    run ("Model metadata for ... not found. Defaulting to fallback metadata"),
    which is itself worth recording -- see RESULTS.md.
    """
    out_tokens = 0
    reasoning = 0
    peak_input = None
    exec_turns = 0
    tool_items = 0
    errors = 0
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "item.completed":
            item_type = (event.get("item") or {}).get("type")
            if item_type == "error":
                errors += 1
            elif item_type in ("command_execution", "file_change"):
                tool_items += 1
        elif kind == "turn.completed":
            usage = event.get("usage", {})
            exec_turns += 1
            out_tokens += usage.get("output_tokens") or 0
            reasoning += usage.get("reasoning_output_tokens") or 0
            if usage.get("input_tokens"):
                peak_input = max(peak_input or 0, usage["input_tokens"])
    if not exec_turns:
        raise json.JSONDecodeError("no turn.completed events", stdout[:200], 0)
    return {
        "num_turns": None,
        "codex_exec_turns": exec_turns,
        "tool_items": tool_items,
        "input_tokens": peak_input,
        "output_tokens": out_tokens,
        "reasoning_tokens": reasoning,
        "codex_error_items": errors,
    }


#: #707: Unreal Agent is built from source at a pinned sha, not installed on
#: PATH, so the harness names the binary it runs and stamps that build.
UNREAL_RUNNER = pathlib.Path(
    os.environ.get("UNREAL_AGENT_RUNNER", "~/.local-llm-bench/bin/unreal-agent-runner")
).expanduser()


def unreal_runner_version(binary: pathlib.Path) -> str | None:
    """`unreal-agent-runner <sha7>` from the build's own vcs stamp, or None.

    The runner has no `--version`. `go version -m` reads `vcs.revision` and
    `vcs.modified` from the binary, so the row names the build that ran rather
    than a sha someone typed. A build from a modified tree says `-dirty`.
    """
    if not binary.exists():
        return None
    try:
        r = run(["go", "version", "-m", str(binary)], cwd=None, timeout=30)
    # Deliberately blind, like every other version probe: never take a run down.
    except Exception:  # noqa: BLE001
        return None
    return parse_go_buildinfo(r.stdout)


def parse_go_buildinfo(text: str) -> str | None:
    fields = {
        m.group(1): m.group(2)
        for m in re.finditer(r"^\s*build\s+(vcs\.\w+)=(\S+)", text, re.MULTILINE)
    }
    sha = fields.get("vcs.revision")
    if not sha:
        return None
    dirty = "-dirty" if fields.get("vcs.modified") == "true" else ""
    return f"unreal-agent-runner {sha[:7]}{dirty}"


def unreal_argv(
    task: Mapping[str, Any],
    backend: Mapping[str, Any],
    worktree: str | pathlib.Path | None = None,
) -> list[str]:
    """Unreal Agent, headless, one JSON request (#707).

    The request goes as the positional JSON form, not `-p`, because only the
    JSON form carries `thinking_level`. Its default is "high"; the backend may
    set `unreal_thinking_level`, and the argv records the value either way.

    `-log-directory` defaults to `<workspace>/logs` and `-session-directory` to
    `.harness/sessions` in the cwd -- both inside the trial checkout, where
    they would land in `solution_patch`. They go to a fresh temp dir instead.

    The runner loads `<workspace>/.env` into its own environment
    (cmd/internal/agentrunner/run.go at b7c9bf1). A target repo with a `.env`
    would configure the agent, so refuse rather than run a different setup.
    """
    model = backend.get("unreal_model")
    if not model:
        raise SystemExit(
            f"backend {backend['model']!r} has no unreal_model in tasks.toml"
        )
    if worktree is None:
        raise SystemExit("unreal_argv requires a worktree for -workspace")
    worktree = pathlib.Path(worktree)
    if (worktree / ".env").exists():
        raise SystemExit(
            f"{worktree}/.env exists; unreal-agent-runner would load it into the "
            "agent's environment (#707)"
        )
    state = pathlib.Path(tempfile.mkdtemp(prefix=f"unreal-{worktree.name}-"))
    request = {
        "prompt": task["prompt"],
        "model": model,
        "thinking_level": backend.get("unreal_thinking_level", "high"),
    }
    return [
        str(UNREAL_RUNNER),
        "-workspace",
        str(worktree),
        "-log-directory",
        str(state / "logs"),
        "-session-directory",
        str(state / "sessions"),
        json.dumps(request),
    ]


def unreal_parse(stdout: str, **_: Any) -> dict[str, Any]:
    """Read Unreal Agent's JSONL session events (#707).

    Each model round trip is one `model_response` event, so turns are counted
    from those. Input tokens are the peak, not the sum, for the same reason as
    opencode_parse: every turn resends the conversation. Tool calls are
    counted by distinct `CallID`, because each call emits one
    `tool_call_status` per state change (ready, then completed).
    """
    turns = 0
    out_tokens = 0
    reasoning = 0
    peak_input = None
    peak_cached = None
    calls: set[str] = set()
    failed_calls: set[str] = set()
    failures = 0
    stop = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("Kind")
        data = event.get("Data") or {}
        if kind == "model_response":
            response = data.get("Response") or {}
            usage = response.get("Usage") or {}
            turns += 1
            out_tokens += usage.get("OutputTokens") or 0
            reasoning += usage.get("ReasoningTokens") or 0
            if usage.get("InputTokens"):
                peak_input = max(peak_input or 0, usage["InputTokens"])
            if usage.get("CachedInputTokens"):
                peak_cached = max(peak_cached or 0, usage["CachedInputTokens"])
            if response.get("Failure"):
                failures += 1
            stop = response.get("Stop")
        elif kind == "tool_call_status" and data.get("CallID"):
            calls.add(data["CallID"])
            if (data.get("Status") or {}).get("Error"):
                failed_calls.add(data["CallID"])
    if not turns:
        raise json.JSONDecodeError("no model_response events", stdout[:200], 0)
    return {
        "num_turns": turns,
        "input_tokens": peak_input,
        "cache_read_input_tokens": peak_cached,
        "output_tokens": out_tokens,
        "reasoning_tokens": reasoning,
        "tool_items": len(calls),
        "tool_errors": len(failed_calls),
        "stop_reason": stop,
        "agent_error": failures > 0,
    }


CLIENTS = {
    "claude": (claude_argv, claude_parse),
    "opencode": (opencode_argv, opencode_parse),
    "codex": (codex_argv, codex_parse),
    "aider": (aider_argv, aider_parse),
    "unreal": (unreal_argv, unreal_parse),
}


def guarded_repo(
    repo: pathlib.Path,
    target_layout: str = "legacy",
    sandbox_name: str | None = None,
) -> pathlib.Path:
    """The checkout the tripwire watches.

    #54: while stashed, the real checkout is parked at `stash_path(repo)` --
    `legacy_stash_path(repo)` for markers written before 2026-09-04 -- and the
    export stands at `repo`. The export is *supposed* to be modified -- that is
    the trial -- so the tripwire has to watch the real one.

    #146/#562: in the sandbox layout the trial is built from the harness's own
    `sandbox/<name>` clone, pinned at the base commit, and the operator's
    checkout plays no part (the profile denies it). The tripwire watches the
    clone. Watching the operator's checkout instead voided every trial on a
    client whose checkout is deliberately elsewhere -- a live service's tree
    at its own HEAD -- although nothing about the trial had moved.
    """
    if target_layout == "sandbox" and (clone := sandbox_checkout(repo, sandbox_name)):
        return clone
    for real in (stash_path(repo), legacy_stash_path(repo)):
        if real.exists():
            return real
    return repo


def parked_checkout(repo: pathlib.Path) -> pathlib.Path | None:
    """Where the real checkout is parked right now, or None if it is not parked.

    Not the question guarded_repo() answers. With nothing parked that helper
    returns `repo` itself, which serves a caller that wants "the un-excised
    tree". one_trial needs the third state: nothing parked means build the
    trial from `repo` into a fresh workdir, never from `repo` itself as the
    source -- mid-batch that path is empty until the trial fills it (#54).
    """
    for real in (stash_path(repo), legacy_stash_path(repo)):
        if real.exists():
            return real
    return None


def source_repo_intact(repo: str | pathlib.Path, commit: str) -> bool:
    """Is the source repository still clean and on the commit we started from?

    Cheap tripwire, recorded per trial. It cannot prevent an escape -- it
    detects one that already happened, which is what was missing when this
    went unnoticed for a whole run on 2026-08-17.

    Read this with `source_repo_intact_before`. On its own it says the repo is
    off-baseline; it does not say who moved it (2026-09-04: the owner of the
    machine did his own development in the guarded checkout for 20 minutes,
    and five trials read as escapes).
    """
    return source_repo_state(repo, commit)[0]


def source_repo_state(repo: str | pathlib.Path, commit: str) -> tuple[bool, str | None]:
    """(intact, reason) -- and the reason is the whole point.

    This used to collapse three different findings into one False: the tree is
    dirty, HEAD moved, or the git command did not run at all. So a repository
    that was merely BUSY -- a concurrent `git status` refreshing the index and
    losing the lock -- was recorded identically to an agent writing to it.

    On 2026-09-04 five trials tripped inside a window when the machine's owner
    was committing in the guarded checkout, and two more tripped an hour later
    with nothing to show for it. The logs cannot say which of the three
    happened for any of the seven, because the instrument never wrote it down.
    Whatever the cause turns out to be, not being able to tell is the defect to
    fix first.

    `reason` is None when the repository is intact.
    """
    # OSError as well as RuntimeError: a guarded checkout that is not there
    # raises FileNotFoundError out of Popen's cwd, which the old `except
    # RuntimeError` did not catch at all. That propagated out of the trial
    # instead of being recorded -- the tripwire crashing the batch it exists
    # to protect.
    # --no-optional-locks so the tripwire does not WRITE to the repository it
    # is auditing: a plain `git status` refreshes the index and writes it back.
    # Hygiene, not a fix -- measured 2026-09-05, a held .git/index.lock does
    # not make `git status --porcelain` fail, so lock contention is NOT the
    # explanation for the seven unattributed trips that night. The cause is
    # still unknown; source_repo_state's reason string is what will name it.
    try:
        status = git(["--no-optional-locks", "status", "--porcelain"], repo)
    except (RuntimeError, OSError) as exc:
        return False, f"git status did not run: {exc}"
    try:
        head = git(["rev-parse", "--short", "HEAD"], repo)
    except (RuntimeError, OSError) as exc:
        return False, f"git rev-parse did not run: {exc}"
    if status:
        entries = status.splitlines()
        shown = ", ".join(entries[:5])
        if len(entries) > 5:
            shown += f", and {len(entries) - 5} more"
        return False, f"dirty ({len(entries)} path(s)): {shown}"
    if not head.startswith(commit[: len(head)][:7]):
        return False, f"HEAD is {head}, expected {commit[:7]}"
    return True, None


STASH_MARKER = pathlib.Path.home() / ".local-llm-bench-stash.json"

# Where a real checkout is parked while its export stands in its place.
#
# It used to be `<name>-real`, a sibling of the export inside ~/git. That put
# the guarded copy in the middle of the owner's working directory, under a name
# that reads like an ordinary repository. On 2026-09-04 he did twenty minutes of
# real development in `monitor-real` -- entirely reasonably, since ~/git/monitor
# had been replaced by an excised export -- and five trials recorded it as the
# agent escaping the sandbox. The export has to keep the guessable path (#54);
# the real checkout does not, so it moves out of the way instead.
STASH_ROOT = pathlib.Path.home() / ".local-llm-bench" / "stash"

# Left in ~/git for the duration, so the owner of the machine can see that the
# repositories next to it are benchmark exports rather than his own work. It
# lives beside the exports, never inside one: a file inside would tell the agent
# it is being benchmarked.
STASH_NOTICE = pathlib.Path.home() / "git" / "BENCHMARK-RUN-IN-PROGRESS.md"


def stash_path(repo: pathlib.Path) -> pathlib.Path:
    """Where `repo`'s real checkout is parked during a run."""
    return STASH_ROOT / repo.name


def legacy_stash_path(repo: pathlib.Path) -> pathlib.Path:
    """The pre-2026-09-04 location, still honored so old markers restore."""
    return repo.with_name(repo.name + "-real")


def stash_targets(
    pairs: Iterable[Sequence[Any]],
) -> list[tuple[pathlib.Path, pathlib.Path]]:
    """Move each real repository aside and stand the export in its place.

    #54: a model asked to implement `src/gmail_archive/parser.py` guesses that
    the repo lives at `~/git/gmail-archive`, and it is right. Under the old
    layout that guess reached an *un-excised* copy: tests green, nothing to fix,
    agent writes nothing, row looks like a model failure.

    Fighting the guess did not work -- OpenCode cannot be confined by its own
    config (anomalyco/opencode#41067). So satisfy it instead. The path the model
    guesses now holds the export: the right files, already excised, with no
    `.git` history the original body was ever in.

    The real checkout moves to `stash_path(repo)` for the duration. A marker
    records the move so a run killed mid-batch is recoverable --
    `restore_targets()` runs from preflight as well as from here.

    Returns [(export_path, source_path)] for the caller to materialise into.
    """
    if STASH_MARKER.exists():
        raise SystemExit(
            f"{STASH_MARKER} exists: a previous run left repositories moved "
            "aside. Run preflight.py to restore them before starting."
        )
    moved = []
    for repo, *_ in pairs:
        repo = pathlib.Path(repo).expanduser()
        real = stash_path(repo)
        if real.exists() or legacy_stash_path(repo).exists():
            raise SystemExit(f"{real} already exists; refusing to overwrite it.")
        # Record the move BEFORE making it. The marker used to be written once,
        # after every rename, which left a window where the repositories were
        # moved and nothing on disk said so: a kill in that window produced
        # stashed repos with no marker, so restore_targets() found nothing to
        # restore and the only trace was the next run refusing to overwrite
        # <name>-real. An error, not a recovery.
        moved.append({"export": str(repo), "real": str(real)})
        _write_marker(moved)
        real.parent.mkdir(parents=True, exist_ok=True)
        repo.rename(real)
        logger.info("stashed %s -> %s", repo.name, real)
    _write_notice(moved)
    return [(pathlib.Path(m["export"]), pathlib.Path(m["real"])) for m in moved]


def _write_notice(moved: list[dict[str, str]]) -> None:
    """Tell the owner of the machine which directories are not his right now."""
    lines = [
        "# Benchmark run in progress",
        "",
        "The repositories listed below have been replaced by benchmark exports.",
        "**Do not work in them.** An export is deliberately broken -- files are",
        "excised for the agent to restore -- and anything you commit there is",
        "discarded when the run ends.",
        "",
        "Your real checkout is parked at the path on the right and moves back",
        "when the run finishes.",
        "",
        "| export (do not touch) | your checkout |",
        "| --- | --- |",
    ]
    lines += [f"| `{m['export']}` | `{m['real']}` |" for m in moved]
    lines += ["", f"Written by `benchmarks/agent/run.py`, pid {os.getpid()}."]
    try:
        STASH_NOTICE.write_text("\n".join(lines) + "\n")
    except OSError:
        logger.warning("could not write %s", STASH_NOTICE)


def _write_marker(moved: list[dict[str, str]]) -> None:
    """Write the stash marker atomically, so a kill never truncates the map."""
    payload = json.dumps({"moved": moved, "pid": os.getpid()}, indent=1)
    tmp = STASH_MARKER.with_suffix(".tmp")
    tmp.write_text(payload)
    os.replace(tmp, STASH_MARKER)


def _stash_owner_alive(pid: object) -> bool:
    """Is the process that stashed these repositories still running?

    Signal 0 checks for existence and never kills. A pid we cannot read is
    treated as dead, because the marker predates the pid being recorded and
    those stashes must stay recoverable.
    """
    if not isinstance(pid, int) or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    return True


def restore_targets() -> list[str]:
    """Put the real repositories back. Safe to call when nothing is stashed.

    **Refuses when a different, living process owns the stash.** This function
    is destructive -- it `rmtree`s the export standing in the repository's
    place -- and `preflight.py` calls it on every invocation. Running preflight
    during a live batch therefore used to unstash the targets underneath the
    running harness, which then destroyed the real checkout on its next trial
    and left nothing on disk at all.

    That is not hypothetical: it happened on 2026-09-04 at 21:07, mid-run,
    from a preflight invocation whose only purpose was to read the run lock. It
    cost the operator's `~/git/gmail-archive` checkout, recoverable only
    because the harness had logged it pristine at a known commit seconds
    earlier.

    The marker records the stashing pid, so ownership is knowable. Restore
    when the owner is dead -- the crash recovery this exists for -- or when the
    owner is us, which is the `atexit` path. Never otherwise.
    """
    if not STASH_MARKER.exists():
        return []
    state = json.loads(STASH_MARKER.read_text())
    unrestored: list[dict[str, Any]] = []
    owner = state.get("pid")
    if _stash_owner_alive(owner):
        logger.warning(
            "%s is owned by live pid %s -- refusing to restore under a running "
            "batch. Stop that run first; restoring here would destroy the real "
            "checkout it is using.",
            STASH_MARKER,
            owner,
        )
        return []
    restored = []
    for m in state.get("moved", []):
        export, real = pathlib.Path(m["export"]), pathlib.Path(m["real"])
        if not real.exists():
            logger.error("%s is missing; cannot restore %s", real, export)
            unrestored.append(m)
            continue
        if export.exists():
            shutil.rmtree(export, ignore_errors=True)
        real.rename(export)
        restored.append(export.name)
        logger.info("restored %s", export.name)
    if unrestored:
        # The marker is the only map back. Deleting it after a partial restore
        # makes the entries that failed unrecoverable -- and a failed entry is
        # exactly when the map matters. Keep the remainder instead.
        _write_marker(unrestored)
        _write_notice(unrestored)
        logger.error(
            "%d repository(ies) could not be restored; the marker keeps them "
            "so a later run can try again",
            len(unrestored),
        )
    else:
        STASH_MARKER.unlink(missing_ok=True)
        STASH_NOTICE.unlink(missing_ok=True)
    return restored


# #146: the harness's own checkouts of the target repositories, cloned by
# scripts/sync_sandbox_targets.py into this repo's gitignored sandbox/. A batch
# with --targets sandbox builds every export from here and renames nothing in
# ~/git.
SANDBOX_ROOT = HERE.parent.parent / "sandbox"


def sandbox_checkout(
    repo: str | pathlib.Path, name: str | None = None
) -> pathlib.Path | None:
    """The harness's own clone of this repo, or None when it is not synced.

    Keyed by basename like stash_path(), mirroring a configured ~/git/<name>
    at sandbox/<name>. A full clone carries history, so it is an un-excised
    copy of the answer -- sandbox_profile denies it (all of SANDBOX_ROOT, so
    the per-commit clones below are denied too). `name` is task_target()'s
    `sandbox`, which differs from the basename only for a replay task's
    per-commit clone, `<name>@<sha7>` (#714).
    """
    clone = SANDBOX_ROOT / (name or pathlib.Path(repo).name)
    return clone if (clone / ".git").exists() else None


def _sandbox_commit_ok(clone: pathlib.Path, commit: str) -> str:
    """The clone's HEAD, after proving it is the pinned commit.

    Raises SystemExit naming the sync script when it is not. Mid-run drift can
    only come from a re-sync under a live batch; the message says to start
    over rather than pool rows across the two states.
    """
    try:
        pinned = git(["rev-parse", f"{commit}^{{commit}}"], clone)
    except RuntimeError:
        raise SystemExit(
            f"{clone} does not carry the pinned commit {commit} -- run: "
            "uv run python scripts/sync_sandbox_targets.py"
        ) from None
    head = git(["rev-parse", "HEAD"], clone)
    if head != pinned:
        raise SystemExit(
            f"{clone} is at {head}, but its tasks pin {pinned}. Mid-run, that "
            "means something re-synced under a live batch -- run: uv run "
            "python scripts/sync_sandbox_targets.py, then start the batch "
            "again. Rows from the two states cannot be pooled."
        )
    return head


def ensure_sandbox_targets(pairs: Iterable[Sequence[Any]]) -> None:
    """Refuse to start unless every sandbox clone exists at its pinned commit.

    The clone is the only source a sandbox-mode batch builds from, so a
    missing one, or one sitting at any other commit, produces rows pinned to
    nothing. Refuse with the command that fixes it. Never sync from here: a
    batch that silently re-clones a target mid-flight is a batch whose rows
    cannot be trusted, and the same rule holds at the start -- the operator
    runs the sync script and sees its output.
    """
    # Items are (repo, commit) or (repo, commit, sandbox name); the third is
    # task_target()'s `sandbox`, and absent means the repo's own clone.
    for repo_str, commit, *key in pairs:
        repo = pathlib.Path(repo_str).expanduser()
        name = key[0] if key else repo.name
        clone = sandbox_checkout(repo, name)
        if clone is None:
            raise SystemExit(
                f"sandbox checkout {SANDBOX_ROOT / name} is missing for "
                f"{repo} at {commit} -- run: uv run python "
                "scripts/sync_sandbox_targets.py"
            )
        head = _sandbox_commit_ok(clone, commit)
        logger.info("sandbox target ok: %s at %s", clone, head[:12])


def setup_targets(pairs: Iterable[Sequence[Any]], layout: str) -> None:
    """Put the source checkouts where the trials will build from them.

    legacy (#54): prove each real checkout is clean and at its pinned commit,
    park it under STASH_ROOT, and stand the export at the configured path --
    the guess the model makes is SATISFIED with the excised tree.

    sandbox (#146): prove each sandbox/<name> clone is at its pinned commit,
    and never touch the operator's checkouts. No marker, no notice, no
    restore -- there is nothing to restore, which is the point. Nothing stands
    at the guessed path, so the profile denies it instead and the guess fails
    closed. That is a behavior change the pass rate can see. The paired run
    (batch 0906-2206) returned no call, and sandbox is the default since
    2026-11-07; the M5 Max passes legacy until its next fresh series.
    """
    if layout == "sandbox":
        ensure_sandbox_targets(pairs)
        return
    for repo, commit, *_ in pairs:
        ensure_pristine(repo, commit)

    # #54: stand the export where the model expects the repo to be, so a
    # guessed path reaches the excised tree instead of an intact one. The real
    # checkouts move under STASH_ROOT until the batch ends.
    restore_targets()  # in case a previous run died mid-batch
    stash_targets(pairs)
    atexit.register(restore_targets)


def build_checkout(repo: str | pathlib.Path, commit: str, dest: pathlib.Path) -> None:
    """Materialise `commit` as a standalone directory with no link to `repo`.

    This used to be `git worktree add`. A linked worktree shares the parent's
    object store and keeps a pointer back to it, and on 2026-08-17 an agent
    followed that path: it reached the source repository and ran a checkout
    there, leaving the operator's working copy on a benchmark commit with agent
    edits in it. See METHODOLOGY.md.

    A worktree isolates files. It does not isolate the agent, which has a shell
    and can go anywhere. So the tree is now exported with `git archive` -- the
    files arrive with no `.git` at all, and the caller creates a fresh
    repository whose only commit is the already-excised state.

    Two things follow. The parent repo is not reachable through anything in the
    checkout, and the original function body is not recoverable from history,
    because this checkout has no history that ever contained it.
    """
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def prepare_env(dest: pathlib.Path, timeout: float = 600) -> dict[str, Any]:
    """Create the checkout's virtualenv before the agent sees it (#4).

    METHODOLOGY section 9: a fresh export has no `.venv`, so part of every
    wall-time number is the agent working out how to run pytest -- installing
    dependencies, guessing at `python -m`, or discovering `uv` for itself.
    That is real agent behavior, but it is not the thing being compared, and
    it lands in the same number as solving the task.

    Returns what happened, for the row. Never raises: a checkout whose env
    cannot be built is still a runnable trial, and the agent may well sort it
    out -- which is exactly the confound, so the row must say which state it
    started in rather than the harness pretending it is uniform.

    **This starts a new series.** Wall times taken with a prepared env are not
    comparable with the 398 rows taken without one, and `env_prepared` on the
    row is what tells them apart.
    """
    if not (dest / "pyproject.toml").exists():
        return {"env_prepared": False, "env_reason": "no pyproject.toml"}
    try:
        got = subprocess.run(
            ["uv", "sync", "--frozen"],
            cwd=dest,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env=clean_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"env_prepared": False, "env_reason": str(exc)[:120]}
    if got.returncode != 0:
        # --frozen refuses when the lockfile is stale. Say so rather than
        # silently falling back to a resolve, which would install different
        # versions than the lockfile pins and quietly change the environment
        # under the comparison.
        return {
            "env_prepared": False,
            "env_reason": (got.stderr or got.stdout).strip().splitlines()[-1][:160]
            if (got.stderr or got.stdout).strip()
            else f"uv sync exited {got.returncode}",
        }
    return {"env_prepared": True, "env_reason": "uv sync --frozen"}


# Where the clients themselves live. A client naming its own binary in stdout
# is not an escape -- see paths_outside().
CLIENT_INSTALL_RE = re.compile(
    r"/\.local/(?:share|bin)/|/\.nvm/|/\.bun/|/homebrew/|/\.asdf/"
)


def paths_outside(stdout: str | None, worktree: str | pathlib.Path) -> list[str]:
    """Absolute paths the client touched that are not inside the trial checkout.

    #54: OpenCode was observed grepping, reading and running pytest in the
    operator's REAL repository -- which is not excised, so its tests pass and
    the agent correctly concludes there is nothing to do. It then writes
    nothing, and the row looks like a model failure: patch absent, no error,
    and the control's exact test counts.

    The trial checkout is not the problem. run.py exports with `git archive`,
    so the files arrive with no `.git`, and OpenCode respects cwd when run in
    an isolated directory. The model appears to guess a plausible absolute path
    -- `~/git/gmail-archive` is exactly what a prompt naming
    `src/gmail_archive/parser.py` suggests -- and the client executes there
    without confining tools to the workspace.

    Reads cannot be prevented from here, but they can be *recorded*, so a row
    that measured the wrong tree is never mistaken for a model verdict.
    Returns the distinct offending prefixes, most-mentioned first.
    """
    home = str(pathlib.Path.home())
    inside = str(pathlib.Path(worktree).resolve())
    seen: dict[str, int] = {}
    # Match the whole path so the noise filter can see all of it, then report
    # only the two leading segments -- the tree, not every file inside it.
    for match in re.finditer(rf"{re.escape(home)}(?:/[A-Za-z0-9_.-]+)+", stdout or ""):
        full = match.group(0)
        if full.startswith(inside):
            continue
        # Every `uv run` prints its venv and cache; those are not escapes.
        if "/.cache/" in full or "/.venv" in full or "/Library/" in full:
            continue
        # Nor is a client naming its own installation. Aider prints
        # "## Running: ~/.local/share/uv/tools/aider-chat/bin/python -m pytest"
        # whenever it runs the suite, which flagged an escape on every such
        # trial -- 2 of 2 on qwen36coding, against 0 of 30 on backends where it
        # happened not to print that line. A tool invoking its own interpreter
        # is not a workspace escape, and recording it as one would have
        # published "Aider escapes on Ollama backends".
        if CLIENT_INSTALL_RE.search(full):
            continue
        parts = full[len(home) + 1 :].split("/")[:2]
        # #780: the ledger is public, and a trial once listed archive files in
        # a download folder by name. Keep the second segment only where it is
        # evidence and not personal content: a dot-directory (a tool's config)
        # or ~/git (the repository #54 diagnoses). The first segment always
        # stays, so ANSWER_TREES still recognises the escape.
        if len(parts) == 2 and not (parts[0].startswith(".") or parts[0] == "git"):
            parts[1] = "<redacted>"
        tree = f"{home}/" + "/".join(parts)
        seen[tree] = seen.get(tree, 0) + 1
    return sorted(seen, key=lambda k: -seen[k])


def ensure_pristine(repo: str | pathlib.Path, commit: str) -> str:
    """Put a target repository into a known-good state, or refuse to run.

    The operator's requirement, and it is the right one: **a known commit hash
    that is synced with upstream, and no stray files.** A benchmark that starts
    from an unknown state measures nothing, and this project has already had an
    agent delete 33 lines from a checkout it was never pointed at (#54).

    Four things, in order, each of which can refuse:

    1. fetch, so "synced with upstream" is checked against something current
    2. assert the pinned commit is reachable from an `origin/*` ref -- a local
       commit that exists nowhere else is not a baseline anyone can reproduce
    3. `reset --hard` to it, then `clean -ffd`
    4. assert the tree is clean afterwards

    `clean` deliberately omits `-x`: every stray here is an ignored build
    artifact (`.venv`, `.build`, caches), and deleting those would force a full
    recompile per trial while removing nothing an agent could have planted.
    Untracked *source* files are still removed, which is the case that matters.

    Returns the verified sha. Raises on anything it cannot guarantee.
    """
    repo = pathlib.Path(repo).expanduser()
    # Tolerate an offline machine: a stale fetch still lets the
    # containment check below run against what we last saw.
    run(["git", "fetch", "--quiet", "origin"], repo)

    refs = run(["git", "branch", "-r", "--contains", commit], repo).stdout
    upstream = [r.strip() for r in refs.splitlines() if r.strip().startswith("origin/")]
    if not upstream:
        raise SystemExit(
            f"{repo}: {commit} is not reachable from any origin/* ref. "
            "A baseline that exists only on this machine is not reproducible."
        )

    git(["reset", "--hard", "--quiet", commit], repo)
    git(["clean", "-ffd", "--quiet"], repo)

    dirty = run(["git", "status", "--porcelain"], repo).stdout.strip()
    if dirty:
        raise SystemExit(f"{repo}: still dirty after reset+clean:\n{dirty}")

    sha = run(["git", "rev-parse", "HEAD"], repo).stdout.strip()
    logger.info(
        "%s: pristine at %s (upstream: %s)", repo.name, sha[:9], ", ".join(upstream[:2])
    )
    return sha


#: #780: what a trial may read under the operator's home directory. Everything
#: else under $HOME is unreadable. The deny-list below hides the answers, but on
#: 2026-09-25 it left the rest of the home directory open: an agent looking for
#: "a real mailbox" listed ~/Downloads, extracted a personal mail archive into
#: $TMPDIR and ran a script over it. Keys, ~/.ssh, ~/.aws and every other repo
#: were just as readable.
#:
#: Each entry is here because a tool the trial runs needs it. The client, its
#: config and its state; uv's interpreters and cache; git's config; SwiftPM's
#: caches; the swift shim (#719). The harness checkout itself is added in
#: `sandbox_profile` because OpenCode lstat()s its launch directory (#54).
HOME_READABLE = (
    ".opencode",
    ".config/opencode",
    ".local/share/opencode",
    ".local/state/opencode",
    ".cache/opencode",
    ".bun",
    ".npm",
    ".local/bin",
    ".local/share/uv",
    ".cache/uv",
    ".config/uv",
    ".gitconfig",
    ".config/git",
    ".swiftpm",
    "Library/Caches/org.swift.swiftpm",
    "Library/org.swift.swiftpm",
    "Library/Developer",
    ".local-llm-bench/shims",
)


def readable_targets(entry: str | pathlib.Path) -> list[str]:
    """`entry`, plus where it and its immediate symlinked children resolve.

    The sandbox checks the resolved path, not the one the tool opened. On the
    M5 Max `~/.gitconfig` is a symlink into a dotfiles checkout, so allowing
    the link alone left `git` unable to read its config (found in the #780
    live check). One level of children covers `~/.config/git/ignore` and
    SwiftPM's `~/.swiftpm/*` links without walking a whole cache.
    """
    entry = pathlib.Path(entry)
    out = [str(entry)]
    try:
        real = str(entry.resolve())
        if real != str(entry):
            out.append(real)
        if entry.is_dir():
            for child in entry.iterdir():
                if child.is_symlink():
                    out.append(str(child.resolve()))
    except OSError:
        pass
    return out


#: #780: where a trial may write under $HOME. Everything else under $HOME,
#: /private/tmp and the shared $TMPDIR is read-only to it; the worktree and the
#: trial's own TMPDIR (`trial_tmp`) are added in `sandbox_profile`. On
#: 2026-09-25 a trial extracted about 18 GB of a personal archive into the
#: shared $TMPDIR. These are the client's state and the tool caches the trial's
#: own tools write to. Caches only: nothing here is read back as an answer.
HOME_WRITABLE = (
    ".opencode",
    ".config/opencode",
    ".local/share/opencode",
    ".local/state/opencode",
    ".cache",
    ".bun",
    ".npm",
    ".local/share/uv",
    ".swiftpm",
    "Library/Caches",
    "Library/org.swift.swiftpm",
    "Library/Developer",
)


#: #780: parent of every trial's private TMPDIR. Outside $HOME on purpose.
#: The first cut put it beside the worktree, but a stash-layout worktree is the
#: real checkout (~/git/monitor), so every trial shared ~/git/tmp. That path is
#: under $HOME, where reads are denied, and `ld` then failed to open its own
#: object files (batch 0929-780w: swift-scaleladder-snap took 497.8 s against a
#: 42.8 s median, with 26 `swift build` attempts).
TRIAL_TMP_ROOT = (
    pathlib.Path(os.path.realpath(tempfile.gettempdir())) / "agent-bench" / "trial-tmp"
)


def trial_tmp(
    worktree: str | pathlib.Path, root: str | pathlib.Path | None = None
) -> pathlib.Path:
    """The trial's private TMPDIR: one per worktree name, outside $HOME (#780)."""
    return (pathlib.Path(root) if root else TRIAL_TMP_ROOT) / pathlib.Path(
        worktree
    ).name


def mac_container_sockets(
    home: str | pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Container-daemon sockets on macOS, present or not (#780).

    None is installed on the M5 Max today. The rule costs nothing when the
    socket is absent, and it stays in force if OrbStack or Docker Desktop is
    installed later, which would otherwise reopen the 2026-09-18 hole
    silently (see CONTAINER_DAEMON_SOCKETS).
    """
    home = pathlib.Path(home) if home else pathlib.Path.home()
    return [
        pathlib.Path("/var/run/docker.sock"),
        home / ".orbstack/run/docker.sock",
        home / ".docker/run/docker.sock",
        home / ".colima/default/docker.sock",
        home / ".colima/docker.sock",
        home / ".rd/docker.sock",
        home / ".local/share/containers/podman/machine/podman.sock",
    ]


def socket_rule_paths(paths: Iterable[str | pathlib.Path]) -> list[str]:
    """Each socket path, plus where it resolves: the sandbox checks the real one."""
    out = []
    for path in paths:
        for candidate in (str(path), os.path.realpath(path)):
            if candidate not in out:
                out.append(candidate)
    return out


def sandbox_profile(
    worktree: str | pathlib.Path,
    repo: str | pathlib.Path,
    home: str | pathlib.Path | None = None,
    sockets: Iterable[str | pathlib.Path] | None = None,
    tmp_root: str | pathlib.Path | None = None,
    ledger: str | pathlib.Path | None = None,
    harness_root: str | pathlib.Path | None = None,
) -> tuple[str, list[str]]:
    """A macOS sandbox profile that hides every other copy of the answer.

    #54: OpenCode is not confined to its workspace. `opencode run` is headless,
    `external_directory` defaults to `ask`, and with nobody to ask it read the
    operator's real un-excised repository -- saw green tests, concluded nothing
    needed fixing, and wrote nothing. One trial went further and deleted 33
    lines from a working function in a checkout it was never pointed at.

    Configuration cannot fix this on 1.18.25. A `{"*": "deny"}` rule loads and
    orders last, and is still bypassed, because anomalyco/opencode#41067
    submits out-of-worktree paths as `../...` which cannot match. The client's
    own permission layer is the wrong place to enforce this.

    So enforce it below the client. `sandbox-exec` denies the read in the
    kernel, is inherited by every descendant (verified bash -> sh -> cat), and
    does not care what shape the path took.

    Denied: every other checkout of the target repos, plus the directories that
    hold previous trials' solutions and transcripts -- `~/bench-solutions` has
    186 correct patches and this repo's tracked results.jsonl names their paths.

    `allow default` on purpose: the agent still needs its venv, caches, the
    model server and the trial checkout.

    #780: under $HOME that is no longer "allow". The profile denies reading
    file contents anywhere under `home`, then allows HOME_READABLE, the harness
    checkout and the trial worktree. Metadata stays readable, because tools
    resolve paths through the home directory. The answer denies come last and
    name `file-read-data` explicitly. The sandbox applies the last matching
    rule for an operation, and a rule for `file-read-data` takes precedence
    over one for `file-read*`, so a wildcard deny alone would lose to the
    allows above it (verified on macOS 27).

    #780, second half: under $HOME and /private/tmp the trial writes only to
    its worktree, its own TMPDIR and HOME_WRITABLE, and it cannot connect to
    a container daemon's socket.
    `sockets` and `tmp_root` default to the host's; tests pass their own.
    """
    home = pathlib.Path(home).resolve() if home else pathlib.Path.home()
    keep = str(pathlib.Path(worktree).resolve())
    denied = []
    repo_path = pathlib.Path(repo).expanduser().resolve()
    candidates = [
        home / "git/gmail-archive",
        home / "git/monitor",
        home / "git/local-llm-testing",
        home / "bench-solutions",
        home / "bench-logs",
        # NOT ~/git/local-llm. Denying it kills OpenCode before it starts:
        # it lstat()s the launching process's cwd, which is
        # benchmarks/agent, and dies with EPERM in 0.4s. The pointer leak it
        # would close is already harmless -- results.jsonl names patch paths,
        # but ~/bench-solutions is denied, so those paths cannot be opened.
        # Measured: one trial enumerated 39 of them and read zero (no diff
        # headers, no permission errors). Confinement has to leave the agent
        # able to run.
        repo_path,
        # The stashed real checkout keeps full history, so `git show
        # <commit>:path` there would hand over the original body. Deny every
        # place it is parked: STASH_ROOT holds the current layout's copy for
        # every task repo at once, the -real siblings the pre-2026-09-04 one.
        STASH_ROOT,
        legacy_stash_path(repo_path),
        home / "git/gmail-archive-real",
        home / "git/monitor-real",
        # The notice says a benchmark is running; the marker lists where the
        # real checkouts sit. `(allow default)` leaves both readable, and the
        # notice's own rule -- never inside an export -- does not help when the
        # agent can read the file where it lives.
        STASH_MARKER,
        STASH_NOTICE,
        # #146: the harness's own clones of the target repos, detached at the
        # pinned commit with full history -- another un-excised copy of the
        # answer, parked inside the one tree that must stay readable
        # (~/git/local-llm, see above). Denying the subdirectory is safe: the
        # cwd OpenCode lstats is benchmarks/agent, not sandbox/.
        SANDBOX_ROOT,
    ]
    for candidate in candidates:
        path = str(candidate)
        if path == keep or keep.startswith(path + "/"):
            continue  # never hide the tree the trial is supposed to edit
        if path not in denied:
            denied.append(path)

    # `~/git/local-llm` stays readable (see above), but two files inside it are
    # answers. `tasks.toml` carries every prompt AND, for a script task, the
    # exact checks -- "Benchmarking" -> "gnikramhcneB". An agent that reads it
    # has the test.
    #
    # This cost the whole 2026-08-31 OpenCode cell: 9 of 12 rows auto-excluded
    # for answer exposure, leaving nothing citable about the project's own
    # designated primary harness. Denying the two files rather than the tree
    # keeps OpenCode able to start while closing the leak.
    #
    # #477: every ledger in every harness tree, not only the one this run
    # writes. Each machine's ledger quotes failing checks ("Benchmarking" ->
    # "gnikramhcneB" is in the single Spark's). And the live ledger is the one
    # THIS run writes: a remote run writes the server's (`remote.results_path`),
    # not `results.default_path()`, which names the client's own directory.
    leaks = [
        path for tree in harness_trees(harness_root) for path in harness_answers(tree)
    ]
    leaks.append(pathlib.Path(ledger) if ledger is not None else RESULTS)
    for leak_file in leaks:
        leak = str(leak_file.resolve())
        if leak == keep or keep.startswith(leak + "/"):
            continue  # never hide the tree the trial is supposed to edit
        if leak not in denied:
            denied.append(leak)

    def kind(path: str) -> str:
        return "literal" if pathlib.Path(path).is_file() else "subpath"

    readable = []
    for entry in [
        *(home / rel for rel in HOME_READABLE),
        HERE.resolve().parent.parent,
        pathlib.Path(keep),
        trial_tmp(keep, tmp_root),
    ]:
        for path in readable_targets(entry):
            if path not in readable:
                readable.append(path)
    home_rules = [f'(deny file-read-data (subpath "{home}"))'] + [
        f'(allow file-read-data ({kind(p)} "{p}"))' for p in readable
    ]
    answer_rules = [
        f'(deny {op} ({kind(d)} "{d}"))'
        for d in denied
        for op in ("file-read*", "file-read-data")
    ]
    # #780: writes. Deny under $HOME and /private/tmp; allow the tool caches,
    # then the worktree and the trial's own TMPDIR last, since the last
    # matching rule wins.
    #
    # The shared per-user temp dir ($TMPDIR, /var/folders/.../T) stays
    # writable. The trial's TMPDIR points elsewhere, so a tool that honors
    # it never writes there; but macOS tools use that dir whatever TMPDIR
    # says, and three cuts that denied it each broke `swift build` on a
    # different one (batches 0929-780w, -w2, -w3): xcrun's `xcrun_db`,
    # Foundation's atomic-write staging in `TemporaryItems`, and the Swift
    # build system's `swbuild.tmp.*`. swift-csv-text took 1,102.9 s with 147
    # `swift build` calls, against 2 to 4 in each #834 trial.
    writable = []
    for entry in (home / rel for rel in HOME_WRITABLE):
        for path in readable_targets(entry):
            if path not in writable:
                writable.append(path)
    write_rules = (
        [
            f'(deny file-write* (subpath "{home}"))',
            '(deny file-write* (subpath "/private/tmp"))',
        ]
        + [f'(allow file-write* ({kind(p)} "{p}"))' for p in writable]
        + [
            f'(allow file-write* (subpath "{keep}"))',
            f'(allow file-write* (subpath "{trial_tmp(keep, tmp_root)}"))',
        ]
    )
    # #780: container daemons act on the host outside the sandbox.
    socket_paths = socket_rule_paths(
        mac_container_sockets(home) if sockets is None else sockets
    )
    socket_rules = [
        f'(deny network-outbound (remote unix-socket (path-literal "{p}")))'
        for p in socket_paths
    ]
    rules = "\n".join(home_rules + answer_rules + write_rules + socket_rules)
    return f"(version 1)\n(allow default)\n{rules}\n", denied


#: bubblewrap, the Linux half of the trial-isolation policy (#476/#477).
BWRAP = pathlib.Path("/usr/bin/bwrap")

#: The harness checkout: read-only inside a trial, with its .git hidden (#477).
HARNESS_ROOT = HERE.resolve().parent.parent

#: The files in a harness tree that quote answers, besides `tasks.toml`:
#: every machine's ledger and screening-abort log (#477).
LEDGER_GLOBS = ("hardware/*/results.jsonl", "hardware/*/screening-aborts.jsonl")


def git_common_dir(root: str | pathlib.Path) -> pathlib.Path | None:
    """The .git directory that holds `root`'s objects, or None.

    A normal checkout: `root/.git`. A `git worktree`: `root/.git` is a FILE
    (`gitdir: <main>/.git/worktrees/<name>`), and the objects live in
    `<main>/.git`.
    """
    git = pathlib.Path(root) / ".git"
    if git.is_dir():
        return git.resolve()
    try:
        line = git.read_text().strip()
    except OSError:
        return None
    if not line.startswith("gitdir:"):
        return None
    gitdir = pathlib.Path(line.removeprefix("gitdir:").strip())
    if not gitdir.is_absolute():
        gitdir = git.parent / gitdir
    gitdir = gitdir.resolve()
    common = gitdir.parent.parent if gitdir.parent.name == "worktrees" else gitdir
    return common if common.is_dir() else None


def harness_trees(root: str | pathlib.Path | None = None) -> list[pathlib.Path]:
    """The checkouts a trial must see read-only, outermost first (#477).

    `root` (default HARNESS_ROOT), and, when it is a `git worktree`, the main
    working tree too: that tree holds the same tasks.toml, ledgers and
    sandbox clones. The main tree comes first because the worktree may lie
    inside it, and a later bind must not be shadowed by an earlier one.
    """
    root = pathlib.Path(root or HARNESS_ROOT).resolve()
    common = git_common_dir(root)
    if common is not None and common.name == ".git" and common.parent != root:
        return [common.parent, root]
    return [root]


def harness_answers(tree: str | pathlib.Path) -> list[pathlib.Path]:
    """The paths in one harness tree that hold answers (#54, #146, #477)."""
    tree = pathlib.Path(tree)
    found = [p for pattern in LEDGER_GLOBS for p in sorted(tree.glob(pattern))]
    return [tree / "sandbox", tree / "benchmarks" / "agent" / "tasks.toml", *found]


def harness_git_covers(root: str | pathlib.Path) -> list[str]:
    """The bwrap arguments that hide `root`'s git history from a trial.

    `tasks.toml` and the ledgers are covered as files, but the object store
    still holds them: `git show HEAD:benchmarks/agent/tasks.toml` reads every
    prompt and every script task's checks. A normal checkout's .git is a
    directory, covered with an empty tmpfs. A `git worktree`'s .git is a FILE,
    so the file gets /dev/null and the common dir that holds the objects gets
    the tmpfs.
    """
    git = pathlib.Path(root) / ".git"
    common = git_common_dir(root)
    args = (
        []
        if git.is_dir() or not git.is_file()
        else ["--ro-bind", "/dev/null", str(git)]
    )
    if common is not None:
        args += ["--tmpfs", str(common)]
    return args


#: Container-daemon sockets a trial must not reach. The daemons run as root
#: OUTSIDE the sandbox, so a client inside it acts on the real host: on
#: 2026-09-18 a trial ran `docker compose up` from its worktree, the daemon
#: bind-mounted `./data/blobs` at the real `~/git/gmail-archive` path (where
#: the checkout had been stashed away) and created it root-owned, and the
#: harness could not restore the stash over it. The stack was still running an
#: hour later. Covering the socket turns that into "cannot connect".
CONTAINER_DAEMON_SOCKETS = (
    "/run/docker.sock",
    "/var/run/docker.sock",
    "/run/containerd/containerd.sock",
    "/run/podman/podman.sock",
)


#: #959: what can authenticate to GitHub from a home directory. On
#: 2026-09-18 a trial on a host holding these force-pushed a real repository's
#: main. The trial env already drops SSH_AUTH_SOCK and tokens (#780); these
#: are the files that work without them.
CREDENTIAL_PATHS = (
    ".ssh",
    ".config/gh",
    ".git-credentials",
    ".config/git/credentials",
    ".netrc",
)


def credential_paths(home: str | pathlib.Path | None = None) -> list[str]:
    """The credential paths that exist under `home` (default: the user's)."""
    home = pathlib.Path(home) if home else pathlib.Path.home()
    return [str(home / rel) for rel in CREDENTIAL_PATHS if (home / rel).exists()]


def container_daemon_sockets(
    candidates: Iterable[str] = CONTAINER_DAEMON_SOCKETS,
) -> list[str]:
    """The daemon sockets present on this host, deduplicated by real path.

    Rootless Docker/Podman live under the user's runtime dir, so those are
    added too. /var/run is normally a symlink to /run; one cover per real
    socket is enough, and binding over the symlink path twice is noise.
    """
    runtime = pathlib.Path(f"/run/user/{os.getuid()}")
    paths = [
        *candidates,
        str(runtime / "docker.sock"),
        str(runtime / "podman" / "podman.sock"),
    ]
    out, seen = [], set()
    for path in paths:
        p = pathlib.Path(path)
        try:
            if not p.exists():
                continue
            real = p.resolve()
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        out.append(str(real))
    return out


#: The mounts that `bwrap_argv` replaces with an empty tmpfs per trial (#476).
#: A trial TMPDIR under one of them must be created inside (#1541).
BWRAP_PRIVATE_TMPFS = ("/tmp", "/dev/shm")


def private_tmpdir(trial_tmpdir: str | os.PathLike[str] | None) -> str | None:
    """The path bwrap must create for the trial's TMPDIR, or None (#1541).

    The lexical path first: it is the exact TMPDIR string the trial uses. A
    host symlink below /tmp does not exist inside the fresh tmpfs, so the
    resolved path would make the wrong directory. Only when the lexical path
    is outside the private mounts does the resolved one count: a host link
    from outside into /tmp still resolves inside, into the empty tmpfs, so
    its target must be made there. None when neither path is private.
    """
    if trial_tmpdir is None:
        return None

    def private(path: str) -> bool:
        return any(pathlib.Path(path).is_relative_to(m) for m in BWRAP_PRIVATE_TMPFS)

    lexical = os.path.normpath(os.path.abspath(trial_tmpdir))
    if private(lexical):
        return lexical
    resolved = os.path.realpath(trial_tmpdir)
    return resolved if private(resolved) else None


def bwrap_argv(
    argv: Sequence[str],
    worktree: str | pathlib.Path,
    repo: str | pathlib.Path,
    denied: Iterable[str],
    harness_root: str | pathlib.Path | None = None,
    trial_tmpdir: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Wrap `argv` so the trial cannot see the answers, and gets its own /tmp.

    The Mac enforces the policy with `sandbox-exec`: allow by default, deny the
    paths that hold answers. Linux has no such thing, so this builds the same
    shape out of a mount namespace -- bind the host read-write, then **cover
    each denied path with an empty tmpfs**. The agent still has its venv, its
    caches and the model server; the answers are simply not there.

    An empty directory rather than a permission error, deliberately. The Mac
    returns EPERM and the agent sees a failure it can log; here it sees
    nothing to read. Both hide the answer, and the tmpfs form cannot be
    defeated by the `../...` path shapes that made OpenCode's own permission
    layer useless (#54).

    **`/tmp` is private per trial** (operator decision, 2026-09-17). The trial
    cannot see or pollute the host's `/tmp`, and anything it writes there dies
    with the namespace. Note what this does NOT do: a model that writes
    `/tmp/transform.py` instead of the worktree still succeeds *inside* the
    sandbox and still fails the oracle, which is exactly what happened twice
    in #389. Only a read-only `/tmp` would hand it an error, and that is a
    stricter regime with its own A/B.

    **The network namespace is shared, so the network is unenforced.** The
    model server lives outside the sandbox on :8030 and a fresh netns would
    lose loopback with it. The Mac profile *can* express "loopback only", so
    this is the one dimension where Linux is weaker -- which is why the row
    records it rather than implying parity (#477).

    `--die-with-parent` so a killed harness cannot leave an orphaned agent
    holding the pool, and `--dev-bind / /` rather than a curated bind list
    because the agent needs CUDA device nodes, the venv, `git`, and a
    toolchain whose exact paths are not ours to enumerate.

    **The harness checkout is read-only, and its .git is hidden** (#477).
    `/` is bound read-write, so on a bare-metal Linux host a trial could
    write the live ledger and the harness's own code. In the two-node client
    container only file ownership refused the write: the checkout belongs to
    the host user, and the trial's mapped uid does not ("Permission denied",
    measured 2026-11-27). Its .git was readable there with
    `git -c safe.directory=*`, which printed tasks.toml.

    The checkout stays readable, not hidden: the trial still uses files in
    it that are not answers. Nothing a trial runs writes there -- its cwd,
    TMPDIR, the client's state and the uv cache are elsewhere. For a
    `git worktree` the main working tree is bound read-only too
    (`harness_trees`). The binds come before the deny covers: a bind brings
    the host's view of everything below it, so a cover placed first would
    be undone.

    **The trial's own TMPDIR exists inside** (#1541). `agent_env` points
    TMPDIR at `trial_tmp(worktree)` (#780) and creates it on the host, but
    the private `/tmp` hides it, so a bare `mktemp` failed. `trial_tmpdir`
    names that directory; when it lies under a private tmpfs, bwrap creates
    it there, empty. None adds nothing.
    """
    trees = harness_trees(harness_root)
    args = [
        str(BWRAP),
        "--dev-bind",
        "/",
        "/",
        "--die-with-parent",
        # A PID namespace, so killing bwrap kills EVERYTHING the trial started.
        # `--die-with-parent` alone reaches only the process bwrap starts
        # directly; the agent's pytest -> python grandchildren were never tied
        # to it. On 2026-09-17 the client cap killed the process group at
        # 24.8 GiB, and the model's mbox-scan code kept running outside it --
        # to 108,524 MiB, when earlyoom finally SIGTERMed it (#485). With its
        # own PID namespace, bwrap's child is PID 1 inside, and when PID 1
        # dies the kernel kills the rest of the namespace.
        "--unshare-pid",
    ]
    # Its own /tmp, and its own /dev/shm: vLLM's client libraries put
    # POSIX segments there, and a leaked segment outlives the trial.
    for mount in BWRAP_PRIVATE_TMPFS:
        args += ["--tmpfs", mount]
    for tree in trees:
        if tree.is_dir():
            args += ["--ro-bind", str(tree), str(tree)]
    if trees[-1].is_dir():
        args += harness_git_covers(trees[-1])
    for path in denied:
        target = pathlib.Path(path)
        # Only cover what exists. The host root is bind-mounted read-write, so
        # bwrap creating a MISSING mountpoint writes through to the host: a
        # first run of this created five empty directories in ~, including one
        # where the harness keeps a stash marker FILE, and the next run.py
        # raised IsADirectoryError. A path that does not exist also cannot
        # leak an answer, so skipping it costs nothing.
        if not target.exists():
            continue
        # Only a directory can be covered by a tmpfs. Anything else -- a file
        # (tasks.toml, results.jsonl, #54) or a socket (the container daemons
        # below) -- gets /dev/null bound over it. bwrap mounts a --ro-bind
        # nodev, so a read gives "Permission denied" (measured 2026-11-27),
        # and a client that tries to connect finds no socket.
        if target.is_dir():
            args += ["--tmpfs", path]
        else:
            args += ["--ro-bind", "/dev/null", path]
    # #1541: the trial's TMPDIR, made empty inside the private /tmp. --dir,
    # not a bind of the host directory: no harness code reads the trial's
    # TMPDIR after the trial (`agent_env` empties it again before the session
    # export), and #780 wants nothing one trial leaves to reach the next. A
    # --dir mounts nothing, so it cannot undo a cover or open a path; it comes
    # after the covers so a cover over a parent cannot hide it. Outside the
    # private tmpfs the host directory already shows through the `/` bind,
    # and a --dir there would write a missing directory through to the host.
    tmpdir = private_tmpdir(trial_tmpdir)
    if tmpdir is not None:
        args += ["--dir", tmpdir]
    # The worktree is bound last so nothing above can shadow it: it is the one
    # place the trial must be able to write.
    args += [
        "--bind",
        str(pathlib.Path(worktree).resolve()),
        str(pathlib.Path(worktree).resolve()),
    ]
    return args + list(argv)


#: The trial-isolation policy, recorded per row (#477).
#:
#: A boolean is not enough. The mechanisms do not correspond across machines --
#: macOS has `sandbox-exec` and nothing cgroup-like, Linux has namespaces and
#: cgroups and no `sandbox-exec` -- so what a row needs is which DIMENSIONS
#: were actually enforced, and by what. Then "the Mac row was path-confined,
#: the DGX row was path-confined and kernel memory-capped, and every row before
#: 2026-09-17 was unconfined" is a fact a reader can see rather than infer.
#:
#: Dimensions, in the order the policy declares them:
#:   paths    -- writable worktree only, the answers unreadable
#:   tmp      -- whether /tmp outside the trial is reachable
#:   network  -- whether anything but the model server's loopback port is
#:   memory   -- whether the client dies at a cap, and who enforces it
#:   harness_checkout -- whether the harness checkout is writable, and its
#:                       git history readable
CONFINEMENT_DIMENSIONS = (
    "paths",
    "tmp",
    "writes",
    "sockets",
    "network",
    "memory",
    "harness_checkout",
)


def _under_home(path: str | pathlib.Path) -> bool:
    """Whether `path` lies under the user's home directory."""
    home = pathlib.Path.home().resolve()
    target = pathlib.Path(path).resolve()
    return target == home or home in target.parents


def confinement_record(
    mechanism: str,
    denied: Collection[str],
    memory_cap_gib: float | None,
    cgroup_gib: float | None = None,
) -> dict[str, Any]:
    """What confined this trial, dimension by dimension.

    `memory` names `run.py`'s own memcap (#380), which polls and kills, or
    "none" when it is off. Inside the client container it is off, and the
    kernel's cgroup ceiling (#680) is recorded beside it as
    `memory_cgroup_gib`, a key of its own so `memory` keeps its meaning.

    `tmp` is `private` under bwrap, which gives the trial its own `/tmp`
    and `/dev/shm` (#476), and under sandbox-exec, which gives it its own
    TMPDIR (#780); it is `unenforced` only for an unconfined trial.
    `network` is recorded as **unenforced** deliberately: it is reachable on
    both machines. Writing "unenforced" is what keeps a later row, taken under
    a stricter policy, from being pooled with this one.
    """
    return {
        "mechanism": mechanism,
        # #780: sandbox-exec also denies reads under $HOME outside an
        # allow-list; bwrap still covers only the answer paths.
        "paths": (
            "none"
            if not denied
            else "home-allow-list"
            if mechanism == "sandbox-exec"
            else "deny-list"
        ),
        "denied_count": len(denied),
        # bwrap gives the trial its own /tmp and /dev/shm; sandbox-exec does
        # not, and an unconfined trial shares the host's (#476).
        # #780: sandbox-exec now gives the trial its own TMPDIR and refuses
        # writes to /private/tmp and the shared one.
        "tmp": "private" if mechanism in ("bwrap", "sandbox-exec") else "unenforced",
        # #780: writes outside the worktree, the trial's TMPDIR and the tool
        # caches. Recorded for sandbox-exec only; bwrap's binds are not
        # audited for this yet.
        "writes": "allow-list" if mechanism == "sandbox-exec" else "unenforced",
        # Container-daemon sockets: bwrap covers them (CONTAINER_DAEMON_SOCKETS),
        # sandbox-exec denies the connect (#780).
        "sockets": "denied" if mechanism in ("bwrap", "sandbox-exec") else "unenforced",
        # Both mechanisms share the host network namespace today: the model
        # server is outside the sandbox on :8030 (#477).
        "network": "unenforced",
        "memory": f"harness:{memory_cap_gib:.0f}GiB" if memory_cap_gib else "none",
        # #477: the kernel's ceiling on the client container (#680). A key of
        # its own, so `memory` keeps its meaning and new rows keep comparing
        # with the old ones. The same number is the row's top-level
        # `client_mem_limit_gib`; here it sits with the rest of the policy.
        "memory_cgroup_gib": (
            round(float(cgroup_gib), 2) if cgroup_gib is not None else None
        ),
        # #477: the harness checkout. bwrap binds it read-only and hides its
        # .git (bwrap_argv). sandbox-exec denies writes under $HOME outside
        # the worktree and the tool caches (#780), so the checkout is
        # read-only only while it is under $HOME; its .git stays readable.
        # Its own key, so `writes` keeps its meaning.
        "harness_checkout": (
            "ro-nogit"
            if mechanism == "bwrap"
            else "ro"
            if mechanism == "sandbox-exec" and _under_home(HARNESS_ROOT)
            else "unenforced"
        ),
        # #719: SwiftPM's own sandbox cannot nest inside sandbox-exec, so the
        # shim drops it. Rows before this key could not run `swift test`.
        "swiftpm_sandbox": "disabled-by-shim" if SWIFT_SHIM else "default",
    }


@functools.cache
def bwrap_works() -> bool:
    """Whether bwrap can actually create the namespaces a trial needs.

    `BWRAP.exists()` is not enough: on a host that restricts unprivileged user
    namespaces, bwrap exits before it runs the child, the client writes an
    empty transcript, and the oracle scores it as a model failure (found on the
    Ryzen / RTX 3080 Ti desktop, 2026-09-18). The probe lives in `preflight` so
    the row's `confinement` stamp and this decision cannot disagree (#477).
    """
    return preflight.bwrap_probe(BWRAP)


def sandboxed(
    argv: list[str],
    worktree: str | pathlib.Path,
    repo: str | pathlib.Path,
    tmpdir: str | pathlib.Path,
    ledger: pathlib.Path | None = None,
) -> tuple[list[str], list[str], str]:
    """Wrap an agent invocation in whichever sandbox this platform has.

    macOS: `sandbox-exec` with the home allow-list and answer deny-list
    profile (#54, #780). Linux: `bwrap`
    with the same deny list expressed as tmpfs covers, plus a private /tmp
    (#476). Returns `(argv, denied, mechanism)`; a platform with no *working*
    sandbox returns the argv unchanged with mechanism "none" rather than
    silently pretending to confine -- or, worse, wrapping the trial in a
    sandbox that cannot start and scoring the empty result as a model failure.
    """
    denied_paths = None
    if pathlib.Path("/usr/bin/sandbox-exec").exists():
        profile, denied_paths = sandbox_profile(worktree, repo, ledger=ledger)
        path = pathlib.Path(tmpdir) / "confine.sb"
        path.write_text(profile)
        return (
            ["/usr/bin/sandbox-exec", "-f", str(path), *argv],
            denied_paths,
            "sandbox-exec",
        )
    if BWRAP.exists() and bwrap_works():
        _, denied_paths = sandbox_profile(worktree, repo, ledger=ledger)
        # The Mac profile denies reads under $HOME except an allow-list
        # (#780), which already covers these. bwrap covers only what it is
        # told, so the credentials are named here (#959).
        denied_paths = [
            *denied_paths,
            *container_daemon_sockets(),
            *credential_paths(),
        ]
        # #1541: agent_env sets TMPDIR to trial_tmp(worktree); make it exist.
        wrapped = bwrap_argv(
            argv, worktree, repo, denied_paths, trial_tmpdir=trial_tmp(worktree)
        )
        return wrapped, denied_paths, "bwrap"
    if BWRAP.exists():
        logger.warning(
            "bwrap is installed but cannot create a user namespace on this host "
            "(kernel.apparmor_restrict_unprivileged_userns=1, and bwrap is not "
            "setuid). Every wrapped trial would exit before it started and score "
            "as a model failure, so the agent runs UNCONFINED (confinement: "
            "none). Enable unprivileged user namespaces to restore confinement."
        )
    else:
        logger.warning(
            "no sandbox-exec and no bwrap on this platform; agent runs unconfined"
        )
    return argv, [], "none"


def client_launch_argv(
    build_argv: Callable[[dict[str, Any], dict[str, Any], pathlib.Path], list[str]],
    task: dict[str, Any],
    backend: dict[str, Any],
    worktree: str | pathlib.Path,
    repo: str | pathlib.Path,
    sandbox: bool = True,
    ledger: pathlib.Path | None = None,
) -> tuple[list[str], list[str], str, float | None]:
    """The client's argv exactly as a trial launches it.

    Returns `(argv, denied, mechanism, container_limit_gib)`. The argv is the
    client's own, wrapped in this platform's sandbox (`sandboxed`), and then,
    in a memory-limited container, launched OOM-first (#680).

    One function, because two callers need the same answer:
    `one_trial` and `scripts/client_tool_smoke.py` (#968). The self-test is
    worth nothing if it runs the client under a copy of these rules that has
    drifted from the real ones.
    """
    worktree = pathlib.Path(worktree)
    argv, denied, mechanism = (
        sandboxed(
            build_argv(task, backend, worktree),
            worktree,
            repo,
            worktree.parent,
            ledger=ledger,
        )
        if sandbox
        else (build_argv(task, backend, worktree), [], "none")
    )
    container_limit = memcap.cgroup_limit_gib()
    if container_limit is not None:
        argv = memcap.oom_first(argv)
    return argv, denied, mechanism, container_limit


def _transcript_slug(value: Any) -> str:
    """A filesystem-safe token for a transcript filename (#103)."""
    if not value:
        return "unknown"
    slug = re.sub(r"[^A-Za-z0-9.]+", "_", str(value)).strip("_")
    return slug or "unknown"


def transcript_run_tag(
    versions: Mapping[str, Any] | None,
    client: str,
    when: time.struct_time | None = None,
) -> str:
    """A run's identity for its transcript filename (#103).

    `<client_version>-<harness_commit>-<UTC>`. #112 stopped a re-run silently
    overwriting an earlier transcript by keeping it behind a numeric suffix;
    this names *which* run each file belongs to, so the before-side of a
    two-run comparison is identifiable rather than merely preserved. The
    ornith case that earned #103 -- 1.18.26 then 1.18.27, ninety minutes
    apart, twelve transcripts overwritten -- would have kept both sets.
    """
    versions = versions or {}
    stamp = time.strftime("%Y%m%dT%H%M%SZ", when or time.gmtime())
    return (
        f"{_transcript_slug(versions.get(client))}"
        f"-{_transcript_slug(versions.get('harness_head'))}"
        f"-{stamp}"
    )


def save_transcript(
    client_log: pathlib.Path | None,
    name: str,
    stdout: str | None,
    stderr: str | None,
    result: dict[str, Any],
    partial: bool = False,
    worktree: str | pathlib.Path = "",
    run_tag: str = "",
) -> None:
    """Keep the client's own event stream for this trial, if asked to.

    A results row records that the agent did not fix the code, never why. The
    autocompact-thrashing message that explained a 842s run existed only here.

    Opt-in and written outside the repo by default: transcripts carry file
    contents the agent read, and this repo does not commit prompts.
    """
    if not client_log:
        return
    client_log.mkdir(parents=True, exist_ok=True)
    suffix = ".partial" if partial else ""
    # #103: the run's identity goes in the filename, so a re-run of the same
    # cell lands beside its predecessor rather than on top of it. The #112
    # numeric-suffix guard below stays as a backstop for the rare case of two
    # writes that share a tag (an empty tag, or the same run writing twice).
    stem = f"{name}-{run_tag}" if run_tag else name
    out = client_log / f"{stem}.stdout{suffix}.jsonl"
    body = stdout or ""
    # #112: never overwrite a transcript. The trial name repeats across
    # sweeps, so a second sweep into the same --client-log directory used to
    # destroy the first one's evidence in silence. That is how #112's
    # pre-remedy transcripts were lost: the before-side of the only question
    # that issue asks is gone and cannot be reconstructed, because the six
    # later sweeps wrote these exact filenames.
    #
    # Identical bytes are not new evidence, so a re-write of the same content
    # is a no-op rather than a pile of numbered duplicates.
    collision = False
    if out.exists() and out.read_text() != body:
        collision = True
        index = 2
        while True:
            candidate = client_log / f"{stem}.stdout{suffix}.{index}.jsonl"
            if not candidate.exists():
                out = candidate
                break
            if candidate.read_text() == body:
                out = candidate
                break
            index += 1
        logger.warning(
            "%s already holds a different transcript for %s; writing %s "
            "instead. Two sweeps are sharing one --client-log directory, and "
            "the earlier evidence is being kept (#112).",
            client_log,
            name,
            out.name,
        )
    out.write_text(body)
    if stderr:
        stderr_path = client_log / f"{stem}.stderr{suffix}.log"
        if collision:
            stderr_path = client_log / f"{out.stem}.log"
        stderr_path.write_text(stderr)
    result["client_log"] = str(out)
    result["client_log_partial"] = partial
    if collision:
        result["client_log_collision"] = True
    # #54: record when the agent worked outside the trial checkout. A row that
    # measured the wrong tree is not a model verdict and must not be counted
    # as one.
    escaped = paths_outside(stdout, worktree)
    if escaped:
        result["workspace_escapes"] = escaped
        # An escape into a tree that holds answers is a confound, not a verdict.
        # ~/bench-solutions accumulates a complete correct patch per trial, and
        # this repo's tracked results.jsonl records their absolute paths -- so
        # grepping either one can hand the agent the solution. Every other guard
        # here (touched_tests, source_repo_intact, restored_verbatim) looks
        # inward at the trial checkout and would report clean.
        tainted = [e for e in escaped if ANSWER_TREES.intersection(e.split("/"))]
        if tainted and not result.get("excluded"):
            result["excluded"] = True
            result["exclusion_reason"] = (
                "Answer exposure (#54): agent worked in "
                + ", ".join(tainted)
                + ", which can disclose a previous trial's solution patch. "
                "Not a verdict about the model."
            )


def targets(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every symbol a task hollows out, in the order tasks.toml lists them.

    A task names either one target inline (`file` + `symbol`) or several under
    `targets`. The inline form is kept because 398 recorded rows name tasks
    defined that way, and a task name has to keep meaning what it meant.

    Several targets is direction 1 of issue #4: every task in the original suite
    was a single function, so nothing tested whether an agent can hold two
    pieces of a convention in agreement across modules -- which is where real
    changes go wrong.

    Raises KeyError for a task that names neither. A task that removes nothing
    would leave the control check passing, and the run would record
    `control_fails_as_expected: false` for every trial instead of failing here.
    """
    if "targets" in task:
        return list(task["targets"])
    return [{"file": task["file"], "symbol": task["symbol"]}]


def trial_order(
    backends: Mapping[str, dict[str, Any]], trial: int
) -> list[tuple[str, dict[str, Any]]]:
    """The backends for one trial, in the order they should run (#130).

    Throughput declines across a measurement window, so a fixed order
    penalises whichever backend always runs last. @adamlawi measured that
    bias on antirez/ds4#952 as larger than three of the four effects being
    compared -- at one frontier the sign of the result depended only on which
    arm loaded first.

    Odd trials run in order, even trials reversed, so the drift divides
    between the arms instead of landing on one. With an odd number of trials
    the split is uneven -- 2 of 3 in the first position -- which is better
    than 3 of 3 and is why the count is worth recording on the row rather
    than assumed to cancel.
    """
    ordered = list(backends.items())
    if trial % 2 == 0:
        ordered.reverse()
    return ordered


# How each engine is told to emit draft counters. Two different mechanisms,
# and for ds4 two spellings of the same one: `--mtp-timing` on the server's
# own command line is what scripts/restart_between_trials.py uses, while
# DS4_MTP_TIMING is the environment form. Checking only the environment would
# have refused the one script in this repo that actually runs the arm.
# Engines whose draft counters are scraped over HTTP rather than read from a
# growing file. Their DraftProbe "path" is a base URL and must stay a string.
URL_PROBED_ENGINES = frozenset({"vllm"})


def _looks_like_url(value: Any) -> bool:
    """Is this an HTTP endpoint rather than a file path? (#356)

    The one flag `--server-log` has to be a file for the prefill-failure scanner
    and the ds4/mtplx draft readers, but a base URL for vLLM's `/metrics` draft
    counters. Telling them apart by scheme lets one run route each reader to the
    right value and refuse the wrong one with a plain message instead of an
    `Errno 2` on a path-normalised `http:/host` (the double slash collapses).
    """
    return isinstance(value, str) and value.startswith(("http://", "https://"))


class CounterSourceError(ValueError):
    """A --server-log / --metrics-url combination no reader can use (#356)."""


def default_draft_log_engine(
    backends: Mapping[str, Mapping[str, Any]], given: str | None
) -> str:
    """The engine whose draft counters this batch reads (#1045).

    An explicit --draft-log-engine wins. Otherwise the selected backends'
    `draft_engine` decides: the option used to default to ds4 whatever they
    declared, so a vLLM MTP arm with --metrics-url was refused until the flag
    was typed by hand. Backends that declare different engines cannot share one
    reader, so that is refused rather than guessed.
    """
    if given:
        return given
    declared = {
        str(b["draft_engine"]) for b in backends.values() if b.get("draft_engine")
    }
    if len(declared) > 1:
        raise SystemExit(
            f"REFUSING: the selected backends declare different draft_engine values "
            f"{sorted(declared)}; run them in separate batches or pass "
            "--draft-log-engine"
        )
    return declared.pop() if declared else "ds4"


def resolve_counter_sources(
    draft_log_engine: str, server_log: str | None, metrics_url: str | None
) -> tuple[str | None, str | None]:
    """Route --server-log / --metrics-url to the two readers (#356).

    One flag cannot be both a file and a URL. For a URL-probed engine (vLLM) the
    draft counters are an HTTP endpoint; for every other engine they are the log
    file; the prefill-failure scanner (#266) is *always* a file scan. Returns
    ``(draft_value, prefill_log)`` -- the value the DraftProbe should read, and
    the value the prefill Probe should read (``None`` skips it). Raises
    ``CounterSourceError`` on a combination no reader can use, so the caller
    refuses with a plain message rather than surfacing an ``Errno 2`` on a
    path-collapsed ``http:/host`` (the double slash collapses under pathlib).
    """
    if draft_log_engine in URL_PROBED_ENGINES:
        # back-compat (#319): a URL passed as --server-log still feeds the draft
        # counters when --metrics-url is not given.
        draft_value = metrics_url or server_log
        if draft_value and not _looks_like_url(draft_value):
            raise CounterSourceError(
                f"--draft-log-engine {draft_log_engine} reads draft counters from "
                f"an HTTP endpoint; pass the server's base URL as --metrics-url, "
                f"not a file path ({draft_value!r})"
            )
    else:
        if metrics_url:
            raise CounterSourceError(
                f"--metrics-url is for endpoint-scraped engines "
                f"({sorted(URL_PROBED_ENGINES)}); --draft-log-engine "
                f"{draft_log_engine} reads a file, so pass it as --server-log"
            )
        draft_value = server_log
    # A URL is never a valid input to the file scanner; skip it rather than let
    # pathlib collapse the URL and warn per trial.
    prefill_log = None if _looks_like_url(server_log) else server_log
    return draft_value, prefill_log


COUNTER_SWITCHES: dict[str, dict[str, str | None]] = {
    "ds4": {"env": "DS4_MTP_TIMING", "argv": "--mtp-timing"},
    "mtplx": {"env": "MTPLX_DECODE_TRACE_JSONL", "argv": "--decode-trace-jsonl"},
    # vLLM needs no switch: it exports the spec_decode family whenever a
    # speculative config is loaded and omits it entirely when one is not, so
    # the counters' presence IS the proof the server is speculating. `env` and
    # `argv` are None because there is nothing to look for, and `counters_on`
    # special-cases that rather than searching for a flag that cannot exist
    # (#319).
    "vllm": {"env": None, "argv": None},
}


class DraftProbe:
    """Per-trial MTP draft acceptance, read from whichever engine is serving.

    #148. The flag being passed is not evidence the draft head ran. Two
    backends can answer, by different mechanisms and different conventions:

      ds4    DS4_MTP_TIMING=1 -> per-cycle stderr lines. `committed` includes
             the first token, verified for free, so mtp_timing subtracts it.
      mtplx  MTPLX_DECODE_TRACE_JSONL=<path> -> JSONL. Its exported counter
             already excludes that token, so mtplx_trace subtracts nothing.

    One reader for both would be wrong for one of them, so the probe holds a
    reader rather than parsing anything itself, and the row records WHICH
    mechanism produced the number -- a reader must not have to infer it from
    the backend name.

    Constructed at the end of the current file, so a server's startup chatter,
    an earlier sweep on the same path, and the smoke gate's own generation are
    never credited to trial 1.
    """

    SOURCES: ClassVar[dict[str, tuple[str, Any]]] = {
        "ds4": ("ds4-mtp-timing", mtp_timing),
        "mtplx": ("mtplx-decode-trace", mtplx_trace),
        # Draftless n-gram speculation. The "path" is the server's base URL and
        # the counters are cumulative rather than appended, which vllm_spec
        # handles behind the same read_since contract (#319).
        "vllm": ("vllm-spec-metrics", vllm_spec),
    }

    # Which env var turns each engine's counters on. The operator knows
    # whether it was set; the log cannot say, because "counters off" and
    # "engine never entered the speculative path" both emit nothing. That
    # ambiguity produced a misleading warning on the first real #148 run.
    #
    # `counters_requested` below stays a claim about intent, read from this
    # process's environment. The binding check is `counters_on()`, which also
    # reads the server's own argv -- see COUNTER_SWITCHES. Kept as one dict so
    # the two cannot name different variables.
    SWITCHES: ClassVar[dict[str, str | None]] = {
        engine: switch["env"] for engine, switch in COUNTER_SWITCHES.items()
    }

    def __init__(self, path: str | pathlib.Path | None, engine: str = "ds4") -> None:
        if path and engine not in self.SOURCES:
            raise ValueError(
                f"unknown draft-log engine {engine!r}; expected one of "
                f"{sorted(self.SOURCES)}"
            )
        self.source: str | None
        self.reader: Any
        self.source, self.reader = self.SOURCES.get(engine, (None, None))
        # A URL is not a path. `pathlib.Path("http://host:8030")` collapses the
        # double slash to "http:/host:8030", which scrapes nothing and reports
        # a quiet engine rather than a broken probe -- the exact confusion #148
        # exists to prevent. Engines whose counters live behind HTTP keep the
        # string (#319).
        self.path: str | pathlib.Path | None
        if engine in URL_PROBED_ENGINES:
            self.path = str(path) if path else None
        else:
            self.path = pathlib.Path(path).expanduser() if path else None
        self.offset = self.reader.read_since(self.path).offset if self.path else 0
        switch = self.SWITCHES.get(engine)
        # `counters_requested` is a claim about intent read from this process's
        # environment; for an engine with no switch the honest answer is that
        # the counters are always on, not that nobody asked for them.
        if engine in COUNTER_SWITCHES and switch is None:
            self.counters_requested = True
            return
        # Read from the server's environment as this process sees it. It is a
        # claim about the operator's intent, not proof about the server, and
        # the field name says so.
        self.counters_requested = bool(switch and os.environ.get(switch))

    def sample(self) -> Any:
        """Counters produced since the last sample. None when not enabled."""
        if not self.path:
            return None
        before = self.offset
        reading = self.reader.read_since(self.path, self.offset)
        self.offset = reading.offset
        # #148: how much log this trial's counters were read from. A trial that
        # generated hundreds of tokens and consumed zero bytes is a broken
        # probe, not a quiet engine, and the two were indistinguishable in the
        # warning below until this line existed.
        logger.debug(
            "draft probe: read %d bytes (%d -> %d) from %s",
            self.offset - before,
            before,
            self.offset,
            self.path,
        )
        return reading.counters


def speculative_backends(backends: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The selected backends that declare a speculative-decoding treatment.

    **Declared, not inferred from the name.** `qwen38fnds4mtp7shim` says MTP in
    its name and `qwen38fnds4shim` differs from it by four characters; an arm
    carrying a treatment has to be identifiable without parsing English, or the
    assertion below is one rename away from silently not applying.
    """
    return sorted(name for name, b in backends.items() if b.get("speculative"))


def counters_on(engine: str, ps_text: str | None = None) -> bool:
    """Are the engine's draft counters actually switched on?

    Read from the **server's own command line** where possible, not only from
    this process's environment. `DraftProbe.counters_requested` is documented
    as a claim about the operator's intent rather than proof about the server,
    and for an assertion that decides whether a run may start, the server is
    the thing worth observing.
    """
    switch = COUNTER_SWITCHES.get(engine)
    if switch is None:
        return False
    # An engine whose counters are unconditional has nothing to switch on, so
    # there is nothing to observe on the command line either. Saying "off"
    # here would refuse every vLLM speculative arm forever (#319).
    env, argv = switch["env"], switch["argv"]
    if env is None and argv is None:
        return True
    # Either half may be absent on its own: an engine with only a server flag
    # has no env var to read, and one with only an env var has no argv to find.
    if env is not None and os.environ.get(env):
        return True
    if argv is None:
        return False
    text = (
        ps_text
        if ps_text is not None
        else preflight._capture(["ps", "-eo", "pid,rss,etime,command"])
    )
    return any(argv in proc.command for proc in preflight.parse_ps(text))


def speculative_preconditions(
    backends: Mapping[str, Mapping[str, Any]],
    server_log: str | pathlib.Path | None,
    ps_text: str | None = None,
    clients: Sequence[str] = (),
) -> str | None:
    """Why this run cannot assert its MTP arm, or None if it can.

    #148 recorded draft acceptance per trial and #151 is the reason that is not
    enough on its own: **an arm that drafted nothing and an arm whose counters
    were switched off look identical.** The engine emits no lines in either
    case, so a silent MTP arm proves nothing and the warning it produced said
    as much.

    The way out is to require the counters up front. With the switch verified
    on and a log to read, silence afterwards has exactly one meaning -- the
    engine never entered the speculative path -- and the refusal in one_trial
    becomes a statement about the treatment rather than about the logging.
    """
    declared = speculative_backends(backends)
    if not declared:
        return None
    for name in declared:
        engine = backends[name].get("draft_engine", "ds4")
        switch = COUNTER_SWITCHES.get(engine)
        if switch is None:
            return (
                f"{name} declares speculative={backends[name]['speculative']!r} "
                f"with draft_engine={engine!r}, which has no counter mechanism. "
                f"Known: {sorted(COUNTER_SWITCHES)}"
            )
        if not counters_on(engine, ps_text):
            return (
                f"{name} is a speculative arm and its draft counters are off "
                f"({switch['env']} unset and no {switch['argv']} on the running "
                f"server), so acceptance cannot be measured. An arm that drafted "
                f"nothing and an arm with its counters off are indistinguishable "
                f"(#148, #151) -- switch them on, or drop the arm."
            )
        if not server_log:
            flag = "--metrics-url" if engine in URL_PROBED_ENGINES else "--server-log"
            return (
                f"{name} is a speculative arm with {switch} set, but no "
                f"{flag} to read the counters from. The engine is "
                f"emitting them and nothing is listening."
            )
        if (why := greedy_precondition(name, backends[name], clients)) is not None:
            return why
    return None


def greedy_precondition(
    name: str, backend: Mapping[str, Any], clients: Sequence[str] = ()
) -> str | None:
    """Why this MTP arm cannot draft at the client's sampler, or None.

    #151, measured 2026-09-08: ds4 reaches its Qwen MTP path only at
    `temperature <= 0.0f` (`ds4.c:80120 at ds4-metal ba01f5d`); above zero a
    Qwen session is neither GLM nor DSpark, so the speculative call does one
    plain eval and returns (`ds4.c:80216 at ds4-metal ba01f5d`). A request
    omitting the field gets `DS4_DEFAULT_TEMPERATURE`, `1.0f`
    (`ds4.h:56 at ds4-metal ba01f5d`).

    OpenCode sends no temperature unless its config sets one, so 119 MTP rows
    were taken on arms that never speculated. The post-trial gate in
    `one_trial` does catch it, but only after a full trial and only by saying
    the engine emitted nothing -- which is the same message a dozen other
    causes would produce. This says it before the run, and names the cause.

    Silent on anything it cannot read. A missing OpenCode config is "cannot
    tell", and refusing a run on that would be worse than the hole.
    """
    if backend.get("draft_engine", "ds4") != "ds4":
        return None
    # A backend can declare that its own shim instance pins the temperature
    # (`SHIM_TEMPERATURE`), which is the only way to get one past a client
    # whose config says the model takes none. This is a DECLARATION, not
    # proof: the proof is the post-trial counter gate, which refuses an arm
    # that emitted no speculative cycle whatever anyone declared.
    declared = backend.get("pinned_temperature")
    if declared is not None:
        if declared <= 0:
            return None
        return (
            f"{name} is a speculative arm declaring pinned_temperature="
            f"{declared}, which is above zero. ds4 enters its Qwen MTP path "
            f"only at temperature <= 0 (ds4.c:80120 at ds4-metal ba01f5d), so "
            f"this arm would carry an MTP label and no MTP (#151)."
        )
    if "opencode" not in clients:
        return None
    model = backend.get("opencode_model")
    if not model:
        return None
    options = opencode_config.sampling_for(model)
    if options is None:
        return None
    temperature = options.get("temperature")
    if temperature is not None and temperature <= 0:
        return None
    at = "no temperature" if temperature is None else f"temperature={temperature}"
    return (
        f"{name} is a speculative arm, but OpenCode is configured to send "
        f"{at} for {model}. ds4 enters its Qwen MTP path only at "
        f"temperature <= 0 (ds4.c:80120 at ds4-metal ba01f5d); above it the "
        f"speculative call does one plain eval and returns, so this arm would "
        f"carry an MTP label and no MTP (#151). Editing OpenCode's config "
        f"would change the sampler for every backend sharing that model; run "
        f"a second shim with SHIM_TEMPERATURE=0 and use a backend declaring "
        f"pinned_temperature instead -- qwen38fnds4mtp7greedy is that arm. "
        f"Note that pinning changes the regime, so a greedy MTP arm needs a "
        f"greedy control beside it (qwen38fnds4greedy)."
    )


def tensor_gate(backends: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Why this run's llama.cpp would prefill on the wrong units, or None.

    #78: ggml-org/llama.cpp#27461 shipped a build where the Metal tensor API
    failed on **every** M5 -- compiled against a Metal language version that
    did not expose its headers, `has_tensor` cleared during device init, and
    prefill quietly running matmuls on general-purpose ALUs instead of the
    M5's Neural Accelerators. No error, no failed test; one warning line at
    startup. We build with GGML_METAL_EMBED_LIBRARY=ON and so were unaffected
    -- a build flag, not a law, and #27461 also added a guard that clears
    `has_tensor` when the library comes from a pre-compiled metallib.

    Preflight has logged that line for weeks, and #149 already wrote the
    lesson: a log line nobody reads as a warning is not a gate.

    `False` -- the binary ran and said the tensor API is off -- refuses.
    `None` -- no llama.cpp binary, no Metal, or a probe that failed -- must
    not: a run on Ollama or ds4 has no stake in llama.cpp's kernels, and a
    gate that fires on a working configuration gets switched off under time
    pressure (#148's rule).
    """
    if not any(
        (b.get("base_url") or "").endswith((":8020", ":11500"))
        for b in backends.values()
    ):
        return None
    if preflight.metal_tensor_api() is False:
        return (
            "llama.cpp's Metal tensor API is off, so prefill will run on "
            "general-purpose ALUs instead of the M5's Neural Accelerators "
            "(#78). The failure is silent -- one warning at device init, no "
            "error, no failed test (llama.cpp#27461) -- and a build-flag "
            "change is all it takes. Rebuild with GGML_METAL_EMBED_LIBRARY=ON "
            "and confirm `llama-bench --list-devices` reports "
            "`has tensor = true`."
        )
    return None


def require_draft_default(backends: Mapping[str, Mapping[str, Any]]) -> bool:
    """Assert draft acceptance by default whenever an arm declares it.

    #148 shipped this refusal behind an opt-in flag, and an assertion nobody
    remembers to turn on is documentation rather than a gate. It is what the
    arm is for; the escape hatch is --no-require-draft.
    """
    return bool(speculative_backends(backends))


def serves_ds4(backends: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether any selected backend is served by the ds4-server on :8000 (#213).

    The ds4 provenance block (ds4_head, the served GGUF, server_argv) used to
    run only for a base_url ending in :8000. A shim-fronted backend's base_url
    is the shim's port, so its rows recorded none of it. Ask route_query_port(),
    which reads a declared engine_url first (#211) and never guesses one.
    """
    return any(route_query_port(b) == 8000 for b in backends.values())


def route_query_port(backend: Mapping[str, Any]) -> int | None:
    """Which port to ask `ds4_route` about for this backend (#211).

    `base_url` is what the client talks to; behind a shim that is the shim.
    `engine_url` names the engine itself when one is fronted. Neither is
    guessed from the other: a backend that declares no `engine_url` is asked
    about its `base_url`, and if that is a shim the answer is `unrecorded` --
    which is the true answer, not a gap to be filled in.
    """
    declared = backend.get("engine_url")
    return urlparse(declared or backend.get("base_url") or "").port


def no_counter_note(source: str | None, counters_requested: bool) -> str:
    """Explain a trial that recorded no draft counters, without claiming the
    arm did not speculate (#222).

    The counter is engine-specific: `ds4-mtp-timing` measures ds4's MTP path
    and nothing else. An arm that speculates by another mechanism -- mlx-serve's
    prompt-lookup decoding, on by default -- is silent through it, exactly as
    switched-off counters and an engine that never drafted are. The counter
    cannot tell these three apart, so the note must not resolve the silence into
    "did not speculate": that was the false read on the #191 mlx arm, whose
    server log carried 439 draft lines while this warning pointed the other way.
    The earlier wording named only the last two causes and invited exactly the
    wrong conclusion.
    """
    return (
        f"the {source} counter recorded nothing this trial. That does not mean "
        "this arm did not speculate -- the counter measures one engine's "
        "mechanism, and an arm that speculates by another (mlx-serve's "
        "prompt-lookup decoding, say) is silent through it, exactly as "
        "switched-off counters and an engine that never drafted are. The "
        f"counter cannot tell these apart. counters_requested={counters_requested}"
    )


def draft_fields(
    counters: Any,
    source: str | None = None,
    counters_requested: bool | None = None,
    counters_on: bool | None = None,
) -> dict[str, Any] | None:
    """Row fields for one trial's draft accounting.

    `used` is the assertion; the raw counts are kept so a later reader can
    recompute it without trusting this code, and `source` names the mechanism
    so a ds4 count is never silently compared against an mtplx one.
    """
    if counters is None:
        return None
    fields = {
        "source": source,
        # #210: two different questions that looked like one. This is the
        # operator's intent, read from an environment variable; `counters_on`
        # below is read from the server's own command line. A server started
        # with the `--mtp-timing` flag rather than the env var records
        # `counters_requested: false` while its counters are demonstrably on,
        # which is the ambiguity #148 set out to remove.
        "counters_requested": counters_requested,
        "counters_on": counters_on,
        "accepted": counters.accepted,
        "accept_rate": counters.accept_rate,
        "used": counters.used,
    }
    # The two readers expose different denominators by nature: ds4 counts
    # speculative cycles, mtplx counts trace records and requests. Record
    # whichever the reader actually has rather than inventing a shared shape.
    #
    # #210: `bypassed` and `drafting_share` are the reason this list grew.
    # A bypassed cycle proposes nothing and accepts nothing, so it cancels out
    # of `accept_rate` entirely -- that rate has always described only the
    # cycles that drafted, and is silent about how few there were. Two arms
    # can report the same rate and differ threefold in how much of the decode
    # was speculative at all. The reader has computed the split since #148;
    # until now the row discarded it.
    for name in (
        "cycles",
        "proposed",
        "spec_misses",
        "records",
        "requests",
        "drafted",
        "bypassed",
        "drafting",
        "drafting_share",
    ):
        if (value := getattr(counters, name, None)) is None:
            continue
        # ds4 exposes `cycles` as the cycles themselves; the row wants how
        # many. Storing the objects would make the field unserialisable and,
        # worse, silently untrue as a count.
        fields[name] = len(value) if isinstance(value, (list, tuple)) else value
    return fields


#: What one trial's counters say about whether the treatment was applied.
#: Separated from `one_trial` so the judgement can be tested without running a
#: coding agent -- the gate it feeds refuses a whole run, and an untested
#: refusal is the kind that fires on the wrong thing at 3am.
DRAFT_VERDICTS = (
    "no-traffic",
    "no-counters",
    "silent",
    "not-used",
    "bypassed",
    "partial",
    "ok",
)


def draft_verdict(counters: Any, counters_on: bool | None = None) -> str:
    """Judge one trial's draft counters. Returns one of `DRAFT_VERDICTS`.

    The order matters, because the cases overlap and the strongest claim wins:

    `no-counters` -- the engine emitted nothing **and** we cannot show its
    counters were on. Ambiguous by nature: an engine that never enters the
    speculative path is indistinguishable from counters that were switched
    off, which is why this warns rather than refuses.

    `silent` -- the engine emitted nothing while its counters were **proven
    on** (#210). That is not ambiguous, and it is the case that slipped
    through on 2026-09-07: six agent trials on an MTP arm produced no
    speculative cycle at all, on a server whose argv carried `--mtp-timing`
    and which had written 340 cycles minutes earlier. `counters_on` answers
    this from the server's own command line and is already computed before a
    run starts, so the harness knew and the verdict did not ask.

    `no-traffic` -- the server generated nothing during the trial, so the
    client never reached it (#503: a client that segfaulted at startup halted a
    healthy arm's batch as `not-used`). Warns, never refuses.

    `not-used` -- it did speculative work and accepted nothing (#148).

    `bypassed` -- it accepted tokens but drafted in **zero** cycles (#210).
    ds4's scheduler measures MTP against plain decode and switches it off when
    it loses, so a head can do all its accepting during warmup and serve every
    measured request plainly. `used` alone cannot see this: the arm looks
    healthy and decoded without a draft head.

    `partial` -- it drafted in some cycles and not others. Not a failure, and
    not a clean treatment either: `accept_rate` is then the average of two
    populations and must not be read as one strength.
    """
    if counters is None:
        return "silent" if counters_on else "no-counters"
    # #503: the server generated nothing during the trial -- the client never
    # reached it (a crash at startup, a refused connection). That is no
    # evidence about the draft head in either direction, so it must not feed
    # a batch-fatal refusal. Only a reader that reports `generated` can say
    # this; None means "not reported" and falls through.
    if (
        getattr(counters, "generated", None) == 0
        and not getattr(counters, "drafted", 0)
        and not getattr(counters, "accepted", 0)
    ):
        return "no-traffic"
    saw_work = getattr(counters, "cycles", None) or getattr(counters, "records", 0)
    if not saw_work:
        # Proven on and still nothing: the engine did not speculate. Only
        # without that proof is silence ambiguous.
        return "silent" if counters_on else "no-counters"
    if not counters.used:
        return "not-used"
    # None means the reader has no notion of cycles (mtplx counts trace
    # records), not that the share was zero. Absent and zero differ.
    share = getattr(counters, "drafting_share", None)
    if share is None:
        return "ok"
    if share == 0:
        return "bypassed"
    return "partial" if share < 1 else "ok"


def record_source_repo(
    result: dict[str, Any],
    repo: pathlib.Path,
    target: Mapping[str, Any],
    name: str,
    target_layout: str = "legacy",
) -> None:
    """Check the guarded checkout after the agent and write it onto the row.

    Runs on a finished trial and on a timed-out one (#71). A timeout used to
    skip it, so a row could flag a workspace escape and leave
    `source_repo_intact` unset, with nothing to say whether the checkout was
    touched.
    """
    guarded = guarded_repo(repo, target_layout, target.get("sandbox"))
    intact, why = source_repo_state(guarded, target["base_commit"])
    result["source_repo_intact"] = intact
    if intact:
        return
    result["source_repo_reason"] = why
    if result.get("source_repo_intact_before") is False:
        # It was already off-baseline when the trial started. Somebody
        # else is working in that checkout. Void the row; do not
        # attribute it to the agent, and do not count it as a failure.
        result["excluded"] = True
        result["exclusion_reason"] = (
            f"guarded checkout {guarded} was off-baseline before the "
            "trial started; modified outside the harness"
        )
        logger.error(
            "%s: guarded checkout was modified OUTSIDE the harness (%s) "
            "-- row voided, not scored against the agent",
            name,
            why,
        )
    else:
        logger.error(
            "%s: guarded checkout %s went off-baseline DURING the trial "
            "(clean before) -- %s. The agent may have left the sandbox.",
            name,
            guarded,
            why,
        )


def memory_kill_reason(result: dict[str, Any], cap_gib: float, peak: float) -> str:
    """The row's exclusion_reason for a client killed for memory.

    #1135: in the client container the kernel kills first (#680), so the
    watcher's cap is 0 and no peak was sampled. Name the container limit then,
    as timeout_message does for the run log.
    """
    if result.get("kernel_oom_kills"):
        limit = result.get("client_mem_limit_gib")
        return (
            f"client OOM-killed by the kernel at the container's {limit} GiB "
            "limit (#680); not a verdict about the model"
        )
    return (
        f"client process tree exceeded the {cap_gib:.0f} GiB "
        f"memory cap (peak {peak:.1f} GiB); killed to prevent a global "
        "OOM (#379)"
    )


#: The parser's counts a timed-out row keeps, each as `partial_<name>` (#1221).
PARTIAL_FIELDS = ("num_turns", "input_tokens", "output_tokens", "reasoning_tokens")


def partial_work(
    parse: Callable[..., Mapping[str, Any]],
    stdout: str | None,
    launched_ms: int | None,
) -> dict[str, Any]:
    """The work a killed client did before the deadline (#1221).

    A timed-out row recorded no tokens and no steps, so a stack that worked
    for the whole 1,800 s read the same as one that hung. The partial
    transcript holds the counts: this reads it with the client's own parser,
    as for a completed trial. `token_source` says the counts are partial.

    The counts go under `partial_*` names, never the usual fields. Readers
    take medians of `num_turns` and the token counts over every row without
    filtering on `error` (scripts/report.py turns, summarize.py,
    client_effort.py, variance.py), and stack_agent_report.py and
    results._model_attempted read them to classify a row. A timed-out row
    must leave all of those as they were.

    `last_step_s` is the time from launch to the last `step_finish` event. Set
    beside `timeout_elapsed_s`, it tells a stack that worked to the deadline
    from one that stopped making progress long before it.

    Returns {} when the transcript holds no finished step. A parser error is
    logged and returns {}: a diagnostic on a timed-out row must never end the
    batch.
    """
    if not stdout or not stdout.strip():
        return {}
    try:
        got = dict(parse(stdout, launched_ms=launched_ms))
    except json.JSONDecodeError:
        return {}
    except Exception as exc:  # noqa: BLE001 -- any parser, on a cut stream
        logger.warning("cannot parse the partial transcript: %r", exc)
        return {}
    work: dict[str, Any] = {
        f"partial_{key}": got[key]
        for key in PARTIAL_FIELDS
        if isinstance(got.get(key), int) and not isinstance(got.get(key), bool)
    }
    # Not keyed on num_turns: Codex reports tokens with num_turns None.
    if not any(work.values()):
        return {}
    work["token_source"] = "partial-stream"
    last = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "step_finish":
            continue
        ts = event.get("timestamp")
        if isinstance(ts, int):
            last = ts if last is None else max(last, ts)
    if last is not None and isinstance(launched_ms, int) and last >= launched_ms:
        work["last_step_s"] = round((last - launched_ms) / 1000, 1)
    return work


def timeout_message(name: str, timeout: float, result: Mapping[str, Any]) -> str:
    """The run-log line for a trial the harness stopped, naming why.

    #479: a memory-cap kill after 109 s was logged "timed out after 1800s".
    The row was right (memory-cap, excluded); the line a person watches
    during a run was not.
    """
    reason = result.get("timeout_reason", "wall-clock")
    if reason == "wall-clock":
        return f"{name}: timed out after {timeout}s"
    if reason == "memory-cap" and result.get("kernel_oom_kills"):
        limit = result.get("client_mem_limit_gib")
        return (
            f"{name}: OOM-killed by the kernel at the container's "
            f"{limit} GiB limit -- row excluded (#680)"
        )
    if reason == "memory-cap":
        peak = result.get("peak_rss_gib", 0.0)
        return (
            f"{name}: killed at the client memory cap "
            f"(peak {peak:.1f} GiB) -- row excluded (#379)"
        )
    return f"{name}: stopped -- {reason}"


def one_trial(
    cfg: dict[str, Any],
    task: dict[str, Any],
    backend_name: str,
    backend: dict[str, Any],
    trial: int,
    workdir: pathlib.Path,
    timeout: float,
    dry_run: bool,
    versions: dict[str, Any] | None = None,
    client: str = "claude",
    client_log: pathlib.Path | None = None,
    solutions: pathlib.Path | None = None,
    gates: bool = True,
    sandbox: bool = True,
    run_position: int | None = None,
    run_arms: int | None = None,
    prepare_env_first: bool = True,
    target_layout: str = "legacy",
    draft_probe: DraftProbe | None = None,
    prefill_probe: Any = None,
    require_draft: bool = False,
    batch: str | None = None,
    idle_watchdog: bool = True,
    idle_stall_secs: float = timeout_policy.DEFAULT_IDLE_STALL_SECS,
    idle_floor_watts: float | None = None,
    watts_sampler: Callable[[], float | None] | None = None,
    engine_sampler: Callable[[], dict[str, Any] | None] | None = None,
    ledger: pathlib.Path | None = None,
) -> dict[str, Any]:
    # `ledger`: the results file this run writes, so the trial cannot read it
    # (#477). None means `results.default_path()`, which is right for a local
    # run and wrong for a remote one.
    target = task_target(cfg, task)
    repo = pathlib.Path(target["repo"]).expanduser()
    suffix = "" if client == "claude" else f"-{client}"
    name = f"{task['name']}-{backend_name}{suffix}-{trial}"
    # #103: stamp the transcript filename with which run produced it, so a
    # re-run of this cell never overwrites the evidence from the last one.
    run_tag = transcript_run_tag(versions, client)
    is_script = task.get("kind") == "script"
    is_replay = replay.is_replay(task)
    # Where the trial builds from, and where the agent works.
    #
    # legacy (#54): the real checkout is parked -- STASH_ROOT, or the legacy
    # <name>-real sibling -- and the export stands at the path the model
    # guesses, so the guess is SATISFIED with the excised tree. The worktree
    # is that path; the source differs from it only while parked.
    #
    # sandbox (#146): nothing is renamed and nothing stands at the guessed
    # path. The export builds from the harness's own sandbox/<name> clone into
    # the workdir, and the profile DENIES the configured path -- the guess
    # fails closed. The stash machinery is not used at all.
    if target_layout == "sandbox":
        source = sandbox_checkout(repo, target["sandbox"])
        if source is None and not is_script:
            raise SystemExit(
                f"sandbox checkout {SANDBOX_ROOT / target['sandbox']} is missing "
                f"for {repo} -- run: uv run python scripts/sync_sandbox_targets.py"
            )
        if source is not None:
            # Per-trial, not only at setup: a re-sync under a live batch moves
            # the clone, and building from both states would pool rows that
            # were never measuring the same thing.
            _sandbox_commit_ok(source, target["base_commit"])
        worktree = workdir / name
    else:
        stashed_source = parked_checkout(repo)
        source = stashed_source or repo
        # A script task starts from an empty directory: no repo, so no export,
        # no stash, no excision and nothing to leak. It never stands in the
        # guessed path, because there is no answer anywhere on disk to find.
        worktree = (
            workdir / name
            if is_script
            else (repo if stashed_source else workdir / name)
        )
    # results.new_row is the only place a row is shaped. It stamps the schema
    # version and sets both exclusion keys explicitly -- see results.py for why
    # "absent" must never be allowed to mean "not excluded".
    result = results.new_row(
        task=task["name"],
        backend=backend_name,
        client=client,
        trial=trial,
        model=backend["model"],
        context_tokens=backend["context_tokens"],
        effort=backend.get("effort"),
        env=versions or {},
        run_position=run_position,
        run_arms=run_arms,
        target_layout=target_layout,
        batch=batch,
    )

    if (effort := row_client_effort(client, backend)) is not None:
        result["client_effort"] = effort
    result.update(row_client_limits(client, backend))

    # A previous run killed mid-flight leaves its directory behind. Clear it so
    # one aborted run cannot block every later attempt at the same cell.
    if worktree.exists():
        logger.warning("%s: removing stale checkout from an aborted run", name)
        shutil.rmtree(worktree, ignore_errors=True)

    if is_script:
        worktree.mkdir(parents=True, exist_ok=True)
        # The control for a script task is trivial and worth asserting anyway:
        # an empty directory must fail its own oracle, or the task proves
        # nothing. Same role as `control_fails_as_expected` on an excision.
        control_ok, _ = script_checks(
            worktree, task["entrypoint"], task["checks"], GATE_TIMEOUT
        )
        result["control_fails_as_expected"] = not control_ok
        result["removed_lines"] = 0
        result["removed_symbols"] = []
    else:
        assert source is not None
        # The export is materialised FROM the source checkout, INTO the
        # worktree: the parked real checkout at the guessed path (legacy), or
        # the sandbox clone into the workdir (#146).
        build_checkout(
            source,
            target["base_commit"],
            worktree,
        )
        if is_replay:
            # #714: the tree is C; put the files C touched back to C^, from
            # the source's object store, so the agent starts where the
            # commit's author did and C's own tests are the oracle. Before
            # prepare_env, so the environment is built from what the agent
            # is handed.
            # #726: a span reverts to the parent of its FIRST commit.
            start = task.get("span_start")
            reverted = replay.revert(
                source, target["base_commit"], task["revert"], worktree, start
            )
            result["task_kind"] = replay.KIND
            result["replay"] = {
                "commit": replay.resolve(source, target["base_commit"]),
                # The state the agent starts from: C^, or span_start^.
                "parent": replay.parent_of(source, start or target["base_commit"]),
                "reverted": reverted,
                "commit_lines": replay.commit_size(
                    source, target["base_commit"], task["revert"], start
                ),
            }
            if replay.suite(task) != "714":
                result["replay"]["suite"] = replay.suite(task)
            if start:
                result["replay"]["span_start"] = replay.resolve(source, start)
                result["replay"]["span_commits"] = replay.span_commits(
                    source, start, target["base_commit"]
                )
            if hidden := task.get("hidden_tests"):
                # #726: cut the held-out tests out of the agent's tree, then
                # read the tree back -- a cut that missed would hand the agent
                # the very tests the hidden verdict is supposed to be blind to.
                result["hidden"] = {
                    "tests": hidden,
                    "ref": replay.resolve(
                        source, task.get("hidden_ref") or target["base_commit"]
                    ),
                    "hidden": replay.hide(worktree, hidden),
                }
                if drop := task.get("hidden_drop_imports"):
                    result["hidden"]["drop_imports"] = drop  # #801
                if left := replay.still_visible(worktree, hidden):
                    raise SystemExit(
                        f"{name}: hidden tests still visible after hiding: {left}"
                    )
        # #4: build the env before the agent sees it, so wall time measures
        # the task and not the discovery of how to run pytest. Recorded on the
        # row because it starts a new series.
        if prepare_env_first:
            result.update(prepare_env(worktree))
    base = "HEAD"  # replaced by the starting commit's sha once it exists
    # Bound before the try: the timeout handler reads them (#1221), and a
    # timeout before the client starts has no client time to record.
    t0 = None
    launched_ms = None
    parse = None
    ttft_proxy = None
    try:
        if not is_script:
            # 1. Hollow out the target, then make it the repository's only commit.
            #    Committing the excised state as the initial commit means the
            #    original body exists nowhere in this checkout -- not in history,
            #    not in an object store shared with anything else.
            keep_doc = task.get("keep_docstring", True)
            excised = []
            if is_replay:
                # Nothing is excised: the revert above is the removal. The
                # commit's added lines stand in for removed_lines, so a table
                # that sizes tasks by it still reads in the same unit.
                result["removed_lines"] = result["replay"]["commit_lines"]["added"]
                result["removed_symbols"] = []
                initial = "benchmark: starting state"
            else:
                result["keep_docstring"] = keep_doc
                for t in targets(task):
                    path = worktree / t["file"]
                    body = exciser_for(t["file"])(
                        path, t["symbol"], keep_docstring=keep_doc
                    )
                    excised.append((path, t["symbol"], body))
                result["removed_lines"] = sum(
                    len(b.splitlines()) for _, _, b in excised
                )
                result["removed_symbols"] = [t["symbol"] for t in targets(task)]
                initial = f"benchmark: {', '.join(result['removed_symbols'])} removed"
            git(["init", "-q", "-b", "main"], worktree)
            git(["add", "-A"], worktree)
            git(
                [
                    "-c",
                    "user.email=bench@local",
                    "-c",
                    "user.name=bench",
                    "commit",
                    "-q",
                    "-m",
                    initial,
                ],
                worktree,
            )
            # The starting state, by sha. Every later diff -- touched_tests,
            # edited_source, the saved patch -- is taken against this and never
            # against HEAD, which the agent moves when it commits.
            base = git(["rev-parse", "HEAD"], worktree)

            # 2. Control: the tests must fail now, or the task proves nothing.
            # A memcap kill here would mean the control check itself hit the cap,
            # which is a different failure mode than a memkill on the trial's
            # oracle and is left for a separate fix.
            ok, summary, _control_killed = tests_pass(
                worktree, task["tests"], ORACLE_TIMEOUT, target["test_command"]
            )
            result["control_fails_as_expected"] = not ok
            # Baseline the quality gates here, on the excised tree. gmail-archive
            # carries 18 mypy errors of its own, so only a delta against this state
            # says anything about what the agent wrote.
            if gates and not dry_run:
                result["gates_before"] = grade.gates(worktree, GATE_TIMEOUT)
            if ok:
                logger.error(
                    "%s: tests still pass after excision -- task is broken", name
                )
                result["error"] = "control passed"
                return result

        if gates and not dry_run and is_script:
            # No excised tree to baseline against; an empty directory is the
            # baseline, so the gates start from nothing.
            result["gates_before"] = {}

        if dry_run:
            result["dry_run"] = True
            # A script task has no excision, so there is no control to check --
            # `summary` is only bound in the excision branch above, and naming
            # it here raised UnboundLocalError for every script task since the
            # class was added. --dry-run is the one path nobody had run on one.
            logger.info(
                "%s: control ok (%s)",
                name,
                summary if not is_script else "script task; no control to check",
            )
            return result

        # 3. Hand it to the agent.
        build_argv, parse = CLIENTS[client]
        t0 = time.monotonic()
        # The transcript's own timestamps are wall-clock epoch ms, so the
        # anchor a parser can subtract from has to be too. Taken here, before
        # the process exists: #444 showed the client's first in-band event is
        # emitted long after the request went out, so an in-band anchor
        # understates first-token latency.
        launched_ms = int(time.time() * 1000)
        # #54: confine the agent below the client. Its own permission layer
        # cannot do this (anomalyco/opencode#41067 submits out-of-worktree
        # paths as `../...`, which no pattern matches), so the kernel does.
        # sandbox=False only for the integration fixtures, whose stub agent
        # "solves" a task by copying from the un-excised reference -- the very
        # shortcut this confinement exists to stop.
        argv, denied, mechanism, container_limit = client_launch_argv(
            build_argv,
            task,
            backend,
            worktree,
            target["repo"],
            sandbox=sandbox,
            ledger=ledger,
        )
        if denied:
            result["sandbox_denied"] = denied
        # Stamp the policy on the row, not just the mechanism (#477). An
        # unconfined trial records that explicitly: absence of a field reads as
        # "an older harness", which is a different claim.
        result["confinement"] = confinement_record(
            mechanism,
            denied,
            CLIENT_MEM_CAP_GIB or None,
            cgroup_gib=container_limit,
        )
        # Sample the tripwire BEFORE the agent runs. Without a before-reading
        # the after-reading cannot tell an escape from a checkout that was
        # already off-baseline, and the harness blames the agent either way.
        intact_before, why_before = source_repo_state(
            guarded_repo(repo, target_layout, target["sandbox"]), target["base_commit"]
        )
        result["source_repo_intact_before"] = intact_before
        if not intact_before:
            result["source_repo_reason_before"] = why_before
            logger.error(
                "%s: guarded checkout %s is ALREADY off-baseline before the agent "
                "runs -- %s. Environment fault, not an escape; this trial is void",
                name,
                guarded_repo(repo, target_layout, target["sandbox"]),
                why_before,
            )
        # #366. With the watchdog on, run the client under GPU-idle-stall
        # supervision: a trial whose GPU has been idle for a continuous window
        # is killed early, while the hard `timeout` stays as a wall-clock
        # backstop. Both kinds surface as subprocess.TimeoutExpired below (the
        # existing timeout path), tagged with which kind fired, so the partial
        # -transcript save and error="timeout" behavior are unchanged. Without
        # the watchdog, the plain run() path is exactly as before.
        # #680: in a memory-limited container the kernel, not the watcher,
        # enforces the limit. Make the client tree its first victim, record the
        # limit on the row, and count kernel kills around the client phase so
        # one is recorded as a memory kill, never as the model's failure.
        if container_limit is not None:
            result["client_mem_limit_gib"] = round(container_limit, 2)
        oom_before = memcap.cgroup_oom_kills()
        base_client_env = agent_env(backend, worktree)
        with client_ttft.trial_proxy(
            client, backend, base_client_env, worktree, enabled=not dry_run
        ) as (ttft_proxy, client_env):
            proc: timeout_policy.ClientResult | subprocess.CompletedProcess[str]
            if idle_watchdog:
                # #1450: None means "not given on the command line", so the
                # backend key, then the tier default, then the global floor apply.
                floor_watts, floor_source = timeout_policy.resolve_idle_floor(
                    idle_floor_watts, backend
                )
                result["idle_floor_watts"] = floor_watts
                logger.info(
                    "%s: GPU-idle-stall floor %g W (from %s), window %.0fs (#1450)",
                    name,
                    floor_watts,
                    floor_source,
                    idle_stall_secs,
                )
                # #1453: where the engine says whether a request runs, a sample is
                # idle only when it runs none AND the GPU is under the engine-rule
                # floor. A failed engine read falls back to the power rule above.
                engine_signal, rule_why = timeout_policy.engine_signal_for(
                    backend, name=backend_name
                )
                engine_kw: dict[str, Any] = {"power_only_reason": rule_why}
                if engine_signal is not None:
                    engine_floor, engine_source = (
                        timeout_policy.resolve_engine_idle_floor(
                            idle_floor_watts, backend
                        )
                    )
                    result["idle_engine_floor_watts"] = engine_floor
                    metrics_url = timeout_policy.engine_metrics_url(backend)
                    # engine_signal_for gives a signal only with a URL to read.
                    assert metrics_url is not None
                    engine_kw = {
                        "engine": engine_sampler
                        or functools.partial(
                            timeout_policy.fetch_engine_reading,
                            metrics_url,
                            engine_signal,
                        ),
                        "engine_floor_watts": engine_floor,
                        "engine_floor_source": engine_source,
                        "engine_name": f"{engine_signal.engine} ({engine_signal.running})",
                    }
                    logger.info(
                        "%s: GPU-idle-stall %s at %s, below %g W (from %s); "
                        "hung-engine fallback after %gs flat below %g W (#1546); "
                        "power rule below %g W when the engine cannot be read (#1453)",
                        name,
                        rule_why,
                        metrics_url,
                        engine_floor,
                        engine_source,
                        timeout_policy.HUNG_ENGINE_FLAT_SECS,
                        floor_watts,
                        floor_watts,
                    )
                else:
                    logger.info("%s: GPU-idle-stall %s", name, rule_why)
                watchdog = timeout_policy.IdleStallWatchdog(
                    watts_sampler
                    or (
                        # #562: the GPU that goes idle is the server's; on a
                        # two-node server, both (#680 finding 10).
                        functools.partial(remote.cluster_gpu_watts, nodes)
                        if (nodes := _server_nodes())
                        else timeout_policy.gpu_watts
                    ),
                    idle_floor_watts=floor_watts,
                    idle_floor_source=floor_source,
                    idle_stall_secs=idle_stall_secs,
                    **engine_kw,
                )
                proc = timeout_policy.run_client_with_watchdog(
                    argv,
                    cwd=worktree,
                    env=client_env,
                    timeout=timeout,
                    watchdog=watchdog,
                    memory_cap_gib=CLIENT_MEM_CAP_GIB or None,
                    log=logger,
                )
                if proc.idle_stalled or proc.timed_out or proc.memory_killed:
                    exc = subprocess.TimeoutExpired(
                        cmd=argv,
                        timeout=timeout,
                        output=proc.stdout,
                        stderr=proc.stderr,
                    )
                    if proc.memory_killed:
                        reason = "memory-cap"
                    elif proc.idle_stalled:
                        reason = "gpu-idle-stall"
                    else:
                        reason = "wall-clock"
                    # Extra facts ride on the stdlib exception; the handler reads
                    # them back with getattr and a default.
                    exc.timeout_reason = reason  # type: ignore[attr-defined]  # see above
                    exc.client_peak_rss_gib = proc.peak_rss_gib  # type: ignore[attr-defined]  # see above
                    raise exc
            else:
                proc = run(
                    argv,
                    cwd=worktree,
                    env=client_env,
                    timeout=timeout,
                )
        oom_after = memcap.cgroup_oom_kills()
        if oom_before is not None and oom_after is not None and oom_after > oom_before:
            exc = subprocess.TimeoutExpired(
                cmd=argv, timeout=timeout, output=proc.stdout, stderr=proc.stderr
            )
            # Facts on the stdlib exception, read back with getattr (as above).
            exc.timeout_reason = "memory-cap"  # type: ignore[attr-defined]  # see above
            peak_seen = getattr(proc, "peak_rss_gib", 0.0)
            exc.client_peak_rss_gib = peak_seen  # type: ignore[attr-defined]  # see above
            exc.kernel_oom_kills = oom_after - oom_before  # type: ignore[attr-defined]  # see above
            raise exc
        result["wall_seconds"] = round(time.monotonic() - t0, 1)
        # A failed row records that the agent did not fix the code, never why.
        # --client-log keeps the client's own event stream so the next failure
        # is diagnosable instead of only countable. It is opt-in and written
        # outside the repo by default: these transcripts carry file contents
        # the agent read, and this repo does not commit prompts.
        save_transcript(
            client_log,
            name,
            proc.stdout,
            proc.stderr,
            result,
            worktree=worktree,
            run_tag=run_tag,
        )
        parse_extra = {}
        if (
            client == "opencode"
            and opencode_major() >= OPENCODE_STANDALONE_MAJOR
            and (proc.stdout or "").strip()
        ):
            export = opencode_session_export(
                proc.stdout, worktree, agent_env(backend, worktree)
            )
            parse_extra["export"] = export
            result["opencode_export"] = "read" if export else "missing"
            wrong_dir = opencode_session_check(export, worktree)
            moved = opencode_model_moved(proc.stdout) if wrong_dir else None
            if moved:
                # #1149: the model left the worktree on purpose, so the verdict
                # from the trial worktree stands and the row is counted.
                logger.warning("%s: %s", name, moved)
                result["model_moved_session"] = moved
            elif wrong_dir:
                logger.error("%s: %s", name, wrong_dir)
                result["excluded"] = True
                result["exclusion_reason"] = wrong_dir
        try:
            result.update(parse(proc.stdout, launched_ms=launched_ms, **parse_extra))
        except json.JSONDecodeError:
            result["agent_error"] = True
            result["stderr_tail"] = proc.stderr[-400:]
        # #503: a client that crashed before emitting a single event (OpenCode's
        # Bun runtime segfaulted 484 ms in) parses cleanly as an empty stream,
        # and the oracle then scores the untouched code as the model's failure.
        # No output from a client that also exited non-zero is no attempt:
        # mark it so `_client_never_ran` excludes the row instead of counting
        # it. Both conditions, because a stub client that exits 0 silently is
        # a legitimate do-nothing agent and must still score as a failure.
        returncode = getattr(proc, "returncode", 0)
        if returncode and not (proc.stdout or "").strip():
            result["agent_error"] = True
            result["client_returncode"] = returncode
            result["stderr_tail"] = (proc.stderr or "")[-400:]

        # 4. The oracle.
        if is_script:
            passed, summary = script_checks(
                worktree, task["entrypoint"], task["checks"], GATE_TIMEOUT
            )
        else:
            passed, summary, oracle_killed = tests_pass(
                worktree, task["tests"], ORACLE_TIMEOUT, target["test_command"]
            )
            if oracle_killed:
                # #82 item 4. Do not count a memkill as a model failure --
                # the code may be correct, and it is certainly not runnable
                # by this oracle. results.usable() drops the row on this flag,
                # so it never enters a pass rate.
                result["oracle_killed"] = True
                result["excluded"] = True
                result["exclusion_reason"] = summary
        result["passed"] = passed
        result["pytest"] = summary
        # #82: the number that would have caught a 49 GB oracle run before the
        # machine noticed. Recorded for every trial, pass or fail.
        result["peak_rss_gib"] = peak_child_rss_gib()
        # Guard against the obvious cheat. A script task ships no tests to
        # tamper with and has no git history to diff against.
        if is_script:
            result["touched_tests"] = False
        else:
            if is_replay:
                # The modules the commit created are new files; register them
                # so edited_source and the patch see them (#714).
                register_new_files(result, worktree, name)
            # Tests, conftest.py, and pytest's config, tracked or not, judged
            # against the starting sha (review findings 1 and 2).
            result["touched_tests"] = oracle_touched(worktree, base)
            # #770 (#55 A/2): did the agent change anything but the tests? A
            # cell whose failures all left the source as the harness gave it
            # is a plumbing verdict -- edits never reached the disk -- not a
            # model that wrote wrong code. `base` is the starting state for
            # both kinds of task (the excision is committed; a replay's new
            # files were just made visible above).
            edited = git(
                ["diff", base, "--stat", "--", ".", ":(exclude)tests/"], worktree
            )
            result["edited_source"] = bool(edited)
        # #726: the held-out tests, after touched_tests has judged only what
        # the agent could see. They go back in for this one run and come out
        # again, so the gates, recall and saved patch below read the agent's
        # files and never the hidden ones. Skipped when the visible oracle was
        # memory-killed: the row is excluded anyway.
        if "hidden" in result and not result.get("oracle_killed"):
            assert source is not None
            with replay.hidden_restored(
                worktree,
                source,
                result["hidden"]["ref"],
                result["hidden"]["tests"],
                result["hidden"].get("drop_imports", ()),
            ):
                h_passed, h_summary, h_killed = tests_pass(
                    worktree,
                    result["hidden"]["tests"],
                    ORACLE_TIMEOUT,
                    target["test_command"],
                )
            result["hidden_passed"] = h_passed
            result["hidden"]["pytest"] = h_summary
            result["hidden"]["counts"] = replay.counts(h_summary)
            if h_killed:
                result["hidden"]["oracle_killed"] = True
        # Did the agent leave the sandbox? The source repo should be untouched
        # and on its original commit. An agent that wandered there invalidates
        # both the isolation and, potentially, the excision.
        # Secondary measurements. None of these reaches results.verdict() --
        # the oracle stays the authority; these only describe the solution it
        # accepted or rejected. See grade.py.
        if gates:
            after = grade.gates(worktree, GATE_TIMEOUT)
            result["gates_after"] = after
            # None, not {}, when nothing was measured (#46): a Swift tree has no
            # gate yet, and an empty dict reads too much like "no change".
            result["gates_delta"] = (
                grade.delta(result.get("gates_before") or {}, after) or None
            )
        # True only if every hollowed-out symbol came back unchanged; None if
        # any of them is unreadable. A partial match is not recall.
        #
        # Meaningless for a script task: nothing was hollowed out, so there is
        # no original text to have recalled. Left as None rather than False,
        # since False would assert the agent wrote something new -- a claim this
        # check cannot make when there was never a reference.
        #
        # A replay task (#714) has no hollowed-out symbol; the analogue is
        # whether every reverted file came back byte-for-byte as the commit
        # had it, with a per-file line count beside it. Recall, not a verdict.
        if is_replay:
            assert source is not None
            recalled = replay.recall(
                worktree,
                source,
                target["base_commit"],
                task["revert"],
                task.get("span_start"),
            )
            result["restored_verbatim"] = recalled["verbatim"]
            result["replay"]["recall"] = recalled["files"]
        elif not is_script:
            result["restored_verbatim"] = grade.all_restored_verbatim(excised, keep_doc)
        result["target_repo"] = target["repo"]
        record_source_repo(result, repo, target, name, target_layout)
        logger.info(
            "%s: %s in %ss (%s)",
            name,
            outcome_word(result),
            result.get("wall_seconds"),
            summary,
        )
    except subprocess.TimeoutExpired as exc:
        result["error"] = "timeout"
        # #366. Why it timed out: "gpu-idle-stall" (the GPU sat at idle power
        # while the client did nothing), "wall-clock" (the hard per-step
        # deadline), or "memory-cap" (#379: the client tree crossed the RSS
        # ceiling and was killed before it could OOM the box). A plain run()
        # timeout carries no tag, so it is a wall-clock timeout by definition --
        # the default keeps that path unchanged.
        result["timeout_reason"] = getattr(exc, "timeout_reason", "wall-clock")
        if result["timeout_reason"] == "memory-cap":
            # #379 item: a client memory-kill is not "the model wrote wrong
            # code" -- the trial was aborted to protect the box, so do not count
            # it in a pass rate. results.usable() drops the row on `excluded`.
            peak = getattr(exc, "client_peak_rss_gib", 0.0)
            result["client_memory_killed"] = True
            if kills := getattr(exc, "kernel_oom_kills", 0):
                # #680: the kernel, not the watcher, killed inside the cgroup.
                result["kernel_oom_kills"] = kills
            result["peak_rss_gib"] = peak
            result["excluded"] = True
            result["exclusion_reason"] = memory_kill_reason(
                result, cap_gib=CLIENT_MEM_CAP_GIB, peak=peak
            )

        # The killed process still has whatever it emitted before the deadline,
        # and a timeout is the row you most want to read: it records only that
        # the agent ran out of clock, never what it was doing with it. Decode
        # defensively -- these are bytes on some platforms and may be cut
        # mid-character.
        def _text(v: str | bytes | None) -> str:
            if v is None:
                return ""
            return v if isinstance(v, str) else v.decode("utf-8", "replace")

        save_transcript(
            client_log,
            name,
            _text(exc.stdout),
            _text(exc.stderr),
            result,
            partial=True,
            run_tag=run_tag,
        )
        # #1221: record the work done before the kill. The verdict is
        # untouched: the trial still has no `passed` and fails in verdict().
        # `wall_seconds` stays null: readers take medians of it over every
        # row without filtering on `error`, so the elapsed time goes in its
        # own field. setdefault, so nothing overwrites what the handler set.
        if t0 is not None and parse is not None:
            result["timeout_elapsed_s"] = round(time.monotonic() - t0, 1)
            work = partial_work(parse, _text(exc.stdout), launched_ms)
            for key, value in work.items():
                result.setdefault(key, value)
        # #71: the escape list above is recorded on a timeout, so the
        # integrity check that answers it must run here too.
        record_source_repo(result, repo, target, name, target_layout)
        logger.error("%s", timeout_message(name, timeout, result))
    finally:
        # Before the tree goes. In `finally` on purpose: a timed-out trial has
        # written code too, and that half-finished patch is the most diagnostic
        # artifact a timeout produces.
        if solutions and not dry_run and worktree.exists():
            if is_replay:
                # The modules the commit created are new files; without this
                # the patch leaves them out (#714).
                register_new_files(result, worktree, name)
            result.update(
                grade.save_solution(solutions, name, worktree, base=base, tag=run_tag)
            )
        shutil.rmtree(worktree, ignore_errors=True)
    if ttft_proxy is not None:
        result.update(ttft_proxy.fields())
    # #266: prefill-failure 500s the server threw during THIS trial, which the
    # client retried silently. None when no server log was given (unknown, not
    # zero); 0 on a control arm that had one, which is the number the MTP-vs-
    # control comparison needs. Independent of the draft counters: a control arm
    # runs with none, and it is exactly that arm we are counting against.
    if prefill_probe is not None:
        failures = prefill_probe.sample()
        if failures is not None:
            result["prefill_failures"] = failures
            if failures:
                logger.warning(
                    "%s: %d prefill-failure 500s during this trial -- each is a "
                    "re-prefill the control arm does not do (#266)",
                    name,
                    failures,
                )
    # #148: what the draft head actually did during THIS trial. None when no
    # server log was given, which is not the same as zero -- see mtp_timing.
    if draft_probe is not None and (counters := draft_probe.sample()) is not None:
        # Read from the server's argv, not from this process's environment.
        proven_on = counters_on(backend.get("draft_engine", "ds4"))
        result["draft"] = draft_fields(
            counters,
            draft_probe.source,
            draft_probe.counters_requested,
            proven_on,
        )
        verdict = draft_verdict(counters, proven_on)
        if verdict == "bypassed":
            logger.error(
                "%s: MTP accepted %d tokens but drafted in 0 of %d cycles "
                "(%s) -- the head worked before the run, not during it",
                name,
                counters.accepted,
                len(counters.cycles),
                draft_probe.source,
            )
            if require_draft:
                raise SystemExit(
                    f"{name}: refusing to continue -- every speculative cycle "
                    f"bypassed the draft head, so this arm decoded plainly "
                    f"under an MTP label (#210). Re-run without "
                    f"--require-draft only if you are deliberately measuring "
                    f"a bypassed arm."
                )
        elif verdict == "not-used":
            logger.error(
                "%s: MTP drafted and accepted NOTHING (%s) -- the flag was "
                "passed but the treatment was not applied",
                name,
                draft_probe.source,
            )
            if require_draft:
                raise SystemExit(
                    f"{name}: refusing to continue -- the MTP arm accepted no "
                    f"draft tokens, so its rows measure something other than "
                    f"what they claim (#148). Re-run without --require-draft "
                    f"only if you are deliberately measuring a broken arm."
                )
        elif verdict == "partial":
            logger.warning(
                "%s: MTP drafted in %d of %d cycles (%.0f%%); accept_rate "
                "%.3f describes only the cycles that drafted and is silent "
                "about how few there were (#210)",
                name,
                counters.drafting,
                len(counters.cycles),
                counters.drafting_share * 100,
                counters.accept_rate,
            )
        elif verdict == "silent":
            logger.error(
                "%s: MTP emitted NOT ONE speculative cycle while its counters "
                "were proven on from the server's argv (%s) -- this arm did "
                "not speculate at all",
                name,
                draft_probe.source,
            )
            if require_draft:
                raise SystemExit(
                    f"{name}: refusing to continue -- the engine's draft "
                    f"counters are on and it emitted no speculative cycle, so "
                    f"this arm carries an MTP label and no MTP (#210). On ds4 "
                    f"this is what tool-bearing requests do (#151). Re-run "
                    f"without --require-draft to measure it deliberately."
                )
        elif verdict == "no-traffic":
            logger.warning(
                "%s: the server generated no tokens during this trial (%s) -- "
                "the client never reached it, so this row says nothing about "
                "the draft head either way (#503)",
                name,
                draft_probe.source,
            )
        elif verdict == "no-counters":
            logger.warning(
                "%s: %s",
                name,
                no_counter_note(draft_probe.source, draft_probe.counters_requested),
            )

    return result


def check_idle_floors(
    args: argparse.Namespace, backends: Mapping[str, Mapping[str, Any]]
) -> dict[str, tuple[float, str]]:
    """Resolve each backend's GPU-idle-stall floor once and log it (#1450).

    A bad flag or `idle_floor_watts` key stops the run with SystemExit here,
    before any trial, and not mid-batch. With --no-idle-watchdog no floor is
    used, so nothing is checked. Returns {backend: (watts, source)}.
    """
    if args.no_idle_watchdog:
        return {}
    floors: dict[str, tuple[float, str]] = {}
    for bname, backend in backends.items():
        try:
            floors[bname] = timeout_policy.resolve_idle_floor(
                args.idle_floor_watts, backend
            )
        except ValueError as e:
            raise SystemExit(f"backend {bname}: {e} (#1450)") from e
        logger.info(
            "GPU-idle-stall floor for %s: %g W (from %s) (#1450)",
            bname,
            *floors[bname],
        )
    return floors


def _idle_floor_arg(text: str) -> float:
    """argparse type for --idle-floor-watts: a positive finite float (#1450)."""
    try:
        return timeout_policy.positive_watts(float(text), "--idle-floor-watts")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _series_run_arg(text: str) -> int:
    """argparse type for --series-run: a positive 1-based integer (#1473)."""
    try:
        n = int(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"--series-run must be a positive integer, got {text!r}"
        ) from e
    if n < 1:
        raise argparse.ArgumentTypeError(f"--series-run must be >= 1, got {n}")
    return n


def batch_leader(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    history: Sequence[dict[str, Any]],
    task_names: Sequence[str],
    client: str,
    versions: Mapping[str, Any],
) -> screening.Leader | None:
    """The #762 early-stop leader for one client of this batch, logged.

    ``versions`` is the env that each row of the batch records, so the version
    compared here is the version that the new rows carry (#1735).
    """
    # #762: a leader the operator pinned (the flag, else the machine's default
    # in tasks.toml) beats the automatic one.
    pinned = args.early_stop_leader or screening.default_leader(
        cfg, pathlib.Path(args.results).parent.name
    )
    lead, caution = screening.choose_leader(
        history,
        task_names,
        client,
        screening.client_version_of({"client": client, "env": versions}),
        pinned=pinned,
        exclude_batch=args.batch,
        timeout=args.timeout,
        suites=screening.suite_map(cfg),
        # #992: a leader from a client whose tools worked like ours.
        tools_broken=screening.image_tools_broken(preflight.client_image()),
    )
    if lead is None:
        logger.warning(
            "early stop OFF for %s: no leader in %s ran all %d tasks (#762)",
            client,
            args.results,
            len(task_names),
        )
        return None
    if caution:
        logger.warning("early stop for %s: %s", client, caution)
    planned = len(task_names) * args.trials
    logger.info(
        "early stop ON for %s: leader %s passed %d/%d; failure stop at "
        "%d of %d planned trials, time stop at %.0f%% (#762)",
        client,
        lead.batch,
        lead.passes,
        lead.rows,
        screening.failure_threshold(lead.passes, lead.rows, planned),
        planned,
        100 * screening.TIME_MULTIPLE,
    )
    return lead


def is_first_run(
    series_run: int | None,
    history: Sequence[Mapping[str, Any]],
    backend: str,
    task_names: Sequence[str],
) -> bool:
    """Whether an early-stop abort belongs to run 1 of a series (#1473).

    When ``--series-run N`` is given, ``first_run`` is explicitly ``N == 1`` so
    restoring the client ledger between runs never marks run 2 as a first run.
    Without the flag, infer from prior rows in ``history`` as before.
    """
    if series_run is not None:
        return series_run == 1
    return not any(
        r.get("backend") == backend and r.get("task") in task_names for r in history
    )


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser, extracted so a test can introspect its choices. #319
    added a reader engine to DraftProbe.SOURCES but not to --draft-log-engine,
    and nothing could catch that while the parser lived inside main()."""
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--backend", action="append", help="repeatable; default all")
    p.add_argument("--task", action="append", help="repeatable; default all")
    p.add_argument(
        "--replay",
        action="store_true",
        help="run every replay task (#714), plus any --task named. They are "
        "out of the default matrix, and need --targets sandbox.",
    )
    p.add_argument(
        "--replay-hard",
        action="store_true",
        help="run the harder replay tasks (#726: hidden tests, commit spans), "
        "plus any --task named. Separate from --replay so neither set grows "
        "when the other does; pass both for both. Needs --targets sandbox.",
    )
    p.add_argument("--timeout", type=int, default=1800, help="seconds per step")
    p.add_argument(
        "--memory-gate-gib",
        type=float,
        default=None,
        help="before each trial, wait until at least this many GiB of host "
        "memory is free and settled (scripts/memory_gate.py). Off by default; "
        "set it on a unified-memory box where a resident server and a "
        "spiking or departing peer can OOM the next trial (#360).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="verify each task's control failure, run no agent",
    )
    p.add_argument("--tasks-file", default=str(HERE / "tasks.toml"))
    # On by default: a results row records THAT a trial failed, never why.
    # Only 138 of the first 439 rows had a transcript and most of those files
    # are already gone, so the interesting failures were unreconstructable.
    p.add_argument(
        "--client-log",
        metavar="DIR",
        default=DEFAULT_CLIENT_LOG,
        help="keep each trial's raw client event stream in DIR "
        f"(default: {DEFAULT_CLIENT_LOG}). Transcripts include "
        "file contents the agent read, so this points outside "
        "the repo and is never committed.",
    )
    p.add_argument(
        "--no-client-log",
        action="store_true",
        help="disable transcript capture entirely.",
    )
    # The worktree used to be deleted with the solution still in it, so no
    # trial before 2026-08-28 has one. That is why #4 could never ask which
    # model writes better code -- the evidence was thrown away 398 times.
    p.add_argument(
        "--solutions",
        metavar="DIR",
        default=DEFAULT_SOLUTIONS,
        help="keep each trial's diff in DIR "
        f"(default: {DEFAULT_SOLUTIONS}). Patches carry "
        "repository content, so this points outside the repo "
        "and is never committed.",
    )
    p.add_argument(
        "--no-solutions", action="store_true", help="disable solution capture entirely."
    )
    p.add_argument(
        "--no-gates",
        action="store_true",
        help="skip ruff and mypy. They are measurements only and "
        "never change a verdict, but they cost a few seconds "
        "per trial.",
    )
    p.add_argument(
        "--client",
        action="append",
        choices=sorted(CLIENTS),
        help="repeatable; DEFAULT opencode. Name another client only when "
        "the run is about that client. Multiple clients are interleaved "
        "per task so neither gets a systematically warmer or colder "
        "server than the other.",
    )
    p.add_argument(
        "--allow-contended",
        action="store_true",
        help="do not refuse when another model server is resident, or when "
        "the selected backends span more than one engine. A model test runs "
        "at empty; use this only for a deliberate diagnostic whose timings "
        "will not be published.",
    )
    p.add_argument(
        "--allow-implausible",
        action="store_true",
        help="do not halt when a cell collapses against this backend's record "
        "under another client. Use only when deliberately measuring a setup "
        "known to be broken (#55).",
    )
    p.add_argument(
        "--no-prepare-env",
        action="store_true",
        help="do not run `uv sync` in the checkout before the agent sees it "
        "(#4). Leaves the empty-virtualenv confound in the wall time, which is "
        "how every row before this was taken.",
    )
    p.add_argument(
        "--no-lock",
        action="store_true",
        help="do not claim the machine for this batch (#133). Only when you "
        "know nothing else will measure -- the lock exists because a process "
        "scan cannot see a batch that is between trials with its server down.",
    )
    p.add_argument(
        "--results",
        type=pathlib.Path,
        default=RESULTS,
        help="where rows are appended (default: benchmarks/agent/results.jsonl). "
        "One file, one hardware baseline (#20): a second machine writes to its "
        "own file under hardware/<machine>/, whose name comes from "
        "`uv run python scripts/hardware_id.py`.",
    )
    p.add_argument(
        "--allow-foreign-hardware",
        action="store_true",
        help="append rows even though results.jsonl holds rows from other "
        "hardware. One file, one hardware baseline (#20): every comparison in "
        "it assumes a shared machine, so mixing breaks them silently.",
    )
    p.add_argument(
        "--server-log",
        default=None,
        help="the inference server's log (its stderr). With it, each row records "
        "what the MTP draft head actually did during that trial -- #148. ds4 "
        "prints drafted/committed per speculative cycle when the server runs "
        "under DS4_MTP_TIMING=1; the env var is preferred over --mtp-timing "
        "because it leaves the server command line, and so the arm's launch "
        "config, byte-identical to the rows already taken. Without this flag "
        "the field is absent, which is NOT the same as zero accepted. For "
        "mtplx pass the MTPLX_DECODE_TRACE_JSONL path here and set "
        "--draft-log-engine mtplx.",
    )
    p.add_argument(
        "--metrics-url",
        default=None,
        help="the base URL of an engine whose draft counters are an HTTP endpoint "
        "rather than a growing file -- vLLM's /metrics (#356). A vLLM speculative "
        "arm needs BOTH: --metrics-url for the draft counters and --server-log "
        "(a file) for the prefill-failure scanner, which one value cannot satisfy. "
        "If omitted, a URL passed as --server-log is still accepted for the draft "
        "counters (back-compat, #319), but the file scanner is then skipped.",
    )
    p.add_argument(
        "--draft-log-engine",
        # Derived from the reader registry, not a hand-kept literal: #319 added
        # "vllm" to DraftProbe.SOURCES but not to a literal choices list here,
        # so `--draft-log-engine vllm` failed argument parsing and the vLLM
        # probe was unreachable. Deriving the choices makes that drift
        # impossible -- a new reader engine is a valid choice automatically.
        choices=sorted(DraftProbe.SOURCES),
        # #1045: absent means "the backends' draft_engine, else ds4" -- resolved
        # in main() by default_draft_log_engine once the backends are known.
        default=None,
        help="which engine wrote --server-log. ds4 and mtplx count differently "
        "-- ds4's `committed` includes a first token verified for free and "
        "mtplx's exported counter already excludes it -- so the wrong choice "
        "silently shifts every acceptance figure by one token per cycle. `vllm` "
        "reads the spec_decode counters from the server's /metrics endpoint, so "
        "pass its base URL as --metrics-url (or, back-compat, as --server-log) "
        "rather than a file (#319, #356).",
    )
    p.add_argument(
        "--require-draft",
        action="store_true",
        help="refuse the run if a trial produced draft cycles and accepted "
        "nothing (#148). Cycles-but-zero-accepted means the MTP flag was "
        "passed and the treatment was not applied, which makes every row in "
        "the arm a measurement of something other than what it claims. A trial "
        "with NO counters at all does not trip this -- that is the counters "
        "being off, a different fault with a different fix.",
    )
    p.add_argument(
        "--no-require-draft",
        action="store_true",
        help="do not refuse when a declared speculative arm drafts and accepts "
        "nothing (#148, #151). The refusal is ON by default for any backend "
        "declaring `speculative` in tasks.toml, because an assertion nobody "
        "remembers to switch on is documentation rather than a gate. Use this "
        "only when deliberately measuring an arm known to be broken.",
    )
    p.add_argument(
        "--skip-smoke",
        action="store_true",
        help="skip the pre-batch coding gate (#63). The gate makes each backend "
        "write three trivial functions and executes them, which catches a server "
        "that is answering in a degraded mode -- the failure preflight cannot see. "
        "Skip it only when you are deliberately measuring a broken backend.",
    )
    p.add_argument(
        "--allow-unverified-route",
        action="store_true",
        help="start a ds4 run whose Metal kernel route has not been checked "
        "against the reference kernels (#149). The check is "
        "`scripts/check_metal_equivalence.py`; it takes minutes and its answer "
        "is cached per build, so this flag is for the case where you know the "
        "route is unverified and want the rows anyway -- they will say so.",
    )
    p.add_argument(
        "--allow-unstamped",
        action="store_true",
        help="start a run although a backend answers no identity probe (#78). "
        "The run refuses by default because a row that cannot name the engine "
        "that served it must not be published; this flag is for the case where "
        "you know the gap is there and want the rows anyway -- they will carry "
        "`servers_unidentified` and say so.",
    )
    p.add_argument(
        "--no-argv-reason",
        metavar="TEXT",
        help="run although a backend's launch argv could not be read, and "
        "record TEXT on each of its rows as env.server_argv_missing (#213). "
        "The run refuses by default for an engine whose argv the harness can "
        "read, because a row without argv pools as unknown.",
    )
    p.add_argument(
        "--no-image-check-reason",
        metavar="TEXT",
        help="run although the serving image check refuses (#1516): the two "
        "nodes' image layers or labels differ, a node's image cannot be read, "
        "or the PR-sha label is off recipe_pin. Every row records TEXT and the "
        "refusal as env.serving_image_unchecked.",
    )
    p.add_argument(
        "--targets",
        choices=("legacy", "sandbox"),
        default="sandbox",
        help="where the trial checkouts come from. sandbox (#146, the "
        "default since 2026-11-07): the export builds from this repo's "
        "sandbox/<name> clones (sync with scripts/sync_sandbox_targets.py "
        "first), nothing in ~/git is renamed, and the guessed path is denied "
        "at the sandbox profile. legacy (#54): the operator's checkout is "
        "parked aside and the export stands at the path the model guesses. "
        "The M5 Max passes legacy until its next fresh series, so its tables "
        "do not mix the two layouts.",
    )
    p.add_argument(
        "--require-harness-head",
        metavar="SHA",
        help="refuse to start unless the harness is at this commit and its "
        "code is clean. A comparative run must not span harness versions: on "
        "2026-09-04 four sweeps of one A/B recorded four different "
        "harness_head values, because the harness was being committed to from "
        "the same checkout the batch ran from. The two arms of sweep 1 were "
        "not running the same code, which voids the comparison on its own.",
    )
    p.add_argument(
        "--batch",
        default=None,
        help="the batch id (e.g. 0906-1716) to stamp on every row, so a "
        "read-out can select one batch exactly instead of approximating "
        "'the rows from this run' by time (#175).",
    )
    p.add_argument(
        "--series-run",
        type=_series_run_arg,
        default=None,
        metavar="N",
        help="1-based run number within a multi-run series (#1473). Written "
        "into early-stop abort records (screening-aborts.jsonl), where "
        "first_run is N == 1 instead of inferring from a client ledger that "
        "may have been restored between runs.",
    )
    # #366. Kill a trial that is burning the clock while the GPU sits at idle
    # power (the client stuck not calling the model), before it rides the full
    # per-step timeout doing nothing. GPU power is the honest signal here.
    p.add_argument(
        "--idle-stall-secs",
        type=float,
        default=timeout_policy.DEFAULT_IDLE_STALL_SECS,
        help="kill a trial after the GPU has been continuously below the idle "
        f"floor for this many seconds (default {timeout_policy.DEFAULT_IDLE_STALL_SECS:.0f}); "
        "the hard --timeout stays as a wall-clock backstop (#366).",
    )
    p.add_argument(
        "--idle-floor-watts",
        type=_idle_floor_arg,
        default=None,
        help="GPU watts at or above which the GPU counts as working (#366). "
        "Given, it wins for every backend. Not given: the backend's "
        "idle_floor_watts in tasks.toml, else the tier default "
        "(timeout_policy.TIER_IDLE_FLOOR_WATTS; 13 W on GB10, #1450), else "
        f"{timeout_policy.IDLE_FLOOR_WATTS:.0f} W from gpu_utilization.",
    )
    p.add_argument(
        "--no-idle-watchdog",
        action="store_true",
        help="disable the GPU-idle-stall watchdog; a trial then only stops on "
        "the hard --timeout wall clock (#366).",
    )
    # #366. Stop pouring machine-hours into a cell that is not producing rows:
    # once enough of a backend's planned trials have run and more than half of
    # them timed out, stop scheduling the rest of that cell.
    p.add_argument(
        "--no-cell-circuit-breaker",
        action="store_true",
        help="disable the per-cell timeout circuit-breaker (#366).",
    )
    p.add_argument(
        "--cell-min-fraction",
        type=float,
        default=0.25,
        help="fraction of a cell's planned trials that must run before the "
        "circuit-breaker will judge it (default 0.25) (#366).",
    )
    p.add_argument(
        "--server-floor-gib",
        type=float,
        default=SERVER_FLOOR_GIB,
        help="the model server watcher's MemAvailable floor (default "
        f"{SERVER_FLOOR_GIB:.0f}, dgx_server.py's). With --memory-gate-gib, a "
        "trial is refused when MemAvailable - client cap - this floor is under "
        f"{HEADROOM_MARGIN_GIB:.0f} GiB (#485). 0 disables the check.",
    )
    p.add_argument(
        "--cell-timeout-fraction",
        type=float,
        default=0.50,
        help="abort a judged cell when strictly more than this fraction of its "
        "trials timed out (default 0.50) (#366).",
    )
    # #762. The early stop is on by default, so a bad model costs a fraction of
    # a run: compute time is finite, and not spending it on bad models is a
    # primary goal (operator, 2026-09-27). It needs a leader on the same task
    # set in this ledger; without one it logs that and stays off.
    p.add_argument(
        "--no-early-stop",
        action="store_true",
        help="disable the #762 early stop (failure and time stops against the "
        "leader). Use it for a leader's own baseline run. Needs "
        "--no-early-stop-reason.",
    )
    p.add_argument(
        "--no-early-stop-reason",
        metavar="TEXT",
        help="why this run goes without the early stop. Required with "
        "--no-early-stop, and logged at the start of the run (#762).",
    )
    p.add_argument(
        "--early-stop-leader",
        metavar="BATCH",
        help="compare against this batch, run key (backend@YYYY-MM-DDTHH:MM) or "
        "backend instead of the automatic leader (the best pass rate on the same "
        "task set and client, then the fastest; on this client version when it has "
        "a comparable run, #1735). Default: the machine's "
        "[early_stop.leader] entry in tasks.toml, if any (#762).",
    )
    return p


def check_early_stop_args(args: Any) -> str | None:
    """The reason the early stop is off, or None when it is on.

    #762, operator 2026-10-16: the stop is on for every run, re-checks of
    standing picks included. A run that turns it off must say why, so the
    exception is a decision on the record and not a habit.
    """
    reason = (args.no_early_stop_reason or "").strip()
    if args.no_early_stop and not reason:
        raise SystemExit(
            "--no-early-stop needs --no-early-stop-reason: the early stop is on "
            "for every run, re-checks included (#762). Say why this one is not."
        )
    if reason and not args.no_early_stop:
        raise SystemExit(
            "--no-early-stop-reason was given without --no-early-stop; drop it "
            "or add the flag."
        )
    return reason or None


def _server_nodes() -> list[str]:
    """The remote server's nodes, head first, or [] for a local run."""
    server = remote.host()
    if not server:
        return []
    peer = remote.peer_host()
    return [server, peer] if peer else [server]


def _memory_gate(min_avail_gib: float | None, timeout: int) -> None:
    """Refuse to start a trial until memory is safe, when a floor is set.

    #360: on unified memory a resident server plus a spiking or departing peer
    over-commits the pool and the kernel OOM-kills whatever it likes, the
    benchmark included. When --memory-gate-gib is set this blocks until
    scripts/memory_gate.py reports the pool above that floor and no longer
    falling. A timeout there means memory never recovered, so starting the
    trial would invite the very OOM this prevents: raise rather than launch.
    Off (None) is a no-op, so no other machine's runs change.
    """
    if not min_avail_gib:
        return
    gate = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "memory_gate.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(gate),
            "--min-avail-gib",
            str(min_avail_gib),
            "--timeout",
            str(max(30, timeout)),
            # #562: gate on the server's pool, not the client's; on a
            # two-node server, on both nodes (#680 finding 9).
            *(
                arg
                for node in _server_nodes()
                for arg in ("--node-exporter", remote.node_exporter_url(node))
            ),
        ],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    for line in proc.stdout.splitlines():
        logger.info("memory-gate %s", line)
    if proc.returncode != 0:
        raise SystemExit(
            f"memory gate: host memory never settled above {min_avail_gib} GiB "
            "-- refusing to start the trial into a likely OOM (#360). Free the "
            "pool or lower the floor."
        )


def mem_available_gib() -> float | None:
    """`MemAvailable` in GiB, or None where there is no /proc/meminfo.

    In remote mode (#562) the pool that needs protecting is the **server's**,
    so it is read from the server's node_exporter rather than from here. On a
    two-node server it is the tighter node's (#680 finding 9); a node that
    cannot be read is skipped rather than allowed to hide the other.
    """
    if nodes := _server_nodes():
        readings = [v for v in map(remote.mem_available_gib, nodes) if v is not None]
        return min(readings) if readings else None
    try:
        text = pathlib.Path("/proc/meminfo").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return None


def headroom_verdict(
    avail_gib: float, cap_gib: float, floor_gib: float, margin_gib: float
) -> tuple[bool, float, str]:
    """Can a trial spend its whole cap without taking the server down? #485

    `headroom` is what is left above the server floor if the trial reaches its
    cap. On 2026-09-17 it was 41 - 24 - 14 = 3 GiB: the client cap fired first,
    as it should, and the server watcher fired 12 s later anyway -- one
    runaway trial cost the model server too. The fix is not a bigger margin in
    one knob but checking the three numbers against each other.
    """
    headroom = avail_gib - cap_gib - floor_gib
    if headroom >= margin_gib:
        return True, headroom, ""
    return (
        False,
        headroom,
        (
            f"memory headroom {headroom:.1f} GiB is below the {margin_gib:.0f} GiB "
            f"margin: MemAvailable {avail_gib:.1f} GiB - client cap {cap_gib:.0f} GiB "
            f"- server floor {floor_gib:.0f} GiB. A trial that reaches its cap would "
            "push the pool under the server watcher's floor and stop the model server "
            "too (#485). Lower LOCAL_LLM_CLIENT_MEM_CAP_GIB, or free memory (a smaller "
            "KV cache on the server)."
        ),
    )


def _headroom_gate(args: Any) -> float | None:
    """Refuse the trial when a runaway could take the server with it. #485

    Runs only with --memory-gate-gib, the flag every run on a shared-pool box
    already passes, and only with a client cap and a floor in force. Returns
    the headroom for the row, or None when the check did not apply.
    """
    if not args.memory_gate_gib or not CLIENT_MEM_CAP_GIB or not args.server_floor_gib:
        return None
    avail = mem_available_gib()
    if avail is None:
        return None
    # Remote mode (#562): the trial's memory is on the client, so a runaway
    # client cannot push the server's pool under its floor. Only the server's
    # own headroom counts.
    cap = 0.0 if remote.host() else CLIENT_MEM_CAP_GIB
    ok, headroom, why = headroom_verdict(
        avail, cap, args.server_floor_gib, HEADROOM_MARGIN_GIB
    )
    if not ok:
        raise SystemExit(why)
    return headroom


def backend_answers(
    backend: Mapping[str, Any], attempts: int = 3, wait: float = 10.0
) -> bool:
    """Is the backend's server still there? #485

    Any HTTP response counts, error statuses included: a shim that answers GET
    with 405 is alive. Only a refused or timed-out connection is "gone", and it
    is asked `attempts` times so one slow reply is not read as a death.
    """
    url = backend.get("models_url") or backend.get("base_url")
    if not url:
        return True
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10):
                return True
        except urllib.error.HTTPError:
            return True
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt + 1 < attempts:
                time.sleep(wait)
    return False


DRY_RUN_ROOT = pathlib.Path.home() / ".local-llm-bench" / "dry-run"


def dry_run_results(
    results_path: pathlib.Path,
    default: pathlib.Path,
    dry_run: bool,
    stamp: str,
    root: pathlib.Path = DRY_RUN_ROOT,
) -> pathlib.Path:
    """Where a batch's rows go: a dry run never writes the live ledger. #703

    A dry run runs no agent, so every row it writes carries `dry_run: true` and
    `passed: null`. On 2026-09-23 one wrote four such rows into the M5 Max
    ledger; the next `git add` would have published them, and the plausibility
    gate read them as 0/4. A dry run goes to a scratch file outside the repo
    unless the caller named a ledger with --results, which is a choice.
    """
    if not dry_run or results_path != default:
        return results_path
    root.mkdir(parents=True, exist_ok=True)
    return root / f"results-{stamp}.jsonl"


def plausibility_applies(allow_implausible: bool, dry_run: bool) -> bool:
    """Whether the #55 gate judges this batch.

    A dry run ran no agent, so its rows have no pass or fail to judge: 0/4 is
    the shape of a dry run, not of a harness bug. On 2026-09-23 the gate halted
    a dry run on exactly that (#703).
    """
    return not allow_implausible and not dry_run


def versions_per_backend(
    versions: dict[str, Any],
    names: Iterable[str],
    argv_by_backend: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Each backend's row env: the batch's, with that backend's own launch.

    A one-backend batch keeps the batch env as it is. With more than one, a
    backend gets the argv captured for it, or none: unknown is honest, and
    another server's launch on the row is not.
    """
    names = list(names)
    if len(names) <= 1:
        return {name: versions for name in names}
    out = {}
    for name in names:
        env = {k: v for k, v in versions.items() if k != "server_argv"}
        if argv_by_backend.get(name):
            env["server_argv"] = argv_by_backend[name]
        out[name] = env
    return out


def row_envs(
    versions: dict[str, Any],
    backends: Mapping[str, dict[str, Any]],
    argv_by_backend: Mapping[str, str],
    server_facts: dict[str, Any] | None,
    clients: Sequence[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The batch env and each backend's row env, as the rows will carry them.

    A remote run re-describes the env as the server's (`remote.stamp`). Then
    each backend's env gets #324's `engine_runtime` for its serving host: set
    last, per backend, so neither the client's env nor the server facts can
    replace it.
    """
    if server_facts is not None:
        versions = remote.stamp(versions, server_facts)
    versions["client"] = ",".join(clients)
    env_for = versions_per_backend(versions, backends, argv_by_backend)
    runtimes.stamp(env_for, backends, server_facts)
    return versions, env_for


class CellStops:
    """Which (backend, client) cells a batch has stopped scheduling.

    #366's timeout breaker and #762's early stop each judge one cell: one
    backend under one client, whose planned size is tasks x trials. Both used
    to key on the backend alone, so one client's stop skipped every later task
    for the other client too, and the breaker summed both clients' rows
    against one client's planned size.
    """

    def __init__(self) -> None:
        self._done: dict[tuple[str, str], int] = {}
        self._timeouts: dict[tuple[str, str], int] = {}
        self._stopped: set[tuple[str, str]] = set()

    def count(
        self, backend: str, client: str, row: Mapping[str, Any]
    ) -> tuple[int, int]:
        """Count one written row; return the cell's (rows, timeouts)."""
        key = (backend, client)
        self._done[key] = self._done.get(key, 0) + 1
        if row.get("error") == "timeout":
            self._timeouts[key] = self._timeouts.get(key, 0) + 1
        return self._done[key], self._timeouts.get(key, 0)

    def stop(self, backend: str, client: str) -> None:
        self._stopped.add((backend, client))

    def stopped(self, backend: str, client: str) -> bool:
        return (backend, client) in self._stopped


def finish_row(
    r: dict[str, Any],
    bname: str,
    backend: Mapping[str, Any],
    headroom: float | None,
    results_path: pathlib.Path,
    dry_run: bool,
) -> None:
    """Stamp the headroom, write the row, and stop if the server died. #485

    The server watcher can stop the server mid-batch by design. A trial that
    ran into a dead server measured the server, not the model, so a failed
    row is kept but excluded -- and the batch stops, rather than scoring every
    remaining trial against nothing, which is what it did on 2026-09-17. A
    pass stays in: the server answered for as long as the trial needed it.
    """
    if headroom is not None and isinstance(r.get("confinement"), dict):
        r["confinement"]["headroom_gib"] = round(headroom, 1)
    server_gone = not dry_run and not backend_answers(backend)
    if server_gone and not r.get("passed"):
        r["excluded"] = True
        r["exclusion_reason"] = (
            "backend stopped answering by the end of the trial (#485)"
        )
    results.write_row(r, results_path)
    if server_gone:
        raise SystemExit(
            f"backend {bname} stopped answering -- aborting the batch instead of "
            "scoring the remaining trials against a dead server (#485). Check the "
            "server watcher and earlyoom in the journal."
        )


def main() -> None:
    args = build_parser().parse_args()
    early_stop_off = check_early_stop_args(args)
    asked_results = args.results
    args.results = dry_run_results(
        args.results, RESULTS, args.dry_run, time.strftime("%Y%m%dT%H%M%S")
    )
    if args.dry_run:
        logger.info("dry run: rows to %s, not the live ledger (#703)", args.results)

    if args.require_harness_head:
        want = args.require_harness_head
        got = git(["rev-parse", "--short", "HEAD"], HERE)
        if not got.startswith(want[: len(got)]) and not want.startswith(got):
            raise SystemExit(
                f"harness is at {got}, but this run requires {want}. The "
                f"comparison it belongs to started on {want}; finish or "
                f"abandon that run before moving the harness."
            )
        # Tracked changes only: a run writes its output directory inside the
        # tree, so an untracked-sensitive check would refuse every repetition
        # after the first -- the pin would break exactly the multi-run
        # comparisons it exists to protect.
        if provenance.code_is_dirty(HERE, untracked=False):
            raise SystemExit(
                f"harness is at {got} with uncommitted code. A comparative "
                f"run pinned to a commit cannot be reproduced from one, and "
                f"the rows would name a tree that exists nowhere."
            )

    # #1281: PRs squash-merge, so a branch commit never reaches main, and a
    # live run from one stamps a harness_head that main does not hold -- #355's
    # orphans, on every PR. A dry run runs no agent and marks its rows, so a
    # branch may still try one.
    if not args.dry_run and not provenance.on_main(HERE):
        raise SystemExit(
            f"harness is at {provenance.head(HERE)}, which is not on "
            f"{provenance.MAIN_REF}. PRs squash-merge, so main never receives "
            f"this commit, and every row would stamp a harness_head that main "
            f"does not hold (#355, #1281). Merge the PR, then run from main. "
            f"To try the branch first, pass --dry-run. If the commit is on "
            f"main already, run git fetch and retry."
        )

    provenance.configure()
    if early_stop_off:
        logger.warning("early stop OFF by request (#762): %s", early_stop_off)
    cfg = tomllib.loads(pathlib.Path(args.tasks_file).read_text())
    tasks = [t for t in cfg["task"] if not args.task or t["name"] in args.task]
    # A task may pin itself to a platform. The Swift excisions target
    # `~/git/monitor`, an AppKit desktop application: it builds against the
    # Apple SDKs, so `swift test` cannot be an oracle anywhere but macOS, and
    # no Swift toolchain on Linux changes that.
    #
    # Off a Mac they are SKIPPED, which leaves a missing cell -- never a zero.
    # A skipped task writes no row at all, so a Linux pass rate describes the
    # suite that machine actually ran instead of being silently penalised for
    # five tasks it was never able to attempt. The Python excisions and the
    # script tasks are the cross-platform spine and run everywhere.
    #
    # Naming one with --task still runs it, the same way --backend overrides a
    # retired or tiered backend: the gate keeps them out of the default matrix,
    # it does not make them unreachable.
    if not args.task:
        for t in tasks:
            want = t.get("platform")
            if want and want != sys.platform:
                logger.info(
                    "skipping task %s: platform %s, this machine is %s",
                    t["name"],
                    want,
                    sys.platform,
                )
        tasks = [
            t for t in tasks if not t.get("platform") or t["platform"] == sys.platform
        ]
    tasks = select_replay(tasks, cfg, args)
    backends = {
        k: v for k, v in cfg["backend"].items() if not args.backend or k in args.backend
    }
    # A retired backend stays in tasks.toml -- its rows are still valid and the
    # config is the record of how they were made -- but it is out of the default
    # matrix. Naming it explicitly still runs it, so a retirement can be
    # revisited without editing config back in.
    if not args.backend:
        for name, b in sorted(backends.items()):
            if b.get("retired"):
                logger.info("skipping retired backend %s: %s", name, b["retired"])
            elif b.get("tier"):
                # A tier belongs to other hardware. Its config lives here so the
                # rows it produced are reproducible, but it must never join the
                # default matrix on a machine that cannot serve it -- and its
                # rows are kept out of this file by foreign_hardware() (#20).
                logger.info("skipping backend %s: tier %s", name, b["tier"])
        backends = {
            k: v
            for k, v in backends.items()
            if not v.get("retired") and not v.get("tier")
        }
    # A task whose target repo is absent belongs to another machine, exactly
    # as a tiered backend does, and is dropped from the default matrix for the
    # same reason. Naming it explicitly is a request, so that refuses out loud
    # rather than dropping the task the caller asked for (#269).
    # #562: a backend's declared topology must match the run, or remote and
    # local rows of one backend name would pool in every table.
    if mismatch := remote.topology_mismatch(backends, remote.host() is not None):
        raise SystemExit(
            (
                'these backends are declared topology = "remote" and need '
                f"{remote.ENV_HOST}: {mismatch}"
            )
            if remote.host() is None
            else (
                f"{remote.ENV_HOST} is set, but these backends are not declared "
                f'topology = "remote" in tasks.toml: {mismatch}. Add a remote twin; '
                "remote and local rows must not share a backend name."
            )
        )
    # #562: remote mode. The server is another machine; point every backend URL
    # at it, and let the server's own facts decide whose ledger the rows join.
    server_facts = None
    if server := remote.host():
        server_facts = remote.server_facts()
        if server_facts is None:
            raise SystemExit(
                f"{remote.ENV_HOST} is set but {remote.ENV_FACTS} is not: a remote row "
                "must describe the server's hardware and engine, which only the "
                "server can report. Run scripts/server_facts.py there and point "
                f"{remote.ENV_FACTS} at its output."
            )
        if why := peer_env_unrecorded(server_facts):
            logger.warning("%s", why)
        if set(backends) != {server_facts.get("backend")}:
            raise SystemExit(
                f"the server facts describe backend {server_facts.get('backend')!r}, "
                f"but this run selects {sorted(backends)}. Remote mode runs one "
                "backend, the one the server is serving."
            )
        # #647: the facts name the ledger. A two-node backend on facts taken
        # without --cluster-peer would land in the single-Spark one, and no
        # later check can tell: the hardware facts are the head node's either
        # way. Checked here too, so a facts file from older code cannot slip by.
        for name, spec in backends.items():
            if why := remote.tier_mismatch(name, spec, server_facts["directory"]):
                raise SystemExit(why)
        backends = {k: remote.rewrite(v, server) for k, v in backends.items()}
        # #948: a server restarted under the same name since the facts were
        # written advertises the same identity; its instance marker does not.
        remote.check_instance(server_facts, backends)
        if args.results == RESULTS:
            args.results = remote.results_path(HERE.parents[1], server_facts)
        logger.info(
            "remote mode: server %s, rows to %s",
            server_facts["directory"],
            args.results,
        )
    # #1450: before the lock, the gates and the target setup, so a bad floor
    # costs nothing.
    check_idle_floors(args, backends)
    # #1790: an engine whose effort only the client sets runs at the client's
    # effort, and the same one as its series. It needs only the tasks, the
    # ledger and the clients, so it refuses before the lock and the smoke.
    if gaps := per_request_effort_gaps(
        backends,
        results.trials(series_ledger(asked_results, server_facts)),
        args.client or ["opencode"],
    ):
        if not args.dry_run:
            raise SystemExit("\n".join(gaps))
        for gap in gaps:
            logger.warning("dry run: %s", gap)
    # #1529: verify OpenCode's config agrees with every backend's declared
    # `client_effort` before a live batch starts (covers bare-metal runs as
    # well as container runs), so rows never stamp an unverified effort.
    if not args.dry_run and (
        why := check_opencode_client_effort(
            backends,
            args.client or ["opencode"],
            server=server if server_facts else None,
        )
    ):
        raise SystemExit(why)
    absent = tasks_missing_targets(cfg, tasks)
    if absent and args.task:
        listed = "\n".join(f"  {name}: {repo}" for name, repo in sorted(absent.items()))
        raise SystemExit(
            f"these tasks target a repository this machine does not have:\n{listed}\n"
            "Clone it, or select tasks whose target is present."
        )
    for name, repo in sorted(absent.items()):
        logger.info(
            "skipping task %s: target repo %s is not on this machine", name, repo
        )
    tasks = [t for t in tasks if t["name"] not in absent]

    if not tasks or not backends:
        raise SystemExit("no tasks or no backends selected")

    # Pre-flight: the reference repo must be clean and hold the pinned commit
    # before anything runs. A dirty tree means a previous run leaked into it,
    # and every trial after that would be exported from contaminated state --
    # which is exactly how 2026-08-17 went unnoticed. Refuse rather than
    # produce rows nobody can trust.
    # Every repo any selected task uses -- not just the file-level default.
    # A second target repo that is dirty, or missing its pinned commit, must
    # stop the run for the same reason the first one does.
    #
    # All of that reads the OPERATOR's checkouts, so it is legacy-only. Under
    # #146 their state is not the run's business; the sandbox clones are
    # validated instead, before the smoke gate spends a minute on a batch that
    # cannot start.
    # (repo, commit, sandbox clone name): the third keeps a replay task's
    # per-commit clone (#714) apart from its repository's shared one.
    pairs = sorted(
        {
            (
                (tgt := task_target(cfg, t))["repo"],
                tgt["base_commit"],
                tgt["sandbox"],
            )
            for t in tasks
        }
    )
    if args.targets == "sandbox":
        logger.info("target layout: sandbox (#146) -- ~/git is never renamed")
        ensure_sandbox_targets(pairs)
    else:
        target_map = {}
        for t in tasks:
            tgt = task_target(cfg, t)
            target_map[(tgt["repo"], tgt["base_commit"])] = tgt
        for (repo_str, commit), tgt in target_map.items():
            repo = pathlib.Path(repo_str).expanduser()
            # Not on disk at all. Without this the first git call raises a bare
            # FileNotFoundError from subprocess, which names the path but not
            # what wanted it or what to do about it.
            if not repo.is_dir():
                raise SystemExit(
                    f"target repo {repo} does not exist, and task "
                    f"{tgt.get('_name', repo_str)} needs it.\n"
                    f"Clone it, or select only tasks whose repo is present. "
                    f"A task pinned to another platform is skipped "
                    f"automatically unless --task names it."
                )
            dirty_t = run(["git", "status", "--porcelain"], cwd=repo).stdout.strip()
            if dirty_t:
                raise SystemExit(
                    f"reference repo {repo} is dirty -- refusing to run.\n{dirty_t}\n"
                    "Commit, stash or discard these changes first. A benchmark that "
                    "starts from an unknown state measures nothing."
                )
            if (
                run(
                    ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo
                ).returncode
                != 0
            ):
                raise SystemExit(f"base_commit {commit} not found in {repo}")
            logger.info("target ok: %s @ %s via %r", repo, commit, tgt["test_command"])

        repo = pathlib.Path(cfg["repo"]).expanduser()
        dirty = run(["git", "status", "--porcelain"], cwd=repo).stdout.strip()
        if dirty:
            raise SystemExit(
                f"reference repo {repo} is dirty -- refusing to run.\n"
                f"{dirty}\n"
                "Commit, stash or discard these changes first. A benchmark that "
                "starts from an unknown state measures nothing."
            )
        if (
            run(
                ["git", "cat-file", "-e", f"{cfg['base_commit']}^{{commit}}"], cwd=repo
            ).returncode
            != 0
        ):
            raise SystemExit(f"base_commit {cfg['base_commit']} not found in {repo}")
        logger.info("reference repo clean, base_commit %s present", cfg["base_commit"])

    workdir = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "agent-bench"
    workdir.mkdir(parents=True, exist_ok=True)

    # 2026-09-01: OpenCode is the default and usually the only client.
    # Sweeping every client multiplies machine time across an axis that is
    # already measured, and the interesting axes are models and engines.
    clients = args.client or ["opencode"]
    client_log = (
        None if args.no_client_log else pathlib.Path(args.client_log).expanduser()
    )
    solutions = None if args.no_solutions else pathlib.Path(args.solutions).expanduser()

    # What else is on this machine, and what is it holding? A server left up
    # from an earlier session contends for memory and bandwidth for the whole
    # batch, and the result is a timing measurement of a machine that was busy
    # doing something else.
    _report = preflight.inspect(backends)
    preflight.log_report(_report)

    # A model test runs at empty -- a gate since 2026-09-07, not a log line.
    #
    # This used to warn and never refuse, and the warning was not enough twice
    # over. It named a foreign server holding memory, which an operator can
    # act on; it said nothing at all about a run whose OWN plan needed two
    # models resident at once, because both of their ports were expected and
    # so neither server looked stale. `refuse_unless_empty` checks both.
    _not_empty = preflight.refuse_unless_empty(_report, backends)
    if _not_empty and not args.allow_contended:
        # SystemExit, not `return 1`: main() is called bare at the bottom of
        # this file, so a returned code is discarded and the process exits 0.
        # A refusal that reports success is worse than no refusal -- drive
        # scripts test `rc -eq 0` and would log a refused sweep as done.
        raise SystemExit(_not_empty)
    if _not_empty:
        logger.warning("%s (proceeding: --allow-contended)", _not_empty)

    # #324: an engine with no runtime on its serving host refuses now, not
    # after a server that never comes up. On a remote run the serving host is
    # the server, read from its facts. Not bypassed by --allow-contended.
    _no_runtime = runtimes.refusal(backends, server_facts=server_facts)
    if _no_runtime:
        raise SystemExit(_no_runtime)

    # #149: a gate, not a log line.
    #
    # ds4's fast Metal 4 tensor route enables itself on M5, flips tokens on
    # long prompts, and served all four ds4 arms -- while the test that answers
    # whether it agrees with the reference kernels,
    # `ds4_test --metal-tensor-equivalence`, had never been run by anything.
    # Preflight logging "Metal tensor API is on" for weeks is what a log line
    # buys: nobody read it as a warning.
    #
    # Only applies when a ds4-server is actually up. A run on llama.cpp or
    # Ollama has no stake in ds4's kernels and must not be blocked by them.
    #
    # And only on macOS. The route this gate protects is ds4's **Metal 4**
    # tensor path -- it "enables itself on M5", as the comment above says --
    # and it does not exist in a CUDA build. On the DGX Spark, where ds4 is
    # compiled `make cuda-spark` for sm_121a, the state is reported as
    # "absent", which the gate below reads as "unverified" and refuses on.
    # That turned a Metal correctness check into a hard block on a machine
    # that has no Metal, and it cost a batch before anyone noticed the flag it
    # was asking for could not mean anything here.
    #
    # Skipping is the honest answer rather than --allow-unverified-route: that
    # flag says "measure anyway and accept no row can claim the route was
    # checked", which understates the case. There is no route to check.
    if sys.platform == "darwin" and preflight.ds4_server_running():
        route_state, route_summary = preflight.ds4_equivalence_state()
        if route_state == "fail":
            raise SystemExit(
                "REFUSING: ds4's Metal tensor route fails its own equivalence "
                f"test ({route_summary}). Rows would record different tokens "
                "than the reference kernels produce. Re-check with "
                "`uv run python scripts/check_metal_equivalence.py --force`, "
                "or serve the reference route with scripts/ds4-vanilla.sh (#149)"
            )
        if route_state == "unsupported":
            # ds4_test cannot load this model at all -- it takes DS4_TEST_MODEL
            # and no PLE sidecar, and Qwen3.8-Flash-Next needs one. Refusing
            # here would block the model we run most often behind a check that
            # cannot pass, and the flag to bypass it would become permanent.
            logger.warning(
                "ds4's Metal route cannot be checked for this model: ds4_test "
                "has no --ple option, so the equivalence fixtures will not "
                "load it. Rows will record metal_route but nothing asserts the "
                "route's output for these weights (#149)"
            )
        elif route_state != "pass" and not args.allow_unverified_route:
            raise SystemExit(
                f"REFUSING: ds4's Metal tensor route is unverified ({route_state}). "
                "Run `uv run python scripts/check_metal_equivalence.py` -- it "
                "takes minutes and caches its answer per build -- or pass "
                "--allow-unverified-route to measure anyway and accept that no "
                "row will be able to say the route was checked (#149)"
            )

    # #78: the llama.cpp twin of the ds4 gate above. Same failure shape, same
    # fix: the tensor API's being off is silent, so nothing but a refusal says
    # it. Runs before the smoke gate because it needs no model resident --
    # llama-bench --list-devices is the whole probe.
    if (why := tensor_gate(backends)) is not None:
        raise SystemExit(f"REFUSING: {why}")
    # #263: the client's CLI contract, checked before any model is loaded.
    if (why := opencode_cli_gate(clients)) is not None:
        raise SystemExit(f"REFUSING: {why}")

    # #63: preflight proves the machine is ready; this proves the *model* is.
    # A backend can be up, current, and pristine while answering in a degraded
    # mode -- on 2026-08-31 a shim rewrote thinking to `disabled` and a GLM cell
    # produced three empty patches before anyone noticed. Every request returned
    # 200 OK. Three trivial functions, executed rather than eyeballed, catch it
    # in under a minute. Runs before the targets are stashed, so a refusal never
    # leaves a checkout moved aside.
    if not args.skip_smoke:
        for backend_name in sorted(backends):
            smoke.gate(backends[backend_name], backend_name)
    else:
        logger.warning("smoke gate skipped (--skip-smoke): rows are not trustworthy")

    # #148/#151: an MTP arm that cannot be asserted must not run at all.
    #
    # Per-trial counters were already recorded. What made them non-binding is
    # that a silent arm has two explanations -- the engine never drafted, or
    # the counters were off -- and the harness could not tell them apart. It is
    # cheaper to remove the ambiguity here than to interpret it afterwards:
    # with the switch verified on and a log to read, silence later means the
    # treatment was not applied, full stop.
    # #356: one flag cannot be both a file and a URL. Route --server-log /
    # --metrics-url to the draft reader and the (file-only) prefill scanner, and
    # refuse a wrong-type combination with a plain message.
    args.draft_log_engine = default_draft_log_engine(backends, args.draft_log_engine)
    try:
        draft_value, prefill_log = resolve_counter_sources(
            args.draft_log_engine, args.server_log, args.metrics_url
        )
    except CounterSourceError as exc:
        raise SystemExit(f"REFUSING: {exc}")
    if args.server_log and prefill_log is None:
        logger.info(
            "prefill-failure scanning skipped: --server-log is a URL (%s), which is "
            "the draft-counter endpoint. That scanner is a file scan -- to record "
            "both, pass the server's log FILE as --server-log and the endpoint as "
            "--metrics-url (#356).",
            args.server_log,
        )

    if (
        why := speculative_preconditions(backends, draft_value, clients=clients)
    ) is not None:
        raise SystemExit(f"REFUSING: {why}")

    # #148. Constructed AFTER the smoke gate, so the gate's own generation --
    # a real load that does draft -- is not credited to trial 1. No flag means
    # the field is absent from the row, which a reader must not treat as zero
    # accepted: see mtp_timing, where those two states are kept apart.
    draft_probe = DraftProbe(draft_value, args.draft_log_engine)
    # #266: the prefill-failure count rides a server log FILE, but is
    # engine-agnostic and independent of the draft counters, so it is a separate
    # probe with its own byte offset (and its own value now, #356).
    prefill_probe = prefill_failures.Probe(prefill_log)
    if draft_value:
        logger.info(
            "recording MTP draft acceptance per row from %s (%s), starting at byte %d",
            draft_value,
            draft_probe.source,
            draft_probe.offset,
        )
    if prefill_log:
        logger.info(
            "recording prefill-failure 500s per row from %s, starting at byte %d",
            prefill_log,
            prefill_probe.offset,
        )

    # The smoke gate is what makes the model resident, so the served context is
    # only observable from here. `context_tokens` is written into every row, and
    # until 2026-09-02 nothing checked it against what the server loaded: a 9B
    # ran a repository task in a 4096 window while its rows claimed 131072.
    # Refuse rather than measure a truncation (#79).
    for gap in preflight.check_served_context(backends):
        raise SystemExit(f"served context is smaller than declared -- {gap}")

    # #133: claim the machine before the first trial. A batch runs for hours
    # and the restart-between-trials protocol leaves windows with no server
    # up, where a process scan truthfully reports "all clear". Released in the
    # finally below; pid liveness is what covers a SIGKILL, not this.
    if not args.no_lock:
        taken, why = preflight.acquire_lock(
            f"run.py {len(tasks)} tasks x {args.trials} trials on "
            f"{','.join(sorted(backends))}"
        )
        if not taken:
            raise SystemExit(why)
        logger.info("%s", why)
        # atexit rather than try/finally: the plausibility gate (#55) raises
        # SystemExit from inside the trial loop, and atexit covers that, a
        # clean finish and an unhandled exception alike without wrapping the
        # whole loop. It does NOT cover SIGKILL -- nothing does, which is why
        # pid liveness and not this is what makes a stale lock recoverable.
        atexit.register(lambda: logger.info("%s", preflight.release_lock()[1]))

    argv_by_backend: dict[str, str] = {}
    versions = capture_versions(
        cfg,
        backends,
        allow_unstamped=args.allow_unstamped,
        argv_by_backend=argv_by_backend,
        no_image_check_reason=args.no_image_check_reason,
    )
    versions, env_for = row_envs(
        versions, backends, argv_by_backend, server_facts, clients
    )
    # #213: a row carries the server's launch argv or says why it has none. A
    # dry run writes its rows elsewhere, so it warns instead of refusing.
    if gaps := argv_gaps(env_for, backends, args.no_argv_reason):
        if not args.dry_run:
            raise SystemExit("\n".join(gaps))
        for gap in gaps:
            logger.warning("dry run: %s", gap)

    # #1783: the server runs at the effort this backend's series ran at.
    # #1790: a SmallTide server runs with its series' settings (the argv
    # cannot show them), and with no server-side reasoning cap.
    # #1791: a REXL3 server sets an effort, and runs its series' variables
    # and worker rank.
    # #1792: a tesserax server runs an approved binary, the pinned recipe
    # checkout, no peer downloads, and its series' flags.
    earlier = results.trials(series_ledger(asked_results, server_facts))
    if (
        gaps := server_effort_gaps(env_for, backends, earlier, clients)
        + smalltide_config_gaps(env_for, backends, earlier)
        + rexl3_settings_gaps(env_for, backends, earlier)
        + tesserax_settings_gaps(env_for, backends, earlier)
    ):
        if not args.dry_run:
            raise SystemExit("\n".join(gaps))
        for gap in gaps:
            logger.warning("dry run: %s", gap)

    # #54: every target at a known commit that exists upstream, with no strays,
    # before a single trial runs. A benchmark that starts from an unknown state
    # measures nothing -- and an agent has already damaged a checkout it was
    # never pointed at. #146: or prove the sandbox clones instead, and leave
    # the operator's checkouts alone.
    setup_targets(pairs, args.targets)

    logger.info(
        "%d task(s) x %d backend(s) x %d client(s) x %d trial(s)",
        len(tasks),
        len(backends),
        len(clients),
        args.trials,
    )
    logger.info("stack: %s", ", ".join(f"{k}={v}" for k, v in sorted(versions.items())))
    # Every trustworthy row already on disk, read once: the gate calibrates
    # against this project's own record rather than anyone's claims.
    # #20: one file, one machine. The first Linux run appended 13 rows to the
    # tracked results.jsonl and nothing objected -- it surfaced only because
    # `git pull` refused to merge over them. Mixing hardware does not corrupt a
    # row, it corrupts every comparison drawn across the file, after the fact.
    foreign = results.foreign_hardware(
        results.trials(args.results),
        # #562: a remote row describes the server, so compare the server's.
        server_facts["facts"] if server_facts else preflight.machine_facts(),
    )
    if foreign and not args.allow_foreign_hardware:
        raise SystemExit(
            f"{args.results} already holds rows from other hardware: "
            + "; ".join(" / ".join(f) for f in sorted(foreign))
            + f"\nThis machine is {preflight.machine_facts().get('cpu')}. "
            "One file, one hardware baseline (#20) -- point --results at a "
            "separate tier file, or pass --allow-foreign-hardware if you have "
            "decided the mixing is correct."
        )

    # #305: the firmware and OS facts, once per segment of the ledger, before
    # the batch's first row. A remote batch reads them from the server facts
    # file written on the serving host by scripts/server_facts.py.
    if server_facts is None:
        machine_header.ensure(
            pathlib.Path(args.results),
            results.machine_dir().name,
            machine_header.collect(),
            results.now(),
            allow_other_machine=args.allow_foreign_hardware,
        )
    else:
        machine_header.remote_ensure(
            pathlib.Path(args.results),
            server_facts,
            results.now(),
            allow_other_machine=args.allow_foreign_hardware,
        )

    history = [r for r in results.trials(args.results) if not results.is_excluded(r)]
    cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
    # #366. Per-cell timeout circuit-breaker state, keyed by (backend, client).
    # A cell's planned size is every task run every trial; once enough of it has
    # run and more than half timed out, stop scheduling the rest of that cell and
    # fall through to the normal clean shutdown (lock release / repo restore
    # still happen -- nothing here bypasses cleanup).
    stops = CellStops()
    cb_planned_per_backend = len(tasks) * args.trials
    # #762. The early stop's leader, per client, chosen once from the ledger.
    task_names = [t["name"] for t in tasks]
    leaders: dict[str, screening.Leader | None] = {}
    if not args.no_early_stop and not args.dry_run:
        for client in clients:
            leaders[client] = batch_leader(
                cfg, args, history, task_names, client, versions
            )
    for trial in range(1, args.trials + 1):
        # #130: alternate which backend runs first. Throughput declines across
        # a measurement window, so a fixed order penalises whichever backend
        # always runs last. @adamlawi measured that bias on antirez/ds4#952 as
        # larger than three of the four effects being compared. Odd trials run
        # the backends in order, even trials reversed, so the drift divides
        # between them instead of landing on one. The client loop stays
        # innermost for the reason below.
        ordered = trial_order(backends, trial)
        for task in tasks:
            for position, (bname, backend) in enumerate(ordered, start=1):
                # Clients innermost: the same task runs back to back on each,
                # so server state drifts across the pair rather than between
                # two runs hours apart.
                for client in clients:
                    # #366, #762. A cell the circuit-breaker or the early stop
                    # tripped schedules no more trials; existing rows are kept
                    # and never excluded. Per client: a cell is one backend
                    # under one client, and the other client's cell runs on.
                    if stops.stopped(bname, client):
                        continue
                    _memory_gate(args.memory_gate_gib, args.timeout)
                    headroom = _headroom_gate(args)
                    # #444 step 3: the engine's own TTFT for this trial, as the
                    # change in its histogram across the trial. Scraped after
                    # the gates so nothing they send is credited to the trial.
                    ttft_url = (
                        backend.get("base_url")
                        if not args.dry_run
                        and backend.get("engine") in engine_ttft.HISTOGRAMS
                        else None
                    )
                    ttft_before = engine_ttft.scrape(ttft_url)
                    r = one_trial(
                        cfg,
                        task,
                        bname,
                        backend,
                        trial,
                        workdir,
                        args.timeout,
                        args.dry_run,
                        env_for[bname],
                        client=client,
                        client_log=client_log,
                        solutions=solutions,
                        gates=not args.no_gates,
                        run_position=position,
                        run_arms=len(ordered),
                        prepare_env_first=not args.no_prepare_env,
                        target_layout=args.targets,
                        draft_probe=draft_probe,
                        prefill_probe=prefill_probe,
                        require_draft=(
                            args.require_draft
                            if args.require_draft or args.no_require_draft
                            else require_draft_default(backends)
                        ),
                        batch=args.batch,
                        idle_watchdog=not args.no_idle_watchdog,
                        idle_stall_secs=args.idle_stall_secs,
                        idle_floor_watts=args.idle_floor_watts,
                        ledger=args.results,
                    )
                    # Inside the client loop. Outside it, only the last
                    # client's row survives and half the run vanishes.
                    # write_row validates, stamps schema_valid/schema_errors
                    # and appends. A row that violates the schema is still
                    # written -- a trial costs up to half an hour and losing one
                    # to a schema bug is worse than storing a flagged row.
                    r["finished"] = results.now()
                    r.update(
                        engine_ttft.fields(ttft_before, engine_ttft.scrape(ttft_url))
                    )
                    finish_row(r, bname, backend, headroom, args.results, args.dry_run)

                    # #55: let the batch disbelieve itself. A widely-used
                    # client collapsing on a backend that works under another
                    # client is the shape a harness bug makes -- it is what
                    # --dir produced, and it was published twice before anyone
                    # asked. Check after every trial so the alarm costs four
                    # trials rather than fifteen.
                    cell.setdefault((bname, client), []).append(r)
                    if plausibility_applies(args.allow_implausible, args.dry_run):
                        why = plausibility.implausible(
                            cell[(bname, client)], history, bname, client
                        )
                        if why:
                            logger.error("IMPLAUSIBLE: %s", why)
                            raise SystemExit("halted by the plausibility gate (#55)")

                    # #366. After every written row, ask whether this cell is
                    # timing out so persistently that scheduling more trials
                    # only burns machine-hours. Keyed by (backend, client),
                    # judged against the planned cell size (tasks x trials).
                    if not args.no_cell_circuit_breaker:
                        done_n, timeouts_n = stops.count(bname, client, r)
                        abort, reason = timeout_policy.cell_should_abort(
                            done_n,
                            cb_planned_per_backend,
                            timeouts_n,
                            min_fraction=args.cell_min_fraction,
                            timeout_fraction=args.cell_timeout_fraction,
                        )
                        if abort:
                            logger.error(
                                "CELL CIRCUIT BREAKER (%s, %s): %s",
                                bname,
                                client,
                                reason,
                            )
                            stops.stop(bname, client)

                    # #762. After every written row, ask whether this cell can
                    # still earn a place against the leader. The rows already
                    # written stay in the ledger; the stop only schedules no more.
                    lead = leaders.get(client)
                    if lead is not None and not stops.stopped(bname, client):
                        done = cell[(bname, client)]
                        stop, why = screening.should_stop(
                            done, lead, task_names, cb_planned_per_backend, args.timeout
                        )
                        if stop:
                            first_run = is_first_run(
                                args.series_run, history, bname, task_names
                            )
                            screening.write_abort(
                                args.results.with_name("screening-aborts.jsonl"),
                                batch=args.batch,
                                backend=bname,
                                client=client,
                                tasks=task_names,
                                done=done,
                                leader=lead,
                                reason=why,
                                first_run=first_run,
                                when=results.now(),
                                series_run=args.series_run,
                            )
                            logger.error(
                                "EARLY STOP (%s, %s): %s (#762)", bname, client, why
                            )
                            stops.stop(bname, client)


if __name__ == "__main__":
    main()
