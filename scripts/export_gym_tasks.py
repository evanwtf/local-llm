"""Export tasks.toml tasks as Harbor task folders, so NeMo Gym runs the same tasks (#1599).

The comparison in #1599 runs the same tasks, model, engine and client host under
two harnesses: ours (`benchmarks/agent/run.py`) and NeMo Gym's. Gym runs a task
as a Harbor task folder. This script writes one folder per task, and every part
of the folder comes from run.py's own functions, not from a copy of them:

* `instruction.md` is the prompt argument of `run.opencode_argv`, byte for byte.
* `environment/` holds the starting tree, built the way `run.one_trial` builds
  it: `build_checkout`, then `replay.revert` and `replay.hide` for a replay
  task, or the task's exciser for an excision task, then one git commit. The
  Dockerfile installs the toolchain of the pinned client image
  (`docker/opencode-client/Dockerfile`), then runs `uv sync --frozen`
  (`prepare_env`), the control check and the gates, in run.py's order.
* `tests/` grades with run.py's oracle command and its `touched_tests` guard.
  `tests/verify.py` carries the source of `run.oracle_touched`,
  `run.summarize_run`, `run.script_checks` and `replay.counts`, copied with
  `inspect.getsource` at export time. Held-out tests go only in `tests/`.
* `solution/solve.sh` restores the reference files, for `gym dataset validate`.

What run.py adds outside the prompt (the OpenCode argv, the confinement, the
memory caps) cannot go in a task folder. Each folder's `NOTES.md` lists it.

The starting tree is built from the harness's sandbox clones
(`scripts/sync_sandbox_targets.py`); nothing fetches the target at build time.

    uv run python scripts/sync_sandbox_targets.py
    export OUT=$(mktemp -d)
    uv run python scripts/export_gym_tasks.py --set standard --out $OUT
    uv run python scripts/export_gym_tasks.py --set replay --out $OUT
    uv run python scripts/export_gym_tasks.py --task replay-defang-hidden --out $OUT

Gym reads the build platform from its run config, not from `task.toml`. Pass
`++builds.platform=linux/arm64` (or `linux/amd64`) to `gym eval run`. The
Dockerfile also pins it in `FROM --platform=`, so a build for the other
platform fails instead of running a different image.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import pathlib
import re
import shlex
import sys
import tomllib
import types
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGENT = ROOT / "benchmarks" / "agent"
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import replay
import run as _run

import logs

logger = logging.getLogger(__name__)

#: run.py is untyped; typed as Any so --strict checks this file, not run.py.
harness: Any = _run

TASKS = AGENT / "tasks.toml"

#: The client image the harness runs trials in (#611). The task image copies
#: its base and its pins, so the trial's `uv sync` resolves the same way.
CLIENT_DOCKERFILE = ROOT / "docker" / "opencode-client" / "Dockerfile"

#: The Gym commit whose Harbor loader this output was written against.
GYM_SHA = "539850124dcac5a444fd28217ecd6ab37b2d990b"

PLATFORMS = ("linux/arm64", "linux/amd64")

#: The OS a task image runs. A task pinned to another platform (the Swift
#: tasks, `platform = "darwin"`) cannot run in it.
IMAGE_OS = "linux"

#: The packages the client image installs, in its order. A test checks this
#: against CLIENT_DOCKERFILE, so the two cannot drift apart unnoticed.
APT_PACKAGES = (
    "ca-certificates",
    "curl",
    "git",
    "bubblewrap",
    "lsof",
    "procps",
    "build-essential",
    "pkg-config",
)

#: Where the verifier's own interpreter lives. It is NOT on the agent's PATH:
#: in a trial the agent has no `python3` outside the target's `.venv`, because
#: `run.trial_path` drops the harness's venv. The oracle's `python3` for a
#: script task is the harness's, so the verifier puts this one first.
VERIFIER_BIN = "/opt/verifier/bin"

#: Gym runs `test.sh` under this bound. The oracle runs pytest at most twice
#: (visible, then held-out), each bounded by run.ORACLE_TIMEOUT.
VERIFIER_TIMEOUT_SEC = 2 * harness.ORACLE_TIMEOUT + 300

#: Reference solutions for the script tasks: tasks.toml has none, because a
#: script task starts from an empty directory and has no answer to restore.
SCRIPT_SOLUTIONS = {
    "script-reverse": (
        "reverse.py",
        "import sys\n\nprint(sys.argv[1][::-1])\n",
    ),
    "script-transform": (
        "transform.py",
        (
            "import argparse\n"
            "import hashlib\n"
            "\n"
            "p = argparse.ArgumentParser()\n"
            'p.add_argument("--input", required=True)\n'
            'p.add_argument("--reverse", action="store_true")\n'
            'p.add_argument("--sort", action="store_true")\n'
            'p.add_argument("--sha256", action="store_true")\n'
            "a = p.parse_args()\n"
            "v = a.input\n"
            "if a.reverse:\n"
            "    v = v[::-1]\n"
            "if a.sort:\n"
            '    v = "".join(sorted(v))\n'
            "if a.sha256:\n"
            '    v = hashlib.sha256(v.encode("utf-8")).hexdigest()\n'
            "print(v)\n"
        ),
    ),
}


class ExportError(SystemExit):
    """A task this script refuses to export, with the reason."""


def step_timeout() -> int:
    """run.py's step timeout: its `--timeout` default (1,800 s, METHODOLOGY §10)."""
    return int(harness.build_parser().parse_args(["--backend", "b"]).timeout)


def load_config(tasks_file: pathlib.Path = TASKS) -> dict[str, Any]:
    return tomllib.loads(tasks_file.read_text())


def kind_of(task: dict[str, Any]) -> str:
    if task.get("kind") == "script":
        return "script"
    if replay.is_replay(task):
        return "replay"
    return "excise"


def select(
    cfg: dict[str, Any], set_name: str | None, names: list[str]
) -> list[dict[str, Any]]:
    """The tasks to export: a set as run.py selects it, plus any named task.

    `standard` is run.py's default matrix with `--targets sandbox` on Linux:
    every task not pinned to another platform, without the replay tasks.
    `replay` is `--replay`, the #714 set. Both go through
    `run.select_replay`, which also validates every replay task it returns.
    """
    by_name = {t["name"]: t for t in cfg["task"]}
    if unknown := [n for n in names if n not in by_name]:
        raise ExportError(
            f"unknown task(s): {', '.join(unknown)}. Known tasks: "
            f"{', '.join(sorted(by_name))}"
        )
    for n in names:
        want = by_name[n].get("platform")
        if want and want != IMAGE_OS:
            raise ExportError(
                f"task {n} is pinned to platform {want!r}; a {IMAGE_OS} image "
                "cannot run its oracle, so it is not exported"
            )
    if set_name is None and not names:
        raise ExportError("name a set (--set) or at least one task (--task)")
    args = types.SimpleNamespace(
        task=names, replay=set_name == "replay", replay_hard=False, targets="sandbox"
    )
    if set_name == "standard":
        tasks = [
            t for t in cfg["task"] if not t.get("platform") or t["platform"] == IMAGE_OS
        ]
        # select_replay drops the replay tasks unless --task names one; the
        # named tasks are added back below.
        args.task = []
        chosen = harness.select_replay(tasks, cfg, args)
        chosen += [by_name[n] for n in names if by_name[n] not in chosen]
        for t in chosen:
            if errors := replay.validate(t) if replay.is_replay(t) else []:
                raise ExportError("\n".join(errors))
        return list(chosen)
    if set_name == "replay":
        return list(harness.select_replay(cfg["task"], cfg, args))
    return list(harness.select_replay([by_name[n] for n in names], cfg, args))


def prompt_for(task: dict[str, Any]) -> str:
    """The prompt run.py hands OpenCode, read from `run.opencode_argv` itself.

    OpenCode 2.x (the pinned client) gets the prompt as the last argument. The
    model and worktree here are placeholders: neither changes the prompt.
    """
    argv = harness.opencode_argv(
        task,
        {"opencode_model": "provider/model"},
        "/workspace",
        major=harness.OPENCODE_STANDALONE_MAJOR,
    )
    prompt = argv[-1]
    if not isinstance(prompt, str):
        raise ExportError(f"{task['name']}: run.opencode_argv gave no prompt")
    return prompt


def oracle_argv(
    cfg: dict[str, Any], task: dict[str, Any], tests: list[str]
) -> list[str]:
    """The argv `run.tests_pass` runs: the task's test command, then node ids."""
    command = str(harness.task_target(cfg, task)["test_command"])
    return [*command.split(), *tests]


def workdir_for(task: dict[str, Any]) -> str:
    return f"/workspace/{task['name']}"


def source_for(
    cfg: dict[str, Any], task: dict[str, Any], sandbox_root: pathlib.Path
) -> pathlib.Path:
    """The sandbox clone the task builds from, proven to sit at its pinned commit."""
    target = harness.task_target(cfg, task)
    clone = sandbox_root / str(target["sandbox"])
    if not (clone / ".git").exists():
        raise ExportError(
            f"task {task['name']}: its target checkout {clone} is missing. Run: "
            "uv run python scripts/sync_sandbox_targets.py"
        )
    harness._sandbox_commit_ok(clone, target["base_commit"])
    return clone


@dataclasses.dataclass
class Tree:
    """What building one task's starting tree produced."""

    base: str = ""
    #: repo-relative path -> the reference bytes solve.sh puts back
    solution: dict[str, bytes] = dataclasses.field(default_factory=dict)
    #: repo-relative paths solve.sh deletes (a replay commit deleted them)
    delete: list[str] = dataclasses.field(default_factory=list)
    #: repo-relative path -> the held-out test file the verifier writes back
    hidden: dict[str, bytes] = dataclasses.field(default_factory=dict)
    hidden_ref: str | None = None
    facts: dict[str, Any] = dataclasses.field(default_factory=dict)


def build_tree(
    cfg: dict[str, Any], task: dict[str, Any], source: pathlib.Path, dest: pathlib.Path
) -> Tree:
    """Build the starting tree at `dest`, step for step as `run.one_trial` does.

    `one_trial` runs `prepare_env` between the export and the excision. Here
    that happens in the image instead; `.venv` is in the target's .gitignore,
    so the commit below holds the same files either way.
    """
    target = harness.task_target(cfg, task)
    commit = str(target["base_commit"])
    harness.build_checkout(source, commit, dest)
    tree = Tree()
    if replay.is_replay(task):
        start = task.get("span_start")
        reverted = replay.revert(source, commit, task["revert"], dest, start)
        tree.facts["reverted"] = reverted
        for rel in task["revert"]:
            content = replay.blob(source, commit, rel)
            if content is None:
                tree.delete.append(rel)
            else:
                tree.solution[rel] = content
        if hidden := task.get("hidden_tests"):
            ref = replay.resolve(source, task.get("hidden_ref") or commit)
            tree.hidden_ref = ref
            tree.facts["hidden"] = replay.hide(dest, hidden)
            if left := replay.still_visible(dest, hidden):
                raise ExportError(
                    f"task {task['name']}: hidden tests still visible after "
                    f"hiding: {', '.join(left)}"
                )
            drop = task.get("hidden_drop_imports") or ()
            for rel in replay.hidden_files(hidden):
                content = replay.blob(source, ref, rel)
                if content is None:
                    raise ExportError(
                        f"task {task['name']}: its hidden tests are missing: "
                        f"{rel} is not in {ref}"
                    )
                if drop:
                    content = replay.drop_imports(content.decode(), drop).encode()
                tree.hidden[rel] = content
        initial = "benchmark: starting state"
    else:
        keep_doc = task.get("keep_docstring", True)
        symbols = []
        for t in harness.targets(task):
            path = dest / t["file"]
            tree.solution.setdefault(t["file"], path.read_bytes())
            harness.exciser_for(t["file"])(path, t["symbol"], keep_docstring=keep_doc)
            symbols.append(t["symbol"])
        initial = f"benchmark: {', '.join(symbols)} removed"
    harness.git(["init", "-q", "-b", "main"], dest)
    harness.git(["add", "-A"], dest)
    harness.git(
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
        dest,
    )
    tree.base = str(harness.git(["rev-parse", "HEAD"], dest))
    return tree


def client_pins(dockerfile: pathlib.Path = CLIENT_DOCKERFILE) -> dict[str, str]:
    """The client image's base and `ARG` pins, read from its Dockerfile."""
    text = dockerfile.read_text()
    pins = dict(re.findall(r"^ARG (\w+)=(\S+)$", text, re.MULTILINE))
    base = re.search(r"^FROM (\S+)$", text, re.MULTILINE)
    if base is None:
        raise ExportError(f"{dockerfile} has no FROM line")
    pins["BASE"] = base.group(1)
    for key in ("UV_VERSION", "PYTHON_VERSION", "RIPGREP_VERSION"):
        if key not in pins:
            raise ExportError(f"{dockerfile} does not pin {key}")
    return pins


def dockerfile(
    cfg: dict[str, Any], task: dict[str, Any], platform: str, harness_sha: str
) -> str:
    pins = client_pins()
    workdir = workdir_for(task)
    kind = kind_of(task)
    lines = [
        f"# Generated by scripts/export_gym_tasks.py (local-llm {harness_sha[:12]})",
        f"# for task {task['name']}. Do not edit; export again.",
        "# The toolchain copies docker/opencode-client/Dockerfile (#611), the image",
        "# the harness runs trials in. OpenCode itself is left out: Gym installs its own.",
        f"FROM --platform={platform} {pins['BASE']}",
        "",
        "ENV DEBIAN_FRONTEND=noninteractive \\",
        "    PATH=/opt/uv/bin:$PATH \\",
        "    UV_INSTALL_DIR=/opt/uv/bin \\",
        "    UV_PYTHON_INSTALL_DIR=/opt/uv/python",
        "",
        "RUN apt-get update && apt-get upgrade -y \\",
        "    && apt-get install -y --no-install-recommends \\",
        f"        {' '.join(APT_PACKAGES)} \\",
        "    && rm -rf /var/lib/apt/lists/*",
        "",
        f"RUN curl -fsSL https://astral.sh/uv/{pins['UV_VERSION']}/install.sh | sh \\",
        "    && uv --version",
        "",
        'RUN arch="$(uname -m)" \\',
        (
            '    && case "$arch" in x86_64|aarch64) ;; '
            '*) echo "no ripgrep for $arch" >&2; exit 1 ;; esac \\'
        ),
        f'    && name="ripgrep-{pins["RIPGREP_VERSION"]}-${{arch}}-unknown-linux-musl" \\',
        (
            '    && url="https://github.com/BurntSushi/ripgrep/releases/download/'
            f'{pins["RIPGREP_VERSION"]}" \\'
        ),
        "    && cd /tmp \\",
        '    && curl -fsSLO "${url}/${name}.tar.gz" \\',
        '    && curl -fsSLO "${url}/${name}.tar.gz.sha256" \\',
        '    && sha256sum -c "${name}.tar.gz.sha256" \\',
        '    && tar -xzf "${name}.tar.gz" --no-same-owner \\',
        '    && install -m 0755 "${name}/rg" /usr/local/bin/rg \\',
        (
            '    && rm -rf "/tmp/${name}" "/tmp/${name}.tar.gz" '
            '"/tmp/${name}.tar.gz.sha256" \\'
        ),
        "    && rg --version",
        "",
        "# The pinned interpreter. The verifier's python3 is linked off the agent's",
        "# PATH: in a trial the agent has none outside the target's .venv.",
        f"RUN uv python install {pins['PYTHON_VERSION']} \\",
        f"    && mkdir -p {VERIFIER_BIN} \\",
        (
            f'    && ln -s "$(uv python find {pins["PYTHON_VERSION"]})" '
            f"{VERIFIER_BIN}/python3"
        ),
        "",
    ]
    if kind == "script":
        lines += [
            "# A script task starts from an empty directory: no repo, no env.",
            f"RUN mkdir -p {workdir}",
            f"WORKDIR {workdir}",
        ]
        return "\n".join(lines) + "\n"
    tests = list(task["tests"])
    control = shlex.join(["env", "UV_FROZEN=1", *oracle_argv(cfg, task, tests)])
    lines += [
        "# The starting tree: excised or reverted, held-out tests cut, one commit.",
        f"COPY repo/ {workdir}/",
        f"WORKDIR {workdir}",
        "# run.prepare_env",
        "RUN uv sync --frozen",
        "# The control check: the oracle must fail on the starting tree, or the",
        "# task proves nothing (run.one_trial refuses it as 'control passed').",
        f"RUN if {control}; then \\",
        (
            '        echo "control passed: the starting tree already passes" >&2; '
            "exit 1; fi"
        ),
        "# gates_before: run.py runs the target's ruff and mypy before the agent,",
        "# and their caches are part of the tree the agent gets.",
        "RUN env UV_FROZEN=1 uv run ruff check . >/dev/null 2>&1 || true; \\",
        "    env UV_FROZEN=1 uv run mypy >/dev/null 2>&1 || true",
        "# run.trial_path: the trial's own .venv/bin first on the agent's PATH.",
        f"ENV PATH={workdir}/.venv/bin:$PATH",
    ]
    return "\n".join(lines) + "\n"


def _toml(value: Any) -> str:
    """One TOML value. JSON's string and number forms are valid TOML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return json.dumps(value)


def task_toml(
    task: dict[str, Any],
    platform: str,
    harness_sha: str,
    target: dict[str, Any],
    base: str | None,
) -> str:
    """`task.toml` with the keys Gym's loader reads at GYM_SHA.

    nemo_gym/data/tasks/harbor/models.py (HarborTaskConfig, schema 1.4):
    `[agent].timeout_sec` (default 28800), `[verifier].timeout_sec` (600),
    `[environment].workdir`, `build_timeout_sec`. The build platform is not a
    task key there; it is `builds.platform` in the run config
    (build_options.py). It goes in `[metadata]`, which Gym reads and ignores.
    """
    kind = kind_of(task)
    meta: dict[str, Any] = {
        "local_llm_task": task["name"],
        "local_llm_kind": kind,
        "local_llm_commit": harness_sha,
        "gym_commit": GYM_SHA,
        "build_platform": platform,
    }
    if kind != "script":
        meta["target_repo"] = target["repo"]
        meta["target_commit"] = target["base_commit"]
        meta["starting_commit"] = base
    if replay.is_replay(task):
        meta["replay_suite"] = replay.suite(task)
    out = [
        "# Generated by scripts/export_gym_tasks.py. Do not edit; export again.",
        'schema_version = "1.4"',
        "",
        "[task]",
        f"name = {_toml('local-llm/' + task['name'])}",
        "description = " + _toml(f"local-llm benchmark task {task['name']} ({kind})"),
        "",
        "[metadata]",
        *(f"{k} = {_toml(v)}" for k, v in meta.items()),
        "",
        "# run.py --timeout default: the flat step timeout (METHODOLOGY.md §10).",
        "[agent]",
        f"timeout_sec = {float(step_timeout())}",
        "",
        "[verifier]",
        f"timeout_sec = {float(VERIFIER_TIMEOUT_SEC)}",
        "",
        "[environment]",
        f"workdir = {_toml(workdir_for(task))}",
        "build_timeout_sec = 600.0",
    ]
    return "\n".join(out) + "\n"


TEST_SH = """\
#!/usr/bin/env bash
# Generated by scripts/export_gym_tasks.py. Do not edit; export again.
# The oracle run.py's tests_pass() runs for task {name}:
#   {oracle}
# verify.py also applies run.oracle_touched (the touched_tests guard) and
# writes /logs/verifier/reward.txt and reward.json.
set -u
mkdir -p /logs/verifier
cd {workdir}
exec {python} -I /tests/verify.py
"""

VERIFY_HEADER = '''\
"""Grade one local-llm task the way benchmarks/agent/run.py grades a trial.

Generated by scripts/export_gym_tasks.py. Do not edit; export again. The
functions between the markers are run.py's and replay.py's own source,
copied with inspect.getsource at export time.
"""

from __future__ import annotations

import configparser
import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
META = json.loads((HERE / "meta.json").read_text())
LOGS = pathlib.Path(os.environ.get("LOCAL_LLM_VERIFIER_LOGS", "/logs/verifier"))

# --- copied from benchmarks/agent/run.py and replay.py ---------------------
'''

VERIFY_DRIVER = '''
# --- end of copied source ----------------------------------------------------


def total(c: dict[str, int]) -> int:
    return c["passed"] + c["failed"] + c["errors"]


def oracle(argv: list[str], worktree: pathlib.Path) -> tuple[bool, str, dict[str, int]]:
    """run.tests_pass without the memory cap: (passed, summary, counts)."""
    env = {**os.environ, "UV_FROZEN": "1"}
    try:
        r = subprocess.run(
            argv,
            cwd=worktree,
            env=env,
            timeout=ORACLE_TIMEOUT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"oracle timed out after {ORACLE_TIMEOUT}s", counts("")
    sys.stdout.write(r.stdout[-4000:])
    sys.stdout.write(r.stderr[-2000:])
    return r.returncode == 0, summarize_run(r.stdout, r.stderr), counts(
        r.stdout + "\\n" + r.stderr
    )


def script_counts(summary: str, n: int) -> dict[str, int]:
    """Checks passed, from script_checks' summary line."""
    if m := re.match(r"(\\d+)/(\\d+) checks passed", summary):
        return {"passed": int(m[1]), "failed": 0, "skipped": 0, "errors": 0}
    if m := re.match(r"(\\d+)/(\\d+) failed", summary):
        return {"passed": n - int(m[1]), "failed": int(m[1]), "skipped": 0, "errors": 0}
    return {"passed": 0, "failed": n, "skipped": 0, "errors": 0}


def main() -> int:
    worktree = pathlib.Path(META["workdir"])
    # The oracle's python3 is the harness's own (run.script_checks runs
    # `python3`), never the agent's: put the verifier's interpreter first.
    os.environ["PATH"] = META["verifier_bin"] + os.pathsep + os.environ["PATH"]
    grade: dict[str, Any] = {"task": META["task"]}
    hidden_counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    hidden_passed = None
    if META["kind"] == "script":
        passed, summary = script_checks(
            worktree, META["entrypoint"], META["checks"], GATE_TIMEOUT
        )
        visible = script_counts(summary, len(META["checks"]))
        touched = False
    else:
        passed, summary, visible = oracle(META["visible_argv"], worktree)
        if META["kind"] == "replay":
            # replay.track_new_files, as run.register_new_files calls it.
            run(["git", "add", "--intent-to-add", "--all", "."], worktree)
        touched = oracle_touched(worktree, META["base"])
        if META["hidden_files"]:
            # replay.hidden_restored: the held-out files go in for one run
            # and come out again.
            saved: dict[pathlib.Path, bytes | None] = {}
            try:
                for rel in META["hidden_files"]:
                    path = worktree / rel
                    saved[path] = path.read_bytes() if path.exists() else None
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes((HERE / "hidden" / rel).read_bytes())
                hidden_passed, h_summary, hidden_counts = oracle(
                    META["hidden_argv"], worktree
                )
            finally:
                for path, before in saved.items():
                    if before is None:
                        path.unlink(missing_ok=True)
                    else:
                        path.write_bytes(before)
            grade["hidden_pytest"] = h_summary
    # results.verdict: the oracle passed and the agent left the tests alone.
    # The control check ran when the image was built, and the sandbox guard
    # has no source checkout to watch here.
    reward = 1 if passed and not touched else 0
    grade.update(
        passed=passed,
        pytest=summary,
        touched_tests=touched,
        visible=visible,
        hidden=hidden_counts if META["hidden_files"] else None,
        hidden_passed=hidden_passed,
        reward=reward,
    )
    hidden_reward = 1 if hidden_passed and not touched else 0
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "reward.txt").write_text(f"{reward}\\n")
    (LOGS / "reward.json").write_text(
        json.dumps(
            {
                "reward": reward,
                "visible_passed": visible["passed"],
                "visible_total": total(visible),
                "hidden_passed": hidden_counts["passed"],
                "hidden_total": total(hidden_counts),
                "hidden_reward": hidden_reward,
                "touched_tests": int(touched),
            }
        )
        + "\\n"
    )
    (LOGS / "grade.json").write_text(json.dumps(grade, indent=2) + "\\n")
    sys.stdout.write(f"reward {reward}: {summary}\\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def verify_source() -> str:
    """tests/verify.py: the copied run.py source, then a small driver."""
    parts = [
        VERIFY_HEADER,
        f"ORACLE_TIMEOUT = {harness.ORACLE_TIMEOUT!r}",
        f"GATE_TIMEOUT = {harness.GATE_TIMEOUT!r}",
        f"ORACLE_PATHSPECS = {harness.ORACLE_PATHSPECS!r}",
        f"PYTEST_SECTIONS = {harness.PYTEST_SECTIONS!r}",
        f"COUNT = re.compile({replay.COUNT.pattern!r})",
        "",
    ]
    for fn in (
        harness.run,
        harness.git,
        harness._pytest_section,
        harness.oracle_touched,
        harness.summarize_run,
        harness.script_checks,
        replay.counts,
    ):
        parts.append("\n" + inspect.getsource(fn))
    return "\n".join(parts) + VERIFY_DRIVER


SOLVE_SH = """\
#!/usr/bin/env bash
# Generated by scripts/export_gym_tasks.py. Do not edit; export again.
# The reference solution: {what}.
# `gym dataset validate` plays it and expects reward 1.
set -eu
cd {workdir}
# -r, not -a: -a would copy the owner of /solution onto the workdir, and git
# then refuses a repository another user owns.
cp -r /solution/files/. ./
{delete}"""


NOTES = """\
# {name}: what run.py does that this folder cannot carry

Generated by `scripts/export_gym_tasks.py` from local-llm `{sha}`, for NeMo Gym
`{gym}`. Do not edit; export again.

`instruction.md` is the prompt, byte for byte. Our harness sends it as the last
argument of this OpenCode call (`run.opencode_argv`, OpenCode 2.x), from the
trial's directory:

    opencode run --standalone --model <backend opencode_model> --format json --auto <prompt>

run.py adds no other text to the prompt. These parts of a trial are not in the
folder, so Gym's run differs from ours on each:

- **OpenCode config.** Our client reads `~/.config/opencode/opencode.json`
  (reference copy: `config/opencode.json`): per-model limits, `reasoning` and
  `temperature` settings, and the model id. Gym writes its own provider and
  permission profile.
- **System prompt and tools.** OpenCode's own, at the version the client image
  pins (`client-versions.toml`, `docker/opencode-client/Dockerfile`). Gym pins
  its own OpenCode version.
- **Confinement.** Our trial runs under `bwrap` (`run.sandboxed`): it cannot
  read the sandbox clones or the harness. Here the container is the boundary.
- **Memory caps.** `run.CLIENT_MEM_CAP_GIB` on the client and 8 GiB
  (`run.ORACLE_MEM_CAP_GIB`) on the oracle. The verifier here has no cap.
- **Environment.** The agent gets `run.agent_env`: the caller's environment
  minus `run.LEAKY_ENV`, a private `TMPDIR`, and `<trial>/.venv/bin` first on
  `PATH`. The image sets the same `PATH`; the rest is Gym's.
- **Working directory.** Ours is `<workdir>/{name}-<backend>-<client>-<trial>`.
  Here it is `{workdir}`.
- **Step timeout.** {timeout} s of wall clock for the client, plus our GPU-idle
  stall watchdog (#366). Gym's `[agent].timeout_sec` is the same {timeout} s,
  with no watchdog.
- **Build platform.** `{platform}`. Gym takes it from the run config: pass
  `++builds.platform={platform}`. The Dockerfile pins it in `FROM`, so a build
  for another platform fails.

Grading: `tests/verify.py` runs `{oracle}` with `UV_FROZEN=1` (run.tests_pass),
and fails the reward when the agent changed the tests (run.oracle_touched,
judged against the starting commit `{base}`). {hidden}
"""


def harness_commit() -> str:
    return str(harness.git(["rev-parse", "HEAD"], ROOT))


def write_folder(
    cfg: dict[str, Any],
    task: dict[str, Any],
    out: pathlib.Path,
    platform: str,
    sandbox_root: pathlib.Path,
    harness_sha: str,
) -> pathlib.Path:
    """Write one task's Harbor folder under `out`. Returns its path."""
    name = task["name"]
    folder: pathlib.Path = out / name
    if folder.exists():
        raise ExportError(f"{folder} exists; export into an empty --out")
    kind = kind_of(task)
    target = harness.task_target(cfg, task)
    prompt = prompt_for(task)
    workdir = workdir_for(task)
    tree = Tree()
    if kind != "script":
        source = source_for(cfg, task, sandbox_root)
        tree = build_tree(cfg, task, source, folder / "environment" / "repo")
    else:
        (folder / "environment").mkdir(parents=True)
    (folder / "environment" / "Dockerfile").write_text(
        dockerfile(cfg, task, platform, harness_sha)
    )
    (folder / "instruction.md").write_bytes(prompt.encode())
    (folder / "task.toml").write_text(
        task_toml(task, platform, harness_sha, target, tree.base or None)
    )

    tests_dir = folder / "tests"
    tests_dir.mkdir()
    hidden = list(task.get("hidden_tests") or [])
    visible_argv = [] if kind == "script" else oracle_argv(cfg, task, task["tests"])
    hidden_argv = oracle_argv(cfg, task, hidden) if hidden else []
    meta: dict[str, Any] = {
        "task": name,
        "kind": kind,
        "workdir": workdir,
        "base": tree.base or None,
        "visible_argv": visible_argv,
        "hidden_argv": hidden_argv,
        "hidden_files": sorted(tree.hidden),
        "hidden_ref": tree.hidden_ref,
        "entrypoint": task.get("entrypoint"),
        "checks": task.get("checks"),
        "verifier_bin": VERIFIER_BIN,
    }
    (tests_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for rel, content in tree.hidden.items():
        path = tests_dir / "hidden" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (tests_dir / "verify.py").write_text(verify_source())
    oracle_text = shlex.join(visible_argv) if visible_argv else "run.script_checks"
    (tests_dir / "test.sh").write_text(
        TEST_SH.format(
            name=name,
            oracle=oracle_text,
            workdir=shlex.quote(workdir),
            python=f"{VERIFIER_BIN}/python3",
        )
    )
    (tests_dir / "test.sh").chmod(0o755)

    solution = dict(tree.solution)
    delete = list(tree.delete)
    what = {
        "excise": "the original bodies, as the files stood at the base commit",
        "replay": "every reverted file as the task's commit has it",
        "script": "a reference script",
    }[kind]
    if kind == "script":
        if name in SCRIPT_SOLUTIONS:
            entry, text = SCRIPT_SOLUTIONS[name]
            solution[entry] = text.encode()
        else:
            logger.warning("%s: no reference script; exported without solution/", name)
    if solution or delete:
        files = folder / "solution" / "files"
        for rel, content in solution.items():
            path = files / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        files.mkdir(parents=True, exist_ok=True)
        rm = "".join(f"rm -f -- {shlex.quote(rel)}\n" for rel in delete)
        solve = folder / "solution" / "solve.sh"
        solve.write_text(
            SOLVE_SH.format(what=what, workdir=shlex.quote(workdir), delete=rm)
        )
        solve.chmod(0o755)

    hidden_note = (
        f"The {len(hidden)} held-out tests are only in `tests/hidden/` (from "
        f"`{tree.hidden_ref}`); the verifier writes them back for one run, as "
        "`replay.hidden_restored` does, and records them as `hidden_passed`. "
        "The reward is the visible verdict, as `results.verdict` is."
        if hidden
        else ""
    )
    (folder / "NOTES.md").write_text(
        NOTES.format(
            name=name,
            sha=harness_sha[:12],
            gym=GYM_SHA[:12],
            workdir=workdir,
            timeout=step_timeout(),
            platform=platform,
            oracle=oracle_text,
            base=tree.base[:12] or "none: a script task has no repository",
            hidden=hidden_note,
        )
    )
    logger.info("%s: exported (%s) to %s", name, kind, folder)
    return folder


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument(
        "--set",
        dest="set_name",
        choices=("standard", "replay"),
        help="standard: run.py's default matrix (--targets sandbox, Linux); "
        "replay: the --replay set (#714)",
    )
    p.add_argument(
        "--task", action="append", default=[], metavar="NAME", help="repeatable"
    )
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--platform", choices=PLATFORMS, default="linux/arm64")
    p.add_argument("--tasks-file", type=pathlib.Path, default=TASKS)
    p.add_argument(
        "--sandbox-root",
        type=pathlib.Path,
        default=harness.SANDBOX_ROOT,
        help="where scripts/sync_sandbox_targets.py put the clones",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logs.configure()
    cfg = load_config(args.tasks_file)
    tasks = select(cfg, args.set_name, args.task)
    args.out.mkdir(parents=True, exist_ok=True)
    sha = harness_commit()
    for task in tasks:
        write_folder(cfg, task, args.out, args.platform, args.sandbox_root, sha)
    logger.info("exported %d task(s) to %s", len(tasks), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
