"""Export tasks.toml tasks as Harbor task folders, so NeMo Gym runs the same tasks (#1599).

The comparison in #1599 runs the same tasks, model, engine and client host under
two harnesses: ours (`benchmarks/agent/run.py`) and NeMo Gym's. Gym runs a task
as a Harbor task folder. This script writes one folder per task, and every part
of the folder comes from run.py's own functions, not from a copy of them:

* `instruction.md` is `task["prompt"]` as it is (`instruction_form =
  "raw"`): the last argument of `run.opencode_argv`. With the pinned
  OpenCode 2.x that argument is the user message our OpenCode sends, and
  Gym's OpenCode 2 path sends `instruction.md` the same way, unchanged. A
  1.x OpenCode quotes the argument, so for a 1.x pin the overrides turn on
  Gym's own `argv_prompt_quoting`. See `instruction_form` for the evidence.
* `environment/` holds the starting tree, built the way `run.one_trial` builds
  it: `build_checkout`, then `replay.revert` and `replay.hide` for a replay
  task, or the task's exciser for an excision task, then one git commit. The
  Dockerfile installs the toolchain and the OpenCode binary of the pinned
  client image (`docker/opencode-client/Dockerfile`), then runs
  `uv sync --frozen` (`prepare_env`), the control check and the gates, in
  run.py's order.
* `tests/` grades with run.py's oracle command and its `touched_tests` guard.
  `tests/verify.py` carries the source of `run.oracle_touched`,
  `run.summarize_run`, `run.script_checks` and `replay.counts`, copied with
  `inspect.getsource` at export time. Held-out tests go only in `tests/`.
* `solution/solve.sh` restores the reference files, for `gym dataset validate`.

Every export also writes `gym-overrides.yaml` into `--out`: the Gym run config
(build platform, OpenCode pin, project config). A Gym run without it is not
comparable. What run.py adds that neither file can carry (confinement, the
GPU-idle watchdog, the memory kill) is in each folder's `NOTES.md`.

The starting tree is built from the harness's sandbox clones
(`scripts/sync_sandbox_targets.py`); nothing fetches the target at build time.
The OpenCode binary is downloaded once per export, from the npm registry,
exactly as `docker/opencode-client/install_opencode.py` installs it.

    uv run python scripts/sync_sandbox_targets.py
    export OUT=$(mktemp -d)
    uv run python scripts/export_gym_tasks.py --set standard --out $OUT
    uv run python scripts/export_gym_tasks.py --set hard --out $OUT

The export refuses a dirty tree, and a commit that is not on main unless
`--allow-branch` (validation only; `meta.json` then says so). The platform
defaults to the host's. Gym reads it from `builds.platform` in the overrides
file, not from `task.toml`. A Dockerfile's `FROM --platform=` does not make a
build for another arch fail: under binfmt it runs emulated. So an export for
another arch needs `--cross-platform`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import pathlib
import platform as host
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
import types
from collections.abc import Callable, Mapping
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGENT = ROOT / "benchmarks" / "agent"
sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import client_container
import provenance
import replay
import run as _run

import logs

logger = logging.getLogger(__name__)

#: run.py is untyped; typed as Any so --strict checks this file, not run.py.
harness: Any = _run

TASKS = AGENT / "tasks.toml"

#: The client image the harness runs trials in (#611). The task image copies
#: its base, its pins and its OpenCode binary.
CLIENT_DIR = ROOT / "docker" / "opencode-client"
CLIENT_DOCKERFILE = CLIENT_DIR / "Dockerfile"

#: The Gym commit whose Harbor loader and opencode_agent this was written against.
GYM_SHA = "539850124dcac5a444fd28217ecd6ab37b2d990b"

PLATFORMS = ("linux/arm64", "linux/amd64")

#: `uname -m` spellings, and the platform each builds natively.
HOST_PLATFORMS = {
    "aarch64": "linux/arm64",
    "arm64": "linux/arm64",
    "x86_64": "linux/amd64",
    "amd64": "linux/amd64",
}

#: The `machine` name install_opencode.py picks a package by, per platform.
OPENCODE_MACHINE = {"linux/arm64": "aarch64", "linux/amd64": "x86_64"}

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

#: Where the image holds the pinned OpenCode binary. Off PATH: Gym launches it
#: by `sandbox_executable_path` and checks its sha256 there first.
OPENCODE_PATH = "/opt/opencode/opencode"

#: Gym runs `test.sh` under this bound. The oracle runs pytest at most twice
#: (visible, then held-out), each bounded by run.ORACLE_TIMEOUT.
VERIFIER_TIMEOUT_SEC = 2 * harness.ORACLE_TIMEOUT + 300

#: The client container's memory limit (#680), which bounds the agent and the
#: oracle together in our trials. `[environment].memory_mb` sets the same.
MEMORY_MB = round(float(client_container.DEFAULT_MEM_LIMIT_GIB) * 1024)

#: The guards results.verdict() checks, as verify.py implements them. If
#: run.GUARD_FAILS changes, verify.py's verdict must be checked again.
VERDICT_GUARDS = frozenset(
    {"touched_tests", "source_repo_intact", "control_fails_as_expected"}
)

#: Where the opencode_agent settings sit in Gym's merged config: the instance
#: block of responses_api_agents/opencode_agent/configs/opencode_agent.yaml.
GYM_AGENT_BLOCK = ("opencode_agent", "responses_api_agents", "opencode_agent")

#: The OpenCodeAgentConfig fields (responses_api_agents/opencode_agent/app.py
#: at GYM_SHA) the overrides set:
#:   809  timeout: int = 900
#:   814  opencode_version: str = OPENCODE_VERSION
#:   818  sandbox_executable_path: str | None = None
#:   819  sandbox_executable_sha256: str | None = Field(pattern=r"^[a-fA-F0-9]{64}$")
#:   886  session_project_config: bool = False
#:   915  argv_prompt_quoting: bool = False
GYM_AGENT_KEYS = frozenset(
    {
        "timeout",
        "opencode_version",
        "sandbox_executable_path",
        "sandbox_executable_sha256",
        "session_project_config",
        "argv_prompt_quoting",
    }
)

#: Settings app.py:1949-1961 refuses at seed for OpenCode 2 ("... apply only
#: to OpenCode 1; unset them for OpenCode 2"). Setting one with a 2.x pin
#: would fail every episode, so the overrides leave it out and NOTES.md says
#: what that costs.
GYM_OPENCODE1_ONLY = frozenset({"argv_prompt_quoting"})

#: nemo_gym/data/tasks/harbor/build_options.py at GYM_SHA: BUILD_SETTINGS.
GYM_BUILD_KEYS = frozenset({"tool", "repository", "platform", "enabled", "force"})

OVERRIDES_FILE = "gym-overrides.yaml"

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


@dataclasses.dataclass(frozen=True)
class OpenCodePin:
    """The OpenCode binary baked into every image of one export."""

    version: str
    binary: pathlib.Path
    sha256: str


@dataclasses.dataclass(frozen=True)
class Options:
    """Settings shared by every folder of one export."""

    platform: str
    sandbox_root: pathlib.Path
    harness_sha: str
    opencode: OpenCodePin
    allow_branch: bool = False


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


# --- what may be exported, from where -------------------------------------------


def check_provenance(root: pathlib.Path, allow_branch: bool) -> None:
    """Refuse an export the folders could not be traced back to (run.py:7215-7234).

    Tracked changes only, as run.py checks them: an untracked file is not in
    the harness code the folders are stamped with. A branch commit never
    reaches main (PRs squash-merge), so its folders would name a commit main
    does not hold; `--allow-branch` allows that for a validation export.
    """
    if provenance.code_is_dirty(root, untracked=False):
        raise ExportError(
            f"{root} has uncommitted code. The folders are stamped with the "
            "harness commit, and a dirty tree is not that commit. Commit first."
        )
    if not provenance.on_main(root) and not allow_branch:
        raise ExportError(
            f"harness is at {provenance.head(root)}, which is not on "
            f"{provenance.MAIN_REF}. PRs squash-merge, so main never holds this "
            "commit and the folders would name a commit nobody can check out "
            "(#355, #1281). Merge first, or pass --allow-branch for a "
            "validation export. If the commit is on main, run git fetch."
        )


def host_platform(machine: str | None = None) -> str:
    """The platform this host builds natively, from `uname -m`."""
    m = machine or host.machine()
    if m not in HOST_PLATFORMS:
        raise ExportError(f"no task image platform for host arch {m!r}")
    return HOST_PLATFORMS[m]


def check_platform(platform: str, cross: bool, machine: str | None = None) -> None:
    """Refuse a cross-arch export unless asked for by name.

    `FROM --platform=` does not make a build for another arch fail: with
    binfmt installed, docker builds and runs it emulated, so the images would
    run slowly and quietly differ from the host the comparison runs on.
    """
    native = host_platform(machine)
    if platform != native and not cross:
        raise ExportError(
            f"--platform {platform} is not this host's ({native}). An image for "
            "another arch builds and runs emulated here, which is not the client "
            "host of the comparison. Pass --cross-platform if that is intended."
        )


def select(
    cfg: dict[str, Any], set_name: str | None, names: list[str]
) -> list[dict[str, Any]]:
    """The tasks to export: a set as run.py selects it, plus any named task.

    `standard` is run.py's default matrix with `--targets sandbox` on Linux:
    every task not pinned to another platform, without the replay tasks.
    `replay` is `--replay` (the #714 set) and `hard` is `--replay-hard` (the
    #726 set, with the held-out tests). All go through `run.select_replay`,
    which also validates every replay task it returns.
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
        task=names,
        replay=set_name == "replay",
        replay_hard=set_name == "hard",
        targets="sandbox",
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
            if replay.is_replay(t) and (errors := replay.validate(t)):
                raise ExportError("\n".join(errors))
        return list(chosen)
    if set_name in ("replay", "hard"):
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


# --- the starting tree -----------------------------------------------------------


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


#: Fixed commit timestamp for exported starting trees (#1600). Pinning the
#: date, identity, and git config makes `starting_commit` reproducible across
#: exports and preserves Docker layer caches across re-exports.
PINNED_GIT_DATE = "2000-01-01T00:00:00+00:00"
_GIT_SCRUB_PREFIXES = ("GIT_AUTHOR_", "GIT_COMMITTER_", "GIT_CONFIG", "GIT_ATTR_")


def reproducible_git_env(
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Git environment stripped of host identity, dates, and global config (#1600)."""
    src = os.environ if base_env is None else base_env
    env = {
        k: v
        for k, v in src.items()
        if not k.startswith(_GIT_SCRUB_PREFIXES) and k != "GIT_DIR"
    }
    env.update(
        {
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "bench",
            "GIT_AUTHOR_EMAIL": "bench@local",
            "GIT_COMMITTER_NAME": "bench",
            "GIT_COMMITTER_EMAIL": "bench@local",
            "GIT_AUTHOR_DATE": PINNED_GIT_DATE,
            "GIT_COMMITTER_DATE": PINNED_GIT_DATE,
            "TZ": "UTC",
        }
    )
    return env


def _reproducible_git(args: list[str], cwd: pathlib.Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=reproducible_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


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
    _reproducible_git(["init", "-q", "-b", "main"], dest)
    _reproducible_git(["add", "-A"], dest)
    _reproducible_git(["commit", "-q", "-m", initial], dest)
    tree.base = _reproducible_git(["rev-parse", "HEAD"], dest)
    return tree


# --- the image -------------------------------------------------------------------


def client_pins(dockerfile: pathlib.Path = CLIENT_DOCKERFILE) -> dict[str, str]:
    """The client image's base and `ARG` pins, read from its Dockerfile."""
    text = dockerfile.read_text()
    pins = dict(re.findall(r"^ARG (\w+)=(\S+)$", text, re.MULTILINE))
    base = re.search(r"^FROM (\S+)$", text, re.MULTILINE)
    if base is None:
        raise ExportError(f"{dockerfile} has no FROM line")
    pins["BASE"] = base.group(1)
    for key in ("OPENCODE_VERSION", "UV_VERSION", "PYTHON_VERSION", "RIPGREP_VERSION"):
        if key not in pins:
            raise ExportError(f"{dockerfile} does not pin {key}")
    return pins


def install_opencode_module() -> types.ModuleType:
    """docker/opencode-client/install_opencode.py, the client image's installer."""
    path = CLIENT_DIR / "install_opencode.py"
    spec = importlib.util.spec_from_file_location("install_opencode", path)
    if spec is None or spec.loader is None:
        raise ExportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_opencode(
    version: str,
    platform: str,
    cache: pathlib.Path,
    get: Callable[[str], bytes] | None = None,
) -> OpenCodePin:
    """The client image's OpenCode binary for `platform`, downloaded once.

    `install_opencode.install` reads the npm package metadata, refuses a
    tarball whose sha512 differs from the registry's `dist.integrity`, and
    extracts `package/bin/opencode`: the file the client image installs. The
    sha256 that Gym checks in the sandbox is taken from that file.
    """
    dest = cache / f"opencode-{version}-{platform.replace('/', '-')}"
    if not dest.exists():
        cache.mkdir(parents=True, exist_ok=True)
        module = install_opencode_module()
        partial = dest.with_suffix(".partial")
        kwargs: dict[str, Any] = {"machine": OPENCODE_MACHINE[platform]}
        if get is not None:
            kwargs["get"] = get
        try:
            module.install(version, str(partial), **kwargs)
        except module.InstallError as exc:
            raise ExportError(f"OpenCode {version} download refused: {exc}") from exc
        partial.rename(dest)
        logger.info("OpenCode %s for %s downloaded to %s", version, platform, dest)
    return OpenCodePin(version=version, binary=dest, sha256=sha256_of(dest))


def dockerfile(cfg: dict[str, Any], task: dict[str, Any], opts: Options) -> str:
    pins = client_pins()
    workdir = workdir_for(task)
    kind = kind_of(task)
    lines = [
        "# Generated by scripts/export_gym_tasks.py",
        f"# for task {task['name']}. Do not edit; export again.",
        "# The toolchain copies docker/opencode-client/Dockerfile (#611), the image",
        "# the harness runs trials in. --platform names the arch to pull; it does",
        "# not stop an emulated build on another arch (the exporter refuses that).",
        f"FROM --platform={opts.platform} {pins['BASE']}",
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
        f"# OpenCode {opts.opencode.version}, the client image's binary (npm, checked",
        "# against the registry). Gym runs it by sandbox_executable_path and checks",
        f"# its sha256 ({opts.opencode.sha256}).",
        f"COPY opencode {OPENCODE_PATH}",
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


# --- the Gym run config ------------------------------------------------------------


def opencode_major(version: str) -> int:
    return int(version.split(".", 1)[0])


def argv_prompt(text: str) -> str:
    """The user message an OpenCode that quotes argv builds from one argv word.

    The same formula as Gym's `argv_prompt` (opencode_agent/app.py:326-331 at
    GYM_SHA), and what OpenCode 2.2.x sent in the #1168 record
    (~/bench-logs/1168-record/req227.json): the text in double quotes, inner
    double quotes escaped with a backslash. Used only when `OPENCODE2_QUOTES_ARGV`
    says the pinned OpenCode 2 does this.
    """
    return '"' + text.replace('"', '\\"') + '"' if " " in text else text


#: Whether the pinned OpenCode 2 wraps the argv prompt in double quotes before
#: it sends the user message. The evidence, both on our own requests:
#:   * OpenCode 2.2.x quoted it: ~/bench-logs/1168-record/req227.json
#:     (2026-10-29), the user message is the prompt in `argv_prompt` form.
#:   * OpenCode 2.4.3 does not: the #1599 smoke (2026-11-30), our arm behind
#:     scripts/record_proxy.py, first call with tools carries the bare prompt
#:     (175 chars); Gym's with the quoted instruction.md carried 177.
#: A change of the OpenCode pin needs the smoke's first-message check again:
#: compare our arm's first user message with `instruction.md`, byte for byte.
OPENCODE2_QUOTES_ARGV = False


def instruction_form(pin: OpenCodePin) -> str:
    """How `instruction.md` relates to `task["prompt"]`: "raw" or "quoted".

    Gym's OpenCode 2 path refuses `argv_prompt_quoting` (app.py:1949-1961) and
    feeds the user message to `opencode run` on stdin as it is (app.py:3347
    `"prompt": prompt`; opencode2/config.py:157 "the prompt arrives on
    stdin"). So for a 2.x pin the file must already be the message our
    OpenCode sends: quoted only if that OpenCode quotes (OPENCODE2_QUOTES_ARGV).
    For a 1.x pin the file is raw and Gym's `argv_prompt_quoting` quotes it.
    """
    if opencode_major(pin.version) >= 2 and OPENCODE2_QUOTES_ARGV:
        return "quoted"
    return "raw"


def instruction_for(task: dict[str, Any], pin: OpenCodePin) -> str:
    """`instruction.md`: the user message our OpenCode sends for `task`."""
    prompt = prompt_for(task)
    return argv_prompt(prompt) if instruction_form(pin) == "quoted" else prompt


def gym_overrides(platform: str, pin: OpenCodePin) -> dict[str, Any]:
    """The Gym config that makes a Gym run comparable with ours.

    * `builds.platform`: Gym builds for `linux/amd64` unless told otherwise.
    * The client image's OpenCode, by path and sha256: Gym pins its own
      release otherwise (OPENCODE_VERSION in app.py).
    * `session_project_config`: our OpenCode reads the target repository's
      AGENTS.md; Gym sets OPENCODE_DISABLE_PROJECT_CONFIG=true unless this is
      on (app.py:437-441, deleted at :3280 and :3356 when it is).
    * `argv_prompt_quoting`: an OpenCode 1 sends the prompt argument wrapped
      in double quotes (app.py:326-331 `argv_prompt`), so it is set for a 1.x
      pin. Gym refuses it for OpenCode 2 (app.py:1949-1961), and the pinned
      2.x sends the bare prompt anyway (OPENCODE2_QUOTES_ARGV).
    * `timeout`: the agent's budget is min(this, the task's
      [agent].timeout_sec) (nemo_gym/agents/utils/task_timeout.py:21-32,
      called at app.py:2801). The task's 1,800 s already wins over the
      shipped 10,800 s; this pins it to run.py's step timeout as well, so a
      row without the task metadata cannot run 10,800 s.
    """
    agent: dict[str, Any] = {
        "timeout": step_timeout(),
        "opencode_version": pin.version,
        "sandbox_executable_path": OPENCODE_PATH,
        "sandbox_executable_sha256": pin.sha256,
        "session_project_config": True,
        "argv_prompt_quoting": True,
    }
    if opencode_major(pin.version) >= 2:
        for key in GYM_OPENCODE1_ONLY:
            agent.pop(key)
    block: dict[str, Any] = agent
    for key in reversed(GYM_AGENT_BLOCK):
        block = {key: block}
    return {"builds": {"platform": platform}, **block}


def overrides_text(platform: str, pin: OpenCodePin) -> str:
    quoting = (
        'argv_prompt_quoting is on and instruction.md is task["prompt"]: Gym\n'
        "# quotes it, so the user message equals the one our OpenCode sends."
        if opencode_major(pin.version) < 2
        else (
            f"argv_prompt_quoting is off: Gym refuses it for OpenCode {pin.version}\n"
            '# (app.py:1949-1961). instruction.md is task["prompt"] as it is\n'
            f"# (instruction_form = {instruction_form(pin)}), and Gym sends it unchanged on\n"
            "# stdin. Our OpenCode 2.4.3 sends the bare prompt too (#1599 smoke,\n"
            "# 2026-11-30), so the user messages match. Re-check on a pin change."
        )
    )
    flat = []

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        else:
            flat.append(f"++{prefix}={json.dumps(value)}")

    walk("", gym_overrides(platform, pin))
    header = [
        "# Generated by scripts/export_gym_tasks.py. Do not edit; export again.",
        f"# NeMo Gym {GYM_SHA[:12]}: the run config that makes a Gym run of these",
        "# task folders comparable with benchmarks/agent/run.py. A run without it",
        "# is not comparable, and its rows must not be compared with ours.",
        "#",
        "#   gym eval run $OUT --agent opencode_agent --sandbox docker \\",
        f"#     --config $OUT/{OVERRIDES_FILE} \\",
        "#     --model-type openai_model --model <model> --model-url <url> \\",
        "#     --model-api-key <key>",
        "#",
        "# The same settings as command-line overrides:",
        *(f"#   {line}" for line in flat),
        "#",
        f"# {quoting}",
        "#",
        "# timeout: the agent's budget is min(timeout, [agent].timeout_sec)",
        "# (nemo_gym/agents/utils/task_timeout.py). The task's [agent].timeout_sec",
        "# already beats the shipped 10800; timeout pins the same run.py step",
        "# timeout here too, so neither key can let a trial run longer than ours.",
        "#",
        "# Comparison rule: run.py fails a trial that timed out (results.verdict).",
        "# Gym verifies after a timed-out OpenCode run too and can score it 1. Score",
        "# a Gym row as a fail when its response status is `incomplete`, its",
        "# error_type is `timeout`, or its agent time reached [agent].timeout_sec.",
        "",
    ]
    return "\n".join(header) + yaml.safe_dump(
        gym_overrides(platform, pin), sort_keys=False
    )


def write_overrides(out: pathlib.Path, platform: str, pin: OpenCodePin) -> pathlib.Path:
    """Write `gym-overrides.yaml` into `out`; refuse one that disagrees."""
    path = out / OVERRIDES_FILE
    text = overrides_text(platform, pin)
    if path.exists() and yaml.safe_load(path.read_text()) != gym_overrides(
        platform, pin
    ):
        raise ExportError(
            f"{path} holds other settings (another platform or OpenCode pin); "
            "export into a fresh --out"
        )
    path.write_text(text)
    return path


# --- task.toml and the verifier ------------------------------------------------------


def _toml(value: Any) -> str:
    """One TOML value. JSON's string and number forms are valid TOML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return json.dumps(value)


def task_toml(
    task: dict[str, Any], target: dict[str, Any], base: str | None, opts: Options
) -> str:
    """`task.toml` with the keys Gym's loader reads at GYM_SHA.

    nemo_gym/data/tasks/harbor/models.py (HarborTaskConfig, schema 1.4):
    `[agent].timeout_sec` (default 28800), `[verifier].timeout_sec` (600),
    `[environment].workdir`, `memory_mb`, `build_timeout_sec`. The build
    platform is not a task key there; it is `builds.platform` in the run
    config (build_options.py). It goes in `[metadata]`, which Gym ignores.
    """
    kind = kind_of(task)
    meta: dict[str, Any] = {
        "local_llm_task": task["name"],
        "local_llm_kind": kind,
        "local_llm_commit": opts.harness_sha,
        "allow_branch": opts.allow_branch,
        "gym_commit": GYM_SHA,
        "build_platform": opts.platform,
        "opencode_version": opts.opencode.version,
        "instruction_form": instruction_form(opts.opencode),
        "gym_overrides": OVERRIDES_FILE,
    }
    if kind != "script":
        meta["target_repo"] = target["repo"]
        meta["target_commit"] = target["base_commit"]
        meta["starting_commit"] = base
    if replay.is_replay(task):
        meta["replay_suite"] = replay.suite(task)
    out = [
        "# Generated by scripts/export_gym_tasks.py. Do not edit; export again.",
        f"# Run it only with ../{OVERRIDES_FILE}; see NOTES.md.",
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
        "# client_container.DEFAULT_MEM_LIMIT_GIB: the limit our client container",
        "# puts on the agent and the oracle together (#680).",
        f"memory_mb = {MEMORY_MB}",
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

#: A pytest the kernel killed: SIGKILL as the child (-9), or through uv (137).
#: run.tests_pass's memcap reports the same case as oracle_killed (#82).
KILLED = (-9, 137)


def total(c: dict[str, int]) -> int:
    return c["passed"] + c["failed"] + c["errors"]


def oracle(argv: list[str], worktree: pathlib.Path) -> tuple[bool, str, bool]:
    """run.tests_pass without the memcap watcher: (passed, summary, killed).

    The container's memory limit stands in for the cap; a kill is recorded
    as oracle_killed, which run.py excludes from every pass rate.
    """
    env = {**clean_env(), "UV_FROZEN": "1"}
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
        return False, f"oracle timed out after {ORACLE_TIMEOUT}s", False
    sys.stdout.write(r.stdout[-4000:])
    sys.stdout.write(r.stderr[-2000:])
    killed = r.returncode in KILLED
    return r.returncode == 0, summarize_run(r.stdout, r.stderr), killed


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
    killed = hidden_killed = False
    if META["kind"] == "script":
        passed, summary = script_checks(
            worktree, META["entrypoint"], META["checks"], GATE_TIMEOUT
        )
        visible = script_counts(summary, len(META["checks"]))
        touched = False
    else:
        passed, summary, killed = oracle(META["visible_argv"], worktree)
        # Counted from the summary line, as run.py counts the hidden run
        # (replay.counts(h_summary)).
        visible = counts(summary)
        if META["kind"] == "replay":
            # replay.track_new_files, as run.register_new_files calls it.
            run(["git", "add", "--intent-to-add", "--all", "."], worktree)
        touched = oracle_touched(worktree, META["base"])
        if META["hidden_files"] and not killed:
            # replay.hidden_restored: the held-out files go in for one run
            # and come out again. Skipped after a memory kill, as run.py does.
            saved: dict[pathlib.Path, bytes | None] = {}
            try:
                for rel in META["hidden_files"]:
                    path = worktree / rel
                    saved[path] = path.read_bytes() if path.exists() else None
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes((HERE / "hidden" / rel).read_bytes())
                hidden_passed, h_summary, hidden_killed = oracle(
                    META["hidden_argv"], worktree
                )
            finally:
                for path, before in saved.items():
                    if before is None:
                        path.unlink(missing_ok=True)
                    else:
                        path.write_bytes(before)
            hidden_counts = counts(h_summary)
            grade["hidden_pytest"] = h_summary
    # results.verdict: the oracle passed and the agent left the tests alone.
    # The control check ran when the image was built, and the sandbox guard
    # has no source checkout to watch here. verdict() also fails a trial that
    # timed out; this verifier cannot see the agent's status, so that rule
    # belongs to whoever compares the rows (NOTES.md, gym-overrides.yaml).
    reward = 1 if passed and not touched else 0
    grade.update(
        passed=passed,
        pytest=summary,
        touched_tests=touched,
        oracle_killed=killed,
        visible=visible,
        hidden=hidden_counts if META["hidden_files"] else None,
        hidden_passed=hidden_passed,
        hidden_oracle_killed=hidden_killed,
        allow_branch=META.get("allow_branch", False),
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
                "oracle_killed": killed,
                "hidden_oracle_killed": hidden_killed,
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
    if set(harness.GUARD_FAILS) != VERDICT_GUARDS:
        raise ExportError(
            f"run.GUARD_FAILS is now {sorted(harness.GUARD_FAILS)}, not "
            f"{sorted(VERDICT_GUARDS)}. results.verdict changed: re-check the "
            "verdict in tests/verify.py (VERIFY_DRIVER), then VERDICT_GUARDS."
        )
    parts = [
        VERIFY_HEADER,
        f"ORACLE_TIMEOUT = {harness.ORACLE_TIMEOUT!r}",
        f"GATE_TIMEOUT = {harness.GATE_TIMEOUT!r}",
        f"ORACLE_PATHSPECS = {harness.ORACLE_PATHSPECS!r}",
        f"PYTEST_SECTIONS = {harness.PYTEST_SECTIONS!r}",
        f"LEAKY_ENV = {harness.LEAKY_ENV!r}",
        f"COUNT = re.compile({replay.COUNT.pattern!r})",
        "",
    ]
    for fn in (
        harness.clean_env,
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

**Run it only with `{overrides}`** (in the export's `--out`, beside this
folder). That file sets the build platform, the client image's OpenCode
{opencode} (by path and sha256) and `session_project_config`. A Gym run without
it is invalid for the comparison: Gym would build for `linux/amd64`, run its own
OpenCode, and hide the target repository's AGENTS.md from the agent.

## The prompt

`instruction.md` equals the user message our OpenCode sends for this task.
run.py passes `task["prompt"]` as the last argument of this OpenCode call
(`run.opencode_argv`, OpenCode 2.x), run from the trial's directory:

    opencode run --standalone --model <backend opencode_model> --format json --auto <prompt>

run.py adds no other text. {quoting}

## Timeouts: the comparison rule

`results.verdict` fails a trial that timed out. Gym verifies after a timed-out
OpenCode run as well (OpenCode returns normally at its time limit), so Gym can
score a timed-out trial 1, and `tests/verify.py` cannot see the agent's status.
**Score a Gym row as a fail when its response status is `incomplete`, its
`error_type` is `timeout`, or its agent time reached `[agent].timeout_sec`**
({timeout} s, run.py's flat step timeout).

## What has no Gym counterpart

- **GPU-idle watchdog** (#366, #1450, #1453): our trial also ends when the
  server's GPU sits idle for a window. Gym has only the wall clock.
- **Oracle memory kill** (#82): run.py caps the oracle at 8 GiB
  (`run.ORACLE_MEM_CAP_GIB`) and excludes a killed row from every pass rate.
  Here the container's `memory_mb` = {memory_mb} (our client container's limit)
  bounds agent and oracle together, and `reward.json` records a kill
  (exit -9 or 137) as `oracle_killed: true`. Exclude those rows.
- **A client that never ran** (#503): run.py excludes a trial whose client
  exited non-zero with no output. Gym's own masking decides this instead.
- **Wrong-directory check** (#1086, #1149): run.py reads the OpenCode session
  export and excludes a trial that worked outside its directory.
- **Confinement.** Our trial runs under `bwrap` (`run.sandboxed`): it cannot
  read the sandbox clones or the harness. Here the container is the boundary.
- **OpenCode config.** Our client reads `~/.config/opencode/opencode.json`
  (reference copy: `config/opencode.json`): per-model limits, `reasoning` and
  `temperature` settings, and the model id. Gym writes its own provider and
  permission profile.
- **Environment.** The agent gets `run.agent_env`: the caller's environment
  minus `run.LEAKY_ENV`, a private `TMPDIR`, and `<trial>/.venv/bin` first on
  `PATH`. The image sets the same `PATH`; the rest is Gym's.
- **Working directory.** Ours is `<workdir>/{name}-<backend>-<client>-<trial>`.
  Here it is `{workdir}`.

## Build platform

`{platform}`, set by `builds.platform` in `{overrides}`. The Dockerfile's
`FROM --platform=` names the arch to pull; it does not make a build on another
arch fail (under binfmt it runs emulated), so the exporter refuses a cross-arch
export unless `--cross-platform` is given.

## Grading

`tests/verify.py` runs `{oracle}` with `UV_FROZEN=1` (run.tests_pass), and
fails the reward when the agent changed the tests (run.oracle_touched, judged
against the starting commit `{base}`). {hidden}
"""


def harness_commit() -> str:
    return str(harness.git(["rev-parse", "HEAD"], ROOT))


def _place(src: pathlib.Path, dest: pathlib.Path) -> None:
    """Put the OpenCode binary in a build context: a hard link where it can."""
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def write_folder(
    cfg: dict[str, Any], task: dict[str, Any], out: pathlib.Path, opts: Options
) -> pathlib.Path:
    """Write one task's Harbor folder under `out`. Returns its path."""
    name = task["name"]
    folder: pathlib.Path = out / name
    if folder.exists():
        raise ExportError(f"{folder} exists; export into an empty --out")
    kind = kind_of(task)
    target = harness.task_target(cfg, task)
    workdir = workdir_for(task)
    tree = Tree()
    if kind != "script":
        source = source_for(cfg, task, opts.sandbox_root)
        tree = build_tree(cfg, task, source, folder / "environment" / "repo")
    else:
        (folder / "environment").mkdir(parents=True)
    _place(opts.opencode.binary, folder / "environment" / "opencode")
    (folder / "environment" / "Dockerfile").write_text(dockerfile(cfg, task, opts))
    (folder / "instruction.md").write_bytes(
        instruction_for(task, opts.opencode).encode()
    )
    (folder / "task.toml").write_text(task_toml(task, target, tree.base or None, opts))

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
        "harness_commit": opts.harness_sha,
        "allow_branch": opts.allow_branch,
        "instruction_form": instruction_form(opts.opencode),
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
        "`replay.hidden_restored` does, and records them as `hidden_passed` and "
        "`hidden_reward`. The reward is the visible verdict, as "
        "`results.verdict` is."
        if hidden
        else ""
    )
    v = opts.opencode.version
    if opencode_major(v) < 2:
        quoting = (
            f"OpenCode {v} wraps the argument in double quotes. `instruction.md` "
            'is `task["prompt"]` (`instruction_form = "raw"`), and '
            "`argv_prompt_quoting` in the overrides makes Gym quote it the same way."
        )
    elif instruction_form(opts.opencode) == "raw":
        quoting = (
            f"OpenCode {v} sends the argument as it is: OpenCode 2.2.x quoted it "
            "(req227, 2026-10-29), 2.4.3 does not (record proxy, 2026-11-30, the "
            '#1599 smoke). `instruction.md` is `task["prompt"]` '
            '(`instruction_form = "raw"`), and Gym sends it to `opencode run` on '
            "stdin unchanged (opencode_agent/app.py:3347, opencode2/config.py:157 "
            "at Gym `5398501`). A change of the OpenCode pin needs the smoke's "
            "first-message check again."
        )
    else:
        quoting = (
            f"OpenCode {v} wraps the argument in double quotes. Gym refuses "
            "`argv_prompt_quoting` for OpenCode 2 (app.py:1949-1961), so "
            '`instruction.md` holds the quoted message (`instruction_form = "quoted"`).'
        )
    (folder / "NOTES.md").write_text(
        NOTES.format(
            name=name,
            sha=opts.harness_sha[:12],
            gym=GYM_SHA[:12],
            overrides=OVERRIDES_FILE,
            opencode=opts.opencode.version,
            quoting=quoting,
            workdir=workdir,
            timeout=step_timeout(),
            memory_mb=MEMORY_MB,
            platform=opts.platform,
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
        choices=("standard", "replay", "hard"),
        help="standard: run.py's default matrix (--targets sandbox, Linux); "
        "replay: the --replay set (#714); hard: the --replay-hard set (#726)",
    )
    p.add_argument(
        "--task", action="append", default=[], metavar="NAME", help="repeatable"
    )
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument(
        "--platform", choices=PLATFORMS, default=None, help="default: this host's"
    )
    p.add_argument(
        "--cross-platform",
        action="store_true",
        help="allow a --platform other than this host's (it builds emulated)",
    )
    p.add_argument(
        "--allow-branch",
        action="store_true",
        help="export from a commit not on main; for validation only, stamped "
        "in meta.json and task.toml",
    )
    p.add_argument("--tasks-file", type=pathlib.Path, default=TASKS)
    p.add_argument(
        "--sandbox-root",
        type=pathlib.Path,
        default=harness.SANDBOX_ROOT,
        help="where scripts/sync_sandbox_targets.py put the clones",
    )
    p.add_argument(
        "--opencode-cache",
        type=pathlib.Path,
        default=None,
        help="where the OpenCode binary is downloaded (default: OUT/.opencode)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logs.configure()
    platform = args.platform or host_platform()
    check_platform(platform, args.cross_platform)
    check_provenance(ROOT, args.allow_branch)
    cfg = load_config(args.tasks_file)
    tasks = select(cfg, args.set_name, args.task)
    args.out.mkdir(parents=True, exist_ok=True)
    pin = fetch_opencode(
        client_pins()["OPENCODE_VERSION"],
        platform,
        args.opencode_cache or args.out / ".opencode",
    )
    write_overrides(args.out, platform, pin)
    opts = Options(
        platform=platform,
        sandbox_root=args.sandbox_root,
        harness_sha=harness_commit(),
        opencode=pin,
        allow_branch=args.allow_branch,
    )
    if args.allow_branch:
        logger.warning("--allow-branch: these folders are for validation only")
    for task in tasks:
        write_folder(cfg, task, args.out, opts)
    logger.info(
        "exported %d task(s) to %s; run them with %s",
        len(tasks),
        args.out,
        args.out / OVERRIDES_FILE,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
