"""Scrub harness shell and virtualenv state before running target-project tools.

Both the agent (`run.agent_env`), the environment setup (`run.prepare_env`),
the oracle (`run.tests_pass`, `run.script_checks`), and the secondary quality
gates (`grade.gates`) must run inside the trial's own `.venv`, never inside
the harness's virtualenv (#579, #611, #1601).

Keeping one list here prevents `run.py` and `grade.py` from drifting apart.
"""

from __future__ import annotations

import os
import pathlib
import sys

#: Shell state and harness-only `uv` overrides that must not reach a trial,
#: its oracle, or its quality gates.
#:
#: `VIRTUAL_ENV` leaked into agent tool output (mismatched-venv warning).
#: `UV_PROJECT_ENVIRONMENT` (set to `/opt/harness-venv` in the client
#: container, #611) made `tests_pass` and `grade.gates` sync and run the
#: target project inside the harness's own venv instead of `<trial>/.venv`
#: (#1601). The other `UV_*` keys here override project discovery, interpreter
#: selection, or sync mode. Container-level `uv` locations (`UV_INSTALL_DIR`,
#: `UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR`) stay intact so `uv` finds the
#: image's pinned Python and cache.
LEAKY_ENV: tuple[str, ...] = (
    "VIRTUAL_ENV",
    "PYTHONHOME",
    "PYTHONPATH",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "UV_PROJECT_ENVIRONMENT",
    "UV_PROJECT",
    "UV_WORKING_DIR",
    "UV_CONFIG_FILE",
    "UV_PYTHON",
    "UV_NO_SYNC",
    "UV_LOCKED",
    "UV_FROZEN",
)


def harness_venv_bin() -> pathlib.Path | None:
    """The `bin/` of the virtualenv running this harness, or None outside one."""
    if sys.prefix == sys.base_prefix:
        return None
    return pathlib.Path(sys.prefix) / "bin"


def scrub_path(
    path: str,
    worktree: pathlib.Path | str | None = None,
    *,
    harness: pathlib.Path | None = None,
) -> str:
    """`PATH` for target-repo commands: harness venv out, trial `.venv` first."""
    parts = [p for p in path.split(os.pathsep) if p]
    if harness is not None:
        parts = [p for p in parts if pathlib.Path(p) != harness]
    if worktree is not None:
        venv_bin = pathlib.Path(worktree) / ".venv" / "bin"
        if venv_bin.is_dir():
            parts = [str(venv_bin), *[p for p in parts if p != str(venv_bin)]]
    return os.pathsep.join(parts)


def clean_env() -> dict[str, str]:
    """`os.environ` with every key in `LEAKY_ENV` removed.

    Every target-repo subprocess -- `prepare_env`, `agent_env`, `tests_pass`,
    `script_checks`, and `grade.gates` -- starts from this rather than raw
    `os.environ` (#611, #1601).
    """
    env = dict(os.environ)
    for key in LEAKY_ENV:
        env.pop(key, None)
    return env
