"""#1484: no tracked file under `logs/` publishes a home directory path.

Sweep scripts (`upstream_sweep.py`, `hf_sweep.py`, `verify_posts.py`) tee their
own output into `logs/sweeps/` and used to log `log: <abs path>`, committing
`/home/<user>/...` or `/Users/<user>/...` into the public repository on every
sweep. This guard runs in the fast pre-push gate so a regression cannot land.

A failure names the file and line only, never the matched username: the CI log
is public too.
"""

from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: Valid in both POSIX ERE (`git grep -E`) and Python `re`.
HOME_PATH = r"/(home|Users)/[^/ \t\r\n]+/"

#: Frozen historical exceptions in `logs/sweeps/` that CONVENTIONS.md forbids
#: rewriting: three early #228 benchmark logs committed before logs were split
#: by machine, and one quoted X post inside an early verify-posts archive.
#: This allowlist must never grow; it may only shrink.
ALLOWLIST_FILES = frozenset(
    {
        "logs/sweeps/bitexact-228-6c1e836-20260910T004839-0400.log",
        "logs/sweeps/run-qwen38fnds4kimat-20260912T000221Z.log",
        "logs/sweeps/stack-ab-228-6c1e836-20260910T005110-0400.log",
    }
)
ALLOWLIST_LINES = frozenset(
    {
        # Public X reply quotation by @ivanfioravanti (not the operator's home).
        "logs/sweeps/verify-posts-M5-Max-128GB-20260907T163242Z.log:132",
    }
)


def log_home_hits(pattern: str = HOME_PATH) -> list[str]:
    """Return `file:line` for each unallowed match under `logs/`.

    The matched text is stripped before returning so even `--showlocals`
    cannot print a home path in public CI output.
    """
    result = subprocess.run(
        ["git", "grep", "-I", "-n", "-E", "-e", pattern, "--", "logs/"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git grep failed with exit {result.returncode}")
    hits: list[str] = []
    for line in result.stdout.splitlines():
        loc = ":".join(line.split(":", 2)[:2])
        rel = loc.split(":", 1)[0]
        if rel in ALLOWLIST_FILES or loc in ALLOWLIST_LINES:
            continue
        hits.append(loc)
    return hits


def test_no_tracked_log_publishes_a_home_path() -> None:
    hits = log_home_hits()
    assert not hits, "home path in tracked logs/ files (file:line): " + ", ".join(
        hits[:20]
    )


def test_tee_scripts_log_repo_relative_paths() -> None:
    """Every script that tees a log with provenance must log via display_path."""
    bad: list[str] = []
    for path in sorted((ROOT / "scripts").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "provenance.tee(" not in text:
            continue
        if 'logger.info("log: %s", log_file)' in text:
            bad.append(path.relative_to(ROOT).as_posix())
    assert not bad, (
        "scripts logging raw absolute log_file instead of display_path: "
        + ", ".join(bad)
    )


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("log: /" + "home/alice/git/local-llm/logs/sweeps/a.log", True),
        ("log: /" + "Users/bob/git/local-llm/logs/sweeps/a.log", True),
        ("log: logs/sweeps/a.log", False),
        ("log: ~/bench-logs/a.log", False),
    ],
)
def test_the_home_path_pattern(text: str, hit: bool) -> None:
    assert bool(re.search(HOME_PATH, text)) is hit
