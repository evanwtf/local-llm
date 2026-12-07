"""Secondary measurements taken around a trial: quality, and recall.

The oracle is binary and stays that way -- pytest passed or it did not, decided
by `results.verdict()`. Nothing here feeds into that. These are measurements
recorded *alongside* the verdict, because a benchmark where seven of eight
backends score 100% has stopped measuring anything (issue #4), and the first
question a ceiling raises is whether the passing solutions are equally good.

Three things get recorded.

**The solution itself.** Until now `run.py` deleted the worktree in a `finally`
and every trial's produced code went with it -- 398 trials, no artifact. Any
claim about which model writes better code had nothing behind it and could not
have. The patch is small; keep it.

**The repository's own gates.** ruff and mypy, configured by gmail-archive, not
by this benchmark. That matters: a rubric invented here would be a judgment,
and the harness's whole claim is that it does not judge. Counts are taken twice,
once on the excised tree and once after the agent, and reported as a delta --
gmail-archive carries 18 pre-existing mypy errors, so an absolute count would
mostly measure the repo.

**Whether the body came back verbatim.** gmail-archive was written with Claude.
Restoring a function that a model's own family authored is recall, not problem
solving, and METHODOLOGY.md flags it as the reason the hosted reference cannot
calibrate difficulty. It has never been checked. It is checkable: `excise` hands
back the exact body it removed, so compare.

Every function here is failure-tolerant on purpose. A measurement must never
take down a trial that has already cost twenty minutes of wall clock -- the same
rule `probe_server` follows. Absent is recorded as absent, never as zero: a zero
reads as "clean" and becomes a published claim.
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
import re
import subprocess
import tempfile
from typing import Any

import env_scrub
import excise
import swift_excise

logger = logging.getLogger(__name__)

# ruff and mypy are gmail-archive's own dev dependencies, declared in its
# pyproject. `uv run` inside the worktree gets the versions the repo pins.
# `swift` is a compiler-warning count for SwiftPM trees (#46). It is weaker
# than `mypy --strict`: the compiler checks types anyway, so a warning is the
# only extra signal, and a Swift delta is not comparable to a Python one.
DEFAULT_TOOLS = ["ruff", "mypy", "swift"]


def _normalize(body: str) -> str:
    """Collapse a body to what it does, ignoring how it is spaced.

    Reformatting is not a different solution. Comparing raw text would call a
    reflowed line a fresh implementation and hide exactly the recall this is
    looking for.
    """
    return " ".join(body.split())


def restored_verbatim(
    path: pathlib.Path, symbol: str, original: str, keep_docstring: bool = True
) -> bool | None:
    """Did the agent reproduce the original body?

    True means byte-for-byte modulo whitespace -- strong evidence of recall
    rather than reasoning, and the reason this benchmark cannot use a repo a
    frontier model wrote to calibrate difficulty.

    Returns None when the answer is unknowable: the agent may have left the file
    unparseable or removed the function outright. That is a failed trial, which
    the oracle already records; it is not a crash here.
    """
    # Same dispatch as run.py: the Python `ast` parser raises on Swift, which
    # would surface as `restored_verbatim: None` -- an unreadable file -- and
    # quietly lose the recall signal for a whole repository.
    reader = swift_excise if pathlib.PurePath(path).suffix == ".swift" else excise
    try:
        produced = reader.body_source(path, symbol, keep_docstring)
    except (
        OSError,
        SyntaxError,
        ValueError,
        excise.TargetNotFound,
        swift_excise.TargetNotFound,
    ) as exc:
        logger.debug("cannot read %s from %s: %s", symbol, path, exc)
        return None
    return _normalize(produced) == _normalize(original)


def save_solution(
    dest: pathlib.Path,
    name: str,
    worktree: pathlib.Path,
    *,
    base: str = "HEAD",
    tag: str = "",
) -> dict[str, Any]:
    """Keep the agent's diff, and hash it.

    The hash is the cheap half and the interesting one: identical hashes across
    trials say the model emitted the same bytes twice, which at temperature 1.0
    is worth knowing (#26). It lands in results.jsonl even when the patch file
    itself is later cleaned up.

    Patches hold repository content, so this follows `--client-log` and defaults
    outside this repo. Returns {} if anything at all goes wrong.

    `uv.lock` is excluded from the diff (#285). The oracle runs the target's own
    `test_command` -- a bare `uv run pytest -q` -- inside this worktree, and a
    bare `uv run` re-resolves the lock under the machine's global `exclude-newer`
    policy, rewriting `uv.lock` in the tree the diff is taken from. No agent
    wrote that hunk. Left in, it made every patch non-empty: an empty solution
    (the agent produced nothing) read as a real one, `solution_empty` never
    fired, and four trials across two different tasks shared one
    `solution_sha256` because the identical lock hunk was their whole content
    (#112's `solution_empty`, #278's empty-rate).

    `base` is the trial's starting sha. HEAD moves when the agent commits, and
    a committed solution then read as empty. `tag` names the run, so a later
    batch of the same cell writes a new file: the patch was named for the trial
    alone, and the next batch overwrote it under the earlier row's hash. An
    existing file is never replaced either way.
    """
    try:
        proc = subprocess.run(
            # `-- .` then exclude uv.lock at any depth: the positive pathspec is
            # required for `:(exclude)` to have something to subtract from.
            ["git", "diff", base, "--", ".", ":(exclude,glob)**/uv.lock"],
            cwd=worktree,
            # Bytes, not text: an agent's edit can hold bytes that are not
            # UTF-8, and decoding them raised out of here and ended a 42-trial
            # batch at trial 24 (#1091, 2026-10-20). The file is saved as git
            # wrote it; the text copy below is only for the shape measures.
            capture_output=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode != 0:
            logger.debug(
                "git diff failed in %s: %s",
                worktree,
                proc.stderr.decode(errors="replace").strip(),
            )
            return {}
        raw = proc.stdout
        patch = raw.decode(errors="replace")
        if not raw.strip():
            return {"solution_empty": True}
        dest.mkdir(parents=True, exist_ok=True)
        stem = f"{name}-{tag}" if tag else name
        out = dest / f"{stem}.patch"
        n = 1
        while out.exists():
            out = dest / f"{stem}.{n}.patch"
            n += 1
        out.write_bytes(raw)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("cannot save solution for %s: %s", name, exc)
        return {}
    got: dict[str, Any] = {
        "solution_patch": str(out),
        # sha256 of the bytes: for a UTF-8 patch these equal patch.encode(),
        # so hashes already in the ledgers still compare.
        "solution_sha256": hashlib.sha256(raw).hexdigest(),
    }
    # #4: when every backend passes, pass/fail has stopped separating them.
    # These are structural proxies over the lines the agent ADDED, recorded
    # beside the verdict and never feeding it. Failure here must not cost a
    # trial that already ran, so an unusable patch simply contributes nothing.
    try:
        import shape

        got.update({f"shape_{k}": v for k, v in shape.shape_of_patch(patch).items()})
    except Exception as exc:  # noqa: BLE001 -- a measurement must not halt a run
        logger.debug("shape measurement skipped for %s: %s", name, exc)
    return got


def _count_ruff(stdout: str) -> int:
    """ruff prints one line per violation, then a summary."""
    return sum(1 for ln in stdout.splitlines() if ": " in ln and ln[:1] not in " -")


def _count_mypy(stdout: str) -> int:
    return sum(1 for ln in stdout.splitlines() if ": error:" in ln)


# The compiler colours its diagnostics even into a pipe, and the colour codes
# split ": warning:". Strip SGR colours and OSC 8 hyperlinks before matching.
_ANSI = re.compile(r"\x1b\[[0-9;]*m|\x1b\]8;;[^\x1b]*\x1b\\")
_SWIFT_WARNING = re.compile(r"^(\S+:\d+:\d+): warning: ", re.MULTILINE)


def _count_swift_warnings(output: str) -> int:
    """Distinct warning locations: SwiftPM can print one warning twice."""
    return len(set(_SWIFT_WARNING.findall(_ANSI.sub("", output))))


COUNTERS = {"ruff": _count_ruff, "mypy": _count_mypy, "swift": _count_swift_warnings}
ARGV = {"ruff": ["ruff", "check", "."], "mypy": ["mypy"]}
# #46: the file suffix each tool reads. On a tree with none of them, ruff
# lints nothing and prints "All checks passed", which counts as a clean 0.
LANGUAGE = {"ruff": ".py", "mypy": ".py", "swift": ".swift"}


def gate_applies(tool: str, worktree: pathlib.Path) -> bool:
    """Does the tree track a file this tool reads?

    True for a tool with no known language, and when git cannot list the
    tree: both fall back to running the tool, as before #46.
    """
    suffix = LANGUAGE.get(tool)
    if suffix is None:
        return True
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--", f"*{suffix}"],
            cwd=worktree,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(proc.stdout.strip())


def gates(
    worktree: pathlib.Path, timeout: int, tools: list[str] | None = None
) -> dict[str, int]:
    """Run the repository's own checkers and count what they say.

    Returns a count per tool that ran. A tool that is missing, times out,
    crashes, or reads no file in the tree is absent from the result -- never
    present as 0. Read a
    missing key as "not measured", and pair the result with `delta()`.
    """
    got: dict[str, int] = {}
    for tool in tools or DEFAULT_TOOLS:
        if not gate_applies(tool, worktree):
            logger.debug("gate %s does not apply to this tree", tool)
            continue
        if tool == "swift":
            got_swift = _swift_gate(worktree, timeout)
            if got_swift is not None:
                got[tool] = got_swift
            continue
        argv = ARGV.get(tool, [tool])
        # Scrub harness shell/uv state (#1601) before setting UV_FROZEN=1 so
        # UV_PROJECT_ENVIRONMENT=/opt/harness-venv never redirects `uv run`
        # out of the trial's `.venv` and into the harness's own venv.
        env = {**env_scrub.clean_env(), "UV_FROZEN": "1"}
        env["PATH"] = env_scrub.scrub_path(
            env.get("PATH", ""), worktree, harness=env_scrub.harness_venv_bin()
        )
        try:
            proc = subprocess.run(
                ["uv", "run", *argv],
                cwd=worktree,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                check=False,
                # These gates measure the tree; they must not edit it. `uv run`
                # rewrites a tracked uv.lock whenever the installed uv resolves
                # differently from the committed lock, and `gates_before` runs
                # BEFORE the agent -- so the trial's diff is dirty before the
                # model has typed a character. See run.py:tests_pass.
                env=env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("gate %s did not run: %s", tool, exc)
            continue
        # `uv run` exits non-zero both for "tool reported problems" and for
        # "tool is not installed". Only the first has a count to read, and the
        # second must not be recorded as a clean zero.
        if proc.returncode != 0 and not proc.stdout.strip():
            logger.debug(
                "gate %s produced nothing: %s", tool, proc.stderr.strip()[:200]
            )
            continue
        counter = COUNTERS.get(tool)
        if counter is None:
            continue
        got[tool] = counter(proc.stdout)
    return got


def _swift_gate(worktree: pathlib.Path, timeout: int) -> int | None:
    """Warnings from a fresh `swift build`, or None if it did not build.

    Fresh, because an incremental build prints warnings only for the files it
    recompiles, so a before/after pair would compare different file sets. A
    cold build of ~/git/monitor took 9 s on the M5 Max. The scratch path is
    outside the tree, so the gate leaves no `.build` behind in the diff.

    A failed build is None, not a count: its warnings stop at the first error.
    """
    with tempfile.TemporaryDirectory(prefix="gate-swift-") as scratch:
        try:
            proc = subprocess.run(
                ["swift", "build", "--scratch-path", scratch],
                cwd=worktree,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("gate swift did not run: %s", exc)
            return None
    if proc.returncode != 0:
        logger.debug("gate swift: build failed: %s", proc.stderr.strip()[-200:])
        return None
    return _count_swift_warnings(proc.stdout + proc.stderr)


def delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """How much worse did the agent make it?

    Measured against the excised tree, not against zero: gmail-archive has 18
    mypy errors of its own at the pinned commit, and an absolute count would
    report the repository's debt as the model's.

    Both sides must have measured the same tools. A one-sided delta is a
    subtraction against an unknown, so this returns nothing rather than a
    number that looks meaningful.
    """
    if not before or not after or set(before) != set(after):
        return {}
    return {k: after[k] - before[k] for k in before}


def all_restored_verbatim(
    excised: list[tuple[pathlib.Path, str, str]], keep_docstring: bool = True
) -> bool | None:
    """Did every hollowed-out symbol come back unchanged?

    True only if all of them did. A task that removes two coupled functions and
    gets one back verbatim is not a recall case -- it is a solved half -- so a
    partial match reports False.

    None if any target is unreadable, because "some were verbatim and one file
    no longer parses" is not an answer worth writing down.
    """
    answers = [
        restored_verbatim(p, sym, body, keep_docstring) for p, sym, body in excised
    ]
    if not answers or None in answers:
        return None
    return all(answers)
