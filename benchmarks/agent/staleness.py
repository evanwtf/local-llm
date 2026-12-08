"""Is anything we are measuring through out of date?

**Superseded 2026-09-28 for currency (#726).** The operator reversed the
no-refusal rule below: "it should not be 'advisory'. It should require pulling
the latest versions and using them." `benchmarks/agent/currency.py` is the gate;
`client_container.py` and `server_facts.py` refuse through it, and
`scripts/preflight_daily.py` runs it daily. The recording below still holds.

llama.cpp, Ollama, Codex and OpenCode all move several times a day. This
project records the version of every component on every row, so drift does not
corrupt old results -- but it does mean a batch started today can be measuring a
stack that upstream replaced last week, and nothing said so.

Two kinds of drift, both reported:

**Released tools** -- Ollama, Codex, OpenCode, Claude Code -- compared against
their latest upstream release.

**Source builds** -- the llama.cpp worktrees and ds4 -- compared against the
remote-tracking refs already in the local clone. That comparison is offline and
only as fresh as the last `git fetch`, which is stated rather than hidden.

Nothing here blocks a run. A version check that fails a benchmark because
GitHub is slow is worse than no version check. Every lookup is time-bounded and
every failure degrades to "unknown", which is printed -- an unparseable version
must never read as agreement, because then the operator stops looking.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import pathlib
import re
import subprocess
import time
from collections.abc import Callable, Collection, Iterable
from typing import Any

logger = logging.getLogger(__name__)

# The first run of digits-and-dots in the string. Tags arrive as "v0.33.2",
# "rust-v0.150.1", "codex-cli 0.148.0" and "2.1.251 (Claude Code)"; Ollama
# prints its version inside a warning sentence.
_NUMBERS = re.compile(r"(\d+(?:\.\d+)+)")
# Same leading numeric run, plus optional release-candidate and post-release
# suffixes such as TensorRT-LLM's `1.4.0rc4`, `1.4.0rc5`, `1.3.0rc5.post1`
# (#1475). Delimiters are `.` or `-` (or none), never whitespace, so prose
# around a version string cannot match.
_RELEASE = re.compile(
    r"(\d+(?:\.\d+)+)(?:[.-]?rc(\d+))?(?:[.-]?post(\d+))?",
    re.IGNORECASE,
)

# name -> (command to print the installed version, GitHub repo for releases)
TOOLS: dict[str, tuple[list[str], str]] = {
    "ollama": (["ollama", "--version"], "ollama/ollama"),
    "codex": (["codex", "--version"], "openai/codex"),
    "opencode": (["opencode", "--version"], ""),  # npm, see NPM_PACKAGES
    "claude": (["claude", "--version"], ""),  # npm, not a GitHub release
}

# name -> the npm package whose `latest` dist-tag is the newest release.
#
# OpenCode 2.x ships only on npm, as `@opencode/cli` (#1086). Its GitHub
# releases, the `opencode-ai` npm package and opencode.ai/install all stop at
# 1.19.0, so a check against any of them read 1.19.0 as current on
# 2026-10-14, while 2.0.26 to 2.0.29 had been out for six days.
NPM_PACKAGES: dict[str, str] = {
    "opencode": "@opencode/cli",
    "claude": "@anthropic-ai/claude-code",
}

NPM_REGISTRY = "https://registry.npmjs.org"

CACHE = pathlib.Path.home() / ".cache" / "local-llm" / "upstream-versions.json"
CACHE_TTL_SECONDS = 3600


@functools.total_ordering
@dataclasses.dataclass(frozen=True)
class ReleaseVersion:
    """Numeric release version with RC and post-release ordering (#1475).

    Ordering follows PEP 440 for the suffixes engines ship:
    `1.3.0rc5 < 1.3.0rc5.post1 < 1.3.0rc6 < 1.3.0 < 1.3.0.post1 < 1.4.0rc0 < 1.4.0`.
    Base tuples of different lengths are right-padded with zeros (`1.2 == 1.2.0`).
    """

    base: tuple[int, ...]
    rc: int | None = None
    post: int = 0

    def _pair(
        self, other: ReleaseVersion
    ) -> tuple[
        tuple[tuple[int, ...], int, int, int], tuple[tuple[int, ...], int, int, int]
    ]:
        width = max(len(self.base), len(other.base))
        a_base = self.base + (0,) * (width - len(self.base))
        b_base = other.base + (0,) * (width - len(other.base))
        return (
            (a_base, 0 if self.rc is not None else 1, self.rc or 0, self.post),
            (b_base, 0 if other.rc is not None else 1, other.rc or 0, other.post),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReleaseVersion):
            return NotImplemented
        a, b = self._pair(other)
        return a == b

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ReleaseVersion):
            return NotImplemented
        a, b = self._pair(other)
        return a < b


def parse(text: str | None) -> tuple[int, ...] | None:
    """Pull a version tuple out of whatever a tool or a tag says."""
    if not text:
        return None
    found = _NUMBERS.search(text)
    if not found:
        return None
    return tuple(int(part) for part in found.group(1).split("."))


def parse_release(text: str | None) -> ReleaseVersion | None:
    """Pull a version with optional `rcN` and `.postN` suffixes (#1475)."""
    if not text:
        return None
    found = _RELEASE.search(text)
    if not found:
        return None
    base = tuple(int(part) for part in found.group(1).split("."))
    rc = int(found.group(2)) if found.group(2) is not None else None
    post = int(found.group(3)) if found.group(3) is not None else 0
    return ReleaseVersion(base=base, rc=rc, post=post)


def compare(installed: str | None, latest: str | None) -> str:
    """One of current / behind / ahead / unknown.

    `unknown` whenever either side cannot be parsed. Never `current` -- a
    version check that cannot read a version has not agreed with anything.
    """
    a, b = parse_release(installed), parse_release(latest)
    if a is None or b is None:
        return "unknown"
    if a == b:
        return "current"
    return "behind" if a < b else "ahead"


def _output(argv: list[str], timeout: int = 15) -> str | None:
    """A command's whole output, stdout else stderr; None when it has none.

    Every line. `_run` below picks one version-bearing line, which is right
    for `--version` and wrong for a branch list or a JSON body: those lost
    every line but one (code review, 2026-10-05).
    """
    try:
        got = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out = (got.stdout or got.stderr or "").strip()
    return out or None


def _run(argv: list[str], timeout: int = 15) -> str | None:
    """One line of a command's output: the first that carries a version."""
    out = _output(argv, timeout)
    if not out:
        return None
    # The first line that actually carries a version, not simply the first
    # line. `ollama --version` leads with "could not connect to a running
    # Ollama instance" when the daemon is down and prints the version below it,
    # so taking line one reported the version as unknown on a healthy install.
    for line in out.splitlines():
        if _NUMBERS.search(line):
            return line.strip()
    return out.splitlines()[0]


def npm_latest(
    package: str, run: Callable[[list[str], int], str | None] | None = None
) -> str | None:
    """The `latest` dist-tag of an npm package, read from the registry.

    curl rather than `npm view`, so a machine without Node can still answer.
    `run(argv, timeout)` returns stdout, or None when the command failed.
    """
    url = f"{NPM_REGISTRY}/{package.replace('/', '%2f')}/latest"
    body = (run or _output)(["curl", "-fsSL", "--max-time", "20", url], 30)
    if not body:
        return None
    try:
        got = json.loads(body)
    except json.JSONDecodeError:
        return None
    version = got.get("version") if isinstance(got, dict) else None
    return version if isinstance(version, str) and parse(version) else None


def installed_versions() -> dict[str, str | None]:
    return {name: _run(argv) for name, (argv, _repo) in TOOLS.items()}


def latest_versions(offline: bool = False) -> dict[str, str | None]:
    """Latest upstream release per tool, cached for an hour.

    Cached because this runs before every batch and the answer does not change
    minute to minute. `offline` skips the network entirely and uses whatever the
    cache holds.
    """
    cached: dict[str, Any] = {}
    if CACHE.is_file():
        try:
            cached = json.loads(CACHE.read_text())
        except (OSError, json.JSONDecodeError):
            cached = {}
    fresh = time.time() - cached.get("fetched_at", 0) < CACHE_TTL_SECONDS
    if offline or fresh:
        cached_versions = cached.get("versions", {})
        if not isinstance(cached_versions, dict):
            return {}
        return {
            str(k): (v if isinstance(v, str) else None)
            for k, v in cached_versions.items()
        }

    versions: dict[str, str | None] = {}
    for name, (_argv, repo) in TOOLS.items():
        if not repo:
            package = NPM_PACKAGES.get(name)
            versions[name] = npm_latest(package) if package else None
            continue
        versions[name] = _run(
            [
                "gh",
                "release",
                "view",
                "--repo",
                repo,
                "--json",
                "tagName",
                "-q",
                ".tagName",
            ],
            timeout=20,
        )
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps({"fetched_at": time.time(), "versions": versions}))
    except OSError as exc:
        logger.debug("could not cache upstream versions: %s", exc)
    return versions


# Branch names that mean "I am following mainline". Anything else is a
# deliberate parking spot -- a PR branch, a bisect, a patched build -- and
# being behind master is its normal state, not a problem.
MAINLINE = {"main", "master", "HEAD"}


def describe_drift(
    branch: str | None, behind: int | None, tracking: str | None
) -> dict[str, Any]:
    """Is this checkout actually stale, or just parked on a branch?

    A worktree on a PR branch diverges from master by design.
    `~/git/llama.cpp-glm52pr` sits on `glm53-pr27752` because PR #27752 is not
    merged, and reporting it "9 commits behind origin/master" is noise --
    pulling would destroy the build every glm53 row depends on.

    Judge against the branch's own upstream when it has one; otherwise only
    call it stale if it claims to be following mainline.
    """
    if behind is None:
        return {"stale": False, "note": "no remote to compare"}
    if tracking:
        return {
            "stale": behind > 0,
            "note": f"{behind} behind {tracking}" if behind else "current",
        }
    if branch and branch not in MAINLINE:
        return {
            "stale": False,
            "note": f"on PR branch {branch!r}; {behind} behind master "
            f"is expected divergence, not staleness",
        }
    return {
        "stale": behind > 0,
        "note": f"{behind} behind mainline" if behind else "current",
    }


# Notification reasons that mean somebody is talking to you, most direct first.
# `ci_activity` is deliberately absent: 41 of 41 notifications on this account
# were CI noise from unrelated repos, and a check that reports those is one
# nobody reads.
NOTIFY_REASONS = (
    "mention",
    "review_requested",
    "assign",
    "author",
    "comment",
    "subscribed",
)


def interesting_notifications(
    items: Iterable[dict[str, Any]] | None,
    repos: Collection[str],
    reasons: Collection[str] = NOTIFY_REASONS,
) -> list[dict[str, Any]]:
    """Notifications from repos this project depends on, ranked by directness.

    **Read items are kept.** The ds4 mention that mattered arrived by email and
    was already marked read through the API; filtering to unread would have
    hidden the one notification worth seeing.
    """
    out = []
    for item in items or []:
        try:
            repo = item["repository"]["full_name"]
            reason = item["reason"]
            subject = item["subject"]
        except (KeyError, TypeError):
            continue
        if repo not in repos or reason not in reasons:
            continue
        out.append(
            {
                "repo": repo,
                "reason": reason,
                "unread": bool(item.get("unread")),
                "title": (subject.get("title") or "")[:80],
                "type": subject.get("type") or "",
                "updated": (item.get("updated_at") or "")[:16],
            }
        )
    order = {r: i for i, r in enumerate(reasons)}
    out.sort(key=lambda n: (order.get(n["reason"], 99), n["updated"]))
    return out


def fetch_notifications(days: int = 14) -> list[dict[str, Any]]:
    """Recent notifications including read ones. [] on any failure."""
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - days * 86400))
    out = _output(
        ["gh", "api", f"notifications?all=true&since={since}", "--paginate"], timeout=25
    )
    if not out or not out.startswith("["):
        return []
    # `--paginate` prints one JSON array per page, back to back.
    decoder = json.JSONDecoder()
    items: list[dict[str, Any]] = []
    at = 0
    try:
        while at < len(out):
            page, at = decoder.raw_decode(out, at)
            if not isinstance(page, list):
                return []
            items.extend(page)
            while at < len(out) and out[at].isspace():
                at += 1
    except json.JSONDecodeError:
        return []
    return items


def new_remote_branches(
    repo: pathlib.Path, known: set[str] | None = None, days: int = 14
) -> list[str]:
    """Remote branches updated recently that the local checkout is not on.

    ds4 is the reference implementation for this hardware and antirez ships
    fast: GLM-5.3-Flash arrived on a preview branch while this project was
    benchmarking the model on an unsupported stack, and the branch had existed
    the whole time (#38). A new branch on that remote is a signal, not noise.

    Offline -- reads refs already fetched, so it is only as fresh as the last
    `git fetch`, which `git_drift` reports separately.
    """
    out = _output(
        [
            "git",
            "-C",
            str(repo),
            "for-each-ref",
            "--sort=-committerdate",
            "--format=%(refname:short)%09%(committerdate:unix)",
            "refs/remotes",
        ]
    )
    if not out:
        return []
    import time as _time

    cutoff = _time.time() - days * 86400
    fresh = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        name, when = parts[0], int(parts[1])
        if when < cutoff or name.endswith("/HEAD"):
            continue
        short = name.split("/", 1)[-1]
        if short in {"main", "master"} or (known and short in known):
            continue
        fresh.append(short)
    return fresh


def git_drift(repo: pathlib.Path) -> dict[str, Any] | None:
    """How far behind its remote-tracking branch is this checkout?

    Offline: it reads refs already fetched, so the answer is only as fresh as
    the last fetch. `fetched_days_ago` says how stale that is, because "0
    commits behind" from a month-old fetch is not reassurance.
    """
    if not (repo / ".git").exists():
        return None
    head = _run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
    if head is None:
        return None
    behind = None
    for ref in ("origin/master", "origin/main", "upstream/master", "upstream/main"):
        got = _run(["git", "-C", str(repo), "rev-list", "--count", f"HEAD..{ref}"])
        if got and got.isdigit():
            behind = int(got)
            break
    dirty = _run(["git", "-C", str(repo), "status", "--porcelain"])
    # FETCH_HEAD is per worktree, and a worktree's `.git` is a file, so ask git
    # where this checkout's git dir is. `--git-dir`, never `--git-common-dir`:
    # the common dir holds the main repo's fetch, a confident wrong age (#259).
    git_dir = _run(["git", "-C", str(repo), "rev-parse", "--git-dir"])
    fetch_head = (repo / git_dir / "FETCH_HEAD") if git_dir else None
    age = None
    if fetch_head is not None and fetch_head.is_file():
        age = (time.time() - fetch_head.stat().st_mtime) / 86400
    branch = _run(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"])
    # `_run` falls back to stderr, and `@{u}` on a branch with no upstream
    # prints "fatal: no upstream configured". That is an absence, not a name.
    tracking = _run(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--abbrev-ref",
            "--symbolic-full-name",
            "@{u}",
        ]
    )
    if tracking and (tracking.startswith("fatal:") or " " in tracking):
        tracking = None
    verdict = describe_drift(branch, behind, tracking)
    return {
        "head": head,
        "behind": behind,
        "branch": branch,
        "dirty": bool(dirty),
        "fetched_days_ago": age,
        "stale": verdict["stale"],
        "note": verdict["note"],
    }
