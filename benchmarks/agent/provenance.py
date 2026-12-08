"""One place that answers "which code produced this line?".

Rows in results.jsonl have carried provenance since `273c499`. Nothing else
did: log lines, tool output and test runs were all unattributable, so any
figure pasted into an issue or a commit message could not be traced back to the
code that computed it. This project has published three sets of numbers that
measured its own bugs; an unattributable number is how that survives review.

Every entry point calls `configure()` instead of `logging.basicConfig`, which
stamps the harness commit into each line:

    2026-09-01T07:12:03-0400 INFO [a1b2c3d] preflight: 0.0 GiB held by model servers

A `-dirty` suffix means the working tree had uncommitted changes, so the line
was produced by code that exists nowhere but this machine.

The timestamp shape is not this module's to choose -- it comes from
`scripts/lib/logs.py`, so a log line and a ledger row carry the same instant
format and can be read against each other.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import pathlib
import re
import subprocess
import sys
import time
from typing import TextIO

HERE = pathlib.Path(__file__).resolve().parent
UNKNOWN = "nogit"

# The timestamp format has exactly one owner, and it is not here. A second
# copy of a format string is a copy that drifts -- see the three copies of
# the Metal route markers that disagreed for months without anything failing.
sys.path.insert(0, str(HERE.parent.parent / "scripts" / "lib"))
import logs


def _git(*args: str, cwd: pathlib.Path = HERE) -> str | None:
    try:
        r = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


# Files a run legitimately appends to. A benchmark writes results.jsonl, so
# treating that as "dirty" would flag every run after the first and the flag
# would stop meaning anything. `-dirty` must mean the CODE is uncommitted.
DATA_SUFFIXES = (".jsonl", ".log", ".csv")

# Directories a run writes its own output into. An engine A/B creates
# benchmarks/ds4/<prefix>-runN as it goes, and git reports an untracked
# DIRECTORY -- "benchmarks/ds4/pr964-rerun-run1/" -- which no suffix rule can
# match. Every row of every A/B therefore carried `-dirty`, naming the run's
# own output as uncommitted code. That is the same defect as harness_dirty on
# results.jsonl: a flag set on every row it appears on says nothing.
DATA_PREFIXES = ("benchmarks/ds4/",)

# What a run writes inside its output directory, besides DATA_SUFFIXES. The
# prefix rule used to excuse every path under it, so a staged edit to a
# script there -- benchmarks/ds4/266-mtp-history-repro/repro.py -- left the
# tree "clean". Now the prefix excuses an untracked run directory and these
# output files only; code under it counts like code anywhere else.
OUTPUT_SUFFIXES = (".txt", ".json", ".md", ".count", ".trace")


def code_is_dirty(cwd: pathlib.Path, *, untracked: bool = True) -> bool:
    """Uncommitted CODE, ignoring the data files a run appends to.

    `untracked=False` also ignores files git has never seen. A run writes its
    own output directory inside the tree -- benchmarks/ds4/<prefix>-runN -- so
    by its second repetition the tree is "dirty" because of the run asking the
    question. A pin that refuses on that refuses every multi-run A/B.
    """
    args = ["status", "--porcelain"]
    if not untracked:
        args.append("--untracked-files=no")
    status = _git(*args, cwd=cwd)
    if not status:
        return False
    for line in status.splitlines():
        # Split on whitespace rather than slicing columns: `_git` strips the
        # output, which eats the leading space of a first " M path" line and
        # shifts every column by one.
        code, _, rest = line.strip().partition(" ")
        path = rest.strip().strip('"')
        # A rename is "old -> new"; judge the destination.
        path = path.split(" -> ")[-1]
        if path.startswith(DATA_PREFIXES):
            # git collapses a new run's output to one untracked directory.
            if code == "??" and path.endswith("/"):
                continue
            if path.endswith(DATA_SUFFIXES + OUTPUT_SUFFIXES):
                continue
            return True
        if not path.endswith(DATA_SUFFIXES):
            return True
    return False


@functools.cache
def head(cwd: pathlib.Path = HERE) -> str:
    """Short HEAD, with `-dirty` when uncommitted CODE is present.

    Data files a run appends to (`.jsonl`, `.log`) do not count: the first
    trial of any batch modifies results.jsonl, and a flag that fires on every
    run is a flag nobody reads.

    Cached: read once per process, so a commit made mid-run cannot make two
    lines from the same run disagree.
    """
    sha = _git("rev-parse", "--short=7", "HEAD", cwd=cwd)
    if sha is None:
        return UNKNOWN
    return f"{sha}-dirty" if code_is_dirty(cwd) else sha


#: The ref a live run's commit must be reachable from. PRs squash-merge
#: (2026-10-27, #1281), so a branch commit never reaches main: a row stamped
#: with one names a commit main does not hold -- #355's orphans, on every PR.
MAIN_REF = "origin/main"


def on_main(cwd: pathlib.Path = HERE) -> bool:
    """True when HEAD is `origin/main` or one of its ancestors.

    False outside a repo, with no `origin/main`, or on a commit main does not
    hold. It reads the local ref and does not fetch, so a stale `origin/main`
    refuses a newer commit of main; `git fetch` fixes that.
    """
    return _git("merge-base", "--is-ancestor", "HEAD", MAIN_REF, cwd=cwd) is not None


@functools.cache
def machine_slug() -> str:
    """A compact machine token, e.g. `M5-Max-128GB` or `Ryzen9-7900X-RTX3080Ti`.

    Goes on every log line. A line reading `[abc1234]` could have come from
    either machine; a run on DeepSeek on the MacBook must never be mistakable
    for one on ornith on the Linux box with a 3080 Ti.
    """
    try:
        import sys as _sys

        _sys.path.insert(0, str(REPO / "scripts"))
        import hardware_id

        facts, platform = hardware_id.facts_for_this_machine()
        return hardware_id.short_slug(facts, platform) or "unknown-machine"
    except Exception:  # noqa: BLE001 -- a stamp must never take a run down
        return "unknown-machine"


#: How long a draft-path reading is reused before the process is asked again.
#: NOT functools.cache: an A/B restarts the server between sweeps with
#: different flags, and a permanently cached reading would report the first
#: arm's state for the whole run -- worse than not reporting it at all. A
#: restart is followed by a model load and a readiness wait measured in tens of
#: seconds, so a window this size is invisible in practice while costing one
#: probe per ten seconds instead of one per log line.
_PLD_TTL_SECONDS = 10.0
_pld_cache: tuple[float, str] | None = None
_engine_cache: tuple[float, str] | None = None


def pld_now() -> str:
    """The draft path of the resident mlx-serve, as "on", "off" or "n/a".

    #191 ran for three and a half hours before anyone established that one arm
    was speculating and the other was not; the fact existed only in server logs
    and the harness's own warning pointed the other way (#222). Putting it on
    every line means no future analysis has to reconstruct it.

    "n/a" means no mlx-serve is running. It is not "off" and must never be
    read as "off".
    """
    global _pld_cache
    now = time.monotonic()
    if _pld_cache is not None and now - _pld_cache[0] < _PLD_TTL_SECONDS:
        return _pld_cache[1]
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import engine_identity

        state = engine_identity.pld_state()
    except Exception:  # noqa: BLE001 -- a stamp must never take a run down
        state = "n/a"
    _pld_cache = (now, state)
    return state


def engine_now() -> str:
    """The resident engine build, as "<name>/<sha-or-version>".

    Same TTL as the draft path and for the same reason: an A/B restarts the
    server between sweeps, and a permanently cached reading would name the
    first arm's build on every line of the run.
    """
    global _engine_cache
    now = time.monotonic()
    if _engine_cache is not None and now - _engine_cache[0] < _PLD_TTL_SECONDS:
        return _engine_cache[1]
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import engine_identity

        got = engine_identity.running_engine()
    except Exception:  # noqa: BLE001 -- a stamp must never take a run down
        got = "unknown"
    _engine_cache = (now, got)
    return got


class _Stamp(logging.Filter):
    """Attach the harness commit, the machine and the draft path to a record."""

    def __init__(self, value: str) -> None:
        super().__init__()
        self.value = value

    def filter(self, record: logging.LogRecord) -> bool:
        record.harness = self.value
        record.machine = machine_slug()
        record.pld = pld_now()
        record.engine = engine_now()
        return True


def configure(
    level: int = logging.INFO,
    *,
    stream: TextIO | None = None,
    show_name: bool = False,
) -> str:
    """Configure root logging so every line names the code that wrote it.

    Returns the stamp, so a caller can print it somewhere else too.
    """
    stamp = head()
    name = "%(name)s " if show_name else ""
    logging.basicConfig(
        level=level,
        stream=stream or sys.stdout,
        format=f"%(asctime)s {name}%(levelname)s [%(harness)s@%(machine)s %(engine)s pld=%(pld)s] %(message)s",
        datefmt=logs.DATEFMT,
        force=True,
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(_Stamp(stamp))
    return stamp


def fingerprint(path: pathlib.Path) -> str:
    """Identify a data file by content, not by mtime or by path.

    Generated documents record this rather than the HEAD commit: a table is a
    function of the data, so stamping it with a commit that changes on every
    unrelated edit would churn the file and train people to ignore the diff.
    """
    if not path.exists():
        return "absent"
    raw = path.read_bytes()
    # Lines, less any record about the file (#305): a machine header is not a
    # row. Only lines naming the key are parsed, so the common case stays a
    # byte count.
    records = sum(
        1 for line in raw.splitlines() if b'"record"' in line and _is_record_line(line)
    )
    rows = raw.count(b"\n") - records
    return f"{rows} rows, sha256 {hashlib.sha256(raw).hexdigest()[:12]}"


def _is_record_line(line: bytes) -> bool:
    try:
        obj = json.loads(line)
    except ValueError:
        return False
    return isinstance(obj, dict) and "record" in obj


# --- the banner every script prints -----------------------------------------
#
# A script's output is evidence. Six weeks on, a pasted table cannot be
# re-derived unless it says which code, which machine, which engine builds and
# which moment produced it -- and this project has twice published numbers that
# measured something other than what the reader assumed.
#
# `configure()` stamps the harness commit onto every LINE. This stamps the
# context onto every RUN, once, at the top.


@functools.cache
def _cmd(*argv: str) -> str | None:
    """First line of a command's stdout, or None. Never raises, never blocks."""
    try:
        r = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out = (r.stdout or "").strip().splitlines()
    return out[0].strip() if out and r.returncode == 0 else None


@functools.cache
def engine_versions() -> dict[str, str]:
    """Which engine builds are installed right now. Best effort, cached.

    Absent engines are omitted rather than reported as unknown: a machine
    without ds4 is not a machine with a broken ds4.
    """
    got: dict[str, str] = {}
    for name, root in (
        ("llama.cpp", pathlib.Path.home() / "git/llama.cpp"),
        ("ds4", pathlib.Path.home() / "git/ds4"),
    ):
        if (root / ".git").exists():
            sha = _git("rev-parse", "--short", "HEAD", cwd=root)
            if sha:
                got[name] = sha
    ollama = _cmd("ollama", "--version")
    if ollama:
        got["ollama"] = ollama.replace("ollama version is ", "")
    opencode = _cmd("opencode", "--version")
    if opencode:
        got["opencode"] = opencode
    return got


def banner(log: logging.Logger, *, engines: bool = True, extra: str = "") -> None:
    """Log who, what, where and when, once, at the start of a run.

    `engines=False` for tools that touch no model -- reading X posts does not
    need llama.cpp's commit, and the subprocess calls are not free.
    """
    import datetime as _dt

    now = _dt.datetime.now(_dt.UTC)
    local = now.astimezone()
    log.info(
        "%s (%s) | harness %s%s",
        now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        local.strftime("%H:%M:%S %Z"),
        head(),
        f" | {extra}" if extra else "",
    )

    try:  # preflight imports this module, so import it lazily to avoid a cycle
        import preflight

        facts = preflight.machine_facts()
    except Exception:  # noqa: BLE001 -- a banner must never take a run down
        facts = {}
    if facts:
        bits = [
            f"{facts.get('arch', '?')}",
            facts.get("cpu", "?"),
            f"{facts.get('cpu_count', '?')} cores",
            f"{facts.get('memory_gib', '?')} GiB",
        ]
        if facts.get("gpu") and facts["gpu"] != facts.get("cpu"):
            bits.append(facts["gpu"])
        if facts.get("metal_ceiling_gib"):
            raised = " raised" if facts.get("metal_ceiling_raised") else " stock"
            bits.append(f"Metal ceiling {facts['metal_ceiling_gib']} GiB{raised}")
        bits.append(f"confinement {facts.get('confinement', '?')}")
        log.info("  machine: %s", ", ".join(str(b) for b in bits))

    if engines:
        got = engine_versions()
        if got:
            log.info(
                "  stack:   %s", " | ".join(f"{k} {v}" for k, v in sorted(got.items()))
            )


# --- keeping the output ------------------------------------------------------

REPO = HERE.parent.parent


def log_path(script: str, *, machine_specific: bool = True) -> pathlib.Path:
    """Where this script's output is kept, so it can be read again later.

    Machine-specific output lives under the machine's own directory (#85):
    a preflight or a benchmark report only means anything next to the hardware
    that produced it. Sweeps do not -- what the field looked like on a given
    day is the same fact on either machine, so they are shared.

    One file per run, named for the UTC minute, so a day's runs sort and
    nothing is overwritten.
    """
    import datetime as _dt

    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = machine_slug()
    if machine_specific:
        try:
            import sys as _sys

            _sys.path.insert(0, str(REPO / "scripts"))
            import hardware_id

            facts, platform = hardware_id.facts_for_this_machine()
            machine = hardware_id.directory_name(facts, platform)
        except Exception:  # noqa: BLE001 -- never take a run down over a filename
            machine = "unknown-machine"
        base = REPO / "hardware" / machine / "logs"
    else:
        base = REPO / "logs" / "sweeps"
    # The slug is in the name as well as the directory: a file copied out of
    # its directory must still say which machine wrote it.
    return base / f"{script}-{slug}-{stamp}.log"


_HOME_RE = re.compile(r"^/(?:home|Users)/[^/]+(?=/|$)")


def display_path(path: pathlib.Path, *, repo: pathlib.Path | None = None) -> str:
    """Repo-relative path for logging, never exposing a user's home directory (#1484).

    `tee()` writes the script's own `log: ...` line into the committed log file.
    Logging the absolute path put `/home/<user>/...` or `/Users/<user>/...` into
    every sweep log. Paths inside `repo` render relative to the repo root; any
    path outside `repo` has a leading `/home/<user>` or `/Users/<user>` folded
    to `~`.
    """
    root = repo if repo is not None else REPO
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return _HOME_RE.sub("~", path.as_posix())


def tee(script: str, *, machine_specific: bool = True) -> pathlib.Path:
    """Send this run's log to a file as well as stdout, and return the path.

    Call after `configure()`. The file gets the same stamped format, so a log
    read six weeks later still names the commit that wrote each line.
    """
    path = log_path(script, machine_specific=machine_specific)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    root = logging.getLogger()
    fmt = root.handlers[0].formatter if root.handlers else None
    if fmt:
        handler.setFormatter(fmt)
    handler.addFilter(_Stamp(head()))
    root.addHandler(handler)
    return path
