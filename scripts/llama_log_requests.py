"""Sum llama-server's own per-request timings inside time windows.

Written for #1599. Two harnesses (our run.py and NeMo Gym) drive one
llama-server. Each harness reports its own times and token counts, measured in
its own way. The engine's log is the one record that neither harness writes,
so it is the ground truth for both: for each window (one trial), this script
counts the requests that the engine served and sums their prompt tokens,
generated tokens, prompt-eval time and decode time.

    uv run python scripts/llama_log_requests.py <llama-server.log> \\
        --start-epoch <epoch> --window <start> <end> [--window ...]
    uv run python scripts/llama_log_requests.py <log> --start-pid <pid> \\
        --windows <windows.jsonl> --out <totals.jsonl>

**The time origin.** The log's stamps (`M.SS.mmm.uuu`) count from the log's
own start, which llama-server sets about 35 ms after the process starts (34.7
ms on 2026-11-30). The script needs that origin as an epoch. `--start-pid`
computes it for a server that still runs, from the process start in clock
ticks and the boot time in `CLOCK_BOOTTIME`, not `/proc/stat`'s `btime`, which
is truncated to whole seconds (that truncation put the origin 0.25 s early in
the first version). It does not add the 35 ms; `--slack` covers it. For a
stopped server, pass `--start-epoch`.

**One server lifetime.** The unit appends every start to one log, and task IDs
restart at 0, so two lifetimes in one log would mix. The log splits into
segments where its stamp steps backward or at the launcher's `launch <iso>`
header. A log with more than one segment is refused unless `--segment N`
(0-based) picks one.

**Which requests count.** A request counts in a window when its slot launch
and its release both fall inside the window, widened by `--slack` seconds on
each side. The slack covers the log origin's 35 ms and the clock skew between
the client host and the server host (tens of ms between the two Sparks). A
request that overlaps the window only in part is `straddling`. A request that
has a launch but no complete timing block is `unfinished`: a call the client
cancelled (llama-server prints `srv stop: cancel task` and a release, but no
timing), a malformed timing line, or a log that ends mid-request. Neither kind
enters the main sums. An unfinished request's wall time (launch to release, or
to the log's last stamp) and its task ID are reported apart, because a timeout
is part of the harness under test.

Each window prints one JSON line (or appends it to `--out`; warnings carry a
`WARNING` prefix, so `--out` keeps the JSON clean for `jq`).
`prompt_tokens_incl_cache` is the full prompt (cached and evaluated). It equals
the `n_tokens` of the release line, less the generated tokens, plus one, and it
matched NeMo Gym's `input_tokens` exactly on 6 rollouts and 216 requests.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

#: `40.58.465.927 I slot ...`: minutes, seconds, ms and us since the log began.
TIMESTAMP = re.compile(r"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) ")
#: The header the launcher writes before each start: `launch 2026-11-30T14:22:10-05:00`.
LAUNCH_HEADER = re.compile(r"^launch \d{4}-\d{2}-\d{2}T")
TASK = re.compile(r"\| task (-?\d+) \|")
LAUNCH = "launch_slot_"
PROMPT_EVAL = re.compile(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
DECODE = re.compile(r"(?<!prompt )eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
#: Anchored on the line's end, so a half-written last line cannot match.
RELEASE = re.compile(r"release: .*n_tokens = (\d+), truncated = \d+\s*$")

#: Default widening of each window, in seconds (see the module docstring).
DEFAULT_SLACK_S = 1.0


class LogError(ValueError):
    """The log cannot give one honest answer: several lifetimes, or no launch."""


@dataclass
class Request:
    """One llama-server task: a slot launch through its release."""

    task: int
    start: float
    end: float | None = None
    prompt_n: int | None = None
    prompt_ms: float | None = None
    eval_n: int | None = None
    eval_ms: float | None = None
    ctx_tokens: int | None = None

    @property
    def finished(self) -> bool:
        return None not in (
            self.end,
            self.prompt_n,
            self.prompt_ms,
            self.eval_n,
            self.eval_ms,
            self.ctx_tokens,
        )


@dataclass
class Log:
    """One server lifetime: its requests and the span of its stamps (epoch)."""

    requests: list[Request] = field(default_factory=list)
    first: float | None = None
    last: float | None = None
    segments: int = 1


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    label: str | None = None

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"window {self.label or ''} ends before it starts: {self.start} > {self.end}"
            )


def relative_seconds(line: str) -> float | None:
    """Seconds since the log began from a line's prefix, or None."""
    m = TIMESTAMP.match(line)
    if not m:
        return None
    minutes, seconds, ms, us = (int(x) for x in m.groups())
    return minutes * 60 + seconds + ms / 1e3 + us / 1e6


def split_segments(lines: Iterable[str]) -> list[list[str]]:
    """The log cut into server lifetimes."""
    segments: list[list[str]] = [[]]
    previous: float | None = None
    for line in lines:
        rel = relative_seconds(line)
        new = (LAUNCH_HEADER.match(line) is not None) or (
            rel is not None and previous is not None and rel < previous
        )
        if new and any(relative_seconds(x) is not None for x in segments[-1]):
            segments.append([])
            previous = None
        segments[-1].append(line)
        if rel is not None:
            previous = rel
    return [s for s in segments if any(relative_seconds(x) is not None for x in s)]


def parse(lines: Iterable[str], start_epoch: float, segment: int | None = None) -> Log:
    """Every task one lifetime launched, in launch order, with absolute times.

    Raises LogError when the log holds several lifetimes and `segment` picks
    none. A timing line that names a task but does not parse is logged and
    left out, so that task stays unfinished rather than summing a wrong number.
    """
    segments = split_segments(lines)
    if not segments:
        return Log(segments=0)
    if segment is None:
        if len(segments) > 1:
            raise LogError(
                f"the log holds {len(segments)} server lifetimes (task IDs restart "
                "in each); pick one with --segment N (0-based)"
            )
        segment = 0
    if not 0 <= segment < len(segments):
        raise LogError(f"no segment {segment}: the log holds {len(segments)}")
    out = Log(segments=len(segments))
    requests: dict[int, Request] = {}
    orphans: set[int] = set()
    for line in segments[segment]:
        rel = relative_seconds(line)
        if rel is None:
            continue
        at = start_epoch + rel
        out.first = at if out.first is None else out.first
        out.last = at
        m = TASK.search(line)
        if m is None or m.group(1) == "-1":
            continue
        task = int(m.group(1))
        if LAUNCH in line:
            requests[task] = Request(task=task, start=at)
            continue
        req = requests.get(task)
        if req is None:
            if task not in orphans:
                orphans.add(task)
                logger.warning(
                    "WARNING task %d has lines but no launch in this log", task
                )
            continue
        if (p := PROMPT_EVAL.search(line)) is not None:
            req.prompt_ms, req.prompt_n = float(p.group(1)), int(p.group(2))
        elif (d := DECODE.search(line)) is not None:
            req.eval_ms, req.eval_n = float(d.group(1)), int(d.group(2))
        elif (r := RELEASE.search(line)) is not None:
            req.end, req.ctx_tokens = at, int(r.group(1))
        elif "prompt eval time" in line or " eval time" in line:
            logger.warning(
                "WARNING unparseable timing line for task %d: %s", task, line
            )
    out.requests = list(requests.values())
    return out


def summarize(log: Log, window: Window, slack: float) -> dict[str, object]:
    """The engine's totals for one window."""
    lo, hi = window.start - slack, window.end + slack
    name = window.label or f"{window.start}-{window.end}"
    if (
        log.first is not None
        and log.last is not None
        and (window.end < log.first or window.start > log.last)
    ):
        logger.warning(
            "WARNING window %s lies outside the log's span (%.3f to %.3f)",
            name,
            log.first,
            log.last,
        )
    inside: list[Request] = []
    unfinished: list[Request] = []
    straddling = 0
    for req in log.requests:
        if not req.finished:
            if lo <= req.start <= hi:
                unfinished.append(req)
            continue
        assert req.end is not None
        if lo <= req.start and req.end <= hi:
            inside.append(req)
        elif req.start <= hi and req.end >= lo:
            straddling += 1
    if straddling or unfinished:
        logger.warning(
            "WARNING window %s: %d straddling and %d unfinished request(s) left out of the sums",
            name,
            straddling,
            len(unfinished),
        )
    last = log.last if log.last is not None else 0.0
    return {
        "label": window.label,
        "start": window.start,
        "end": window.end,
        "requests": len(inside),
        "prompt_tokens_evaluated": sum(r.prompt_n or 0 for r in inside),
        "prompt_tokens_incl_cache": sum(
            (r.ctx_tokens or 0) - (r.eval_n or 0) + 1 for r in inside
        ),
        "generated_tokens": sum(r.eval_n or 0 for r in inside),
        "prompt_eval_ms": round(sum(r.prompt_ms or 0.0 for r in inside), 2),
        "decode_ms": round(sum(r.eval_ms or 0.0 for r in inside), 2),
        "straddling": straddling,
        "unfinished": len(unfinished),
        "unfinished_tasks": [r.task for r in unfinished],
        "unfinished_wall_ms": round(
            sum(
                ((r.end if r.end is not None else last) - r.start) * 1000
                for r in unfinished
            ),
            2,
        ),
    }


def read_windows(path: pathlib.Path) -> list[Window]:
    """Windows from a JSONL file: `{"start": s, "end": e, "label": "..."}` per line."""
    out: list[Window] = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "start" not in row or "end" not in row:
            raise ValueError(f"{path}:{n}: each line needs start and end")
        label = row.get("label")
        try:
            out.append(
                Window(
                    float(row["start"]),
                    float(row["end"]),
                    None if label is None else str(label),
                )
            )
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
    return out


def process_start_epoch(pid: int) -> float:
    """A running process's start as an epoch, to the clock tick (Linux only).

    Boot time comes from `CLOCK_BOOTTIME`, not `/proc/stat`'s `btime`, which
    is whole seconds: with it the origin came out 0.25 s early (#1599 review).
    """
    stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    fields = stat.rsplit(")", 1)[1].split()
    start_ticks = int(fields[19])
    boot = time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
    return boot + start_ticks / os.sysconf("SC_CLK_TCK")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("log", type=pathlib.Path, help="llama-server log file")
    start = p.add_mutually_exclusive_group(required=True)
    start.add_argument(
        "--start-epoch", type=float, help="the log's time origin, epoch seconds"
    )
    start.add_argument(
        "--start-pid", type=int, help="compute the origin for this running pid"
    )
    p.add_argument(
        "--segment",
        type=int,
        default=None,
        help="which server lifetime in the log, 0-based; needed when there are several",
    )
    p.add_argument(
        "--window",
        nargs=2,
        type=float,
        action="append",
        default=[],
        metavar=("START", "END"),
        help="a window in epoch seconds; repeatable",
    )
    p.add_argument(
        "--windows", type=pathlib.Path, help="JSONL of windows, one per trial"
    )
    p.add_argument(
        "--slack",
        type=float,
        default=DEFAULT_SLACK_S,
        help="seconds added to each side",
    )
    p.add_argument(
        "--out", type=pathlib.Path, help="append the JSON lines here, not to stdout"
    )
    args = p.parse_args(argv)
    logs.configure(fmt=logs.PLAIN)

    try:
        windows = [Window(s, e) for s, e in args.window]
        if args.windows is not None:
            windows += read_windows(args.windows)
    except ValueError as exc:
        logger.error("ERROR %s", exc)
        return 2
    if not windows:
        p.error("give at least one --window or a --windows file")
    t0 = (
        args.start_epoch
        if args.start_epoch is not None
        else process_start_epoch(args.start_pid)
    )
    try:
        with args.log.open(errors="replace") as fh:
            log = parse(fh, t0, args.segment)
    except LogError as exc:
        logger.error("ERROR %s: %s", args.log, exc)
        return 1
    if not log.requests:
        logger.error(
            "ERROR %s: no slot launch found; is this a llama-server log?", args.log
        )
        return 1
    lines = [json.dumps(summarize(log, w, args.slack)) for w in windows]
    if args.out is not None:
        with args.out.open("a") as fh:
            fh.write("".join(f"{x}\n" for x in lines))
    else:
        for x in lines:
            logger.info("%s", x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
