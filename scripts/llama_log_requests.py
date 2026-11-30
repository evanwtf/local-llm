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
        --windows <windows.jsonl>

The log's timestamps (`M.SS.mmm.uuu`) count from the process start, so the
script needs that start as an epoch. `--start-pid` reads it from /proc for a
server that still runs; otherwise pass `--start-epoch`.

A request counts in a window when its slot launch and its release both fall
inside the window, widened by `--slack` seconds on each side. The slack covers
the clock offset between the client host and the server host (about 0.3 s on
the two Sparks, measured against Gym's own call records on 2026-11-30). A
request that overlaps the window only in part is reported as `straddling`, and
one with no release line (the log ends, or a line is malformed) as
`unfinished`. Neither enters the sums, and the script warns about both.

Each window prints one JSON line. `prompt_tokens_incl_cache` is the full
prompt (cached and evaluated). It equals the `n_tokens` of the release line,
less the generated tokens, plus one, and it matched NeMo Gym's `input_tokens`
exactly on 6 rollouts and 216 requests.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

#: `40.58.465.927 I slot ...`: minutes, seconds, ms and us since process start.
TIMESTAMP = re.compile(r"^(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) ")
TASK = re.compile(r"\| task (-?\d+) \|")
LAUNCH = "launch_slot_"
PROMPT_EVAL = re.compile(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
DECODE = re.compile(r"(?<!prompt )eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
RELEASE = re.compile(r"release: .*n_tokens = (\d+)")

#: Default widening of each window, in seconds (see the module docstring).
DEFAULT_SLACK_S = 1.0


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


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    label: str | None = None


def relative_seconds(line: str) -> float | None:
    """Seconds since process start from a log line's prefix, or None."""
    m = TIMESTAMP.match(line)
    if not m:
        return None
    minutes, seconds, ms, us = (int(x) for x in m.groups())
    return minutes * 60 + seconds + ms / 1e3 + us / 1e6


def parse(lines: Iterable[str], start_epoch: float) -> list[Request]:
    """Every task the log launched, in launch order, with absolute times.

    A timing line that names a task but does not parse is logged and left
    out, so that task stays unfinished rather than summing a wrong number.
    """
    requests: dict[int, Request] = {}
    for line in lines:
        rel = relative_seconds(line)
        m = TASK.search(line)
        if rel is None or m is None or m.group(1) == "-1":
            continue
        task = int(m.group(1))
        at = start_epoch + rel
        if LAUNCH in line:
            requests[task] = Request(task=task, start=at)
            continue
        req = requests.get(task)
        if req is None:
            continue
        if (p := PROMPT_EVAL.search(line)) is not None:
            req.prompt_ms, req.prompt_n = float(p.group(1)), int(p.group(2))
        elif (d := DECODE.search(line)) is not None:
            req.eval_ms, req.eval_n = float(d.group(1)), int(d.group(2))
        elif (r := RELEASE.search(line)) is not None:
            req.end, req.ctx_tokens = at, int(r.group(1))
        elif "prompt eval time" in line or " eval time" in line:
            logger.warning("unparseable timing line for task %d: %s", task, line)
    return list(requests.values())


def summarize(
    requests: Sequence[Request], window: Window, slack: float
) -> dict[str, object]:
    """The engine's totals for one window."""
    lo, hi = window.start - slack, window.end + slack
    inside: list[Request] = []
    straddling = unfinished = 0
    for req in requests:
        if not req.finished or req.end is None:
            if lo <= req.start <= hi:
                unfinished += 1
            continue
        if lo <= req.start and req.end <= hi:
            inside.append(req)
        elif req.start <= hi and req.end >= lo:
            straddling += 1
    if straddling or unfinished:
        logger.warning(
            "window %s: %d straddling and %d unfinished request(s) left out of the sums",
            window.label or f"{window.start}-{window.end}",
            straddling,
            unfinished,
        )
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
        "unfinished": unfinished,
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
        out.append(
            Window(
                float(row["start"]),
                float(row["end"]),
                None if label is None else str(label),
            )
        )
    return out


def process_start_epoch(pid: int) -> float:
    """A running process's start time as an epoch, from /proc (Linux only)."""
    stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    fields = stat.rsplit(")", 1)[1].split()
    start_ticks = int(fields[19])
    btime = next(
        int(line.split()[1])
        for line in pathlib.Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime ")
    )
    return btime + start_ticks / os.sysconf("SC_CLK_TCK")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("log", type=pathlib.Path, help="llama-server log file")
    start = p.add_mutually_exclusive_group(required=True)
    start.add_argument(
        "--start-epoch", type=float, help="server process start, epoch seconds"
    )
    start.add_argument(
        "--start-pid", type=int, help="read the start from /proc for this running pid"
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
    args = p.parse_args(argv)
    logs.configure(fmt=logs.PLAIN)

    windows = [Window(s, e) for s, e in args.window]
    if args.windows is not None:
        windows += read_windows(args.windows)
    if not windows:
        p.error("give at least one --window or a --windows file")
    t0 = (
        args.start_epoch
        if args.start_epoch is not None
        else process_start_epoch(args.start_pid)
    )

    with args.log.open(errors="replace") as fh:
        requests = parse(fh, t0)
    if not requests:
        logger.warning(
            "%s: no slot launch found; is this a llama-server log?", args.log
        )
    for window in windows:
        logger.info("%s", json.dumps(summarize(requests, window, args.slack)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
