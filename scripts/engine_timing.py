"""Per-request engine timing from a llama.cpp server log, for #346.

#346's claim is that most of a harness's time-to-first-token is the client, not
the accelerator: one field report saw ~18 s to first reply under Hermes and ~2 s
under OpenCode against **the same** vLLM endpoint on one GB10. The measurement
that settles it is a subtraction:

    harness overhead = first token as the human sees it - the engine's own
                       prompt-eval time for that request

The right-hand term is exact and free, because the engine times every request
identically whoever sent it. `run.py` already records the LEFT term for OpenCode
(`step_ttft_ms_median`, client-side, `benchmarks/agent/test_opencode_ttft.py`) --
what has been missing is a reader for the right term that does not care which
client made the request. This is that reader.

llama.cpp's server prints one timing block per request:

    slot print_timing: id  0 | task 32478 | prompt eval time =  1421.34 ms /  123 tokens ( ... )
    slot print_timing: id  0 | task 32478 |        eval time =  9385.05 ms /  239 tokens ( ... )
    slot print_timing: id  0 | task 32478 |       total time = 10806.39 ms /  362 tokens

The **prompt eval time** is what the engine spent before the first generated
token -- the engine's TTFT for that request. Subtract it from the client-observed
first token and the remainder is harness overhead, attributed with no client
instrumentation at all.

Two shapes matter and are handled:

* **Cached prompts.** At `llama.cpp d3f38111` (`tools/server/server-context.cpp:642-644`),
  `llama-server` prints the `prompt eval time` line unconditionally for every
  finished request, even when zero prompt tokens were evaluated (`0.00 ms / 0
  tokens`); older builds or truncated blocks may omit the line. Both shapes
  (`prompt_tokens == 0` and a missing `prompt eval time` line) are kept and
  marked cached with engine TTFT `0.0`, so a large observed first token on a
  cached prompt still stands out as harness overhead (#346).
* **Concurrent slots interleave.** Two requests in flight print their three
  lines mixed together, so blocks are grouped by `task` id, not by adjacency.
  Line parsing is delegated to `llama_log_requests.parse_timing_line` so both
  log tools share one parser (#1604).

vLLM has no equivalent per-request log line; its TTFT is the
`vllm:time_to_first_token_seconds` histogram, already scraped into Prometheus
(#346). That is a metrics-scrape path, not a log-parse one, and is out of scope
here -- this reader is the llama.cpp half.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import llama_log_requests as llr

import logs

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Request:
    """One request the engine served, keyed by its llama.cpp task id."""

    task: int
    slot: int
    prompt_ms: float | None = None
    prompt_tokens: int | None = None
    eval_ms: float | None = None
    eval_tokens: int | None = None
    total_ms: float | None = None

    @property
    def prompt_cached(self) -> bool:
        """True when the engine evaluated no prompt tokens for this request.

        At `llama.cpp d3f38111` (`tools/server/server-context.cpp:642-644`),
        `print_timings()` prints `prompt eval time = 0.00 ms / 0 tokens` when
        zero tokens are evaluated; older builds or truncated blocks may omit
        the line altogether. Both count as cached (`engine_ttft_ms == 0.0`).
        """
        return self.prompt_ms is None or self.prompt_tokens == 0

    @property
    def engine_ttft_ms(self) -> float:
        """The engine's time to first generated token: the prompt-eval time.

        A cached prompt (`prompt_tokens == 0` or no prompt-eval line) reads as
        0.0 -- the engine did no measurable prefill, so any observed
        first-token latency on that request belongs to the client. This is the
        term subtracted from the client-observed first token to leave harness
        overhead (#346).
        """
        if self.prompt_ms is None or self.prompt_tokens == 0:
            return 0.0
        return self.prompt_ms


def parse(text: str) -> list[Request]:
    """Every request in a llama.cpp server log, in first-seen task order.

    Grouped by task id, never by adjacency, so concurrent slots do not merge.
    Delegates each `slot print_timing:` line to `llama_log_requests.parse_timing_line`
    so both scripts share one parser (#1604). A request appears as soon as any
    one of its lines is seen, so a request whose block is cut off by the end of
    the log still appears with the fields that were logged (a truncated log is
    common when a server is still running).
    """
    by_task: dict[int, Request] = {}
    order: list[int] = []
    for line in text.splitlines():
        timing = llr.parse_timing_line(line)
        if timing is None:
            continue
        if timing.task not in by_task:
            by_task[timing.task] = Request(task=timing.task, slot=timing.slot)
            order.append(timing.task)
        req = by_task[timing.task]
        if timing.kind == "prompt":
            req.prompt_ms, req.prompt_tokens = timing.ms, timing.tokens
        elif timing.kind == "eval":
            req.eval_ms, req.eval_tokens = timing.ms, timing.tokens
        else:
            req.total_ms = timing.ms
    return [by_task[t] for t in order]


def render(requests: list[Request]) -> list[str]:
    """A markdown table, one row per request, plus a median engine-TTFT line.

    Rendered through the logger as bare lines (`logs.PLAIN`) because CLAUDE.md
    forbids `print` and this output is meant to be pasted.
    """
    lines = [
        "| task | slot | prompt tok | engine TTFT (ms) | eval ms | eval tok | total ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in requests:
        cells = [
            str(r.task),
            str(r.slot),
            "-" if r.prompt_tokens is None else str(r.prompt_tokens),
            "cached" if r.prompt_cached else f"{r.engine_ttft_ms:.1f}",
            "-" if r.eval_ms is None else f"{r.eval_ms:.1f}",
            "-" if r.eval_tokens is None else str(r.eval_tokens),
            "-" if r.total_ms is None else f"{r.total_ms:.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    measured = [r.engine_ttft_ms for r in requests if not r.prompt_cached]
    cached = sum(1 for r in requests if r.prompt_cached)
    if measured:
        lines += [
            "",
            f"engine TTFT: median {statistics.median(measured):.1f} ms over "
            f"{len(measured)} request(s) with a prompt eval"
            + (f"; {cached} cached (engine TTFT ~0)" if cached else ""),
        ]
    elif requests:
        lines += ["", f"no request logged a prompt eval; {cached} cached"]
    return lines


def main(argv: list[str] | None = None) -> int:
    logs.configure(fmt=logs.PLAIN)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "log",
        nargs="?",
        type=argparse.FileType("r"),
        default=sys.stdin,
        help="llama.cpp server log file, or stdin",
    )
    args = p.parse_args(argv)
    requests = parse(args.log.read())
    if not requests:
        logger.error("no `slot print_timing` blocks found")
        return 1
    for line in render(requests):
        logger.info("%s", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
