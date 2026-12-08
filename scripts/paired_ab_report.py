#!/usr/bin/env python3
"""Read out a paired two-arm A/B from the ledger. #240

There are five report scripts in `scripts/` -- `decode_ab_report`,
`route_ab_report`, `strip_ab_report`, `stack_agent_report`,
`stack_agent_report_191` -- totalling 2,911 lines with **no shared code**.
Each re-implements ledger loading, arm selection, pairing by task, wall
statistics, and the void checks. That is the same duplication as the twelve
shell drivers in #235, and it has the same consequence: a lesson learned in
one read-out does not reach the other four.

This is the general one. It takes a batch and two arm names:

    uv run python scripts/paired_ab_report.py \
        --batch greedy-mtp-ab-paired \
        --treatment qwen38fnds4mtp7greedy --control qwen38fnds4greedy

## The void checks run before any statistic

A number computed on rows that should never have been pooled is worse than no
number, because it is quotable. Each check prints its name and refuses.

- **One harness head.** Two heads are normally two harnesses. `stack_agent_report`
  already refuses this and takes a written reason to override; that refusal is
  reproduced here rather than re-invented a sixth time.
- **`harness_dirty` symmetric across arms.** New, and from 2026-09-08: reading
  `peer_status.py` wrote `.claude/peer/status.json` into the tree mid-run, and
  the flag flipped at exactly the treatment/control boundary -- 15 clean
  treatment rows, then a dirty control arm. `harness_head` was identical, so
  the code provably did not change, but no existing read-out would have
  mentioned it. A flag that differs across precisely the comparison it
  qualifies must be said out loud, not silently averaged over (#238).
- **Both arms present, and paired by task.** A task counts only when both arms
  produced a wall-eligible trial for it. An unpaired task is dropped and named.

## Wall eligibility

Wall-eligible := the trial produced a solution. A turn-1 death has a short wall
that measures the harness giving up, not the model working. Wrong-code failures
and timeouts are **included**: their walls are long and real.

## What it does not do

It does not decide whether the effect is real. It prints the paired ratio, a
bootstrap interval, the per-task direction and the counts behind them. Three
datapoints is this project's minimum for a claim and one run is not three.
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import statistics
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)


def load(path: pathlib.Path, batch: str) -> list[dict[str, Any]]:
    """Rows of one batch that were not excluded."""
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            logger.warning("skipping a line that is not JSON")
            continue
        if row.get("batch") == batch and not row.get("excluded"):
            rows.append(row)
    return rows


def wall_eligible(row: dict[str, Any]) -> bool:
    """Did the trial produce a solution? A turn-1 death did not.

    `solution_empty` is None on rows whose harness predates the field. None is
    treated as eligible: dropping a row because an older harness did not record
    the flag would silently shrink an arm.
    """
    return not row.get("solution_empty")


def check_one_harness_head(rows: list[dict[str, Any]]) -> str | None:
    heads = {r.get("env", {}).get("harness_head") for r in rows}
    if len(heads) > 1:
        return f"VOID: rows span {len(heads)} harness heads: {sorted(map(str, heads))}"
    return None


def dirty_by_arm(
    rows: list[dict[str, Any]], arms: tuple[str, str]
) -> dict[str, set[bool]]:
    return {
        arm: {
            bool(r.get("env", {}).get("harness_dirty"))
            for r in rows
            if r["backend"] == arm
        }
        for arm in arms
    }


def check_dirty_symmetry(
    rows: list[dict[str, Any]], arms: tuple[str, str]
) -> str | None:
    """Warn when the arms disagree about harness_dirty. Not a void by itself.

    The flag says the working tree had uncommitted changes, which is a fact
    about the tree and not necessarily about the code that ran -- 2026-09-08's
    split came from an agent status file. But an asymmetry across exactly the
    two arms being compared is the reader's business, so it is always printed.
    """
    seen = dirty_by_arm(rows, arms)
    if seen[arms[0]] != seen[arms[1]]:
        return (
            f"harness_dirty differs across the arms: "
            f"{arms[0]}={sorted(seen[arms[0]])} {arms[1]}={sorted(seen[arms[1]])}. "
            "The heads agree, so the COMMITTED code was identical; uncommitted "
            "changes may still have been present. Say so when quoting this run "
            "(#238)."
        )
    return None


def pair(
    rows: list[dict[str, Any]], arms: tuple[str, str]
) -> tuple[dict[str, tuple[float, float]], list[str]]:
    """{task: (treatment_median, control_median)} and the unpaired task names."""
    walls: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if row["backend"] not in arms or not wall_eligible(row):
            continue
        seconds = row.get("wall_seconds")
        if seconds is None:
            continue
        walls.setdefault(row["task"], {}).setdefault(row["backend"], []).append(
            float(seconds)
        )
    paired: dict[str, tuple[float, float]] = {}
    unpaired: list[str] = []
    for task, by_arm in sorted(walls.items()):
        if all(by_arm.get(arm) for arm in arms):
            paired[task] = (
                statistics.median(by_arm[arms[0]]),
                statistics.median(by_arm[arms[1]]),
            )
        else:
            unpaired.append(task)
    return paired, unpaired


def ratio_spread(ratios: list[float]) -> tuple[float, float]:
    """The interquartile range of the per-task ratios: (q1, q3).

    Deliberately NOT a confidence interval. An earlier version bootstrapped
    these ratios and printed a "95% CI", which overclaims twice:

    - **There is no population to infer to.** The tasks are a fixed benchmark
      set, chosen and reused, not a random sample of coding work. Resampling
      them says how much the median moves when tasks are swapped in and out of
      a set that never varies -- not where a true effect lies.
    - **It ignores the noise that matters.** The bootstrap resamples per-task
      ratios, each already a median over trials, so trial-level variation --
      the thing #130's position bias and #112's 17-26% paired-wall resolution
      are about -- never enters it.

    The IQR is a description of the 14 numbers in front of you and implies
    nothing beyond them. Read it with the direction count, which is the part
    that carries weight at this n.
    """
    ordered = sorted(ratios)
    return (
        statistics.quantiles(ordered, n=4)[0] if len(ordered) > 1 else ordered[0],
        statistics.quantiles(ordered, n=4)[2] if len(ordered) > 1 else ordered[0],
    )


def render(rows: list[dict[str, Any]], arms: tuple[str, str]) -> tuple[list[str], int]:
    """(lines, exit code). 2 when a void check refuses."""
    out: list[str] = []
    void = check_one_harness_head(rows)
    if void:
        return [void], 2

    for arm in arms:
        n = [r for r in rows if r["backend"] == arm]
        passed = sum(1 for r in n if r.get("passed"))
        out.append(f"{arm:26} {len(n):3} rows  {passed:3} passed")
    if not all(any(r["backend"] == arm for r in rows) for arm in arms):
        return out + ["VOID: an arm produced no rows at all"], 2

    warning = check_dirty_symmetry(rows, arms)
    if warning:
        out.append(f"NOTE: {warning}")

    paired, unpaired = pair(rows, arms)
    if unpaired:
        out.append(f"unpaired, dropped: {', '.join(unpaired)}")
    if not paired:
        return out + ["VOID: no task has a wall-eligible trial in both arms"], 2

    ratios = [t / c for t, c in paired.values()]
    faster = sum(1 for r in ratios if r < 1.0)
    q1, q3 = ratio_spread(ratios)
    out.append("")
    out.append(f"{'task':32} {arms[0][:12]:>12} {arms[1][:12]:>12}  ratio")
    for task, (t, c) in paired.items():
        out.append(f"{task:32} {t:12.1f} {c:12.1f}  {t / c:.3f}")
    out.append("")
    out.append(
        f"paired tasks {len(paired)}; median wall ratio "
        f"{statistics.median(ratios):.3f} (IQR {q1:.3f}-{q3:.3f}); "
        f"{faster} of {len(paired)} favor {arms[0]}"
    )
    out.append(
        "The IQR describes these tasks and infers nothing beyond them: the "
        "task set is fixed, not sampled, so there is no population a "
        "confidence interval could be about."
    )
    out.append(
        "One run is not three. This project's minimum for a claim is three "
        "datapoints; treat this as one."
    )
    return out, 0


def tool_reliability(
    ledger: pathlib.Path, batch: str, arms: tuple[str, str], home: pathlib.Path
) -> tuple[list[str], bool]:
    """(lines, void) for the arms' OpenCode tool calls (#969 item 4).

    #968 ran two weeks with every grep and glob failing, and every A/B read
    out in that time compared two arms that searched through bash. So the
    read-out audits the arms' own transcripts, through each row's
    `client_log`, with `audit_transcripts` -- the same code the batch-end
    audit runs. A harness fault in either arm voids the comparison. A machine
    without the transcripts says so and voids nothing: the read-out is often
    run on the server, and the transcripts live on the client.
    """
    import audit_transcripts as audit

    selection = audit.Selection(backends=frozenset(arms), batch=batch)
    try:
        trials = audit.select_from_ledgers([ledger], selection, home=home)
    except audit.MissingTranscriptError as exc:
        return [f"tool reliability: not read on this machine ({exc})"], False
    if not trials:
        return ["tool reliability: no transcripts on this machine"], False
    summary = audit.summarize(trials, audit.Thresholds())
    out = ["", "tool reliability (#969):"]
    void = []
    for arm in arms:
        b = summary["backends"].get(arm)
        if b is None:
            out.append(f"{arm:26} no transcripts")
            continue
        calls = b["tool_calls"]
        rate = 100.0 * b["tool_errors"] / calls if calls else 0.0
        faults = ", ".join(b["harness_fault_tools"]) or "none"
        out.append(
            f"{arm:26} {b['trials']:3} trials {calls:6} calls  "
            f"errors {rate:4.1f}%  harness faults: {faults}  "
            f"format-break trials {b['format_break_trials']}  "
            f"model tool errors {b['model_tool_errors_per_100_calls']}/100 calls"
        )
        if b["harness_fault"]:
            void.append(arm)
    if void:
        out.append(
            f"VOID: a harness fault in {', '.join(void)}; its tool failures "
            "would read as the model's (#968). See audit_transcripts.py."
        )
    return out, bool(void)


def main(argv: list[str] | None = None) -> int:
    repo = pathlib.Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", required=True)
    p.add_argument("--treatment", required=True)
    p.add_argument("--control", required=True)
    # Not a hardcoded machine directory: `results.default_path()` is what
    # every other reader uses, and a literal path names this laptop and no
    # other host -- the same shape as peer_state's `~/git/local-llm` (#237's
    # sibling bug, which reddened CI).
    p.add_argument("--ledger", type=pathlib.Path, default=None)
    p.add_argument(
        "--home",
        type=pathlib.Path,
        default=pathlib.Path.home(),
        help="host home for a client_log recorded inside the client container",
    )
    args = p.parse_args(argv)
    ledger = args.ledger
    if ledger is None:
        sys.path.insert(0, str(repo / "benchmarks" / "agent"))
        import results as results_mod

        ledger = results_mod.default_path()
    logs.configure()
    rows = load(ledger, args.batch)
    if not rows:
        logger.error("no rows in batch %r", args.batch)
        return 2
    arms = (args.treatment, args.control)
    lines, code = render(rows, arms)
    if code == 0:
        tools, void = tool_reliability(ledger, args.batch, arms, args.home)
        lines += tools
        code = 2 if void else 0
    for line in lines:
        logger.info("%s", line)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
