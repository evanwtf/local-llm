"""Summarize and compare measured cells, with the resolution rule applied.

Written because the same analysis was hand-rolled three times in one evening --
per-task medians, pass rates, spreads, and a two-backend comparison -- and each
hand-roll is a chance to filter wrongly. `gen_tables.load()` did exactly that:
it filtered on `is_excluded()` alone and counted 127 `--dry-run` control checks
as failures in the published tables.

So this calls `results.trials()` and `results.verdict()` and nothing else, and
it refuses to compare what three trials cannot separate. #23 measured a 3-trial
median at +/-27.9%, which means two stacks must differ by roughly 56% before the
difference is real -- a rule that changed the conclusion of the Qwen generation
comparison the night this was written.

    uv run python scripts/report.py --backend gemma426
    uv run python scripts/report.py --backend qwen --backend qwen36
    uv run python scripts/report.py \\
        --results hardware/Cortex-X925-128GB-GB10-x2/results.jsonl --backend glm53...

`--results` reads another machine's ledger. The two-Spark cluster needs it: on
its head node the default is the single Spark's ledger.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import logging
import pathlib
import statistics
import sys
import zoneinfo
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks" / "agent"))

import provenance
import results

# The summarize.py module, aliased: `summarize` in this file is the cell reducer.
import summarize as ledger_summary

logger = logging.getLogger(__name__)

RESULTS = results.default_path()

# #23: a 3-trial median carries +/-27.9%, so two medians must differ by about
# this much before the gap is real rather than sampling.
RESOLUTION = 0.56
SCRIPT_PREFIX = "script-"


Row = dict[str, Any]
CellKey = tuple[str, str]
CellSummary = tuple[int, int, float | None, float | None, float | None]


def cells(
    rows: Iterable[Row],
    backends: Collection[str] | None,
    client: str = "opencode",
) -> dict[CellKey, list[Row]]:
    """{(backend, task): [row, ...]} for the backends asked for.

    Each cell is reduced to its largest server_argv-compatible subset (#213):
    a cell that mixes graph-changing server_argv is two different models, and
    pooling them would call the difference a result. The dropped rows are
    holes in n, not passes or fails.
    """
    got: dict[CellKey, list[Row]] = collections.defaultdict(list)
    for r in rows:
        if r.get("client") != client:
            continue
        if backends and r.get("backend") not in backends:
            continue
        got[(r["backend"], r["task"])].append(r)
    for key, cell in list(got.items()):
        kept = results.compatible_subset(cell)
        if len(kept) != len(cell):
            logger.warning(
                "%s %s: dropped %d row(s) with a different server_argv graph",
                key[0],
                key[1],
                len(cell) - len(kept),
            )
        elif results.unknown_argv(kept):
            # All-unknown pools are allowed, but not silent: this cell may
            # span configurations and no row can say which (#213).
            logger.warning(
                "%s %s: %d row(s), none records server_argv;"
                " cannot verify they ran one configuration",
                key[0],
                key[1],
                len(kept),
            )
        if cache_warn := results.autotune_cache_mismatch(kept):
            logger.warning("%s %s: %s (#1522)", key[0], key[1], cache_warn)
        got[key] = kept
    return got


def summarize(rows: Sequence[Row]) -> CellSummary | None:
    """(passed, n, median, worst, spread) for one cell, or None if empty."""
    if not rows:
        return None
    times = [r["wall_seconds"] for r in rows if r.get("wall_seconds")]
    passed = sum(1 for r in rows if results.verdict(r))
    if not times:
        return passed, len(rows), None, None, None
    return (
        passed,
        len(rows),
        statistics.median(times),
        max(times),
        round(max(times) / min(times), 1),
    )


def turns(rows: Iterable[Row]) -> float | None:
    """Median turn count for a cell, or None when no row records one.

    A count of agent actions, carrying no timing. It needs no precondition to
    be readable, which is why it is the half of #353 that always applies: a
    treatment that moves it changed what the agent DID, and one that leaves it
    at 1.0 changed only how fast the engine went.
    """
    v = [r["num_turns"] for r in rows if r.get("num_turns")]
    return statistics.median(v) if v else None


def seconds_per_turn(rows: Iterable[Row]) -> float | None:
    """Median seconds per turn, or None when it cannot be computed.

    Within one backend, wall time is mostly turn count -- r(num_turns,
    wall_seconds) = 0.932 over 90 rows of qwen38fnq3nothinkdgx, where wall
    spread is 25.0x and seconds-per-turn spread is 2.8x (#353). Dividing
    removes the count.

    It does NOT remove the per-turn size, which is why `homogeneous()` gates
    it: on a cell where a turn costs 6.9 s on one task and 47.9 s on another,
    the quotient is still carrying workload and a median over it describes
    nothing.
    """
    v = [
        r["wall_seconds"] / r["num_turns"]
        for r in rows
        if r.get("num_turns") and r.get("wall_seconds")
    ]
    return statistics.median(v) if v else None


#: Above this ratio between a cell's cheapest and dearest per-task turn,
#: seconds-per-turn is not isolating the engine and should not be read as
#: though it were. 2.0 is where the measured cells separate cleanly:
#: qwen38fnq3nothinkdgx sits at 1.6x and every vLLM NVFP4 cell at 3.9x or
#: worse, up to 8.4x (#353).
HOMOGENEITY_LIMIT = 2.0


def homogeneous(rows_by_task: Mapping[str, Sequence[Row]]) -> tuple[bool, float | None]:
    """(is seconds-per-turn readable here, the cell's own spread).

    Takes a cell split by task, because the question is whether a turn costs
    about the same whatever the task -- which is a property of the cell, not
    of the metric.
    """
    per_task = [s for rows in rows_by_task.values() if (s := seconds_per_turn(rows))]
    if len(per_task) < 2:
        return True, None
    spread = max(per_task) / min(per_task)
    return spread <= HOMOGENEITY_LIMIT, spread


def retries(rows: Iterable[Row]) -> tuple[int, int]:
    """(total prefill-failure retries, trials that recorded a count) for a cell.

    #266: an MTP arm re-prefills on an HTTP 500 (`prefill failed at position
    N`) the control arm never sees; the shim's retry usually succeeds, so the
    row reads `passed: true` and a reader sees a slightly slow arm, not a
    failing one. The extra re-prefill is cycles that do not draft, so it is a
    confound in every MTP-versus-control wall-time comparison and it moves the
    `drafting / cycles` denominator #235 reads.

    `prefill_failures` is stamped on the row by the harness
    (`benchmarks/agent/prefill_failures.Probe`). `None` means no server log was
    read -- unknown, not zero -- so a row without the field does not count as a
    measured zero. The return carries both the summed retries and how many rows
    carried a number, so a reader sees the count and that it was measured, not
    assumed: `0 across 3` is a real control result, `0 across 0` is unknown.
    """
    measured = [
        r["prefill_failures"] for r in rows if r.get("prefill_failures") is not None
    ]
    return sum(measured), len(measured)


@dataclasses.dataclass(frozen=True)
class HiddenSummary:
    """The held-out verdict for a set of rows (#726, #803).

    `rows` counts every row that holds tests out; `whole` is how many of them
    passed the held-out run outright under `results.hidden_verdict()`.
    `tests_passed` / `tests_total` sum `passed` and `passed + failed` over the
    rows whose held-out run collected tests. `invalid` rows ended in a
    collection error with nothing collected (#801): that measures the task,
    not the model, so it is never folded in as 0/N. `no_result` rows never ran
    the held-out tests, most often a timeout.
    """

    rows: int
    whole: int
    tests_passed: int
    tests_total: int
    invalid: int
    no_result: int


def recipes(rows: Iterable[Row]) -> list[tuple[str, str, str, str, int]]:
    """Each recipe the rows ran: (commit, state, upstream, pin reason, rows).

    From `env.recipe`, which `server_facts.py` writes since 2026-10-26. A row
    without it is absent here, not "unknown": older rows predate the field.
    """
    counts: collections.Counter[tuple[str, str, str, str]] = collections.Counter()
    for r in rows:
        rec = (r.get("env") or {}).get("recipe")
        if not isinstance(rec, dict):
            continue
        counts[
            (
                str(rec.get("commit") or "?"),
                str(rec.get("state") or "?"),
                str(rec.get("upstream") or "?"),
                str(rec.get("pin_reason") or ""),
            )
        ] += 1
    return [(*key, n) for key, n in sorted(counts.items())]


def engine_pins(rows: Iterable[Row]) -> list[tuple[str, str, str, str, int]]:
    """Each pinned venv engine the rows ran: (version, state, upstream, reason,
    rows).

    From `env.engine_pin`, which `server_facts.py` writes for a backend with
    an `engine_pin` (#1744). A row without it had no pin.
    """
    counts: collections.Counter[tuple[str, str, str, str]] = collections.Counter()
    for r in rows:
        rec = (r.get("env") or {}).get("engine_pin")
        if not isinstance(rec, dict):
            continue
        counts[
            (
                str(rec.get("version") or "?"),
                str(rec.get("state") or "?"),
                str(rec.get("upstream") or "?"),
                str(rec.get("pin_reason") or ""),
            )
        ] += 1
    return [(*key, n) for key, n in sorted(counts.items())]


def hidden_summary(rows: Iterable[Row]) -> HiddenSummary | None:
    """Sum the held-out verdict over `rows`, or None when none holds tests out.

    #803: this is the half of a `--replay-hard` row that report.py used to
    drop. `passed` is the VISIBLE suite; two M5 Max read-outs (#749, #762)
    published it as the result of a hard-set run while the held-out run,
    recorded on the same rows, told a different story.
    """
    held = [r for r in rows if "hidden" in r]
    if not held:
        return None
    whole = tests_passed = tests_total = invalid = no_result = 0
    for r in held:
        if results.hidden_verdict(r):
            whole += 1
        c = (r.get("hidden") or {}).get("counts")
        if not c:
            no_result += 1
            continue
        ran = c.get("passed", 0) + c.get("failed", 0)
        if ran == 0 and c.get("errors", 0) > 0:
            invalid += 1
            continue
        tests_passed += c.get("passed", 0)
        tests_total += ran
    return HiddenSummary(
        len(held), whole, tests_passed, tests_total, invalid, no_result
    )


def _hidden_cell(got: HiddenSummary) -> str:
    parts = [
        f"{got.whole}/{got.rows} whole",
        f"{got.tests_passed}/{got.tests_total} tests",
    ]
    if got.invalid:
        parts.append(f"{got.invalid} invalid")
    if got.no_result:
        parts.append(f"{got.no_result} no result")
    return " · ".join(parts)


def distinguishable(a: float | None, b: float | None) -> bool:
    """Whether two medians differ by enough for three trials to tell them apart."""
    if not a or not b:
        return False
    lo, hi = sorted((a, b))
    return (hi - lo) / lo >= RESOLUTION


def saturated_cells(
    by_cell: Mapping[CellKey, Sequence[Row]], min_trials: int = 3
) -> list[tuple[str, str, int]]:
    """Cells where every trial passed. Saturation is not excellence (#55 A4).

    A 100% cell says the task is too easy for this backend to fail, which is a
    property of the TASK -- not of the backend. Ranking backends on saturated
    tasks flatters whoever met the low bar first, and #4 exists because the
    whole task set is close to saturated.

    n=3 is the minimum reported here for the same reason #23 gives: below it,
    100% is 100% of a very small denominator. A 3/3 cell clears >37% by exact
    binomial, but not 90%; a 15/15 cell clears >85%. Both are worth flagging,
    with the caveat proportional to sample size.
    """
    saturated = []
    for (backend, task), rows in by_cell.items():
        if len(rows) < min_trials:
            continue
        n_passed = sum(1 for r in rows if results.verdict(r))
        if n_passed == len(rows):
            saturated.append((backend, task, len(rows)))
    return sorted(saturated)


def untouched_cells(
    by_cell: Mapping[CellKey, Sequence[Row]],
) -> list[tuple[str, str, str]]:
    """Cells where every trial failed with the same oracle output (#55 A3).

    An excision is applied and every trial produces the same failure message ->
    the agent never touched the file. The oracle is the excised control, and
    the failure is what a virgin tree gives. This is a distinct diagnosis from
    "the model wrote wrong code": a wrong fix produces a different failure.

    Identical PASS output is filtered out. `script-reverse` and friends emit a
    terse fixed string on success ("3/3 checks passed"), which is not the
    signal this check is looking for.
    """
    suspect = []
    for (backend, task), rows in by_cell.items():
        if len(rows) < 2:
            continue
        outs = {r.get("pytest", "") for r in rows if not r.get("passed")}
        n_failed = sum(1 for r in rows if not results.verdict(r))
        if n_failed == len(rows) and len(outs) == 1 and outs != {""}:
            suspect.append((backend, task, next(iter(outs))))
    return suspect


def unedited_cells(
    by_cell: Mapping[CellKey, Sequence[Row]],
) -> list[tuple[str, str, int, int]]:
    """Cells whose failures all left the source unedited (#770, #55 A/2).

    `edited_source` says whether `git diff HEAD` showed any change outside
    tests/ after the agent ran. When every failed trial in a cell changed
    nothing, the failures say the edits never reached the disk -- the client,
    its tools or the sandbox -- not that the model wrote wrong code. A cell
    with no failures is not flagged: an all-pass cell has passed == edited on
    every trial, and that is not plumbing. Rows from before the field, and
    excluded rows, are not judged. Returns (backend, task, failures, trials),
    counted over the rows that carry the field.
    """
    suspect = []
    for (backend, task), rows in by_cell.items():
        judged = [
            r for r in rows if "edited_source" in r and not results.is_excluded(r)
        ]
        failed = [r for r in judged if not results.verdict(r)]
        if failed and not any(r["edited_source"] for r in failed):
            suspect.append((backend, task, len(failed), len(judged)))
    return suspect


def render(
    by_cell: Mapping[CellKey, Sequence[Row]], backends: Sequence[str]
) -> list[str]:
    tasks = sorted({task for _, task in by_cell})
    out = [f"| task | {' | '.join(backends)} |", "|---" * (len(backends) + 1) + "|"]
    for task in tasks:
        cols = []
        for b in backends:
            got = summarize(by_cell.get((b, task), []))
            cols.append(
                "-"
                if not got
                else f"{got[2]:.1f}s ({got[0]}/{got[1]})"
                if got[2]
                else f"({got[0]}/{got[1]})"
            )
        out.append(f"| `{task}` | {' | '.join(cols)} |")

    # Excision only, matching the published tables: script tasks are a
    # different class and pooling them flatters whoever is good at boilerplate.
    out.append("")
    for b in backends:
        ex = [
            r
            for (bb, task), rows in by_cell.items()
            if bb == b and not task.startswith(SCRIPT_PREFIX)
            for r in rows
        ]
        got = summarize(ex)
        if got:
            median = f"{got[2]:.1f}s" if got[2] else "n/a"
            out.append(
                f"**{b}** excision: {got[0]}/{got[1]} passed, median {median}, "
                f"worst {got[3]:.1f}s, spread {got[4]}x"
            )
        # #266: say the re-prefills this arm carried that a control arm does
        # not. Absolute count, never a ratio; silent when no row measured it.
        total, measured = retries(ex)
        if measured:
            out.append(
                f"  prefill-failure retries: {total} across {measured}/{len(ex)} "
                f"trials (#266)"
            )
        # #1257: a pinned winner is a deliberate old build. Name the commit,
        # the pin and its reason, so a reader can tell it from a forgotten one.
        every = [r for (bb, _), rows in by_cell.items() if bb == b for r in rows]
        for commit, state, upstream, reason, n in recipes(every):
            line = (
                f"**{b}** recipe: {commit} "
                f"{'PINNED' if state == 'pinned' else state} in {n} row(s), "
                f"upstream {upstream}"
            )
            if state == "pinned":
                line += f" -- {reason or 'no reason recorded'} (#1257)"
            out.append(line)
        # #1744: the same for a venv engine held below its newest release.
        for version, state, upstream, reason, n in engine_pins(every):
            out.append(
                f"**{b}** engine: {version} "
                f"{'PINNED' if state == 'pinned' else state} in {n} row(s), "
                f"upstream {upstream} -- {reason or 'no reason recorded'} (#1744)"
            )

    # #803: the held-out verdict, beside the visible one and never merged into
    # it. Silent unless some row holds tests out (#726).
    hidden_tasks = [
        t
        for t in tasks
        if any(hidden_summary(by_cell.get((b, t), [])) for b in backends)
    ]
    if hidden_tasks:
        out += [
            "",
            (
                "**Hidden tests (#726)** -- the held-out verdict; the table above "
                "is the visible suite. A collection error is invalid, not 0/N (#801)."
            ),
            "",
            f"| task | {' | '.join(backends)} |",
            "|---" * (len(backends) + 1) + "|",
        ]
        for task in hidden_tasks:
            cols = []
            for b in backends:
                hid = hidden_summary(by_cell.get((b, task), []))
                cols.append(_hidden_cell(hid) if hid else "-")
            out.append(f"| `{task}` | {' | '.join(cols)} |")
        out.append("")
        for b in backends:
            hid = hidden_summary(
                [r for t in hidden_tasks for r in by_cell.get((b, t), [])]
            )
            if not hid:
                continue
            share = (
                f" ({hid.tests_passed / hid.tests_total:.1%})"
                if hid.tests_total
                else ""
            )
            line = (
                f"**{b}** hidden: {hid.whole}/{hid.rows} whole-task passes, "
                f"{hid.tests_passed}/{hid.tests_total} tests{share}"
            )
            if hid.invalid:
                line += f", {hid.invalid} invalid"
            if hid.no_result:
                line += f", {hid.no_result} no result"
            out.append(line)

    if len(backends) == 2:
        # #353: a wall ratio between two arms of the same model and engine is a
        # composite of an engine effect and a behavioral one, and wall time
        # alone cannot say which moved. Read turns first -- it is a count, so it
        # needs no precondition -- then the rates.
        a, b = backends
        rows_a = {t: by_cell.get((a, t), []) for t in tasks}
        rows_b = {t: by_cell.get((b, t), []) for t in tasks}
        flat_a = [r for rows in rows_a.values() for r in rows]
        flat_b = [r for rows in rows_b.values() for r in rows]
        ta, tb = turns(flat_a), turns(flat_b)
        sa, sb = seconds_per_turn(flat_a), seconds_per_turn(flat_b)
        ok_a, spread_a = homogeneous(rows_a)
        ok_b, spread_b = homogeneous(rows_b)
        if ta and tb:
            out += ["", "**What moved: the agent, or the engine? (#353)**", ""]
            out.append(f"- turns: {ta:.0f} -> {tb:.0f}, ratio **{tb / ta:.3f}**")
            if abs(tb / ta - 1) < 0.05:
                out.append(
                    "  - at ~1.0 the treatment did not change what the agent did, "
                    "so any wall difference is the engine"
                )
            else:
                out.append(
                    "  - away from 1.0 the treatment changed the agent's "
                    "BEHAVIOR; a wall ratio here is not an engine measurement"
                )
            if sa and sb:
                gate = "readable" if (ok_a and ok_b) else "NOT readable"
                out.append(
                    f"- seconds/turn: {sa:.2f}s -> {sb:.2f}s, "
                    f"ratio **{sb / sa:.3f}** -- {gate}"
                )
                for name, ok, spread in ((a, ok_a, spread_a), (b, ok_b, spread_b)):
                    if spread and not ok:
                        out.append(
                            f"  - `{name}` per-task turn cost spans {spread:.1f}x "
                            f"(limit {HOMOGENEITY_LIMIT:.1f}x), so this quotient "
                            "still carries workload -- report the per-task "
                            "disagreement, not a median over it"
                        )

        out += ["", "**Can three trials tell them apart?**", ""]
        for task in tasks:
            ga = summarize(by_cell.get((a, task), []))
            gb = summarize(by_cell.get((b, task), []))
            if not (ga and gb and ga[2] and gb[2]):
                continue
            lo, hi = sorted((ga[2], gb[2]))
            gap = (hi - lo) / lo
            verdict = "YES" if distinguishable(ga[2], gb[2]) else "no"
            out.append(
                f"- `{task}`: {gap:.0%} apart -- **{verdict}** "
                f"(needs {RESOLUTION:.0%}; #23)"
            )

        # #266: a wall-time A/B is not honest until it says the treatment arm
        # carried re-prefills the control did not. Report each arm's count so a
        # difference is visible beside the timing, not buried in a log.
        counts = []
        for arm in (a, b):
            ex = [
                r
                for (bb, task), rows in by_cell.items()
                if bb == arm and not task.startswith(SCRIPT_PREFIX)
                for r in rows
            ]
            total, measured = retries(ex)
            counts.append((arm, total, measured))
        if any(m for _, _, m in counts):
            out += ["", "**Prefill-failure retries (#266 confound):**", ""]
            for name, total, measured in counts:
                seen = f"{measured} trial(s) measured" if measured else "none measured"
                out.append(f"- **{name}**: {total} retries ({seen})")
    return out


def _instant(text: str) -> datetime.datetime:
    """`text` as an aware datetime; a bound with no offset is New York time."""
    when = datetime.datetime.fromisoformat(text)
    if when.tzinfo is None:
        when = when.replace(tzinfo=zoneinfo.ZoneInfo("America/New_York"))
    return when


def window(
    rows: list[Row], since: str | None = None, until: str | None = None
) -> list[Row]:
    """Rows whose `started` falls in the half-open-ish range (since, until].

    `since` is exclusive and `until` inclusive, matching the original --since.
    Both sides are parsed and compared as instants: rows from the i9 client
    carry `+0000` and the rest `-0400`, so string order is not time order
    (#1259). A row missing `started` is dropped by `since` and kept by
    `until`; real rows always carry `started`. The two together isolate one
    build of a force-pushed backend (#328).
    """
    if since:
        floor = _instant(since)
        rows = [r for r in rows if r.get("started") and _instant(r["started"]) > floor]
    if until:
        ceiling = _instant(until)
        rows = [
            r for r in rows if not r.get("started") or _instant(r["started"]) <= ceiling
        ]
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", action="append", required=True)
    p.add_argument(
        "--results",
        type=pathlib.Path,
        default=RESULTS,
        help="the ledger to read (default: this machine's results.jsonl)",
    )
    p.add_argument("--client", default="opencode")
    p.add_argument("--since", help="ISO timestamp; only rows started after it")
    p.add_argument(
        "--until",
        help="ISO timestamp; only rows started at or before it. With --since it "
        "brackets a window -- e.g. to isolate one build of a force-pushed "
        "backend, whose engine_version changes under a fixed name (#328).",
    )
    args = p.parse_args(argv)

    provenance.configure()
    log_file = provenance.tee("report", machine_specific=True)
    provenance.banner(logger, engines=True)
    # ledger_summary.load() is the tested reader: it drops dry runs, drops rows
    # whose control did not fail (an excision the tests could not see), and
    # normalizes `passed` through verdict() so a timeout lands as False rather
    # than vanishing from the denominator. Reading results.jsonl any other way
    # is how fourteen legacy-keyed rows got counted (#29).
    rows, discarded, retired, cheats = ledger_summary.load(args.results)
    if discarded or cheats:
        logger.info(
            "  dropped: %d control-did-not-fail, %d touched tests; %d excluded/dry-run",
            discarded,
            cheats,
            retired,
        )
    # #801: re-graded held-out verdicts, applied to the rows they match by
    # patch sha256. The ledger is never rewritten; the record says why.
    rows, regraded = results.apply_hidden_rescores(rows)
    if regraded:
        logger.info(
            "  hidden: %d row(s) re-graded from %s (#801)",
            regraded,
            results.RESCORES.name,
        )
    rows = window(rows, args.since, args.until)
    by_cell = cells(rows, set(args.backend), args.client)
    if not by_cell:
        logger.info("no trials for %s under %s", args.backend, args.client)
        return 1
    for line in render(by_cell, args.backend):
        logger.info(line)

    # #55 A3: a cell where every trial fails with the same oracle output is a
    # cell where the tree was never touched. Model wrote wrong code produces a
    # DIFFERENT failure; a virgin excision produces the SAME one every time.
    untouched = untouched_cells(by_cell)
    if untouched:
        logger.warning("")
        logger.warning(
            "%d cell(s) look UNTOUCHED -- every trial failed with the same "
            "oracle output (#55):",
            len(untouched),
        )
        for backend, task, out in untouched:
            logger.warning("  %s %s: %s", backend, task, out[:80])

    # #770 (#55 A/2): failures that edited nothing are plumbing, not a model.
    unedited = unedited_cells(by_cell)
    if unedited:
        logger.warning("")
        logger.warning(
            "%d cell(s) failed only by EDITING NOTHING -- every failed trial left "
            "the source unchanged, so the edits never reached the disk (#770):",
            len(unedited),
        )
        for backend, task, failures, trials in unedited:
            logger.warning(
                "  %s %s: %d of %d trials failed, none edited the source",
                backend,
                task,
                failures,
                trials,
            )

    # #55 A4: saturation is not excellence. A 100% cell says the task is too
    # easy for this backend to fail, which is a property of the task, not the
    # backend. Flagged as info so rankings do not read the wrong signal off it.
    saturated = saturated_cells(by_cell)
    if saturated:
        logger.info("")
        logger.info(
            "%d cell(s) at 100%% -- SATURATED, not necessarily excellent (#55 / #4):",
            len(saturated),
        )
        for backend, task, n in saturated:
            logger.info("  %s %s: %d/%d", backend, task, n, n)

    logger.info("log: %s", provenance.display_path(log_file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
