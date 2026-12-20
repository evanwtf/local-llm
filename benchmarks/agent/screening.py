"""Stop a run once it can no longer earn a place: the #762 early stop.

**Why this exists.** Compute time is finite, and not spending it on bad models
is a primary goal (operator, 2026-09-27). #762's thresholds were settled on
2026-09-25, but nothing enforced them: two Sushi runs on the M5 Max ran their
full 8-9 hours, and the failure rule, applied afterwards, would have fired at
trial 34 of 42 and at trial 40 of 41.

Two stops, both against the **leader**: the best stack on the same task set and
client in this machine's ledger (highest pass rate, then the smallest sum of
per-task medians), on the same client version when there is one
(``choose_leader``).

- **Failure stop**, after every trial: ``ceil(0.30 x leader passes)``, with the
  leader's pass rate scaled to this run's planned trials. The operator's
  example: a 20/20 leader stops a 20-trial run at its 6th failure.
- **Time stop**, once every task has run its first trial: at 2x the leader's
  time on the same (task, trial) pairs. Waiting for the first round keeps one
  slow first task from ending a run.

A failure is the visible verdict's failure (``results.verdict``, with its
guards): a timeout, a failed suite, or a pass that edited the tests. Hidden
(#726) verdicts do not drive the stop -- every stack fails some held-out tests,
so they would stop everything. Excluded rows never count.

A timeout counts at the full per-trial limit. Rows do not record their limit,
so the leader's timeouts count at this run's ``--timeout`` too.

An abort on a first run means "check the configuration" before it means
"veto" (operator, 2026-09-25): the chat template, the parsers, the reasoning
effort, the context length, the sampler. The abort record says so.
"""

from __future__ import annotations

import datetime
import json
import math
import pathlib
import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import replay
import results

#: The operator's thresholds (#762, 2026-09-25).
FAILURE_FRACTION = 0.30
TIME_MULTIPLE = 2.0

Row = dict[str, Any]


def is_failure(row: Row) -> bool:
    """A trial that did not earn a pass: timeout, failed suite, or a guard."""
    return not results.verdict(row)


def seconds(row: Row, timeout: float) -> float:
    """Wall seconds, with a timeout at the full limit."""
    if row.get("error") == "timeout" or row.get("wall_seconds") is None:
        return float(timeout)
    return float(row["wall_seconds"])


def failure_threshold(leader_passes: int, leader_rows: int, planned: int) -> int:
    """Failures that stop a run of ``planned`` trials against this leader."""
    expected = leader_passes / leader_rows * planned
    return math.ceil(round(FAILURE_FRACTION * expected, 9))


@dataclass(frozen=True)
class Leader:
    batch: str
    passes: int
    rows: int
    #: (task, trial) -> seconds, timeouts at the limit
    times: dict[tuple[str, int], float] = field(default_factory=dict)
    #: task -> median seconds, for a (task, trial) the leader never ran
    medians: dict[str, float] = field(default_factory=dict)
    #: The run's client version (``client_version_of``), or several joined by "+".
    client_version: str = "unrecorded"

    def time_for(self, task: str, trial: int) -> float:
        return self.times.get((task, trial), self.medians[task])

    @property
    def trial_counts(self) -> dict[str, int]:
        """task -> how many trials of it this run has."""
        counts: dict[str, int] = {}
        for task, _ in self.times:
            counts[task] = counts.get(task, 0) + 1
        return counts

    @property
    def total(self) -> float:
        return sum(self.medians.values())


def leader_from_rows(
    rows: Sequence[Row], batch: str, timeout: float = 1800.0
) -> Leader:
    times = {(r["task"], int(r["trial"])): seconds(r, timeout) for r in rows}
    by_task: dict[str, list[float]] = {}
    for (task, _), secs in times.items():
        by_task.setdefault(task, []).append(secs)
    return Leader(
        batch=batch,
        passes=sum(1 for r in rows if not is_failure(r)),
        rows=len(rows),
        times=times,
        medians={t: statistics.median(v) for t, v in by_task.items()},
        client_version="+".join(sorted({client_version_of(r) for r in rows})),
    )


#: Rows without a batch start a new run after a gap this long (seconds).
RUN_GAP_SECONDS = 3 * 3600


def runs(
    rows: Iterable[Row], suites: dict[str, str] | None = None
) -> dict[str, list[Row]]:
    """Group rows into runs: one launch of one stack.

    A row with a ``batch`` belongs to that batch. The DGX cluster's rows carry
    no batch (``batch: null``), and one backend there has several runs over
    several days, some on half the task set. Those rows split per backend,
    client, and suite, then in start order into a new run whenever a (task,
    trial) pair repeats or ``RUN_GAP_SECONDS`` pass between two rows. The key
    is then ``backend@<first started, to the minute>``.

    The suite split comes first because a standard run and a replay run
    launched back to back share no task names and sit under the gap: without
    it, the cluster's runs fused into 17-task groups that matched neither set.
    "hard" groups with "replay", though: one launch runs both (#900).
    ``suites`` maps task name to suite (``suite_map``); a task missing from it
    falls back to its name: "replay" for ``replay-*``, else "standard".
    """
    out: dict[str, list[Row]] = {}
    batched: dict[str, dict[Any, list[Row]]] = {}
    loose: dict[tuple[str, str, str], list[Row]] = {}
    for r in rows:
        if r.get("batch"):
            batched.setdefault(r["batch"], {}).setdefault(r.get("backend"), []).append(
                r
            )
        else:
            key = (r.get("backend", "?"), r.get("client", "?"), _family(r, suites))
            loose.setdefault(key, []).append(r)
    # One launch can name two backends on one engine, and both stamp the same
    # batch. A run is one stack, so they split; a single-backend batch keeps
    # its plain name, which is what the log prints and --early-stop-leader
    # selects by (code review, 2026-10-05).
    for batch, by_backend in batched.items():
        if len(by_backend) == 1:
            out[batch] = next(iter(by_backend.values()))
            continue
        for backend, rs in by_backend.items():
            out[f"{batch}/{backend}"] = rs
    for (backend, _client, _set), rs in loose.items():
        rs.sort(key=lambda r: _when(r))
        current: list[Row] = []
        seen: set[tuple[str, int]] = set()
        for r in rs:
            pair = (r["task"], int(r["trial"]))
            gap = (_when(r) - _when(current[-1])).total_seconds() if current else 0.0
            if current and (pair in seen or gap > RUN_GAP_SECONDS):
                out[f"{backend}@{current[0]['started'][:16]}"] = current
                current, seen = [], set()
            current.append(r)
            seen.add(pair)
        if current:
            out[f"{backend}@{current[0]['started'][:16]}"] = current
    return out


def suite_map(cfg: dict[str, Any]) -> dict[str, str]:
    """Task name -> suite from tasks.toml: "standard", "replay" (#714), or "hard"."""
    out = {}
    for t in cfg.get("task", []):
        if not replay.is_replay(t):
            out[t["name"]] = "standard"
        else:
            out[t["name"]] = "hard" if replay.suite(t) == "hard" else "replay"
    return out


def _suite(row: Row, suites: dict[str, str] | None) -> str:
    task = row.get("task", "")
    if suites and task in suites:
        return suites[task]
    return "replay" if task.startswith("replay-") else "standard"


def _family(row: Row, suites: dict[str, str] | None) -> str:
    """The suite for grouping runs: "hard" counts as "replay" (#900).

    One launch runs both with ``--replay --replay-hard``. Split apart, a
    14-task launch became two 7-task runs, so no run held all 14 tasks and
    the early stop never found a leader.
    """
    suite = _suite(row, suites)
    return "replay" if suite == "hard" else suite


def _when(row: Row) -> datetime.datetime:
    return datetime.datetime.fromisoformat(row["started"])


def image_tools_broken(image: str | None) -> bool:
    """Whether a client image ran OpenCode with grep and glob failing. #968

    The images before the fix carried no ripgrep, and every grep and glob call
    failed; the fixed images declare ``ripgrep=``. A row with no image ran on
    bare metal, where OpenCode's own ripgrep worked.
    """
    return bool(image) and "ripgrep=" not in str(image)


def _row_image(row: Row) -> str | None:
    env = row.get("env")
    machine = env.get("client_machine") if isinstance(env, dict) else None
    image = machine.get("client_image") if isinstance(machine, dict) else None
    return image if isinstance(image, str) else None


UNRECORDED = "unrecorded"
_VERSION = re.compile(r"v?(\d+(?:\.\d+)+[0-9A-Za-z.+\-]*)")


def normalize_version(raw: str) -> str:
    """``opencode v2.5.1`` -> ``2.5.1``; a pre-release suffix is kept.

    OpenCode 1.x prints ``1.18.34`` and 2.x prints ``opencode v2.5.1``; both
    are stored as printed (``results.client_version``). Only the tool name and
    the ``v`` go: ``2.6.0-beta.1`` stays apart from ``2.6.0``. A string with
    no version number stays as written.
    """
    found = _VERSION.search(raw)
    return found.group(1) if found else raw.strip()


def client_version_of(row: Row) -> str:
    """The row's client version (``normalize_version``), or ``unrecorded``.

    A row without ``client_version`` falls back to its ``env`` entry for the
    client.
    """
    raw = row.get("client_version")
    if not (isinstance(raw, str) and raw.strip()):
        env = row.get("env")
        raw = env.get(row.get("client", "opencode")) if isinstance(env, dict) else None
    if not (isinstance(raw, str) and raw.strip()):
        return UNRECORDED
    return normalize_version(raw)


def leader_pool(
    history: Iterable[Row], selector: str, suites: dict[str, str] | None = None
) -> list[Row]:
    """The rows a pinned leader may come from (#762).

    ``selector`` is a batch name, a run key (``backend@YYYY-MM-DDTHH:MM``, as
    the log prints it), or a backend name. The DGX ledger has no batches, so a
    batch alone could never pin a leader there. An unknown selector gives no
    rows, so the run has no early stop rather than the automatic leader.
    """
    rows = list(history)
    batch = [r for r in rows if r.get("batch") == selector]
    if batch:
        return batch
    if "@" in selector:
        return list(runs(rows, suites).get(selector, []))
    return [r for r in rows if r.get("backend") == selector]


def default_leader(cfg: dict[str, Any], machine: str) -> str | None:
    """The operator's pinned leader for ``machine``, from tasks.toml (#762)."""
    pinned = cfg.get("early_stop", {}).get("leader", {})
    value = pinned.get(machine)
    return str(value) if value else None


def pick_leader(
    history: Iterable[Row],
    tasks: Sequence[str],
    client: str,
    exclude_batch: str | None,
    timeout: float = 1800.0,
    suites: dict[str, str] | None = None,
    tools_broken: bool | None = None,
    at_least: dict[str, int] | None = None,
) -> Leader | None:
    """The best earlier run that ran every one of ``tasks`` on ``client``.

    ``tools_broken``, when given, keeps only runs whose client's tools worked
    the same way as this run's (``image_tools_broken``). Without it, the
    cluster judged fixed-client runs against a broken-client leader (#992).

    ``at_least``, when given, maps a task to the fewest trials of it that a run
    needs (``choose_leader``).

    None when no run qualifies; the caller runs without an early stop.
    """
    wanted = set(tasks)
    pool = [
        r
        for r in history
        if (not exclude_batch or r.get("batch") != exclude_batch)
        and r.get("client") == client
        and r.get("task") in wanted
        and not r.get("dry_run")
        and not results.is_excluded(r)
        and (tools_broken is None or image_tools_broken(_row_image(r)) == tools_broken)
    ]
    candidates = [
        leader_from_rows(rows, key, timeout)
        for key, rows in runs(pool, suites).items()
        if {r["task"] for r in rows} == wanted
    ]
    # A leader that never passed sets a failure threshold of ceil(0.30 x 0) =
    # 0, which stops a new run after its first trial, a pass included. It is
    # no bar to clear, so it is no leader (code review, 2026-10-05).
    candidates = [c for c in candidates if c.passes > 0]
    if at_least is not None:
        candidates = [
            c
            for c in candidates
            if all(c.trial_counts.get(t, 0) >= n for t, n in at_least.items())
        ]
    if not candidates:
        return None
    return max(candidates, key=lambda c: (c.passes / c.rows, -c.total))


def choose_leader(
    history: Iterable[Row],
    tasks: Sequence[str],
    client: str,
    version: str,
    *,
    pinned: str | None = None,
    exclude_batch: str | None = None,
    timeout: float = 1800.0,
    suites: dict[str, str] | None = None,
    tools_broken: bool | None = None,
) -> tuple[Leader | None, str | None]:
    """The early-stop leader for a run on ``client`` ``version``, and a warning.

    The client version moves a stack's time by itself: one stack took 4,358.7 s
    on OpenCode 2.0.32 and 4,104.4 s on 2.3.2 (#1735). So a run on this run's
    own version leads, when it has at least as many trials of each task as the
    best run of all. Without that condition a run that the early stop itself cut
    short becomes the bar for the next one.

    With no such run, the best one leads anyway and the warning names its
    version. OpenCode releases every few days. Dropping the leader would turn
    the stop off after each release, and the stop needs 200% of the leader's
    time, far more than the 6% that the client moved. The same rule holds for a
    pinned leader (``leader_pool``), inside the pin's own runs.
    """
    rows = list(history)
    pool = leader_pool(rows, pinned, suites) if pinned else rows
    best = pick_leader(
        pool, tasks, client, exclude_batch, timeout, suites, tools_broken
    )
    if best is None or (version != UNRECORDED and best.client_version == version):
        return best, None
    same = [
        r for r in pool if version != UNRECORDED and client_version_of(r) == version
    ]
    lead = pick_leader(
        same,
        tasks,
        client,
        exclude_batch,
        timeout,
        suites,
        tools_broken,
        at_least=best.trial_counts,
    )
    if lead is not None:
        return lead, None
    return best, (
        f"leader {best.batch} ran on {client} {best.client_version}, this run is on "
        f"{version}; no comparable run on {version} exists (#1735)"
    )


def should_stop(
    done: Sequence[Row],
    leader: Leader,
    tasks: Sequence[str],
    planned: int,
    timeout: float,
) -> tuple[bool, str]:
    """Should this run stop now? Returns (stop, the reason with its numbers)."""
    counted = [r for r in done if not results.is_excluded(r)]
    failures = sum(1 for r in counted if is_failure(r))
    threshold = failure_threshold(leader.passes, leader.rows, planned)
    if failures >= threshold:
        return True, (
            f"failure stop: {failures} failures in {len(counted)} trials, "
            f"threshold {threshold} = ceil({FAILURE_FRACTION} x leader "
            f"{leader.batch} {leader.passes}/{leader.rows} scaled to {planned})"
        )
    if not {t for t in tasks} <= {r["task"] for r in counted if int(r["trial"]) == 1}:
        return False, f"{failures} failures, threshold {threshold}; round 1 not done"
    ours = sum(seconds(r, timeout) for r in counted)
    theirs = sum(leader.time_for(r["task"], int(r["trial"])) for r in counted)
    ratio = ours / theirs
    if ratio >= TIME_MULTIPLE:
        return True, (
            f"time stop: {ours:.1f} s against leader {leader.batch}'s "
            f"{theirs:.1f} s on the same trials ({100 * ratio:.1f}%, "
            f"limit {100 * TIME_MULTIPLE:.0f}%)"
        )
    return False, (
        f"{failures} failures, threshold {threshold}; time {100 * ratio:.1f}% "
        f"of the leader's"
    )


def write_abort(
    path: pathlib.Path,
    *,
    batch: str | None,
    backend: str,
    client: str,
    tasks: Sequence[str],
    done: Sequence[Row],
    leader: Leader,
    reason: str,
    first_run: bool,
    when: str,
    series_run: int | None = None,
) -> dict[str, Any]:
    """Append one abort record beside the ledger. The rows stay in the ledger."""
    counted = [r for r in done if not results.is_excluded(r)]
    kinds: dict[str, int] = {}
    for r in counted:
        if not is_failure(r):
            continue
        if r.get("error") == "timeout":
            kind = "timeout"
        elif r.get("passed") and r.get("touched_tests"):
            kind = "touched tests"
        elif r.get("passed"):
            kind = "guard"
        else:
            kind = "test failure"
        kinds[kind] = kinds.get(kind, 0) + 1
    record: dict[str, Any] = {
        "when": when,
        "batch": batch,
        "backend": backend,
        "client": client,
        "tasks": list(tasks),
        "trials_done": len(counted),
        "failure_kinds": kinds,
        "leader": {
            "batch": leader.batch,
            "passes": leader.passes,
            "rows": leader.rows,
            "client_version": leader.client_version,
        },
        "reason": reason,
        "state": (
            "check the configuration before a veto (first run)"
            if first_run
            else "screened out"
        ),
    }
    if series_run is not None:
        record["series_run"] = series_run
    with path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    return record
