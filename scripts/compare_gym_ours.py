"""Run our harness and NeMo Gym head to head, then summarize both arms (#1599).

#1599 compares two harnesses on the same model, engine, tasks and client host:
ours (`benchmarks/agent/run.py`, driven by `scripts/client_container.py`) and
NeMo Gym's `opencode_agent` on the task folders `scripts/export_gym_tasks.py`
writes. The two arms report time and tokens each in its own way, so the
summary takes both from the engine's own log (`llama_log_requests.py`), over
each trial's window.

`run` drives one trial at a time, both arms, for `--rounds` rounds. Each round
shuffles the tasks with a recorded seed, and the arm that goes first alternates
from task to task (and flips each round), so neither arm always runs first.
Before each trial it waits until the server's slots are idle, so no request
from the previous trial still runs. Each trial appends one JSONL row. A restart
reads the rows and skips every trial already recorded. `--stop-at` (ISO 8601
with an offset) starts no trial at or after that time: the trial in flight
finishes, and the driver logs that it stopped on time. `--proxy-check DIR`
refuses to start unless `ours-first-user.txt` and `gym-first-user.txt` in DIR,
each arm's first user message to the model, are the same bytes apart from one
trailing newline: a pin that changes the prompt on one side stops the run.

    uv run python scripts/compare_gym_ours.py run --out $OUT --trials $RUN/trials.jsonl \\
        --artifacts $RUN --ours-repo $H/git/local-llm --ours-home $H \\
        --facts $H/facts.json --gym-dir ~/gym-pilot/Gym --seed 1599
    uv run python scripts/compare_gym_ours.py summarize --trials $RUN/trials.jsonl \\
        --llama-log $LOG --start-epoch <epoch>

`summarize` scores a Gym row 0 when it timed out, by any of three signs:
response status `incomplete`, an invocation `error_type` of `timeout`, or agent
time that reached the agent timeout.

Pairs match by (task, round): a round pairs when both arms have a scored trial,
and every row left out is listed. The DECISION, HIDDEN, TIME and TTFT lines,
printed with and without the disturbed trials, carry what a decision needs:
paired passes with 95% Wilson intervals, passes per round, discordant pairs and
an exact sign test, the hidden share over pairs that both finished and with a
timeout as 0 of the suite, time over pairs both arms passed (a cancelled call's
hold apart from overhead), and Gym's client-side TTFT (ours records none). run.py already fails a trial that timed
out (`results.verdict`), and Gym verifies after a timeout and can score it 1
(`gym-overrides.yaml`). Gym's raw reward is reported beside the scored one.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import itertools
import json
import logging
import math
import os
import pathlib
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "agent")
)

import child
import llama_log_requests as llr
import results
import sizing

import logs

logger = logging.getLogger(__name__)

ARMS = ("ours", "gym")
BACKEND = "qwen38fnq3nothinkrcdgx"
MODEL = "qwen3.8-flash-next-q3-nothink"
OVERRIDES_FILE = "gym-overrides.yaml"
LOST_TRIALS_FILE = "trials-lost.jsonl"
#: How long to wait for the server's slots to go idle before a trial.
IDLE_DEADLINE_S = 300.0
IDLE_POLL_S = 2.0

Row = dict[str, Any]
Runner = Callable[[list[str], pathlib.Path, dict[str, str], pathlib.Path], int]


# --- the plan -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Trial:
    round: int
    order: int
    task: str
    arm: str
    first: bool

    @property
    def key(self) -> tuple[int, str, str]:
        return (self.round, self.task, self.arm)


def plan(tasks: Sequence[str], rounds: int, seed: int) -> list[Trial]:
    """Every trial in run order: tasks shuffled per round, arms alternated."""
    out: list[Trial] = []
    for r in range(1, rounds + 1):
        order = sorted(tasks)
        random.Random(f"{seed}-{r}").shuffle(order)
        for i, task in enumerate(order):
            first = ARMS[(i + r) % 2]
            second = ARMS[(i + r + 1) % 2]
            out.append(Trial(r, i, task, first, True))
            out.append(Trial(r, i, task, second, False))
    return out


def exported_tasks(out: pathlib.Path) -> list[str]:
    """The task folders of a Gym export: every child that holds task.toml."""
    return sorted(p.name for p in out.iterdir() if (p / "task.toml").is_file())


def read_rows(path: pathlib.Path) -> list[Row]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_key(row: Row) -> tuple[int, str, str]:
    return (int(row["round"]), str(row["task"]), str(row["arm"]))


def has_result(row: Row) -> bool:
    return bool(row.get("result"))


def done_keys(
    rows: Iterable[Row], *, retry_missing: bool = False
) -> set[tuple[int, str, str]]:
    """Trials already recorded; a restart skips them.

    With `retry_missing`, rows whose `result` is empty are left out so the
    restart retries them (#1609).
    """
    return {row_key(r) for r in rows if not retry_missing or has_result(r)}


class DuplicateRetryKey(RuntimeError):
    """A key to retry under --retry-missing appears more than once (#1609)."""


def write_rows_atomic(path: pathlib.Path, rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def move_missing_rows(
    trials_path: pathlib.Path,
    rows: list[Row],
    planned_keys: set[tuple[int, str, str]] | None = None,
) -> list[Row]:
    """Move planned rows with empty `result` to `trials-lost.jsonl` (#1609).

    Refuses with `DuplicateRetryKey` if any key to retry appears more than
    once in `rows`, leaving both files untouched.
    """
    missing = [
        r
        for r in rows
        if not has_result(r) and (planned_keys is None or row_key(r) in planned_keys)
    ]
    if not missing:
        return rows
    counts = collections.Counter(row_key(r) for r in rows)
    dups = sorted({row_key(r) for r in missing if counts[row_key(r)] > 1})
    if dups:
        named = ", ".join(
            f"r{r} {t} {a} ({counts[(r, t, a)]} rows)" for r, t, a in dups
        )
        raise DuplicateRetryKey(
            f"key(s) to retry appear more than once in {trials_path}: {named}"
        )
    move_keys = {row_key(r) for r in missing}
    kept = [r for r in rows if row_key(r) not in move_keys]
    lost_path = trials_path.with_name(LOST_TRIALS_FILE)
    for row in missing:
        k = row_key(row)
        append_row(lost_path, row)
        logger.info("retry-missing: moved r%d %s %s to %s", k[0], k[1], k[2], lost_path)
    write_rows_atomic(trials_path, kept)
    return kept


def append_row(path: pathlib.Path, row: Row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# --- the server ---------------------------------------------------------------


def slots_idle(base: str) -> bool:
    """True when no llama-server slot is processing a request."""
    with urllib.request.urlopen(f"{base}/slots", timeout=10) as r:
        slots = json.load(r)
    return not any(s.get("is_processing") for s in slots)


def wait_idle(
    base: str,
    probe: Callable[[str], bool] = slots_idle,
    deadline_s: float = IDLE_DEADLINE_S,
    poll_s: float = IDLE_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    waited = 0.0
    while True:
        if probe(base):
            return True
        if waited >= deadline_s:
            return False
        sleep(poll_s)
        waited += poll_s


# --- the two arms -------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Setup:
    out: pathlib.Path
    artifacts: pathlib.Path
    ours_repo: pathlib.Path
    ours_home: pathlib.Path
    facts: pathlib.Path
    server: str
    gym_dir: pathlib.Path
    model_url: str
    series_started_at: str | None = None


def series_start(prior: list[Row], clock: Callable[[], float] = time.time) -> str:
    """ISO 8601 UTC start timestamp for this series, preserved across restarts (#1608)."""
    for row in prior:
        started = row.get("series_started_at")
        if isinstance(started, str) and started.strip():
            return started.strip()
    starts = [
        float(row["start"])
        for row in prior
        if isinstance(row.get("start"), (int, float))
        and not isinstance(row.get("start"), bool)
    ]
    epoch = min(starts) if starts else clock()
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC).isoformat(
        timespec="seconds"
    )


def ours_argv(s: Setup, t: Trial) -> list[str]:
    argv = [
        "uv",
        "run",
        "python",
        "scripts/client_container.py",
        "--home",
        str(s.ours_home),
        "--server",
        s.server,
        "--facts",
        str(s.facts),
        "--name",
        f"cmp1599-r{t.round}-{t.task}",
    ]
    if s.series_started_at is not None:
        argv += ["--series-started-at", s.series_started_at]
    argv += [
        "--",
        "--backend",
        BACKEND,
        "--client",
        "opencode",
        "--trials",
        "1",
        "--targets",
        "sandbox",
        "--task",
        t.task,
    ]
    return argv


def gym_argv(s: Setup, t: Trial, capture: pathlib.Path) -> list[str]:
    """`gym eval run` as the overrides file's header gives it, plus capture."""
    return [
        str(s.gym_dir / ".venv" / "bin" / "gym"),
        "eval",
        "run",
        str(s.out),
        "--only-tasks",
        t.task,
        "--agent",
        "opencode_agent",
        "--sandbox",
        "docker",
        "--config",
        str(s.out / OVERRIDES_FILE),
        "--model-type",
        "openai_model",
        "--model",
        MODEL,
        "--model-url",
        s.model_url,
        "--model-api-key",
        "dummy_key",
        "--concurrency",
        "1",
        "++observability_enabled=true",
        f"++model_call_capture_dir={capture}",
    ]


def ours_results(s: Setup) -> pathlib.Path:
    """The ledger run.py appends to: hardware/<facts directory>/results.jsonl."""
    directory = str(json.loads(s.facts.read_text())["directory"])
    return s.ours_repo / "hardware" / directory / "results.jsonl"


def new_result_line(ledger: pathlib.Path, before: int, task: str) -> int | None:
    """The 1-based line of the first row for `task` written after `before` lines."""
    if not ledger.exists():
        return None
    for n, line in enumerate(ledger.read_text().splitlines(), 1):
        if n <= before or not line.strip():
            continue
        row = json.loads(line)
        if row.get("task") == task and row.get("backend") == BACKEND:
            return n
    return None


def line_count(path: pathlib.Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0


def run_process(
    argv: list[str], cwd: pathlib.Path, env: dict[str, str], log: pathlib.Path
) -> int:
    # child.run (#268): a stopped driver takes the trial's whole tree down.
    return child.run(argv, cwd=cwd, log=log, env=env, append=True)


class ArtifactClash(RuntimeError):
    """A Gym results dir from another trial is in the way (M2). Moving it, or
    moving over it, would file one trial's rollouts under another's row."""


def run_trial(s: Setup, t: Trial, seed: int, runner: Runner = run_process) -> Row:
    """One trial; returns its row (written by the caller)."""
    tag = f"r{t.round}-{t.order:02d}-{t.task}-{t.arm}"
    here = s.artifacts / tag
    here.mkdir(parents=True, exist_ok=True)
    log = here / "driver.log"
    env = dict(os.environ)
    result: Row | None = None
    if t.arm == "ours":
        env.update(
            HOME=str(s.ours_home),
            GH_CONFIG_DIR=str(pathlib.Path.home() / ".config" / "gh"),
        )
        ledger = ours_results(s)
        before = line_count(ledger)
        start = time.time()
        status = runner(ours_argv(s, t), s.ours_repo, env, log)
        end = time.time()
        line = new_result_line(ledger, before, t.task)
        if line is not None:
            result = {"path": str(ledger), "line": line}
    else:
        produced = s.gym_dir / "results" / "harbor" / s.out.name
        dest = here / "gym-results"
        for path in (produced, dest):
            if path.exists():
                raise ArtifactClash(
                    f"{path} already exists before {t.task} r{t.round} gym; "
                    "move it aside before this trial runs"
                )
        capture = here / "capture"
        capture.mkdir(exist_ok=True)
        start = time.time()
        status = runner(gym_argv(s, t, capture), s.gym_dir, env, log)
        end = time.time()
        if produced.is_dir():
            if dest.exists():
                raise ArtifactClash(
                    f"{dest} appeared during the trial; not moving over it"
                )
            shutil.move(str(produced), dest)
            rollouts = dest / "rollouts.jsonl"
            if rollouts.is_file() and rollouts.read_text().strip():
                result = {"path": str(rollouts), "line": 1, "capture": str(capture)}
    row: Row = {
        "arm": t.arm,
        "task": t.task,
        "round": t.round,
        "order": t.order,
        "arm_first": t.first,
        "seed": seed,
        "start": start,
        "end": end,
        "exit": status,
        "result": result,
        "log": str(log),
    }
    if s.series_started_at is not None:
        row["series_started_at"] = s.series_started_at
    return row


def stop_at(text: str) -> datetime.datetime:
    """Parse `--stop-at`: ISO 8601 with an explicit offset, never a local time."""
    try:
        when = datetime.datetime.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not ISO 8601: {text!r}") from exc
    if when.tzinfo is None or when.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            f"{text!r} has no UTC offset; write e.g. 2026-12-01T07:00:00-05:00"
        )
    return when


FIRST_USER_FILES = ("ours-first-user.txt", "gym-first-user.txt")


def first_messages_differ(d: pathlib.Path) -> str | None:
    """Why the two arms' first user messages in `d` differ, or None if they match.

    The match is byte for byte, apart from one trailing newline on each file.
    """
    texts: list[bytes] = []
    for name in FIRST_USER_FILES:
        f = d / name
        if not f.is_file():
            return f"{f} is missing"
        texts.append(f.read_bytes().removesuffix(b"\n"))
    ours, gym = texts
    if ours == gym:
        return None
    at = next(
        (i for i, (a, b) in enumerate(zip(ours, gym, strict=False)) if a != b),
        min(len(ours), len(gym)),
    )
    return (
        f"ours is {len(ours)} bytes, gym is {len(gym)} bytes; first difference at "
        f"byte {at}: ours {ours[at : at + 20]!r}, gym {gym[at : at + 20]!r}"
    )


def past(deadline: datetime.datetime | None, clock: Callable[[], float]) -> bool:
    return deadline is not None and clock() >= deadline.timestamp()


def stopped_on_time(deadline: datetime.datetime | None, left: int) -> int:
    logger.info(
        "stopped on time: --stop-at %s passed; %d trial(s) not started",
        deadline.isoformat() if deadline else "?",
        left,
    )
    return 0


def run(
    args: argparse.Namespace,
    runner: Runner = run_process,
    probe: Callable[[str], bool] = slots_idle,
    clock: Callable[[], float] = time.time,
) -> int:
    if args.proxy_check is not None:
        why = first_messages_differ(args.proxy_check)
        if why is not None:
            logger.error(
                "REFUSED: the first user messages in %s differ: %s",
                args.proxy_check,
                why,
            )
            return 1
        logger.info("the first user messages in %s match", args.proxy_check)
    prior = read_rows(args.trials)
    tasks = args.task or exported_tasks(args.out.resolve())
    if not tasks:
        logger.error("no task folders in %s", args.out.resolve())
        return 1
    retry_missing = bool(getattr(args, "retry_missing", False))
    scheduled = plan(tasks, args.rounds, args.seed)
    deadline: datetime.datetime | None = args.stop_at
    if retry_missing and not past(deadline, clock):
        try:
            prior = move_missing_rows(args.trials, prior, {t.key for t in scheduled})
        except DuplicateRetryKey as exc:
            logger.error("REFUSED: %s", exc)
            return 2
    s = Setup(
        out=args.out.resolve(),
        artifacts=args.artifacts.resolve(),
        ours_repo=args.ours_repo.resolve(),
        ours_home=args.ours_home.resolve(),
        facts=args.facts.resolve(),
        server=args.server,
        gym_dir=args.gym_dir.resolve(),
        model_url=args.model_url,
        series_started_at=series_start(prior, clock),
    )
    done = done_keys(prior, retry_missing=retry_missing)
    todo = [t for t in scheduled if t.key not in done]
    logger.info(
        "%d task(s), %d round(s): %d trial(s) left, %d recorded",
        len(tasks),
        args.rounds,
        len(todo),
        len(done),
    )
    base = args.model_url.removesuffix("/v1")
    for i, t in enumerate(todo):
        if past(deadline, clock):
            return stopped_on_time(deadline, len(todo) - i)
        idle = wait_idle(base, probe=probe, deadline_s=args.idle_deadline)
        # The idle wait can take minutes: look at the clock again.
        if past(deadline, clock):
            return stopped_on_time(deadline, len(todo) - i)
        if not idle:
            logger.error(
                "the server's slots stayed busy for %.0f s; stopping before %s",
                args.idle_deadline,
                t,
            )
            return 1
        logger.info("trial: round %d #%d %s %s", t.round, t.order, t.task, t.arm)
        try:
            row = run_trial(s, t, args.seed, runner)
        except ArtifactClash as exc:
            logger.error("REFUSED: %s", exc)
            return 1
        append_row(args.trials, row)
        logger.info(
            "  exit %s in %.1f s; result %s",
            row["exit"],
            row["end"] - row["start"],
            row["result"] or "MISSING",
        )
    return 0


# --- scoring ------------------------------------------------------------------


def row_task(row: Row) -> str | None:
    """The task a Gym rollout row names (`_ng_task_id.task_id`), if any."""
    tid = row.get("_ng_task_id")
    return str(tid["task_id"]) if isinstance(tid, dict) and tid.get("task_id") else None


def load_result(ref: Row | None, task: str | None = None) -> Row | None:
    """The harness's own row a trial row points at, or None.

    With `task`, a Gym rollout row must name that task (M2): the named line is
    taken when it does, else the file's row that does. A row that names no task
    (our ledger, older Gym rows) is taken by its line.
    """
    if not ref:
        return None
    path = pathlib.Path(ref["path"])
    if not path.is_file():
        return None
    rows_ = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    n = int(ref.get("line", 1))
    row = rows_[n - 1] if 1 <= n <= len(rows_) else None
    if task is None or row is None or row_task(row) in (None, task):
        return row if isinstance(row, dict) else None
    return next((r for r in rows_ if isinstance(r, dict) and row_task(r) == task), None)


def gym_timed_out(row: Row) -> list[str]:
    """Which of the three timeout signs a Gym rollout row shows."""
    why: list[str] = []
    response = row.get("response") or {}
    if response.get("status") == "incomplete":
        why.append("status incomplete")
    invocations = (row.get("ng_trajectory") or {}).get("invocations") or []
    records = (row.get("ng_agent_observations") or {}).get("records") or []
    if any((x or {}).get("error_type") == "timeout" for x in [*invocations, *records]):
        why.append("error_type timeout")
    # Gym at 5398501 leaves an invocation's duration_ms empty on completed and
    # timed-out runs alike (pilot, 2026-11-30), so this sign fires only when Gym
    # records the time. _ng_elapsed_s is no substitute: it adds sandbox setup
    # and verification, and would fail a run that finished inside its budget.
    limit = (response.get("metadata") or {}).get("agent_timeout_sec")
    durations = [
        x.get("duration_ms")
        for x in invocations
        if isinstance(x, dict) and x.get("duration_ms") is not None
    ]
    if (
        limit is not None
        and durations
        and max(float(str(d)) for d in durations) / 1000 >= float(str(limit))
    ):
        why.append("agent time reached the timeout")
    return why


def score(arm: str, row: Row | None) -> Row:
    """passed (None when unscorable), raw reward, hidden counts, and why."""
    if row is None:
        return {
            "passed": None,
            "raw": None,
            "hidden": None,
            "note": "result row missing",
        }
    if arm == "ours":
        return score_ours(row)
    raw = row.get("reward")
    rewards = row.get("verifier_rewards") or {}
    share = None
    if "hidden_total" in rewards and rewards.get("hidden_total"):
        share = (int(rewards.get("hidden_passed", 0)), int(rewards["hidden_total"]))
    if (row.get("response") or {}).get("status") is None:
        return {
            "passed": None,
            "raw": raw,
            "hidden": share,
            "note": "Gym row has no response status",
        }
    why = gym_timed_out(row)
    passed = raw is not None and float(str(raw)) >= 1.0 and not why
    return {
        "passed": passed,
        "raw": raw,
        # A timed-out run's held-out counts measure a cut-off attempt; the
        # hidden share counts only runs that finished (H1).
        "hidden": None if why else share,
        "note": "; ".join(why) or None,
    }


def score_ours(row: Row) -> Row:
    """Our row, scored as the harness scores it: `results.normalize()` decides
    exclusion (a memory-cap kill, a schema failure) and `results.verdict()` the
    pass, so a pass that touched the tests or left the sandbox scores 0."""
    norm = results.normalize(row)
    raw = row.get("passed")
    if norm["excluded"]:
        return {
            "passed": None,
            "raw": raw,
            "hidden": None,
            "note": f"excluded: {norm.get('exclusion_reason') or 'no reason given'}",
        }
    # run.py writes `error: timeout` and no `passed` when the client ran out
    # of time: a fail, by the same rule as a Gym timeout, with no hidden share.
    if row.get("error") == "timeout":
        return {
            "passed": False,
            "raw": raw,
            "hidden": None,
            "note": f"timeout ({row.get('timeout_reason') or 'no reason given'})",
        }
    counts = (row.get("hidden") or {}).get("counts")
    share: tuple[int, int] | None = None
    if isinstance(counts, dict):
        share = (int(counts.get("passed", 0)), sum(int(v) for v in counts.values()))
    try:
        passed = results.verdict(norm)
    except ValueError as exc:  # a dry run: a setup check, not an attempt
        return {"passed": None, "raw": raw, "hidden": None, "note": str(exc)}
    note = None
    if raw and not passed:
        guards = [
            k
            for k, bad in (
                ("touched_tests", bool(row.get("touched_tests"))),
                ("source_repo_intact", row.get("source_repo_intact") is False),
                (
                    "control_fails_as_expected",
                    row.get("control_fails_as_expected") is False,
                ),
            )
            if bad
        ]
        note = "passed the suite but failed the harness verdict: " + ", ".join(guards)
    return {"passed": passed, "raw": raw, "hidden": share, "note": note}


#: What OpenCode 2 reports when Gym stops the agent at its time limit. Gym
#: 5398501 with OpenCode 2.4.3 then files the trial as an environment failure
#: (`environment_server_failed`, a 502 that carries this error) and drops it
#: from its score (#1599, full run, 2026-11-30). A bare "aborted" is not
#: enough: the signature needs the error name, its message, or its type field.
ABORT_SIGNATURE = re.compile(
    r'MessageAbortedError|Step interrupted|\\?"type\\?":\s*\\?"aborted\\?"'
)
FAILURES_FILE = "rollouts_failures.jsonl"
TASK_ROWS_FILE = "tasks_opencode_agent.jsonl"


def gym_results_dir(trial: Row) -> pathlib.Path | None:
    """The trial's `gym-results` dir, beside the driver log the row names."""
    log = trial.get("log")
    return pathlib.Path(str(log)).parent / "gym-results" if log else None


def gym_failure(trial: Row) -> Row | None:
    """Gym's failure row for this trial's task, or None."""
    d = gym_results_dir(trial)
    if d is None or not (d / FAILURES_FILE).is_file():
        return None
    for line in (d / FAILURES_FILE).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = ((row.get("_ng_task_id") or {}).get("task_id")) or trial.get("task")
        if isinstance(row, dict) and task == trial.get("task"):
            return row
    return None


def gym_agent_timeout(trial: Row) -> float | None:
    """The agent time limit Gym ran this trial under (`agent_timeout_sec`)."""
    d = gym_results_dir(trial)
    if d is None or not (d / TASK_ROWS_FILE).is_file():
        return None
    for line in (d / TASK_ROWS_FILE).read_text().splitlines():
        if not line.strip():
            continue
        meta = (
            ((json.loads(line).get("task_input") or {}).get("responses_create_params"))
            or {}
        ).get("metadata") or {}
        if meta.get("agent_timeout_sec") is not None:
            return float(str(meta["agent_timeout_sec"]))
    return None


def failure_agent_s(failure: Row) -> float | None:
    """Agent time from the failure's own call timestamps, or None if it has none.

    It runs from the first model call's start to the last call's end. A call
    that was in flight when Gym stopped the agent is not recorded, so this
    undercounts a timeout: the real r1-05 row gives 1688.5 s of an 1800 s limit.
    """
    tr = failure.get("ng_trajectory") or {}
    calls = [*(tr.get("model_calls") or []), *(tr.get("tool_calls") or [])]
    starts = [float(c["started_at"]) for c in calls if c.get("started_at")]
    ends = [float(c["completed_at"]) for c in calls if c.get("completed_at")]
    if not starts or not ends:
        return None
    return max(ends) - min(starts)


def failure_text(failure: Row) -> str:
    events = (failure.get("_ng_failure_events") or {}).values()
    parts = [
        str(failure.get("_ng_failure_message") or ""),
        str(failure.get("error") or ""),
        *(str((e or {}).get("failure_reason") or "") for e in events),
    ]
    return "\n".join(p for p in parts if p)


def score_gym_failure(
    trial: Row, failure: Row, startup_s: float | None, limit: float | None
) -> Row:
    """Score a Gym trial that left a failure row and no rollout row.

    It is 0, as a timeout, when the agent time reached `agent_timeout_sec` or
    the failure carries the abort signature. Any other failure stays unscored.
    """
    agent_s = failure_agent_s(failure)
    source = "failure timestamps"
    if agent_s is None and startup_s is not None:
        agent_s = float(trial["end"]) - float(trial["start"]) - startup_s
        source = f"trial window less {startup_s:.1f} s of Gym start-up"
    if agent_s is None:
        source = "none"
    triggers = []
    if limit is not None and agent_s is not None and agent_s >= limit:
        triggers.append(f"agent time {agent_s:.1f} s reached {limit:.0f} s")
    sig = ABORT_SIGNATURE.search(failure_text(failure))
    wall = float(trial["end"]) - float(trial["start"])
    # The abort signature is OpenCode's reply to a stop. It means a timeout only
    # when the trial ran for the whole limit (L4); an early abort is something else.
    sig_why = None
    if sig and limit is not None and wall >= limit:
        triggers.append(f"abort signature ({sig.group(0)})")
    elif sig:
        sig_why = (
            f"abort signature ({sig.group(0)}) after {wall:.1f} s of wall, below the "
            + (f"{limit:.0f} s limit" if limit is not None else "limit (unknown)")
        )
    info = {
        "class": failure.get("_ng_failure_class"),
        "stage": failure.get("_ng_failure_stage"),
        "message": str(failure.get("_ng_failure_message") or failure.get("error"))[
            :300
        ],
        "agent_s": agent_s,
        "agent_s_source": source,
        "limit_s": limit,
        "triggers": triggers,
    }
    if triggers:
        return {
            "passed": False,
            "raw": None,
            "hidden": None,
            "note": "Gym failure scored 0 as a timeout: " + "; ".join(triggers),
            "gym_failure": info,
        }
    return {
        "passed": None,
        "raw": None,
        "hidden": None,
        "note": f"Gym failure, unscored: {info['class']}: "
        + (sig_why or str(info["message"])),
        "gym_failure": info,
    }


def gym_startup_s(rows: Sequence[Row]) -> float | None:
    """Median time from a Gym trial's start to its first model call.

    From the trials that wrote a rollout row; it stands in for start-up when a
    failure row has no timestamps of its own.
    """
    out = []
    for r in rows:
        if r.get("arm") != "gym":
            continue
        res = load_result(r.get("result"))
        calls = ((res or {}).get("ng_trajectory") or {}).get("model_calls") or []
        starts = [float(c["started_at"]) for c in calls if c.get("started_at")]
        if starts:
            out.append(min(starts) - float(r["start"]))
    return _median(out)


# --- prompts, tools and repetition -------------------------------------------

#: A request below this many prompt tokens (cache included) is not the agent's
#: first call. In the #1599 full run, run.py's probes before OpenCode starts
#: were 58 to 91 tokens and OpenCode's title request (no tools) 497 to 750;
#: the agent's first call, which carries the system prompt and the tool list,
#: was 3,208 to 6,699. Both arms' own records agree with the engine: Gym's
#: capture `usage.prompt_tokens` and our first `step_finish` (input + cache).
FIRST_AGENT_MIN_TOKENS = 2000

#: One tool call: its name, and its arguments as canonical JSON.
Call = tuple[str, str]


def window_requests(log: llr.Log, trial: Row, slack: float) -> list[llr.Request]:
    """The finished requests wholly inside the trial's window, by start."""
    lo, hi = float(trial["start"]) - slack, float(trial["end"]) + slack
    inside = [
        r
        for r in log.requests
        if r.finished and r.end is not None and lo <= r.start and r.end <= hi
    ]
    return sorted(inside, key=lambda r: r.start)


def prompt_incl_cache(r: llr.Request) -> int:
    """The request's full prompt, cache included (llama_log_requests.py)."""
    return (r.ctx_tokens or 0) - (r.eval_n or 0) + 1


def first_prompts(log: llr.Log, trial: Row, slack: float) -> Row:
    """Prompt tokens of the first request, and of the agent's first request."""
    sizes = [prompt_incl_cache(r) for r in window_requests(log, trial, slack)]
    return {
        "first": sizes[0] if sizes else None,
        "agent": next((n for n in sizes if n >= FIRST_AGENT_MIN_TOKENS), None),
    }


def canonical_args(args: object) -> str:
    """Arguments as sorted JSON, so the same call compares equal across arms."""
    value = args
    if isinstance(args, str):
        try:
            value = json.loads(args)
        except json.JSONDecodeError:
            return args
    return json.dumps(value, sort_keys=True)


def gym_capture(trial: Row) -> list[Row]:
    """The trial's captured model calls, by start, or [] without a capture."""
    ref = (trial.get("result") or {}).get("capture")
    if ref:
        d = pathlib.Path(str(ref))
    elif trial.get("log"):
        d = pathlib.Path(str(trial["log"])).parent / "capture"
    else:
        return []
    if not d.is_dir():
        return []
    rows = [
        json.loads(line)
        for f in sorted(d.glob("*.capture.jsonl"))
        for line in f.read_text().splitlines()
        if line.strip()
    ]
    return sorted(rows, key=lambda r: float(r.get("started_at") or 0))


def request_tools(request: Row) -> list[str]:
    return [
        str((t.get("function") or {}).get("name"))
        for t in request.get("tools") or []
        if isinstance(t, dict)
    ]


def gym_tools(capture: Sequence[Row]) -> list[str]:
    """Every tool name the captured requests offered, in first-seen order."""
    names: list[str] = []
    for r in capture:
        for name in request_tools(r.get("request") or {}):
            if name not in names:
                names.append(name)
    return names


def gym_calls(capture: Sequence[Row]) -> list[Call]:
    """Each tool call the model made, from each captured response, in order.

    A call aborted in flight has no response, so its tool calls are not here.
    """
    calls: list[Call] = []
    for r in capture:
        response = r.get("response")
        if not isinstance(response, dict):
            continue
        for choice in response.get("choices") or []:
            for tc in (choice.get("message") or {}).get("tool_calls") or []:
                fn = tc.get("function") or {}
                calls.append((str(fn.get("name")), canonical_args(fn.get("arguments"))))
    return calls


def ours_stream(
    result: Row | None, logs_dir: pathlib.Path | None
) -> pathlib.Path | None:
    """run.py's client log for our trial, under the client home's bench-logs.

    The row names it by its path in the client container (`/root/bench-logs`);
    a timed-out trial's is the `.partial` file, and the row names that one.
    """
    if result is None or logs_dir is None or not result.get("client_log"):
        return None
    path = logs_dir / pathlib.PurePosixPath(str(result["client_log"])).name
    return path if path.is_file() else None


def ours_calls(stream: pathlib.Path) -> list[Call]:
    """Each tool call in OpenCode's `run --format json` stream, in order.

    run.py reads the session export (#1086) for its token counts but does not
    keep it; this stream is the per-call record it keeps. #1086's gap (2.x
    drops the last `step_finish`) costs tokens, not `tool_use` events.
    """
    calls: list[Call] = []
    for line in stream.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "tool_use":
            continue
        part = event.get("part") or {}
        calls.append(
            (
                str(part.get("tool")),
                canonical_args((part.get("state") or {}).get("input")),
            )
        )
    return calls


def proxy_tools(record: pathlib.Path) -> list[str]:
    """The tool names of the first request with tools in a record-proxy file."""
    for line in record.read_text().splitlines():
        if not line.strip():
            continue
        names = request_tools(json.loads(line).get("request") or {})
        if names:
            return names
    return []


def repetition(calls: Sequence[Call]) -> Row:
    """The longest run of identical calls in a row, and the calls that repeat
    any earlier call in the trial. A loop that alternates two calls has a run
    of 1 and shows only in the repeat count."""
    longest = run = 0
    prev: Call | None = None
    seen: set[Call] = set()
    repeats = 0
    for c in calls:
        run = run + 1 if c == prev else 1
        longest = max(longest, run)
        prev = c
        repeats += c in seen
        seen.add(c)
    return {"calls": len(calls), "longest_run": longest, "repeats": repeats}


# --- the summary --------------------------------------------------------------


def cancelled_s(log: llr.Log, trial: Row, slack: float) -> float:
    """Seconds unfinished calls held the server inside the trial's window.

    A call the client cancelled (a timeout, mostly) has no timings, so it is in
    neither the model time nor the requests. It runs from its launch to its
    release, or to the window's end when the log has no release for it.
    """
    lo, hi = float(trial["start"]) - slack, float(trial["end"]) + slack
    held = 0.0
    for r in log.requests:
        if r.finished or not lo <= r.start <= hi:
            continue
        end = r.end if r.end is not None else hi
        held += max(0.0, min(end, hi) - r.start)
    return held


def window_slacks(rows: Sequence[Row], slack: float) -> list[float]:
    """Each trial's slack: `slack`, cut to half the gap to its neighbours (L5).

    Trials run back to back, as little as 0.013 s apart, so a full second of
    slack on both sides can count one request in two windows. Overlapping
    windows get none, and a warning.
    """
    order = sorted(range(len(rows)), key=lambda i: float(rows[i]["start"]))
    out = [slack] * len(rows)
    for a, b in itertools.pairwise(order):
        gap = float(rows[b]["start"]) - float(rows[a]["end"])
        if gap < 0:
            logger.warning(
                "WARNING trials overlap by %.3f s: %s r%s %s and %s r%s %s",
                -gap, rows[a]["task"], rows[a]["round"], rows[a]["arm"],
                rows[b]["task"], rows[b]["round"], rows[b]["arm"],
            )  # fmt: skip
        half = max(gap, 0.0) / 2
        out[a] = min(out[a], half)
        out[b] = min(out[b], half)
    return out


def join(
    rows: Sequence[Row],
    log: llr.Log,
    slack: float,
    ours_logs: pathlib.Path | None = None,
) -> list[Row]:
    """Each trial row with its engine totals, its harness's score, its first
    prompts, and its tool calls where the arm keeps a per-call record."""
    out = []
    startup = gym_startup_s(rows)
    slacks = window_slacks(rows, slack)
    for r, own_slack in zip(rows, slacks, strict=True):
        window = llr.Window(
            float(r["start"]), float(r["end"]), f"{r['arm']} {r['task']} r{r['round']}"
        )
        engine = llr.summarize(log, window, own_slack)
        model_s = (float(engine["prompt_eval_ms"]) + float(engine["decode_ms"])) / 1000  # type: ignore[arg-type]
        wall = float(r["end"]) - float(r["start"])
        cancelled = cancelled_s(log, r, own_slack)
        if engine["requests"] == 0:
            logger.warning("%s: no engine request in the window", window.label)
        result = load_result(
            r.get("result"), str(r["task"]) if r["arm"] == "gym" else None
        )
        failure = gym_failure(r) if r["arm"] == "gym" and result is None else None
        tools: list[str] | None = None
        calls: Row | None = None
        ttft: list[float] | None = None
        client_ttft: Row | None = None
        if r["arm"] == "gym":
            capture = gym_capture(r)
            if capture:
                tools = gym_tools(capture)
                ttft = [
                    float(c["latency_ttft_ms"])
                    for c in capture
                    if c.get("latency_ttft_ms") is not None
                ]
                calls = {**repetition(gym_calls(capture)), "source": "Gym capture"}
        else:
            stream = ours_stream(result, ours_logs)
            if stream is not None:
                calls = {**repetition(ours_calls(stream)), "source": stream.name}
            if result is not None:
                med = result.get("client_ttft_ms_median")
                p90 = result.get("client_ttft_ms_p90")
                cnt = result.get("client_ttft_calls")
                if (
                    isinstance(med, (int, float))
                    and not isinstance(med, bool)
                    and isinstance(p90, (int, float))
                    and not isinstance(p90, bool)
                    and isinstance(cnt, int)
                    and not isinstance(cnt, bool)
                    and cnt > 0
                ):
                    client_ttft = {
                        "median": float(med),
                        "p90": float(p90),
                        "calls": cnt,
                    }
        sc = (
            score_gym_failure(r, failure, startup, gym_agent_timeout(r))
            if failure is not None
            else score(str(r["arm"]), result)
        )
        # Whether the task holds tests out, even when this trial has no counts
        # (a timeout): the hidden share (b) needs to know to count it as 0.
        # Our rows carry `hidden: null` on a task with none; Gym's carry
        # `hidden_total: 0`, so only a non-zero total marks one.
        sc["has_hidden"] = result is not None and bool(
            isinstance(result.get("hidden"), dict)
            if r["arm"] == "ours"
            else (result.get("verifier_rewards") or {}).get("hidden_total")
        )
        out.append(
            {
                **r,
                "wall_s": wall,
                "model_s": model_s,
                # Overhead leaves out the time a cancelled in-flight call held
                # the server (H3): that is its own column.
                "cancelled_s": cancelled,
                "overhead_s": wall - model_s - cancelled,
                "ttft_ms": ttft,
                "client_ttft": client_ttft,
                "engine": engine,
                "score": sc,
                # Gym's own count keeps only trials with a rollout row: it drops
                # a failure ("not scored as zero"), whatever caused it.
                "first_prompt": first_prompts(log, r, own_slack),
                "slack_s": own_slack,
                "tools": tools,
                "calls": calls,
                "gym_own": (
                    None
                    if r["arm"] != "gym" or result is None
                    else result.get("reward")
                ),
            }
        )
    return out


def _median(xs: Sequence[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _s(x: float | None) -> str:
    return "-" if x is None else f"{x:.1f}"


def cell(trials: Sequence[Row]) -> Row:
    """One task and arm. Times and tokens come from scored trials only: a
    trial with no result row (a refused start, a crash) has a window, but it
    measures no attempt at the task, and would drag the medians to seconds."""
    scored = [t for t in trials if t["score"]["passed"] is not None]
    hid = [t["score"]["hidden"] for t in scored if t["score"]["hidden"]]
    walls = [t["wall_s"] for t in scored]
    return {
        "trials": len(trials),
        "scored": len(scored),
        "passes": sum(1 for t in scored if t["score"]["passed"]),
        "raw_passes": sum(
            1 for t in scored if t["score"]["raw"] and float(t["score"]["raw"]) >= 1.0
        ),
        "hidden": (sum(h[0] for h in hid), sum(h[1] for h in hid)) if hid else None,
        "wall_median": _median(walls),
        "wall_min": min(walls) if walls else None,
        "wall_max": max(walls) if walls else None,
        "model_median": _median([t["model_s"] for t in scored]),
        "overhead_median": _median([t["overhead_s"] for t in scored]),
        "cancelled_total": sum(float(t.get("cancelled_s") or 0.0) for t in scored),
        "requests_median": _median([t["engine"]["requests"] for t in scored]),
        "prompt_tokens_median": _median(
            [t["engine"]["prompt_tokens_incl_cache"] for t in scored]
        ),
        "generated_median": _median([t["engine"]["generated_tokens"] for t in scored]),
        "wall_total": sum(walls),
        "model_total": sum(t["model_s"] for t in scored),
        # Calls the client cancelled (a timeout, mostly) or the log cut off:
        # outside the model time above, and part of the harness under test.
        # Counted over every trial: a crash can leave one too.
        "unfinished": sum(int(t["engine"]["unfinished"]) for t in trials),
        "unfinished_wall_total": sum(
            float(t["engine"]["unfinished_wall_ms"]) for t in trials
        )
        / 1000,
    }


def pct(a: float, b: float) -> str:
    """`a` as a share of `b`, with both absolutes, never the share alone."""
    if b == 0:
        return f"{a:.1f} s against {b:.1f} s"
    return f"{100 * a / b:.0f}% of the time: {a:.1f} s against {b:.1f} s"


#: What differs between the arms by construction, printed above every summary
#: so no table is read without it (#1599, the smoke of 2026-11-30).
PARITY = (
    (
        "Our client caps output at 32,768 tokens (opencode.json limit.output, "
        "preflight #1066); Gym sends max_completion_tokens 131,072 on every call "
        "(1,478 of 1,478 captured in the full run)."
    ),
    (
        "Gym's agent runs as root in its Docker sandbox, without bwrap; ours runs "
        "under bwrap in the client container."
    ),
    (
        "Gym 5398501 leaves an invocation's duration_ms empty, so the agent-time "
        "timeout sign cannot fire; response status and error_type carry the rule."
    ),
    (
        "Times and tokens come from llama-server's own log over each trial's "
        "window; an unscored trial counts in neither medians nor pairs, and a Gym "
        "failure-row timeout counts, as 0."
    ),
    (
        "Gym 5398501 with OpenCode 2.4.3 files an agent timeout as "
        "environment_server_failed and drops it from its own score; this summary "
        "scores it 0 as a timeout (GYM OWN shows Gym's number)."
    ),
)


def report_tools_and_repeats(
    joined: Sequence[Row], ours_tools: tuple[list[str], str] | None
) -> Row:
    """First prompts, the tool lists, and the repetition table."""
    out: Row = {}
    for arm in ARMS:
        agent = [
            float(t["first_prompt"]["agent"])
            for t in joined
            if t["arm"] == arm and t["first_prompt"]["agent"] is not None
        ]
        out[f"first_prompt_{arm}"] = _median(agent)
        logger.info(
            "FIRST PROMPT %s: median %s tokens (cache included) over %d trial(s): "
            "the first request of >= %d tokens in each window",
            arm, _s(_median(agent)), len(agent), FIRST_AGENT_MIN_TOKENS,
        )  # fmt: skip
    gym_lists = {tuple(t["tools"]) for t in joined if t["arm"] == "gym" and t["tools"]}
    gym = sorted({n for names in gym_lists for n in names})
    if len(gym_lists) > 1:
        logger.warning("WARNING Gym offered %d different tool lists", len(gym_lists))
    out["tools_gym"] = gym
    logger.info("TOOLS gym (Gym capture): %s", ", ".join(gym) or "none captured")
    if ours_tools is not None:
        ours, source = sorted(ours_tools[0]), ours_tools[1]
        out["tools_ours"] = ours
        logger.info("TOOLS ours (%s): %s", source, ", ".join(ours))
        logger.info(
            "TOOLS only ours: %s; only gym: %s",
            ", ".join(sorted(set(ours) - set(gym))) or "none",
            ", ".join(sorted(set(gym) - set(ours))) or "none",
        )
    else:
        logger.info("TOOLS ours: no record given (--ours-tools-capture)")
    sides = {t["arm"] for t in joined if t["calls"] is not None}
    if sides != set(ARMS):
        logger.info(
            "REPEAT one-sided: only %s has a per-call record",
            ", ".join(sorted(sides)) or "no arm",
        )
    logger.info(
        "%-36s %-4s %12s %12s %7s %6s %8s",
        "task", "arm", "first prompt", "agent prompt", "calls", "run", "repeats",
    )  # fmt: skip
    for t in sorted(joined, key=lambda t: (t["round"], t["order"], t["arm"])):
        c = t["calls"] or {}
        logger.info(
            "%-36s %-4s %12s %12s %7s %6s %8s",
            t["task"], t["arm"], t["first_prompt"]["first"] or "-", t["first_prompt"]["agent"] or "-",
            c.get("calls", "-"), c.get("longest_run", "-"), c.get("repeats", "-"),
        )  # fmt: skip
    return out


def complete_pairs(
    joined: Sequence[Row],
) -> tuple[list[tuple[str, int, Row, Row]], list[str]]:
    """(task, round, ours, gym) for each round where both arms have a scored
    trial, and a label for every trial left out. A lone or unscored trial drops
    alone; its task keeps the pairs of its other rounds."""
    rounds: dict[tuple[str, int], dict[str, Row]] = {}
    for t in joined:
        rounds.setdefault((str(t["task"]), int(t["round"])), {})[str(t["arm"])] = t
    pairs: list[tuple[str, int, Row, Row]] = []
    dropped: list[str] = []
    for (task, rnd), arms in sorted(rounds.items()):
        if all(a in arms and arms[a]["score"]["passed"] is not None for a in ARMS):
            pairs.append((task, rnd, arms["ours"], arms["gym"]))
            continue
        for a in ARMS:
            if a in arms:
                unscored = arms[a]["score"]["passed"] is None
                dropped.append(
                    f"{task} r{rnd} {a}" + (" (unscored)" if unscored else "")
                )
    return pairs, dropped


def sign_test_p(a: int, b: int) -> float:
    """Exact two-sided sign test on `a` against `b` discordant pairs."""
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(a, b) + 1)) / (1 << n)
    return min(1.0, 2 * tail)


def percentile(xs: Sequence[float], q: float) -> float | None:
    """The q-th quantile (0-1), linear between closest ranks; None when empty."""
    if not xs:
        return None
    v = sorted(xs)
    pos = q * (len(v) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def hidden_sizes(joined: Sequence[Row]) -> dict[str, int]:
    """Each task's held-out suite size: the largest total any trial reported."""
    out: dict[str, int] = {}
    for t in joined:
        h = t["score"].get("hidden")
        if h:
            out[str(t["task"])] = max(out.get(str(t["task"]), 0), int(h[1]))
    return out


def wilson(passes: int, n: int) -> str:
    if not n:
        return "no trials"
    return (
        f"{passes}/{n} = {100 * passes / n:.1f}% (95% Wilson "
        f"{100 * sizing.wilson_lower(passes, n):.1f}%-{100 * sizing.wilson_upper(passes, n):.1f}%)"
    )


def decision(joined: Sequence[Row], label: str, sizes: dict[str, int]) -> Row:
    """What the decision needs, over `joined` (H1-H3): paired passes with Wilson
    intervals, passes per round, discordant pairs and the sign test, the
    hidden share two ways, time over pairs both arms passed, and client TTFT."""
    pairs, _dropped = complete_pairs(joined)
    n = len(pairs)
    po = sum(1 for _, _, o, _g in pairs if o["score"]["passed"])
    pg = sum(1 for _, _, _o, g in pairs if g["score"]["passed"])
    logger.info(
        "DECISION (%s) paired passes over %d pairs: ours %s; Gym %s",
        label, n, wilson(po, n), wilson(pg, n),
    )  # fmt: skip
    per_round: dict[str, dict[int, tuple[int, int]]] = {}
    for arm in ARMS:
        for t in joined:
            if t["arm"] != arm or t["score"]["passed"] is None:
                continue
            p_, n_ = per_round.setdefault(arm, {}).get(int(t["round"]), (0, 0))
            per_round[arm][int(t["round"])] = (p_ + bool(t["score"]["passed"]), n_ + 1)
    logger.info(
        "DECISION (%s) passes per round: %s",
        label,
        "; ".join(
            f"{arm} "
            + ", ".join(
                f"r{r} {p_}/{n_}"
                for r, (p_, n_) in sorted(per_round.get(arm, {}).items())
            )
            for arm in ARMS
        ),
    )
    ours_only = [
        f"{task} r{r}"
        for task, r, o, g in pairs
        if o["score"]["passed"] and not g["score"]["passed"]
    ]
    gym_only = [
        f"{task} r{r}"
        for task, r, o, g in pairs
        if g["score"]["passed"] and not o["score"]["passed"]
    ]
    p_value = sign_test_p(len(ours_only), len(gym_only))
    logger.info(
        "DECISION (%s) discordant pairs: ours only %d (%s); Gym only %d (%s); exact two-sided sign test p = %.3f",
        label, len(ours_only), ", ".join(ours_only) or "none", len(gym_only),
        ", ".join(gym_only) or "none", p_value,
    )  # fmt: skip
    # Hidden share (H1). (a) pairs where both arms finished with counts.
    both = [(o["score"]["hidden"], g["score"]["hidden"]) for _, _, o, g in pairs
            if o["score"]["hidden"] and g["score"]["hidden"]]  # fmt: skip
    ha: Row = {
        "pairs": len(both),
        "ours": (sum(o[0] for o, _ in both), sum(o[1] for o, _ in both)),
        "gym": (sum(g[0] for _, g in both), sum(g[1] for _, g in both)),
    }
    logger.info(
        "HIDDEN (%s) (a) both finished, %d pairs: ours %d/%d; Gym %d/%d",
        label, ha["pairs"], *ha["ours"], *ha["gym"],
    )  # fmt: skip
    # (b) a trial with no counts (a timeout) scores 0 of the task's suite size.
    hidden_tasks = {task for task, _, o, g in pairs
                    if o["score"].get("has_hidden") or g["score"].get("has_hidden")}  # fmt: skip
    hidden_tasks |= {task for task, _, o, g in pairs
                     if o["score"]["hidden"] or g["score"]["hidden"]}  # fmt: skip
    unsized = sorted(hidden_tasks - set(sizes))
    hb: Row = {"pairs": 0, "ours": (0, 0), "gym": (0, 0), "unsized": unsized}
    for task, _, o, g in pairs:
        if task not in sizes:
            continue
        hb["pairs"] += 1
        for arm, t in (("ours", o), ("gym", g)):
            h = t["score"]["hidden"] or (0, sizes[task])
            hb[arm] = (hb[arm][0] + h[0], hb[arm][1] + h[1])
    logger.info(
        "HIDDEN (%s) (b) no counts (a timeout) as 0 of the suite, %d pairs: ours %d/%d; Gym %d/%d; "
        "dropped, no suite size seen: %s",
        label, hb["pairs"], *hb["ours"], *hb["gym"], ", ".join(unsized) or "none",
    )  # fmt: skip
    # Time over pairs both arms passed (H3).
    bp = [
        (o, g) for _, _, o, g in pairs if o["score"]["passed"] and g["score"]["passed"]
    ]
    tm = {
        k: (
            sum(float(g.get(k) or 0.0) for _, g in bp),
            sum(float(o.get(k) or 0.0) for o, _ in bp),
        )
        for k in ("wall_s", "model_s", "overhead_s", "cancelled_s")
    }
    logger.info(
        "TIME (%s) both passed, %d pairs: wall Gym took %s (ours); model Gym %.1f s, ours %.1f s; "
        "overhead Gym %.1f s, ours %.1f s; cancelled calls Gym %.1f s, ours %.1f s",
        label, len(bp), pct(*tm["wall_s"]), *tm["model_s"], *tm["overhead_s"], *tm["cancelled_s"],
    )  # fmt: skip
    ttft = [x for t in joined if t["arm"] == "gym" for x in (t.get("ttft_ms") or [])]
    ours_ttft_list = [
        x for t in joined if t["arm"] == "ours" for x in (t.get("ttft_ms") or [])
    ]
    ours_summaries = [
        t["client_ttft"]
        for t in joined
        if t["arm"] == "ours" and isinstance(t.get("client_ttft"), dict)
    ]
    if ours_ttft_list:
        med = _median(ours_ttft_list)
        p90 = percentile(ours_ttft_list, 0.9)
        calls = len(ours_ttft_list)
        ours_ttft: Row | None = {"median": med, "p90": p90, "calls": calls}
        ours_note = f"ours median {_s(med)} ms, p90 {_s(p90)} ms over {calls} calls"
    elif ours_summaries:
        med = _median([float(s["median"]) for s in ours_summaries])
        p90 = _median([float(s["p90"]) for s in ours_summaries])
        calls = sum(int(s["calls"]) for s in ours_summaries)
        ours_ttft = {"median": med, "p90": p90, "calls": calls}
        ours_note = (
            f"ours median {_s(med)} ms, p90 {_s(p90)} ms over {calls} calls "
            "(trial client_ttft_ms_*)"
        )
    else:
        ours_ttft = None
        ours_note = (
            "ours not recorded (run.py's step_ttft_ms_* is OpenCode's post-response "
            "serialization, #444, and first_content_ms covers only the first turn)"
        )
    logger.info(
        "TTFT (%s) client side: Gym median %s ms, p90 %s ms over %d calls (capture latency_ttft_ms); %s",
        label, _s(_median(ttft)), _s(percentile(ttft, 0.9)), len(ttft), ours_note,
    )  # fmt: skip
    return {
        "pairs": n,
        "paired_passes": {"ours": po, "gym": pg},
        "per_round": {
            a: {str(r): v for r, v in d.items()} for a, d in per_round.items()
        },
        "discordant": {
            "ours_only": ours_only,
            "gym_only": gym_only,
            "sign_test_p": p_value,
        },
        "wilson": {
            a: (sizing.wilson_lower(k, n), sizing.wilson_upper(k, n)) if n else None
            for a, k in (("ours", po), ("gym", pg))
        },
        "hidden_both_finished": ha,
        "hidden_timeouts_as_zero": hb,
        "both_passed_time": {
            "pairs": len(bp),
            **{k: {"gym": v[0], "ours": v[1]} for k, v in tm.items()},
        },
        "ttft_ms": {
            "gym": {
                "median": _median(ttft),
                "p90": percentile(ttft, 0.9),
                "calls": len(ttft),
            },
            "ours": ours_ttft,
        },
    }


def totals_and_pairs(
    joined: Sequence[Row], label: str
) -> tuple[Row, list[tuple[str, float, float, int]]]:
    """Per-arm totals and the paired comparison over `joined`, logged with
    `label` (all trials, or without the disturbed ones)."""
    totals: Row = {}
    for arm in ARMS:
        arm_trials = [t for t in joined if t["arm"] == arm]
        if not arm_trials:
            continue
        c = cell(arm_trials)
        totals[arm] = c
        logger.info(
            "TOTAL (%s) %s: %d/%d pass (%d unscored), wall %.1f s, model %.1f s, overhead %.1f s, "
            "cancelled calls %.1f s (%d unfinished call(s))",
            label, arm, c["passes"], c["scored"], c["trials"] - c["scored"], c["wall_total"],
            c["model_total"], c["wall_total"] - c["model_total"] - c["cancelled_total"],
            c["cancelled_total"], c["unfinished"],
        )  # fmt: skip
    pairs, dropped = complete_pairs(joined)
    if dropped:
        logger.info("PAIRED (%s) unpaired: %s", label, "; ".join(dropped))
    matched: dict[str, dict[str, list[Row]]] = {}
    for task, _rnd, o_t, g_t in pairs:
        matched.setdefault(task, {}).setdefault("ours", []).append(o_t)
        matched.setdefault(task, {}).setdefault("gym", []).append(g_t)
    paired = []
    for task, arms_of in sorted(matched.items()):
        o, g = cell(arms_of["ours"]), cell(arms_of["gym"])
        if o["wall_median"] is None or g["wall_median"] is None:
            continue
        paired.append(
            (task, g["wall_median"], o["wall_median"], g["passes"] - o["passes"])
        )
        logger.info(
            "PAIRED (%s) %s: Gym median wall took %s (ours); passes Gym %d, ours %d",
            label, task, pct(g["wall_median"], o["wall_median"]), g["passes"], o["passes"],
        )  # fmt: skip
    if paired:
        gsum, osum = sum(p[1] for p in paired), sum(p[2] for p in paired)
        logger.info(
            "PAIRED (%s) over %d task(s), timeouts included: Gym's summed median wall "
            "took %s (ours); pass difference Gym - ours = %+d",
            label, len(paired), pct(gsum, osum), sum(p[3] for p in paired),
        )  # fmt: skip
    return totals, paired


#: One disturbed trial: (task, round, arm) and why.
Disturbance = tuple[tuple[str, int, str], str]


def disturbance(text: str) -> Disturbance:
    """Parse `TASK:ROUND:ARM=REASON` (the `--disturbed` form)."""
    key, sep, reason = text.partition("=")
    parts = key.strip().split(":")
    if not sep or not reason.strip() or len(parts) != 3:
        raise argparse.ArgumentTypeError(f"not TASK:ROUND:ARM=REASON: {text!r}")
    task, rnd, arm = parts
    if arm not in ARMS or not rnd.isdigit() or not task:
        raise argparse.ArgumentTypeError(
            f"{text!r}: ROUND must be a number and ARM one of {', '.join(ARMS)}"
        )
    return (task, int(rnd), arm), reason.strip()


def read_disturbances(path: pathlib.Path) -> list[Disturbance]:
    """The run's notes file: one `--disturbed` value a line; `#` starts a comment.

    A malformed line raises ArgumentTypeError naming the file and line (L3).
    """
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("#"):
            try:
                out.append(disturbance(line))
            except argparse.ArgumentTypeError as exc:
                raise argparse.ArgumentTypeError(
                    f"{path.name} line {n}: {exc}"
                ) from exc
    return out


def mark_disturbed(joined: Sequence[Row], marks: Sequence[Disturbance]) -> list[str]:
    """Write each mark's reason into its trial row. Returns the marks that match
    no trial: a typo there would leave a disturbed trial in the clean totals."""
    unmatched = []
    for (task, rnd, arm), reason in marks:
        hits = [
            t
            for t in joined
            if (t["task"], int(t["round"]), t["arm"]) == (task, rnd, arm)
        ]
        for t in hits:
            t["disturbed"] = reason
        if not hits:
            unmatched.append(f"{task}:{rnd}:{arm}")
    return unmatched


def report(
    joined: Sequence[Row], ours_tools: tuple[list[str], str] | None = None
) -> Row:
    """Log the tables; return the cells for tests and for a JSON copy."""
    for note in PARITY:
        logger.info("PARITY %s", note)
    by: dict[tuple[str, str], list[Row]] = {}
    for t in joined:
        by.setdefault((str(t["task"]), str(t["arm"])), []).append(t)
    tasks = sorted({k[0] for k in by})
    cells = {
        f"{task}|{arm}": cell(by[(task, arm)])
        for task in tasks
        for arm in ARMS
        if (task, arm) in by
    }
    logger.info(
        "%-36s %-4s %7s %7s %9s %17s %8s %9s %9s %6s %10s %8s",
        "task", "arm", "pass", "gymraw", "hidden", "wall med [range]", "model", "overhead", "cancelled", "reqs", "prompt tok", "gen tok",
    )  # fmt: skip
    for task in tasks:
        for arm in ARMS:
            c = cells.get(f"{task}|{arm}")
            if c is None:
                continue
            hidden = f"{c['hidden'][0]}/{c['hidden'][1]}" if c["hidden"] else "-"
            raw = f"{c['raw_passes']}/{c['trials']}" if arm == "gym" else "-"
            logger.info(
                "%-36s %-4s %7s %7s %9s %17s %8s %9s %9s %6s %10s %8s",
                task, arm, f"{c['passes']}/{c['scored']}", raw, hidden,
                f"{_s(c['wall_median'])} [{_s(c['wall_min'])}-{_s(c['wall_max'])}]",
                _s(c["model_median"]), _s(c["overhead_median"]), _s(c["cancelled_total"]),
                _s(c["requests_median"]),
                _s(c["prompt_tokens_median"]), _s(c["generated_median"]),
            )  # fmt: skip
    totals, paired = totals_and_pairs(joined, "all trials")
    undisturbed = [t for t in joined if not t.get("disturbed")]
    clean: tuple[Row, list[tuple[str, float, float, int]]] | None = None
    if len(undisturbed) < len(joined):
        clean = totals_and_pairs(
            undisturbed, f"without {len(joined) - len(undisturbed)} disturbed"
        )
    gym_trials = [t for t in joined if t["arm"] == "gym"]
    if gym_trials:
        own = [t["gym_own"] for t in gym_trials if t.get("gym_own") is not None]
        own_pass = sum(1 for r in own if float(str(r)) >= 1.0)
        dropped = len(gym_trials) - len(own)
        totals["gym_own"] = {"passes": own_pass, "scored": len(own), "dropped": dropped}
        logger.info(
            "GYM OWN: %d/%d pass, Gym's own count: it drops %d trial(s) with no rollout row; "
            "here Gym scores %d/%d",
            own_pass, len(own), dropped, totals["gym"]["passes"], totals["gym"]["scored"],
        )  # fmt: skip
    for t in joined:
        sc = t["score"]
        if sc.get("gym_failure") and sc["passed"] is False:
            logger.info(
                "GYM TIMEOUT %s r%s: %s (agent time %s s from %s)",
                t["task"], t["round"], "; ".join(sc["gym_failure"]["triggers"]),
                _s(sc["gym_failure"]["agent_s"]), sc["gym_failure"]["agent_s_source"],
            )  # fmt: skip
        elif sc.get("gym_failure"):
            logger.info(
                "GYM UNSCORED %s r%s: %s: %s",
                t["task"], t["round"], sc["gym_failure"]["class"], sc["gym_failure"]["message"],
            )  # fmt: skip
    sizes = hidden_sizes(joined)
    decided = {"all": decision(joined, "all trials", sizes)}
    if clean is not None:
        decided["undisturbed"] = decision(
            undisturbed, f"without {len(joined) - len(undisturbed)} disturbed", sizes
        )
    extra = report_tools_and_repeats(joined, ours_tools)
    return {
        "cells": cells,
        "totals": totals,
        "paired": paired,
        "totals_undisturbed": clean[0] if clean else None,
        "paired_undisturbed": clean[1] if clean else None,
        "decision": decided,
        **extra,
    }


def summarize(args: argparse.Namespace) -> int:
    rows = read_rows(args.trials)
    if not rows:
        logger.error("no trial rows in %s", args.trials)
        return 1
    # Two rows for one (task, round, arm) would both count (L3).
    keys = collections.Counter(f"{r['task']} r{r['round']} {r['arm']}" for r in rows)
    dupes = sorted(k for k, n in keys.items() if n > 1)
    if dupes:
        logger.error(
            "ERROR duplicate trial rows in %s: %s", args.trials, "; ".join(dupes)
        )
        return 2
    t0 = (
        args.start_epoch
        if args.start_epoch is not None
        else llr.process_start_epoch(args.start_pid)
    )
    try:
        with args.llama_log.open(errors="replace") as fh:
            log = llr.parse(fh, t0, args.segment)
    except llr.LogError as exc:
        logger.error("ERROR %s: %s", args.llama_log, exc)
        return 1
    if not log.requests:
        logger.error("ERROR %s: no slot launch found", args.llama_log)
        return 1
    joined = join(rows, log, args.slack, args.ours_logs)
    marks = list(args.disturbed)
    if args.disturbed_file is not None:
        try:
            marks += read_disturbances(args.disturbed_file)
        except argparse.ArgumentTypeError as exc:
            logger.error("ERROR %s", exc)
            return 2
    unmatched = mark_disturbed(joined, marks)
    if unmatched:
        logger.error(
            "ERROR --disturbed names no recorded trial: %s", ", ".join(unmatched)
        )
        return 2
    for t in joined:
        if t.get("disturbed"):
            logger.info(
                "DISTURBED %s r%s %s: %s",
                t["task"],
                t["round"],
                t["arm"],
                t["disturbed"],
            )
    for j in joined:
        logger.info(
            "ROW %s",
            json.dumps(
                {
                    k: j[k]
                    for k in (
                        "arm",
                        "task",
                        "round",
                        "order",
                        "arm_first",
                        "exit",
                        "wall_s",
                        "model_s",
                        "overhead_s",
                        "engine",
                        "score",
                        "disturbed",
                    )
                    if k in j
                }
            ),
        )
    ours_tools = None
    if args.ours_tools_capture is not None:
        ours_tools = (
            proxy_tools(args.ours_tools_capture),
            f"from the smoke's record-proxy capture {args.ours_tools_capture.name}",
        )
    out = report(joined, ours_tools)
    if args.json is not None:
        provenance = {
            "t0": t0,
            "slack": args.slack,
            "segment": args.segment,
            "llama_log": str(args.llama_log),
        }
        args.json.write_text(
            json.dumps(
                {"provenance": provenance, "trials": joined, **out},
                default=list,
                indent=1,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="drive both arms, one trial at a time")
    r.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="the Gym export (task folders and gym-overrides.yaml)",
    )
    r.add_argument(
        "--trials",
        type=pathlib.Path,
        required=True,
        help="JSONL the trial rows append to",
    )
    r.add_argument(
        "--artifacts",
        type=pathlib.Path,
        required=True,
        help="per-trial logs, Gym results and captures",
    )
    r.add_argument(
        "--ours-repo",
        type=pathlib.Path,
        required=True,
        help="a clone of main: run.py refuses other commits",
    )
    r.add_argument(
        "--ours-home",
        type=pathlib.Path,
        required=True,
        help="the client home client_container.py mounts",
    )
    r.add_argument("--facts", type=pathlib.Path, required=True)
    r.add_argument(
        "--server", default="10.0.0.1", help="the host our arm's backend URL points at"
    )
    r.add_argument(
        "--model-url",
        default="http://10.0.0.1:8020/v1",
        help="Gym's model URL, and the /slots probe",
    )
    r.add_argument("--gym-dir", type=pathlib.Path, required=True)
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument(
        "--task",
        action="append",
        default=[],
        help="run only these tasks; default: every exported folder",
    )
    r.add_argument("--idle-deadline", type=float, default=IDLE_DEADLINE_S)
    r.add_argument(
        "--stop-at",
        type=stop_at,
        default=None,
        help="start no trial at or after this time (ISO 8601 with an offset)",
    )
    r.add_argument(
        "--proxy-check",
        type=pathlib.Path,
        default=None,
        help=f"refuse to start unless {' and '.join(FIRST_USER_FILES)} here match",
    )
    r.add_argument(
        "--retry-missing",
        action="store_true",
        help="rerun trials whose row in --trials has an empty result, moving "
        f"each old row to {LOST_TRIALS_FILE} beside --trials first (#1609)",
    )
    s = sub.add_parser(
        "summarize", help="join trials with the engine log and the result rows"
    )
    s.add_argument("--trials", type=pathlib.Path, required=True)
    s.add_argument("--llama-log", type=pathlib.Path, required=True)
    start = s.add_mutually_exclusive_group(required=True)
    start.add_argument("--start-epoch", type=float)
    start.add_argument("--start-pid", type=int)
    s.add_argument("--slack", type=float, default=llr.DEFAULT_SLACK_S)
    s.add_argument(
        "--segment",
        type=int,
        default=None,
        help="the server lifetime in the log, 0-based (llama_log_requests.py)",
    )
    s.add_argument(
        "--disturbed",
        type=disturbance,
        action="append",
        default=[],
        help="TASK:ROUND:ARM=REASON, repeatable: a trial something else may have "
        "slowed; totals and pairs print with and without it",
    )
    s.add_argument(
        "--disturbed-file",
        type=pathlib.Path,
        default=None,
        help="the run's notes file of --disturbed values, one a line",
    )
    s.add_argument(
        "--ours-logs",
        type=pathlib.Path,
        default=None,
        help="the client home's bench-logs: our arm's per-call record",
    )
    s.add_argument(
        "--ours-tools-capture",
        type=pathlib.Path,
        default=None,
        help="a record_proxy.py JSONL of our arm: its tool list",
    )
    s.add_argument(
        "--json",
        type=pathlib.Path,
        default=None,
        help="also write the joined trials and cells here",
    )
    args = p.parse_args(argv)
    logs.configure(fmt=logs.PLAIN)
    return run(args) if args.cmd == "run" else summarize(args)


if __name__ == "__main__":
    sys.exit(main())
