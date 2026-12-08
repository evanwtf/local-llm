"""The results schema: one place that decides what a trial row looks like.

Every row in results.jsonl is the only durable evidence that a trial ran. The
file is append-only and rows are never deleted -- a run taken under the wrong
conditions is *marked*, not removed, because the fact that it happened is itself
evidence.

That convention only works if there is exactly one way to mark a row. There were
four (`excluded`, `exclude_reason`, `excluded_reason`, `contaminated`,
`confound`), and an analysis that filtered on one of them silently counted the
other fifteen rows as good data. This module exists so no analysis ever hand-
rolls that filter again: read with `load()`, test with `is_excluded()`.

Schema v2 rules, for rows written from 2026-08-28:

  * `excluded: bool` and `exclusion_reason: str | None` are ALWAYS present.
    Absent is not the same as false.
  * The legacy keys are violations. They are still honored on *read*, forever,
    because v1 rows are evidence and are not rewritten.
  * A row that fails validation is still written, stamped `schema_valid: false`
    with the specific violations. A trial costs up to half an hour; losing one
    to a schema bug is worse than storing a flagged row. It is excluded from
    every aggregate.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import json
import logging
import os
import pathlib
import tempfile
import time
from collections.abc import Callable, Iterator
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2

#: Keys that meant "do not trust this row" before v2. Honored on read forever;
#: rejected on write so a sixth variant cannot appear.
LEGACY_EXCLUSION_KEYS: tuple[str, ...] = (
    "excluded",
    "exclude_reason",
    "excluded_reason",
    "contaminated",
    "confound",
)

#: Present on every row, whatever happened to the trial.
REQUIRED: dict[str, type | tuple[type, ...]] = {
    "schema_version": int,
    "task": str,
    "backend": str,
    "client": str,
    "trial": int,
    "started": str,
    "finished": str,
    "model": str,
    "context_tokens": int,
    "env": dict,
    "excluded": bool,
    "exclusion_reason": (str, type(None)),
}

#: Additionally required once the trial produced a verdict -- i.e. it was not a
#: dry run and did not die before pytest ran.
REQUIRED_WITH_VERDICT: dict[str, type | tuple[type, ...]] = {
    "passed": bool,
    "wall_seconds": (int, float),
    "pytest": str,
    "touched_tests": bool,
    "source_repo_intact": bool,
}

#: Additive optional fields: absent is fine (older rows predate them), but when
#: present the type must hold. Validated on read as well as write, so a value
#: is never *required* -- the same grandfathering the other post-v2 fields
#: (client_version, target_layout, batch) get, none of which was in REQUIRED.
OPTIONAL: dict[str, type | tuple[type, ...]] = {
    # #366. Why a timeout row timed out: "gpu-idle-stall" (the GPU sat at idle
    # power while the client did nothing) or "wall-clock" (the hard per-step
    # deadline). None/absent on every non-timeout trial. Additive, so no
    # schema bump -- older rows simply do not carry it.
    "timeout_reason": (str, type(None)),
    # #1450. The GPU-idle-stall floor, in watts, the watchdog used for this
    # trial: from the flag, the backend key, the tier default or the global
    # default. Absent when the watchdog was off, on a dry run, on a trial that
    # stopped before the client phase, and on every row before it.
    "idle_floor_watts": (int, float),
    # #1453. The power floor of the engine rule, in watts: set when the
    # watchdog was configured to read the engine's running-request signal
    # (vLLM, SGLang, llama.cpp). It is written at setup, so it says the engine
    # rule was configured, not that any read succeeded: the power rule
    # (`idle_floor_watts`) judged every sample whose engine read failed, and
    # the stall log line gives the count for each rule. Absent on a power-rule
    # trial and on every row before it.
    "idle_engine_floor_watts": (int, float),
    # #714. Set only on a replay task's row: "replay", and what reproduces it
    # -- `replay.commit` and `replay.parent` (full shas), `replay.reverted`
    # (each path and whether it was restored from the parent or deleted),
    # `replay.commit_lines`, and after the agent `replay.recall` (per file:
    # verbatim against the commit, lines differing from it and from the
    # parent). Absent on every other row, which is every row before it.
    "task_kind": str,
    "replay": dict,
    # #726. Set only on a replay task with held-out tests. `hidden` records
    # which node ids were held out, the commit their files came from (`ref`),
    # what hiding did to each, and after the agent the held-out run's
    # `pytest` summary and `counts`. `hidden_passed` is that run's result.
    # It never reaches `passed` or verdict(): `passed` stays the visible
    # oracle, so a replay task's series means what it meant. See
    # hidden_verdict().
    "hidden": dict,
    "hidden_passed": bool,
    # #770. Whether `git diff HEAD` shows any change outside tests/ after the
    # agent ran. Absent on script tasks and on every row before it.
    "edited_source": bool,
    # #1221. Set only on a timed-out row, whose `wall_seconds` stays null so
    # no median over all rows moves. `timeout_elapsed_s`: seconds from launch
    # to the kill. `last_step_s`: seconds from launch to the last timestamped
    # `step_finish`; beside the first, it tells "worked to the deadline" from
    # "stalled early". The `partial_*` counts come from the partial transcript
    # and stay out of `num_turns` and the token fields for the same reason.
    "timeout_elapsed_s": (int, float),
    "last_step_s": (int, float),
    "partial_num_turns": int,
    "partial_input_tokens": int,
    "partial_output_tokens": int,
    "partial_reasoning_tokens": int,
    # #1529 item 3. The backend's `client_effort` on an OpenCode row: "low"
    # when the client sends reasoning effort low on every request, "unset"
    # when the server owns the effort (#1503). client_container.py refuses a
    # batch whose OpenCode entry disagrees, so the value is what the client
    # sent. Absent on other clients and on every row before it.
    "client_effort": str,
    # #1507. OpenCode model entry limits (`limit.context`, `limit.output`)
    # verified against the backend before the batch starts. Absent on other
    # clients, on backends without declared client limits, and on older rows.
    "client_context_limit": int,
    "client_output_limit": int,
    # #1611. Per-call client-side TTFT measured by the local streaming proxy
    # between the client and the model server: send to first streamed token.
    "client_ttft_ms_median": (int, float),
    "client_ttft_ms_p90": (int, float),
    "client_ttft_calls": int,
}


def now() -> str:
    """The one timestamp writer. Local time with an explicit numeric offset.

    %z is not decoration. Without it this returned a naive local time while
    targets_ab.sh wrote UTC into the manifest beside it, so a readout joining
    the two was four hours wrong and said nothing. tests/test_iso8601_
    timestamps.py caught the *data* on 2026-09-06; the data was backfilled and
    this producer was not, so the next batch wrote the same bug again. Hence
    one public definition, called by everything that stamps a row.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def client_version(client: str, env: dict[str, Any]) -> str | None:
    """The version of the client this row actually used, or None.

    `env` holds a version for every client on the machine, not just the one
    that ran. The strings are whatever each tool prints -- "1.18.27" from
    OpenCode, "codex-cli 0.152.0", "aider 0.86.2", "2.1.260 (Claude Code)" --
    and they are stored unchanged. Normalising them here would invent a format
    and lose what the tool actually said, which is the thing a later reader
    needs in order to compare against a release note.
    """
    value = env.get(client)
    return value if isinstance(value, str) and value.strip() else None


def new_row(
    *,
    task: str,
    backend: str,
    client: str,
    trial: int,
    model: str,
    context_tokens: int,
    effort: str | None,
    env: dict[str, Any],
    run_position: int | None = None,
    run_arms: int | None = None,
    target_layout: str = "legacy",
    batch: str | None = None,
) -> dict[str, Any]:
    """Start a row. Both exclusion keys are set explicitly from birth."""
    return {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "backend": backend,
        "client": client,
        "trial": trial,
        "started": now(),
        "model": model,
        "context_tokens": context_tokens,
        "effort": effort,
        "env": env,
        # #131. The client version was always in `env`, but keyed by client
        # name alongside every other client's version -- so reading it back
        # meant joining `client` to `env` and knowing to do so. #104 measured
        # OpenCode 1.18.26 -> 1.18.27 roughly doubling median turns with
        # everything else held; a finding like that has to be applicable to one
        # row without a join. Not in REQUIRED: 979 existing rows predate it and
        # `validate` runs on read, so demanding it would retroactively condemn
        # them. Absent means "not established", never "same as now".
        "client_version": client_version(client, env),
        # #130. Throughput declines across a measurement window, so whichever
        # arm always runs last is penalised -- @adamlawi measured that bias on
        # antirez/ds4#952 as larger than three of the four effects being
        # compared. run.py now alternates the order between trials, but a row
        # that does not say where it sat cannot be checked for the bias
        # afterwards, and no existing row can be retro-corrected. None means
        # the order was not recorded, which is what every row before this is.
        "run_position": run_position,
        "run_arms": run_arms,
        # #146. Which checkout a row was built from: "legacy" parks the
        # operator's checkout and stands the export at the path the model
        # guesses; "sandbox" builds from the harness's own clone and denies
        # the guessed path instead. The two layouts give the agent different
        # answers to its guess, so their pass rates are not one cohort --
        # pooled rows would measure the harness, not the model. Default
        # "legacy" is what every row so far is. Not in REQUIRED: rows before
        # 2026-09-05 predate it.
        "target_layout": target_layout,
        # #175. Which batch a row belongs to, so a read-out can select one
        # batch exactly instead of approximating "the rows from this run" by
        # time. Not in REQUIRED: rows before 2026-09-06 predate it, and
        # `validate` runs on read, so demanding it would retroactively condemn
        # them. Absent means "not established", never "same as now".
        "batch": batch,
        # #366. Set only when a trial times out: "gpu-idle-stall" or
        # "wall-clock". None on a normal completion. Additive optional field,
        # so it stays out of REQUIRED and older rows without it still validate.
        "timeout_reason": None,
        "excluded": False,
        "exclusion_reason": None,
    }


def _type_ok(value: Any, want: type | tuple[type, ...]) -> bool:
    # bool is a subclass of int; an int field must not silently accept True.
    if want is int and isinstance(value, bool):
        return False
    return isinstance(value, want)


def validate(row: dict[str, Any]) -> list[str]:
    """Return a list of violations. Empty means the row conforms to v2."""
    errors: list[str] = []

    for key, want in REQUIRED.items():
        if key not in row:
            errors.append(f"missing required field: {key}")
        elif not _type_ok(row[key], want):
            errors.append(f"wrong type for {key}: {type(row[key]).__name__}")

    has_verdict = not row.get("dry_run") and "error" not in row
    if has_verdict:
        for key, want in REQUIRED_WITH_VERDICT.items():
            if key not in row:
                errors.append(f"missing required field: {key} (trial has a verdict)")
            elif not _type_ok(row[key], want):
                errors.append(f"wrong type for {key}: {type(row[key]).__name__}")

    for key, want in OPTIONAL.items():
        if key in row and not _type_ok(row[key], want):
            errors.append(f"wrong type for {key}: {type(row[key]).__name__}")

    for key in LEGACY_EXCLUSION_KEYS:
        if key == "excluded":
            continue
        if key in row:
            errors.append(
                f"legacy exclusion key {key}: use excluded + exclusion_reason"
            )

    return errors


def write_row(row: dict[str, Any], path: pathlib.Path) -> dict[str, Any]:
    """Append one row, stamped with its own validity. Never overwrites.

    A failing row is written anyway. Losing an expensive trial to a schema bug
    is worse than storing one that is loudly marked as broken.
    """
    # #131: the clients are no longer pinned -- this machine is a daily
    # driver and runs the current version of everything -- so `client_version`
    # on the row is the ONLY thing that makes a comparison recoverable across
    # an update. That cannot rest on discipline, so it is enforced here rather
    # than described in a comment.
    #
    # Excluded, not refused. Losing an expensive trial to a missing field is
    # worse than storing one that can never enter an aggregate, which is the
    # same trade this function already makes for a schema violation. `validate`
    # runs on read as well, so the field stays out of REQUIRED: the 979 rows
    # that predate it are grandfathered and are never re-written.
    if not row.get("client_version"):
        logger.error(
            "%s-%s-%s: no client_version -- excluding the row. Nothing pins "
            "the client (#131), so a row that does not say which version ran "
            "cannot be compared with anything.",
            row.get("task"),
            row.get("backend"),
            row.get("trial"),
        )
        row["excluded"] = True
        if not row.get("exclusion_reason"):
            row["exclusion_reason"] = (
                "no client_version recorded; clients are not pinned (#131)"
            )
    errors = validate(row)
    row["schema_valid"] = not errors
    row["schema_errors"] = errors
    if errors:
        logger.error(
            "%s-%s-%s: row violates schema v%d: %s",
            row.get("task"),
            row.get("backend"),
            row.get("trial"),
            SCHEMA_VERSION,
            "; ".join(errors),
        )
    path = pathlib.Path(path)
    # A new machine's directory may exist without its results file, or not
    # exist at all. Creating it here means a per-machine run needs no setup
    # step that someone can forget (#85).
    path.parent.mkdir(parents=True, exist_ok=True)
    # The lock is what stops a rewriter (a backfill, exclude_rows.py, the
    # archiver) from reading the ledger, then replacing it with a copy that
    # lacks this row. Held only for the append, so it costs nothing.
    with ledger_lock(path), path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def lock_path(path: pathlib.Path) -> pathlib.Path:
    """The sibling file a ledger's lock is held on: `results.jsonl.lock`.

    Not the ledger itself. `replace_ledger` swaps in a new inode, so a lock on
    the old one would protect a file that is no longer the ledger. The lock
    file is empty, outlives every swap, and is gitignored.
    """
    path = pathlib.Path(path)
    return path.with_name(path.name + ".lock")


@contextlib.contextmanager
def ledger_lock(path: pathlib.Path) -> Iterator[None]:
    """Hold an exclusive lock on a ledger for every append and every rewrite.

    `write_row` takes it for each append. A script that rewrites a ledger must
    hold it from the read to the `replace_ledger`: otherwise a row `run.py`
    appends in between is missing from the replacement and is lost for good
    (review of b7a366b, finding 2). The same pattern as heartbeat.py's state
    file. It blocks; it does not time out, because an append takes
    milliseconds and a rewrite seconds.

    This is not the run lock (`~/.local-llm-bench`), which says a benchmark
    owns the machine. This one says somebody is writing this one file.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path(path).open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        yield


def replace_ledger(path: pathlib.Path, text: str) -> None:
    """Replace a ledger's whole content in one step, or not at all.

    `Path.write_text` truncates first, so a full disk or a kill part-way
    leaves an empty or half-written ledger: published measurements gone
    (review of b7a366b, finding 1). This writes a temp file in the same
    directory, flushes it to disk, and `os.replace`s it over the ledger. A
    failure at any step leaves the old file and removes the temp one.

    Call it inside `ledger_lock(path)`. The mode of an existing ledger is kept;
    `mkstemp` would otherwise make it 0600.
    """
    path = pathlib.Path(path)
    mode = path.stat().st_mode & 0o7777 if path.exists() else 0o644
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = pathlib.Path(name)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.chmod(mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    # The rename is durable only once the directory entry is on disk.
    dirfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dirfd)
    finally:
        os.close(dirfd)


def is_excluded(row: dict[str, Any]) -> bool:
    """True if this row should be kept out of any aggregate.

    Understands both v2 and every v1 variant. `error` is deliberately NOT an
    exclusion: a timeout is a real outcome and the trial genuinely failed.
    """
    if row.get("excluded"):
        return True
    if row.get("schema_valid") is False:
        # write_row keeps a row that fails validation rather than lose the
        # trial, and the flag is what keeps it out of a pass rate. `is False`:
        # v1 rows predate the stamp, and absent is not false.
        return True
    if _client_never_ran(row):
        return True
    return any(row.get(k) for k in LEGACY_EXCLUSION_KEYS if k != "excluded")


def _client_never_ran(row: dict[str, Any]) -> bool:
    """The client crashed, so no model attempt was made.

    `agent_error` means the harness could not parse a result out of the client
    -- it died at config, crashed, or returned an error object. That is not a
    task failure and must not be counted as one.

    It was counted as one three times on 2026-08-31: 16 opus5 rows made the
    hosted reference read 28/44 (64%) when its record was 28/29, and an
    OpenCode row that died in 0.7s with `UnknownError: Unexpected server error`
    would have joined a genuine 0/9 as if it were a tenth failure.

    Guarded by `not passed`: if the client errored and the oracle passed
    anyway, the trial produced a real result and stays.

    Guarded too by the model's own output. `agent_error` is also set after
    real work: unreal_parse sets it when any response failed, and Claude Code
    reports is_error on a run that hit its turn limit. A model that produced
    tokens or called a tool made an attempt, and a failed attempt belongs in
    the pass rate. No committed row changes: every row this predicate alone
    excluded on 2026-10-05 had no output from the model.
    """
    if not row.get("agent_error") or row.get("passed"):
        return False
    return not _model_attempted(row)


def _model_attempted(row: dict[str, Any]) -> bool:
    """True if the model produced output tokens or called a tool."""
    for key in ("output_tokens", "reasoning_tokens", "tool_items"):
        value = row.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            return True
    return False


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    """Return a v1 or v2 row in v2 shape. Does not touch the file on disk."""
    out = dict(row)
    out.setdefault("schema_version", 1)
    # `client` was added once there was more than one; rows without it are older
    # than Codex and OpenCode ever being wired up.
    out.setdefault("client", "claude")

    excluded = is_excluded(out)
    out["excluded"] = excluded
    if (
        excluded
        and not out.get("exclusion_reason")
        and out.get("schema_valid") is False
    ):
        errors = "; ".join(out.get("schema_errors") or []) or "no errors recorded"
        out["exclusion_reason"] = f"schema_valid: false ({errors})"
    elif excluded and not out.get("exclusion_reason") and _client_never_ran(out):
        out["exclusion_reason"] = (
            "agent_error: the client never ran, so no model attempt was made"
        )
    elif excluded and not out.get("exclusion_reason"):
        for key in LEGACY_EXCLUSION_KEYS:
            if key == "excluded":
                continue
            reason = out.get(key)
            if isinstance(reason, str) and reason:
                out["exclusion_reason"] = reason
                break
        else:
            out.setdefault("exclusion_reason", "excluded (v1, no reason recorded)")
    else:
        out.setdefault("exclusion_reason", None)
    return out


#: A line carrying this key is a record about the file, not a trial (#305).
#: The machine header is the one kind so far: firmware and OS facts, written
#: when a ledger starts and again when they change. `load()` skips every such
#: line; `header()` returns the one in force at a row.
RECORD_KEY = "record"
MACHINE_HEADER = "machine-header"


def is_record(obj: Any) -> bool:
    return isinstance(obj, dict) and RECORD_KEY in obj


def header_problems(obj: dict[str, Any]) -> list[str]:
    """What is wrong with a machine-header record; empty when it holds.

    Four fixed keys, and `facts` a flat object of scalars. `facts` has no
    schema on purpose: each machine records what it can answer (#305).
    """
    if obj.get(RECORD_KEY) != MACHINE_HEADER:
        return [f"unknown record kind {obj.get(RECORD_KEY)!r}"]
    problems = [
        f"{MACHINE_HEADER}: {key} must be {kind.__name__}"
        for key, kind in (("v", int), ("at", str), ("machine", str), ("facts", dict))
        if not isinstance(obj.get(key), kind)
    ]
    facts = obj.get("facts")
    if isinstance(facts, dict):
        problems.extend(
            f"{MACHINE_HEADER}: facts.{k} is not a scalar"
            for k, v in facts.items()
            if not isinstance(v, str | int | float | bool | type(None))
        )
    return problems


def header(path: pathlib.Path, row: int | None = None) -> dict[str, Any] | None:
    """The machine header in force at `load(path)[row]`, or the last one.

    None means unknown: the rows before a ledger's first header, and every row
    of a ledger that has none, were not recorded -- not "no firmware". Never
    backfill a header over older rows (#305).
    """
    path = pathlib.Path(path)
    if not path.exists():
        return None
    current: dict[str, Any] | None = None
    seen = 0
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if is_record(obj):
                if obj.get(RECORD_KEY) == MACHINE_HEADER:
                    current = obj
                continue
            if row is not None and seen == row:
                return current
            seen += 1
    return current


def load(path: pathlib.Path) -> list[dict[str, Any]]:
    """Read every row, normalized to v2 shape in memory.

    This is the only supported way to read results.jsonl. Reading it by hand is
    how the four exclusion keys went unnoticed.

    A missing file is an empty history, not an error. The first thing a new
    machine does is write to a results file that does not exist yet -- which is
    exactly what `--results hardware/<machine>/results.jsonl` creates (#85) --
    and raising there crashed the desktop's first real run after the smoke gate
    had already passed.
    """
    rows: list[dict[str, Any]] = []
    path = pathlib.Path(path)
    if not path.exists():
        return rows
    with path.open() as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logger.error("%s line %d: unparseable, skipped", path, n)
                continue
            # A record about the file is not a trial. Normalized, it would read
            # as a failed `claude` trial with no `passed` (#305).
            if not is_record(obj):
                rows.append(normalize(obj))
    return rows


def usable(path: pathlib.Path) -> list[dict[str, Any]]:
    """Every row that belongs in an aggregate: normalized, minus exclusions."""
    return [r for r in load(path) if not r["excluded"]]


def verdict(row: dict[str, Any]) -> bool:
    """Did this trial actually restore the function? One place decides.

    A trial passes only if the oracle passed *and* every guard held. It fails if
    it timed out -- a timeout writes `error` and no `passed` key, and reading
    verdicts with `if "passed" in row` drops those rows rather than counting
    them. That is how a 13/16 backend reached a published table as 13/13.

    Raises ValueError for a dry run, which is a setup check and has no verdict.
    """
    if row.get("dry_run"):
        raise ValueError("a dry run has no verdict; filter it out with trials()")
    if not row.get("passed"):
        return False
    if row.get("touched_tests"):
        return False  # edited the oracle; the pass is meaningless
    if row.get("source_repo_intact") is False:
        return False  # escaped the sandbox
    if row.get("control_fails_as_expected") is False:  # noqa: SIM103
        return False  # the excision was invisible to the tests
    return True


def hidden_verdict(row: dict[str, Any]) -> bool | None:
    """Did the held-out tests (#726) pass, with every guard holding?

    None on a row whose task holds no tests out -- every row before #726.
    Otherwise the same guards as verdict() (a trial that edited the visible
    tests or left the sandbox proves nothing), then `hidden_passed`. A
    timeout never ran the held-out tests, so it is False, as it is for
    verdict(). Independent of the visible oracle: a visible failure with a
    hidden pass is recorded as it happened.
    """
    if "hidden" not in row:
        return None
    if row.get("dry_run"):
        raise ValueError("a dry run has no verdict; filter it out with trials()")
    if row.get("touched_tests") or row.get("source_repo_intact") is False:
        return False
    if row.get("control_fails_as_expected") is False:
        return False
    return row.get("hidden_passed") is True


#: Re-graded held-out verdicts, append-only (scripts/rescore_hidden.py, #801).
RESCORES = pathlib.Path(__file__).resolve().parent / "rescores" / "hidden.jsonl"


def _rescore_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("backend"),
        row.get("task"),
        row.get("trial"),
        row.get("started"),
        row.get("solution_sha256"),
    )


def apply_hidden_rescores(
    rows: list[dict[str, Any]], path: pathlib.Path = RESCORES
) -> tuple[list[dict[str, Any]], int]:
    """Rows with each re-graded held-out verdict applied, and how many (#801).

    A record applies only to the row with the same backend, task, trial,
    start time and patch sha256: a patch file a later trial overwrote graded
    that trial, not this one, and `rescore_hidden.py` refuses it on the same
    key. The newest record for a row wins. Matching rows are copied, never
    mutated; `hidden.rescored` carries when, why, and what the verdict was.
    The ledger itself is never rewritten.
    """
    newest: dict[tuple[Any, ...], dict[str, Any]] = {}
    path = pathlib.Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "hidden_counts" not in rec or "hidden_passed" not in rec:
                # A failed re-grade is not a verdict: it must neither crash
                # the reader nor, as the newest record, supersede one.
                logger.warning("%s: skipping a record with no verdict", path.name)
                continue
            key = _rescore_key(rec["row"])
            if key[-1] is None:
                continue
            old = newest.get(key)
            if old is None or _parse_ts(rec["rescored_at"]) > _parse_ts(
                old["rescored_at"]
            ):
                newest[key] = rec
    out, applied = [], 0
    for row in rows:
        rec = newest.get(_rescore_key(row)) if row.get("solution_sha256") else None
        if rec is None:
            out.append(row)
            continue
        hidden = dict(row.get("hidden") or {})
        hidden["counts"] = rec["hidden_counts"]
        hidden["rescored"] = {
            k: rec.get(k) for k in ("rescored_at", "reason", "was", "harness_head")
        }
        out.append(row | {"hidden": hidden, "hidden_passed": rec["hidden_passed"]})
        applied += 1
    return out, applied


def _parse_ts(value: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(value)


def trials(path: pathlib.Path) -> list[dict[str, Any]]:
    """Every real benchmark trial: usable rows, minus dry runs.

    Timeouts are kept -- they are failures, not absences. Pair this with
    `verdict()`; do not test `row["passed"]` directly.
    """
    return [r for r in usable(path) if not r.get("dry_run")]


def rows_with_transcripts(
    path: pathlib.Path,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    transcript_root: pathlib.Path | None = None,
    allow_partial: bool = False,
) -> list[tuple[dict[str, Any], pathlib.Path]]:
    """Rows matching `predicate`, each paired with its transcript (#244).

    The path is the row's own `client_log`, verbatim -- including the `.2`/`.3`
    suffix a #112 collision writes when a multi-round A/B shares one
    `--client-log` directory. Never construct a filename and never pick a
    sibling by mtime: the row already names the file the harness wrote, and
    every other inference gets the wrong sibling where arms interleave. This is
    the join analyses must use.

    Fail closed. A matching row with no `client_log`, or one whose file is
    missing, raises -- a dropped row is a silently wrong count, which is the
    class of bug this replaces. A `client_log_partial` row (a timeout's
    truncated transcript, run.py) is refused unless `allow_partial`, because a
    truncated transcript is not evidence of a short trial.

    `transcript_root`, when given, resolves a relative `client_log` under it and
    refuses a path that escapes it -- a row must not point an analysis outside
    the tree it belongs to.
    """
    root = pathlib.Path(transcript_root).resolve() if transcript_root else None
    out: list[tuple[dict[str, Any], pathlib.Path]] = []
    for row in load(path):
        if not predicate(row):
            continue
        who = f"{row.get('task')}/{row.get('backend')}"
        log = row.get("client_log")
        if not log:
            raise ValueError(f"row for {who} has no client_log (#244)")
        if row.get("client_log_partial") and not allow_partial:
            raise ValueError(
                f"{log} is a partial transcript; pass allow_partial to read it (#244)"
            )
        transcript = pathlib.Path(log)
        if root is not None:
            if not transcript.is_absolute():
                transcript = root / transcript
            if not transcript.resolve().is_relative_to(root):
                raise ValueError(f"{transcript} is outside {root} (#244)")
        if not transcript.exists():
            raise FileNotFoundError(
                f"transcript missing for {who}: {transcript} (#244)"
            )
        out.append((row, transcript))
    return out


# --- server_argv pooling guard (#213) --------------------------------------

#: Flags that take a value and change the compute graph. Two rows pooled
#: together must agree on these, or the comparison is between two different
#: models. Spellings are the ds4-server ones (ds4_cli.c at ds4-main 9ab70534);
#: `--mtp` is the MTP model path, `-c`/`--ctx` the context window. The weights
#: path (`-m`/`--model`) is deliberately absent: it is a path, and the model
#: identity is already captured separately as `gguf_path`.
#:
#: The `--` block is vLLM (#332), the DGX Spark's primary engine. vLLM's
#: behavior is set almost entirely at launch, and every one of these changes
#: what a row measures: the KV cache size (`--gpu-memory-utilization`,
#: `--kv-cache-dtype`, `--max-model-len`, `--block-size`), the batch shape
#: (`--max-num-seqs`, `--max-num-batched-tokens`), the weights precision
#: (`--quantization`), whether the model drafts (`--speculative-config`), and
#: whether its output can even be parsed (`--reasoning-parser`,
#: `--tool-call-parser`) -- the missing reasoning parser is what wrote thinking
#: into `content` on #354's reconstruction and failed every trial in ~2 s.
GRAPH_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--mtp",
        "--prefill-chunk",
        "--kv-disk-dir",
        "--kv-disk-space-mb",
        "--ssd-streaming-cache-experts",
        "--ssd-streaming-preload-experts",
        "-c",
        "--ctx",
        "--power",
        # vLLM (#332)
        "--gpu-memory-utilization",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--kv-cache-dtype",
        "--max-model-len",
        "--block-size",
        "--quantization",
        "--speculative-config",
        "--reasoning-parser",
        "--tool-call-parser",
        # #1503: the server-side reasoning effort (`{"reasoning_effort": ...}`,
        # `enable_thinking`). A server started without it runs the template's
        # default effort, which is a different workload, so it never pools
        # with rows that set it.
        "--default-chat-template-kwargs",
        # #1309: TensorFold's prompt-plus-reply window. A row served with a
        # different window ran a different arm, so the two never pool.
        "--context",
        # #1529 items 1 & follow-ups: Hyperflare's `flare run` serving options
        # (flare-cli/src/cli.rs `RunArgs` and `ServingOptions` at d4a30dc0):
        # KV limit, memory, concurrency, drafts and verification, host/disk/pool
        # prefix cache, scheduler. A relaunch with any of them changed is a new arm.
        "--kv-cache-limit",
        "--memory-limit",
        "--max-concurrency",
        "--mtp-draft-tokens",
        "--mtp-verification-token-budget",
        "--mtp-max-verification-token-budget",
        "--mtp-adaptive-verification-alpha",
        "--prefix-cache-memory",
        "--prefix-cache-disk",
        "--prefix-cache-disk-limit",
        "--prefix-cache-max-age",
        "--prefix-cache-pool",
        "--scheduler-policy",
        "--scheduler-terminal-value",
        "--scheduler-terminal-age-price",
        "--scheduler-checkpoint-extra-work-fraction",
    }
)

#: Boolean flag families that change the graph when present. Matched by prefix
#: so a future `--kv-disk-*` or `--ssd-streaming*` flag is caught without an
#: edit here. The vLLM booleans (#332) are full names, which are their own
#: prefix: `--enforce-eager` and the cache/tooling toggles. `--no-enable-*`
#: and `--enable-*` are distinct tokens, so a row launched with prefix caching
#: off never pools with one that left it at the default.
GRAPH_BOOLEAN_PREFIXES: tuple[str, ...] = (
    "--kv-disk-",
    "--ssd-streaming",
    "--enforce-eager",
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
    "--enable-chunked-prefill",
    "--no-enable-chunked-prefill",
    "--enable-auto-tool-choice",
    # #1309: TensorFold's server-wide thinking switch. A server started with
    # it runs thinking off, a different workload from the template's default,
    # so those rows never pool with rows that left thinking on.
    "--no-thinking",
    # The explicit opposite. A prefix, so `--thinking-budget` is caught too.
    "--thinking",
    # #1309: TensorFold's serial decoding (no MTP or drafter drafts). Its rows
    # come from a different arm from the default drafting, so they never pool.
    "--no-drafts",
    # #1529 item 1: Hyperflare's draft switches. `--mtp-adaptive-verification`
    # is also the prefix of a value flag above; value flags are read first.
    "--history-drafts",
    "--no-history-drafts",
    "--mtp-adaptive-verification",
    "--no-mtp-adaptive-verification",
)


def graph_flags(argv: str) -> dict[str, str]:
    """The graph-changing flags in a server_argv string, flag -> value.

    A flag that takes a value maps to that value; a boolean flag maps to "1"
    (present). Absent flags are absent from the dict, so two argv strings
    compare equal iff they agree on every graph-changing flag. Paths, ports and
    other harmless differences never enter the dict.
    """
    tokens = argv.split()
    out: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # `--flag=value` is the same flag as `--flag value`; it used to vanish.
        flag, eq, inline = tok.partition("=")
        if flag in GRAPH_VALUE_FLAGS:
            if eq:
                parts, i = [inline], i + 1
            elif i + 1 < len(tokens):
                parts, i = [tokens[i + 1]], i + 2
            else:
                i += 1
                continue
            # A JSON value with spaces arrives in several tokens, because the
            # argv is read back from `ps`, which joins it with spaces. Keep
            # reading until its brackets balance, or two configs that differ
            # only after the first space compare equal.
            depth = _bracket_depth(parts[0])
            while depth > 0 and i < len(tokens):
                parts.append(tokens[i])
                depth += _bracket_depth(tokens[i])
                i += 1
            out[flag] = " ".join(parts)
            continue
        if tok.startswith(GRAPH_BOOLEAN_PREFIXES):
            out[tok] = "1"
        i += 1
    return out


def _bracket_depth(token: str) -> int:
    """Opening minus closing JSON brackets in one argv token."""
    return token.count("{") + token.count("[") - token.count("}") - token.count("]")


def server_argv_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if two rows may be pooled together.

    A row with no server_argv is unknown. Unknown must not compare equal to
    known -- a row that says nothing about its graph could have run anything.
    Two known rows agree only when every graph-changing flag matches.
    """
    av = (a.get("env") or {}).get("server_argv")
    bv = (b.get("env") or {}).get("server_argv")
    if not av and not bv:
        return True
    if not av or not bv:
        return False
    return graph_flags(av) == graph_flags(bv)


def pool_compatible(rows: list[dict[str, Any]]) -> bool:
    """True if every row in a pool may be pooled with every other.

    All-unknown pools are compatible (nothing to compare). A pool that mixes a
    known argv with an unknown one, or two known argv strings with different
    graph flags, is not -- pooling it would compare two different models and
    call the difference a result.
    """
    sigs: set[frozenset[tuple[str, str]] | None] = set()
    for r in rows:
        argv = (r.get("env") or {}).get("server_argv")
        sigs.add(None if not argv else frozenset(graph_flags(argv).items()))
    return len(sigs) <= 1


def compatible_subset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The largest subset of `rows` that may be pooled together.

    A pool that mixes graph-changing server_argv is not a pool -- it is two
    different models. Keep the largest self-consistent group so one outlier
    row does not void the whole cell; the dropped rows are holes in n, not
    passes or fails.
    """
    if not rows:
        return []
    sigs: dict[frozenset[tuple[str, str]] | None, list[dict[str, Any]]] = {}
    for r in rows:
        argv = (r.get("env") or {}).get("server_argv")
        sig = None if not argv else frozenset(graph_flags(argv).items())
        sigs.setdefault(sig, []).append(r)
    return max(sigs.values(), key=len)


def unknown_argv(rows: list[dict[str, Any]]) -> bool:
    """True if no row in the pool records a `server_argv`.

    An all-unknown pool is compatible by design -- refusing it would void
    every analysis of the rows we already hold -- but it must be stated, not
    silent. The pool this guard exists for, `qwen38fnds4mtp7shim`'s 94 rows,
    is exactly this case: they may span two configurations and no row can say
    which. Callers log this condition once per pool.
    """
    return all(not (r.get("env") or {}).get("server_argv") for r in rows)


def autotune_cache_mismatch(rows: list[dict[str, Any]]) -> str | None:
    """Reason string if `rows` mix autotune cache keys or kernel digests, else None (#1522)."""
    keys: set[str] = set()
    digests: set[tuple[str | None, str | None]] = set()
    has_cache: list[bool] = []
    for r in rows:
        ac = (r.get("env") or {}).get("autotune_cache")
        if isinstance(ac, dict):
            has_cache.append(True)
            k = ac.get("key") or ac.get("mode")
            if isinstance(k, str) and k:
                keys.add(k)
            d0 = ac.get("rank0_digest")
            d1 = ac.get("rank1_digest")
            if isinstance(d0, str) or isinstance(d1, str):
                digests.add(
                    (
                        d0 if isinstance(d0, str) else None,
                        d1 if isinstance(d1, str) else None,
                    )
                )
        else:
            has_cache.append(False)
    if len(keys) > 1:
        return (
            f"mixes autotune cache keys ({', '.join(sorted(keys))}); kernels may differ"
        )
    if len(digests) > 1:
        formatted = sorted(f"rank0={d0 or '-'}/rank1={d1 or '-'}" for d0, d1 in digests)
        return f"mixes autotune kernel digests ({', '.join(formatted)})"
    if any(has_cache) and not all(has_cache):
        recorded = sum(has_cache)
        return (
            f"mixes rows with ({recorded}) and without ({len(has_cache) - recorded}) "
            "env.autotune_cache"
        )
    return None


# --- one file, one machine (#20) ------------------------------------------

HARDWARE_KEYS = ("arch", "cpu")

#: The `env.client_machine` fields that identify the machine running the
#: harness. CPU and memory are what move a trial's wall clock; arch and
#: confinement change what the agent can do at all.
CLIENT_KEYS = (
    "arch",
    "cpu",
    "memory_gib",
    "confinement",
    "client_image",
    # The per-trial memory cap decides which tasks can finish (#477). Two arms
    # at different caps are not one sample: `mbox-scan` is excluded at 16 GiB
    # and completes at 24, so pooling them compares a 9-task arm with a
    # 10-task one and calls the difference speed.
    "client_mem_cap_gib",
)

#: What `client_identity` returns for a row whose harness ran on the server.
LOCAL_CLIENT = ("local",)


def client_identity(row: dict[str, Any]) -> tuple[str, ...]:
    """The machine that RAN this trial, as a grouping key.

    Rows live in one file per **server** machine (#20), so the server is
    already the file. In remote mode (#562) the harness runs somewhere else
    and `remote.stamp` files the client's facts under `env.client_machine`.

    Two different client machines can produce rows for the **same backend
    name**, and every aggregate in this repo keys on backend. Pooling them
    folds an i3 and a 12-core desktop into one median, silently -- the same
    hazard `remote.topology_mismatch` guards at write time for local-vs-remote,
    one level down and unguarded until now. A trial's wall clock is roughly a
    third client-side work (#562), so the two do not belong in one sample.

    Returns `LOCAL_CLIENT` when the harness ran on the server itself, so a
    local row never compares equal to a remote one.
    """
    env = row.get("env") or {}
    machine = env.get("client_machine")
    if not machine:
        return LOCAL_CLIENT
    return (
        str(env.get("topology") or "remote"),
        *(str(machine.get(k)) for k in CLIENT_KEYS),
    )


def client_label(row: dict[str, Any]) -> str:
    """A short name for `client_identity`, for table rows and captions.

    The CPU is normalised by `scripts/hardware_id.py`, the same function that
    names the `hardware/` directories, so the label reads as a prefix of the
    client's own directory name rather than a second naming scheme. It omits
    the GPU because `env.client_machine` does not record one.
    """
    import sys

    sys.path.insert(0, str(_REPO / "scripts"))
    import hardware_id

    machine = (row.get("env") or {}).get("client_machine")
    if not machine:
        return "local"
    cpu = hardware_id.normalise_cpu(str(machine.get("cpu") or ""))
    gib = machine.get("memory_gib")
    parts = [cpu or "client"]
    if gib:
        parts.append(f"{hardware_id.installed_memory_gb(float(gib) * 1024**3)}GB")
    name = hardware_id.path_safe("-".join(parts))
    # The image is part of the identity (#611), so it has to be part of the
    # NAME too. Without this a table shows the same label twice with different
    # numbers -- the rows are correctly separate and the reader cannot tell
    # which is which, which is its own kind of wrong.
    if machine.get("client_image"):
        name = f"{name}+image"
    # Same reason as the image above: a key that splits the identity has to
    # split the NAME, or a table prints one label twice with different numbers.
    cap = machine.get("client_mem_cap_gib")
    if cap:
        name = f"{name}@{float(cap):g}g"
    return name


def clients_in(rows: list[dict[str, Any]]) -> list[tuple[str, ...]]:
    """Every distinct client identity present, most rows first.

    A caller with one entry may key on backend alone and lose nothing. A
    caller with two must split, or say which one each number came from.
    """
    counts: dict[tuple[str, ...], int] = {}
    for row in rows:
        key = client_identity(row)
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts, key=lambda k: (-counts[k], k))


def hardware_of(row: dict[str, Any]) -> tuple[str, ...] | None:
    """The hardware identity a row claims, or None when it does not say."""
    env = row.get("env") or {}
    got = tuple(str(env[k]) for k in HARDWARE_KEYS if env.get(k))
    return got if len(got) == len(HARDWARE_KEYS) else None


def foreign_hardware(
    rows: list[dict[str, Any]], facts: dict[str, object]
) -> set[tuple[str, ...]]:
    """Hardware identities already in this file that are not `facts`.

    This project's premise is one machine, so every comparison in
    results.jsonl shares a hardware baseline. #20 adds a second machine on
    purpose, and the first time the harness ran there it appended 13 rows to
    the tracked results.jsonl -- caught only because `git pull` refused to
    merge over them. Nothing in the harness objected.

    Mixing hardware does not corrupt a row; it corrupts every comparison drawn
    across the file, silently and after the fact.
    """
    mine = tuple(str(facts[k]) for k in HARDWARE_KEYS if facts.get(k))
    if len(mine) != len(HARDWARE_KEYS):
        return set()
    seen = {h for h in (hardware_of(r) for r in rows) if h is not None}
    return seen - {mine}


# --- where this machine's rows live (#85) -----------------------------------

_REPO = pathlib.Path(__file__).resolve().parent.parent.parent


def machine_dir() -> pathlib.Path:
    """`hardware/<this machine>/`, derived rather than typed.

    The name comes from `scripts/hardware_id.py` so it cannot disagree with the
    hardware it claims to describe.
    """
    import sys

    sys.path.insert(0, str(_REPO / "scripts"))
    import hardware_id

    facts, platform = hardware_id.facts_for_this_machine()
    return _REPO / "hardware" / hardware_id.directory_name(facts, platform)


def default_path() -> pathlib.Path:
    """This machine's results file.

    One file, one hardware baseline (#20). Every comparison in a results file
    assumes a shared machine, so the path is derived from the machine rather
    than being a constant that a second machine would silently inherit.
    """
    return machine_dir() / "results.jsonl"
