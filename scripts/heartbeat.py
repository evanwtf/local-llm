"""Render the 30-minute operator heartbeat, and flag a session that stopped working.

The operator reads one heartbeat every 30 minutes from each machine
(hardware/agent-opener-prompt.md, §3a). It is compact by default (operator,
2026-12-12: "Current task, how long it's been running, and only sensors that
indicate 'idle' 'in use', and disk space. In general I'd just like it to be
shorter."):

    1. the time, from this machine's clock
    2. the task, how long it has run, and its ETA, on one line
    3. load: idle or in use, with the one number that decides it
    4. free disk in GB (the percentage only under the threshold)
    5. every flag, one line each, with a ⚠
    6. what needs the operator, and questions, only when there are any

`--full` gives the long form, with every sensor. It carries these fields, in
this order (operator, 2026-09-30):

    1. the time, from this machine's clock
    2. the current task, if any, and its timing: when it started, its ETA
    3. sensors: power (W), temperature, fans, CPU busy
    4. free disk, in GB and as a percentage
    5. open PRs
    6. the next task (`next`: a string, or a list rendered as numbered lines)
    7. what needs the operator (`needs_you`: a list, numbered; #1614): an
       action the operator takes outside chat (a gate, a token, `sudo`)
    8. questions for the operator: a decision the operator answers in chat

GPU utilization is not in it. It reads 96% while a model loads and 0% mid-trial
(the operator, 2026-09-30: "a nearly useless metric -- power (W) at the outlet
or GPU is much more useful, and temperature as well").

**Why the flags exist.** On 2026-09-30 the DGX cluster sat idle from 03:20 to
06:05 EDT. The server was ready in 34 s. The session had parked the client
launch on a one-shot wakeup that never fired, and the heartbeat kept posting
"server compiling" with both GPUs at 10-14 W. A heartbeat that only repeats
what the session last wrote cannot show that. So this script compares the
session's claim with the machine, and says so in the heartbeat when they
disagree:

* **idle power** -- the task is not idle, but GPU power read at the idle floor
  on this heartbeat and the one before it (two readings, 30 min apart, so a
  sample that falls in a tool gap does not fire it);
* **overdue** -- the session wrote `expect_by` for its current wait, and that
  time has passed;
* **quiet log** -- the session named the log of its current job, and the log
  has not been written for LOG_QUIET_MIN minutes;
* **stale state** -- the session has not updated the state file for
  STALE_MIN minutes;
* **idle, no reason** -- no task, no question for the operator, and no reason
  written: an idle tick must launch work, ask, or say why it may not (opener §3);
* **loop expiring** -- the session's recurring loop job is near its 7-day
  expiry;
* **no ETA** -- the task lacks `started_at` or `eta`. Every heartbeat says
  when the current task started and when it should finish (operator,
  2026-09-30), idle included: an idle task's `eta` is when it ends;
* **past ETA** -- `eta` has passed and the task has not changed.

Every rendered heartbeat ends with a signature line, `-- heartbeat <hash> ·
scripts/<name>`, whose hash covers the body. `scripts/heartbeat_gate.py` (a
Claude Code Stop hook) refuses to end a tick turn whose final message lacks a
body that matches its signature: on 2026-09-30 the DGX session hand-wrote its
tick and dropped the outlet power and the questions, although the script
prints both.

State file (JSON, default ~/.local-llm-bench/heartbeat.json). The session
writes its half with `--set`; this script adds `heartbeat_at` and
`idle_power_since`:

    {"issue": 692, "task": "#692 qwen3.8:27b-mlx on Ollama 0.35.0, 12/30 trials",
     "next": "#737 oMLX release", "notes": ["what changed"],
     "needs_you": ["#1412: accept the Hugging Face gate"],
     "questions": ["#451: approve the 115 GB download?"],
     "expect_by": "2026-09-30T08:10:00-04:00", "log": "~/.local-llm-bench/logs/x.log",
     "started_at": "2026-09-30T06:05:00-04:00", "eta": "2026-09-30T10:05:00-04:00",
     "loop_armed_at": "2026-09-30T06:40:00-04:00"}

`expect_by` is the deadline of the current wait (a server load, a download);
`eta` is when the whole task should finish. Both can be set.

Modes:

    heartbeat.py                 render, print, record heartbeat_at and tick_at
    heartbeat.py --dry-run       render and print; record nothing
    heartbeat.py --full          the long form, with every sensor (with or
                                 without --dry-run)
    heartbeat.py --set JSON      merge JSON into the state file
    heartbeat.py --armed         record loop_armed_at and tick_at (step 0)
    heartbeat.py --tick          record tick_at only (the cluster's tick)
    heartbeat.py --due           say whether this tick must send the heartbeat:
                                 SEND_EVERY_MIN after `sent_at`, which the Stop
                                 hook (heartbeat_gate.py) records on each send
    heartbeat.py --mark-sent     record `sent_at` now: run it after you deliver
                                 the heartbeat on a harness with no Stop hook
                                 (Codex, Neon), or --due says "due" every tick
    heartbeat.py --watchdog      block until the last tick is STALE_HEARTBEAT_MIN
                                 old, then print what to do and exit. Run it in
                                 the background: its exit wakes the session.

`tick_at` is the session's own pulse, separate from `heartbeat_at`: on the
cluster the timer renders heartbeats whether or not the session is alive, so
only the session can say that the session ticked. `sent_at` is when the
operator last got one in chat. The loop ticks every 10 minutes; a heartbeat
goes to the operator only every SEND_EVERY_MIN (operator, 2026-10-19).

The cluster (scripts/cluster_heartbeat.py) uses the same state file, the same
flags and the same field order, with two nodes in place of one.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import logging
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
# timeout_policy owns the GB10 idle floor (#1454); it lives in benchmarks/agent.
sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
)

import timeout_policy

import logs

logger = logging.getLogger(__name__)

STATE_PATH = pathlib.Path.home() / ".local-llm-bench" / "heartbeat.json"
REPO = "evanwtf/local-llm"

#: State not updated for this long is flagged: the session may be stuck.
STALE_MIN = 45
#: A named log not written for this long, while the task is busy, is flagged.
LOG_QUIET_MIN = 20
#: The watchdog fires when the last tick is this old (one missed tick).
STALE_HEARTBEAT_MIN = 35
#: The tick runs every 10 minutes, but the operator gets a heartbeat only when
#: this long has passed since the last one sent (operator, 2026-10-19). One
#: under 30 so a send stays on a 30-minute rhythm despite tick jitter.
SEND_EVERY_MIN = 29
#: A Claude Code recurring job expires after 7 days; warn a day before.
LOOP_WARN_DAYS = 6

#: GPU power below this is idle (W); at or above it is work. The M5 Max SoC
#: rail reads 2.4 W idle; the RTX 3080 Ti reads ~20 W idle.
#:
#: GB10 takes the GPU-idle-stall watchdog's tier floor, so one number defines
#: GB10 idle (#1454). The idle and working bands overlap on GB10 (#1450): with
#: a two-node model resident and no request, the worker draws 11.5-12.0 W on
#: average (head 10.5-10.8 W), and Inkling 2 Mini decodes at 15.8-17.3 W per
#: GPU (#1448). Heavier models work at 35-83 W. The old 20 W floor called that
#: light decode "GPU idle" (two heartbeats on 2026-11-21).
IDLE_FLOOR_W = {
    "mac": 5.0,
    "nvidia": 30.0,
    "gb10": timeout_policy.TIER_IDLE_FLOOR_WATTS["gb10-spark-x2"],
}


def gpu_is_idle(kind: str, watts: float) -> bool:
    """True when `watts` is below the idle floor for `kind`.

    The same rule as the watchdog (timeout_policy.IdleStallWatchdog): a
    reading at the floor is work, not idle.
    """
    return watts < IDLE_FLOOR_W[kind]


MACHINE_NAMES = {"mac": "M5 Max", "nvidia": "Ryzen / RTX 3080 Ti"}


# -- state --------------------------------------------------------------------


def read_state(path: pathlib.Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_state(
    path: pathlib.Path,
    updates: dict[str, Any],
    now: dt.datetime,
    *,
    stamp: bool = True,
    only_if: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge `updates` into the state file; read back to verify.

    `stamp` sets `updated`, which is the session's own progress clock. The
    script's bookkeeping (heartbeat_at, idle_power_since) passes stamp=False,
    or every heartbeat would reset the staleness it is meant to measure.

    `only_if` guards keys against a concurrent `--set` (#1595): any key in
    `only_if` is applied only when the locked on-disk state still holds
    `only_if[key]`. Unmentioned keys apply as usual.

    Two processes write this file: the session (--set, --tick) and, on the
    cluster, the timer. So the whole read-merge-write holds an exclusive lock
    on a sibling `.lock` file, and each writer renames its own temp file. With
    one shared `.tmp` path, one writer's rename removed the other's file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        current = read_state(path)
        applied = (
            updates
            if only_if is None
            else {
                k: v
                for k, v in updates.items()
                if k not in only_if or current.get(k) == only_if[k]
            }
        )
        state = current | applied
        if stamp:
            state["updated"] = now.isoformat(timespec="seconds")
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(state, indent=2) + "\n")
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
        if read_state(path) != state:  # a write that is not read back is a guess
            raise RuntimeError(f"{path} did not read back as written")
    return state


def minutes_since(stamp: str | None, now: dt.datetime) -> float | None:
    if not stamp:
        return None
    try:
        then = dt.datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if then.tzinfo is None:
        return None
    return (now - then).total_seconds() / 60


def is_busy(state: dict[str, Any]) -> bool:
    """The session says work is in progress."""
    task = str(state.get("task") or "").strip().lower()
    return bool(task) and not task.startswith("idle")


# -- flags --------------------------------------------------------------------


def idle_power_updates(
    state: dict[str, Any], gpu_idle: bool | None, now: dt.datetime
) -> dict[str, Any]:
    """The new `idle_power_since`: set on the first idle reading of a busy task,
    kept while it stays idle, cleared by any working reading or an idle task."""
    if gpu_idle is None:
        return {}
    if gpu_idle and is_busy(state):
        since = state.get("idle_power_since") or now.isoformat(timespec="seconds")
        return {"idle_power_since": since}
    return {"idle_power_since": None}


def flags(
    state: dict[str, Any],
    now: dt.datetime,
    *,
    gpu_idle: bool | None,
    log_age_min: float | None,
    stale_min: float = STALE_MIN,
) -> list[str]:
    """What disagrees between the session's claim and the machine. Pure."""
    out: list[str] = []
    busy = is_busy(state)
    idle_age = minutes_since(state.get("idle_power_since"), now)
    if busy and gpu_idle and idle_age is not None and idle_age >= 20:
        out.append(
            f"**Idle power, busy task:** power has read the idle floor for"
            f" {idle_age:.0f} min while the task says work is running."
            " Check the job now: is it waiting on nothing?"
        )
    over = minutes_since(state.get("expect_by"), now)
    if busy and over is not None and over > 0:
        out.append(
            f"**Overdue:** the current wait was due {over:.0f} min ago"
            f" ({state['expect_by']}). Diagnose it; do not keep waiting."
        )
    if busy and log_age_min is not None and log_age_min > LOG_QUIET_MIN:
        out.append(
            f"**Quiet log:** the job's log was last written {log_age_min:.0f} min ago."
        )
    age = minutes_since(state.get("updated"), now)
    if age is None:
        out.append("**No state:** the operating session has recorded nothing.")
    elif age > stale_min:
        out.append(
            f"**Stale state:** the session last updated its task {age:.0f} min ago."
            " It may be stuck."
        )
    reason = str(state.get("task") or "").strip().lower().removeprefix("idle")
    asked = state.get("questions") or state.get("needs_you")
    if not busy and not asked and not reason.strip(" :-—"):
        out.append(
            "**Idle, no reason:** nothing is running, nothing is asked, and the"
            " task gives no reason. Launch the next task, ask the operator, or"
            ' write why (task: "idle: <reason, until when>").'
        )
    # A value that does not parse (no UTC offset, say) is as good as none.
    if (
        minutes_since(state.get("started_at"), now) is None
        or minutes_since(state.get("eta"), now) is None
    ):
        out.append(
            "**No ETA:** the task has no `started_at` or no `eta` (or one does"
            " not parse: ISO 8601 with a UTC offset). Set both with --set: when"
            " this task started, and when it should finish."
        )
    past = minutes_since(state.get("eta"), now)
    if past is not None and past > 0:
        out.append(
            f"**Past ETA:** the task was due {past:.0f} min ago. Diagnose it, or"
            " set a new `eta` and say why in `notes`."
        )
    loop_age = minutes_since(state.get("loop_armed_at"), now)
    if loop_age is not None and loop_age > LOOP_WARN_DAYS * 1440:
        out.append(
            f"**Loop expiring:** the recurring loop job is {loop_age / 1440:.1f} days"
            " old and expires at 7. Re-arm it (opener, step 0)."
        )
    return out


# -- readings -----------------------------------------------------------------


@dataclass
class Sensors:
    """One machine's reading. None means the field could not be read."""

    gpu_w: float | None = None
    gpu_label: str = "GPU"
    wall_w: float | None = None
    wall_label: str = "input"
    gpu_c: float | None = None
    cpu_c: float | None = None
    fans: list[str] = field(default_factory=list)
    cpu_busy_pct: float | None = None


def _f(v: float | None, fmt: str) -> str:
    return "n/a" if v is None else fmt.format(v)


def format_rpm(values: list[float]) -> str:
    """Fan speeds to the nearest 100 rpm (operator, 2026-09-30): 3,642 -> 3,600.
    Half rounds up; Python's round() would send 3,650 to 3,600."""
    if not values:
        return "n/a"
    return " / ".join(f"{int(v / 100 + 0.5) * 100:,}" for v in values) + " rpm"


def format_sensors(s: Sensors) -> str:
    parts = [f"{s.gpu_label} {_f(s.gpu_w, '{:.0f}')} W"]
    if s.wall_w is not None:
        parts.append(f"{s.wall_label} {s.wall_w:.0f} W")
    parts.append(f"GPU {_f(s.gpu_c, '{:.0f}')} °C")
    if s.cpu_c is not None:
        parts.append(f"CPU {s.cpu_c:.0f} °C")
    parts.append("fans " + (" / ".join(s.fans) if s.fans else "n/a"))
    parts.append(f"CPU {_f(s.cpu_busy_pct, '{:.0f}')}% busy")
    return " · ".join(parts)


#: No downloads below this much free space (opener §2): decimal GB.
DOWNLOAD_FLOOR_GB = 1500


def format_disk(
    free_b: float | None,
    total_b: float | None,
    where: str,
    floor_gb: float | None = DOWNLOAD_FLOOR_GB,
) -> str:
    """Free space in decimal GB, as df -B1 counts it, and as a percentage."""
    if free_b is None:
        return f"n/a ({where})"
    pct = "" if not total_b else f" ({100 * free_b / total_b:.0f}% free)"
    below = (
        f", under the {floor_gb:,.0f} GB download floor"
        if floor_gb is not None and free_b / 1e9 < floor_gb
        else ""
    )
    return f"{free_b / 1e9:,.0f} GB{pct} on {where}{below}"


def format_load(kind: str, s: Sensors) -> str:
    """'in use (SoC 42 W)' or 'idle (GPU 21 W)': the compact Load field."""
    if s.gpu_w is None:
        return f"n/a ({s.gpu_label} power not read)"
    word = "idle" if gpu_is_idle(kind, s.gpu_w) else "in use"
    return f"{word} ({s.gpu_label} {s.gpu_w:.0f} W)"


def compact_disk(
    free_b: float | None, total_b: float | None, floor_gb: float = DOWNLOAD_FLOOR_GB
) -> str:
    """Free GB. Under `floor_gb`, the percentage and the floor too, as the
    long form's Disk line says it (operator, 2026-12-12)."""
    if free_b is None:
        return "n/a"
    if free_b / 1e9 >= floor_gb:
        return f"{free_b / 1e9:,.0f} GB"
    pct = f" ({100 * free_b / total_b:.0f}% free)" if total_b else ""
    return f"{free_b / 1e9:,.0f} GB{pct}, under the {floor_gb:,.0f} GB download floor"


#: The critical line on the M5 Max and the Ryzen, in decimal GB: the larger of
#: DISK_CRITICAL_PCT of the disk and DISK_CRITICAL_MIN_GB. No doc sets one
#: for them (CONVENTIONS.md gives only the 1.5 TB download floor), and the
#: Ryzen's 1.8 TB disk sits under that floor most of the time: a flag at the
#: floor would show on every tick and teach the reader to skip flags. The DGX
#: line is 600 GB (cluster_heartbeat.DISK_CRITICAL_GB, operator 2026-09-24).
DISK_CRITICAL_PCT = 10
DISK_CRITICAL_MIN_GB = 200


def critical_gb(total_b: float | None) -> float:
    """The critical line for a disk of `total_b` bytes, in decimal GB."""
    pct = 0.0 if not total_b else total_b / 1e9 * DISK_CRITICAL_PCT / 100
    return max(pct, DISK_CRITICAL_MIN_GB)


def disk_flag(free_b: float | None, total_b: float | None) -> str | None:
    """A flag for free space under the critical line (`critical_gb`). The
    download floor alone is not a flag: the Disk line says it."""
    line = critical_gb(total_b)
    if free_b is None or free_b / 1e9 >= line:
        return None
    return (
        f"**Disk critical:** {free_b / 1e9:,.0f} GB free, under the"
        f" {line:,.0f} GB critical line. Free space before the next download or"
        " run."
    )


#: Check outcomes that count as a failure, for a CheckRun's `conclusion` or a
#: StatusContext's `state`.
_CHECK_FAILED = frozenset(
    {"FAILURE", "ERROR", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STARTUP_FAILURE"}
)


def ci_state(
    rollup: list[dict[str, Any]] | None, now: dt.datetime | None
) -> str | None:
    """'CI failed: pytest', 'CI running 4 min', 'CI queued', 'CI passed', or None.

    #883: GitHub's BLOCKED only says the required checks have not passed. On
    2026-09-30 a heartbeat showed #882 BLOCKED 28 s after pytest started, and
    the operator asked whether it would be read as stuck forever. The check
    rollup tells running from failed. A failure is named first, because it is
    the one that needs a person.
    """
    if not rollup:
        return None
    failed, running, queued = [], [], False
    for check in rollup:
        name = str(check.get("name") or check.get("context") or "?")
        if check.get("__typename") == "StatusContext":
            state = str(check.get("state") or "").upper()
            if state in _CHECK_FAILED:
                failed.append(name)
            elif state in ("PENDING", "EXPECTED"):
                running.append(check)
            continue
        status = str(check.get("status") or "").upper()
        if status == "COMPLETED":
            if str(check.get("conclusion") or "").upper() in _CHECK_FAILED:
                failed.append(name)
        elif status == "IN_PROGRESS" and check.get("startedAt"):
            running.append(check)
        else:
            queued = True
    if failed:
        return "CI failed: " + ", ".join(sorted(set(failed)))
    if running:
        ages = [
            m
            for c in running
            if now is not None
            and (m := minutes_since(str(c.get("startedAt") or ""), now)) is not None
        ]
        return f"CI running {_span(max(ages))}" if ages else "CI running"
    return "CI queued" if queued else "CI passed"


def format_prs(prs: list[dict[str, Any]] | None, now: dt.datetime | None = None) -> str:
    if prs is None:
        return "n/a (gh failed)"
    if not prs:
        return "none open"
    out = []
    for pr in sorted(prs, key=lambda p: int(p["number"])):
        state = str(pr.get("mergeStateStatus") or "").upper()
        tags = ["draft"] if pr.get("isDraft") else []
        ci = ci_state(pr.get("statusCheckRollup"), now)
        if ci:
            tags.append(ci)
        # While CI runs or has failed, BLOCKED only repeats that; once it has
        # passed, BLOCKED means a rule or a review, and BEHIND stalls auto-merge.
        if state and not (state == "BLOCKED" and ci and ci != "CI passed"):
            tags.append(state)
        if pr.get("autoMergeRequest"):
            tags.append("auto-merge")
        if now is not None and (age := minutes_since(pr.get("createdAt"), now)):
            tags.append(f"opened {_span(age)} ago")
        # A link, so the operator can tap through from a phone (2026-10-19).
        num = f"#{pr['number']}"
        label = f"[{num}]({pr['url']})" if pr.get("url") else num
        out.append(f"{label} {pr.get('title', '')} [{', '.join(tags)}]")
    return "; ".join(out)


def pr_flags(
    prs: list[dict[str, Any]] | None, now: dt.datetime | None = None
) -> list[str]:
    """One flag per open PR whose CI failed or that is BEHIND (auto-merge
    stalls). None (gh failed) gives no flag: the heartbeat never blocks."""
    out = []
    for pr in sorted(prs or [], key=lambda p: int(p["number"])):
        why = []
        ci = ci_state(pr.get("statusCheckRollup"), now)
        if ci and ci.startswith("CI failed"):
            why.append(ci)
        if str(pr.get("mergeStateStatus") or "").upper() == "BEHIND":
            why.append("BEHIND")
        if why:
            num = f"#{pr['number']}"
            label = f"[{num}]({pr['url']})" if pr.get("url") else num
            out.append(
                f"**PR needs work:** {label} {pr.get('title', '')}: {', '.join(why)}."
            )
    return out


def parse_top_cpu(text: str) -> float | None:
    """Busy % (user + sys) from the last `CPU usage:` line of macOS `top -l N`."""
    hits = re.findall(r"CPU usage: ([\d.]+)% user, ([\d.]+)% sys", text)
    if not hits:
        return None
    user, sys_ = hits[-1]
    return float(user) + float(sys_)


def parse_proc_stat(before: str, after: str) -> float | None:
    """Busy % between two reads of the `cpu ` line of Linux /proc/stat."""

    def totals(text: str) -> tuple[int, int] | None:
        for line in text.splitlines():
            if line.startswith("cpu "):
                vals = [int(v) for v in line.split()[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                return idle, sum(vals)
        return None

    a, b = totals(before), totals(after)
    if a is None or b is None or b[1] == a[1]:
        return None
    return 100 * (1 - (b[0] - a[0]) / (b[1] - a[1]))


def parse_nvidia_smi(text: str) -> tuple[float | None, float | None, float | None]:
    """power.draw, temperature.gpu, fan.speed from one csv,noheader,nounits line."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    vals = [v.strip() for v in line.split(",")]

    def num(i: int) -> float | None:
        try:
            return float(vals[i])
        except (IndexError, ValueError):
            return None

    return num(0), num(1), num(2)


def _run(cmd: Sequence[str], timeout: int = 60) -> str | None:
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("%s failed: %s", cmd[0], e)
        return None
    if p.returncode != 0:
        logger.warning("%s exited %d: %s", cmd[0], p.returncode, p.stderr.strip())
        return None
    return p.stdout


def read_mac() -> Sensors:
    import mac_dash  # the exporter on this machine; imported here so tests need none

    snap = mac_dash.snapshot()
    temp = snap["temp"]
    fan = snap["fan"]
    power = snap["power"]
    return Sensors(
        gpu_w=power.get("soc"),
        gpu_label="SoC",
        wall_w=power.get("input"),
        wall_label="input",
        gpu_c=temp.get("gpu"),
        cpu_c=temp.get("cpu"),
        fans=[format_rpm([fan[k] for k in sorted(fan)])] if fan else [],
        cpu_busy_pct=parse_top_cpu(
            _run(["top", "-l", "2", "-n", "0", "-s", "1"]) or ""
        ),
    )


def _hwmon_temp(name: str) -> float | None:
    for d in pathlib.Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (d / "name").read_text().strip() == name:
                return int((d / "temp1_input").read_text()) / 1000
        except (OSError, ValueError):
            continue
    return None


def read_nvidia() -> Sensors:
    w, c, fan = parse_nvidia_smi(
        _run(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,temperature.gpu,fan.speed",
                "--format=csv,noheader,nounits",
            ]
        )
        or ""
    )
    stat = pathlib.Path("/proc/stat")
    before = stat.read_text()
    time.sleep(1)
    return Sensors(
        gpu_w=w,
        gpu_c=c,
        cpu_c=_hwmon_temp("k10temp"),
        fans=[] if fan is None else [f"GPU {fan:.0f}%"],
        cpu_busy_pct=parse_proc_stat(before, stat.read_text()),
    )


def read_prs(repo: str = REPO) -> list[dict[str, Any]] | None:
    out = _run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--json",
            "number,title,url,isDraft,mergeStateStatus,autoMergeRequest,createdAt,statusCheckRollup",
        ]
    )
    if out is None:
        return None
    data = json.loads(out)
    return data if isinstance(data, list) else None


def log_age(state: dict[str, Any], now: dt.datetime) -> float | None:
    path = state.get("log")
    if not path:
        return None
    try:
        mtime = pathlib.Path(str(path)).expanduser().stat().st_mtime
    except OSError:
        return None
    return (now.timestamp() - mtime) / 60


# -- render -------------------------------------------------------------------


def _clock(stamp: str | None, now: dt.datetime) -> str | None:
    """HH:MM in `now`'s zone; with the date when it is not today."""
    if not stamp:
        return None
    try:
        t = dt.datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if t.tzinfo is None:
        return None
    t = t.astimezone(now.tzinfo)
    return t.strftime("%H:%M" if t.date() == now.date() else "%Y-%m-%d %H:%M")


def _span(minutes: float) -> str:
    m = round(abs(minutes))
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def format_timing(state: dict[str, Any], now: dt.datetime) -> str:
    """'started 06:05 (2 h 6 min ago) · ETA 10:05 (in 1 h 54 min)'. Pure."""
    start, eta = state.get("started_at"), state.get("eta")
    parts = []
    s = _clock(start, now)
    ago = minutes_since(start, now)
    if s is None or ago is None:
        parts.append("started not recorded")
    else:
        parts.append(f"started {s} ({_span(ago)} ago)")
    e = _clock(eta, now)
    left = minutes_since(eta, now)
    if e is None or left is None:
        parts.append("ETA not recorded")
    elif left > 0:
        parts.append(f"ETA {e} (passed {_span(left)} ago)")
    else:
        parts.append(f"ETA {e} (in {_span(left)})")
    return " · ".join(parts)


def _hm(minutes: float) -> str:
    """'5h 14m', or '14m' under an hour: the compact form's span."""
    m = round(abs(minutes))
    return f"{m // 60}h {m % 60}m" if m >= 60 else f"{m}m"


def _when(stamp: str | None, now: dt.datetime) -> str | None:
    """HH:MM in `now`'s zone; with the weekday when another day of the week
    within 6 days, else with the date."""
    if not stamp:
        return None
    try:
        t = dt.datetime.fromisoformat(stamp)
    except ValueError:
        return None
    if t.tzinfo is None:
        return None
    t = t.astimezone(now.tzinfo)
    if t.date() == now.date():
        return t.strftime("%H:%M")
    if abs((t.date() - now.date()).days) < 7:
        return t.strftime("%a %H:%M")
    return t.strftime("%Y-%m-%d %H:%M")


def format_running(state: dict[str, Any], now: dt.datetime) -> str:
    """' · running 5h 14m · ETA Sun 06:30', or '' when neither is recorded.
    An idle task says 'idle for', and a start in the future 'starts in'. A
    missing or passed ETA is a flag, so this part says nothing about it."""
    parts = []
    ago = minutes_since(state.get("started_at"), now)
    if ago is not None and ago < 0:
        parts.append(f"starts in {_hm(ago)}")
    elif ago is not None:
        parts.append(f"{'running' if is_busy(state) else 'idle for'} {_hm(ago)}")
    eta = _when(state.get("eta"), now)
    if eta is not None:
        parts.append(f"ETA {eta}")
    return "".join(f" · {p}" for p in parts)


SIGNATURE = re.compile(
    r"^-- heartbeat ([0-9a-f]{8}) · (scripts/(?:cluster_)?heartbeat\.py)\b.*$",
    re.MULTILINE,
)
TIME_LINE = re.compile(r"^\*\*\d{4}-\d{2}-\d{2} \d{2}:\d{2}\*\* — ", re.MULTILINE)


def body_hash(body: str) -> str:
    """8 hex digits over the body, blind to trailing spaces and blank lines."""
    lines = [ln.rstrip() for ln in body.strip().splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def sign(body: str, script: str, note: str = "") -> str:
    """The body and its signature line, which heartbeat_gate.py checks."""
    tail = f" {note}" if note else ""
    return f"{body}\n\n-- heartbeat {body_hash(body)} · {script}{tail}"


def verify(message: str) -> str | None:
    """None if `message` carries a signed heartbeat intact; else why not.

    Text above the heartbeat's time line and below its signature is allowed:
    the opener asks for one line per event under the script's output.
    """
    sig = None
    for sig in SIGNATURE.finditer(message):
        pass
    if sig is None:
        return "no signature line (-- heartbeat <hash> · scripts/...)"
    head = message[: sig.start()]
    starts = list(TIME_LINE.finditer(head))
    if not starts:
        return "no heartbeat time line above the signature"
    body = head[starts[-1].start() :]
    if body_hash(body) != sig.group(1):
        return "the body does not match its signature: it was edited or hand-written"
    return None


def render(
    now: dt.datetime,
    machine: str,
    state: dict[str, Any],
    *,
    sensors: list[str],
    disk: str,
    prs: str,
    alerts: list[str],
    extra: list[str] | None = None,
    on_gpu: str | None = None,
) -> str:
    """The long heartbeat body (`--full`), in the operator's field order. Pure."""
    task = task_text(state)
    if on_gpu:
        task += f" · on GPU: {on_gpu}"
    lines = [f"**{now.strftime('%Y-%m-%d %H:%M')}** — {machine}", ""]
    lines.append(f"- **Task:** {task}")
    lines.append(f"- **Timing:** {format_timing(state, now)}")
    lines += [f"- ⚠ {a}" for a in alerts]
    lines += [f"- **Changed:** {n}" for n in state.get("notes") or []]
    for i, s in enumerate(sensors):
        lines.append(f"- **Sensors:** {s}" if i == 0 else f"  {s}")
    lines += [f"- {e}" for e in extra or []]
    lines.append(f"- **Disk:** {disk}")
    lines.append(f"- **PRs:** {prs}")
    lines += numbered_field("Next", state.get("next"), "not recorded")
    lines += numbered_field("Needs you", state.get("needs_you"), "none")
    lines += numbered_field("Questions for you", state.get("questions"), "none")
    return "\n".join(lines)


def task_text(state: dict[str, Any]) -> str:
    """The task, with its issue when the text does not name it."""
    issue = state.get("issue")
    task = str(state.get("task") or "idle")
    if issue and f"#{issue}" not in task:
        task += f" (#{issue})"
    return task


def render_compact(
    now: dt.datetime,
    machine: str,
    state: dict[str, Any],
    *,
    load: str,
    disk: str,
    alerts: list[str],
) -> str:
    """The compact heartbeat body, the default (operator, 2026-12-12). Pure.

    The time, the task with how long it has run and its ETA, idle or in use,
    free disk, then every flag the long form raises, and the operator's asks
    only when there are any. `notes`, `next` and the PRs stay in `--full`.
    """
    lines = [f"**{now.strftime('%Y-%m-%d %H:%M')}** — {machine}", ""]
    lines.append(f"- **Task:** {task_text(state)}{format_running(state, now)}")
    lines.append(f"- **Load:** {load}")
    lines.append(f"- **Disk:** {disk}")
    lines += [f"- ⚠ {a}" for a in alerts]
    for key, label in (("needs_you", "Needs you"), ("questions", "Questions")):
        if asks(state.get(key)):
            lines += numbered_field(label, state.get(key), "")
    return "\n".join(lines)


def asks(value: Any) -> bool:
    """True when a numbered field holds at least one item."""
    if isinstance(value, (list, tuple)):
        return any(str(v).strip() for v in value)
    return bool(str(value or "").strip())


def numbered_field(label: str, value: Any, empty: str) -> list[str]:
    """One heartbeat field. A list renders as numbered lines under the label,
    so the operator can scan it; a string stays on the label's line (#1614:
    a 13-item `next` string read as "a wall of text")."""
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value if str(v).strip()]
        if not items:
            return [f"- **{label}:** {empty}"]
        return [f"- **{label}:**"] + [f"  {i}. {v}" for i, v in enumerate(items, 1)]
    return [f"- **{label}:** {value or empty}"]


#: State keys the heartbeat numbers: each takes a list of strings (`next` may
#: also be one string). A dict or a null item rendered as garbage (#1614).
NUMBERED_KEYS = {"next": True, "needs_you": False, "questions": False}


def check_numbered_keys(updates: dict[str, Any]) -> None:
    """Raise ValueError when a numbered key in a --set has the wrong shape."""
    for key, string_ok in NUMBERED_KEYS.items():
        if key not in updates or updates[key] is None:
            continue
        value = updates[key]
        if string_ok and isinstance(value, str):
            continue
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            shape = (
                "a string or a list of strings" if string_ok else "a list of strings"
            )
            raise ValueError(f"--set: {key} takes {shape}, not {value!r}")


def disk_path(kind: str) -> pathlib.Path:
    models = pathlib.Path("/Volumes/Models")
    if kind == "mac" and models.is_dir():
        return models
    return pathlib.Path.home()


def gather(
    kind: str, state: dict[str, Any], now: dt.datetime, full: bool = False
) -> tuple[str, dict[str, Any]]:
    """Read the machine; return the body (compact unless `full`) and the
    bookkeeping to record."""
    s = read_mac() if kind == "mac" else read_nvidia()
    gpu_idle = None if s.gpu_w is None else gpu_is_idle(kind, s.gpu_w)
    book = idle_power_updates(state, gpu_idle, now)
    merged = state | book
    where = disk_path(kind)
    usage = shutil.disk_usage(where)
    alerts = flags(merged, now, gpu_idle=gpu_idle, log_age_min=log_age(state, now))
    low = disk_flag(usage.free, usage.total)
    prs = read_prs()
    if not full:
        return render_compact(
            now,
            MACHINE_NAMES[kind],
            merged,
            load=format_load(kind, s),
            disk=compact_disk(usage.free, usage.total),
            alerts=alerts + ([low] if low else []) + pr_flags(prs, now),
        ), book
    body = render(
        now,
        MACHINE_NAMES[kind],
        merged,
        sensors=[format_sensors(s)],
        disk=format_disk(usage.free, usage.total, str(where))
        + (" **(CRITICAL)**" if low else ""),
        prs=format_prs(prs, now),
        alerts=alerts,
    )
    return body, book


def send_due(state: dict[str, Any], now: dt.datetime) -> bool:
    """True when the operator is owed a heartbeat: none sent, or SEND_EVERY_MIN ago."""
    age = minutes_since(state.get("sent_at"), now)
    return age is None or age >= SEND_EVERY_MIN


# -- watchdog -----------------------------------------------------------------


def watchdog(path: pathlib.Path, stale_min: float, poll_s: float) -> str:
    """Block until the last tick is `stale_min` old; return the wake message."""
    while True:
        now = dt.datetime.now().astimezone()
        state = read_state(path)
        age = minutes_since(state.get("tick_at"), now)
        if age is None or age >= stale_min:
            last = state.get("tick_at") or "never"
            return (
                f"WATCHDOG: no tick since {last}"
                + ("" if age is None else f" ({age:.0f} min)")
                + ". The loop missed a tick. Run a tick now (hardware/"
                "agent-opener-prompt.md §3), check CronList, re-arm the loop if it"
                " is gone, then re-arm this watchdog."
            )
        time.sleep(poll_s)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--state", type=pathlib.Path, default=STATE_PATH)
    ap.add_argument(
        "--platform",
        choices=sorted(MACHINE_NAMES),
        default="mac" if platform.system() == "Darwin" else "nvidia",
    )
    ap.add_argument("--dry-run", action="store_true", help="print; record nothing")
    ap.add_argument(
        "--full", action="store_true", help="the long form, with every sensor"
    )
    ap.add_argument("--set", metavar="JSON", help="merge a JSON object into the state")
    ap.add_argument("--tick", action="store_true", help="record tick_at and exit")
    ap.add_argument(
        "--armed", action="store_true", help="record loop_armed_at and exit"
    )
    ap.add_argument(
        "--due",
        action="store_true",
        help="say whether this tick must send the heartbeat (SEND_EVERY_MIN)",
    )
    ap.add_argument(
        "--mark-sent",
        action="store_true",
        help="record sent_at now (a harness with no Stop hook) and exit",
    )
    ap.add_argument("--watchdog", action="store_true", help="wait for a missed tick")
    ap.add_argument("--stale-min", type=float, default=STALE_HEARTBEAT_MIN)
    ap.add_argument("--poll-s", type=float, default=60.0)
    args = ap.parse_args(argv)
    logs.configure(fmt=logs.PLAIN)
    now = dt.datetime.now().astimezone()

    stamp = now.isoformat(timespec="seconds")
    # --armed is a tick too: step 0 starts the watchdog next, and a state
    # with no tick_at makes it fire at once (the DGX, 2026-09-30).
    keys = ["tick_at"] if args.tick or args.armed else []
    keys += ["loop_armed_at"] if args.armed else []
    # heartbeat_gate.py is a Claude Code Stop hook and the only other writer
    # of sent_at. Another harness has no hook, so it records the send here,
    # in the gate's format (Neon handoff, 2026-12-07). It rides in the same
    # write as --tick or --set, which return early below.
    keys += ["sent_at"] if args.mark_sent else []
    pulse = dict.fromkeys(keys, stamp)
    if args.set is not None:
        updates = json.loads(args.set)
        if not isinstance(updates, dict):
            ap.error("--set takes a JSON object")
        try:
            check_numbered_keys(updates)
        except ValueError as e:
            ap.error(str(e))
        # `--tick --set` must record the tick too. It once returned here first,
        # so the M5 Max's 07:41 tick was dropped and the watchdog fired at
        # 08:00 on a loop that had run (2026-09-30, #860).
        state = write_state(args.state, updates | pulse, now)
        logger.info("%s", json.dumps(state, indent=2))
        return 0
    if pulse:
        write_state(args.state, pulse, now, stamp=False)
        logger.info("%s %s", " ".join(keys), stamp)
        return 0
    if args.due:
        state = read_state(args.state)
        sent = state.get("sent_at") or "never"
        due = "due" if send_due(state, now) else "not due"
        logger.info(
            "heartbeat %s (last sent %s; gap %d min)", due, sent, SEND_EVERY_MIN
        )
        return 0
    if args.watchdog:
        logger.info("%s", watchdog(args.state, args.stale_min, args.poll_s))
        return 0

    state = read_state(args.state)
    body, book = gather(args.platform, state, now, args.full)
    logger.info("%s", sign(body, "scripts/heartbeat.py"))
    if not args.dry_run:
        write_state(
            args.state,
            book | {"heartbeat_at": stamp, "tick_at": stamp},
            now,
            stamp=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
