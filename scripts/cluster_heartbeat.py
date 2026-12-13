"""Render the two-Spark cluster heartbeat; a timer keeps its sensor book fresh.

**It posts nowhere** (operator, 2026-10-19). Until then the timer commented the
heartbeat on the current task's issue every 30 minutes; the operator does not
want tick updates in issues. The session sends the heartbeat in chat, at most
every `heartbeat.SEND_EVERY_MIN`. The history below is why the timer exists.

Why this exists (#691, failure 3): the 30-minute heartbeat was a session cron
job, and a session scheduler silently skips ticks -- 17:37, 18:07, 20:07 and
20:37 EDT on 2026-09-22 never fired, while the job still showed as registered.
The pair then sat idle and loaded, with nobody told. The operator has seen it
more than once. A heartbeat whose job is to make a stuck window visible cannot
depend on the thing that gets stuck.

So the cadence and the header fields belong to a `systemd --user` timer
(`systemd/local-llm-cluster-heartbeat.*`) that runs this script, and every field
is read fresh here, on both nodes, at post time. The operating session only
writes a small state file saying what is running and what is next, plus any
notes. If the session stops updating it, the heartbeat keeps posting and names
how old the notes are. That staleness line is the signal the old scheme could
not give.

State file (JSON, default ~/.local-llm-bench/heartbeat.json; the session writes
it with `--set`):

    {"issue": 711, "task": "#711 (glm53fexl3dual2xrcctx), 12/30 trials",
     "next": "...", "notes": ["What changed: ...", "..."],
     "single_node": "head",
     "updated": "2026-09-24T09:40:00-0400"}

Format: §3a of hardware/agent-opener-prompt.md -- the same field order and the
same stall flags as the single-node `scripts/heartbeat.py`, with both nodes in
the load and disk fields. `--dry-run`, the chat heartbeat, is compact
(operator, 2026-12-12: "In general I'd just like it to be shorter");
`--dry-run --full` adds every sensor. The timer's run (no `--dry-run`) is
always the long form, so the journal keeps the sensor book. The peer's address is taken from the command line
and never printed: the repo is public, and the text once went to a public issue.
"""

from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import json
import logging
import pathlib
import platform
import re
import shlex
import subprocess
import sys
import zoneinfo
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import heartbeat as hb
import service_claim
import worker_claim
from videogen import clip_log

import logs

logger = logging.getLogger(__name__)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE_PATH = pathlib.Path.home() / ".local-llm-bench" / "heartbeat.json"

#: Every fabric interface on a Spark: two QSFP cages, each reached over two
#: PCIe paths (docs/dgx-cluster-setup.md, gotcha 3).
FABRIC_IFACES = ("enp1s0f1np1", "enP2p1s0f1np1", "enp1s0f0np0", "enP2p1s0f0np0")

#: One shell probe, run identically on each node (locally on the head, over
#: ssh on the worker), so the two halves of the heartbeat cannot drift apart.
#: key=value lines; parse_probe() is the tested half.
PROBE = (
    "echo gpu=$(nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu"
    " --format=csv,noheader,nounits | head -1 | tr -d ' ');"
    " echo mem_kib=$(awk '/MemAvailable/{print $2}' /proc/meminfo);"
    " echo disk_free_b=$(df -B1 --output=avail / | tail -1 | tr -d ' ');"
    " echo disk_total_b=$(df -B1 --output=size / | tail -1 | tr -d ' ');"
    # every fan the nvfanread hwmon exposes (the head: two); none on node B
    # until its MOK-signed driver is installed (dgx-spark-fan-override#14)
    " echo fans=$(cat /sys/class/hwmon/hwmon*/fan*_input 2>/dev/null"
    " | paste -sd, -);"
    " echo earlyoom=$(systemctl is-active earlyoom 2>/dev/null || true);"
    # NVMe feature 0x08 (#884): must read 0. NVIDIA's coalescing service, masked
    # on both nodes, writes 0x107 and makes a QD1 read take 369% as long.
    " echo nvme_coalescing=$(sudo -n nvme get-feature /dev/nvme0 -f 8 2>/dev/null"
    " | sed -n 's/.*Current value://p');"
    " c=0; for i in " + " ".join(FABRIC_IFACES) + "; do"
    ' [ "$(cat /sys/class/net/$i/carrier 2>/dev/null)" = 1 ] && c=$((c+1)); done;'
    " echo links_up=$c; echo links_total=" + str(len(FABRIC_IFACES)) + ";"
    " echo roce_active=$(rdma link show 2>/dev/null | grep -c ACTIVE);"
    " echo hostname=$(uname -n 2>/dev/null || true)"
)


@dataclass(frozen=True)
class AlwaysLoaded:
    """A systemd user unit that keeps a server loaded on one node for good."""

    node: str  # "head" or "worker"
    unit: str
    #: The server's name on the **Units:** line ("rewrite LLM").
    name: str
    #: The server's name in a sentence ("the rewrite LLM").
    phrase: str
    issue: int
    #: What goes wrong while the unit is down, for the warning.
    down_effect: str
    #: The server's port on its node, and the model `/v1/models` must list:
    #: the readiness probe (#1575). Each port is also a benchmark port, so a
    #: reply that lists another model is not this unit's server. A callable,
    #: read when the probe is built: FastWan's comes from the arms file, and
    #: a broken arms file must not stop the heartbeat at import.
    target: Callable[[], tuple[int, str]]
    #: Minutes after activation before a silent server warns (#1575, #1593).
    #: Units whose ExecStartPost waits for the load (A14B) use 0: they are
    #: already loaded when they become `active`, so a hang warns at once.
    ready_grace_min: float = 20

    @property
    def label(self) -> str:
        return f"{self.node} {self.name} (#{self.issue})"

    @property
    def what(self) -> str:
        return f"{self.phrase} (#{self.issue})"


def _video_target(arm: str) -> Callable[[], tuple[int, str]]:
    """The video arm's port and model, from the arm block make_clip reads."""
    return lambda: clip_log.video_server(arm, clip_log.FAST_ARMS_FILE)


def _rewrite_target() -> tuple[int, str]:
    return clip_log.REWRITE_PORT, clip_log.REWRITE_MODEL


def _video_spec(arm: str) -> AlwaysLoaded:
    video = clip_log.VIDEO_UNITS[arm]
    return AlwaysLoaded(
        "head",
        video.unit,
        video.name,
        video.name,
        video.issue,
        "make_clip.py refuses, so no clip can be made",
        _video_target(arm),
        ready_grace_min=0 if arm == clip_log.A14B_ARM else 20,
    )


#: The head's video units (#1559, #1592). At most one is enabled; the
#: heartbeat reports the enabled one, or both as off when none is (`current`).
VIDEO_SPECS = tuple(_video_spec(arm) for arm in clip_log.VIDEO_UNITS)
#: The rewrite LLM on the worker (#1566).
REWRITE_SPEC = AlwaysLoaded(
    "worker",
    clip_log.REWRITE_UNIT,
    "rewrite LLM",
    "the rewrite LLM",
    1566,
    "make_clip.py sends the raw prompt, so every clip is a raw clip",
    _rewrite_target,
)
#: Every unit the probe reads (#1569): both video units on the head, the
#: rewrite LLM on the worker. The Units line, the warnings and the power
#: reason read `current`: the enabled video unit and the rewrite LLM.
ALWAYS_LOADED = (*VIDEO_SPECS, REWRITE_SPEC)
#: The head's daily preflight oneshot unit (#726, #1625). Probed with
#: `systemctl --user is-failed`; a `failed` state warns in the heartbeat.
PREFLIGHT_UNIT = "local-llm-preflight.service"
#: `systemctl show -p UnitFileState` values that start the unit at boot.
ENABLED = frozenset({"enabled", "enabled-runtime"})
#: The UnitFileState values that mean the operator took the unit off
#: (#1620). An allowlist: `static`, `bad` and any other value read as before.
OFF = frozenset({"disabled", "masked", "masked-runtime"})
#: The ActiveState values of a unit that is off: stopped, or stopping
#: during `systemctl --user disable --now`. A `failed` unit is not off: it
#: warns, so a crash of a disabled unit is not silent.
OFF_ACTIVE = frozenset({"inactive", "deactivating"})


def _enabled(spec: AlwaysLoaded, head: Node) -> bool | None:
    """True or False from the unit's UnitFileState; None when not read."""
    u = head.units.get(spec.unit)
    if not head.reachable or u is None or u.enabled is None:
        return None
    return u.enabled in ENABLED


def enabled_video(head: Node) -> tuple[AlwaysLoaded, ...] | None:
    """The head's enabled video units (#1592), or None when any of them
    could not be read."""
    states = [_enabled(s, head) for s in VIDEO_SPECS]
    if any(e is None for e in states):
        return None
    return tuple(s for s, e in zip(VIDEO_SPECS, states, strict=True) if e)


def current(head: Node) -> tuple[AlwaysLoaded, ...]:
    """The units the heartbeat reports: the enabled video unit and the
    rewrite LLM. Both video units when both are enabled, and both (each
    `off`) when none is. When the enable state is not read, the default
    arm's unit (clip_log.VIDEO_ARM), which then reads as before: unknown or
    its state.
    """
    video = enabled_video(head)
    if video is None:
        video = (_video_spec(clip_log.VIDEO_ARM),)
    elif not video:
        video = VIDEO_SPECS
    return (*video, REWRITE_SPEC)


def off(spec: AlwaysLoaded, n: Node) -> str | None:
    """The unit's UnitFileState (one of OFF) when it is off on purpose,
    else None: read, installed, in OFF, and in OFF_ACTIVE. Any other unit,
    disabled or not, reads and warns as usual."""
    u = _unit_state(spec, n)
    # The enabled state is the operator's intent: disabled is off, not down (#1620).
    if u is None or u.load == "not-found" or u.enabled not in OFF:
        return None
    return u.enabled if u.active in OFF_ACTIVE else None


def video_alerts(head: Node) -> list[str]:
    """A warning when both video units are enabled on the head. None
    enabled is the operator's choice, not a warning (#1620)."""
    video = enabled_video(head)
    if video is not None and len(video) > 1:
        return [
            (
                "**Both video units enabled on the head:** only one fits, and"
                " the second start is refused. Disable one, on the operator's"
                " word (scripts/videogen/README.md)."
            )
        ]
    return []


#: An `activating` unit warns after this many minutes. The rewrite unit sets
#: TimeoutStartSec=900; the FastWan unit sets none, so systemd's default
#: (90 s on both nodes) applies. systemd fails a start step that takes
#: longer. A healthy start leaves `activating` in seconds: with Type=simple
#: the start is done when ExecStartPost exits, and the model loads while the
#: unit is `active` (537 s for the rewrite LLM, #1566). So past 15 minutes,
#: the longer of the two bounds, the unit is stuck. The A14B unit (#1592) is
#: the exception: its ExecStartPost waits for the load and the LoRA check,
#: so it stays `activating` for the load (about 115 s, #1412), bounded by
#: its TimeoutStartSec=900, also 15 minutes.
ACTIVATING_WARN_MIN = 15
#: The `systemctl show` properties the probe reads for each unit.
UNIT_PROPS = (
    "LoadState",
    "ActiveState",
    "SubState",
    "InactiveExitTimestamp",
    # When the unit last became `active`: the start of the readiness grace.
    "ActiveEnterTimestamp",
    "NRestarts",
    # Why the unit last stopped or failed: `start-limit-hit` after its starts
    # were refused (#1574), `exit-code`, `signal`, ...
    "Result",
    # Post-start steps (claim acquire, A14B LoRA check): names a failed
    # ExecStartPost so a LoRA refusal does not read as a claim conflict (#1593).
    "ExecStartPost",
    # enabled or disabled: picks the head's video unit (#1592), and a
    # disabled unit reads "off", not down (#1620).
    "UnitFileState",
)
#: Seconds for each `systemctl --user show`: a hung user bus must not use up
#: the ssh call's time and lose the node's sensor reading with it.
UNIT_SHOW_TIMEOUT_S = 5
#: Seconds `timeout -k` waits after its TERM before a KILL: a read that
#: ignores TERM must not hang the probe.
KILL_AFTER_S = 2
#: Seconds curl waits for `GET /v1/models` (#1575). A loaded vLLM answers in
#: about 1 ms (head :8040 and worker :8030, 2026-11-29). A hung server
#: accepts the connection and never replies; curl then gives up with code 000.
READY_CURL_S = 3
#: Seconds for each of the two curls of the readiness read (/v1/models, then
#: /health); the backstop if curl itself hangs. Worst case per unit: the
#: is-active gate and two curls, 3 x (5 + 2) = 21 s. The worker's whole ssh
#: call stays inside 60 s: 7 s for `systemctl show`, 21 s here, 12 s for the
#: claim, plus the sensor reads.
READY_TIMEOUT_S = 5
#: An `active` unit whose server does not answer warns only after this many
#: minutes active. With Type=simple the unit is `active` within seconds and
#: the model loads after. The #1566 unit's own start on 2026-11-28 answered
#: 537 s after systemd started it (22:36:22 to 22:45:32): 138 s of weights,
#: 288 s of warmup, 46 s of graph capture. A cold page cache takes longer.
#: So a server that is silent for 20 min after the start is stuck, not
#: loading, and the grace also keeps a restart from warning on its first tick.
READY_GRACE_MIN = 20
#: Consecutive `readiness == UNKNOWN` ticks before raising a warning (#1588).
#: One bad tick never alarms; sustained unknown reads mean the readiness probe
#: is broken and checking nothing.
READY_UNKNOWN_WARN_TICKS = 6
#: Elapsed minutes of continuous `readiness == UNKNOWN` (with >= 2 reads)
#: before warning (#1588), so the 30-min systemd timer also warns after 1 h.
READY_UNKNOWN_WARN_MIN = 60


#: Seconds for each node's `machine_claim.py status --json` (#1574). A warm
#: `uv run --no-sync` answers in about a second; a slow one reads "unknown",
#: and the unit then warns as before. It must not use up the ssh call's time.
CLAIM_TIMEOUT_S = 10
#: The node's claim record, as `machine_claim.py status --json` reports it
#: (#1568): `state`, `why`, `busy` and the lock as written.
Claim = worker_claim.WorkerClaim


def units_on(node: str) -> tuple[str, ...]:
    return tuple(u.unit for u in ALWAYS_LOADED if u.node == node)


def target(spec: AlwaysLoaded) -> tuple[int, str] | None:
    """The unit's port and model, or None when they cannot be read (a
    missing or broken arms file). Its readiness is then unknown."""
    try:
        return spec.target()
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("no port for %s, readiness unknown: %r", spec.unit, e)
        return None


def ready_command(spec: AlwaysLoaded) -> str:
    """The readiness read of one unit's server (#1575), as one probe line:
    `ready:<unit>=<code> <seconds> <lines listing the model> <health code>`.

    It runs only while the unit is `active`, so a benchmark server on the same
    port after a stop gets no request. `GET /v1/models` and `GET /health` run
    no model. vLLM-Omni's /health reads 503 when its engine or a stage is
    dead; vLLM's reads 200 with an empty body. A connection refused or a
    server that does not reply in READY_CURL_S gives code 000. If curl is
    killed or absent, the line is garbled: "unknown". With no port (see
    `target`) there is no read, and the line is absent: "unknown".
    """
    where = target(spec)
    if where is None:
        return ""
    port, model = where
    base = f"http://127.0.0.1:{port}"
    listed = shlex.quote(f'"{model}"')
    curl = f"timeout -k {KILL_AFTER_S} {READY_TIMEOUT_S} curl -s -m {READY_CURL_S}"
    return (
        f"; if timeout -k {KILL_AFTER_S} {UNIT_SHOW_TIMEOUT_S}"
        f" systemctl --user is-active -q {spec.unit} 2>/dev/null; then"
        f" r=$({curl} -w '\\n%{{http_code}} %{{time_total}}'"
        f" {base}/v1/models 2>/dev/null);"
        f" h=$({curl} -o /dev/null -w '%{{http_code}}' {base}/health 2>/dev/null);"
        f' echo "ready:{spec.unit}=$(printf \'%s\\n\' "$r" | tail -n 1)'
        f' $(printf \'%s\\n\' "$r" | grep -cF {listed}) $h"; fi'
    )


def probe(
    units: Sequence[str] = (), claim: bool = False, preflight: bool = False
) -> str:
    """PROBE, plus each unit's state as `unit:<unit>.<Prop>=<value>` lines.

    `systemctl --user` needs the user's bus: the heartbeat timer is a user
    unit on the head, and the worker answers over ssh with linger on. With
    no bus the lines are absent, and the unit reads "unknown".

    `claim` adds the node's claim record as a `claim:<json>` line (#1574),
    from `machine_claim.py status --json`: on the worker over the same ssh
    call, on the head locally. One call on both nodes, so preflight's lock
    rules judge both claims. It runs in a subshell, because FIND_UV exits 127
    when uv is absent, and that must not end the probe.

    `preflight` adds `preflight=<state>` from `systemctl --user is-failed
    local-llm-preflight.service` on the head (#1625).
    """
    props = " ".join(f"-p {p}" for p in UNIT_PROPS)
    out = PROBE + "".join(
        f"; timeout -k {KILL_AFTER_S} {UNIT_SHOW_TIMEOUT_S}"
        f" systemctl --user show {u} {props}"
        " --timestamp=unix 2>/dev/null"
        f" | sed 's/^/unit:{u}./'"
        for u in units
    )
    out += "".join(ready_command(s) for s in ALWAYS_LOADED if s.unit in units)
    if preflight:
        out += (
            f"; echo preflight=$(timeout -k {KILL_AFTER_S} {UNIT_SHOW_TIMEOUT_S}"
            f" systemctl --user is-failed {PREFLIGHT_UNIT} 2>/dev/null || true)"
        )
    if claim:
        out += (
            f"; ( {worker_claim.status_command(CLAIM_TIMEOUT_S, KILL_AFTER_S, include_state=False)} )"
            " 2>/dev/null"
            " | sed 's/^/claim:/'"
        )
    return out


#: Below this many watts a GB10 is at its idle floor: the watchdog's GB10 tier
#: floor, through heartbeat.IDLE_FLOOR_W (#1454). The bands overlap (#1450):
#: the worker idles at up to 12.2 W with a two-node model resident, and a
#: light model decodes at 15.8-17.3 W. The old 10 W line read the 10-14 W of
#: the 2026-09-30 idle window as working power; the 20 W line after it read
#: an Inkling 2 Mini decode as idle (2026-11-21).
IDLE_W = hb.IDLE_FLOOR_W["gb10"]


def _idle(watts: float) -> bool:
    return hb.gpu_is_idle("gb10", watts)


#: At or below this 30-min outlet peak a Spark is idle. Measured 2026-10-22: an
#: idle Spark reads about 45 W, one with a model loaded but no requests peaks at
#: 57-66 W, and one serving trials peaks at 147-197 W.
OUTLET_IDLE_W = 90.0
#: Free space on / below this is critical (operator, 2026-09-24): the weights for
#: the next arm, a worker copy, or a log burst must never be what fills a node.
#: Decimal GB, as `df -B1` counts it.
DISK_CRITICAL_GB = 600
#: Notes older than this are called out: the session that owns them may be stuck.
STALE_NOTES_MIN = 45


@dataclass
class UnitState:
    """One unit's `systemctl --user show` reading. None: not read."""

    load: str | None = None
    active: str | None = None
    sub: str | None = None
    #: InactiveExitTimestamp, unix seconds: when the current activation began.
    since: float | None = None
    #: ActiveEnterTimestamp, unix seconds: when the unit last became active.
    active_since: float | None = None
    #: Automatic restarts since the last manual start.
    restarts: int | None = None
    #: systemd's Result: "success", "start-limit-hit", "exit-code", ...
    result: str | None = None
    #: Short name of the ExecStartPost step that failed (e.g. "lora_check.py"),
    #: when systemd recorded a non-zero exit or kill on an ExecStartPost (#1593).
    failed_post: str | None = None
    #: The readiness read of its server (#1575). None: not read, or garbled.
    ready: Ready | None = None
    #: UnitFileState: "enabled", "disabled", "" when not installed. None:
    #: not read (#1592).
    enabled: str | None = None


@dataclass(frozen=True)
class Ready:
    """One `GET /v1/models` of an always-loaded unit's server (#1575)."""

    #: The HTTP status; 0 when no reply came (curl's 000).
    code: int
    #: curl's time_total, seconds.
    seconds: float
    #: The reply lists the unit's model: the server is the unit's, not a
    #: benchmark server on the same port.
    listed: bool
    #: `GET /health`'s status; 0 when no reply came.
    health: int

    @property
    def answers(self) -> bool:
        """The HTTP server answers and its engine reports healthy. It does
        not prove the engine can generate: no request runs the model."""
        return self.code == 200 and self.listed and self.health == 200

    def failure(self) -> str:
        """Why it does not answer, in a few words."""
        if self.code == 0 and self.seconds >= READY_CURL_S * 0.9:
            return f"no reply in {READY_CURL_S} s"
        if self.code == 0:
            return "no connection"
        if self.code != 200:
            return f"HTTP {self.code}"
        if not self.listed:
            return "it lists another model"
        if self.health == 0:
            return "health check failed (no reply)"
        return f"health check failed (HTTP {self.health})"


def parse_ready(value: str) -> Ready | None:
    """`<code> <seconds> <count> <health>`, strictly; anything else is None
    (unknown)."""
    parts = value.split()
    if len(parts) != 4 or not re.fullmatch(r"\d{3}", parts[0]):
        return None
    if not parts[2].isdigit() or not re.fullmatch(r"\d{3}", parts[3]):
        return None
    try:
        seconds = float(parts[1])
    except ValueError:
        return None
    if not 0 <= seconds < 3600:
        return None
    return Ready(int(parts[0]), seconds, int(parts[2]) > 0, int(parts[3]))


@dataclass
class Node:
    """One node's reading. None means the probe could not read that field."""

    util: float | None = None
    power_w: float | None = None
    temp_c: float | None = None
    mem_gib: float | None = None
    disk_free_gb: float | None = None
    disk_total_gb: float | None = None
    fans: list[float] = field(default_factory=list)
    earlyoom: str | None = None
    nvme_coalescing: int | None = None
    links_up: int | None = None
    links_total: int | None = None
    roce_active: int | None = None
    units: dict[str, UnitState] = field(default_factory=dict)
    #: The node's claim (#1574). None: not read, or not readable (unknown).
    claim: Claim | None = None
    #: `systemctl --user is-failed local-llm-preflight.service` on the head
    #: (#1625). None when not probed or unreadable.
    preflight: str | None = None
    #: The node's own host name (`uname -n`), scrubbed from holder and stop
    #: reason text (#1595).
    hostname: str | None = None
    reachable: bool = True


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def _failed_exec_step(value: str) -> str | None:
    """Short name of a failed `ExecStartPost` entry from `systemctl show`, or None (#1593).

    systemd prints one `{ path=... ; argv[]=... ; ignore_errors=... ; ... ; code=... ; status=... }`
    line per `ExecStartPost=` command. Returns None when the command never ran
    (`code=(null)`), succeeded (`code=exited` with `status=0/...`), or has
    `ignore_errors=yes`.
    """
    inner = value.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1]
    fields: dict[str, str] = {}
    for part in inner.split(" ; "):
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k.strip()] = v.strip()
    if fields.get("ignore_errors") == "yes":
        return None
    code = fields.get("code", "")
    status = fields.get("status", "")
    if not code or code == "(null)":
        return None
    if code == "exited" and (status == "0" or status.startswith("0/")):
        return None
    argv = fields.get("argv[]", "").split()
    for token in reversed(argv):
        if token.endswith((".py", ".sh")):
            return pathlib.Path(token).name
    path = fields.get("path", "")
    if path:
        return pathlib.Path(path).name
    return pathlib.Path(argv[0]).name if argv else "ExecStartPost"


def parse_probe(text: str) -> Node:
    """Parse PROBE's key=value output. Pure; unknown or missing keys stay None.

    `claim:` lines carry the node's claim record; the last one that parses
    strictly (`worker_claim.parse`) is the claim, else it stays None.
    """
    lines = text.splitlines()
    claims = [ln.removeprefix("claim:") for ln in lines if ln.startswith("claim:")]
    kv = dict(
        line.split("=", 1)
        for line in lines
        if "=" in line and line.strip() and not line.startswith("claim:")
    )
    n = Node()
    n.claim = worker_claim.parse("\n".join(claims))
    gpu = kv.get("gpu", "").split(",")
    if len(gpu) == 3:
        n.util, n.power_w, n.temp_c = (_num(g) for g in gpu)
    if (m := _num(kv.get("mem_kib", ""))) is not None:
        n.mem_gib = m / 1048576
    if (d := _num(kv.get("disk_free_b", ""))) is not None:
        n.disk_free_gb = d / 1e9
    if (d := _num(kv.get("disk_total_b", ""))) is not None:
        n.disk_total_gb = d / 1e9
    n.fans = [f for v in kv.get("fans", "").split(",") if (f := _num(v)) is not None]
    n.earlyoom = kv.get("earlyoom") or None
    n.preflight = kv.get("preflight", "").strip() or None
    n.hostname = kv.get("hostname", "").strip() or None
    try:
        n.nvme_coalescing = int(kv.get("nvme_coalescing", ""), 16)
    except ValueError:
        n.nvme_coalescing = None  # no passwordless sudo or nvme-cli: unknown
    for key in ("links_up", "links_total", "roce_active"):
        if (v := _num(kv.get(key, ""))) is not None:
            setattr(n, key, int(v))
    for key, value in kv.items():
        if key.startswith("ready:"):
            unit = key.removeprefix("ready:")
            n.units.setdefault(unit, UnitState()).ready = parse_ready(value)
            continue
        if not key.startswith("unit:") or "." not in key:
            continue
        unit, prop = key.removeprefix("unit:").rsplit(".", 1)
        u = n.units.setdefault(unit, UnitState())
        value = value.strip()
        if prop == "LoadState":
            u.load = value or None
        elif prop == "ActiveState":
            u.active = value or None
        elif prop == "SubState":
            u.sub = value or None
        elif prop == "InactiveExitTimestamp":
            u.since = _num(value.removeprefix("@")) if value else None
        elif prop == "ActiveEnterTimestamp":
            u.active_since = _num(value.removeprefix("@")) if value else None
        elif prop == "NRestarts" and (r := _num(value)) is not None:
            u.restarts = int(r)
        elif prop == "Result":
            u.result = value or None
        elif prop == "UnitFileState":
            u.enabled = value
    # ExecStartPost can appear multiple times per unit (one line per directive),
    # so parse every line directly instead of taking only the last value in kv.
    for line in lines:
        if not line.startswith("unit:") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if not key.endswith(".ExecStartPost"):
            continue
        unit = key.removeprefix("unit:").removesuffix(".ExecStartPost")
        if (step := _failed_exec_step(value)) is not None:
            u = n.units.setdefault(unit, UnitState())
            if u.failed_post is None:
                u.failed_post = step
    return n


def _unit_state(spec: AlwaysLoaded, n: Node) -> UnitState | None:
    """The unit's reading, or None when it could not be read."""
    u = n.units.get(spec.unit)
    if not n.reachable or u is None or u.active is None:
        return None
    return u


def _activating_min(u: UnitState, now: dt.datetime) -> float | None:
    return None if u.since is None else max(0.0, (now.timestamp() - u.since) / 60)


def _restarts(u: UnitState) -> str:
    if not u.restarts:
        return ""
    return f", {u.restarts} restart{'s' if u.restarts != 1 else ''}"


def _active_min(u: UnitState, now: dt.datetime) -> float | None:
    if u.active_since is None:
        return None
    return max(0.0, (now.timestamp() - u.active_since) / 60)


def _ms(seconds: float) -> str:
    if seconds < 0.0005:
        return "<1 ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.1f} s"


ANSWERS, LOADING, NOT_ANSWERING, UNKNOWN = (
    "answers",
    "loading",
    "not answering",
    "unknown",
)


def readiness(
    u: UnitState | None, now: dt.datetime, grace_min: float = READY_GRACE_MIN
) -> str | None:
    """An `active` unit's readiness (#1575, #1593); None for any other unit.

    ANSWERS: /v1/models lists the model and /health reads 200. LOADING: it
    does not answer, and the unit became active `grace_min` or less ago (when
    `grace_min > 0`). NOT_ANSWERING: it does not answer past the grace (or at
    once when `grace_min <= 0`); this one warns. UNKNOWN: no read, a garbled
    one, or no ActiveEnterTimestamp to judge a non-zero grace by.
    """
    if u is None or u.active != "active":
        return None
    if u.ready is None:
        return UNKNOWN
    if u.ready.answers:
        return ANSWERS
    if grace_min <= 0:
        return NOT_ANSWERING
    age = _active_min(u, now)
    if age is None:
        return UNKNOWN
    return LOADING if age <= grace_min else NOT_ANSWERING


def not_answering(
    u: UnitState | None, now: dt.datetime, grace_min: float = READY_GRACE_MIN
) -> bool:
    """Warn-worthy (#1575): `readiness` is NOT_ANSWERING."""
    return readiness(u, now, grace_min) == NOT_ANSWERING


def _unknown_streak(entry: object) -> tuple[int, str] | None:
    """Validate one `readiness_unknown` entry: `(count, since)` or None."""
    if not isinstance(entry, Mapping):
        return None
    count, since = entry.get("count"), entry.get("since")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return None
    if not isinstance(since, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(since)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return count, since


def readiness_unknown_updates(
    state: Mapping[str, object], head: Node, worker: Node, now: dt.datetime
) -> dict[str, dict[str, object]]:
    """Updated per-unit consecutive `readiness == UNKNOWN` streaks (#1588).

    Counts consecutive ticks where an active unit's readiness probe reads
    `UNKNOWN`. Any valid readiness reading (`ANSWERS`, `LOADING`,
    `NOT_ANSWERING`) or non-active unit state resets that unit's count. An
    unread unit (for example an unreachable node) holds its prior streak so a
    transient ssh hiccup neither erases nor inflates it.
    """
    raw_prev = state.get("readiness_unknown")
    prev = raw_prev if isinstance(raw_prev, Mapping) else {}
    nodes = _nodes(head, worker)
    out: dict[str, dict[str, object]] = {}
    for spec in current(head):
        u = _unit_state(spec, nodes[spec.node])
        prior = _unknown_streak(prev.get(spec.unit))
        if u is None:
            if prior is not None:
                out[spec.unit] = {"count": prior[0], "since": prior[1]}
            continue
        if readiness(u, now, spec.ready_grace_min) == UNKNOWN:
            if prior is not None:
                out[spec.unit] = {"count": prior[0] + 1, "since": prior[1]}
            else:
                out[spec.unit] = {
                    "count": 1,
                    "since": now.isoformat(timespec="seconds"),
                }
    return out


def readiness_unknown_alerts(
    state: Mapping[str, object], head: Node, worker: Node, now: dt.datetime
) -> list[str]:
    """Warn when an active unit's readiness probe has read `UNKNOWN` for 1 h
    (6 ticks, or >= 60 min across >= 2 reads) (#1588)."""
    raw = state.get("readiness_unknown")
    if not isinstance(raw, Mapping):
        return []
    nodes = _nodes(head, worker)
    out: list[str] = []
    now_ny = now.astimezone(NEW_YORK).date()
    for spec in current(head):
        u = _unit_state(spec, nodes[spec.node])
        if readiness(u, now, spec.ready_grace_min) != UNKNOWN:
            continue
        streak = _unknown_streak(raw.get(spec.unit))
        if streak is None:
            continue
        count, since = streak
        age_min = hb.minutes_since(since, now)
        if count < READY_UNKNOWN_WARN_TICKS and not (
            count >= 2 and age_min is not None and age_min >= READY_UNKNOWN_WARN_MIN
        ):
            continue
        local = dt.datetime.fromisoformat(since).astimezone(NEW_YORK)
        when = (
            f"{local:%H:%M}"
            if local.date() == now_ny
            else f"{local:%b} {local.day} {local:%H:%M}"
        )
        out.append(
            f"**Readiness probe unknown:** readiness probe for {spec.label}"
            f" has read unknown since {when} ({count} ticks)."
            " Check curl and the unit's arms/probe output on that node (#1588)."
        )
    return out


def _readiness(
    u: UnitState, now: dt.datetime, grace_min: float = READY_GRACE_MIN
) -> str:
    """The readiness part of an active unit's text."""
    state = readiness(u, now, grace_min)
    if state == ANSWERS and u.ready is not None:
        return f", answers in {_ms(u.ready.seconds)}"
    if state == LOADING:
        return f", not answering yet ({_active_min(u, now) or 0:.0f} min)"
    if state == NOT_ANSWERING:
        return ", not answering"
    return ", readiness unknown"


def _quiet(spec: AlwaysLoaded, u: UnitState | None, now: dt.datetime) -> str | None:
    """An active unit that does not answer, in a phrase for the power reason:
    "its rewrite LLM (#1566) is active but may still load (3 min)"."""
    state = readiness(u, now, spec.ready_grace_min)
    if state == LOADING and u is not None:
        age = _active_min(u, now) or 0
        return f"its {spec.name} (#{spec.issue}) is active but may still load ({age:.0f} min)"
    if state == NOT_ANSWERING:
        return f"its {spec.name} (#{spec.issue}) is active but does not answer"
    return None


def unit_text(
    u: UnitState | None, now: dt.datetime, grace_min: float = READY_GRACE_MIN
) -> str:
    """One unit's state in a few words: "active", "failed", "unknown".

    NRestarts counts the automatic restarts since the last manual start, so
    "active, 1 restart" shows a crash the unit recovered from.
    """
    if u is None:
        return "unknown"
    if u.load == "not-found":
        return "not installed"
    if u.active == "activating" and u.sub == "auto-restart":
        return "auto-restart" + _restarts(u)
    if u.active == "activating":
        age = _activating_min(u, now)
        return "activating" + ("" if age is None else f" {age:.0f} min") + _restarts(u)
    if u.active == "active":
        return "active" + _restarts(u) + _readiness(u, now, grace_min)
    return str(u.active)


def _unit_verb(
    u: UnitState | None, now: dt.datetime, grace_min: float = READY_GRACE_MIN
) -> str:
    """unit_text as a predicate: "has failed", "is inactive"."""
    text = unit_text(u, now, grace_min)
    if text == "failed" and u is not None and u.failed_post:
        # #1593: an ExecStartPost step (e.g. A14B's lora_check.py) failed; name
        # it so it does not read as the #1574 claim refusal.
        detail = f" ({u.result})" if u.result else ""
        return f"has failed: ExecStartPost {u.failed_post} failed{detail}"
    if text == "failed" and u is not None and u.result == "start-limit-hit":
        # systemd stopped restarting it: each start failed, often because
        # another holder had the node's claim (#1574).
        return "has failed: start refused (start-limit-hit)"
    if text == "failed":
        return "has failed"
    if text.startswith("auto-restart"):
        return "is in " + text
    return "is " + text


def unit_down(u: UnitState | None, now: dt.datetime) -> bool:
    """Warn-worthy: read, and not active. An `activating` unit warns in
    auto-restart (its server crashed or a start step failed), after an
    automatic restart, or past ACTIVATING_WARN_MIN. An unread unit is
    unknown, never down. An `active` unit never warns, restarts or not."""
    if u is None or u.active == "active":
        return False
    if u.load != "not-found" and u.active == "activating":
        if u.sub == "auto-restart" or u.restarts:
            return True
        age = _activating_min(u, now)
        return age is not None and age > ACTIVATING_WARN_MIN
    return True


def _nodes(head: Node, worker: Node) -> dict[str, Node]:
    return {"head": head, "worker": worker}


#: The longest holder text on the **Units:** line; a phone shows the rest.
HOLDER_MAX = 60
#: A stopped unit stays quiet for this long under another holder's claim.
#: Past it the claim may belong to a run that died, so the heartbeat warns.
QUIET_MAX_H = 24
#: A token that could be an IP address: IPv4 or IPv6. ipaddress decides.
_ADDR = re.compile(r"(?<![\w:.])[0-9A-Fa-f]*[:.][0-9A-Fa-f:.]*(?:%[\w-]+)?(?![\w])")
#: A Claude session id: never published (AGENTS.md).
_SESSION = re.compile(r"session_[A-Za-z0-9_-]+")
#: The batch token `node_claims.held` appends; trimming keeps it.
_BATCH = re.compile(r"\s*(\[batch [0-9a-f]+\])$")


def _addr(m: re.Match[str]) -> str:
    token = m.group(0)
    core = token.rstrip(".:")  # a sentence's full stop is not the address's
    try:
        ipaddress.ip_address(core.split("%")[0])  # an IPv6 zone: fe80::1%eth0
    except ValueError:
        return token
    return "<addr>" + token[len(core) :]


def scrub_holder(text: str, hosts: Iterable[str]) -> str:
    """`text` with no home path, host name, address or session id.

    `hosts` are the node names to remove: each in full and as its first
    label, case-insensitive. A name matches only where no letter, digit,
    `_` or `-` touches it, so a label "node" leaves "two-node" alone.
    """
    text = _SESSION.sub("<session>", worker_claim.scrub(text))
    names = {n for h in hosts if h for n in (h, h.split(".")[0]) if n}
    for name in sorted(names, key=len, reverse=True):  # full names first
        text = re.sub(
            rf"(?<![\w-]){re.escape(name)}(?![\w-])",
            "<host>",
            text,
            flags=re.IGNORECASE,
        )
    return _ADDR.sub(_addr, text)


def _trim(text: str) -> str:
    """`text` cut to HOLDER_MAX characters. A trailing `[batch <hex>]` stays
    whole, so two batches can be told apart; the middle is cut."""
    text = " ".join(text.split())
    if len(text) <= HOLDER_MAX:
        return text
    m = _BATCH.search(text)
    if m is None:
        return text[: HOLDER_MAX - 1].rstrip() + "…"
    token = m.group(1)
    keep = HOLDER_MAX - len(token) - 2
    body = text[: m.start()]
    head = body[:keep]
    if " " in head and body[keep : keep + 1] not in ("", " "):
        head = head.rsplit(" ", 1)[0]  # do not cut a word in two
    return f"{head.rstrip()}… {token}"


def _age(minutes: float) -> str:
    """ "40 min", "3 h 20 min", "26 h"."""
    m = int(minutes)
    if m < 60:
        return f"{m} min"
    h, rest = divmod(m, 60)
    return f"{h} h" if h >= QUIET_MAX_H or not rest else f"{h} h {rest} min"


@dataclass(frozen=True)
class OtherHolder:
    """A claim on a unit's node that is not the unit's own (#1574)."""

    #: Who holds the node, scrubbed and trimmed.
    what: str
    #: Minutes since the claim's `started`.
    age_min: float

    @property
    def too_long(self) -> bool:
        return self.age_min > QUIET_MAX_H * 60

    def phrase(self) -> str:
        return f"node held {_age(self.age_min)} by {self.what}"


def other_holder(spec: AlwaysLoaded, n: Node, now: dt.datetime) -> OtherHolder | None:
    """The holder of `spec`'s node when it is not the unit itself, or None.

    None when the node is free, its lock is stale, foreign or corrupt, the
    claim is the unit's own, the claim could not be read, or its `started`
    is missing or has no offset: the safe answer is the warning.
    """
    claim = n.claim
    if claim is None or claim.state != "held" or not claim.lock:
        return None
    if claim.field("service") == spec.unit:
        return None
    try:
        started = dt.datetime.fromisoformat(claim.field("started"))
    except ValueError:
        return None
    if started.tzinfo is None:
        return None
    what = (
        claim.field("what")
        or claim.field("service")
        or claim.field("agent")
        or "unspecified work"
    )
    hosts = (platform.node(), n.hostname or "", claim.field("hostname"))
    age = max(0.0, (now - started).total_seconds() / 60)
    return OtherHolder(_trim(scrub_holder(what, hosts)), age)


def stopped_for(
    spec: AlwaysLoaded, u: UnitState | None, n: Node, now: dt.datetime
) -> OtherHolder | None:
    """The other holder of a stopped unit's node, or None (#1574).

    A two-node batch stops both units and holds each node's claim while its
    trials run. A unit that is `inactive` while another holder has the node
    is stopped for that holder, and the Units line says so. It is quiet only
    while the claim holds: before the batch claims the nodes, between
    batches and after the last one, the unit warns. A `failed` unit always
    warns: after a power loss the run's claims can outlive the run, and the
    unit's refused starts end in `failed`.
    """
    if u is None or u.load == "not-found" or u.active != "inactive":
        return None
    return other_holder(spec, n, now)


#: The longest stop `--set` takes (#1579): a stop that runs longer needs
#: the operator's word again, and the heartbeat then warns.
STOP_MAX_H = 24
#: The keys of `units_stopped` a caller gives, and nothing else. `--set`
#: stamps `set_at` itself.
STOP_KEYS = frozenset({"units", "reason", "until"})


@dataclass(frozen=True)
class OperatorStop:
    """A stop the operator ordered (#1579): the `units_stopped` state key."""

    units: frozenset[str]
    reason: str
    until: dt.datetime
    #: When `--set` wrote the key.
    set_at: dt.datetime

    def hhmm(self, now: dt.datetime | None = None) -> str:
        """`until` in New York time: "13:00" on `now`'s New York date, else
        with the weekday ("Fri 09:00", #1595)."""
        local = self.until.astimezone(NEW_YORK)
        if now is not None and local.date() != now.astimezone(NEW_YORK).date():
            return local.strftime("%a %H:%M")
        return local.strftime("%H:%M")

    def applies(self, spec: AlwaysLoaded, u: UnitState | None) -> bool:
        """It names the unit, the unit is `inactive` after a clean stop
        (`Result` success), and it has not started since the key was set
        (`InactiveExitTimestamp` at or before `set_at`). A unit that ran
        again and then stopped was not stopped by this order, so it warns.
        A `failed` unit always warns: the operator stopped it, it did not
        fail."""
        return (
            spec.unit in self.units
            and u is not None
            and u.load != "not-found"
            and u.active == "inactive"
            and u.result in (None, "success")
            and (u.since is None or u.since <= self.set_at.timestamp())
        )

    def ended(self, now: dt.datetime) -> bool:
        return now >= self.until


class StopRefused(ValueError):
    """A `units_stopped` value that `--set` refuses (#1579)."""


def _when(value: object, key: str = "until") -> dt.datetime:
    """An ISO 8601 time with a UTC offset, in UTC. A time that cannot be
    held in UTC (year 9999 with a negative offset) is refused too."""
    if not isinstance(value, str):
        raise StopRefused(f"units_stopped.{key} must be an ISO 8601 string")
    try:
        when = dt.datetime.fromisoformat(value)
        if when.tzinfo is None:
            raise StopRefused(f"units_stopped.{key} has no UTC offset: {value!r}")
        return when.astimezone(dt.UTC)
    except (ValueError, OverflowError) as e:
        if isinstance(e, StopRefused):
            raise
        raise StopRefused(f"units_stopped.{key} does not parse: {value!r}") from None


def check_units_stopped(value: object, now: dt.datetime) -> None:
    """Refuse a `units_stopped` value that `--set` must not write (#1579).

    It is an object with exactly `units` (a non-empty list of known unit
    names), `reason` (non-empty text) and `until` (ISO 8601 with an offset,
    in the future, at most STOP_MAX_H ahead). Raises StopRefused (a
    ValueError) with why.
    """
    if not isinstance(value, dict):
        raise StopRefused("units_stopped must be an object or null")
    if "set_at" in value:
        raise StopRefused("units_stopped.set_at is stamped by --set; leave it out")
    if extra := set(value) - STOP_KEYS:
        raise StopRefused(f"units_stopped has an unknown key: {sorted(extra)}")
    units = value.get("units")
    if not isinstance(units, list) or not units:
        raise StopRefused("units_stopped.units must be a non-empty list")
    known = sorted(s.unit for s in ALWAYS_LOADED)
    for unit in units:
        if unit not in known:
            raise StopRefused(f"unknown unit {unit!r}; known: {', '.join(known)}")
    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise StopRefused("units_stopped.reason must be non-empty text")
    until = _when(value.get("until"))
    if until <= now:
        raise StopRefused(f"units_stopped.until must be in the future: {until}")
    if until - now > dt.timedelta(hours=STOP_MAX_H):
        raise StopRefused(
            f"units_stopped.until must be at most {STOP_MAX_H} h ahead: {until}"
        )


def operator_stop(state: Mapping[str, object], now: dt.datetime) -> OperatorStop | None:
    """The state's `units_stopped`, or None when it is unset or malformed.

    `cluster_heartbeat.py --set` checks the value and stamps `set_at`. Any
    other writer (a hand edit, `heartbeat.py --set`) is not checked, so the
    key is also malformed without `set_at`, or when `until` is more than
    STOP_MAX_H after `set_at` or after now. Malformed gives the warnings,
    the safe answer."""
    value = state.get("units_stopped")
    if not isinstance(value, dict):
        return None
    units, reason = value.get("units"), value.get("reason")
    if not isinstance(units, list) or not isinstance(reason, str) or not reason.strip():
        return None
    try:
        until = _when(value.get("until"))
        set_at = _when(value.get("set_at"), "set_at")
    except StopRefused:
        return None
    longest = dt.timedelta(hours=STOP_MAX_H)
    if until - set_at > longest or until - now > longest:
        return None
    return OperatorStop(frozenset(str(u) for u in units), reason, until, set_at)


def _node_hosts(head: Node, worker: Node) -> tuple[str, ...]:
    """Every known host name for both nodes, for scrubbing reason text (#1595)."""
    hosts = [platform.node()]
    for n in (head, worker):
        if n.hostname:
            hosts.append(n.hostname)
        if n.claim is not None and (h := n.claim.field("hostname")):
            hosts.append(h)
    return tuple(hosts)


def _stop_text(stop: OperatorStop, head: Node, worker: Node) -> str:
    return _trim(scrub_holder(stop.reason, _node_hosts(head, worker)))


def _stop_over_specs(
    stop: OperatorStop | None, head: Node, worker: Node
) -> tuple[AlwaysLoaded, ...]:
    """The named units whose recovery ends `stop`, or () while it holds.

    Returns () when `enabled_video(head)` is None and `stop` names a video
    unit (#1595): an unread video unit must not be skipped by `current`'s
    fallback.
    """
    if stop is None:
        return ()
    if enabled_video(head) is None and any(s.unit in stop.units for s in VIDEO_SPECS):
        return ()
    nodes = _nodes(head, worker)
    named = tuple(
        s
        for s in current(head)
        if s.unit in stop.units and off(s, nodes[s.node]) is None
    )
    if not named:
        return ()
    for spec in named:
        u = _unit_state(spec, nodes[spec.node])
        if u is None or u.active != "active" or u.active_since is None:
            return ()
        if u.active_since <= stop.set_at.timestamp():
            return ()
    return named


def stop_over(stop: OperatorStop | None, head: Node, worker: Node) -> bool:
    """True when every unit the stop names, of those the heartbeat reports
    (`current`), was read `active` and became active after the key was set
    (`ActiveEnterTimestamp` after `set_at`): the operator's stop is over. A
    key set while the units still run is not dropped at once. A named video
    unit that is not the head's enabled one (#1592), or a unit that is `off`
    (#1620), does not count. Returns False when `enabled_video(head)` is
    None and a named unit is a video unit (#1595).
    """
    return bool(_stop_over_specs(stop, head, worker))


def units_line(
    head: Node,
    worker: Node,
    now: dt.datetime,
    rewrites: RewriteShare | None = None,
    stop: OperatorStop | None = None,
) -> str:
    """The **Units:** line: each always-loaded unit's state, and the
    make_clip rewrites of the window when there are any. A unit the
    operator stopped (`stop`, #1579) says so; this text takes precedence
    over the other holder's claim (#1574)."""
    nodes = _nodes(head, worker)
    parts: list[str] = []
    #: Off units, one entry per node and state: "head FastWan (#1559) and
    #: A14B (#1592) off (disabled)". The key's index in `parts`, and names.
    offs: dict[tuple[str, str], tuple[int, list[str]]] = {}
    for spec in current(head):
        n = nodes[spec.node]
        u = _unit_state(spec, n)
        text = unit_text(u, now, spec.ready_grace_min)
        if (state := off(spec, n)) is not None:
            key = (spec.node, state)
            if key not in offs:
                offs[key] = (len(parts), [])
                parts.append("")
            offs[key][1].append(f"{spec.name} (#{spec.issue})")
            continue
        if stop is not None and stop.applies(spec, u):
            if stop.ended(now):
                parts.append(
                    f"{spec.label} **{text}** (operator stop ended {stop.hhmm(now)})"
                )
            else:
                parts.append(
                    f"{spec.label} stopped by the operator:"
                    f" {_stop_text(stop, head, worker)}, until {stop.hhmm(now)}"
                )
            continue
        if (held := stopped_for(spec, u, n, now)) is not None:
            text = "**stopped**" if held.too_long else "stopped"
            parts.append(f"{spec.label} {text} ({held.phrase()})")
            continue
        down = unit_down(u, now)
        bold = down or not_answering(u, now, spec.ready_grace_min)
        part = f"{spec.label} " + (f"**{text}**" if bold else text)
        if down and (other := other_holder(spec, n, now)) is not None:
            part += f" ({other.phrase()})"
        parts.append(part)
    for (node, state), (i, names) in offs.items():
        parts[i] = f"{node} {' and '.join(names)} off ({state})"
    line = "**Units:** " + " · ".join(parts)
    if rewrites is not None and rewrites.attempts:
        line += (
            f"; rewrites in {REWRITE_WINDOW_H} h: {rewrites.ok} ok,"
            f" {rewrites.failed} failed"
        )
    return line + "."


def unit_alerts(
    head: Node, worker: Node, now: dt.datetime, stop: OperatorStop | None = None
) -> list[str]:
    """One warning per always-loaded unit that is down (`unit_down`). A
    unit that is `off` (not enabled) never warns (#1620).

    An `inactive` unit the operator stopped (`stop`, #1579) does not warn
    until the stop's `until`; past it, a short warning asks to start the
    unit or extend the stop. This comes before the claim rule below.

    A unit stopped while another holder has its node (`stopped_for`, #1574)
    does not warn for QUIET_MAX_H; past that it warns that the claim may
    belong to a run that died. A failed unit names the other holder, the
    likely reason its start was refused."""
    nodes = _nodes(head, worker)
    out = video_alerts(head)
    for spec in current(head):
        n = nodes[spec.node]
        u = _unit_state(spec, n)
        if (
            u is not None
            and u.ready is not None
            and not_answering(u, now, spec.ready_grace_min)
        ):
            age = _active_min(u, now)
            where = target(spec)
            port = "" if where is None else f" on :{where[0]}"
            out.append(
                f"**Unit not answering:** {spec.label} is active"
                f" {_age(age or 0.0)}, but its server{port} does not"
                f" answer ({u.ready.failure()}): {spec.down_effect}. Read its"
                " journal; restart it only on the operator's word"
                " (scripts/videogen/README.md)."
            )
            continue
        if not unit_down(u, now) or off(spec, n) is not None:
            continue
        if stop is not None and stop.applies(spec, u):
            if stop.ended(now):
                out.append(
                    f"**Operator stop ended:** the operator stop for {spec.label}"
                    f" ended at {stop.hhmm(now)}; start it again or extend the stop."
                )
            continue
        if (held := stopped_for(spec, u, n, now)) is not None:
            if held.too_long:
                out.append(
                    f"**Unit stopped {_age(held.age_min)}:** {spec.label};"
                    f" {held.what} still holds the node. Check that the run"
                    " is alive."
                )
            continue
        other = other_holder(spec, n, now)
        why = "" if other is None else f" ({other.phrase()})"
        out.append(
            f"**Unit down:** {spec.label} {_unit_verb(u, now, spec.ready_grace_min)}{why}:"
            f" {spec.down_effect}. Read its journal; start it only on the"
            " operator's word (scripts/videogen/README.md)."
        )
    return out


def serves(head: Node, worker: Node, now: dt.datetime | None = None) -> dict[str, str]:
    """What each node serves for good: its active always-loaded units whose
    server answers or whose readiness is unknown. One that is loading or
    does not answer (#1575) is in `not_serving` instead."""
    now = now or dt.datetime.now().astimezone()
    nodes = _nodes(head, worker)
    out: dict[str, list[str]] = {}
    for spec in current(head):
        u = _unit_state(spec, nodes[spec.node])
        if u is not None and u.active == "active" and _quiet(spec, u, now) is None:
            out.setdefault(spec.node, []).append(spec.what)
    return {k: " and ".join(v) for k, v in out.items()}


def quiet_units(head: Node, worker: Node, now: dt.datetime) -> dict[str, str]:
    """Each node's active units that load or do not answer (#1575)."""
    nodes = _nodes(head, worker)
    out: dict[str, list[str]] = {}
    for spec in current(head):
        if (q := _quiet(spec, _unit_state(spec, nodes[spec.node]), now)) is not None:
            out.setdefault(spec.node, []).append(q)
    return {k: " and ".join(v) for k, v in out.items()}


def not_serving(head: Node, worker: Node, now: dt.datetime) -> dict[str, str]:
    """Each node's always-loaded units that were read and are not active,
    as "its rewrite LLM (#1566) has failed", and its active units that load
    or do not answer (#1575). An unread unit, and an `off` one (#1620), is
    left out."""
    nodes = _nodes(head, worker)
    out: dict[str, list[str]] = {}
    for spec in current(head):
        u = _unit_state(spec, nodes[spec.node])
        if off(spec, nodes[spec.node]) is not None:
            continue
        if u is not None and u.active != "active":
            out.setdefault(spec.node, []).append(
                f"its {spec.name} (#{spec.issue}) {_unit_verb(u, now, spec.ready_grace_min)}"
            )
        elif (q := _quiet(spec, u, now)) is not None:
            out.setdefault(spec.node, []).append(q)
    return {k: " and ".join(v) for k, v in out.items()}


# -- make_clip's rewrite failures (#1569) --------------------------------------

#: The clips log make_clip.py writes by default; one row per call.
CLIPS_LOG = clip_log.CLIPS_DIR / clip_log.LOG_NAME
#: The window of clips.jsonl rows the Units line counts, and the oldest row
#: the warning reads. Clips come a few to a few dozen a day (7 rows on
#: 2026-11-28).
REWRITE_WINDOW_H = 24
#: The warning reads only the last this-many attempts in the window ...
REWRITE_RECENT = 6
#: ... and warns when the latest one failed and at least this many of them
#: did. The latest attempt makes the warning recent: one good rewrite clears
#: it, so failures during a model load after a reboot do not keep it up for
#: a day. Two failures, not one: a healthy server fails now and then on a
#: rewrite over the token cap.
REWRITE_RECENT_FAILS = 2
#: The warning's time of day is New York time (AGENTS.md).
NEW_YORK = zoneinfo.ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Attempt:
    """One attempted rewrite: a row with `rewrite_outcome` ok or failed."""

    time: dt.datetime
    ok: bool
    #: clip_log.reason_code of a failure; "" for an ok row.
    code: str = ""


@dataclass
class RewriteShare:
    """The attempted rewrites in the window. Rows with `rewrite_outcome`
    "off" (no rewrite asked), null (the call stopped before it) or absent
    (rows from before #1566) are not attempts, so they neither fail nor
    count."""

    ok: int = 0
    failed: int = 0
    #: The last REWRITE_RECENT attempts, oldest first.
    recent: list[Attempt] = field(default_factory=list)

    @property
    def attempts(self) -> int:
        return self.ok + self.failed


def read_rewrite_share(
    path: pathlib.Path, now: dt.datetime, window_h: float = REWRITE_WINDOW_H
) -> RewriteShare | None:
    """The rewrites in `path`'s rows of the last `window_h` hours, or None
    when the log is missing or unreadable. A bad row, or a `time` with no
    offset, is skipped."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    start = now - dt.timedelta(hours=window_h)
    attempts: list[Attempt] = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
            t = dt.datetime.fromisoformat(row["time"])
        except (ValueError, KeyError, TypeError):
            continue
        if not isinstance(row, dict) or t.tzinfo is None or not start <= t <= now:
            continue
        outcome = row.get("rewrite_outcome")
        if outcome == clip_log.REWRITE_OK:
            attempts.append(Attempt(t, True))
        elif outcome == clip_log.REWRITE_FAILED:
            code = clip_log.reason_code(row.get("rewrite_reason"))
            attempts.append(Attempt(t, False, code))
    attempts.sort(key=lambda a: a.time)
    ok = sum(a.ok for a in attempts)
    return RewriteShare(ok, len(attempts) - ok, attempts[-REWRITE_RECENT:])


def rewrite_alert(share: RewriteShare | None) -> str | None:
    """A warning when the latest attempt failed and at least
    REWRITE_RECENT_FAILS of the last REWRITE_RECENT did; else None."""
    if share is None or not share.recent or share.recent[-1].ok:
        return None
    fails = [a for a in share.recent if not a.ok]
    if len(fails) < REWRITE_RECENT_FAILS:
        return None
    codes = Counter(a.code for a in fails)
    why = ", ".join(f"{code} {n}" for code, n in codes.most_common())
    at = share.recent[-1].time.astimezone(NEW_YORK).strftime("%H:%M")
    return (
        f"**Rewrites failing:** the last make_clip rewrite failed at {at}, and"
        f" {len(fails)} of the last {len(share.recent)} failed ({why}); those"
        " clips used the raw prompt. Check the worker's rewrite unit and the"
        " fabric link (`rewrite_reason` in clips.jsonl)."
    )


def preflight_alert(head: Node) -> str | None:
    """A warning when the head's daily preflight service failed (#1625)."""
    if head.reachable and head.preflight == "failed":
        return (
            f"**Daily preflight failed:** {PREFLIGHT_UNIT} is failed on the"
            " head (stale recipe, image, or client). Check"
            f" `journalctl --user -u {PREFLIGHT_UNIT} -n 40` (#1625)."
        )
    return None


def parse_rtt(ping_output: str) -> float | None:
    """Average RTT in ms from `ping -q` output, or None if no reply."""
    m = re.search(r"= [\d.]+/([\d.]+)/", ping_output)
    return float(m.group(1)) if m else None


def parse_occupant(machine_state_output: str) -> str | None:
    """The phrase after "Currently on GPU:" in machine_state.py's log."""
    m = re.search(r"Currently on GPU: (.+)", machine_state_output)
    return m.group(1).strip() if m else None


def _f(v: float | None, fmt: str) -> str:
    return "n/a" if v is None else fmt.format(v)


def node_header(name: str, n: Node) -> str:
    """Power, temperature, fan and memory for one node. No utilization: it
    reads 96% while a model loads and 0% mid-trial (operator, 2026-09-30)."""
    if not n.reachable:
        return f"**{name}** UNREACHABLE"
    return (
        f"**{name}** {_f(n.power_w, '{:.0f}')} W, {_f(n.temp_c, '{:.0f}')} °C,"
        f" fans {hb.format_rpm(n.fans)},"
        f" {_f(n.mem_gib, '{:.1f}')} GiB avail"
    )


def node_disk(name: str, n: Node) -> str:
    if not n.reachable:
        return f"{name} n/a"
    pct = (
        ""
        if not n.disk_free_gb or not n.disk_total_gb
        else f" ({100 * n.disk_free_gb / n.disk_total_gb:.0f}% free)"
    )
    return f"{name} {_f(n.disk_free_gb, '{:,.0f}')} GB{pct}" + (
        " **(CRITICAL)**" if disk_critical(n) else ""
    )


def disk_critical(n: Node) -> bool:
    return n.disk_free_gb is not None and n.disk_free_gb < DISK_CRITICAL_GB


def power_reason(
    head: Node,
    worker: Node,
    occupant: str,
    single_node: str | None = None,
    now: dt.datetime | None = None,
) -> str:
    """Why the GPU power reads what it does. A reading without its reason is
    unreadable a day later (opener §3a), and an asymmetric pair is a finding.

    `single_node` ("head" or "worker", from the state file) names the one node
    a single-Spark task runs on. Then the other node at the idle floor is the
    design, not a finding: the S4 refresh and #1208 each raised "Asymmetric"
    every half hour for a split that did not exist (operator, 2026-10-23).

    A node at the idle floor that runs an always-loaded unit is not idle by
    design: it serves that unit's model between requests (#1569). A node
    whose unit was read and is not active is idle because of that state.
    `now` dates an `activating` unit; it defaults to the clock.
    """
    now = now or dt.datetime.now().astimezone()
    idle = occupant.lower().startswith("idle")
    serving = serves(head, worker, now)
    quiet = quiet_units(head, worker, now)
    lost = [name for name, n in (("head", head), ("worker", worker)) if not n.reachable]
    if lost:
        # Half a cluster is not evidence about the whole. Say what was seen,
        # and never "Both GPUs ..." on one reading (review of b7a366b).
        seen = [
            f"{name} reads {_f(n.power_w, '{:.0f}')} W"
            for name, n in (("head", head), ("worker", worker))
            if n.reachable
        ]
        return (
            f"The {' and the '.join(lost)} {'is' if len(lost) == 1 else 'are'}"
            " unreachable"
            + (f"; the {', '.join(seen)}" if seen else "")
            + ". The pair's GPU state is unknown."
        )
    powers = [head.power_w, worker.power_w]
    read = [p for p in powers if p is not None]
    if len(read) != len(powers):
        return "GPU power could not be read on every node."
    low = [_idle(p) for p in read]
    if all(low):
        if idle and quiet:
            bits = [f"the {k} serves {v}" for k, v in serving.items()] + [
                f"on the {k}, {v}" for k, v in quiet.items()
            ]
            return "Both GPUs read the idle floor; " + "; ".join(bits) + "."
        if idle and len(serving) == 2:
            return (
                f"Both GPUs read the idle floor; the head serves {serving['head']}"
                f" and the worker serves {serving['worker']}; both are idle"
                " between requests."
            )
        if idle and serving:
            [(name, what)] = serving.items()
            return (
                f"Both GPUs read the idle floor; the {name} serves {what} and is"
                " idle between requests."
            )
        if idle:
            return "Both GPUs read the idle floor: no model is loaded."
        return (
            "Both GPUs read near idle with a model resident: loading (disk-bound)"
            " or between requests."
        )
    if any(low):
        working = "head" if not low[0] else "worker"
        other = "worker" if working == "head" else "head"
        if single_node == working:
            if other in serving:
                return (
                    f"Single-Spark task on the {working}: the {other} serves"
                    f" {serving[other]} and is idle between requests."
                )
            down = not_serving(head, worker, now).get(other)
            if down:
                return (
                    f"Single-Spark task on the {working}: the {other} is idle: {down}."
                )
            return f"Single-Spark task on the {working}: the {other} is idle by design."
        if working in quiet:
            # A unit that loads its model draws power with no request.
            return (
                f"The {working} draws working power; {quiet[working]};"
                f" the {other} is at the idle floor."
            )
        if working in serving:
            # An always-loaded server on the working node: a request or a
            # load, not a split gone wrong.
            return (
                f"The {working} serves {serving[working]} (a request or a load);"
                f" the {other} is at the idle floor."
            )
        return (
            "**Asymmetric:** one GPU is working and the other is at the idle floor."
            " The split is not doing what it should, unless this sample fell between kernels."
            " (A task on one Spark: set `single_node` in the state.)"
        )
    return "Both GPUs are drawing working power."


def single_node(
    state: Mapping[str, object], hold: service_claim.Hold | None
) -> str | None:
    """The state's `single_node`; else "head" while a systemd service holds
    the head (#1559). The always-loaded FastWan server makes a clip on the
    head alone, and without this every clip read "Asymmetric". This script
    reads the head locally (`read_node(None)`), so a service claim in this
    machine's lock is the head's."""
    given = state.get("single_node")
    if isinstance(given, str) and given:
        return given
    return "head" if hold is not None else None


def gpus_idle(head: Node, worker: Node) -> bool | None:
    """Both GPUs at the idle floor; None unless both nodes gave a power read.

    An unreachable node is unknown, not idle: dropping it judged the pair on
    the head alone and started the idle clock on half an observation.
    """
    if not (head.reachable and worker.reachable):
        return None
    powers = [head.power_w, worker.power_w]
    read = [p for p in powers if p is not None]
    if len(read) != len(powers):
        return None
    return all(_idle(p) for p in read)


def pair_idle(
    outlet: Mapping[str, float | None], head: Node, worker: Node
) -> bool | None:
    """The pair is idle: from the outlets' 30-min peaks where both plugs read,
    else from GPU power (`gpus_idle`).

    Operator, 2026-10-22: outlet power is the idleness signal. GPU watts read
    the idle floor between requests, and a one-Spark run leaves the other GPU
    at the floor by design, so the GPU check called a working pair idle.
    """
    peaks = [outlet.get("wall_peak_w"), outlet.get("worker_wall_peak_w")]
    if all(p is not None for p in peaks):
        return all(p <= OUTLET_IDLE_W for p in peaks if p is not None)
    return gpus_idle(head, worker)


#: A sample older than this gets its age and time on the inlet line. Home
#: Assistant records the sensor only on change, so an old sample can be a
#: steady room or a dead sensor; the line cannot tell which (#1616).
INLET_STALE = dt.timedelta(minutes=30)
#: A sample older than this is flagged "possibly stale". Over 30 days to
#: 2026-12-02 (8,906 points) the longest steady stretch was 4.68 h: seven
#: went over 2 h, one over 4 h, none over 6 h.
INLET_SUSPECT = dt.timedelta(hours=6)


def inlet_line(
    ambient_f: float | None,
    head: Node,
    worker: Node,
    at: dt.datetime | None = None,
    now: dt.datetime | None = None,
) -> str:
    """The inlet air's temperature and each GPU's rise over it. A GPU at 80 °C
    means something different with 20 °C air than with 30 °C air (operator,
    2026-10-03: the PWS indoor sensor sits at the front of the DGX, "presumably
    the inlet"). `at` is the time of the sample; when it is older than
    INLET_STALE at `now`, the line gives its age and New York time, with the
    date when it is not today's; past INLET_SUSPECT it adds "possibly
    stale"."""
    if ambient_f is None:
        return "**inlet** n/a (the PWS indoor sensor gave no reading in 24 h)"
    c = (ambient_f - 32) * 5 / 9
    rise = [
        "n/a" if n.temp_c is None else f"{n.temp_c - c:+.0f}" for n in (head, worker)
    ]
    since = ""
    if at is not None and now is not None and now - at > INLET_STALE:
        local = at.astimezone(NEW_YORK)
        when = f"{local:%H:%M}"
        if local.date() != now.astimezone(NEW_YORK).date():
            when = f"{local:%b} {local.day} {when}"
        age = _age((now - at).total_seconds() / 60)
        since = f", unchanged for {age} (since {when})"
        if now - at > INLET_SUSPECT:
            since += ", possibly stale"
    return (
        f"**inlet** {ambient_f:.1f} °F ({c:.1f} °C){since};"
        f" GPUs {' / '.join(rise)} °C over it"
    )


def _pair(head: Node, worker: Node) -> tuple[tuple[str, Node], ...]:
    return (("head", head), ("worker", worker))


def earlyoom_flag(head: Node, worker: Node) -> str | None:
    """The compact form's flag for earlyoom not active on a reachable node.
    The long form says it on its **Safety:** line."""
    down = [
        f"{name} {n.earlyoom or 'unknown'}"
        for name, n in _pair(head, worker)
        if n.reachable and n.earlyoom != "active"
    ]
    if not down:
        return None
    return f"**earlyoom down:** {', '.join(down)}. Fix it before the next launch."


def nvme_flag(head: Node, worker: Node) -> str | None:
    on = [
        f"{name} ({n.nvme_coalescing:#x})"
        for name, n in _pair(head, worker)
        if n.reachable and n.nvme_coalescing
    ]
    if not on:
        return None
    return (
        f"**NVMe coalescing ON:** {' and '.join(on)}. It should read 0: re-mask"
        " the service (docs/dgx-spark-nvme-coalescing.md, #884)."
    )


def disk_critical_flag(head: Node, worker: Node) -> str | None:
    low = [name for name, n in _pair(head, worker) if disk_critical(n)]
    if not low:
        return None
    return (
        f"**Disk critical:** {' and '.join(low)} below {DISK_CRITICAL_GB} GB free."
        " No download or copy until space is freed (#697)."
    )


def cluster_alerts(
    now: dt.datetime,
    head: Node,
    worker: Node,
    outlet: Mapping[str, float | None],
    state: dict[str, Any],
    log_age_min: float | None,
    rewrites: RewriteShare | None,
    stop: OperatorStop | None,
) -> list[str]:
    """The ⚠ lines of the long form. The compact form shows each of them too."""
    return (
        hb.flags(
            state,
            now,
            gpu_idle=pair_idle(outlet, head, worker),
            log_age_min=log_age_min,
            stale_min=STALE_NOTES_MIN,
        )
        + unit_alerts(head, worker, now, stop)
        + readiness_unknown_alerts(state, head, worker, now)
        + [a for a in [rewrite_alert(rewrites), preflight_alert(head)] if a]
    )


#: The fabric RTT contract (opener §10, step 2b): ms.
RTT_MAX_MS = 2.0


def sensor_flags(
    now: dt.datetime,
    head: Node,
    worker: Node,
    rtt_ms: float | None,
    occupant: str,
    state: dict[str, Any],
    ambient_f: float | None,
    ambient_at: dt.datetime | None,
) -> list[str]:
    """What the long form's sensor lines show as a fault, as compact flags:
    an unreachable node, a link down or slow, an asymmetric pair, and a
    silent or possibly stale inlet sensor. The compact form drops those
    lines (operator, 2026-12-12), so a fault in them must not drop too."""
    out = [
        f"**Node unreachable:** the {name}'s probe failed; its sensors, disk"
        " and units are unknown."
        for name, n in _pair(head, worker)
        if not n.reachable
    ]
    down = []
    for name, n in _pair(head, worker):
        total = n.links_total or len(FABRIC_IFACES)
        if not n.reachable:
            continue
        if n.links_up is not None and n.links_up < total:
            down.append(f"{name} {n.links_up}/{total} up")
        if n.roce_active is not None and n.roce_active < total:
            down.append(f"{name} RoCE {n.roce_active}/{total} ACTIVE")
    if head.reachable and worker.reachable and rtt_ms is None:
        down.append("no fabric ping reply")
    if down:
        out.append(f"**Link down:** {', '.join(down)}.")
    elif rtt_ms is not None and rtt_ms > RTT_MAX_MS:
        out.append(
            f"**Link slow:** fabric RTT {rtt_ms:.2f} ms, over the"
            f" {RTT_MAX_MS:.0f} ms contract. Take a 30-ping sample."
        )
    reason = power_reason(head, worker, occupant, state.get("single_node"), now)
    if reason.startswith("**Asymmetric:**"):
        out.append(reason)
    line = inlet_line(ambient_f, head, worker, ambient_at, now)
    if ambient_f is None or "possibly stale" in line:
        out.append(
            "**Inlet sensor:** " + line.removeprefix("**inlet** ").split(";")[0] + "."
        )
    return out


def in_use(n: Node, peak_w: float | None) -> bool | None:
    """The node works: its outlet 30-min peak above OUTLET_IDLE_W where its
    plug reads (operator, 2026-10-22), else its GPU watts at or above the
    idle floor. None when unreachable or not read."""
    if not n.reachable:
        return None
    if peak_w is not None:
        return peak_w > OUTLET_IDLE_W
    return None if n.power_w is None else not _idle(n.power_w)


def node_load(name: str, n: Node, peak_w: float | None) -> str:
    """'head in use (136 W 30-min peak)', or '... (GPU 5 W)' with no plug."""
    if not n.reachable:
        return f"{name} unreachable"
    working = in_use(n, peak_w)
    if working is None:
        return f"{name} n/a"
    word = "in use" if working else "idle"
    if peak_w is not None:
        return f"{name} {word} ({peak_w:.0f} W 30-min peak)"
    return f"{name} {word} (GPU {n.power_w:.0f} W)"


def load_line(
    head: Node,
    worker: Node,
    outlet: Mapping[str, float | None],
    state: Mapping[str, Any] | None = None,
) -> str:
    """The compact **Load:** field: each node idle or in use. It names a
    single-Spark task only when the task is busy and its node is the one in
    use."""
    peaks = {
        "head": outlet.get("wall_peak_w"),
        "worker": outlet.get("worker_wall_peak_w"),
    }
    nodes = _nodes(head, worker)
    line = " · ".join(node_load(k, nodes[k], peaks[k]) for k in ("head", "worker"))
    state = state or {}
    single = state.get("single_node")
    if (
        hb.is_busy(dict(state))
        and single in nodes
        and in_use(nodes[str(single)], peaks[str(single)])
    ):
        line += f" (single-Spark task on the {single})"
    return line


def compact_disk(name: str, n: Node) -> str:
    """Free GB; the percentage only under DISK_CRITICAL_GB (2026-12-12)."""
    if not n.reachable or n.disk_free_gb is None:
        return f"{name} n/a"
    pct = (
        f" ({100 * n.disk_free_gb / n.disk_total_gb:.0f}% free)"
        if disk_critical(n) and n.disk_total_gb
        else ""
    )
    return f"{name} {n.disk_free_gb:,.0f} GB{pct}"


def render_compact(
    now: dt.datetime,
    head: Node,
    worker: Node,
    rtt_ms: float | None,
    outlet: dict[str, float | None],
    occupant: str,
    state: dict[str, Any],
    serving: str | None = None,
    prs: str = "n/a",
    log_age_min: float | None = None,
    ambient_f: float | None = None,
    rewrites: RewriteShare | None = None,
    ambient_at: dt.datetime | None = None,
    pr_alerts: Sequence[str] = (),
) -> str:
    """The compact body of `--dry-run` (operator, 2026-12-12). Pure. It takes
    `render`'s arguments; it shows no serving metrics and lists no PRs, but
    `pr_alerts` (heartbeat.pr_flags) flags a PR that needs work.

    Every ⚠ of the long form, and every warning on its Safety, NVMe and
    disk lines, is a flag here, and so is each fault the long form shows only
    in its sensor lines (`sensor_flags`)."""
    stop = operator_stop(state, now)
    alerts = cluster_alerts(
        now, head, worker, outlet, state, log_age_min, rewrites, stop
    )
    alerts += [
        a
        for a in (
            earlyoom_flag(head, worker),
            nvme_flag(head, worker),
            disk_critical_flag(head, worker),
        )
        if a
    ]
    alerts += sensor_flags(
        now, head, worker, rtt_ms, occupant, state, ambient_f, ambient_at
    )
    alerts += list(pr_alerts)
    return hb.render_compact(
        now,
        "DGX cluster",
        state,
        load=load_line(head, worker, outlet, state),
        disk=" · ".join(compact_disk(n, x) for n, x in _pair(head, worker)),
        alerts=alerts,
    )


def render(
    now: dt.datetime,
    head: Node,
    worker: Node,
    rtt_ms: float | None,
    outlet: dict[str, float | None],
    occupant: str,
    state: dict[str, Any],
    serving: str | None,
    prs: str = "n/a",
    log_age_min: float | None = None,
    ambient_f: float | None = None,
    rewrites: RewriteShare | None = None,
    ambient_at: dt.datetime | None = None,
) -> str:
    """The long heartbeat body (`--full`), in the operator's field order. Pure."""
    hw, ww = outlet.get("wall_w"), outlet.get("worker_wall_w")
    pair = None if hw is None or ww is None else hw + ww
    ups = [n.links_up for n in (head, worker)]
    roce = [n.roce_active for n in (head, worker)]
    total = head.links_total or worker.links_total or len(FABRIC_IFACES)
    sensors = [
        f"{node_header('head', head)} · {node_header('worker', worker)}",
        (
            f"**outlet** {_f(hw, '{:.0f}')} W + {_f(ww, '{:.0f}')} W ="
            f" {_f(pair, '{:.0f}')} W pair (30-min peaks"
            f" {_f(outlet.get('wall_peak_w'), '{:.0f}')} /"
            f" {_f(outlet.get('worker_wall_peak_w'), '{:.0f}')} W)"
        ),
        (
            f"**link** {'/'.join(_f(u, '{}') for u in ups)} of {total} up"
            f" (head/worker), RoCE {'/'.join(_f(r, '{}') for r in roce)} ACTIVE,"
            f" RTT {_f(rtt_ms, '{:.2f}')} ms"
        ),
        inlet_line(ambient_f, head, worker, ambient_at, now),
        power_reason(head, worker, occupant, state.get("single_node"), now),
    ]
    extra = []
    if serving:
        extra.append(f"**Serving:** {serving}.")
    stop = operator_stop(state, now)
    extra.append(units_line(head, worker, now, rewrites, stop))
    eo = [
        f"{name} {n.earlyoom or 'unknown'}" if n.reachable else f"{name} unreachable"
        for name, n in (("head", head), ("worker", worker))
    ]
    down = any(n.reachable and n.earlyoom != "active" for n in (head, worker))
    extra.append(
        f"**Safety:** earlyoom: {', '.join(eo)}"
        + (" — **DOWN, fix before the next launch**." if down else ".")
    )
    extra += [
        a for a in (nvme_flag(head, worker), disk_critical_flag(head, worker)) if a
    ]
    body = hb.render(
        now,
        "DGX cluster",
        state,
        sensors=sensors,
        disk=" · ".join(node_disk(n, x) for n, x in _pair(head, worker)),
        prs=prs,
        alerts=cluster_alerts(
            now, head, worker, outlet, state, log_age_min, rewrites, stop
        ),
        extra=extra,
        on_gpu=occupant,
    )
    return body


def _run(cmd: Sequence[str], timeout: int = 60) -> str:
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("%s failed: %s", cmd[0], e)
        return ""
    return p.stdout + p.stderr


def read_node(
    peer: str | None,
    units: Sequence[str] = (),
    claim: bool = False,
    preflight: bool = False,
) -> Node:
    """Probe the head (`peer` None) or the worker over ssh, with the state of
    `units` on that node, its claim record when `claim`, and the daily
    preflight unit's `is-failed` state when `preflight`. An ssh failure gives
    an unreachable node."""
    cmd = probe(units, claim, preflight)
    if peer is None:
        return parse_probe(_run(["bash", "-c", cmd]))
    out = _run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", peer, cmd])
    node = parse_probe(out)
    node.reachable = node.power_w is not None or node.mem_gib is not None
    return node


read_state = hb.read_state
write_state = hb.write_state
minutes_since = hb.minutes_since


def gather(
    peer: str,
    rtt_target: str,
    state: dict[str, Any],
    dry_run: bool = False,
    full: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Read both nodes; return the body (compact unless `full`) and the
    bookkeeping to record. The bookkeeping is the same for both forms."""
    import dgx_metrics  # gcx transport; imported here so tests need no token

    now = dt.datetime.now().astimezone()
    head = read_node(None, units_on("head"), claim=True, preflight=True)
    worker = read_node(peer, units_on("worker"), claim=True)
    rtt = parse_rtt(_run(["ping", "-c5", "-q", "-W2", rtt_target]))
    try:
        outlet = dgx_metrics.wall_power("30m")
    except Exception as e:  # noqa: BLE001 -- a missing plug must not stop the post
        logger.warning("outlet read failed: %s", e)
        outlet = {}
    try:
        inlet = dgx_metrics.inlet_air()
    except Exception as e:  # noqa: BLE001 -- a silent sensor must not stop the post
        logger.warning("inlet sensor read failed: %s", e)
        inlet = None
    ambient_f, ambient_at = (None, None) if inlet is None else inlet
    serving = None
    if full and state.get("serving_model"):
        try:
            snap = dgx_metrics.snapshot(state["serving_model"])
            serving = dgx_metrics.format_line(snap).removeprefix("vLLM: ")
        except Exception as e:  # noqa: BLE001
            logger.warning("serving metrics failed: %s", e)
    ms = _run(
        [sys.executable, str(REPO_ROOT / "scripts" / "machine_state.py")], timeout=120
    )
    occupant = parse_occupant(ms) or "unknown (machine_state.py gave no answer)"
    idle = pair_idle(outlet, head, worker)
    merged = state | hb.idle_power_updates(state, idle, now)
    merged["single_node"] = single_node(merged, service_claim.held())
    book_keys = ["idle_power_since"]
    unknown = readiness_unknown_updates(merged, head, worker, now)
    if unknown:
        merged["readiness_unknown"] = unknown
        book_keys.append("readiness_unknown")
    elif merged.get("readiness_unknown"):
        merged["readiness_unknown"] = None
        book_keys.append("readiness_unknown")
    stop = operator_stop(merged, now)
    if stop is not None and (recovered := _stop_over_specs(stop, head, worker)):
        # The operator's stop is over (#1579): drop the key, so a later stop
        # of the same unit needs the operator's word again. Say so once,
        # naming only the units that actually came back, by label (#1595).
        names = ", ".join(s.label for s in recovered)
        merged["units_stopped"] = None
        merged["notes"] = [
            *(merged.get("notes") or []),
            (
                f"Operator stop over: {names} active again; "
                + (
                    "the timer clears units_stopped at its next run."
                    if dry_run
                    else "the heartbeat cleared units_stopped."
                )
            ),
        ]
        book_keys.append("units_stopped")
    args = (now, head, worker, rtt, outlet, occupant, merged, serving)
    common: dict[str, Any] = {
        "log_age_min": hb.log_age(state, now),  # a log on the head; not the client's
        "ambient_f": ambient_f,
        "ambient_at": ambient_at,
        "rewrites": read_rewrite_share(CLIPS_LOG, now),
    }
    prs = hb.read_prs()  # one gh call; None when gh fails, and nothing blocks
    if full:
        body = render(*args, prs=hb.format_prs(prs, now), **common)
    else:
        body = render_compact(*args, pr_alerts=hb.pr_flags(prs, now), **common)
    return body, {k: merged.get(k) for k in book_keys}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--peer", default="spark-b-cx7", help="worker ssh name (not printed)"
    )
    ap.add_argument(
        "--rtt-target", default="10.0.0.2", help="worker fabric address (not printed)"
    )
    ap.add_argument("--state", type=pathlib.Path, default=STATE_PATH)
    ap.add_argument("--dry-run", action="store_true", help="print; record nothing")
    ap.add_argument(
        "--full",
        action="store_true",
        help="the long form with --dry-run (the timer's run is always long)",
    )
    ap.add_argument(
        "--set",
        metavar="JSON",
        help="merge this JSON object into the state file and exit (the session's half)",
    )
    args = ap.parse_args(argv)
    logs.configure()

    if args.set is not None:
        updates = json.loads(args.set)
        if not isinstance(updates, dict):
            ap.error("--set takes a JSON object")
        try:
            hb.check_numbered_keys(updates)
        except ValueError as e:
            ap.error(str(e))
        if updates.get("units_stopped") is not None:
            now = dt.datetime.now().astimezone()
            try:
                check_units_stopped(updates["units_stopped"], now)
            except StopRefused as e:
                ap.error(str(e))
            # The heartbeat quiets only a unit that has not started since.
            updates["units_stopped"] = updates["units_stopped"] | {
                "set_at": now.isoformat(timespec="seconds")
            }
        state = write_state(args.state, updates, dt.datetime.now().astimezone())
        print(json.dumps(state, indent=2))
        return 0

    state = read_state(args.state)
    # The timer (no --dry-run) renders the long form: its journal is the only
    # long-term record of the sensor book, and the installed unit needs no
    # new flag for it. The chat path, --dry-run, is compact unless --full.
    full = args.full or not args.dry_run
    body, book = gather(args.peer, args.rtt_target, state, args.dry_run, full)
    if not args.dry_run:
        now = dt.datetime.now().astimezone()
        # Compare and drop inside write_state's lock (#1595): a --set made
        # during gather's probes must not be erased by the older drop.
        only_if = (
            {"units_stopped": state.get("units_stopped")}
            if "units_stopped" in book and book["units_stopped"] is None
            else None
        )
        write_state(
            args.state,
            book | {"heartbeat_at": now.isoformat(timespec="seconds")},
            now,
            stamp=False,
            only_if=only_if,
        )
    # The timer never posts to an issue: tick updates go to the operator in
    # chat, from the session, at most every SEND_EVERY_MIN (operator,
    # 2026-10-19). Issues carry results, blockers and decisions only. A timer
    # run still records the sensor book above; its output goes to the journal.
    print(hb.sign(body, "scripts/cluster_heartbeat.py"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
