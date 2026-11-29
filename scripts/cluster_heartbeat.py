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
the sensors and disk fields. The peer's address is taken from the command line
and never printed: the repo is public, and the text once went to a public issue.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import pathlib
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import heartbeat as hb
import service_claim
from videogen import make_clip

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
    " echo roce_active=$(rdma link show 2>/dev/null | grep -c ACTIVE)"
)


@dataclass(frozen=True)
class AlwaysLoaded:
    """A systemd user unit that keeps a server loaded on one node for good."""

    node: str  # "head" or "worker"
    unit: str
    name: str
    issue: int
    #: What goes wrong while the unit is down, for the warning.
    down_effect: str

    @property
    def label(self) -> str:
        return f"{self.node} {self.name} (#{self.issue})"


#: The always-loaded units (#1569). The one place that lists them: the probe,
#: the **Units:** line, the warnings and the power reason all read it.
ALWAYS_LOADED = (
    AlwaysLoaded(
        "head",
        "local-llm-videogen-fastwan.service",
        "FastWan",
        1559,
        "make_clip.py refuses, so no clip can be made",
    ),
    AlwaysLoaded(
        "worker",
        "local-llm-videogen-rewrite.service",
        "rewrite LLM",
        1566,
        "make_clip.py sends the raw prompt, so every clip is a raw clip",
    ),
)

#: An `activating` unit warns after this many minutes. Both unit files set
#: TimeoutStartSec=900, and systemd fails a start step that takes longer.
#: A healthy start leaves `activating` in seconds: with Type=simple the start
#: is done when ExecStartPost exits, and the model loads while `active`
#: (184 s for the rewrite LLM, #1566). So past 15 minutes the unit is stuck,
#: or systemd's own bound did not fire.
ACTIVATING_WARN_MIN = 15
#: The `systemctl show` properties the probe reads for each unit.
UNIT_PROPS = (
    "LoadState",
    "ActiveState",
    "SubState",
    "InactiveExitTimestamp",
    "NRestarts",
)


def units_on(node: str) -> tuple[str, ...]:
    return tuple(u.unit for u in ALWAYS_LOADED if u.node == node)


def probe(units: Sequence[str] = ()) -> str:
    """PROBE, plus each unit's state as `unit:<unit>.<Prop>=<value>` lines.

    `systemctl --user` needs the user's bus: the heartbeat timer is a user
    unit on the head, and the worker answers over ssh with linger on. With
    no bus the lines are absent, and the unit reads "unknown".
    """
    props = " ".join(f"-p {p}" for p in UNIT_PROPS)
    return PROBE + "".join(
        f"; systemctl --user show {u} {props} --timestamp=unix 2>/dev/null"
        f" | sed 's/^/unit:{u}./'"
        for u in units
    )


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
    #: Automatic restarts since the last manual start.
    restarts: int | None = None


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
    reachable: bool = True


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def parse_probe(text: str) -> Node:
    """Parse PROBE's key=value output. Pure; unknown or missing keys stay None."""
    kv = dict(
        line.split("=", 1) for line in text.splitlines() if "=" in line and line.strip()
    )
    n = Node()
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
    try:
        n.nvme_coalescing = int(kv.get("nvme_coalescing", ""), 16)
    except ValueError:
        n.nvme_coalescing = None  # no passwordless sudo or nvme-cli: unknown
    for key in ("links_up", "links_total", "roce_active"):
        if (v := _num(kv.get(key, ""))) is not None:
            setattr(n, key, int(v))
    for key, value in kv.items():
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
        elif prop == "NRestarts" and (r := _num(value)) is not None:
            u.restarts = int(r)
    return n


def _unit_state(spec: AlwaysLoaded, n: Node) -> UnitState | None:
    u = n.units.get(spec.unit)
    if not n.reachable or u is None or u.active is None:
        return None
    return u


def _activating_min(u: UnitState, now: dt.datetime) -> float | None:
    return None if u.since is None else max(0.0, (now.timestamp() - u.since) / 60)


def unit_text(u: UnitState | None, now: dt.datetime) -> str:
    """One unit's state in a few words: "active", "failed", "unknown"."""
    if u is None:
        return "unknown"
    if u.load == "not-found":
        return "not installed"
    if u.active != "activating":
        return str(u.active)
    age = _activating_min(u, now)
    text = "activating" + ("" if age is None else f" {age:.0f} min")
    if u.restarts:
        text += f", {u.restarts} restart{'s' if u.restarts != 1 else ''}"
    return text


def unit_down(u: UnitState | None, now: dt.datetime) -> bool:
    """Warn-worthy: read, and not active. An `activating` unit is down only
    past ACTIVATING_WARN_MIN, or after an automatic restart (a crash or a
    failed start step). An unread unit is unknown, never down."""
    if u is None or u.active == "active":
        return False
    if u.load != "not-found" and u.active == "activating":
        age = _activating_min(u, now)
        return bool(u.restarts) or (age is not None and age > ACTIVATING_WARN_MIN)
    return True


def _nodes(head: Node, worker: Node) -> dict[str, Node]:
    return {"head": head, "worker": worker}


def units_line(
    head: Node,
    worker: Node,
    now: dt.datetime,
    rewrites: RewriteShare | None = None,
) -> str:
    """The **Units:** line: each always-loaded unit's state, and the
    make_clip rewrites of the window when there are any."""
    nodes = _nodes(head, worker)
    parts = []
    for spec in ALWAYS_LOADED:
        u = _unit_state(spec, nodes[spec.node])
        text = unit_text(u, now)
        parts.append(f"{spec.label} " + (f"**{text}**" if unit_down(u, now) else text))
    line = "**Units:** " + " · ".join(parts)
    if rewrites is not None and rewrites.attempts:
        line += (
            f"; rewrites in {REWRITE_WINDOW_H} h: {rewrites.ok} ok,"
            f" {rewrites.failed} failed"
        )
    return line + "."


def unit_alerts(head: Node, worker: Node, now: dt.datetime) -> list[str]:
    """One warning per always-loaded unit that is down (`unit_down`)."""
    nodes = _nodes(head, worker)
    out = []
    for spec in ALWAYS_LOADED:
        u = _unit_state(spec, nodes[spec.node])
        if unit_down(u, now):
            out.append(
                f"**Unit down:** {spec.label} is {unit_text(u, now)}:"
                f" {spec.down_effect}. Read its journal; start it only on the"
                " operator's word (scripts/videogen/README.md)."
            )
    return out


def serves(head: Node, worker: Node) -> dict[str, str]:
    """What each node serves for good: its active always-loaded units."""
    nodes = _nodes(head, worker)
    out: dict[str, list[str]] = {}
    for spec in ALWAYS_LOADED:
        u = _unit_state(spec, nodes[spec.node])
        if u is not None and u.active == "active":
            out.setdefault(spec.node, []).append(f"the {spec.name} (#{spec.issue})")
    return {k: " and ".join(v) for k, v in out.items()}


# -- the make_clip rewrite failure share (#1569) -------------------------------

#: The clips log make_clip.py writes by default; one row per call.
CLIPS_LOG = make_clip.CLIPS_DIR / make_clip.LOG_NAME
#: The window of clips.jsonl rows the share reads. Clips are made by hand and
#: in A/Bs, a few to a few dozen a day (7 rows on 2026-11-28): a shorter
#: window would seldom reach REWRITE_MIN_ROWS.
REWRITE_WINDOW_H = 24
#: Fewer attempted rewrites than this never warn: too few to call a share.
REWRITE_MIN_ROWS = 4
#: Warn above this share of failed rewrites. A healthy server fails only on
#: a rewrite over the token cap, now and then: one in four is not an outage.
#: A down server or link fails every rewrite, so the share goes to 100 %.
REWRITE_WARN_SHARE = 0.25


@dataclass
class RewriteShare:
    """The attempted rewrites in the window. Rows with `rewrite_outcome`
    "off" (no rewrite asked), null (the call stopped before it) or absent
    (rows from before #1566) are not attempts, so they neither fail nor
    dilute the share."""

    ok: int = 0
    failed: int = 0
    #: The failure reasons by their leading code ("server_down"). Only the
    #: code: the detail after it can carry the worker's address.
    reasons: Counter[str] = field(default_factory=Counter)

    @property
    def attempts(self) -> int:
        return self.ok + self.failed


def _reason_code(reason: object) -> str:
    text = str(reason or "").strip()
    code = text.split(":", 1)[0].strip() if ":" in text else ""
    return code if re.fullmatch(r"[a-z_]+", code) else "other"


def read_rewrite_share(
    path: pathlib.Path, now: dt.datetime, window_h: float = REWRITE_WINDOW_H
) -> RewriteShare | None:
    """The rewrites in `path`'s rows of the last `window_h` hours, or None
    when the log is missing or unreadable. A bad row is skipped."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    share = RewriteShare()
    start = now - dt.timedelta(hours=window_h)
    for line in text.splitlines():
        try:
            row = json.loads(line)
            t = dt.datetime.fromisoformat(row["time"])
        except (ValueError, KeyError, TypeError):
            continue
        if not isinstance(row, dict) or t.tzinfo is None or not start <= t <= now:
            continue
        outcome = row.get("rewrite_outcome")
        if outcome == make_clip.REWRITE_OK:
            share.ok += 1
        elif outcome == make_clip.REWRITE_FAILED:
            share.failed += 1
            share.reasons[_reason_code(row.get("rewrite_reason"))] += 1
    return share


def rewrite_alert(share: RewriteShare | None) -> str | None:
    """A warning when the failed share is above REWRITE_WARN_SHARE over at
    least REWRITE_MIN_ROWS attempts; else None."""
    if share is None or share.attempts < REWRITE_MIN_ROWS:
        return None
    if share.failed / share.attempts <= REWRITE_WARN_SHARE:
        return None
    why = ", ".join(f"{code} {n}" for code, n in share.reasons.most_common())
    return (
        f"**Rewrites failing:** {share.failed} of {share.attempts} make_clip"
        f" rewrites in {REWRITE_WINDOW_H} h failed ({why}); those clips used the"
        " raw prompt. Check the worker's rewrite unit and the fabric link"
        " (`rewrite_reason` in clips.jsonl)."
    )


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
    head: Node, worker: Node, occupant: str, single_node: str | None = None
) -> str:
    """Why the GPU power reads what it does. A reading without its reason is
    unreadable a day later (opener §3a), and an asymmetric pair is a finding.

    `single_node` ("head" or "worker", from the state file) names the one node
    a single-Spark task runs on. Then the other node at the idle floor is the
    design, not a finding: the S4 refresh and #1208 each raised "Asymmetric"
    every half hour for a split that did not exist (operator, 2026-10-23).

    A node at the idle floor that runs an always-loaded unit is not idle by
    design: it serves that unit's model between requests (#1569).
    """
    idle = occupant.lower().startswith("idle")
    serving = serves(head, worker)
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
        if idle and serving:
            what = "; ".join(
                f"the {name} serves {serving[name]}"
                for name in ("head", "worker")
                if name in serving
            )
            return (
                f"Both GPUs read the idle floor; {what} and"
                f" {'is' if len(serving) == 1 else 'are'} idle between requests."
            )
        if idle:
            return "Both GPUs read the idle floor: no model is loaded."
        return (
            "Both GPUs read near idle with a model resident: loading (disk-bound)"
            " or between requests."
        )
    if any(low):
        working = "head" if not low[0] else "worker"
        if single_node == working:
            other = "worker" if working == "head" else "head"
            if other in serving:
                return (
                    f"Single-Spark task on the {working}: the {other} serves"
                    f" {serving[other]} and is idle between requests."
                )
            return f"Single-Spark task on the {working}: the {other} is idle by design."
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


def pair_idle(outlet: dict, head: Node, worker: Node) -> bool | None:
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


def inlet_line(ambient_f: float | None, head: Node, worker: Node) -> str:
    """The inlet air's temperature and each GPU's rise over it. A GPU at 80 °C
    means something different with 20 °C air than with 30 °C air (operator,
    2026-10-03: the PWS indoor sensor sits at the front of the DGX, "presumably
    the inlet")."""
    if ambient_f is None:
        return "**inlet** n/a (the PWS indoor sensor gave no reading in 2 h)"
    c = (ambient_f - 32) * 5 / 9
    rise = [
        "n/a" if n.temp_c is None else f"{n.temp_c - c:+.0f}" for n in (head, worker)
    ]
    return (
        f"**inlet** {ambient_f:.1f} °F ({c:.1f} °C); GPUs {' / '.join(rise)} °C over it"
    )


def render(
    now: dt.datetime,
    head: Node,
    worker: Node,
    rtt_ms: float | None,
    outlet: dict[str, float | None],
    occupant: str,
    state: dict,
    serving: str | None,
    prs: str = "n/a",
    log_age_min: float | None = None,
    ambient_f: float | None = None,
    rewrites: RewriteShare | None = None,
) -> str:
    """The heartbeat body, in the operator's field order. Pure."""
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
        inlet_line(ambient_f, head, worker),
        power_reason(head, worker, occupant, state.get("single_node")),
    ]
    extra = []
    if serving:
        extra.append(f"**Serving:** {serving}.")
    extra.append(units_line(head, worker, now, rewrites))
    eo = [
        f"{name} {n.earlyoom or 'unknown'}" if n.reachable else f"{name} unreachable"
        for name, n in (("head", head), ("worker", worker))
    ]
    down = any(n.reachable and n.earlyoom != "active" for n in (head, worker))
    extra.append(
        f"**Safety:** earlyoom: {', '.join(eo)}"
        + (" — **DOWN, fix before the next launch**." if down else ".")
    )
    on = [
        f"{name} ({n.nvme_coalescing:#x})"
        for name, n in (("head", head), ("worker", worker))
        if n.reachable and n.nvme_coalescing
    ]
    if on:
        extra.append(
            f"**NVMe coalescing ON:** {' and '.join(on)}. It should read 0: re-mask"
            " the service (docs/dgx-spark-nvme-coalescing.md, #884)."
        )
    low = [name for name, n in (("head", head), ("worker", worker)) if disk_critical(n)]
    if low:
        extra.append(
            f"**Disk critical:** {' and '.join(low)} below {DISK_CRITICAL_GB} GB free."
            " No download or copy until space is freed (#697)."
        )
    body = hb.render(
        now,
        "DGX cluster",
        state,
        sensors=sensors,
        disk=" · ".join(
            node_disk(n, x) for n, x in (("head", head), ("worker", worker))
        ),
        prs=prs,
        alerts=hb.flags(
            state,
            now,
            gpu_idle=pair_idle(outlet, head, worker),
            log_age_min=log_age_min,
            stale_min=STALE_NOTES_MIN,
        )
        + unit_alerts(head, worker, now)
        + [a for a in [rewrite_alert(rewrites)] if a],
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


def read_node(peer: str | None, units: Sequence[str] = ()) -> Node:
    """Probe the head (`peer` None) or the worker over ssh, with the state of
    `units` on that node. An ssh failure gives an unreachable node."""
    cmd = probe(units)
    if peer is None:
        return parse_probe(_run(["bash", "-c", cmd]))
    out = _run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", peer, cmd])
    node = parse_probe(out)
    node.reachable = node.power_w is not None or node.mem_gib is not None
    return node


read_state = hb.read_state
write_state = hb.write_state
minutes_since = hb.minutes_since


def gather(peer: str, rtt_target: str, state: dict) -> tuple[str, dict]:
    """Read both nodes; return the body and the bookkeeping to record."""
    import dgx_metrics  # gcx transport; imported here so tests need no token

    now = dt.datetime.now().astimezone()
    head = read_node(None, units_on("head"))
    worker = read_node(peer, units_on("worker"))
    rtt = parse_rtt(_run(["ping", "-c5", "-q", "-W2", rtt_target]))
    try:
        outlet = dgx_metrics.wall_power("30m")
    except Exception as e:  # noqa: BLE001 -- a missing plug must not stop the post
        logger.warning("outlet read failed: %s", e)
        outlet = {}
    try:
        ambient_f = dgx_metrics.inlet_air_f()
    except Exception as e:  # noqa: BLE001 -- a silent sensor must not stop the post
        logger.warning("inlet sensor read failed: %s", e)
        ambient_f = None
    serving = None
    if state.get("serving_model"):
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
    body = render(
        now,
        head,
        worker,
        rtt,
        outlet,
        occupant,
        merged,
        serving,
        prs=hb.format_prs(hb.read_prs(), now),
        log_age_min=hb.log_age(state, now),  # a log on the head; not the client's
        ambient_f=ambient_f,
        rewrites=read_rewrite_share(CLIPS_LOG, now),
    )
    return body, {k: merged.get(k) for k in ("idle_power_since",)}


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
        state = write_state(args.state, updates, dt.datetime.now().astimezone())
        print(json.dumps(state, indent=2))
        return 0

    state = read_state(args.state)
    body, book = gather(args.peer, args.rtt_target, state)
    if not args.dry_run:
        now = dt.datetime.now().astimezone()
        write_state(
            args.state,
            book | {"heartbeat_at": now.isoformat(timespec="seconds")},
            now,
            stamp=False,
        )
    # The timer never posts to an issue: tick updates go to the operator in
    # chat, from the session, at most every SEND_EVERY_MIN (operator,
    # 2026-10-19). Issues carry results, blockers and decisions only. A timer
    # run still records the sensor book above; its output goes to the journal.
    print(hb.sign(body, "scripts/cluster_heartbeat.py"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
