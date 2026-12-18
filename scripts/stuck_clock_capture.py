"""Capture the readings that tell the two stuck-GPU-clock theories apart (#1677).

A GB10 DGX Spark can wedge its GPU graphics clock near 500-850 MHz under load.
A power cycle clears the fault and destroys the evidence, so run this BEFORE
anyone power-cycles the box:

    uv run python scripts/stuck_clock_capture.py            # both nodes
    uv run python scripts/stuck_clock_capture.py --node head --window 10

Two theories (research comment on #1677):

- EC clock-write latch (one forum author, NVIDIA thread 391208): the hardware
  clocks `rtc0`/`rtc1` stop advancing or fail to read, and the fan tach reads
  0 RPM. The author reports about 12.5-14 W at the wedged clock.
- USB-C power delivery (threads 361294, 361296): the GPU sits power-capped.

Per node (the head locally, the worker over ssh) the script reads, twice and
`--window` seconds apart: every hwmon fan, `nvidia-smi --query-gpu`,
`nvidia-smi -q -d PERFORMANCE`, and last each RTC's `since_epoch`. Once per
node it reads the kernel, boot id, uptime, `rtcsync` lines in the chrony
config (grep only) and the firmware inventory (`sudo -n dmidecode -t 45`). It
writes one JSON document, rewritten after each node, and logs a summary with
one classification per node.

**It only reads.** It generates no GPU load, writes no system state, and never
reboots or power-cycles anything.

**The EC is read with care.** Each RTC read is a UEFI/ACPI call to the
embedded controller, and on the worker each fan read is too. A wedged EC can
make a read fail or hang. So the RTC reads come last in each snapshot, one
`since_epoch` per clock, each behind a `@@rtc-begin` marker. A begin with no
result is a `hung` read, and a timeout keeps the output read so far. A failed,
hung or frozen RTC, or a fan that reads 0 RPM in both snapshots or cannot be
read, is an EC sign.

**The power signs are noisy at idle.** The SW Power Capping counter on GB10 is
cumulative since boot. At idle it rises up to about 3 s per 5 s window, and the
SW Power Cap flag (event-reason bit 0x4) often reads Active at idle
(both nodes, driver 580.178.04, 2026-12-18). So the power-delivery signature
needs load, a clock below 1,000 MHz, the counter rising for at least 90% of
the window, and the flag active in both snapshots.

**The SoC power caps cannot be read here.** Every nvidia-smi power limit reads
`N/A`, and no hwmon exposes a cap, so the 20 W / 30 W fallback the forum
author reports is not checked. `power.draw` is recorded and named in the
summary as a supporting sign only.

The worker's ssh name comes from `--peer`, the same default as
`scripts/cluster_heartbeat.py`. Host names and addresses are redacted from
captured error text.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import pathlib
import re
import shlex
import subprocess
import sys
import zoneinfo
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

NY = zoneinfo.ZoneInfo("America/New_York")
DEFAULT_PEER = "spark-b-cx7"  # same ssh name as cluster_heartbeat.py --peer
OUT_DIR = pathlib.Path.home() / "bench-logs"

#: Below this, under load, the clock is in the fault band (reports: 500-850
#: MHz). Between LOW and NORMAL the reading is inconclusive.
LOW_CLOCK_MHZ = 1000
#: At or above this, under load, the clock is healthy (the cap is 1,900 MHz,
#: #1319).
NORMAL_CLOCK_MHZ = 1500
#: Utilization at or above this, in both snapshots, counts as "under load".
#: Below it the clock means nothing: an idle GB10 parks near 200 MHz.
LOAD_UTIL_PCT = 50
#: The SW Power Capping counter must rise for this share of the window. At
#: idle it rises up to about 60% of the window (2026-12-18), so a lower bar
#: fires on noise.
SW_CAP_SHARE_MIN = 0.9
#: since_epoch has 1 s resolution: a shorter window can read a running clock
#: as frozen.
MIN_WINDOW_S = 2.0
#: The forum author's wedged reading, for the summary text only.
LATCH_POWER_W = (12.5, 14.0)
#: clocks_event_reasons.active bit for SW Power Cap.
SW_CAP_BIT = 0x4

QUERY_FIELDS = (
    "clocks.gr",
    "clocks.max.gr",
    "power.draw",
    "utilization.gpu",
    "temperature.gpu",
    "pstate",
    "clocks_event_reasons.active",
    "driver_version",
)

#: Firmware components named in the summary; the JSON keeps every one.
SUMMARY_FIRMWARE = ("BIOS", "EC", "PD", "UEFI")

SW_CAP_REASON = "SW Power Cap"
SW_CAP_COUNTER = "SW Power Capping"

#: One snapshot. Each line starts with an `@@` marker; parse_node_output() is
#: the tested half. Reads only: cat, nvidia-smi queries, date. The RTC reads
#: come last because they are the ones that can hang.
SNAPSHOT = (
    'echo "@@snap"; echo "@@now $(date +%s.%N)";'
    ' for f in /sys/class/hwmon/hwmon*/fan*_input; do [ -e "$f" ] || continue;'
    " d=${f%/*}; b=${f##*/}; b=${b%_input};"
    ' echo "@@fan ${d##*/}|$(cat "$d/name" 2>/dev/null)|$b'
    '|$(cat "$d/${b}_label" 2>/dev/null)|$(cat "$f" 2>/dev/null)"; done;'
    ' echo "@@query $(nvidia-smi --query-gpu=' + ",".join(QUERY_FIELDS) + ""
    ' --format=csv,noheader,nounits 2>&1 | head -1)";'
    ' echo "@@perf-begin"; nvidia-smi -q -d PERFORMANCE 2>&1; echo "@@perf-end";'
    ' for r in /sys/class/rtc/rtc*; do [ -e "$r" ] || continue;'
    ' echo "@@rtc-begin ${r##*/}|$(cat "$r/name" 2>/dev/null)";'
    ' v=$(cat "$r/since_epoch" 2>&1); rc=$?;'
    ' echo "@@rtc-end ${r##*/}|$rc|$(echo $v)"; done;'
    ' echo "@@snap-end";'
)

CONTEXT = (
    'echo "@@kernel $(uname -r)";'
    ' echo "@@boot_id $(cat /proc/sys/kernel/random/boot_id 2>/dev/null)";'
    ' echo "@@uptime $(cut -d" " -f1 /proc/uptime 2>/dev/null)";'
    " grep -Hn rtcsync /etc/chrony/chrony.conf /etc/chrony/conf.d/* 2>/dev/null"
    ' | sed "s/^/@@rtcsync /"; echo "@@rtcsync-done";'
    ' echo "@@dmi-begin"; sudo -n dmidecode -t 45 2>&1; echo "@@dmi-rc $?";'
)


def node_script(window_s: float) -> str:
    """The whole read-only probe for one node: context, snapshot, wait, snapshot."""
    return CONTEXT + " " + SNAPSHOT + f" sleep {window_s:g}; " + SNAPSHOT


# --- parsing -----------------------------------------------------------------


@dataclass(frozen=True)
class RtcRead:
    dev: str
    name: str
    since_epoch: int | None
    #: "" when read; the error text when `cat` failed; "hung" when the read
    #: began and never returned.
    error: str = ""


@dataclass(frozen=True)
class FanRead:
    hwmon: str
    name: str
    fan: str
    label: str
    rpm: int | None

    @property
    def key(self) -> str:
        # the hwmon index too: the worker has two hwmon named acpi_fan, each
        # with one fan1
        return f"{self.hwmon} {self.name}/{self.fan}"


@dataclass(frozen=True)
class Query:
    clocks_gr_mhz: float | None
    clocks_max_gr_mhz: float | None
    power_draw_w: float | None
    utilization_pct: float | None
    temperature_c: float | None
    pstate: str
    event_reasons_active: str
    driver_version: str

    @property
    def sw_cap_bit(self) -> bool:
        try:
            return bool(int(self.event_reasons_active, 16) & SW_CAP_BIT)
        except ValueError:
            return False


@dataclass(frozen=True)
class Perf:
    pstate: str
    reasons: dict[str, bool]
    counters_us: dict[str, int]

    @property
    def active_reasons(self) -> list[str]:
        return [k for k, v in self.reasons.items() if v]


@dataclass
class Snapshot:
    now: float | None = None
    rtc: list[RtcRead] = field(default_factory=list)
    fans: list[FanRead] = field(default_factory=list)
    query: Query | None = None
    query_raw: str = ""
    perf: Perf | None = None
    complete: bool = False

    @property
    def sw_cap_active(self) -> bool:
        flag = bool(self.perf and self.perf.reasons.get(SW_CAP_REASON))
        return flag or bool(self.query and self.query.sw_cap_bit)


@dataclass
class NodeOutput:
    kernel: str = ""
    boot_id: str = ""
    uptime_s: float | None = None
    #: None when the grep never ran (the probe died first).
    rtcsync: dict[str, Any] | None = None
    firmware: list[dict[str, str]] = field(default_factory=list)
    firmware_note: str = "not read"
    snapshots: list[Snapshot] = field(default_factory=list)


def _int(text: str) -> int | None:
    try:
        return int(text.strip())
    except ValueError:
        return None


def _float(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None


def parse_rtc_end(line: str, name: str = "") -> RtcRead:
    """`dev|rc|value`: value is since_epoch on rc 0, else the error text."""
    dev, _, rest = line.partition("|")
    rc_text, _, value = rest.partition("|")
    rc = _int(rc_text)
    value = value.strip()
    if rc == 0 and _int(value) is not None:
        return RtcRead(dev.strip(), name, _int(value))
    return RtcRead(dev.strip(), name, None, value or f"rc {rc_text.strip()}")


def parse_fan_line(line: str) -> FanRead:
    parts = (line.split("|") + ["", "", "", "", ""])[:5]
    hwmon, name, fan, label, rpm = (p.strip() for p in parts)
    return FanRead(hwmon, name, fan, label, _int(rpm))


def parse_query(line: str) -> Query | None:
    """One `--query-gpu` CSV row in QUERY_FIELDS order, or None on error text."""
    cells = [c.strip() for c in line.split(",")]
    if len(cells) != len(QUERY_FIELDS):
        return None
    gr = _float(cells[0])
    if gr is None:
        return None
    return Query(
        clocks_gr_mhz=gr,
        clocks_max_gr_mhz=_float(cells[1]),
        power_draw_w=_float(cells[2]),
        utilization_pct=_float(cells[3]),
        temperature_c=_float(cells[4]),
        pstate=cells[5],
        event_reasons_active=cells[6],
        driver_version=cells[7],
    )


_KV = re.compile(r"^(\s*)(\S.*?)\s*:\s*(.*?)\s*$")
_US = re.compile(r"^(\d+)\s*us$")


def parse_perf(text: str) -> Perf:
    """`nvidia-smi -q -d PERFORMANCE`: event reasons and their counters."""
    pstate = ""
    reasons: dict[str, bool] = {}
    counters: dict[str, int] = {}
    block = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "Clocks Event Reasons":
            block = "reasons"
            continue
        if stripped == "Clocks Event Reasons Counters":
            block = "counters"
            continue
        m = _KV.match(line)
        if not m:
            continue
        indent, key, value = len(m.group(1)), m.group(2), m.group(3)
        if key == "Performance State":
            pstate = value
        if indent <= 4:
            block = ""
            continue
        if block == "reasons" and value in ("Active", "Not Active"):
            reasons[key] = value == "Active"
        elif block == "counters":
            um = _US.match(value)
            if um:
                counters[key] = int(um.group(1))
    return Perf(pstate, reasons, counters)


def parse_dmidecode(text: str) -> list[dict[str, str]]:
    """Each "Firmware Inventory Information" block: name, version, date, id."""
    keys = {
        "Firmware Component Name": "name",
        "Firmware Version": "version",
        "Release Date": "release_date",
        "Firmware ID": "id",
    }
    comps: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for line in text.splitlines():
        if line.strip() == "Firmware Inventory Information":
            current = {}
            comps.append(current)
            continue
        if current is None or not line.startswith("\t") or line.startswith("\t\t"):
            if not line.strip():
                current = None
            continue
        key, _, value = line.strip().partition(":")
        if key in keys:
            current[keys[key]] = value.strip()
    return [c for c in comps if c]


def parse_rtcsync(lines: Sequence[str]) -> dict[str, Any]:
    """grep -Hn lines `file:n:text`; active when any is not commented out."""

    def text(line: str) -> str:
        parts = line.split(":", 2)
        return parts[2] if len(parts) == 3 else line

    active = any(
        re.match(r"^\s*rtcsync\b", text(line)) for line in lines if line.strip()
    )
    return {"active": active, "lines": list(lines)}


def parse_node_output(text: str) -> NodeOutput:
    node = NodeOutput()
    rtcsync: list[str] = []
    snap: Snapshot | None = None
    dmi: list[str] | None = None
    perf: list[str] | None = None
    pending_rtc: tuple[str, str] | None = None  # (dev, name) begun, not ended
    for line in text.splitlines():
        if dmi is not None:
            if line.startswith("@@dmi-rc"):
                rc = _int(line.removeprefix("@@dmi-rc"))
                body = "\n".join(dmi)
                if rc == 0:
                    node.firmware = parse_dmidecode(body)
                    node.firmware_note = ""
                else:
                    first = body.strip().splitlines()[:1]
                    node.firmware_note = (
                        f"dmidecode skipped (rc {rc}): {first[0] if first else ''}"
                    )
                dmi = None
            else:
                dmi.append(line)
            continue
        if perf is not None:
            if line == "@@perf-end":
                if snap is not None:
                    snap.perf = parse_perf("\n".join(perf))
                perf = None
            else:
                perf.append(line)
            continue
        if not line.startswith("@@"):
            continue
        tag, _, rest = line[2:].partition(" ")
        if tag == "kernel":
            node.kernel = rest.strip()
        elif tag == "boot_id":
            node.boot_id = rest.strip()
        elif tag == "uptime":
            node.uptime_s = _float(rest)
        elif tag == "rtcsync":
            rtcsync.append(rest.strip())
        elif tag == "rtcsync-done":
            node.rtcsync = parse_rtcsync(rtcsync)
        elif tag == "dmi-begin":
            dmi = []
        elif tag == "snap":
            snap = Snapshot()
            node.snapshots.append(snap)
        elif snap is None:
            continue
        elif tag == "now":
            snap.now = _float(rest)
        elif tag == "rtc-begin":
            dev, _, name = rest.partition("|")
            pending_rtc = (dev.strip(), name.strip())
        elif tag == "rtc-end":
            name = pending_rtc[1] if pending_rtc else ""
            snap.rtc.append(parse_rtc_end(rest, name))
            pending_rtc = None
        elif tag == "fan":
            snap.fans.append(parse_fan_line(rest))
        elif tag == "query":
            snap.query_raw = rest.strip()
            snap.query = parse_query(rest)
        elif tag == "perf-begin":
            perf = []
        elif tag == "snap-end":
            snap.complete = True
    if pending_rtc is not None and snap is not None:
        snap.rtc.append(RtcRead(pending_rtc[0], pending_rtc[1], None, "hung"))
    return node


# --- judgment -------------------------------------------------------------------


def counter_delta(start: int | None, end: int | None) -> int | None:
    """End minus start; None when unknown or when the counter went backwards."""
    if start is None or end is None or end < start:
        return None
    return end - start


def rtc_state(first: RtcRead, second: RtcRead) -> str:
    """running, frozen, error or hung (from either read)."""
    for r in (first, second):
        if r.error == "hung":
            return "hung"
    for r in (first, second):
        if r.error or r.since_epoch is None:
            return "error"
    assert first.since_epoch is not None and second.since_epoch is not None
    return "running" if second.since_epoch > first.since_epoch else "frozen"


def _rtc_states(snaps: Sequence[Snapshot]) -> dict[str, str]:
    """Each RTC's state over the snapshots. A single read can still be hung or
    an error; one clean read alone is `one read`."""
    states: dict[str, str] = {}
    devs = list(dict.fromkeys(r.dev for s in snaps for r in s.rtc))
    for dev in devs:
        reads = [r for s in snaps for r in s.rtc if r.dev == dev]
        if any(r.error == "hung" for r in reads):
            states[dev] = "hung"
        elif any(r.error or r.since_epoch is None for r in reads):
            states[dev] = "error"
        elif len(reads) >= 2:
            states[dev] = rtc_state(reads[0], reads[-1])
        else:
            states[dev] = "one read"
    return states


EC_RTC_STATES = ("frozen", "error", "hung")


def evaluate(node: NodeOutput) -> dict[str, Any]:
    """The per-node verdict: readings, signatures, classification, warnings."""
    warnings: list[str] = []
    snaps = node.snapshots
    result: dict[str, Any] = {
        "kernel": node.kernel,
        "boot_id": node.boot_id,
        "uptime_s": node.uptime_s,
        "rtcsync": node.rtcsync,
        "firmware": node.firmware,
        "firmware_note": node.firmware_note,
    }
    complete = [s for s in snaps if s.complete]
    if len(complete) < 2:
        warnings.append("fewer than two complete snapshots: the probe did not finish")

    # EC signs: these count from any snapshot, even a partial one.
    rtc = _rtc_states(snaps)
    result["rtc"] = rtc
    if not rtc:
        warnings.append("no RTC device found or read")
    for dev, state in rtc.items():
        if state in ("error", "hung"):
            reads = [r for s in snaps for r in s.rtc if r.dev == dev and r.error]
            detail = reads[0].error if reads else state
            warnings.append(f"{dev} read {state}: {detail} (an EC sign)")
    rtc_signs = [d for d, s in rtc.items() if s in EC_RTC_STATES]

    fans_by_snap = [s.fans for s in snaps]
    all_fans = [f for fs in fans_by_snap for f in fs]
    result["fans"] = [asdict(f) for f in (snaps[-1].fans if snaps else [])]
    if not all_fans:
        warnings.append("no fan sensors found: cannot check for a 0 RPM tach")
    unreadable = sorted({f.key for f in all_fans if f.rpm is None})
    for key in unreadable:
        warnings.append(f"fan {key} could not be read (an EC sign)")
    if len(fans_by_snap) >= 2:
        zero_sets = [{f.key for f in fs if f.rpm == 0} for fs in fans_by_snap]
        zero = sorted(set.intersection(*zero_sets))
    else:
        zero = []
    result["zero_rpm_fans"] = zero
    result["unreadable_fans"] = unreadable
    ec = bool(rtc_signs or zero or unreadable)

    # GPU: needs two complete snapshots.
    a = complete[0] if complete else None
    b = complete[-1] if len(complete) >= 2 else None
    window = (
        b.now - a.now
        if a is not None and b is not None and a.now is not None and b.now is not None
        else None
    )
    result["window_s"] = window
    queries = [s.query for s in (a, b) if s is not None and s.query is not None]
    result["gpu"] = [
        asdict(s.query) if s.query else {"raw": s.query_raw}
        for s in (a, b)
        if s is not None
    ]
    have_gpu = b is not None and len(queries) == 2
    if not have_gpu:
        warnings.append("nvidia-smi --query-gpu gave no reading in both snapshots")
    clocks = [q.clocks_gr_mhz or 0.0 for q in queries]
    utils = [q.utilization_pct or 0.0 for q in queries]
    powers = [q.power_draw_w for q in queries if q.power_draw_w is not None]
    loaded = have_gpu and min(utils) >= LOAD_UTIL_PCT
    low_clock = have_gpu and max(clocks) < LOW_CLOCK_MHZ
    normal_clock = have_gpu and min(clocks) >= NORMAL_CLOCK_MHZ
    if have_gpu and not loaded:
        warnings.append(
            f"GPU utilization {min(utils):g}% is below {LOAD_UTIL_PCT}%: the clock "
            "reading means something only under load"
        )
    if loaded and not low_clock and not normal_clock:
        warnings.append(
            f"clock {max(clocks):g} MHz is between {LOW_CLOCK_MHZ} and "
            f"{NORMAL_CLOCK_MHZ} MHz: neither the fault band nor healthy"
        )

    pa = a.perf if a else None
    pb = b.perf if b else None
    delta = counter_delta(
        pa.counters_us.get(SW_CAP_COUNTER) if pa else None,
        pb.counters_us.get(SW_CAP_COUNTER) if pb else None,
    )
    share = delta / (window * 1e6) if delta is not None and window else None
    flag_both = a is not None and b is not None and a.sw_cap_active and b.sw_cap_active
    active = sorted({r for p in (pa, pb) if p for r in p.active_reasons})
    result["sw_power_capping_delta_us"] = delta
    result["sw_power_capping_share"] = share
    result["sw_power_cap_active_both"] = flag_both
    result["active_reasons"] = active
    if b is not None and (pa is None or pb is None or not pa.reasons):
        warnings.append("nvidia-smi -q -d PERFORMANCE gave no event reasons")

    pd = (
        loaded
        and low_clock
        and flag_both
        and share is not None
        and share >= SW_CAP_SHARE_MIN
    )
    if ec and pd:
        cls = "both"
    elif ec:
        cls = "ec-latch signature"
    elif pd:
        cls = "power-delivery signature"
    elif loaded and normal_clock:
        cls = "normal"
    else:
        cls = "inconclusive"

    notes: list[str] = []
    if loaded and low_clock and powers:
        lo, hi = LATCH_POWER_W
        p = max(powers)
        band = "inside" if lo - 1 <= p <= hi + 1 else "outside"
        notes.append(
            f"power {p:g} W is {band} the {lo:g}-{hi:g} W the latch report gives"
            " (a supporting sign only)"
        )
    result.update(
        classification=cls,
        clock_gr_mhz=max(clocks) if clocks else None,
        utilization_pct=min(utils) if utils else None,
        power_draw_w=max(powers) if powers else None,
        notes=notes,
        warnings=warnings,
    )
    return result


def summary_lines(role: str, r: dict[str, Any]) -> list[str]:
    lines = [f"{role}: {r['classification']}"]
    if r.get("clock_gr_mhz") is not None:
        share = r.get("sw_power_capping_share")
        lines.append(
            f"  gpu clock {r['clock_gr_mhz']:g} MHz, util {r['utilization_pct']:g}%,"
            f" power {r['power_draw_w']} W,"
            f" active reasons {r['active_reasons'] or 'none'},"
            f" SW Power Cap in both reads {'yes' if r['sw_power_cap_active_both'] else 'no'},"
            f" SW Power Capping +{r['sw_power_capping_delta_us']} us"
            + (f" ({share:.0%} of the window)" if share is not None else "")
        )
    else:
        lines.append("  gpu: not read")
    rtc = ", ".join(f"{d} {s}" for d, s in r.get("rtc", {}).items()) or "not read"
    fans = ", ".join(
        f"{f['hwmon']} {f['name']}/{f['fan']} {f['rpm'] if f['rpm'] is not None else 'unreadable'}"
        " rpm"
        for f in r.get("fans", [])
    )
    lines.append(f"  rtc: {rtc}; fans: {fans or 'not read'}")
    rs = r.get("rtcsync")
    rtcsync = "not read" if rs is None else ("on" if rs.get("active") else "off")
    fw = ", ".join(
        f"{c.get('name')} {c.get('version')}"
        for c in r["firmware"]
        if any(c.get("name", "").startswith(k) for k in SUMMARY_FIRMWARE)
    )
    lines.append(
        f"  kernel {r['kernel'] or 'not read'}, rtcsync {rtcsync},"
        f" firmware: {fw or r['firmware_note'] or 'not read'}"
    )
    lines.extend(f"  note: {n}" for n in r.get("notes", []))
    lines.extend(f"  WARNING: {w}" for w in r["warnings"])
    return lines


# --- running ------------------------------------------------------------------

_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_IPV6 = re.compile(r"\b[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}\b")
_HOST = re.compile(r"(\bhost\s+)\S+")


def redact(text: str, peer: str | None) -> str:
    """Error text without the peer's name or any address: the repo is public,
    and a JSON file or a log line gets pasted into issues."""
    if peer:
        text = text.replace(peer, "<peer>")
    text = _HOST.sub(r"\1<host>", text)
    text = _IPV4.sub("<addr>", text)
    return _IPV6.sub("<addr>", text)


def _decode(data: str | bytes | None) -> str:
    if data is None:
        return ""
    return data.decode(errors="replace") if isinstance(data, bytes) else data


def run_probe(peer: str | None, window_s: float) -> tuple[str, str]:
    """(stdout, error) of the probe, run locally or over ssh. Never raises.

    On a timeout it keeps what the probe printed: a hung RTC read leaves its
    `@@rtc-begin` line, and that line is the evidence."""
    script = node_script(window_s)
    if peer is None:
        argv = ["bash", "-c", script]
    else:
        argv = [
            "ssh",
            "-n",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            peer,
            "bash -c " + shlex.quote(script),
        ]
    timeout = window_s + 60
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        return _decode(exc.stdout), f"timed out after {timeout:g} s"
    except OSError as exc:
        return "", redact(f"{type(exc).__name__}: {exc}", peer)
    err = "" if proc.returncode == 0 else f"rc {proc.returncode}: {proc.stderr[-300:]}"
    return proc.stdout, redact(err.strip(), peer)


def default_out() -> pathlib.Path:
    stamp = dt.datetime.now(NY).strftime("%Y%m%dT%H%M%S%z")
    return OUT_DIR / f"stuck-clock-capture-{stamp}.json"


def _write(path: pathlib.Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--node", choices=("head", "worker", "both"), default="both")
    ap.add_argument(
        "--window",
        type=float,
        default=5.0,
        help=f"seconds between reads (at least {MIN_WINDOW_S:g})",
    )
    ap.add_argument(
        "--peer", default=DEFAULT_PEER, help="worker ssh name (not printed)"
    )
    ap.add_argument(
        "--out", type=pathlib.Path, help="JSON path (default ~/bench-logs/)"
    )
    args = ap.parse_args(argv)
    if args.window < MIN_WINDOW_S:
        ap.error(
            f"--window must be at least {MIN_WINDOW_S:g} s: since_epoch has 1 s"
            " resolution, so a shorter window can read a running clock as frozen"
        )
    logs.configure()

    roles = ("head", "worker") if args.node == "both" else (args.node,)
    path: pathlib.Path = args.out or default_out()
    doc: dict[str, Any] = {
        "issue": 1677,
        "captured_at": dt.datetime.now(NY).isoformat(timespec="seconds"),
        "window_s": args.window,
        "nodes": {},
    }
    for role in roles:
        logger.info("reading %s for %gs", role, args.window)
        out, err = run_probe(None if role == "head" else args.peer, args.window)
        result = evaluate(parse_node_output(out))
        if err:
            result["warnings"].append(f"probe failed: {err}")
        result["raw"] = out
        doc["nodes"][role] = result
        # after each node, so a Ctrl-C during the peer's wait keeps the head
        _write(path, doc)
        for line in summary_lines(role, result):
            logger.info("%s", line)
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
