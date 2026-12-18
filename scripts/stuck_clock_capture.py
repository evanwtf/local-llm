"""Capture the readings that tell the two stuck-GPU-clock theories apart (#1677).

A GB10 DGX Spark can wedge its GPU graphics clock near 500-850 MHz under load.
A power cycle clears the fault and destroys the evidence, so run this BEFORE
anyone power-cycles the box:

    uv run python scripts/stuck_clock_capture.py            # both nodes
    uv run python scripts/stuck_clock_capture.py --node head --window 10

Two theories (research comment on #1677):

- EC clock-write latch (NVIDIA forum thread 391208): the hardware clocks
  `rtc0`/`rtc1` freeze and the fan tach reads 0 RPM.
- USB-C power delivery (threads 361294, 361296): the SW Power Cap event reason
  is active, or its counter rises while the clock is low.

Per node (the head locally, the worker over ssh) the script reads, twice and
`--window` seconds apart: both RTCs, every hwmon fan, `nvidia-smi --query-gpu`
and `nvidia-smi -q -d PERFORMANCE`. Once per node it reads the kernel, boot id,
uptime, `rtcsync` lines in the chrony config (grep only) and the firmware
inventory (`sudo -n dmidecode -t 45`). It writes one JSON document and logs a
summary with one classification per node.

**It only reads.** It generates no GPU load, writes no system state, and never
reboots or power-cycles anything. Each RTC read is a UEFI/ACPI call that goes
to the embedded controller, so it reads each clock twice per snapshot and no
more.

The SW Power Capping counter on GB10 is cumulative since boot, and it rises at
idle too: 1.5-2.9 s of every 5 s window on both nodes (driver 580.178.04,
2026-12-18). The SW Power Cap flag also read Active once at idle on the head.
So both count as power-delivery evidence only under load with a low clock.

The worker's ssh name comes from `--peer`, the same default as
`scripts/cluster_heartbeat.py`; no host name or address is printed.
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

#: A clock at or above this, under load, is healthy (the cap is 1,900 MHz,
#: #1319; the stuck reports sit at 500-850 MHz).
NORMAL_CLOCK_MHZ = 1500
#: Utilization at or above this counts as "under load". Below it the clock
#: reading means nothing: an idle GB10 parks near 200 MHz.
LOAD_UTIL_PCT = 50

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
#: the tested half. Reads only: cat, nvidia-smi queries, date.
SNAPSHOT = (
    'echo "@@snap"; echo "@@now $(date +%s.%N)";'
    ' for r in /sys/class/rtc/rtc*; do [ -e "$r" ] || continue;'
    ' echo "@@rtc ${r##*/}|$(cat "$r/name" 2>/dev/null)|$(cat "$r/time" 2>/dev/null)'
    '|$(cat "$r/since_epoch" 2>/dev/null)"; done;'
    ' for f in /sys/class/hwmon/hwmon*/fan*_input; do [ -e "$f" ] || continue;'
    " d=${f%/*}; b=${f##*/}; b=${b%_input};"
    ' echo "@@fan ${d##*/}|$(cat "$d/name" 2>/dev/null)|$b'
    '|$(cat "$d/${b}_label" 2>/dev/null)|$(cat "$f" 2>/dev/null)"; done;'
    ' echo "@@query $(nvidia-smi --query-gpu=' + ",".join(QUERY_FIELDS) + ""
    ' --format=csv,noheader,nounits 2>&1 | head -1)";'
    ' echo "@@perf-begin"; nvidia-smi -q -d PERFORMANCE 2>&1; echo "@@perf-end";'
)

CONTEXT = (
    'echo "@@kernel $(uname -r)";'
    ' echo "@@boot_id $(cat /proc/sys/kernel/random/boot_id 2>/dev/null)";'
    ' echo "@@uptime $(cut -d" " -f1 /proc/uptime 2>/dev/null)";'
    " grep -Hn rtcsync /etc/chrony/chrony.conf /etc/chrony/conf.d/* 2>/dev/null"
    ' | sed "s/^/@@rtcsync /";'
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
    time: str
    since_epoch: int | None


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


@dataclass
class NodeOutput:
    kernel: str = ""
    boot_id: str = ""
    uptime_s: float | None = None
    rtcsync: dict[str, Any] = field(default_factory=dict)
    firmware: list[dict[str, str]] = field(default_factory=list)
    firmware_note: str = ""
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


def parse_rtc_line(line: str) -> RtcRead:
    parts = (line.split("|") + ["", "", "", ""])[:4]
    dev, name, time, epoch = (p.strip() for p in parts)
    return RtcRead(dev, name, time, _int(epoch))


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
    for line in text.splitlines():
        if dmi is not None:
            if line.startswith("@@dmi-rc"):
                rc = _int(line.removeprefix("@@dmi-rc"))
                body = "\n".join(dmi)
                if rc == 0:
                    node.firmware = parse_dmidecode(body)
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
        elif tag == "dmi-begin":
            dmi = []
        elif tag == "snap":
            snap = Snapshot()
            node.snapshots.append(snap)
        elif snap is None:
            continue
        elif tag == "now":
            snap.now = _float(rest)
        elif tag == "rtc":
            snap.rtc.append(parse_rtc_line(rest))
        elif tag == "fan":
            snap.fans.append(parse_fan_line(rest))
        elif tag == "query":
            snap.query_raw = rest.strip()
            snap.query = parse_query(rest)
        elif tag == "perf-begin":
            perf = []
    node.rtcsync = parse_rtcsync(rtcsync)
    return node


# --- judgment -------------------------------------------------------------------


def counter_delta(start: int | None, end: int | None) -> int | None:
    """End minus start; None when unknown or when the counter went backwards."""
    if start is None or end is None or end < start:
        return None
    return end - start


def rtc_state(first: RtcRead, second: RtcRead) -> str:
    """running, frozen (did not advance), or unreadable."""
    if first.since_epoch is not None and second.since_epoch is not None:
        return "running" if second.since_epoch > first.since_epoch else "frozen"
    if first.time and second.time:
        return "running" if second.time != first.time else "frozen"
    return "unreadable"


def evaluate(node: NodeOutput) -> dict[str, Any]:
    """The per-node verdict: readings, signatures, classification, warnings."""
    warnings: list[str] = []
    result: dict[str, Any] = {
        "kernel": node.kernel,
        "boot_id": node.boot_id,
        "uptime_s": node.uptime_s,
        "rtcsync": node.rtcsync,
        "firmware": node.firmware,
        "firmware_note": node.firmware_note,
    }
    if len(node.snapshots) < 2:
        result.update(
            classification="inconclusive",
            warnings=["fewer than two snapshots: the probe did not finish"],
            rtc={},
            zero_rpm_fans=[],
            sw_power_capping_delta_us=None,
            sw_power_capping_share=None,
        )
        return result
    a, b = node.snapshots[0], node.snapshots[-1]
    window = (b.now - a.now) if a.now is not None and b.now is not None else None
    result["window_s"] = window

    second_rtc = {r.dev: r for r in b.rtc}
    rtc = {r.dev: rtc_state(r, second_rtc[r.dev]) for r in a.rtc if r.dev in second_rtc}
    result["rtc"] = rtc
    for dev, state in rtc.items():
        if state == "unreadable":
            warnings.append(f"{dev} could not be read: neither frozen nor running")
    if not rtc:
        warnings.append("no RTC readings")
    frozen = [d for d, s in rtc.items() if s == "frozen"]

    fans = a.fans + b.fans
    zero = sorted({f.key for f in fans if f.rpm == 0})
    result["fans"] = [asdict(f) for f in b.fans]
    result["zero_rpm_fans"] = zero
    if not fans:
        warnings.append("no fan sensors found: cannot check for a 0 RPM tach")

    queries = [q for q in (a.query, b.query) if q is not None]
    result["gpu"] = [
        asdict(q) if q else {"raw": s.query_raw}
        for q, s in ((a.query, a), (b.query, b))
    ]
    clock = max((q.clocks_gr_mhz or 0.0 for q in queries), default=None)
    util = max((q.utilization_pct or 0.0 for q in queries), default=None)
    if not queries:
        warnings.append("nvidia-smi --query-gpu gave no reading")
    loaded = util is not None and util >= LOAD_UTIL_PCT
    low_clock = clock is not None and clock < NORMAL_CLOCK_MHZ
    if queries and not loaded:
        warnings.append(
            f"GPU utilization {util:g}% is below {LOAD_UTIL_PCT}%: the clock "
            "reading means something only under load"
        )

    pa, pb = a.perf, b.perf
    delta = counter_delta(
        pa.counters_us.get(SW_CAP_COUNTER) if pa else None,
        pb.counters_us.get(SW_CAP_COUNTER) if pb else None,
    )
    share = delta / (window * 1e6) if delta is not None and window else None
    active = sorted({r for p in (pa, pb) if p for r in p.active_reasons})
    result["sw_power_capping_delta_us"] = delta
    result["sw_power_capping_share"] = share
    result["active_reasons"] = active
    if pa is None or pb is None or not pa.reasons:
        warnings.append("nvidia-smi -q -d PERFORMANCE gave no event reasons")

    ec = bool(frozen or zero)
    sw_cap_active = SW_CAP_REASON in active
    # Both power signs count only under load with a low clock: at idle the
    # counter rises and the flag flickers to Active (head, 2026-12-18).
    pd = loaded and low_clock and (sw_cap_active or bool(delta))
    if ec and pd:
        cls = "both"
    elif ec:
        cls = "ec-latch signature"
    elif pd:
        cls = "power-delivery signature"
    elif loaded and clock is not None and not low_clock:
        cls = "normal"
    else:
        cls = "inconclusive"
    result["classification"] = cls
    result["clock_gr_mhz"] = clock
    result["utilization_pct"] = util
    result["warnings"] = warnings
    return result


def summary_lines(role: str, r: dict[str, Any]) -> list[str]:
    lines = [f"{role}: {r['classification']}"]
    if "clock_gr_mhz" in r:
        share = r.get("sw_power_capping_share")
        lines.append(
            f"  gpu clock {r['clock_gr_mhz']} MHz, util {r['utilization_pct']}%,"
            f" active reasons {r['active_reasons'] or 'none'},"
            f" SW Power Capping +{r['sw_power_capping_delta_us']} us"
            + (f" ({share:.0%} of the window)" if share is not None else "")
        )
    rtc = ", ".join(f"{d} {s}" for d, s in r.get("rtc", {}).items()) or "none"
    fans = ", ".join(
        f"{f['name']}/{f['fan']} {f['rpm']} rpm" for f in r.get("fans", [])
    )
    lines.append(f"  rtc: {rtc}; fans: {fans or 'none'}")
    fw = ", ".join(
        f"{c.get('name')} {c.get('version')}"
        for c in r["firmware"]
        if any(c.get("name", "").startswith(k) for k in SUMMARY_FIRMWARE)
    )
    lines.append(
        f"  kernel {r['kernel']}, rtcsync {'on' if r['rtcsync'].get('active') else 'off'},"
        f" firmware: {fw or r['firmware_note'] or 'none'}"
    )
    lines.extend(f"  WARNING: {w}" for w in r["warnings"])
    return lines


# --- running ------------------------------------------------------------------


def run_probe(peer: str | None, window_s: float) -> tuple[str, str]:
    """(stdout, error) of the probe, run locally or over ssh. Never raises."""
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
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=window_s + 90, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "", f"{type(exc).__name__}"
    err = "" if proc.returncode == 0 else f"rc {proc.returncode}: {proc.stderr[-300:]}"
    return proc.stdout, err


def default_out() -> pathlib.Path:
    stamp = dt.datetime.now(NY).strftime("%Y%m%dT%H%M%S%z")
    return OUT_DIR / f"stuck-clock-capture-{stamp}.json"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--node", choices=("head", "worker", "both"), default="both")
    ap.add_argument("--window", type=float, default=5.0, help="seconds between reads")
    ap.add_argument(
        "--peer", default=DEFAULT_PEER, help="worker ssh name (not printed)"
    )
    ap.add_argument(
        "--out", type=pathlib.Path, help="JSON path (default ~/bench-logs/)"
    )
    args = ap.parse_args(argv)
    if args.window <= 0:
        ap.error("--window must be positive")
    logs.configure()

    roles = ("head", "worker") if args.node == "both" else (args.node,)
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

    path: pathlib.Path = args.out or default_out()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")
    for role, result in doc["nodes"].items():
        for line in summary_lines(role, result):
            logger.info("%s", line)
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
