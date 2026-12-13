"""scripts/cluster_heartbeat.py: the timer-driven cluster heartbeat (#691).

The subprocess and gh boundaries are untested; the parsers, the reason line and
the rendered body are the logic, pinned here so the heartbeat cannot silently
change shape or drop a node.
"""

from __future__ import annotations

import datetime as dt
import pathlib
import platform
import sys
from collections.abc import Callable

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "lib"))

import cluster_heartbeat as hb
import heartbeat as heartbeat_mod
import service_claim
import worker_claim
from videogen import clip_log

EDT = dt.timezone(dt.timedelta(hours=-4), "EDT")
NOW = dt.datetime(2026, 9, 24, 9, 40, tzinfo=EDT)

# Captured from the head, 2026-09-24, idle.
PROBE_IDLE = """gpu=0,3.88,39
mem_kib=121424384
disk_total_b=3940000000000
fans=3600,5400
earlyoom=active
disk_free_b=1267400000000
links_up=4
links_total=4
roce_active=4
"""
PING = """--- 10.0.0.2 ping statistics ---
5 packets transmitted, 5 received, 0% packet loss, time 4005ms
rtt min/avg/max/mdev = 0.110/0.599/1.268/0.493 ms
"""
MACHINE_STATE = (
    "2026-09-24T09:10:35-0400 __main__ INFO Currently on GPU: idle\n"
    "2026-09-24T09:10:35-0400 __main__ INFO VERDICT FREE -- no lock is held\n"
)


def node(power: float) -> hb.Node:
    return hb.Node(
        disk_free_gb=1267.4,
        disk_total_gb=2000.0,
        fans=[2142.0],
        util=90,
        power_w=power,
        temp_c=60,
        mem_gib=13.9,
        earlyoom="active",
        links_up=4,
        links_total=4,
        roce_active=4,
    )


def test_parse_probe_reads_every_field():
    n = hb.parse_probe(PROBE_IDLE)
    assert (n.util, n.power_w, n.temp_c) == (0, 3.88, 39)
    assert n.mem_gib == pytest.approx(115.8, abs=0.05)  # 121424384 KiB, a known value
    assert n.disk_free_gb == pytest.approx(1267.4)  # decimal GB, as df -B1 counts
    assert n.disk_total_gb == pytest.approx(3940.0)
    assert n.fans == [3600, 5400]  # the head's two nvfanread fans, 2026-09-30
    assert (n.earlyoom, n.links_up, n.links_total, n.roce_active) == ("active", 4, 4, 4)


def test_parse_probe_missing_fields_stay_none():
    n = hb.parse_probe("gpu=\nearlyoom=\nfans=\n")
    assert n.power_w is None and n.mem_gib is None and n.earlyoom is None
    assert n.fans == []  # node B before its nvfanread driver
    assert "fans n/a" in hb.node_header("worker", n)


def test_parse_rtt_takes_the_average():
    assert hb.parse_rtt(PING) == 0.599
    assert hb.parse_rtt("100% packet loss") is None


def test_parse_occupant():
    assert hb.parse_occupant(MACHINE_STATE) == "idle"
    assert hb.parse_occupant("") is None


def test_power_reason_idle_pair():
    assert "idle floor" in hb.power_reason(node(4), node(5), "idle")


def test_power_reason_resident_but_low():
    assert "loading" in hb.power_reason(node(4), node(5), "vllm pid 12, 104 GiB")


def test_power_reason_flags_asymmetry():
    assert "Asymmetric" in hb.power_reason(node(45), node(4), "vllm pid 12")


def test_power_reason_single_node_task_is_not_asymmetric():
    # The S4 refresh serves on the head only; the worker idles by design.
    got = hb.power_reason(node(59), node(5), "llama-server pid 1", "head")
    assert got == "Single-Spark task on the head: the worker is idle by design."


def test_power_reason_single_node_on_the_wrong_node_still_flags():
    # The state says the head, but the worker is the one working: a finding.
    got = hb.power_reason(node(4), node(57), "vllm pid 12", "head")
    assert "Asymmetric" in got


def test_power_reason_asymmetry_names_the_fix():
    assert "single_node" in hb.power_reason(node(45), node(4), "vllm pid 12")


def test_power_reason_working():
    assert "working" in hb.power_reason(node(45), node(43), "vllm pid 12")


def render(state: dict, worker: hb.Node | None = None) -> str:
    outlet: dict[str, float | None] = {
        "wall_w": 152.0,
        "worker_wall_w": 143.0,
        "wall_peak_w": 188.0,
        "worker_wall_peak_w": 182.0,
    }
    return hb.render(
        NOW,
        node(51),
        worker or node(44),
        0.43,
        outlet,
        "vllm pid 12, 104 GiB",
        state,
        None,
    )


def test_render_opens_with_the_time_and_names_both_nodes():
    body = render(
        {
            "issue": 711,
            "task": "#711 (glm), 3/30",
            "next": "x",
            "updated": NOW.isoformat(),
        }
    )
    lines = body.splitlines()
    # the operator's order: time first, then the task (2026-09-30)
    assert lines[0] == "**2026-09-24 09:40** — DGX cluster"
    assert lines[2] == "- **Task:** #711 (glm), 3/30 · on GPU: vllm pid 12, 104 GiB"
    assert (
        "- **Sensors:** **head** 51 W, 60 °C, fans 2,100 rpm, 13.9 GiB avail"
        " · **worker** 44 W" in body
    )
    assert "util" not in body  # utilization is not a heartbeat field
    # both outlets and their sum, always (opener §3a)
    assert "**outlet** 152 W + 143 W = 295 W pair (30-min peaks 188 / 182 W)" in body
    assert "RoCE 4/4 ACTIVE, RTT 0.43 ms" in body
    order = [
        "- **Task:**",
        "- **Sensors:**",
        "- **Disk:**",
        "- **PRs:**",
        "- **Next:** x",
        "- **Needs you:** none",
        "- **Questions for you:**",
    ]
    positions = [body.index(o) for o in order]
    assert positions == sorted(positions)


def test_a_loaded_idle_pair_reads_as_idle():
    """10.5 W and 12.2 W: the head and the worker with a two-node model resident
    and no request (#1450). The old 10 W line called 10-14 W working."""
    assert hb.gpus_idle(node(10.5), node(12.2)) is True
    assert "idle floor" in hb.power_reason(node(10.5), node(12.2), "idle")
    assert hb.gpus_idle(node(45), node(12.2)) is False


def test_the_2026_09_30_idle_pair_now_reads_as_working():
    """The #1454 trade. The measured 2026-09-30 idle pair (10 W and 14 W) now
    reads as working: one 13 W floor for the watchdog and the heartbeat puts
    14 W on the working side. A floor high enough to call 14 W idle would
    call a light decode idle too (15.8-17.3 W, #1448). Since 2026-10-23, 8 of
    49 quiet windows peaked between 13 and 20 W, so the heartbeat can miss an
    idle stretch like this one."""
    assert hb.gpus_idle(node(10), node(14)) is False
    assert "Asymmetric" in hb.power_reason(node(10), node(14), "b")


def test_a_light_model_decode_reads_as_working():
    """Inkling 2 Mini decodes at 15.8-17.3 W per GB10 (#1448). The 20 W floor
    called it idle (#1454)."""
    assert hb.gpus_idle(node(15.8), node(16.6)) is False
    assert "working power" in hb.power_reason(node(15.8), node(16.6), "b")


def test_render_reports_an_unreachable_worker():
    w = hb.Node(reachable=False)
    body = render({"issue": 711}, worker=w)
    assert "**worker** UNREACHABLE" in body
    assert "worker unreachable" in body


def test_render_flags_earlyoom_down():
    w = hb.Node(
        util=0,
        power_w=4,
        temp_c=40,
        mem_gib=100,
        earlyoom="inactive",
        links_up=4,
        links_total=4,
        roce_active=4,
    )
    assert "worker inactive — **DOWN" in render({"issue": 711}, worker=w)


def test_render_flags_stale_notes():
    old = (NOW - dt.timedelta(minutes=90)).isoformat()
    assert "last updated its task 90 min ago" in render({"issue": 711, "updated": old})
    fresh = NOW.isoformat()
    assert "Stale" not in render({"issue": 711, "updated": fresh})


def test_write_state_merges_and_reads_back(tmp_path):
    p = tmp_path / "hb.json"
    hb.write_state(p, {"issue": 711, "task": "a"}, NOW)
    s = hb.write_state(p, {"task": "b"}, NOW)
    assert s == {"issue": 711, "task": "b", "updated": "2026-09-24T09:40:00-04:00"}
    assert hb.read_state(p) == s


def test_the_peer_address_is_never_rendered():
    # The post goes to a public issue; only the RTT number may appear.
    body = render({"issue": 711})
    assert "10.0." not in body and "spark-b" not in body


def test_render_shows_disk_free_and_flags_it_below_600_gb():
    body = render({"issue": 711})
    assert "- **Disk:** head 1,267 GB (63% free) · worker 1,267 GB (63% free)" in body
    assert "Disk critical" not in body
    w = node(44)
    w.disk_free_gb = 598.0
    low = render({"issue": 711}, worker=w)
    assert "worker 598 GB (30% free) **(CRITICAL)**" in low
    assert "**Disk critical:** worker below 600 GB free" in low


def test_a_quiet_log_on_the_head_is_flagged():
    """The quiet-log check reaches the cluster too (Codex review, #851)."""
    busy = {"issue": 840, "task": "#840 serving", "updated": NOW.isoformat()}
    outlet: dict[str, float | None] = {}
    args = (NOW, node(51), node(44), 0.43, outlet, "vllm pid 12", busy, None)
    assert "Quiet log" in hb.render(*args, log_age_min=25)
    assert "Quiet log" not in hb.render(*args, log_age_min=5)


# #884: NVIDIA's nvidia-nvme-interrupt-coalescing.service is masked on both
# nodes (docs/dgx-spark-nvme-coalescing.md). A package upgrade or a rebuilt node
# could bring 0x107 back silently; the heartbeat is where that must show.
def test_parse_probe_reads_nvme_coalescing():
    assert hb.parse_probe("nvme_coalescing=00000000\n").nvme_coalescing == 0
    assert hb.parse_probe("nvme_coalescing=0x00000107\n").nvme_coalescing == 0x107
    # No passwordless sudo, or no nvme-cli: unknown, not "off".
    assert hb.parse_probe("nvme_coalescing=\n").nvme_coalescing is None


def test_render_flags_nvme_coalescing_back_on():
    w = node(4)
    w.nvme_coalescing = 0x107
    body = render({"issue": 711}, worker=w)
    assert "**NVMe coalescing ON:** worker (0x107)" in body
    assert "docs/dgx-spark-nvme-coalescing.md" in body


def test_render_is_quiet_when_coalescing_is_off_or_unknown():
    off, unknown = node(4), node(4)
    off.nvme_coalescing = 0
    assert "NVMe coalescing" not in render({"issue": 711}, worker=off)
    assert "NVMe coalescing" not in render({"issue": 711}, worker=unknown)


def test_render_gives_the_inlet_and_each_gpu_rise_over_it():
    """Operator, 2026-10-03: the PWS indoor sensor sits at the DGX's inlet. A
    GPU reading means more as a rise over inlet air than as an absolute."""
    body = hb.render(
        NOW,
        node(51),
        node(44),
        0.43,
        {},
        "vllm pid 12, 104 GiB",
        {"updated": NOW.isoformat()},
        None,
        ambient_f=72.5,
    )
    # node() reads 60 °C; 72.5 °F is 22.5 °C, so each GPU is 37.5 °C over the inlet
    assert "**inlet** 72.5 °F (22.5 °C); GPUs +38 / +38 °C over it" in body


def test_render_inlet_is_na_when_the_sensor_is_silent():
    body = render({"updated": NOW.isoformat()})
    assert "  **inlet** n/a (the PWS indoor sensor gave no reading in 24 h)\n" in body


def test_inlet_line_fresh_point_has_no_time():
    """NOW is 09:40 EDT; a point 10 min old reads as before."""
    at = NOW - dt.timedelta(minutes=10)
    line = hb.inlet_line(68.0, node(51), node(44), at, NOW)
    assert line == "**inlet** 68.0 °F (20.0 °C); GPUs +40 / +40 °C over it"


def test_inlet_line_old_point_gives_the_time_of_its_last_change():
    """#1616: the room held 68.0 °F for over 2 h and the line read n/a. A
    steady room is a reading, so the line keeps the value and gives its age."""
    at = NOW - dt.timedelta(hours=2, minutes=17)  # 07:23 EDT, given in UTC
    line = hb.inlet_line(68.0, node(51), node(44), at.astimezone(dt.UTC), NOW)
    assert line == (
        "**inlet** 68.0 °F (20.0 °C), unchanged for 2 h 17 min (since 07:23);"
        " GPUs +40 / +40 °C over it"
    )


def test_inlet_line_stale_cutoff_is_30_min():
    fresh = hb.inlet_line(68.0, node(51), node(44), NOW - hb.INLET_STALE, NOW)
    old = hb.inlet_line(
        68.0, node(51), node(44), NOW - hb.INLET_STALE - dt.timedelta(seconds=1), NOW
    )
    assert "unchanged" not in fresh
    assert ", unchanged for 30 min (since 09:09);" in old


def test_inlet_line_gives_the_date_of_a_point_from_yesterday():
    """Review of #1616: at 01:00, "since 23:00" reads as a time later today."""
    now = dt.datetime(2026, 12, 2, 1, 0, tzinfo=hb.NEW_YORK)
    at = dt.datetime(2026, 12, 1, 23, 0, tzinfo=hb.NEW_YORK)
    line = hb.inlet_line(68.0, node(51), node(44), at, now)
    assert ", unchanged for 2 h (since Dec 1 23:00);" in line


def test_inlet_line_flags_a_point_from_yesterday_afternoon_as_possibly_stale():
    now = dt.datetime(2026, 12, 2, 12, 0, tzinfo=hb.NEW_YORK)
    at = dt.datetime(2026, 12, 1, 14, 0, tzinfo=hb.NEW_YORK)
    line = hb.inlet_line(68.0, node(51), node(44), at, now)
    assert line == (
        "**inlet** 68.0 °F (20.0 °C), unchanged for 22 h (since Dec 1 14:00),"
        " possibly stale; GPUs +40 / +40 °C over it"
    )


def test_inlet_line_possibly_stale_cutoff_is_6_h():
    """A dead sensor also writes nothing. Over 30 days no steady stretch
    passed 4.68 h, so past 6 h the line says the point may be stale."""
    at6 = NOW - hb.INLET_SUSPECT
    at6_1 = NOW - hb.INLET_SUSPECT - dt.timedelta(minutes=1)
    six = hb.inlet_line(68.0, node(51), node(44), at6, NOW)
    over = hb.inlet_line(68.0, node(51), node(44), at6_1, NOW)
    assert ", unchanged for 6 h (since 03:40); GPUs" in six
    assert ", unchanged for 6 h 1 min (since 03:39), possibly stale; GPUs" in over


def test_render_passes_the_inlet_time():
    body = hb.render(
        NOW,
        node(51),
        node(44),
        0.43,
        {},
        "x",
        {"updated": NOW.isoformat()},
        None,
        ambient_f=68.0,
        ambient_at=NOW - dt.timedelta(hours=3),
    )
    assert "**inlet** 68.0 °F (20.0 °C), unchanged for 3 h (since 06:40);" in body


# --- half a cluster is not an idle cluster (review) --------------------------


def test_an_unreachable_worker_does_not_make_the_pair_idle():
    """The head at 10 W says nothing about a worker nobody could read.

    Both functions used to drop the unreachable node and then judge the head
    alone, so the heartbeat said "Both GPUs read the idle floor" and the idle
    bookkeeping started its clock on half an observation.
    """
    lost = hb.Node(reachable=False)
    assert hb.gpus_idle(node(10), lost) is None
    assert hb.gpus_idle(lost, node(10)) is None
    reason = hb.power_reason(node(10), lost, "idle")
    assert "Both GPUs" not in reason
    assert "worker" in reason and "unreachable" in reason
    assert "head" in reason and "10 W" in reason


def test_a_missing_power_read_on_either_node_is_unknown():
    blind = node(10)
    blind.power_w = None
    assert hb.gpus_idle(node(10), blind) is None
    assert "Both GPUs" not in hb.power_reason(node(10), blind, "idle")


# Operator, 2026-10-22: use outlet power, where it can be read, as the idle
# signal, not GPU watts. On 2026-10-22 a one-Spark run on the worker read the
# head's GPU at 4 W and the worker's between requests at 15 W; the GPU check
# called the pair idle for hours while the worker's outlet read 131-173 W.


def outlet(head_peak, worker_peak):
    return {"wall_peak_w": head_peak, "worker_wall_peak_w": worker_peak}


def test_outlet_decides_idleness_when_both_plugs_read():
    # GPUs both read the idle floor, but the worker's outlet peaked at 182 W.
    assert hb.pair_idle(outlet(57.0, 182.0), node(4), node(15)) is False


def test_both_outlets_at_the_idle_line_are_idle():
    # A loaded but idle Spark peaks at 57-66 W; the line is 90 W.
    assert hb.pair_idle(outlet(66.0, 63.0), node(45), node(45)) is True


def test_a_missing_outlet_falls_back_to_gpu_power():
    # 12 W: the worker idles at up to 12.2 W with a model resident (#1450).
    assert hb.pair_idle(outlet(None, 182.0), node(10), node(12)) is True
    assert hb.pair_idle({}, node(45), node(12)) is False


# --- #1569: the always-loaded units and the rewrite failure share -----------
#
# The FastWan unit on the head (#1559) and the rewrite LLM unit on the worker
# (#1566) run all the time. make_clip falls back to the raw prompt when the
# rewrite LLM is down, so a stopped unit or a down fabric link would make
# every clip raw with nobody told. The heartbeat shows both units and warns.

FASTWAN = "local-llm-videogen-fastwan.service"
A14B = "local-llm-videogen-a14b.service"
REWRITE = "local-llm-videogen-rewrite.service"
#: NOW as a unix time, for the probe's InactiveExitTimestamp.
NOW_S = int(NOW.timestamp())


def unit_probe(unit: str, active: str, sub: str = "running", **extra: str) -> str:
    """What the probe prints for one unit: `systemctl --user show` lines,
    prefixed. Shape read on both nodes, 2026-11-29 (systemd 255)."""
    props = {
        "LoadState": "loaded",
        "ActiveState": active,
        "SubState": sub,
        "InactiveExitTimestamp": f"@{NOW_S - 3600}",
        "NRestarts": "0",
    } | extra
    return "".join(f"unit:{unit}.{k}={v}\n" for k, v in props.items())


def with_unit(n: hb.Node, probe: str) -> hb.Node:
    n.units = hb.parse_probe(probe).units
    return n


def test_the_units_are_defined_once_one_per_node():
    assert [(u.node, u.unit) for u in hb.ALWAYS_LOADED] == [
        ("head", FASTWAN),
        ("head", A14B),
        ("worker", REWRITE),
    ]
    probe = hb.probe(hb.units_on("worker"))
    assert REWRITE in probe and FASTWAN not in probe
    assert probe.startswith(hb.PROBE)  # the shared probe is unchanged


def test_parse_probe_reads_a_unit():
    n = hb.parse_probe(PROBE_IDLE + unit_probe(REWRITE, "active", NRestarts="2"))
    u = n.units[REWRITE]
    assert (u.load, u.active, u.sub, u.restarts) == ("loaded", "active", "running", 2)
    assert u.since == NOW_S - 3600
    # A unit that never left inactive has an empty timestamp: unknown, not 0.
    n = hb.parse_probe(
        unit_probe(REWRITE, "inactive", "dead", InactiveExitTimestamp="")
    )
    assert n.units[REWRITE].since is None


def test_all_units_active():
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    line = hb.units_line(head, worker, NOW)
    assert line == (
        "**Units:** head FastWan (#1559) active, readiness unknown"
        " · worker rewrite LLM (#1566) active, readiness unknown."
    )
    assert hb.unit_alerts(head, worker, NOW) == []
    body = hb.render(NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None)
    assert "- " + line in body
    assert "Unit down" not in body


# --- #1592: the head's video unit is the enabled one ---------------------------


def video_head(fastwan: tuple[str, str], a14b: tuple[str, str]) -> hb.Node:
    """The head with both video units read: (ActiveState, UnitFileState)."""
    probe = unit_probe(FASTWAN, fastwan[0], UnitFileState=fastwan[1]) + unit_probe(
        A14B, a14b[0], UnitFileState=a14b[1]
    )
    return with_unit(node(51), probe)


def test_the_enabled_fastwan_unit_is_the_head_unit():
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    assert hb.units_line(head, worker, NOW) == (
        "**Units:** head FastWan (#1559) active, readiness unknown"
        " · worker rewrite LLM (#1566) active, readiness unknown."
    )
    assert hb.unit_alerts(head, worker, NOW) == []


def test_the_enabled_a14b_unit_is_the_head_unit():
    """After the switch: FastWan disabled and stopped, A14B enabled. No
    warning for the stopped FastWan unit, and the A14B unit's readiness."""
    head = video_head(("inactive", "disabled"), ("active", "enabled"))
    head.units[A14B].ready = hb.parse_ready("200 0.001 1 200")
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    line = hb.units_line(head, worker, NOW)
    assert line.startswith("**Units:** head A14B (#1592) active, answers")
    assert "FastWan" not in line
    assert hb.unit_alerts(head, worker, NOW) == []
    assert hb.serves(head, worker, NOW)["head"] == "A14B (#1592)"
    port, _model = clip_log.video_server(clip_log.A14B_ARM)
    assert hb.target(hb.current(head)[0]) == (port, _model)


def test_no_video_unit_enabled_is_off_on_purpose():
    """Both video units disabled (#1620): the operator's choice, not a fault.
    No warning; the Units line names both as off."""
    head = video_head(("inactive", "disabled"), ("inactive", "disabled"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    line = hb.units_line(head, worker, NOW)
    assert line == (
        "**Units:** head FastWan (#1559) and A14B (#1592) off (disabled)"
        " · worker rewrite LLM (#1566) active, readiness unknown."
    )
    assert hb.video_alerts(head) == []
    assert hb.unit_alerts(head, worker, NOW) == []
    body = hb.render(NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None)
    assert "No video unit" not in body and "Unit down" not in body


# --- #1620: a unit that is not enabled is off on purpose -----------------------


def all_off(rewrite_active: str = "inactive") -> tuple[hb.Node, hb.Node]:
    """The cluster on 2026-12-02: both video units and the rewrite LLM
    stopped and disabled."""
    head = video_head(("inactive", "disabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5), unit_probe(REWRITE, rewrite_active, "dead", UnitFileState="disabled")
    )
    return head, worker


def test_disabled_and_inactive_units_do_not_warn():
    head, worker = all_off()
    assert hb.units_line(head, worker, NOW) == (
        "**Units:** head FastWan (#1559) and A14B (#1592) off (disabled)"
        " · worker rewrite LLM (#1566) off (disabled)."
    )
    assert hb.unit_alerts(head, worker, NOW) == []
    body = hb.render(NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None)
    assert "Unit down" not in body and "No video unit" not in body


def test_a_disabled_unit_that_failed_still_warns():
    """M1 of the #1620 review: a crash of a disabled unit must not be silent."""
    head, worker = all_off("failed")
    assert "worker rewrite LLM (#1566) **failed**" in hb.units_line(head, worker, NOW)
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert alert.startswith("**Unit down:** worker rewrite LLM (#1566) has failed")
    worker = with_unit(
        node(5),
        unit_probe(
            REWRITE,
            "failed",
            "failed",
            Result="start-limit-hit",
            UnitFileState="disabled",
        ),
    )
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert "has failed: start refused (start-limit-hit)" in alert


@pytest.mark.parametrize(
    ("load", "state"),
    [("masked", "masked"), ("masked", "masked-runtime"), ("loaded", "disabled")],
)
def test_the_off_states_are_an_allowlist(load, state):
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5),
        unit_probe(REWRITE, "inactive", "dead", LoadState=load, UnitFileState=state),
    )
    assert f"worker rewrite LLM (#1566) off ({state})" in hb.units_line(
        head, worker, NOW
    )
    assert hb.unit_alerts(head, worker, NOW) == []


@pytest.mark.parametrize("state", ["static", "bad", "indirect", "generated", "linked"])
def test_any_other_unit_file_state_still_warns(state):
    """M2 of the #1620 review: an unknown state is not the operator's intent."""
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5), unit_probe(REWRITE, "inactive", "dead", UnitFileState=state)
    )
    assert "worker rewrite LLM (#1566) **inactive**" in hb.units_line(head, worker, NOW)
    assert len(hb.unit_alerts(head, worker, NOW)) == 1


def test_a_disabled_unit_that_stops_reads_off():
    """`disable --now` passes through `deactivating`: off, not down."""
    head, _ = all_off()
    worker = with_unit(
        node(5),
        unit_probe(REWRITE, "deactivating", "stop-sigterm", UnitFileState="disabled"),
    )
    assert "worker rewrite LLM (#1566) off (disabled)" in hb.units_line(
        head, worker, NOW
    )
    assert hb.unit_alerts(head, worker, NOW) == []
    enabled = with_unit(
        node(5),
        unit_probe(REWRITE, "deactivating", "stop-sigterm", UnitFileState="enabled"),
    )
    assert len(hb.unit_alerts(head, enabled, NOW)) == 1


def test_a_disabled_video_unit_started_by_hand_reads_as_usual():
    """None enabled, but FastWan runs (started by hand): it shows and serves;
    the stopped A14B stays off."""
    head = video_head(("active", "disabled"), ("inactive", "disabled"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    assert hb.units_line(head, worker, NOW) == (
        "**Units:** head FastWan (#1559) active, readiness unknown"
        " · head A14B (#1592) off (disabled)"
        " · worker rewrite LLM (#1566) active, readiness unknown."
    )
    assert hb.serves(head, worker, NOW)["head"] == "FastWan (#1559)"
    assert hb.unit_alerts(head, worker, NOW) == []
    # Its crash warns.
    head = video_head(("failed", "disabled"), ("inactive", "disabled"))
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert alert.startswith("**Unit down:** head FastWan (#1559) has failed")


def test_an_off_unit_does_not_hold_an_operator_stop_open():
    """L1 of the #1620 review: none enabled, a stop names FastWan and the
    rewrite LLM; the stop is over once the rewrite LLM is active again."""
    stop = op_stop(units=[FASTWAN, REWRITE])
    head = video_head(("inactive", "disabled"), ("inactive", "disabled"))
    up = with_unit(
        node(5), unit_probe(REWRITE, "active", ActiveEnterTimestamp=f"@{NOW_S}")
    )
    assert hb.stop_over(stop, head, up) is True
    # Every named unit off: nothing to end the stop.
    head, worker = all_off()
    assert hb.stop_over(stop, head, worker) is False


def test_an_enabled_inactive_unit_still_warns():
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5), unit_probe(REWRITE, "inactive", "dead", UnitFileState="enabled")
    )
    assert "worker rewrite LLM (#1566) **inactive**" in hb.units_line(head, worker, NOW)
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert alert.startswith("**Unit down:** worker rewrite LLM (#1566) is inactive")


def test_an_enabled_unit_in_a_restart_loop_still_warns():
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5),
        unit_probe(
            REWRITE,
            "activating",
            "auto-restart",
            NRestarts="3",
            UnitFileState="enabled",
        ),
    )
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert "is in auto-restart, 3 restarts" in alert


def test_a_disabled_unit_started_by_hand_reads_as_usual():
    """Disabled but running: someone started it, so its state counts."""
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5),
        unit_probe(
            REWRITE,
            "activating",
            "auto-restart",
            NRestarts="1",
            UnitFileState="disabled",
        ),
    )
    assert "**auto-restart, 1 restart**" in hb.units_line(head, worker, NOW)
    assert len(hb.unit_alerts(head, worker, NOW)) == 1


def test_a_not_installed_unit_is_never_off():
    head = video_head(("active", "enabled"), ("inactive", "disabled"))
    worker = with_unit(
        node(5),
        unit_probe(
            REWRITE, "inactive", "dead", LoadState="not-found", UnitFileState=""
        ),
    )
    assert "**not installed**" in hb.units_line(head, worker, NOW)
    assert len(hb.unit_alerts(head, worker, NOW)) == 1


def test_an_unreachable_node_with_disabled_units_is_unknown():
    head, _ = all_off()
    lost = with_unit(
        hb.Node(reachable=False),
        unit_probe(REWRITE, "inactive", "dead", UnitFileState="disabled"),
    )
    assert "worker rewrite LLM (#1566) unknown" in hb.units_line(head, lost, NOW)
    assert hb.unit_alerts(head, lost, NOW) == []
    unread = with_unit(node(51), unit_probe(FASTWAN, "inactive", "dead"))
    # No UnitFileState read: the default arm, warned as before.
    assert "head FastWan (#1559) **inactive**" in hb.units_line(unread, lost, NOW)


def test_a_disabled_unit_is_not_named_in_the_power_reason():
    head, worker = all_off()
    got = hb.power_reason(node(59), worker, "llama-server pid 1", "head", NOW)
    assert got == "Single-Spark task on the head: the worker is idle by design."
    assert hb.not_serving(head, worker, NOW) == {}
    assert hb.serves(head, worker, NOW) == {}
    head.power_w, worker.power_w = 4, 5
    got = hb.power_reason(head, worker, "idle", None, NOW)
    assert got == "Both GPUs read the idle floor: no model is loaded."


def test_both_video_units_enabled_warns():
    head = video_head(("active", "enabled"), ("failed", "enabled"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    line = hb.units_line(head, worker, NOW)
    assert "head FastWan (#1559) active" in line
    assert "head A14B (#1592) **failed**" in line
    alerts = hb.unit_alerts(head, worker, NOW)
    assert alerts[0].startswith("**Both video units enabled on the head:**")


def test_an_unread_enable_state_falls_back_to_the_default_arm():
    """No UnitFileState line (an old probe, a hung bus): the default arm's
    unit, read as before."""
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    assert hb.enabled_video(head) is None
    default = clip_log.VIDEO_UNITS[clip_log.VIDEO_ARM].unit
    assert [s.unit for s in hb.current(head)] == [default, REWRITE]
    assert hb.video_alerts(head) == []


def test_the_probe_reads_the_enable_state():
    assert "UnitFileState" in hb.UNIT_PROPS
    probe = hb.probe(hb.units_on("head"))
    assert probe.count("systemctl --user show") == 2  # one per video unit
    assert probe.count("UnitFileState") == 2


def test_a_failed_worker_unit_warns():
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    worker = with_unit(node(5), unit_probe(REWRITE, "failed", "failed"))
    assert "worker rewrite LLM (#1566) **failed**" in hb.units_line(head, worker, NOW)
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert alert.startswith("**Unit down:** worker rewrite LLM (#1566) has failed")
    assert "raw prompt" in alert
    body = hb.render(NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None)
    assert "- ⚠ **Unit down:** worker rewrite LLM (#1566) has failed" in body


def test_an_inactive_or_missing_unit_warns():
    head = with_unit(node(51), unit_probe(FASTWAN, "inactive", "dead"))
    worker = with_unit(
        node(5), unit_probe(REWRITE, "inactive", "dead", LoadState="not-found")
    )
    line = hb.units_line(head, worker, NOW)
    assert "head FastWan (#1559) **inactive**" in line
    assert "worker rewrite LLM (#1566) **not installed**" in line
    alerts = hb.unit_alerts(head, worker, NOW)
    assert len(alerts) == 2
    assert alerts[0].startswith("**Unit down:** head FastWan (#1559) is inactive")
    assert "no clip can be made" in alerts[0]
    assert "is not installed" in alerts[1]


def test_ssh_failure_reads_unknown_and_does_not_warn():
    """An unreachable worker: its unit is unknown. The node line already says
    UNREACHABLE; a second warning would say nothing new, and a guess is wrong."""
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    worker = hb.Node(reachable=False)
    assert "worker rewrite LLM (#1566) unknown" in hb.units_line(head, worker, NOW)
    assert hb.unit_alerts(head, worker, NOW) == []
    # A reachable node whose systemctl --user gave nothing is unknown too.
    assert "unknown" in hb.units_line(head, node(5), NOW)
    assert hb.unit_alerts(head, node(5), NOW) == []
    body = hb.render(NOW, head, worker, None, {}, "x", {"issue": 1}, None)
    assert "worker rewrite LLM (#1566) unknown" in body


def test_an_unreachable_node_ignores_units_it_holds():
    """A Node marked unreachable is unknown, even with unit lines parsed: the
    reading is not trusted, so it neither warns nor names a served model."""
    lost = with_unit(hb.Node(reachable=False), unit_probe(REWRITE, "failed", "failed"))
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    assert lost.units  # the lines were parsed
    assert "worker rewrite LLM (#1566) unknown" in hb.units_line(head, lost, NOW)
    assert hb.unit_alerts(head, lost, NOW) == []
    served = with_unit(hb.Node(reachable=False), unit_probe(REWRITE, "active"))
    assert hb.serves(head, served) == {"head": "FastWan (#1559)"}


def test_read_node_marks_an_ssh_failure_unreachable(monkeypatch):
    """The ssh boundary: no answer gives an unreachable node, never a crash."""
    monkeypatch.setattr(hb, "_run", lambda cmd, timeout=60: "")
    worker = hb.read_node("peer", hb.units_on("worker"))
    assert worker.reachable is False and worker.units == {}


def test_each_unit_read_has_its_own_short_timeout():
    """A hung user bus must not use up the ssh call and lose the sensors."""
    p = hb.probe(hb.units_on("worker"))
    assert f"timeout -k 2 {hb.UNIT_SHOW_TIMEOUT_S} systemctl --user show {REWRITE}" in p
    assert hb.UNIT_SHOW_TIMEOUT_S < 10  # well inside the 60 s ssh call


def activating(minutes: float, restarts: int = 0, sub: str = "start-pre") -> hb.Node:
    since = f"@{NOW_S - int(minutes * 60)}"
    probe = unit_probe(
        REWRITE, "activating", sub, InactiveExitTimestamp=since, NRestarts=str(restarts)
    )
    return with_unit(node(5), probe)


def test_activating_warns_only_past_15_minutes():
    """The rewrite unit's TimeoutStartSec=900; a healthy start leaves
    `activating` in seconds."""
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    short = activating(3)
    line = hb.units_line(head, short, NOW)
    assert "worker rewrite LLM (#1566) activating 3 min." in line
    assert hb.unit_alerts(head, short, NOW) == []
    assert hb.unit_alerts(head, activating(15), NOW) == []
    [alert] = hb.unit_alerts(head, activating(16), NOW)
    assert "is activating 16 min" in alert


def test_activating_after_an_automatic_restart_warns_at_once():
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    looping = activating(1, restarts=2)
    assert "**activating 1 min, 2 restarts**" in hb.units_line(head, looping, NOW)
    assert len(hb.unit_alerts(head, looping, NOW)) == 1


def test_auto_restart_shows_the_sub_state_and_warns():
    """During RestartSec the unit reads activating/auto-restart: it crashed or
    a start step failed. "activating 0 min" would hide that."""
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    waiting = activating(0, sub="auto-restart")
    assert "worker rewrite LLM (#1566) **auto-restart**" in hb.units_line(
        head, waiting, NOW
    )
    [alert] = hb.unit_alerts(head, waiting, NOW)
    assert "(#1566) is in auto-restart:" in alert


def test_an_active_unit_shows_its_restarts_without_a_warning():
    """A crash the unit recovered from stays visible, with no ⚠."""
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active", NRestarts="1"))
    line = hb.units_line(head, worker, NOW)
    assert "worker rewrite LLM (#1566) active, 1 restart, readiness unknown." in line
    assert hb.unit_alerts(head, worker, NOW) == []


# The rewrite failures. Row shape read from clips.jsonl, 2026-11-29: `time`
# is ISO 8601 with a -0500 offset; rows from before #1566 have no
# `rewrite_outcome` key.


def clip_row(minutes_ago: float, outcome: str | None, reason: str | None = None):
    t = NOW - dt.timedelta(minutes=minutes_ago)
    row: dict[str, object] = {"time": t.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if outcome != "MISSING":
        row["rewrite_outcome"] = outcome
        row["rewrite_reason"] = reason
    return row


def write_clips(tmp_path, rows) -> pathlib.Path:
    import json

    p = tmp_path / "clips.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


DOWN = "server_down: <urlopen error [Errno 111] Connection refused 10.0.0.2>"
OVER_CAP = "over the token cap: the rewrite is 530 tokens; the limit is 512"


def share_of(tmp_path, outcomes: str) -> hb.RewriteShare:
    """Attempts oldest first, one a minute, ending now: "o" ok, "f" failed."""
    rows = [
        clip_row(len(outcomes) - 1 - i, "ok" if c == "o" else "failed", DOWN)
        for i, c in enumerate(outcomes)
    ]
    share = hb.read_rewrite_share(write_clips(tmp_path, rows), NOW)
    assert share is not None
    return share


def test_rewrite_share_counts_only_attempted_rewrites(tmp_path):
    rows = [
        clip_row(10, "ok"),
        clip_row(20, "failed", DOWN),
        clip_row(30, "off", "--no-rewrite"),
        clip_row(40, None),  # stopped before the rewrite step
        clip_row(50, "MISSING"),  # a row from before #1566
        clip_row(60 * 25, "failed", DOWN),  # outside the 24 h window
    ]
    share = hb.read_rewrite_share(write_clips(tmp_path, rows), NOW)
    assert share is not None
    assert (share.ok, share.failed) == (1, 1)
    assert [(a.ok, a.code) for a in share.recent] == [
        (False, "server_down"),
        (True, ""),
    ]


def test_two_failures_in_a_row_warn_with_the_time(tmp_path):
    alert = hb.rewrite_alert(share_of(tmp_path, "oooff"))
    assert alert is not None
    # NOW is 09:40 EDT; the last failure is the newest row.
    assert alert.startswith(
        "**Rewrites failing:** the last make_clip rewrite failed at 09:40, and"
        " 2 of the last 5 failed (server_down 2)"
    )
    assert "10.0." not in alert  # the reason's detail carries the address


def test_the_warning_reads_only_the_last_six_attempts(tmp_path):
    # Eight failures, then 5 ok, then one failure: 1 of the last 6 failed.
    assert hb.rewrite_alert(share_of(tmp_path, "ffffffff" + "ooooo" + "f")) is None
    # The Units line still counts the whole window.
    assert share_of(tmp_path, "ffffffff" + "ooooo" + "f").failed == 9


def test_recovery_clears_the_warning(tmp_path):
    """Failures during a model load after a reboot, then good rewrites: the
    latest ok clears the warning at once, not 24 h later."""
    assert hb.rewrite_alert(share_of(tmp_path, "ff")) is not None
    assert hb.rewrite_alert(share_of(tmp_path, "ffo")) is None
    assert hb.rewrite_alert(share_of(tmp_path, "ffoooo")) is None


def test_a_single_latest_failure_after_five_ok_does_not_warn(tmp_path):
    assert hb.rewrite_alert(share_of(tmp_path, "ooooof")) is None


def test_fewer_than_two_attempts_never_warn(tmp_path):
    assert hb.rewrite_alert(share_of(tmp_path, "f")) is None
    assert hb.rewrite_alert(share_of(tmp_path, "")) is None


def test_the_rows_are_ordered_by_time_not_by_line(tmp_path):
    """Two writers can append out of order; the latest attempt is by time."""
    rows = [clip_row(0, "ok"), clip_row(2, "failed", DOWN), clip_row(1, "failed", DOWN)]
    share = hb.read_rewrite_share(write_clips(tmp_path, rows), NOW)
    assert share is not None and share.recent[-1].ok
    assert hb.rewrite_alert(share) is None


def test_known_harmless_reasons_get_their_own_codes(tmp_path):
    rows = [
        clip_row(2, "failed", OVER_CAP),
        clip_row(1, "failed", "the rewrite's tokens could not be counted: no venv"),
        clip_row(0, "failed", "something new"),
    ]
    alert = hb.rewrite_alert(hb.read_rewrite_share(write_clips(tmp_path, rows), NOW))
    assert alert is not None
    assert "(over_cap 1, count_failed 1, other 1)" in alert


def test_a_missing_or_bad_clips_log_is_no_warning(tmp_path):
    assert hb.read_rewrite_share(tmp_path / "absent.jsonl", NOW) is None
    assert hb.rewrite_alert(None) is None
    bad = tmp_path / "clips.jsonl"
    bad.write_text('not json\n{"time": "garbage", "rewrite_outcome": "failed"}\n[]\n')
    share = hb.read_rewrite_share(bad, NOW)
    assert share is not None and share.ok == share.failed == 0
    assert hb.rewrite_alert(share) is None


def test_a_row_with_no_offset_is_skipped_not_a_crash(tmp_path):
    """A naive `time` cannot be compared with an aware one; it is skipped."""
    rows = [
        {"time": "2026-09-24T09:39:00", "rewrite_outcome": "failed"},
        {"time": "2026-09-24T09:38:00", "rewrite_outcome": "failed"},
        clip_row(0, "ok"),
    ]
    share = hb.read_rewrite_share(write_clips(tmp_path, rows), NOW)
    assert share is not None and (share.ok, share.failed) == (1, 0)


def test_gather_survives_a_naive_clips_row(tmp_path, monkeypatch):
    """gather() end to end, every boundary faked: a naive row must not crash
    the heartbeat."""
    import types

    log = write_clips(
        tmp_path, [{"time": "2026-09-24T09:39:00", "rewrite_outcome": "failed"}]
    )
    monkeypatch.setattr(hb, "CLIPS_LOG", log)
    monkeypatch.setattr(hb, "_run", lambda cmd, timeout=60: "")
    monkeypatch.setattr(service_claim, "held", lambda: None)
    monkeypatch.setattr(heartbeat_mod, "read_prs", list)
    fake = types.ModuleType("dgx_metrics")

    def boom(*_a: object) -> None:
        raise RuntimeError("no gcx in tests")

    fake.wall_power = boom  # type: ignore[attr-defined]
    fake.inlet_air = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dgx_metrics", fake)
    body, _ = hb.gather("peer", "rtt", {"issue": 1}, full=True)
    assert "**Units:**" in body and "Rewrites failing" not in body


def test_render_shows_the_rewrite_count_and_the_warning(tmp_path):
    share = share_of(tmp_path, "ffff")
    head = with_unit(node(51), unit_probe(FASTWAN, "active"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    body = hb.render(
        NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None, rewrites=share
    )
    assert (
        "- **Units:** head FastWan (#1559) active, readiness unknown"
        " · worker rewrite LLM (#1566) active, readiness unknown;"
        " rewrites in 24 h: 0 ok, 4 failed." in body
    )
    assert (
        "- ⚠ **Rewrites failing:** the last make_clip rewrite failed at 09:40" in body
    )
    assert "10.0." not in body


# The power reason names what each node serves (#1569, item 3).


def test_single_node_reason_names_what_the_other_node_serves():
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    head = with_unit(node(59), unit_probe(FASTWAN, "active"))
    got = hb.power_reason(head, worker, "FastWan pid 1", "head", NOW)
    assert got == (
        "Single-Spark task on the head: the worker serves the rewrite LLM (#1566)"
        " and is idle between requests."
    )


def test_single_node_reason_keeps_idle_by_design_for_a_truly_idle_node():
    # No unit read (and so none listed): the old sentence.
    got = hb.power_reason(node(59), node(5), "llama-server pid 1", "head", NOW)
    assert got == "Single-Spark task on the head: the worker is idle by design."


def test_single_node_reason_names_a_down_unit():
    failed = with_unit(node(5), unit_probe(REWRITE, "failed", "failed"))
    got = hb.power_reason(node(59), failed, "llama-server pid 1", "head", NOW)
    assert got == (
        "Single-Spark task on the head: the worker is idle:"
        " its rewrite LLM (#1566) has failed."
    )
    stopped = with_unit(node(5), unit_probe(REWRITE, "inactive", "dead"))
    got = hb.power_reason(node(59), stopped, "llama-server pid 1", "head", NOW)
    assert got.endswith("the worker is idle: its rewrite LLM (#1566) is inactive.")


def test_a_working_node_that_serves_a_unit_is_not_asymmetric():
    """A rewrite request (or a load) on the worker while the head idles."""
    head = with_unit(node(4), unit_probe(FASTWAN, "active"))
    worker = with_unit(node(45), unit_probe(REWRITE, "active"))
    got = hb.power_reason(head, worker, "FastWan pid 1", "head", NOW)
    assert got == (
        "The worker serves the rewrite LLM (#1566) (a request or a load);"
        " the head is at the idle floor."
    )
    # With no unit on the working node, the split is still a finding.
    assert "Asymmetric" in hb.power_reason(head, node(45), "vllm pid 12", None, NOW)


def test_an_idle_pair_names_the_resident_rewrite_llm():
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    got = hb.power_reason(node(4), worker, "idle", None, NOW)
    assert got == (
        "Both GPUs read the idle floor; the worker serves the rewrite LLM (#1566)"
        " and is idle between requests."
    )


def test_an_idle_pair_names_both_servers():
    head = with_unit(node(4), unit_probe(FASTWAN, "active"))
    worker = with_unit(node(5), unit_probe(REWRITE, "active"))
    got = hb.power_reason(head, worker, "idle", None, NOW)
    assert got == (
        "Both GPUs read the idle floor; the head serves FastWan (#1559) and the"
        " worker serves the rewrite LLM (#1566); both are idle between requests."
    )


def test_the_heartbeat_does_not_import_make_clip():
    """cluster_heartbeat reads the clip log's names from videogen.clip_log, a
    stdlib-only module, not from make_clip and its HTTP and claim code."""
    import subprocess

    scripts = pathlib.Path(__file__).resolve().parents[1] / "scripts"
    code = (
        f"import sys; sys.path.insert(0, {str(scripts)!r}); import cluster_heartbeat;"
        " print('videogen.make_clip' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


# --- #1574: no ⚠ Unit down while another holder has the node ----------------
#
# A two-node batch stops both always-loaded units and holds each node's claim
# while its trials run. A stopped unit then is the operator's order, not an
# outage: the Units line says who holds the node and for how long, and no ⚠
# opens the heartbeat for QUIET_MAX_H. A failed unit, a free node, the unit's
# own claim, or a claim that could not be read still warns.

#: The worker's `machine_claim.py status --json` record, read 2026-11-29 while
#: the rewrite unit held the worker (home path and host name redacted).
WORKER_RECORD = (
    '{"busy": true, "lock": {"agent": "local-llm-videogen-rewrite.service",'
    ' "agent_effort": "none", "agent_model": "none", "cwd": "~/git/local-llm",'
    ' "holder_pid": 22545, "holder_start": "Sat Nov 28 22:36:22 2026",'
    ' "hostname": "worker.example", "pid": 22549,'
    ' "service": "local-llm-videogen-rewrite.service", "session_claim": true,'
    ' "started": "2026-11-28T22:36:22-0500",'
    ' "what": "prompt-rewrite LLM for make_clip, always loaded (#1566)"},'
    ' "state": "held", "why": "held by service'
    ' local-llm-videogen-rewrite.service, pid 22545 alive"}'
)
#: The lock's host name in these tests; a real one never enters the repo.
HOST = "worker.example"
#: A two-node batch's claim on a node, as the code writes it:
#: client_container.py names the batch, node_claims.held adds the token, and
#: machine_claim.py acquire -> preflight.acquire_lock writes these fields.
BATCH_WHAT = (
    "two-node batch qwen38fnnvfp4dual2xrc from the client (#680) [batch 3f9c2a71b0de]"
)
BATCH_LOCK: dict[str, object] = {
    "hostname": HOST,
    "pid": 51234,
    "what": BATCH_WHAT,
    "started": "2026-09-24T06:20:00-0400",  # 3 h 20 min before NOW
    "cwd": "/home/someone/git/local-llm",
    "agent": "opus-session",
    "agent_model": "opus",
    "agent_effort": "medium",
    "session_claim": True,
}


def record(state: str, lock: dict | None, busy: bool | None = None) -> str:
    import json

    busy = state != "free" if busy is None else busy
    return json.dumps({"busy": busy, "lock": lock, "state": state, "why": "w"})


def claim_of(text: str) -> hb.Claim | None:
    return hb.parse_probe(PROBE_IDLE + f"claim:{text}\n").claim


def held_by(lock: dict[str, object]) -> hb.Claim | None:
    return claim_of(record("held", lock))


def stopped_worker(claim: hb.Claim | None, active: str = "inactive") -> hb.Node:
    n = with_unit(node(5), unit_probe(REWRITE, active, "dead"))
    n.claim = claim
    return n


HEAD_UP = unit_probe(FASTWAN, "active")


def head_up() -> hb.Node:
    return with_unit(node(51), HEAD_UP)


def test_each_probe_reads_its_claim_with_a_timeout():
    for where in ("head", "worker"):
        p = hb.probe(hb.units_on(where), claim=True)
        assert "machine_claim.py status --json" in p
        assert f"timeout -k 2 {hb.CLAIM_TIMEOUT_S} " in p
        assert "sed 's/^/claim:/'" in p
        # The claim read runs in a subshell: FIND_UV's `exit 127` must not end
        # the probe before it prints anything after it.
        assert "( " in p and ") 2>/dev/null" in p
        # #1669: the heartbeat probe reads only the claim record, not a second
        # machine_state.py survey (whose STATE_MARKER + multiline JSON would be
        # discarded by worker_claim.parse).
        assert "machine_state.py" not in p
        assert worker_claim.STATE_MARKER not in p
    assert "machine_claim" not in hb.probe(hb.units_on("head"))


def test_parse_probe_reads_the_real_worker_record():
    c = claim_of(WORKER_RECORD)
    assert c is not None and c.state == "held" and c.busy is True
    assert c.field("service") == REWRITE
    # The claim line is not a sensor: the other fields still parse.
    n = hb.parse_probe(PROBE_IDLE + f"claim:{WORKER_RECORD}\n")
    assert n.power_w == 3.88 and n.links_up == 4


def test_parse_probe_reads_the_unit_result():
    n = hb.parse_probe(unit_probe(REWRITE, "failed", "failed", Result="exit-code"))
    assert n.units[REWRITE].result == "exit-code"


def test_parse_probe_takes_the_last_record_line():
    n = hb.parse_probe(
        f"claim:{record('free', None)}\nclaim:{record('held', BATCH_LOCK)}\n"
    )
    assert n.claim is not None and n.claim.state == "held"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        '{"state": "held"}',  # no busy
        '{"state": "held", "busy": "yes", "lock": null}',
        '{"state": "held", "busy": true, "lock": "x"}',
    ],
)
def test_a_malformed_record_is_unknown(text):
    assert claim_of(text) is None


def test_no_claim_line_is_unknown():
    assert hb.parse_probe(PROBE_IDLE).claim is None


def test_a_batch_holding_the_worker_quiets_its_stopped_unit():
    worker = stopped_worker(held_by(BATCH_LOCK))
    line = hb.units_line(head_up(), worker, NOW)
    assert (
        "worker rewrite LLM (#1566) stopped (node held 3 h 20 min by two-node"
        " batch qwen38fnnvfp4dual2xrc… [batch 3f9c2a71b0de])" in line
    )
    assert "**" not in line.removeprefix("**Units:**")
    assert hb.unit_alerts(head_up(), worker, NOW) == []


def test_a_failed_unit_under_another_holder_still_warns_and_names_it():
    """After a power loss the batch's claims outlive the batch. At boot the
    unit's start is refused, it hits StartLimitBurst and sits `failed`."""
    worker = with_unit(
        node(5), unit_probe(REWRITE, "failed", "failed", Result="start-limit-hit")
    )
    worker.claim = held_by(BATCH_LOCK)
    line = hb.units_line(head_up(), worker, NOW)
    assert "worker rewrite LLM (#1566) **failed** (node held 3 h 20 min by" in line
    [alert] = hb.unit_alerts(head_up(), worker, NOW)
    assert alert.startswith(
        "**Unit down:** worker rewrite LLM (#1566) has failed: start refused"
        " (start-limit-hit) (node held 3 h 20 min by two-node batch"
    )


def test_a_stop_held_past_a_day_warns():
    lock = dict(BATCH_LOCK, started="2026-09-23T07:40:00-0400")  # 26 h
    worker = stopped_worker(held_by(lock))
    assert "worker rewrite LLM (#1566) **stopped** (node held 26 h by" in (
        hb.units_line(head_up(), worker, NOW)
    )
    [alert] = hb.unit_alerts(head_up(), worker, NOW)
    assert alert.startswith(
        "**Unit stopped 26 h:** worker rewrite LLM (#1566); two-node batch"
    )
    assert alert.endswith("still holds the node. Check that the run is alive.")
    # Exactly a day is still quiet.
    lock = dict(BATCH_LOCK, started="2026-09-23T09:40:00-0400")
    assert hb.unit_alerts(head_up(), stopped_worker(held_by(lock)), NOW) == []


@pytest.mark.parametrize("started", [None, "", "yesterday", "2026-09-24T06:20:00"])
def test_a_claim_with_no_usable_start_still_warns(started):
    lock = dict(BATCH_LOCK)
    if started is None:
        del lock["started"]
    else:
        lock["started"] = started
    worker = stopped_worker(held_by(lock))
    assert "**inactive**" in hb.units_line(head_up(), worker, NOW)
    assert len(hb.unit_alerts(head_up(), worker, NOW)) == 1


def test_a_unit_down_under_its_own_claim_still_warns():
    worker = stopped_worker(claim_of(WORKER_RECORD))
    assert "worker rewrite LLM (#1566) **inactive**." in hb.units_line(
        head_up(), worker, NOW
    )
    assert len(hb.unit_alerts(head_up(), worker, NOW)) == 1


@pytest.mark.parametrize(
    "claim_text",
    [
        record("free", None),  # nobody holds the node
        record("stale", BATCH_LOCK),  # a dead run is not a run
        record("foreign", BATCH_LOCK),
        record("corrupt", {"corrupt": True}),
        "garbage",  # the read failed: unknown
    ],
)
def test_a_unit_down_without_another_live_holder_still_warns(claim_text):
    worker = stopped_worker(claim_of(claim_text))
    assert "worker rewrite LLM (#1566) **inactive**." in hb.units_line(
        head_up(), worker, NOW
    )
    [alert] = hb.unit_alerts(head_up(), worker, NOW)
    assert alert.startswith("**Unit down:** worker rewrite LLM (#1566) is inactive:")


def test_an_unread_claim_still_warns():
    assert len(hb.unit_alerts(head_up(), stopped_worker(None), NOW)) == 1


def test_a_unit_restarting_under_another_holder_still_warns():
    """An auto-restart loop beside a run is the unit fighting the run's claim."""
    worker = with_unit(node(5), unit_probe(REWRITE, "activating", "auto-restart"))
    worker.claim = held_by(BATCH_LOCK)
    assert len(hb.unit_alerts(head_up(), worker, NOW)) == 1


def test_a_not_installed_unit_under_another_holder_still_warns():
    worker = with_unit(
        node(5), unit_probe(REWRITE, "inactive", "dead", LoadState="not-found")
    )
    worker.claim = held_by(BATCH_LOCK)
    assert len(hb.unit_alerts(head_up(), worker, NOW)) == 1


def test_the_holder_falls_back_to_service_then_agent():
    lock = dict(BATCH_LOCK, service="local-llm-other.service", what="")
    line = hb.units_line(head_up(), stopped_worker(held_by(lock)), NOW)
    assert "by local-llm-other.service)" in line
    lock = dict(BATCH_LOCK, what="")
    line = hb.units_line(head_up(), stopped_worker(held_by(lock)), NOW)
    assert "by opus-session)" in line
    lock = dict(BATCH_LOCK, what="", agent="")
    line = hb.units_line(head_up(), stopped_worker(held_by(lock)), NOW)
    assert "by unspecified work)" in line


# The holder text goes to chat and once went to a public issue.


def test_scrub_removes_both_node_names_case_insensitively():
    got = hb.scrub_holder(
        "copied from Spark-A.lan to WORKER and spark-a, worker.example done",
        ("spark-a.lan", HOST),
    )
    assert got == "copied from <host> to <host> and <host>, <host> done"


def test_scrub_does_not_eat_a_label_inside_a_word():
    assert hb.scrub_holder("two-node batch on node", ("node.lan",)) == (
        "two-node batch on <host>"
    )
    assert hb.scrub_holder("nodes and node_x", ("node",)) == "nodes and node_x"


def test_scrub_removes_addresses_home_paths_and_session_ids():
    got = hb.scrub_holder(
        "from /home/someone/git/x via 10.0.0.2, fe80::1%enp1 and 2001:db8::7."
        " see claude.ai/code/session_01AbC-x9 at 09:40 for v0.20.1",
        (),
    )
    assert got == (
        "from ~/git/x via <addr>, <addr> and <addr>."
        " see claude.ai/code/<session> at 09:40 for v0.20.1"
    )


def test_the_head_name_inside_the_worker_lock_is_removed(monkeypatch):
    monkeypatch.setattr(platform, "node", lambda: "Head-Box.lan")
    lock = dict(BATCH_LOCK, what="rank 0 on head-box, rank 1 here")
    line = hb.units_line(head_up(), stopped_worker(held_by(lock)), NOW)
    assert "by rank 0 on <host>, rank 1 here)" in line


def test_trimming_keeps_the_batch_token():
    worker = stopped_worker(held_by(BATCH_LOCK))
    line = hb.units_line(head_up(), worker, NOW)
    held = line.split(" by ", 1)[1].removesuffix(").")
    assert len(held) <= hb.HOLDER_MAX
    assert held.endswith("… [batch 3f9c2a71b0de]")
    other = hb.scrub_holder("x" * 80, ())
    assert len(hb._trim(other)) == hb.HOLDER_MAX
    assert hb._trim(other).endswith("…")


# The head: the same `machine_claim.py status --json` call, run locally.


def head_down(claim: hb.Claim | None) -> hb.Node:
    n = with_unit(node(51), unit_probe(FASTWAN, "inactive", "dead"))
    n.claim = claim
    return n


def worker_up() -> hb.Node:
    return with_unit(node(5), unit_probe(REWRITE, "active"))


def test_a_batch_holding_the_head_quiets_fastwan():
    head = head_down(held_by(BATCH_LOCK))
    assert "head FastWan (#1559) stopped (node held 3 h 20 min by two-node" in (
        hb.units_line(head, worker_up(), NOW)
    )
    assert hb.unit_alerts(head, worker_up(), NOW) == []


def test_fastwan_down_on_a_free_own_or_unknown_head_still_warns():
    own = dict(BATCH_LOCK, service=FASTWAN)
    for claim in (claim_of(record("free", None)), held_by(own), None):
        assert len(hb.unit_alerts(head_down(claim), worker_up(), NOW)) == 1


def test_a_two_node_run_opens_with_no_unit_warning():
    """Both units stopped, both nodes held by the batch: no ⚠ Unit down."""
    head = head_down(held_by(BATCH_LOCK))
    worker = stopped_worker(held_by(BATCH_LOCK))
    body = hb.render(NOW, head, worker, 0.43, {}, "vllm pid 1", {"issue": 1}, None)
    assert "Unit down" not in body
    assert body.count("(node held 3 h 20 min by two-node batch") == 2


def test_gather_wires_both_claims_into_the_units_line(monkeypatch, tmp_path):
    """gather() end to end with every boundary faked: each node's probe asks
    for its claim, the record reaches the Units line, and single_node still
    follows the head's lock (`service_claim.held`)."""
    import types

    # gather() reads the clock: a claim an hour old, inside QUIET_MAX_H.
    started = dt.datetime.now().astimezone() - dt.timedelta(hours=1)
    batch = dict(BATCH_LOCK, started=started.isoformat(timespec="seconds"))
    head_lock = dict(batch, hostname="head.example")
    head_out = PROBE_IDLE.replace("gpu=0,3.88,39", "gpu=90,51,60") + unit_probe(
        FASTWAN, "inactive", "dead"
    )
    worker_out = PROBE_IDLE + unit_probe(REWRITE, "inactive", "dead")
    seen: list[str] = []

    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            seen.append(cmd[-1])
            claim = "claim:" + record("held", head_lock) + "\n"
            return head_out + claim if "claim:" in cmd[-1] else head_out
        if cmd[0] == "ssh":
            seen.append(cmd[-1])
            claim = "claim:" + record("held", batch) + "\n"
            return worker_out + claim if "claim:" in cmd[-1] else worker_out
        return ""

    monkeypatch.setattr(hb, "_run", run)
    monkeypatch.setattr(hb, "CLIPS_LOG", tmp_path / "absent.jsonl")
    monkeypatch.setattr(
        service_claim, "held", lambda: service_claim.Hold(FASTWAN, 1, "x")
    )
    monkeypatch.setattr(heartbeat_mod, "read_prs", list)
    fake = types.ModuleType("dgx_metrics")

    def boom(*_a: object) -> None:
        raise RuntimeError("no gcx in tests")

    fake.wall_power = boom  # type: ignore[attr-defined]
    fake.inlet_air = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dgx_metrics", fake)
    body, _ = hb.gather("peer", "rtt", {"issue": 1}, full=True)
    assert len(seen) == 2 and all("machine_claim.py status --json" in c for c in seen)
    assert "head FastWan (#1559) stopped (node held" in body
    assert "worker rewrite LLM (#1566) stopped (node held" in body
    assert "Unit down" not in body
    # single_node follows the head's lock: the head works, the worker idles.
    assert "Single-Spark task on the head" in body


# --- #1575: an active unit's server must answer ------------------------------
#
# `active` does not mean the server answers: vLLM loads after the unit is
# active (Type=simple), and a hung server stays active. Each node's probe
# GETs /v1/models of its active unit's server and checks the unit's model is
# listed. The ready line shapes below were read 2026-11-29: both servers
# loaded, a closed port, a 404, a listener that never replies, no curl.
# The fourth field is /health's code (vLLM-Omni: 200 {"status":"healthy"};
# vLLM: 200, empty body; vLLM-Omni with a dead engine or stage: 503).

READY_OK = "200 0.000872 1 200"
READY_FAST = "200 0.000312 1 200"
READY_REFUSED = "000 0.000148 0 000"
READY_HUNG = "000 3.002866 0 000"
READY_404 = "404 0.001055 0 200"
READY_OTHER_MODEL = "200 0.000971 0 200"
READY_UNHEALTHY = "200 0.000912 1 503"
READY_HEALTH_HUNG = "200 0.000912 1 000"
READY_NO_CURL = " 0 "


def ready_unit(
    unit: str, ready: str | None, active_min: float = 120, **extra: str
) -> str:
    out = unit_probe(
        unit, "active", ActiveEnterTimestamp=f"@{NOW_S - int(active_min * 60)}", **extra
    )
    return out if ready is None else out + f"ready:{unit}={ready}\n"


def ready_pair(ready: str | None, active_min: float = 120) -> tuple[hb.Node, hb.Node]:
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    worker = with_unit(node(5), ready_unit(REWRITE, ready, active_min))
    return head, worker


def test_parse_ready_reads_the_real_line_shapes():
    assert hb.parse_ready(READY_OK) == hb.Ready(200, 0.000872, True, 200)
    assert hb.parse_ready(READY_REFUSED) == hb.Ready(0, 0.000148, False, 0)
    assert hb.parse_ready(READY_HUNG) == hb.Ready(0, 3.002866, False, 0)
    assert hb.parse_ready(READY_404) == hb.Ready(404, 0.001055, False, 200)
    assert hb.parse_ready(READY_OTHER_MODEL) == hb.Ready(200, 0.000971, False, 200)
    assert hb.parse_ready(READY_UNHEALTHY) == hb.Ready(200, 0.000912, True, 503)
    ok, sick = hb.parse_ready(READY_OK), hb.parse_ready(READY_UNHEALTHY)
    assert ok is not None and ok.answers
    assert sick is not None and not sick.answers


@pytest.mark.parametrize(
    "garbled",
    [
        READY_NO_CURL,
        "200 0.1 1",
        "200 0.1 1 20",
        "200 0.1 1 ok",
        "200 0.1 1 200 extra",
        "",
        "200",
        "200 0.1",
        "200 x 1",
        "20 0.1 1",
        "200 0.1 -1",
        "200 0.1 1 extra",
        "abc 0.1 1",
        "200 nan 1",
        "200 -1 1",
    ],
)
def test_parse_ready_garbled_is_unknown(garbled):
    assert hb.parse_ready(garbled) is None


def test_parse_probe_reads_the_ready_line_and_the_active_time():
    n = hb.parse_probe(PROBE_IDLE + ready_unit(REWRITE, READY_OK, active_min=30))
    u = n.units[REWRITE]
    assert u.ready == hb.Ready(200, 0.000872, True, 200)
    assert u.active_since == NOW_S - 1800
    n = hb.parse_probe(PROBE_IDLE + ready_unit(REWRITE, READY_NO_CURL))
    assert n.units[REWRITE].ready is None and n.units[REWRITE].active == "active"


def test_the_probe_reads_each_active_unit_with_a_timeout():
    """The read GETs only /v1/models, only while the unit is active, with
    curl's own limit and a `timeout -k` backstop, at each unit's port."""
    head = hb.probe(hb.units_on("head"))
    worker = hb.probe(hb.units_on("worker"))
    port, model = clip_log.fastwan_server()
    assert f"curl -s -m {hb.READY_CURL_S}" in head
    assert f"http://127.0.0.1:{port}/health" in head
    # Two curls per video unit; each runs only while its unit is active.
    assert head.count(f"timeout -k 2 {hb.READY_TIMEOUT_S} curl") == 4
    a14b_port, _ = clip_log.video_server(clip_log.A14B_ARM)
    assert f"http://127.0.0.1:{a14b_port}/v1/models" in head
    assert f"is-active -q {A14B} 2>/dev/null; then" in head
    assert f"timeout -k 2 {hb.READY_TIMEOUT_S} curl" in head
    assert f"http://127.0.0.1:{port}/v1/models" in head
    assert f"grep -cF '\"{model}\"'" in head
    assert f"is-active -q {FASTWAN} 2>/dev/null; then" in head
    assert "http://127.0.0.1:8030/v1/models" in worker and "8040" not in worker
    assert f"grep -cF '\"{clip_log.REWRITE_MODEL}\"'" in worker
    assert hb.READY_CURL_S < hb.READY_TIMEOUT_S < 10
    assert "ready:" not in hb.probe()  # no units, no read


def test_the_probe_runs_in_bash_and_prints_one_ready_line(tmp_path):
    """The command itself, with curl and systemctl faked on PATH: one line in
    the strict shape, and a missing curl gives a line that reads unknown."""
    import os
    import stat
    import subprocess

    bindir = tmp_path / "bin"
    bindir.mkdir()

    def tool(name: str, body: str) -> None:
        f = bindir / name
        f.write_text("#!/bin/sh\n" + body + "\n")
        f.chmod(f.stat().st_mode | stat.S_IEXEC)

    tool("systemctl", "exit 0")
    body = '{"object":"list","data":[{"id":"qwen3.6-35b-a3b-nvfp4"}]}'
    tool(
        "curl",
        'case "$*" in *health*) printf 200 ;;'
        f" *) printf '%s\\n200 0.000971' '{body}' ;; esac",
    )
    spec = hb.REWRITE_SPEC
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    cmd = hb.ready_command(spec).removeprefix("; ")
    out = subprocess.run(
        ["bash", "-c", cmd], capture_output=True, text=True, env=env, check=False
    )
    assert out.stdout == f"ready:{REWRITE}=200 0.000971 1 200\n"
    (bindir / "curl").unlink()
    tool("curl", "exit 127")
    out = subprocess.run(
        ["bash", "-c", cmd], capture_output=True, text=True, env=env, check=False
    )
    value = out.stdout.strip().split("=", 1)[1]
    assert hb.parse_ready(value) is None
    tool("systemctl", "exit 3")  # inactive: no request at all
    out = subprocess.run(
        ["bash", "-c", cmd], capture_output=True, text=True, env=env, check=False
    )
    assert out.stdout == ""


def test_a_server_that_answers_shows_its_time():
    head, worker = ready_pair(READY_OK)
    line = hb.units_line(head, worker, NOW)
    assert line == (
        "**Units:** head FastWan (#1559) active, answers in 1 ms"
        " · worker rewrite LLM (#1566) active, answers in 1 ms."
    )
    assert hb.unit_alerts(head, worker, NOW) == []


def test_a_slow_answer_reads_in_seconds():
    head, worker = ready_pair("200 1.25 1 200")
    assert "(#1566) active, answers in 1.2 s." in hb.units_line(head, worker, NOW)
    head, worker = ready_pair(READY_FAST)
    assert "(#1566) active, answers in <1 ms." in hb.units_line(head, worker, NOW)
    head, worker = ready_pair("200 0.0006 1 200")
    assert "(#1566) active, answers in 1 ms." in hb.units_line(head, worker, NOW)


def test_the_slow_answer_reads_in_seconds_too():
    head, worker = ready_pair("200 1.25 1 200")
    assert "(#1566) active, answers in 1.2 s." in hb.units_line(head, worker, NOW)


@pytest.mark.parametrize(
    ("ready", "why"),
    [
        (READY_HUNG, "no reply in 3 s"),
        (READY_REFUSED, "no connection"),
        (READY_404, "HTTP 404"),
        (READY_OTHER_MODEL, "it lists another model"),
        (READY_UNHEALTHY, "health check failed (HTTP 503)"),
        (READY_HEALTH_HUNG, "health check failed (no reply)"),
    ],
)
def test_not_answering_past_20_minutes_warns(ready, why):
    head, worker = ready_pair(ready, active_min=21)
    line = hb.units_line(head, worker, NOW)
    assert "worker rewrite LLM (#1566) **active, not answering**." in line
    [alert] = hb.unit_alerts(head, worker, NOW)
    assert alert.startswith(
        "**Unit not answering:** worker rewrite LLM (#1566) is active 21 min,"
        f" but its server on :8030 does not answer ({why}):"
    )
    assert "raw prompt" in alert
    body = hb.render(NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None)
    assert "- ⚠ **Unit not answering:** worker rewrite LLM (#1566)" in body


def test_not_answering_inside_20_minutes_is_loading_not_a_warning():
    """vLLM loads after the unit is active: the rewrite LLM took 537 s."""
    for minutes in (0, 3, 20):
        head, worker = ready_pair(READY_REFUSED, active_min=minutes)
        line = hb.units_line(head, worker, NOW)
        assert f"(#1566) active, not answering yet ({minutes} min)." in line
        assert hb.unit_alerts(head, worker, NOW) == []


def test_restarts_and_readiness_read_together():
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK, NRestarts="1"))
    worker = with_unit(node(5), ready_unit(REWRITE, READY_OK))
    assert "head FastWan (#1559) active, 1 restart, answers in 1 ms ·" in (
        hb.units_line(head, worker, NOW)
    )


@pytest.mark.parametrize("ready", [None, READY_NO_CURL, "garbage"])
def test_a_missing_or_garbled_read_is_unknown_never_a_warning(ready):
    head, worker = ready_pair(ready, active_min=600)
    line = hb.units_line(head, worker, NOW)
    assert "worker rewrite LLM (#1566) active, readiness unknown." in line
    assert hb.unit_alerts(head, worker, NOW) == []


def test_no_active_time_is_unknown_and_never_warns():
    """Without ActiveEnterTimestamp the grace cannot be judged: unknown."""
    worker = with_unit(
        node(5), unit_probe(REWRITE, "active") + f"ready:{REWRITE}={READY_HUNG}\n"
    )
    assert worker.units[REWRITE].ready is not None
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    assert "(#1566) active, readiness unknown." in hb.units_line(head, worker, NOW)
    assert hb.unit_alerts(head, worker, NOW) == []


#: Long past the grace, so only the unit's state keeps these quiet.
LONG_AGO = f"@{NOW_S - 7200}"


@pytest.mark.parametrize(
    ("active", "sub", "starts"),
    [
        ("failed", "failed", "**Unit down:** worker rewrite LLM (#1566) has failed"),
        (
            "activating",
            "auto-restart",
            "**Unit down:** worker rewrite LLM (#1566) is in",
        ),
        ("activating", "start-pre", None),
    ],
)
def test_a_ready_line_for_a_unit_not_active_changes_nothing(active, sub, starts):
    """Only an `active` unit has a readiness: a stale ready line on a failed,
    restarting or starting unit adds no text and no ⚠ Unit not answering."""
    worker = with_unit(
        node(5),
        unit_probe(
            REWRITE,
            active,
            sub,
            ActiveEnterTimestamp=LONG_AGO,
            InactiveExitTimestamp=f"@{NOW_S - 60}",
        )
        + f"ready:{REWRITE}={READY_REFUSED}\n",
    )
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    alerts = hb.unit_alerts(head, worker, NOW)
    assert not any("not answering" in a for a in alerts)
    if starts is None:
        assert alerts == []
    else:
        [alert] = alerts
        assert alert.startswith(starts)
    assert "answer" not in hb.units_line(head, worker, NOW).split("·")[1]


def test_the_ports_come_from_one_place():
    """make_clip and the heartbeat read the same port and model for each
    server: clip_log for the rewrite LLM, the arm block for FastWan."""
    from videogen import make_clip

    fastwan, _a14b, rewrite = (hb.target(s) for s in hb.ALWAYS_LOADED)
    assert fastwan is not None and rewrite is not None
    arm = clip_log.FASTWAN_ARM
    assert make_clip.default_server(arm=arm) == f"http://127.0.0.1:{fastwan[0]}"
    assert make_clip.server_block(arm=arm)["served_model_name"] == fastwan[1]
    assert make_clip.REWRITE_SERVER.endswith(f":{rewrite[0]}")
    assert make_clip.REWRITE_MODEL == rewrite[1]


# M1: a broken arms file must not stop the heartbeat. FastWan's readiness
# reads unknown; every other line still renders.


def _arms(tmp_path, text: str | None) -> pathlib.Path:
    p = tmp_path / "fast-arms-v1.json"
    if text is not None:
        p.write_text(text)
    return p


BROKEN_ARMS = {
    "missing": None,
    "garbled": '{"servers": {',
    "renamed arm": '{"arms": {"fastwan-t2v-renamed": {"server": "fastwan"}},'
    ' "servers": {"fastwan": {"port": 8040, "served_model_name": "m"}}}',
    "not an object": "[1, 2]",
}


@pytest.mark.parametrize("text", BROKEN_ARMS.values(), ids=BROKEN_ARMS.keys())
def test_a_broken_arms_file_reads_unknown(monkeypatch, tmp_path, text):
    monkeypatch.setattr(clip_log, "FAST_ARMS_FILE", _arms(tmp_path, text))
    fastwan = hb.ALWAYS_LOADED[0]
    assert hb.target(fastwan) is None
    assert hb.ready_command(fastwan) == ""
    head_probe = hb.probe(hb.units_on("head"))
    assert "ready:" not in head_probe and "systemctl --user show" in head_probe
    # The worker's read does not use the arms file.
    assert "ready:" in hb.probe(hb.units_on("worker"))
    head = with_unit(
        node(51), unit_probe(FASTWAN, "active", ActiveEnterTimestamp=LONG_AGO)
    )
    worker = with_unit(node(5), ready_unit(REWRITE, READY_OK))
    body = hb.render(NOW, head, worker, 0.43, {}, "x", {"issue": 1}, None)
    assert "head FastWan (#1559) active, readiness unknown" in body
    assert "worker rewrite LLM (#1566) active, answers in 1 ms" in body
    assert "**Safety:** earlyoom: head active, worker active." in body
    assert "Unit not answering" not in body


def test_set_works_with_no_arms_file(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(clip_log, "FAST_ARMS_FILE", tmp_path / "absent.json")
    state = tmp_path / "hb.json"
    assert hb.main(["--state", str(state), "--set", '{"task": "t"}']) == 0
    assert json.loads(state.read_text())["task"] == "t"


def test_the_heartbeat_imports_with_no_arms_file(tmp_path):
    """Import reads no arms file: with the arms path pointed at a missing
    file before the import, the module imports and answers --help."""
    import subprocess

    scripts = pathlib.Path(__file__).resolve().parents[1] / "scripts"
    absent = tmp_path / "absent.json"
    code = (
        f"import sys, pathlib; sys.path.insert(0, {str(scripts)!r});"
        " import videogen.common as c;"
        f" c.FAST_ARMS_FILE = pathlib.Path({str(absent)!r});"
        " import cluster_heartbeat as hb;"
        " assert hb.clip_log.FAST_ARMS_FILE == c.FAST_ARMS_FILE;"
        " hb.main(['--help'])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    assert "--dry-run" in out.stdout


# L4: an active unit that loads or does not answer is not "serving".


def test_the_power_reason_names_a_unit_that_does_not_answer():
    head = with_unit(node(3.9), ready_unit(FASTWAN, READY_OK))
    worker = with_unit(node(3.9), ready_unit(REWRITE, READY_HUNG, active_min=120))
    assert hb.serves(head, worker, NOW) == {"head": "FastWan (#1559)"}
    reason = hb.power_reason(head, worker, "idle", None, NOW)
    assert reason == (
        "Both GPUs read the idle floor; the head serves FastWan (#1559);"
        " on the worker, its rewrite LLM (#1566) is active but does not answer."
    )


def test_the_power_reason_names_a_unit_that_loads():
    head = with_unit(node(3.9), ready_unit(FASTWAN, READY_OK))
    worker = with_unit(node(40), ready_unit(REWRITE, READY_REFUSED, active_min=3))
    reason = hb.power_reason(head, worker, "vllm pid 1", None, NOW)
    assert reason == (
        "The worker draws working power; its rewrite LLM (#1566) is active but"
        " may still load (3 min); the head is at the idle floor."
    )
    assert "Asymmetric" not in reason


def test_a_single_node_task_names_the_other_nodes_quiet_unit():
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    worker = with_unit(node(3.9), ready_unit(REWRITE, READY_UNHEALTHY))
    reason = hb.power_reason(head, worker, "vllm pid 1", "head", NOW)
    assert reason == (
        "Single-Spark task on the head: the worker is idle: its rewrite LLM"
        " (#1566) is active but does not answer."
    )


def test_an_answering_or_unknown_unit_still_serves():
    for ready in (READY_OK, None):
        head = with_unit(node(3.9), ready_unit(FASTWAN, READY_OK))
        worker = with_unit(node(3.9), ready_unit(REWRITE, ready))
        assert set(hb.serves(head, worker, NOW)) == {"head", "worker"}


def test_gather_wires_both_ready_reads_into_the_units_line(monkeypatch, tmp_path):
    """gather() end to end with every boundary faked: each node's probe asks
    for its own unit's readiness, and both reads reach the Units line."""
    import types

    now_s = int(dt.datetime.now().astimezone().timestamp())
    head_out = PROBE_IDLE + unit_probe(
        FASTWAN, "active", ActiveEnterTimestamp=f"@{now_s - 3600}"
    )
    worker_out = PROBE_IDLE + unit_probe(
        REWRITE, "active", ActiveEnterTimestamp=f"@{now_s - 3600}"
    )
    seen: dict[str, str] = {}

    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            seen["head"] = cmd[-1]
            return head_out + f"ready:{FASTWAN}={READY_OK}\n"
        if cmd[0] == "ssh":
            seen["worker"] = cmd[-1]
            return worker_out + f"ready:{REWRITE}={READY_HUNG}\n"
        return ""

    monkeypatch.setattr(hb, "_run", run)
    monkeypatch.setattr(hb, "CLIPS_LOG", tmp_path / "absent.jsonl")
    monkeypatch.setattr(service_claim, "held", lambda: None)
    monkeypatch.setattr(heartbeat_mod, "read_prs", list)
    fake = types.ModuleType("dgx_metrics")

    def boom(*_a: object) -> None:
        raise RuntimeError("no gcx in tests")

    fake.wall_power = boom  # type: ignore[attr-defined]
    fake.inlet_air = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dgx_metrics", fake)
    body, _ = hb.gather("peer", "rtt", {"issue": 1}, full=True)
    port, _model = clip_log.fastwan_server()
    assert f"127.0.0.1:{port}/v1/models" in seen["head"]
    assert ":8030/" not in seen["head"]
    assert "127.0.0.1:8030/v1/models" in seen["worker"]
    assert f":{port}/" not in seen["worker"]
    assert "head FastWan (#1559) active, answers in 1 ms" in body
    assert "worker rewrite LLM (#1566) **active, not answering**" in body
    assert "⚠ **Unit not answering:** worker rewrite LLM (#1566) is active 1 h" in body


# --- #1579: a stop the operator ordered ----------------------------------------

#: NOW is 09:40 EDT; the stop runs to 13:00 New York time.
UNTIL = "2026-09-24T13:00:00-04:00"
STOP = {"units": [REWRITE], "reason": "operator: two-node batch #1580", "until": UNTIL}


#: When `--set` wrote the key: 08:50, after the units' last start (08:40,
#: unit_probe's InactiveExitTimestamp).
SET_AT = "2026-09-24T08:50:00-04:00"
SET_AT_S = int(dt.datetime.fromisoformat(SET_AT).timestamp())
#: The key as `--set` writes it.
STOPPED = STOP | {"set_at": SET_AT}


def op_stop(**over: object) -> hb.OperatorStop | None:
    return hb.operator_stop({"units_stopped": STOPPED | over}, NOW)


@pytest.mark.parametrize(
    ("value", "why"),
    [
        ([REWRITE], "an object"),
        ({"reason": "r", "until": UNTIL}, "units"),
        (STOP | {"units": []}, "units"),
        (STOP | {"units": REWRITE}, "units"),
        (STOP | {"units": ["local-llm-nope.service"]}, "unknown unit"),
        (STOP | {"units": ["local-llm-videogen-rewrite"]}, "unknown unit"),
        (STOP | {"reason": ""}, "reason"),
        (STOP | {"reason": "   "}, "reason"),
        ({"units": [REWRITE], "until": UNTIL}, "reason"),
        (STOP | {"until": "tomorrow"}, "until"),
        (STOP | {"until": "2026-09-24T13:00:00"}, "offset"),
        (STOP | {"until": "2026-09-24T09:00:00-04:00"}, "future"),
        (STOP | {"until": "2026-09-25T09:41:00-04:00"}, "24 h"),
        (STOP | {"extra": 1}, "unknown key"),
        (STOPPED, "set_at"),
        (STOP | {"until": "9999-12-31T23:59:59-05:00"}, "does not parse"),
    ],
)
def test_check_units_stopped_refuses(value, why):
    with pytest.raises(hb.StopRefused, match=why):
        hb.check_units_stopped(value, NOW)


def test_check_units_stopped_takes_a_good_value():
    hb.check_units_stopped(STOP, NOW)
    hb.check_units_stopped(STOP | {"units": [FASTWAN, A14B, REWRITE]}, NOW)
    hb.check_units_stopped(STOP | {"until": "2026-09-25T09:40:00-04:00"}, NOW)
    hb.check_units_stopped(STOP | {"until": "2026-09-25T09:40:00-0400"}, NOW)


def test_set_refuses_a_bad_stop_and_writes_nothing(tmp_path):
    import json

    state = tmp_path / "hb.json"
    bad = json.dumps({"units_stopped": STOP | {"units": ["nope.service"]}})
    with pytest.raises(SystemExit) as e:
        hb.main(["--state", str(state), "--set", bad])
    assert e.value.code == 2
    assert not state.exists()


def test_set_refuses_a_string_needs_you_and_writes_nothing(tmp_path):
    """The cluster's --set checks the numbered keys too (#1614)."""
    state = tmp_path / "hb.json"
    with pytest.raises(SystemExit) as e:
        hb.main(["--state", str(state), "--set", '{"needs_you": "a gate"}'])
    assert e.value.code == 2
    assert not state.exists()


def test_set_writes_a_good_stop_and_null_clears_it(tmp_path):
    import json

    state = tmp_path / "hb.json"
    future = (dt.datetime.now().astimezone() + dt.timedelta(hours=2)).isoformat()
    good = {"units": [REWRITE], "reason": "operator: stop it", "until": future}
    assert (
        hb.main(["--state", str(state), "--set", json.dumps({"units_stopped": good})])
        == 0
    )
    written = json.loads(state.read_text())["units_stopped"]
    set_at = dt.datetime.fromisoformat(written.pop("set_at"))
    assert written == good
    assert set_at.tzinfo is not None
    assert abs(dt.datetime.now().astimezone() - set_at) < dt.timedelta(minutes=1)
    assert hb.main(["--state", str(state), "--set", '{"units_stopped": null}']) == 0
    assert json.loads(state.read_text())["units_stopped"] is None
    assert hb.operator_stop(json.loads(state.read_text()), NOW) is None


def test_a_malformed_stop_in_the_state_is_ignored():
    assert hb.operator_stop({}, NOW) is None
    assert hb.operator_stop({"units_stopped": None}, NOW) is None
    assert hb.operator_stop({"units_stopped": {"units": [REWRITE]}}, NOW) is None
    assert op_stop(reason="   ") is None
    assert op_stop(until="2026-09-24T13:00:00") is None
    # An until out of range is malformed, not a crash (L3).
    assert op_stop(until="9999-12-31T23:59:59-05:00") is None


def test_a_stop_without_set_at_is_ignored():
    """Only cluster_heartbeat.py --set stamps set_at; heartbeat.py --set
    or a hand edit does not, and the unit then warns."""
    assert hb.operator_stop({"units_stopped": STOP}, NOW) is None
    body = hb.render(
        NOW,
        head_up(),
        stopped_worker(None),
        0.4,
        {},
        "x",
        {"units_stopped": STOP},
        None,
    )
    assert "Unit down" in body and "stopped by the operator" not in body


def test_a_three_day_stop_from_another_writer_is_ignored():
    assert op_stop(until="2026-09-27T09:00:00-04:00") is None
    # set_at long ago, until near: more than 24 h after set_at.
    assert op_stop(set_at="2026-09-22T09:00:00-04:00") is None


def test_a_unit_started_after_the_key_and_stopped_again_warns():
    """Someone started it after the operator's stop; another agent, or
    earlyoom's SIGTERM, stopped it again. That stop is not the operator's."""
    started = SET_AT_S + 600
    worker = with_unit(
        node(5),
        unit_probe(REWRITE, "inactive", "dead", InactiveExitTimestamp=f"@{started}"),
    )
    stop = op_stop()
    assert "stopped by the operator" not in hb.units_line(
        head_up(), worker, NOW, stop=stop
    )
    alerts = hb.unit_alerts(head_up(), worker, NOW, stop=stop)
    assert len(alerts) == 1 and alerts[0].startswith("**Unit down:** worker rewrite")


def test_an_inactive_unit_that_exited_with_an_error_warns():
    worker = with_unit(
        node(5), unit_probe(REWRITE, "inactive", "dead", Result="exit-code")
    )
    alerts = hb.unit_alerts(head_up(), worker, NOW, stop=op_stop())
    assert len(alerts) == 1 and alerts[0].startswith("**Unit down:** worker rewrite")
    worker = with_unit(
        node(5), unit_probe(REWRITE, "inactive", "dead", Result="success")
    )
    assert hb.unit_alerts(head_up(), worker, NOW, stop=op_stop()) == []


def test_an_operator_stop_quiets_the_stopped_unit():
    worker = stopped_worker(None)
    stop = op_stop()
    line = hb.units_line(head_up(), worker, NOW, stop=stop)
    assert (
        "worker rewrite LLM (#1566) stopped by the operator:"
        " operator: two-node batch #1580, until 13:00" in line
    )
    assert "**" not in line.removeprefix("**Units:**")
    assert hb.unit_alerts(head_up(), worker, NOW, stop=stop) == []
    body = hb.render(
        NOW, head_up(), worker, 0.4, {}, "x", {"units_stopped": STOPPED}, None
    )
    assert "stopped by the operator" in body
    assert "Unit down" not in body


def test_the_operator_stop_takes_precedence_over_the_claim_text():
    worker = stopped_worker(held_by(BATCH_LOCK))
    line = hb.units_line(head_up(), worker, NOW, stop=op_stop())
    assert "stopped by the operator: operator: two-node batch #1580" in line
    assert "node held" not in line
    # A claim older than QUIET_MAX_H does not warn while the stop holds.
    old = BATCH_LOCK | {"started": "2026-09-23T06:00:00-0400"}
    worker = stopped_worker(held_by(old))
    assert hb.unit_alerts(head_up(), worker, NOW, stop=op_stop()) == []


def test_an_expired_operator_stop_warns():
    worker = stopped_worker(None)
    stop = op_stop(until="2026-09-24T09:00:00-04:00")
    assert stop is not None
    line = hb.units_line(head_up(), worker, NOW, stop=stop)
    assert "worker rewrite LLM (#1566) **inactive** (operator stop ended 09:00)" in line
    assert hb.unit_alerts(head_up(), worker, NOW, stop=stop) == [
        (
            "**Operator stop ended:** the operator stop for worker rewrite LLM"
            " (#1566) ended at 09:00; start it again or extend the stop."
        )
    ]


def test_a_failed_unit_warns_under_an_operator_stop():
    worker = stopped_worker(None, active="failed")
    stop = op_stop()
    line = hb.units_line(head_up(), worker, NOW, stop=stop)
    assert "worker rewrite LLM (#1566) **failed**" in line
    alerts = hb.unit_alerts(head_up(), worker, NOW, stop=stop)
    assert len(alerts) == 1 and alerts[0].startswith("**Unit down:**")


def test_a_stop_for_one_unit_does_not_quiet_the_other():
    head = with_unit(node(51), unit_probe(FASTWAN, "inactive", "dead"))
    worker = stopped_worker(None)
    stop = op_stop()  # names the rewrite unit only
    line = hb.units_line(head, worker, NOW, stop=stop)
    assert "head FastWan (#1559) **inactive**" in line
    assert "worker rewrite LLM (#1566) stopped by the operator" in line
    alerts = hb.unit_alerts(head, worker, NOW, stop=stop)
    assert len(alerts) == 1
    assert alerts[0].startswith("**Unit down:** head FastWan (#1559)")


def test_a_cleared_stop_warns_as_before():
    worker = stopped_worker(None)
    alerts = hb.unit_alerts(head_up(), worker, NOW, stop=None)
    assert len(alerts) == 1 and alerts[0].startswith("**Unit down:** worker rewrite")
    body = hb.render(
        NOW, head_up(), worker, 0.4, {}, "x", {"units_stopped": None}, None
    )
    assert "Unit down" in body


def test_the_reason_is_scrubbed():
    stop = op_stop(
        reason="operator: copy from worker-b.lan to /home/someone/x via 192.0.2.7"
    )
    worker = stopped_worker(None)
    worker.hostname = "worker-b.lan"
    line = hb.units_line(head_up(), worker, NOW, stop=stop)
    assert "/home/someone" not in line and "192.0.2.7" not in line
    assert "worker-b" not in line and "<host>" in line
    # Also scrubbed when the worker's host name comes only from a held claim.
    stop_claim = op_stop(reason=f"operator: maintenance on {HOST}")
    line_claim = hb.units_line(
        head_up(), stopped_worker(held_by(BATCH_LOCK)), NOW, stop=stop_claim
    )
    assert HOST not in line_claim and "<host>" in line_claim
    # PROBE reads uname -n into Node.hostname.
    assert "hostname=$(uname -n" in hb.PROBE
    assert hb.parse_probe(PROBE_IDLE + "hostname=worker-b\n").hostname == "worker-b"
    assert hb.parse_probe(PROBE_IDLE + "hostname=\n").hostname is None


def test_until_includes_weekday_when_new_york_date_differs():
    """#1595: a stop ending tomorrow at 09:00 must not read 'until 09:00' at 09:40."""
    worker = stopped_worker(None)
    # NOW is Thu 2026-09-24 09:40 EDT; tomorrow 09:00 EDT is Fri.
    tomorrow = op_stop(
        set_at="2026-09-24T09:30:00-0400", until="2026-09-25T09:00:00-0400"
    )
    assert tomorrow is not None
    assert tomorrow.hhmm(NOW) == "Fri 09:00"
    line = hb.units_line(head_up(), worker, NOW, stop=tomorrow)
    assert ", until Fri 09:00." in line
    # Same New York date even when UTC date is tomorrow (22:00 EDT = 02:00 UTC): no weekday.
    late_today = dt.datetime(2026, 9, 24, 21, 0, tzinfo=EDT)
    same_ny = hb.operator_stop(
        {
            "units_stopped": STOPPED
            | {
                "set_at": "2026-09-24T20:00:00-0400",
                "until": "2026-09-25T02:00:00+00:00",
            }
        },
        late_today,
    )
    assert same_ny is not None
    assert same_ny.hhmm(late_today) == "22:00"
    # Expired yesterday: weekday shown in both the Units line and the alert.
    next_day = dt.datetime(2026, 9, 25, 9, 40, tzinfo=EDT)
    expired = op_stop(until="2026-09-24T23:00:00-0400")
    assert expired is not None
    assert "(operator stop ended Thu 23:00)" in hb.units_line(
        head_up(), worker, next_day, stop=expired
    )
    [alert] = hb.unit_alerts(head_up(), worker, next_day, stop=expired)
    assert "ended at Thu 23:00;" in alert


def test_the_stop_is_over_when_every_named_unit_is_active():
    stop = op_stop(units=[FASTWAN, REWRITE])
    up = with_unit(
        node(5), unit_probe(REWRITE, "active", ActiveEnterTimestamp=f"@{NOW_S}")
    )
    head = with_unit(
        node(51),
        unit_probe(
            FASTWAN, "active", ActiveEnterTimestamp=f"@{NOW_S}", UnitFileState="enabled"
        )
        + unit_probe(A14B, "inactive", "dead", UnitFileState="disabled"),
    )
    assert hb.stop_over(stop, head, up) is True
    # Active since before set_at: the key was set while it ran; keep it.
    early = with_unit(
        node(5),
        unit_probe(REWRITE, "active", ActiveEnterTimestamp=f"@{SET_AT_S - 60}"),
    )
    assert hb.stop_over(stop, head, early) is False
    # No ActiveEnterTimestamp read: not known to have started since.
    assert (
        hb.stop_over(stop, head, with_unit(node(5), unit_probe(REWRITE, "active")))
        is False
    )
    assert hb.stop_over(stop, head_up(), stopped_worker(None)) is False
    # An unread unit is not known to be active.
    assert hb.stop_over(stop, head_up(), node(5)) is False
    assert hb.stop_over(None, head_up(), up) is False
    # A disabled FastWan while A14B serves is not the head's unit (#1592).
    head = video_head(("inactive", "disabled"), ("active", "enabled"))
    assert hb.stop_over(stop, head, up) is True


def test_stop_over_keeps_key_when_a_named_video_unit_was_not_read():
    """#1595: when A14B's systemctl show read is missing, enabled_video(head)
    is None and current() falls back to FastWan; stop_over must not drop a
    stop that names a video unit."""
    up = with_unit(
        node(5), unit_probe(REWRITE, "active", ActiveEnterTimestamp=f"@{NOW_S}")
    )
    head_missing_a14b = with_unit(
        node(51),
        unit_probe(
            FASTWAN, "active", ActiveEnterTimestamp=f"@{NOW_S}", UnitFileState="enabled"
        ),
    )
    assert hb.enabled_video(head_missing_a14b) is None
    assert hb.stop_over(op_stop(units=[A14B, REWRITE]), head_missing_a14b, up) is False
    assert (
        hb.stop_over(op_stop(units=[FASTWAN, REWRITE]), head_missing_a14b, up) is False
    )
    # A stop naming only the rewrite unit is unaffected by an unread video unit.
    assert hb.stop_over(op_stop(units=[REWRITE]), head_missing_a14b, up) is True


def _stub_gather_env(monkeypatch, tmp_path, run):
    import types

    monkeypatch.setattr(hb, "_run", run)
    monkeypatch.setattr(hb, "CLIPS_LOG", tmp_path / "absent.jsonl")
    monkeypatch.setattr(service_claim, "held", lambda: None)
    monkeypatch.setattr(heartbeat_mod, "read_prs", list)
    fake = types.ModuleType("dgx_metrics")

    def boom(*_a: object) -> None:
        raise RuntimeError("no gcx in tests")

    fake.wall_power = boom  # type: ignore[attr-defined]
    fake.inlet_air = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dgx_metrics", fake)


def test_gather_drops_a_stop_once_every_named_unit_is_active(monkeypatch, tmp_path):
    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            return PROBE_IDLE + unit_probe(FASTWAN, "active")
        if cmd[0] == "ssh":
            return PROBE_IDLE + unit_probe(
                REWRITE, "active", ActiveEnterTimestamp=f"@{started}"
            )
        return ""

    _stub_gather_env(monkeypatch, tmp_path, run)
    # The key as --set writes it today, and a start after it.
    real_now = dt.datetime.now().astimezone()
    key = {
        "units": [REWRITE],
        "reason": "operator: batch",
        "until": (real_now + dt.timedelta(hours=2)).isoformat(),
        "set_at": (real_now - dt.timedelta(hours=1)).isoformat(),
    }
    started = int(real_now.timestamp()) - 600
    state = {"issue": 1, "units_stopped": key}
    _body, book = hb.gather("peer", "rtt", state, dry_run=True, full=True)
    assert "the timer clears units_stopped at its next run." in _body
    assert "the heartbeat cleared" not in _body
    body, book = hb.gather("peer", "rtt", state, full=True)
    assert book["units_stopped"] is None
    assert (
        "- **Changed:** Operator stop over: worker rewrite LLM (#1566)"
        " active again; the heartbeat cleared units_stopped." in body
    )
    assert REWRITE not in body
    # No stop set: the book does not touch the key.
    _body, book = hb.gather("peer", "rtt", {"issue": 1}, full=True)
    assert "units_stopped" not in book


def test_gather_with_live_stop_and_inactive_unit_does_not_touch_key(
    monkeypatch, tmp_path
):
    """#1595: a live stop over an inactive unit must omit units_stopped from
    book so gather never writes a stale stop back over a concurrent --set."""
    real_now = dt.datetime.now().astimezone()
    set_at_s = int(real_now.timestamp()) - 3600

    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            return (
                PROBE_IDLE
                + unit_probe(FASTWAN, "active", UnitFileState="enabled")
                + unit_probe(A14B, "inactive", "dead", UnitFileState="disabled")
            )
        if cmd[0] == "ssh":
            return PROBE_IDLE + unit_probe(
                REWRITE,
                "inactive",
                "dead",
                InactiveExitTimestamp=f"@{set_at_s - 600}",
                Result="success",
                UnitFileState="enabled",
            )
        return ""

    _stub_gather_env(monkeypatch, tmp_path, run)
    key = {
        "units": [REWRITE],
        "reason": "operator: batch",
        "until": (real_now + dt.timedelta(hours=2)).isoformat(),
        "set_at": (real_now - dt.timedelta(hours=1)).isoformat(),
    }
    body, book = hb.gather("peer", "rtt", {"issue": 1, "units_stopped": key}, full=True)
    assert "units_stopped" not in book
    assert "stopped by the operator: operator: batch" in body
    assert "Operator stop over:" not in body
    assert "Unit down" not in body


def test_gather_drop_note_omits_disabled_fastwan_and_uses_labels(monkeypatch, tmp_path):
    """#1595: when FastWan was named in units_stopped but is disabled while
    A14B serves (or both video units are off), the drop note names only the
    units that came back, using heartbeat labels instead of unit file names."""
    real_now = dt.datetime.now().astimezone()
    started = int(real_now.timestamp()) - 600

    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            return (
                PROBE_IDLE
                + unit_probe(FASTWAN, "inactive", "dead", UnitFileState="disabled")
                + unit_probe(A14B, "active", UnitFileState="enabled")
            )
        if cmd[0] == "ssh":
            return PROBE_IDLE + unit_probe(
                REWRITE,
                "active",
                ActiveEnterTimestamp=f"@{started}",
                UnitFileState="enabled",
            )
        return ""

    _stub_gather_env(monkeypatch, tmp_path, run)
    key = {
        "units": [FASTWAN, REWRITE],
        "reason": "operator: batch",
        "until": (real_now + dt.timedelta(hours=2)).isoformat(),
        "set_at": (real_now - dt.timedelta(hours=1)).isoformat(),
    }
    body, book = hb.gather("peer", "rtt", {"issue": 1, "units_stopped": key}, full=True)
    assert book["units_stopped"] is None
    assert (
        "- **Changed:** Operator stop over: worker rewrite LLM (#1566)"
        " active again; the heartbeat cleared units_stopped." in body
    )
    assert "FastWan" not in body
    assert FASTWAN not in body and REWRITE not in body


def test_main_drop_does_not_erase_a_stop_set_during_gather(monkeypatch, tmp_path):
    """#1595: main compares and drops units_stopped inside write_state's lock
    so a concurrent --set during gather survives."""
    import json

    real_now = dt.datetime.now().astimezone()
    old_stop = {
        "units": [REWRITE],
        "reason": "operator: old batch",
        "until": (real_now + dt.timedelta(hours=2)).isoformat(),
        "set_at": (real_now - dt.timedelta(hours=1)).isoformat(),
    }
    new_stop = {
        "units": [REWRITE],
        "reason": "operator: new batch",
        "until": (real_now + dt.timedelta(hours=3)).isoformat(),
        "set_at": real_now.isoformat(),
    }
    state_path = tmp_path / "hb.json"
    hb.write_state(state_path, {"issue": 1, "units_stopped": old_stop}, real_now)

    def racing_gather(peer, rtt, state, dry_run=False, full=False):
        # Simulate --set landing while gather's probes are in flight.
        hb.write_state(state_path, {"units_stopped": new_stop}, real_now)
        return "**2026-09-24 09:40** — DGX cluster", {"units_stopped": None}

    monkeypatch.setattr(hb, "gather", racing_gather)
    assert hb.main(["--state", str(state_path)]) == 0
    saved = json.loads(state_path.read_text())
    assert saved["units_stopped"] == new_stop
    assert "heartbeat_at" in saved

    # Without a concurrent --set, main drops the stop as expected.
    monkeypatch.setattr(
        hb,
        "gather",
        lambda peer, rtt, state, dry_run=False, full=False: (
            "**2026-09-24 09:40** — DGX cluster",
            {"units_stopped": None},
        ),
    )
    assert hb.main(["--state", str(state_path)]) == 0
    assert json.loads(state_path.read_text())["units_stopped"] is None


# --- daily preflight service (#1625) ------------------------------------------


def test_probe_reads_daily_preflight_only_when_requested():
    p = hb.probe(hb.units_on("head"), preflight=True)
    assert f"systemctl --user is-failed {hb.PREFLIGHT_UNIT}" in p
    assert f"timeout -k {hb.KILL_AFTER_S} {hb.UNIT_SHOW_TIMEOUT_S} " in p
    assert hb.PREFLIGHT_UNIT not in hb.probe(hb.units_on("head"))
    assert hb.PREFLIGHT_UNIT not in hb.probe(hb.units_on("worker"))


def test_parse_probe_reads_preflight_state():
    assert hb.parse_probe(PROBE_IDLE + "preflight=failed\n").preflight == "failed"
    assert hb.parse_probe(PROBE_IDLE + "preflight=inactive\n").preflight == "inactive"
    assert hb.parse_probe(PROBE_IDLE + "preflight=\n").preflight is None
    assert hb.parse_probe(PROBE_IDLE).preflight is None


def test_render_warns_only_when_daily_preflight_failed():
    head_fail = hb.parse_probe(PROBE_IDLE + "preflight=failed\n")
    body = hb.render(NOW, head_fail, node(5), 0.4, {}, "idle", {"issue": 1}, None)
    assert "**Daily preflight failed:**" in body
    assert hb.PREFLIGHT_UNIT in body

    for state in ("inactive", "active", "not-found", ""):
        head_ok = hb.parse_probe(PROBE_IDLE + f"preflight={state}\n")
        ok_body = hb.render(NOW, head_ok, node(5), 0.4, {}, "idle", {"issue": 1}, None)
        assert "**Daily preflight failed:**" not in ok_body

    unreachable = hb.parse_probe(PROBE_IDLE + "preflight=failed\n")
    unreachable.reachable = False
    unreach_body = hb.render(
        NOW, unreachable, node(5), 0.4, {}, "idle", {"issue": 1}, None
    )
    assert "**Daily preflight failed:**" not in unreach_body


def test_gather_surfaces_a_failed_daily_preflight(monkeypatch, tmp_path):
    import types

    seen_head_cmd: list[str] = []

    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            seen_head_cmd.append(cmd[2])
            return PROBE_IDLE + unit_probe(FASTWAN, "active") + "preflight=failed\n"
        if cmd[0] == "ssh":
            return PROBE_IDLE + unit_probe(REWRITE, "active")
        return ""

    monkeypatch.setattr(hb, "_run", run)
    monkeypatch.setattr(hb, "CLIPS_LOG", tmp_path / "absent.jsonl")
    monkeypatch.setattr(service_claim, "held", lambda: None)
    monkeypatch.setattr(heartbeat_mod, "read_prs", list)
    fake = types.ModuleType("dgx_metrics")
    fake.wall_power = lambda _w: {}  # type: ignore[attr-defined]
    fake.inlet_air = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dgx_metrics", fake)

    body, _book = hb.gather("peer", "rtt", {"issue": 1}, dry_run=True, full=True)
    assert seen_head_cmd and hb.PREFLIGHT_UNIT in seen_head_cmd[0]
    assert "**Daily preflight failed:**" in body


# --- sustained readiness unknown alert (#1588) --------------------------------


def test_readiness_unknown_counts_warns_after_six_ticks_and_resets():
    """#1588: count consecutive UNKNOWN reads per unit, warn at 6 ticks (or
    1 h across >= 2 reads), and reset on any valid readiness read or stop."""
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    worker_unknown = with_unit(node(5), ready_unit(REWRITE, READY_NO_CURL))
    state: dict[str, object] = {}

    for tick in range(1, 6):
        t = NOW + dt.timedelta(minutes=10 * (tick - 1))
        unknown = hb.readiness_unknown_updates(state, head, worker_unknown, t)
        assert unknown == {
            REWRITE: {"count": tick, "since": NOW.isoformat(timespec="seconds")}
        }
        state = {"readiness_unknown": unknown}
        assert hb.readiness_unknown_alerts(state, head, worker_unknown, t) == []

    # 6th consecutive unknown tick warns and preserves the initial timestamp.
    t6 = NOW + dt.timedelta(minutes=50)
    unknown6 = hb.readiness_unknown_updates(state, head, worker_unknown, t6)
    assert unknown6 == {
        REWRITE: {"count": 6, "since": NOW.isoformat(timespec="seconds")}
    }
    state = {"readiness_unknown": unknown6}
    [alert] = hb.readiness_unknown_alerts(state, head, worker_unknown, t6)
    assert alert.startswith(
        "**Readiness probe unknown:** readiness probe for worker rewrite LLM"
        " (#1566) has read unknown since 09:40 (6 ticks)."
    )
    body = hb.render(t6, head, worker_unknown, 0.4, {}, "idle", state, None)
    assert f"⚠ {alert}" in body

    # Any valid readiness read (answers, loading, not answering) resets the count.
    for good in (READY_OK, READY_REFUSED, READY_HUNG):
        worker_good = with_unit(
            node(5),
            ready_unit(REWRITE, good, active_min=5 if good == READY_REFUSED else 120),
        )
        assert hb.readiness_unknown_updates(state, head, worker_good, t6) == {}
        assert hb.readiness_unknown_alerts(state, head, worker_good, t6) == []

    # Stopping the unit also clears the streak.
    assert hb.readiness_unknown_updates(state, head, stopped_worker(None), t6) == {}


def test_readiness_unknown_warns_after_one_hour_on_30min_timer_but_never_on_one_tick():
    """On the 30-min systemd timer, 3 ticks span 60 min and warn; a single
    unknown read never warns even after an hour."""
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    worker_unknown = with_unit(node(5), ready_unit(REWRITE, READY_NO_CURL))

    # 1 tick, even evaluated 2 h later: never alarms.
    one = {
        "readiness_unknown": {
            REWRITE: {"count": 1, "since": NOW.isoformat(timespec="seconds")}
        }
    }
    assert (
        hb.readiness_unknown_alerts(
            one, head, worker_unknown, NOW + dt.timedelta(hours=2)
        )
        == []
    )

    # 30-min timer ticks: 09:40 (1), 10:10 (2, 30 min -> quiet), 10:40 (3, 60 min -> warns).
    state: dict[str, object] = {}
    for minutes, expect_warn in ((0, False), (30, False), (60, True)):
        t = NOW + dt.timedelta(minutes=minutes)
        state = {
            "readiness_unknown": hb.readiness_unknown_updates(
                state, head, worker_unknown, t
            )
        }
        alerts = hb.readiness_unknown_alerts(state, head, worker_unknown, t)
        assert bool(alerts) is expect_warn
        if expect_warn:
            assert "has read unknown since 09:40 (3 ticks)" in alerts[0]

    # When `since` was on a previous New York date, include the date.
    next_day = NOW + dt.timedelta(days=1)
    [dated] = hb.readiness_unknown_alerts(state, head, worker_unknown, next_day)
    assert "has read unknown since Sep 24 09:40 (3 ticks)" in dated


def test_readiness_unknown_holds_streak_when_node_is_unreachable():
    head = with_unit(node(51), ready_unit(FASTWAN, READY_OK))
    down = node(5)
    down.reachable = False
    state = {
        "readiness_unknown": {
            REWRITE: {"count": 4, "since": NOW.isoformat(timespec="seconds")}
        }
    }
    later = NOW + dt.timedelta(minutes=10)
    assert (
        hb.readiness_unknown_updates(state, head, down, later)
        == state["readiness_unknown"]
    )
    assert hb.readiness_unknown_alerts(state, head, down, later) == []


def test_gather_tracks_warns_and_clears_readiness_unknown(monkeypatch, tmp_path):
    """gather() end to end: persists readiness_unknown in book, warns on the
    6th unknown tick, and clears the key to None once the server answers."""
    worker_ready = [READY_NO_CURL]

    def run(cmd, timeout=60):
        if cmd[0] == "bash":
            return PROBE_IDLE + ready_unit(FASTWAN, READY_OK)
        if cmd[0] == "ssh":
            return PROBE_IDLE + ready_unit(REWRITE, worker_ready[0])
        return ""

    _stub_gather_env(monkeypatch, tmp_path, run)
    real_now = dt.datetime.now().astimezone()
    prior_since = (real_now - dt.timedelta(minutes=50)).isoformat(timespec="seconds")
    state = {
        "issue": 1,
        "readiness_unknown": {REWRITE: {"count": 5, "since": prior_since}},
    }
    body, book = hb.gather("peer", "rtt", state)
    assert book["readiness_unknown"] == {REWRITE: {"count": 6, "since": prior_since}}
    assert (
        "⚠ **Readiness probe unknown:** readiness probe for worker rewrite LLM (#1566)"
        in body
    )

    # Recovery clears the persisted state key and drops the warning.
    worker_ready[0] = READY_OK
    body2, book2 = hb.gather(
        "peer", "rtt", {"issue": 1, "readiness_unknown": book["readiness_unknown"]}
    )
    assert book2["readiness_unknown"] is None
    assert "**Readiness probe unknown:**" not in body2


# --- #1593: A14B ExecStartPost failure wording and 0-min readiness grace -----


def test_exec_start_post_failure_names_step_instead_of_start_refused():
    """#1593: when A14B's second ExecStartPost (lora_check.py) fails, the
    heartbeat names that ExecStartPost step instead of saying 'start refused
    (start-limit-hit)' like a #1574 claim conflict."""
    assert "ExecStartPost" in hb.UNIT_PROPS
    post_claim_ok = (
        f"unit:{A14B}.ExecStartPost={{ path=/home/evan/.local/bin/uv ; "
        "argv[]=/home/evan/.local/bin/uv run --frozen --no-sync python "
        "scripts/machine_claim.py acquire ; ignore_errors=no ; "
        "code=exited ; status=0/SUCCESS }\n"
    )
    post_lora_fail = (
        f"unit:{A14B}.ExecStartPost={{ path=/home/evan/.local/bin/uv ; "
        "argv[]=/home/evan/.local/bin/uv run --frozen --no-sync python "
        "scripts/videogen/lora_check.py --arm wan-t2v-4step ; ignore_errors=no ; "
        "code=exited ; status=1/FAILURE }\n"
    )
    head = hb.parse_probe(
        PROBE_IDLE
        + unit_probe(FASTWAN, "inactive", "dead", UnitFileState="disabled")
        + unit_probe(
            A14B,
            "failed",
            "failed",
            Result="start-limit-hit",
            UnitFileState="enabled",
        )
        + post_claim_ok
        + post_lora_fail
    )
    assert head.units[A14B].failed_post == "lora_check.py"
    worker = with_unit(node(5), unit_probe(REWRITE, "active", UnitFileState="enabled"))
    (alert,) = hb.unit_alerts(head, worker, NOW)
    assert "has failed: ExecStartPost lora_check.py failed (start-limit-hit)" in alert
    assert "start refused" not in alert

    # When ExecStartPost never ran (ExecStartPre refused on claim conflict),
    # wording stays "start refused (start-limit-hit)".
    post_never_ran = (
        f"unit:{A14B}.ExecStartPost={{ path=/home/evan/.local/bin/uv ; "
        "argv[]=/home/evan/.local/bin/uv run --frozen --no-sync python "
        "scripts/videogen/lora_check.py --arm wan-t2v-4step ; ignore_errors=no ; "
        "code=(null) ; status=0/0 }\n"
    )
    head_pre = hb.parse_probe(
        PROBE_IDLE
        + unit_probe(FASTWAN, "inactive", "dead", UnitFileState="disabled")
        + unit_probe(
            A14B,
            "failed",
            "failed",
            Result="start-limit-hit",
            UnitFileState="enabled",
        )
        + post_never_ran
    )
    assert head_pre.units[A14B].failed_post is None
    (alert_pre,) = hb.unit_alerts(head_pre, worker, NOW)
    assert "has failed: start refused (start-limit-hit)" in alert_pre


def test_a14b_has_zero_readiness_grace_while_fastwan_keeps_twenty_min():
    """#1593: A14B is already loaded when it becomes active (ExecStartPost
    waits for /v1/models), so a hang 1 minute after activation warns at once
    instead of waiting 20 min."""
    one_min_ago = int((NOW - dt.timedelta(minutes=1)).timestamp())
    worker = with_unit(
        node(5),
        unit_probe(REWRITE, "active", UnitFileState="enabled")
        + f"ready:{REWRITE}={READY_OK}\n",
    )

    # A14B active for 1 min and not answering -> warns immediately.
    head_a14b = hb.parse_probe(
        PROBE_IDLE
        + unit_probe(FASTWAN, "inactive", "dead", UnitFileState="disabled")
        + unit_probe(
            A14B,
            "active",
            "running",
            ActiveEnterTimestamp=f"@{one_min_ago}",
            UnitFileState="enabled",
        )
        + f"ready:{A14B}=000 3.001 0 000\n"
    )
    assert "**Units:** head A14B (#1592) **active, not answering**" in hb.units_line(
        head_a14b, worker, NOW
    )
    alerts = hb.unit_alerts(head_a14b, worker, NOW)
    assert len(alerts) == 1 and "**Unit not answering:** head A14B (#1592)" in alerts[0]

    # FastWan active for 1 min and not answering -> still loading, no warning.
    head_fastwan = hb.parse_probe(
        PROBE_IDLE
        + unit_probe(
            FASTWAN,
            "active",
            "running",
            ActiveEnterTimestamp=f"@{one_min_ago}",
            UnitFileState="enabled",
        )
        + f"ready:{FASTWAN}=000 0.002 0 000\n"
        + unit_probe(A14B, "inactive", "dead", UnitFileState="disabled")
    )
    assert "not answering yet (1 min)" in hb.units_line(head_fastwan, worker, NOW)
    assert hb.unit_alerts(head_fastwan, worker, NOW) == []


# --- the compact heartbeat, the default (operator, 2026-12-12) -----------------

#: Outlet 30-min peaks: the head works, the worker idles (S1, 2026-12-12).
SINGLE_OUTLET: dict[str, float | None] = {
    "wall_w": 106.0,
    "worker_wall_w": 48.0,
    "wall_peak_w": 136.0,
    "worker_wall_peak_w": 62.0,
}
IDLE_OUTLET: dict[str, float | None] = {
    "wall_w": 50.0,
    "worker_wall_w": 47.0,
    "wall_peak_w": 54.0,
    "worker_wall_peak_w": 50.0,
}


def at(minutes: float) -> str:
    """NOW plus `minutes`, as the state file writes it."""
    return (NOW + dt.timedelta(minutes=minutes)).isoformat(timespec="seconds")


BUSY_SINGLE = {
    "issue": 1711,
    "task": "S1 (#1711) Inkling 2 Mini, head: rh-r1 41/42",
    "single_node": "head",
    "started_at": at(-314),
    "eta": "2026-09-25T06:30:00-04:00",
    "updated": at(-5),
    "notes": ["trial 3 timed out"],
    "next": ["land S1 rows"],
}
IDLE_REASON = {
    "task": "idle: queue empty until the 11:00 queue check",
    "started_at": at(-40),
    "eta": at(80),
    "updated": at(-5),
}


def both(
    state: dict,
    head: hb.Node | None = None,
    worker: hb.Node | None = None,
    outlet: dict[str, float | None] | None = None,
    **kw: object,
) -> tuple[str, str]:
    """(the long form, the compact form) of one reading."""
    args: dict = {
        "rtt_ms": 0.43,
        "outlet": SINGLE_OUTLET if outlet is None else outlet,
        "occupant": "vllm pid 12, 104 GiB",
        "ambient_f": 70.5,
        "ambient_at": NOW,
    } | kw
    h = head or node(59)
    w = worker or node(5)
    common = (NOW, h, w, args.pop("rtt_ms"), args.pop("outlet"), args.pop("occupant"))
    pr_alerts = args.pop("pr_alerts", ())
    full = hb.render(*common, state, None, **args)
    compact = hb.render_compact(*common, state, None, pr_alerts=pr_alerts, **args)
    return full, compact


def test_compact_a_busy_single_spark_task():
    _, body = both(BUSY_SINGLE)
    assert body == (
        "**2026-09-24 09:40** — DGX cluster\n"
        "\n"
        "- **Task:** S1 (#1711) Inkling 2 Mini, head: rh-r1 41/42"
        " · running 5h 14m · ETA Fri 06:30\n"
        "- **Load:** head in use (136 W 30-min peak) · worker idle (62 W 30-min peak)"
        " (single-Spark task on the head)\n"
        "- **Disk:** head 1,267 GB · worker 1,267 GB"
    )


def test_compact_both_nodes_idle_with_a_reason():
    _, body = both(IDLE_REASON, node(4), node(5), IDLE_OUTLET)
    assert body == (
        "**2026-09-24 09:40** — DGX cluster\n"
        "\n"
        "- **Task:** idle: queue empty until the 11:00 queue check"
        " · idle for 40m · ETA 11:00\n"
        "- **Load:** head idle (54 W 30-min peak) · worker idle (50 W 30-min peak)\n"
        "- **Disk:** head 1,267 GB · worker 1,267 GB"
    )


def test_compact_one_flag():
    _, body = both(BUSY_SINGLE | {"updated": at(-90)})
    assert body.splitlines()[5:] == [
        (
            "- ⚠ **Stale state:** the session last updated its task 90 min ago."
            " It may be stuck."
        )
    ]


def test_compact_needs_you_and_questions_only_when_there_are_any():
    asks = {"needs_you": ["#1412: accept the Hugging Face gate"]}
    _, body = both(IDLE_REASON | asks, node(4), node(5), IDLE_OUTLET)
    assert body.splitlines()[5:] == [
        "- **Needs you:**",
        "  1. #1412: accept the Hugging Face gate",
    ]
    _, body = both(
        IDLE_REASON | {"questions": ["#451: approve the 115 GB download?"]},
        node(4),
        node(5),
        IDLE_OUTLET,
    )
    assert body.splitlines()[5:] == [
        "- **Questions:**",
        "  1. #451: approve the 115 GB download?",
    ]
    _, body = both(IDLE_REASON | {"needs_you": [], "questions": [""]})
    assert "Needs you" not in body and "Questions" not in body


def test_compact_is_short_and_signed():
    """At most 6 lines with no flag and no ask; the Stop hook verifies both
    forms (heartbeat_gate.py calls heartbeat.verify)."""
    full, compact = both(BUSY_SINGLE)
    signed = heartbeat_mod.sign(compact, "scripts/cluster_heartbeat.py")
    assert len([ln for ln in signed.splitlines() if ln.strip()]) <= 6
    assert heartbeat_mod.verify(signed) is None
    assert heartbeat_mod.verify(heartbeat_mod.sign(full, "x")) is not None  # no script
    assert (
        heartbeat_mod.verify(heartbeat_mod.sign(full, "scripts/cluster_heartbeat.py"))
        is None
    )
    # What the compact form drops stays in the long form.
    for gone in ("Changed", "Timing", "PRs", "Next", "Units", "Safety", "Sensors"):
        assert f"**{gone}:**" not in compact
        assert f"**{gone}:**" in full


def test_compact_load_falls_back_to_gpu_watts_per_node():
    outlet: dict[str, float | None] = {"wall_peak_w": 136.0}
    _, body = both(IDLE_REASON, node(59), node(5), outlet)
    assert "- **Load:** head in use (136 W 30-min peak) · worker idle (GPU 5 W)" in body
    _, body = both(IDLE_REASON, node(59), hb.Node(reachable=False), {})
    assert "- **Load:** head in use (GPU 59 W) · worker unreachable" in body


def test_compact_disk_gives_the_percentage_only_under_the_threshold():
    w = node(5)
    w.disk_free_gb = 598.0
    _, body = both(BUSY_SINGLE, worker=w)
    assert "- **Disk:** head 1,267 GB · worker 598 GB (30% free)" in body


def _worker(**over: object) -> hb.Node:
    n = node(5)
    for k, v in over.items():
        setattr(n, k, v)
    return n


def _head(**over: object) -> hb.Node:
    n = node(59)
    for k, v in over.items():
        setattr(n, k, v)
    return n


def _rewrites_failing() -> hb.RewriteShare:
    t = [NOW - dt.timedelta(minutes=m) for m in (30, 20, 10)]
    recent = [hb.Attempt(t[0], True), hb.Attempt(t[1], False, "server_down")]
    return hb.RewriteShare(1, 2, [*recent, hb.Attempt(t[2], False, "server_down")])


def _readiness_unknown() -> tuple[str, str]:
    worker = with_unit(node(5), ready_unit(REWRITE, None))
    state = BUSY_SINGLE | {
        "readiness_unknown": {REWRITE: {"count": 6, "since": at(-60)}}
    }
    return both(state, head_up(), worker)


#: An open PR whose pytest failed: the long form says so on its PRs line.
FAILED_PR = [
    {
        "number": 1740,
        "title": "compact heartbeat",
        "url": "https://github.com/evanwtf/local-llm/pull/1740",
        "mergeStateStatus": "BLOCKED",
        "statusCheckRollup": [
            {"name": "pytest", "status": "COMPLETED", "conclusion": "FAILURE"}
        ],
    }
]


#: Every flag, the reading that raises it, and the long form's text for it.
#: Each `**<label>:**` in heartbeat.py and cluster_heartbeat.py that is not a
#: field must be here, so a new flag cannot reach the long form only.
FLAG_CASES: dict[str, tuple[Callable[[], tuple[str, str]], str]] = {
    "Idle power, busy task": (
        lambda: both(BUSY_SINGLE | {"idle_power_since": at(-30)}, outlet=IDLE_OUTLET),
        "⚠ **Idle power, busy task:**",
    ),
    "Overdue": (
        lambda: both(BUSY_SINGLE | {"expect_by": at(-10)}),
        "⚠ **Overdue:**",
    ),
    "Quiet log": (lambda: both(BUSY_SINGLE, log_age_min=30), "⚠ **Quiet log:**"),
    "No state": (
        lambda: both({k: v for k, v in BUSY_SINGLE.items() if k != "updated"}),
        "⚠ **No state:**",
    ),
    "Stale state": (
        lambda: both(BUSY_SINGLE | {"updated": at(-90)}),
        "⚠ **Stale state:**",
    ),
    "Idle, no reason": (
        lambda: both(BUSY_SINGLE | {"task": "idle"}),
        "⚠ **Idle, no reason:**",
    ),
    "No ETA": (lambda: both(BUSY_SINGLE | {"eta": None}), "⚠ **No ETA:**"),
    "Past ETA": (lambda: both(BUSY_SINGLE | {"eta": at(-10)}), "⚠ **Past ETA:**"),
    "Loop expiring": (
        lambda: both(BUSY_SINGLE | {"loop_armed_at": at(-6.5 * 1440)}),
        "⚠ **Loop expiring:**",
    ),
    "Both video units enabled on the head": (
        lambda: both(
            BUSY_SINGLE,
            video_head(("active", "enabled"), ("failed", "enabled")),
            with_unit(node(5), unit_probe(REWRITE, "active")),
        ),
        "⚠ **Both video units enabled on the head:**",
    ),
    "Readiness probe unknown": (
        _readiness_unknown,
        "⚠ **Readiness probe unknown:**",
    ),
    "Unit not answering": (
        lambda: both(BUSY_SINGLE, *ready_pair(READY_HUNG, active_min=21)),
        "⚠ **Unit not answering:**",
    ),
    "Operator stop ended": (
        lambda: both(
            BUSY_SINGLE
            | {"units_stopped": STOPPED | {"until": "2026-09-24T09:00:00-04:00"}},
            head_up(),
            stopped_worker(None),
        ),
        "⚠ **Operator stop ended:**",
    ),
    "Unit stopped *": (
        lambda: both(
            BUSY_SINGLE,
            head_up(),
            stopped_worker(
                held_by(dict(BATCH_LOCK, started="2026-09-23T07:40:00-0400"))
            ),
        ),
        "⚠ **Unit stopped 26 h:**",
    ),
    "Unit down": (
        lambda: both(
            BUSY_SINGLE,
            head_up(),
            with_unit(node(5), unit_probe(REWRITE, "failed", "failed")),
        ),
        "⚠ **Unit down:**",
    ),
    "Rewrites failing": (
        lambda: both(BUSY_SINGLE, rewrites=_rewrites_failing()),
        "⚠ **Rewrites failing:**",
    ),
    "Daily preflight failed": (
        lambda: both(BUSY_SINGLE, _head(preflight="failed")),
        "⚠ **Daily preflight failed:**",
    ),
    "Asymmetric": (
        lambda: both(BUSY_SINGLE | {"single_node": None}, node(45), node(4), {}),
        "**Asymmetric:**",
    ),
    "NVMe coalescing ON": (
        lambda: both(BUSY_SINGLE, _head(nvme_coalescing=0x107)),
        "**NVMe coalescing ON:** head (0x107)",
    ),
    "Disk critical": (
        lambda: both(BUSY_SINGLE, worker=_worker(disk_free_gb=598.0)),
        "**Disk critical:** worker below 600 GB free",
    ),
    "earlyoom down": (
        lambda: both(BUSY_SINGLE, worker=_worker(earlyoom="inactive")),
        "worker inactive — **DOWN, fix before the next launch**",
    ),
    "Node unreachable": (
        lambda: both(BUSY_SINGLE, worker=hb.Node(reachable=False)),
        "**worker** UNREACHABLE",
    ),
    "Link down": (
        lambda: both(BUSY_SINGLE, _head(links_up=3, roce_active=3)),
        "**link** 3/4 of 4 up (head/worker), RoCE 3/4 ACTIVE",
    ),
    "Link slow": (lambda: both(BUSY_SINGLE, rtt_ms=2.5), "RTT 2.50 ms"),
    "Inlet sensor": (
        lambda: both(BUSY_SINGLE, ambient_f=None, ambient_at=None),
        "**inlet** n/a",
    ),
    "PR needs work": (
        lambda: both(
            BUSY_SINGLE,
            pr_alerts=heartbeat_mod.pr_flags(FAILED_PR, NOW),
            prs=heartbeat_mod.format_prs(FAILED_PR, NOW),
        ),
        "CI failed: pytest",
    ),
}

#: Labels that are fields, not flags.
FIELD_LABELS = {
    "Task",
    "Timing",
    "Changed",
    "Sensors",
    "Load",
    "Disk",
    "PRs",
    "Serving",
    "Units",
    "Safety",
}
#: The one dynamic field label: numbered_field's f"**{label}:**", in
#: heartbeat.py, and how often it appears there. Any other `{...}` in a label
#: is scanned as a flag ("Unit stopped *").
NUMBERED_LABEL = ("heartbeat.py", "{label}", 3)
#: Inline warnings in the long form that are not a `**Label:**`. When the
#: long form shows one, the compact form must show a ⚠.
INLINE_MARKERS = ("**(CRITICAL)**", "**DOWN", "UNREACHABLE")


def test_every_flag_in_the_scripts_has_a_case():
    import re

    found = set()
    for name in ("heartbeat.py", "cluster_heartbeat.py"):
        text = (SCRIPTS / name).read_text()
        labels = re.findall(r"\*\*([A-Za-z{][^*\n]*?):\*\*", text)
        if name == NUMBERED_LABEL[0]:
            assert labels.count(NUMBERED_LABEL[1]) == NUMBERED_LABEL[2]
            labels = [x for x in labels if x != NUMBERED_LABEL[1]]
        found |= {re.sub(r"\{[^}]*\}", "*", x) for x in labels}
    assert found - FIELD_LABELS == set(FLAG_CASES)


@pytest.mark.parametrize("label", sorted(FLAG_CASES))
def test_every_flag_of_the_long_form_is_in_the_compact_form(label):
    build, in_full = FLAG_CASES[label]
    full, compact = build()
    assert in_full in full
    head = label.removesuffix(" *")
    assert f"- ⚠ **{head}" in compact
    # Each ⚠ line of the long form is in the compact form, word for word.
    for line in full.splitlines():
        if line.startswith("- ⚠ "):
            assert line in compact.splitlines()


@pytest.mark.parametrize("label", sorted(FLAG_CASES))
def test_an_inline_warning_of_the_long_form_is_a_compact_flag(label):
    """`**(CRITICAL)**`, `**DOWN ...**`, `UNREACHABLE` and a bold state on
    the Units line are warnings with no `**Label:**`."""
    full, compact = FLAG_CASES[label][0]()
    units = [ln for ln in full.splitlines() if ln.startswith("- **Units:**")]
    bold_unit = any("**" in ln.removeprefix("- **Units:**") for ln in units)
    if bold_unit or any(m in full for m in INLINE_MARKERS):
        assert "- ⚠ " in compact


def test_the_single_spark_note_needs_a_busy_task_on_that_node():
    _, body = both(BUSY_SINGLE | {"single_node": "worker"})
    assert "single-Spark" not in body  # the worker is not the node in use
    _, body = both(IDLE_REASON | {"single_node": "head"})
    assert "single-Spark" not in body  # an idle task


def test_the_timer_run_renders_the_long_form(monkeypatch, tmp_path):
    """The timer runs the script with no flag: the installed unit must work
    with an old or a new checkout. A run with no --dry-run renders the long
    form, so its journal keeps the sensor book; --dry-run (the chat) is
    compact unless --full."""
    unit = (
        SCRIPTS.parent / "systemd" / "local-llm-cluster-heartbeat.service"
    ).read_text()
    [start] = [ln for ln in unit.splitlines() if ln.startswith("ExecStart=")]
    assert start.endswith("python scripts/cluster_heartbeat.py")
    seen = []

    def fake_gather(peer, rtt, state, dry_run=False, full=False):
        seen.append((dry_run, full))
        return "**2026-09-24 09:40** — DGX cluster", {}

    monkeypatch.setattr(hb, "gather", fake_gather)
    state = str(tmp_path / "hb.json")
    for argv in ([], ["--dry-run"], ["--dry-run", "--full"]):
        assert hb.main(["--state", state, *argv]) == 0
    assert seen == [(False, True), (True, False), (True, True)]
