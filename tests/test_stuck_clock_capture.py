"""#1677: the stuck-clock capture parses each reading and names the signature.

The nvidia-smi, dmidecode and fan fixtures copy real output read on both Sparks
on 2026-12-18 (driver 580.178.04, BIOS 5.36_0ACUM027); the head's fans are
`fan1_input`/`fan2_input` labeled `fan0`/`fan1`. The `@@` probe lines are this
script's own format. No test touches live hardware.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import stuck_clock_capture as scc

PERF_IDLE = """
==============NVSMI LOG==============

Timestamp                                              : Fri Dec 18 12:42:01 2026
Driver Version                                         : 580.178.04
CUDA Version                                           : 13.0

Attached GPUs                                          : 1
GPU 0000000F:01:00.0
    Performance State                                  : P8
    Clocks Event Reasons
        Idle                                           : Not Active
        Applications Clocks Setting                    : Not Active
        SW Power Cap                                   : Not Active
        HW Slowdown                                    : Not Active
            HW Thermal Slowdown                        : Not Active
            HW Power Brake Slowdown                    : Not Active
        Sync Boost                                     : Not Active
        SW Thermal Slowdown                            : Not Active
        Display Clock Setting                          : Not Active
    Clocks Event Reasons Counters
        SW Power Capping                               : 3261657458 us
        Sync Boost                                     : 0 us
        SW Thermal Slowdown                            : 0 us
        HW Thermal Slowdown                            : 0 us
        HW Power Braking                               : 0 us
    Sparse Operation Mode                              : N/A
"""

DMI = """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.3.0 present.

Handle 0x0009, DMI type 45, 26 bytes
Firmware Inventory Information
\tFirmware Component Name: BIOS Firmware
\tFirmware Version: 5.36_0ACUM027
\tFirmware ID: ACB52F37-4453-46EF-B620-EB136B405FA8
\tRelease Date: 06/12/2026
\tManufacturer: Default string
\tLowest Supported Firmware Version: 5.36_0ACUM027
\tImage Size: 32 MB
\tCharacteristics:
\t\tUpdatable: Yes
\t\tWrite-Protect: No
\tState: Enabled
\tAssociated Components: 1
\t\t0x0000

Handle 0x0013, DMI type 45, 24 bytes
Firmware Inventory Information
\tFirmware Component Name: SROOT-FMC
\tFirmware Version: SROOT_FMC_BPT-0.1.0
\tFirmware ID: Not Specified
\tRelease Date: Not Specified
\tManufacturer: Not Specified
\tLowest Supported Firmware Version: Not Specified
\tImage Size: Unknown
\tCharacteristics:
\t\tUpdatable: Yes
\t\tWrite-Protect: No
\tState: Enabled
\tAssociated Components: 0
"""


def perf(sw_cap: str = "Not Active", counter: str = "3261657458 us") -> str:
    return PERF_IDLE.replace(
        "SW Power Cap                                   : Not Active",
        f"SW Power Cap                                   : {sw_cap}",
    ).replace("3261657458 us", counter)


# --- nvidia-smi -q -d PERFORMANCE ------------------------------------------


def test_perf_parses_reasons_and_counters() -> None:
    p = scc.parse_perf(PERF_IDLE)
    assert p.reasons["SW Power Cap"] is False
    assert p.reasons["HW Thermal Slowdown"] is False
    assert p.reasons["Idle"] is False
    assert len(p.reasons) == 9
    assert p.counters_us["SW Power Capping"] == 3261657458
    assert p.counters_us["HW Power Braking"] == 0
    assert p.pstate == "P8"
    assert p.active_reasons == []


def test_perf_lists_an_active_reason() -> None:
    p = scc.parse_perf(perf(sw_cap="Active"))
    assert p.reasons["SW Power Cap"] is True
    assert p.active_reasons == ["SW Power Cap"]


def test_perf_on_garbage_has_no_counter() -> None:
    p = scc.parse_perf("NVIDIA-SMI has failed because it couldn't communicate")
    assert p.reasons == {}
    assert p.counters_us.get("SW Power Capping") is None


# --- the counter delta ------------------------------------------------------


def test_counter_delta_is_end_minus_start() -> None:
    assert scc.counter_delta(1000, 4000) == 3000


def test_counter_delta_zero_is_zero() -> None:
    assert scc.counter_delta(5, 5) == 0


def test_counter_that_went_backwards_is_unknown_not_negative() -> None:
    assert scc.counter_delta(4000, 1000) is None


def test_counter_delta_missing_end_is_unknown() -> None:
    assert scc.counter_delta(1000, None) is None
    assert scc.counter_delta(None, 1000) is None


# --- --query-gpu ------------------------------------------------------------


def test_query_parses_numbers_and_flags() -> None:
    q = scc.parse_query("208, 3003, 4.13, 0, 46, P8, 0x0000000000000000, 580.178.04")
    assert q is not None
    assert q.clocks_gr_mhz == 208
    assert q.clocks_max_gr_mhz == 3003
    assert q.power_draw_w == pytest.approx(4.13)
    assert q.utilization_pct == 0
    assert q.temperature_c == 46
    assert q.pstate == "P8"
    assert q.event_reasons_active == "0x0000000000000000"
    assert q.driver_version == "580.178.04"


def test_query_with_na_power_keeps_the_rest() -> None:
    q = scc.parse_query("611, 3003, [N/A], 98, 61, P0, 0x0, 580.178.04")
    assert q is not None
    assert q.power_draw_w is None
    assert q.utilization_pct == 98


def test_query_error_text_is_none() -> None:
    assert scc.parse_query("NVIDIA-SMI has failed") is None
    assert scc.parse_query("") is None


# --- RTC ---------------------------------------------------------------------


def test_rtc_end_parses_an_epoch() -> None:
    r = scc.parse_rtc_end("rtc0|0|1797615726", "rtc-efi")
    assert r == scc.RtcRead("rtc0", "rtc-efi", 1797615726, "")


def test_rtc_end_keeps_the_error_text() -> None:
    r = scc.parse_rtc_end(
        "rtc1|1|cat: /sys/class/rtc/rtc1/since_epoch: Invalid argument"
    )
    assert r.since_epoch is None
    assert "Invalid argument" in r.error


def test_rtc_end_with_no_text_names_the_rc() -> None:
    assert scc.parse_rtc_end("rtc1|1|").error == "rc 1"


def R(dev: str, epoch: int | None, error: str = "") -> scc.RtcRead:
    return scc.RtcRead(dev, "rtc-efi", epoch, error)


def test_rtc_that_advanced_is_running() -> None:
    assert scc.rtc_state(R("rtc0", 100), R("rtc0", 105)) == "running"


def test_rtc_that_did_not_advance_is_frozen() -> None:
    assert scc.rtc_state(R("rtc0", 100), R("rtc0", 100)) == "frozen"


def test_rtc_that_went_backwards_is_frozen() -> None:
    assert scc.rtc_state(R("rtc0", 100), R("rtc0", 99)) == "frozen"


def test_rtc_read_error_is_error() -> None:
    assert scc.rtc_state(R("rtc0", 100), R("rtc0", None, "Invalid argument")) == (
        "error"
    )


def test_rtc_hung_read_is_hung() -> None:
    assert scc.rtc_state(R("rtc0", 100), R("rtc0", None, "hung")) == "hung"


# --- fans ---------------------------------------------------------------------


def test_head_fan_layout_with_labels() -> None:
    f = scc.parse_fan_line("hwmon12|nvfanread|fan1|fan0|2160")
    assert f == scc.FanRead("hwmon12", "nvfanread", "fan1", "fan0", 2160)


def test_worker_fan_layout_without_labels() -> None:
    f = scc.parse_fan_line("hwmon0|acpi_fan|fan1||2115")
    assert f == scc.FanRead("hwmon0", "acpi_fan", "fan1", "", 2115)


def test_unreadable_fan_has_no_rpm() -> None:
    assert scc.parse_fan_line("hwmon1|acpi_fan|fan1||").rpm is None


# --- dmidecode -t 45 -----------------------------------------------------------


def test_dmidecode_lists_each_component() -> None:
    comps = scc.parse_dmidecode(DMI)
    assert [c["name"] for c in comps] == ["BIOS Firmware", "SROOT-FMC"]
    assert comps[0]["version"] == "5.36_0ACUM027"
    assert comps[0]["release_date"] == "06/12/2026"
    assert comps[1]["version"] == "SROOT_FMC_BPT-0.1.0"


def test_dmidecode_password_prompt_gives_no_components() -> None:
    assert scc.parse_dmidecode("sudo: a password is required") == []


# --- chrony -------------------------------------------------------------------


def test_rtcsync_active_and_commented_lines() -> None:
    lines = [
        "/etc/chrony/chrony.conf:13:rtcsync",
        "/etc/chrony/conf.d/x.conf:2:# rtcsync",
    ]
    out = scc.parse_rtcsync(lines)
    assert out["active"] is True
    assert out["lines"] == lines


def test_rtcsync_only_commented_is_inactive() -> None:
    assert scc.parse_rtcsync(["/etc/chrony/chrony.conf:13:#rtcsync"])["active"] is False
    assert scc.parse_rtcsync([])["active"] is False


# --- the whole probe output ------------------------------------------------------

LOADED_LOW = "611, 3003, 13.5, 99, 55, P0, 0x0, 580.178.04"
LOADED_OK = "1891, 3003, 41.2, 99, 63, P0, 0x0, 580.178.04"
IDLE = "208, 3003, 4.13, 0, 46, P8, 0x0, 580.178.04"


def loaded(mhz: int, reasons: str = "0x0") -> str:
    return f"{mhz}, 3003, 13.5, 99, 55, P0, {reasons}, 580.178.04"


def rtc_ok(epoch0: int, epoch1: int) -> list[str]:
    return [
        "@@rtc-begin rtc0|rtc-efi",
        f"@@rtc-end rtc0|0|{epoch0}",
        "@@rtc-begin rtc1|acpi-tad",
        f"@@rtc-end rtc1|0|{epoch1}",
    ]


def snap(
    now: float,
    epoch0: int,
    epoch1: int,
    fans: tuple[int | None, int | None] = (2160, 3240),
    query: str = LOADED_OK,
    perf_text: str = PERF_IDLE,
    rtc: list[str] | None = None,
    complete: bool = True,
) -> str:
    def rpm(v: int | None) -> str:
        return "" if v is None else str(v)

    lines = [
        "@@snap",
        f"@@now {now}",
        f"@@fan hwmon12|nvfanread|fan1|fan0|{rpm(fans[0])}",
        f"@@fan hwmon12|nvfanread|fan2|fan1|{rpm(fans[1])}",
        f"@@query {query}",
        "@@perf-begin",
        perf_text,
        "@@perf-end",
        *(rtc_ok(epoch0, epoch1) if rtc is None else rtc),
    ]
    if complete:
        lines.append("@@snap-end")
    return "\n".join(lines)


CONTEXT_LINES = [
    "@@kernel 7.0.0-1025-nvidia",
    "@@boot_id a420d5fd-8219-4262-8e7d-4a2e07bfe163",
    "@@uptime 135258.26",
    "@@rtcsync /etc/chrony/chrony.conf:13:rtcsync",
    "@@rtcsync-done",
    "@@dmi-begin",
    DMI,
    "@@dmi-rc 0",
]


def raw(first: str, second: str) -> str:
    return "\n".join([*CONTEXT_LINES, first, second])


def test_probe_output_splits_into_context_and_two_snapshots() -> None:
    node = scc.parse_node_output(raw(snap(100.0, 1, 1), snap(105.0, 6, 6)))
    assert node.kernel == "7.0.0-1025-nvidia"
    assert node.boot_id.startswith("a420d5fd")
    assert node.uptime_s == pytest.approx(135258.26)
    assert node.rtcsync is not None and node.rtcsync["active"] is True
    assert node.firmware[0]["version"] == "5.36_0ACUM027"
    assert node.firmware_note == ""
    assert len(node.snapshots) == 2
    assert all(s.complete for s in node.snapshots)
    assert node.snapshots[1].now == pytest.approx(105.0)
    assert [f.rpm for f in node.snapshots[0].fans] == [2160, 3240]
    assert [r.name for r in node.snapshots[0].rtc] == ["rtc-efi", "acpi-tad"]


def test_dmidecode_failure_leaves_a_note() -> None:
    out = raw(snap(100.0, 1, 1), snap(105.0, 6, 6)).replace(
        DMI + "\n@@dmi-rc 0", "sudo: a password is required\n@@dmi-rc 1"
    )
    node = scc.parse_node_output(out)
    assert node.firmware == []
    assert "sudo" in node.firmware_note


def test_a_begun_rtc_read_with_no_end_is_hung() -> None:
    """A read stuck in the EC leaves only its begin marker before the timeout."""
    cut = snap(100, 1, 1, rtc=["@@rtc-begin rtc0|rtc-efi"], complete=False)
    node = scc.parse_node_output("\n".join([*CONTEXT_LINES, cut]))
    assert node.snapshots[0].rtc == [scc.RtcRead("rtc0", "rtc-efi", None, "hung")]


def test_output_cut_before_context_says_not_read() -> None:
    r = scc.evaluate(scc.parse_node_output(""))
    assert r["rtcsync"] is None
    text = "\n".join(scc.summary_lines("worker", r))
    assert "rtcsync not read" in text
    assert "kernel not read" in text
    assert "gpu: not read" in text
    assert r["classification"] == "inconclusive"


# --- classification ------------------------------------------------------------


def evaluate(first: str, second: str) -> dict[str, Any]:
    return scc.evaluate(scc.parse_node_output(raw(first, second)))


#: Idle-like noise: the counter rose 40% of the window, the flag in one read.
NOISE = (perf(sw_cap="Active", counter="1000 us"), perf(counter="2001000 us"))
#: A real power cap: 95% of the window, the flag in both reads.
STRONG = (
    perf(sw_cap="Active", counter="1000 us"),
    perf(sw_cap="Active", counter="4751000 us"),
)


def test_normal_under_load() -> None:
    r = evaluate(snap(100, 1, 1), snap(105, 6, 6))
    assert r["classification"] == "normal"
    assert r["warnings"] == []


def test_normal_clock_ignores_even_a_strong_power_sign() -> None:
    r = evaluate(
        snap(100, 1, 1, perf_text=STRONG[0]), snap(105, 6, 6, perf_text=STRONG[1])
    )
    assert r["classification"] == "normal"


def test_frozen_rtc_is_the_ec_latch() -> None:
    r = evaluate(snap(100, 1, 1, query=LOADED_LOW), snap(105, 1, 6, query=LOADED_LOW))
    assert r["classification"] == "ec-latch signature"
    assert r["rtc"] == {"rtc0": "frozen", "rtc1": "running"}


def test_rtc_read_error_is_the_ec_latch_never_normal() -> None:
    """The forum's collision failed with EINVAL: an error is a likely latch."""
    bad = [
        "@@rtc-begin rtc0|rtc-efi",
        "@@rtc-end rtc0|1|cat: /sys/class/rtc/rtc0/since_epoch: Invalid argument",
    ]
    r = evaluate(snap(100, 1, 1), snap(105, 6, 6, rtc=bad))
    assert r["rtc"]["rtc0"] == "error"
    assert r["classification"] == "ec-latch signature"
    assert any("rtc0" in w and "Invalid argument" in w for w in r["warnings"])


def test_hung_rtc_in_a_cut_capture_is_the_ec_latch() -> None:
    cut = snap(100, 1, 1, rtc=["@@rtc-begin rtc0|rtc-efi"], complete=False)
    r = scc.evaluate(scc.parse_node_output("\n".join([*CONTEXT_LINES, cut])))
    assert r["rtc"]["rtc0"] == "hung"
    assert r["classification"] == "ec-latch signature"


def test_no_rtc_device_warns_and_is_no_sign() -> None:
    r = evaluate(snap(100, 1, 1, rtc=[]), snap(105, 6, 6, rtc=[]))
    assert r["rtc"] == {}
    assert any("no RTC" in w for w in r["warnings"])
    assert r["classification"] == "normal"


def test_zero_rpm_fan_in_both_reads_is_the_ec_latch() -> None:
    r = evaluate(
        snap(100, 1, 1, fans=(0, 3240), query=LOADED_LOW),
        snap(105, 6, 6, fans=(0, 3240), query=LOADED_LOW),
    )
    assert r["classification"] == "ec-latch signature"
    assert r["zero_rpm_fans"] == ["hwmon12 nvfanread/fan1"]


def test_zero_rpm_in_one_read_only_does_not_count() -> None:
    r = evaluate(snap(100, 1, 1, fans=(0, 3240)), snap(105, 6, 6))
    assert r["zero_rpm_fans"] == []
    assert r["classification"] == "normal"


def test_unreadable_fan_is_an_ec_sign_and_warns() -> None:
    r = evaluate(snap(100, 1, 1), snap(105, 6, 6, fans=(None, 3240)))
    assert r["unreadable_fans"] == ["hwmon12 nvfanread/fan1"]
    assert r["classification"] == "ec-latch signature"
    assert any("could not be read" in w for w in r["warnings"])


def test_two_fans_with_one_name_stay_apart() -> None:
    """The worker has two hwmon named acpi_fan, each with fan1."""
    first = (
        snap(100, 1, 1)
        .replace(
            "@@fan hwmon12|nvfanread|fan1|fan0|2160", "@@fan hwmon0|acpi_fan|fan1||0"
        )
        .replace(
            "@@fan hwmon12|nvfanread|fan2|fan1|3240", "@@fan hwmon1|acpi_fan|fan1||2142"
        )
    )
    r = evaluate(
        first, first.replace("@@now 100", "@@now 105").replace("|0|1\n", "|0|6\n")
    )
    assert r["zero_rpm_fans"] == ["hwmon0 acpi_fan/fan1"]
    assert r["classification"] == "ec-latch signature"


def test_ec_sign_counts_even_when_the_clock_is_fine() -> None:
    r = evaluate(snap(100, 1, 1), snap(105, 1, 1))
    assert r["classification"] == "ec-latch signature"


def test_noise_under_load_and_low_clock_is_inconclusive() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=NOISE[0]),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=NOISE[1]),
    )
    assert r["sw_power_capping_share"] == pytest.approx(0.4)
    assert r["classification"] == "inconclusive"


def test_ec_sign_plus_noise_is_the_ec_latch_not_both() -> None:
    r = evaluate(
        snap(100, 1, 1, fans=(0, 0), query=LOADED_LOW, perf_text=NOISE[0]),
        snap(105, 6, 6, fans=(0, 0), query=LOADED_LOW, perf_text=NOISE[1]),
    )
    assert r["classification"] == "ec-latch signature"


def test_strong_power_sign_is_power_delivery() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=STRONG[0]),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=STRONG[1]),
    )
    assert r["sw_power_capping_share"] == pytest.approx(0.95)
    assert r["sw_power_cap_active_both"] is True
    assert r["classification"] == "power-delivery signature"


def test_event_reason_bit_counts_as_the_flag() -> None:
    counters = (perf(counter="1000 us"), perf(counter="4751000 us"))
    r = evaluate(
        snap(100, 1, 1, query=loaded(611, "0x0000000000000004"), perf_text=counters[0]),
        snap(105, 6, 6, query=loaded(611, "0x0000000000000004"), perf_text=counters[1]),
    )
    assert r["classification"] == "power-delivery signature"


def test_strong_share_with_the_flag_in_one_read_is_inconclusive() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=STRONG[0]),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=perf(counter="4751000 us")),
    )
    assert r["classification"] == "inconclusive"


def test_flag_in_both_reads_with_a_low_share_is_inconclusive() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=perf("Active", "1000 us")),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=perf("Active", "2501000 us")),
    )
    assert r["classification"] == "inconclusive"


def test_both_signatures() -> None:
    r = evaluate(
        snap(100, 1, 1, fans=(0, 0), query=LOADED_LOW, perf_text=STRONG[0]),
        snap(105, 6, 6, fans=(0, 0), query=LOADED_LOW, perf_text=STRONG[1]),
    )
    assert r["classification"] == "both"


@pytest.mark.parametrize(
    ("mhz", "strong", "expected"),
    [
        (999, True, "power-delivery signature"),
        (1000, True, "inconclusive"),
        (1499, False, "inconclusive"),
        (1500, False, "normal"),
    ],
)
def test_clock_band_edges(mhz: int, strong: bool, expected: str) -> None:
    texts = STRONG if strong else (PERF_IDLE, PERF_IDLE)
    r = evaluate(
        snap(100, 1, 1, query=loaded(mhz), perf_text=texts[0]),
        snap(105, 6, 6, query=loaded(mhz), perf_text=texts[1]),
    )
    assert r["classification"] == expected


def test_middle_band_warns() -> None:
    r = evaluate(
        snap(100, 1, 1, query=loaded(1200)), snap(105, 6, 6, query=loaded(1200))
    )
    assert any("between 1000 and 1500" in w for w in r["warnings"])


def test_idle_with_noise_is_inconclusive_and_warns() -> None:
    """At idle the counter rose up to about 3 s per 5 s and the flag often read
    Active (both nodes, 2026-12-18)."""
    r = evaluate(
        snap(100, 1, 1, query=IDLE, perf_text=STRONG[0]),
        snap(105, 6, 6, query=IDLE, perf_text=STRONG[1]),
    )
    assert r["classification"] == "inconclusive"
    assert any("load" in w for w in r["warnings"])


def test_low_clock_names_the_power_as_a_supporting_sign() -> None:
    r = evaluate(snap(100, 1, 1, query=LOADED_LOW), snap(105, 6, 6, query=LOADED_LOW))
    assert r["classification"] == "inconclusive"
    assert any("13.5 W is inside" in n for n in r["notes"])


def test_counter_reset_under_low_clock_is_inconclusive() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=perf("Active", "5000 us")),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=perf("Active", "10 us")),
    )
    assert r["sw_power_capping_delta_us"] is None
    assert r["classification"] == "inconclusive"


def test_no_gpu_reading_is_inconclusive() -> None:
    r = evaluate(
        snap(100, 1, 1, query="NVIDIA-SMI has failed"),
        snap(105, 6, 6, query="NVIDIA-SMI has failed"),
    )
    assert r["classification"] == "inconclusive"
    assert any("nvidia-smi" in w for w in r["warnings"])


def test_no_fan_sensor_warns() -> None:
    first = "\n".join(x for x in snap(100, 1, 1).splitlines() if "@@fan" not in x)
    second = "\n".join(x for x in snap(105, 6, 6).splitlines() if "@@fan" not in x)
    r = evaluate(first, second)
    assert any("fan" in w for w in r["warnings"])


def test_one_snapshot_only_is_inconclusive() -> None:
    node = scc.parse_node_output(raw(snap(100, 1, 1, query=LOADED_LOW), ""))
    r = scc.evaluate(node)
    assert r["classification"] == "inconclusive"
    assert any("two complete" in w for w in r["warnings"])


# --- the summary and the probe itself -------------------------------------------


def test_summary_names_the_node_and_classification() -> None:
    r = evaluate(snap(100, 1, 1, query=IDLE), snap(105, 6, 6, query=IDLE))
    lines = scc.summary_lines("worker", r)
    assert lines[0].startswith("worker: inconclusive")
    assert any("WARNING" in x and "load" in x for x in lines)


def test_summary_names_key_firmware_only() -> None:
    text = "\n".join(
        scc.summary_lines("head", evaluate(snap(100, 1, 1), snap(105, 6, 6)))
    )
    assert "BIOS Firmware 5.36_0ACUM027" in text
    assert "SROOT" not in text


def test_probe_reads_and_never_writes() -> None:
    """The probe is a capture: no redirect into a file, no tee, no -lgc."""
    script = scc.node_script(5.0)
    assert ">" not in script.replace("2>&1", "").replace("2>/dev/null", "")
    for forbidden in ("tee ", "-lgc", "-rgc", "reboot", "hwclock", "systemctl"):
        assert forbidden not in script
    assert "sleep 5" in script
    assert "/time" not in script  # since_epoch only: half the EC calls


def test_rtc_reads_come_last_in_each_snapshot() -> None:
    snap_text = scc.SNAPSHOT
    assert snap_text.index("rtc-begin") > snap_text.index("perf-end")
    assert snap_text.index("rtc-begin") > snap_text.index("fan*_input")


def test_redact_removes_peer_host_and_addresses() -> None:
    err = "rc 255: ssh: connect to host 192.0.2.1 port 22: Connection refused"
    out = scc.redact(err, "spark-b-cx7")
    assert "192.0.2.1" not in out
    assert "<host>" in out
    assert scc.redact("Could not resolve spark-b-cx7", "spark-b-cx7") == (
        "Could not resolve <peer>"
    )
    assert "2001:db8::1" not in scc.redact("to 2001:db8::1 failed", None)


def _raise(exc: BaseException) -> Any:
    def f(*_a: Any, **_k: Any) -> Any:
        raise exc

    return f


def test_run_probe_timeout_keeps_partial_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exc = subprocess.TimeoutExpired(
        "bash", 65, output=b"@@snap\n@@rtc-begin rtc0|rtc-efi\n"
    )
    monkeypatch.setattr(scc.subprocess, "run", _raise(exc))
    out, err = scc.run_probe(None, 5.0)
    assert "@@rtc-begin rtc0" in out
    assert "timed out" in err


def test_run_probe_nonzero_exit_redacts(monkeypatch: pytest.MonkeyPatch) -> None:
    done = subprocess.CompletedProcess(
        ["ssh"], 255, "", "ssh: connect to host 192.0.2.1 port 22: No route to host\n"
    )
    monkeypatch.setattr(scc.subprocess, "run", lambda *a, **k: done)
    out, err = scc.run_probe("spark-b-cx7", 5.0)
    assert out == ""
    assert err.startswith("rc 255")
    assert "192.0.2.1" not in err


def test_run_probe_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scc.subprocess, "run", _raise(FileNotFoundError("ssh")))
    out, err = scc.run_probe("spark-b-cx7", 5.0)
    assert out == ""
    assert "FileNotFoundError" in err


GOOD = raw(snap(100, 1, 1), snap(105, 6, 6))


def test_main_keeps_the_head_when_the_worker_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def probe(peer: str | None, _w: float) -> tuple[str, str]:
        if peer is None:
            return GOOD, ""
        return "", scc.redact("rc 255: ssh: connect to host 192.0.2.1 port 22", peer)

    monkeypatch.setattr(scc, "run_probe", probe)
    out = tmp_path / "c.json"
    assert scc.main(["--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc["nodes"]["head"]["classification"] == "normal"
    worker = doc["nodes"]["worker"]
    assert worker["classification"] == "inconclusive"
    assert any("probe failed" in w for w in worker["warnings"])
    assert "192.0.2.1" not in out.read_text()


def test_main_writes_the_head_before_the_worker_finishes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def probe(peer: str | None, _w: float) -> tuple[str, str]:
        if peer is None:
            return GOOD, ""
        raise KeyboardInterrupt

    monkeypatch.setattr(scc, "run_probe", probe)
    out = tmp_path / "c.json"
    with pytest.raises(KeyboardInterrupt):
        scc.main(["--out", str(out)])
    assert list(json.loads(out.read_text())["nodes"]) == ["head"]


@pytest.mark.parametrize("window", ["0", "1.9"])
def test_window_below_two_seconds_is_refused(window: str) -> None:
    with pytest.raises(SystemExit):
        scc.main(["--window", window, "--node", "head"])


def test_window_of_two_seconds_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(scc, "run_probe", lambda peer, w: (GOOD, ""))
    out = tmp_path / "c.json"
    assert scc.main(["--window", "2", "--node", "head", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["window_s"] == 2.0
