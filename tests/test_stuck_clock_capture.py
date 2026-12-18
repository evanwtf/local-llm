"""#1677: the stuck-clock capture parses each reading and names the signature.

Every fixture below is real output shape, read on both Sparks on 2026-12-18
(driver 580.178.04, BIOS 5.36_0ACUM027). No test touches live hardware.
"""

from __future__ import annotations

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


def test_rtc_line_parses() -> None:
    r = scc.parse_rtc_line("rtc0|rtc-efi|17:42:06|1797615726")
    assert r == scc.RtcRead("rtc0", "rtc-efi", "17:42:06", 1797615726)


def test_rtc_unreadable_epoch_is_none() -> None:
    r = scc.parse_rtc_line("rtc1|acpi-tad||")
    assert r.since_epoch is None
    assert r.time == ""


def test_rtc_that_advanced_is_running() -> None:
    a = scc.RtcRead("rtc0", "rtc-efi", "17:42:06", 100)
    b = scc.RtcRead("rtc0", "rtc-efi", "17:42:11", 105)
    assert scc.rtc_state(a, b) == "running"


def test_rtc_that_did_not_advance_is_frozen() -> None:
    a = scc.RtcRead("rtc0", "rtc-efi", "17:42:06", 100)
    assert scc.rtc_state(a, a) == "frozen"


def test_rtc_that_went_backwards_is_frozen() -> None:
    a = scc.RtcRead("rtc0", "rtc-efi", "17:42:06", 100)
    b = scc.RtcRead("rtc0", "rtc-efi", "17:42:05", 99)
    assert scc.rtc_state(a, b) == "frozen"


def test_rtc_without_epoch_falls_back_to_time() -> None:
    a = scc.RtcRead("rtc1", "acpi-tad", "17:42:06", None)
    assert scc.rtc_state(a, scc.RtcRead("rtc1", "acpi-tad", "17:42:11", None)) == (
        "running"
    )
    assert scc.rtc_state(a, a) == "frozen"


def test_rtc_unreadable_is_unknown_not_frozen() -> None:
    a = scc.RtcRead("rtc1", "acpi-tad", "", None)
    assert scc.rtc_state(a, a) == "unreadable"


# --- fans ---------------------------------------------------------------------


def test_head_fan_layout_with_labels() -> None:
    f = scc.parse_fan_line("hwmon12|nvfanread|fan1|Fan 1|2160")
    assert f == scc.FanRead("hwmon12", "nvfanread", "fan1", "Fan 1", 2160)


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


def snap(
    now: float,
    epoch0: int,
    epoch1: int,
    fans: tuple[int, int] = (2160, 3240),
    query: str = "1891, 3003, 41.2, 99, 63, P0, 0x0, 580.178.04",
    perf_text: str = PERF_IDLE,
) -> str:
    return "\n".join(
        [
            "@@snap",
            f"@@now {now}",
            f"@@rtc rtc0|rtc-efi|17:42:06|{epoch0}",
            f"@@rtc rtc1|acpi-tad|17:42:06|{epoch1}",
            f"@@fan hwmon12|nvfanread|fan1|Fan 1|{fans[0]}",
            f"@@fan hwmon12|nvfanread|fan2|Fan 2|{fans[1]}",
            f"@@query {query}",
            "@@perf-begin",
            perf_text,
            "@@perf-end",
        ]
    )


def raw(first: str, second: str) -> str:
    return "\n".join(  # noqa: FLY002 -- one probe line per entry
        [
            "@@kernel 7.0.0-1025-nvidia",
            "@@boot_id a420d5fd-8219-4262-8e7d-4a2e07bfe163",
            "@@uptime 135258.26",
            "@@rtcsync /etc/chrony/chrony.conf:13:rtcsync",
            "@@dmi-begin",
            DMI,
            "@@dmi-rc 0",
            first,
            second,
        ]
    )


def test_probe_output_splits_into_context_and_two_snapshots() -> None:
    out = raw(snap(100.0, 1, 1), snap(105.0, 6, 6))
    node = scc.parse_node_output(out)
    assert node.kernel == "7.0.0-1025-nvidia"
    assert node.boot_id.startswith("a420d5fd")
    assert node.uptime_s == pytest.approx(135258.26)
    assert node.rtcsync["active"] is True
    assert node.firmware[0]["version"] == "5.36_0ACUM027"
    assert node.firmware_note == ""
    assert len(node.snapshots) == 2
    assert node.snapshots[1].now == pytest.approx(105.0)
    assert [f.rpm for f in node.snapshots[0].fans] == [2160, 3240]


def test_dmidecode_failure_leaves_a_note() -> None:
    out = raw(snap(100.0, 1, 1), snap(105.0, 6, 6)).replace(
        DMI + "\n@@dmi-rc 0", "sudo: a password is required\n@@dmi-rc 1"
    )
    node = scc.parse_node_output(out)
    assert node.firmware == []
    assert "sudo" in node.firmware_note


# --- classification ------------------------------------------------------------


def evaluate(first: str, second: str) -> dict[str, Any]:
    return scc.evaluate(scc.parse_node_output(raw(first, second)))


LOADED_LOW = "611, 3003, 13.5, 99, 55, P0, 0x0, 580.178.04"
LOADED_OK = "1891, 3003, 41.2, 99, 63, P0, 0x0, 580.178.04"
IDLE = "208, 3003, 4.13, 0, 46, P8, 0x0, 580.178.04"


def test_normal_under_load() -> None:
    r = evaluate(snap(100, 1, 1, query=LOADED_OK), snap(105, 6, 6, query=LOADED_OK))
    assert r["classification"] == "normal"
    assert r["warnings"] == []


def test_normal_clock_ignores_a_rising_counter() -> None:
    """The counter rises at idle and under a healthy load on GB10 (2026-12-18)."""
    r = evaluate(
        snap(100, 1, 1, query=LOADED_OK, perf_text=perf(counter="1000 us")),
        snap(105, 6, 6, query=LOADED_OK, perf_text=perf(counter="5000001000 us")),
    )
    assert r["classification"] == "normal"


def test_frozen_rtc_is_the_ec_latch() -> None:
    r = evaluate(snap(100, 1, 1, query=LOADED_LOW), snap(105, 1, 6, query=LOADED_LOW))
    assert r["classification"] == "ec-latch signature"
    assert r["rtc"]["rtc0"] == "frozen"
    assert r["rtc"]["rtc1"] == "running"


def test_zero_rpm_fan_is_the_ec_latch() -> None:
    r = evaluate(
        snap(100, 1, 1, fans=(0, 3240), query=LOADED_LOW),
        snap(105, 6, 6, fans=(0, 3240), query=LOADED_LOW),
    )
    assert r["classification"] == "ec-latch signature"
    assert r["zero_rpm_fans"] == ["hwmon12 nvfanread/fan1"]


def test_ec_sign_counts_even_when_the_clock_is_fine() -> None:
    r = evaluate(snap(100, 1, 1, query=LOADED_OK), snap(105, 1, 1, query=LOADED_OK))
    assert r["classification"] == "ec-latch signature"


def test_low_clock_and_rising_counter_is_power_delivery() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=perf(counter="1000 us")),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=perf(counter="4001000 us")),
    )
    assert r["classification"] == "power-delivery signature"
    assert r["sw_power_capping_delta_us"] == 4000000
    assert r["sw_power_capping_share"] == pytest.approx(0.8)


def test_sw_power_cap_active_is_power_delivery() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=perf(sw_cap="Active")),
        snap(105, 6, 6, query=LOADED_LOW),
    )
    assert r["classification"] == "power-delivery signature"


def test_sw_power_cap_active_at_idle_is_inconclusive() -> None:
    """The flag read Active once at idle on the head (2026-12-18)."""
    r = evaluate(
        snap(100, 1, 1, query=IDLE, perf_text=perf(sw_cap="Active")),
        snap(105, 6, 6, query=IDLE),
    )
    assert r["active_reasons"] == ["SW Power Cap"]
    assert r["classification"] == "inconclusive"


def test_two_fans_with_one_name_stay_apart() -> None:
    """The worker has two hwmon named acpi_fan, each with fan1."""
    first = (
        snap(100, 1, 1, query=LOADED_OK)
        .replace(
            "@@fan hwmon12|nvfanread|fan1|Fan 1|2160", "@@fan hwmon0|acpi_fan|fan1||0"
        )
        .replace(
            "@@fan hwmon12|nvfanread|fan2|Fan 2|3240",
            "@@fan hwmon1|acpi_fan|fan1||2142",
        )
    )
    r = evaluate(first, first.replace("@@now 100", "@@now 105"))
    assert r["zero_rpm_fans"] == ["hwmon0 acpi_fan/fan1"]
    assert r["classification"] == "ec-latch signature"


def test_summary_names_key_firmware_only() -> None:
    r = evaluate(snap(100, 1, 1), snap(105, 6, 6))
    text = "\n".join(scc.summary_lines("head", r))
    assert "BIOS Firmware 5.36_0ACUM027" in text
    assert "SROOT" not in text


def test_both_signatures() -> None:
    r = evaluate(
        snap(100, 1, 1, fans=(0, 0), query=LOADED_LOW, perf_text=perf(sw_cap="Active")),
        snap(105, 6, 6, fans=(0, 0), query=LOADED_LOW),
    )
    assert r["classification"] == "both"


def test_idle_with_rising_counter_is_inconclusive_and_warns() -> None:
    """At idle the counter still rises (1.5-2.6 s per 5 s, head, 2026-12-18)."""
    r = evaluate(
        snap(100, 1, 1, query=IDLE, perf_text=perf(counter="1000 us")),
        snap(105, 6, 6, query=IDLE, perf_text=perf(counter="2001000 us")),
    )
    assert r["classification"] == "inconclusive"
    assert any("load" in w for w in r["warnings"])


def test_low_clock_under_load_with_no_signature_is_inconclusive() -> None:
    r = evaluate(snap(100, 1, 1, query=LOADED_LOW), snap(105, 6, 6, query=LOADED_LOW))
    assert r["classification"] == "inconclusive"


def test_counter_reset_under_low_clock_is_inconclusive() -> None:
    r = evaluate(
        snap(100, 1, 1, query=LOADED_LOW, perf_text=perf(counter="5000 us")),
        snap(105, 6, 6, query=LOADED_LOW, perf_text=perf(counter="10 us")),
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


def test_unreadable_rtc_warns_but_is_not_a_latch() -> None:
    first = snap(100, 1, 1, query=LOADED_OK).replace(
        "@@rtc rtc1|acpi-tad|17:42:06|1", "@@rtc rtc1|acpi-tad||"
    )
    second = snap(105, 6, 6, query=LOADED_OK).replace(
        "@@rtc rtc1|acpi-tad|17:42:06|6", "@@rtc rtc1|acpi-tad||"
    )
    r = evaluate(first, second)
    assert r["rtc"]["rtc1"] == "unreadable"
    assert r["classification"] == "normal"
    assert any("rtc1" in w for w in r["warnings"])


def test_no_fan_sensor_warns() -> None:
    first = "\n".join(x for x in snap(100, 1, 1).splitlines() if "@@fan" not in x)
    second = "\n".join(x for x in snap(105, 6, 6).splitlines() if "@@fan" not in x)
    r = evaluate(first, second)
    assert any("fan" in w for w in r["warnings"])


def test_one_snapshot_only_is_inconclusive() -> None:
    node = scc.parse_node_output(raw(snap(100, 1, 1, query=LOADED_LOW), ""))
    r = scc.evaluate(node)
    assert r["classification"] == "inconclusive"


# --- the summary and the probe itself -------------------------------------------


def test_summary_names_the_node_and_classification() -> None:
    r = evaluate(snap(100, 1, 1, query=IDLE), snap(105, 6, 6, query=IDLE))
    lines = scc.summary_lines("worker", r)
    assert lines[0].startswith("worker: inconclusive")
    assert any("WARNING" in x and "load" in x for x in lines)


def test_probe_reads_and_never_writes() -> None:
    """The probe is a capture: no redirect into a file, no tee, no -lgc."""
    script = scc.node_script(5.0)
    assert ">" not in script.replace("2>&1", "").replace("2>/dev/null", "")
    for forbidden in ("tee ", "-lgc", "-rgc", "reboot", "hwclock", "systemctl"):
        assert forbidden not in script
    assert "sleep 5" in script


def test_window_must_be_positive() -> None:
    with pytest.raises(SystemExit):
        scc.main(["--window", "0", "--node", "head"])
