"""Tests for the preflight check.

This parses `ps` and `lsof` output, which is exactly the kind of code that
fails silently: a format drift makes every check pass vacuously and the warning
that should have fired never does. The samples below are real output captured
on this machine on 2026-08-28, with a GLM llama-server holding 77.6 GiB.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import preflight
import pytest

REPO_ROOT = pathlib.Path(preflight.__file__).resolve().parent.parent.parent

# `ps -eo pid,rss,etime,command`. RSS is KiB on macOS. The header is present and
# must be skipped; the command column contains spaces and must not be split on
# them. ELAPSED was added for #145: a server that has been resident for hours
# with no run in progress is a leftover, and RSS alone cannot say that.
PS = """\
  PID    RSS  ELAPSED COMMAND
43967 81330176 04:12:57 ./build/bin/llama-server --model /Users/e/models/GLM-5.3-Flash-GGUF/x.gguf -c 65536
44957   9184    09:31 /opt/homebrew/.../Python.app/Contents/MacOS/Python shim.py --port 11501
  501   4096 12-01:56:24 /sbin/launchd
83210 2097152 01:54:30 ollama serve
"""

# `lsof -nP -iTCP -sTCP:LISTEN`. The name column is truncated to 9 characters.
LSOF = """\
COMMAND     PID   USER   FD   TYPE             DEVICE SIZE/OFF NODE NAME
llama-ser 43967      e   28u  IPv4 0x1234      0t0    TCP 127.0.0.1:8030 (LISTEN)
Python    44957      e    6u  IPv4 0x5678      0t0    TCP 127.0.0.1:11501 (LISTEN)
ollama    83210      e    9u  IPv4 0x9abc      0t0    TCP 127.0.0.1:11434 (LISTEN)
rapportd    701      e    4u  IPv4 0xdef0      0t0    TCP *:49152 (LISTEN)
"""


def test_only_inference_processes_are_reported():
    got = {p.pid: p for p in preflight.parse_ps(PS)}
    assert set(got) == {43967, 83210}, "launchd and the shim are not inference"


def test_resident_memory_is_converted_from_kib_to_gib():
    got = {p.pid: p for p in preflight.parse_ps(PS)}
    assert round(got[43967].rss_gib, 1) == 77.6
    assert round(got[83210].rss_gib, 1) == 2.0


def test_the_command_line_survives_its_spaces():
    got = {p.pid: p for p in preflight.parse_ps(PS)}
    assert "GLM-5.3-Flash" in got[43967].command
    assert got[43967].command.endswith("-c 65536")


def test_a_header_only_listing_yields_nothing_rather_than_crashing():
    assert preflight.parse_ps("  PID    RSS  ELAPSED COMMAND\n") == []
    assert preflight.parse_ps("") == []


def test_listening_ports_are_read_off_lsof():
    got = preflight.parse_lsof(LSOF)
    assert got[8030] == 43967
    assert got[11501] == 44957
    assert got[11434] == 83210


def test_a_wildcard_listener_is_still_a_port():
    """`*:49152` has no address to split on the way `127.0.0.1:8030` does."""
    assert preflight.parse_lsof(LSOF)[49152] == 701


def test_backend_ports_come_from_the_selected_backends_only():
    backends = {
        "glm53": {"base_url": "http://127.0.0.1:11501"},
        "ds4": {"base_url": "http://127.0.0.1:8000"},
        "opus5": {},  # hosted; no port at all
    }
    assert preflight.backend_ports(backends) == {11501, 8000}


def test_a_props_url_port_counts_as_expected_too():
    """A backend behind the shim names the real server; both ports are ours."""
    backends = {
        "glm53": {
            "base_url": "http://127.0.0.1:11501",
            "props_url": "http://127.0.0.1:8030",
        }
    }
    assert preflight.backend_ports(backends) == {11501, 8030}


def test_a_models_url_port_counts_as_expected_too():
    """#78: `models_url` is props_url's /v1/models twin -- the upstream it
    names is ours, so a server on it must not read as stale."""
    backends = {
        "glm53ds4shim": {
            "base_url": "http://127.0.0.1:8100",
            "models_url": "http://127.0.0.1:8000",
        }
    }
    assert preflight.backend_ports(backends) == {8100, 8000}


# --- the check itself -----------------------------------------------------


def test_a_server_on_an_unselected_port_is_flagged_with_its_memory():
    """The case that prompted this: GLM left up, holding 77.6 GiB, unused."""
    got = preflight.check(PS, LSOF, expected_ports={8000})
    assert [p.pid for p in got.stale] == [43967]
    assert round(got.stale[0].rss_gib, 1) == 77.6


def test_an_idle_daemon_on_an_unselected_port_is_not_worth_a_warning():
    """Ollama sits at ~2 GiB with nothing loaded and is usually up on purpose.

    Warning about it every run would make the warning routine, and a routine
    warning is one nobody reads. It still counts toward the memory total.
    """
    got = preflight.check(PS, LSOF, expected_ports={8000})
    assert 83210 not in [p.pid for p in got.stale]
    assert round(got.total_gib, 1) == 79.6


def test_the_same_daemon_is_flagged_once_it_has_a_model_loaded():
    """The threshold is about resident weights, not about which process it is."""
    loaded = PS.replace(
        "83210 2097152 01:54:30 ollama", "83210 62914560 01:54:30 ollama"
    )
    got = preflight.check(loaded, LSOF, expected_ports={8000})
    assert 83210 in [p.pid for p in got.stale]


def test_a_server_that_is_a_selected_backend_is_not_stale():
    got = preflight.check(PS, LSOF, expected_ports={8030, 11434})
    assert got.stale == []


def test_total_resident_counts_every_inference_process_not_just_stale_ones():
    got = preflight.check(PS, LSOF, expected_ports={8030})
    assert round(got.total_gib, 1) == 79.6  # 77.6 GLM + 2.0 ollama


def test_headroom_is_what_is_left_under_the_metal_ceiling():
    got = preflight.check(PS, LSOF, expected_ports={8030}, ceiling_gib=112.0)
    assert round(got.headroom_gib, 1) == 32.4


def test_a_shell_that_merely_mentions_a_server_is_not_a_server():
    """The self-match trap. `pgrep -f` has bitten this project once already."""
    ps = "  PID    RSS  ELAPSED COMMAND\n87535   9184    00:02 /bin/zsh -c grep llama-server /var/log/x\n"
    assert preflight.parse_ps(ps) == []


def test_an_inference_process_with_no_listener_is_still_counted():
    """A server still loading has not bound its port yet. It holds memory now."""
    ps = "  PID    RSS  ELAPSED COMMAND\n99 52428800    00:44 ./build/bin/llama-server --model x.gguf\n"
    got = preflight.check(
        ps, "COMMAND PID USER FD TYPE DEVICE SIZE NODE NAME\n", expected_ports={8000}
    )
    assert round(got.total_gib, 1) == 50.0
    # No port, so it cannot be matched to a backend -- report it, do not guess.
    assert got.stale == [] and len(got.unmatched) == 1


def test_a_clean_machine_produces_no_warnings():
    empty_ps = "  PID    RSS  ELAPSED COMMAND\n  501   4096 01:02:03 /sbin/launchd\n"
    got = preflight.check(empty_ps, LSOF, expected_ports={8000})
    assert got.total_gib == 0.0
    assert got.warnings() == []


def test_the_warning_names_the_pid_and_the_memory_so_it_can_be_acted_on():
    got = preflight.check(PS, LSOF, expected_ports={8000})
    text = " ".join(got.warnings())
    assert "43967" in text and "77.6" in text


# ---------------------------------------------------------------- #145: age
#
# `stack_agent_ab.sh` leaked its last server on every clean finish -- four runs
# in a row, most recently 97.9 GiB. Preflight called the machine healthy each
# time, because a leftover from a finished run looks exactly like a server the
# current run needs. Resident time is what separates them, so it is parsed and
# reported rather than left in a column nobody reads.


def test_elapsed_time_is_parsed_from_every_shape_ps_uses():
    """`[[dd-]hh:]mm:ss`. All three appear on a machine that has been up a while."""
    assert preflight.parse_etime("00:44") == 44
    assert preflight.parse_etime("09:31") == 571
    assert preflight.parse_etime("04:12:57") == 15177
    assert preflight.parse_etime("12-01:56:24") == 1043784


def test_an_unreadable_elapsed_field_is_none_rather_than_a_guess():
    assert preflight.parse_etime("") is None
    assert preflight.parse_etime("ELAPSED") is None
    assert preflight.parse_etime("::") is None


def test_age_reaches_the_proc():
    got = {p.pid: p for p in preflight.parse_ps(PS)}
    assert got[43967].age_s == 15177
    assert got[83210].age_s == 6870


def test_the_age_is_rendered_for_a_human_not_in_seconds():
    assert preflight.human_age(44) == "44s"
    assert preflight.human_age(571) == "9m"
    assert preflight.human_age(15177) == "4h12m"
    assert preflight.human_age(1043784) == "12d1h"
    assert preflight.human_age(None) == "unknown"


def test_the_warning_says_how_long_the_server_has_been_resident():
    """The sentence that would have caught #145 four runs earlier."""
    got = preflight.check(PS, LSOF, expected_ports={8000})
    text = " ".join(got.warnings())
    assert "4h12m" in text, "a leftover is identified by its age, not its size"


def test_the_warning_says_what_claims_the_port_when_nothing_does():
    got = preflight.check(PS, LSOF, expected_ports={8000})
    assert "no selected backend" in " ".join(got.warnings())


def test_the_old_three_column_header_is_refused_rather_than_misread():
    """A format drift must fail loudly.

    Splitting a three-column line four ways puts the binary in the elapsed
    field and truncates the command, which would report a server under the
    wrong name and an age of `unknown` -- a check that passes vacuously, which
    is the failure this whole module exists to avoid.
    """
    old = (
        "  PID    RSS COMMAND\n43967 81330176 ./build/bin/llama-server --model x.gguf\n"
    )
    with pytest.raises(ValueError, match="ELAPSED"):
        preflight.parse_ps(old)


def test_standalone_use_judges_nothing_stale():
    """`expected_ports=None` means no run was planned, so nothing conflicts.

    An empty set would be a different claim -- "a run is planned and uses no
    ports" -- and would mark every healthy server stale. Running the tool by
    hand warned about ds4-server while ds4-server was the intended backend.
    """
    got = preflight.check(PS, LSOF, expected_ports=None)
    assert got.stale == []
    assert round(got.total_gib, 1) == 79.6  # still reports what is held


def test_an_empty_set_still_means_everything_is_unexpected():
    """The distinction must survive: a planned run with no ports is a conflict."""
    assert len(preflight.check(PS, LSOF, expected_ports=set()).stale) == 1


# --- the Metal ceiling is machine state that does not survive a reboot ------


def test_a_raised_ceiling_is_read_from_the_sysctl():
    """`iogpu.wired_limit_mb` reports the override in MB, or 0 for the default."""
    assert preflight.parse_wired_limit("iogpu.wired_limit_mb: 114688") == 112.0


def test_an_unset_limit_reports_none_not_zero_gib():
    """0 means "no override", not "no memory". Reporting 0.0 GiB would be a lie."""
    assert preflight.parse_wired_limit("iogpu.wired_limit_mb: 0") is None
    assert preflight.parse_wired_limit("") is None
    assert preflight.parse_wired_limit("sysctl: unknown oid") is None


def test_the_ceiling_falls_back_to_the_stock_default_when_unset():
    """Measured on this machine at 107.52 GiB before #30's sysctl was applied.

    preflight hardcoded 112.0, which is only true *because* the sysctl is set --
    and until 2026-09-01 it did not survive a reboot. On a fresh boot the old constant would
    have overstated headroom by 4.5 GiB, which is the difference between a
    model fitting and ds4 planning a working set the device cannot honor
    (antirez/ds4#890).
    """
    assert preflight.ceiling_gib("iogpu.wired_limit_mb: 114688") == 112.0
    assert (
        preflight.ceiling_gib("iogpu.wired_limit_mb: 0") == preflight.STOCK_CEILING_GIB
    )
    assert preflight.STOCK_CEILING_GIB == 107.52


# --- Metal tensor API (#78) ------------------------------------------------
#
# ggml-org/llama.cpp#27461: on an M5 the tensor API probe could fail silently
# and prefill would run on general-purpose ALUs instead of the Neural
# Accelerators. One warning line during device init, then normal output.


def test_metal_tensor_reads_the_enabled_line():
    text = (
        "ggml_metal_device_init: has unified memory    = true\n"
        "ggml_metal_device_init: has bfloat            = true\n"
        "ggml_metal_device_init: has tensor            = true\n"
    )
    assert preflight.parse_metal_tensor(text) is True


def test_metal_tensor_reads_the_disabled_line():
    text = (
        "ggml_metal_device_init: - the tensor API is not supported in this "
        "environment - disabling\n"
        "ggml_metal_device_init: has tensor            = false\n"
    )
    assert preflight.parse_metal_tensor(text) is False


def test_metal_tensor_is_unknown_when_absent():
    """A missing line must not read as False.

    Absent means we could not tell -- an older binary, a non-Metal build. A
    False would send someone chasing a regression that is really a parse gap.
    """
    assert (
        preflight.parse_metal_tensor("ggml_metal_device_init: has bfloat = true\n")
        is None
    )
    assert preflight.parse_metal_tensor("") is None


def test_metal_tensor_reads_stderr_not_just_stdout(tmp_path, monkeypatch):
    """ggml logs device init to stderr.

    The first version of this check read stdout only, returned None against a
    healthy build, and would have reported "unknown" forever. Caught by running
    it against the real binary, not by the unit tests -- which is the argument
    for keeping this one.
    """
    root = tmp_path / "llama.cpp"
    binary = root / "build" / "bin" / "llama-bench"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\necho 'has tensor = true' >&2\n")
    binary.chmod(0o755)
    assert preflight.metal_tensor_api(root) is True


def test_metal_tensor_prefers_the_newer_build_dir(tmp_path):
    """build2/ is the current build; build/ may be a preserved older one."""
    root = tmp_path / "llama.cpp"
    for name, value in (("build", "false"), ("build2", "true")):
        binary = root / name / "bin" / "llama-bench"
        binary.parent.mkdir(parents=True)
        binary.write_text(f"#!/bin/sh\necho 'has tensor = {value}' >&2\n")
        binary.chmod(0o755)
    assert preflight.metal_tensor_api(root) is True


# --- platform honesty (#81) -----------------------------------------------


def test_no_metal_ceiling_is_reported_off_darwin(monkeypatch):
    """A fabricated number is worse than an absent one.

    On Linux the sysctl is absent and the old fallback returned the macOS
    128 GiB-host default, so preflight printed "107.5 GiB headroom under a
    107.52 GiB Metal ceiling (stock)" on a 30 GiB box. That is the confident
    kind of wrong, on the machine fact this project treats as load-bearing.
    """
    monkeypatch.setattr(sys, "platform", "linux")
    ceiling, raised = preflight.metal_ceiling()
    assert ceiling is None
    assert raised is False


def test_the_ceiling_is_still_read_on_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        preflight, "_capture", lambda argv: "iogpu.wired_limit_mb: 114688"
    )
    ceiling, raised = preflight.metal_ceiling()
    assert ceiling == 112.0
    assert raised is True


def test_confinement_names_what_actually_confined_the_agent(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert preflight.confinement() == "sandbox-exec"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(preflight, "BWRAP", pathlib.Path("/bin/sh"))
    monkeypatch.setattr(preflight, "_bwrap_ok", lambda: True)
    assert preflight.confinement() == "bwrap"
    monkeypatch.setattr(preflight, "_bwrap_ok", lambda: False)
    assert preflight.confinement() == "none"
    monkeypatch.setattr(preflight, "_bwrap_ok", lambda: True)
    monkeypatch.setattr(preflight, "BWRAP", pathlib.Path("/nonexistent/bwrap"))
    assert preflight.confinement() == "none"


def test_log_report_does_not_print_a_ceiling_off_darwin(monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")
    # Pin the bwrap probe: the confinement it names depends on the host (#477).
    monkeypatch.setattr(preflight, "_bwrap_ok", lambda: False)
    report = preflight.Report([], [], 0.0, 0.0)
    with caplog.at_level("INFO"):
        preflight.log_report(report)
    text = caplog.text
    assert "Metal ceiling" not in text or "no Metal ceiling" in text
    assert "confinement: none" in text


def test_machine_facts_describe_this_machine(monkeypatch):
    """Whatever the platform, the row must be able to name its hardware."""
    facts = preflight.machine_facts()
    assert facts["arch"]
    assert facts["os"]
    assert facts["confinement"] in {"sandbox-exec", "bwrap", "none"}
    assert isinstance(facts["cpu_count"], int)


def test_machine_facts_omit_the_metal_ceiling_off_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(preflight, "_bwrap_ok", lambda: False)
    facts = preflight.machine_facts()
    assert "metal_ceiling_gib" not in facts
    assert facts["confinement"] == "none"


def test_memory_is_read_from_proc_on_linux(monkeypatch, tmp_path):
    """Linux reports kB in /proc/meminfo; macOS reports bytes from a sysctl."""
    monkeypatch.setattr(sys, "platform", "linux")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       32821180 kB\nMemFree: 1 kB\n")
    monkeypatch.setattr(pathlib, "Path", lambda p: meminfo)
    assert preflight.total_memory_gib() == 31.3


def test_first_match_returns_none_when_absent():
    assert preflight._first_match("a: 1\nb: 2\n", "c") is None
    assert preflight._first_match("model name\t: Ryzen", "model name") == "Ryzen"


# --- the shim's upstream is not stale (#132) -------------------------------
#
# A backend behind the tool shim names only the shim in base_url, so the
# expected ports are {8101} -- while the model lives in the ds4-server on
# :8000 upstream, holding 74.3 GiB. Preflight warned about the one process
# the run could not do without. The warning was right about the ports and
# wrong about the conclusion.

SHIM_PS = """\
  PID    RSS  ELAPSED COMMAND
21095   9184    18:02 /opt/homebrew/.../Python.app/Contents/MacOS/Python ds4_qwen_tool_shim.py --port 8101 --upstream http://127.0.0.1:8000
 8110 77957862    17:44 ./ds4-server --model ~/models/qwen.gguf --port 8000 --mtp-draft 7
"""

SHIM_LSOF = """\
COMMAND     PID   USER   FD   TYPE             DEVICE SIZE/OFF NODE NAME
Python    21095      e   6u  IPv4 0x5678      0t0    TCP 127.0.0.1:8101 (LISTEN)
ds4-serv   8110      e   9u  IPv4 0x9abc      0t0    TCP 127.0.0.1:8000 (LISTEN)
"""


def test_the_upstream_of_a_selected_shim_is_not_stale():
    """The case the issue observed live: shim selected, server falsely stale."""
    got = preflight.check(SHIM_PS, SHIM_LSOF, expected_ports={8101})
    assert got.stale == []
    # The 74.3 GiB still counts: exempt from 'stale' is not 'invisible'.
    assert round(got.total_gib, 1) == 74.3


def test_a_shim_whose_own_port_is_not_selected_shields_nothing():
    """A leftover shim from a different run must not exempt its upstream."""
    got = preflight.check(SHIM_PS, SHIM_LSOF, expected_ports={9000})
    assert [p.pid for p in got.stale] == [8110]


def test_without_a_shim_running_the_server_is_stale_again():
    no_shim = "\n".join(
        line for line in SHIM_PS.splitlines() if "ds4_qwen_tool_shim.py" not in line
    )
    got = preflight.check(no_shim, SHIM_LSOF, expected_ports={8101})
    assert [p.pid for p in got.stale] == [8110]


def test_a_process_that_merely_mentions_the_shim_shields_nothing():
    """The self-match trap, again. Mentions without both flags parse to nothing."""
    ps = (
        "  PID    RSS COMMAND\n"
        "87535   9184 /bin/zsh -c tail -f ds4_qwen_tool_shim.log\n"
        "87536   9184 /bin/zsh -c grep ds4_qwen_tool_shim.py /var/log/x\n"
    )
    assert preflight.shim_upstream_ports(ps, {8101}) == set()


def test_shim_upstream_ports_read_both_flag_forms():
    """`--upstream=URL` and `--upstream URL` both name the port."""
    ps = (
        "  PID    RSS COMMAND\n"
        "1 9184 python ds4_qwen_tool_shim.py --port 8101"
        " --upstream http://127.0.0.1:8000\n"
        "2 9184 python ds4_qwen_tool_shim.py --port 8102"
        " --upstream=http://127.0.0.1:8001\n"
    )
    assert preflight.shim_upstream_ports(ps, {8101, 8102}) == {8000, 8001}


def test_shim_upstream_ports_need_a_port_in_the_url():
    """An upstream URL with no port cannot name one; it shields nothing."""
    ps = (
        "  PID    RSS COMMAND\n"
        "1 9184 python ds4_qwen_tool_shim.py --port 8101"
        " --upstream http://localhost\n"
    )
    assert preflight.shim_upstream_ports(ps, {8101}) == set()


# --- a red main is learned at preflight, not seventeen hours later (#129) --
#
# Both red streaks this repo has had were found by a person going looking:
# one ran 20 runs over 17 hours before anyone noticed, and the fix then took
# seven minutes. Preflight runs before every session, so the check belongs
# here. Advisory like the rest of preflight: it warns and never refuses.


def test_a_streak_counts_consecutive_reds_from_the_newest():
    assert preflight.ci_streak(["failure", "failure", "failure"]) == 3
    assert preflight.ci_streak(["failure", "failure", "success", "failure"]) == 2
    # newest first: a green run in front means there is no streak at all
    assert preflight.ci_streak(["success", "failure", "failure"]) == 0


def test_a_run_without_a_verdict_is_not_evidence_either_way():
    """In-progress and cancelled runs neither extend nor break the streak.

    A cancelled run is a deliberate stop, not a red; an in-progress run has
    no verdict yet. The reds behind them are still real.
    """
    assert preflight.ci_streak([None, "in_progress", "failure", "failure"]) == 2
    assert preflight.ci_streak(["cancelled", "failure"]) == 1
    assert preflight.ci_streak(["in_progress"]) == 0
    assert preflight.ci_streak([]) == 0


def test_a_timed_out_run_is_red():
    assert preflight.ci_streak(["timed_out", "failure"]) == 2


def test_an_unknown_conclusion_ends_the_streak_rather_than_extending_it():
    """A conclusion we do not know must not be counted as skip.

    If GitHub grows a new red conclusion, reading it as 'no verdict' would
    silence the warning; reading it as 'not red' understates the streak. The
    conservative choice is to stop counting.
    """
    assert preflight.ci_streak(["failure", "some_new_state"]) == 1


def test_the_gh_call_names_the_repo_branch_and_a_short_limit(monkeypatch):
    seen = {}

    def fake(argv):
        seen["argv"] = argv
        return '[{"conclusion": "success"}]'

    monkeypatch.setattr(preflight, "_capture", fake)
    preflight.log_ci_status()
    argv = seen["argv"]
    assert "evanwtf/local-llm" in argv
    assert argv[argv.index("--branch") + 1] == "main"
    assert argv[argv.index("--limit") + 1] == "5"


def test_two_reds_in_a_row_warn_at_preflight(caplog, monkeypatch):
    reds = json.dumps([{"conclusion": "failure"}, {"conclusion": "timed_out"}])
    monkeypatch.setattr(preflight, "_capture", lambda argv: reds)
    with caplog.at_level("INFO"):
        preflight.log_ci_status()
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    text = " ".join(r.message for r in caplog.records)
    assert "2" in text and "RED" in text


def test_one_red_is_info_not_a_warning(caplog, monkeypatch):
    """One red can be a flake. A flake that shouts is noise by the time the
    real streak lands, and a warning nobody reads is worth less than no
    warning at all."""
    one_red = json.dumps([{"conclusion": "failure"}, {"conclusion": "success"}])
    monkeypatch.setattr(preflight, "_capture", lambda argv: one_red)
    with caplog.at_level("INFO"):
        preflight.log_ci_status()
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert any("1" in r.message for r in caplog.records)


def test_green_ci_says_so_and_claims_nothing_more(caplog, monkeypatch):
    """'No red' is the claim; 'green' would vouch for runs we did not see."""
    green = json.dumps([{"conclusion": "success"}] * 5)
    monkeypatch.setattr(preflight, "_capture", lambda argv: green)
    with caplog.at_level("INFO"):
        preflight.log_ci_status()
    text = " ".join(r.message for r in caplog.records)
    assert "no red" in text


def test_gh_that_answers_garbage_is_info_not_an_error(caplog, monkeypatch):
    monkeypatch.setattr(preflight, "_capture", lambda argv: "not json")
    with caplog.at_level("INFO"):
        preflight.log_ci_status()  # must not raise
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("could not" in r.message for r in caplog.records)


def test_a_missing_gh_is_info_not_a_crash(caplog, monkeypatch):
    def raise_fnfe(argv):
        raise FileNotFoundError("gh")

    monkeypatch.setattr(preflight, "_capture", raise_fnfe)
    with caplog.at_level("INFO"):
        preflight.log_ci_status()  # must not raise
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_offline_skips_the_gh_call_entirely(caplog, monkeypatch):
    def explode(argv):
        raise AssertionError("no network under --offline")

    monkeypatch.setattr(preflight, "_capture", explode)
    with caplog.at_level("INFO"):
        preflight.log_ci_status(offline=True)
    assert any("offline" in r.message.lower() for r in caplog.records)


def test_main_actually_calls_the_ci_check(monkeypatch):
    """The check was written, tested, and never called (#129).

    Ten passing tests proved `log_ci_status` behaved correctly and none of
    them proved it ran. That is the same failure #129 is about -- a check
    nobody invokes -- so the wiring gets its own test rather than trusting
    that a call site added once stays there.
    """
    called: list[bool] = []
    monkeypatch.setattr(preflight, "log_ci_status", lambda *a, **k: called.append(True))
    monkeypatch.setattr(preflight, "log_versions", lambda *a, **k: None)
    # Patched for isolation: the client check reads upstream release versions,
    # and this test is about the CI check being called. It no longer refuses --
    # nothing pins a client any more (#131) -- but it did when this comment was
    # first written, and the test failed the moment Claude Code self-updated
    # 2.1.260 -> 2.1.261 mid-session. Test one behavior at a time.
    monkeypatch.setattr(preflight, "check_client_versions", lambda **k: False)
    monkeypatch.setattr(
        preflight,
        "inspect",
        lambda *a, **k: preflight.Report(
            stale=[], unmatched=[], total_gib=128.0, headroom_gib=100.0
        ),
    )
    monkeypatch.setattr(preflight, "log_report", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["preflight", "--offline"])
    preflight.main()
    assert called, "main() ran without calling log_ci_status"


def test_main_actually_calls_the_machine_header_check(monkeypatch):
    """#305 item 1: preflight.main() checks live facts against the ledger header."""
    import machine_header

    called: list[bool] = []

    def fake_check(*a, **k):
        called.append(True)
        return []

    monkeypatch.setattr(machine_header, "check_ledger", fake_check)
    monkeypatch.setattr(preflight, "log_ci_status", lambda *a, **k: None)
    monkeypatch.setattr(preflight, "log_versions", lambda *a, **k: None)
    monkeypatch.setattr(preflight, "check_client_versions", lambda **k: False)
    monkeypatch.setattr(
        preflight,
        "inspect",
        lambda *a, **k: preflight.Report(
            stale=[], unmatched=[], total_gib=128.0, headroom_gib=100.0
        ),
    )
    monkeypatch.setattr(preflight, "log_report", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["preflight", "--offline"])
    assert preflight.main() == 0
    assert called, "main() ran without calling machine_header.check_ledger"


def test_no_versions_does_not_reach_the_network(monkeypatch):
    """--no-versions means servers only; it must not make a gh call."""
    called: list[bool] = []
    monkeypatch.setattr(preflight, "log_ci_status", lambda *a, **k: called.append(True))
    monkeypatch.setattr(preflight, "check_client_versions", lambda **k: False)
    monkeypatch.setattr(
        preflight,
        "inspect",
        lambda *a, **k: preflight.Report(
            stale=[], unmatched=[], total_gib=128.0, headroom_gib=100.0
        ),
    )
    monkeypatch.setattr(preflight, "log_report", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["preflight", "--no-versions"])
    preflight.main()
    assert not called


def test_crossing_the_ollama_sampler_boundary_is_named(caplog):
    """#84: BEHIND on this one line nudges toward the action that silently
    changes the sampler for every future row."""
    with caplog.at_level("WARNING"):
        preflight.warn_if_ollama_upgrade_changes_the_sampler("0.33.2", "v0.33.3")
    text = " ".join(r.message for r in caplog.records)
    assert "0.33.3" in text and "#84" in text


def test_an_upgrade_that_stays_below_the_boundary_says_nothing():
    """Not every ollama upgrade changes the sampler; only this line does."""
    import logging

    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collect()
    preflight.logger.addHandler(handler)
    try:
        preflight.warn_if_ollama_upgrade_changes_the_sampler("0.33.0", "0.33.2")
    finally:
        preflight.logger.removeHandler(handler)
    assert not records


def test_already_past_the_boundary_says_nothing(caplog):
    """Once both sides are past it there is no crossing left to warn about."""
    with caplog.at_level("WARNING"):
        preflight.warn_if_ollama_upgrade_changes_the_sampler("0.33.3", "0.34.0")
    assert not caplog.records


def test_an_unreadable_version_warns_about_nothing(caplog):
    with caplog.at_level("WARNING"):
        preflight.warn_if_ollama_upgrade_changes_the_sampler("nightly", "0.33.3")
        preflight.warn_if_ollama_upgrade_changes_the_sampler("0.33.2", None)
    assert not caplog.records


def test_version_tuple_reads_a_leading_v_and_an_rc_suffix():
    assert preflight._version_tuple("v0.33.3") == (0, 33, 3)
    assert preflight._version_tuple("0.33.3-rc0") == (0, 33, 3)
    assert preflight._version_tuple("") is None


# --- #133: the run lock -------------------------------------------------


def test_no_lock_file_is_free():
    assert preflight.lock_state(None, "mac", 1)[0] == "free"


def test_a_live_lock_from_another_process_is_held():
    lock = {"hostname": "mac", "pid": os.getpid(), "what": "#118 arm A"}
    state, why = preflight.lock_state(lock, "mac", os.getpid() + 1)
    assert state == "held"
    assert "#118 arm A" in why


def test_our_own_lock_is_not_an_obstacle():
    lock = {"hostname": "mac", "pid": 4242}
    assert preflight.lock_state(lock, "mac", 4242)[0] == "ours"


def test_a_dead_pid_is_stale_and_its_contents_are_reported():
    """A stale lock is never stolen silently: what it recorded is what turns
    "something crashed" into "the 03:00 arm A died"."""
    dead = 999_999
    assert not preflight._pid_alive(dead)
    lock = {"hostname": "mac", "pid": dead, "what": "#118 arm A", "started": "03:00"}
    state, why = preflight.lock_state(lock, "mac", os.getpid())
    assert state == "stale"
    assert "#118 arm A" in why and "03:00" in why


def test_a_lock_from_another_machine_is_refused_not_adopted():
    """A lock is a claim on one machine. Syncing one must not wedge the other
    tier, and must not be taken over either."""
    lock = {"hostname": "linux-box", "pid": os.getpid()}
    state, why = preflight.lock_state(lock, "mac", os.getpid())
    assert state == "foreign"
    assert "linux-box" in why


def test_a_corrupt_lock_reads_as_held_not_as_free():
    """An unparseable lock is evidence something went wrong while claiming the
    machine -- which is exactly when a second run must not start."""
    assert preflight.lock_state({"corrupt": True}, "mac", 1)[0] == "corrupt"
    assert preflight.lock_state({"hostname": "mac", "pid": "nope"}, "mac", 1)[0] == (
        "corrupt"
    )


def test_unreadable_lock_json_is_corrupt_rather_than_absent(tmp_path):
    path = tmp_path / ".run-lock.json"
    path.write_text("{not json")
    assert preflight.read_lock(path) == {"corrupt": True}


def test_a_missing_lock_file_reads_as_none(tmp_path):
    assert preflight.read_lock(tmp_path / "nothing.json") is None


def test_the_lock_is_gitignored_because_it_is_machine_local():
    """#133: syncing a lock would let one machine wedge the other."""
    ignored = (REPO_ROOT / ".gitignore").read_text()
    assert ".run-lock.json" in ignored


def test_acquiring_a_free_lock_writes_what_and_who(tmp_path):
    path = tmp_path / ".run-lock.json"
    ok, _ = preflight.acquire_lock("#118 arm A", path, hostname="mac", pid=4242)
    assert ok
    got = json.loads(path.read_text())
    assert got["what"] == "#118 arm A"
    assert got["pid"] == 4242 and got["hostname"] == "mac"


def test_a_live_foreign_lock_refuses_hard(tmp_path):
    """The one place this module refuses instead of warning. Process detection
    is inferential and stays advisory; a lock is an explicit declaration."""
    path = tmp_path / ".run-lock.json"
    path.write_text(json.dumps({"hostname": "mac", "pid": os.getpid(), "what": "x"}))
    ok, why = preflight.acquire_lock("mine", path, hostname="mac", pid=os.getpid() + 1)
    assert not ok and "cannot take the run lock" in why


def test_a_stale_lock_is_not_taken_automatically(tmp_path):
    """Recovering from a crashed run is a decision with a name on it, not a
    side effect of the next run starting."""
    path = tmp_path / ".run-lock.json"
    path.write_text(json.dumps({"hostname": "mac", "pid": 999_999, "what": "dead"}))
    ok, why = preflight.acquire_lock("mine", path, hostname="mac", pid=os.getpid())
    assert not ok
    assert "stale" in why and "dead" in why
    assert path.exists(), "a stale lock must survive so it can be seen"


def test_release_drops_our_own_lock(tmp_path):
    path = tmp_path / ".run-lock.json"
    preflight.acquire_lock("mine", path, hostname="mac", pid=4242)
    ok, _ = preflight.release_lock(path, hostname="mac", pid=4242)
    assert ok and not path.exists()


def test_release_refuses_somebody_elses_lock(tmp_path):
    path = tmp_path / ".run-lock.json"
    path.write_text(json.dumps({"hostname": "mac", "pid": os.getpid(), "what": "x"}))
    ok, why = preflight.release_lock(path, hostname="mac", pid=os.getpid() + 1)
    assert not ok and "not ours" in why
    assert path.exists()


def test_releasing_when_there_is_no_lock_is_fine(tmp_path):
    ok, _ = preflight.release_lock(tmp_path / "none.json", hostname="mac", pid=1)
    assert ok


def test_every_measuring_entry_point_takes_the_lock():
    """#133: a guard the entry points do not call is the #129 mistake again."""
    for name in (
        "decode_ab.sh",
        "decode_ab_engine.sh",
        "restart_between_trials.sh",
        "restart_between_trials_armB.sh",
    ):
        text = (REPO_ROOT / "vault" / name).read_text()
        assert "--acquire-lock" in text, name
        assert "--release-lock" in text, name
        assert "trap " in text, f"{name} must release on exit"


def test_the_restart_scripts_hold_the_lock_across_the_whole_cycle():
    """#133: the window this lock exists for is the gap BETWEEN the runs,
    where ds4-server is deliberately down. Letting each inner run.py take and
    drop its own lock would leave exactly that gap unclaimed."""
    for name in ("restart_between_trials.sh", "restart_between_trials_armB.sh"):
        text = (REPO_ROOT / "vault" / name).read_text()
        assert "--no-lock" in text, f"{name}: inner run.py must not re-take it"
        assert text.index("--acquire-lock") < text.index("run_trial 1"), (
            f"{name}: the lock must be held before the first cycle"
        )


def test_the_repeat_harness_captures_state_and_refuses_to_clobber():
    """#136: runs accumulate, so a completed run must never be overwritten,
    and each start state must be captured rather than hoped for."""
    text = (REPO_ROOT / "vault" / "decode_ab_repeat.sh").read_text()
    assert "already holds CSVs, skipping" in text
    assert "thermals.py" in text
    assert "fancontrol status" in text
    assert "fancontrol max" not in text and "fancontrol set" not in text


def test_a_run_is_complete_only_when_every_csv_is_full():
    """A file being written already has a name and a header, so counting
    files reports a run finished while ds4-bench is still filling its last
    one -- and any statistic taken then includes a partial arm."""
    text = (REPO_ROOT / "vault" / "decode_ab_repeat.sh").read_text()
    assert "complete_runs()" in text
    # the skip guard must use it, not a bare ls
    assert 'complete_runs "$OUT"' in text
    # and it must delegate, so shell and poster cannot drift on the meaning
    assert "from post_ab_run import is_complete" in text


def test_the_status_script_delegates_and_never_prints_a_silent_blank():
    """Three copies of "complete" drifted apart in one afternoon (a03ca8d),
    and a blank field reads the same as "nothing to report"."""
    text = (REPO_ROOT / "vault" / "ab_status.sh").read_text()
    assert "from post_ab_run import is_complete" in text
    assert "REPORT FAILED" in text
    assert "no complete run yet" in text
    # stderr must not be discarded on the report call, or a failure is a blank
    assert "decode_ab_report.py $COMPLETE 2>&1" in text


def test_the_restart_cycles_audit_their_own_kv_prefix():
    """#64: a stalled prefix costs re-prefill every turn, and the audit is
    only possible while the server logs still exist. Running it inside the
    cycle beats hoping someone runs it later on a log since cleaned up."""
    for name in ("restart_between_trials.sh", "restart_between_trials_armB.sh"):
        text = (REPO_ROOT / "vault" / name).read_text()
        assert "kv_prefix_audit.py" in text, name
        assert "kv-prefix-audit.txt" in text, name
        # must not abort a completed cycle on an audit failure
        assert "|| true" in text, name


# --- the sherpa tier and its PR check (#225) ---------------------------------


def test_mlx_serve_is_a_sherpa_with_a_local_tree():
    """Same tier as ds4 since 2026-09-08.

    It is the faster stack on this laptop and may become the default, and its
    fixes arrive as open PRs from forks rather than as releases. A tier that
    names the repo but has no local tree gets no branch check, so both halves
    have to be present.
    """
    assert preflight.SHERPAS["mlx-serve"] == "ddalcu/mlx-serve"
    assert preflight.SHERPAS["ds4"] == "antirez/ds4"
    for name in preflight.SHERPAS:
        assert name in preflight.BUILDS, f"{name} is a sherpa with no local tree"


@pytest.mark.parametrize(
    "title",
    [
        "cuda: add opt-in ordered KV gathering for indexed decode",
        "feat(vision): append-only Qwen media history",
        "feat: classifier-free guidance for FLUX.2 klein base checkpoints",
        "Add Korean localization to MLX Core",
        "ROCm: fix build",
    ],
)
def test_work_for_other_hardware_is_not_a_preflight_warning(title):
    """Twelve warnings before every batch is the same as none.

    The two sherpas alone produced twelve WARNING lines, of which the loudest
    were a CUDA KV gather and a Korean localization. A check that cries wolf
    stops being read, and this one runs before every measurement.
    """
    assert not preflight.bears_on_this_machine(title)


@pytest.mark.parametrize(
    "title",
    [
        "fix(qwen4): NUL-truncated prompts, EOS-first spec rounds, cache unwind",
        "perf(qwen4): parallelise the PLE n-gram gather at prefill width",
        "server: restore the prompt frontier after cancelled generation",
        "kvstore: age the eviction value of unused checkpoints",
    ],
)
def test_work_that_could_move_a_number_here_stays_loud(title):
    assert preflight.bears_on_this_machine(title)


def test_an_unrecognised_title_stays_loud():
    """A denylist, deliberately.

    An allowlist silently drops the fix nobody thought to name -- which is the
    failure this whole check exists to prevent. Anything unrecognised is loud.
    """
    assert preflight.bears_on_this_machine("zqx: rework the frobnicator")
    assert preflight.bears_on_this_machine("")


# --- declared background samplers (#214) ---------------------------------

SAMPLER_PS = """\
  PID    RSS  ELAPSED COMMAND
47164   5400 20:14:02 /Users/me/Downloads/monitor-1.6.2/monitord
51000   3100 00:10:00 -zsh -c grep monitord sensors.csv
43967 81371136 02:10:11 ./ds4-server --port 8000
"""


def test_a_running_sampler_is_named():
    """monitord ran inside every measurement for 20 hours and nothing said so."""
    assert preflight.samplers(SAMPLER_PS) == ["monitord (pid 47164)"]


def test_a_command_that_only_mentions_a_sampler_is_not_one():
    text = SAMPLER_PS.replace(
        "47164   5400 20:14:02 /Users/me/Downloads/monitor-1.6.2/monitord\n", ""
    )
    assert preflight.samplers(text) == []


def test_a_model_server_is_not_a_sampler():
    assert "ds4-server" not in " ".join(preflight.samplers(SAMPLER_PS))


#: Live `ps -eo pid,rss,etime,command` lines from the DGX head with the
#: sparkDash container running (#1530, 2026-12-07).
SPARKDASH_PS = """\
  PID    RSS  ELAPSED COMMAND
 3466  51800 05:22:05 node --watch server/index.js
 3982 137612 05:22:05 /usr/local/bin/node server/index.js
 5100   3100 00:10:00 sh -c grep "node server/index.js" /tmp/out
"""


def test_sparkdash_is_declared_from_its_container_without_duplicates():
    """#1530: sparkDash runs as root inside the `sparkDash` container so
    /proc/<pid>/cwd is unreadable; container detection names it once."""
    got = preflight.samplers(
        SPARKDASH_PS,
        containers=[("sparkDash", 3466)],
        cwd_of=lambda _pid: "/app",
    )
    assert got == ["sparkDash (pid 3466)"]


def test_sparkdash_is_declared_from_ps_when_cwd_is_app():
    """#1530: fallback when running outside Docker or where /proc/<pid>/cwd is readable."""
    got = preflight.samplers(
        SPARKDASH_PS,
        cwd_of=lambda pid: "/app" if pid == 3982 else None,
    )
    assert got == ["sparkDash (pid 3982)"]


def test_unrelated_node_or_shell_is_not_sparkdash():
    assert (
        preflight.samplers(SPARKDASH_PS, cwd_of=lambda _pid: "/home/user/other") == []
    )
    assert preflight.samplers(SPARKDASH_PS, cwd_of=lambda _pid: None) == []
    shell_only = (
        "  PID    RSS  ELAPSED COMMAND\n"
        ' 5100   3100 00:10:00 sh -c grep "node server/index.js" /tmp/out\n'
    )
    assert preflight.samplers(shell_only, cwd_of=lambda _pid: "/app") == []


def test_docker_sampler_containers_reads_running_sparkdash_and_degrades_without_docker():
    def stub(argv):
        if argv[:2] == ["docker", "ps"]:
            return "prometheus\nsparkDash\n"
        if argv[:2] == ["docker", "inspect"] and argv[-1] == "sparkDash":
            return "3466\n"
        raise AssertionError(f"unexpected argv: {argv}")

    assert preflight.docker_sampler_containers(capture=stub) == [("sparkDash", 3466)]

    def no_docker(_argv):
        raise FileNotFoundError("docker")

    assert preflight.docker_sampler_containers(capture=no_docker) == []


def test_the_metal_equivalence_report_is_silent_off_macos(monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        preflight,
        "ds4_equivalence_state",
        lambda: (_ for _ in ()).throw(AssertionError),
    )
    with caplog.at_level("INFO"):
        preflight.report_ds4_equivalence()
    assert "Metal" not in caplog.text


def test_a_sushi_server_counts_as_inference():
    """#749: a resident Sushi server holds GPU memory like mlx-serve does."""
    ps = (
        "  PID    RSS ELAPSED COMMAND\n"
        "  501 67108864 01:00 /Users/x/git/sushi/zig-out/bin/sushi serve --model m\n"
    )
    assert [p.pid for p in preflight.parse_ps(ps)] == [501]


# --- Python-hosted engines: vLLM, SGLang, TensorFold ----------------------
#
# Each runs as a Python interpreter, so the executable is `python3` and the
# engine is the module after `-m` or the console script after the interpreter.
# Matching the executable alone made all three invisible: a stale one holding
# 48 GiB reported 0 GiB and no refusal. They run in Docker as root here, where
# `lsof` as the benchmark user sees no listener at all, so the port comes from
# the server's own `--port` when `lsof` cannot say.

PY_SERVERS_PS = """\
  PID    RSS  ELAPSED COMMAND
51001 50331648 02:10:00 /usr/bin/python3 -m vllm.entrypoints.openai.api_server --model /models/m --port 8030
51002 50331648 02:10:00 python3 -m sglang.launch_server --model-path /models/m --port 30000
51003 50331648 02:10:00 /usr/bin/python3 /usr/local/bin/tensorfold serve /models/m --tp 2 --rank 0 --master 127.0.0.1 --master-port 29500 --host 0.0.0.0 --port 8888
51004 50331648 02:10:00 /usr/bin/python3 /usr/local/bin/vllm serve /models/m --port 8000
"""

NO_LISTENERS = "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"


def test_the_tensorfold_zig_ranks_are_servers():
    """#680 finding 21: the #919 engine is two native binaries, not Python.

    Rank 0 serves (`scripts/run-zig.sh` in jayleaton/deepseek-v41-tensorfold-
    spark @2dcce03); rank 1 follows on the worker and holds as much memory.
    Neither name contains `tensorfold` as a Python console script would.
    """
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "61001 4400000 01:00:00 tensorfold-dsv41 serve /model --host 0.0.0.0 --port 8888\n"
        "61002 4400000 01:00:00 tf-dsv41-m1 follow /model\n"
        "61003 1000 00:01:00 bash scripts/run-zig.sh 0\n"
    )
    got = preflight.parse_ps(ps)
    assert [p.pid for p in got] == [61001, 61002]


def test_the_stock_tensorfold_release_binary_is_a_server():
    """#1481: `tensorfold-native` is the stock release's executable (#1095, #1469).

    On 2026-11-22 it held 95,538 MiB on the head while `machine_state.py` said
    "Currently on GPU: idle". The launcher runs it under `timeout` inside an
    `sh -c`; only the binary itself is a server, so a wrapper never counts twice.
    """
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "703273 1596 00:19:30 sh -c TENSORFOLD_NO_UPDATE_CHECK=1 TF_GLM_WORLD=2 timeout 14400 "
        "/home/u/tensorfold-native/tensorfold-1.3.4-linux-aarch64/bin/tensorfold-native serve /m\n"
        "703274 1624 00:19:30 timeout 14400 "
        "/home/u/tensorfold-native/tensorfold-1.3.4-linux-aarch64/bin/tensorfold-native serve /m\n"
        "703275 4400000 00:19:30 "
        "/home/u/tensorfold-native/tensorfold-1.3.4-linux-aarch64/bin/tensorfold-native serve /m "
        "--port 8888 --name GLM-5.3-Flash-EXL3\n"
    )
    got = preflight.parse_ps(ps)
    assert [p.pid for p in got] == [703275]
    assert [p.short for p in got] == ["tensorfold-native"]


def test_the_hyperflare_server_binary_is_a_server():
    """#1459: `flare run` is NVIDIA Hyperflare's native server, one rank per node.

    On 2026-11-27 both ranks held GLM-5.3-Flash while `machine_state.py` said
    "no model server is resident". A cargo build and the Debian package both
    count; the systemd-run wrapper that launched it does not.
    """
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "3834400 1500 05:10 systemd-run --user --unit=flare-rank0 "
        "/opt/u/hyperflare-inference/flare-cli/target/release/flare run /m --rank 0\n"
        "3834405 9000000 05:10 "
        "/opt/u/hyperflare-inference/flare-cli/target/release/flare run /m.safetensors "
        "--rank 0 --rendezvous 10.0.0.1:29800 --gpus 0 --port 8888\n"
        "3834406 8800000 04:00 /usr/bin/flare run --rank 1 --rendezvous 10.0.0.1:29800\n"
    )
    got = preflight.parse_ps(ps)
    assert [p.pid for p in got] == [3834405, 3834406]
    assert [p.short for p in got] == ["flare", "flare"]


@pytest.mark.parametrize(
    "command",
    [
        # Cloudflare's tunnel daemon: "flare" is a substring of its name.
        "/usr/bin/cloudflared tunnel run --token-file /etc/cf.token",
        # A cargo build script inside a Hyperflare checkout.
        (
            "/opt/u/hyperflare-inference-1459/target/release/build/"
            "flare-core-1a2b3c/build-script-build"
        ),
        # A Python from a Hyperflare venv.
        "/opt/u/hyperflare-inference/.venv/bin/python3 -m pytest -q",
        # The real CLI, but a download, not a server.
        (
            "/opt/u/hyperflare-inference/flare-cli/target/release/flare download "
            "hiroshiya/GLM-5.3-Flash-HYPERFLARE-GB10-TP2"
        ),
    ],
)
def test_a_process_that_only_names_flare_is_not_a_server(command):
    """#1529 item 2: the marker matched the executable path by substring, so
    each of these counted as a model server on a sample `ps`."""
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 9000000 05:10 {command}\n"
    assert preflight.parse_ps(ps) == []


def test_flare_global_options_before_run_still_mean_a_server():
    """`flare --config PATH run ...`: `--config` is the only global option of
    flare's top-level CLI (flare-cli/src/cli.rs `struct Cli` at d4a30dc0)."""
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "4243 9000000 05:10 /usr/bin/flare --config /etc/flare.toml run "
        "/m.safetensors --port 8888\n"
        "4244 9000000 05:10 /usr/bin/flare --config=/etc/flare.toml run /m\n"
        "4245 9000000 05:10 /usr/bin/flare --config /etc/flare.toml doctor\n"
    )
    got = preflight.parse_ps(ps)
    assert [p.pid for p in got] == [4243, 4244]
    assert [p.short for p in got] == ["flare", "flare"]


def test_an_orbit_rank_binary_is_a_server():
    """`flare orbit run --executable X` starts the cached binary
    `<cache>/bin/flare-<24 hex> run ...` on a peer (`binary_name_from_digest`
    in flare-cli/src/core_cache.rs at d4a30dc0: 12 digest bytes). Such a rank
    holds the model, so machine_state must not read the node as free."""
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "4246 9000000 05:10 /opt/u/.cache/flare/bin/flare-0123456789abcdef01234567 "
        "run --rank 1 --rendezvous 10.0.0.1:29800 --gpus 0\n"
        # Not 24 hex digits: not an orbit binary.
        "4247 9000000 05:10 /opt/u/.cache/flare/bin/flare-0123abc run --rank 1\n"
        "4248 9000000 05:10 /usr/bin/flare-helper run\n"
    )
    got = preflight.parse_ps(ps)
    assert [p.pid for p in got] == [4246]


def test_python_hosted_servers_are_found_by_module_or_script():
    got = preflight.parse_ps(PY_SERVERS_PS)
    assert [p.pid for p in got] == [51001, 51002, 51003, 51004]
    assert [p.short for p in got] == ["vllm", "sglang", "tensorfold", "vllm"]


def test_a_stale_python_server_is_counted_and_refused():
    """The finding's case: a resident vLLM nobody selected must refuse."""
    ps = PY_SERVERS_PS.splitlines()[0] + "\n" + PY_SERVERS_PS.splitlines()[1] + "\n"
    report = preflight.check(ps, NO_LISTENERS, expected_ports={8888})
    assert round(report.total_gib) == 48
    assert [p.pid for p in report.stale] == [51001]
    assert preflight.refuse_unless_empty(report, {"b": {}}) is not None


def test_the_runs_own_tensorfold_server_passes_the_gate():
    """The DGX cluster's run: a remote OpenCode client against TensorFold's
    rank 0 on :8888, in a root container that `lsof` cannot see. It holds
    memory, it is the run's own server, and the gate must let it through."""
    tf = PY_SERVERS_PS.splitlines()[0] + "\n" + PY_SERVERS_PS.splitlines()[3] + "\n"
    backends = {
        "glm53tf": {
            "base_url": "http://127.0.0.1:8888",
            "engine": "tensorfold",
            "topology": "remote",
        }
    }
    report = preflight.check(
        tf, NO_LISTENERS, expected_ports=preflight.backend_ports(backends)
    )
    assert report.stale == [] and report.unmatched == []
    assert round(report.total_gib) == 48
    assert preflight.refuse_unless_empty(report, backends) is None


def test_lsof_still_wins_over_argv_for_a_python_server():
    ps = PY_SERVERS_PS.splitlines()[0] + "\n" + PY_SERVERS_PS.splitlines()[1] + "\n"
    lsof = NO_LISTENERS + (
        "python3 51001 e 9u IPv4 0x1 0t0 TCP 127.0.0.1:8031 (LISTEN)\n"
    )
    assert [p.port for p in preflight.check(ps, lsof, {8030}).stale] == [8031]


def test_python_running_some_other_script_is_not_a_server():
    """A harness script or a test run that mentions an engine is not one."""
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "61001 50331648 00:10 /usr/bin/python3 scripts/stack_agent_ab.py --engine vllm\n"
        "61002 50331648 00:10 python3 -m pytest benchmarks/agent/test_vllm_spec.py\n"
        "61003 50331648 00:10 python3 benchmarks/agent/vllm_spec.py\n"
        "61004 50331648 00:10 /home/e/vllm/bin/python3 -c import vllm\n"
    )
    assert preflight.parse_ps(ps) == []


# The four processes of a live ACE Music service on the DGX head, 2026-12-20
# (#1732), with home paths shortened and long arguments cut.
ACE_PS = """\
  PID    RSS  ELAPSED COMMAND
81660 6364 00:15 /opt/u/ace/target/release/acemusic serve --models models --port 23765
81664 42156 00:14 /opt/u/ace/.venv/bin/python -m acemusic.engine --models /opt/u/ace/models
81689 2112932 00:14 /opt/u/ace/.venv/bin/python -m acemusic.backend.pytorch.lm --checkpoint /opt/u/ace/models/lm
81691 3016744 00:14 /opt/u/ace/.venv/bin/python -m acemusic.backend.pytorch.worker --dit /opt/u/ace/models/dit
"""


def test_an_ace_music_service_and_its_workers_are_servers():
    """#1732: the service held 25.8 GiB while machine_state said FREE. Each
    worker counts by itself, because it can outlive the service's unit."""
    got = preflight.parse_ps(ACE_PS)
    assert [p.pid for p in got] == [81660, 81664, 81689, 81691]
    assert {p.short for p in got} == {"acemusic"}


@pytest.mark.parametrize(
    "command",
    [
        # Client commands of the same binary, and a flag value named `serve`.
        "/opt/u/ace/target/release/acemusic run --example 009",
        "/opt/u/ace/target/release/acemusic service stop",
        "/opt/u/ace/target/release/acemusic run serve",
        # A driver, a build script and a test that only name it.
        "python3 scripts/ace_music_trial.py batch --acemusic /opt/acemusic serve",
        "/opt/u/ace/target/release/build/acemusic-1a2b/build-script-build serve",
        "/opt/u/acemusic/.venv/bin/python3 -m pytest -q",
        "python3 -m acemusic_tools.engine",
        "python3 -m acemusic.enginex",
    ],
)
def test_a_process_that_only_names_acemusic_is_not_a_server(command):
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 26000000 00:10 {command}\n"
    assert preflight.parse_ps(ps) == []


def test_ace_music_in_the_managed_runtime_is_a_server():
    """The service adds `-I` for its managed runtime (service.rs)."""
    ps = (
        "  PID    RSS  ELAPSED COMMAND\n"
        "4242 26000000 00:10 /opt/rt/bin/python -I -m acemusic.engine --out /o\n"
    )
    assert [p.short for p in preflight.parse_ps(ps)] == ["acemusic"]


def test_python_server_recognition_does_not_leak_into_other_markers():
    """machine_state passes its own markers (#277); a vLLM is not a bench."""
    assert preflight.parse_ps(PY_SERVERS_PS, markers=("ds4-bench",)) == []


def test_the_client_image_names_its_ripgrep_so_the_fix_splits_the_rows(monkeypatch):
    """#968: grep and glob failed in every image before the one with ripgrep.
    The pin in the client identity keeps those rows from pooling with later
    ones on the same OpenCode version."""
    monkeypatch.setenv("LOCAL_LLM_CLIENT_IMAGE", "1")
    monkeypatch.setenv("LOCAL_LLM_PINNED_OPENCODE", "1.18.34")
    monkeypatch.setenv("LOCAL_LLM_PINNED_UV", "0.12.23")
    monkeypatch.setenv("LOCAL_LLM_PINNED_PYTHON", "3.14.8")
    monkeypatch.delenv("LOCAL_LLM_PINNED_RIPGREP", raising=False)
    before = preflight.client_image()
    assert before == "opencode=1.18.34 uv=0.12.23 python=3.14.8"
    monkeypatch.setenv("LOCAL_LLM_PINNED_RIPGREP", "15.2.0")
    assert preflight.client_image() == f"{before} ripgrep=15.2.0"


# --- #953: memory on the GPU, and workers renamed by setproctitle ------------
#
# On GB10 unified memory a server's weights sit in CUDA allocations that RSS
# does not show: the cluster pick held 98 GiB on the GPU and 4.4 GiB of RSS.
# vLLM's engine worker renames itself `VLLM::EngineCore`, so no executable or
# module match sees it, and it is the process that holds the model.

TF_ONLY = "  PID    RSS  ELAPSED COMMAND\n" + PY_SERVERS_PS.splitlines()[3] + "\n"
SMALL_TF = TF_ONLY.replace("51003 50331648", "51003 4632848")
VLLM_API = (
    "  PID    RSS  ELAPSED COMMAND\n"
    "51001 1048576 02:10:00 /usr/bin/python3 -m vllm.entrypoints.openai.api_server"
    " --model /models/m --port 8030\n"
    "51010 2097152 02:09:00 VLLM::EngineCore\n"
)


def test_gpu_memory_counts_toward_what_a_server_holds():
    report = preflight.check(SMALL_TF, NO_LISTENERS, {8888}, gpu={51003: 98.0})
    assert round(report.total_gib) == 98
    assert report.stale == [] and report.unmatched == []


def test_a_stale_server_whose_weights_are_on_the_gpu_is_refused():
    """4.4 GiB of RSS is under SIGNIFICANT_GIB; 98 GiB on the GPU is not."""
    report = preflight.check(SMALL_TF, NO_LISTENERS, {8030}, gpu={51003: 98.0})
    assert [p.pid for p in report.stale] == [51003]


def test_a_renamed_worker_counts_toward_its_engine():
    """The run's own vLLM: the GPU memory is the worker's, the port the API
    server's. Attributed to its ancestor, it is expected, not a stranger."""
    report = preflight.check(
        VLLM_API,
        NO_LISTENERS,
        {8030},
        gpu={51010: 60.0},
        parent_of={51010: 51001}.get,
    )
    assert report.stale == [] and report.unmatched == []
    # max(RSS, GPU) for the engine that owns the worker: 60, not 1 + 60.
    assert round(report.total_gib) == 60


def test_a_renamed_worker_of_a_stale_engine_makes_it_stale():
    report = preflight.check(
        VLLM_API,
        NO_LISTENERS,
        {8888},
        gpu={51010: 60.0},
        parent_of={51010: 51001}.get,
    )
    assert [p.pid for p in report.stale] == [51001]


def test_a_gpu_holder_with_no_engine_ancestor_is_unmatched():
    """An orphaned worker whose API server died: no port, 60 GiB held."""
    report = preflight.check(
        "  PID    RSS  ELAPSED COMMAND\n",
        NO_LISTENERS,
        {8888},
        gpu={51010: 60.0},
        parent_of={51010: 1}.get,
    )
    assert [(p.pid, round(p.resident_gib)) for p in report.unmatched] == [(51010, 60)]
    assert preflight.refuse_unless_empty(report, {"b": {}}) is not None


def test_a_small_gpu_holder_is_not_worth_a_sentence():
    report = preflight.check(
        "  PID    RSS  ELAPSED COMMAND\n",
        NO_LISTENERS,
        {8888},
        gpu={51010: 1.0},
        parent_of={51010: 1}.get,
    )
    assert report.unmatched == []


def test_an_ancestor_loop_ends():
    report = preflight.check(
        "  PID    RSS  ELAPSED COMMAND\n",
        NO_LISTENERS,
        {8888},
        gpu={51010: 60.0},
        parent_of={51010: 51011, 51011: 51010}.get,
    )
    assert [p.pid for p in report.unmatched] == [51010]


def test_no_gpu_table_is_todays_behavior():
    assert preflight.check(TF_ONLY, NO_LISTENERS, {8888}) == preflight.check(
        TF_ONLY, NO_LISTENERS, {8888}, gpu={}
    )


# --- #565: Ollama's model runner is Ollama's, not a stray llama.cpp ---------
#
# Ollama 0.34 serves each model through a bundled `llama-server`, a child of
# `ollama serve` on a random loopback port. Matched by name alone it read as a
# foreign llama.cpp server and refused the next Ollama arm.

OLLAMA_PS = """\
  PID    RSS  ELAPSED COMMAND
 8777  262144 05:00:00 /usr/local/bin/ollama serve
72058 9122611    50:05 /usr/local/lib/ollama/llama-server --model /usr/share/ollama/.ollama/models/blobs/sha256-dec52a44 --port 33567 --host 127.0.0.1 --no-webui --offline -c 32768
"""
OLLAMA_LSOF = (
    "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
    "ollama 8777 ollama 3u IPv4 0t0 0t0 TCP 127.0.0.1:11434 (LISTEN)\n"
    "llama-ser 72058 ollama 3u IPv4 0t0 0t0 TCP 127.0.0.1:33567 (LISTEN)\n"
)
OLLAMA_PARENTS = {72058: 8777, 8777: 1}.get


def test_ollamas_runner_counts_as_ollamas_own_model():
    report = preflight.check(OLLAMA_PS, OLLAMA_LSOF, {11434}, parent_of=OLLAMA_PARENTS)
    assert report.stale == [] and report.unmatched == []
    assert report.total_gib == pytest.approx(8.95, abs=0.01)
    assert preflight.refuse_unless_empty(report, {"q": {}}) is None


def test_ollamas_runner_is_stale_for_a_run_on_another_engine():
    """The model is still resident, so another engine's run refuses; it names
    Ollama, the process to act on, not the runner."""
    report = preflight.check(OLLAMA_PS, OLLAMA_LSOF, {8030}, parent_of=OLLAMA_PARENTS)
    assert [p.pid for p in report.stale] == [8777]
    assert report.stale[0].resident_gib == pytest.approx(8.95, abs=0.01)


def test_without_parents_the_runner_reads_as_before():
    report = preflight.check(OLLAMA_PS, OLLAMA_LSOF, {11434})
    assert [p.pid for p in report.stale] == [72058]


def test_a_refusal_over_ollama_says_how_to_unload_the_model():
    report = preflight.check(OLLAMA_PS, OLLAMA_LSOF, {8030}, parent_of=OLLAMA_PARENTS)
    why = preflight.refuse_unless_empty(report, {"b": {}})
    assert (
        why and "ollama stop <model>" in why and "ollama (pid 8777) holding 8.9" in why
    )


def test_a_refusal_states_what_a_server_holds_on_the_gpu():
    """#1009 counted GPU memory; the message must say it, not the RSS."""
    report = preflight.check(SMALL_TF, NO_LISTENERS, {8030}, gpu={51003: 98.0})
    why = preflight.refuse_unless_empty(report, {"b": {}})
    assert why and "holding 98.0 GiB" in why
    assert "holding 98.0 GiB" in " ".join(report.warnings())


# #1049: preflight compared no engine with its releases.
def _fake_run(answers):
    def run(argv, timeout=30):
        joined = " ".join(argv)
        for key, value in answers.items():
            if key in joined:
                return value
        return None

    return run


def test_engine_releases_cover_present_recipes_and_venvs_only(tmp_path):
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    backends = {
        "here": {"recipe_dir": str(recipe), "image": "vllm/vllm-openai:v0.30.0"},
        "same": {"recipe_dir": str(recipe), "image": "vllm/vllm-openai:v0.30.0"},
        "gone": {
            "recipe_dir": str(tmp_path / "x"),
            "image": "vllm/vllm-openai:v0.28.0",
        },
        "venv": {"engine": "vllm", "engine_tree": str(venv)},
        "novenv": {"engine": "vllm", "engine_tree": str(tmp_path / "none")},
    }
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0", "import vllm": "0.29.0"})
    items = preflight.engine_release_items(backends, run)
    assert sorted((i.installed, i.state) for i in items) == [
        ("0.29.0", "behind"),
        ("v0.30.0", "behind"),
    ]
    assert preflight.check_engine_releases(backends, run) is False


def _pinned_venv(tmp_path, pin, **extra):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    return {"engine": "vllm", "engine_tree": str(venv), "engine_pin": pin, **extra}


def test_engine_releases_pass_a_venv_at_its_pin(tmp_path, caplog):
    """#1744: the global engine check reads `engine_pin` as the server gate does."""
    backends = {"venv": _pinned_venv(tmp_path, "0.29.0", engine_pin_reason="#1744")}
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0", "import vllm": "0.29.0"})
    items = preflight.engine_release_items(backends, run)
    assert [(i.installed, i.state) for i in items] == [("0.29.0", "pinned")]
    with caplog.at_level("WARNING"):
        assert preflight.check_engine_releases(backends, run) is True
    assert "pinned below upstream release(s) v0.31.0" in caplog.text


def test_engine_releases_refuse_a_venv_off_its_pin(tmp_path):
    backends = {"venv": _pinned_venv(tmp_path, "0.29.0", engine_pin_reason="#1744")}
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0", "import vllm": "0.30.0"})
    assert preflight.check_engine_releases(backends, run) is False


def test_engine_releases_refuse_a_pin_without_a_reason(tmp_path):
    backends = {"venv": _pinned_venv(tmp_path, "0.29.0")}
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0", "import vllm": "0.29.0"})
    with pytest.raises(ValueError, match="'venv'.*engine_pin_reason"):
        preflight.engine_release_items(backends, run)


def test_engine_releases_refuse_mixed_pins_on_one_venv(tmp_path):
    """#1744: backends sharing a venv must agree on its pin, or the first one
    read would decide for the rest."""
    spec = _pinned_venv(tmp_path, "0.29.0", engine_pin_reason="#1744")
    backends = {
        "a": spec,
        "b": {**spec, "engine_pin": "0.30.0"},
    }
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0", "import vllm": "0.29.0"})
    with pytest.raises(ValueError, match="'a' and 'b' share the venv"):
        preflight.engine_release_items(backends, run)


def test_engine_releases_refuse_a_pin_on_an_image_backend(tmp_path):
    backends = {
        "img": {
            "image": "vllm/vllm-openai:v0.31.0",
            "engine": "vllm",
            "engine_pin": "0.29.0",
            "engine_pin_reason": "#1744",
        }
    }
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0"})
    with pytest.raises(ValueError, match="'img'.*venv engine"):
        preflight.engine_release_items(backends, run)


def test_engine_releases_pass_when_everything_is_latest(tmp_path):
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    backends = {"a": {"recipe_dir": str(recipe), "image": "vllm/vllm-openai:v0.31.0"}}
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0"})
    assert preflight.check_engine_releases(backends, run) is True


def test_a_retired_backend_is_not_gated(tmp_path):
    """A retired backend keeps its config as the record of its rows, and run.py
    leaves it out of the matrix; it must not hold the gate shut either."""
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    backends = {
        "old": {
            "recipe_dir": str(recipe),
            "image": "vllm/vllm-openai:v0.30.0",
            "retired": "superseded",
        },
        "new": {"recipe_dir": str(recipe), "image": "vllm/vllm-openai:v0.31.0"},
    }
    run = _fake_run({"--repo vllm-project/vllm": "v0.31.0"})
    assert [i.installed for i in preflight.engine_release_items(backends, run)] == [
        "v0.31.0"
    ]


def test_engine_releases_cover_pulled_images_without_recipe_dir():
    """#1475: a backend with no recipe_dir (such as nvcr.io TensorRT-LLM) is
    gated when its image is pulled locally, and skipped when absent."""
    trt_pulled = "nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc4"
    trt_absent = "nvcr.io/nvidia/tensorrt-llm/release:1.3.0"
    backends = {
        "trt_here": {"image": trt_pulled},
        "trt_gone": {"image": trt_absent},
        "nightly": {"image": "vllm/vllm-openai:nightly-abc123"},
        "local": {"image": "vllm/vllm-openai:v0.30.0", "image_source": "local"},
    }
    run = _fake_run(
        {
            f"docker image inspect {trt_pulled}": (
                '["nvcr.io/nvidia/tensorrt-llm/release@sha256:813f751b"]'
            ),
            "proxy_auth": '{"token": "tok"}',
            "/tags/list": '{"tags": ["1.3.0", "1.4.0rc4", "1.4.0rc5", "1.4.0rc6.dev1"]}',
        }
    )
    items = preflight.engine_release_items(backends, run)
    assert [(i.installed, i.latest, i.state) for i in items] == [
        ("1.4.0rc4", "1.4.0rc5", "behind")
    ]
    assert preflight.check_engine_releases(backends, run) is False


#: The SmallTide server on the DGX head, 2026-12-21 (#1790), paths shortened.
SMALLTIDE_SERVE = "/opt/st/smalltide-cli serve /opt/st/.env.nemochonk.dgx-spark"


@pytest.mark.parametrize(
    "command",
    [
        SMALLTIDE_SERVE,
        "/opt/st/smalltide-cli serve",
        "/opt/st/smalltide-cli --env /opt/st/.env serve",
        "/opt/st/smalltide-cli -e /opt/st/.env serve",
        "/opt/st/smalltide-cli --overlay auto serve",
        "/opt/st/smalltide-cli --overlay=auto --env=/opt/st/.env serve",
        "/opt/st/smalltide-cli run -p hello -n 8 --effort low",
        # These load the model too (main.rs `main` at 49959b5c).
        "/opt/st/smalltide-cli load-test /opt/st/models/x",
        "/opt/st/smalltide-cli vision-check --rows 3",
        # Heavy jobs, and a subcommand nobody has looked at, count as busy.
        "/opt/st/smalltide-cli pack-nemochonk /opt/st/models/x",
        "/opt/st/smalltide-cli bench-gpu",
        "/opt/st/smalltide-cli some-new-command",
    ],
)
def test_a_smalltide_that_may_hold_a_model_is_a_server(command):
    """#1790: it held 51.9 GiB while machine_state said FREE."""
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 54000000 06:00 {command}\n"
    (got,) = preflight.parse_ps(ps)
    assert got.short == "smalltide-cli"


@pytest.mark.parametrize(
    "command",
    [
        "/opt/st/smalltide-cli probe",
        "/opt/st/smalltide-cli inspect /opt/st/models/x.safetensors",
        "/opt/st/smalltide-cli auto-profile --out .env",
        "/opt/st/smalltide-cli smoke-kernels",
        "/opt/st/smalltide-cli --env serve probe",
        "/opt/st/smalltide-cli --overlay serve probe",
        "/opt/st/smalltide-cli --help",
        "/opt/st/smalltide-cli",
        # A wrapper, a launcher and a shell that only name it.
        "systemd-run --user --unit smalltide-serve /opt/st/smalltide-cli serve",
        "bash /opt/st/smalltide.sh serve .env",
        "/opt/st/smalltide-cli-old serve",
    ],
)
def test_a_light_or_foreign_smalltide_command_is_not_a_server(command):
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 26000000 00:10 {command}\n"
    assert preflight.parse_ps(ps) == []


@pytest.mark.parametrize(
    ("argv", "env", "rest"),
    [
        # SmallTide's own cases (main.rs cli_tests at 49959b5c).
        ("x --env .env.monitor serve", ".env.monitor", "x serve"),
        ("x serve --env=.env.headless", ".env.headless", "x serve"),
        ("x run -e my.env -p --env", "my.env", "x run -p --env"),
        ("x serve .env.monitor", ".env.monitor", "x serve"),
        ("x serve --unknown", None, "x serve --unknown"),
        ("x --env a --env b serve", "b", "x serve"),
        ("x serve --overlay auto", None, "x serve"),
        ("x serve -- --env a", None, "x serve -- --env a"),
    ],
)
def test_the_smalltide_argv_splits_as_smalltide_splits_it(argv, env, rest):
    assert preflight.smalltide_split(argv.split()) == (env, rest.split())


#: The REXL3 ranks of the #1791 launch (tasks.toml), paths shortened.
REXL3_BIN = "/opt/rx/v0.1.5/rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121"
REXL3_ARGS = (
    "--model /m/dsv41 --served-model-name DSV4.1 --port 8888 --slots 4 "
    "--tp-ranks 2 --tp-peer 10.0.0.1:29500 --allow-unvalidated-pack"
)


@pytest.mark.parametrize(
    "command",
    [
        f"{REXL3_BIN} {REXL3_ARGS} --host 0.0.0.0 --tp-rank 0",
        # The follower on the worker serves no HTTP, but holds its half.
        f"{REXL3_BIN} {REXL3_ARGS} --host 127.0.0.1 --tp-rank 1",
        # The name the recipe's setup.sh installs it under.
        f"/opt/rx/bin/rexl3-serve {REXL3_ARGS}",
        "/opt/rx/bin/rexl3-serve --model /m/dsv41",
    ],
)
def test_a_rexl3_serve_that_may_hold_a_model_is_a_server(command):
    """#1791: both ranks of a REXL3 group hold weights."""
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 54000000 06:00 {command}\n"
    (got,) = preflight.parse_ps(ps)
    assert got.short == pathlib.PurePath(command.split()[0]).name


@pytest.mark.parametrize(
    "command",
    [
        # The modes that print and exit (NON_SERVING_FLAGS, main.rs at 5b710c61).
        f"{REXL3_BIN} --version",
        f"{REXL3_BIN} -V",
        f"{REXL3_BIN} --help",
        f"{REXL3_BIN} --model /m/dsv41 --capabilities",
        f"{REXL3_BIN} --pack-layout --model /m/dsv41",
        f"{REXL3_BIN} --model /m/dsv41 --plan --plan-windows 262144",
        f"{REXL3_BIN} --print-fingerprints --model /m/dsv41",
        # A wrapper, a download, a launcher and a log reader that only name it.
        f"systemd-run --user --unit rexl3-rank0 {REXL3_BIN} {REXL3_ARGS}",
        f"curl -fL -o {REXL3_BIN}.part https://example.invalid/x",
        f"{REXL3_BIN}.part {REXL3_ARGS}",
        "/opt/rx/v0.1.5/rexl3-cluster-0.1.5-5b710c61-linux-aarch64-sm121 up --cluster c.json",
        "tail -f /opt/rx/run/rexl3-serve.log",
    ],
)
def test_a_light_or_foreign_rexl3_command_is_not_a_server(command):
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 26000000 00:10 {command}\n"
    assert preflight.parse_ps(ps) == []


#: The #1792 launch (tasks.toml), paths shortened.
TESSERAX_BIN = "/opt/ts/v0.8.14/tesserax-linux-arm64"
TESSERAX_RECIPE = "--recipe /opt/ts/recipes/qwen4-35b-a3b --no-p2p"
TESSERAX_SERVE = (
    "serve --host 0.0.0.0 --port 8891 --slots 4 --kv-dtype fp8 "
    "--max-model-len 262144 --default-reasoning-effort low"
)


@pytest.mark.parametrize(
    "command",
    [
        f"{TESSERAX_BIN} {TESSERAX_RECIPE} {TESSERAX_SERVE}",
        # A fetch moves 62 GB: bulk traffic, so it counts as busy.
        f"{TESSERAX_BIN} {TESSERAX_RECIPE} fetch",
        # The name the release installer gives it, and the link beside it.
        f"/opt/ts/bin/tesserax {TESSERAX_RECIPE} {TESSERAX_SERVE}",
        f"/opt/ts/bin/tessera {TESSERAX_RECIPE} {TESSERAX_SERVE}",
        # A print-and-exit flag beside a verb may still load the recipe.
        f"{TESSERAX_BIN} {TESSERAX_RECIPE} serve --help",
        f"{TESSERAX_BIN} --recipe /r --version serve",
    ],
)
def test_a_tesserax_that_may_hold_a_model_is_a_server(command):
    """#1792: a tesserax serve holds the model; a fetch holds the link."""
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 54000000 06:00 {command}\n"
    (got,) = preflight.parse_ps(ps)
    assert got.short == pathlib.PurePath(command.split()[0]).name


@pytest.mark.parametrize(
    "command",
    [
        # The flags that print and exit, alone (USAGE in frontend/command/src/lib.rs).
        f"{TESSERAX_BIN} --version",
        f"{TESSERAX_BIN} --cli-json",
        f"{TESSERAX_BIN} --help",
        "/opt/ts/bin/tessera -h",
        # A wrapper, a download and a log reader that only name it.
        f"systemd-run --user --unit tesserax-serve {TESSERAX_BIN} {TESSERAX_SERVE}",
        f"curl -fL -o {TESSERAX_BIN}.part https://example.invalid/x",
        f"{TESSERAX_BIN}.part {TESSERAX_SERVE}",
        "tail -f /opt/ts/run/tesserax-serve.log",
    ],
)
def test_a_light_or_foreign_tesserax_command_is_not_a_server(command):
    ps = f"  PID    RSS  ELAPSED COMMAND\n4242 26000000 00:10 {command}\n"
    assert preflight.parse_ps(ps) == []
