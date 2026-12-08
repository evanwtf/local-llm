"""The container invocation is where a silent confound would hide. #611

Three of these guard mistakes that would not look like mistakes: reusing the
host's virtualenv, dropping a mount the harness needs, and quietly shipping a
weaker privilege posture than the one bwrap was measured to require.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import pwd
import re
import sys
import tomllib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import child
import client_container as mod
import pytest

HOME = pathlib.Path("/home/someone")
FACTS = pathlib.Path("/home/someone/facts.json")


def _argv(**kw):
    base = {
        "image": "img",
        "home": HOME,
        "server": "srv",
        "facts": FACTS,
        "command": ["--backend", "b", "--trials", "3"],
    }
    return mod.docker_argv(**{**base, **kw})


def test_the_project_environment_is_outside_the_mounted_repo():
    """Otherwise `uv run` uses the HOST's .venv and the image's Python is
    never exercised -- the run would measure nothing new."""
    argv = _argv()
    env = argv[argv.index("-e", argv.index("--network")) :]
    assert f"UV_PROJECT_ENVIRONMENT={mod.PROJECT_ENV}" in env
    assert not mod.PROJECT_ENV.startswith(f"{mod.CONTAINER_HOME}/git/local-llm")


def test_home_is_the_containers_own_so_tilde_paths_resolve():
    argv = _argv()
    assert f"HOME={mod.CONTAINER_HOME}" in argv
    assert "-w" in argv
    assert f"{mod.CONTAINER_HOME}/git/local-llm" in argv


def test_every_mount_lands_at_the_same_relative_path():
    got = mod.mount_args(HOME)
    pairs = [got[i + 1] for i in range(0, len(got), 2)]
    for rel, mode in mod.MOUNTS:
        suffix = ":ro" if mode == "ro" else ""
        assert f"{HOME / rel}:{mod.CONTAINER_HOME}/{rel}{suffix}" in pairs


def test_the_measured_privilege_posture_is_what_ships():
    """bwrap needs all three; each weaker combination failed at a different
    stage when measured on 2026-09-20."""
    argv = _argv()
    assert "SYS_ADMIN" in argv
    assert "seccomp=unconfined" in argv
    assert "apparmor=unconfined" in argv


def test_host_networking_so_the_lan_is_not_behind_a_bridge():
    argv = _argv()
    assert argv[argv.index("--network") + 1] == "host"


def test_the_facts_file_is_read_only_and_named_inside():
    argv = _argv()
    assert f"{FACTS}:{mod.CONTAINER_HOME}/facts.json:ro" in argv
    assert f"LOCAL_LLM_SERVER_FACTS={mod.CONTAINER_HOME}/facts.json" in argv


def test_the_memory_cap_is_only_set_when_asked_for():
    assert not any("CLIENT_MEM_CAP" in a for a in _argv())
    assert "LOCAL_LLM_CLIENT_MEM_CAP_GIB=11" in _argv(mem_cap_gib=11)


def test_series_started_at_is_only_set_when_asked_for():
    """#1608: series start flows into the container env only when requested."""
    assert not any("SERIES_STARTED_AT" in a for a in _argv())
    ts = "2026-12-01T17:20:00-05:00"
    assert f"LOCAL_LLM_SERIES_STARTED_AT={ts}" in _argv(series_started_at=ts)


def test_a_missing_mount_is_named_before_the_run_starts(tmp_path):
    (tmp_path / "bench-logs").mkdir()
    gone = mod.missing_mounts(tmp_path)
    assert "bench-logs" not in gone
    assert "git/local-llm" in gone


def test_the_harness_is_what_the_container_runs():
    argv = _argv()
    assert argv[-5:] == ["benchmarks/agent/run.py", "--backend", "b", "--trials", "3"]


def test_git_is_told_the_mounted_repo_is_safe():
    """The repo is owned by the host user and the container runs as root, so
    git refuses to clone the sandbox target with "detected dubious ownership".
    Without this no trial can start."""
    argv = _argv()
    assert "GIT_CONFIG_COUNT=1" in argv
    assert "GIT_CONFIG_KEY_0=safe.directory" in argv
    assert "GIT_CONFIG_VALUE_0=*" in argv


def test_the_hosts_opencode_state_is_not_mounted():
    """Under bwrap inside the container the process is mapped into a user
    namespace where root's override does not apply, so the host's state dir
    (owned by the host user) makes OpenCode die opening its own log --
    every trial fails in under a second, never reaching the server."""
    mounted = {rel for rel, _ in mod.MOUNTS}
    assert ".local/share/opencode" not in mounted
    assert ".local/share/opencode" in mod.UNMOUNTED


def test_the_hosts_opencode_config_is_read_only():
    argv = _argv()
    assert (
        f"{HOME / '.config/opencode'}:{mod.CONTAINER_HOME}/.config/opencode:ro" in argv
    )


def test_host_paths_in_the_harness_arguments_are_translated():
    """--client-log $HOME/bench-logs/<run> pointed at a path that does not
    exist in the container, so every transcript was written to container-local
    storage and discarded on exit. The rows survived -- the ledger is inside
    the mounted repo -- so the run looked complete while the per-trial
    evidence was gone (#611)."""
    got = mod.translate_paths(
        ["--client-log", f"{HOME}/bench-logs/611c", "--trials", "3"], HOME
    )
    assert got == [
        "--client-log",
        f"{mod.CONTAINER_HOME}/bench-logs/611c",
        "--trials",
        "3",
    ]


def test_arguments_that_are_not_host_paths_are_left_alone():
    got = mod.translate_paths(
        ["--backend", "b", "--metrics-url", "http://srv:8888"], HOME
    )
    assert got == ["--backend", "b", "--metrics-url", "http://srv:8888"]


def test_the_container_gets_a_hard_memory_limit_by_default():
    """#680: without --memory the harness cap had nothing under it, and the
    default 24 GiB cap sat above the 15 GiB client entirely."""
    argv = _argv()
    i = argv.index("--memory")
    assert argv[i + 1] == "12288m"
    j = argv.index("--memory-swap")
    assert argv[j + 1] == argv[i + 1], "swap must be capped too, or it pages instead"


def test_the_memory_limit_can_be_changed_or_disabled():
    argv = _argv(mem_limit_gib=10)
    assert argv[argv.index("--memory") + 1] == "10240m"
    assert "--memory" not in _argv(mem_limit_gib=0)
    assert "--memory" not in _argv(mem_limit_gib=None)


def test_the_limit_is_a_docker_flag_not_harness_argv():
    argv = _argv()
    assert argv.index("--memory") < argv.index("img")


def test_default_image_follows_the_build_pin():
    # The default was a literal "local-llm-client:1.18.33" that no bump touched,
    # so after the 1.18.34 bump every launch was refused as BEHIND (2026-09-30).
    import build_client_image

    assert (
        mod.DEFAULT_IMAGE == f"local-llm-client:{build_client_image.PINS['opencode']}"
    )
    src = pathlib.Path(mod.__file__).read_text()
    assert 'default="local-llm-client:' not in src


def test_an_equals_form_host_path_is_translated_too():
    """`--results=PATH` stayed a host path, so the harness wrote every row to a
    container-local file that `--rm` then deleted. The space form was the only
    one translated; argparse accepts both, and so must the wrapper."""
    got = mod.translate_paths(
        [
            f"--results={HOME}/git/local-llm/hardware/X/results.jsonl",
            f"--client-log={HOME}/bench-logs/run1",
            "--trials=3",
        ],
        HOME,
    )
    assert got == [
        f"--results={mod.CONTAINER_HOME}/git/local-llm/hardware/X/results.jsonl",
        f"--client-log={mod.CONTAINER_HOME}/bench-logs/run1",
        "--trials=3",
    ]


def test_an_output_path_the_container_cannot_keep_is_named():
    """An output outside every writable mount is deleted with the container.
    The rows or transcripts vanish while the run looks complete, so the
    wrapper names such a path before it starts the run."""
    got = mod.lost_outputs(
        [
            "--results",
            "/tmp/rows.jsonl",
            f"--client-log={HOME}/elsewhere/run1",
            "--solutions",
            f"{HOME}/bench-solutions/run1",
            "--results=hardware/X/results.jsonl",
            "--backend",
            "/not/an/output",
        ],
        HOME,
    )
    assert got == ["--results /tmp/rows.jsonl", f"--client-log {HOME}/elsewhere/run1"]


def test_the_documented_invocation_loses_nothing():
    """hardware/agent-opener-prompt.md, "One arm, start to finish"."""
    command = [
        "--backend",
        "b",
        "--client",
        "opencode",
        "--trials",
        "3",
        "--targets",
        "sandbox",
        "--replay",
    ]
    assert mod.lost_outputs(command, HOME) == []
    assert mod.translate_paths(command, HOME) == command


def _batch(tmp_path, monkeypatch, smoke_failures):
    """main() up to the docker launch, with every gate but the smoke faked."""
    import client_tool_smoke

    for rel, _ in mod.MOUNTS:
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    monkeypatch.setattr(mod, "check_image_current", lambda image: None)
    monkeypatch.setattr(mod, "check_facts_current", lambda facts, command: None)
    monkeypatch.setattr(mod, "check_provider_for", lambda command, home, **kw: None)
    smoked, launched = [], []

    def smoke(image, **kw):
        smoked.append(image)
        return smoke_failures

    def launch(argv, **kw):
        launched.append(argv)
        return 0

    monkeypatch.setattr(client_tool_smoke, "run_in_image", smoke)
    monkeypatch.setattr(child, "run", launch)
    monkeypatch.setattr(mod, "audit_batch", lambda *a, **kw: 0)
    argv = ["--server", "s", "--facts", str(facts), "--home", str(tmp_path)]
    argv += ["--image", "img", "--log", str(tmp_path / "client.log")]
    return argv, smoked, launched


def _audited(monkeypatch, verdict):
    calls = []

    def audit(backend, since, home, log, facts):
        calls.append((backend, since, home, log))
        return verdict

    monkeypatch.setattr(mod, "audit_batch", audit)
    return calls


def test_every_batch_ends_with_the_transcript_audit(tmp_path, monkeypatch):
    """#969: the audit ran only when someone remembered it. On 2026-10-10 it
    ran on #1018's 126 trials only because a label sweep named the issue."""
    argv, _, launched = _batch(tmp_path, monkeypatch, [])
    calls = _audited(monkeypatch, 0)
    assert mod.main([*argv, "--", "--backend", "b"]) == 0
    assert len(launched) == 1
    [(backend, since, home, log)] = calls
    assert backend == "b"
    assert home == tmp_path
    assert log == tmp_path / "client.log"
    # The window opens before the launch, with an offset, so it cannot miss
    # the first trial or be read in the wrong zone.
    assert dt.datetime.fromisoformat(since).tzinfo is not None


def test_a_harness_fault_fails_the_batch(tmp_path, monkeypatch):
    argv, _, _ = _batch(tmp_path, monkeypatch, [])
    _audited(monkeypatch, 1)
    assert mod.main([*argv, "--", "--backend", "b"]) == 1


def _faulted(tmp_path, ledger_rows):
    """A client home with one ledger, and a facts file that names it."""
    d = tmp_path / "git" / "local-llm" / "hardware" / "X2"
    d.mkdir(parents=True)
    ledger = d / "results.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in ledger_rows))
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "X2"}))
    audit = tmp_path / "b1-audit.json"
    audit.write_text(json.dumps({"backends": []}))
    return ledger, facts, audit


_ROW_IN = {"backend": "b", "started": "2026-10-13T09:10:00-0400", "task": "t1"}
_ROW_BEFORE = {"backend": "b", "started": "2026-10-13T08:00:00-0400", "task": "t0"}
_ROW_OTHER = {"backend": "c", "started": "2026-10-13T09:10:00-0400", "task": "t1"}


def test_a_faulted_batch_has_its_rows_excluded(tmp_path):
    """#969 item 2: rows from a batch with a broken tool must not land quietly."""
    ledger, facts, audit = _faulted(tmp_path, [_ROW_BEFORE, _ROW_IN, _ROW_OTHER])
    n = mod.quarantine_batch(
        tmp_path,
        facts,
        "b",
        "2026-10-13T09:00:00-04:00",
        "2026-10-13T10:00:00-04:00",
        audit,
        None,
    )
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert n == 1
    assert [r.get("excluded", False) for r in rows] == [False, True, False]
    assert "#969" in rows[1]["exclusion_reason"]
    assert str(audit) in rows[1]["exclusion_reason"]
    # Annotated, never rewritten: every measured field is unchanged.
    assert {k: rows[1][k] for k in _ROW_IN} == _ROW_IN


def test_an_override_keeps_the_rows_and_records_the_reason(tmp_path):
    ledger, facts, audit = _faulted(tmp_path, [_ROW_IN])
    before = ledger.read_text()
    n = mod.quarantine_batch(
        tmp_path,
        facts,
        "b",
        "2026-10-13T09:00:00-04:00",
        "2026-10-13T10:00:00-04:00",
        audit,
        "glob fails only on a path the task never uses",
    )
    assert n == 0
    assert ledger.read_text() == before
    assert json.loads(audit.read_text())["override_fault"] == (
        "glob fails only on a path the task never uses"
    )


def test_a_facts_file_without_a_directory_excludes_nothing_but_says_so(
    tmp_path, caplog
):
    facts = tmp_path / "facts.json"
    facts.write_text("{}")
    n = mod.quarantine_batch(
        tmp_path,
        facts,
        "b",
        "2026-10-13T09:00:00-04:00",
        "2026-10-13T10:00:00-04:00",
        tmp_path / "a.json",
        None,
    )
    assert n == 0
    assert "NOT excluded" in caplog.text


def test_a_harness_fault_quarantines_the_batch(tmp_path, monkeypatch):
    argv, _, _ = _batch(tmp_path, monkeypatch, [])
    _audited(monkeypatch, 1)
    seen = []

    def quarantine(*a):
        seen.append(a)
        return 0

    monkeypatch.setattr(mod, "quarantine_batch", quarantine)
    assert mod.main([*argv, "--override-fault", "why", "--", "--backend", "b"]) == 1
    [args] = seen
    assert args[2] == "b" and args[-1] == "why"


def test_an_unreadable_audit_does_not_fail_a_good_batch(tmp_path, monkeypatch):
    """No transcripts (a refused run, an early stop at zero) is not a fault."""
    argv, _, _ = _batch(tmp_path, monkeypatch, [])
    _audited(monkeypatch, 2)
    assert mod.main([*argv, "--", "--backend", "b"]) == 0


def test_no_audit_when_the_batch_never_ran(tmp_path, monkeypatch):
    argv, _, launched = _batch(tmp_path, monkeypatch, ["grep: error: tar"])
    calls = _audited(monkeypatch, 0)
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert launched == [] and calls == []
    argv, _, _ = _batch(tmp_path, monkeypatch, [])
    calls = _audited(monkeypatch, 0)
    assert mod.main([*argv, "--print", "--", "--backend", "b"]) == 0
    assert calls == []


def test_the_audit_summary_lands_beside_the_batch_log(tmp_path, monkeypatch):
    seen: list[list[str]] = []
    import audit_transcripts

    def fake_main(argv: list[str]) -> int:
        seen.append(argv)
        return 0

    monkeypatch.setattr(audit_transcripts, "main", fake_main)
    log = tmp_path / "1018-r1-client.log"
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "box"}))
    ledger = tmp_path / "git" / "local-llm" / "hardware" / "box" / "results.jsonl"
    ledger.parent.mkdir(parents=True)
    ledger.touch()
    assert mod.audit_batch("b", "2026-10-10T09:40:00-04:00", tmp_path, log, facts) == 0
    [argv] = seen
    # #1283: without the ledger no row joins, and a model stop reads as a fault.
    assert argv[argv.index("--results") + 1] == str(ledger)
    assert argv[argv.index("--json") + 1] == str(tmp_path / "1018-r1-client-audit.json")
    assert argv[argv.index("--logs") + 1] == str(tmp_path / "bench-logs")
    assert argv[argv.index("--backend") + 1] == "b"


def test_every_batch_runs_the_tool_self_test_first(tmp_path, monkeypatch):
    """#968: grep and glob failed on every call for two weeks of batches."""
    argv, smoked, launched = _batch(tmp_path, monkeypatch, [])
    assert mod.main([*argv, "--", "--backend", "b"]) == 0
    assert smoked == ["img"]
    assert len(launched) == 1


def test_a_failed_tool_self_test_refuses_the_batch(tmp_path, monkeypatch):
    argv, smoked, launched = _batch(tmp_path, monkeypatch, ["grep: error: tar"])
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert smoked == ["img"]
    assert launched == []


def test_the_self_test_is_skipped_only_when_asked(tmp_path, monkeypatch):
    argv, smoked, launched = _batch(tmp_path, monkeypatch, ["grep: error: tar"])
    assert mod.main([*argv, "--skip-tool-smoke", "--", "--backend", "b"]) == 0
    assert smoked == []
    assert len(launched) == 1


def test_an_image_must_declare_its_ripgrep():
    """#968: the pin that tells a fixed image from a broken one."""
    assert mod.PIN_ENV["LOCAL_LLM_PINNED_RIPGREP"] == "ripgrep"


def test_the_harness_and_the_self_test_share_one_container_posture():
    argv = _argv()
    base = mod.container_argv(image="img", home=HOME, command=["true"])
    assert argv[: argv.index("-v")] == base[: base.index("-v")]
    for entry in mod.BASE_ENV:
        assert entry in argv and entry in base


# #956: on 2026-10-05 a batch started with the backend's OpenCode provider
# (`tfmia8888`) missing from the client's opencode.json. Every trial failed in
# ~2 s with "UnknownError: Unexpected server error", and the rows read as model
# failures. The preflight now refuses that before the first trial.
_BACKEND = {
    "base_url": "http://127.0.0.1:8888",
    "opencode_model": "tfmia8888/GLM-5.3-Flash-EXL3",
}
_CONFIG = """{
  "provider": {
    "tfmia8888": {
      "options": {"baseURL": "http://head.example:8888/v1"},
      "models": {"GLM-5.3-Flash-EXL3": {}}
    }
  }
}"""
_PATH = pathlib.Path("/home/someone/.config/opencode/opencode.json")


def test_provider_check_passes_when_provider_model_and_port_match():
    assert mod.check_opencode_provider("b", _BACKEND, _CONFIG, _PATH) is None


def test_provider_check_refuses_a_missing_provider_and_names_it():
    backend = {**_BACKEND, "opencode_model": "vllm8001/some-model"}
    why = mod.check_opencode_provider("b", backend, _CONFIG, _PATH)
    assert why is not None
    assert "vllm8001" in why and str(_PATH) in why


def test_provider_check_refuses_a_model_the_provider_does_not_declare():
    backend = {**_BACKEND, "opencode_model": "tfmia8888/Qwen3.8-Flash-Next"}
    why = mod.check_opencode_provider("b", backend, _CONFIG, _PATH)
    assert why is not None and "Qwen3.8-Flash-Next" in why


def test_provider_check_refuses_a_port_that_differs_from_the_backend():
    backend = {**_BACKEND, "base_url": "http://127.0.0.1:8030"}
    why = mod.check_opencode_provider("b", backend, _CONFIG, _PATH)
    assert why is not None and "8030" in why and "8888" in why


def test_provider_check_refuses_a_host_that_differs_from_the_server():
    """#680 finding 14: the port matched but the host was never compared, so a
    provider aimed at another machine on the same port passed."""
    why = mod.check_opencode_provider(
        "b", _BACKEND, _CONFIG, _PATH, server="other.example"
    )
    assert why is not None and "head.example" in why and "other.example" in why
    ok = mod.check_opencode_provider(
        "b", _BACKEND, _CONFIG, _PATH, server="HEAD.example"
    )
    assert ok is None


def test_provider_check_refuses_loopback_in_the_client_container():
    """Inside the client container 127.0.0.1 is the client, not the server."""
    config = _CONFIG.replace("head.example", "127.0.0.1")
    why = mod.check_opencode_provider(
        "b", _BACKEND, config, _PATH, server="head.example"
    )
    assert why is not None and "127.0.0.1" in why


def test_provider_check_refuses_an_unreadable_config():
    why = mod.check_opencode_provider("b", _BACKEND, None, _PATH)
    assert why is not None and str(_PATH) in why
    why = mod.check_opencode_provider("b", _BACKEND, "{not json", _PATH)
    assert why is not None and str(_PATH) in why


def test_provider_check_refuses_an_unknown_backend():
    why = mod.check_opencode_provider("nope", None, _CONFIG, _PATH)
    assert why is not None and "nope" in why


def test_provider_check_skips_a_backend_with_no_opencode_model():
    backend = {"base_url": "http://127.0.0.1:8888"}
    assert mod.check_opencode_provider("b", backend, _CONFIG, _PATH) is None


def test_provider_check_reads_the_files_the_container_mounts(tmp_path):
    (tmp_path / ".config" / "opencode").mkdir(parents=True)
    (tmp_path / ".config" / "opencode" / "opencode.json").write_text(_CONFIG)
    tasks = tmp_path / "tasks.toml"
    tasks.write_text(
        '[backend.good]\nbase_url = "http://127.0.0.1:8888"\n'
        'opencode_model = "tfmia8888/GLM-5.3-Flash-EXL3"\n'
        '[backend.bad]\nbase_url = "http://127.0.0.1:8888"\n'
        'opencode_model = "absent/x"\n'
    )
    assert mod.check_provider_for(["--backend", "good"], tmp_path, tasks) is None
    assert "absent" in (
        mod.check_provider_for(["--backend", "bad"], tmp_path, tasks) or ""
    )
    # No --backend: nothing to check here; run.py validates its own arguments.
    assert mod.check_provider_for(["--trials", "3"], tmp_path, tasks) is None


def test_a_missing_provider_refuses_the_batch_before_any_trial(tmp_path, monkeypatch):
    """#956: the refusal comes before the self-test and the launch."""
    argv, smoked, launched = _batch(tmp_path, monkeypatch, [])
    monkeypatch.setattr(
        mod, "check_provider_for", lambda command, home, **kw: "preflight: no provider"
    )
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert smoked == []
    assert launched == []


# #959 item 3: the client container mounts no credentials and passes none, and
# a change that adds one is refused before the batch, not found 16 days later.


def test_the_shipped_container_carries_no_credentials():
    assert mod.credential_leaks(_argv(), HOME) == []


def test_a_mounted_ssh_dir_is_a_leak():
    argv = [*_argv()[:3], "-v", f"{HOME}/.ssh:/root/.ssh:ro", *_argv()[3:]]
    assert mod.credential_leaks(argv, HOME) == [f"mount {HOME}/.ssh"]


def test_mounting_the_whole_home_is_a_leak():
    argv = ["docker", "run", "-v", f"{HOME}:/root", "img"]
    assert mod.credential_leaks(argv, HOME) == [f"mount {HOME}"]


def test_a_credential_variable_is_a_leak():
    argv = ["docker", "run", "-e", "SSH_AUTH_SOCK=/tmp/agent", "-e", "GH_TOKEN", "img"]
    assert mod.credential_leaks(argv, HOME) == ["env SSH_AUTH_SOCK", "env GH_TOKEN"]


def test_the_credential_list_matches_the_trial_sandboxes():
    import run

    assert mod.CREDENTIAL_PATHS == run.CREDENTIAL_PATHS


def test_a_leak_refuses_the_batch(tmp_path, monkeypatch):
    argv, _, launched = _batch(tmp_path, monkeypatch, [])
    monkeypatch.setattr(mod, "credential_leaks", lambda full, home: ["env GH_TOKEN"])
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert launched == []


# #1066: two of 21 trials hit "maximum context length is N tokens, but the
# rendered prompt has N tokens and requests N reply tokens": the provider's
# output limit was 131072, the whole window, so any long session overflowed.
def _with_limits(context, output):
    return json.dumps(
        {
            "provider": {
                "tfmia8888": {
                    "options": {"baseURL": "http://head.example:8888/v1"},
                    "models": {
                        "GLM-5.3-Flash-EXL3": {
                            "limit": {"context": context, "output": output}
                        }
                    },
                }
            }
        }
    )


def test_provider_check_refuses_an_output_limit_that_fills_the_context():
    why = mod.check_opencode_provider(
        "b", _BACKEND, _with_limits(131072, 131072), _PATH
    )
    assert why is not None and "131072" in why and "#1066" in why


def test_provider_check_passes_an_output_limit_below_the_context():
    config = _with_limits(131072, 32768)
    assert mod.check_opencode_provider("b", _BACKEND, config, _PATH) is None


# #680 finding 4: the client's OpenCode config capped GLM at 65,536 tokens
# while tasks.toml and the server said 262,144. The 30 #648 rows claimed a
# window that OpenCode never used, and nothing compared the two.
def test_provider_check_refuses_a_context_limit_below_the_backend():
    backend = {**_BACKEND, "context_tokens": 262144}
    why = mod.check_opencode_provider("b", backend, _with_limits(65536, 16384), _PATH)
    assert why is not None
    assert "65536" in why and "262144" in why and "#680" in why


def test_provider_check_passes_a_context_limit_equal_to_the_backend():
    backend = {**_BACKEND, "context_tokens": 262144}
    config = _with_limits(262144, 32768)
    assert mod.check_opencode_provider("b", backend, config, _PATH) is None


def test_provider_check_passes_a_backend_or_model_without_a_limit():
    """No `limit` or no `context_tokens`: nothing to compare, nothing claimed."""
    backend = {**_BACKEND, "context_tokens": 262144}
    assert mod.check_opencode_provider("b", backend, _CONFIG, _PATH) is None
    config = _with_limits(65536, 16384)
    assert mod.check_opencode_provider("b", _BACKEND, config, _PATH) is None


# #1066: the container runs as root and created the ledger's lock file, so the
# host-side quarantine could not open it and the faulted batch stayed unexcluded.
def test_the_ledger_lock_is_created_by_the_host_before_the_container(tmp_path):
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "Cortex-X925-128GB-GB10"}))
    lock = mod.prepare_ledger_lock(tmp_path, facts)
    assert lock is not None and lock.exists()
    assert lock.name == "results.jsonl.lock"
    assert lock.stat().st_uid == os.getuid()


# #1158: a root container made the lock before prepare_ledger_lock existed, and
# every later batch stopped on a bare PermissionError from `touch`. A lock the
# caller cannot write stands in for the root-owned one: the test cannot chown.
def _foreign_lock(tmp_path, content=b""):
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "box"}))
    lock = tmp_path / "git" / "local-llm" / "hardware" / "box" / "results.jsonl.lock"
    lock.parent.mkdir(parents=True)
    lock.write_bytes(content)
    lock.chmod(0o444)
    if os.access(lock, os.W_OK):
        pytest.skip("running as root: every file is writable")
    return facts, lock


@pytest.mark.parametrize("content", [b"", b"x"])
def test_a_foreign_lock_is_refused_with_its_owner_and_the_fix(tmp_path, content):
    """Refused, never replaced: a writer that opened the old inode would lock
    it while the host locked a new one, and both would write the ledger."""
    facts, lock = _foreign_lock(tmp_path, content=content)
    with pytest.raises(mod.LedgerLockError) as err:
        mod.prepare_ledger_lock(tmp_path, facts)
    me = pwd.getpwuid(os.getuid()).pw_name
    assert str(err.value) == (
        f"{lock} is owned by {me} and is not writable by {me}, so neither this "
        f"host nor the quarantine can lock the ledger. Fix: sudo chown {me} {lock}"
    )
    assert lock.read_bytes() == content
    assert not os.access(lock, os.W_OK)


def test_main_refuses_a_foreign_lock_before_the_tool_smoke(tmp_path, monkeypatch):
    argv, smoked, launched = _batch(tmp_path, monkeypatch, [])
    _foreign_lock(tmp_path, content=b"x")
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert smoked == []
    assert launched == []


# #680 findings 5, 6 and 9: a two-node batch checks earlyoom on both Sparks
# and holds a claim on each for the whole batch. A fake ssh stands in for both.
def _two_node(tmp_path, monkeypatch, fail=None):
    import node_claims

    argv, _smoked, launched = _batch(tmp_path, monkeypatch, [])
    (tmp_path / "facts.json").write_text(
        json.dumps({"env": {"cluster": {"nodes": 2, "peer": {}}}})
    )
    monkeypatch.setenv("LOCAL_LLM_DGX_HEAD", "head.example")
    monkeypatch.setenv("LOCAL_LLM_DGX_WORKER", "worker.example")
    for var, value in (
        ("LOCAL_LLM_AGENT", "claude"),
        ("LOCAL_LLM_MODEL", "opus"),
        ("LOCAL_LLM_EFFORT", "medium"),
    ):
        monkeypatch.setenv(var, value)
    calls = []

    def ssh(argv, timeout):
        host, command = argv[-2], argv[-1]
        action = next(
            a for a in ("acquire", "release", "earlyoom", "run-lock") if a in command
        )
        calls.append((host, action))
        if (host, action) in (fail or {}):
            return fail[(host, action)]
        return 0, "active" if action == "earlyoom" else "ok"

    monkeypatch.setattr(node_claims, "_run", ssh)
    return argv, launched, calls


def test_a_two_node_batch_holds_both_claims_around_the_trials(tmp_path, monkeypatch):
    argv, launched, calls = _two_node(tmp_path, monkeypatch)
    at_launch = []
    launch_impl = child.run

    def launch(full, **kw):
        at_launch.append(list(calls))
        return launch_impl(full, **kw)

    monkeypatch.setattr(child, "run", launch)
    assert mod.main([*argv, "--", "--backend", "b"]) == 0
    assert len(launched) == 1
    assert at_launch == [
        [
            ("head.example", "earlyoom"),
            ("worker.example", "earlyoom"),
            ("head.example", "acquire"),
            ("worker.example", "acquire"),
        ]
    ]
    assert calls[4:] == [("worker.example", "release"), ("head.example", "release")]


def test_a_two_node_batch_without_earlyoom_is_refused(tmp_path, monkeypatch):
    fail = {("worker.example", "earlyoom"): (3, "inactive")}
    argv, launched, calls = _two_node(tmp_path, monkeypatch, fail)
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert launched == []
    assert not any(action == "acquire" for _, action in calls)


def test_a_busy_worker_refuses_the_batch_and_frees_the_head(tmp_path, monkeypatch):
    fail = {("worker.example", "acquire"): (1, "machine busy")}
    argv, launched, calls = _two_node(tmp_path, monkeypatch, fail)
    assert mod.main([*argv, "--", "--backend", "b"]) == 1
    assert launched == []
    assert calls[-1] == ("head.example", "release")


def test_sigterm_mid_batch_releases_both_claims(tmp_path, monkeypatch):
    """Python's default SIGTERM skips every `finally`; the batch must not."""
    import signal

    argv, _launched, calls = _two_node(tmp_path, monkeypatch)

    def launch(full, **kw):
        os.kill(os.getpid(), signal.SIGTERM)
        return 0

    monkeypatch.setattr(child, "run", launch)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as stopped:
        mod.main([*argv, "--", "--backend", "b"])
    assert stopped.value.code == 128 + signal.SIGTERM
    assert calls[-2:] == [("worker.example", "release"), ("head.example", "release")]
    assert signal.getsignal(signal.SIGTERM) is before


def test_a_one_node_batch_touches_no_node(tmp_path, monkeypatch):
    argv, _launched, calls = _two_node(tmp_path, monkeypatch)
    (tmp_path / "facts.json").write_text("{}")
    assert mod.main([*argv, "--", "--backend", "b"]) == 0
    assert calls == []


def test_an_ignored_sighup_stays_ignored():
    """Under `nohup` a hangup must not start to end the batch."""
    import signal

    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with mod.signals_raise():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is not signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, before)


# --- #1503: a backend whose server owns the reasoning effort ----------------

_NOEFFORT = {
    "base_url": "http://127.0.0.1:8888",
    "opencode_model": "vllm8888/hy4",
    "client_effort": "unset",
}


def _effort_config(model: dict, provider_options: dict | None = None) -> str:
    options = {"baseURL": "http://head.example:8888/v1", **(provider_options or {})}
    return json.dumps(
        {"provider": {"vllm8888": {"options": options, "models": {"hy4": model}}}}
    )


def test_client_effort_unset_passes_a_plain_entry():
    config = _effort_config({"limit": {"context": 262144, "output": 32768}})
    assert mod.check_opencode_provider("b", _NOEFFORT, config, _PATH) is None


@pytest.mark.parametrize(
    ("model", "provider_options", "key", "where"),
    [
        (
            {"options": {"reasoningEffort": "low"}},
            None,
            "reasoningEffort",
            "model options",
        ),
        ({"reasoningEffort": "high"}, None, "reasoningEffort", "model"),
        ({"variants": {"low": {"reasoningEffort": "low"}}}, None, "variants", "model"),
        (
            {"options": {"chat_template_kwargs": {"reasoning_effort": "max"}}},
            None,
            "chat_template_kwargs",
            "model options",
        ),
        ({}, {"reasoningEffort": "low"}, "reasoningEffort", "provider options"),
        (
            {},
            {"chatTemplateKwargs": {"x": 1}},
            "chatTemplateKwargs",
            "provider options",
        ),
    ],
)
def test_client_effort_unset_refuses_an_entry_that_sends_an_effort(
    model, provider_options, key, where
):
    why = mod.check_opencode_provider(
        "b", _NOEFFORT, _effort_config(model, provider_options), _PATH
    )
    assert why is not None
    assert key in why and where in why and "client_effort" in why


def test_an_unknown_client_effort_value_is_refused():
    backend = dict(_NOEFFORT, client_effort="turbo")
    why = mod.check_opencode_provider("b", backend, _effort_config({}), _PATH)
    assert why is not None and "client_effort 'turbo'" in why


def test_a_backend_without_client_effort_may_send_an_effort():
    backend = {k: v for k, v in _NOEFFORT.items() if k != "client_effort"}
    config = _effort_config({"options": {"reasoningEffort": "low"}})
    assert mod.check_opencode_provider("b", backend, config, _PATH) is None


# --- #1529 item 3: a backend whose client sends the effort ------------------

_LOW = dict(_NOEFFORT, client_effort="low")


@pytest.mark.parametrize(
    ("model", "provider_options"),
    [
        # The TensorFold MiaAI entry (hardware/.../howto.md).
        ({"options": {"reasoningEffort": "low"}}, None),
        # The Hyperflare entry (tasks.toml, #1459).
        ({"options": {"chat_template_kwargs": {"reasoning_effort": "low"}}}, None),
        ({"options": {"reasoning_effort": "low"}}, None),
        # A provider-level low that agrees with the model's is allowed.
        ({"options": {"reasoningEffort": "low"}}, {"reasoningEffort": "low"}),
    ],
)
def test_client_effort_low_passes_an_entry_that_sends_low(model, provider_options):
    config = _effort_config(model, provider_options)
    assert mod.check_opencode_provider("b", _LOW, config, _PATH) is None


def test_client_effort_low_refuses_an_entry_that_sends_none():
    """The #1459 smoke: with the field omitted the model wrote 121/97/105
    reasoning tokens, against 24/25/24 at low."""
    config = _effort_config({"limit": {"context": 262144, "output": 32768}})
    why = mod.check_opencode_provider("b", _LOW, config, _PATH)
    assert why is not None
    assert 'client_effort = "low"' in why and "sends none" in why


@pytest.mark.parametrize(
    ("model", "provider_options", "found"),
    [
        ({"options": {"reasoningEffort": "high"}}, None, "'high'"),
        (
            {"options": {"chat_template_kwargs": {"reasoning_effort": "max"}}},
            None,
            "'max'",
        ),
        # Two places that disagree: the model's low and the provider's high.
        (
            {"options": {"reasoningEffort": "low"}},
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
            "'high'",
        ),
        # A model-level key OpenCode does not send, beside a real low.
        (
            {"reasoningEffort": "high", "options": {"reasoningEffort": "low"}},
            None,
            "'high'",
        ),
    ],
)
def test_client_effort_low_refuses_any_other_effort(model, provider_options, found):
    config = _effort_config(model, provider_options)
    why = mod.check_opencode_provider("b", _LOW, config, _PATH)
    assert why is not None
    assert found in why and "client_effort" in why


@pytest.mark.parametrize(
    ("model", "provider_options"),
    [
        # `reasoningEffort` on the model itself is not an OpenCode model field.
        ({"reasoningEffort": "low"}, None),
        # OpenCode 2.x turns provider `options` into provider settings; an
        # effort there is probably dropped before the request.
        ({}, {"reasoningEffort": "low"}),
        ({}, {"chat_template_kwargs": {"reasoning_effort": "low"}}),
    ],
)
def test_client_effort_low_needs_the_effort_in_model_options(model, provider_options):
    config = _effort_config(model, provider_options)
    why = mod.check_opencode_provider("b", _LOW, config, _PATH)
    assert why is not None and "sends none" in why


@pytest.mark.parametrize(
    ("model", "provider_options"),
    [
        ({"options": {"chatTemplateKwargs": {"reasoning_effort": "low"}}}, None),
        (
            {"options": {"reasoningEffort": "low"}},
            {"chatTemplateKwargs": {"reasoning_effort": "low"}},
        ),
    ],
)
def test_client_effort_low_refuses_camel_case_template_kwargs(model, provider_options):
    """OpenCode sends an unknown option unchanged, and flare and vLLM read
    only `chat_template_kwargs`, so the camel-case form never sets the effort."""
    config = _effort_config(model, provider_options)
    why = mod.check_opencode_provider("b", _LOW, config, _PATH)
    assert why is not None
    assert "chatTemplateKwargs" in why and "server ignores it" in why


def test_the_hyperflare_entry_in_tasks_toml_passes():
    """The entry recorded beside the #1459 backend, as the client writes it."""
    name = "glm53ffp4hyperflaredual2xrc"
    backend = tomllib.loads(mod.TASKS_FILE.read_text())["backend"][name]

    def config(options: dict) -> str:
        entry = {"options": options, "limit": {"context": 262144, "output": 32768}}
        provider = {
            "options": {"baseURL": "http://head.example:8888/v1"},
            "models": {"glm-5.3-flash-hyperflare": entry},
        }
        return json.dumps({"provider": {"flare8888": provider}})

    low = config({"chat_template_kwargs": {"reasoning_effort": "low"}})
    assert mod.check_opencode_provider(name, backend, low, _PATH) is None
    why = mod.check_opencode_provider(name, backend, config({}), _PATH)
    assert why is not None and "sends none" in why


#: How a backend description says the client sends low on each request.
_SENDS_LOW = re.compile(
    r"reasoning_effort low sent (per request )?by the client"
    r"|the client also sends low"
)


def test_every_arm_whose_client_sends_low_declares_it():
    """#1529 item 3: an arm that says its client sends low declares
    client_effort = "low", so preflight checks the entry and rows record it.
    A new arm that copies the sentence without the key fails here."""
    backends = tomllib.loads(mod.TASKS_FILE.read_text())["backend"]
    says = {
        n for n, b in backends.items() if _SENDS_LOW.search(b.get("description", ""))
    }
    for name in (
        "glm53ffp4hyperflaredual2xrc",
        "glm53fexl3tfmiaaidual2xrc",
        "glm53fnvfp4sparkglmdual2xrc",
    ):
        assert name in says
    missing = sorted(n for n in says if backends[n].get("client_effort") != "low")
    assert not missing, missing


def test_every_declared_client_effort_is_a_known_value():
    backends = tomllib.loads(mod.TASKS_FILE.read_text())["backend"]
    declared = {
        n: b["client_effort"] for n, b in backends.items() if "client_effort" in b
    }
    assert declared, "the HY4 Flash backend declares client_effort (#1503)"
    assert set(declared.values()) <= mod.CLIENT_EFFORT_VALUES
    assert declared.get("hy4flashnvfp4vllmpr68387nothinkdual2xrc") == "unset"


def test_ling32air_refuses_a_client_that_switches_thinking_off():
    """#1505: the template default (enable_thinking true) owns thinking on
    Ling-3.2-air, and the server sets no chat-template kwargs. A stray
    enable_thinking false in the client's provider options would turn thinking
    off unseen while the rows still say on, so the real entry must refuse it."""
    name = "ling32airfp8vllmdual2xrc"
    backend = tomllib.loads(mod.TASKS_FILE.read_text())["backend"][name]
    assert backend["client_effort"] == "unset"
    provider_id, _, model_id = backend["opencode_model"].partition("/")
    plain = {"limit": {"context": 262144, "output": 32768}}
    options = {
        "baseURL": "http://head.example:8888/v1",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    config = json.dumps(
        {"provider": {provider_id: {"options": options, "models": {model_id: plain}}}}
    )
    why = mod.check_opencode_provider(name, backend, config, _PATH)
    assert why is not None
    assert "chat_template_kwargs" in why and "provider options" in why
    options.pop("chat_template_kwargs")
    config = json.dumps(
        {"provider": {provider_id: {"options": options, "models": {model_id: plain}}}}
    )
    assert mod.check_opencode_provider(name, backend, config, _PATH) is None


# --- #1507: check output cap, context limit, and effort on OpenCode entries ---


def test_output_limit_refuses_mismatched_missing_and_accepts_declared_entry():
    backend = {
        "model": "glm-5.3-flash-hyperflare",
        "opencode_model": "vllm8888/hy4",
        "base_url": "http://127.0.0.1:8888/v1",
        "context_tokens": 262144,
        "client_output_limit": 32768,
        "client_effort": "low",
    }
    ok_cfg = _effort_config(
        {
            "limit": {"context": 262144, "output": 32768},
            "options": {"reasoningEffort": "low"},
        }
    )
    assert mod.check_opencode_provider("b", backend, ok_cfg, _PATH) is None

    # Mismatched output cap (e.g., 16384 or 65536 when backend expects 32768).
    bad_out = _effort_config(
        {
            "limit": {"context": 262144, "output": 16384},
            "options": {"reasoningEffort": "low"},
        }
    )
    why = mod.check_opencode_provider("b", backend, bad_out, _PATH)
    assert why is not None and "16384" in why and "32768" in why and "#1507" in why

    # Missing limit block is refused when client_output_limit is declared.
    no_limit = _effort_config({"options": {"reasoningEffort": "low"}})
    why = mod.check_opencode_provider("b", backend, no_limit, _PATH)
    assert why is not None and "no limit block" in why and "#1507" in why

    # Context larger than declared is also refused when client limits are declared.
    wide_ctx = _effort_config(
        {
            "limit": {"context": 524288, "output": 32768},
            "options": {"reasoningEffort": "low"},
        }
    )
    why = mod.check_opencode_provider("b", backend, wide_ctx, _PATH)
    assert why is not None and "524288" in why and "262144" in why and "#1507" in why

    # Non-positive / bool declaration fails closed.
    bad_decl = dict(backend, client_output_limit=True)
    why = mod.check_opencode_provider("b", bad_decl, ok_cfg, _PATH)
    assert why is not None and "#1507" in why


def test_glm53_e192_refuses_medium_effort_and_wrong_output_cap():
    """#1507's motivating case: GLM-5.3-Flash E192 (#1011) maps any effort other
    than low/high to max, so an entry copied with 'medium' or the wrong cap
    must refuse before any trial."""
    backend = tomllib.loads(mod.TASKS_FILE.read_text())["backend"][
        "glm53fe192nvfp4vllmdual2xrc"
    ]
    assert backend["client_effort"] == "unset"
    assert backend["client_output_limit"] == 32768
    provider_id, _, model_id = backend["opencode_model"].partition("/")

    def make_cfg(entry: dict[str, object]) -> str:
        return json.dumps(
            {
                "provider": {
                    provider_id: {
                        "options": {"baseURL": "http://head.example:8888/v1"},
                        "models": {model_id: entry},
                    }
                }
            }
        )

    medium = make_cfg(
        {
            "limit": {"context": 262144, "output": 32768},
            "options": {"reasoningEffort": "medium"},
        }
    )
    assert mod.check_opencode_provider("e192", backend, medium, _PATH) is not None

    wrong_out = make_cfg({"limit": {"context": 262144, "output": 16384}})
    assert mod.check_opencode_provider("e192", backend, wrong_out, _PATH) is not None

    good = make_cfg({"limit": {"context": 262144, "output": 32768}})
    assert mod.check_opencode_provider("e192", backend, good, _PATH) is None


def test_every_declared_client_output_limit_is_valid_and_less_than_context():
    backends = tomllib.loads(mod.TASKS_FILE.read_text())["backend"]
    declared = {
        n: b["client_output_limit"]
        for n, b in backends.items()
        if "client_output_limit" in b
    }
    assert declared, "remote backends with OpenCode caps declare client_output_limit"
    for name, cap in declared.items():
        assert type(cap) is int and 0 < cap < backends[name]["context_tokens"], name

    # Every non-retired remote arm whose description explicitly specifies an
    # OpenCode output cap declares `client_output_limit`.
    pattern = re.compile(
        r"OpenCode[^.;]*(?:output(?:\s+cap)?)\D{0,15}([\d,]+)",
        re.IGNORECASE,
    )
    missing = sorted(
        n
        for n, b in backends.items()
        if b.get("topology") == "remote"
        and not b.get("retired")
        and pattern.search(b.get("description", ""))
        and "client_output_limit" not in b
    )
    assert not missing, missing
