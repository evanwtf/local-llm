"""A machine claim held by a systemd service is never stale (#1559 review).

The always-loaded FastWan unit holds the head with a session claim whose own
`pid` is the CLI that wrote it, gone at once. Every reader that judged the
lock by that pid called it STALE and said to clear it. These tests pin the
one recognition rule (`scripts/lib/service_claim.py`) and each reader of it.
No test starts a server; the "server" is a `sleep`.
"""

from __future__ import annotations

import collections.abc
import importlib.util
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
sys.path.insert(0, str(ROOT / "benchmarks" / "agent"))

import cluster_heartbeat
import dgx_server
import machine_claim
import machine_health
import machine_state as ms
import preflight
import refuse_commit_during_benchmark as refuse
import service_claim
from videogen import serve

UNIT = "local-llm-videogen-fastwan.service"


@pytest.fixture
def server() -> collections.abc.Iterator[int]:
    """A live process standing in for the server: its pid."""
    proc = subprocess.Popen(["sleep", "60"])
    try:
        yield proc.pid
    finally:
        proc.kill()
        proc.wait()


@pytest.fixture
def dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def service_lock(
    pid: int, *, cli_pid: int = 1, unit: str = UNIT, **extra: object
) -> dict[str, object]:
    """A claim as `machine_claim.py acquire --pid N --service UNIT` writes it."""
    lock: dict[str, object] = {
        "hostname": platform.node(),
        "pid": cli_pid,
        "what": "FastWan video server, always loaded (#1559)",
        "agent": unit,
        "session_claim": True,
        "holder_pid": pid,
        "holder_start": service_claim.start_key(pid),
        "service": unit,
    }
    lock.update(extra)
    return lock


def write(path: pathlib.Path, lock: dict[str, object]) -> pathlib.Path:
    path.write_text(json.dumps(lock))
    return path


# --- the rule ----------------------------------------------------------------


def test_the_lock_path_is_preflights() -> None:
    # LOCK_PATH itself is a temp file in the suite (conftest isolates it).
    assert service_claim.DEFAULT_LOCK_PATH == preflight.LOCK_PATH


def test_a_live_holder_with_its_start_time_is_a_service_hold(server) -> None:
    hold = service_claim.holder(service_lock(server))
    assert hold is not None
    assert (hold.unit, hold.pid) == (UNIT, server)
    assert "stop the unit only on the operator's word" in hold.describe()


@pytest.mark.parametrize(
    "change",
    [
        {"service": None},
        {"holder_start": "Mon Jan  1 00:00:00 2001"},
        {"holder_start": None},
        {"hostname": "another-machine"},
        {"session_claim": False},
        {"holder_pid": 0},
    ],
)
def test_anything_less_is_not_a_service_hold(server, change) -> None:
    assert service_claim.holder(service_lock(server, **change)) is None


def test_a_dead_holder_is_not_a_service_hold(dead_pid) -> None:
    lock = service_lock(dead_pid)
    assert service_claim.holder(lock) is None


def test_conflict_names_the_unit_unless_it_is_ours(tmp_path, server) -> None:
    path = write(tmp_path / "lock.json", service_lock(server))
    why = service_claim.conflict(None, path)
    assert why is not None and UNIT in why and "operator" in why
    assert service_claim.conflict(UNIT, path) is None
    assert service_claim.conflict(None, tmp_path / "absent.json") is None


def test_an_ordinary_session_claim_is_no_conflict(tmp_path, server) -> None:
    lock = service_lock(server, service=None)
    assert service_claim.conflict(None, write(tmp_path / "lock.json", lock)) is None


# --- preflight.lock_state ----------------------------------------------------


def test_preflight_reads_a_service_claim_as_held_never_remove(server, dead_pid) -> None:
    """The reproduced case: the CLI pid is gone, the server is alive."""
    state, why = preflight.lock_state(
        service_lock(server, cli_pid=dead_pid), platform.node(), os.getpid()
    )
    assert state == "held"
    assert f"held by service {UNIT}, pid {server} alive" in why
    assert "by hand" not in why and "remove" not in why


def test_preflight_refuses_a_second_claim_beside_a_service(tmp_path, server) -> None:
    path = write(tmp_path / "lock.json", service_lock(server))
    ok, why = preflight.acquire_lock("a benchmark", path=path)
    assert not ok and UNIT in why


# --- machine_health ----------------------------------------------------------


def test_machine_health_reads_a_service_claim_held_not_stale(
    tmp_path, monkeypatch, server, dead_pid
) -> None:
    lock = write(tmp_path / "run-lock.json", service_lock(server, cli_pid=dead_pid))
    monkeypatch.setattr(machine_health, "LOCK", lock)
    got = machine_health.lock_state()
    assert got is not None and got["stale"] is False
    monkeypatch.setattr(machine_health, "tree_dirty", lambda: "")
    monkeypatch.setattr(machine_health, "served_model", lambda port: None)
    monkeypatch.setattr(machine_health, "port_open", lambda port: False)
    monkeypatch.setattr(machine_health, "mem_held_gib", lambda: 0.0)
    problems = machine_health.check("run")
    text = " ".join(problems)
    assert f"held by service {UNIT}, pid {server} alive" in text
    assert "STALE" not in text and "clear it" not in text


def test_machine_health_reads_any_session_claim_as_held(
    tmp_path, monkeypatch, dead_pid
) -> None:
    lock = {
        "hostname": platform.node(),
        "pid": dead_pid,
        "what": "decode A/B",
        "agent": "opus-llama",
        "session_claim": True,
    }
    monkeypatch.setattr(machine_health, "LOCK", write(tmp_path / "l.json", lock))
    got = machine_health.lock_state()
    assert got is not None and got["stale"] is False
    assert "service_note" not in got


# --- the suite and commit guards ignore session claims (L7) -----------------


def _root_conftest():
    spec = importlib.util.spec_from_file_location(
        "local_llm_root_conftest_service", ROOT / "conftest.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_suite_guard_ignores_a_session_claim(tmp_path) -> None:
    """Its `pid` is an exited CLI that can be reused days later."""
    guard = _root_conftest()
    lock = {
        "hostname": guard.socket.gethostname(),
        "pid": os.getpid(),  # alive, as a reused pid would be
        "what": "FastWan",
        "session_claim": True,
    }
    assert guard.machine_claim(write(tmp_path / "l.json", lock)) is None
    lock.pop("session_claim")
    assert guard.machine_claim(write(tmp_path / "l.json", lock)) is not None


def test_the_commit_hook_ignores_a_session_claim() -> None:
    lock = {
        "hostname": "h",
        "pid": os.getpid(),
        "what": "FastWan",
        "session_claim": True,
    }
    assert refuse.lock_state(lock, "h")[0] == refuse.FREE
    lock.pop("session_claim")
    assert refuse.lock_state(lock, "h")[0] == refuse.HELD


# --- no second server beside a service claim (M3) ---------------------------


def test_dgx_server_start_refuses_beside_a_service(
    tmp_path, monkeypatch, server
) -> None:
    monkeypatch.setattr(
        service_claim, "LOCK_PATH", write(tmp_path / "l.json", service_lock(server))
    )
    monkeypatch.delenv("LOCAL_LLM_AGENT", raising=False)
    with pytest.raises(RuntimeError, match=UNIT):
        dgx_server.start("vllm", ["vllm", "serve", "m"], "m", "100G", tmp_path / "log")


def test_serve_start_and_exec_refuse_beside_another_service(
    tmp_path, monkeypatch, server
) -> None:
    monkeypatch.setattr(
        service_claim,
        "LOCK_PATH",
        write(tmp_path / "l.json", service_lock(server, unit="local-llm-x.service")),
    )
    monkeypatch.setenv("LOCAL_LLM_AGENT", UNIT)
    calls: list[object] = []

    def launch(*a: object) -> int:
        calls.append(a)
        return 1

    home = pathlib.Path("/home/someone")
    assert (
        serve.serve(
            "fastwan",
            start=True,
            home=home,
            is_open=lambda *a: False,
            launcher=launch,
        )
        == 2
    )
    assert (
        serve.serve(
            "fastwan",
            start=False,
            exec_=True,
            home=home,
            is_open=lambda *a: False,
            execer=lambda *a: calls.append(a),
        )
        == 2
    )
    assert calls == []


def test_serve_start_on_another_host_is_not_judged_by_this_lock(
    tmp_path, monkeypatch, server
) -> None:
    monkeypatch.setattr(
        service_claim, "LOCK_PATH", write(tmp_path / "l.json", service_lock(server))
    )
    rc = serve.serve(
        "fastwan",
        start=True,
        home=pathlib.Path("/home/someone"),
        host="worker",
        is_open=lambda *a: False,
        remote_launcher=lambda *a: 0,
    )
    assert rc == 0


# --- machine_claim --service and --pid checks (H1, L6) ----------------------


def _identity(monkeypatch) -> None:
    monkeypatch.setenv("LOCAL_LLM_AGENT", UNIT)
    monkeypatch.setenv("LOCAL_LLM_MODEL", "none")
    monkeypatch.setenv("LOCAL_LLM_EFFORT", "none")


def test_acquire_service_records_unit_pid_and_start(tmp_path, monkeypatch, server):
    _identity(monkeypatch)
    lock = tmp_path / "run-lock.json"
    monkeypatch.setattr(preflight, "LOCK_PATH", lock)
    argv = ["acquire", "--what", "FastWan (#1559)", "--pid", str(server)]
    assert machine_claim.main([*argv, "--service", UNIT]) == 0
    got = json.loads(lock.read_text())
    assert got["service"] == UNIT
    assert got["holder_pid"] == server
    assert got["holder_start"] == service_claim.start_key(server)
    hold = service_claim.holder(got)
    assert hold is not None and hold.unit == UNIT


@pytest.mark.parametrize("pid", ["0", "-5"])
def test_acquire_refuses_a_pid_that_is_not_positive(tmp_path, monkeypatch, pid):
    _identity(monkeypatch)
    lock = tmp_path / "run-lock.json"
    monkeypatch.setattr(preflight, "LOCK_PATH", lock)
    assert machine_claim.main(["acquire", "--what", "x", f"--pid={pid}"]) == 2
    assert not lock.exists()


def test_acquire_refuses_a_pid_that_is_not_alive(tmp_path, monkeypatch, dead_pid):
    _identity(monkeypatch)
    lock = tmp_path / "run-lock.json"
    monkeypatch.setattr(preflight, "LOCK_PATH", lock)
    assert machine_claim.main(["acquire", "--what", "x", "--pid", str(dead_pid)]) == 2
    assert not lock.exists()


def test_acquire_refuses_a_service_without_a_pid(tmp_path, monkeypatch):
    _identity(monkeypatch)
    lock = tmp_path / "run-lock.json"
    monkeypatch.setattr(preflight, "LOCK_PATH", lock)
    assert machine_claim.main(["acquire", "--what", "x", "--service", UNIT]) == 2
    assert not lock.exists()


# --- machine_state: a reused pid reads CLAIMED (L5) -------------------------


def test_a_reused_holder_pid_by_mtime_is_claimed(tmp_path, server) -> None:
    """The record is older than the process at its pid: not that process."""
    lock = service_lock(server, holder_start=None)
    path = write(tmp_path / "run-lock.json", lock)
    old = time.time() - 3600
    os.utime(path, (old, old))
    claim = ms.lock_claim(path)
    assert claim.status == ms.CLAIMED
    assert claim.pid is None


def test_a_reused_holder_pid_by_start_time_is_claimed(tmp_path, server) -> None:
    lock = service_lock(server, holder_start="Mon Jan  1 00:00:00 2001")
    claim = ms.lock_claim(write(tmp_path / "run-lock.json", lock))
    assert claim.status == ms.CLAIMED


def test_a_live_service_holder_is_running(tmp_path, server) -> None:
    claim = ms.lock_claim(write(tmp_path / "run-lock.json", service_lock(server)))
    assert claim.status == ms.RUNNING
    assert claim.pid == server
    assert claim.confirmed_by == "start_key"


# --- cluster_heartbeat: a clip on the head is single-node (L9) --------------


def test_a_service_hold_makes_the_head_the_single_node() -> None:
    hold = service_claim.Hold(UNIT, 4242, "FastWan")
    assert cluster_heartbeat.single_node({}, hold) == "head"
    assert cluster_heartbeat.single_node({}, None) is None
    assert cluster_heartbeat.single_node({"single_node": "worker"}, hold) == "worker"
