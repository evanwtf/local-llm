"""Tests for the machine claim (#160).

The claim is the intent on the run lock: who holds the machine, what for,
when it finishes, and whether it is quiet. The wrong answer here is a claim
that cannot say who holds the machine -- the #146 confound wearing a name --
or a claim that is taken while another agent is being timed. So the tests pin
the identity requirement and the intent fields.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
)

import machine_claim
import preflight


def _lock_path(tmp_path: pathlib.Path, monkeypatch) -> pathlib.Path:
    p = tmp_path / "run-lock.json"
    monkeypatch.setattr(preflight, "LOCK_PATH", p)
    return p


def test_acquire_refuses_when_identity_unidentified(tmp_path, monkeypatch):
    """An unattributed claim is worth less than no claim (#160 amendment 1)."""
    for var in (
        machine_claim.agent_identity.AGENT_VAR,
        machine_claim.agent_identity.MODEL_VAR,
        machine_claim.agent_identity.EFFORT_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", None, False) == 2
    assert not (tmp_path / "run-lock.json").exists(), (
        "an unattributed claim must not be written"
    )


def test_acquire_writes_intent_fields(tmp_path, monkeypatch):
    """The claim records who, what, when and whether quiet."""
    monkeypatch.setenv(machine_claim.agent_identity.AGENT_VAR, "opus-llama")
    monkeypatch.setenv(machine_claim.agent_identity.MODEL_VAR, "claude-opus-5")
    monkeypatch.setenv(machine_claim.agent_identity.EFFORT_VAR, "high")
    lock = _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", "11:45", True) == 0
    got = json.loads(lock.read_text())
    assert got["agent"] == "opus-llama"
    assert got["agent_model"] == "claude-opus-5"
    assert got["agent_effort"] == "high"
    assert got["expected_finish"] == "11:45"
    assert got["quiet"] is True
    assert got["what"] == "decode A/B"


def test_acquire_refuses_when_held(tmp_path, monkeypatch):
    """A live claim by another process is a refusal, not a warning."""
    monkeypatch.setenv(machine_claim.agent_identity.AGENT_VAR, "opus-llama")
    monkeypatch.setenv(machine_claim.agent_identity.MODEL_VAR, "claude-opus-5")
    monkeypatch.setenv(machine_claim.agent_identity.EFFORT_VAR, "high")
    _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("first", None, False) == 0
    # A second acquire from a different pid must refuse.
    assert machine_claim.acquire("second", None, False) == 1


def test_status_free_when_no_lock(tmp_path, monkeypatch):
    _lock_path(tmp_path, monkeypatch)
    assert machine_claim.status() == 0


def test_status_busy_when_held(tmp_path, monkeypatch):
    """A held claim reports who holds it and exits non-zero (the gate)."""
    lock = _lock_path(tmp_path, monkeypatch)
    # pid 1 is always alive, so the claim reads as held by another process,
    # not ours -- the gate must fire for a live foreign holder.
    lock.write_text(
        json.dumps(
            {
                "hostname": "laptop.example",
                "pid": 1,
                "what": "decode A/B",
                "started": "2026-09-06T11:00:00",
                "agent": "opus-llama",
                "agent_model": "claude-opus-5",
                "agent_effort": "high",
                "quiet": True,
            }
        )
    )
    assert machine_claim.status() == 1


def test_release_drops_our_claim(tmp_path, monkeypatch):
    monkeypatch.setenv(machine_claim.agent_identity.AGENT_VAR, "opus-llama")
    monkeypatch.setenv(machine_claim.agent_identity.MODEL_VAR, "claude-opus-5")
    monkeypatch.setenv(machine_claim.agent_identity.EFFORT_VAR, "high")
    lock = _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", None, False) == 0
    assert machine_claim.release() == 0
    assert not lock.exists()


# --- #275: a claim held by an agent session outlives the CLI process --------
#
# `machine_claim.py acquire` runs as a short-lived CLI process and exits at
# once, but the thing it claims the machine FOR is an agent session that keeps
# working. A claim keyed on the CLI's own pid is dead the instant it is
# written: the machine reads FREE to every other run, and `release` refuses
# because the pid it would match is gone. These tests pin the claim to the
# agent identity, not to a process, so it survives the exit. They simulate the
# exit the only way a single test process can -- by reporting the recorded pid
# as dead.


_DEAD_PID = 2147483646  # not a running process on any real system


def _set_identity(monkeypatch, agent: str) -> None:
    monkeypatch.setenv(machine_claim.agent_identity.AGENT_VAR, agent)
    monkeypatch.setenv(machine_claim.agent_identity.MODEL_VAR, "claude-opus-5")
    monkeypatch.setenv(machine_claim.agent_identity.EFFORT_VAR, "high")


def _simulate_acquiring_process_exit(lock: pathlib.Path, monkeypatch) -> None:
    """The claim was written by a CLI process that has since exited.

    A single test process cannot really fork-and-die, and its own pid always
    reads as the lock's owner (`lock_state` returns `ours` before it ever
    checks liveness). So rewrite the recorded pid to a foreign, dead one --
    which is exactly what the recorded pid becomes the instant the CLI exits --
    and report it dead.
    """
    data = json.loads(lock.read_text())
    data["pid"] = _DEAD_PID
    lock.write_text(json.dumps(data))
    monkeypatch.setattr(preflight, "_pid_alive", lambda pid: pid != _DEAD_PID)


def test_claim_reads_busy_after_acquiring_process_exits(tmp_path, monkeypatch):
    """The documented acquire must NOT leave the machine reading free (#275)."""
    _set_identity(monkeypatch, "opus-llama")
    lock = _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", "11:45", False) == 0
    _simulate_acquiring_process_exit(lock, monkeypatch)
    assert machine_claim.status() == 1, (
        "a claim whose acquiring process has exited must still read BUSY -- "
        "otherwise another run starts against a machine someone reserved"
    )


def test_claim_released_by_its_agent_after_process_exits(tmp_path, monkeypatch):
    """release must work from a new process, keyed on agent not pid (#275)."""
    _set_identity(monkeypatch, "opus-llama")
    lock = _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", None, False) == 0
    _simulate_acquiring_process_exit(lock, monkeypatch)
    assert machine_claim.release() == 0
    assert not lock.exists()


def test_claim_not_released_by_a_different_agent(tmp_path, monkeypatch):
    """Ownership is the agent identity: another agent must not drop the claim."""
    _set_identity(monkeypatch, "opus-llama")
    lock = _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", None, False) == 0
    _simulate_acquiring_process_exit(lock, monkeypatch)
    _set_identity(monkeypatch, "sonnet-codex")
    assert machine_claim.release() == 1, (
        "a claim carries an owner; a different agent releasing it is the same "
        "mistake as stealing a stale lock"
    )
    assert lock.exists()


def test_acquire_records_the_holder_pid(tmp_path, monkeypatch):
    """#1559: a service names its main pid, so machine_state can show it."""
    _set_identity(monkeypatch, "local-llm-videogen-fastwan.service")
    lock = _lock_path(tmp_path, monkeypatch)
    pid = str(os.getpid())
    assert (
        machine_claim.main(["acquire", "--what", "FastWan (#1559)", "--pid", pid]) == 0
    )
    got = json.loads(lock.read_text())
    assert got["holder_pid"] == os.getpid()
    assert got["session_claim"] is True
    assert got["what"] == "FastWan (#1559)"


def test_acquire_without_a_pid_records_no_holder(tmp_path, monkeypatch):
    _set_identity(monkeypatch, "opus-llama")
    lock = _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", None, False) == 0
    assert "holder_pid" not in json.loads(lock.read_text())


def test_a_holder_pid_needs_a_session_claim(tmp_path):
    with pytest.raises(ValueError):
        preflight.acquire_lock("x", path=tmp_path / "lock.json", holder_pid=1)


# --- #1568: `status --json`, the answer a two-node launcher reads -------------
#
# The head's two-node launchers read the worker's claim over ssh. They parse a
# record, not the prose line, so the record must carry the state and the lock
# as written: `service`, `what` and `agent` name the holder in a refusal.


def _status_json(caplog) -> dict[str, object]:
    lines = [r.getMessage() for r in caplog.records if r.name == "machine_claim"]
    got = json.loads(lines[-1])
    assert isinstance(got, dict)
    return got


def test_status_json_when_free(tmp_path, monkeypatch, caplog):
    _lock_path(tmp_path, monkeypatch)
    caplog.set_level("INFO")
    assert machine_claim.main(["status", "--json"]) == 0
    got = _status_json(caplog)
    assert got == {"busy": False, "lock": None, "state": "free", "why": "no lock held"}


def test_status_json_names_a_service_claim(tmp_path, monkeypatch, caplog):
    """The #1566 shape: a unit holds the machine on its server's pid."""
    _set_identity(monkeypatch, "local-llm-videogen-rewrite.service")
    lock = _lock_path(tmp_path, monkeypatch)
    pid = str(os.getpid())
    argv = ["acquire", "--what", "rewrite LLM (#1566)", "--pid", pid]
    assert machine_claim.main([*argv, "--service", "rewrite.service"]) == 0
    monkeypatch.setattr(machine_claim.service_claim, "LOCK_PATH", lock)
    caplog.set_level("INFO")
    assert machine_claim.main(["status", "--json"]) == 1
    got = _status_json(caplog)
    assert got["state"] == "held"
    assert got["busy"] is True
    assert isinstance(got["lock"], dict)
    assert got["lock"]["service"] == "rewrite.service"
    assert got["lock"]["what"] == "rewrite LLM (#1566)"
    assert "rewrite.service" in str(got["why"])


def test_status_json_is_one_line(tmp_path, monkeypatch, caplog):
    """One line: the reader takes the last line of stdout."""
    _set_identity(monkeypatch, "opus-llama")
    _lock_path(tmp_path, monkeypatch)
    assert machine_claim.acquire("decode A/B", None, False) == 0
    caplog.set_level("INFO")
    assert machine_claim.main(["status", "--json"]) == 1
    lines = [r.getMessage() for r in caplog.records if r.name == "machine_claim"]
    assert "\n" not in lines[-1]
    assert _status_json(caplog)["state"] == "held"


def test_status_json_as_a_real_process_puts_only_the_record_on_stdout(tmp_path):
    """The reader on the head parses stdout. The identity warning and any other
    diagnostic must stay on stderr, and the record must be stdout's last line."""
    import subprocess

    env = {k: v for k, v in os.environ.items() if not k.startswith("LOCAL_LLM_")}
    env["HOME"] = str(tmp_path)
    script = pathlib.Path(machine_claim.__file__).resolve()
    got = subprocess.run(
        [sys.executable, str(script), "status", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )
    assert got.returncode == 0, got.stderr
    lines = [line for line in got.stdout.splitlines() if line.strip()]
    record = json.loads(lines[-1])
    assert record == {
        "busy": False,
        "lock": None,
        "state": "free",
        "why": "no lock held",
    }
    assert "agent identity is unidentified" in got.stderr
    assert "agent identity" not in got.stdout
