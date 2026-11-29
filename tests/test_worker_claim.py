"""#1568: a two-node launcher reads the worker's claim and refuses while it is held.

Every test uses a fake ssh runner. No test reaches a real node.

`SERVICE_CLAIM` is the shape `machine_claim.py status --json` printed on the
worker on 2026-11-29 while the #1566 rewrite unit held it. The host name,
home path, pids and start times are replaced; the keys and the state are as
read.
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections.abc import Mapping, Sequence

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import worker_claim

HOST = "10.0.0.2"
UNIT = "local-llm-videogen-rewrite.service"
WHAT = "prompt-rewrite LLM for make_clip, always loaded (#1566)"

SERVICE_CLAIM = {
    "busy": True,
    "lock": {
        "agent": UNIT,
        "agent_effort": "none",
        "agent_model": "none",
        "cwd": "/home/u/git/local-llm",
        "holder_pid": 22545,
        "holder_start": "Sat Nov 28 22:36:22 2026",
        "hostname": "worker.example",
        "pid": 22549,
        "session_claim": True,
        "service": UNIT,
        "started": "2026-11-28T22:36:22-0500",
        "what": WHAT,
    },
    "state": "held",
    "why": (
        f"held by service {UNIT}, pid 22545 alive ({WHAT}); stop the unit "
        "only on the operator's word"
    ),
}
FREE = {"busy": False, "lock": None, "state": "free", "why": "no lock held"}
#: What `uv run` and the identity warning print on stderr on the worker.
STDERR = (
    "agent identity is unidentified/unidentified/effort=unidentified -- set "
    "LOCAL_LLM_AGENT, LOCAL_LLM_MODEL, LOCAL_LLM_EFFORT to attribute this session"
)


def session_claim(agent: str, what: str) -> dict[str, object]:
    return {
        "busy": True,
        "lock": {
            "agent": agent,
            "agent_effort": "medium",
            "agent_model": "opus",
            "hostname": "worker.example",
            "pid": 4242,
            "session_claim": True,
            "started": "2026-11-29T01:00:00-0500",
            "what": what,
        },
        "state": "held",
        "why": f"session claim by {agent} for {what} since ...",
    }


class FakeSsh:
    """Answers every call with (status, stdout, stderr) and records the argv."""

    def __init__(self, status: int = 0, out: str = "", err: str = STDERR) -> None:
        self.answer = (status, out, err)
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        return self.answer


def answer(record: Mapping[str, object], status: int | None = None) -> FakeSsh:
    """The worker's answer: the JSON line on stdout, exit 1 when busy."""
    code = status if status is not None else (1 if record["busy"] else 0)
    return FakeSsh(code, json.dumps(record, sort_keys=True) + "\n")


def test_a_free_worker_lets_the_launch_proceed() -> None:
    assert worker_claim.refusal(HOST, run=answer(FREE)) is None


def test_the_service_claim_refuses_and_names_the_unit() -> None:
    """The #1566 shape: the rewrite unit holds the worker."""
    why = worker_claim.refusal(HOST, run=answer(SERVICE_CLAIM))
    assert why is not None
    assert UNIT in why
    assert WHAT in why
    assert f"systemctl --user stop {UNIT}" in why
    assert "operator" in why
    assert "#1568" in why


def test_another_sessions_claim_refuses_and_names_it() -> None:
    record = session_claim("codex", "glm A/B on the worker")
    why = worker_claim.refusal(HOST, run=answer(record))
    assert why is not None
    assert "codex" in why
    assert "glm A/B on the worker" in why
    assert "machine_claim.py release" in why


def test_the_launchers_own_claim_proceeds() -> None:
    what = "two-node vllm start [launch 0123abcd]"
    record = session_claim("claude", what)
    assert worker_claim.refusal(HOST, run=answer(record), own_what=what) is None


def test_a_claim_with_another_what_is_not_the_launchers_own() -> None:
    record = session_claim("claude", "something else")
    why = worker_claim.refusal(HOST, run=answer(record), own_what="mine")
    assert why is not None and "something else" in why


def test_a_service_claim_is_never_the_launchers_own() -> None:
    """A unit's claim refuses even when its `what` matches by chance."""
    why = worker_claim.refusal(HOST, run=answer(SERVICE_CLAIM), own_what=WHAT)
    assert why is not None and UNIT in why


def test_a_stale_claim_does_not_hold_the_worker() -> None:
    """machine_claim reads a stale lock as not busy: its pid is gone."""
    record = {
        "busy": False,
        "lock": {"hostname": "worker.example", "pid": 9, "what": "old run"},
        "state": "stale",
        "why": "pid 9 is gone. It recorded: {...}",
    }
    assert worker_claim.refusal(HOST, run=answer(record)) is None


@pytest.mark.parametrize("state", ["corrupt", "foreign", "ours", "new-state"])
def test_any_other_state_refuses(state: str) -> None:
    record = {"busy": True, "lock": {"corrupt": True}, "state": state, "why": "w"}
    why = worker_claim.refusal(HOST, run=answer(record, status=1))
    assert why is not None and state in why


def test_an_ssh_failure_refuses_and_names_the_cause() -> None:
    fake = FakeSsh(255, "", "ssh: connect to host 10.0.0.2 port 22: No route to host")
    why = worker_claim.refusal(HOST, run=fake)
    assert why is not None
    assert "cannot confirm" in why
    assert "ssh" in why and "No route to host" in why


def test_a_timeout_refuses() -> None:
    def slow(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        return worker_claim._run(["sleep", "5"], 0.05)

    why = worker_claim.refusal(HOST, run=slow)
    assert why is not None and "cannot confirm" in why


@pytest.mark.parametrize(
    "out",
    [
        "",
        "not json at all\n",
        '{"state": "free"\n',
        "[1, 2]\n",
        '{"why": "no state"}\n',
        '{"state": 3, "lock": null}\n',
        '{"state": "held", "lock": "a string"}\n',
    ],
)
def test_garbage_output_refuses(out: str) -> None:
    why = worker_claim.refusal(HOST, run=FakeSsh(0, out))
    assert why is not None
    assert "cannot confirm" in why


def test_a_worker_checkout_without_status_json_refuses_and_says_to_pull() -> None:
    """The worker's checkout can predate `status --json` (#1568)."""
    err = (
        "usage: machine_claim.py [-h] {acquire,release,status} ...\n"
        "machine_claim.py: error: unrecognized arguments: --json"
    )
    why = worker_claim.refusal(HOST, run=FakeSsh(2, "", err))
    assert why is not None
    assert "cannot confirm" in why
    assert "git pull" in why


def test_uv_missing_on_the_worker_refuses_and_names_it() -> None:
    err = "uv not found: not on PATH and not at $HOME/.local/bin/uv"
    why = worker_claim.refusal(HOST, run=FakeSsh(127, "", err))
    assert why is not None and "uv not found" in why


def test_a_warning_line_before_the_json_is_ignored() -> None:
    """A log line on stdout before the record does not hide the answer."""
    out = "WARNING a legacy lock file exists\n" + json.dumps(SERVICE_CLAIM) + "\n"
    why = worker_claim.refusal(HOST, run=FakeSsh(1, out))
    assert why is not None and UNIT in why


def test_the_remote_command_finds_uv_and_asks_for_json() -> None:
    fake = answer(FREE)
    worker_claim.refusal(HOST, run=fake)
    (argv,) = fake.calls
    assert argv[:2] == ["ssh", "-o"]
    assert "BatchMode=yes" in argv
    assert argv[-2] == HOST
    command = argv[-1]
    # A non-interactive ssh shell on a Spark has no ~/.local/bin on PATH.
    assert "$HOME/.local/bin" in command
    assert "cd ~/git/local-llm" in command
    assert "scripts/machine_claim.py status --json" in command


def test_the_default_host_is_the_workers_fabric_address() -> None:
    fake = answer(FREE)
    assert worker_claim.refusal(run=fake) is None
    assert fake.calls[0][-2] == "10.0.0.2"


def test_the_module_runner_is_used_when_none_is_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = answer(SERVICE_CLAIM)
    monkeypatch.setattr(worker_claim, "runner", fake)
    assert worker_claim.refusal(HOST) is not None
    assert len(fake.calls) == 1
