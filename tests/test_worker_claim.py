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

import machine_state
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
    assert "Do not stop it yourself; ask the operator" in why
    assert f"If the operator says to stop this unit: `ssh {HOST} systemctl " in why
    assert f"--user stop {UNIT}`" in why
    assert "the head free too" in why
    assert "#1568" in why


def test_another_sessions_claim_refuses_and_names_it() -> None:
    record = session_claim("codex", "glm A/B on the worker")
    why = worker_claim.refusal(HOST, run=answer(record))
    assert why is not None
    assert "codex" in why
    assert "glm A/B on the worker" in why
    assert "machine_claim.py release" in why
    # Only the holder's identity can release a session claim.
    assert "LOCAL_LLM_AGENT" in why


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


def test_a_stale_claim_refuses_with_the_step3_instructions() -> None:
    """A stale lock usually means a crashed run whose server may still be
    resident; `preflight.acquire_lock` refuses it too. machine_claim exits 0."""
    record = {
        "busy": False,
        "lock": {"hostname": "worker.example", "pid": 9, "what": "old run"},
        "state": "stale",
        "why": "pid 9 is gone. It recorded: {...}",
    }
    why = worker_claim.refusal(HOST, run=answer(record))
    assert why is not None
    assert "stale" in why and "old run" in why
    assert "step 3" in why


@pytest.mark.parametrize("state", ["corrupt", "ours", "new-state"])
def test_any_other_state_refuses(state: str) -> None:
    record = {"busy": True, "lock": {"corrupt": True}, "state": state, "why": "w"}
    why = worker_claim.refusal(HOST, run=answer(record, status=1))
    assert why is not None and state in why


def test_a_foreign_lock_refuses_without_naming_either_host() -> None:
    record = {
        "busy": True,
        "lock": {"hostname": "other.example", "pid": 9, "what": "x"},
        "state": "foreign",
        "why": "lock belongs to 'other.example', not this machine ('worker.example')",
    }
    why = worker_claim.refusal(HOST, run=answer(record))
    assert why is not None
    assert "names another host" in why
    assert "other.example" not in why
    assert "worker.example" not in why


@pytest.mark.parametrize(
    "record, status",
    [
        ({**FREE, "busy": True}, 1),  # free, but says busy
        (FREE, 1),  # free, but exits non-zero
        ({**FREE, "busy": True}, 0),
    ],
)
def test_a_free_record_that_contradicts_itself_refuses(
    record: dict[str, object], status: int
) -> None:
    why = worker_claim.refusal(HOST, run=answer(record, status=status))
    assert why is not None
    assert "cannot confirm" in why


def test_a_record_without_busy_refuses() -> None:
    out = json.dumps({"lock": None, "state": "free", "why": "no lock held"})
    why = worker_claim.refusal(HOST, run=FakeSsh(0, out + "\n"))
    assert why is not None and "cannot confirm" in why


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


def test_a_home_path_in_ssh_stderr_is_written_as_a_tilde() -> None:
    err = "bash: /home/someuser/git/local-llm/.venv/bin/python: No such file"
    why = worker_claim.refusal(HOST, run=FakeSsh(1, "", err))
    assert why is not None
    assert "someuser" not in why
    assert "~/git/local-llm/.venv/bin/python" in why


def test_a_trailing_line_after_the_record_does_not_hide_it() -> None:
    out = json.dumps(FREE) + "\nsome trailing noise\n\n"
    assert worker_claim.refusal(HOST, run=FakeSsh(0, out)) is None


def test_the_last_record_wins() -> None:
    out = json.dumps(FREE) + "\n" + json.dumps(SERVICE_CLAIM) + "\nnoise\n"
    why = worker_claim.refusal(HOST, run=FakeSsh(1, out))
    assert why is not None and UNIT in why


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
    # Read-only: no lockfile resolution and no venv sync on the worker.
    assert "run --frozen --no-sync" in command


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


# --- the CLI, for a recipe's own start.sh -------------------------------------


def test_the_cli_exits_0_when_the_worker_is_free(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = answer(FREE)
    monkeypatch.setattr(worker_claim, "runner", fake)
    caplog.set_level("INFO")
    assert worker_claim.main([]) == 0
    assert fake.calls[0][-2] == "10.0.0.2"
    assert "free" in caplog.text


def test_the_cli_exits_1_and_logs_the_refusal(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(worker_claim, "runner", answer(SERVICE_CLAIM))
    caplog.set_level("INFO")
    assert worker_claim.main([]) == 1
    assert UNIT in caplog.text


def test_the_cli_exits_1_when_the_worker_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_claim, "runner", FakeSsh(255, "", "No route to host"))
    assert worker_claim.main([]) == 1


def test_the_cli_reads_another_host(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = answer(FREE)
    monkeypatch.setattr(worker_claim, "runner", fake)
    assert worker_claim.main(["--host", "node-b"]) == 0
    assert fake.calls[0][-2] == "node-b"


# --- #1632: report when the worker checkout lags behind origin/main ----------


def _init_repo(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str, str]:
    """A tiny local git repo with two commits and `origin/main` at the second."""
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *a],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (repo / "f.txt").write_text("one\n")
    git("add", "f.txt")
    git("commit", "-q", "-m", "first")
    first = git("rev-parse", "HEAD")
    (repo / "f.txt").write_text("two\n")
    git("commit", "-qam", "second")
    second = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/origin/main", second)
    return repo, first, second


def test_checkout_lag_is_none_when_worker_matches_origin_main(
    tmp_path: pathlib.Path,
) -> None:
    repo, _first, second = _init_repo(tmp_path)
    fake = FakeSsh(0, second + "\n", "")
    assert worker_claim.checkout_lag(HOST, run=fake, repo=repo) is None
    assert "git -C ~/git/local-llm rev-parse HEAD" in fake.calls[0][-1]


def test_checkout_lag_reports_commits_behind(tmp_path: pathlib.Path) -> None:
    repo, first, second = _init_repo(tmp_path)
    fake = FakeSsh(0, first + "\n", "")
    msg = worker_claim.checkout_lag(HOST, run=fake, repo=repo)
    assert msg is not None
    assert first[:8] in msg
    assert second[:8] in msg
    assert "1 commit(s) behind origin/main" in msg
    assert "pull --ff-only" in msg


def test_checkout_lag_reports_unknown_commit(tmp_path: pathlib.Path) -> None:
    repo, _first, second = _init_repo(tmp_path)
    unknown = "a" * 40
    msg = worker_claim.checkout_lag(HOST, run=FakeSsh(0, unknown + "\n", ""), repo=repo)
    assert msg is not None
    assert unknown[:8] in msg
    assert second[:8] in msg
    assert "not in local history" in msg


def test_checkout_lag_reports_ssh_failure_with_home_scrubbed(
    tmp_path: pathlib.Path,
) -> None:
    repo, _first, _second = _init_repo(tmp_path)
    msg = worker_claim.checkout_lag(
        HOST,
        run=FakeSsh(255, "", "Permission denied for /home/alice/.ssh/id"),
        repo=repo,
    )
    assert msg is not None
    assert "exit 255" in msg
    assert "/home/alice" not in msg
    assert "~/.ssh/id" in msg


def test_checkout_lag_reports_unreadable_output(tmp_path: pathlib.Path) -> None:
    repo, _first, _second = _init_repo(tmp_path)
    msg = worker_claim.checkout_lag(HOST, run=FakeSsh(0, "not-a-sha\n", ""), repo=repo)
    assert msg is not None and "unreadable" in msg


def test_the_cli_check_rev_exits_1_when_behind_and_0_when_current(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repo, first, second = _init_repo(tmp_path)
    monkeypatch.setattr(worker_claim, "REPO_ROOT", repo)

    def make_runner(sha: str):
        def _run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
            if "rev-parse" in argv[-1]:
                return 0, sha + "\n", ""
            return 0, json.dumps(FREE) + "\n", ""

        return _run

    caplog.set_level("INFO")
    monkeypatch.setattr(worker_claim, "runner", make_runner(first))
    assert worker_claim.main(["--check-rev"]) == 1
    assert "1 commit(s) behind" in caplog.text

    caplog.clear()
    monkeypatch.setattr(worker_claim, "runner", make_runner(second))
    assert worker_claim.main(["--check-rev"]) == 0
    assert "current with origin/main" in caplog.text


# --- #1572: catch unrecorded GPU servers, acquire & release worker claim ------


def test_status_command_queries_machine_state_as_well() -> None:
    cmd = worker_claim.status_command()
    assert "scripts/machine_claim.py status --json" in cmd
    assert worker_claim.STATE_MARKER in cmd
    assert "scripts/machine_state.py --json" in cmd


def test_status_command_can_omit_machine_state_for_claim_only_callers() -> None:
    """#1669: heartbeat probes read only the claim record without a second
    machine_state.py survey."""
    cmd = worker_claim.status_command(timeout_s=15, kill_after_s=2, include_state=False)
    assert "scripts/machine_claim.py status --json" in cmd
    assert "timeout -k 2 15 " in cmd
    assert worker_claim.STATE_MARKER not in cmd
    assert "scripts/machine_state.py" not in cmd


def test_launcher_agent_matches_node_claims() -> None:
    """#1669: worker_claim and node_claims share one launcher identity constant."""
    import node_claims

    assert worker_claim.LAUNCHER_AGENT == node_claims.LAUNCHER_AGENT


def test_refusal_catches_unrecorded_gpu_server_when_lock_is_free() -> None:
    state = {
        "verdict": "BUSY",
        "why": "a resident model server that no record mentions",
        "claims": [
            {
                "source": "ps",
                "what": "vllm",
                "pid": 12345,
                "status": "UNRECORDED",
                "resident_gib": 74.2,
            }
        ],
    }
    out = (
        json.dumps(FREE)
        + f"\n{worker_claim.STATE_MARKER}\n"
        + json.dumps(state, indent=2)
        + "\n"
    )
    why = worker_claim.refusal(HOST, run=FakeSsh(0, out))
    assert why is not None
    assert "unrecorded GPU occupant" in why
    assert "vllm (pid 12345, 74.2 GiB)" in why
    assert "#1572" in why


def recorded_server(gib: float, source: str = "peer-status") -> FakeSsh:
    """A free lock, and a live server that a record already names."""
    claim = {
        "source": source,
        "what": "ollama",
        "pid": 161930,
        "status": "RUNNING",
        "resident_gib": gib,
    }
    state = {"verdict": "BUSY", "why": "ollama (running)", "claims": [claim]}
    return FakeSsh(
        0, f"{json.dumps(FREE)}\n{worker_claim.STATE_MARKER}\n{json.dumps(state)}\n"
    )


def test_a_recorded_daemon_that_loaded_a_model_refuses() -> None:
    """#1732: the peer file named Ollama while it was idle. Its runner's memory
    now counts as the daemon's, so no claim reads UNRECORDED."""
    why = worker_claim.refusal(HOST, run=recorded_server(19.0))
    assert why is not None
    assert "ollama (pid 161930, 19.0 GiB)" in why
    assert "unrecorded" not in why


def test_a_recorded_idle_daemon_does_not_refuse() -> None:
    assert worker_claim.refusal(HOST, run=recorded_server(0.1)) is None


def test_a_running_lock_is_judged_by_the_claim_and_not_here() -> None:
    assert worker_claim.refusal(HOST, run=recorded_server(19.0, "run-lock")) is None


def test_the_resident_bar_is_machine_states() -> None:
    assert worker_claim.RESIDENT_GIB == machine_state.RESIDENT_GIB


def test_refusal_allows_own_claim_when_machine_state_shows_no_unrecorded() -> None:
    what = "two-node vllm vllm (#1572)"
    record = session_claim(worker_claim.LAUNCHER_AGENT, what)
    state = {
        "verdict": "BUSY",
        "why": "session claim",
        "claims": [
            {
                "source": "run-lock",
                "what": what,
                "pid": None,
                "status": "CLAIMED",
            }
        ],
    }
    out = (
        json.dumps(record)
        + f"\n{worker_claim.STATE_MARKER}\n"
        + json.dumps(state, indent=2)
        + "\n"
    )
    assert worker_claim.refusal(HOST, run=FakeSsh(1, out), own_what=what) is None


def test_refusal_fails_closed_when_state_marker_has_bad_json() -> None:
    out = json.dumps(FREE) + f"\n{worker_claim.STATE_MARKER}\nnot-json\n"
    why = worker_claim.refusal(HOST, run=FakeSsh(0, out))
    assert why is not None and "cannot confirm" in why


def test_acquire_and_release_pass_launcher_identity() -> None:
    seen: list[list[str]] = []

    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        seen.append(list(argv))
        return 0, "", ""

    assert (
        worker_claim.acquire(HOST, "two-node vllm m", launcher="vllm", run=run) is None
    )
    assert worker_claim.release(HOST, launcher="vllm", run=run) is None
    assert len(seen) == 2
    assert f"LOCAL_LLM_AGENT={worker_claim.LAUNCHER_AGENT}" in seen[0][-1]
    assert "LOCAL_LLM_MODEL=vllm" in seen[0][-1]
    assert "machine_claim.py acquire --what" in seen[0][-1]
    assert "machine_claim.py release" in seen[1][-1]


def test_keep_on_success_releases_only_when_not_kept() -> None:
    seen: list[list[str]] = []

    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        seen.append(list(argv))
        return 0, "", ""

    with worker_claim.keep_on_success(HOST, launcher="vllm", run=run) as guard:
        guard.keep()
    assert seen == []

    with worker_claim.keep_on_success(HOST, launcher="vllm", run=run):
        pass
    assert len(seen) == 1
    assert "machine_claim.py release" in seen[0][-1]
