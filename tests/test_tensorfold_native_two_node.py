from __future__ import annotations

import pathlib
import shlex
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))

import tensorfold_native_two_node as t

ARGS = ["--port", "8888", "--context", "262144"]


def _cmd(rank: int) -> list[str]:
    return shlex.split(
        t.rank_command(
            rank=rank, binary="/b/tf", nccl_dir="/n", model="/m", serve_args=ARGS
        )
    )


def _env(words: list[str]) -> dict[str, str]:
    return dict(w.split("=", 1) for w in words[: words.index("timeout")])


def test_both_ranks_rendezvous_at_rank_zero_on_the_fabric() -> None:
    for rank in (0, 1):
        env = _env(_cmd(rank))
        assert env["NCCL_COMM_ID"] == "10.0.0.1:29591"
        assert env["TF_GLM_WORLD"] == "2"
        assert env["TF_GLM_RANK"] == str(rank)


def test_nccl_is_found_through_the_copied_library_dir() -> None:
    # The archive carries no libnccl; without this the binary stops with
    # NcclUnavailable (2026-10-24).
    assert _env(_cmd(0))["LD_LIBRARY_PATH"] == "/n"


def test_nccl_is_pinned_to_all_four_fabric_paths() -> None:
    env = _env(_cmd(1))
    assert env["NCCL_SOCKET_IFNAME"].count(",") == 3
    assert env["NCCL_IB_HCA"].count(",") == 3


def test_both_ranks_get_the_same_serve_arguments_and_only_rank_zero_listens_wide() -> (
    None
):
    def serve(words: list[str]) -> list[str]:
        return words[words.index("serve") : words.index("--host")]

    assert serve(_cmd(0)) == serve(_cmd(1)) == ["serve", "/m", *ARGS]
    assert _cmd(0)[-1] == "0.0.0.0"
    assert _cmd(1)[-1] == "127.0.0.1"


def test_every_rank_has_a_lifetime() -> None:
    words = _cmd(0)
    assert words[words.index("timeout") + 1] == str(t.LIFETIME_S)


def test_detached_records_the_pid_and_returns() -> None:
    line = t.detached("echo hi", "/tmp/x.log", "/tmp/x.pid")
    assert line.startswith("setsid nohup sh -c ")
    assert line.endswith("echo $! > /tmp/x.pid")


def test_stop_signals_every_group_in_the_session_not_only_the_leader() -> None:
    # timeout runs the server in its own process group; signalling the
    # leader's group alone left the server running (2026-10-24).
    cmd = t.stop_command("/tmp/x.pid")
    assert "ps -o pgid= --sid $sid" in cmd
    assert "kill -TERM -- -$g" in cmd


def test_stop_keeps_the_pid_file_while_the_session_lives() -> None:
    cmd = t.stop_command("/tmp/x.pid")
    assert cmd.index("rm -f /tmp/x.pid") > cmd.index(
        '[ -z "$(ps -o pid= --sid $sid)" ]; then'
    )
    assert "exit 1" in cmd


# --- #1568: the worker's claim is read before anything starts ----------------

_FREE = '{"busy": false, "lock": null, "state": "free", "why": "no lock held"}\n'
_HELD = (
    '{"busy": true, "lock": {"service": "local-llm-videogen-rewrite.service", '
    '"session_claim": true, "what": "prompt-rewrite LLM (#1566)"}, '
    '"state": "held", "why": "held by service"}\n'
)


@pytest.fixture(autouse=True)
def _worker_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches the worker over ssh; it reads free unless a test says not."""
    monkeypatch.setattr(t.worker_claim, "runner", lambda argv, timeout: (0, _FREE, ""))


def _worker_held(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(argv: list[str], timeout: float) -> tuple[int, str, str]:
        calls.append(list(argv))
        return 1, _HELD, ""

    monkeypatch.setattr(t.worker_claim, "runner", run)
    return calls


def test_start_refuses_while_the_worker_is_claimed_and_touches_no_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[object] = []
    monkeypatch.setattr(t.subprocess, "run", lambda *a, **kw: ran.append(a))
    monkeypatch.setattr(t.time, "sleep", lambda s: None)
    checked = _worker_held(monkeypatch)
    argv = ["start", "--binary", "/b", "--nccl-dir", "/n", "--model", "/m"]
    assert t.main([*argv, "--name", "glm"]) == 1
    assert ran == []
    assert checked[0][-2] == t.WORKER_IP
