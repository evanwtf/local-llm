from __future__ import annotations

import os
import pathlib
import shlex
import subprocess
import sys
from collections.abc import Sequence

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

    def no_node(argv: object, timeout: float) -> tuple[int, str, str]:
        raise AssertionError(f"a test reached a node for the key check: {argv}")

    monkeypatch.setattr(t, "runner", no_node)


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


# --- #1512: TensorFold v1.3.8 ranks on two hosts prove a shared key ----------
#
# The fake runner runs the real preflight shell line with sh, against a fake
# home under tmp_path. No test reaches a node over ssh, and no test reads a
# key's contents: the files below hold filler bytes.


#: GNU `stat -c` and `timeout`: macOS has neither in this form.
gnu_shell = pytest.mark.skipif(
    sys.platform == "darwin", reason="GNU stat -c and timeout"
)


def _home_with_key(tmp_path: pathlib.Path, size: int = 48, mode: int = 0o600) -> str:
    key = tmp_path / t.RANK_SECRET_REL
    key.parent.mkdir(parents=True)
    key.write_bytes(b"x" * size)
    key.chmod(mode)
    return str(tmp_path)


def _local_runner(
    homes: dict[str, str], seen: list[list[str]] | None = None
) -> t.worker_claim.Runner:
    """Run the host's shell line locally with HOME set to that host's fake home."""
    real_run = subprocess.run  # bound now: a test may patch subprocess.run later

    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if seen is not None:
            seen.append(list(argv))
        host = argv[-2] if argv[0] == "ssh" else "head"
        r = real_run(
            ["sh", "-c", argv[-1]],
            capture_output=True,
            text=True,
            env={"HOME": homes[host], "PATH": os.environ["PATH"]},
            check=False,
        )
        return r.returncode, r.stdout, r.stderr

    return run


@gnu_shell
def test_preflight_refuses_a_missing_key(tmp_path: pathlib.Path) -> None:
    home = str(tmp_path)
    why = t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home}))
    assert why is not None
    assert t.RANK_SECRET_REL in why
    assert "head" in why
    assert "No such file" in why


@gnu_shell
def test_preflight_refuses_a_key_that_others_can_read(tmp_path: pathlib.Path) -> None:
    home = _home_with_key(tmp_path, mode=0o640)
    why = t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home}))
    assert why is not None
    assert "640" in why
    assert "600" in why  # names the rule


@gnu_shell
def test_preflight_refuses_a_key_shorter_than_32_bytes(tmp_path: pathlib.Path) -> None:
    home = _home_with_key(tmp_path, size=31)
    why = t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home}))
    assert why is not None
    assert "31 bytes" in why


@gnu_shell
def test_preflight_refuses_a_key_longer_than_4096_bytes(tmp_path: pathlib.Path) -> None:
    home = _home_with_key(tmp_path, size=4097)
    why = t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home}))
    assert why is not None
    assert "4097 bytes" in why


@gnu_shell
def test_preflight_refuses_a_key_that_is_not_a_regular_file(
    tmp_path: pathlib.Path,
) -> None:
    key = tmp_path / t.RANK_SECRET_REL
    key.mkdir(parents=True, mode=0o700)
    home = str(tmp_path)
    why = t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home}))
    assert why is not None
    assert "not a regular file" in why


@gnu_shell
def test_preflight_refuses_when_only_the_worker_key_is_bad(
    tmp_path: pathlib.Path,
) -> None:
    good = _home_with_key(tmp_path / "head")
    (tmp_path / "worker").mkdir()
    seen: list[list[str]] = []
    run = _local_runner({"head": good, t.WORKER_IP: str(tmp_path / "worker")}, seen)
    why = t.rank_secret_refusal(run)
    assert why is not None
    assert t.WORKER_IP in why
    # The worker check goes over the launcher's own ssh path.
    assert seen[1][:4] == ["ssh", "-n", "-o", "BatchMode=yes"]


@gnu_shell
@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any file")
def test_preflight_refuses_a_key_the_rank_user_cannot_read(
    tmp_path: pathlib.Path,
) -> None:
    # Stands in for a root-owned mode-600 file: stat passes, open fails.
    home = _home_with_key(tmp_path, mode=0o200)
    why = t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home}))
    assert why is not None
    assert "cannot read it" in why


def test_a_refusal_prints_no_home_path() -> None:
    # A home path names a user; stat's error carries the full path.
    err = "stat: cannot statx '/Users/someone/.config/tensorfold/rank.key': No such"
    why = str(t.key_problem(1, "", err, via_ssh=False))
    assert "someone" not in why
    assert "~/.config/tensorfold/rank.key" in why


def test_preflight_says_when_ssh_or_the_timeout_failed() -> None:
    def run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        if argv[0] != "ssh":
            return 0, "8180 48\n", ""
        return 255, "", "ssh: connect to host: No route"

    why = t.rank_secret_refusal(run)
    assert why is not None and "ssh failed (exit 255" in why
    assert t.key_problem(124, "", "no answer in 20 s", via_ssh=True) is not None
    assert "timed out" in str(t.key_problem(124, "", "x", via_ssh=True))


@gnu_shell
def test_preflight_follows_a_symlink_to_a_good_key(tmp_path: pathlib.Path) -> None:
    real = tmp_path / "store" / "k"
    real.parent.mkdir()
    real.write_bytes(b"x" * 48)
    real.chmod(0o600)
    link = tmp_path / "home" / t.RANK_SECRET_REL
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    home = str(tmp_path / "home")
    assert (
        t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home})) is None
    )


@gnu_shell
def test_preflight_passes_a_good_key_on_both_hosts(tmp_path: pathlib.Path) -> None:
    home = _home_with_key(tmp_path)
    assert (
        t.rank_secret_refusal(_local_runner({"head": home, t.WORKER_IP: home})) is None
    )


def test_preflight_never_reads_the_key_contents() -> None:
    # Metadata only: the shell line runs stat, never cat, head, od or a hash.
    cmd = t.rank_secret_check_command()
    assert shlex.split(cmd.replace('"$HOME"/', "HOME/"))[:2] == ["stat", "-L"]
    assert "test -r" in cmd  # an access check, not an open
    for word in ("cat ", "head ", "od ", "sum", "xxd", "base64", "<"):
        assert word not in cmd


@gnu_shell
def test_start_refuses_a_bad_key_and_touches_no_node(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    home = str(tmp_path)  # no key at all
    monkeypatch.setattr(t, "runner", _local_runner({"head": home, t.WORKER_IP: home}))
    ran: list[object] = []
    monkeypatch.setattr(t.subprocess, "run", lambda *a, **kw: ran.append(a))
    monkeypatch.setattr(t.time, "sleep", lambda s: None)
    argv = ["start", "--binary", "/b", "--nccl-dir", "/n", "--model", "/m"]
    assert t.main([*argv, "--name", "glm"]) == 1
    assert ran == []


def test_both_ranks_name_the_key_file() -> None:
    for rank in (0, 1):
        assert _env(_cmd(rank))[t.RANK_SECRET_ENV] == "$HOME/" + t.RANK_SECRET_REL


@gnu_shell
def test_the_key_path_expands_to_the_rank_hosts_own_home(
    tmp_path: pathlib.Path,
) -> None:
    # Model the worker: ssh hands the line to the remote shell, which runs
    # `sh -c '<rank command>'` (detached). The inner sh must expand $HOME on
    # that host, and the value must be absolute.
    out = tmp_path / "seen"
    fake = tmp_path / "tf"
    fake.write_text(f'#!/bin/sh\nprintf %s "$TF_RANK_SECRET_FILE" > {out}\n')
    fake.chmod(0o755)
    line = t.rank_command(
        rank=1, binary=str(fake), nccl_dir="/n", model="/m", serve_args=[]
    )
    worker_home = tmp_path / "worker-home"
    subprocess.run(
        ["sh", "-c", f"sh -c {shlex.quote(line)}"],
        env={"HOME": str(worker_home), "PATH": os.environ["PATH"]},
        check=True,
    )
    seen = out.read_text()
    assert seen == f"{worker_home}/{t.RANK_SECRET_REL}"
    assert seen.startswith("/")
