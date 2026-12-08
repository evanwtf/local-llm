"""Serve GLM-5.3-Flash on both DGX Sparks with TensorFold's native release binary.

TensorFold 1.1.x ships a native (Zig) binary that serves GLM-5.3-Flash on two
CUDA ranks from an EXL3 checkpoint. Three things about it are easy to get
wrong, and each cost a failed start on 2026-10-24 (#1095):

- **NCCL is not in the archive.** The binary loads `libnccl.so.2` at runtime and
  stops with `NcclUnavailable` when the host has none. The Sparks have no host
  NCCL, so `LD_LIBRARY_PATH` points at a copy taken from the vLLM image
  (`--nccl-dir`).
- **Rank 0 starts first.** Rank 0 hosts the `NCCL_COMM_ID` rendezvous. A rank 1
  started before it exits at once with "rank 0 stopped (NcclUnavailable)". This
  is the reverse of the Python 0.6 engine's order.
- **The defaults are not an agent's.** With no flags the server gives an
  8,192-token context to 8 streams. Pass the serving flags after `--`.

    uv run python scripts/tensorfold_native_two_node.py start \
        --binary ~/tensorfold-native/tensorfold-1.1.3-linux-aarch64/bin/tensorfold-native \
        --nccl-dir ~/tensorfold-native/nccl --model <checkpoint dir> --name glm \
        -- --port 8888 --name GLM-5.3-Flash-EXL3 --context 262144 --parallel 4
    uv run python scripts/tensorfold_native_two_node.py stop --name glm

From v1.3.5 (#1496), ranks are placed with `--tp`, `--rank`, `--master` and
`--master-port` (1.4.0 refuses the older `TF_GLM_WORLD` and `TF_GLM_RANK`
variables). `start` checks `<binary> --version` and keeps the `TF_GLM_*` +
`NCCL_COMM_ID` environment fallback only for releases older than 1.3.5.

From v1.3.8 (#1512), ranks on two hosts prove a shared key first. Each rank
gets `TF_RANK_SECRET_FILE=~/.config/tensorfold/rank.key` on its own host, and
`start` refuses unless that file passes TensorFold's rule on both nodes.

The binary, the NCCL copy and the checkpoint must sit at the same paths on
both nodes. Each rank runs under `timeout`, so a forgotten server stops itself.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import re
import shlex
import stat
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import worker_claim

import logs

logger = logging.getLogger(__name__)

HEAD_IP = "10.0.0.1"
WORKER_IP = "10.0.0.2"
#: Every fabric interface and HCA (see scripts/cluster_allreduce.py).
IFACES = "enp1s0f1np1,enP2p1s0f1np1,enp1s0f0np0,enP2p1s0f0np0"
IB_HCAS = "rocep1s0f1,roceP2p1s0f1,rocep1s0f0,roceP2p1s0f0"
IB_GID_INDEX = 3
COMM_PORT = 29591
#: Seconds rank 1 waits for rank 0 to open the rendezvous.
RANK0_HEAD_START_S = 5
#: Seconds a rank may live before `timeout` stops it.
LIFETIME_S = 14400
#: TensorFold v1.3.8 (ashhart/TensorFold#3041) makes ranks on two hosts prove a
#: shared key before any protocol byte. Without it a rank that reaches another
#: host refuses to start (#1512). The path is relative to each host's home; the
#: operator installs the same key on both nodes.
RANK_SECRET_REL = ".config/tensorfold/rank.key"
RANK_SECRET_ENV = "TF_RANK_SECRET_FILE"
#: TensorFold's rule for the key file (docs/environment.md at v1.3.8).
RANK_SECRET_RULE = (
    "TensorFold needs a regular file (a symlink to one is followed) that only "
    "its owner can read or write (chmod 600) and the rank's user can read, "
    "at least 32 bytes after trailing whitespace is trimmed, and at most 4096 "
    "bytes"
)
#: A metadata check sees the raw size only. TensorFold trims trailing
#: whitespace first, so a padded short key passes here and fails at the rank.
RANK_SECRET_MIN_BYTES = 32
RANK_SECRET_MAX_BYTES = 4096
#: Seconds the key check may take on one host.
KEY_CHECK_TIMEOUT_S = 20
#: First TensorFold release whose CUDA launch accepts --tp/--rank/--master/--master-port (#1496).
FLAGS_SINCE = (1, 3, 5)
_VERSION_RE = re.compile(r"\b(\d+)\.(\d+)\.(\d+)\b")


def parse_version(text: str) -> tuple[int, int, int] | None:
    """Extract major.minor.patch from `<binary> --version` output, or None."""
    m = _VERSION_RE.search(text)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def binary_version(
    binary: str, run: worker_claim.Runner | None = None
) -> tuple[int, int, int] | None:
    """Read `<binary> --version` via `run`; return None if it fails or is unparseable."""
    run = run or runner
    status, out, err = run([binary, "--version"], KEY_CHECK_TIMEOUT_S)
    if status != 0:
        return None
    return parse_version(out or err)


def uses_rank_flags(binary: str, run: worker_claim.Runner | None = None) -> bool:
    """True when `binary` takes --tp/--rank/--master/--master-port (>= 1.3.5 or unknown)."""
    ver = binary_version(binary, run=run)
    if ver is None:
        logger.warning(
            "could not read version from %s --version; using --tp/--rank/--master",
            binary,
        )
        return True
    return ver >= FLAGS_SINCE


def rank_env(
    rank: int, nccl_dir: str, *, use_rank_flags: bool = True
) -> dict[str, str]:
    """The environment one rank needs. Both ranks name rank 0's address.

    A value that starts with `$HOME/` is expanded by the rank host's shell
    (see `_assign`); every other value is literal. Releases older than 1.3.5
    still receive TF_GLM_WORLD, TF_GLM_RANK and NCCL_COMM_ID; 1.3.5+ derive
    them from --tp/--rank/--master/--master-port (and 1.4.0 refuses TF_GLM_*).
    """
    env = {
        "TENSORFOLD_NO_UPDATE_CHECK": "1",
        "HF_HUB_OFFLINE": "1",
        "LD_LIBRARY_PATH": nccl_dir,
        "NCCL_SOCKET_IFNAME": IFACES,
        "NCCL_IB_HCA": IB_HCAS,
        "NCCL_IB_GID_INDEX": str(IB_GID_INDEX),
        RANK_SECRET_ENV: "$HOME/" + RANK_SECRET_REL,
    }
    if not use_rank_flags:
        env["TF_GLM_WORLD"] = "2"
        env["TF_GLM_RANK"] = str(rank)
        env["NCCL_COMM_ID"] = f"{HEAD_IP}:{COMM_PORT}"
    return env


def _assign(key: str, value: str) -> str:
    # "$HOME" stays outside the quotes for the rank host's own sh -c, so each
    # rank gets an absolute path under its own home.
    if value.startswith("$HOME/"):
        return f'{key}="$HOME"/{shlex.quote(value.removeprefix("$HOME/"))}'
    return f"{key}={shlex.quote(value)}"


def rank_command(
    *,
    rank: int,
    binary: str,
    nccl_dir: str,
    model: str,
    serve_args: list[str],
    use_rank_flags: bool = True,
) -> str:
    """The shell line for one rank. Rank 0 listens on every address."""
    env = " ".join(
        _assign(k, v)
        for k, v in rank_env(rank, nccl_dir, use_rank_flags=use_rank_flags).items()
    )
    host = "0.0.0.0" if rank == 0 else "127.0.0.1"
    rank_args = (
        [
            "--tp",
            "2",
            "--rank",
            str(rank),
            "--master",
            HEAD_IP,
            "--master-port",
            str(COMM_PORT),
        ]
        if use_rank_flags
        else []
    )
    argv = [binary, "serve", model, *serve_args, *rank_args, "--host", host]
    return f"{env} timeout {LIFETIME_S} {shlex.join(argv)}"


#: The runner the key check uses (stdin closed, timeout and OSError mapped).
#: Tests replace it.
runner: worker_claim.Runner = worker_claim._run

#: The check's own exit status when the rank's user cannot read the key.
UNREADABLE_EXIT = 3


def rank_secret_check_command() -> str:
    """The shell line that reads the key's metadata on one host, never its bytes.

    `stat -L` follows a symlink, as TensorFold does. It prints the raw mode in
    hex and the size. `test -r` checks access only: a root-owned file passes
    `stat` but the rank cannot open it.
    """
    key = f'"$HOME"/{shlex.quote(RANK_SECRET_REL)}'
    return (
        f'stat -L -c "%f %s" {key} && {{ test -r {key} || '
        f'{{ echo "this host\'s user cannot read it" >&2; exit {UNREADABLE_EXIT}; }}; }}'
    )


def key_problem(status: int, out: str, err: str, *, via_ssh: bool) -> str | None:
    """What is wrong with the key, from the check's result; None when it is good."""
    detail = worker_claim.scrub(err.strip()) or f"exit {status}"
    if status == 124:
        return f"the check timed out ({detail})"
    if status == 255:
        what = "ssh" if via_ssh else "the check"
        return f"{what} failed (exit 255: {detail})"
    if status:
        return f"key file not usable ({detail})"
    try:
        raw_mode, raw_size = out.split()
        mode, size = int(raw_mode, 16), int(raw_size)
    except ValueError:
        return f"unreadable stat output {out.strip()!r}"
    if not stat.S_ISREG(mode):
        return "not a regular file"
    perm = stat.S_IMODE(mode)
    if perm & 0o077 or not perm & stat.S_IRUSR:
        return f"mode {perm:o}"
    if not RANK_SECRET_MIN_BYTES <= size <= RANK_SECRET_MAX_BYTES:
        return f"{size} bytes"
    return None


def rank_secret_refusal(run: worker_claim.Runner | None = None) -> str | None:
    """Check the key on the head and on the worker; the reason to refuse, or None."""
    run = run or runner
    cmd = rank_secret_check_command()
    checks = (
        ("head", ["sh", "-c", cmd]),
        (WORKER_IP, ["ssh", "-n", "-o", "BatchMode=yes", WORKER_IP, cmd]),
    )
    for host, argv in checks:
        result = run(argv, KEY_CHECK_TIMEOUT_S)
        if problem := key_problem(*result, via_ssh=argv[0] == "ssh"):
            return (
                f"~/{RANK_SECRET_REL} on {host}: {problem}. {RANK_SECRET_RULE} (#1512)"
            )
    return None


def pid_file(name: str, rank: int) -> str:
    return f"/tmp/tf-native-{name}-rank{rank}.pid"


def detached(command: str, log: str, pidfile: str) -> str:
    """Run `command` in its own session, record its pid, return at once."""
    return (
        f"setsid nohup sh -c {shlex.quote(command)} > {shlex.quote(log)} 2>&1 "
        f"< /dev/null & echo $! > {shlex.quote(pidfile)}"
    )


def start(args: argparse.Namespace) -> int:
    # #1568: before rank 0 starts here, the worker must be free. A claim there
    # means rank 1 would share its GPU memory.
    if held := worker_claim.refusal(WORKER_IP):
        logger.error("rank 1 refuses: %s", held)
        return 1
    # #1512: both ranks need the shared key; refuse before either starts.
    if bad_key := rank_secret_refusal():
        logger.error("refusing to start: %s", bad_key)
        return 1
    if err := worker_claim.acquire(
        WORKER_IP,
        worker_claim.launch_what("tensorfold-native", args.name),
        launcher="tensorfold-native",
    ):
        logger.error("rank 1 refuses: %s", err)
        return 1
    with worker_claim.keep_on_success(WORKER_IP, launcher="tensorfold-native") as guard:
        common = {
            "binary": args.binary,
            "nccl_dir": args.nccl_dir,
            "model": args.model,
            "serve_args": args.serve_args,
            "use_rank_flags": uses_rank_flags(args.binary),
        }
        head = detached(
            rank_command(rank=0, **common), args.log_dir + f"/{args.name}-rank0.log",
            pid_file(args.name, 0),
        )  # fmt: skip
        logger.info("rank 0 (head, first): %s", head)
        subprocess.run(["bash", "-c", head], check=True)
        time.sleep(RANK0_HEAD_START_S)
        # A relative path: ssh starts in the worker's home, and a quoted ~ would
        # not expand.
        worker = detached(
            rank_command(rank=1, **common), f"{args.name}-rank1.log",
            pid_file(args.name, 1),
        )  # fmt: skip
        logger.info("rank 1 (worker): %s", worker)
        subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", WORKER_IP, worker], check=True
        )
        logger.info("started %s on both ranks; rank 0 serves HTTP", args.name)
        guard.keep()
    return 0


def stop_command(pidfile: str) -> str:
    """Signal every process group in the recorded session, then wait for it.

    The pid file holds the session leader. GNU `timeout` moves itself and the
    server into a group of their own, so signalling the leader's group alone
    missed the server on 2026-10-24 and left it holding the GPU. The pid file
    stays until the session is empty, so a miss stays visible.
    """
    pf = shlex.quote(pidfile)
    return (
        f"[ -f {pf} ] || exit 0; sid=$(cat {pf}); "
        "for g in $(ps -o pgid= --sid $sid | sort -u); do kill -TERM -- -$g; done; "
        'for i in $(seq 1 30); do [ -z "$(ps -o pid= --sid $sid)" ] && break; '
        "sleep 1; done; "
        f'if [ -z "$(ps -o pid= --sid $sid)" ]; then rm -f {pf}; '
        'else echo "session $sid still running" >&2; exit 1; fi'
    )


def stop(args: argparse.Namespace) -> int:
    status = 0
    for host, rank in (("localhost", 0), (WORKER_IP, 1)):
        cmd = stop_command(pid_file(args.name, rank))
        r = subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", host, cmd], check=False)
        if r.returncode:
            logger.error("%s rank %d on %s did not stop", args.name, rank, host)
            status = 1
        else:
            logger.info("stopped %s rank %d on %s", args.name, rank, host)
    worker_claim.release(WORKER_IP, launcher="tensorfold-native")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_start = sub.add_parser("start", help="start rank 0 here, then rank 1")
    p_start.add_argument("--binary", required=True)
    p_start.add_argument("--nccl-dir", required=True)
    p_start.add_argument("--model", required=True)
    p_start.add_argument("--name", required=True)
    p_start.add_argument("--log-dir", default=str(pathlib.Path.home() / "bench-logs"))
    p_start.add_argument("serve_args", nargs=argparse.REMAINDER)
    p_stop = sub.add_parser("stop", help="stop both ranks by recorded pid")
    p_stop.add_argument("--name", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "start":
        if args.serve_args[:1] == ["--"]:
            args.serve_args = args.serve_args[1:]
        return start(args)
    return stop(args)


if __name__ == "__main__":
    logs.configure()
    sys.exit(main())
