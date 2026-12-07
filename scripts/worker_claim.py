"""Read the worker node's claim before a two-node launch, and refuse while held (#1568).

Each Spark keeps its own claim in `~/.local-llm-bench/run-lock.json`. Until
#1568 the head's two-node launchers read none of the worker's. Since #1566
the always-loaded rewrite unit (`local-llm-videogen-rewrite.service`) holds
the worker's claim and about 33 GiB there, so a two-node start could put
rank 1 beside it. Then vLLM refuses on free memory (loud), or the run fits
and shares memory with the idle server: the measurement is tainted, and the
earlyoom margin behind the 2026-09-13 lockups shrinks.

These launchers call `refusal` before they start anything on either node:
`vllm_two_node.py start`, `inkling2_two_node.py start`, `ling31_two_node.py
start` and `prepare --rank 1`, and `tensorfold_native_two_node.py start`.
`tests/test_two_node_gate.py` fails on a `scripts/*_two_node.py` that does
not. A recipe's own `start.sh` (a backend's `recipe_dir`) does not check;
run this script first:

    uv run python scripts/worker_claim.py            # exit 0: the worker is free
    uv run python scripts/worker_claim.py --host H   # another node, by ssh name

It runs `machine_claim.py status --json` on the worker over ssh and reads the
record, not the prose line. The check fails closed: an ssh failure, a
timeout, or an answer it cannot parse or that contradicts itself refuses,
with the cause. Only `free` passes. A `stale` lock refuses too: it usually
means a crashed run whose server may still be resident, and
`preflight.acquire_lock` refuses it anyway.

It reads the worker only. The head needs to be free too (the FastWan unit
holds it); `vllm_two_node.py` and `tensorfold_native_two_node.py` do not
check the head.

"Its own" claim: a launcher that took a claim on the worker passes that
claim's `what` (with a token unique to the launch, as `node_claims.held`
does). No launcher takes one today, so any held claim refuses. A service
claim is never a launcher's own.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import node_claims
import node_image

import logs

logger = logging.getLogger(__name__)

#: `run(argv, timeout)` -> (exit status, stdout, stderr). stdout carries the
#: record; stderr carries uv's and the identity warning's lines. Tests pass a
#: fake, so no test reaches a real node.
Runner = Callable[[Sequence[str], float], tuple[int, str, str]]

#: A `uv run` of a small script. The first one after a pull can take longer.
STATUS_TIMEOUT_S = 60.0
#: A local or remote `git rev-parse` / `rev-list` check (#1632).
REV_TIMEOUT_S = 15.0
#: This checkout's root, used as the reference repo for `--check-rev` (#1632).
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
#: Valid 40-char git commit sha.
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
#: Every state `preflight.lock_state` returns. Any other state refuses.
KNOWN = frozenset({"free", "stale", "held", "ours", "corrupt", "foreign"})
#: Where a refusal sends the reader for a unit's claim and a session claim.
UNIT_DOCS = "scripts/videogen/README.md for the videogen units"
STEP3 = "hardware/agent-opener-prompt.md, step 3"
#: A home path names a user; a refusal prints `~/` instead.
_HOME = re.compile(r"/(?:home|Users)/[^/\s]+")


class Unconfirmed(Exception):
    """The worker's claim could not be read, so it cannot be called free."""


@dataclasses.dataclass(frozen=True)
class WorkerClaim:
    """The worker's claim, as `machine_claim.py status --json` reported it."""

    state: str
    why: str
    busy: bool
    lock: Mapping[str, Any] | None

    def field(self, key: str) -> str:
        value = (self.lock or {}).get(key)
        return str(value) if value else ""


def _run(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"no answer in {timeout:g} s"
    except OSError as exc:
        return 255, "", str(exc)
    return p.returncode, p.stdout, p.stderr


#: The runner `refusal` uses when none is passed. Tests replace it.
runner: Runner = _run


def status_command(timeout_s: int | None = None, kill_after_s: int = 2) -> str:
    """The remote shell line. `FIND_UV` finds uv where ssh's PATH does not.

    `timeout_s` bounds the `uv run` on the node (`timeout -k K N`), for a
    caller that must not wait the whole ssh call on it (the cluster
    heartbeat, #1574).
    """
    bound = "" if timeout_s is None else f"timeout -k {kill_after_s} {timeout_s} "
    return (
        f"{node_claims.FIND_UV}cd {node_claims.REMOTE_REPO} && {bound}"
        '"$UV" run --frozen --no-sync python scripts/machine_claim.py status --json'
    )


def scrub(text: str) -> str:
    """`text` with each `/home/<user>` (or `/Users/<user>`) written as `~`."""
    return _HOME.sub("~", text)


def _record(line: str) -> WorkerClaim | None:
    try:
        got = json.loads(line)
    except ValueError:
        return None
    if not isinstance(got, dict):
        return None
    state, lock, busy = got.get("state"), got.get("lock"), got.get("busy")
    if not isinstance(state, str) or not isinstance(busy, bool):
        return None
    if not (lock is None or isinstance(lock, dict)):
        return None
    return WorkerClaim(state, str(got.get("why") or ""), busy, lock)


def parse(out: str) -> WorkerClaim | None:
    """The last stdout line that is a record, or None if no line is one."""
    for line in reversed(out.splitlines()):
        if line.strip() and (claim := _record(line)) is not None:
            return claim
    return None


def read(host: str = node_image.WORKER_IP, run: Runner | None = None) -> WorkerClaim:
    """The worker's claim. Raises Unconfirmed when it cannot be read or trusted."""
    run = run or runner
    status, out, err = run([*node_claims.SSH, host, status_command()], STATUS_TIMEOUT_S)
    tail = scrub(" ".join(err.strip().splitlines()[-2:])[:300]) or "no message"
    if status == node_image.SSH_FAILED:
        raise Unconfirmed(f"ssh to {host} failed (exit 255): {tail}")
    if status == 124:
        raise Unconfirmed(f"ssh to {host} timed out: {tail}")
    if status == 127:
        raise Unconfirmed(f"uv not found on {host}: {tail}")
    claim = parse(out)
    if claim is None:
        hint = ""
        if "unrecognized arguments: --json" in err:
            hint = (
                "; the worker's checkout predates `machine_claim.py status "
                "--json`: `git pull --ff-only` in ~/git/local-llm on the worker"
            )
        raise Unconfirmed(
            f"machine_claim.py status on {host} gave no record it can read "
            f"(exit {status}): {tail}{hint}"
        )
    # `free` must say not busy and exit 0; anything else contradicts itself.
    if claim.state == "free" and (claim.busy or status != 0):
        raise Unconfirmed(
            f"machine_claim.py status on {host} says free but busy="
            f"{claim.busy} and exit {status}"
        )
    return claim


def refusal(
    host: str = node_image.WORKER_IP,
    *,
    run: Runner | None = None,
    own_what: str | None = None,
) -> str | None:
    """None if the worker is free for a two-node launch, else why not.

    `own_what` is the `what` of a claim this launch took on the worker. That
    claim does not refuse; a service claim always does.
    """
    try:
        claim = read(host, run)
    except Unconfirmed as exc:
        return (
            f"cannot confirm the worker ({host}) is free, so the two-node launch "
            f"refuses (#1568): {exc}"
        )
    if claim.state == "free":
        return None
    what = scrub(claim.field("what")) or "unspecified work"
    service = claim.field("service")
    if service:
        return (
            f"the worker ({host}) is held by the systemd unit {service}: {what} "
            f"(#1568). A two-node run needs it stopped, and the head free too. "
            f"Do not stop it yourself; ask the operator ({STEP3}; {UNIT_DOCS}). "
            f"If the operator says to stop this unit: "
            f"`ssh {host} systemctl --user stop {service}`."
        )
    if claim.state == "foreign":
        return (
            f"the worker's lock ({host}) names another host, so it cannot be "
            f"read as free (#1568). Follow {STEP3}."
        )
    if claim.state == "stale":
        return (
            f"the worker ({host}) has a stale lock for {what} (#1568): its pid "
            "is gone, which usually means a crashed run whose server may still "
            f"be resident. Follow {STEP3}: record what it says, check the "
            "worker's servers, then remove the lock file there."
        )
    if claim.state not in KNOWN:
        return (
            f"the worker's claim is in an unknown state {claim.state!r} "
            f"(#1568): {scrub(claim.why)}"
        )
    if claim.state == "held" and claim.lock and claim.lock.get("session_claim"):
        if own_what is not None and claim.field("what") == own_what:
            return None
        agent = claim.field("agent") or "an unidentified agent"
        return (
            f"the worker ({host}) is held by a session claim of {agent} for "
            f"{what} (#1568). Only that session can release it: on the worker, "
            "with its LOCAL_LLM_AGENT, LOCAL_LLM_MODEL and LOCAL_LLM_EFFORT "
            "set, `uv run python scripts/machine_claim.py release`. If no such "
            f"session is alive, follow {STEP3}."
        )
    return (
        f"the worker ({host}) is held ({claim.state}: {scrub(claim.why)}) "
        f"(#1568). Wait for it, or follow {STEP3}."
    )


def rev_command() -> str:
    """The remote shell line that reads the worker checkout's HEAD sha (#1632)."""
    return f"git -C {node_claims.REMOTE_REPO} rev-parse HEAD"


def _local_git(repo: pathlib.Path, *args: str) -> tuple[int, str, str]:
    return _run(["git", "-C", str(repo), *args], REV_TIMEOUT_S)


def checkout_lag(
    host: str = node_image.WORKER_IP,
    *,
    run: Runner | None = None,
    repo: pathlib.Path | None = None,
    ref: str = "origin/main",
) -> str | None:
    """None if the worker checkout is current with `ref`, else a warning (#1632).

    Read-only on both nodes: reads the worker's `HEAD` sha over ssh and counts
    commits in `<worker_sha>..<ref>` in the head's own git object store. Never
    fetches or pulls on the worker (pulling mid-run would dirty or shift a live
    run). Falls back to `HEAD` when `ref` does not exist locally.
    """
    run = run or runner
    repo_dir = repo if repo is not None else REPO_ROOT
    status, out, err = run([*node_claims.SSH, host, rev_command()], REV_TIMEOUT_S)
    tail = scrub(" ".join(err.strip().splitlines()[-2:])[:300]) or "no message"
    if status != 0:
        return (
            f"cannot read worker ({host}) checkout revision (exit {status}): "
            f"{tail} (#1632)"
        )
    worker_lines = [line.strip() for line in out.splitlines() if line.strip()]
    worker_sha = worker_lines[-1] if worker_lines else ""
    if not _SHA_RE.match(worker_sha):
        return (
            f"worker ({host}) checkout revision was unreadable "
            f"({scrub(worker_sha)[:40]!r}) (#1632)"
        )

    target_ref = ref
    t_rc, t_out, _ = _local_git(
        repo_dir, "rev-parse", "--verify", f"{target_ref}^{{commit}}"
    )
    if t_rc != 0:
        target_ref = "HEAD"
        t_rc, t_out, t_err = _local_git(
            repo_dir, "rev-parse", "--verify", "HEAD^{commit}"
        )
        if t_rc != 0:
            return (
                f"cannot resolve local reference commit in {scrub(str(repo_dir))}: "
                f"{scrub(t_err.strip())[:200]} (#1632)"
            )
    target_sha = t_out.strip()
    if worker_sha == target_sha:
        return None

    c_rc, c_out, _ = _local_git(
        repo_dir, "rev-list", "--count", f"{worker_sha}..{target_sha}"
    )
    if c_rc != 0:
        return (
            f"worker ({host}) checkout is at {worker_sha[:8]}, which is not in "
            f"local history beside {target_ref} ({target_sha[:8]}); fetch and "
            f"check (#1632)"
        )
    behind = int(c_out.strip() or "0")
    if behind == 0:
        return None
    return (
        f"worker ({host}) checkout at {worker_sha[:8]} is {behind} commit(s) "
        f"behind {target_ref} ({target_sha[:8]}); when no run is live: "
        f"`ssh {host} 'git -C {node_claims.REMOTE_REPO} pull --ff-only'` (#1632)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 when the worker is free for a two-node launch, else 1."""
    doc = __doc__ or ""
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    p.add_argument(
        "--host",
        default=node_image.WORKER_IP,
        help="the node to read, by ssh name (default: the worker's fabric address)",
    )
    p.add_argument(
        "--check-rev",
        action="store_true",
        help="also report (and exit 1) if the worker checkout lags behind origin/main (#1632)",
    )
    args = p.parse_args(argv)
    if why := refusal(args.host):
        logger.error("%s", why)
        return 1
    logger.info("worker %s free: no claim is held there", args.host)
    if args.check_rev:
        if lag := checkout_lag(args.host):
            logger.warning("%s", lag)
            return 1
        logger.info("worker %s checkout is current with origin/main", args.host)
    return 0


if __name__ == "__main__":
    logs.configure()
    raise SystemExit(main())
