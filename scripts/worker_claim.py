"""Read the worker node's claim before a two-node launch, and refuse while held (#1568).

Each Spark keeps its own claim in `~/.local-llm-bench/run-lock.json`. The
head's two-node launchers read none of the worker's. Since #1566 the
always-loaded rewrite unit (`local-llm-videogen-rewrite.service`) holds the
worker's claim and about 33 GiB there, so a two-node start could put rank 1
beside it. Then vLLM refuses on free memory (loud), or the run fits and
shares memory with the idle server: the measurement is tainted, and the
earlyoom margin behind the 2026-09-13 lockups shrinks.

So every two-node launcher calls `refusal` before it starts anything on
either node. It runs `machine_claim.py status --json` on the worker over ssh
and reads the record, not the prose line. The check fails closed: an ssh
failure, a timeout, or an answer it cannot parse refuses, with the cause.

"Its own" claim: a launcher that took a claim on the worker passes that
claim's `what` (with a token unique to the launch, as `node_claims.held`
does). No launcher takes one today, so any held claim refuses. A service
claim is never a launcher's own.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import node_claims
import node_image

#: `run(argv, timeout)` -> (exit status, stdout, stderr). stdout carries the
#: record; stderr carries uv's and the identity warning's lines. Tests pass a
#: fake, so no test reaches a real node.
Runner = Callable[[Sequence[str], float], tuple[int, str, str]]

#: A `uv run` of a small script. The first one after a pull can take longer.
STATUS_TIMEOUT_S = 60.0
#: `machine_claim.py status --json` states that do not hold the worker.
#: `stale`: the lock's pid is gone, and `machine_claim.py status` exits 0.
NOT_HELD = frozenset({"free", "stale"})
#: Every state `preflight.lock_state` returns. Any other state refuses.
KNOWN = frozenset({"free", "stale", "held", "ours", "corrupt", "foreign"})
#: Where a refusal sends the reader for a unit's claim and a session claim.
UNIT_DOCS = "scripts/videogen/README.md for the videogen units"
STEP3 = "hardware/agent-opener-prompt.md, step 3"


class Unconfirmed(Exception):
    """The worker's claim could not be read, so it cannot be called free."""


@dataclasses.dataclass(frozen=True)
class WorkerClaim:
    """The worker's claim, as `machine_claim.py status --json` reported it."""

    state: str
    why: str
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


def status_command() -> str:
    """The remote shell line. `FIND_UV` finds uv where ssh's PATH does not."""
    return (
        f"{node_claims.FIND_UV}cd {node_claims.REMOTE_REPO} && "
        '"$UV" run --no-sync python scripts/machine_claim.py status --json'
    )


def parse(out: str) -> WorkerClaim | None:
    """The record on the last non-empty stdout line, or None if malformed."""
    lines = [line for line in out.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        got = json.loads(lines[-1])
    except ValueError:
        return None
    if not isinstance(got, dict):
        return None
    state, lock = got.get("state"), got.get("lock")
    if not isinstance(state, str) or not (lock is None or isinstance(lock, dict)):
        return None
    return WorkerClaim(state, str(got.get("why") or ""), lock)


def read(host: str = node_image.WORKER_IP, run: Runner | None = None) -> WorkerClaim:
    """The worker's claim. Raises Unconfirmed when it cannot be read."""
    run = run or runner
    status, out, err = run([*node_claims.SSH, host, status_command()], STATUS_TIMEOUT_S)
    tail = " ".join(err.strip().splitlines()[-2:])[:300] or "no message"
    if status == node_image.SSH_FAILED:
        raise Unconfirmed(f"ssh to {host} failed (exit 255): {tail}")
    if status == 124:
        raise Unconfirmed(f"ssh to {host} timed out: {tail}")
    if status == 127:
        raise Unconfirmed(f"uv not found on {host}: {tail}")
    claim = parse(out)
    if claim is not None:
        return claim
    hint = ""
    if "unrecognized arguments: --json" in err:
        hint = (
            "; the worker's checkout predates `machine_claim.py status --json`: "
            "`git pull --ff-only` in ~/git/local-llm on the worker"
        )
    raise Unconfirmed(
        f"machine_claim.py status on {host} gave no record it can read "
        f"(exit {status}): {tail}{hint}"
    )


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
    if claim.state in NOT_HELD:
        return None
    what = claim.field("what") or "unspecified work"
    service = claim.field("service")
    if service:
        return (
            f"the worker ({host}) is held by the systemd unit {service}: {what} "
            f"(#1568). A two-node run needs it stopped. Only the operator stops "
            f"a unit ({STEP3}; {UNIT_DOCS}). On the operator's word: "
            f"`ssh {host} systemctl --user stop {service}`, then rerun."
        )
    if claim.state not in KNOWN:
        return (
            f"the worker's claim is in an unknown state {claim.state!r} "
            f"(#1568): {claim.why}"
        )
    if claim.state == "held" and claim.lock and claim.lock.get("session_claim"):
        if own_what is not None and claim.field("what") == own_what:
            return None
        agent = claim.field("agent") or "an unidentified agent"
        return (
            f"the worker ({host}) is held by a session claim of {agent} for "
            f"{what} (#1568). Ask that session to release it "
            "(`uv run python scripts/machine_claim.py release` on the worker); "
            f"if no such session is alive, follow {STEP3}."
        )
    return (
        f"the worker ({host}) is held ({claim.state}: {claim.why}) (#1568). "
        f"Wait for it, or follow {STEP3}."
    )
