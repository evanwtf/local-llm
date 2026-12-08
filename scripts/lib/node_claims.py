"""Claim both Sparks for a two-node batch, and refuse without earlyoom. #680

The harness runs on a separate client, inside `client_container.py`. Its run
lock lives in the container and dies with it, so during a remote batch
`machine_state.py` on either Spark read FREE, and the "machine is empty"
preflight looked at the client (#680 findings 5 and 6). Nothing stopped
another session from loading a model onto a node mid-batch.

The fix (operator, 2026-11-07): the client ssh's to each node and takes a
`machine_claim.py` session claim there before the first trial. It holds both
for the whole batch and releases both on every exit path. If either claim
fails, the batch is refused, and a claim already taken is released.

#680 finding 9 (operator, 2026-11-07): earlyoom is the memory guard for
two-node servers. The 14 GiB server floor does not fit recipes that idle at
3 to 4 GiB, and no per-backend floor is set. So a two-node batch refuses to
start unless earlyoom is active on both nodes.

The node names come from `dgx_hosts` (env or the untracked hosts file), never
from the repo (#1153).
"""

from __future__ import annotations

import contextlib
import json
import logging
import shlex
import subprocess
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import agent_identity
import dgx_hosts

logger = logging.getLogger(__name__)

#: `run(argv, timeout)` -> (exit status, stdout and stderr). Tests pass a fake,
#: so no test reaches a real Spark.
Runner = Callable[[Sequence[str], float], tuple[int, str]]

#: BatchMode: a password prompt would hang the batch; fail instead.
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
#: The checkout on each node (hardware/agent-opener-prompt.md, step 4).
REMOTE_REPO = "~/git/local-llm"
#: The run lock on each node (preflight.LOCK_PATH).
REMOTE_LOCK = "~/.local-llm-bench/run-lock.json"
#: Shared agent identity held by two-node launchers from `start` until `stop`
#: (#1572). `held()` upgrades a non-quiet, non-service claim owned by this
#: agent into the batch's `--quiet` claim and restores it on batch exit (#1669).
LAUNCHER_AGENT = "two-node-launcher"
#: Finds uv on the node. A non-interactive ssh shell does not read the login
#: profile, so `~/.local/bin` is not on PATH on either Spark and a bare `uv`
#: is not found (checked 2026-11-07). Exit 127 names the cause; the client's
#: error names the node.
FIND_UV = (
    'UV="$(command -v uv || echo "$HOME/.local/bin/uv")"; '
    '[ -x "$UV" ] || { echo "uv not found: not on PATH and not at '
    '$HOME/.local/bin/uv" >&2; exit 127; }; '
)
#: A claim is a short `uv run`; the first one on a node may sync the venv.
CLAIM_TIMEOUT_S = 120.0
EARLYOOM_TIMEOUT_S = 30.0


class ClaimError(RuntimeError):
    """A node could not be checked or claimed, so the batch must not start."""


def _run(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        p = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 255, str(exc)
    return p.returncode, (p.stdout + p.stderr).strip()


def is_two_node(facts: Mapping[str, Any]) -> bool:
    """Whether the server facts describe a two-node server.

    `server_facts.py --cluster-peer` writes `env.cluster.nodes = 2` (#680
    finding 3). A single-node facts file has no `cluster` key.
    """
    env = facts.get("env")
    cluster = env.get("cluster") if isinstance(env, Mapping) else None
    return isinstance(cluster, Mapping) and cluster.get("nodes") == 2


def nodes(
    env: Mapping[str, str] | None = None, path: Any = None
) -> list[tuple[str, str]]:
    """[(role, host)] for the head and the worker. Raises ClaimError."""
    try:
        return [(role, dgx_hosts.lookup(role, env, path)) for role in dgx_hosts.ROLES]
    except dgx_hosts.HostUnknown as exc:
        raise ClaimError(str(exc)) from exc


def check_earlyoom(
    targets: Sequence[tuple[str, str]], run: Runner | None = None
) -> str | None:
    """None if earlyoom is active on every node, else the refusal."""
    run = run or _run
    down = []
    for role, host in targets:
        status, out = run(
            [*SSH, host, "systemctl is-active earlyoom"], EARLYOOM_TIMEOUT_S
        )
        state = out.splitlines()[-1].strip() if out else ""
        if status != 0 or state != "active":
            down.append(f"{role} ({state or f'ssh exit {status}'})")
    if not down:
        return None
    return (
        f"preflight: earlyoom is not active on the {', '.join(down)}. It is the "
        "only memory guard for a two-node server (#680 finding 9). Start it "
        "with `sudo -E uv run python scripts/setup_earlyoom.py --apply` on "
        "that node, then rerun."
    )


def _launcher_ident(launcher: str) -> str:
    return " ".join(
        f"{var}={shlex.quote(value)}"
        for var, value in (
            (agent_identity.AGENT_VAR, LAUNCHER_AGENT),
            (agent_identity.MODEL_VAR, launcher),
            (agent_identity.EFFORT_VAR, "none"),
        )
    )


def _client_ident() -> str:
    agent, model, effort = agent_identity.identity()
    return " ".join(
        f"{var}={shlex.quote(value)}"
        for var, value in (
            (agent_identity.AGENT_VAR, agent),
            (agent_identity.MODEL_VAR, model),
            (agent_identity.EFFORT_VAR, effort),
        )
    )


def _claim_command(action: str, what: str | None = None, *, quiet: bool = False) -> str:
    """The remote shell command for `machine_claim.py <action>`.

    The identity goes with it: the node has none of the client's environment,
    and `machine_claim.py` refuses an unidentified claim and releases a
    session claim only for the agent that took it.

    `quiet=True` marks the claim as a timed measurement (#1607), so the engine
    host's `conftest.py` refuses to run pytest while the remote batch runs.
    """
    ident = _client_ident()
    quiet_flag = " --quiet" if quiet and action == "acquire" else ""
    tail = f" --what {shlex.quote(what)}" if what is not None else ""
    return (
        f"{FIND_UV}cd {REMOTE_REPO} && {ident} "
        f'"$UV" run python scripts/machine_claim.py {action}{quiet_flag}{tail}'
    )


def _swap_from_launcher_command(
    launcher: str, launcher_what: str, batch_what: str
) -> str:
    """Release a `two-node-launcher` claim and take the batch's `--quiet` claim (#1669).

    Runs in one ssh call so the gap is minimal; if the batch acquire fails,
    re-acquires the launcher claim before returning non-zero.
    """
    l_ident = _launcher_ident(launcher)
    c_ident = _client_ident()
    l_what = shlex.quote(launcher_what)
    b_what = shlex.quote(batch_what)
    return (
        f"{FIND_UV}cd {REMOTE_REPO} && "
        f'{l_ident} "$UV" run --frozen --no-sync python scripts/machine_claim.py release && '
        f'{{ {c_ident} "$UV" run --frozen --no-sync python scripts/machine_claim.py '
        f"acquire --quiet --what {b_what} || "
        f'{{ rc=$?; {l_ident} "$UV" run --frozen --no-sync python scripts/machine_claim.py '
        f"acquire --what {l_what} >/dev/null 2>&1 || true; exit $rc; }}; }}"
    )


def _restore_launcher_command(launcher: str, launcher_what: str) -> str:
    """Release the batch's `--quiet` claim and restore the launcher claim (#1669)."""
    l_ident = _launcher_ident(launcher)
    c_ident = _client_ident()
    l_what = shlex.quote(launcher_what)
    return (
        f"{FIND_UV}cd {REMOTE_REPO} && "
        f'{c_ident} "$UV" run --frozen --no-sync python scripts/machine_claim.py release && '
        f'{l_ident} "$UV" run --frozen --no-sync python scripts/machine_claim.py '
        f"acquire --what {l_what}"
    )


def _read_lock(host: str, run: Runner) -> dict[str, Any] | None:
    status, out = run([*SSH, host, f"cat {REMOTE_LOCK}"], CLAIM_TIMEOUT_S)
    try:
        lock = json.loads(out) if status == 0 else None
    except ValueError:
        return None
    return lock if isinstance(lock, dict) else None


def _launcher_claim(lock: dict[str, Any] | None) -> tuple[str, str] | None:
    """(launcher_model, launcher_what) if `lock` is a handoff-eligible launcher claim."""
    if not isinstance(lock, dict):
        return None
    if not lock.get("session_claim"):
        return None
    if lock.get("agent") != LAUNCHER_AGENT:
        return None
    if lock.get("service") or lock.get("quiet"):
        return None
    launcher = str(lock.get("agent_model") or "two-node")
    what = str(lock.get("what") or "two-node launch (#1572)")
    return launcher, what


def _release(
    role: str,
    host: str,
    run: Runner,
    restore_launcher: tuple[str, str] | None = None,
) -> bool:
    if restore_launcher is not None:
        launcher, launcher_what = restore_launcher
        status, out = run(
            [*SSH, host, _restore_launcher_command(launcher, launcher_what)],
            CLAIM_TIMEOUT_S,
        )
        if status == 0:
            logger.info(
                "released the batch claim on the %s and restored %r",
                role,
                launcher_what,
            )
            return True
        logger.error(
            "could NOT release the batch claim / restore launcher claim on the "
            "%s (exit %d): %s. Check with `uv run python scripts/machine_state.py`",
            role,
            status,
            out,
        )
        return False
    status, out = run([*SSH, host, _claim_command("release")], CLAIM_TIMEOUT_S)
    if status == 0:
        logger.info("released the claim on the %s", role)
        return True
    logger.error(
        "could NOT release the claim on the %s (exit %d): %s. Release it by "
        "hand there: `uv run python scripts/machine_claim.py release`",
        role,
        status,
        out,
    )
    return False


def _reconcile(
    role: str,
    host: str,
    what: str,
    run: Runner,
    restore_launcher: tuple[str, str] | None = None,
) -> None:
    """Release the claim on a node whose acquire ended without an answer.

    An ssh that times out, drops, or is stopped by a signal can end after the
    node wrote the claim. A session claim never expires, so that node would
    read BUSY until someone cleared it by hand. The claim is released only
    when its `what` is this batch's own, token included, so a claim another
    session held before is never touched.
    """
    lock = _read_lock(host, run)
    if isinstance(lock, dict) and lock.get("what") == what:
        _release(role, host, run, restore_launcher=restore_launcher)


@contextlib.contextmanager
def held(
    targets: Sequence[tuple[str, str]], what: str, run: Runner | None = None
) -> Iterator[None]:
    """Hold a session claim on every node for the body of the `with`.

    Raises ClaimError before the body runs when any claim fails, after it
    releases the claims already taken. The release runs on every exit path,
    in reverse order. A signal must reach this as an exception (SIGINT does;
    the caller turns SIGTERM into one), or no `finally` runs.

    When a node is already held by a non-quiet, non-service `two-node-launcher`
    claim (#1572), upgrades it to this batch's `--quiet` claim and restores the
    launcher claim on exit (#1669).
    """
    if not agent_identity.is_identified():
        raise ClaimError(
            "the agent identity is "
            f"{agent_identity.log_label()}, so no node can be claimed. Set "
            f"{agent_identity.AGENT_VAR}, {agent_identity.MODEL_VAR} and "
            f"{agent_identity.EFFORT_VAR} on the client"
        )
    run = run or _run
    # A token unique to this batch, so an uncertain acquire can be told from a
    # claim somebody else already held (_reconcile).
    what = f"{what} [batch {uuid.uuid4().hex[:12]}]"
    taken: list[tuple[str, str, tuple[str, str] | None]] = []
    pending: tuple[str, str, tuple[str, str] | None] | None = None
    try:
        for role, host in targets:
            pending = (role, host, None)
            status, out = run(
                [*SSH, host, _claim_command("acquire", what, quiet=True)],
                CLAIM_TIMEOUT_S,
            )
            prior: tuple[str, str] | None = None
            if status == 1:
                lock = _read_lock(host, run)
                prior = _launcher_claim(lock)
                if prior is not None:
                    launcher, launcher_what = prior
                    pending = (role, host, prior)
                    status, out = run(
                        [
                            *SSH,
                            host,
                            _swap_from_launcher_command(launcher, launcher_what, what),
                        ],
                        CLAIM_TIMEOUT_S,
                    )
                else:
                    # We already read the lock; reconcile once if our batch won
                    # and clear `pending` so `finally` does not read it twice.
                    if isinstance(lock, dict) and lock.get("what") == what:
                        _release(role, host, run)
                    pending = None
            if status != 0:
                raise ClaimError(
                    f"cannot claim the {role} (exit {status}): {out}. The batch "
                    "needs a claim on both nodes (#680)"
                )
            pending = None
            if prior is not None:
                logger.info(
                    "upgraded launcher claim %r on the %s to %r",
                    prior[1],
                    role,
                    what,
                )
            else:
                logger.info("claimed the %s for %r", role, what)
            taken.append((role, host, prior))
        yield
    finally:
        if pending is not None:
            role, host, prior = pending
            _reconcile(role, host, what, run, restore_launcher=prior)
        for role, host, prior in reversed(taken):
            _release(role, host, run, restore_launcher=prior)
