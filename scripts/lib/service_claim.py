"""A machine claim held by a systemd service, and how to recognize one (#1559).

`local-llm-videogen-fastwan.service` keeps a video server loaded for days.
It holds the machine with a session claim (`machine_claim.py acquire
--service UNIT --pid $MAINPID`). The lock's own `pid` is the acquiring CLI,
which exits at once, so every reader that judged the lock by that pid called
it STALE and told the operator to clear it. This module is the one test for
"a service holds the machine": the claim names the unit, the server's pid,
and that pid's start time, and the live process still has that start time.

Such a claim is not an orphan. Never delete its lock file and never stop its
server; only the operator stops the unit.

Standard library only: `dgx_server.py`, the commit hook and `preflight.py`
all read it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import platform
import subprocess
from collections.abc import Mapping

#: Must equal preflight.LOCK_PATH; tests/test_service_claim.py pins it.
#: Read at call time, so the suite's conftest can point it at a temp file.
DEFAULT_LOCK_PATH = pathlib.Path.home() / ".local-llm-bench" / "run-lock.json"
LOCK_PATH = DEFAULT_LOCK_PATH


@dataclasses.dataclass(frozen=True)
class Hold:
    """A live claim held by a systemd service."""

    unit: str
    pid: int
    what: str

    def describe(self) -> str:
        return (
            f"held by service {self.unit}, pid {self.pid} alive "
            f"({self.what}); stop the unit only on the operator's word"
        )


def start_key(pid: int) -> str | None:
    """The process's own start time (`ps -o lstart=`), or None if it is gone.

    The same key `unitctl.start_key` records: a reused pid will not share it.
    """
    if pid <= 0:
        return None
    try:
        proc = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def holder(lock: Mapping[str, object] | None) -> Hold | None:
    """The service that holds `lock`, or None.

    A Hold only when every part checks: a session claim on this host that
    names a unit, a holder pid and its start time, and the live process at
    that pid started at that time. Anything less is not a service claim.
    """
    if not isinstance(lock, Mapping) or not lock.get("session_claim"):
        return None
    unit = lock.get("service")
    pid = lock.get("holder_pid")
    key = lock.get("holder_start")
    if not (isinstance(unit, str) and unit and isinstance(key, str) and key):
        return None
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if lock.get("hostname") != platform.node():
        return None
    if start_key(pid) != key:
        return None
    return Hold(unit, pid, str(lock.get("what") or "unspecified work"))


def read(path: pathlib.Path | None = None) -> dict[str, object] | None:
    """The lock as written, or None when absent or unreadable."""
    try:
        got = json.loads((path or LOCK_PATH).read_text())
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


def held(path: pathlib.Path | None = None) -> Hold | None:
    """The service that holds this machine now, or None."""
    return holder(read(path))


def conflict(
    own_unit: str | None = None, path: pathlib.Path | None = None
) -> str | None:
    """Why a new server must not start here, or None.

    A service claim held by another unit means a server is resident for good
    on this machine; a second one would share its GPU and memory. Ordinary
    session and run-lock claims are not judged here.
    """
    hold = held(path)
    if hold is None or (own_unit is not None and hold.unit == own_unit):
        return None
    return (
        f"the machine is {hold.describe()}. Refusing to start a second server "
        f"beside it. Ask the operator to stop {hold.unit} first."
    )


def own_unit() -> str | None:
    """This process's identity, which a service unit sets to its own name."""
    return os.environ.get("LOCAL_LLM_AGENT") or None
