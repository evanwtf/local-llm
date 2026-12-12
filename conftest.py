"""Refuse to run the suite while a benchmark holds the machine.

Three paired comparisons were voided on 2026-09-06 for one reason: a test
suite ran on the same machine as a measurement, landing on some arms and not
others. Asymmetric load inside a paired comparison cannot be separated from
the effect afterwards, so the run is lost.

- `f309990` run 2: a peer's pytest suite across arm A and not arm B.
- `knob-gathered-heads` run 2: my own single test file inside one arm.
- `main-vs-pr952` run 1: a peer's full suite across three of six arms.

Every one of those was preceded by a clear instruction not to run CPU work,
and every one happened anyway. Three instances from two different agents is a
mechanism problem, not an attention problem. The run lock already records that
the machine is claimed; nothing consulted it before running tests.

Now the suite consults it. `preflight.py` writes the lock when a benchmark
starts and removes it when the benchmark ends, so this needs no discipline
from anyone: while a measurement is on the machine, `pytest` refuses to start
and says what is running.

Set `LOCAL_LLM_ALLOW_TESTS_DURING_RUN=1` to override. There are honest reasons
to -- debugging the harness while a long batch runs, and accepting that the
batch is then not publishable -- so the escape hatch exists and is loud rather
than absent. It is not a way to save time on a run you intend to quote.

CI is unaffected: no benchmark runs there, so no lock file exists, so the check
passes without doing anything.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import socket
import sys
import time

import pytest

#: Where `preflight.py` keeps the machine claim.
#:
#: Duplicated from `preflight.LOCK_PATH` rather than imported: importing
#: preflight needs `benchmarks/agent` on `sys.path`, and a root conftest that
#: reorders `sys.path` before every other conftest is a worse problem than a
#: repeated constant. `tests/test_machine_busy_guard.py` asserts the two are
#: equal, so the duplication cannot drift -- the same treatment a version
#: number in two files gets.
#:
#: The path itself is the part that must not drift. It was derived from
#: `__file__` once, so a run launched from a worktree took a different lock
#: file from one launched in the main checkout: two agents, two locks, both
#: reporting the machine free.
LOCK_PATH = pathlib.Path.home() / ".local-llm-bench" / "run-lock.json"

OVERRIDE_ENV = "LOCAL_LLM_ALLOW_TESTS_DURING_RUN"


def _service_claim_module():
    """Load `scripts/lib/service_claim.py` without touching `sys.path`.

    Shared by `machine_claim` (for `start_key`, #1607) and
    `_isolate_service_claim` (#1559). Loaded by file path and registered under
    its import name so `scripts/lib` never shadows other modules on `sys.path`.
    """
    module = sys.modules.get("service_claim")
    if module is None:
        path = pathlib.Path(__file__).parent / "scripts" / "lib" / "service_claim.py"
        spec = importlib.util.spec_from_file_location("service_claim", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["service_claim"] = module
        spec.loader.exec_module(module)
    return module


def _start_key(pid: int) -> str | None:
    """The process's start time (`ps -o lstart=`), or None if it is gone."""
    return _service_claim_module().start_key(pid)


def _pid_alive(pid: int) -> bool:
    """Whether a pid exists. Signal 0 checks without delivering anything."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Alive and owned by somebody else. Still alive, which is the question.
        return True
    except (OverflowError, ValueError):
        return False
    return True


def machine_claim(
    path: pathlib.Path = LOCK_PATH, hostname: str | None = None
) -> dict[str, object] | None:
    """The live claim on THIS machine, or None.

    None covers every reason the lock does not block us: no file, unreadable,
    another host's claim, or a holder that has exited. A stale lock is not a
    reason to refuse -- the benchmark that wrote it is gone, and refusing on it
    would make a crashed run block testing until someone cleaned up by hand.
    """
    host = hostname if hostname is not None else socket.gethostname()
    try:
        lock = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(lock, dict):
        return None
    if lock.get("hostname") != host:
        return None
    if lock.get("session_claim"):
        # A plain session claim (#275) records only the exited CLI's `pid`,
        # which can be reused days later, so it must never block on `pid`.
        # Two kinds of session claim DO guard a live measurement (#1607):
        # 1. A claim bound to a live process via `holder_pid` + `holder_start`
        #    (`machine_claim.py acquire --pid N [--service UNIT]`), confirmed
        #    by matching the process's start time so a reused pid never blocks.
        # 2. A `quiet` session claim with no `holder_pid`, taken by a remote
        #    client for a timed batch (`node_claims.py`, #680 / #1607), where
        #    no local engine pid is known and `quiet` explicitly forbids
        #    CPU-heavy work on this host.
        holder_pid = lock.get("holder_pid")
        holder_start = lock.get("holder_start")
        if holder_pid is not None:
            if (
                isinstance(holder_pid, int)
                and not isinstance(holder_pid, bool)
                and holder_pid > 0
                and isinstance(holder_start, str)
                and holder_start
                and _start_key(holder_pid) == holder_start
            ):
                return lock
            return None
        if lock.get("quiet") is True:
            return lock
        return None
    pid = lock.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or not _pid_alive(pid):
        return None
    return lock


def refusal_message(lock: dict[str, object]) -> str:
    """Say what is running, since when, and how to proceed anyway."""
    lines = [
        "REFUSING to run tests: a measurement holds this machine.",
        f"  what:    {lock.get('what', 'unspecified work')}",
    ]
    if lock.get("service"):
        lines.append(f"  service: {lock['service']}")
    holder_pid = lock.get("holder_pid")
    if holder_pid is not None:
        lines.append(f"  pid:     {holder_pid}")
    elif lock.get("session_claim"):
        lines.append(f"  agent:   {lock.get('agent', 'unidentified')}")
    else:
        lines.append(f"  pid:     {lock.get('pid')}")
    lines.extend(
        [
            f"  started: {lock.get('started', 'unknown')}",
            f"  lock:    {LOCK_PATH}",
            (
                "A test suite inside a paired comparison lands on some arms and not "
                "others, and that cannot be separated from the effect afterwards. "
                "Three runs were voided this way on 2026-09-06."
            ),
            (
                f"Wait for the run, or set {OVERRIDE_ENV}=1 and accept that anything "
                "measured while it runs is not publishable."
            ),
        ]
    )
    return "\n".join(lines)


def pytest_sessionstart(session: pytest.Session) -> None:
    if os.environ.get(OVERRIDE_ENV):
        return
    lock = machine_claim()
    if lock is not None:
        raise pytest.UsageError(refusal_message(lock))


#: Seconds between re-reads of the claim once the session is running (#189).
#:
#: The session-start check alone let a suite that started on a free machine run
#: to completion after a benchmark claimed it. Re-reading before every test
#: stops the suite within seconds of the claim. The throttle keeps a free
#: machine's cost at one small file read per interval, not one per test.
RECHECK_INTERVAL_S = 5.0

_clock = time.monotonic
_last_recheck: float | None = None


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Stop the session if a benchmark claimed the machine since it started.

    `pytest.exit`, not a skip: a suite that skips its remaining tests reports
    green-ish, and nobody acts on that.
    """
    global _last_recheck
    if os.environ.get(OVERRIDE_ENV):
        return
    now = _clock()
    if _last_recheck is not None and now - _last_recheck < RECHECK_INTERVAL_S:
        return
    _last_recheck = now
    lock = machine_claim()
    if lock is not None:
        pytest.exit(refusal_message(lock), returncode=2)


#: Set to 1 in CI (#223). A skip whose reason is not in EXPECTED_SKIPS then
#: fails the run. Off by default: a developer machine skips a different set.
STRICT_SKIPS_ENV = "LOCAL_LLM_STRICT_SKIPS"

#: The skips the Linux CI runner is expected to print, as full-match patterns.
#: Taken from the first -rs run (#417, 2026-09-15): 37 skips, 15 reasons. A new
#: reason fails CI until someone adds it here on purpose -- a guard that goes
#: quiet must say so, not blend into a count.
EXPECTED_SKIPS = (
    (
        r"no measured trials for this machine at .+/results\.jsonl; these tests "
        r"read measured data and there is none here \(a dry-run-only ledger does "
        r"not count\)"
    ),
    r"one client version measured everything; nothing to caveat",
    r"results\.jsonl not present",
    r".+/git/(gmail-archive|monitor) not checked out",
    r"script task: nothing is excised from a repo",
    r"script task: the prompt names no repository file",
    # #714: a replay task reverts whole files, so the excision check does not
    # apply; test_a_replay_task_reverts_what_its_commit_touched covers it.
    r"replay task: nothing is excised from a repo",
    r"IOKit thermal sensors are macOS-only; there is no Linux equivalent to read",
    r"nvidia-smi is not installed; there is no GPU thermal source to read",
    r"gmail-archive at the pinned commit, and uv",
    r"no ledger for this machine",
    r"no ds4 checkout at ~/git/ds4-main",
    r"no ds4 tree here",
    r"no ds4 tree checked out",
    r"this machine \(.+\) is not one we manage",
    # #46: the Linux CI runner has no Swift toolchain; the Mac runs this test.
    r"needs a swift toolchain",
    # #780: the home allow-list is a sandbox-exec profile; Linux has bwrap.
    r"needs sandbox-exec \(macOS\)",
    # #968: the tool self-test runs the pinned client image; CI builds none.
    r"docker or local-llm-client:\S+ is not available here",
    # #1450: the idle-floor evidence test reads Prometheus through gcx on the
    # DGX; the CI runner has neither gcx nor the host names.
    r"needs gcx and the DGX host names",
    # #477: the real-bwrap confinement tests. The CI runner has no bwrap and
    # restricts unprivileged user namespaces
    # (kernel.apparmor_restrict_unprivileged_userns=1). The DGX head runs them.
    r"needs a bwrap that can make namespaces",
    # #1562: the real T5 token count runs the vLLM-Omni venv's tokenizer on the
    # FastWan model; only the DGX head that serves FastWan has both.
    (
        r"needs the vLLM-Omni 0\.32\.0 venv and the FastWan model; only the head "
        r"that serves FastWan has them \(CI does not\)"
    ),
    # #1566: the rewrite unit's ExecStart is also checked by systemd's own
    # parser. A runner without systemd keeps the Python split check, which
    # always runs.
    r"needs systemd-analyze to parse the unit with systemd's own parser",
    # #1599: the Gym export test builds a real starting tree from the synced
    # sandbox clone; CI does not run scripts/sync_sandbox_targets.py.
    r".+/sandbox/gmail-archive not synced \(scripts/sync_sandbox_targets\.py\)",
)


def strict_skips_enabled() -> bool:
    return os.environ.get(STRICT_SKIPS_ENV) == "1"


def unexpected_skips(reasons: list[str]) -> list[str]:
    """The reasons that match no EXPECTED_SKIPS pattern, in order."""
    out = []
    for reason in reasons:
        text = reason.removeprefix("Skipped: ")
        if not any(re.fullmatch(pattern, text) for pattern in EXPECTED_SKIPS):
            out.append(reason)
    return out


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the session on an unexpected skip when STRICT_SKIPS_ENV is 1."""
    if not strict_skips_enabled():
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None:
        return
    reasons = []
    for report in reporter.stats.get("skipped", []):
        longrepr = report.longrepr
        if isinstance(longrepr, tuple) and len(longrepr) == 3:
            reasons.append(str(longrepr[2]))
    unexpected = unexpected_skips(reasons)
    if not unexpected:
        return
    reporter.write_line(
        f"UNEXPECTED SKIPS ({len(unexpected)}): add a reason to EXPECTED_SKIPS in "
        "conftest.py only if the skip is expected on this runner (#223)",
        red=True,
    )
    for reason in unexpected:
        reporter.write_line(f"  {reason}", red=True)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True, scope="session")
def _per_session_tmpdir(tmp_path_factory):
    """Each pytest session gets its own TMPDIR, inside its own base temp (#1303).

    On 2026-10-28 several agents ran the suite at once on one host. Every
    session shared `$TMPDIR/agent-bench/trial-tmp`, where `run.agent_env`
    deletes and recreates a trial's directory by worktree name. One session's
    `rmtree` raced another's `mkdir`, and a test that passes alone failed with
    `FileExistsError`.

    `run.TRIAL_TMP_ROOT` is bound at import, and collection imports `run`
    before any fixture runs. So this sets the environment for child processes,
    clears `tempfile`'s cached answer for in-process callers, and rebinds the
    constant if `run` is already loaded. `tests/test_session_tmpdir.py` pins
    all three.
    """
    import sys
    import tempfile

    private = tmp_path_factory.mktemp("session-tmp")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TMPDIR", str(private))
        mp.setattr(tempfile, "tempdir", None)
        run_module = sys.modules.get("run")
        if run_module is not None and hasattr(run_module, "TRIAL_TMP_ROOT"):
            mp.setattr(
                run_module,
                "TRIAL_TMP_ROOT",
                pathlib.Path(os.path.realpath(private)) / "agent-bench" / "trial-tmp",
            )
        yield private


@pytest.fixture(autouse=True)
def _metal_drivers_run_anywhere(monkeypatch):
    """The Metal drivers refuse off macOS (#325); the suite fakes every engine.

    CI runs on Linux, and dozens of tests call a driver's `main`. The env var,
    not a patched `sys.platform`, so a driver run as a subprocess inherits it.
    """
    monkeypatch.setenv("LOCAL_LLM_ANY_PLATFORM", "1")


@pytest.fixture(autouse=True)
def _isolate_unit_records(tmp_path, monkeypatch):
    """No test writes a unit record into the real machine's state.

    `unitctl.STATE_DIR` is read from the environment at IMPORT time, so the
    obvious isolation -- `monkeypatch.setenv("LOCAL_LLM_UNIT_DIR", tmp)` -- is
    a silent no-op: the module constant is already bound, and the port writes
    its record to `~/.local-llm-bench/units` on the real machine. A peer
    session hit this on 2026-09-09 while writing the #235 retirement
    differentials, wrote it down in a commit message, and warned me.

    A commit message is discipline. This file's own header makes the argument
    against relying on that: three voided runs were "a mechanism problem, not
    an attention problem". So the mechanism goes here, where it costs nobody
    anything to remember.

    `syspath_prepend` and the import happen at FIXTURE time rather than at
    conftest import, so this does not reorder `sys.path` ahead of every other
    conftest -- which is the reason `LOCK_PATH` above is duplicated instead of
    imported.
    """
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parent / "scripts"))
    import unitctl

    monkeypatch.setattr(unitctl, "STATE_DIR", tmp_path / "units")


@pytest.fixture(autouse=True)
def _isolate_service_claim(tmp_path, monkeypatch):
    """No test sees the real machine's service claim (#1559).

    `dgx_server.py start`, `serve.py --start` and `make_clip.py` refuse or
    proceed on the always-loaded FastWan unit's claim. Read from the real
    lock, the suite would pass on a quiet machine and fail on the head while
    the unit runs. The module reads `LOCK_PATH` at call time, so pointing it
    at a temp file here is enough. It is loaded by file path and registered
    under its import name, so `sys.path` is not reordered (scripts/lib holds
    names such as `batch` that would shadow others).
    """
    module = _service_claim_module()
    monkeypatch.setattr(module, "LOCK_PATH", tmp_path / "service-claim.json")


#: Modules whose tests are repo-CONTRACT guards: they fail when a convention
#: has drifted, not when behaviour is wrong. Those are the ones worth blocking
#: a push on -- they are the failures a reviewer cannot see and CI catches
#: minutes later, after the branch is already pushed.
#:
#: The list is modules, not individual tests, and conftest applies the marker.
#: Writing `@pytest.mark.fast` on a test by hand would rot: the next guard
#: added to one of these files would silently miss the gate.
#:
#: A member must be HERMETIC. benchmarks/agent/test_task_definitions.py was
#: in this list for one commit and the gate rejected its own push: that
#: module reads ~/git/gmail-archive and asserts each task's target file is
#: excisable, so it fails whenever a benchmark has that checkout mid-run.
#: A push gate that depends on another repository's working tree blocks
#: pushes for reasons that have nothing to do with the push.
#:
#: This is deliberately NOT "every test under a second". The suite is ~3,500
#: tests and about 3.5 minutes, spread evenly -- there is no slow tail to cut.
#: Selecting by speed would mean curating thousands of entries and re-curating
#: them forever. Selecting by *what a failure means* is stable: a contract
#: guard stays a contract guard.
FAST_MODULES = frozenset(
    {
        "tests/test_machines.py",  # registry <-> hardware dirs <-> MACHINES.md
        "tests/test_shift_change.py",  # the opener/closer contract
        "tests/test_scripts_readme.py",  # the generated script index
        "tests/test_cluster_id.py",  # cluster identity, and its refusals
        "tests/test_backfill_iso8601.py",  # every ledger declares its zone
        "tests/test_iso8601_timestamps.py",  # timestamp shape in the ledgers
        "tests/test_validate_ledgers.py",  # ledger rows parse and hold
        "tests/test_workspace_escape.py",  # the sandbox stays a sandbox
        "benchmarks/agent/test_testing_set.py",  # live backends are documented
        "benchmarks/agent/test_active_params.py",  # the #762 Stage 0 field
        "tests/test_currency.py",  # the version gate refuses stale and unknown
        "tests/test_no_lan_addresses.py",  # no LAN address in a public repo (#1151)
        "tests/test_no_home_paths_in_logs.py",  # no home paths in committed logs (#1484)
        "tests/test_recommendations_budget.py",  # every picks page <= 2,000 words
        "benchmarks/agent/test_subprocess_decode_contract.py",  # no strict decode
        "tests/test_no_media_files.py",  # no video or stray image bytes (#1404)
        "tests/test_videogen_guard.py",  # the video .gitignore and hook (#1404)
        "tests/test_two_node_gate.py",  # every two-node launcher reads the worker
        "tests/test_agent_doc_symlinks.py",  # CLAUDE.md, GEMINI.md -> AGENTS.md
    }
)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Mark every test in a FAST_MODULES file `fast`.

    Derived from the path, so adding a guard to one of those files puts it in
    the gate automatically and nobody has to remember.
    """
    root = pathlib.Path(config.rootpath)
    for item in items:
        try:
            rel = pathlib.Path(item.fspath).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if rel in FAST_MODULES:
            item.add_marker(pytest.mark.fast)
