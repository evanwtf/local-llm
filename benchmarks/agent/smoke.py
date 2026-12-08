"""Three trivial coding exercises, run against a backend before any trial (#63).

Why this exists
---------------
On 2026-08-31 a GLM cell ran four trials and produced three empty patches
before anyone noticed the model was answering in a degraded mode. The cause
was a shim rewriting `thinking:{"type":"adaptive"}` to `disabled`; #63 then
measured that arm at 4/8 correct on trivial functions against 8/8 for
thinking on. Nothing in preflight could see it: the servers were up, the
versions were current, the repo was pristine, and the model returned 200 OK
to every request. It was answering, just badly.

Preflight checks that the machine is ready. This checks that the *model* is,
by making it write three functions whose answers are not in doubt and then
executing them.

Choice of tasks
---------------
All three are ones the degraded arm got WRONG in #63, so each is a live
detector rather than a formality:

    reverse       150 tok / 5s  wrong (off)   276 tok / 8s  right (on)
    fib           127 tok / 4s  wrong (off)   336 tok / 10s right (on)
    mergesorted   548 tok / 19s wrong (off)   431 tok / 15s right (on)

They span string handling, recursion and list merging, and the healthy arm
finished each in under 20 s.

**Every prompt carries a worked example, and the example never uses the
assertion's own inputs.** `reverse_string('cat')` is shown; `'hello'` is
checked. A model that hardcodes the demonstrated case still fails.

**Every prompt states its whole specification.** `fib` originally named the
Fibonacci sequence and gave only the two base cases, so a model that did not
recall the recurrence had nothing to derive it from. That is a *knowledge*
probe, not a capability one, and it cannot distinguish a degraded backend from
an ignorant one -- `qwen3.6:27b-coding-mxfp8`, a coding-tuned mxfp8 quant, spent
over 900 s on it while answering the two self-contained tasks correctly in 19 s
and 59 s. The recurrence is now written out, and the word "Fibonacci" is gone.
A probe that can fail for want of world knowledge is not a health check.

Protocol
--------
Requests go to `/v1/messages` in Anthropic form carrying
`thinking:{"type":"adaptive"}` -- the exact shape Claude Code sends. That is
deliberate. An OpenAI-style `/v1/chat/completions` probe would have passed
happily on 2026-08-31, because the defect lived in a shim that only rewrites
Anthropic thinking blocks. A gate must travel the same road as the client.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

DEADLINE_SECONDS = 300

# Modest on purpose. The gate must be fast, and running out of budget is no
# longer treated as a wrong answer -- see gate() -- so a reasoning model that
# needs more room is warned about rather than refused.
MAX_TOKENS = 4000

# --- the hidden checks -------------------------------------------------------
#
# Every expectation is COMPUTED from a reference implementation, never typed.
# On 2026-09-12 a thinking-off probe returned `kramdetneb` for "reverse
# benchmark" and it was accepted by eye; `"benchmark"[::-1]` is `kramhcneb`. A
# transcribed literal can be mistyped in a way that still looks plausible, and
# the failure mode of a wrong expectation is that a wrong answer passes.
#
# The model never sees any of this. It sees the prompt; the assertions are
# built here and exec'd against whatever code it returned.
#
# Several cases per task, including the edges, because a single assertion is
# passable by a function that handles one input. The empty string, the
# single character, the already-sorted pair and the duplicate-bearing lists
# are the cases a plausible-but-wrong implementation gets wrong.


def _assert_lines(calls: list[tuple[str, tuple[Any, ...], object]]) -> str:
    """`assert f(args) == expected` for each case, expectation computed."""
    return "\n".join(
        f"assert {fn}({', '.join(repr(a) for a in args)}) == {want!r}, "
        f"{fn + str(args)!r}"
        for fn, args, want in calls
    )


def _reverse_cases() -> str:
    words = ["hello", "", "a", "racecar", "Mixed Case 123", "benchmark"]
    return _assert_lines([("reverse_string", (w,), w[::-1]) for w in words])


def _fib_reference(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _fib_cases() -> str:
    # Kept to n <= 20: a naive exponential implementation is correct and must
    # not time out, which would report a capability failure that is not one.
    # 6 is deliberately absent: the prompt demonstrates fib(6), and an
    # assertion over the demonstrated case is passable by a model that
    # hardcodes the example. test_examples_never_reuse_the_assertion_inputs
    # caught exactly that when 6 was in this list.
    return _assert_lines(
        [("fib", (n,), _fib_reference(n)) for n in (0, 1, 2, 7, 10, 20)]
    )


def _merge_cases() -> str:
    pairs = [
        ([1, 3, 5], [2, 4]),
        ([], []),
        ([], [1, 2]),
        ([1, 1, 2], [1, 3]),
        ([1, 2, 3], [4, 5]),
    ]
    return _assert_lines([("merge_sorted", (a, b), sorted(a + b)) for a, b in pairs])


SMOKE_TASKS: tuple[tuple[str, str, str], ...] = (
    (
        "reverse",
        (
            "Write a Python function reverse_string(s: str) -> str that reverses a "
            "string. For example, reverse_string('cat') should return 'tac'. "
            "Reply with the function in a single ```python code block and "
            "nothing else."
        ),
        _reverse_cases(),
    ),
    (
        "fib",
        (
            "Write a Python function fib(n: int) -> int where fib(0) = 0, "
            "fib(1) = 1, and fib(n) = fib(n - 1) + fib(n - 2) for n >= 2. "
            "For example, fib(6) should return 8. "
            "Reply with the function in a single ```python code block and "
            "nothing else."
        ),
        _fib_cases(),
    ),
    (
        "mergesorted",
        (
            "Write a Python function merge_sorted(a: list, b: list) -> list that "
            "merges two sorted lists into one sorted list. For example, "
            "merge_sorted([2, 7], [1, 3, 9]) should return [1, 2, 3, 7, 9]. "
            "Reply with the function in a single ```python code block and "
            "nothing else."
        ),
        _merge_cases(),
    ),
)


class SmokeFailure(Exception):
    """A backend answered, but not correctly enough to measure anything with."""


def extract_code(text: str) -> str:
    """Prefer a fenced block; fall back to the whole reply.

    A model that ignores the formatting instruction but writes correct code
    still passes. The gate is about capability, not obedience.
    """
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return blocks[0] if blocks else text


#: Wall-clock limit on running one answer and its assertions. The checks are
#: trivial -- a naive exponential fib(20) takes well under a second -- so this
#: only ever stops code that will not finish.
VERIFY_TIMEOUT_SECONDS = 30

# Runs in a fresh interpreter. The token is written only after the assertions
# pass, so an answer that calls sys.exit(0) or os._exit(0) before them reads
# as a failure, not as exit status 0.
_RUNNER = """
import json, sys
code, assertion, token = json.loads(sys.stdin.read())
namespace = {}
try:
    exec(code, namespace)
    exec(assertion, namespace)
except BaseException:
    raise SystemExit(1)
sys.stdout.write(token)
sys.stdout.flush()
"""


def verify(text: str, assertion: str) -> bool:
    """Run the answer and its assertions in a child interpreter.

    Never in this process (code review, 2026-10-05). The model's code used to
    be exec'd here: a function that never returns hung the gate with no bound
    -- the HTTP timeout covers the request, not the execution -- and a
    `SystemExit` in the answer ended the harness. A child that times out,
    crashes or exits early is a failed check.
    """
    token = secrets.token_hex(16)
    try:
        got = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=json.dumps([extract_code(text), assertion, token]),
            capture_output=True,
            text=True,
            timeout=VERIFY_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return got.returncode == 0 and got.stdout.endswith(token)


def _post(
    base_url: str, token: str, model: str, prompt: str, timeout: int
) -> tuple[str, str | None]:
    """Returns (visible text, stop_reason).

    Only `text` blocks are answer text. A reasoning model may also return
    `thinking` blocks, and on 2026-08-31 `qwen3.6:27b-coding-mxfp8` returned
    **nothing but** thinking: it spent the whole budget reasoning and stopped at
    `max_tokens` before writing a line of code. Reading only `text` yielded ""
    and the gate scored a 24/24 backend as unable to reverse a string.

    So the budget is generous and `stop_reason` is returned: running out of room
    to think is a different failure from writing the wrong function, and the
    caller must be able to say which happened.
    """
    body = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "thinking": {"type": "adaptive"},
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/messages",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode(), strict=False)
    blocks = payload.get("content") or []
    text = "".join(
        b.get("text", "")
        for b in blocks
        if isinstance(b, dict) and b.get("type") != "thinking"
    )
    return text, payload.get("stop_reason")


def _post_openai(
    base_url: str, token: str, model: str, prompt: str, timeout: int
) -> tuple[str, str | None]:
    """The same probe over `/v1/chat/completions`, for OpenCode-only backends.

    The gate travels the client's road (see the module docstring). A backend
    whose only client is OpenCode, on an engine with no `/v1/messages`
    (TensorFold, #798), is reached over the OpenAI route, so that is the road
    to test. Only `message.content` is answer text; `reasoning_content` is the
    OpenAI-side equivalent of a thinking block. `finish_reason: "length"` is
    reported as `max_tokens`, so `_ran_out` reads both protocols the same way.
    """
    body = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode(), strict=False)
    choice = (payload.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    finish = choice.get("finish_reason")
    return text, "max_tokens" if finish == "length" else finish


#: `smoke_protocol` in a backend's tasks.toml entry -> the probe to send.
#: Absent means Anthropic, the road Claude Code takes.
PROTOCOLS = {"anthropic": _post, "openai": _post_openai}


def _post_for(backend: dict[str, Any]) -> Callable[..., tuple[str, str | None]]:
    """The probe for this backend's declared protocol. An unknown name raises:
    a typo must not silently fall back to a road the client never takes."""
    name = backend.get("smoke_protocol", "anthropic")
    if name not in PROTOCOLS:
        raise ValueError(
            f"unknown smoke_protocol {name!r}; expected one of {sorted(PROTOCOLS)}"
        )
    return PROTOCOLS[name]


def _ran_out(row: dict[str, Any]) -> bool:
    """True when the model was still working, not wrong: a timeout or an
    exhausted token budget. Distinct from producing a bad answer."""
    return row.get("stop_reason") == "max_tokens" or "Timeout" in (
        row.get("error") or ""
    )


def _unavailable(row: dict[str, Any]) -> bool:
    """True when the backend never answered at all.

    A server that is listening but still loading returns 503; a stopped one
    refuses the connection. Neither is a wrong answer, and reporting them as
    "answered in time and got it wrong" sends the reader to check the model
    alias and the thinking mode when the real problem is that an 84 GB model is
    still being read off disk. llama.cpp accepts connections long before it can
    serve them.
    """
    error = row.get("error") or ""
    return any(
        marker in error
        for marker in (
            "HTTPError",
            "URLError",
            "ConnectionRefused",
            "RemoteDisconnected",
        )
    )


def check(
    backend: dict[str, Any],
    deadline: int = DEADLINE_SECONDS,
    post: Callable[..., tuple[str, str | None]] | None = None,
) -> list[dict[str, Any]]:
    """Run the three exercises. Returns one row per task; never raises."""
    post = post or _post_for(backend)
    rows = []
    for name, prompt, assertion in SMOKE_TASKS:
        started = time.monotonic()
        try:
            text, stop_reason = post(
                backend["base_url"],
                backend.get("auth_token", ""),
                backend["model"],
                prompt,
                deadline,
            )
            correct = verify(text, assertion)
            # An empty answer that stopped at max_tokens means the model ran out
            # of room while thinking, not that it got the function wrong.
            error = (
                "no answer text; stop_reason=max_tokens (spent the budget thinking)"
                if not text.strip() and stop_reason == "max_tokens"
                else None
            )
        except Exception as exc:  # noqa: BLE001 - a refused connection is a failed
            # gate, not a crash; the batch must be told, not killed by a traceback
            correct, error, stop_reason = False, f"{type(exc).__name__}: {exc}", None
        wall = time.monotonic() - started
        rows.append(
            {
                "task": name,
                "correct": correct,
                "wall_seconds": round(wall, 1),
                "within_deadline": wall <= deadline,
                "stop_reason": stop_reason,
                "error": error,
            }
        )
    return rows


def gate(
    backend: dict[str, Any],
    name: str,
    deadline: int = DEADLINE_SECONDS,
    post: Callable[..., tuple[str, str | None]] | None = None,
) -> list[dict[str, Any]]:
    """Refuse to start a batch against a backend that cannot do the basics.

    A hosted backend (no `base_url`) is skipped and said to be skipped: the
    failure this guards against is a local server or shim serving a degraded
    mode, and a smoke test against a metered API bills real money every run.
    """
    if not backend.get("base_url"):
        logger.info("smoke: %s has no base_url (hosted); skipped", name)
        return []

    rows = check(backend, deadline, post)
    for row in rows:
        logger.info(
            "smoke: %s %-12s correct=%s %.1fs%s",
            name,
            row["task"],
            row["correct"],
            row["wall_seconds"],
            f" ({row['error']})" if row["error"] else "",
        )

    # Refuse on a WRONG answer; warn on a SLOW one. These are different signals
    # and conflating them cost a false refusal on 2026-08-31: qwen3.6-coding,
    # 24/24 on real tasks, was blocked because it spent 900 s thinking about
    # fib(10) while answering the other two correctly.
    #
    # A degraded backend -- the failure this gate exists to catch -- is fast,
    # confident and wrong. Slowness is what the trials themselves measure.
    unavailable = [r["task"] for r in rows if _unavailable(r)]
    wrong = [
        r["task"]
        for r in rows
        if not r["correct"]
        and r["within_deadline"]
        and not _ran_out(r)
        and not _unavailable(r)
    ]
    slow = [r["task"] for r in rows if not r["within_deadline"] or _ran_out(r)]

    if unavailable:
        detail = next((r["error"] for r in rows if _unavailable(r)), "")
        raise SmokeFailure(
            f"{name} did not answer: {detail}. The backend is not reachable or "
            "not ready -- a server that is listening but still loading returns "
            "503, and llama.cpp accepts connections long before it can serve "
            "them. Wait for a real completion, not for the port to open."
        )

    if slow:
        logger.warning(
            "smoke: %s did not finish %s in %ds. Not refusing -- slowness is "
            "measured by the trials. Watch for timeouts in this batch.",
            name,
            slow,
            deadline,
        )
    if wrong:
        raise SmokeFailure(
            f"{name} failed the smoke gate: wrong={wrong} -- the backend answered "
            "in time and got it wrong, which is what a degraded model looks like. "
            "Check the model alias, the thinking mode, and any shim in the path "
            "before spending a batch on it."
        )
    return rows
