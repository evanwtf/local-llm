"""Tests for the pre-batch smoke gate (#63).

Weighted towards refusal. This guard runs unattended before every batch, and
the only way it earns its place is by stopping a run that would have produced
meaningless rows -- so the cases that matter are the ones where it must say no.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Self

import pytest
import smoke

GOOD = {
    "reverse": "```python\ndef reverse_string(s):\n    return s[::-1]\n```",
    "fib": (
        "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
        "        a, b = b, a + b\n    return a\n```"
    ),
    "mergesorted": (
        "```python\ndef merge_sorted(a, b):\n    return sorted(a + b)\n```"
    ),
}

BACKEND = {"base_url": "http://127.0.0.1:8000", "auth_token": "t", "model": "m"}


def _post_good(base_url, token, model, prompt, timeout):
    for name, text in GOOD.items():
        if name == "reverse" and "reverse_string" in prompt:
            return text, "end_turn"
        if name == "fib" and "fib(" in prompt:
            return text, "end_turn"
        if name == "mergesorted" and "merge_sorted" in prompt:
            return text, "end_turn"
    raise AssertionError("unexpected prompt")


def test_gate_passes_when_every_answer_is_correct() -> None:
    rows = smoke.gate(BACKEND, "ok", post=_post_good)
    assert len(rows) == 3
    assert all(r["correct"] for r in rows)


def test_gate_refuses_one_wrong_answer() -> None:
    """The 2026-08-31 case: the server answers, and the answer is wrong."""

    def post(base_url, token, model, prompt, timeout):
        if "fib(" in prompt:
            # fib(10) -> 10, not 55
            return "```python\ndef fib(n):\n    return n\n```", "end_turn"
        return _post_good(base_url, token, model, prompt, timeout)

    with pytest.raises(smoke.SmokeFailure, match="fib"):
        smoke.gate(BACKEND, "degraded", post=post)


def test_gate_refuses_when_the_model_writes_nothing() -> None:
    """An empty reply is the failure that looked like a hard task all morning."""

    def post(base_url, token, model, prompt, timeout):
        return "I have already implemented that for you.", "end_turn"

    with pytest.raises(smoke.SmokeFailure) as excinfo:
        smoke.gate(BACKEND, "empty", post=post)
    assert "reverse" in str(excinfo.value)


def test_gate_refuses_a_refused_connection() -> None:
    """A dead server must fail the gate, not raise a traceback out of it."""

    def post(base_url, token, model, prompt, timeout):
        raise ConnectionRefusedError("nothing listening")

    with pytest.raises(smoke.SmokeFailure):
        smoke.gate(BACKEND, "down", post=post)


def test_over_deadline_warns_and_does_not_refuse() -> None:
    """Superseded contract, kept as a test so the change is deliberate.

    This asserted that a task over the deadline refuses the batch. It no longer
    does: on 2026-08-31 that rule blocked qwen3.6-coding, which is 24/24 on real
    tasks, for spending 900s on fib(10). The gate refuses a *wrong* answer --
    fast, confident and incorrect, which is what a degraded backend looks like --
    and warns about a slow one, because slowness is what the trials measure.
    """
    import time

    def post(base_url, token, model, prompt, timeout):
        time.sleep(0.05)
        return _post_good(base_url, token, model, prompt, timeout)

    rows = smoke.gate(BACKEND, "slow", deadline=0, post=post)
    assert len(rows) == 3
    assert all(not r["within_deadline"] for r in rows)


def test_hosted_backend_is_skipped_not_failed() -> None:
    """No base_url means the metered API; billing a smoke test every run is wrong."""
    assert smoke.gate({"model": "claude-opus-5"}, "opus5", post=_post_good) == []


def test_extract_code_prefers_the_fenced_block() -> None:
    text = "Here you go:\n```python\ndef f():\n    return 1\n```\nHope that helps!"
    assert "Hope that helps" not in smoke.extract_code(text)
    assert "def f()" in smoke.extract_code(text)


def test_unfenced_code_still_passes() -> None:
    """Ignoring the formatting instruction is not a capability failure."""
    assert smoke.verify(
        "def reverse_string(s):\n    return s[::-1]\n",
        "assert reverse_string('ab') == 'ba'",
    )


def test_verify_rejects_code_that_does_not_parse() -> None:
    assert not smoke.verify("```python\ndef broken(:\n```", "assert True")


def test_all_thinking_no_answer_is_reported_as_a_budget_failure() -> None:
    """The 2026-08-31 false positive: a 24/24 backend refused for our bug.

    `qwen3.6:27b-coding-mxfp8` returned only `thinking` blocks and stopped at
    `max_tokens`. Reading just `text` blocks yielded "", which scored as a wrong
    answer -- so the gate blocked a batch because the model was still thinking.
    The reason must say so, not claim the function was wrong.
    """

    def post(base_url, token, model, prompt, timeout):
        return "", "max_tokens"

    rows = smoke.check(BACKEND, deadline=5, post=post)
    assert all(not r["correct"] for r in rows)
    assert all("thinking" in (r["error"] or "") for r in rows)
    assert all(r["stop_reason"] == "max_tokens" for r in rows)


def test_thinking_blocks_do_not_count_as_answer_text() -> None:
    """A thinking block is reasoning, not the answer -- but code inside one
    must not be mistaken for a solution either."""
    assert not smoke.verify("", "assert True is False")


def test_slow_does_not_refuse_the_batch() -> None:
    """A model still thinking is not a model that got it wrong.

    2026-08-31: qwen3.6-coding, 24/24 on real tasks, was refused because it
    spent 900s on fib(10) while answering reverse in 22.8s and mergesorted
    correctly. Slowness is what the trials measure; the gate must not block on it.
    """

    def post(base_url, token, model, prompt, timeout):
        if "fib(" in prompt:
            return "", "max_tokens"
        return _post_good(base_url, token, model, prompt, timeout)

    rows = smoke.gate(BACKEND, "slow-but-fine", post=post)
    assert len(rows) == 3


def test_a_wrong_answer_still_refuses_even_beside_a_slow_one() -> None:
    """Slowness is forgiven; a confidently wrong answer is not."""

    def post(base_url, token, model, prompt, timeout):
        if "fib(" in prompt:
            return "", "max_tokens"
        if "reverse_string" in prompt:
            return "```python\ndef reverse_string(s):\n    return s\n```", "end_turn"
        return _post_good(base_url, token, model, prompt, timeout)

    with pytest.raises(smoke.SmokeFailure, match="reverse"):
        smoke.gate(BACKEND, "degraded", post=post)


def test_a_timeout_is_slow_not_wrong() -> None:
    def post(base_url, token, model, prompt, timeout):
        if "fib(" in prompt:
            raise TimeoutError("timed out")
        return _post_good(base_url, token, model, prompt, timeout)

    assert len(smoke.gate(BACKEND, "timeout-is-slow", post=post)) == 3


def test_every_prompt_is_self_contained() -> None:
    """A probe must not require world knowledge to answer.

    `fib` originally named the Fibonacci sequence and supplied only the two base
    cases, so a model that did not recall the recurrence had nothing to derive
    it from -- making it a knowledge probe, not a capability one. It cannot then
    distinguish a degraded backend from an ignorant one, which is the gate's
    entire job. qwen3.6-coding spent >900s on it while answering the two
    self-contained tasks correctly.

    This guards the property, not the wording: no prompt may lean on a named
    concept the model has to look up.
    """
    named_concepts = ("fibonacci", "quicksort", "levenshtein", "fizzbuzz", "ackermann")
    for name, prompt, _ in smoke.SMOKE_TASKS:
        low = prompt.lower()
        for concept in named_concepts:
            assert concept not in low, f"{name} leans on the name {concept!r}"


def test_fib_states_its_own_recurrence() -> None:
    """The one task that could not be inferred from its description now can."""
    _, prompt, _ = smoke.SMOKE_TASKS[1]
    assert "fib(n - 1) + fib(n - 2)" in prompt
    assert "fib(0) = 0" in prompt and "fib(1) = 1" in prompt


def test_every_probe_shows_a_worked_example() -> None:
    """A worked example removes the last of the ambiguity a spec can carry."""
    for name, prompt, _ in smoke.SMOKE_TASKS:
        assert "For example" in prompt, f"{name} has no worked example"


def test_examples_never_reuse_the_assertion_inputs() -> None:
    """The example must not be the test.

    If the prompt demonstrates the exact case the assertion checks, a model that
    hardcodes the demonstrated answer passes without writing a working function.
    `reverse_string('cat')` is shown, `'hello'` is checked.
    """
    shown_vs_checked = {
        "reverse": ("'cat'", "'hello'"),
        "fib": ("fib(6)", "fib(10)"),
        "mergesorted": ("[2, 7]", "[1, 3, 5]"),
    }
    for name, prompt, assertion in smoke.SMOKE_TASKS:
        shown, checked = shown_vs_checked[name]
        assert shown in prompt, f"{name}: example {shown} missing from the prompt"
        assert shown not in assertion, (
            f"{name}: example {shown} leaks into the assertion"
        )
        assert checked in assertion, f"{name}: assertion no longer checks {checked}"
        assert checked not in prompt, (
            f"{name}: the checked case {checked} is given away"
        )


def test_a_server_still_loading_is_reported_as_unavailable_not_wrong() -> None:
    """503 is not a wrong answer.

    llama.cpp accepts connections, and answers /health with {"status":"ok"},
    while an 84 GB model is still being read off disk -- completions return 503
    throughout. Reporting that as "answered in time and got it wrong" sends the
    reader to check the model alias and the thinking mode when the real problem
    is that nothing has answered at all.
    """
    import email.message
    import urllib.error

    def post(base_url, token, model, prompt, timeout):
        raise urllib.error.HTTPError(
            "u", 503, "Service Unavailable", email.message.Message(), None
        )

    with pytest.raises(smoke.SmokeFailure, match="did not answer"):
        smoke.gate(BACKEND, "loading", deadline=5, post=post)


def test_a_refused_connection_is_unavailable_too() -> None:
    def post(base_url, token, model, prompt, timeout):
        raise ConnectionRefusedError("nothing listening")

    with pytest.raises(smoke.SmokeFailure) as excinfo:
        smoke.gate(BACKEND, "down", deadline=5, post=post)
    assert "did not answer" in str(excinfo.value)


# --- the checks must not be passable by a function that ignores its input ----
#
# Until 2026-09-12 each smoke task asserted ONE case with a transcribed literal:
# `assert reverse_string('hello') == 'olleh'`. A model returning a constant
# cleared the gate whose whole job is catching a degraded model. Expectations
# are now computed from reference implementations across several cases,
# including the edges.


def _fenced(body: str) -> str:
    return f"```python\n{body}\n```"


def _assertion(name: str) -> str:
    return next(a for n, _p, a in smoke.SMOKE_TASKS if n == name)


def test_a_constant_returning_reverse_is_refused():
    """The exact cheat the old single assertion accepted."""
    cheat = _fenced("def reverse_string(s): return 'olleh'")
    assert not smoke.verify(cheat, _assertion("reverse"))
    assert smoke.verify(
        _fenced("def reverse_string(s): return s[::-1]"), _assertion("reverse")
    )


def test_a_constant_returning_merge_is_refused():
    cheat = _fenced("def merge_sorted(a, b): return [1, 2, 3, 4, 5]")
    assert not smoke.verify(cheat, _assertion("mergesorted"))
    assert smoke.verify(
        _fenced("def merge_sorted(a, b): return sorted(a + b)"),
        _assertion("mergesorted"),
    )


def test_an_off_by_one_fib_is_refused():
    assert not smoke.verify(_fenced("def fib(n): return n"), _assertion("fib"))
    assert smoke.verify(
        _fenced(
            "def fib(n):\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a"
        ),
        _assertion("fib"),
    )


def test_every_task_checks_more_than_one_case():
    """One assertion is passable by a function that handles one input."""
    for name, _prompt, assertion in smoke.SMOKE_TASKS:
        lines = [ln for ln in assertion.splitlines() if ln.strip().startswith("assert")]
        assert len(lines) >= 4, f"{name} has only {len(lines)} assertions"


def test_the_edges_are_covered():
    """Empty and single-element inputs are where a plausible answer breaks."""
    assert "''" in _assertion("reverse")
    assert "[]" in _assertion("mergesorted")
    assert "fib(0)" in _assertion("fib")


class _Response:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_openai_probe_reads_content_not_reasoning(monkeypatch) -> None:
    """#798: an OpenCode-only backend is probed on /v1/chat/completions, and
    only message.content counts as the answer."""
    seen = {}

    def fake(request, timeout):
        seen["url"] = request.full_url
        return _Response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "def f(): return 1",
                            "reasoning_content": "thinking...",
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    text, stop = smoke._post_openai("http://h:8888/", "t", "m", "p", 5)
    assert seen["url"] == "http://h:8888/v1/chat/completions"
    assert text == "def f(): return 1"
    assert stop == "stop"


def test_openai_length_reads_as_max_tokens(monkeypatch) -> None:
    """A budget spent thinking must read the same on both protocols."""
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda request, timeout: _Response(
            {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
        ),
    )
    text, stop = smoke._post_openai("http://h", "t", "m", "p", 5)
    assert (text, stop) == ("", "max_tokens")


def test_backend_protocol_selects_the_probe() -> None:
    assert smoke._post_for({}) is smoke._post
    assert smoke._post_for({"smoke_protocol": "openai"}) is smoke._post_openai


def test_unknown_protocol_is_refused_not_defaulted() -> None:
    with pytest.raises(ValueError, match="unknown smoke_protocol"):
        smoke._post_for({"smoke_protocol": "opanai"})


# --- generated code runs outside the harness (code review, 2026-10-05) -------
#
# verify() exec'd the model's code inside the harness process. A function that
# never returns hung the gate for good -- the HTTP timeout bounds the request,
# not the execution -- and a `SystemExit` in the answer ended the harness.


def _verify_bounded(text: str, assertion: str, limit: float = 20.0) -> bool | None:
    """verify() on a daemon thread; None if it has not returned by `limit`."""
    import threading

    got: list[bool] = []
    worker = threading.Thread(
        target=lambda: got.append(smoke.verify(text, assertion)), daemon=True
    )
    worker.start()
    worker.join(limit)
    return got[0] if got else None


def test_a_function_that_never_returns_fails_instead_of_hanging(monkeypatch):
    monkeypatch.setattr(smoke, "VERIFY_TIMEOUT_SECONDS", 2, raising=False)
    looping = _fenced("def fib(n):\n    while True:\n        pass")
    assert _verify_bounded(looping, _assertion("fib")) is False


def test_an_answer_that_raises_systemexit_fails_and_the_harness_survives():
    exiting = _fenced("def reverse_string(s):\n    raise SystemExit(0)")
    assert smoke.verify(exiting, _assertion("reverse")) is False


def test_an_answer_that_exits_cleanly_before_the_assertions_is_not_a_pass():
    """Exit status 0 is not proof: the assertions have to have run."""
    for body in ("import sys\nsys.exit(0)", "import os\nos._exit(0)"):
        assert smoke.verify(_fenced(body), _assertion("reverse")) is False


def test_a_slow_but_correct_naive_fib_still_passes():
    """_fib_cases keeps n <= 20 so the exponential version is not a failure;
    the execution limit must not make it one."""
    naive = _fenced("def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)")
    assert smoke.verify(naive, _assertion("fib")) is True
