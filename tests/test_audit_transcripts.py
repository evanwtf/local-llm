"""Tests for the post-run transcript audit (#969).

#968 ran for two weeks unseen: every OpenCode `grep` and `glob` call failed,
in more than 5,000 calls, and nothing read the transcripts. The audit reads
them. Its job is to refuse a batch with a harness fault, so the tests weight
the cases that must fail, and the case that must NOT fail (a model that
writes raw tool-call markup is a model result, not a broken client).

The fixtures are synthetic and small. Their event shape copies the live
corpus: a tool call is a `tool_use` event whose `part.type` is `tool`, with
`part.state.status` and `part.state.error`; assistant text is a `text` event
whose `part.type` is `text`; a session failure is a top-level `error` event.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import audit_transcripts as audit

#: The #968 error, verbatim from a Core i3-7100 client transcript (two lines
#: of the many `tar` prints).
RIPGREP_ERROR = (
    "tar: ripgrep-14.1.1-x86_64-unknown-linux-musl/doc/CHANGELOG.md: Cannot "
    "change ownership to uid 1000, gid 1000: Operation not permitted\n"
    "tar: ripgrep-14.1.1-x86_64-unknown-linux-musl/doc/FAQ.md: Cannot change "
    "ownership to uid 1000, gid 1000: Operation not permitted"
)

T0 = 1_790_409_961_000  # ms, a real-shaped OpenCode timestamp


def tool(
    name: str,
    status: str = "completed",
    error: str | None = None,
    at: int = 0,
) -> dict[str, Any]:
    state: dict[str, Any] = {"status": status, "input": {}}
    if error is not None:
        state["error"] = error
    return {
        "type": "tool_use",
        "timestamp": T0 + at * 1000,
        "sessionID": "ses_x",
        "part": {"type": "tool", "tool": name, "callID": f"c{at}", "state": state},
    }


def text(body: str, at: int = 0) -> dict[str, Any]:
    return {
        "type": "text",
        "timestamp": T0 + at * 1000,
        "sessionID": "ses_x",
        "part": {"type": "text", "text": body},
    }


def step(at: int) -> dict[str, Any]:
    return {
        "type": "step_start",
        "timestamp": T0 + at * 1000,
        "part": {"type": "step-start"},
    }


def session_error(name: str, message: str, at: int = 0, **data: Any) -> dict[str, Any]:
    return {
        "type": "error",
        "timestamp": T0 + at * 1000,
        "sessionID": "ses_x",
        "error": {"name": name, "data": {"message": message, **data}},
    }


def stem(
    task: str = "replay-web-auth",
    backend: str = "glm53arm",
    trial: int = 1,
    stamp: str = "20261005T120000Z",
) -> str:
    return f"{task}-{backend}-opencode-{trial}-1.18.34-f239e51-{stamp}"


def write(
    directory: pathlib.Path,
    events: list[dict[str, Any]],
    name: str | None = None,
) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name or stem()}.stdout.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def clean_events() -> list[dict[str, Any]]:
    return [
        step(0),
        tool("read", at=5),
        tool("edit", at=20),
        tool("bash", at=60),
        text("All tests pass.", at=90),
    ]


def report_for(paths: list[pathlib.Path], **kw: Any) -> dict[str, Any]:
    trials = [audit.load_trial(p, backend="b") for p in paths]
    return audit.audit_group("b", trials, audit.Thresholds(**kw))


# --- the four cases #969 names ------------------------------------------------


def test_the_968_ripgrep_error_is_a_harness_fault(tmp_path: pathlib.Path) -> None:
    events = [step(0)] + [
        tool(name, "error", RIPGREP_ERROR, at=i + 1)
        for i, name in enumerate(["grep", "glob"] * 5)
    ]
    events.append(tool("bash", at=40))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True
    assert set(report["harness_fault_tools"]) == {"grep", "glob"}
    assert report["harness_signatures"]["tar"] == 10
    # The ripgrep failures are the client's, never the model's.
    assert report["model_tool_errors"] == 0


def test_one_ripgrep_error_is_a_fault_even_below_the_call_floor(
    tmp_path: pathlib.Path,
) -> None:
    """The signature alone is enough: a client error is never the model's."""
    events = [step(0), tool("glob", "error", RIPGREP_ERROR, at=1), tool("bash", at=50)]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True
    assert report["harness_fault_tools"] == []
    assert report["harness_signatures"] == {"tar": 1}


def test_raw_tool_call_markup_is_a_format_break_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = clean_events()
    events.append(
        text(
            "Done.<arg_key>filePath</arg_key><arg_value>src/a.py</arg_value>"
            "</tool_call>",
            at=95,
        )
    )
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is False
    assert report["format_break_trials"] == 1
    assert report["format_break_markup"]["</arg_value>"] == 1
    assert report["format_break_markup"]["</tool_call>"] == 1


def test_a_clean_transcript_passes(tmp_path: pathlib.Path) -> None:
    report = report_for([write(tmp_path, clean_events())])
    assert report["harness_fault"] is False
    assert report["faults"] == []
    assert report["format_break_trials"] == 0
    assert report["model_tool_errors"] == 0
    assert report["tool_calls"] == 3


def test_the_client_log_join_ignores_a_similar_transcript_from_another_batch(
    tmp_path: pathlib.Path,
) -> None:
    """The row names its file; a #112 collision sibling must not be read."""
    logs_dir = tmp_path / "bench-logs"
    ours = write(logs_dir, clean_events())
    # Same trial name, another sweep: run.py's #112 guard wrote `.stdout.2`.
    theirs = logs_dir / f"{stem()}.stdout.2.jsonl"
    theirs.write_text(json.dumps(tool("grep", "error", RIPGREP_ERROR, at=1)) + "\n")
    # And the same filename in another batch's directory.
    write(tmp_path / "other-batch", [tool("glob", "error", RIPGREP_ERROR, at=1)])
    ledger = tmp_path / "results.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "task": "replay-web-auth",
                "backend": "glm53arm",
                "client": "opencode",
                "started": "2026-10-05T12:00:00+0000",
                "client_log": str(ours),
            }
        )
        + "\n"
    )
    out = tmp_path / "audit.json"
    code = audit.main(["--results", str(ledger), "--json", str(out)])
    assert code == 0
    summary = json.loads(out.read_text())
    assert [t["path"] for t in summary["trials"]] == [str(ours)]


# --- harness faults ------------------------------------------------------------


def test_a_tool_that_always_fails_is_a_fault_at_the_call_floor(
    tmp_path: pathlib.Path,
) -> None:
    events = [step(0)] + [
        tool("webfetch", "error", "some new failure", at=i + 1) for i in range(5)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == ["webfetch"]
    assert report["harness_fault"] is True


def test_a_tool_the_client_never_offered_is_a_model_error_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    """#1109: Super VL called "bash" 32 times; OpenCode 2.0 offers "shell".

    Every call failed with OpenCode's unknown-tool reply, so the tool sat at a
    100% error rate and the audit excluded 41 good rows. The client did what
    it should: it refused a tool it does not have.
    """
    unknown = (
        'No tool named "bash" is currently available. Please use a tool from '
        "the available tool list."
    )
    events = [step(0)] + [tool("bash", "error", unknown, at=i + 1) for i in range(32)]
    events += [tool("shell", at=40 + i) for i in range(10)]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False
    assert report["model_tool_errors"] == 32


def test_an_offered_tool_that_always_fails_is_still_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    # One unknown-tool reply among real failures does not excuse the tool.
    unknown = 'No tool named "shell" is currently available.'
    events = [step(0)] + [
        tool("shell", "error", "spawn /bin/sh ENOENT", at=i + 1) for i in range(5)
    ]
    events.append(tool("shell", "error", unknown, at=10))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == ["shell"]


def test_below_the_call_floor_a_failing_tool_is_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = [step(0)] + [
        tool("webfetch", "error", "some new failure", at=i + 1) for i in range(4)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_the_rate_floor_is_ninety_percent(tmp_path: pathlib.Path) -> None:
    """9 errors in 10 calls is a fault; 8 in 10 is not."""

    def run(errors: int) -> list[str]:
        events = [step(0)]
        events += [tool("read", "error", "odd", at=i + 1) for i in range(errors)]
        events += [tool("read", at=20 + i) for i in range(10 - errors)]
        events.append(tool("bash", at=60))
        d = tmp_path / str(errors)
        report = report_for([write(d, events)])
        return list(report["harness_fault_tools"])

    assert run(9) == ["read"]
    assert run(8) == []


@pytest.mark.parametrize(
    "error",
    [
        "EACCES: permission denied, open '/root/.local/share/opencode/x'",
        "/bin/sh: 1: rg: command not found",
        "spawn rg ENOENT",
        "connect ECONNREFUSED 127.0.0.1:8030",
        "read ECONNRESET",
        "Connection reset by peer",
        "UnknownError: Unexpected server error",
    ],
)
def test_client_and_environment_signatures_are_harness_faults(
    tmp_path: pathlib.Path, error: str
) -> None:
    events = [step(0), tool("bash", "error", error, at=1), tool("read", at=50)]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True, error
    assert report["model_tool_errors"] == 0


def test_a_webfetch_connection_error_is_the_internet_not_the_harness(
    tmp_path: pathlib.Path,
) -> None:
    """webfetch reaches outside sites, so its network errors are not ours."""
    events = [
        step(0),
        tool(
            "webfetch", "error", "getaddrinfo example.com: connect ECONNREFUSED", at=1
        ),
        tool("webfetch", "error", "StatusCode: non 2xx status code (503 GET x)", at=2),
        tool("bash", at=50),
    ]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is False
    assert report["model_tool_errors"] == 2


def test_an_unknown_error_event_is_a_harness_fault(tmp_path: pathlib.Path) -> None:
    events = clean_events() + [
        session_error(
            "UnknownError", "Unexpected server error. Check server logs.", at=99
        )
    ]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True
    assert report["session_errors"] == {"UnknownError": 1}


def test_a_model_server_that_cannot_be_reached_is_a_harness_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = clean_events() + [
        session_error(
            "APIError",
            "Cannot connect to API: Unable to connect. Is the computer able to "
            "access the url?",
            at=99,
            isRetryable=True,
        )
    ]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True
    assert report["harness_signatures"] == {"connection": 1}


def test_a_5xx_from_the_model_server_is_a_harness_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = clean_events() + [
        session_error("APIError", "Internal Server Error", at=99, statusCode=500)
    ]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True


def test_a_context_overflow_is_reported_but_is_not_a_harness_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = clean_events() + [
        session_error(
            "ContextOverflowError",
            "Bad Request: The input (758407 tokens) is longer than the model's "
            "context length (262144 tokens).",
            at=99,
        )
    ]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is False
    assert report["session_errors"] == {"ContextOverflowError": 1}


def test_a_trial_that_ends_in_seconds_with_no_tool_call_is_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = [step(0), text("I cannot help.", at=3)]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is True
    assert report["quick_exits"] == 1


def test_an_empty_transcript_is_a_quick_exit(tmp_path: pathlib.Path) -> None:
    path = tmp_path / f"{stem()}.stdout.jsonl"
    path.write_text("")
    report = report_for([path])
    assert report["quick_exits"] == 1
    assert report["harness_fault"] is True


def test_a_fast_end_on_unparsed_tool_markup_is_a_format_break_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    # #1127, 2026-10-18: replay-web-auth-hidden #3 ended in 7.0 s because the
    # model printed its call as text (`<tool_call><function=bash>`) and the
    # server did not parse it. The client ran; the model broke format.
    call = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>"
    events = [step(0), text(call + "\n</function>\n</tool_call>", at=3)]
    report = report_for([write(tmp_path, events)])
    assert report["quick_exits"] == 0
    assert report["harness_fault"] is False
    assert report["format_break_markup"]["<tool_call>"] == 1


def _quick_exit_row(tmp_path: pathlib.Path, **row_fields: Any) -> list[audit.Trial]:
    # #1177, 2026-10-25: #1246's replay-search-operators-hidden #3 printed only
    # a step_start, yet its row recorded 214 output tokens from the OpenCode
    # export. The server answered with finish=stop and no tool call.
    logs = tmp_path / "logs"
    logs.mkdir()
    path = write(logs, [step(0)])
    row = {
        "backend": "b",
        "started": "2026-10-25T12:14:12+0000",
        "client_log": str(path),
        "wall_seconds": 7.7,
        **row_fields,
    }
    ledger = tmp_path / "results.jsonl"
    ledger.write_text(json.dumps(row) + "\n")
    return audit.select_from_ledgers([ledger], audit.Selection(), home=tmp_path)


def test_a_quick_exit_whose_row_shows_model_output_is_a_model_stop_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    trials = _quick_exit_row(tmp_path, output_tokens=214, token_source="export")
    report = audit.audit_group("b", trials, audit.Thresholds())
    assert report["quick_exits"] == 0
    assert report["model_stops"] == 1
    assert report["harness_fault"] is False


def test_a_quick_exit_with_no_model_output_is_still_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    # A client that died before the model answered records no output tokens.
    for fields in ({"output_tokens": 0, "token_source": "export"}, {}):
        sub = tmp_path / str(len(fields))
        sub.mkdir()
        trials = _quick_exit_row(sub, **fields)
        report = audit.audit_group("b", trials, audit.Thresholds())
        assert report["quick_exits"] == 1
        assert report["model_stops"] == 0
        assert report["harness_fault"] is True


def test_a_long_trial_with_no_tool_call_is_not_a_quick_exit(
    tmp_path: pathlib.Path,
) -> None:
    events = [step(0), text("thinking out loud", at=300)]
    report = report_for([write(tmp_path, events)])
    assert report["quick_exits"] == 0


# --- format breaks and model errors ---------------------------------------------


def test_an_invalid_tool_call_is_a_format_break_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    events = clean_events() + [tool("invalid", at=95)]
    report = report_for([write(tmp_path, events)])
    assert report["invalid_calls"] == 1
    assert report["format_break_trials"] == 1
    assert report["harness_fault"] is False


def test_model_tool_errors_are_counted_per_trial_and_per_100_calls(
    tmp_path: pathlib.Path,
) -> None:
    events = [step(0)]
    events += [tool("bash", at=i + 1) for i in range(18)]
    events.append(
        tool(
            "edit",
            "error",
            "Could not find oldString in the file. It must match exactly.",
            at=30,
        )
    )
    events.append(tool("read", "error", "File not found: /root/x/y.py", at=31))
    report = report_for([write(tmp_path / "a", events), write(tmp_path / "b", events)])
    assert report["tool_calls"] == 40
    assert report["model_tool_errors"] == 4
    assert report["model_tool_errors_per_trial"] == 2.0
    assert report["model_tool_errors_per_100_calls"] == 10.0
    assert report["harness_fault"] is False


def test_a_sandbox_rule_block_is_neither_a_fault_nor_a_model_error(
    tmp_path: pathlib.Path,
) -> None:
    blocked = (
        "The user has specified a rule which prevents you from using this "
        "specific tool call. Here are some of the relevant rules"
    )
    events = [step(0), tool("bash", "error", blocked, at=1), tool("read", at=50)]
    report = report_for([write(tmp_path, events)])
    assert report["sandbox_blocks"] == 1
    assert report["model_tool_errors"] == 0
    assert report["harness_fault"] is False


def test_a_cancelled_websearch_is_a_block_not_a_dead_tool(
    tmp_path: pathlib.Path,
) -> None:
    """#1136: the offline sandbox has no search provider, so every call fails.

    On 2026-10-17 nine such calls made a 39-trial #1108 run a harness fault,
    and client_container.py excluded every row of it.
    """
    events = [step(0)] + [
        tool("websearch", "error", "Web search cancelled", at=i + 1) for i in range(9)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["sandbox_blocks"] == 9
    assert report["model_tool_errors"] == 0
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_an_unavailable_websearch_on_opencode_2_6_is_a_block_not_a_dead_tool(
    tmp_path: pathlib.Path,
) -> None:
    """#1797: OpenCode 2.6.6 words the same offline end differently.

    The event read `Unable to search the web for <query>`, with
    `providerCall.executed: false`, 30 ms from start to end. On 2026-12-21
    seven such calls made a 42-trial #1790 run a harness fault, and
    client_container.py excluded every row of it.
    """
    events = [step(0)] + [
        tool(
            "websearch",
            "error",
            "Unable to search the web for defang URLs hxxp hxxps ftp",
            at=i + 1,
        )
        for i in range(7)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["sandbox_blocks"] == 7
    assert report["model_tool_errors"] == 0
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_the_unavailable_websearch_text_is_a_block_only_on_websearch(
    tmp_path: pathlib.Path,
) -> None:
    """#1797: the text marks an offline search, not any tool's failure."""
    events = [step(0)] + [
        tool("webfetch", "error", "Unable to search the web for x", at=i + 1)
        for i in range(6)
    ]
    report = report_for([write(tmp_path, events)])
    assert report["sandbox_blocks"] == 0
    assert report["harness_fault_tools"] == ["webfetch"]


#: OpenCode 2.x's whole text for a `question` cancelled in a headless run.
QUESTION_CANCELLED = (
    "This non-interactive run cannot ask the user questions, so the question "
    "was cancelled. Continue without an answer; make reasonable assumptions "
    "and state them."
)


def cancels(n: int, *, name: str = "question", start: int = 1) -> list[dict[str, Any]]:
    return [tool(name, "error", QUESTION_CANCELLED, at=start + i) for i in range(n)]


def test_a_cancelled_question_is_a_model_error_not_a_dead_tool(
    tmp_path: pathlib.Path,
) -> None:
    """#1741: OpenCode 2.x cancels every `question` in a non-interactive run.

    The model chose to ask, so each call stays a model error (#1086). The
    tool works as designed, so it is not a dead tool. On 2026-12-13 seven such
    calls made a 42-trial #1711 run a harness fault, and client_container.py
    excluded every row of it.
    """
    events = [step(0), *cancels(7), tool("bash", at=60)]
    report = report_for([write(tmp_path, events)])
    assert report["model_tool_errors"] == 7
    assert report["sandbox_blocks"] == 0
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_cancels_leave_the_rate_beside_one_other_question_error(
    tmp_path: pathlib.Path,
) -> None:
    """One real failure among many cancels is not a dead tool."""
    events = [step(0), *cancels(20), tool("question", "error", "boom", at=30)]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["model_tool_errors"] == 21
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_a_dead_question_still_counts_its_real_failures_beside_cancels(
    tmp_path: pathlib.Path,
) -> None:
    """Cancels leave the rate; the tool's other failures still decide it."""
    events = [step(0), *cancels(1)]
    events += [
        tool("question", "error", "some new failure", at=i + 2) for i in range(5)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == ["question"]
    # The fault line names the real failure, not the cancel.
    assert "some new failure" in report["faults"][0]


def test_cancels_and_sandbox_blocks_on_question_are_not_a_dead_tool(
    tmp_path: pathlib.Path,
) -> None:
    blocked = "The user has specified a rule which prevents you from using this"
    events = [step(0), *cancels(7)]
    events += [tool("question", "error", blocked, at=i + 10) for i in range(2)]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["sandbox_blocks"] == 2
    assert report["model_tool_errors"] == 7
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_the_cancel_text_spares_only_question(tmp_path: pathlib.Path) -> None:
    """Another tool that fails with the cancel text 7/7 is still dead."""
    events = [step(0), *cancels(7, name="execute"), tool("bash", at=60)]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == ["execute"]
    assert report["harness_fault"] is True


def test_a_question_that_fails_another_way_is_still_a_dead_tool(
    tmp_path: pathlib.Path,
) -> None:
    """Only the cancel text spares `question`; other failures still count."""
    events = [step(0)] + [
        tool("question", "error", "some new failure", at=i + 1) for i in range(7)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["sandbox_blocks"] == 0
    assert report["harness_fault_tools"] == ["question"]
    assert report["harness_fault"] is True


def test_the_question_cancel_text_matches_the_tool_smoke() -> None:
    import client_tool_smoke

    assert audit.QUESTION_CANCELLED == client_tool_smoke.QUESTION_CANCELLED
    assert audit.QUESTION_CANCELLED in QUESTION_CANCELLED


def test_a_tool_the_sandbox_always_refuses_is_not_a_dead_tool(
    tmp_path: pathlib.Path,
) -> None:
    blocked = "The user has specified a rule which prevents you from using this"
    events = [step(0)] + [tool("bash", "error", blocked, at=i + 1) for i in range(5)]
    events.append(tool("read", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == []
    assert report["harness_fault"] is False


def test_a_dead_tool_still_counts_its_real_failures_beside_blocks(
    tmp_path: pathlib.Path,
) -> None:
    """Blocks leave the rate; the tool's other failures still decide it."""
    events = [step(0), tool("websearch", "error", "Web search cancelled", at=1)]
    events += [
        tool("websearch", "error", "some new failure", at=i + 2) for i in range(5)
    ]
    events.append(tool("bash", at=60))
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault_tools"] == ["websearch"]


def test_messages_are_normalized_for_the_top_list() -> None:
    a = audit.normalize_message("File not found: /root/git/a/src/x.py")
    b = audit.normalize_message("File not found: /root/git/b/tests/test_y.py")
    assert a == b == "File not found: <path>"
    first_line = audit.normalize_message(RIPGREP_ERROR)
    assert "\n" not in first_line
    assert audit.normalize_message("Offset 400 is out of range (12 lines)") == (
        "Offset N is out of range (N lines)"
    )


# --- selection ------------------------------------------------------------------


def test_a_container_path_is_read_from_the_host_home(tmp_path: pathlib.Path) -> None:
    """Cluster rows record `/root/bench-logs/...`, the container's path."""
    host_file = write(tmp_path / "bench-logs", clean_events())
    container_path = f"{audit.CONTAINER_HOME}/bench-logs/{host_file.name}"
    assert audit.resolve_client_log(container_path, home=tmp_path) == host_file


def test_the_container_home_matches_the_client_wrapper() -> None:
    import client_container

    assert audit.CONTAINER_HOME == client_container.CONTAINER_HOME


def test_a_missing_transcript_fails_closed(tmp_path: pathlib.Path) -> None:
    ledger = tmp_path / "results.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "backend": "b",
                "client": "opencode",
                "started": "2026-10-05T12:00:00+0000",
                "client_log": str(tmp_path / "gone.stdout.jsonl"),
            }
        )
        + "\n"
    )
    assert audit.main(["--results", str(ledger)]) == 2


def test_a_container_path_missing_on_the_host_fails_closed(
    tmp_path: pathlib.Path,
) -> None:
    """The host's /root is unreadable: that is a missing file, not a crash."""
    ledger = tmp_path / "results.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "backend": "b",
                "client": "opencode",
                "started": "2026-10-05T12:00:00+0000",
                "client_log": f"{audit.CONTAINER_HOME}/bench-logs/gone.stdout.jsonl",
            }
        )
        + "\n"
    )
    assert audit.main(["--results", str(ledger), "--home", str(tmp_path)]) == 2


def test_ledger_rows_are_filtered_by_backend_and_since(tmp_path: pathlib.Path) -> None:
    logs_dir = tmp_path / "bench-logs"
    keep = write(logs_dir, clean_events(), name=stem(backend="a", trial=1))
    old = write(logs_dir, clean_events(), name=stem(backend="a", trial=2))
    other = write(logs_dir, clean_events(), name=stem(backend="z", trial=1))
    rows = [
        {
            "backend": "a",
            "started": "2026-10-05T12:00:00+0000",
            "client_log": str(keep),
        },
        {"backend": "a", "started": "2026-10-01T12:00:00+0000", "client_log": str(old)},
        {
            "backend": "z",
            "started": "2026-10-05T12:00:00+0000",
            "client_log": str(other),
        },
    ]
    ledger = tmp_path / "results.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    selection = audit.Selection(
        backends=frozenset({"a"}),
        since=audit.parse_when("2026-10-05T00:00:00-0400"),
    )
    picked = audit.select_from_ledgers([ledger], selection, home=tmp_path)
    assert [t.path for t in picked] == [keep]


def test_since_reads_the_filename_stamp_and_never_the_mtime(
    tmp_path: pathlib.Path,
) -> None:
    new = write(tmp_path, clean_events(), name=stem(stamp="20261005T120000Z"))
    old = write(tmp_path, clean_events(), name=stem(trial=2, stamp="20260920T120000Z"))
    # Make the mtimes lie in the opposite direction.
    os.utime(new, (1_600_000_000, 1_600_000_000))
    os.utime(old, (1_900_000_000, 1_900_000_000))
    selection = audit.Selection(since=audit.parse_when("2026-10-01T00:00:00-0400"))
    picked = audit.select_from_dirs(
        [tmp_path], selection, ledger_rows={}, home=tmp_path
    )
    assert [t.path for t in picked] == [new]


def test_the_backend_comes_from_the_filename_when_no_row_names_it() -> None:
    known = frozenset({"glm53arm", "qwen38fnmlxserve-git", "git"})
    assert audit.backend_from_name(stem(backend="glm53arm"), known) == "glm53arm"
    # A hyphenated backend wins over its own tail.
    assert (
        audit.backend_from_name(stem(backend="qwen38fnmlxserve-git"), known)
        == "qwen38fnmlxserve-git"
    )
    # An unknown backend is still the segment before the client.
    assert audit.backend_from_name(stem(backend="newarm"), known) == "newarm"


def test_a_directory_scan_prefers_the_ledger_row_for_backend_and_start(
    tmp_path: pathlib.Path,
) -> None:
    path = write(tmp_path, clean_events(), name=stem(backend="fromname"))
    row = {"backend": "fromrow", "started": "2026-10-02T08:00:00+0000"}
    picked = audit.select_from_dirs(
        [tmp_path],
        audit.Selection(),
        ledger_rows={path.resolve(): row},
        home=tmp_path,
    )
    assert picked[0].backend == "fromrow"
    assert picked[0].joined is True


def test_a_non_opencode_file_is_skipped(tmp_path: pathlib.Path) -> None:
    aider = tmp_path / f"{stem()}.stdout.jsonl"
    aider.write_text("Aider v0.86\nModel: x\n")
    good = write(tmp_path, clean_events(), name=stem(trial=2))
    picked = audit.select_from_dirs(
        [tmp_path], audit.Selection(), ledger_rows={}, home=tmp_path
    )
    assert [t.path for t in picked] == [good]


# --- the command ------------------------------------------------------------------


def test_main_exits_one_on_a_harness_fault_and_zero_on_a_format_break(
    tmp_path: pathlib.Path,
) -> None:
    faulty = tmp_path / "faulty"
    write(
        faulty,
        [step(0), tool("grep", "error", RIPGREP_ERROR, at=1), tool("bash", at=50)],
    )
    assert audit.main(["--logs", str(faulty)]) == 1

    broken = tmp_path / "broken"
    write(broken, clean_events() + [text("</arg_value></tool_call>", at=95)])
    assert audit.main(["--logs", str(broken)]) == 0


def test_main_writes_a_json_summary_per_backend(tmp_path: pathlib.Path) -> None:
    write(tmp_path / "logs", clean_events(), name=stem(backend="a"))
    write(tmp_path / "logs", clean_events(), name=stem(backend="b"))
    out = tmp_path / "audit.json"
    assert audit.main(["--logs", str(tmp_path / "logs"), "--json", str(out)]) == 0
    summary = json.loads(out.read_text())
    assert sorted(summary["backends"]) == ["a", "b"]
    assert summary["harness_fault"] is False
    assert summary["thresholds"]["min_calls"] == 5


def test_main_renders_a_markdown_table(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    for i in range(3):
        write(tmp_path, clean_events(), name=stem(backend="a", trial=i + 1))
    caplog.set_level("INFO")
    assert audit.main(["--logs", str(tmp_path), "--markdown", "--min-trials", "2"]) == 0
    table = [r.getMessage() for r in caplog.records if r.getMessage().startswith("|")]
    assert table[0].startswith("| backend |")
    assert any(line.startswith("| a | 3 |") for line in table)


def test_a_refused_websearch_is_the_internet_not_the_harness():
    """#1086: OpenCode 2.x's `websearch` reaches outside, like `webfetch`."""
    kind, _sig = audit.classify_tool_error("websearch", "ECONNREFUSED 1.2.3.4:443")
    assert kind == "model"


def test_a_2x_question_cancellation_is_not_a_harness_fault():
    """A headless 2.x run cancels `question`; the model chose to ask."""
    kind, _sig = audit.classify_tool_error(
        "question",
        QUESTION_CANCELLED,
    )
    assert kind == "model"


def test_the_post_run_audit_reads_the_batch_ledger(tmp_path: pathlib.Path) -> None:
    """#1283: client_container's audit passed --logs only, so no row joined.

    #1177's model-stop rule reads output_tokens from the row. With no ledger,
    every quick answer looked like a dead client: on 2026-10-27 six model stops
    in #1168's EAQ v1.1 batch excluded 40 of its 42 rows.
    """
    import client_container

    home = tmp_path / "home"
    path = write(home / "bench-logs", [step(0)], name=stem(backend="b"))
    ledger = home / "git" / "local-llm" / "hardware" / "box" / "results.jsonl"
    ledger.parent.mkdir(parents=True)
    row = {
        "backend": "b",
        "started": "2026-10-05T12:00:00+0000",
        "client_log": str(path),
        "wall_seconds": 7.0,
        "output_tokens": 109,
        "token_source": "export",
    }
    ledger.write_text(json.dumps(row) + "\n")
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "box"}))
    log = tmp_path / "batch.log"

    verdict = client_container.audit_batch(
        "b", "2026-10-05T11:00:00+00:00", home, log, facts
    )

    summary = json.loads(log.with_name("batch-audit.json").read_text())["backends"]["b"]
    assert summary["joined_trials"] == 1
    assert summary["model_stops"] == 1
    assert summary["harness_fault"] is False
    assert verdict == 0


def test_the_post_run_audit_still_faults_a_quick_exit_with_no_answer(
    tmp_path: pathlib.Path,
) -> None:
    """#1283: the ledger joins, but a row with no model output is a dead client.

    The fix must not turn every quick exit into a model stop. A row that records
    zero output tokens has no answer, so the audit still reports the fault.
    """
    import client_container

    home = tmp_path / "home"
    path = write(home / "bench-logs", [step(0)], name=stem(backend="b"))
    ledger = home / "git" / "local-llm" / "hardware" / "box" / "results.jsonl"
    ledger.parent.mkdir(parents=True)
    row = {
        "backend": "b",
        "started": "2026-10-05T12:00:00+0000",
        "client_log": str(path),
        "wall_seconds": 7.0,
        "output_tokens": 0,
        "token_source": "export",
    }
    ledger.write_text(json.dumps(row) + "\n")
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"directory": "box"}))
    log = tmp_path / "batch.log"

    verdict = client_container.audit_batch(
        "b", "2026-10-05T11:00:00+00:00", home, log, facts
    )

    summary = json.loads(log.with_name("batch-audit.json").read_text())["backends"]["b"]
    assert summary["joined_trials"] == 1
    assert summary["model_stops"] == 0
    assert summary["quick_exits"] == 1
    assert summary["harness_fault"] is True
    assert verdict == 1


# --- #1400: tool-call envelopes returned as plain text (DSML and others) -----


def test_dsml_call_returned_as_text_is_a_format_break_not_a_fault(
    tmp_path: pathlib.Path,
) -> None:
    """#1400 / #1399 batch 9680cc8cf485: DeepSeek-V4.1 emitted a whole spaced
    DSML call to `bash` (undeclared in OpenCode 2.x, which declares `shell`),
    and TensorFold's tool_parse.zig returned it as text with finish_reason=stop.
    """
    dsml_call = (
        "<\uff5cDSML\uff5c calls>\n"
        '<\uff5cDSML\uff5c invoke name="bash">\n'
        '<\uff5cDSML\uff5c parameter name="command" string="true">'
        "uv run pytest -q</\uff5cDSML\uff5c parameter>\n"
        "</\uff5cDSML\uff5c invoke>\n"
        "</\uff5cDSML\uff5c calls>"
    )
    # 0-step quick stop (like mbox-scan trial 2 in #1399, ~7 s, 92 output tokens)
    zero_step = write(
        tmp_path,
        [step(0), text(dsml_call, at=7)],
        name=stem(task="mbox-scan", backend="dsv41f1017tfzigjay", trial=2),
    )
    # 1-step failure (one real read call, then DSML bash call returned as text)
    one_step = write(
        tmp_path,
        [step(0), tool("read", at=3), text(dsml_call, at=12)],
        name=stem(task="parser-mbox-quoting-nodoc", backend="dsv41f1017tfzigjay"),
    )
    trials = [
        audit.load_trial(zero_step, backend="b", wall_seconds=7.0, model_answered=True),
        audit.load_trial(one_step, backend="b", wall_seconds=12.0, model_answered=True),
    ]
    report = audit.audit_group("b", trials, audit.Thresholds())
    assert report["harness_fault"] is False
    assert report["format_break_trials"] == 2
    assert report["format_break_markup"]["<\uff5cDSML\uff5c"] == 6
    assert report["format_break_markup"]["</\uff5cDSML\uff5c"] == 6
    assert report["quick_exits"] == 0
    assert report["model_stops"] == 0


@pytest.mark.parametrize(
    ("family", "body", "expected_marker"),
    [
        (
            "deepseek-v4-dsml",
            (
                '<\uff5cDSML\uff5ctool_calls><\uff5cDSML\uff5cinvoke name="shell">'
                "</\uff5cDSML\uff5cinvoke></\uff5cDSML\uff5ctool_calls>"
            ),
            "<\uff5cDSML\uff5c",
        ),
        (
            "ascii-dsml",
            '<|DSML|function_calls><|DSML|invoke name="bash"></|DSML|function_calls>',
            "<|DSML|",
        ),
        (
            "deepseek-v3",
            (
                "<\uff5ctool\u2581calls\u2581begin\uff5c><\uff5ctool\u2581call\u2581begin\uff5c>"
                "function<\uff5ctool\u2581calls\u2581end\uff5c>"
            ),
            "<\uff5ctool\u2581calls\u2581begin\uff5c>",
        ),
        (
            "gemma4",
            '<|tool_call>call:shell{command:"uv run pytest"}<tool_call|>',
            "<|tool_call>",
        ),
        (
            "minimax-namespaced",
            '<minimax:tool_call><invoke name="bash"></invoke></minimax:tool_call>',
            "<ns:tool_call>",
        ),
        (
            "kimi",
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.shell:0",
            "<|tool_calls_section_begin|>",
        ),
        (
            "harmony",
            '<|call|>{"command": "pytest"}',
            "<|call|>",
        ),
    ],
)
def test_other_tool_call_envelope_families_are_flagged_as_format_breaks(
    tmp_path: pathlib.Path,
    family: str,
    body: str,
    expected_marker: str,
) -> None:
    events = clean_events() + [text(body, at=95)]
    report = report_for([write(tmp_path, events, name=stem(task=f"t-{family}"))])
    assert report["harness_fault"] is False
    assert report["format_break_trials"] == 1
    assert report["format_break_markup"][expected_marker] >= 1


def test_ordinary_code_and_xml_prose_are_not_format_breaks(
    tmp_path: pathlib.Path,
) -> None:
    """Prose mentioning DSML, pipes, generics, or ordinary tags must not false-trigger."""
    prose = (
        "Updated `<div>` markup and `<function>` docs; note `dict[str, int] | None` "
        "handles DSML mentions and `<invoke>` examples without calling tools."
    )
    events = clean_events() + [text(prose, at=95)]
    report = report_for([write(tmp_path, events)])
    assert report["harness_fault"] is False
    assert report["format_break_trials"] == 0
    assert report["format_break_markup"] == {}
