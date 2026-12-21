"""The request-capture stub reads the effort as SmallTide does (#1790)."""

from __future__ import annotations

import json
import pathlib
import threading
import urllib.request

import opencode_request_capture as cap
import pytest


@pytest.mark.parametrize(
    ("body", "want"),
    [
        ({"reasoning_effort": "low"}, "low"),
        ({"chat_template_kwargs": {"reasoning_effort": "low"}}, "low"),
        ({"reasoning": {"effort": "high"}}, "high"),
        # Top level wins, as in parse_thinking_controls.
        ({"reasoning_effort": "low", "reasoning": {"effort": "high"}}, "low"),
        ({}, None),
        ({"reasoning_effort": 1}, None),
    ],
)
def test_the_effort_is_read_in_smalltide_order(body, want) -> None:
    assert cap.effort_of(body) == want


def _write(path: pathlib.Path, bodies: list[dict]) -> None:
    path.write_text(
        "".join(
            json.dumps({"path": "/v1/chat/completions", "body": b}) + "\n"
            for b in bodies
        )
    )


def test_report_passes_only_when_every_request_sends_the_effort(tmp_path) -> None:
    path = tmp_path / "req.jsonl"
    _write(path, [{"reasoning_effort": "low"}, {"reasoning_effort": "low"}])
    assert cap.report(path, "low") == 0
    # A side request (a title, a compaction) with no effort fails the check.
    _write(path, [{"reasoning_effort": "low"}, {"messages": []}])
    assert cap.report(path, "low") == 1
    _write(path, [{"reasoning_effort": "high"}])
    assert cap.report(path, "low") == 1


def test_report_with_no_chat_request_fails(tmp_path) -> None:
    path = tmp_path / "req.jsonl"
    path.write_text(json.dumps({"path": "/v1/models", "body": {}}) + "\n")
    assert cap.report(path, "low") == 1


@pytest.mark.parametrize("stream", [False, True])
def test_the_stub_records_and_answers(tmp_path, stream) -> None:
    out = tmp_path / "req.jsonl"
    server = cap.http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), cap.make_handler(out)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        body = {"model": "m", "stream": stream, "reasoning_effort": "low"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as fh:
            text = fh.read().decode()
    finally:
        server.shutdown()
    if stream:
        assert text.rstrip().endswith("data: [DONE]")
    else:
        assert json.loads(text)["choices"][0]["message"]["content"] == "ok"
    (line,) = out.read_text().splitlines()
    assert json.loads(line)["body"] == body
