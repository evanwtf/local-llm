#!/usr/bin/env python3
"""Record the request bodies a client sends, to prove its reasoning effort (#1790).

A config check proves what opencode.json says, not what goes on the wire. An
engine that takes the effort per request only (SmallTide) runs at high when a
request carries none, so every request must be read: the chat turn, and the
title and compaction side requests too.

`serve` runs a stub OpenAI chat-completions server. It writes each request
body as one JSON line to `--out`, and answers with a minimal valid reply
(an SSE stream when the request asks for one). Point a copy of the client's
config at it; never the real file. `report` reads the JSON lines and logs the
effort fields of each request, the same fields SmallTide reads
(`parse_thinking_controls` in crates/smalltide-cli/src/serving_core.rs at
49959b5c): top-level `reasoning_effort`, then
`chat_template_kwargs.reasoning_effort`, then `reasoning.effort`. It exits 1
when any chat request carries no effort or another one than `--want`.

    uv run python scripts/opencode_request_capture.py serve --port 18991 --out "$DIR/req.jsonl"
    uv run python scripts/opencode_request_capture.py report "$DIR/req.jsonl" --want low
"""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import pathlib
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
import logs

logger = logging.getLogger(__name__)


def effort_of(body: dict[str, Any]) -> str | None:
    """The effort SmallTide would read from this body, or None."""
    top = body.get("reasoning_effort")
    if isinstance(top, str):
        return top
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and isinstance(kwargs.get("reasoning_effort"), str):
        return str(kwargs["reasoning_effort"])
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
        return str(reasoning["effort"])
    return None


def reply(body: dict[str, Any]) -> tuple[str, bytes]:
    """(content type, payload) for a minimal valid chat completion."""
    model = str(body.get("model") or "stub")
    created = int(time.time())
    if not body.get("stream"):
        payload = {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        return "application/json", json.dumps(payload).encode()
    chunks = [
        {"role": "assistant", "content": "ok"},
        {},
    ]
    lines = []
    for i, delta in enumerate(chunks):
        chunk = {
            "id": "chatcmpl-stub",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": "stop" if i == len(chunks) - 1 else None,
                }
            ],
        }
        if i == len(chunks) - 1:
            chunk["usage"] = {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "text/event-stream", "".join(lines).encode()


def make_handler(out: pathlib.Path) -> type[http.server.BaseHTTPRequestHandler]:
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s %s", self.address_string(), format % args)

        def do_GET(self) -> None:
            data = json.dumps(
                {"object": "list", "data": [{"id": "stub", "object": "model"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = {"_unparsed": raw.decode(errors="replace")}
            with lock, out.open("a") as fh:
                fh.write(json.dumps({"path": self.path, "body": body}) + "\n")
            kind, payload = reply(body if isinstance(body, dict) else {})
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def report(path: pathlib.Path, want: str) -> int:
    """Log each captured chat request's effort; 1 if any misses `want`."""
    bad = 0
    seen = 0
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if not str(record.get("path", "")).endswith("/chat/completions"):
            continue
        seen += 1
        body = record.get("body") or {}
        got = effort_of(body)
        fields = {
            k: body.get(k)
            for k in ("reasoning_effort", "chat_template_kwargs", "reasoning")
            if k in body
        }
        first = ""
        for message in body.get("messages") or []:
            if isinstance(message, dict) and message.get("role") == "system":
                first = str(message.get("content"))[:60]
                break
        logger.info(
            "request %d: effort %r, fields %s, stream %s, system %r",
            seen,
            got,
            json.dumps(fields),
            body.get("stream"),
            first,
        )
        if got != want:
            bad += 1
    if seen == 0:
        logger.error("no chat request in %s", path)
        return 1
    logger.info("%d chat requests, %d without effort %r", seen, bad, want)
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="run the recording stub server")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--out", type=pathlib.Path, required=True)
    r = sub.add_parser("report", help="check the captured efforts")
    r.add_argument("path", type=pathlib.Path)
    r.add_argument("--want", required=True)
    args = p.parse_args(argv)
    logs.configure()
    if args.command == "report":
        return report(args.path, args.want)
    server = http.server.ThreadingHTTPServer(
        (args.host, args.port), make_handler(args.out)
    )
    logger.info("recording to %s on %s:%d", args.out, args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
