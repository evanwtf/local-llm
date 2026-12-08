"""Tests for client-side per-call TTFT proxy (#1611)."""

from __future__ import annotations

import json
import pathlib
import socketserver
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler
from typing import ClassVar

import client_ttft
import results


class _FakeUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    delays_s: ClassVar[list[float]] = []
    idx = 0
    lock = threading.Lock()
    status_override: int | None = None
    drop_before_token = False

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        body = b'{"data":[{"id":"m"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length) if length else b""
        if self.status_override is not None:
            body = b'{"error":"bad"}'
            self.send_response(self.status_override)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        with self.lock:
            delay = self.delays_s[self.idx] if self.idx < len(self.delays_s) else 0.0
            self.idx += 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        # Role-only preamble arrives immediately: must not be counted as TTFT.
        self.wfile.write(
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n\n'
        )
        self.wfile.flush()
        if self.drop_before_token:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        if delay:
            time.sleep(delay)
        self.wfile.write(
            b'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
        )
        self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_upstream(
    *,
    delays_s: list[float] | None = None,
    status_override: int | None = None,
    drop_before_token: bool = False,
) -> tuple[_Server, int, threading.Thread]:
    handler = type(
        "Handler",
        (_FakeUpstreamHandler,),
        {
            "delays_s": list(delays_s or []),
            "idx": 0,
            "lock": threading.Lock(),
            "status_override": status_override,
            "drop_before_token": drop_before_token,
        },
    )
    srv = _Server(("127.0.0.1", 0), handler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, t


def test_is_completion_request() -> None:
    assert client_ttft.is_completion_request("POST", "/v1/chat/completions")
    assert client_ttft.is_completion_request("POST", "/chat/completions?foo=1")
    assert client_ttft.is_completion_request("POST", "/v1/messages")
    assert client_ttft.is_completion_request("POST", "/v1/responses")
    assert not client_ttft.is_completion_request("GET", "/v1/models")
    assert not client_ttft.is_completion_request("POST", "/v1/embeddings")


def test_sse_line_has_token_filters_preambles_and_matches_content() -> None:
    assert not client_ttft.sse_line_has_token(b": keepalive\n")
    assert not client_ttft.sse_line_has_token(b"data: [DONE]\n")
    assert not client_ttft.sse_line_has_token(
        b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n'
    )
    assert client_ttft.sse_line_has_token(
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
    )
    assert client_ttft.sse_line_has_token(
        b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n'
    )
    assert client_ttft.sse_line_has_token(
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n'
    )
    assert not client_ttft.sse_line_has_token(b'data: {"type":"message_start"}\n')
    assert client_ttft.sse_line_has_token(
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"a"}}\n'
    )
    assert not client_ttft.sse_line_has_token(b'data: {"type":"response.created"}\n')
    assert client_ttft.sse_line_has_token(
        b'data: {"type":"response.output_text.delta","delta":"x"}\n'
    )


def test_proxy_records_per_call_ttft_for_streams_and_ignores_get() -> None:
    srv, port, _ = _start_upstream(delays_s=[0.05, 0.02])
    proxy = client_ttft.TTFTProxy(f"http://127.0.0.1:{port}")
    proxy.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{proxy.port}/v1/models") as r:
            assert r.status == 200
        for _ in range(2):
            req = urllib.request.Request(
                f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
                data=b'{"stream":true}',
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                body = r.read()
                assert b'"content":"hello"' in body
        fields = proxy.fields()
        assert fields["client_ttft_calls"] == 2
        assert fields["client_ttft_ms_median"] >= 15.0
        assert fields["client_ttft_ms_p90"] >= fields["client_ttft_ms_median"]
    finally:
        proxy.close()
        srv.shutdown()
        srv.server_close()


def test_proxy_ignores_errors_and_streams_without_tokens() -> None:
    srv_err, port_err, _ = _start_upstream(status_override=500)
    p1 = client_ttft.TTFTProxy(f"http://127.0.0.1:{port_err}")
    p1.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{p1.port}/v1/chat/completions",
            data=b"{}",
            method="POST",
        )
        try:
            urllib.request.urlopen(req)
        except urllib.error.HTTPError as exc:
            assert exc.code == 500
        assert p1.fields() == {}
    finally:
        p1.close()
        srv_err.shutdown()
        srv_err.server_close()

    srv_empty, port_empty, _ = _start_upstream(drop_before_token=True)
    p2 = client_ttft.TTFTProxy(f"http://127.0.0.1:{port_empty}")
    p2.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{p2.port}/v1/chat/completions",
            data=b"{}",
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            _ = r.read()
        assert p2.fields() == {}
    finally:
        p2.close()
        srv_empty.shutdown()
        srv_empty.server_close()


def test_trial_proxy_rewrites_opencode_config_and_leaves_original_untouched(
    tmp_path: pathlib.Path,
) -> None:
    srv, port, _ = _start_upstream(delays_s=[0.03])
    orig_cfg = tmp_path / "opencode.json"
    orig_data = {
        "provider": {
            "localp": {
                "options": {
                    "baseURL": f"http://127.0.0.1:{port}/v1",
                    "apiKey": "local",
                },
                "models": {"m": {}},
            }
        }
    }
    orig_cfg.write_text(json.dumps(orig_data), encoding="utf-8")
    tmpdir = tmp_path / "tmp"
    backend = {
        "base_url": f"http://127.0.0.1:{port}",
        "opencode_model": "localp/m",
    }
    env = {"OPENCODE_CONFIG": str(orig_cfg), "TMPDIR": str(tmpdir)}
    try:
        with client_ttft.trial_proxy("opencode", backend, env, tmp_path) as (
            proxy,
            client_env,
        ):
            assert proxy is not None
            copied_cfg = pathlib.Path(client_env["OPENCODE_CONFIG"])
            assert copied_cfg != orig_cfg
            copied_data = json.loads(copied_cfg.read_text(encoding="utf-8"))
            proxy_base = copied_data["provider"]["localp"]["options"]["baseURL"]
            assert proxy_base == f"http://127.0.0.1:{proxy.port}/v1"
            req = urllib.request.Request(
                f"{proxy_base}/chat/completions", data=b"{}", method="POST"
            )
            with urllib.request.urlopen(req) as r:
                assert b'"content":"hello"' in r.read()
            fields = proxy.fields()
            assert fields["client_ttft_calls"] == 1
            assert fields["client_ttft_ms_median"] >= 20.0
        # Original config stayed untouched.
        assert json.loads(orig_cfg.read_text(encoding="utf-8")) == orig_data
    finally:
        srv.shutdown()
        srv.server_close()


def test_results_schema_accepts_client_ttft_fields() -> None:
    row = results.new_row(
        task="t",
        backend="b",
        client="opencode",
        trial=1,
        model="m",
        context_tokens=100,
        effort=None,
        env={},
    )
    row["finished"] = results.now()
    row["passed"] = True
    row["wall_seconds"] = 10.0
    row["pytest"] = "1 passed"
    row["touched_tests"] = False
    row["source_repo_intact"] = True
    row["client_ttft_ms_median"] = 123.4
    row["client_ttft_ms_p90"] = 456.7
    row["client_ttft_calls"] = 12
    assert results.validate(row) == []
