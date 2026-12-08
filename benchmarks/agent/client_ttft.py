"""Client-side per-call TTFT proxy for live agent trials (#1611).

OpenCode's in-band `step_start` event is emitted after the engine has already
spent most of its time (#444), and `first_content_ms` covers only the first turn
and includes process start-up. This module places a lightweight local HTTP
streaming proxy between the agent client and the model server for one trial,
measuring send-to-first-streamed-token latency in milliseconds on every model
call and writing `client_ttft_ms_median`, `client_ttft_ms_p90` and
`client_ttft_calls` onto the trial's result row.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import logging
import math
import os
import pathlib
import socketserver
import statistics
import tempfile
import threading
import time
import urllib.parse
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler
from typing import Any

import opencode_config

logger = logging.getLogger("agent-bench")

#: Response headers owned by the proxy itself.
_HOP_RESPONSE = frozenset({"transfer-encoding", "connection", "content-length"})
#: Request headers the proxy strips or replaces before forwarding upstream.
_HOP_REQUEST = frozenset({"host", "content-length", "connection", "accept-encoding"})
#: Inference endpoints whose POST calls represent model turns.
_COMPLETION_SUFFIXES = ("/chat/completions", "/messages", "/responses")


def percentile(xs: Sequence[float], q: float) -> float | None:
    """The q-th quantile (0-1), linear between closest ranks; None when empty."""
    if not xs:
        return None
    v = sorted(xs)
    pos = q * (len(v) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def is_completion_request(method: str, path: str) -> bool:
    """True when `method` + `path` is a model completion request."""
    if method.upper() != "POST":
        return False
    clean = path.split("?", 1)[0].rstrip("/")
    return clean.endswith(_COMPLETION_SUFFIXES)


def sse_line_has_token(line: bytes) -> bool:
    """True when an SSE `data:` line carries the first streamed model token.

    Ignores SSE comments, blank lines, `[DONE]`, role-only preambles and
    lifecycle events (e.g. `message_start`, `response.created`, `ping`) so TTFT
    marks the first generated content, reasoning or tool-call delta.
    """
    if not line.startswith(b"data:"):
        return False
    payload = line[5:].strip()
    if not payload or payload == b"[DONE]":
        return False
    try:
        obj = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(obj, dict):
        return False

    # OpenAI /v1/chat/completions streaming chunks.
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            for key in ("content", "reasoning_content", "reasoning"):
                val = delta.get(key)
                if isinstance(val, str) and val != "":
                    return True
            if delta.get("tool_calls"):
                return True
        return False

    # Anthropic /v1/messages and OpenAI /v1/responses streaming events.
    etype = obj.get("type")
    if etype == "content_block_delta":
        delta = obj.get("delta") or {}
        if isinstance(delta, dict):
            return any(
                isinstance(delta.get(k), str) and delta.get(k) != ""
                for k in ("text", "thinking", "partial_json")
            )
        return False
    if etype == "content_block_start":
        block = obj.get("content_block") or {}
        return isinstance(block, dict) and block.get("type") == "tool_use"
    if etype in (
        "response.output_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning_summary_text.delta",
        "response.function_call_arguments.delta",
    ):
        delta_val = obj.get("delta")
        return isinstance(delta_val, str) and delta_val != ""
    if etype == "response.output_item.added":
        item = obj.get("item") or {}
        return isinstance(item, dict) and item.get("type") == "function_call"

    return False


class _ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    upstream_scheme = "http"
    upstream_host = "127.0.0.1"
    upstream_port = 80
    upstream_prefix = ""
    proxy: TTFTProxy

    def log_message(self, *args: object) -> None:
        pass

    def _forward_path(self) -> str:
        if self.upstream_prefix and not self.path.startswith(self.upstream_prefix):
            if self.path.startswith("/"):
                return f"{self.upstream_prefix}{self.path}"
            return f"{self.upstream_prefix}/{self.path}"
        return self.path

    def _connect(self) -> http.client.HTTPConnection:
        if self.upstream_scheme == "https":
            return http.client.HTTPSConnection(
                self.upstream_host, self.upstream_port, timeout=1800
            )
        return http.client.HTTPConnection(
            self.upstream_host, self.upstream_port, timeout=1800
        )

    def _proxy(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {
            k: v for k, v in self.headers.items() if k.lower() not in _HOP_REQUEST
        }
        measure = is_completion_request(method, self.path)
        t_send = time.monotonic()
        conn = self._connect()
        try:
            conn.request(method, self._forward_path(), body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as exc:
            self.send_error(502, f"upstream unreachable: {exc}")
            return
        try:
            is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "")
            if is_sse:
                self._stream(resp, measure=measure, t_send=t_send)
            else:
                self._buffered(resp, measure=measure, t_send=t_send)
        finally:
            conn.close()

    def _buffered(
        self, resp: http.client.HTTPResponse, *, measure: bool, t_send: float
    ) -> None:
        data = resp.read()
        if measure and 200 <= resp.status < 300:
            self.proxy.record((time.monotonic() - t_send) * 1000.0)
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in _HOP_RESPONSE:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(
        self, resp: http.client.HTTPResponse, *, measure: bool, t_send: float
    ) -> None:
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in _HOP_RESPONSE:
                self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        recorded = False
        try:
            for line in resp:
                if (
                    measure
                    and not recorded
                    and 200 <= resp.status < 300
                    and sse_line_has_token(line)
                ):
                    self.proxy.record((time.monotonic() - t_send) * 1000.0)
                    recorded = True
                self.wfile.write(line)
                self.wfile.flush()
        except OSError as exc:
            logger.debug("client left TTFT proxy mid-stream: %s", exc)

    def do_POST(self) -> None:
        self._proxy("POST")

    def do_GET(self) -> None:
        self._proxy("GET")


def _split_base_url(url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return scheme, host, port, prefix


class TTFTProxy:
    """Per-trial local HTTP proxy recording per-call client TTFT in ms."""

    def __init__(self, upstream_url: str) -> None:
        scheme, host, port, prefix = _split_base_url(upstream_url)
        self.upstream_url = upstream_url
        self.upstream_prefix = prefix
        self._lock = threading.Lock()
        self._samples_ms: list[float] = []
        handler = type(
            "TrialTTFTProxyHandler",
            (_ProxyHandler,),
            {
                "upstream_scheme": scheme,
                "upstream_host": host,
                "upstream_port": port,
                "upstream_prefix": prefix,
                "proxy": self,
            },
        )
        self._server = _ThreadingTCPServer(("127.0.0.1", 0), handler)
        self.port: int = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"ttft-proxy-{self.port}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)

    def record(self, ttft_ms: float) -> None:
        with self._lock:
            self._samples_ms.append(ttft_ms)

    def samples(self) -> list[float]:
        with self._lock:
            return list(self._samples_ms)

    def fields(self) -> dict[str, Any]:
        """Result row fields for this trial, or {} when no calls ran."""
        xs = self.samples()
        if not xs:
            return {}
        med = statistics.median(xs)
        p90 = percentile(xs, 0.9)
        assert p90 is not None
        return {
            "client_ttft_ms_median": round(med, 1),
            "client_ttft_ms_p90": round(p90, 1),
            "client_ttft_calls": len(xs),
        }


def _load_opencode_provider(
    src_path: pathlib.Path, model: str
) -> tuple[dict[str, Any], dict[str, Any], str, str] | None:
    """Return `(config_data, options_dict, upstream_root, path_suffix)` or None."""
    provider_id, _, _ = model.partition("/")
    if not provider_id:
        return None
    try:
        data = json.loads(src_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    providers = data.get("provider") if isinstance(data, dict) else None
    provider = providers.get(provider_id) if isinstance(providers, dict) else None
    options = provider.get("options") if isinstance(provider, dict) else None
    if not isinstance(options, dict):
        return None
    base_url = options.get("baseURL")
    if not isinstance(base_url, str) or not base_url.startswith(
        ("http://", "https://")
    ):
        return None
    parsed = urllib.parse.urlsplit(base_url)
    return data, options, f"{parsed.scheme}://{parsed.netloc}", parsed.path.rstrip("/")


@contextlib.contextmanager
def trial_proxy(
    client: str,
    backend: dict[str, Any],
    env: dict[str, str],
    worktree: pathlib.Path | None = None,
    *,
    enabled: bool = True,
) -> Iterator[tuple[TTFTProxy | None, dict[str, str]]]:
    """Start a per-trial TTFT proxy when `enabled` and `backend` is local.

    Yields `(proxy, client_env)` where `client_env` points the active client
    (OpenCode via `OPENCODE_CONFIG`, Claude via `ANTHROPIC_BASE_URL`, Unreal via
    `UNREAL_HARNESS_LLM_BASE_URL`) at the proxy. When disabled or no HTTP
    upstream applies, yields `(None, env)` unchanged.
    """
    base_url = backend.get("base_url")
    if (
        not enabled
        or not isinstance(base_url, str)
        or not base_url.startswith(("http://", "https://"))
    ):
        yield None, env
        return

    client_env = dict(env)
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None

    if client == "opencode" and backend.get("opencode_model"):
        cfg_env = client_env.get("OPENCODE_CONFIG") or os.environ.get("OPENCODE_CONFIG")
        src_cfg = (
            pathlib.Path(cfg_env).expanduser() if cfg_env else opencode_config.CONFIG
        )
        loaded = _load_opencode_provider(src_cfg, str(backend["opencode_model"]))
        if loaded is None:
            yield None, env
            return
        data, options, upstream, suffix = loaded
        proxy = TTFTProxy(upstream)
        proxy.start()
        try:
            if client_env.get("TMPDIR"):
                tmp_dir = pathlib.Path(client_env["TMPDIR"])
                tmp_dir.mkdir(parents=True, exist_ok=True)
            else:
                temp_dir_obj = tempfile.TemporaryDirectory(
                    prefix="ttft-opencode-",
                    dir=str(worktree.parent)
                    if worktree is not None and worktree.parent.exists()
                    else None,
                )
                tmp_dir = pathlib.Path(temp_dir_obj.name)
            options["baseURL"] = f"http://127.0.0.1:{proxy.port}{suffix}"
            dst = tmp_dir / "opencode-ttft.json"
            dst.write_text(json.dumps(data, indent=2), encoding="utf-8")
            dst.chmod(0o600)
            client_env["OPENCODE_CONFIG"] = str(dst)
            yield proxy, client_env
        finally:
            proxy.close()
            if temp_dir_obj is not None:
                temp_dir_obj.cleanup()
        return

    if client in ("claude", "unreal"):
        proxy = TTFTProxy(base_url)
        proxy.start()
        try:
            prefix = proxy.upstream_prefix
            if "ANTHROPIC_BASE_URL" in client_env:
                client_env["ANTHROPIC_BASE_URL"] = (
                    f"http://127.0.0.1:{proxy.port}{prefix}"
                )
            if "UNREAL_HARNESS_LLM_BASE_URL" in client_env:
                client_env["UNREAL_HARNESS_LLM_BASE_URL"] = (
                    f"http://127.0.0.1:{proxy.port}{prefix or '/v1'}"
                )
            yield proxy, client_env
        finally:
            proxy.close()
        return

    yield None, env
