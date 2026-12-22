"""Run the harness on a client machine against a model served elsewhere. #562

The DGX Spark is meant to be a model server that other machines' agents call
over the LAN. Until #562 every DGX agent row was taken with OpenCode on the
Spark itself, so the 128 GiB pool held the model, its KV cache and the trial at
once, and every server ran below what the box could give it. In remote mode the
harness and OpenCode run on a client, and the server's machine holds only the
server.

Three things in the harness assumed the server is local, and this module is
what replaces each of them:

- **Where the server is.** Backends in `tasks.toml` say `127.0.0.1`. The server
  host comes from `LOCAL_LLM_SERVER_HOST`, never from a committed address (the
  repo is public), and `rewrite()` swaps it into every URL a backend carries.
- **Whose memory the gates read.** The memory gate and the #485 headroom gate
  protect the *server's* pool. `mem_available_gib()` reads it from the server's
  node_exporter over HTTP instead of from the client's `/proc/meminfo`.
- **Which hardware a row describes.** The ledger is one file per machine (#20),
  keyed on the row's `env.arch` / `env.cpu`. A remote row belongs to the
  **server's** ledger, so `stamp()` puts the server's facts in those fields and
  keeps the client's under `env.client_machine`, with `env.topology = "remote"`.
  The server's facts, and its launch argv, come from a JSON file written on the
  server by `scripts/server_facts.py` and named by `LOCAL_LLM_SERVER_FACTS`.

Nothing here runs unless `LOCAL_LLM_SERVER_HOST` is set, so a local run is
unchanged.
"""

from __future__ import annotations

import json
import logging
import math
import os
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("agent-bench")

ENV_HOST = "LOCAL_LLM_SERVER_HOST"
ENV_FACTS = "LOCAL_LLM_SERVER_FACTS"
ENV_SERIES_STARTED_AT = "LOCAL_LLM_SERIES_STARTED_AT"
NODE_EXPORTER_PORT = 9100
DCGM_EXPORTER_PORT = 9400
#: Every backend field that names the server.
URL_KEYS = ("base_url", "models_url", "props_url", "engine_url")
LOOPBACK = {"127.0.0.1", "localhost", "0.0.0.0", "::1"}
#: The row fields that identify hardware (results.HARDWARE_KEYS plus the rest of
#: preflight.machine_facts). In remote mode these describe the server.
SERVER_FACT_KEYS = (
    "arch",
    "os",
    "cpu",
    "cpu_count",
    "memory_gib",
    "gpu",
    "metal_ceiling_gib",
    "metal_ceiling_raised",
)
GIB = 1024**3


def host() -> str | None:
    """The server host, or None for a local run."""
    value = os.environ.get(ENV_HOST, "").strip()
    return value or None


def series_started_at() -> str | None:
    """ISO 8601 start timestamp of a multi-trial series (#1608), or None."""
    value = os.environ.get(ENV_SERIES_STARTED_AT, "").strip()
    return value or None


def rewrite_url(url: str | None, server: str) -> str | None:
    """`url` with a loopback host replaced by `server`; anything else unchanged."""
    if not url:
        return url
    parts = urllib.parse.urlsplit(url)
    if parts.hostname not in LOOPBACK:
        return url
    netloc = server if parts.port is None else f"{server}:{parts.port}"
    return urllib.parse.urlunsplit(parts._replace(netloc=netloc))


def rewrite(backend: dict[str, Any], server: str) -> dict[str, Any]:
    """A copy of `backend` whose URLs point at `server` instead of loopback."""
    out = dict(backend)
    for key in URL_KEYS:
        if key in out:
            out[key] = rewrite_url(out[key], server)
    return out


def node_exporter_url(server: str) -> str:
    return f"http://{server}:{NODE_EXPORTER_PORT}/metrics"


def parse_node_meminfo(text: str) -> dict[str, float]:
    """MemTotal / MemAvailable / MemFree in GiB from node_exporter text."""
    got: dict[str, float] = {}
    for key in ("MemTotal", "MemAvailable", "MemFree"):
        m = re.search(
            rf"^node_memory_{key}_bytes(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)\s*$",
            text,
            re.MULTILINE,
        )
        if m:
            got[key] = float(m.group(1)) / GIB
    return got


def server_meminfo(server: str, timeout: float = 5.0) -> dict[str, float]:
    """The server's memory, or {} when node_exporter cannot be read."""
    try:
        with urllib.request.urlopen(node_exporter_url(server), timeout=timeout) as r:
            return parse_node_meminfo(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.warning("could not read the server's memory from node_exporter: %s", exc)
        return {}


def mem_available_gib(server: str) -> float | None:
    """The server's MemAvailable in GiB, or None when it cannot be read."""
    return server_meminfo(server).get("MemAvailable")


def peer_host() -> str | None:
    """The worker node's LAN name from the server facts, or None.

    `server_facts.py --cluster-peer` records it, so a two-node run finds its
    worker with nothing to pass by hand. The memory gates read the head only
    before this, and a worker OOM takes its sshd with it (#680 finding 9).
    """
    facts = server_facts()
    value = (facts or {}).get("peer_host")
    return str(value) if value else None


def parse_dcgm_watts(text: str) -> float | None:
    """Summed `DCGM_FI_DEV_POWER_USAGE` across GPUs, or None if absent."""
    values = [
        float(m.group(1))
        for m in re.finditer(
            r"^DCGM_FI_DEV_POWER_USAGE(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$",
            text,
            re.MULTILINE,
        )
    ]
    return sum(values) if values else None


def gpu_watts(server: str, timeout: float = 5.0) -> float | None:
    """The server's GPU power from its DCGM exporter, or None if unreadable.

    The idle-stall watchdog's sampler in remote mode: the client has no GPU,
    and `timeout_policy.gpu_watts` would read None forever, which the watchdog
    holds rather than counts as idle -- safe, but it disables the watchdog.
    """
    url = f"http://{server}:{DCGM_EXPORTER_PORT}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return parse_dcgm_watts(r.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 -- a raise here ends the poll loop
        # Any failure is None. A cut body or a non-HTTP reply raises
        # http.client.HTTPException, which would escape the watchdog's poll
        # loop (#1453 review).
        return None


def cluster_gpu_watts(nodes: list[str]) -> float | None:
    """The busiest node's GPU power, or None when no node can be read.

    The idle-stall watchdog's sampler for a server of one or more nodes. It
    read the head only (#680 finding 10). The maximum, not the sum: a run is
    idle only when every GPU is at its idle floor, and the floor is per GPU.
    """
    readings = [w for w in (gpu_watts(node) for node in nodes) if w is not None]
    return max(readings) if readings else None


def server_facts(path: str | None = None) -> dict[str, Any] | None:
    """The facts `scripts/server_facts.py` wrote on the server, or None."""
    path = path or os.environ.get(ENV_FACTS)
    if not path:
        return None
    try:
        loaded = json.loads(pathlib.Path(path).expanduser().read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{ENV_FACTS}={path}: cannot read server facts: {exc}")
    if not isinstance(loaded, dict):
        raise SystemExit(f"{ENV_FACTS}={path}: expected a JSON object")
    return loaded


#: Fields that describe the machine running the trial, not the server. They stay
#: as the client measured them; everything else the server reported wins.
CLIENT_KEYS = frozenset(
    {
        "claude",
        "opencode",
        "codex",
        "aider",
        "ollama",
        "harness_head",
        "harness_dirty",
        # The --dir era of the harness that wrote the row: the client's (#393).
        "dir_era",
        "target_commit",
        "samplers",
        "client",
        "confinement",
        "macos",
        "machine",
        # These two describe the CLIENT and are already filed under
        # `client_machine` above. Without them here the loop below copies the
        # SERVER's value to the row's top level: `server_facts.py` runs
        # `machine_facts()` on the server, so the server reports its own cap,
        # and a remote row then claims a cap belonging to the wrong machine.
        # `client_image` never bit only because the server's is None and the
        # loop skips None; the cap is a number, so it did (#477).
        "client_image",
        "client_mem_cap_gib",
    }
)


#: Engine provenance `run.capture_versions` reads from the local disk and
#: process table. On the client these describe the client's own engines, if
#: any, never the server's: a client vLLM venv stamped `vllm` on a remote row,
#: and that in turn deleted the server's honest `vllm_version: unknown`
#: (review of 2026-10-05). Only the server's facts may supply them. `ollama`
#: stays in CLIENT_KEYS, as before.
CLIENT_ENGINE_KEYS = frozenset(
    {
        "server_argv",
        "server_env",
        "server_cap_add",
        # #1514: which FlashInfer autotune cache the server ran.
        "autotune_cache",
        # #1516: the image ID, labels and layer hash each node served.
        "serving_image",
        "serving_image_unchecked",
        "ds4_head",
        "ds4_dirty",
        "ds4_server_mtime",
        "gguf_path",
        "gguf_bytes",
        "gguf_mtime",
        "llamacpp_head",
        "llamacpp_dirty",
        "llamacpp_server_mtime",
        "vllm",
        "vllm_torch",
        "vllm_torch_cuda",
        "vllm_image",
        "tensorfold",
        "tensorfold_image",
        "tandemllm",
        # #1790: SmallTide's release version and the env file its server runs.
        "smalltide",
        "smalltide_config",
        # #1791: REXL3's release version, from the asset name on the server,
        # and the hash of the binary rank 0 runs.
        "rexl3",
        "rexl3_exe",
        # #1792: tesserax's release (from the binary's sha256) and that hash.
        "tesserax",
        "tesserax_exe",
        "tesserax_recipe",
        "tesserax_weights",
        "parallelism",
        "sglang",
        "sglang_image",
        "lmstudio_cli",
        "lmstudio_runtimes",
        "mtplx",
        "metal_route",
    }
)

#: The `servers` fields that come from the server's HTTP answers
#: (`run.probe_server`, `probe_openai_models`, `probe_ollama`). The client
#: asks the live server for these, so its values are current. Every other
#: field in a client's `servers` entry was read off the client's own disk
#: (`engine_identity`, the ds4 route and strip records) and is dropped.
#: `sampling_source` is not here: for Ollama it names the local Ollama
#: version, which on the client is the client's.
HTTP_PROBE_KEYS = frozenset(
    {
        "model_path",
        "model_alias",
        "build_info",
        "total_slots",
        "sampling",
        "served_model_id",
        "accepts_sampling",
        "context_length",
        "quantization",
        "arch",
        "publisher",
        "state",
        "max_context_length",
        "advertised_models",
        "requested_model",
    }
)

#: The HTTP fields that identify what is serving. The live probe and the saved
#: facts must agree on each one both carry, or the facts describe a server
#: that is no longer the one answering.
IDENTITY_KEYS = HTTP_PROBE_KEYS - {"state", "requested_model"}


def merge_servers(live: dict[str, Any], saved: dict[str, Any]) -> dict[str, Any]:
    """The row's `servers`: the saved entry, with the live HTTP answers on top.

    `saved` is what the server probed when `scripts/server_facts.py` ran, and
    the facts are reusable for six hours. `live` is what the client probed
    just now. A server restarted on other weights or flags under the same
    backend name is caught here: its live identity disagrees with the saved
    one, and the run refuses rather than describe the old configuration.
    """
    merged = {}
    for name in sorted(set(live) | set(saved)):
        entry = dict(saved.get(name) or {})
        fresh = {
            k: v for k, v in (live.get(name) or {}).items() if k in HTTP_PROBE_KEYS
        }
        differ = sorted(
            k
            for k in IDENTITY_KEYS
            if k in entry and k in fresh and entry[k] != fresh[k]
        )
        if differ:
            detail = "; ".join(
                f"{k}: saved {entry[k]!r}, live {fresh[k]!r}" for k in differ
            )
            raise SystemExit(
                f"the server facts describe a different {name!r} from the one "
                f"serving now ({detail}). The server was restarted or changed "
                "since scripts/server_facts.py ran; run it again on the server "
                "and copy the new file to the client."
            )
        entry.update(fresh)
        if entry:
            merged[name] = entry
    return merged


#: How each engine marks one server instance over HTTP (#948): the kind of
#: marker and the route that carries it. A `counter` only grows while one
#: server runs and starts over after a restart. A `start_time` is the server's
#: own start and must match exactly. An `uptime` is the server's own monotonic
#: uptime paired with the wall-clock capture time `at` (#1529 item 4): a
#: restart either lowers the uptime or shifts the derived start `at - value`
#: past `UPTIME_TOLERANCE_S`. An engine listed here refuses a remote batch
#: whose marker it cannot read, so its server must export metrics
#: (`METRICS_FLAGS`).
INSTANCE_PROBES: dict[str, tuple[str, str]] = {
    "tensorfold": ("counter", "/health"),  # requests_total, v0.6.0
    # One `process_start_time_seconds` line on /metrics, read live from the
    # two-Spark nightly fe4df3df (0.31.1rc1.dev296) on 2026-10-13: 22 s after
    # its launch, so it is the API server's start, not a worker's.
    "vllm": ("start_time", "/metrics"),
    # #1067: `qse_requests_total` on /metrics; its /health has only uptime.
    "tandemllm": ("counter", "/metrics"),
    # Live probe of b11700, 2026-10-24: /metrics has no start time, only
    # counters that start at 0 and grow. Needs `--metrics` on the server.
    "llama.cpp": ("counter", "/metrics"),
    # SGLang exports through prometheus_client's MultiProcessCollector alone
    # (sglang entrypoints/server_utils.py), so no `process_start_time_seconds`.
    # Each launch makes a new temporary metrics directory, so the request
    # counter starts over. Needs `--enable-metrics` on the server.
    "sglang": ("counter", "/metrics"),
    # Atlas (Enntity/atlas 7838b34c, the sparkglm pin): `atlas_requests_total`,
    # a process-wide IntCounter (crates/spark-server/src/metrics.rs), raised
    # once per chat, Responses or Anthropic request in chat_completions_inner.
    # The prometheus crate is built without its process collector, so there is
    # no start time. /metrics is always routed; no flag is needed.
    "atlas": ("counter", "/metrics"),
    # #1435: inkling2-exl3 299eeaf3 (server/i2_server.py) has no request
    # counter or start time. Its /health carries `stats`, whose `pre_tok` and
    # `dec_steps` start at 0 at launch and only grow; every request prefills
    # or decodes at least once, so their sum serves as the counter.
    "exllamav3": ("counter", "/health"),
    # #1459, #1529 item 4: NVIDIA Hyperflare v0.3.2+ (`helios/src/server.rs:614`
    # at `c0c4f798`) exports `flare_uptime_seconds` ("Seconds since the HTTP
    # listener started") on /metrics. Pairing it with the capture time `at`
    # catches a restart even after the new server handles as many requests as
    # the old one (the counter's weakness). /metrics is always routed; no flag
    # is needed.
    "hyperflare": ("uptime", "/metrics"),
    # #1790: SmallTide v0.4.3 has no /metrics and no start time. Its
    # /v1/tide/stats `prefix_cache` holds `live_hits`, `park_hits` and
    # `misses`; the scheduler adds 1 to exactly one of them per admitted
    # request, cache on or off, and they start at 0 at launch
    # (crates/smalltide-cli/src/serving_core.rs `PrefixStats` at 49959b5c).
    # Their sum is the request counter. No flag is needed.
    "smalltide": ("counter", "/v1/tide/stats"),
    # #1791: REXL3 v0.1.5 exports `rexl3_uptime_seconds` ("Seconds since the
    # process started", crates/server/src/http.rs `metrics` at 5b710c61), timed
    # from `gb_engine::boot::start()`, the first call of `serve_main`
    # (crates/server/src/main.rs). /metrics is always routed; it needs the API
    # key only when the server has one (crates/server/src/access.rs).
    "rexl3": ("uptime", "/metrics"),
    # #1792: tesserax v0.8.14 counts every request it reads and routes in
    # `tessera:http_requests_total` (frontend/http/src/lib.rs `REQUESTS` at
    # 76a511fe), probes included, and prints it from launch, 0 or not
    # (`text` in engine/settings/src/metrics.rs). /metrics is always routed
    # (frontend/routes/src/lib.rs `route`). Read from source only: no
    # tesserax server has run here yet.
    "tesserax": ("counter", "/metrics"),
}

#: Engines checked and found to publish no instance marker over HTTP (#948).
#: The facts record the reason and every row carries it as
#: `env.instance_unchecked`. A batch on one of these passes on that record. An
#: engine in neither table refuses: it has not been looked at, and a stack
#: must not skip the check by naming such an engine.
NO_INSTANCE_MARKER: dict[str, str] = {
    # ds4_server.c client_main at evanwtf/ds4 b3f50180ec: GET /v1/models and
    # /v1/models/<id> (with a constant `created`), and the POST /v1 routes.
    # No /health, /metrics, start time, uptime or request counter.
    "ds4": (
        "ds4-server answers only /v1/models (a constant `created`) and the "
        "POST /v1 routes; it publishes no start time or request counter, so "
        "a restart under the same model name is not detected (#948)"
    ),
}

#: The server flag that turns on the route an engine's marker lives on. Named
#: in the refusal, so the fix is in the message and not in someone's memory.
METRICS_FLAGS: dict[str, str] = {
    "llama.cpp": "--metrics",
    "sglang": "--enable-metrics",
    "tensorfold": "--metrics-open (native 1.0.x builds)",
}


def metrics_hint(engine: str) -> str:
    """A sentence on how to make `engine` export its marker, or ''."""
    flag = METRICS_FLAGS.get(engine)
    return f" Start the server with {flag} so it exports the marker." if flag else ""


#: A second route for an engine whose builds differ (#1066): the native
#: TensorFold 1.0.x server answers /health with only {"status": "ok"} and
#: keeps the same counter on /metrics as `tensorfold:requests_total` lines.
INSTANCE_FALLBACKS: dict[str, tuple[str, str]] = {
    "tensorfold": ("counter", "/metrics"),
}


#: A stronger marker that only some builds of an engine export (#1784), asked
#: first. A counter cannot see a restart once the new server has served as many
#: requests as the old one; a start time can. TensorFold zig exports
#: `tensorfold:process_start_time_seconds` (zig/src/server/load_metrics.zig:25
#: at 83b5b7f1). Builds before that file keep the counter and its weakness:
#: v0.6.0, v1.1.2, native 1.0.x and 1.1.3, and the Python builds.
INSTANCE_PREFERRED: dict[str, tuple[str, str]] = {
    "tensorfold": ("start_time", "/metrics"),
}


def parse_instance(kind: str, text: str) -> float | None:
    """The instance marker in a server's answer, or None if it is unreadable."""
    if kind == "start_time":
        return _start_time(text)
    if kind == "uptime":
        return _uptime(text)
    if kind != "counter":
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return _metrics_counter(text)
    value = data.get("requests_total") if isinstance(data, dict) else None
    if value is None and isinstance(data, dict):
        value = _stats_counter(data.get("stats"))
    if value is None and isinstance(data, dict) and "prefix_cache" in data:
        value = _tide_counter(data.get("prefix_cache"))
    # bool is an int in Python; a true/false counter is not a counter.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


#: Request counters by metric name: native TensorFold 1.0.x (#1066) and
#: TandemLLM (#1067). Matched by exact name, so a longer name is not counted.
#: llama.cpp (#948) has no request counter; `n_decode_total` counts its
#: decode calls, at least one per request. SGLang (#948) counts requests.
_COUNTER_NAMES = frozenset(
    {
        "tensorfold:requests_total",
        "qse_requests_total",
        "llamacpp:n_decode_total",
        "sglang:num_requests_total",
        "atlas_requests_total",
        "flare_http_requests_total",
        # #1792: tesserax v0.8.14.
        "tessera:http_requests_total",
    }
)

#: Read only when no `_COUNTER_NAMES` line is on the page. TensorFold zig
#: 46a08c18 (MiaAI's Bolt recipe, #1127) prints no `requests_total`; its
#: end-to-end latency histogram counts every answered request and only grows.
_FALLBACK_COUNTER_NAMES = frozenset({"tensorfold:e2e_request_latency_seconds_count"})

#: A gauge each server always prints, beside a counter it prints only after
#: the first request finishes: its presence means "this server, 0 requests".
#: TandemLLM restarted a moment ago has no `qse_requests_total` line (#1067).
#: SGLang's labelled request counter likewise has no sample before the first
#: request; its running-requests gauge marks the page as SGLang's. Atlas
#: registers `atlas_requests_total` lazily, on the first request; its
#: metrics_handler prints `atlas_kernel_lookups_unresolved` on every page.
_ZERO_MARKERS = frozenset(
    {
        "qse_requests_running",
        "sglang:num_running_reqs",
        "atlas_kernel_lookups_unresolved",
    }
)


#: The /health `stats` counters whose sum is the inkling2-exl3 marker (#1435).
_STATS_COUNTER_NAMES = ("pre_tok", "dec_steps")


def _stats_counter(stats: object) -> int | None:
    """The sum of the `_STATS_COUNTER_NAMES` ints in a /health `stats`, or None."""
    if not isinstance(stats, dict):
        return None
    values = [stats.get(name) for name in _STATS_COUNTER_NAMES]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
        return None
    return sum(v for v in values if isinstance(v, int))


#: SmallTide's per-request admission counters in /v1/tide/stats (#1790).
_TIDE_COUNTER_NAMES = ("live_hits", "park_hits", "misses")


def _tide_counter(prefix_cache: object) -> int | None:
    """The sum of SmallTide's `prefix_cache` admission counters, or None.

    All three must be present non-negative ints: a missing one means another
    build, whose sum would not count every request.
    """
    if not isinstance(prefix_cache, dict):
        return None
    values = [prefix_cache.get(name) for name in _TIDE_COUNTER_NAMES]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
        return None
    return sum(v for v in values if isinstance(v, int))


def _metrics_counter(metrics: str) -> int | None:
    """The sum of request-counter lines on a Prometheus page, or None.

    Each server splits the counter by labels (TensorFold by API key and
    status, TandemLLM by finish reason); every series only grows while one
    server runs, so their sum does too.
    """
    total, found, fresh = 0, False, False
    for line in metrics.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(None, 1)[0] if line.strip() else ""
        fresh = fresh or name in _ZERO_MARKERS
        if name not in _COUNTER_NAMES:
            continue
        try:
            total += int(float(line.rsplit(None, 1)[1]))
        except (IndexError, ValueError):
            return None
        found = True
    if not found and fresh:
        return 0
    if not found:
        return _fallback_counter(metrics)
    return total


def _fallback_counter(metrics: str) -> int | None:
    """The sum of `_FALLBACK_COUNTER_NAMES` lines, or None if there are none."""
    total, found = 0, False
    for line in metrics.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.split("{", 1)[0].split(None, 1)[0] not in _FALLBACK_COUNTER_NAMES:
            continue
        try:
            total += int(float(line.rsplit(None, 1)[1]))
        except (IndexError, ValueError):
            return None
        found = True
    return total if found else None


#: Monotonic uptime gauges on /metrics (#1529 item 4). Paired with capture
#: timestamp `at`, the derived start `at - value` moves on every restart.
_UPTIME_NAMES = frozenset({"flare_uptime_seconds", "rexl3_uptime_seconds"})

#: Max shift allowed in `at - uptime` before declaring a restart (#1529 item 4).
#: Covers whole-second gauge truncation, HTTP round-trip, and minor NTP skew
#: between the server and client hosts while catching any real server relaunch.
UPTIME_TOLERANCE_S = 15.0


def _uptime(metrics: str) -> float | None:
    """Monotonic uptime gauge in seconds from a Prometheus page, or None.

    Zero is valid (a server in its first second). Duplicate, absent, negative,
    or non-finite readings are refused as unreadable.
    """
    found: list[float] = []
    for line in metrics.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, value = line.partition(" ")
        if name.split("{", 1)[0] in _UPTIME_NAMES:
            try:
                parsed = float(value.split()[0])
            except (ValueError, IndexError):
                return None
            if not math.isfinite(parsed) or parsed < 0:
                return None
            found.append(parsed)
    if len(found) != 1:
        return None
    return found[0]


_START_TIME_NAMES = frozenset(
    {"process_start_time_seconds", "tensorfold:process_start_time_seconds"}
)


def _start_time(metrics: str) -> float | None:
    """The server process's start from a Prometheus text page, or None.

    The API server's own start, in Unix seconds: one value per server
    instance, and a new one after a restart. Two values, as a multiprocess
    export could give, are refused as unreadable rather than one picked.
    """
    found = []
    for line in metrics.splitlines():
        name, _, value = line.partition(" ")
        if name.split("{", 1)[0] in _START_TIME_NAMES:
            try:
                found.append(float(value.split()[0]))
            except (ValueError, IndexError):
                return None
    if len(found) != 1 or found[0] <= 0:
        return None
    return found[0]


def _fetch(url: str, timeout: float, token: str | None = None) -> str:
    # #1308: a server started with an API key answers /health and /metrics
    # 401 without it, so the marker reads as "not answered" and the batch is
    # refused. Send the backend's token when it has one.
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw: bytes = resp.read()
        return raw.decode("utf-8", "replace")


def read_instance(
    base_url: str,
    engine: str,
    fetch: Callable[[str, float], str] | None = None,
    timeout: float = 5.0,
    token: str | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """The live instance marker of the server at `base_url`, or None.

    None means nobody has classified the engine. An engine with no marker
    (`NO_INSTANCE_MARKER`) gets `kind: "none"` and the reason. A marker the
    server does not answer is recorded with `value: None`, so the check
    refuses rather than passes.
    """
    if engine in NO_INSTANCE_MARKER:
        return {
            "engine": engine,
            "kind": "none",
            "value": None,
            "reason": NO_INSTANCE_MARKER[engine],
        }
    probe = INSTANCE_PROBES.get(engine)
    if probe is None:
        return None
    kind, route = probe
    if fetch is None:  # looked up at call time, so a test can stub it

        def fetch(url: str, timeout: float) -> str:
            return _fetch(url, timeout, token)

    parts = urllib.parse.urlsplit(base_url)

    def page(route: str) -> str:
        """The route's text, or "" (which holds no marker) if it fails."""
        url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, route, "", ""))
        try:
            return fetch(url, timeout)
        except (OSError, urllib.error.URLError, ValueError):
            return ""

    # One entry per request: the route, and the kinds its page can hold, best
    # first. The last request reads the preferred kind again, so one failed
    # request does not turn a start time into a counter and refuse a healthy
    # server for a marker of another kind.
    asks = [(route, [kind])]
    fallback = INSTANCE_FALLBACKS.get(engine)
    if fallback is not None and fallback[0] == kind:
        asks.append((fallback[1], [kind]))
    preferred = INSTANCE_PREFERRED.get(engine)
    if preferred is not None:
        for asked_route, kinds in asks:
            if asked_route == preferred[1]:
                kinds.insert(0, preferred[0])
        asks.insert(0, (preferred[1], [preferred[0]]))
    value = None
    for asked_route, kinds in asks:
        text = page(asked_route)
        for candidate in kinds:
            value = parse_instance(candidate, text)
            if value is not None:
                kind = candidate
                break
        if value is not None:
            break
    record: dict[str, object] = {"engine": engine, "kind": kind, "value": value}
    if kind == "uptime" and value is not None:
        record["at"] = round(time.time() if now is None else now, 3)
    return record


def instance_mismatch(
    saved: dict[str, Any] | None, live: dict[str, Any] | None, engine: str
) -> str | None:
    """Why `live` is not the server instance `saved` describes, or None."""
    if engine in NO_INSTANCE_MARKER:
        if saved and saved.get("kind") == "none":
            return None
        return (
            f"the server facts carry no {engine} instance record (#948); run "
            "scripts/server_facts.py on the server again and copy the new file "
            "to the client"
        )
    if engine not in INSTANCE_PROBES:
        return (
            f"no instance check is defined for engine {engine!r} (#948): add a "
            "probe to remote.INSTANCE_PROBES, or the reason it has none to "
            "remote.NO_INSTANCE_MARKER"
        )
    if not saved or saved.get("value") is None:
        return (
            f"the server facts carry no {engine} instance marker (#948); run "
            "scripts/server_facts.py on the server again and copy the new file "
            "to the client"
        )
    if not live or live.get("value") is None:
        return f"cannot read the live {engine} instance marker (#948).{metrics_hint(engine)}"
    if saved.get("kind") != live.get("kind"):
        return (
            f"the server facts record a {saved.get('kind')!r} marker, but {engine} "
            f"answers with a {live.get('kind')!r} one (#948). Bring the checkouts "
            "on the server and the client to the same commit, run "
            "scripts/server_facts.py again on the server, and copy the new file "
            "to the client."
        )
    if saved.get("kind") == "start_time" and live["value"] != saved["value"]:
        return (
            f"the {engine} server restarted since scripts/server_facts.py ran: "
            f"it started at {saved['value']:.0f} then and at {live['value']:.0f} "
            "now (#948). Run it again on the server and copy the new file to "
            "the client."
        )
    if saved.get("kind") == "counter" and live["value"] < saved["value"]:
        return (
            f"the {engine} server restarted since scripts/server_facts.py ran: "
            f"its request counter went from {saved['value']} to {live['value']} "
            "(#948). Run it again on the server and copy the new file to the client."
        )
    if saved.get("kind") == "uptime":
        if live["value"] < saved["value"]:
            return (
                f"the {engine} server restarted since scripts/server_facts.py ran: "
                f"its uptime went from {saved['value']:.0f} s to {live['value']:.0f} s "
                "(#1529). Run it again on the server and copy the new file to the client."
            )
        saved_at, live_at = saved.get("at"), live.get("at")
        if (
            isinstance(saved_at, bool)
            or not isinstance(saved_at, (int, float))
            or isinstance(live_at, bool)
            or not isinstance(live_at, (int, float))
        ):
            return (
                f"the {engine} uptime marker carries no capture timestamp (#1529); "
                "run scripts/server_facts.py again on the server and copy the new "
                "file to the client"
            )
        shift = (live_at - live["value"]) - (saved_at - saved["value"])
        if abs(shift) > UPTIME_TOLERANCE_S:
            return (
                f"the {engine} server restarted since scripts/server_facts.py ran: "
                f"its derived start shifted by {shift:+.0f} s "
                f"(uptime {saved['value']:.0f} s -> {live['value']:.0f} s, #1529). "
                "Run it again on the server and copy the new file to the client."
            )
    return None


def check_instance(
    facts: dict[str, Any],
    backends: dict[str, dict[str, Any]],
    fetch: Callable[[str, float], str] | None = None,
) -> None:
    """Refuse when the server answering is not the one the facts describe (#948).

    The HTTP identity check in `merge_servers` compares only what the server
    advertises, and a server restarted under the same name with other flags
    advertises the same. A restart resets its instance marker.
    """
    for name, spec in backends.items():
        engine = str(spec.get("engine", ""))
        live = read_instance(
            str(spec.get("base_url", "")),
            engine,
            fetch,
            token=spec.get("auth_token") or None,
        )
        if why := instance_mismatch(facts.get("instance"), live, engine):
            raise SystemExit(f"backend {name!r}: {why}")
        if engine in NO_INSTANCE_MARKER:
            logger.warning(
                "backend %r: restart not checked: %s", name, NO_INSTANCE_MARKER[engine]
            )


def stamp(env: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """`env` re-described for a remote run: server hardware, client kept aside.

    `env` arrives holding the client's machine facts. They move to
    `env["client_machine"]`; the server's hardware facts and its engine
    provenance (from `scripts/server_facts.py`) take their place, so the row's
    hardware identity is the server's and it belongs in the server's ledger.

    Raises SystemExit when the live server disagrees with the saved facts
    (`merge_servers`).
    """
    out = {
        k: v
        for k, v in env.items()
        if k not in CLIENT_ENGINE_KEYS and not k.startswith("digest_")
    }
    # "client_image" travels with the client's facts or the grouping key reads
    # None for it and a containerised row pools with a bare-metal one (#611).
    out["client_machine"] = {
        k: env[k]
        for k in (
            *SERVER_FACT_KEYS,
            "confinement",
            "client_image",
            "client_mem_cap_gib",
        )
        if k in env
    }
    out.pop("client_image", None)
    out.pop("client_mem_cap_gib", None)
    for key in SERVER_FACT_KEYS:
        out.pop(key, None)
    for key, value in (facts.get("env") or {}).items():
        if key not in CLIENT_KEYS and value is not None:
            out[key] = value
    out.update(
        {k: v for k, v in (facts.get("facts") or {}).items() if k in SERVER_FACT_KEYS}
    )
    servers = merge_servers(
        env.get("servers") or {}, (facts.get("env") or {}).get("servers") or {}
    )
    out.pop("servers", None)
    if servers:
        out["servers"] = servers
    # The client probed for engines it cannot see and stamped
    # `<engine>_version: unknown` (#320's loud fallback). The server has since
    # answered, so drop an "unknown" the server's own env contradicts -- a row
    # carrying both `sglang` and `sglang_version: unknown` says two things.
    for key in [k for k in out if k.endswith("_version")]:
        engine = key.removesuffix("_version")
        if out.get(key) == "unknown" and out.get(engine):
            del out[key]
    out["topology"] = "remote"
    out["server_machine"] = facts.get("directory")
    if started := series_started_at():
        out["series_started_at"] = started
    return out


def topology_mismatch(
    backends: dict[str, dict[str, Any]], remote_mode: bool
) -> list[str]:
    """Backends whose declared `topology` does not match this run.

    A remote row and a local row of the same backend name would pool in every
    table keyed by backend (`gen_tables`, `reco_rows`), although they measure
    different things: a remote trial carries the LAN and the client's CPU. So a
    remote run needs a backend declared `topology = "remote"` in `tasks.toml`,
    and a local run refuses one.
    """
    want = "remote" if remote_mode else None
    return sorted(n for n, b in backends.items() if (b.get("topology") or None) != want)


def results_path(repo: pathlib.Path, facts: dict[str, Any]) -> pathlib.Path:
    """The server's ledger: rows describe the server, so they live there."""
    return repo / "hardware" / str(facts["directory"]) / "results.jsonl"


def tier_mismatch(backend: str, spec: dict[str, Any], directory: str) -> str | None:
    """None if `directory` is the machine that owns `backend`'s tier, else why not.

    The facts name the ledger, and a row in the wrong one cannot be repaired.
    Facts taken without `--cluster-peer` name the single Spark, because the
    head node probes the same either way, so a two-node backend's rows would
    join the single-Spark ledger. The foreign-hardware check cannot see it:
    the hardware facts are the head's in both cases (#647). So the tier, which
    `tasks.toml` declares per backend and `scripts/machines.py` maps to one
    machine, must match the machine the facts name.

    A machine outside the registry, with a tier no registered machine owns, is
    not judged: there is nothing to compare it against.
    """
    import sys

    scripts = str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import machines

    tier = spec.get("tier") or None
    owners = sorted(m.directory for m in machines.MACHINES if m.tier == tier)
    here = machines.by_directory(directory)
    if here is not None and here.tier == tier:
        return None
    if here is None and (tier is None or not owners):
        return None
    if not owners:
        return (
            f"backend {backend!r} declares tier {tier!r}, which no registered "
            f"machine carries, but the server facts name {directory}"
        )
    # A cluster's directory is its node's plus `-x<nodes>` (cluster_id).
    hint = (
        " Pass --cluster-peer <peer> to scripts/server_facts.py for a multi-node "
        "server."
        if any(re.search(r"-x\d+$", o) for o in owners)
        else " Regenerate the facts without --cluster-peer for a one-node server."
    )
    return (
        f"backend {backend!r} declares tier {tier!r}, whose rows belong in "
        f"{', '.join(owners)}, but the server facts name {directory}.{hint}"
    )
