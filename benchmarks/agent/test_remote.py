"""Remote mode: harness on a client, model on another machine. #562"""

from __future__ import annotations

import io
import pathlib
import sys
import types
import urllib.request

import pytest
import remote
import run

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
import memory_gate

NODE = """\
# HELP node_memory_MemAvailable_bytes Memory information field MemAvailable_bytes.
node_memory_MemAvailable_bytes 2.5832173568e+10
node_memory_MemFree_bytes 9.154465792e+09
node_memory_MemTotal_bytes 1.30663165952e+11
"""


def test_a_loopback_url_points_at_the_server_and_keeps_its_port():
    assert remote.rewrite_url("http://127.0.0.1:8030", "srv") == "http://srv:8030"
    assert remote.rewrite_url("http://localhost:8888/v1", "srv") == "http://srv:8888/v1"


def test_a_non_loopback_url_is_left_alone():
    assert remote.rewrite_url("https://api.example.com/v1", "srv") == (
        "https://api.example.com/v1"
    )
    assert remote.rewrite_url(None, "srv") is None


def test_every_url_a_backend_carries_is_rewritten():
    backend = {
        "base_url": "http://127.0.0.1:8030",
        "props_url": "http://127.0.0.1:8020/props",
        "model": "m",
    }
    out = remote.rewrite(backend, "srv")
    assert out["base_url"] == "http://srv:8030"
    assert out["props_url"] == "http://srv:8020/props"
    assert out["model"] == "m"
    assert backend["base_url"] == "http://127.0.0.1:8030"  # the original is untouched


def test_node_exporter_memory_is_read_in_gib():
    got = remote.parse_node_meminfo(NODE)
    assert round(got["MemAvailable"], 1) == 24.1
    assert round(got["MemTotal"], 1) == 121.7


def test_stamp_makes_the_row_the_servers_and_keeps_the_client_aside():
    env = {
        "arch": "x86_64",
        "cpu": "Intel(R) Core(TM) i3-7100 CPU @ 3.90GHz",
        "memory_gib": 15.0,
        "confinement": "bwrap",
        "opencode": "1.18.31",
        "harness_head": "abc1234",
        "vllm": None,
    }
    facts = {
        "directory": "Cortex-X925-128GB-GB10",
        "facts": {"arch": "aarch64", "memory_gib": 121.7, "gpu": "NVIDIA GB10"},
        "env": {
            "vllm": "0.29.0",
            "server_argv": "vllm serve m",
            "opencode": "9.9.9",  # the server's own client version must not win
            "harness_head": "zzz9999",
        },
    }
    out = remote.stamp(env, facts)
    assert out["arch"] == "aarch64" and out["memory_gib"] == 121.7
    assert "cpu" not in out  # the server did not report one; the client's must not stay
    assert out["client_machine"]["arch"] == "x86_64"
    assert out["client_machine"]["confinement"] == "bwrap"
    assert out["vllm"] == "0.29.0" and out["server_argv"] == "vllm serve m"
    assert out["opencode"] == "1.18.31" and out["harness_head"] == "abc1234"
    assert out["topology"] == "remote"
    assert out["server_machine"] == "Cortex-X925-128GB-GB10"
    assert "series_started_at" not in out


def test_stamp_records_series_started_at_when_set(monkeypatch):
    """#1608: a multi-trial series writes its start timestamp onto every remote row."""
    started = "2026-12-01T17:20:00-05:00"
    monkeypatch.setenv(remote.ENV_SERIES_STARTED_AT, started)
    out = remote.stamp(
        {"arch": "x86_64", "opencode": "2.0.0"},
        {
            "directory": "Cortex-X925-128GB-GB10",
            "facts": {"arch": "aarch64"},
            "env": {},
        },
    )
    assert out["series_started_at"] == started
    monkeypatch.delenv(remote.ENV_SERIES_STARTED_AT, raising=False)
    out2 = remote.stamp(
        {"arch": "x86_64", "opencode": "2.0.0"},
        {
            "directory": "Cortex-X925-128GB-GB10",
            "facts": {"arch": "aarch64"},
            "env": {},
        },
    )
    assert "series_started_at" not in out2


def test_rows_go_to_the_servers_ledger():
    path = remote.results_path(
        pathlib.Path("/repo"), {"directory": "Cortex-X925-128GB-GB10"}
    )
    assert path == pathlib.Path("/repo/hardware/Cortex-X925-128GB-GB10/results.jsonl")


def test_no_server_host_means_a_local_run(monkeypatch):
    monkeypatch.delenv(remote.ENV_HOST, raising=False)
    assert remote.host() is None


def test_mem_available_reads_the_server_in_remote_mode(monkeypatch):
    monkeypatch.setenv(remote.ENV_HOST, "srv")
    monkeypatch.setattr(remote, "mem_available_gib", lambda server: 42.0)
    assert run.mem_available_gib() == 42.0


def test_the_worker_is_found_in_the_server_facts(monkeypatch):
    """#680 finding 9: the memory gates read the head only."""
    monkeypatch.setattr(remote, "server_facts", lambda: {"peer_host": "w.lan"})
    assert remote.peer_host() == "w.lan"
    monkeypatch.setattr(remote, "server_facts", lambda: {"directory": "x"})
    assert remote.peer_host() is None
    monkeypatch.setattr(remote, "server_facts", lambda: None)
    assert remote.peer_host() is None


def test_mem_available_is_the_tighter_node_on_a_cluster(monkeypatch):
    """A two-node recipe can exhaust the worker while the head has room; the
    OOM killer then takes the worker's sshd mid-run (#680 finding 9)."""
    monkeypatch.setenv(remote.ENV_HOST, "head")
    monkeypatch.setattr(remote, "peer_host", lambda: "worker")
    avail = {"head": 30.0, "worker": 6.5}
    monkeypatch.setattr(remote, "mem_available_gib", lambda s: avail[s])
    assert run.mem_available_gib() == 6.5


def test_an_unreadable_worker_does_not_hide_the_head(monkeypatch):
    monkeypatch.setenv(remote.ENV_HOST, "head")
    monkeypatch.setattr(remote, "peer_host", lambda: "worker")
    avail = {"head": 30.0, "worker": None}
    monkeypatch.setattr(remote, "mem_available_gib", lambda s: avail[s])
    assert run.mem_available_gib() == 30.0


def test_memory_gate_reads_the_tightest_of_several_exporters(monkeypatch):
    import urllib.request

    texts = {
        "http://head:9100/metrics": NODE,
        "http://worker:9100/metrics": NODE.replace("2.5832173568e+10", "5.0e+09"),
    }
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda url, timeout=5: io.BytesIO(texts[url].encode()),
    )
    monkeypatch.setattr(memory_gate, "NODE_EXPORTERS", list(texts))
    assert memory_gate._meminfo()["avail_gib"] == 4.7


def test_the_headroom_gate_ignores_the_client_cap_in_remote_mode(monkeypatch):
    """The trial's memory is on the client, so it cannot push the server down."""
    monkeypatch.setenv(remote.ENV_HOST, "srv")
    monkeypatch.setattr(run, "mem_available_gib", lambda: 20.0)
    monkeypatch.setattr(run, "CLIENT_MEM_CAP_GIB", 24.0)
    args = types.SimpleNamespace(memory_gate_gib=18, server_floor_gib=13)
    # Locally this would be 20 - 24 - 13 < 0 and refuse; remotely it is 20 - 13.
    assert run._headroom_gate(args) == 7.0


def test_memory_gate_reads_a_node_exporter(monkeypatch):
    import urllib.request

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda url, timeout=5: io.BytesIO(NODE.encode())
    )
    got = memory_gate._node_exporter_meminfo("http://srv:9100/metrics")
    assert got["avail_gib"] == 24.1 and got["total_gib"] == 121.7


def test_the_cluster_is_busy_while_either_gpu_is(monkeypatch):
    """#680 finding 10: the idle-stall watchdog read the head's GPU only. The
    busier node decides, so a run is idle only when both GPUs are."""
    watts: dict[str, float | None] = {"head": 4.0, "worker": 38.0}
    monkeypatch.setattr(remote, "gpu_watts", lambda server, timeout=5.0: watts[server])
    assert remote.cluster_gpu_watts(["head", "worker"]) == 38.0
    watts["worker"] = None
    assert remote.cluster_gpu_watts(["head", "worker"]) == 4.0
    watts["head"] = None
    # Unknown, never idle: the watchdog holds on None.
    assert remote.cluster_gpu_watts(["head", "worker"]) is None


def test_the_watchdog_samples_every_server_node(monkeypatch):
    monkeypatch.setenv(remote.ENV_HOST, "head")
    monkeypatch.setattr(remote, "peer_host", lambda: "worker")
    assert run._server_nodes() == ["head", "worker"]


def test_the_servers_gpu_power_is_read_from_dcgm():
    text = (
        'DCGM_FI_DEV_POWER_USAGE{gpu="0",modelName="NVIDIA GB10"} 9.823000\n'
        'DCGM_FI_DEV_GPU_TEMP{gpu="0"} 38\n'
    )
    assert remote.parse_dcgm_watts(text) == 9.823
    assert remote.parse_dcgm_watts("nothing here\n") is None


def test_in_sandbox_layout_the_tripwire_watches_the_harness_clone(
    monkeypatch, tmp_path
):
    """Not the operator's checkout, which the trial never touches (#146, #562)."""
    clone = tmp_path / "sandbox" / "gmail-archive"
    (clone / ".git").mkdir(parents=True)
    monkeypatch.setattr(run, "SANDBOX_ROOT", tmp_path / "sandbox")
    operator = tmp_path / "git" / "gmail-archive"
    assert run.guarded_repo(operator, "sandbox") == clone
    assert run.guarded_repo(operator, "legacy") == operator


def test_topology_must_match_the_run():
    backends = {"local": {}, "far": {"topology": "remote"}}
    assert remote.topology_mismatch(backends, remote_mode=True) == ["local"]
    assert remote.topology_mismatch(backends, remote_mode=False) == ["far"]


def test_every_remote_backend_has_a_local_twin_with_the_same_model():
    """A remote backend is the same config reached from elsewhere (#562)."""
    import tomllib

    cfg = tomllib.loads((pathlib.Path(run.__file__).parent / "tasks.toml").read_text())
    for name, b in cfg["backend"].items():
        if b.get("topology") == "remote":
            assert b.get("model"), name
            assert b.get("base_url", "").startswith("http://127.0.0.1"), name


def test_an_unknown_the_server_contradicts_is_dropped():
    """The client cannot see the server's engine; the server just said (#562)."""
    env = {"sglang_version": "unknown", "ds4_version": "unknown"}
    facts = {"directory": "d", "env": {"sglang": "0.0.0.dev1+g708f51e44"}}
    out = remote.stamp(env, facts)
    assert "sglang_version" not in out
    assert out["sglang"] == "0.0.0.dev1+g708f51e44"
    # An engine the server said nothing about keeps its honest "unknown".
    assert out["ds4_version"] == "unknown"


def test_the_client_image_travels_with_the_clients_facts():
    """#611: without this the grouping key reads None for client_image and a
    containerised row pools with a bare-metal one from the same box."""
    env = {
        "arch": "x86_64",
        "cpu": "Intel(R) Core(TM) i3-7100 CPU @ 3.90GHz",
        "memory_gib": 15.0,
        "confinement": "bwrap",
        "client_image": "opencode=1.18.31 uv=0.12.13 python=3.14.4",
    }
    out = remote.stamp(env, {"directory": "d", "facts": {"arch": "aarch64"}})
    assert out["client_machine"]["client_image"].startswith("opencode=1.18.31")
    assert "client_image" not in out


def test_the_client_memory_cap_is_stamped_and_travels_with_the_client():
    """#477: the cap decides which tasks finish, so a row must say which one.

    `mbox-scan` peaks at 17.1 GiB on the desktop: excluded at 16, completes at
    24. Two arms taken at different caps are not one sample, and until this
    they were indistinguishable in the ledger.
    """
    env = {
        "arch": "x86_64",
        "cpu": "AMD Ryzen 9 7900X 12-Core Processor",
        "confinement": "bwrap",
        "client_mem_cap_gib": 8.0,
    }
    facts = {"directory": "d", "facts": {"arch": "aarch64"}}
    out = remote.stamp(env, facts)
    assert out["client_machine"]["client_mem_cap_gib"] == 8.0
    # It describes the CLIENT, so it must not be left at the top level, where
    # the row's own hardware identity lives.
    assert "client_mem_cap_gib" not in out


def test_two_caps_are_two_clients():
    """The whole point: the same box at two caps must not pool into one cell."""
    import results

    def row(cap):
        return {
            "env": {
                "topology": "remote",
                "client_machine": {
                    "arch": "x86_64",
                    "cpu": "AMD Ryzen 9 7900X 12-Core Processor",
                    "memory_gib": 30.5,
                    "confinement": "bwrap",
                    "client_image": None,
                    "client_mem_cap_gib": cap,
                },
            }
        }

    assert results.client_identity(row(8.0)) != results.client_identity(row(24.0))
    assert results.client_label(row(8.0)).endswith("@8g")
    assert results.client_label(row(24.0)).endswith("@24g")


def test_the_stamped_default_matches_the_cap_the_harness_enforces():
    """preflight reads the env; run owns the constant. They must not drift."""
    import preflight

    assert preflight.client_mem_cap_gib() == run.CLIENT_MEM_CAP_GIB


def test_a_disabled_cap_is_not_stamped(monkeypatch):
    """`0` disables the cap, and "no cap" is not the same fact as "24 GiB"."""
    import preflight

    monkeypatch.setenv("LOCAL_LLM_CLIENT_MEM_CAP_GIB", "0")
    assert preflight.client_mem_cap_gib() is None
    assert "client_mem_cap_gib" not in preflight.machine_facts()


def test_the_servers_own_cap_never_lands_on_a_remote_row():
    """#477 regression: the server reports a cap too, and it is not the client's.

    `server_facts.py` runs `preflight.machine_facts()` ON THE SERVER, so the
    facts file carries that box's `client_mem_cap_gib`. `stamp` copies every
    server-env key it does not recognise to the row's top level, so the
    server's 24 GiB landed on a row whose client ran at 8 -- caught live on
    the first GLM-5.3-Flash EXL3 trial.
    """
    env = {
        "arch": "x86_64",
        "cpu": "Intel(R) Core(TM) i3-7100 CPU @ 3.90GHz",
        "confinement": "bwrap",
        "client_mem_cap_gib": 8.0,
        "client_image": "opencode=1.18.31",
    }
    facts = {
        "directory": "d",
        "facts": {"arch": "aarch64"},
        # what the SERVER's own machine_facts() reports
        "env": {"client_mem_cap_gib": 24.0, "vllm": "0.29.0"},
    }
    out = remote.stamp(env, facts)
    assert out["client_machine"]["client_mem_cap_gib"] == 8.0
    assert "client_mem_cap_gib" not in out, "the server's cap leaked onto the row"
    assert "client_image" not in out
    assert out["vllm"] == "0.29.0"


# --- tier vs ledger (#647): the facts' machine must own the backend's tier --


def test_a_cluster_backend_on_single_spark_facts_is_refused():
    """Facts taken without --cluster-peer name the single Spark. A two-node
    backend's rows would then join that ledger, and the foreign-hardware
    check cannot see it: the head node's facts are the same either way."""
    why = remote.tier_mismatch(
        "pair", {"tier": "gb10-spark-x2"}, "Cortex-X925-128GB-GB10"
    )
    assert why and "Cortex-X925-128GB-GB10-x2" in why and "--cluster-peer" in why


def test_a_single_spark_backend_on_cluster_facts_is_refused():
    why = remote.tier_mismatch(
        "single", {"tier": "gb10-spark"}, "Cortex-X925-128GB-GB10-x2"
    )
    assert why and "Cortex-X925-128GB-GB10" in why


def test_a_backend_on_its_own_machine_passes():
    assert (
        remote.tier_mismatch(
            "pair", {"tier": "gb10-spark-x2"}, "Cortex-X925-128GB-GB10-x2"
        )
        is None
    )
    assert (
        remote.tier_mismatch("single", {"tier": "gb10-spark"}, "Cortex-X925-128GB-GB10")
        is None
    )


def test_an_unregistered_server_with_an_unowned_tier_is_not_judged():
    """Anyone may run this code; a machine we do not manage has no tier to
    compare, and refusing it would say nothing about its rows."""
    assert remote.tier_mismatch("b", {}, "Some-Other-Box") is None


def test_every_remote_row_already_sits_in_its_tiers_ledger():
    """The rule matches every remote row on record, so it refuses nothing that
    was ever accepted."""
    import json
    import tomllib

    repo = pathlib.Path(run.__file__).resolve().parents[2]
    cfg = tomllib.loads((repo / "benchmarks" / "agent" / "tasks.toml").read_text())
    for ledger in sorted((repo / "hardware").glob("*/results.jsonl")):
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            env = row.get("env") or {}
            spec = cfg["backend"].get(row.get("backend"))
            if env.get("topology") != "remote" or spec is None:
                continue
            assert (
                remote.tier_mismatch(row["backend"], spec, ledger.parent.name) is None
            )


# --- live server identity vs saved facts (finding 3 of the 2026-10-05 review) --


def test_saved_facts_cannot_overwrite_a_different_live_server():
    """The facts are reusable for six hours. A server restarted on other
    weights under the same backend name must not be described by the old
    file: the live probe disagrees, so the run refuses."""
    env = {"servers": {"b": {"served_model_id": "glm-new", "sampling": {}}}}
    facts = {
        "directory": "d",
        "env": {"servers": {"b": {"served_model_id": "glm-old", "sampling": {}}}},
    }
    with pytest.raises(SystemExit) as exc:
        remote.stamp(env, facts)
    assert "served_model_id" in str(exc.value)
    assert "glm-new" in str(exc.value) and "glm-old" in str(exc.value)


def test_the_live_probe_wins_and_the_servers_own_build_is_kept():
    """HTTP answers are live; the build identity is only visible on the server.
    The client's engine identity describes the client's disk, and goes."""
    env = {
        "servers": {
            "b": {
                "served_model_id": "m",
                "context_length": 131072,
                "engine_name": "vllm",
                "engine_version": "0.0.1-on-the-client",
            }
        }
    }
    facts = {
        "directory": "d",
        "env": {
            "servers": {
                "b": {
                    "served_model_id": "m",
                    "engine_name": "vllm",
                    "engine_version": "0.29.0",
                }
            }
        },
    }
    out = remote.stamp(env, facts)
    assert out["servers"] == {
        "b": {
            "served_model_id": "m",
            "context_length": 131072,
            "engine_name": "vllm",
            "engine_version": "0.29.0",
        }
    }


# --- client engine provenance (finding 4 of the 2026-10-05 review) ----------


def test_client_engine_provenance_never_lands_on_a_remote_row():
    """The client probed its own disk and process table. A vLLM venv or a
    `vllm serve` on the client says nothing about the server, and must not
    erase the server's own honest `unknown` either."""
    env = {
        "vllm": "0.11.0",
        "vllm_torch": "2.9.0",
        "server_argv": "vllm serve some-client-model",
        "llamacpp_head": "c0ffee1",
        "digest_b": "sha256:client",
        "opencode": "1.18.34",
    }
    facts = {"directory": "d", "env": {"vllm_version": "unknown"}}
    out = remote.stamp(env, facts)
    for key in ("vllm", "vllm_torch", "server_argv", "llamacpp_head", "digest_b"):
        assert key not in out, key
    assert out["vllm_version"] == "unknown"
    assert out["opencode"] == "1.18.34"


# --- #948: a server restarted under the same name ---------------------------

#: Trimmed from a live TensorFold v0.6.0 server, 2026-10-08.
TF_HEALTH = (
    '{"ok": true, "backend": "tensorfold", "busy": false, "requests_running": 0, '
    '"requests_total": 2304, "rounds_total": 309914, "context_length": 1048576}'
)


def test_tensorfold_health_yields_its_request_counter():
    assert remote.parse_instance("counter", TF_HEALTH) == 2304


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[]",
        '{"ok": true}',
        '{"requests_total": "many"}',
        '{"requests_total": -1}',
        '{"requests_total": true}',
    ],
)
def test_an_unreadable_health_answer_yields_no_value(text):
    assert remote.parse_instance("counter", text) is None


def test_read_instance_asks_the_health_route_at_the_server_root():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return TF_HEALTH

    got = remote.read_instance("http://srv:8888/v1", "tensorfold", fetch)
    # /metrics first, for a start time (#1784); this build has none.
    assert asked == ["http://srv:8888/metrics", "http://srv:8888/health"]
    assert got == {"engine": "tensorfold", "kind": "counter", "value": 2304}


def test_fetch_sends_the_backend_token_when_it_has_one(monkeypatch):
    # #1308: a keyed server answers the marker routes 401 without it.
    seen = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return TF_HEALTH.encode()

    def urlopen(req, timeout):
        seen.append(req.get_header("Authorization"))
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    got = remote.read_instance("http://srv:8888/v1", "tensorfold", token="local")
    assert set(seen) == {"Bearer local"}
    assert got == {"engine": "tensorfold", "kind": "counter", "value": 2304}
    remote.read_instance("http://srv:8888/v1", "tensorfold")
    assert seen[-1] is None


def test_read_instance_records_a_failed_probe_as_no_value():
    def fetch(url, timeout):
        raise OSError("connection refused")

    got = remote.read_instance("http://srv:8888", "tensorfold", fetch)
    assert got == {"engine": "tensorfold", "kind": "counter", "value": None}


#: Trimmed from a live native TensorFold 1.0.9 CUDA server, 2026-10-14 (#1066).
#: Its /health answers only {"status": "ok"}; the counter is on /metrics.
TF_NATIVE_METRICS = """\
# HELP tensorfold:requests_total Requests answered.
tensorfold:requests_total{key="cli-1",status="200"} 6
tensorfold:requests_total{key="unauthenticated",status="200"} 2
tensorfold:requests_total{key="unauthenticated",status="401"} 408
tensorfold:requests_running 0
tensorfold:prompt_tokens_total 81
"""


def test_native_tensorfold_metrics_yield_the_summed_request_counter():
    assert remote.parse_instance("counter", TF_NATIVE_METRICS) == 416


def test_a_metrics_page_without_the_request_counter_yields_no_value():
    assert remote.parse_instance("counter", "tensorfold:requests_running 0\n") is None


#: Trimmed from a live TensorFold zig 46a08c18 server (MiaAI's Bolt recipe),
#: 2026-10-18 (#1127). It prints no `tensorfold:requests_total` line; the
#: end-to-end latency histogram counts every answered request instead.
TF_ZIG_BOLT_METRICS = """\
tensorfold:requests_running 0
tensorfold:request_latency_seconds_count 4
tensorfold:e2e_request_latency_seconds_bucket{le="+Inf"} 4
tensorfold:e2e_request_latency_seconds_count 4
tensorfold:e2e_request_latency_seconds_sum 3.1
tensorfold:prompt_tokens_total 81
"""


def test_a_build_without_requests_total_counts_its_e2e_latency_histogram():
    assert remote.parse_instance("counter", TF_ZIG_BOLT_METRICS) == 4


def test_requests_total_wins_over_the_latency_histogram():
    page = TF_NATIVE_METRICS + "tensorfold:e2e_request_latency_seconds_count 7\n"
    assert remote.parse_instance("counter", page) == 416


def test_read_instance_falls_back_to_metrics_when_health_has_no_counter():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return '{"status": "ok"}' if url.endswith("/health") else TF_NATIVE_METRICS

    got = remote.read_instance("http://srv:8030/v1", "tensorfold", fetch)
    assert asked[-2:] == ["http://srv:8030/health", "http://srv:8030/metrics"]
    assert got == {"engine": "tensorfold", "kind": "counter", "value": 416}


def test_an_engine_without_a_marker_is_not_probed():
    """ds4-server publishes no marker; the record says so and says why."""

    def fetch(url, timeout):
        raise AssertionError("must not be called")

    got = remote.read_instance("http://srv:8030", "ds4", fetch)
    assert got is not None
    assert (got["engine"], got["kind"], got["value"]) == ("ds4", "none", None)
    assert "/v1/models" in got["reason"]


def test_an_unclassified_engine_reads_as_no_record():
    def fetch(url, timeout):
        raise AssertionError("must not be called")

    assert remote.read_instance("http://srv:8030", "newengine", fetch) is None


def _inst(value, kind="counter"):
    return {"engine": "tensorfold", "kind": kind, "value": value}


def test_a_counter_that_grew_is_the_same_server():
    assert remote.instance_mismatch(_inst(2304), _inst(2310), "tensorfold") is None
    assert remote.instance_mismatch(_inst(2304), _inst(2304), "tensorfold") is None


def test_a_counter_that_went_down_is_a_restart():
    why = remote.instance_mismatch(_inst(2304), _inst(3), "tensorfold")
    assert why and "restarted" in why and "2304" in why and "3" in why


def test_facts_without_a_marker_refuse_for_an_engine_that_has_one():
    why = remote.instance_mismatch(None, _inst(5), "tensorfold")
    assert why and "server_facts.py" in why


def test_a_marker_that_cannot_be_read_now_refuses():
    assert remote.instance_mismatch(_inst(2304), _inst(None), "tensorfold")
    assert remote.instance_mismatch(_inst(None), _inst(5), "tensorfold")


def test_a_marker_of_another_kind_refuses():
    assert remote.instance_mismatch(_inst(1.0, "start_time"), _inst(5), "tensorfold")


def test_an_engine_without_a_marker_passes_with_the_recorded_reason():
    """#948: ds4 has no marker to compare, so the facts carry the reason and
    the batch passes on that record, not on a missing one."""
    rec = remote.read_instance("http://srv:8000", "ds4")
    assert remote.instance_mismatch(rec, rec, "ds4") is None


def test_facts_from_before_the_no_marker_record_refuse():
    """An old ds4 facts file has no instance record at all: rewrite it."""
    live = remote.read_instance("http://srv:8000", "ds4")
    why = remote.instance_mismatch(None, live, "ds4")
    assert why and "server_facts.py" in why


def test_an_unclassified_engine_refuses():
    """A new engine must be classified, or a stack skips the check by
    naming an engine nobody has looked at."""
    why = remote.instance_mismatch(None, None, "newengine")
    assert why and "INSTANCE_PROBES" in why and "NO_INSTANCE_MARKER" in why


def test_check_instance_passes_ds4_on_its_record():
    rec = remote.read_instance("http://srv:8000", "ds4")
    facts = {"backend": "b", "instance": rec}
    backends = {"b": {"engine": "ds4", "base_url": "http://srv:8000"}}

    def fetch(url, timeout):
        raise AssertionError("ds4 is never probed")

    remote.check_instance(facts, backends, fetch)


#: The marker lines of Atlas's /metrics, in the shape metrics_handler prints
#: them (Enntity/atlas crates/spark-server/src/api/misc_handlers.rs at
#: 7838b34c): the prometheus registry first, then hand-written lines.
ATLAS_METRICS = """\
# HELP atlas_requests_total Total requests processed
# TYPE atlas_requests_total counter
atlas_requests_total 37
# HELP atlas_requests_active Currently active requests
# TYPE atlas_requests_active gauge
atlas_requests_active 0
# TYPE atlas_prefix_cache_hits_total counter
atlas_prefix_cache_hits_total 120
# TYPE atlas_kernel_lookups_unresolved gauge
atlas_kernel_lookups_unresolved 0
"""


def test_atlas_reads_its_request_counter_from_metrics():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return ATLAS_METRICS

    got = remote.read_instance("http://srv:8893/v1", "atlas", fetch)
    assert asked == ["http://srv:8893/metrics"]
    assert got == {"engine": "atlas", "kind": "counter", "value": 37}


def test_a_fresh_atlas_server_reads_as_zero_requests():
    """atlas_requests_total is registered lazily, on the first request; the
    kernel-audit gauge is printed on every page, so the page is Atlas's."""
    page = "atlas_prefix_cache_hits_total 0\natlas_kernel_lookups_unresolved 0\n"
    assert remote.parse_instance("counter", page) == 0


def test_check_instance_refuses_a_restarted_atlas():
    facts = {
        "backend": "b",
        "instance": {"engine": "atlas", "kind": "counter", "value": 900},
    }
    backends = {"b": {"engine": "atlas", "base_url": "http://srv:8893"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: ATLAS_METRICS)


#: Hyperflare v0.3.2 (c0c4f798) /metrics lines around its request counter, as
#: the two-Spark GLM server printed them on 2026-11-27 (#1459).
HYPERFLARE_METRICS = """\
# TYPE flare_history_drafts_enabled gauge
flare_history_drafts_enabled 0
# HELP flare_http_requests_total HTTP generation or token-count requests by API, before request validation.
# TYPE flare_http_requests_total counter
flare_http_requests_total{api="chat"} 23
flare_http_requests_total{api="completions"} 0
flare_http_requests_total{api="messages"} 4
flare_http_requests_total{api="responses"} 0
flare_http_requests_total{api="count_tokens"} 0
# TYPE flare_sampling_graph_launches_total counter
flare_sampling_graph_launches_total{kind="prefill",mode="general"} 91
flare_uptime_seconds 228
"""


def test_hyperflare_reads_its_uptime_marker_and_stamps_capture_time():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return HYPERFLARE_METRICS

    got = remote.read_instance("http://srv:8888/v1", "hyperflare", fetch, now=1000.0)
    assert asked == ["http://srv:8888/metrics"]
    assert got == {
        "engine": "hyperflare",
        "kind": "uptime",
        "value": 228.0,
        "at": 1000.0,
    }


def test_a_fresh_hyperflare_server_reads_as_zero_uptime():
    """A server in its first second prints `flare_uptime_seconds 0`, which is a
    valid reading rather than an absent series."""
    assert remote.parse_instance("uptime", "flare_uptime_seconds 0\n") == 0.0


def test_hyperflare_refuses_when_uptime_series_is_absent():
    """#1529 item 4: an absent `flare_uptime_seconds` series must refuse rather
    than fall back or pass, even when other flare series are present."""
    without_uptime = "\n".join(
        line
        for line in HYPERFLARE_METRICS.splitlines()
        if not line.startswith("flare_uptime_seconds")
    )
    assert remote.parse_instance("uptime", without_uptime) is None
    live = remote.read_instance(
        "http://srv:8888/v1",
        "hyperflare",
        lambda url, timeout: without_uptime,
        now=1000.0,
    )
    assert live == {"engine": "hyperflare", "kind": "uptime", "value": None}
    saved = {"engine": "hyperflare", "kind": "uptime", "value": 228.0, "at": 1000.0}
    why = remote.instance_mismatch(saved, live, "hyperflare")
    assert why is not None and "cannot read" in why
    with pytest.raises(SystemExit, match="cannot read"):
        remote.check_instance(
            {"backend": "b", "instance": saved},
            {"b": {"engine": "hyperflare", "base_url": "http://srv:8888"}},
            lambda url, timeout: without_uptime,
        )


def test_hyperflare_same_running_server_passes_across_small_skew():
    saved = {"engine": "hyperflare", "kind": "uptime", "value": 228.0, "at": 1000.0}
    # 60 s later, 1 s integer-truncation jitter on the gauge: shift is -1 s.
    live = {"engine": "hyperflare", "kind": "uptime", "value": 289.0, "at": 1060.0}
    assert remote.instance_mismatch(saved, live, "hyperflare") is None


def test_check_instance_refuses_a_restarted_hyperflare():
    facts = {
        "backend": "b",
        "instance": {
            "engine": "hyperflare",
            "kind": "uptime",
            "value": 900.0,
            "at": 2000.0,
        },
    }
    backends = {"b": {"engine": "hyperflare", "base_url": "http://srv:8888"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: HYPERFLARE_METRICS)


def test_hyperflare_restart_is_caught_even_when_new_uptime_surpasses_saved():
    """The weakness of the old counter marker (#1529 item 4): a server that
    restarted and ran long enough to pass the saved counter/uptime still has a
    later derived start time (`at - value`)."""
    # Server 1 started at t=772 (uptime=228 at t=1000).
    saved = {"engine": "hyperflare", "kind": "uptime", "value": 228.0, "at": 1000.0}
    # Server 2 started at t=1050 and ran 300 s (uptime=300 > 228 at t=1350).
    live = {"engine": "hyperflare", "kind": "uptime", "value": 300.0, "at": 1350.0}
    why = remote.instance_mismatch(saved, live, "hyperflare")
    assert why is not None and "restarted" in why and "+278 s" in why


def test_hyperflare_uptime_without_timestamp_refuses():
    saved = {"engine": "hyperflare", "kind": "uptime", "value": 228.0}
    live = {"engine": "hyperflare", "kind": "uptime", "value": 240.0, "at": 1012.0}
    why = remote.instance_mismatch(saved, live, "hyperflare")
    assert why is not None and "timestamp" in why


#: From the live two-Spark DeepSeek 1214 server (TensorFold zig 83b5b7f1),
#: 2026-12-17 (#1784).
TF_ZIG_METRICS = """\
# HELP tensorfold:process_start_time_seconds Unix time the server process started.
# TYPE tensorfold:process_start_time_seconds gauge
tensorfold:process_start_time_seconds 1797556663
tensorfold:requests_started_total 227
"""


def test_tensorfold_zig_yields_its_start_time_before_its_counter():
    got = remote.read_instance(
        "http://srv:8888", "tensorfold", lambda url, timeout: TF_ZIG_METRICS
    )
    assert got == {"engine": "tensorfold", "kind": "start_time", "value": 1797556663.0}


def test_check_instance_refuses_a_tensorfold_restart_that_served_more_requests():
    """#1784: the counter passes here, because it only grew."""
    facts = {"backend": "b", "instance": _inst(1797556663.0, "start_time")}
    backends = {"b": {"engine": "tensorfold", "base_url": "http://srv:8888"}}
    remote.check_instance(facts, backends, lambda url, timeout: TF_ZIG_METRICS)
    later = TF_ZIG_METRICS.replace("1797556663", "1797560000").replace("227", "900")
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: later)


def test_one_failed_request_does_not_lose_the_start_time():
    """A counter here would refuse a healthy server for its marker's kind."""
    answers = iter([None, '{"status": "ok"}', TF_ZIG_METRICS + TF_NATIVE_METRICS])

    def fetch(url, timeout):
        if (text := next(answers)) is None:
            raise TimeoutError("timed out")
        return text

    got = remote.read_instance("http://srv:8888", "tensorfold", fetch)
    assert got == {"engine": "tensorfold", "kind": "start_time", "value": 1797556663.0}


def test_check_instance_refuses_when_the_start_time_is_gone():
    """A start time in the facts and only a counter now: not comparable."""
    facts = {"backend": "b", "instance": _inst(1797556663.0, "start_time")}
    backends = {"b": {"engine": "tensorfold", "base_url": "http://srv:8888"}}
    with pytest.raises(SystemExit, match=r"server_facts\.py again"):
        remote.check_instance(facts, backends, lambda url, timeout: TF_HEALTH)


def test_check_instance_refuses_a_restarted_tensorfold():
    facts = {"backend": "b", "instance": _inst(2304)}
    backends = {"b": {"engine": "tensorfold", "base_url": "http://srv:8888"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(
            facts, backends, lambda url, timeout: '{"requests_total": 1}'
        )


#: The marker lines of /metrics from a live two-Spark vLLM, 2026-10-13.
VLLM_METRICS = """\
# HELP process_start_time_seconds Start time of the process since unix epoch in seconds.
# TYPE process_start_time_seconds gauge
process_start_time_seconds 1.79188873703e+09
vllm:prefix_cache_hits_total{engine="0",model_name="qwen3.8-flash-next"} 0.0
"""


def test_vllm_start_time_is_read_from_metrics():
    assert remote.parse_instance("start_time", VLLM_METRICS) == 1791888737.03


def test_two_start_times_are_unreadable_not_picked():
    """A multiprocess export could list one per process; neither is the server."""
    text = "process_start_time_seconds 1.0e9\nprocess_start_time_seconds 2.0e9\n"
    assert remote.parse_instance("start_time", text) is None


def test_no_start_time_is_unreadable():
    assert remote.parse_instance("start_time", "vllm:x_total 1.0\n") is None


def test_read_instance_asks_vllm_metrics_at_the_server_root():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return VLLM_METRICS

    got = remote.read_instance("http://srv:8888/v1", "vllm", fetch)
    assert asked == ["http://srv:8888/metrics"]
    assert got == {"engine": "vllm", "kind": "start_time", "value": 1791888737.03}


def _vinst(value):
    return {"engine": "vllm", "kind": "start_time", "value": value}


def test_the_same_start_time_is_the_same_vllm():
    assert remote.instance_mismatch(_vinst(1.5e9), _vinst(1.5e9), "vllm") is None


def test_a_later_start_time_is_a_restart():
    why = remote.instance_mismatch(_vinst(1.5e9), _vinst(1.5e9 + 600), "vllm")
    assert why and "restarted" in why and "1500000000" in why


def test_an_earlier_start_time_is_also_a_different_server():
    """A start time is an identity, not a counter: any change refuses."""
    assert remote.instance_mismatch(_vinst(1.5e9), _vinst(1.4e9), "vllm")


def test_check_instance_refuses_a_restarted_vllm():
    facts = {"backend": "b", "instance": _vinst(1.0e9)}
    backends = {"b": {"engine": "vllm", "base_url": "http://srv:8888/v1"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: VLLM_METRICS)


def test_check_instance_passes_the_same_tensorfold():
    facts = {"backend": "b", "instance": _inst(2304)}
    backends = {"b": {"engine": "tensorfold", "base_url": "http://srv:8888"}}
    remote.check_instance(facts, backends, lambda url, timeout: TF_HEALTH)


#: Trimmed from the live TandemLLM 0.8.3 server, 2026-10-14 (#1067). Its
#: /health has no counter; `qse_requests_total` is split by finish reason.
TANDEM_METRICS = """\
# HELP qse_requests_total Requests finished.
qse_requests_total{finish_reason="stop"} 3
qse_requests_total{finish_reason="length"} 2
qse_request_success_total 5
qse_requests_total_bogus 900
"""


def test_tandemllm_metrics_yield_the_summed_request_counter():
    assert remote.parse_instance("counter", TANDEM_METRICS) == 5


def test_tandemllm_reads_its_counter_from_metrics():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return TANDEM_METRICS

    got = remote.read_instance("http://srv:8030/v1", "tandemllm", fetch)
    assert asked == ["http://srv:8030/metrics"]
    assert got == {"engine": "tandemllm", "kind": "counter", "value": 5}


#: A TandemLLM server restarted a moment ago: `qse_requests_total` has no
#: sample until the first request finishes, but the page is TandemLLM's (#1067).
TANDEM_FRESH_METRICS = """\
# HELP qse_requests_running generations the engine is working on
# TYPE qse_requests_running gauge
qse_requests_running 0
qse_requests_refused_total{reason="queue"} 0
"""


def test_a_fresh_tandemllm_server_reads_as_zero_requests():
    assert remote.parse_instance("counter", TANDEM_FRESH_METRICS) == 0


def test_a_page_with_no_known_counter_family_still_yields_no_value():
    assert remote.parse_instance("counter", "other_metric 3\n") is None


#: The counter lines of /metrics in llama.cpp b11700's format. The names come
#: from the live probe of 2026-10-24 (#948): every `_total` line starts at 0
#: and only grows. `--metrics` must be on, or the route answers an error.
LLAMACPP_METRICS = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 51234
llamacpp:tokens_predicted_total 8811
llamacpp:n_decode_total 1207
llamacpp:n_busy_slots_per_decode 1
llamacpp:requests_processing 0
"""


def test_llamacpp_reads_its_decode_counter_from_metrics():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return LLAMACPP_METRICS

    got = remote.read_instance("http://srv:8020/v1", "llama.cpp", fetch)
    assert asked == ["http://srv:8020/metrics"]
    assert got == {"engine": "llama.cpp", "kind": "counter", "value": 1207}


def test_a_fresh_llamacpp_server_reads_as_zero():
    """llama.cpp prints every counter from the start, at 0."""
    assert remote.parse_instance("counter", "llamacpp:n_decode_total 0\n") == 0


def test_a_restarted_llamacpp_refuses():
    facts = {
        "backend": "b",
        "instance": {"engine": "llama.cpp", "kind": "counter", "value": 1207},
    }
    backends = {"b": {"engine": "llama.cpp", "base_url": "http://srv:8020/v1"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(
            facts, backends, lambda url, timeout: "llamacpp:n_decode_total 3\n"
        )


#: The SGLang request counter, as its prometheus_client multiprocess export
#: prints it (sglang `observability/metrics_collector.py`, `num_requests_total`,
#: labelled by model and streaming). SGLang exports through
#: `MultiProcessCollector` alone, so its page has no `process_start_time_seconds`;
#: each launch gets a new temporary metrics directory, so the counter starts over.
SGLANG_METRICS = """\
# HELP sglang:num_requests_total Number of requests processed.
# TYPE sglang:num_requests_total counter
sglang:num_requests_total{is_streaming="true",model_name="m"} 40.0
sglang:num_requests_total{is_streaming="false",model_name="m"} 2.0
sglang:num_running_reqs{model_name="m"} 0.0
"""


def test_sglang_reads_its_request_counter_from_metrics():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return SGLANG_METRICS

    got = remote.read_instance("http://srv:8888/v1", "sglang", fetch)
    assert asked == ["http://srv:8888/metrics"]
    assert got == {"engine": "sglang", "kind": "counter", "value": 42}


def test_a_fresh_sglang_server_reads_as_zero_requests():
    """The labelled counter has no sample before the first request; the
    running-requests gauge says the page is SGLang's."""
    page = 'sglang:num_running_reqs{model_name="m"} 0.0\n'
    assert remote.parse_instance("counter", page) == 0


@pytest.mark.parametrize(
    ("engine", "flag"),
    [("llama.cpp", "--metrics"), ("sglang", "--enable-metrics")],
)
def test_an_unreadable_marker_names_the_flag_that_turns_metrics_on(engine, flag):
    saved = {"engine": engine, "kind": "counter", "value": 5}
    live = {"engine": engine, "kind": "counter", "value": None}
    why = remote.instance_mismatch(saved, live, engine)
    assert why and flag in why


def test_the_dir_era_stays_the_clients():
    """#393: the era describes the harness that wrote the row, which is the
    client's; the server's own checkout must not replace it."""
    mine = {"rule": 1, "fix": "7356460", "era": "after", "basis": "client"}
    theirs = {**mine, "basis": "server"}
    out = remote.stamp({"dir_era": mine}, {"env": {"dir_era": theirs}})
    assert out["dir_era"] == mine


def test_every_remote_speculative_arm_reads_its_counters_over_http():
    """#680 finding 7: a remote client cannot read a server's log or process
    table. `draft_engine` defaults to "ds4", whose counters come from `ps` and
    a log file, so a remote arm that leaves it out would read the client's
    own machine. Each remote speculative arm must name an engine whose
    counters `run.py` reads from /metrics (`run.URL_PROBED_ENGINES`)."""
    import tomllib

    cfg = tomllib.loads((pathlib.Path(run.__file__).parent / "tasks.toml").read_text())
    arms = {
        name: b
        for name, b in cfg["backend"].items()
        if b.get("topology") == "remote" and b.get("speculative")
    }
    # 17 on main at 2026-11-06; the floor keeps a rename from emptying the loop.
    assert len(arms) >= 17
    bad = {
        name: b.get("draft_engine")
        for name, b in arms.items()
        if b.get("draft_engine") not in run.URL_PROBED_ENGINES
    }
    assert bad == {}, (
        f"remote speculative arms without an HTTP-read draft_engine: {bad}"
    )


#: /health of inkling2-exl3 299eeaf3 (server/i2_server.py `health`), trimmed.
INKLING2_HEALTH = (
    '{"status": "ok", "stats": {"dec_steps": 40, "dec_time": 1.5, "pre_tok": 2,'
    ' "pre_time": 0.2, "spec_steps": 30, "plain_steps": 10}, "spec": true,'
    ' "kv_tokens": 1280000, "active": 0, "queued": 0, "prefix": {}}'
)


def test_inkling2_reads_its_stats_counters_from_health():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return INKLING2_HEALTH

    got = remote.read_instance("http://srv:18100/v1", "exllamav3", fetch)
    assert asked == ["http://srv:18100/health"]
    assert got == {"engine": "exllamav3", "kind": "counter", "value": 42}


def test_inkling2_stats_that_are_not_counters_are_unreadable():
    assert remote.parse_instance("counter", '{"stats": {"pre_tok": 2}}') is None
    bad = '{"stats": {"pre_tok": 2.0, "dec_steps": 1}}'
    assert remote.parse_instance("counter", bad) is None
    assert (
        remote.parse_instance("counter", '{"stats": {"pre_tok": true, "dec_steps": 1}}')
        is None
    )


def test_check_instance_refuses_a_restarted_inkling2():
    facts = {
        "backend": "b",
        "instance": {"engine": "exllamav3", "kind": "counter", "value": 900},
    }
    backends = {"b": {"engine": "exllamav3", "base_url": "http://srv:18100"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: INKLING2_HEALTH)


# #1453 review: the watchdog's power sampler must return None on any failed
# read. A cut body or a non-HTTP reply raises http.client.HTTPException, which
# the old except tuple let out of the poll loop.
_DCGM = b'DCGM_FI_DEV_POWER_USAGE{gpu="0"} 12.5\n'


def _port(url: str) -> int:
    return int(url.split(":")[2].split("/")[0])


def test_gpu_watts_reads_a_real_exporter(raw_http, monkeypatch):
    ok = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(_DCGM), _DCGM)
    monkeypatch.setattr(remote, "DCGM_EXPORTER_PORT", _port(raw_http(ok)))
    assert remote.gpu_watts("127.0.0.1") == 12.5


@pytest.mark.parametrize(
    "reply",
    [
        b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n" + _DCGM,
        b"SSH-2.0-OpenSSH_9.6\r\n",
    ],
)
def test_gpu_watts_is_none_on_a_broken_reply(raw_http, monkeypatch, reply):
    monkeypatch.setattr(remote, "DCGM_EXPORTER_PORT", _port(raw_http(reply)))
    assert remote.gpu_watts("127.0.0.1", timeout=2.0) is None


#: /v1/tide/stats of SmallTide v0.4.3 on the DGX head, 2026-12-21 (#1790), trimmed.
TIDE_STATS = (
    '{"lanes": 4, "max_seq": 262144, "prefix_cache": {"cached_tokens_total": 0,'
    ' "live_hits": 2, "misses": 4, "park_hits": 1, "parked_convs": 0,'
    ' "parked_mib": 0.0}, "total_experts": 14848}'
)


def test_smalltide_counts_admitted_requests_from_tide_stats():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return TIDE_STATS

    got = remote.read_instance("http://srv:8890", "smalltide", fetch)
    assert asked == ["http://srv:8890/v1/tide/stats"]
    assert got == {"engine": "smalltide", "kind": "counter", "value": 7}


@pytest.mark.parametrize(
    "body",
    [
        '{"prefix_cache": {"live_hits": 2, "misses": 4}}',
        '{"prefix_cache": {"live_hits": 2, "misses": 4.0, "park_hits": 0}}',
        '{"prefix_cache": {"live_hits": true, "misses": 4, "park_hits": 0}}',
        '{"prefix_cache": {"live_hits": -1, "misses": 4, "park_hits": 0}}',
        '{"prefix_cache": null}',
        '{"error": "not found"}',
    ],
)
def test_smalltide_stats_that_are_not_counters_are_unreadable(body):
    assert remote.parse_instance("counter", body) is None


def test_check_instance_refuses_a_restarted_smalltide():
    facts = {
        "backend": "b",
        "instance": {"engine": "smalltide", "kind": "counter", "value": 900},
    }
    backends = {"b": {"engine": "smalltide", "base_url": "http://srv:8890"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: TIDE_STATS)


def test_smalltide_provenance_comes_only_from_the_server_facts():
    """#1790 review L5: the client's own disk says nothing about SmallTide."""
    assert {"smalltide", "smalltide_config"} <= remote.CLIENT_ENGINE_KEYS


#: /metrics lines of REXL3 v0.1.5 around its uptime gauge, in the shape that
#: `metrics` in crates/server/src/http.rs at 5b710c61 writes them (#1791).
REXL3_METRICS = """\
# HELP rexl3_ready 1 while the engine is up and healthy (what /health reports).
# TYPE rexl3_ready gauge
rexl3_ready 1
# HELP rexl3_uptime_seconds Seconds since the process started.
# TYPE rexl3_uptime_seconds gauge
rexl3_uptime_seconds 812.4
# HELP rexl3_requests_total Requests admitted.
# TYPE rexl3_requests_total counter
rexl3_requests_total 3
"""


def test_rexl3_reads_its_uptime_marker_from_metrics():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return REXL3_METRICS

    got = remote.read_instance("http://srv:8888", "rexl3", fetch, now=5000.0)
    assert asked == ["http://srv:8888/metrics"]
    assert got == {"engine": "rexl3", "kind": "uptime", "value": 812.4, "at": 5000.0}


@pytest.mark.parametrize(
    "page",
    [
        # No gauge: a build without it, or another engine on the port.
        "rexl3_requests_total 3\n",
        # Two gauges cannot name one process.
        "rexl3_uptime_seconds 1.0\nrexl3_uptime_seconds 2.0\n",
        "rexl3_uptime_seconds -4.0\n",
        "rexl3_uptime_seconds nan\n",
    ],
)
def test_a_rexl3_page_without_one_good_uptime_is_unreadable(page):
    assert remote.parse_instance("uptime", page) is None


def test_check_instance_refuses_a_restarted_rexl3():
    """A relaunch lowers the uptime against the facts' (#1791)."""
    facts = {
        "backend": "b",
        "instance": {"engine": "rexl3", "kind": "uptime", "value": 9000.0, "at": 1.0},
    }
    backends = {"b": {"engine": "rexl3", "base_url": "http://srv:8888"}}
    with pytest.raises(SystemExit, match="restart"):
        remote.check_instance(facts, backends, lambda url, timeout: REXL3_METRICS)


def test_rexl3_provenance_comes_only_from_the_server_facts():
    assert "rexl3" in remote.CLIENT_ENGINE_KEYS


#: /metrics lines of tesserax v0.8.14 around its request counter, in the shape
#: `text` in engine/settings/src/metrics.rs at 76a511fe writes them (#1792).
TESSERAX_METRICS = """\
# HELP tessera:http_requests_total Requests read and routed.
# TYPE tessera:http_requests_total counter
tessera:http_requests_total 41
# HELP tessera:chat_requests_total Requests to /v1/chat/completions.
# TYPE tessera:chat_requests_total counter
tessera:chat_requests_total 12
"""


def test_tesserax_reads_its_request_counter_from_metrics():
    asked = []

    def fetch(url, timeout):
        asked.append(url)
        return TESSERAX_METRICS

    got = remote.read_instance("http://srv:8891", "tesserax", fetch)
    assert asked == ["http://srv:8891/metrics"]
    # Only the http counter: the chat counter is a subset of it.
    assert got is not None and got["kind"] == "counter" and got["value"] == 41


def test_check_instance_refuses_a_restarted_tesserax():
    facts = {
        "backend": "b",
        "instance": {"engine": "tesserax", "kind": "counter", "value": 900},
    }
    backends = {"b": {"engine": "tesserax", "base_url": "http://srv:8891"}}
    with pytest.raises(SystemExit, match="restarted"):
        remote.check_instance(facts, backends, lambda url, timeout: TESSERAX_METRICS)


def test_every_live_backend_engine_is_classified_for_the_instance_check():
    """#1792 review: a new engine must be placed in one table on purpose.

    `check_instance` runs on remote batches only, so the remote backends."""
    import tomllib

    with (pathlib.Path(remote.__file__).parent / "tasks.toml").open("rb") as fh:
        backends = tomllib.load(fh)["backend"]
    engines = {
        str(b["engine"]).lower()
        for b in backends.values()
        if b.get("engine") and b.get("topology") == "remote" and not b.get("retired")
    }
    known = set(remote.INSTANCE_PROBES) | set(remote.NO_INSTANCE_MARKER)
    assert sorted(engines - known) == []
