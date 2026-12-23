"""The server facts decide which ledger a remote row joins. #562, #647

Nothing in a row can be repaired once it lands in the wrong ledger: the
hardware facts describe the head node whether one Spark served or two. So the
facts refuse a backend whose tier does not belong to the machine they name.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import time

import cluster_id
import hardware_id
import machine_header
import preflight
import pytest
import server_facts

SINGLE = "Cortex-X925-128GB-GB10"
ARGV = "vllm serve /models/m --port 8888 --max-num-seqs 8"
CLUSTER = "Cortex-X925-128GB-GB10-x2"

TASKS = """\
base_commit = "abc1234"

[backend.pair]
tier = "gb10-spark-x2"
topology = "remote"
engine = "ds4"
model = "m"
base_url = "http://127.0.0.1:8888"

[backend.tf]
tier = "gb10-spark-x2"
topology = "remote"
engine = "tensorfold"
model = "m"
base_url = "http://127.0.0.1:8888/v1"

[backend.lcpp]
tier = "gb10-spark-x2"
topology = "remote"
engine = "llama.cpp"
model = "m"
base_url = "http://127.0.0.1:8020/v1"

[backend.atlas]
tier = "gb10-spark-x2"
topology = "remote"
engine = "atlas"
model = "m"
base_url = "http://127.0.0.1:8888"

[backend.newengine]
tier = "gb10-spark-x2"
topology = "remote"
engine = "newengine"
model = "m"
base_url = "http://127.0.0.1:8888"

[backend.single]
tier = "gb10-spark"
topology = "remote"
engine = "ds4"
model = "m"
base_url = "http://127.0.0.1:8888"
"""


@pytest.fixture
def tasks(tmp_path, monkeypatch) -> pathlib.Path:
    """A tasks file, and a head node that probes as one Spark."""
    import run

    monkeypatch.setattr(hardware_id, "facts_for_this_machine", lambda: ({}, "linux"))
    monkeypatch.setattr(hardware_id, "directory_name", lambda f, p: SINGLE)
    monkeypatch.setattr(cluster_id, "verify_and_name", lambda p: CLUSTER)
    monkeypatch.setattr(cluster_id, "peer_lan_name", lambda p: "w.lan")
    monkeypatch.setattr(cluster_id, "peer_facts", lambda p: {})
    monkeypatch.setattr(server_facts, "peer_container_settings", lambda *a: {})
    monkeypatch.setattr(preflight, "machine_facts", dict)
    monkeypatch.setattr(machine_header, "collect", lambda: {"kernel": "7.0"})
    monkeypatch.setattr(run, "capture_versions", lambda *a, **k: {"server_argv": ARGV})
    path = tmp_path / "tasks.toml"
    path.write_text(TASKS)
    return path


def test_a_cluster_backend_without_a_peer_refuses(tasks):
    """The trigger: a two-node backend, facts taken without --cluster-peer.
    The rows would land in the single-Spark ledger and read as one node."""
    with pytest.raises(SystemExit) as exc:
        server_facts.collect("pair", tasks)
    assert "--cluster-peer" in str(exc.value)
    assert CLUSTER in str(exc.value)


def test_a_single_node_backend_with_a_peer_refuses(tasks):
    """The other direction: a one-node run must not join the cluster ledger."""
    with pytest.raises(SystemExit) as exc:
        server_facts.collect("single", tasks, cluster_peer="peer")
    assert SINGLE in str(exc.value)


def test_each_backend_on_its_own_machine_passes(tasks):
    assert server_facts.collect("pair", tasks, cluster_peer="peer")["directory"] == (
        CLUSTER
    )
    assert server_facts.collect("single", tasks)["directory"] == SINGLE


def test_the_facts_record_the_server_instance(tasks, monkeypatch):
    """#948: the client compares this marker with the live one before a batch."""
    import remote

    monkeypatch.setattr(
        remote, "_fetch", lambda url, timeout, token=None: '{"requests_total": 7}'
    )
    got = server_facts.collect("tf", tasks, cluster_peer="peer")["instance"]
    assert got == {"engine": "tensorfold", "kind": "counter", "value": 7}


def test_the_facts_warn_on_a_counter_at_zero(tasks, monkeypatch, caplog):
    """#1790 review L6: a restart from 0 back to 0 is not seen, so say so."""
    import remote

    monkeypatch.setattr(
        remote, "_fetch", lambda url, timeout, token=None: '{"requests_total": 0}'
    )
    got = server_facts.collect("tf", tasks, cluster_peer="peer")["instance"]
    assert got["value"] == 0
    assert "instance counter is 0" in caplog.text
    caplog.clear()
    monkeypatch.setattr(
        remote, "_fetch", lambda url, timeout, token=None: '{"requests_total": 3}'
    )
    server_facts.collect("tf", tasks, cluster_peer="peer")
    assert "instance counter is 0" not in caplog.text


def test_the_facts_refuse_a_server_that_does_not_answer_its_marker(tasks, monkeypatch):
    import remote

    def down(url, timeout, token=None):
        raise OSError("connection refused")

    monkeypatch.setattr(remote, "_fetch", down)
    with pytest.raises(SystemExit, match="start the server first"):
        server_facts.collect("tf", tasks, cluster_peer="peer")


def test_a_llamacpp_server_without_metrics_is_told_the_flag(tasks, monkeypatch):
    """#948: llama.cpp answers /metrics only when started with --metrics."""
    import remote

    def no_metrics(url, timeout, token=None):
        raise OSError("HTTP Error 501: Not Implemented")

    monkeypatch.setattr(remote, "_fetch", no_metrics)
    with pytest.raises(SystemExit, match="--metrics"):
        server_facts.collect("lcpp", tasks, cluster_peer="peer")


def test_the_facts_name_the_worker_for_the_client(tasks):
    """#680 finding 9: the client's memory gates read the worker by this name."""
    assert server_facts.collect("pair", tasks, cluster_peer="peer")["peer_host"] == (
        "w.lan"
    )
    assert server_facts.collect("single", tasks)["peer_host"] is None


def test_an_engine_without_a_marker_records_why(tasks):
    """#948: ds4 publishes no marker. The facts say so, and every row carries
    the reason, so a row never lacks the check silently."""
    data = server_facts.collect("pair", tasks, cluster_peer="peer")
    assert data["instance"]["engine"] == "ds4"
    assert data["instance"]["kind"] == "none"
    assert data["instance"]["value"] is None
    assert data["env"]["instance_unchecked"] == data["instance"]["reason"]


def test_an_unclassified_engine_refuses(tasks):
    with pytest.raises(SystemExit, match="NO_INSTANCE_MARKER"):
        server_facts.collect("newengine", tasks, cluster_peer="peer")


def test_cluster_facts_describe_every_node(tasks, monkeypatch):
    """#680 finding 3: memory_gib stays per node, so rows compare across
    batches; env.cluster says how many nodes and what the worker has."""
    monkeypatch.setattr(
        cluster_id,
        "peer_facts",
        lambda p: {"cpu_count": 20, "memory_gib": 121.7},
    )
    monkeypatch.setattr(
        server_facts,
        "peer_container_settings",
        lambda peer, env, spec: {"server_cap_add": f"{peer}:{spec['model']}"},
    )
    got = server_facts.collect("pair", tasks, cluster_peer="peer")["env"]["cluster"]
    # #680 finding 2: the worker's container settings sit with its facts.
    assert got == {
        "nodes": 2,
        "peer": {
            "cpu_count": 20,
            "memory_gib": 121.7,
            "server_cap_add": "peer:m",
        },
    }
    assert "cluster" not in server_facts.collect("single", tasks)["env"]


# #213: a row records what the engine did, never what it was told, unless the
# facts carry the launch argv. A remote row's argv comes only from these facts.


@pytest.fixture
def no_argv(monkeypatch):
    import run

    monkeypatch.setattr(run, "capture_versions", lambda *a, **k: {})


def _quiet_marker(monkeypatch):
    import remote

    monkeypatch.setattr(
        remote, "_fetch", lambda url, timeout, token=None: '{"requests_total": 7}'
    )


def test_the_facts_carry_the_launch_argv(tasks, monkeypatch):
    _quiet_marker(monkeypatch)
    env = server_facts.collect("tf", tasks, cluster_peer="peer")["env"]
    assert env["server_argv"] == ARGV
    assert "server_argv_missing" not in env


def test_an_engine_with_an_argv_reader_refuses_facts_without_argv(
    tasks, monkeypatch, no_argv
):
    _quiet_marker(monkeypatch)
    with pytest.raises(SystemExit, match="server_argv") as exc:
        server_facts.collect("tf", tasks, cluster_peer="peer")
    assert "--no-argv-reason" in str(exc.value)


def test_a_stated_reason_lets_facts_without_argv_through_and_is_recorded(
    tasks, monkeypatch, no_argv
):
    _quiet_marker(monkeypatch)
    env = server_facts.collect(
        "tf", tasks, cluster_peer="peer", no_argv_reason="server started by hand"
    )["env"]
    assert "server_argv" not in env
    assert env["server_argv_missing"] == "server started by hand"


@pytest.mark.parametrize("reason", ["", "   "])
def test_a_blank_reason_is_no_reason(tasks, monkeypatch, no_argv, reason):
    _quiet_marker(monkeypatch)
    with pytest.raises(SystemExit, match="server_argv"):
        server_facts.collect("tf", tasks, cluster_peer="peer", no_argv_reason=reason)


def test_an_engine_without_an_argv_reader_records_why(tasks, monkeypatch, no_argv):
    import remote

    monkeypatch.setattr(
        remote, "_fetch", lambda url, timeout, token=None: "atlas_requests_total 3\n"
    )
    env = server_facts.collect("atlas", tasks, cluster_peer="peer")["env"]
    assert env["server_argv_missing"] == (
        "no launch-argv reader for engine 'atlas' (#213)"
    )


def test_the_engines_with_an_argv_reader():
    """run.capture_versions reads a launch argv for each of these (#213)."""
    assert server_facts.ARGV_ENGINES == {
        "vllm",
        "tensorfold",
        "sglang",
        "llama.cpp",
        "tandemllm",
        "ds4",
        "hyperflare",
        "smalltide",
        "rexl3",
        "tesserax",
    }


def test_the_inkling2_backend_passes_the_currency_gate_at_its_pin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1435: a remote backend with no recipe_dir or image refuses; the
    inkling2-exl3 checkout is its recipe, pinned to the approved revision."""
    import tomllib

    import currency

    tasks = pathlib.Path(server_facts.__file__).resolve().parents[1] / (
        "benchmarks/agent/tasks.toml"
    )
    name = "inkling2sexl3255evanguodual2xrc"
    spec = tomllib.loads(tasks.read_text())["backend"][name]
    assert spec["recipe_pin"] == "32419261"
    assert spec["recipe_pin_reason"]
    (tmp_path / ".git").mkdir()
    spec = {**spec, "recipe_dir": str(tmp_path)}
    answers = {
        "fetch --quiet origin": "",
        "rev-parse --short HEAD": "32419261",
        "rev-parse --abbrev-ref origin/HEAD": "origin/spark",
        "rev-parse --short origin/spark": "32419261",
        "rev-list --count HEAD..origin/spark": "0",
        "tag --merged": "",
    }

    def run(argv: list[str], timeout: int = 30) -> str | None:
        joined = " ".join(argv)
        return next((v for k, v in answers.items() if k in joined), None)

    monkeypatch.setattr(currency, "STAMP", tmp_path / "stamp.json")
    assert server_facts.check_current(name, spec, run) is None
    answers["rev-parse --short HEAD"] = "1234567"
    assert server_facts.check_current(name, spec, run) is not None


def test_the_image_check_reason_reaches_capture_versions(tasks, monkeypatch):
    """#1516 review M1: server_facts.py takes --no-image-check-reason like
    --no-argv-reason, and hands it to the check in capture_versions."""
    import run

    seen: dict = {}

    def capture(*a, **k):
        seen.update(k)
        return {"server_argv": ARGV}

    monkeypatch.setattr(run, "capture_versions", capture)
    server_facts.collect(
        "pair", tasks, cluster_peer="peer", no_image_check_reason="rebuilding"
    )
    assert seen["no_image_check_reason"] == "rebuilding"
    server_facts.collect("pair", tasks, cluster_peer="peer")
    assert seen["no_image_check_reason"] is None


# #680 finding 2, worker half: a treatment can live in the worker's container
# env or CapAdd. The peer's container is read over ssh, picked by the image the
# head serves, and filtered by the head's own function.


VLLM_TAG = "local/vllm-openai:inkling2-c32251b5d"
TF_TAG = "local/tensorfold-dsv41:zig"
KINDLING_TAG = "kindling/glm53:local"
_VLLM_SERVE = ["vllm", "serve", "/models/m", "--served-model-name", "m"]
_VLLM_RANK = ["--nnodes", "2", "--node-rank"]


def _info(
    cid: str,
    image: str,
    cmd: list[str] | None = None,
    env: list[str] | None = None,
    *,
    entrypoint: list[str] | None = None,
    labels: dict[str, str] | None = None,
    caps: list[str] | None = None,
    image_id: str = "",
) -> dict:
    return {
        "Id": cid + "0" * 52,
        "Image": image_id or f"sha256:{image}",
        "Config": {
            "Image": image,
            "Entrypoint": entrypoint,
            "Cmd": cmd,
            "Env": env or ["VLLM_A=1"],
            "Labels": labels,
        },
        "HostConfig": {"CapAdd": caps},
    }


def _vllm_worker(cid: str = "w1", rank: str = "1", **kw) -> dict:
    return _info(cid, VLLM_TAG, [*_VLLM_SERVE, *_VLLM_RANK, rank, "--headless"], **kw)


_EXPORTER = _info("ne", "prom/node-exporter:latest", ["/bin/node_exporter"])
_SPEC = {"model": "m", "engine": "vllm"}
_HEAD = {"vllm_image": VLLM_TAG, "server_argv": " ".join([*_VLLM_SERVE, "0"])}


def _listing(*infos: dict) -> str:
    return "\n".join(json.dumps(i) for i in infos) + "\n"


def _fake_ssh(monkeypatch, answer):
    seen: list[tuple[str, str]] = []

    def ssh(peer: str, command: str) -> str:
        seen.append((peer, command))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cluster_id, "ssh", ssh)
    return seen


def _peer(monkeypatch, *infos, env=None, spec=None):
    _fake_ssh(monkeypatch, _listing(*infos))
    return server_facts.peer_container_settings(
        "spark-b", _HEAD if env is None else env, spec or _SPEC
    )


_WORKER_ENV = [
    "PATH=/usr/bin",
    "VLLM_HOST_IP=10.0.0.2",
    "NCCL_SOCKET_IFNAME=enp1s0f1np1",
    "HF_TOKEN=hf_secret",
    "VLLM_API_KEY=local-key",
    "NCCL_IB_PASSWORD=pw",
    "UCX_CREDENTIAL_FILE=/c",
    "VLLM_SECRET_SAUCE=s",
    "VLLM_NVFP4_GEMM_BACKEND=marlin",
]


def test_peer_settings_filter_the_workers_env_like_the_heads(monkeypatch):
    """Secrets are dropped by name and IPv4 addresses masked, as on the head,
    and the chosen container's image is recorded for audit."""
    got = _peer(
        monkeypatch,
        _EXPORTER,
        _vllm_worker(env=_WORKER_ENV, caps=["SYS_NICE", "IPC_LOCK"]),
    )
    assert got == {
        "server_env": {
            "NCCL_SOCKET_IFNAME": "enp1s0f1np1",
            "VLLM_HOST_IP": "<ipv4>",
            "VLLM_NVFP4_GEMM_BACKEND": "marlin",
        },
        "server_cap_add": "IPC_LOCK,SYS_NICE",
        "server_env_image": VLLM_TAG,
    }
    text = json.dumps(got)
    for word in ("TOKEN", "KEY", "SECRET", "PASS", "CREDENTIAL", "10.0.0.2"):
        assert word not in text


def test_peer_settings_use_the_heads_filter_function(monkeypatch):
    """Reuse, not a copy: a change to the head's filter reaches the peer."""
    import run

    monkeypatch.setattr(run, "engine_settings_from", lambda info: {"server_env": {}})
    assert _peer(monkeypatch, _vllm_worker())["server_env"] == {}


def test_the_container_serving_image_read_is_reused(monkeypatch):
    """One rule with run.serving_image: its rank-1 container wins, even over
    another container that also looks like a rank-1 worker."""
    env = {
        **_HEAD,
        "serving_image": {"rank1": {"id": "sha256:x"}, "rank1_container": "w2"},
    }
    got = _peer(
        monkeypatch,
        _vllm_worker("w1", env=["VLLM_A=other"]),
        _vllm_worker("w2", env=["VLLM_A=chosen"]),
        env=env,
    )
    assert got["server_env"] == {"VLLM_A": "chosen"}


def test_a_reused_container_that_has_gone_records_what_was_seen(monkeypatch):
    env = {**_HEAD, "serving_image": {"rank1_container": "w9"}}
    got = _peer(monkeypatch, _vllm_worker("w1"), _EXPORTER, env=env)
    assert got == {
        "server_env_missing": "the rank-1 container that serving_image read "
        "(w9) is not running on the peer (2 containers listed)"
    }


def test_the_worker_image_id_from_serving_image_matches_without_a_tag(monkeypatch):
    env = {"serving_image": {"rank1": {"id": "sha256:wid"}}}
    got = _peer(monkeypatch, _vllm_worker(image_id="sha256:wid"), env=env)
    assert got["server_env_image"] == VLLM_TAG


def test_the_tensorfold_zig_follow_worker_is_found(monkeypatch):
    """The Zig worker runs `tf-dsv41 follow /model /assets`, no entrypoint
    (deepseek-v41-tensorfold-spark scripts/run-zig.sh). The word "tensorfold"
    is not in its command."""
    worker = _info(
        "z1",
        TF_TAG,
        ["tf-dsv41", "follow", "/model", "/assets"],
        ["CUDA_VISIBLE_DEVICES=0"],
        labels={"org.tensorfold.rank": "1", "org.tensorfold.revision": "abc"},
    )
    got = _peer(
        monkeypatch,
        _EXPORTER,
        worker,
        env={"tensorfold_image": TF_TAG},
        spec={"model": "DeepSeek-V4.1-Flash-TF", "engine": "tensorfold"},
    )
    assert got["server_env_image"] == TF_TAG
    assert got["server_env"] == {"CUDA_VISIBLE_DEVICES": "0"}


def test_the_tensorfold_zig_worker_records_tf_knobs_and_scrubs_paths(monkeypatch):
    """#1535: worker-side TF_* knobs (e.g. TF_TP_PLAN_SPIN_US) reach
    env.cluster.peer.server_env with IPv4 and home paths masked."""
    worker = _info(
        "z1",
        TF_TAG,
        ["tf-dsv41", "follow", "/model", "/assets"],
        [
            "CUDA_VISIBLE_DEVICES=0",
            "TF_COMM_BACKEND=roce",
            "TF_TP_PLAN_SPIN_US=200",
            "TF_TP_MASTER=10.0.0.1",
            "TF_DSV41_ASSETS=/home/alice/models/assets",
            "TF_RANK_SECRET_FILE=/home/alice/.config/tensorfold/rank.key",
        ],
        labels={"org.tensorfold.rank": "1", "org.tensorfold.revision": "abc"},
    )
    got = _peer(
        monkeypatch,
        _EXPORTER,
        worker,
        env={"tensorfold_image": TF_TAG},
        spec={"model": "DeepSeek-V4.1-Flash-TF", "engine": "tensorfold"},
    )
    assert got["server_env"] == {
        "CUDA_VISIBLE_DEVICES": "0",
        "TF_COMM_BACKEND": "roce",
        "TF_DSV41_ASSETS": "~/models/assets",
        "TF_TP_MASTER": "<ipv4>",
        "TF_TP_PLAN_SPIN_US": "200",
    }


def test_the_zig_rank0_and_rank1_on_one_peer_pick_the_follower(monkeypatch):
    rank0 = _info(
        "z0",
        TF_TAG,
        ["tensorfold-dsv41", "serve", "/model", "--name", "D"],
        ["CUDA_A=rank0"],
        labels={"org.tensorfold.rank": "0"},
    )
    rank1 = _info(
        "z1", TF_TAG, ["tf-dsv41", "follow", "/model", "/assets"], ["CUDA_A=rank1"]
    )
    got = _peer(
        monkeypatch, rank0, rank1, env={"tensorfold_image": TF_TAG}, spec={"model": "D"}
    )
    assert got["server_env"] == {"CUDA_A": "rank1"}


def test_the_kindling_entrypoint_container_is_found(monkeypatch):
    """glm-5.3-flash-gx10: ENTRYPOINT ["/entrypoint.sh"] and no CMD, so the
    command names neither the engine, the model nor a rank."""
    worker = _info(
        "k1", KINDLING_TAG, None, ["VLLM_A=kindling"], entrypoint=["/entrypoint.sh"]
    )
    got = _peer(
        monkeypatch,
        _EXPORTER,
        worker,
        env={"vllm_image": KINDLING_TAG},
        spec={"model": "glm53"},
    )
    assert got == {
        "server_env": {"VLLM_A": "kindling"},
        "server_env_image": KINDLING_TAG,
    }


def test_a_bench_container_beside_the_rank1_worker_does_not_win(monkeypatch):
    bench = _info("b1", VLLM_TAG, ["vllm", "bench", "serve", "--model", "m"])
    got = _peer(monkeypatch, bench, _vllm_worker(env=["VLLM_A=worker"]))
    assert got["server_env"] == {"VLLM_A": "worker"}


def test_a_lone_bench_container_is_not_the_server(monkeypatch):
    bench = _info("b1", VLLM_TAG, ["vllm", "bench", "serve", "--model", "m"])
    got = _peer(monkeypatch, bench)
    assert got == {
        "server_env_missing": "1 containers on the peer run the head's image, "
        "and each is a client, rank 0, or serves another model (1 containers listed)"
    }


def test_rank0_and_rank1_of_one_model_on_one_peer_pick_rank1(monkeypatch):
    got = _peer(
        monkeypatch,
        _vllm_worker("r0", "0", env=["VLLM_A=r0"]),
        _vllm_worker("r1", "1", env=["VLLM_A=r1"]),
    )
    assert got["server_env"] == {"VLLM_A": "r1"}


def test_a_lone_container_for_another_model_is_refused(monkeypatch):
    """The single-hit case gets the same checks: same image, other model."""
    other = _info(
        "o1",
        VLLM_TAG,
        ["vllm", "serve", "/models/o", "--served-model-name", "other"],
    )
    got = _peer(monkeypatch, other)
    assert (
        "each is a client, rank 0, or serves another model"
        in (got["server_env_missing"])
    )


def test_a_lone_container_on_another_image_is_refused(monkeypatch):
    other = _info("o1", "vllm/vllm-openai:v0.32.0", [*_VLLM_SERVE, *_VLLM_RANK, "1"])
    got = _peer(monkeypatch, other, _EXPORTER)
    assert got == {
        "server_env_missing": "no running container on the peer runs the head's "
        "image (2 containers listed)"
    }


def test_hyperflare_records_that_the_head_has_no_serving_image(monkeypatch):
    """Hyperflare serves outside docker on both nodes. The head recorded no
    serving image either, so there is nothing to match: the reason says so."""
    got = _peer(
        monkeypatch,
        _EXPORTER,
        env={"server_argv": "hyperflare serve x"},
        spec={"model": "glm-5.3-flash-hyperflare", "engine": "hyperflare"},
    )
    assert got == {
        "server_env_missing": "the head's serving image is not recorded, so no "
        "peer container can be matched to it (1 containers listed)"
    }


def test_two_rank1_workers_for_one_model_are_unknown_not_a_guess(monkeypatch):
    got = _peer(monkeypatch, _vllm_worker("a"), _vllm_worker("b"))
    assert got == {
        "server_env_missing": "2 containers on the peer run the head's image and "
        "2 carry a rank-1 marker: cannot tell which serves (2 containers listed)"
    }


def test_a_container_without_recorded_prefixes_records_why(monkeypatch):
    got = _peer(monkeypatch, _vllm_worker(env=["PATH=/x"]))
    assert "server_env" not in got
    assert got["server_env_image"] == VLLM_TAG
    assert got["server_env_missing"] == (
        "the peer's serving container has no variables with a recorded prefix"
    )


# M3: an ssh failure puts a fixed phrase in the row and the full text in the
# log. Driven through the real cluster_id.ssh with a fake subprocess.run.

_LEAKY_STDERR = (
    "ssh: connect to host node2.example.invalid (192.0.2.7, fe80::1ce:2ff:fe33:4455) "
    "port 22 as operator9@node2.example.invalid: /home/operator9/.ssh/config line 4: bad"
)


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (
            subprocess.TimeoutExpired(
                ["ssh", "node2.example.invalid", "docker ps"], 30
            ),
            "cannot read the peer's containers: no answer in 30 s",
        ),
        (
            subprocess.CompletedProcess([], 255, "", _LEAKY_STDERR),
            "cannot read the peer's containers: ssh failed, exit 255",
        ),
        (
            subprocess.CompletedProcess([], 3, "", _LEAKY_STDERR),
            "cannot read the peer's containers: docker ps failed on the peer, exit 3",
        ),
        (
            subprocess.CompletedProcess([], 1, "", _LEAKY_STDERR),
            (
                "cannot read the peer's containers: the container listing failed "
                "on the peer, exit 1"
            ),
        ),
    ],
)
def test_an_ssh_failure_records_a_fixed_phrase(monkeypatch, caplog, result, expected):
    def fake_run(*a, **k):
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    with caplog.at_level("WARNING", logger="server_facts"):
        got = server_facts.peer_container_settings(
            "node2.example.invalid", _HEAD, _SPEC
        )
    assert got == {"server_env_missing": expected}
    for leak in ("node2", "operator9", "fe80", "192.0.2.7", "/home", ".ssh"):
        assert leak not in got["server_env_missing"]
    # The operator still gets the whole text.
    assert "node2.example.invalid" in caplog.text


def test_collect_records_autotune_cache_digests_on_head_and_worker(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tasks: pathlib.Path
) -> None:
    import remote
    import run
    import vllm_two_node

    fake_home = tmp_path / "home"
    key = "hy4-flash-nvfp4-abc123"
    cache_sub = fake_home / vllm_two_node.AUTOTUNE_SUBDIR / key / "deadbeef"
    cache_sub.mkdir(parents=True)
    (cache_sub / "autotune_configs.json").write_text(
        json.dumps({"_generation": "g1", "op1": ["Runner", 4]})
    )
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(
        run,
        "capture_versions",
        lambda *a, **k: {
            "server_argv": ARGV,
            "autotune_cache": {"key": key, "rank0": "found", "rank1": "found"},
        },
    )
    monkeypatch.setattr(
        remote,
        "read_instance",
        lambda *a, **k: {"kind": "uptime", "engine": "vllm", "value": "up"},
    )
    ssh_cmds: list[str] = []

    def fake_ssh(peer: str, cmd: str) -> str:
        ssh_cmds.append(cmd)
        return "0123456789abcdef\n"

    monkeypatch.setattr(cluster_id, "ssh", fake_ssh)

    data = server_facts.collect("pair", tasks, cluster_peer="worker-peer")
    ac = data["env"]["autotune_cache"]
    assert ac["key"] == key
    assert len(ac["rank0_digest"]) == 16
    assert ac["rank1_digest"] == "0123456789abcdef"
    assert len(ssh_cmds) == 1 and key in ssh_cmds[0]


def test_enrich_autotune_cache_digests_handles_ssh_failure_without_aborting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(
        cluster_id,
        "ssh",
        lambda peer, cmd: (_ for _ in ()).throw(
            cluster_id.ClusterVerificationError("down", "ssh failed", 255)
        ),
    )
    env = {"autotune_cache": {"key": "k-1", "rank0": "new", "rank1": "new"}}
    with caplog.at_level("WARNING", logger="server_facts"):
        server_facts.enrich_autotune_cache_digests(env, "worker-peer")
    assert "rank0_digest" not in env["autotune_cache"]
    assert "rank1_digest" not in env["autotune_cache"]
    assert "autotune cache digest" in caplog.text


def test_collect_records_header_facts_for_remote_ledger(
    monkeypatch: pytest.MonkeyPatch, tasks: pathlib.Path
) -> None:
    """#305: server_facts carries the serving host's machine_header facts so
    remote batches write a machine-header record into the server's ledger."""
    import remote

    expected = {"kernel": "7.0.0-1019-nvidia", "nvidia_driver": "580.178.04"}
    monkeypatch.setattr(machine_header, "collect", lambda: expected)
    monkeypatch.setattr(
        remote,
        "read_instance",
        lambda *a, **k: {"kind": "none", "engine": "ds4", "reason": "none"},
    )
    data = server_facts.collect("pair", tasks, cluster_peer="peer")
    assert data["header_facts"] == expected


# The engine's version, read on the server. Rows from a Hyperflare tree and
# from the Quasar SGLang image said `hyperflare_version: unknown` and
# `sglang_version: unknown`: the client stamps "unknown" for an engine it
# cannot see, and the server's facts named no version to replace it.
class FakeRun:
    """Answers each command by its first words; records what ran."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(cmd)
        for prefix, answer in self.answers.items():
            if " ".join(cmd).startswith(prefix):
                return answer
        return (1, "")


INSPECT = json.dumps(
    {
        "Id": "sha256:9f4c456092fbe202d4d418b6ac2a7f65864c56ca1f08e7d11c0cfb5d46178a27",
        "RepoDigests": [],
        # A base image's OCI version label is the OS release, not the engine.
        "Config": {"Labels": {"org.opencontainers.image.version": "24.04"}},
    }
)


def test_a_source_tree_engine_records_git_describe(tmp_path):
    tree = tmp_path / "hyperflare"
    fake = FakeRun({f"git -C {tree} describe": (0, "v0.7.1-1-gf95c6d6f\n")})
    env = {"hyperflare_version": "unknown"}
    got = server_facts.fill_engine_version(
        "hf", {"engine": "hyperflare", "engine_tree": str(tree)}, env, run=fake
    )
    assert got == "v0.7.1-1-gf95c6d6f"
    assert env["hyperflare_version"] == "v0.7.1-1-gf95c6d6f"
    assert env["hyperflare_version_source"] == "git describe of the engine tree"
    assert fake.calls == [
        ["git", "-C", str(tree), "describe", "--tags", "--always", "--dirty"]
    ]


def test_a_tree_path_with_a_tilde_is_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    fake = FakeRun({f"git -C {tmp_path}/hf describe": (0, "v0.3.2-1-gd4a30dc0")})
    env: dict = {}
    server_facts.fill_engine_version(
        "hf", {"engine": "hyperflare", "engine_tree": "~/hf"}, env, run=fake
    )
    assert env["hyperflare_version"] == "v0.3.2-1-gd4a30dc0"


def test_a_container_engine_reads_the_package_inside_the_image():
    fake = FakeRun(
        {
            "docker image inspect": (0, INSPECT),
            "docker run": (0, "0.5.4.post2\n"),
        }
    )
    env = {
        "sglang_image": "quasar:70ef02f-gb10",
        "server_argv": "/opt/quasar/.venv/bin/python -m sglang.launch_server --port 8888",
    }
    got = server_facts.fill_engine_version("q", {"engine": "sglang"}, env, run=fake)
    assert got == "0.5.4.post2"
    assert env["sglang_version"] == "0.5.4.post2"
    assert env["sglang_version_source"] == (
        "sglang package metadata inside image quasar:70ef02f-gb10"
    )
    # No pull, no network, and the interpreter the server launched with.
    assert fake.calls[1] == [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--network",
        "none",
        "--entrypoint",
        "/opt/quasar/.venv/bin/python",
        "quasar:70ef02f-gb10",
        "-c",
        "import importlib.metadata as m; print(m.version('sglang'))",
    ]


def test_an_engine_version_label_is_the_fallback_to_the_package():
    inspect = json.dumps(
        {
            "Id": "sha256:" + "a" * 64,
            "RepoDigests": [],
            "Config": {"Labels": {"org.sglang.version": "0.5.5"}},
        }
    )
    fake = FakeRun({"docker image inspect": (0, inspect), "docker run": (1, "")})
    env: dict = {}
    got = server_facts.fill_engine_version(
        "q", {"engine": "sglang", "image": "lmsys/sglang:v0.5.5"}, env, run=fake
    )
    assert got == "0.5.5"
    assert env["sglang_version_source"] == (
        "label org.sglang.version of image lmsys/sglang:v0.5.5"
    )
    assert [c[:2] for c in fake.calls] == [["docker", "image"], ["docker", "run"]]


def test_a_container_engine_falls_back_to_the_tag_and_digest(caplog):
    fake = FakeRun({"docker image inspect": (0, INSPECT), "docker run": (1, "")})
    env: dict = {}
    with caplog.at_level("WARNING"):
        got = server_facts.fill_engine_version(
            "q", {"engine": "sglang", "image": "quasar:70ef02f-gb10"}, env, run=fake
        )
    assert got == "image quasar:70ef02f-gb10 sha256:9f4c456092fb"
    assert env["sglang_version_source"] == "image tag and digest"
    assert "sglang package version" in caplog.text


def test_a_recorded_image_tag_gets_no_digest_and_no_unknown():
    """`sglang_image` already records the build: a failed package read adds
    nothing, rather than an "unknown" or a second copy of the tag."""
    fake = FakeRun({"docker image inspect": (0, INSPECT), "docker run": (1, "")})
    env = {"sglang_image": "quasar:70ef02f-gb10"}
    assert (
        server_facts.fill_engine_version("q", {"engine": "sglang"}, env, run=fake)
        is None
    )
    assert env == {"sglang_image": "quasar:70ef02f-gb10"}


def test_a_server_entry_with_a_sha_is_recorded_and_nothing_is_written():
    """The qwen38fnq3nothinkkv8rcdgx shape: llama.cpp, no engine_tree in the
    spec, and the servers entry holds the sha and the tree."""
    fake = FakeRun({})
    env = {
        "servers": {
            "qwen38fnq3nothinkkv8rcdgx": {
                "engine_name": "llama.cpp",
                "engine_version": "d3f3811",
                "engine_tree": "/srv/llama.cpp",
            }
        }
    }
    spec = {"engine": "llama.cpp", "base_url": "http://127.0.0.1:8022"}
    assert (
        server_facts.fill_engine_version(
            "qwen38fnq3nothinkkv8rcdgx", spec, env, run=fake
        )
        is None
    )
    assert "llama.cpp_version" not in env
    # The probe used the servers entry's tree; it failed, so nothing is written.
    assert fake.calls == [
        ["git", "-C", "/srv/llama.cpp", "describe", "--tags", "--always", "--dirty"]
    ]


def test_a_recorded_build_still_gets_a_real_version():
    """remote.stamp drops the client's "unknown" only for `<engine>` or
    `<engine>_version`, so a sha in the servers entry alone left the
    Hyperflare rows saying `hyperflare_version: unknown`."""
    fake = FakeRun({"git -C /srv/hf describe": (0, "v0.7.1-1-gf95c6d6f")})
    env = {"servers": {"hf": {"engine_version": "f95c6d6f", "engine_tree": "/srv/hf"}}}
    got = server_facts.fill_engine_version(
        "hf", {"engine": "hyperflare"}, env, run=fake
    )
    assert got == "v0.7.1-1-gf95c6d6f"


def test_the_tree_comes_from_the_servers_entry_when_the_spec_has_none():
    fake = FakeRun({"git -C /srv/hf describe": (0, "v0.7.1")})
    env = {"servers": {"hf": {"engine_tree": "/srv/hf"}}}
    got = server_facts.fill_engine_version(
        "hf", {"engine": "hyperflare"}, env, run=fake
    )
    assert got == "v0.7.1"


def test_the_tree_falls_back_to_the_engine_default(monkeypatch):
    monkeypatch.setenv("LLAMACPP_ROOT", "/srv/llama.cpp")
    fake = FakeRun({"git -C /srv/llama.cpp describe": (0, "b5000-3-gd3f3811")})
    env: dict = {}
    got = server_facts.fill_engine_version("l", {"engine": "llama.cpp"}, env, run=fake)
    assert got == "b5000-3-gd3f3811"


def test_an_unreadable_engine_says_unknown_with_the_reason(caplog, tmp_path):
    tree = tmp_path / "gone"
    fake = FakeRun({})
    env: dict = {}
    with caplog.at_level("WARNING"):
        got = server_facts.fill_engine_version(
            "hf", {"engine": "hyperflare", "engine_tree": str(tree)}, env, run=fake
        )
    assert got == f"unknown (git describe failed in {tree})"
    assert env["hyperflare_version"] == got
    assert "hf: hyperflare_version is unknown" in caplog.text


def test_an_engine_with_no_tree_or_image_says_why(caplog):
    env: dict = {}
    with caplog.at_level("WARNING"):
        got = server_facts.fill_engine_version(
            "x", {"engine": "atlas"}, env, run=FakeRun({})
        )
    assert got == "unknown (the backend names no engine_tree or image)"
    assert "x: atlas_version is unknown" in caplog.text


def test_an_image_that_cannot_be_inspected_says_why():
    env: dict = {}
    got = server_facts.fill_engine_version(
        "q", {"engine": "sglang", "image": "gone:1"}, env, run=FakeRun({})
    )
    assert got == "unknown (docker image inspect failed for gone:1)"


def test_a_recorded_version_is_kept_and_nothing_runs():
    fake = FakeRun({})
    env = {"sglang": "0.5.4", "sglang_image": "lmsys/sglang:v0.5.4"}
    assert (
        server_facts.fill_engine_version("q", {"engine": "sglang"}, env, run=fake)
        is None
    )
    assert "sglang_version" not in env
    assert fake.calls == []


def test_collect_records_the_engine_version(tasks, monkeypatch):
    """The facts file carries the version, so remote.stamp replaces the
    client's plain "unknown" on every row."""
    import remote

    monkeypatch.setattr(remote, "_fetch", lambda url, timeout, token=None: "{}")
    seen = []

    def fake(backend, spec, env, run=None):
        seen.append(backend)
        env["atlas_version"] = "unknown (test)"
        return env["atlas_version"]

    monkeypatch.setattr(server_facts, "fill_engine_version", fake)
    monkeypatch.setattr(
        remote,
        "read_instance",
        lambda *a, **k: {"engine": "atlas", "kind": "none", "reason": "r"},
    )
    got = server_facts.collect("atlas", tasks, cluster_peer="peer")
    assert seen == ["atlas"]
    assert got["env"]["atlas_version"] == "unknown (test)"
    out = remote.stamp({"atlas_version": "unknown"}, got)
    assert out["atlas_version"] == "unknown (test)"


# --- the REXL3 worker rank (#1791) -------------------------------------------

_RX_BIN = "/opt/rx/v0.1.5/rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121"
_RX_RANK1 = f"{_RX_BIN} --model /m --port 8888 --tp-ranks 2 --tp-rank 1 --tp-peer 10.0.0.1:29500"
_RX_SHA = "c" * 64


def _ps_rexl3(*procs: tuple[int, str, list[str]], sha: str = _RX_SHA) -> str:
    """`PS_REXL3` output: the ps lines, then each rexl3-serve's environment
    and the hash of its binary."""
    lines = [f"{pid} {cmd}" for pid, cmd, _ in procs]
    for pid, cmd, env in procs:
        if pathlib.PurePath(cmd.split()[0]).name.startswith("rexl3-serve"):
            lines += [f"{server_facts.ENVIRON_HEADER}{pid}", *env]
            lines.append(f"{server_facts.SHA256_HEADER}{sha}")
    return "\n".join(lines)


def test_the_rexl3_listing_splits_into_ps_environments_and_hashes():
    text = _ps_rexl3(
        (1, "/sbin/init", []),
        (42, _RX_RANK1, ["REXL3_GLM_PDL=15", "PATH=/usr/bin", "NOEQUALS"]),
    )
    ps, environs, hashes = server_facts.parse_ps_rexl3(text)
    assert ps == f"1 /sbin/init\n42 {_RX_RANK1}"
    assert environs == {42: {"REXL3_GLM_PDL": "15", "PATH": "/usr/bin"}}
    assert hashes == {42: _RX_SHA}
    # An empty or malformed hash (an unreadable exe) is no hash.
    _, environs, hashes = server_facts.parse_ps_rexl3(
        _ps_rexl3((42, _RX_RANK1, []), sha="")
    )
    assert hashes == {}
    assert environs == {42: {}}


def _rx_peer(monkeypatch, out=None, exc=None):
    def ssh(peer, command):
        assert command == server_facts.PS_REXL3
        if exc is not None:
            raise exc
        return out

    monkeypatch.setattr(cluster_id, "ssh", ssh)
    return server_facts.peer_rexl3_settings("peer")


def test_the_rexl3_worker_rank_is_recorded_with_the_heads_filter(monkeypatch):
    env = ["REXL3_GLM_PDL=15", "REXL3_API_KEY=not-real", "NCCL_COMM_ID=10.0.0.1:29600"]
    got = _rx_peer(monkeypatch, _ps_rexl3((42, _RX_RANK1, env)))
    assert got == {
        "server_argv": _RX_RANK1,
        "exe_sha256": _RX_SHA,
        "server_env": {"NCCL_COMM_ID": "<ipv4>:29600", "REXL3_GLM_PDL": "15"},
    }


def test_a_rexl3_worker_rank_without_engine_variables_says_so(monkeypatch):
    got = _rx_peer(monkeypatch, _ps_rexl3((42, _RX_RANK1, ["PATH=/usr/bin"]), sha="x"))
    assert got["server_argv"] == _RX_RANK1
    assert "no variables" in got["server_env_missing"]
    assert "server_env" not in got
    assert "exe_sha256" not in got


@pytest.mark.parametrize(
    "procs",
    [
        [],
        # A rank 0 on the worker is not the head's follower.
        [(42, f"{_RX_BIN} --model /m --tp-rank 0", [])],
        # Two followers cannot be told apart.
        [(42, _RX_RANK1, []), (43, _RX_RANK1, [])],
    ],
)
def test_no_single_rexl3_follower_is_recorded_as_missing(monkeypatch, procs):
    got = _rx_peer(monkeypatch, _ps_rexl3(*procs))
    assert set(got) == {"server_env_missing"}
    assert "no single follower" in got["server_env_missing"]


def test_an_unreadable_rexl3_worker_is_recorded_as_missing(monkeypatch):
    exc = cluster_id.ClusterVerificationError(
        "peer 'p' failed: host 10.0.0.2 said no", "ssh failed, exit 255"
    )
    got = _rx_peer(monkeypatch, exc=exc)
    assert got == {
        "server_env_missing": "cannot read the peer's processes: ssh failed, exit 255"
    }
    exc = cluster_id.ClusterVerificationError("x", "the command failed", 3)
    got = _rx_peer(monkeypatch, exc=exc)
    assert "ps failed on the peer, exit 3" in got["server_env_missing"]


def test_the_rexl3_listing_runs_in_a_shell(tmp_path):
    """The script is valid sh and prints the ps listing first (no ssh)."""
    r = subprocess.run(
        ["sh", "-c", server_facts.PS_REXL3],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 0
    ps, _, _ = server_facts.parse_ps_rexl3(r.stdout)
    assert ps.strip()


@pytest.mark.skipif(not pathlib.Path("/proc/self/exe").exists(), reason="needs /proc")
def test_the_rexl3_listing_hashes_a_real_process(tmp_path):
    """The shell part names a running rexl3-serve and hashes its binary."""
    fake = tmp_path / "rexl3-serve"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    # A copy of `sleep` under the server's name, so the process's own argv[0]
    # and exe are that file.
    sleep = shutil.which("sleep")
    assert sleep
    shutil.copy(sleep, fake)
    proc = subprocess.Popen([str(fake), "30"])
    try:
        r = subprocess.run(
            ["sh", "-c", server_facts.PS_REXL3],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        _, environs, hashes = server_facts.parse_ps_rexl3(r.stdout)
        assert proc.pid in environs
        assert hashes[proc.pid] == hashlib.sha256(fake.read_bytes()).hexdigest()
    finally:
        proc.kill()
        proc.wait()


# --- the tesserax worker rank (#1792) ----------------------------------------

_TS_BIN = "/home/u/tessera/v0.8.14/tesserax-linux-arm64"
_TS_RANK1 = (
    f"{_TS_BIN} --recipe /home/u/tessera/recipes/qwen4-35b-a3b --no-p2p serve "
    "--port 8891 --rank 1 --peers 10.0.0.1:29500,10.0.0.2:29500"
)
_TS_SHA = "a660bb8e5454d1598e7066e2355a2449e274e2a3b3ecc0a7ccc0a55c208668e0"
_TS_PACK = "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4"
_TS_REV = "73fae1d0c5861237fa3f8b046edf25f8b27bdb4f"
_TS_SPEC = {"recipe_dir": "~/tessera/recipes"}


def _ps_tesserax(
    *procs: tuple[int, str, list[str]],
    sha: str = _TS_SHA,
    recipe: str = "/home/u/tessera/recipes/qwen4-35b-a3b",
    status: str | None = "",
    paths: tuple[str, ...] = (
        f"/home/u/.cache/tessera/recipes/hf/{_TS_PACK}/{_TS_REV}/dense/a.safetensors",
    ),
    root: str = "/home/u/tessera/recipes",
    head: str = "b238f71e1235ac9e1761c9d0d465eb1f66dbd749",
) -> str:
    """`ps_tesserax` output for these processes."""
    lines = [f"{pid} {cmd}" for pid, cmd, _ in procs]
    for pid, cmd, env in procs:
        if not cmd.split()[0].endswith("tesserax-linux-arm64"):
            continue
        lines += [f"{server_facts.ENVIRON_HEADER}{pid}", *env]
        lines += [f"{server_facts.SHA256_HEADER}{sha}", f"@@recipe {recipe}"]
        lines += ["@@paths", *paths]
    lines += [f"@@root {root}", f"@@head {head}"]
    if status is not None:
        lines += ["@@status", *status.splitlines()]
    return "\n".join(lines)


def _ts_peer(monkeypatch, out=None, exc=None, spec=_TS_SPEC):
    def ssh(peer, command):
        assert command == server_facts.ps_tesserax(spec.get("recipe_dir"))
        if exc is not None:
            raise exc
        return out

    monkeypatch.setattr(cluster_id, "ssh", ssh)
    return server_facts.peer_tesserax_settings("peer", dict(spec))


def test_the_tesserax_worker_rank_is_recorded_like_the_head(monkeypatch):
    env = ["TESSERA_READS=cached", "HF_TOKEN=not-real", "PATH=/usr/bin"]
    got = _ts_peer(
        monkeypatch, _ps_tesserax((1, "/sbin/init", []), (42, _TS_RANK1, env))
    )
    assert got == {
        "server_argv": _TS_RANK1,
        "tesserax_exe": {"sha256": _TS_SHA, "release": "0.8.14"},
        "tesserax_recipe": {
            "inside_recipe_dir": True,
            "folder": "qwen4-35b-a3b",
            "head": "b238f71e1235ac9e1761c9d0d465eb1f66dbd749",
            "dirty": False,
        },
        "tesserax_weights": {_TS_PACK: [_TS_REV]},
        "server_env": {"TESSERA_READS": "cached"},
    }


def test_a_tesserax_worker_without_engine_variables_says_so(monkeypatch):
    got = _ts_peer(monkeypatch, _ps_tesserax((42, _TS_RANK1, ["PATH=/usr/bin"])))
    assert "no variables" in got["server_env_missing"]
    assert "server_env" not in got


@pytest.mark.parametrize(
    ("kw", "want"),
    [
        ({"status": " M qwen4-35b-a3b/overlays.json\n"}, {"dirty": True}),
        # The checkout's root files count too (index.v2.json, overlays.v2.json).
        ({"status": " M overlays.v2.json\n"}, {"dirty": True}),
        # git did not run in the folder: unknown, which the guard refuses.
        ({"status": None}, {"dirty": None}),
        ({"recipe": "/elsewhere/qwen4-35b-a3b"}, {"inside_recipe_dir": False}),
        ({"recipe": ""}, {"inside_recipe_dir": False}),
        ({"root": ""}, {"inside_recipe_dir": False}),
        # --recipe names the checkout itself: a clear refusal, not dirty=None.
        ({"recipe": "/home/u/tessera/recipes"}, {"inside_recipe_dir": False}),
    ],
)
def test_the_tesserax_worker_recipe_is_read_on_the_worker(monkeypatch, kw, want):
    got = _ts_peer(monkeypatch, _ps_tesserax((42, _TS_RANK1, []), **kw))
    recipe = got["tesserax_recipe"]
    assert {k: recipe.get(k) for k in want} == want


def test_a_network_recipe_on_the_worker_is_named(monkeypatch):
    argv = _TS_RANK1.replace(
        "/home/u/tessera/recipes/qwen4-35b-a3b", "kindling:qwen4-35b-a3b"
    )
    got = _ts_peer(monkeypatch, _ps_tesserax((42, argv, [])))
    assert "network" in got["tesserax_recipe"]["why"]


def test_an_unapproved_tesserax_on_the_worker_has_no_release(monkeypatch):
    got = _ts_peer(monkeypatch, _ps_tesserax((42, _TS_RANK1, []), sha="0" * 64))
    assert got["tesserax_exe"] == {"sha256": "0" * 64, "release": None}
    got = _ts_peer(monkeypatch, _ps_tesserax((42, _TS_RANK1, []), sha=""))
    assert got["tesserax_exe"] == {"sha256": None, "release": None}


@pytest.mark.parametrize(
    "procs",
    [
        [],
        # A rank 0 on the worker is not the head's follower.
        [(42, _TS_RANK1.replace("--rank 1", "--rank 0"), [])],
        [(42, _TS_RANK1.replace(" --rank 1", ""), [])],
        # A fetch is not a serve.
        [(42, _TS_RANK1.replace(" serve ", " fetch "), [])],
        # Two followers cannot be told apart.
        [(42, _TS_RANK1, []), (43, _TS_RANK1, [])],
    ],
)
def test_no_single_tesserax_follower_is_recorded_as_missing(monkeypatch, procs):
    got = _ts_peer(monkeypatch, _ps_tesserax(*procs))
    assert set(got) == {"server_env_missing"}
    assert "no single follower" in got["server_env_missing"]


def test_an_unreadable_tesserax_worker_is_recorded_as_missing(monkeypatch):
    exc = cluster_id.ClusterVerificationError("x", "ssh failed, exit 255")
    got = _ts_peer(monkeypatch, exc=exc)
    assert got == {
        "server_env_missing": "cannot read the peer's processes: ssh failed, exit 255"
    }


def test_the_tesserax_listing_quotes_the_recipe_dir():
    script = server_facts.ps_tesserax("~/a b;rm -rf x")
    assert "recipe_dir='~/a b;rm -rf x'" in script
    assert "@RECIPE_DIR@" not in script


@pytest.mark.skipif(not pathlib.Path("/proc/self/exe").exists(), reason="needs /proc")
def test_the_tesserax_listing_reads_a_real_process(tmp_path, monkeypatch):
    """The shell part, run for real: it finds a process named like the release
    binary, hashes its exe, resolves a relative --recipe against the process's
    directory inside a git checkout, and lists the /hf/ files it holds open."""
    import sys

    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    root = tmp_path / "recipes"
    folder = root / "qwen4-35b-a3b"
    folder.mkdir(parents=True)
    (folder / "model.json").write_text("{}\n")
    subprocess.run([*git, "init", "-q", str(root)], check=True)
    subprocess.run([*git, "-C", str(root), "add", "."], check=True)
    subprocess.run([*git, "-C", str(root), "commit", "-qm", "r"], check=True)
    weight = tmp_path / "cache" / "hf" / _TS_PACK / _TS_REV / "dense" / "a.safetensors"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"w")
    # A link named like the release binary, to this interpreter: the process's
    # argv[0] is the name, and it can hold the weight file open.
    exe = tmp_path / "tesserax-linux-arm64"
    exe.symlink_to(sys.executable)
    code = f"f = open({str(weight)!r}, 'rb'); import time; time.sleep(30)"
    proc = subprocess.Popen(
        [str(exe), "-c", code, "--recipe", "qwen4-35b-a3b", "serve", "--rank", "1"],
        cwd=root,
    )
    try:
        for _ in range(100):
            fds = list(pathlib.Path(f"/proc/{proc.pid}/fd").iterdir())
            if any(os_readlink(fd) == str(weight) for fd in fds):
                break
            time.sleep(0.05)
        r = subprocess.run(
            ["sh", "-c", server_facts.ps_tesserax(str(root))],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert r.returncode == 0, r.stderr
        _, procs, got_root, head, status = server_facts.parse_ps_tesserax(r.stdout)
        got = procs[proc.pid]
        real = pathlib.Path(sys.executable).resolve()
        assert got.sha256 == hashlib.sha256(real.read_bytes()).hexdigest()
        assert got.recipe_real == str(folder.resolve())
        assert status == ""
        assert str(weight) in got.paths
        assert got_root == str(root.resolve())
        want_head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert head == want_head
        # A change at the checkout's root, outside the folder, is seen.
        (root / "overlays.v2.json").write_text("{}\n")
        r = subprocess.run(
            ["sh", "-c", server_facts.ps_tesserax(str(root))],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        *_, status = server_facts.parse_ps_tesserax(r.stdout)
        assert status == "?? overlays.v2.json\n"
    finally:
        proc.kill()
        proc.wait()


def os_readlink(path: pathlib.Path) -> str:
    try:
        return str(path.readlink())
    except OSError:
        return ""


def test_the_tesserax_listing_names_every_executable_preflight_counts():
    """#1792 review: the shell's name list and preflight's regex agree."""
    names = set(server_facts.TESSERAX_NAMES)
    assert names == {
        f"{base}{suffix}"
        for base in ("tessera", "tesserax")
        for suffix in ("", "-linux-arm64", "-linux-x64", "-darwin-arm64")
    }
    assert all(preflight.TESSERAX_EXECUTABLE.fullmatch(n) for n in names)
    # Every string the regex accepts, by its alternatives, is in the list.
    for base in ("tessera", "tesserax"):
        for suffix in ("", "-linux-arm64", "-linux-x64", "-darwin-arm64"):
            assert preflight.TESSERAX_EXECUTABLE.fullmatch(base + suffix)
    for near in ("tesser", "tesseraxx", "tesserax-linux-arm64.part", "tessera-win"):
        assert not preflight.TESSERAX_EXECUTABLE.fullmatch(near)
    assert preflight.TESSERAX_EXECUTABLE.pattern == (
        r"tesserax?(-linux-(arm64|x64)|-darwin-arm64)?"
    )
    script = server_facts.ps_tesserax("~/r")
    assert "|".join(server_facts.TESSERAX_NAMES) + ") ;;" in script
