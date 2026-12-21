"""The currency gate refuses stale and unknown, and passes only current.

The operator's rule, 2026-09-28: preflight is not advisory; a batch does not
start on anything out of date. These tests fake every command, so they never
touch the network, git or docker.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import pathlib
import sys
from collections.abc import Mapping

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks" / "agent"))
sys.path.insert(0, str(REPO / "scripts"))

import client_container
import currency
import server_facts


def fake(answers: Mapping[str, str | None]):
    """A runner that answers by the first key found in the joined argv."""

    def run(argv: list[str], timeout: int = 30) -> str | None:
        joined = " ".join(argv)
        for key, value in answers.items():
            if key in joined:
                return value
        return None

    return run


RELEASES = {
    # OpenCode's target is npm @opencode/cli, not a GitHub release (#1086).
    "registry.npmjs.org/@opencode%2fcli/latest": '{"name":"@opencode/cli","version":"1.18.33"}',
    "--repo astral-sh/uv --json tagName": "0.12.19",
    "--repo BurntSushi/ripgrep --json tagName": "15.2.0",
    "--repo astral-sh/python-build-standalone": (
        "cpython-3.14.7+20260924-x86_64-unknown-linux-gnu.tar.gz\n"
        "cpython-3.14.5+20260924-aarch64-apple-darwin.tar.gz\n"
        "cpython-3.15.0a1+20260924-x86_64-unknown-linux-gnu.tar.gz\n"
    ),
}


def test_current_pins_pass_and_stamp(tmp_path):
    stamp = tmp_path / "stamp.json"
    items = currency.pin_items(
        {"opencode": "1.18.33", "uv": "0.12.19", "python": "3.14.7"}, fake(RELEASES)
    )
    assert [i.state for i in items] == ["current", "current", "current"]
    assert currency.gate("client-image", items, stamp) is None
    age = currency.stamp_age_hours("client-image", stamp)
    assert age is not None and age < 0.01


def test_a_behind_pin_refuses_and_does_not_stamp(tmp_path):
    stamp = tmp_path / "stamp.json"
    items = currency.pin_items({"opencode": "1.18.32"}, fake(RELEASES))
    why = currency.gate("client-image", items, stamp)
    assert why is not None
    assert "client image opencode: BEHIND (here 1.18.32, latest 1.18.33)" in why
    assert "build_client_image.py" in why
    assert not stamp.exists()


def test_unknown_latest_refuses():
    """A lookup that failed is not agreement."""
    items = currency.pin_items({"opencode": "1.18.33"}, fake({}))
    assert items[0].state == "unknown"
    assert currency.refusal(items) is not None


def test_a_build_newer_than_the_release_passes():
    items = currency.pin_items({"opencode": "1.18.34"}, fake(RELEASES))
    assert items[0].state == "ahead"
    assert currency.refusal(items) is None


NPM_2_0_29 = {
    "registry.npmjs.org/@opencode%2fcli/latest": (
        '{"name":"@opencode/cli","version":"2.0.29"}'
    ),
    # The GitHub releases stop at 1.19.0; consulting them is the bug.
    "--repo sst/opencode --json tagName": "v1.19.0",
    "--repo anomalyco/opencode --json tagName": "v1.19.0",
}


def test_opencode_1_19_is_behind_npm_2_0_29():
    """#1086: 2.0.29 shipped only on npm; 1.19.0 read as current for six days."""
    items = currency.pin_items({"opencode": "1.19.0"}, fake(NPM_2_0_29))
    assert (items[0].installed, items[0].latest, items[0].state) == (
        "1.19.0",
        "2.0.29",
        "behind",
    )
    assert currency.refusal(items) is not None


def test_opencode_2_0_29_is_current_against_npm():
    items = currency.pin_items({"opencode": "2.0.29"}, fake(NPM_2_0_29))
    assert items[0].state == "current"


def test_a_registry_answer_that_is_not_json_is_unknown():
    bad = {"registry.npmjs.org/@opencode%2fcli/latest": "<html>502</html>"}
    items = currency.pin_items({"opencode": "2.0.29"}, fake(bad))
    assert items[0].state == "unknown"
    assert currency.refusal(items) is not None


def test_python_target_is_the_newest_patch_of_the_same_minor():
    """3.15.0a1 is in the release and must not become the target."""
    assert currency.latest_python_patch("3.14", fake(RELEASES)) == "3.14.7"


def _uv_meta_json(*patches: int) -> str:
    meta: dict[str, object] = {}
    for p in patches:
        for arch in ("x86_64", "aarch64"):
            meta[f"cpython-3.14.{p}-linux-{arch}-gnu"] = {
                "name": "cpython",
                "arch": {"family": arch, "variant": None},
                "os": "linux",
                "libc": "gnu",
                "major": 3,
                "minor": 14,
                "patch": p,
                "prerelease": "",
                "variant": None,
            }
    return json.dumps(meta)


def test_python_target_capped_by_latest_uv_catalog():
    """When python-build-standalone ships 3.14.11 before uv 0.13.13 adds it,
    3.14.10 stays current until uv ships a release carrying 3.14.11."""
    answers = {
        "--repo astral-sh/uv --json tagName": "0.13.13",
        "--repo astral-sh/python-build-standalone": (
            "cpython-3.14.11+20261208-x86_64-unknown-linux-gnu-install_only.tar.gz\n"
            "cpython-3.14.10+20261208-x86_64-unknown-linux-gnu-install_only.tar.gz\n"
        ),
        "astral-sh/uv/0.13.13/crates/uv-python-managed/download-metadata.json": (
            _uv_meta_json(9, 10)
        ),
    }
    items = currency.pin_items({"uv": "0.13.13", "python": "3.14.10"}, fake(answers))
    by_name = {i.name: i for i in items}
    assert by_name["client image python"].latest == "3.14.10"
    assert by_name["client image python"].state == "current"


def test_python_target_advances_once_uv_catalog_adds_it():
    answers = {
        "--repo astral-sh/uv --json tagName": "0.13.14",
        "--repo astral-sh/python-build-standalone": (
            "cpython-3.14.11+20261208-x86_64-unknown-linux-gnu-install_only.tar.gz\n"
        ),
        "astral-sh/uv/0.13.14/crates/uv-python-managed/download-metadata.json": (
            _uv_meta_json(10, 11)
        ),
    }
    items = currency.pin_items({"uv": "0.13.13", "python": "3.14.10"}, fake(answers))
    by_name = {i.name: i for i in items}
    assert by_name["client image python"].latest == "3.14.11"
    assert by_name["client image python"].state == "behind"
    assert by_name["client image uv"].state == "behind"


def recipe_runner(behind: str | None, fetch_ok: bool = True):
    return fake(
        {
            "fetch --quiet origin": "" if fetch_ok else None,
            "rev-parse --verify --quiet FETCH_HEAD": None,
            "rev-parse --short HEAD": "943912c",
            "rev-parse --abbrev-ref origin/HEAD": "origin/main",
            "rev-parse --short origin/main": "94ae731",
            "rev-list --count HEAD..origin/main": behind,
        }
    )


def test_a_recipe_behind_upstream_refuses(tmp_path):
    (tmp_path / ".git").mkdir()
    item = currency.recipe_item(tmp_path, recipe_runner("19"))
    assert item.state == "behind"
    assert item.latest == "94ae731 (19 commits ahead of HEAD)"
    assert "checkout --detach origin/main" in item.fix


def test_a_recipe_at_upstream_passes(tmp_path):
    (tmp_path / ".git").mkdir()
    # `fetch --quiet` prints nothing on success; "" must not read as failure.
    run = fake(
        {
            "fetch --quiet origin": "",
            "rev-parse --short HEAD": "94ae731",
            "rev-parse --abbrev-ref origin/HEAD": "origin/main",
            "rev-parse --short origin/main": "94ae731",
            "rev-list --count HEAD..origin/main": "0",
        }
    )
    assert currency.recipe_item(tmp_path, run).state == "current"


def test_a_recipe_at_its_declared_pin_passes_and_still_names_upstream(tmp_path):
    # Operator, 2026-10-25: an older build that wins stays the winner, so a
    # backend may pin its recipe to the measured commit (#1255).
    (tmp_path / ".git").mkdir()
    item = currency.recipe_item(tmp_path, recipe_runner("2"), pin="943912c")
    assert item.state == "pinned"
    assert item.ok
    assert item.latest == "94ae731 (2 commits ahead of HEAD)"


def test_a_recipe_off_its_declared_pin_refuses(tmp_path):
    (tmp_path / ".git").mkdir()
    item = currency.recipe_item(tmp_path, recipe_runner("2"), pin="1234567")
    assert item.state == "behind"
    assert not item.ok
    assert "checkout --detach 1234567" in item.fix


def test_a_pin_without_a_reason_refuses():
    backend = {"recipe_dir": "/r", "recipe_pin": "943912c"}
    with pytest.raises(ValueError, match="recipe_pin_reason"):
        currency.backend_items(backend, recipe_runner("2"))


def test_a_recipe_that_cannot_fetch_is_unknown(tmp_path):
    (tmp_path / ".git").mkdir()
    item = currency.recipe_item(tmp_path, recipe_runner("0", fetch_ok=False))
    assert item.state == "unknown"


def test_the_remote_digest_is_the_sha256_of_the_raw_manifest():
    """Anchored to a known value, not just to a relationship: the digest docker
    records for a pulled image is sha256 over the exact manifest bytes."""
    raw = '{"schemaVersion":2}'
    want = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    assert want.startswith("sha256:bafebd36")
    assert currency.image_digest_remote("x:y", fake({"imagetools": raw})) == want


def image_runner(local: str, raw: str | None):
    return fake(
        {
            "imagetools": raw,
            "image inspect": json.dumps([f"ghcr.io/a/b@{local}"]),
            # Success with no containers. A missing answer is a failed probe.
            "docker ps -q": "",
        }
    )


def test_an_image_at_the_registry_digest_passes():
    raw = '{"schemaVersion":2}'
    digest = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    item = currency.image_item("ghcr.io/a/b:tag", image_runner(digest, raw))
    assert item.state == "current"


def test_an_image_behind_the_registry_refuses():
    item = currency.image_item(
        "ghcr.io/a/b:tag", image_runner("sha256:" + "0" * 64, '{"new":1}')
    )
    assert item.state == "behind"
    assert "docker pull ghcr.io/a/b:tag" in item.fix


def test_an_unreadable_registry_is_unknown():
    item = currency.image_item(
        "ghcr.io/a/b:tag", image_runner("sha256:" + "0" * 64, None)
    )
    assert item.state == "unknown"


def test_a_remote_backend_that_declares_nothing_refuses():
    why = server_facts.check_current("x", {"topology": "remote"}, fake({}))
    assert why is not None and "declares no recipe_dir or image" in why


def test_a_local_backend_that_declares_nothing_is_not_checked():
    assert server_facts.check_current("x", {}, fake({})) is None


def test_every_cluster_backend_declares_what_it_runs():
    """A two-node stack in the ledger must be gateable; one that declares
    nothing would be refused by server_facts on its next run anyway, and this
    says so before anyone is standing in front of the cluster."""
    import tomllib

    cfg = tomllib.loads((REPO / "benchmarks" / "agent" / "tasks.toml").read_text())
    live = {
        "glm53fexl3dual2xrclatestout64k",
        "glm53fexl3dual2xrclatest",
        "qwen38fnnvfp4dual2xrcflags",
        "qwen38fnnvfp4dual2xrcv030",
        "dsv4flashvisiondspark2xrc",
        "dsv41fexl3dual2xrc",
    }
    for name in live:
        assert cfg["backend"][name].get("recipe_dir"), name


def test_client_image_pins_are_read_from_the_image_itself():
    env = json.dumps(
        [
            "PATH=/usr/bin",
            "LOCAL_LLM_PINNED_OPENCODE=1.18.32",
            "LOCAL_LLM_PINNED_UV=0.12.13",
            "LOCAL_LLM_PINNED_PYTHON=3.14.4",
        ]
    )
    pins = client_container.image_pins("img", fake({"image inspect": env}))
    assert pins == {"opencode": "1.18.32", "uv": "0.12.13", "python": "3.14.4"}


def test_an_old_client_image_refuses():
    env = json.dumps(
        [
            "LOCAL_LLM_PINNED_OPENCODE=1.18.32",
            "LOCAL_LLM_PINNED_UV=0.12.19",
            "LOCAL_LLM_PINNED_PYTHON=3.14.7",
            "LOCAL_LLM_PINNED_RIPGREP=15.2.0",
        ]
    )
    why = client_container.check_image_current(
        "local-llm-client:1.18.32", fake({"image inspect": env, **RELEASES})
    )
    assert why is not None and "BEHIND" in why


def test_an_image_with_every_pin_current_passes(monkeypatch, tmp_path):
    monkeypatch.setattr(currency, "STAMP", tmp_path / "stamp.json")
    env = json.dumps(
        [
            "LOCAL_LLM_PINNED_OPENCODE=1.18.33",
            "LOCAL_LLM_PINNED_UV=0.12.19",
            "LOCAL_LLM_PINNED_PYTHON=3.14.7",
            "LOCAL_LLM_PINNED_RIPGREP=15.2.0",
        ]
    )
    assert (
        client_container.check_image_current(
            "img", fake({"image inspect": env, **RELEASES})
        )
        is None
    )


def test_an_image_without_its_own_ripgrep_refuses():
    """#968: the images before the fix had no `rg`, so OpenCode unpacked its
    own under bwrap and every grep and glob call failed. Their pins were all
    current, so only the missing ripgrep pin can refuse them."""
    env = json.dumps(
        [
            "LOCAL_LLM_PINNED_OPENCODE=1.18.33",
            "LOCAL_LLM_PINNED_UV=0.12.19",
            "LOCAL_LLM_PINNED_PYTHON=3.14.7",
        ]
    )
    why = client_container.check_image_current(
        "local-llm-client:1.18.33", fake({"image inspect": env, **RELEASES})
    )
    assert why is not None and "ripgrep" in why


def test_a_behind_ripgrep_refuses():
    items = currency.pin_items({"ripgrep": "15.1.0"}, fake(RELEASES))
    assert items[0].name == "client image ripgrep"
    assert items[0].state == "behind"


def test_an_image_missing_a_pin_refuses():
    """A current OpenCode pin alone must not pass: the uv and Python pins it
    omits would go unchecked, and the gate would vouch for them anyway."""
    env = json.dumps(["LOCAL_LLM_PINNED_OPENCODE=1.18.33"])
    why = client_container.check_image_current(
        "img", fake({"image inspect": env, **RELEASES})
    )
    assert why is not None
    assert "uv" in why and "python" in why


def test_an_image_whose_pins_cannot_be_read_refuses():
    why = client_container.check_image_current("missing:tag", fake({}))
    assert why is not None and "cannot read the pins" in why


@pytest.mark.parametrize(
    "state,ok",
    [("current", True), ("ahead", True), ("behind", False), ("unknown", False)],
)
def test_only_current_and_ahead_pass(state, ok):
    assert currency.Item("x", "1", "1", state).ok is ok


def test_a_container_still_running_the_old_image_refuses():
    """Pulled, but the server was not relaunched: the tag is current, the
    serving container is not."""
    raw = '{"schemaVersion":2}'
    digest = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    run = fake(
        {
            "imagetools": raw,
            "{{json .RepoDigests}}": json.dumps([f"ghcr.io/a/b@{digest}"]),
            "{{.Id}}": "sha256:new",
            "docker ps -q": "c1",
            "inspect c1": "/glm-head|ghcr.io/a/b:tag|sha256:old",
        }
    )
    item = currency.image_item("ghcr.io/a/b:tag", run)
    assert item.state == "behind"
    assert item.installed is not None
    assert "glm-head runs an older image" in item.installed


def test_fresh_facts_for_this_backend_pass():
    facts = {"currency": {"backend": "b", "passed_at": 1000.0}}
    assert currency.check_facts(facts, "b", now=1000.0 + 3600) is None


def test_facts_without_a_currency_pass_refuse():
    why = currency.check_facts({}, "b")
    assert why is not None and "no currency pass" in why


def test_facts_for_another_backend_refuse():
    facts = {"currency": {"backend": "a", "passed_at": 1000.0}}
    why = currency.check_facts(facts, "b", now=1000.0)
    assert why is not None and "not 'b'" in why


def test_facts_older_than_the_limit_refuse():
    facts = {"currency": {"backend": "b", "passed_at": 0.0}}
    why = currency.check_facts(facts, "b", now=7 * 3600)
    assert why is not None and "7.0 h old" in why


def test_facts_fresh_at_series_start_pass_at_hour_7(tmp_path):
    """#1608: a trial at hour 7 of a series whose facts were fresh at hour 0 passes."""
    t0 = 1_764_540_000.0  # 2025-11-30T22:00:00Z
    facts = {"currency": {"backend": "b", "passed_at": t0}}
    started_iso = "2025-11-30T22:30:00+00:00"  # 30 min after facts
    hour_7 = t0 + 7 * 3600
    assert (
        currency.check_facts(facts, "b", now=hour_7, series_started_at=started_iso)
        is None
    )
    assert (
        currency.check_facts(
            facts, "b", now=t0 + 14 * 3600, series_started_at=started_iso
        )
        is None
    )
    # Through client_container.check_facts_current too: refused without series start, passes with it.
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(json.dumps(facts))
    cmd = ["--backend", "b", "--trials", "1"]
    assert client_container.check_facts_current(facts_path, cmd, now=hour_7) is not None
    assert (
        client_container.check_facts_current(
            facts_path, cmd, series_started_at=started_iso, now=hour_7
        )
        is None
    )


def test_series_start_refuses_facts_already_stale_or_past_series_limit():
    t0 = 1_764_540_000.0
    facts = {"currency": {"backend": "b", "passed_at": t0}}
    # Facts were already 7 h old when the series started: still refused.
    why = currency.check_facts(
        facts, "b", now=t0 + 8 * 3600, series_started_at=t0 + 7 * 3600
    )
    assert why is not None and "when the series started" in why
    # Series ran past the 48 h hard cap: refused.
    why = currency.check_facts(
        facts, "b", now=t0 + 49 * 3600, series_started_at=t0 + 60
    )
    assert why is not None and "series limit" in why


def test_series_start_refuses_future_or_naive_timestamps():
    t0 = 1_764_540_000.0
    facts = {"currency": {"backend": "b", "passed_at": t0}}
    why_naive = currency.check_facts(
        facts, "b", now=t0 + 60, series_started_at="2025-11-30T22:00:00"
    )
    assert why_naive is not None and "UTC offset" in why_naive
    why_future = currency.check_facts(
        facts, "b", now=t0 + 60, series_started_at=t0 + 3600
    )
    assert why_future is not None and "in the future" in why_future


def test_the_backend_is_read_from_the_run_arguments():
    assert client_container.backend_of(["--backend", "x", "--trials", "3"]) == "x"
    assert client_container.backend_of(["--backend=y"]) == "y"
    assert client_container.backend_of(["--trials", "3"]) is None


def _current_image_with(**probes: str | None):
    raw = '{"schemaVersion":2}'
    digest = "sha256:" + hashlib.sha256(raw.encode()).hexdigest()
    answers: dict[str, str | None] = {
        "imagetools": raw,
        "{{json .RepoDigests}}": json.dumps([f"ghcr.io/a/b@{digest}"]),
        "{{.Id}}": "sha256:new",
    }
    answers.update(probes)
    return currency.image_item("ghcr.io/a/b:tag", fake(answers))


def test_a_failed_container_listing_is_unknown_not_current():
    """`docker ps` failing is not "no container runs an old image" (review).

    An older container may still be serving; the gate cannot see it, so it
    must refuse rather than read the tag's digest as the server's.
    """
    item = _current_image_with(**{"docker ps -q": None})
    assert item.state == "unknown"
    assert not item.ok


def test_a_failed_container_inspect_is_unknown_not_current():
    item = _current_image_with(**{"docker ps -q": "c1", "inspect c1": None})
    assert item.state == "unknown"
    assert not item.ok


def test_no_running_containers_is_current():
    assert _current_image_with(**{"docker ps -q": ""}).state == "current"


# #1049: a pinned engine tag passed the digest check while a newer release was
# out -- vllm/vllm-openai:v0.30.0 ran on 2026-10-12, a week after v0.31.0.
VLLM_LATEST = {"--repo vllm-project/vllm --json tagName": "v0.31.0"}


def test_an_engine_image_behind_its_latest_release_refuses():
    item = currency.engine_release_item("vllm/vllm-openai:v0.30.0", fake(VLLM_LATEST))
    assert item is not None
    assert item.state == "behind"
    assert not item.ok
    assert "v0.31.0" in item.fix


def test_an_engine_image_at_its_latest_release_passes():
    item = currency.engine_release_item("vllm/vllm-openai:v0.31.0", fake(VLLM_LATEST))
    assert item is not None and item.state == "current"


def test_an_unreadable_engine_release_is_unknown_and_refuses():
    item = currency.engine_release_item("vllm/vllm-openai:v0.30.0", fake({}))
    assert item is not None
    assert item.state == "unknown"
    assert not item.ok


def test_a_nightly_or_custom_engine_tag_is_not_compared_by_version():
    for ref in ("vllm/vllm-openai:nightly", "vllm/vllm-openai:qwen38-flash-next"):
        assert currency.engine_release_item(ref, fake(VLLM_LATEST)) is None


def test_an_image_from_an_unmapped_repository_is_not_compared():
    assert currency.engine_release_item("ghcr.io/a/b:v1.0.0", fake({})) is None


def test_backend_items_include_the_engine_release_for_an_image():
    backend = {"image": "vllm/vllm-openai:v0.30.0"}
    run = fake({**VLLM_LATEST, "imagetools": None})
    names = [i.name for i in currency.backend_items(backend, run)]
    assert "engine vllm (vllm/vllm-openai:v0.30.0)" in names


def test_a_venv_vllm_behind_its_latest_release_refuses(tmp_path):
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    backend = {"engine": "vllm", "engine_tree": str(tmp_path)}
    run = fake({**VLLM_LATEST, "import vllm": "0.29.0"})
    items = currency.backend_items(backend, run)
    assert [i.state for i in items] == ["behind"]
    assert "0.29.0" in (items[0].installed or "")


def test_a_venv_vllm_that_cannot_be_read_is_unknown(tmp_path):
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    backend = {"engine": "vllm", "engine_tree": str(tmp_path)}
    items = currency.backend_items(backend, fake(VLLM_LATEST))
    assert [i.state for i in items] == ["unknown"]


def _venv(tmp_path: pathlib.Path) -> pathlib.Path:
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    return tmp_path


PIN_REASON = "0.31.0 does not load on this driver (#1744)"


def test_a_venv_engine_at_its_pin_behind_latest_is_pinned(tmp_path):
    # #1744: an older vLLM the operator chose passes, and says what it lacks.
    backend = {
        "engine": "vllm",
        "engine_tree": str(_venv(tmp_path)),
        "engine_pin": "0.29.0",
        "engine_pin_reason": PIN_REASON,
    }
    run = fake({**VLLM_LATEST, "import vllm": "0.29.0"})
    items = currency.backend_items(backend, run)
    assert [i.state for i in items] == ["pinned"]
    assert items[0].ok
    assert items[0].newer_releases == ("v0.31.0",)
    assert currency.refusal(items) is None


def test_an_engine_pin_without_a_reason_refuses(tmp_path):
    backend = {
        "engine": "vllm",
        "engine_tree": str(_venv(tmp_path)),
        "engine_pin": "0.29.0",
    }
    run = fake({**VLLM_LATEST, "import vllm": "0.29.0"})
    with pytest.raises(ValueError, match="engine_pin_reason"):
        currency.backend_items(backend, run)


@pytest.mark.parametrize("installed", ["0.28.0", "0.30.0", "0.31.0"])
def test_a_venv_engine_off_its_pin_refuses(tmp_path, installed):
    # The pin names one build. Any other version in the venv refuses, even
    # the latest one: the backend's description no longer matches it.
    backend = {
        "engine": "vllm",
        "engine_tree": str(_venv(tmp_path)),
        "engine_pin": "0.29.0",
        "engine_pin_reason": PIN_REASON,
    }
    run = fake({**VLLM_LATEST, "import vllm": installed})
    items = currency.backend_items(backend, run)
    assert [i.state for i in items] == ["off-pin"]
    assert not items[0].ok
    assert "0.29.0" in items[0].fix
    assert currency.refusal(items) is not None


def test_an_unpinned_venv_engine_behind_latest_still_refuses(tmp_path):
    backend = {"engine": "vllm", "engine_tree": str(_venv(tmp_path))}
    run = fake({**VLLM_LATEST, "import vllm": "0.29.0"})
    items = currency.backend_items(backend, run)
    assert [i.state for i in items] == ["behind"]
    assert currency.refusal(items) is not None


def test_a_pinned_engine_logs_the_newer_release(tmp_path, caplog):
    backend = {
        "engine": "vllm",
        "engine_tree": str(_venv(tmp_path)),
        "engine_pin": "0.29.0",
        "engine_pin_reason": PIN_REASON,
    }
    run = fake({**VLLM_LATEST, "import vllm": "0.29.0"})
    with caplog.at_level("WARNING"):
        currency.log_items(currency.backend_items(backend, run))
    assert "pinned below upstream release(s) v0.31.0" in caplog.text


def test_the_engine_record_carries_the_pin_and_no_local_path(tmp_path):
    backend = {
        "engine": "vllm",
        "engine_tree": str(_venv(tmp_path)),
        "engine_pin": "0.29.0",
        "engine_pin_reason": PIN_REASON,
    }
    run = fake({**VLLM_LATEST, "import vllm": "0.29.0"})
    rec = currency.engine_record(currency.backend_items(backend, run), backend)
    assert rec == {
        "version": "0.29.0",
        "state": "pinned",
        "upstream": "v0.31.0",
        "pin": "0.29.0",
        "pin_reason": PIN_REASON,
        "newer_releases": ["v0.31.0"],
    }
    assert str(tmp_path) not in json.dumps(rec)


def test_an_unpinned_engine_has_no_engine_record(tmp_path):
    backend = {"engine": "vllm", "engine_tree": str(_venv(tmp_path))}
    run = fake({**VLLM_LATEST, "import vllm": "0.31.0"})
    assert currency.engine_record(currency.backend_items(backend, run), backend) is None


TF_LATEST = {"--repo ashhart/TensorFold --json tagName": "v1.0.9"}


def _tf_tree(root: pathlib.Path, version: str | None) -> pathlib.Path:
    """A release-archive tree: `VERSION` beside `bin/` (#1066)."""
    (root / "bin").mkdir(parents=True)
    if version is not None:
        (root / "VERSION").write_text(version + "\n")
    return root


def test_a_release_archive_tensorfold_at_the_latest_release_passes(tmp_path):
    backend = {"engine": "tensorfold", "engine_tree": str(_tf_tree(tmp_path, "1.0.9"))}
    items = currency.backend_items(backend, fake(TF_LATEST))
    assert [(i.state, i.installed, i.latest) for i in items] == [
        ("current", "1.0.9", "v1.0.9")
    ]


def test_a_release_archive_tensorfold_behind_its_latest_release_refuses(tmp_path):
    backend = {"engine": "tensorfold", "engine_tree": str(_tf_tree(tmp_path, "1.0.8"))}
    items = currency.backend_items(backend, fake(TF_LATEST))
    assert [i.state for i in items] == ["behind"]
    assert "tensorfold-1.0.9-linux" in items[0].fix


def test_a_release_archive_without_a_version_file_is_unknown(tmp_path):
    backend = {"engine": "tensorfold", "engine_tree": str(_tf_tree(tmp_path, None))}
    items = currency.backend_items(backend, fake(TF_LATEST))
    assert [i.state for i in items] == ["unknown"]
    assert currency.refusal(items) is not None


# #1790: SmallTide's linux-aarch64-cuda release archive, VERSION at its root.
ST_LATEST = {"--repo raspy135/SmallTide --json tagName": "v0.4.3"}


def test_a_smalltide_archive_at_the_latest_release_passes(tmp_path):
    backend = {"engine": "smalltide", "engine_tree": str(_tf_tree(tmp_path, "0.4.3"))}
    items = currency.backend_items(backend, fake(ST_LATEST))
    assert [(i.state, i.installed, i.latest) for i in items] == [
        ("current", "0.4.3", "v0.4.3")
    ]


def test_a_smalltide_archive_behind_its_latest_release_refuses(tmp_path):
    backend = {"engine": "smalltide", "engine_tree": str(_tf_tree(tmp_path, "0.4.2"))}
    items = currency.backend_items(backend, fake(ST_LATEST))
    assert [i.state for i in items] == ["behind"]
    assert currency.refusal(items) is not None
    assert "smalltide-v0.4.3-linux-aarch64-cuda.tar.gz" in items[0].fix
    assert "no checksum" in items[0].fix


def test_a_smalltide_archive_whose_release_cannot_be_read_refuses(tmp_path):
    backend = {"engine": "smalltide", "engine_tree": str(_tf_tree(tmp_path, "0.4.3"))}
    items = currency.backend_items(backend, fake({}))
    assert [i.state for i in items] == ["unknown"]
    assert currency.refusal(items) is not None


# #1791: REXL3's one prebuilt binary; the version is in its asset name.
RX_LATEST = {"--repo REXL3/REXL3 --json tagName": "v0.1.5"}


def _rx_tree(root: pathlib.Path, *names: str) -> pathlib.Path:
    for name in names:
        (root / name).write_text("")
    return root


def test_a_rexl3_binary_at_the_latest_release_passes(tmp_path):
    tree = _rx_tree(tmp_path, "rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121")
    items = currency.backend_items(
        {"engine": "rexl3", "engine_tree": str(tree)}, fake(RX_LATEST)
    )
    assert [(i.state, i.installed, i.latest) for i in items] == [
        ("current", "0.1.5", "v0.1.5")
    ]


def test_a_rexl3_binary_behind_its_latest_release_refuses(tmp_path):
    tree = _rx_tree(tmp_path, "rexl3-serve-0.1.4-0123abcd-linux-aarch64-sm121")
    items = currency.backend_items(
        {"engine": "rexl3", "engine_tree": str(tree)}, fake(RX_LATEST)
    )
    assert [i.state for i in items] == ["behind"]
    assert currency.refusal(items) is not None
    assert "releases/tag/v0.1.5" in items[0].fix
    assert "new approval" in items[0].fix


@pytest.mark.parametrize(
    "names",
    [
        (),
        ("VERSION",),
        (
            "rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121",
            "rexl3-serve-0.1.4-0123abcd-linux-aarch64-sm121",
        ),
    ],
)
def test_a_rexl3_tree_without_one_binary_is_unknown(tmp_path, names):
    tree = _rx_tree(tmp_path, *names)
    items = currency.backend_items(
        {"engine": "rexl3", "engine_tree": str(tree)}, fake(RX_LATEST)
    )
    assert [i.state for i in items] == ["unknown"]
    assert "no single rexl3 release binary" in items[0].fix
    assert currency.refusal(items) is not None


# #1067: TandemLLM installs a tagged git checkout (`install.sh --ref vX.Y.Z`)
# whose root carries a `VERSION` file, so it is checked like an archive, and
# the fix names its installer rather than a tarball.
TANDEM_LATEST = {"--repo 0xBakeer/TandemLLM --json tagName": "v0.8.3"}


def test_a_tandemllm_checkout_at_the_latest_release_passes(tmp_path):
    backend = {"engine": "tandemllm", "engine_tree": str(_tf_tree(tmp_path, "0.8.3"))}
    items = currency.backend_items(backend, fake(TANDEM_LATEST))
    assert [(i.state, i.installed, i.latest) for i in items] == [
        ("current", "0.8.3", "v0.8.3")
    ]


def test_a_tandemllm_checkout_behind_names_its_installer(tmp_path):
    backend = {"engine": "tandemllm", "engine_tree": str(_tf_tree(tmp_path, "0.8.2"))}
    items = currency.backend_items(backend, fake(TANDEM_LATEST))
    assert [i.state for i in items] == ["behind"]
    assert "install.sh" in items[0].fix and "--ref v0.8.3" in items[0].fix
    assert "tar.gz" not in items[0].fix


# #1089: llama.cpp built from a release tag (`git clone --branch bNNNNN`). Its
# "Latest" GitHub release flag points at v0.6.0 (2026-10-05) while the build
# tags move several times a day, so the target is the newest tag in the
# release list, not `gh release view`.
NOW = 1792058400.0  # 2026-10-15T10:00:00Z
LIST = "release list --repo ggml-org/llama.cpp"
LCPP = {
    "describe --tags --exact-match": "b11632",
    LIST: "b11632 2026-10-15T03:20:55Z\nb11630 2026-10-15T00:32:18Z",
    "release view --repo ggml-org/llama.cpp": "v0.6.0",
}


def _lcpp(answers):
    backend = {"engine": "llama.cpp", "engine_tree": "/engines/llama.cpp-b11632"}
    tree = pathlib.Path(backend["engine_tree"])
    return [currency.tag_engine_item("llama.cpp", tree, fake(answers), now=NOW)]


def test_a_llamacpp_tag_build_reaches_the_check_through_backend_items():
    backend = {"engine": "llama.cpp", "engine_tree": "/engines/llama.cpp-b11632"}
    items = currency.backend_items(backend, fake(LCPP))
    assert [i.installed for i in items] == ["b11632"]


def test_a_llamacpp_tag_build_at_the_newest_build_tag_passes():
    items = _lcpp(LCPP)
    assert [(i.installed, i.latest, i.state) for i in items] == [
        ("b11632", "b11632", "current")
    ]


def test_a_newer_tag_under_the_grace_window_still_passes():
    # b11633 appeared 2 h before NOW: inside the 12 h window.
    listing = "b11640 2026-10-15T09:00:00Z\nb11633 2026-10-15T08:00:00Z\n" + LCPP[LIST]
    items = _lcpp({**LCPP, LIST: listing})
    assert [(i.latest, i.state) for i in items] == [("b11640", "grace")]
    assert currency.refusal(items) is None


def test_a_newer_tag_past_the_grace_window_refuses():
    # The first tag after ours is 13 h old at NOW, though the newest is fresh.
    listing = "b11640 2026-10-15T09:00:00Z\nb11633 2026-10-14T21:00:00Z\n" + LCPP[LIST]
    items = _lcpp({**LCPP, LIST: listing})
    assert [(i.installed, i.latest, i.state) for i in items] == [
        ("b11632", "b11640", "behind")
    ]
    assert "--branch b11640" in items[0].fix
    assert currency.refusal(items) is not None


def test_a_llamacpp_tree_not_on_a_tag_is_unknown_not_current():
    items = _lcpp({**LCPP, "describe --tags --exact-match": None})
    assert items[0].state == "unknown"
    assert currency.refusal(items) is not None


def test_the_latest_flag_v0_6_0_is_never_the_llamacpp_target():
    # Only `gh release view` answers v0.6.0; the check must not use it.
    items = _lcpp({**LCPP, LIST: None})
    assert items[0].latest is None
    assert items[0].state == "unknown"


def test_a_semver_release_is_not_the_llamacpp_build_target():
    # #1103: v0.7.0 was published at 17:13Z on the same commit as b11669
    # (16:10Z). The target stays the newest build tag, so b11669 is current.
    listing = "v0.7.0 2026-10-15T09:30:00Z\n" + LCPP[LIST]
    items = _lcpp({**LCPP, LIST: listing})
    assert [(i.installed, i.latest, i.state) for i in items] == [
        ("b11632", "b11632", "current")
    ]
    assert currency.refusal(items) is None


# #1088: the worker Spark has no `gh`. A venv engine served there read its
# latest release as None, so the server gate refused every batch as "unknown".
# The repos are public: read the REST API directly when `gh` is absent.


def test_latest_release_reads_the_api_when_gh_is_missing():
    urls = []

    def fetch(url):
        urls.append(url)
        return {"tag_name": "v0.32.0"}

    got = currency.latest_release(
        "vllm-project/vllm", fake({}), have_gh=False, fetch=fetch
    )
    assert got == "v0.32.0"
    assert urls == ["https://api.github.com/repos/vllm-project/vllm/releases/latest"]


def test_latest_release_reads_the_api_when_the_real_gh_gives_no_answer(monkeypatch):
    # An installed but unauthenticated gh fails; the public API still answers.
    monkeypatch.setattr(currency, "_run", lambda argv, timeout=30: None)
    got = currency.latest_release(
        "a/b",
        currency._run,
        have_gh=True,
        fetch=lambda url: {"tag_name": "v1.2.3"},
    )
    assert got == "v1.2.3"


def test_an_injected_runner_that_fails_is_not_bypassed():
    def fetch(url):
        raise AssertionError("a test fake answers for gh; no network")

    assert currency.latest_release("a/b", fake({}), have_gh=True, fetch=fetch) is None


def test_latest_release_api_failure_is_none():
    def fetch(url):
        return None

    assert currency.latest_release("a/b", fake({}), have_gh=False, fetch=fetch) is None


def test_an_injected_runner_answers_for_gh_even_without_gh_installed(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    got = currency.latest_release("vllm-project/vllm", fake({"release view": "v9"}))
    assert got == "v9"


def test_the_recipe_record_carries_the_pin_and_no_local_path(tmp_path):
    # #1257: a row should say a deliberate old build is pinned, and why.
    (tmp_path / ".git").mkdir()
    spec = {
        "recipe_dir": str(tmp_path),
        "recipe_pin": "943912c",
        "recipe_pin_reason": "the pick (#1255)",
    }
    items = currency.backend_items(spec, recipe_runner("2"))
    rec = currency.recipe_record(items, spec)
    assert rec == {
        "commit": "943912c",
        "state": "pinned",
        "upstream": "94ae731 (2 commits ahead of HEAD)",
        "pin_reason": "the pick (#1255)",
    }
    assert str(tmp_path) not in json.dumps(rec)


def test_an_unpinned_current_recipe_records_no_reason(tmp_path):
    (tmp_path / ".git").mkdir()
    spec = {"recipe_dir": str(tmp_path)}
    run = fake(
        {
            "fetch --quiet origin": "",
            "rev-parse --short HEAD": "94ae731",
            "rev-parse --abbrev-ref origin/HEAD": "origin/main",
            "rev-parse --short origin/main": "94ae731",
            "rev-list --count HEAD..origin/main": "0",
        }
    )
    rec = currency.recipe_record(currency.backend_items(spec, run), spec)
    assert rec == {"commit": "94ae731", "state": "current", "upstream": "94ae731"}


def test_a_backend_with_no_recipe_has_no_record():
    assert currency.recipe_record([], {"image": "x"}) is None


def test_the_recipe_record_reaches_the_row_env():
    """server_facts.py writes it into the facts env; remote.stamp copies it."""
    import remote

    recipe = {"commit": "cc59c36", "state": "pinned", "upstream": "f8f20b3"}
    facts = {"directory": "srv", "env": {"recipe": recipe}, "facts": {}}
    assert remote.stamp({}, facts)["recipe"] == recipe


def test_a_locally_built_image_is_checked_through_its_recipe_not_a_registry(tmp_path):
    """#1357: an image built here from a checkout (a vLLM PR build) has no
    registry, so `image_item` could only say unknown and refuse. With
    `image_source = "local"` the checkout it was built from is the currency."""
    (tmp_path / ".git").mkdir()
    backend = {
        "engine": "vllm",
        "image": "vllm-ripple:pr65745-d53dfbc2c7",
        "image_source": "local",
        "recipe_dir": str(tmp_path),
    }
    items = currency.backend_items(backend, recipe_runner("0"))
    assert [i.name for i in items] == [f"recipe {tmp_path}"]
    assert items[0].state == "current"


def test_a_locally_built_image_without_its_recipe_refuses():
    """No checkout means nothing says the image is current: refuse."""
    backend = {"engine": "vllm", "image": "x:local", "image_source": "local"}
    with pytest.raises(ValueError, match="recipe_dir"):
        currency.backend_items(backend, recipe_runner("0"))


# #1192: the worker Spark has no `gh`. Every server-side currency read must
# work there, or the server gate refuses the batch as "unknown". The case the
# issue found: vllm/vllm-openai:v0.30.0 read "latest unknown" on the worker
# while the head read v0.32.0.


def _no_gh(monkeypatch, answers):
    """No `gh` on PATH, and the public REST API answering from `answers`."""
    import shutil

    urls: list[str] = []

    def fetch(url):
        urls.append(url)
        return answers.get(url)

    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(
        currency, "_run", lambda argv, timeout=30: pytest.fail(f"ran {argv}")
    )
    monkeypatch.setattr(currency, "_fetch_json", fetch)
    return urls


def test_an_engine_image_is_checked_on_a_node_without_gh(monkeypatch):
    api = "https://api.github.com/repos/vllm-project/vllm/releases/latest"
    _no_gh(monkeypatch, {api: {"tag_name": "v0.32.0"}})
    item = currency.engine_release_item("vllm/vllm-openai:v0.30.0", currency._run)
    assert item is not None
    assert (item.installed, item.latest, item.state) == ("v0.30.0", "v0.32.0", "behind")


RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=50"


def test_release_tags_read_the_api_on_a_node_without_gh(monkeypatch):
    urls = _no_gh(
        monkeypatch,
        {
            RELEASES_API: [
                {"tag_name": "b11633", "published_at": "2026-10-15T08:00:00Z"},
                {"tag_name": "b11632", "published_at": "2026-10-15T03:20:55Z"},
            ]
        },
    )
    got = currency.release_tags("ggml-org/llama.cpp", currency._run)
    assert got == [
        ("b11633", "2026-10-15T08:00:00Z"),
        ("b11632", "2026-10-15T03:20:55Z"),
    ]
    assert urls == [RELEASES_API]


def test_a_llamacpp_tag_build_is_checked_on_a_node_without_gh(monkeypatch):
    _no_gh(
        monkeypatch,
        {
            RELEASES_API: [
                {"tag_name": "b11640", "published_at": "2026-10-15T09:00:00Z"},
                {"tag_name": "b11633", "published_at": "2026-10-14T21:00:00Z"},
            ]
        },
    )

    def git_only(argv, timeout=30):
        assert argv[0] == "git", argv
        return "b11632"

    tree = pathlib.Path("/engines/llama.cpp-b11632")
    monkeypatch.setattr(currency, "_run", git_only)
    item = currency.tag_engine_item("llama.cpp", tree, currency._run, now=NOW)
    assert (item.installed, item.latest, item.state) == ("b11632", "b11640", "behind")


def test_release_tags_skip_a_malformed_api_answer(monkeypatch):
    _no_gh(
        monkeypatch,
        {RELEASES_API: [{"tag_name": "b1"}, "junk", {"published_at": "x"}]},
    )
    assert currency.release_tags("ggml-org/llama.cpp", currency._run) == []


def test_a_pin_names_the_upstream_releases_it_has_not_taken(tmp_path, caplog):
    # #1257: a pin ends when upstream ships a release that beats it. The gate
    # still passes, but names each release tag upstream has and the pin lacks,
    # so the new release becomes an arm against the pin (as #1244 was).
    (tmp_path / ".git").mkdir()
    run = fake(
        {
            "fetch --quiet origin": "",
            "rev-parse --short HEAD": "cc59c36",
            "rev-parse --abbrev-ref origin/HEAD": "origin/main",
            "rev-parse --short origin/main": "f8f20b3",
            "rev-list --count HEAD..origin/main": "2",
            "tag --merged origin/main --no-merged HEAD": "v2.0\nv1.2\n",
        }
    )
    spec = {
        "recipe_dir": str(tmp_path),
        "recipe_pin": "cc59c36",
        "recipe_pin_reason": "the pick (#1160)",
    }
    items = currency.backend_items(spec, run)
    assert items[0].state == "pinned"
    assert items[0].ok
    assert items[0].newer_releases == ("v2.0", "v1.2")
    with caplog.at_level("WARNING"):
        currency.log_items(items)
    assert "pinned below upstream release(s) v2.0, v1.2" in caplog.text
    rec = currency.recipe_record(items, spec)
    assert rec is not None
    assert rec["newer_releases"] == ["v2.0", "v1.2"]


def test_a_pin_with_no_newer_release_warns_nothing(tmp_path, caplog):
    (tmp_path / ".git").mkdir()
    item = currency.recipe_item(tmp_path, recipe_runner("2"), pin="943912c")
    assert item.newer_releases == ()
    with caplog.at_level("WARNING"):
        currency.log_items([item])
    assert "WARNING" not in caplog.text


def test_a_recipe_pin_never_covers_the_client(tmp_path):
    # Operator, 2026-10-25: "we should always use the latest client." A pin is
    # a backend's recipe only. The client-image gate reads no backend, so a
    # stale OpenCode refuses even while every live backend is pinned (#1257).
    (tmp_path / ".git").mkdir()
    spec = {
        "recipe_dir": str(tmp_path),
        "recipe_pin": "943912c",
        "recipe_pin_reason": "the pick (#1255)",
    }
    assert [i.state for i in currency.backend_items(spec, recipe_runner("2"))] == [
        "pinned"
    ]
    items = currency.pin_items({"opencode": "1.18.32"}, fake(RELEASES))
    assert [i.state for i in items] == ["behind"]
    assert currency.refusal(items) is not None
    # No path from a backend's pin into the client gate.
    assert "recipe_pin" not in inspect.getsource(client_container)
    assert "pin" not in inspect.signature(currency.pin_items).parameters


# --- #1475: TensorRT-LLM nvcr.io release candidates -------------------------

TRTLLM_REPO = "nvcr.io/nvidia/tensorrt-llm/release"
TRTLLM_TAGS = {
    "proxy_auth": json.dumps({"token": "tok-test"}),
    "/tags/list": json.dumps(
        {
            "name": "nvidia/tensorrt-llm/release",
            "tags": [
                "1.3.0",
                "1.3.0rc5.post1",
                "1.4.0a0.dev202610171236",
                "1.4.0rc4",
                "1.4.0rc5",
                "1.4.0rc6.dev202612040007",
                "latest",
            ],
        }
    ),
}


def test_nvcr_trtllm_rc4_is_behind_rc5_and_ignores_dev_tags():
    """#1475: nvcr.io tag list includes rc5 and rc6.dev*; rc6.dev* is ignored
    as a nightly, and rc4 refuses as behind rc5."""
    item = currency.engine_release_item(f"{TRTLLM_REPO}:1.4.0rc4", fake(TRTLLM_TAGS))
    assert item is not None
    assert item.name == f"engine trtllm ({TRTLLM_REPO}:1.4.0rc4)"
    assert item.installed == "1.4.0rc4"
    assert item.latest == "1.4.0rc5"
    assert item.state == "behind"
    assert not item.ok
    assert f"{TRTLLM_REPO}:1.4.0rc5" in item.fix


def test_nvcr_trtllm_rc5_is_current_and_behind_final_1_4_0():
    item = currency.engine_release_item(f"{TRTLLM_REPO}:1.4.0rc5", fake(TRTLLM_TAGS))
    assert item is not None and item.state == "current" and item.ok

    with_final = {
        "proxy_auth": json.dumps({"token": "tok-test"}),
        "/tags/list": json.dumps({"tags": ["1.4.0rc5", "1.4.0"]}),
    }
    behind = currency.engine_release_item(f"{TRTLLM_REPO}:1.4.0rc5", fake(with_final))
    assert behind is not None and behind.state == "behind" and behind.latest == "1.4.0"


def test_nvcr_trtllm_dev_tag_is_skipped_and_registry_failure_is_unknown():
    assert (
        currency.engine_release_item(
            f"{TRTLLM_REPO}:1.4.0rc6.dev202612040007", fake(TRTLLM_TAGS)
        )
        is None
    )
    assert currency.is_tracked_engine_image(f"{TRTLLM_REPO}:1.4.0rc4")
    assert not currency.is_tracked_engine_image(
        f"{TRTLLM_REPO}:1.4.0rc6.dev202612040007"
    )
    # Token failure or tag list failure fails closed as unknown.
    no_tok = currency.engine_release_item(f"{TRTLLM_REPO}:1.4.0rc4", fake({}))
    assert no_tok is not None and no_tok.state == "unknown" and not no_tok.ok
    bad_tags = currency.engine_release_item(
        f"{TRTLLM_REPO}:1.4.0rc4", fake({"proxy_auth": '{"token": "t"}'})
    )
    assert bad_tags is not None and bad_tags.state == "unknown" and not bad_tags.ok


def test_backend_items_include_trtllm_nvcr_release():
    backend = {"image": f"{TRTLLM_REPO}:1.4.0rc4"}
    run = fake({**TRTLLM_TAGS, "imagetools": None})
    by_name = {i.name: i for i in currency.backend_items(backend, run)}
    item = by_name[f"engine trtllm ({TRTLLM_REPO}:1.4.0rc4)"]
    assert item.state == "behind" and item.latest == "1.4.0rc5"


@pytest.mark.parametrize(
    "backend",
    [
        {"image": "vllm/vllm-openai:v0.30.0", "engine": "vllm"},
        {"engine": "tensorfold", "engine_tree": "/engines/tf"},
        {"engine": "vllm"},
    ],
)
def test_an_engine_pin_off_a_venv_engine_refuses(backend):
    # #1744: only the venv check reads the pin; elsewhere it would pass unread.
    spec = {**backend, "engine_pin": "0.29.0", "engine_pin_reason": PIN_REASON}
    with pytest.raises(ValueError, match="venv engine"):
        currency.backend_items(spec, fake(VLLM_LATEST))


def _pinned(tmp_path, pin="0.29.0"):
    return {
        "engine": "vllm",
        "engine_tree": str(_venv(tmp_path)),
        "engine_pin": pin,
        "engine_pin_reason": PIN_REASON,
    }


def test_server_facts_stamps_the_engine_pin_for_the_rows(tmp_path, monkeypatch):
    """main() gates and records from one lookup, and writes env.engine_pin."""
    spec = _pinned(tmp_path / "venv")
    tasks = tmp_path / "tasks.toml"
    tasks.write_text(
        "[backend.b]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in spec.items())
    )
    item = currency.Item(
        f"engine vllm (venv {tmp_path})",
        "0.29.0",
        "v0.31.0",
        "pinned",
        newer_releases=("v0.31.0", "v0.30.0"),
    )
    calls = []

    def items(backend, run=None):
        calls.append(backend)
        return [item]

    monkeypatch.setattr(currency, "backend_items", items)
    monkeypatch.setattr(
        server_facts, "check_current", lambda *a, **k: currency.refusal(k["items"])
    )
    monkeypatch.setattr(
        server_facts,
        "collect",
        lambda *a: {"directory": "d", "backend": "b", "env": {}},
    )
    out = tmp_path / "facts.json"
    rc = server_facts.main(
        ["--backend", "b", "--tasks-file", str(tasks), "--out", str(out)]
    )
    assert rc == 0
    assert len(calls) == 1  # one lookup for the gate and the facts
    rec = json.loads(out.read_text())["env"]["engine_pin"]
    assert rec == {
        "version": "0.29.0",
        "state": "pinned",
        "upstream": "v0.31.0",
        "pin": "0.29.0",
        "pin_reason": PIN_REASON,
        "newer_releases": ["v0.31.0", "v0.30.0"],
    }
    assert str(tmp_path) not in json.dumps(rec)


def test_a_pinned_engine_with_no_readable_release_is_unknown(tmp_path):
    run = fake({"import vllm": "0.29.0"})
    items = currency.backend_items(_pinned(tmp_path), run)
    assert [i.state for i in items] == ["unknown"]
    assert currency.refusal(items) is not None
    assert "pip install" not in items[0].fix
    assert "pins 0.29.0" in items[0].fix


def test_a_pin_at_the_latest_release_is_pinned_and_recorded(tmp_path):
    spec = _pinned(tmp_path, "0.31.0")
    items = currency.backend_items(spec, fake({**VLLM_LATEST, "import vllm": "0.31.0"}))
    assert [(i.state, i.newer_releases) for i in items] == [("pinned", ())]
    rec = currency.engine_record(items, spec)
    assert rec is not None
    assert rec["state"] == "pinned"
    assert "newer_releases" not in rec


def test_an_off_pin_engine_records_its_state(tmp_path):
    # The gate refuses it, so no row is written; the record still says so.
    spec = _pinned(tmp_path)
    items = currency.backend_items(spec, fake({**VLLM_LATEST, "import vllm": "0.30.0"}))
    rec = currency.engine_record(items, spec)
    assert rec is not None
    assert (rec["state"], rec["version"], rec["pin"]) == ("off-pin", "0.30.0", "0.29.0")
    assert "off its pin" in (currency.refusal(items) or "")


def test_a_pin_with_a_leading_v_matches(tmp_path):
    spec = _pinned(tmp_path, "v0.29.0")
    assert currency.engine_pin_of(spec) == "0.29.0"
    items = currency.backend_items(spec, fake({**VLLM_LATEST, "import vllm": "0.29.0"}))
    assert [i.state for i in items] == ["pinned"]


def test_newer_releases_list_each_release_past_the_pin(tmp_path):
    run = fake(
        {
            **VLLM_LATEST,
            "import vllm": "0.29.0",
            "release list": (
                "v0.32.0rc1 2026-12-14T00:00:00Z\n"
                "v0.31.0 2026-12-10T00:00:00Z\n"
                "v0.30.1 2026-12-01T00:00:00Z\n"
                "v0.30.0 2026-11-20T00:00:00Z\n"
                "v0.29.0 2026-11-01T00:00:00Z"
            ),
        }
    )
    items = currency.backend_items(_pinned(tmp_path), run)
    assert items[0].newer_releases == ("v0.31.0", "v0.30.1", "v0.30.0")


def test_every_engine_pin_in_tasks_toml_has_a_reason_on_a_venv_engine():
    """#1744: a pin nothing reads, or a pin with no reason, cannot land."""
    import tomllib

    tasks = pathlib.Path(__file__).resolve().parents[1] / "benchmarks/agent/tasks.toml"
    backends = tomllib.loads(tasks.read_text())["backend"]
    pinned = {n: s for n, s in backends.items() if s.get("engine_pin")}
    assert pinned, "no backend pins an engine; drop this test with the last pin"
    for name, spec in pinned.items():
        # engine_pin_of raises on a missing reason or a non-venv backend.
        assert currency.engine_pin_of(spec), name
