"""The A14B head unit and make_clip's arm in one place (#1592).

The unit file systemd/local-llm-videogen-a14b.service is read as text;
nothing starts. make_clip's HTTP, claim and token count are fakes.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import cluster_heartbeat as hb
import service_claim
from videogen import a14b_ab, clip_log, generate, lora_check, make_clip
from videogen.common import FAST_ARMS_FILE, Refused

UNIT = ROOT / "systemd" / "local-llm-videogen-a14b.service"
FASTWAN_UNIT = ROOT / "systemd" / "local-llm-videogen-fastwan.service"
A14B_MODEL = "Wan-AI/Wan2.2-T2V-A14B-Diffusers+lightx2v-4step"
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64


def arms() -> dict[str, Any]:
    data: dict[str, Any] = generate.load_json(FAST_ARMS_FILE)
    return data


def block() -> dict[str, Any]:
    a = arms()
    return dict(a["servers"][a["arms"][clip_log.A14B_ARM]["server"]])


def unit_lines(key: str, path: pathlib.Path = UNIT) -> list[str]:
    return [
        line.split("=", 1)[1]
        for line in path.read_text().splitlines()
        if line.startswith(key + "=")
    ]


# --- the unit file ------------------------------------------------------------


def test_the_unit_execs_the_recipes_server_block() -> None:
    [start] = unit_lines("ExecStart")
    server = arms()["arms"][clip_log.A14B_ARM]["server"]
    assert start == (
        f"%h/git/local-llm/.venv/bin/python scripts/videogen/serve.py "
        f"--model {server} --exec"
    )


def test_the_block_names_the_recipes_model_lora_files_and_port() -> None:
    """Anchor known absolutes: the #1412 model, both LoRA files high noise
    first, and the port the unit's header names."""
    argv = [str(a) for a in block()["argv"]]
    assert argv[argv.index("serve") + 1] == "~/models/Wan2.2-T2V-A14B-Diffusers"
    files = arms()["arms"][clip_log.A14B_ARM]["lora"]["files"]
    i = argv.index("--lora-path")
    assert [pathlib.Path(a).name for a in argv[i + 1 : i + 3]] == files
    assert "high_noise" in files[0] and "low_noise" in files[1]
    assert argv[argv.index("--lora-backend") + 1] == "distill"
    assert block()["port"] == 8041
    assert block()["served_model_name"] == A14B_MODEL
    text = UNIT.read_text()
    assert ":8041" in text
    assert "Wan2.2-T2V-A14B-Diffusers" in text
    assert "Wan2.2-Distill-Loras" in text


def test_the_unit_memory_limits_are_the_server_blocks_scope() -> None:
    assert unit_lines("MemoryMax") == [block()["scope"]["MemoryMax"]]
    assert unit_lines("MemorySwapMax") == [block()["scope"]["MemorySwapMax"]]
    assert unit_lines("MemoryMax") == unit_lines("MemoryMax", FASTWAN_UNIT)


def test_the_unit_claims_as_the_fastwan_unit_does() -> None:
    assert UNIT.name == clip_log.A14B_UNIT
    assert unit_lines("ExecStartPre") == unit_lines("ExecStartPre", FASTWAN_UNIT)
    assert unit_lines("ExecStopPost") == unit_lines("ExecStopPost", FASTWAN_UNIT)
    claim, _check = unit_lines("ExecStartPost")
    assert not claim.startswith("-")  # a "-" would ignore a failed claim
    [fastwan_claim] = unit_lines("ExecStartPost", FASTWAN_UNIT)
    assert claim == fastwan_claim.replace(
        '"FastWan video server, always loaded (#1559)"',
        '"Wan2.2-A14B 4-step video server, always loaded (#1592)"',
    ).replace(f"--service {clip_log.FASTWAN_UNIT}", f"--service {clip_log.A14B_UNIT}")
    env = unit_lines("Environment")
    assert f"LOCAL_LLM_AGENT={clip_log.A14B_UNIT}" in env
    assert "LOCAL_LLM_MODEL=none" in env and "LOCAL_LLM_EFFORT=none" in env
    assert unit_lines("Restart") == ["on-failure"]
    # A cold start with the LoRA check takes up to about 8 min a cycle (up
    # to 13 min on a wait timeout): 600 s would never hold 3 starts, and
    # the restarts would never stop (#1592 review).
    assert unit_lines("StartLimitIntervalSec") == ["3600"]
    assert unit_lines("StartLimitBurst") == ["3"]


def test_the_unit_fails_closed_on_the_lora_check() -> None:
    """The check runs after the claim, as a start step: a refusal fails the
    start. The start timeout leaves room for the whole wait."""
    _claim, check = unit_lines("ExecStartPost")
    assert check.endswith(
        f"python scripts/videogen/lora_check.py --arm {clip_log.A14B_ARM}"
    )
    assert not check.startswith("-")  # a "-" would ignore the failure
    [timeout] = unit_lines("TimeoutStartSec")
    assert int(timeout) >= lora_check.WAIT_S + 60


def test_the_unit_names_no_host_or_user() -> None:
    text = UNIT.read_text()
    assert not re.search(r"192\.168\.|/home/|\.internal\b", text)


def test_the_recipe_sha256_still_matches_the_prereg() -> None:
    """The head serves the locked block unchanged (#1585's pin)."""
    assert a14b_ab.recipe_sha256() == a14b_ab.load_prereg().recipe_sha256


# --- one arm constant -----------------------------------------------------------


def test_every_video_arm_has_a_block_and_a_unit_file() -> None:
    assert clip_log.VIDEO_ARM in clip_log.VIDEO_UNITS
    for arm, spec in clip_log.VIDEO_UNITS.items():
        assert arm in arms()["arms"]
        assert (ROOT / "systemd" / spec.unit).is_file()


def test_the_heartbeat_reads_every_video_unit() -> None:
    """The heartbeat probes both video units and reports the enabled one."""
    heads = [u for u in hb.ALWAYS_LOADED if u.node == "head"]
    assert [u.unit for u in heads] == [v.unit for v in clip_log.VIDEO_UNITS.values()]
    for spec, arm in zip(heads, clip_log.VIDEO_UNITS, strict=True):
        assert spec.issue == clip_log.VIDEO_UNITS[arm].issue
        assert spec.target() == clip_log.video_server(arm)


@pytest.mark.parametrize(
    ("unit", "arm"),
    [
        (clip_log.FASTWAN_UNIT, clip_log.FASTWAN_ARM),
        (clip_log.A14B_UNIT, clip_log.A14B_ARM),
        (None, None),
        ("local-llm-videogen-rewrite.service", None),
    ],
)
def test_the_claim_holder_picks_the_arm(unit: str | None, arm: str | None) -> None:
    hold = None if unit is None else service_claim.Hold(unit, 1, "x")
    assert clip_log.arm_for_unit(unit) == arm
    got = make_clip.arm_from_claim(hold)
    if arm is not None:
        assert got == arm
    else:
        assert isinstance(got, Refused)
        text = str(got)
        assert clip_log.FASTWAN_UNIT in text and clip_log.A14B_UNIT in text
        assert "--arm" in text


def test_the_cli_offers_both_arms() -> None:
    assert set(make_clip.ARMS) == {clip_log.FASTWAN_ARM, clip_log.A14B_ARM}


# --- make_clip --arm wan-t2v-4step ----------------------------------------------


class Fake:
    def __init__(self, hold: service_claim.Hold | None) -> None:
        self.hold = hold
        self.posts: list[str] = []
        self.counted: list[str] = []

    def get(self, url: str, timeout: float) -> str | None:
        if url.endswith("/version"):
            return json.dumps({"version": "0.32.0"})
        return json.dumps({"data": [{"id": A14B_MODEL}]})

    def post(
        self, url: str, body: bytes, content_type: str, timeout: float
    ) -> generate.Reply:
        self.posts.append(url)
        return generate.Reply(200, {}, MP4)

    def count(self, texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        self.counted.append(arm)
        return [len(t.split()) + 1 for t in texts]

    def deps(self) -> make_clip.Deps:
        return make_clip.Deps(
            post=self.post,
            get=self.get,
            seed=lambda: 7,
            claim=lambda: self.hold,
            count_tokens=self.count,
        )


A14B_HOLD = service_claim.Hold(clip_log.A14B_UNIT, 4242, "A14B")
FASTWAN_HOLD = service_claim.Hold(clip_log.FASTWAN_UNIT, 4242, "FastWan")


def test_the_a14b_request_is_the_recipe() -> None:
    fields = make_clip.build_request("x", 1, arm=clip_log.A14B_ARM).fields
    assert (fields["width"], fields["height"]) == ("832", "480")
    assert fields["num_frames"] == "81"
    assert fields["num_inference_steps"] == "4"
    assert fields["model"] == A14B_MODEL


def test_make_clip_sends_to_the_a14b_server(tmp_path: pathlib.Path) -> None:
    fake = Fake(A14B_HOLD)
    result = make_clip.make_clip(
        "a corgi surfs",
        out_dir=tmp_path,
        rewrite=None,
        deps=fake.deps(),
        arm=clip_log.A14B_ARM,
    )
    assert result.outcome == make_clip.OK
    assert fake.posts == ["http://127.0.0.1:8041" + generate.ENDPOINT]
    assert fake.counted == [clip_log.A14B_ARM]
    row = json.loads((tmp_path / make_clip.LOG_NAME).read_text())
    assert row["arm"] == clip_log.A14B_ARM
    assert row["model"] == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"


@pytest.mark.parametrize("hold", [FASTWAN_HOLD, None])
def test_make_clip_refuses_without_the_a14b_units_claim(
    tmp_path: pathlib.Path, hold: service_claim.Hold | None
) -> None:
    fake = Fake(hold)
    result = make_clip.make_clip(
        "a corgi surfs",
        out_dir=tmp_path,
        rewrite=None,
        deps=fake.deps(),
        arm=clip_log.A14B_ARM,
    )
    assert result.outcome == make_clip.REFUSED
    assert clip_log.A14B_UNIT in (result.error or "")
    assert fake.posts == []


@pytest.mark.parametrize(
    ("hold", "posts"),
    [
        (A14B_HOLD, ["http://127.0.0.1:8041" + generate.ENDPOINT]),
        (FASTWAN_HOLD, []),  # the fake serves A14B only: refused, no post
    ],
)
def test_make_clip_with_no_arm_follows_the_claim(
    tmp_path: pathlib.Path, hold: service_claim.Hold, posts: list[str]
) -> None:
    fake = Fake(hold)
    make_clip.make_clip("a corgi", out_dir=tmp_path, rewrite=None, deps=fake.deps())
    assert fake.posts == posts
    row = json.loads((tmp_path / make_clip.LOG_NAME).read_text())
    assert row["arm"] == clip_log.arm_for_unit(hold.unit)


@pytest.mark.parametrize(
    "hold", [None, service_claim.Hold("local-llm-videogen-rewrite.service", 1, "x")]
)
def test_make_clip_with_no_arm_refuses_without_a_video_unit(
    tmp_path: pathlib.Path, hold: service_claim.Hold | None
) -> None:
    fake = Fake(hold)
    result = make_clip.make_clip(
        "a corgi", out_dir=tmp_path, rewrite=None, deps=fake.deps()
    )
    assert result.outcome == make_clip.REFUSED
    assert result.exit_code == 2
    error = result.error or ""
    assert clip_log.FASTWAN_UNIT in error and clip_log.A14B_UNIT in error
    assert "--arm" in error
    assert fake.posts == [] and fake.counted == []
    row = json.loads((tmp_path / make_clip.LOG_NAME).read_text())
    assert (row["arm"], row["model"], row["server"]) == (None, None, None)
    assert row["outcome"] == make_clip.REFUSED


def test_the_cli_passes_the_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(prompt: str, **kw: Any) -> make_clip.Result:
        seen.update(kw)
        return make_clip.Result(make_clip.OK, 1, None, None, None)

    monkeypatch.setattr(make_clip, "make_clip", fake)
    assert make_clip.main(["a corgi", "--arm", clip_log.A14B_ARM]) == 0
    assert seen["arm"] == clip_log.A14B_ARM
    assert make_clip.main(["a corgi"]) == 0
    assert seen["arm"] is None  # make_clip takes it from the claim
