"""benchmarks/videogen/prompts/v1.json: the frozen prompts and checklists (#1404).

v1 was frozen on 2026-11-17 and the judge control scored 33 of 33 against it
(#1402). A change to the prompts or the checklists is a new version file, not
an edit to this one: scores from v1 compare only with v1.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from videogen import frames

V1 = ROOT / "benchmarks" / "videogen" / "prompts" / "v1.json"

#: sha256 of v1.json as frozen. Bytes, not shape: a reformat is an edit too.
V1_SHA256 = "cbca6a71d8d9ac6bec7569bbaa63825a3a6713a0c82e68a69d4791f1d4a5e220"


def test_v1_loads_with_three_clips_and_33_items() -> None:
    data = json.loads(V1.read_text())
    assert data["version"] == "v1"
    clips = data["clips"]
    assert len(clips) == 3
    assert [len(c["checklist"]) for c in clips] == [12, 11, 10]
    assert all(c["prompt"] for c in clips)
    assert data["defects"]


def test_v1_is_byte_for_byte_frozen() -> None:
    assert hashlib.sha256(V1.read_bytes()).hexdigest() == V1_SHA256


REFS = ROOT / "benchmarks" / "videogen" / "refs-v1.json"
HEX64 = re.compile(r"[0-9a-f]{64}")


def test_refs_v1_names_the_three_v1_clips() -> None:
    refs = json.loads(REFS.read_text())
    prompts = json.loads(V1.read_text())
    assert [c["ref"] for c in refs["clips"]] == [c["ref"] for c in prompts["clips"]]
    assert [c["duration"] for c in refs["clips"]] == ["8.0", "6.0", "4.5"]
    assert [c["crop"] for c in refs["clips"]] == [None, None, "1080:608:0:700"]
    for clip in refs["clips"]:
        assert HEX64.fullmatch(clip["sha256"])
        names = sorted(clip["frames_sha256"])
        stills = [n for n in names if frames.STILL.match(n)]
        assert names == sorted(["first.png", "strip.jpg", *stills])
        # One still a second, rounded up: 8 s, 6 s, 4.5 s.
        assert len(stills) == math.ceil(float(clip["duration"]))
        assert all(HEX64.fullmatch(d) for d in clip["frames_sha256"].values())


def test_refs_v1_frames_used_the_current_parameters() -> None:
    """A change to frames.PARAMS changes every frame: it needs refs-v2.json."""
    refs = json.loads(REFS.read_text())
    assert refs["frames"]["params"] == frames.PARAMS
    assert refs["frames"]["font"] == frames.FONT_NAME


MEME = ROOT / "benchmarks" / "videogen" / "prompts" / "meme-v1.json"
#: sha256 of meme-v1.json as frozen for the #1562 A/B.
MEME_SHA256 = "205ab87a41328bd5c44ef37dcd0f9bc7602b10d3b7c912b6548696150c75e9ad"


def test_meme_v1_has_six_short_prompts_with_checklists() -> None:
    data = json.loads(MEME.read_text())
    assert data["version"] == "meme-v1"
    clips = data["clips"]
    assert [c["name"] for c in clips] == [
        "corgi-surf",
        "cat-laptop",
        "raccoon-dj",
        "hamster-chef",
        "retriever-cape",
        "penguin-sled",
    ]
    for clip in clips:
        assert clip["id"] == f"{clip['name']}-v1"
        assert re.fullmatch(r"[a-z][a-z-]*", clip["name"])
        assert 7 <= len(clip["checklist"]) <= 10
        assert len(clip["prompt"].split()) <= 20  # short: the rewrite makes it long
        # The action items: checklist numbers about the prompt's verb (#1562).
        actions = clip["action_items"]
        assert actions and len(set(actions)) == len(actions)
        assert all(1 <= n <= len(clip["checklist"]) for n in actions)
    assert len(data["defects"]) == 6


def test_meme_v1_is_byte_for_byte_frozen() -> None:
    assert hashlib.sha256(MEME.read_bytes()).hexdigest() == MEME_SHA256


def test_meme_v1_tags_the_actions_that_failed_in_1559() -> None:
    """corgi-surf missed surfing; cat-laptop missed the slam (#1559)."""
    clips = {c["name"]: c for c in json.loads(MEME.read_text())["clips"]}

    def action_text(name: str) -> str:
        c = clips[name]
        return " ".join(c["checklist"][n - 1] for n in c["action_items"])

    assert "surfboard moves across the water" in action_text("corgi-surf")
    assert "fast, hard push" in action_text("cat-laptop")


MEME_V2 = ROOT / "benchmarks" / "videogen" / "prompts" / "meme-v2.json"
#: sha256 of meme-v2.json as set for the #1567 A/B, before any clip.
MEME_V2_SHA256 = "e59fe75b3d10fd13e822629e3869bb05f48740abb42039c84efef3d2f616d007"
MEME_V2_NEW = [
    "goat-scooter",
    "beaver-canoe",
    "bear-wheelbarrow",
    "owl-typewriter",
    "koala-rocker",
    "cat-vacuum",
    "pug-bicycle",
    "hedgehog-ladder",
]


def test_meme_v2_has_eight_new_prompts_and_two_from_meme_v1() -> None:
    data = json.loads(MEME_V2.read_text())
    assert data["version"] == "meme-v2"
    clips = data["clips"]
    names = [c["name"] for c in clips]
    assert names == [*MEME_V2_NEW, "retriever-cape", "penguin-sled"]
    for clip in clips:
        assert clip["id"] == f"{clip['name']}-v1"
        assert re.fullmatch(r"[a-z][a-z-]*", clip["name"])
        # 6, not meme-v1's 7: koala-rocker lost an item that a still chair
        # passed (#1567 review), and no item was invented to fill the gap.
        assert 6 <= len(clip["checklist"]) <= 10
        assert len(clip["prompt"].split()) <= 20  # short: the rewrite makes it long
        actions = clip["action_items"]
        assert actions and len(set(actions)) == len(actions)
        assert all(1 <= n <= len(clip["checklist"]) for n in actions)
    # The same defect list as meme-v1, so the judge's form does not change.
    assert data["defects"] == json.loads(MEME.read_text())["defects"]


def test_meme_v2_copies_penguin_and_retriever_word_for_word() -> None:
    """The two prompts where the #1562 rewrite changed the action."""
    v1 = {c["name"]: c for c in json.loads(MEME.read_text())["clips"]}
    v2 = {c["name"]: c for c in json.loads(MEME_V2.read_text())["clips"]}
    for name in ("penguin-sled", "retriever-cape"):
        assert v2[name]["prompt"] == v1[name]["prompt"]
        assert v2[name]["checklist"] == v1[name]["checklist"]
    # On purpose, not a copy: item 4 (the penguin sits or lies on the sled)
    # was false in all six #1562 rewrite scores, so v2 scores it as action.
    assert v1["penguin-sled"]["action_items"] == [5, 7, 8]
    assert v2["penguin-sled"]["action_items"] == [4, 5, 7, 8]
    assert v2["retriever-cape"]["action_items"] == v1["retriever-cape"]["action_items"]


def test_meme_v2_action_items_name_the_posture_and_the_motion() -> None:
    """Each action item must be about the verb, after the review renumbering."""
    clips = {c["name"]: c for c in json.loads(MEME_V2.read_text())["clips"]}

    def action_text(name: str) -> str:
        c = clips[name]
        return " ".join(c["checklist"][n - 1] for n in c["action_items"])

    assert "sits in the canoe" in action_text("beaver-canoe")
    assert "sits or lies on the sled" in action_text("penguin-sled")
    assert "rocks back and forth" in action_text("koala-rocker")
    assert "higher rung at the end" in action_text("hedgehog-ladder")
    assert "two or more frames" in action_text("owl-typewriter")


def test_meme_v2_new_prompts_are_not_meme_v1_prompts() -> None:
    v1 = {c["prompt"] for c in json.loads(MEME.read_text())["clips"]}
    v2 = {c["name"]: c for c in json.loads(MEME_V2.read_text())["clips"]}
    assert all(v2[n]["prompt"] not in v1 for n in MEME_V2_NEW)


def test_meme_v2_is_byte_for_byte_frozen() -> None:
    assert hashlib.sha256(MEME_V2.read_bytes()).hexdigest() == MEME_V2_SHA256
