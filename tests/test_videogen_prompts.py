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
