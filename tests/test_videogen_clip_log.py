"""scripts/videogen/clip_log.py: the clip log's shared names (#1569)."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from videogen import clip_log, extend_prompt, make_clip


def test_make_clip_re_exports_the_shared_names():
    assert make_clip.ARM == clip_log.VIDEO_ARM
    assert make_clip.UNIT == clip_log.VIDEO_UNITS[clip_log.VIDEO_ARM].unit
    assert make_clip.REWRITE_UNIT == clip_log.REWRITE_UNIT
    assert make_clip.CLIPS_DIR == clip_log.CLIPS_DIR
    assert make_clip.LOG_NAME == clip_log.LOG_NAME == "clips.jsonl"
    assert (make_clip.REWRITE_OK, make_clip.REWRITE_FAILED, make_clip.REWRITE_OFF) == (
        "ok",
        "failed",
        "off",
    )


def test_the_extend_codes_match_extend_prompt():
    failures = {
        extend_prompt.SERVER_DOWN,
        extend_prompt.TIMEOUT,
        extend_prompt.FAILED,
        extend_prompt.EMPTY,
        extend_prompt.TRUNCATED,
        extend_prompt.REFUSED,
    }
    assert failures == clip_log.EXTEND_CODES


def test_reason_code():
    assert (
        clip_log.reason_code("server_down: <urlopen error 10.0.0.2>") == "server_down"
    )
    assert clip_log.reason_code("timeout: no answer in 30 s") == "timeout"
    assert clip_log.reason_code("over the token cap: 530 tokens") == "over_cap"
    got = clip_log.reason_code("the rewrite's tokens could not be counted: x")
    assert got == "count_failed"
    assert clip_log.reason_code("weird: thing") == "other"
    assert clip_log.reason_code(None) == "other"
