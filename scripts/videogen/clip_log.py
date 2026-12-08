"""The names that make_clip.py's log and units share with its readers (#1569).

`make_clip.py` writes one row per call to `CLIPS_DIR / LOG_NAME`, and
systemd user units keep its servers loaded. `scripts/cluster_heartbeat.py`
reads both. This module holds those names, so the heartbeat does not import
make_clip and its HTTP, tokenizer and claim code.

Standard library only (with `videogen.common`, also standard library only).
`make_clip.py` re-exports every name here; tests pin them equal.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re

from videogen.common import DEFAULT_ROOT, FAST_ARMS_FILE

#: The FastWan video server unit, always loaded on the head (#1559).
FASTWAN_UNIT = "local-llm-videogen-fastwan.service"
#: The Wan2.2-T2V-A14B + 4-step LoRA video server unit for the head (#1592).
A14B_UNIT = "local-llm-videogen-a14b.service"
#: The prompt-rewrite LLM unit, always loaded on the worker node (#1566).
REWRITE_UNIT = "local-llm-videogen-rewrite.service"
#: The arm whose server block the FastWan unit serves (`serve.py --model
#: fastwan`): its port and served model name are in FAST_ARMS_FILE.
FASTWAN_ARM = "fastwan-t2v"
#: The arm whose server block the A14B unit serves (`serve.py --model
#: wan-t2v-4step`): the #1412 recipe that #1585 pins by sha256.
A14B_ARM = "wan-t2v-4step"


@dataclasses.dataclass(frozen=True)
class VideoUnit:
    """The head unit that keeps one video arm's server loaded."""

    unit: str
    #: The server's name in the heartbeat ("FastWan").
    name: str
    issue: int


#: The video arms make_clip can send to, each with its head unit.
VIDEO_UNITS = {
    FASTWAN_ARM: VideoUnit(FASTWAN_UNIT, "FastWan", 1559),
    A14B_ARM: VideoUnit(A14B_UNIT, "A14B", 1592),
}
#: The fallback video arm, for code that must not depend on the machine:
#: make_clip's helpers when no arm is given, and the heartbeat when it
#: cannot read which video unit is enabled. make_clip itself takes the arm
#: whose unit holds the head's claim (`arm_for_unit`), and the heartbeat
#: reports the enabled video unit (#1592), so the switch needs no change here.
VIDEO_ARM = FASTWAN_ARM


def arm_for_unit(unit: str | None) -> str | None:
    """The video arm whose unit is `unit`, or None (no unit, or not a video
    unit)."""
    return next((a for a, v in VIDEO_UNITS.items() if v.unit == unit), None)


#: The rewrite LLM's port and served model name on the worker node.
#: tests/test_videogen_rewrite_unit.py pins both to the unit's ExecStart.
REWRITE_PORT = 8030
REWRITE_MODEL = "qwen3.6-35b-a3b-nvfp4"

#: Where clips and their log go by default. Outside every repository.
CLIPS_DIR = DEFAULT_ROOT / "clips"
LOG_NAME = "clips.jsonl"

#: The values of a row's `rewrite_outcome`: the rewrite was sent; the raw
#: prompt was sent; no rewrite was asked for. Null: the call stopped first.
REWRITE_OK, REWRITE_FAILED, REWRITE_OFF = "ok", "failed", "off"

#: The start of `rewrite_reason` when make_clip itself rejects a good reply.
#: The other failures start with extend_prompt's outcome code and a colon.
OVER_CAP_PREFIX = "over the token cap"
COUNT_FAILED_PREFIX = "the rewrite's tokens could not be counted"
#: extend_prompt's failure codes; tests/test_videogen_clip_log.py pins them
#: to extend_prompt.py.
EXTEND_CODES = frozenset(
    {"server_down", "timeout", "failed", "empty", "truncated", "refused"}
)


def video_server(arm: str, arms_file: pathlib.Path = FAST_ARMS_FILE) -> tuple[int, str]:
    """A video arm's server port and served model name, from its block.

    make_clip.py reads the same block; the heartbeat reads it here, so the
    two cannot name different ports (#1575).
    """
    arms = json.loads(arms_file.read_text())
    block = arms["servers"][arms["arms"][arm]["server"]]
    return int(block["port"]), str(block["served_model_name"])


def fastwan_server(arms_file: pathlib.Path = FAST_ARMS_FILE) -> tuple[int, str]:
    """The FastWan server's port and served model name."""
    return video_server(FASTWAN_ARM, arms_file)


def reason_code(reason: object) -> str:
    """A failed row's `rewrite_reason` as a short code: an extend_prompt code
    ("server_down"), "over_cap", "count_failed", or "other".

    Only the code: the detail after it can carry the worker's address.
    """
    text = str(reason or "").strip()
    if text.startswith(OVER_CAP_PREFIX):
        return "over_cap"
    if text.startswith(COUNT_FAILED_PREFIX):
        return "count_failed"
    m = re.match(r"([a-z_]+):", text)
    return m.group(1) if m and m.group(1) in EXTEND_CODES else "other"


__all__ = [
    "A14B_ARM",
    "A14B_UNIT",
    "CLIPS_DIR",
    "COUNT_FAILED_PREFIX",
    "EXTEND_CODES",
    "FASTWAN_ARM",
    "FASTWAN_UNIT",
    "FAST_ARMS_FILE",
    "LOG_NAME",
    "OVER_CAP_PREFIX",
    "REWRITE_FAILED",
    "REWRITE_MODEL",
    "REWRITE_OFF",
    "REWRITE_OK",
    "REWRITE_PORT",
    "REWRITE_UNIT",
    "VIDEO_ARM",
    "VIDEO_UNITS",
    "VideoUnit",
    "arm_for_unit",
    "fastwan_server",
    "reason_code",
    "video_server",
]
