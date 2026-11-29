"""The names that make_clip.py's log and units share with its readers (#1569).

`make_clip.py` writes one row per call to `CLIPS_DIR / LOG_NAME`, and two
systemd user units keep its servers loaded. `scripts/cluster_heartbeat.py`
reads both. This module holds those names, so the heartbeat does not import
make_clip and its HTTP, tokenizer and claim code.

Standard library only (with `videogen.common`, also standard library only).
`make_clip.py` re-exports every name here; tests pin them equal.
"""

from __future__ import annotations

import re

from videogen.common import DEFAULT_ROOT

#: The FastWan video server unit, always loaded on the head (#1559).
FASTWAN_UNIT = "local-llm-videogen-fastwan.service"
#: The prompt-rewrite LLM unit, always loaded on the worker node (#1566).
REWRITE_UNIT = "local-llm-videogen-rewrite.service"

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
