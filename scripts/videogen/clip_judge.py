"""Score one clip's checklist from its stored frames with a local VLM (#1578).

    clip_judge.py --frames DIR --prompts meme-v2.json --clip bear-wheelbarrow \\
        [--server http://10.0.0.2:8030] [--model NAME] [--prompt-file FILE]

The blind judges of #1562 and #1567 (judge.py) read a clip's stills (`s*.jpg`,
1 fps) and its strip (`strip.jpg`, 8 tiles at 4 fps) and mark each checklist
item true or false. This script asks a local vision LLM the same question
about the same images, so its verdicts can pick the best of N seeds without
a person or a hosted model.

**The images** are exactly the files the blind judges read. `load_frames`
takes every `s*.jpg` and `strip.jpg` in the frames directory, and refuses
unless the stills on disk are the stills `meta.json` names and every file
matches the sha256 `meta.json` recorded. The JPEG bytes go to the server
unchanged, as base64 data URLs, in name order, each after a one-line text
label. The result records each image's sha256.

**The judge prompt** lives in a JSON file (`--prompt-file`, default
`benchmarks/videogen/clip-judge-prompt-v1.json`): the system text, the user
text with `{checklist}` and `{count}` slots, the labels, and the request
settings (temperature, seed, token limit, thinking, response format). The
file carries the sha256 of those fields; `load_prompt` refuses a file whose
fields do not match it, so an edit cannot pass as the frozen prompt.
`FROZEN_SHA256` pins the version the #1578 test run used.

**The reply** must be one JSON object and nothing else:
`{"items": [{"n": 1, "why": "...", "true": true}, ...]}`, one entry per
checklist item, numbered 1..N in order, `true` a JSON boolean. When the
prompt's `request.notes` is true, the object also holds `notes` (text),
first: a description of the frames written before any verdict. Anything else
(text around the object, a code fence, a missing or extra item or key, a
repeated key, a number where a boolean belongs, a cut-off reply) is
`unknown`, with the reason. A thinking block is removed first, as
extend_prompt.py does.

**Outcomes.** `ok` (every item has a verdict); `unknown` (the server
answered, but the reply gives no usable verdict: a parse failure, a cut-off
reply, a 4xx); `error` (no connection, a timeout or a 5xx: the server could
not answer, so a caller may retry; #1578's pre-registration counts only a
parse failure as unknown). `judge` never raises for a bad reply.

**Token probabilities (#1583).** With `logprobs=N` (`--logprobs N`), the
request also asks for the top N token logprobs, and an `ok` judgment carries
`p_true`: per item, P(true) = exp(lp_true) / (exp(lp_true) + exp(lp_false)),
read at the token that holds the item's `true`/`false` value. The verdicts
still come from the parsed text alone, so the parser stays strict. When the
other value is not among the top N, its probability counts as 0 and the item
is listed in `p_missing`. When the tokens cannot be matched to the items
(the tokens do not rebuild the reply, a value is split across tokens),
`p_true` holds None for those items and `p_note` says why. With logprobs off
(the default) the request and the result are as before.

Exit codes: 0 ok, 1 unknown or error, 2 refused before any request.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import http.client
import json
import logging
import math
import pathlib
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen.common import BENCH_DIR, Refused, sha256
from videogen.extend_prompt import (
    HttpReply,
    Post,
    is_timeout,
    parse_reply,
    strip_thinking,
    urllib_post,
)

import logs

logger = logging.getLogger(__name__)

PROMPT_FILE = BENCH_DIR / "clip-judge-prompt-v1.json"
#: The sha256 of the frozen judge prompt (#1578), set in the commit that
#: froze it, before the first #1567 request. clip_judge_eval.py refuses the
#: test set with any other prompt.
FROZEN_SHA256: str | None = (
    "4d86991c19bf425ab953b14024646ae6334bcc4825c8f81bfbad13deea75bc93"
)
DEFAULT_SERVER = "http://10.0.0.2:8030"
DEFAULT_MODEL = "qwen3.6-35b-a3b-nvfp4"
ENDPOINT = "/v1/chat/completions"
#: Seconds to wait for one judgment.
TIMEOUT_S = 300.0
#: The reply text a result keeps, at most.
RAW_CHARS = 20000
STILL = re.compile(r"^s\d+\.jpg$")
STRIP = "strip.jpg"
#: The fields of the prompt file that its sha256 covers.
PROMPT_FIELDS = ("system", "user", "still_label", "strip_label", "request")
REQUEST_KEYS = {
    "temperature",
    "seed",
    "max_tokens",
    "thinking",
    "response_format",
    "notes",
}

OK, UNKNOWN, ERROR = "ok", "unknown", "error"


@dataclasses.dataclass(frozen=True)
class JudgePrompt:
    """The judge prompt file, checked against its sha256."""

    version: str
    system: str
    user: str
    still_label: str
    strip_label: str
    request: Mapping[str, Any]
    sha256: str


@dataclasses.dataclass(frozen=True)
class Frame:
    name: str
    path: pathlib.Path
    sha256: str


@dataclasses.dataclass(frozen=True)
class Judgment:
    """One clip's verdicts. `items` is set only when `outcome` is ok."""

    outcome: str
    items: tuple[bool, ...] | None
    reasons: tuple[str, ...] | None
    reason: str | None  # why the outcome is not ok
    raw: str | None
    seconds: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    images: dict[str, str]  # file name -> sha256
    #: Per item P(true) from the token logprobs (#1583); None when logprobs
    #: were off or the reply is not ok.
    p_true: tuple[float | None, ...] | None = None
    #: Items (1-based) whose other value was not in the top logprobs.
    p_missing: tuple[int, ...] = ()
    #: Why some or all of `p_true` is None, when logprobs were on.
    p_note: str | None = None
    #: Per item (logprob of true, logprob of false) at the value token.
    p_logprobs: tuple[tuple[float | None, float | None] | None, ...] | None = None

    @property
    def exit_code(self) -> int:
        return 0 if self.outcome == OK else 1


@dataclasses.dataclass
class Deps:
    """Everything that reaches outside the process. Tests replace them."""

    post: Post = urllib_post
    clock: Callable[[], float] = time.monotonic


def prompt_digest(fields: Mapping[str, Any]) -> str:
    """The sha256 of the prompt fields, in a canonical JSON form."""
    canon = json.dumps(
        {k: fields[k] for k in PROMPT_FIELDS},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def load_prompt(path: pathlib.Path = PROMPT_FILE) -> JudgePrompt:
    """The judge prompt. Raise Refused if it is malformed or its sha256 is off."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{path} is not readable JSON: {err}") from err
    if not isinstance(data, dict):
        raise Refused(f"{path} must hold a JSON object")
    missing = [k for k in PROMPT_FIELDS if k not in data]
    if missing:
        raise Refused(f"{path} has no {missing}")
    for key in ("system", "user", "still_label", "strip_label"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise Refused(f"{path}: {key} must be non-empty text")
    for slot in ("{checklist}", "{count}"):
        if slot not in data["user"]:
            raise Refused(f"{path}: the user text has no {slot} slot")
    if "{name}" not in data["still_label"] or "{second}" not in data["still_label"]:
        raise Refused(f"{path}: still_label needs {{name}} and {{second}}")
    request = data["request"]
    if not isinstance(request, dict) or set(request) != REQUEST_KEYS:
        raise Refused(f"{path}: request must hold exactly {sorted(REQUEST_KEYS)}")
    if request["response_format"] not in ("json_schema", "none"):
        raise Refused(f"{path}: response_format must be json_schema or none")
    if not isinstance(request["notes"], bool):
        raise Refused(f"{path}: request.notes must be true or false")
    digest = prompt_digest(data)
    if digest != data.get("sha256"):
        raise Refused(
            f"{path}: the prompt fields have sha256 {digest}, not the recorded "
            f"{data.get('sha256')}; the prompt was changed"
        )
    return JudgePrompt(
        version=str(data.get("version")),
        system=data["system"],
        user=data["user"],
        still_label=data["still_label"],
        strip_label=data["strip_label"],
        request=request,
        sha256=digest,
    )


def load_frames(frames: pathlib.Path) -> list[Frame]:
    """The stills, then the strip, each checked against meta.json.

    Raise Refused when the stills on disk are not the ones meta.json names,
    or a file does not match its recorded sha256: those are the images the
    blind judges saw, or the comparison is not fair.
    """
    meta_path = frames / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{meta_path} is not readable JSON: {err}") from err
    hashes = meta.get("outputs_sha256") if isinstance(meta, dict) else None
    if not isinstance(hashes, dict):
        raise Refused(f"{meta_path} has no outputs_sha256 object")
    on_disk = sorted(p.name for p in frames.iterdir() if STILL.match(p.name))
    in_meta = sorted(n for n in hashes if STILL.match(n))
    if on_disk != in_meta or not on_disk:
        raise Refused(
            f"{frames}: stills on disk {on_disk} are not the stills "
            f"meta.json names {in_meta}"
        )
    out = []
    for name in (*on_disk, STRIP):
        path = frames / name
        if not path.is_file() or name not in hashes:
            raise Refused(f"{frames}: no {name}, or meta.json has no hash for it")
        got = sha256(path)
        if got != hashes[name]:
            raise Refused(f"{path} does not match the sha256 in meta.json")
        out.append(Frame(name, path, got))
    return out


def reply_schema(count: int, notes: bool = False) -> dict[str, Any]:
    """The JSON schema of a reply with `count` items; with `notes`, a text
    field `notes` comes first, so the model describes the frames before it
    gives a verdict."""
    top: dict[str, Any] = {"notes": {"type": "string"}} if notes else {}
    return {
        "type": "object",
        "properties": {
            **top,
            "items": {
                "type": "array",
                "minItems": count,
                "maxItems": count,
                "items": {
                    "type": "object",
                    "properties": {
                        "n": {"type": "integer"},
                        "why": {"type": "string"},
                        "true": {"type": "boolean"},
                    },
                    "required": ["n", "why", "true"],
                    "additionalProperties": False,
                },
            },
        },
        "required": [*top, "items"],
        "additionalProperties": False,
    }


def render_user(prompt: JudgePrompt, checklist: Sequence[str]) -> str:
    lines = "\n".join(f"{n}. {item}" for n, item in enumerate(checklist, 1))
    return prompt.user.replace("{checklist}", lines).replace(
        "{count}", str(len(checklist))
    )


def build_body(
    prompt: JudgePrompt,
    checklist: Sequence[str],
    frames: Sequence[Frame],
    *,
    model: str,
    images: Mapping[str, bytes],
    logprobs: int = 0,
) -> dict[str, Any]:
    """The chat request: the system text, then each image after its label,
    then the checklist. `images` maps a frame name to its bytes. `logprobs`
    > 0 asks for that many top logprobs per token; 0 adds nothing."""
    content: list[dict[str, Any]] = []
    second = 0
    for frame in frames:
        if frame.name == STRIP:
            label = prompt.strip_label
        else:
            label = prompt.still_label.replace("{name}", frame.name[:-4]).replace(
                "{second}", str(second)
            )
            second += 1
        content.append({"type": "text", "text": label})
        data = base64.b64encode(images[frame.name]).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{data}"},
            }
        )
    content.append({"type": "text", "text": render_user(prompt, checklist)})
    req = prompt.request
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt.system},
            {"role": "user", "content": content},
        ],
        "temperature": req["temperature"],
        "seed": req["seed"],
        "max_tokens": req["max_tokens"],
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(req["thinking"])},
    }
    if req["response_format"] == "json_schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "clip_judge",
                "strict": True,
                "schema": reply_schema(len(checklist), bool(req["notes"])),
            },
        }
    if logprobs > 0:
        body["logprobs"] = True
        body["top_logprobs"] = logprobs
    return body


class DuplicateKey(ValueError):
    """A JSON object holds the same key twice."""


def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateKey(f"duplicate key {key!r}")
        out[key] = value
    return out


def parse_verdicts(
    text: str, count: int, notes: bool = False
) -> tuple[tuple[bool, ...], tuple[str, ...]]:
    """(one verdict per item, one reason per item) from the reply text.

    With `notes`, the object must also hold `notes` (text), and nothing else.
    Raise ValueError or TypeError for anything but `{"items": [...]}` with exactly
    `count` entries, numbered 1..count in order, each holding exactly `n`
    (an integer), `why` (text) and `true` (a boolean).
    """
    try:
        data = json.loads(text, object_pairs_hook=no_duplicates)
    except DuplicateKey:
        raise
    except ValueError as err:
        raise ValueError(f"not one JSON value: {err}") from err
    except RecursionError as err:
        # json.loads recurses once per nesting level: `[[[[...` is a bad
        # reply, not a crash.
        raise ValueError("the JSON nests too deeply") from err
    keys = {"notes", "items"} if notes else {"items"}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError(
            f"the reply is not an object with exactly the keys {sorted(keys)}"
        )
    if notes and not isinstance(data["notes"], str):
        raise TypeError("'notes' is not text")
    items = data["items"]
    if not isinstance(items, list):
        raise TypeError("'items' is not a list")
    if len(items) != count:
        raise ValueError(f"{len(items)} items, not {count}")
    verdicts: list[bool] = []
    reasons: list[str] = []
    for want, item in enumerate(items, 1):
        if not isinstance(item, dict) or set(item) != {"n", "why", "true"}:
            raise ValueError(f"item {want} does not hold exactly n, why and true")
        n = item["n"]
        if not isinstance(n, int) or isinstance(n, bool) or n != want:
            raise ValueError(f"item {want} is numbered {n!r}")
        if not isinstance(item["true"], bool):
            raise TypeError(f"item {want}: 'true' is not a boolean")
        if not isinstance(item["why"], str):
            raise TypeError(f"item {want}: 'why' is not text")
        verdicts.append(item["true"])
        reasons.append(item["why"])
    return tuple(verdicts), tuple(reasons)


#: One generated token: (text, logprob, [(alternative text, logprob), ...]).
Token = tuple[str, float, list[tuple[str, float]]]
#: Special tokens that may follow the reply text in the token list.
SPECIAL_TAIL = re.compile(r"^(?:<\|[^|<>]*\|>)*$")


def reply_tokens(body: bytes) -> list[Token] | None:
    """The tokens of the first choice with their top logprobs, or None when
    the reply carries no usable `logprobs.content`."""
    try:
        data = json.loads(body)
        content = data["choices"][0]["logprobs"]["content"]
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    if not isinstance(content, list):
        return None
    out: list[Token] = []
    for tok in content:
        if not isinstance(tok, dict):
            return None
        text, lp, top = tok.get("token"), tok.get("logprob"), tok.get("top_logprobs")
        if (
            not isinstance(text, str)
            or not isinstance(lp, (int, float))
            or math.isnan(lp)
        ):
            return None
        alts: list[tuple[str, float]] = []
        for alt in top if isinstance(top, list) else []:
            if (
                isinstance(alt, dict)
                and isinstance(alt.get("token"), str)
                and isinstance(alt.get("logprob"), (int, float))
                and not math.isnan(alt["logprob"])
            ):
                alts.append((alt["token"], float(alt["logprob"])))
        out.append((text, float(lp), alts))
    return out


def value_offsets(text: str) -> list[int]:
    """The character offset of each value of a `"true"` key in a JSON text,
    in order. Strings are skipped with their escapes, so a `"true": true`
    inside a `why` or `notes` string is not counted."""
    offsets: list[int] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != '"':
            i += 1
            continue
        j = i + 1
        while j < n and text[j] != '"':
            j += 2 if text[j] == "\\" else 1
        literal = text[i + 1 : j]
        i = j + 1
        k = i
        while k < n and text[k] in " \t\r\n":
            k += 1
        if literal == "true" and k < n and text[k] == ":":
            k += 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            offsets.append(k)
    return offsets


#: The largest logprob gap the sigmoid uses: exp(700) is finite, and vLLM
#: writes -9999.0 for a -inf logprob, so a raw gap can overflow math.exp.
MAX_GAP = 700.0


def p_from_logprobs(lp_true: float | None, lp_false: float | None) -> float:
    """P(true) from the two logprobs; a missing one has probability 0.

    The gap is clamped to +-MAX_GAP so that the sigmoid never overflows."""
    if lp_true is None:
        return 0.0
    if lp_false is None:
        return 1.0
    gap = min(max(lp_false - lp_true, -MAX_GAP), MAX_GAP)
    return 1.0 / (1.0 + math.exp(gap))


@dataclasses.dataclass(frozen=True)
class ItemProbs:
    """P(true) per item, read from the value tokens' logprobs."""

    p_true: tuple[float | None, ...]
    #: Per item (logprob of true, logprob of false); a value missing from
    #: the top list is None. None for an item with no matched token.
    logprobs: tuple[tuple[float | None, float | None] | None, ...]
    missing: tuple[int, ...]  # items whose other value was not in the top list
    note: str | None


def item_p_true(
    content: str, tokens: Sequence[Token], verdicts: Sequence[bool]
) -> ItemProbs:
    """P(true) per item from the reply text and its tokens.

    The tokens must rebuild `content` exactly. The item values are found in
    the text that the parser reads (`strip_thinking(content)`), at its place
    in `content`, so a `"true":` pair inside a thinking block is not an item.
    Each item's value must sit in one token, as `<prefix>true<suffix>` or
    `<prefix>false<suffix>`; the other value is looked up as the same prefix
    and suffix around the other word. An item that cannot be matched gets
    None, and the note says why.
    """
    none = ItemProbs(
        tuple(None for _ in verdicts), tuple(None for _ in verdicts), (), None
    )
    joined = "".join(t[0] for t in tokens)
    # vLLM 0.32 lists the end-of-turn token (`<|im_end|>`) after the text.
    if not joined.startswith(content) or not SPECIAL_TAIL.match(joined[len(content) :]):
        return dataclasses.replace(
            none, note="the tokens do not rebuild the reply text"
        )
    parsed = strip_thinking(content)
    base = content.rfind(parsed) if parsed else -1
    if base < 0:
        return dataclasses.replace(
            none, note="the parsed text is not found in the reply text"
        )
    offsets = [base + off for off in value_offsets(parsed)]
    if len(offsets) != len(verdicts):
        return dataclasses.replace(
            none, note=f"{len(offsets)} item values in the text, not {len(verdicts)}"
        )
    starts: list[int] = []
    pos = 0
    for text, _, _ in tokens:
        starts.append(pos)
        pos += len(text)
    probs: list[float | None] = []
    pairs: list[tuple[float | None, float | None] | None] = []
    missing: list[int] = []
    notes: list[str] = []
    t = 0
    for n, (off, verdict) in enumerate(zip(offsets, verdicts, strict=True), 1):
        while t < len(tokens) and starts[t] + len(tokens[t][0]) <= off:
            t += 1
        word = "true" if verdict else "false"
        if t >= len(tokens):
            probs.append(None)
            pairs.append(None)
            notes.append(f"item {n}: no token")
            continue
        text, lp, alts = tokens[t]
        prefix, rest = text[: off - starts[t]], text[off - starts[t] :]
        if not rest.startswith(word):
            probs.append(None)
            pairs.append(None)
            notes.append(f"item {n}: the value is split across tokens ({text!r})")
            continue
        suffix = rest[len(word) :]
        other = prefix + ("false" if verdict else "true") + suffix
        lp_other = next((a_lp for a, a_lp in alts if a == other), None)
        if lp_other is None:
            missing.append(n)
        lp_true, lp_false = (lp, lp_other) if verdict else (lp_other, lp)
        probs.append(p_from_logprobs(lp_true, lp_false))
        pairs.append((lp_true, lp_false))
    return ItemProbs(
        tuple(probs), tuple(pairs), tuple(missing), "; ".join(notes) or None
    )


def judge(
    frames_dir: pathlib.Path,
    checklist: Sequence[str],
    *,
    prompt: JudgePrompt,
    server: str = DEFAULT_SERVER,
    model: str = DEFAULT_MODEL,
    timeout: float = TIMEOUT_S,
    deps: Deps | None = None,
    logprobs: int = 0,
) -> Judgment:
    """Judge one clip. Raise Refused only before any request (bad frames, an
    empty checklist); a bad reply is `unknown` and no connection is `error`.
    `logprobs` > 0 also asks for token logprobs and fills `p_true`."""
    deps = deps or Deps()
    if not checklist:
        raise Refused("the checklist is empty")
    frames = load_frames(frames_dir)
    shas = {f.name: f.sha256 for f in frames}
    images = {f.name: f.path.read_bytes() for f in frames}
    for f in frames:
        if hashlib.sha256(images[f.name]).hexdigest() != f.sha256:
            raise Refused(f"{f.path} changed after it was checked")
    body = build_body(
        prompt, checklist, frames, model=model, images=images, logprobs=logprobs
    )
    state: dict[str, Any] = {
        "seconds": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "finish_reason": None,
        "raw": None,
    }

    def done(
        outcome: str,
        reason: str | None = None,
        items: tuple[bool, ...] | None = None,
        reasons: tuple[str, ...] | None = None,
        p_true: tuple[float | None, ...] | None = None,
        p_missing: tuple[int, ...] = (),
        p_note: str | None = None,
        p_logprobs: tuple[tuple[float | None, float | None] | None, ...] | None = None,
    ) -> Judgment:
        if reason:
            logger.warning("%s: %s: %s", frames_dir.name, outcome, reason)
        return Judgment(
            outcome,
            items,
            reasons,
            reason,
            state["raw"],
            state["seconds"],
            state["prompt_tokens"],
            state["completion_tokens"],
            state["finish_reason"],
            shas,
            p_true,
            p_missing,
            p_note,
            p_logprobs,
        )

    url = server.rstrip("/") + ENDPOINT
    t0 = deps.clock()
    try:
        reply: HttpReply = deps.post(url, json.dumps(body).encode(), timeout)
    except (OSError, ValueError, http.client.HTTPException) as err:
        state["seconds"] = round(deps.clock() - t0, 3)
        if is_timeout(err):
            return done(ERROR, f"no reply after {timeout:g} s")
        return done(ERROR, f"the request failed: {type(err).__name__}: {err}")
    state["seconds"] = round(deps.clock() - t0, 3)
    if reply.status != 200:
        text = reply.body[:2000].decode("utf-8", "replace")
        # A 5xx is the server's failure, not the judge's verdict.
        outcome = ERROR if reply.status >= 500 else UNKNOWN
        return done(outcome, f"HTTP {reply.status}: {text}")
    try:
        content, finish, prompt_tokens, completion_tokens = parse_reply(reply.body)
    except (ValueError, TypeError, AttributeError) as err:
        return done(UNKNOWN, f"the reply is not a chat completion: {err}")
    state.update(
        finish_reason=finish,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        raw=content[:RAW_CHARS],
    )
    if finish != "stop":
        return done(UNKNOWN, f"the finish reason is {finish!r}, not 'stop'")
    try:
        items, reasons = parse_verdicts(
            strip_thinking(content), len(checklist), bool(prompt.request["notes"])
        )
    except (ValueError, TypeError) as err:
        return done(UNKNOWN, f"the reply does not parse: {err}")
    logger.info(
        "%s: %d/%d true, %.1f s",
        frames_dir.name,
        sum(items),
        len(items),
        state["seconds"],
    )
    if logprobs <= 0:
        return done(OK, items=items, reasons=reasons)
    tokens = reply_tokens(reply.body)
    if tokens is None:
        return done(
            OK,
            items=items,
            reasons=reasons,
            p_true=tuple(None for _ in items),
            p_note="the reply carries no token logprobs",
        )
    try:
        probs = item_p_true(content, tokens, items)
    except (ValueError, TypeError, OverflowError, IndexError) as err:
        # The verdicts stand; only the probabilities are lost.
        return done(
            OK,
            items=items,
            reasons=reasons,
            p_true=tuple(None for _ in items),
            p_note=f"the logprobs could not be read: {type(err).__name__}: {err}",
        )
    return done(
        OK,
        items=items,
        reasons=reasons,
        p_true=probs.p_true,
        p_missing=probs.missing,
        p_note=probs.note,
        p_logprobs=probs.logprobs,
    )


def load_checklist(prompts_file: pathlib.Path, clip: str) -> list[str]:
    """The checklist of `clip` (its `name`) in a prompt set file."""
    try:
        data = json.loads(prompts_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{prompts_file} is not readable JSON: {err}") from err
    for entry in data.get("clips") or []:
        if entry.get("name") == clip:
            return [str(x) for x in entry.get("checklist") or []]
    raise Refused(f"{prompts_file} has no clip named {clip!r}")


def seal(path: pathlib.Path) -> int:
    """Record the sha256 of a draft prompt file's fields in the file.

    The frozen file is pinned by FROZEN_SHA256 as well, so a re-sealed edit
    of it still fails the test-set check in clip_judge_eval.py.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["sha256"] = prompt_digest(data)
    except (OSError, ValueError, KeyError, TypeError) as err:
        logger.error("%s cannot be sealed: %s", path, err)
        return 2
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")
    try:
        load_prompt(path)
    except Refused as err:
        logger.error("%s", err)
        return 2
    logger.info("%s: sha256 %s", path, data["sha256"])
    return 0


def main(argv: list[str] | None = None) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--frames", type=pathlib.Path)
    p.add_argument("--prompts", type=pathlib.Path)
    p.add_argument("--clip", help="the prompt name, e.g. corgi-surf")
    p.add_argument(
        "--seal",
        type=pathlib.Path,
        metavar="FILE",
        help="write the sha256 of a draft prompt file's fields into it, and stop",
    )
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt-file", type=pathlib.Path, default=PROMPT_FILE)
    p.add_argument("--timeout", type=float, default=TIMEOUT_S)
    p.add_argument(
        "--logprobs",
        type=int,
        default=0,
        metavar="N",
        help="also ask for the top N token logprobs and log P(true) per item",
    )
    args = p.parse_args(argv)
    if args.seal:
        return seal(args.seal)
    if not (args.frames and args.prompts and args.clip):
        p.error("--frames, --prompts and --clip are required")
    try:
        prompt = load_prompt(args.prompt_file)
        checklist = load_checklist(args.prompts, args.clip)
        result = judge(
            args.frames,
            checklist,
            prompt=prompt,
            server=args.server,
            model=args.model,
            timeout=args.timeout,
            logprobs=args.logprobs,
        )
    except Refused as err:
        logger.error("%s", err)
        return 2
    if result.items is not None and result.reasons is not None:
        probs = result.p_true or tuple(None for _ in result.items)
        for n, (verdict, why, pt) in enumerate(
            zip(result.items, result.reasons, probs, strict=True), 1
        ):
            p_text = "" if pt is None else f" (P(true) {pt:.4f})"
            logger.info("%d. %s%s: %s", n, verdict, p_text, why)
        if result.p_missing or result.p_note:
            logger.info(
                "logprobs: other value missing for %s; %s",
                list(result.p_missing),
                result.p_note,
            )
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
