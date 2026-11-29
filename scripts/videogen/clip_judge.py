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
) -> dict[str, Any]:
    """The chat request: the system text, then each image after its label,
    then the checklist. `images` maps a frame name to its bytes."""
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


def judge(
    frames_dir: pathlib.Path,
    checklist: Sequence[str],
    *,
    prompt: JudgePrompt,
    server: str = DEFAULT_SERVER,
    model: str = DEFAULT_MODEL,
    timeout: float = TIMEOUT_S,
    deps: Deps | None = None,
) -> Judgment:
    """Judge one clip. Raise Refused only before any request (bad frames, an
    empty checklist); a bad reply is `unknown` and no connection is `error`."""
    deps = deps or Deps()
    if not checklist:
        raise Refused("the checklist is empty")
    frames = load_frames(frames_dir)
    shas = {f.name: f.sha256 for f in frames}
    images = {f.name: f.path.read_bytes() for f in frames}
    for f in frames:
        if hashlib.sha256(images[f.name]).hexdigest() != f.sha256:
            raise Refused(f"{f.path} changed after it was checked")
    body = build_body(prompt, checklist, frames, model=model, images=images)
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
    return done(OK, items=items, reasons=reasons)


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
        )
    except Refused as err:
        logger.error("%s", err)
        return 2
    if result.items is not None and result.reasons is not None:
        for n, (verdict, why) in enumerate(zip(result.items, result.reasons), 1):
            logger.info("%d. %s: %s", n, verdict, why)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
