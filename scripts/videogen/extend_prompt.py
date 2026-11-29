"""Rewrite a short video prompt into Wan2.2's long form with a local LLM (#1562).

    extend_prompt.py --server http://127.0.0.1:PORT --model NAME "a corgi surfs a wave"

Wan2.2 ships a prompt extender: an LLM rewrites a short prompt into the long,
detailed form the model was trained on. This script sends the prompt to an
OpenAI-compatible chat endpoint (`POST /v1/chat/completions`) with Wan2.2's
own system prompt, and returns the rewrite.

**The system prompt** is Wan2.2's English text-to-video prompt,
`T2V_A14B_EN_SYS_PROMPT`. Upstream gives TI2V-5B text-to-video that same
prompt (`DEFAULT_SYS_PROMPTS["ti2v-5B"]["t2v"]["en"]`). The text, its source
URL, the upstream commit and the license (Apache-2.0) are in
`benchmarks/videogen/wan22-t2v-en-system-prompt.json`. The script checks the
text against the sha256 recorded there before each run.

**The request** follows upstream's local extender
(`QwenPromptExpander.extend`): a system message, a user message with the
prompt, and at most 512 new tokens. Upstream sets no temperature, so the
request sends none and the server's default applies. It sends a seed, as
upstream's DashScope extender does, and logs it.

**Thinking off.** The request asks the chat template to turn thinking off
(`chat_template_kwargs: {"enable_thinking": false}`, which Qwen3-family
templates on vLLM read). A template without that switch ignores it;
`--no-thinking-switch` leaves it out for a server that refuses the field. A
`<think>...</think>` block that still comes back is removed, and so is
everything before a lone `</think>`.

**Outcomes.** `ok` (finish reason `stop`, and text); `server_down` (no
connection); `timeout`; `failed` (an HTTP error, a reply that is not a chat
completion, any finish reason other than `stop` or `length`, or text that is
not valid UTF-8); `empty` (no text left after the think block is removed);
`truncated` (finish reason `length`: the reply hit the token limit, so the
rewrite is cut off). Only `ok` gives a rewrite. A prompt that is not valid
UTF-8 (a lone surrogate) is refused. Upstream uses the
original prompt when its rewrite fails; this script reports the failure
instead, and its caller decides.

**The log.** Each call appends one JSON line to `--log` (default
`~/bench-logs/videogen/rewrites.jsonl`, outside every git work tree): the
time with its offset, the original, the rewrite, the model, the server, the
seed, the seconds, the prompt and completion tokens when the server returns
them, the finish reason, the outcome and the error.

Exit codes: 0 a rewrite, 1 the request failed, 2 refused before any request
(an empty prompt, a log inside a git work tree, a changed system prompt).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import http.client
import json
import logging
import os
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import generate
from videogen.common import (
    BENCH_DIR,
    DEFAULT_ROOT,
    InsideRepo,
    Refused,
    refuse_inside_repo,
)

import logs

logger = logging.getLogger(__name__)

#: Wan2.2's system prompt, with its source and license.
SYSTEM_PROMPT_FILE = BENCH_DIR / "wan22-t2v-en-system-prompt.json"
ENDPOINT = "/v1/chat/completions"
LOG_FILE = DEFAULT_ROOT / "rewrites.jsonl"
#: Upstream's `max_new_tokens=512` (QwenPromptExpander.extend).
MAX_TOKENS = 512
#: Seconds to wait for one rewrite.
TIMEOUT_S = 300.0
#: Seeds are drawn from [0, 2**31), like make_clip's.
SEED_LIMIT = 2**31
#: The reply text the log keeps, at most.
LOG_CHARS = 8000

OK, SERVER_DOWN, TIMEOUT, FAILED, EMPTY, TRUNCATED, REFUSED = (
    "ok",
    "server_down",
    "timeout",
    "failed",
    "empty",
    "truncated",
    "refused",
)

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
THINK_END = "</think>"


@dataclasses.dataclass(frozen=True)
class HttpReply:
    status: int
    body: bytes


#: (url, JSON body, timeout) -> the reply. Raises OSError when there is no
#: answer (URLError and TimeoutError are OSErrors).
Post = Callable[[str, bytes, float], HttpReply]


def urllib_post(url: str, body: bytes, timeout: float) -> HttpReply:
    """POST a JSON body. An HTTP error status is a reply, not an exception."""
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return HttpReply(resp.status, resp.read())
    except urllib.error.HTTPError as err:
        return HttpReply(err.code, err.read())


@dataclasses.dataclass
class Deps:
    """Everything that reaches outside the process. Tests replace them."""

    post: Post = urllib_post
    now: Callable[[], datetime.datetime] = generate.ny_now
    clock: Callable[[], float] = time.monotonic
    seed: Callable[[], int] = lambda: random.SystemRandom().randrange(SEED_LIMIT)


@dataclasses.dataclass(frozen=True)
class SystemPrompt:
    text: str
    sha256: str
    commit: str
    source: str


@dataclasses.dataclass(frozen=True)
class Rewrite:
    """One rewrite. `text` is the rewrite when `outcome` is ok, else None."""

    outcome: str
    original: str
    text: str | None
    seed: int
    seconds: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    error: str | None

    @property
    def exit_code(self) -> int:
        if self.outcome == OK:
            return 0
        return 2 if self.outcome == REFUSED else 1


def load_system_prompt(path: pathlib.Path = SYSTEM_PROMPT_FILE) -> SystemPrompt:
    """The system prompt. Raise Refused if its text does not match its sha256."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{path} is not readable JSON: {err}") from err
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise Refused(f"{path} holds no system prompt text")
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != data.get("text_sha256"):
        raise Refused(
            f"{path}: the text has sha256 {digest}, not the recorded "
            f"{data.get('text_sha256')}; the upstream copy was changed"
        )
    return SystemPrompt(text, digest, str(data["commit"]), str(data["source"]))


def build_body(
    prompt: str,
    *,
    model: str,
    system: str,
    seed: int,
    thinking_switch: bool = True,
) -> dict[str, Any]:
    """The chat request: upstream's two messages and its token limit."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "stream": False,
    }
    if thinking_switch:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def strip_thinking(text: str) -> str:
    """The reply without its thinking, stripped.

    A whole `<think>...</think>` block goes. A lone `</think>` (the template
    opened the block in the prompt) takes everything before it too. A
    `<think>` that never closes leaves nothing: the reply is all thinking.
    """
    text = THINK_BLOCK.sub("", text)
    if THINK_END in text:
        text = text.rsplit(THINK_END, 1)[1]
    if "<think>" in text:
        return ""
    return text.strip()


def is_utf8(text: str) -> bool:
    """False when `text` holds a lone surrogate, which UTF-8 cannot encode."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def loggable(text: str) -> str:
    """`text` with any lone surrogate escaped, so a log line can hold it."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def is_timeout(err: BaseException) -> bool:
    reason = getattr(err, "reason", None)
    return isinstance(err, TimeoutError) or isinstance(reason, TimeoutError)


def parse_reply(
    body: bytes,
) -> tuple[str, str | None, int | None, int | None]:
    """(content, finish reason, prompt tokens, completion tokens).

    Raise ValueError or TypeError when the body is not a chat completion.
    """
    data = json.loads(body)
    if not isinstance(data, dict):
        raise TypeError("the reply is not a JSON object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("the reply has no choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise TypeError("the first choice has no message")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise TypeError("the message content is not text")
    finish = choice.get("finish_reason")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    assert isinstance(usage, dict)

    def count(key: str) -> int | None:
        value = usage.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    return (
        content or "",
        finish if isinstance(finish, str) else None,
        count("prompt_tokens"),
        count("completion_tokens"),
    )


def append_line(log: pathlib.Path, row: Mapping[str, Any]) -> None:
    """One JSON line, appended and flushed."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def extend(
    prompt: str,
    *,
    server: str,
    model: str,
    seed: int | None = None,
    timeout: float = TIMEOUT_S,
    log: pathlib.Path = LOG_FILE,
    system_file: pathlib.Path = SYSTEM_PROMPT_FILE,
    thinking_switch: bool = True,
    failure_level: int = logging.ERROR,
    deps: Deps | None = None,
) -> Rewrite:
    """Rewrite one prompt and write its log line. Never raises for a bad reply.

    A failure is logged at `failure_level`. A caller that falls back on its
    own (make_clip) passes a quieter level and logs the fallback itself.
    """
    deps = deps or Deps()
    log = log.expanduser()
    server = server.rstrip("/")
    seed = deps.seed() if seed is None else seed
    original = prompt.strip()
    row: dict[str, Any] = {
        "time": generate.iso(deps.now()),
        "original": loggable(original[:LOG_CHARS]),
        "rewrite": None,
        "model": model,
        "server": server,
        "seed": seed,
        "max_tokens": MAX_TOKENS,
        "thinking_switch": thinking_switch,
        "system_prompt_sha256": None,
        "upstream_commit": None,
        "seconds": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "finish_reason": None,
        "outcome": None,
        "error": None,
    }

    def done(
        outcome: str, error: str | None = None, text: str | None = None
    ) -> Rewrite:
        row["outcome"] = outcome
        row["error"] = error
        if text is not None:
            row["rewrite"] = loggable(text[:LOG_CHARS])
        append_line(log, row)
        if error:
            logger.log(failure_level, "%s: %s", outcome, error)
        return Rewrite(
            outcome,
            original,
            text if outcome == OK else None,
            seed,
            row["seconds"],
            row["prompt_tokens"],
            row["completion_tokens"],
            row["finish_reason"],
            error,
        )

    try:
        refuse_inside_repo(log)
    except InsideRepo as err:
        # No log line: the log would be inside the work tree.
        logger.error("%s", err)
        return Rewrite(REFUSED, original, None, seed, None, None, None, None, str(err))
    if not original:
        return done(REFUSED, "the prompt is empty")
    if not is_utf8(original):
        return done(REFUSED, "the prompt is not valid UTF-8 text (a lone surrogate)")
    try:
        system = load_system_prompt(system_file)
    except Refused as err:
        return done(REFUSED, str(err))
    row["system_prompt_sha256"] = system.sha256
    row["upstream_commit"] = system.commit

    body = build_body(
        original,
        model=model,
        system=system.text,
        seed=seed,
        thinking_switch=thinking_switch,
    )
    logger.info("rewriting with %s at %s (seed %d)", model, server, seed)
    t0 = deps.clock()
    try:
        reply = deps.post(server + ENDPOINT, json.dumps(body).encode(), timeout)
    except (OSError, ValueError, http.client.HTTPException) as err:
        row["seconds"] = round(deps.clock() - t0, 3)
        if is_timeout(err):
            return done(TIMEOUT, f"no rewrite after {timeout:g} s")
        return done(SERVER_DOWN, f"the request failed: {type(err).__name__}: {err}")
    row["seconds"] = round(deps.clock() - t0, 3)
    if reply.status != 200:
        text = reply.body[:2000].decode("utf-8", "replace")
        return done(FAILED, f"HTTP {reply.status}: {text}")
    try:
        content, finish, prompt_tokens, completion_tokens = parse_reply(reply.body)
    except (ValueError, TypeError, AttributeError) as err:
        return done(FAILED, f"the reply is not a chat completion: {err}")
    row["finish_reason"] = finish
    row["prompt_tokens"] = prompt_tokens
    row["completion_tokens"] = completion_tokens
    text = strip_thinking(content)
    if finish == "length":
        return done(
            TRUNCATED,
            f"the reply hit the {MAX_TOKENS}-token limit, so the rewrite is cut off",
            text,
        )
    if not text:
        return done(EMPTY, "no rewrite text after the thinking was removed")
    if finish != "stop":
        return done(
            FAILED, f"the finish reason is {finish!r}, not 'stop'; not a rewrite", text
        )
    if not is_utf8(text):
        return done(FAILED, "the rewrite is not valid UTF-8 text", text)
    result = done(OK, text=text)
    logger.info(
        "%.1f s, %s completion tokens, %d words",
        row["seconds"],
        completion_tokens,
        len(text.split()),
    )
    return result


def main(argv: list[str] | None = None) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("prompt", help="the short prompt to rewrite")
    p.add_argument("--server", required=True, help="the LLM's base URL")
    p.add_argument("--model", required=True, help="the served model name")
    p.add_argument("--seed", type=int, help="default: a random seed, logged")
    p.add_argument(
        "--log", type=pathlib.Path, default=LOG_FILE, help=f"default {LOG_FILE}"
    )
    p.add_argument(
        "--timeout", type=float, default=TIMEOUT_S, help=f"default {TIMEOUT_S:g} s"
    )
    p.add_argument(
        "--no-thinking-switch",
        action="store_true",
        help="leave chat_template_kwargs out, for a server that refuses it",
    )
    args = p.parse_args(argv)
    result = extend(
        args.prompt,
        server=args.server,
        model=args.model,
        seed=args.seed,
        timeout=args.timeout,
        log=args.log,
        thinking_switch=not args.no_thinking_switch,
    )
    if result.text is not None:
        logger.info("rewrite: %s", result.text)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
