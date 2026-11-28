"""Make one clip from a prompt on the always-loaded FastWan server (#1559).

    make_clip.py "a corgi surfs a wave at sunset"
    make_clip.py "a corgi surfs a wave at sunset" --seed 7
    make_clip.py "..." --server http://127.0.0.1:8040 --out-dir ~/bench-logs/videogen/clips

One `POST /v1/videos/sync` to the server that
`systemd/local-llm-videogen-fastwan.service` keeps loaded. The request comes
from `generate.build_fields` and the `fastwan-t2v` arm of
`benchmarks/videogen/fast-arms-v1.json`: size, frames, fps, steps and
guidance are read from the locked file, never copied here. The prompt is
yours, and the seed is random unless `--seed` gives one.

It refuses to send unless the machine claim is held by that unit
(`service_claim`): port 8040 is also H3's, and a clip must never go to a
benchmark server.

The clip goes to `<out-dir>/<time with ms>-s<seed>.mp4` (never over an
existing file), and one JSON line per call goes to `<out-dir>/clips.jsonl`:
the time with its offset, the prompt (at most 2000 characters, with its full
length), the seed, the arm, the model and its locked revision, the server and
its vLLM version, the generate seconds, the server's own seconds
(`x-inference-time-s`), the bytes, the outcome and the error. A failed call also
writes its line, with no clip. The directory is outside every git work tree
(the script refuses one inside): the repository is public.

Exit codes: 0 a clip, 1 the request failed (server down, timeout, HTTP
error, not a clip), 2 refused before any request (empty or too long prompt,
an output inside a git work tree, no FastWan unit claim, a server that
serves another model).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import http.client
import json
import logging
import os
import pathlib
import random
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "lib"))
sys.path.insert(0, str(REPO / "scripts"))

import service_claim
from videogen import generate
from videogen.common import (
    DEFAULT_ROOT,
    FAST_ARMS_FILE,
    InsideRepo,
    Refused,
    refuse_inside_repo,
)

import logs

logger = logging.getLogger(__name__)

ARM = "fastwan-t2v"
#: The unit that keeps the server loaded; its claim must hold the machine.
UNIT = "local-llm-videogen-fastwan.service"
#: Where clips and their log go by default. Outside every repository.
CLIPS_DIR = DEFAULT_ROOT / "clips"
LOG_NAME = "clips.jsonl"
#: Seconds to wait for the clip. A FastWan clip took 105-108 s on one Spark
#: (#1412). The server keeps working after the client gives up, so a request
#: sent after a timeout waits behind the one that timed out.
TIMEOUT_S = 300.0
#: The longest prompt, in characters (code points). The Wan 2.2 text encoder
#: (UMT5) reads at most 512 tokens, one of them the end token, and silently
#: drops the rest (vllm_omni 0.32.0 pipeline_wan2_2.py,
#: `_get_t5_prompt_embeds`: `max_length=512, truncation=True`). The cap is
#: approximate, because characters are not tokens. Counted with the model's
#: own tokenizer (#1559 review), 1000 characters came to 271 tokens in
#: English, 467 in Japanese, 971 in Chinese and 1002 in digits or emoji: the
#: worst case is about one token per character. 500 keeps that worst case
#: under 511. No tokenizer is loaded here, to keep the dependency out.
MAX_PROMPT_CHARS = 500
#: A refused prompt can be any length; the log keeps this much of it, and
#: its full length in `prompt_chars`.
PROMPT_LOG_CHARS = 2000
#: Seeds are drawn from [0, 2**31): a signed 32-bit int, which every
#: generator in the stack accepts.
SEED_LIMIT = 2**31

OK, SERVER_DOWN, TIMEOUT, FAILED, REFUSED = (
    "ok",
    "server_down",
    "timeout",
    "failed",
    "refused",
)


@dataclasses.dataclass
class Deps:
    """Everything that reaches outside the process. Tests replace them."""

    post: generate.Post = generate.urllib_post
    get: generate.Get = generate.urllib_get
    now: Callable[[], datetime.datetime] = generate.ny_now
    clock: Callable[[], float] = time.monotonic
    seed: Callable[[], int] = lambda: random.SystemRandom().randrange(SEED_LIMIT)
    claim: Callable[[], service_claim.Hold | None] = service_claim.held


@dataclasses.dataclass(frozen=True)
class Request:
    """One clip request, settled before it is sent."""

    arm: Mapping[str, Any]
    server_block: Mapping[str, Any]
    fields: dict[str, str]
    version: str

    @property
    def model(self) -> str:
        return str(self.server_block["served_model_name"])


@dataclasses.dataclass(frozen=True)
class Result:
    outcome: str
    seed: int
    clip: pathlib.Path | None
    generate_s: float | None
    error: str | None

    @property
    def exit_code(self) -> int:
        if self.outcome == OK:
            return 0
        return generate.REFUSED if self.outcome == REFUSED else generate.FAILED


def check_prompt(prompt: str) -> str:
    """The prompt, stripped. Raise Refused if it is empty or too long."""
    text = prompt.strip()
    if not text:
        raise Refused("the prompt is empty")
    if len(text) > MAX_PROMPT_CHARS:
        raise Refused(
            f"the prompt is {len(text)} characters; the limit is "
            f"{MAX_PROMPT_CHARS}, so that the text encoder, which reads at most "
            "512 tokens, keeps all of it"
        )
    return text


def build_request(
    prompt: str, seed: int, arms_file: pathlib.Path = FAST_ARMS_FILE
) -> Request:
    """The request for the FastWan arm: every field but the prompt and seed
    comes from the locked arms file, through generate.build_fields."""
    arms = generate.load_json(arms_file)
    generate.check_arms(arms)
    arm = arms["arms"][ARM]
    block = arms["servers"][arm["server"]]
    fields = generate.build_fields(arm, prompt, seed, str(block["served_model_name"]))
    return Request(arm, block, fields, str(arms["version"]))


def default_server(arms_file: pathlib.Path = FAST_ARMS_FILE) -> str:
    """The FastWan server on this machine, at the port its block names."""
    arms = generate.load_json(arms_file)
    port = arms["servers"][arms["arms"][ARM]["server"]]["port"]
    return f"http://127.0.0.1:{port}"


def append_line(log: pathlib.Path, row: Mapping[str, Any]) -> None:
    """One JSON line, appended and flushed."""
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def is_timeout(err: BaseException) -> bool:
    """urllib raises TimeoutError, or a URLError whose reason is one."""
    reason = getattr(err, "reason", None)
    return isinstance(err, TimeoutError) or isinstance(reason, TimeoutError)


def make_clip(
    prompt: str,
    *,
    seed: int | None = None,
    server: str | None = None,
    out_dir: pathlib.Path = CLIPS_DIR,
    timeout: float = TIMEOUT_S,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    deps: Deps | None = None,
) -> Result:
    """Make one clip and write its log line. Never raises for a bad request."""
    deps = deps or Deps()
    out_dir = out_dir.expanduser()
    server = (server or default_server(arms_file)).rstrip("/")
    seed = deps.seed() if seed is None else seed
    started = deps.now()
    prompt = prompt.strip()
    request = build_request(prompt, seed, arms_file)
    row: dict[str, Any] = {
        "time": generate.iso(started),
        "prompt": prompt[:PROMPT_LOG_CHARS],
        "prompt_chars": len(prompt),
        "seed": seed,
        "arm": ARM,
        "arms_version": request.version,
        "model": request.arm["model"],
        "revision": request.arm["revision"],
        "server": server,
        "vllm": None,
        "generate_s": None,
        "server_s": None,
        "bytes": None,
        "file": None,
        "outcome": None,
        "error": None,
    }

    def done(
        outcome: str,
        error: str | None = None,
        clip: pathlib.Path | None = None,
        seconds: float | None = None,
    ) -> Result:
        row["outcome"] = outcome
        row["error"] = generate.clip_error(error) if error else None
        if seconds is not None:
            row["generate_s"] = round(seconds, 3)
        if clip is not None:
            row["file"] = clip.name
            row["bytes"] = clip.stat().st_size
        append_line(out_dir / LOG_NAME, row)
        if error:
            logger.error("%s: %s", outcome, error)
        return Result(outcome, seed, clip, row["generate_s"], row["error"])

    try:
        refuse_inside_repo(out_dir)
    except InsideRepo as err:
        # No log line: the log would be inside the work tree too.
        logger.error("%s", err)
        return Result(REFUSED, seed, None, None, str(err))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        check_prompt(prompt)
    except Refused as err:
        return done(REFUSED, str(err))
    hold = deps.claim()
    if hold is None or hold.unit != UNIT:
        holder = f"service {hold.unit}" if hold else "no service"
        return done(
            REFUSED,
            f"{holder} holds the machine, not {UNIT}. Without its claim, the "
            "server on this port may be a benchmark's; start the unit first",
        )

    models = generate.served_models(server, deps.get)
    if models is None:
        return done(
            SERVER_DOWN,
            f"no answer from {server}/v1/models. Is "
            "local-llm-videogen-fastwan.service running, and has it finished "
            "loading (115-148 s after a start)?",
        )
    if request.model not in models:
        return done(
            REFUSED,
            f"{server} serves {models}, not {request.model}; another server "
            "holds the port",
        )
    row["vllm"] = generate.vllm_version(server, deps.get)

    boundary = "videogen-" + uuid.uuid4().hex
    body = generate.encode_multipart(request.fields, None, boundary)
    logger.info("seed %d: sending the prompt to %s", seed, server)
    t0 = deps.clock()
    try:
        reply = deps.post(
            server + generate.ENDPOINT,
            body,
            f"multipart/form-data; boundary={boundary}",
            timeout,
        )
    except (OSError, ValueError, http.client.HTTPException) as err:
        seconds = deps.clock() - t0
        if is_timeout(err):
            return done(
                TIMEOUT,
                f"no clip after {timeout:g} s; the server may still be "
                "working on it, and the next request waits behind it",
                seconds=seconds,
            )
        return done(
            SERVER_DOWN,
            f"the request failed: {type(err).__name__}: {err}",
            seconds=seconds,
        )
    seconds = deps.clock() - t0
    try:
        row["server_s"] = float(reply.headers["x-inference-time-s"])
    except (KeyError, ValueError):
        row["server_s"] = None
    if reply.status != 200:
        text = reply.body[:2000].decode("utf-8", "replace")
        return done(FAILED, f"HTTP {reply.status}: {text}", seconds=seconds)
    if not generate.is_mp4(reply.body):
        return done(
            FAILED,
            f"the reply is not an MP4 ({len(reply.body)} bytes)",
            seconds=seconds,
        )
    stamp = started.strftime("%Y%m%dT%H%M%S") + f"{started.microsecond // 1000:03d}"
    clip = out_dir / f"{stamp}-s{seed}.mp4"
    tmp = generate.write_partial(clip, reply.body)
    try:
        # A link, not a rename: it fails on an existing clip, never replaces it.
        os.link(tmp, clip)
    except FileExistsError:
        return done(FAILED, f"{clip} exists; not replaced", seconds=seconds)
    finally:
        tmp.unlink(missing_ok=True)
    result = done(OK, clip=clip, seconds=seconds)
    logger.info("seed %d: %.1f s, %d bytes -> %s", seed, seconds, row["bytes"], clip)
    return result


def main(argv: list[str] | None = None) -> int:
    logs.configure(fmt=logs.PLAIN)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("prompt", help=f"what the clip shows (at most {MAX_PROMPT_CHARS})")
    p.add_argument("--seed", type=int, help="default: a random seed, logged")
    p.add_argument("--server", help="default: http://127.0.0.1:<the block's port>")
    p.add_argument(
        "--out-dir", type=pathlib.Path, default=CLIPS_DIR, help=f"default {CLIPS_DIR}"
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=TIMEOUT_S,
        help=f"seconds (default {TIMEOUT_S:g})",
    )
    args = p.parse_args(argv)
    return make_clip(
        args.prompt,
        seed=args.seed,
        server=args.server,
        out_dir=args.out_dir,
        timeout=args.timeout,
    ).exit_code


if __name__ == "__main__":
    sys.exit(main())
