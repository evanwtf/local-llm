"""Make one clip from a prompt on the always-loaded FastWan server (#1559).

    make_clip.py "a corgi surfs a wave at sunset"
    make_clip.py "a corgi surfs a wave at sunset" --seed 7
    make_clip.py --prompt-file rewrite.txt --source-prompt "a corgi surfs a wave"
    make_clip.py "..." --server http://127.0.0.1:8040 --out-dir ~/bench-logs/videogen/clips

One `POST /v1/videos/sync` to the server that
`systemd/local-llm-videogen-fastwan.service` keeps loaded. The request comes
from `generate.build_fields` and the `fastwan-t2v` arm of
`benchmarks/videogen/fast-arms-v1.json`: size, frames, fps, steps and
guidance are read from the locked file, never copied here. The prompt is
yours, and the seed is random unless `--seed` gives one. `--prompt-file`
reads a long prompt (a rewrite, #1562) from a file.

The prompt may have at most 512 tokens, counted with the model's own T5
tokenizer (`tokenizer/tokenizer.json` in the model directory), the end token
included. The text encoder drops the rest with no warning. Without the
tokenizer files, the script refuses: it cannot prove the prompt fits.

It refuses to send unless the machine claim is held by that unit
(`service_claim`): port 8040 is also H3's, and a clip must never go to a
benchmark server.

The clip goes to `<out-dir>/<time with ms>-s<seed>.mp4` (never over an
existing file), and one JSON line per call goes to `<out-dir>/clips.jsonl`:
the time with its offset, the prompt sent (at most 4000 characters, with its
full length and its token count), the source prompt (`--source-prompt`: the
short prompt a rewrite came from, else null), the seed, the arm, the model
and its locked revision, the server and its vLLM version, the generate seconds, the server's own seconds
(`x-inference-time-s`), the bytes, the outcome and the error. A failed call also
writes its line, with no clip. The directory is outside every git work tree
(the script refuses one inside): the repository is public.

Exit codes: 0 a clip, 1 the request failed (server down, timeout, HTTP
error, not a clip), 2 refused before any request (empty or too long prompt,
no tokenizer, an output inside a git work tree, no FastWan unit claim, a
server that serves another model).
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

from tokenizers import Tokenizer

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
#: The longest prompt, in tokens of the model's own T5 tokenizer, the end
#: token `</s>` included. The Wan 2.2 text encoder (UMT5) reads at most 512
#: and silently drops the rest: vllm_omni 0.32.0 pipeline_wan2_2.py,
#: `encode_prompt`, tokenizes `_prompt_clean(prompt)` with
#: `max_length=512, truncation=True, add_special_tokens=True`. Measured with
#: that tokenizer (#1562): 511 tokens of text plus `</s>` (512) kept every
#: token, and 512 plus `</s>` (513) lost one. So 512 counted this way is the
#: limit, 511 tokens of text. An earlier cap of 500 characters (#1559)
#: refused a rewrite of 80-150 English words.
MAX_PROMPT_TOKENS = 512
#: The tokenizer file, under the model directory the server block serves.
TOKENIZER_FILE = pathlib.Path("tokenizer") / "tokenizer.json"
#: A refused prompt can be any length; the log keeps this much of it, and
#: its full length in `prompt_chars`.
PROMPT_LOG_CHARS = 4000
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


#: Text -> its token count, the end token included.
Counter = Callable[[str], int]


def clean(text: str) -> str:
    """The prompt as the pipeline encodes it (`_prompt_clean`): stripped, and
    each run of whitespace one space."""
    return " ".join(text.strip().split())


def model_dir(arms_file: pathlib.Path = FAST_ARMS_FILE) -> pathlib.Path:
    """The model directory the FastWan server block serves (`vllm serve DIR`)."""
    arms = generate.load_json(arms_file)
    argv = [str(a) for a in arms["servers"][arms["arms"][ARM]["server"]]["argv"]]
    return pathlib.Path(argv[argv.index("serve") + 1]).expanduser()


_COUNTERS: dict[pathlib.Path, Counter] = {}


def tokenizer_counter(path: pathlib.Path) -> Counter:
    """A counter from a `tokenizer.json`, loaded once. Raise Refused when the
    file is missing or unreadable: without it no cap can be proved."""
    if path in _COUNTERS:
        return _COUNTERS[path]
    if not path.is_file():
        raise Refused(
            f"no tokenizer at {path}, so the prompt's length in tokens cannot "
            f"be checked against the encoder's {MAX_PROMPT_TOKENS}. Run on the "
            "machine that holds the model"
        )
    try:
        tok = Tokenizer.from_file(str(path))
    except Exception as err:  # the library raises a bare Exception
        raise Refused(f"{path} is not a tokenizer file: {err}") from err

    def count(text: str) -> int:
        return len(tok.encode(clean(text), add_special_tokens=True).ids)

    _COUNTERS[path] = count
    return count


def model_tokens(text: str) -> int:
    """`text`'s token count with the FastWan model's own tokenizer."""
    return tokenizer_counter(model_dir() / TOKENIZER_FILE)(text)


@dataclasses.dataclass
class Deps:
    """Everything that reaches outside the process. Tests replace them."""

    post: generate.Post = generate.urllib_post
    get: generate.Get = generate.urllib_get
    now: Callable[[], datetime.datetime] = generate.ny_now
    clock: Callable[[], float] = time.monotonic
    seed: Callable[[], int] = lambda: random.SystemRandom().randrange(SEED_LIMIT)
    claim: Callable[[], service_claim.Hold | None] = service_claim.held
    count_tokens: Counter = model_tokens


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


def check_prompt(prompt: str, count: Counter) -> int:
    """The prompt's token count. Raise Refused if it is empty or too long."""
    text = prompt.strip()
    if not text:
        raise Refused("the prompt is empty")
    tokens = count(text)
    if tokens > MAX_PROMPT_TOKENS:
        raise Refused(
            f"the prompt is {tokens} tokens; the limit is {MAX_PROMPT_TOKENS} "
            "(the end token included), so that the text encoder keeps all of it"
        )
    return tokens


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
    source_prompt: str | None = None,
    deps: Deps | None = None,
) -> Result:
    """Make one clip and write its log line. Never raises for a bad request."""
    deps = deps or Deps()
    out_dir = out_dir.expanduser()
    server = (server or default_server(arms_file)).rstrip("/")
    seed = deps.seed() if seed is None else seed
    started = deps.now()
    prompt = prompt.strip()
    source = source_prompt.strip() if source_prompt is not None else None
    request = build_request(prompt, seed, arms_file)
    row: dict[str, Any] = {
        "time": generate.iso(started),
        "prompt": prompt[:PROMPT_LOG_CHARS],
        "prompt_chars": len(prompt),
        "prompt_tokens": None,
        "source_prompt": source[:PROMPT_LOG_CHARS] if source is not None else None,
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
        row["prompt_tokens"] = check_prompt(prompt, deps.count_tokens)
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
    p.add_argument(
        "prompt",
        nargs="?",
        help=f"what the clip shows (at most {MAX_PROMPT_TOKENS} tokens)",
    )
    p.add_argument(
        "--prompt-file",
        type=pathlib.Path,
        help="read the prompt from this file instead (a long rewrite)",
    )
    p.add_argument(
        "--source-prompt",
        help="the short prompt a rewrite came from; logged beside the prompt sent",
    )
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
    if (args.prompt is None) == (args.prompt_file is None):
        p.error("give a prompt or --prompt-file, not both and not neither")
    if args.prompt_file is not None:
        try:
            prompt = args.prompt_file.expanduser().read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as err:
            logger.error("cannot read %s: %s", args.prompt_file, err)
            return generate.REFUSED
    else:
        prompt = args.prompt
    return make_clip(
        prompt,
        seed=args.seed,
        server=args.server,
        out_dir=args.out_dir,
        timeout=args.timeout,
        source_prompt=args.source_prompt,
    ).exit_code


if __name__ == "__main__":
    sys.exit(main())
