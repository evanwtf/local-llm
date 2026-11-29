"""Make one clip from a prompt on the always-loaded video server (#1559, #1592).

    make_clip.py "a corgi surfs a wave at sunset"
    make_clip.py "a corgi surfs a wave at sunset" --seed 7
    make_clip.py "a corgi surfs a wave at sunset" --no-rewrite
    make_clip.py --prompt-file rewrite.txt --source-prompt "a corgi surfs a wave" --no-rewrite
    make_clip.py "..." --server http://127.0.0.1:8040 --out-dir ~/bench-logs/videogen/clips
    make_clip.py "..." --arm wan-t2v-4step

The video arm (#1592) is the one whose unit holds the machine's claim:
`fastwan-t2v` while `systemd/local-llm-videogen-fastwan.service` holds it,
`wan-t2v-4step` (Wan2.2-T2V-A14B with the 4-step LoRA) while
`systemd/local-llm-videogen-a14b.service` holds it. With no video unit
holding the claim, it refuses. `--arm` names the arm; it still refuses
unless that arm's unit holds the claim. The arm names the server block, so
it sets the port, the request fields, the tokenizer and the unit. The text
below names FastWan; each rule holds for both arms.

One `POST /v1/videos/sync` to the server that
`systemd/local-llm-videogen-fastwan.service` keeps loaded. The request comes
from `generate.build_fields` and the `fastwan-t2v` arm of
`benchmarks/videogen/fast-arms-v1.json`: size, frames, fps, steps and
guidance are read from the locked file, never copied here. The prompt is
yours, and the seed is random unless `--seed` gives one. `--prompt-file`
reads the prompt from a file. A stored rewrite (#1562) needs `--no-rewrite`,
or the LLM rewrites it again.

**The rewrite (#1566).** By default an LLM rewrites the prompt first:
`extend_prompt.extend()` with Wan2.2's own system prompt and the request
#1562 measured, seeded with the clip's seed. The LLM is the one that
`systemd/local-llm-videogen-rewrite.service` keeps loaded on the worker node
(`--rewrite-server`, `--rewrite-model`). `--rewrite-system` chooses the
system prompt variant: `v1` (the default, upstream's text) or `v2` (#1567:
upstream with one inserted rule that keeps the user's objects and action).
A good rewrite adds about 5 s to a clip: about 2 s for the LLM, then about
3 s for a second T5 count (a new python process in the server's venv). The
worst case before a fallback is `REWRITE_TIMEOUT_S` plus `COUNT_TIMEOUT_S`.
A rewrite that fails in any way (no connection, a timeout, an HTTP
error, a finish reason other than `stop`, no text, over the token cap) does
not stop the clip: the clip is made from the raw prompt, and the log line
says why. `--no-rewrite` sends the raw prompt. A prompt given with
`--source-prompt` is a rewrite already, so it needs `--no-rewrite`.
extend_prompt's own log line goes to `<out-dir>/rewrites.jsonl`. The rewrite
is asked for only when a clip can be made: after the raw prompt fits the cap
(it is the fallback), the claim holds and the server answers.

The prompt may have at most 512 tokens, the end token included. The text
encoder drops the rest with no warning. The count uses the server's own
tokenizer code: `t5_count.py` runs in the vLLM-Omni venv that serves the
model, loads the model's tokenizer as the pipeline does, and cleans the text
as the pipeline does. Without that venv or the model directory, the script
refuses: it cannot prove the prompt fits. Text that is not valid UTF-8 (a
lone surrogate) is refused too.

It refuses to send unless the machine claim is held by that unit
(`service_claim`): port 8040 is also H3's, and a clip must never go to a
benchmark server.

The clip goes to `<out-dir>/<time with ms>-s<seed>.mp4` (never over an
existing file), and one JSON line per call goes to `<out-dir>/clips.jsonl`:
the time with its offset, `prompt`: the prompt sent to FastWan (at most 4000
characters, with its full length and its token count), `raw_prompt`: the
prompt as given, `source_prompt`: the short prompt that `prompt` was
rewritten from (the raw prompt after a good rewrite, `--source-prompt`, else
null), the rewrite fields (below), the seed, the arm, the model and its
locked revision, the server and its vLLM version, the generate seconds, the
server's own seconds (`x-inference-time-s`), the bytes, the outcome and the
error. A failed call also writes its line, with no clip. The directory is
outside every git work tree (the script refuses one inside): the repository
is public.

The rewrite fields: `rewrite` (the LLM's text when its reply finished with
`stop`, also when it was over the cap and not sent; else null: the text of
a cut-off reply is in `rewrites.jsonl` only), `rewrite_outcome` (`ok`: the
rewrite was sent; `failed`: the raw prompt was sent; `off`: no rewrite was
asked for; null: the call stopped before the rewrite step),
`rewrite_reason` (why it failed or was off), `rewrite_s` (the LLM's
seconds), `rewrite_tokens` (its T5 count), `rewrite_count_s` (the seconds
of that count), `rewrite_model`, `rewrite_server`, `rewrite_system` (the system prompt
variant) and `rewrite_system_sha256`. A rewrite failure is not a clip
failure: `outcome` and `error` describe the clip only.

**The rewrite check (#1576), off by default.** `--rewrite-check heuristic`
checks the rewrite against the raw prompt (`rewrite_check.heuristic`): its
words (or synonyms), and no conflicting posture or object type. A flagged
rewrite is asked for once more, with the first rewrite and a correction
that names the misses. The check fails open: after two flags, or a flag
and a failed retry, the clip still gets a rewrite, never the raw prompt
(on #1562 the raw clips scored 0.350 on the action items, the rewrite
clips 0.590). It gets the first rewrite, unless the retry has strictly
fewer misses. `rewrite_outcome` stays `ok`. The fields: `rewrite_check`
(the check, or null when the rewrite is off), `rewrite_check_verdicts`
(one per attempt: status, misses, seconds), `rewrite_attempts` (1 or 2),
`rewrite_check_failed` (true after two flags, false after a pass, null
when no check ran), `rewrite_check_reason` (which rewrite was sent, and its
misses), and `rewrite_s` (both rewrites' seconds). `rewrite` holds the
rewrite sent. The `llm` check of rewrite_check.py is not offered here: it
found 1 of 11 labeled failures. An unknown check name falls back to the
raw prompt, like an unknown system prompt variant.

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
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "lib"))
sys.path.insert(0, str(REPO / "scripts"))

import node_image
import service_claim
from videogen import clip_log, extend_prompt, generate, rewrite_check
from videogen.common import (
    FAST_ARMS_FILE,
    InsideRepo,
    Refused,
    refuse_inside_repo,
)

import logs

logger = logging.getLogger(__name__)

#: The fallback video arm for the helpers below when no arm is given
#: (clip_log.VIDEO_ARM). make_clip() itself takes the arm from the claim
#: holder (`arm_from_claim`, #1592).
ARM = clip_log.VIDEO_ARM
#: The arms `--arm` takes.
ARMS = tuple(clip_log.VIDEO_UNITS)


def unit_for(arm: str) -> str:
    """The unit that keeps the arm's server loaded; its claim must hold the
    machine."""
    return clip_log.VIDEO_UNITS[arm].unit


#: The fallback arm's unit.
UNIT = unit_for(ARM)


def arm_from_claim(hold: service_claim.Hold | None) -> str | Refused:
    """The arm whose unit holds the machine, or a Refused that names both
    video units and `--arm`."""
    arm = clip_log.arm_for_unit(hold.unit if hold else None)
    if arm is not None:
        return arm
    holder = f"service {hold.unit}" if hold else "no service"
    units = " or ".join(v.unit for v in clip_log.VIDEO_UNITS.values())
    return Refused(
        f"{holder} holds the machine, and it is no video unit. Start {units} "
        "(on the operator's word), or name the arm with --arm "
        f"({', '.join(clip_log.VIDEO_UNITS)})"
    )


#: Where clips and their log go by default. Outside every repository.
CLIPS_DIR = clip_log.CLIPS_DIR
LOG_NAME = clip_log.LOG_NAME
#: Seconds to wait for the clip. A FastWan clip took 105-108 s on one Spark
#: (#1412). The server keeps working after the client gives up, so a request
#: sent after a timeout waits behind the one that timed out.
TIMEOUT_S = 300.0
#: The longest prompt, in tokens, the end token `</s>` included. The Wan 2.2
#: text encoder (UMT5) reads at most 512 and silently drops the rest:
#: vllm_omni 0.32.0 pipeline_wan2_2.py, `encode_prompt`, tokenizes
#: `_prompt_clean(prompt)` with `max_length=512, truncation=True,
#: add_special_tokens=True`. Measured with that code (#1562): 511 tokens of
#: text plus `</s>` (512) kept every token, and 512 plus `</s>` (513) lost
#: one. So 512 counted this way is the limit, 511 tokens of text. An earlier
#: cap of 500 characters (#1559) refused a rewrite of 80-150 English words.
MAX_PROMPT_TOKENS = 512
#: The counter that runs in the server's venv (see its docstring).
COUNTER_SCRIPT = pathlib.Path(__file__).resolve().parent / "t5_count.py"
#: Seconds for the counter: python start, transformers import, tokenizer load.
COUNT_TIMEOUT_S = 60.0
#: A refused prompt can be any length; the log keeps this much of it, and
#: its full length in `prompt_chars`.
PROMPT_LOG_CHARS = 4000
#: Seeds are drawn from [0, 2**31): a signed 32-bit int, which every
#: generator in the stack accepts.
SEED_LIMIT = 2**31

#: The rewrite LLM (#1566). systemd/local-llm-videogen-rewrite.service keeps
#: it loaded on the worker node, and the head reaches it over the fabric
#: (node_image.WORKER_IP: one definition of the worker's address).
#: tests/test_videogen_rewrite_unit.py pins the port and the model to the unit.
REWRITE_UNIT = clip_log.REWRITE_UNIT
REWRITE_PORT = clip_log.REWRITE_PORT
REWRITE_MODEL = clip_log.REWRITE_MODEL
REWRITE_SERVER = f"http://{node_image.WORKER_IP}:{REWRITE_PORT}"
#: Seconds to wait for the LLM's rewrite. Each of the 18 rewrites of #1562
#: took 1.6-4.5 s. The T5 count of the rewrite comes after it (up to
#: COUNT_TIMEOUT_S; about 3 s on the head). A failed rewrite falls back to the raw prompt, so a short wait
#: costs one plain clip, and a long one delays every clip behind it.
REWRITE_TIMEOUT_S = 30.0
#: extend_prompt's own log, beside clips.jsonl.
REWRITE_LOG_NAME = "rewrites.jsonl"
REWRITE_OK, REWRITE_FAILED, REWRITE_OFF = (
    clip_log.REWRITE_OK,
    clip_log.REWRITE_FAILED,
    clip_log.REWRITE_OFF,
)
#: The rewrite checks make_clip takes (#1576). The `llm` check of
#: rewrite_check.py is left out: it found 1 of 11 labeled failures, because
#: it reads the needed posture from the rewrite instead of the short prompt.
REWRITE_CHECKS = (rewrite_check.OFF, rewrite_check.HEURISTIC)
REWRITE_OFF_REASON = "the rewrite is off (--no-rewrite, or rewrite=None)"

OK, SERVER_DOWN, TIMEOUT, FAILED, REFUSED = (
    "ok",
    "server_down",
    "timeout",
    "failed",
    "refused",
)


#: (texts, arms file, arm) -> each text's token count, the end token included.
Counter = Callable[[Sequence[str], pathlib.Path, str], list[int]]


def server_block(
    arms_file: pathlib.Path = FAST_ARMS_FILE, arm: str | None = None
) -> dict[str, Any]:
    arm = ARM if arm is None else arm
    arms = generate.load_json(arms_file)
    return dict(arms["servers"][arms["arms"][arm]["server"]])


def model_dir(
    arms_file: pathlib.Path = FAST_ARMS_FILE, arm: str | None = None
) -> pathlib.Path:
    """The model directory the arm's server block serves (`vllm serve DIR`)."""
    argv = [str(a) for a in server_block(arms_file, arm)["argv"]]
    return pathlib.Path(argv[argv.index("serve") + 1]).expanduser()


def venv_python(
    arms_file: pathlib.Path = FAST_ARMS_FILE, arm: str | None = None
) -> pathlib.Path:
    """The python beside the block's `vllm` (argv[0]): the server's venv."""
    vllm = pathlib.Path(str(server_block(arms_file, arm)["argv"][0])).expanduser()
    return vllm.parent / "python"


def counter_env() -> dict[str, str]:
    """An explicit environment for the counter: offline, and nothing else
    inherited (#288)."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(pathlib.Path.home()),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "LANG": "C.UTF-8",
    }


def server_token_counts(
    texts: Sequence[str],
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    arm: str | None = None,
    timeout: float = COUNT_TIMEOUT_S,
) -> list[int]:
    """Each text's token count, from the server's own tokenizer code.

    Raise Refused when it cannot be counted: no venv, no model directory, a
    counter that fails, times out or prints something else. Without a count
    no cap can be proved.
    """
    python = venv_python(arms_file, arm)
    model = model_dir(arms_file, arm)
    if not python.is_file():
        raise Refused(
            f"no python at {python} (the vLLM-Omni venv of the server block), "
            "so the prompt's tokens cannot be counted. Run on the machine that "
            "serves the model"
        )
    if not (model / "tokenizer").is_dir():
        raise Refused(
            f"no tokenizer directory in {model}, so the prompt's tokens cannot "
            "be counted. Run on the machine that holds the model"
        )
    for text in texts:
        utf8_or_refuse(text, "a prompt")
    try:
        done = subprocess.run(
            [str(python), "-I", str(COUNTER_SCRIPT), str(model)],
            input=json.dumps(list(texts)),
            capture_output=True,
            text=True,
            errors="replace",
            env=counter_env(),
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise Refused(f"the token counter took over {timeout:g} s") from err
    except OSError as err:
        raise Refused(f"the token counter did not start: {err}") from err
    if done.returncode != 0:
        raise Refused(
            f"the token counter exited {done.returncode}: {done.stderr.strip()[-1000:]}"
        )
    try:
        counts = json.loads(done.stdout)
    except ValueError as err:
        raise Refused(f"the token counter printed no JSON: {err}") from err
    if (
        not isinstance(counts, list)
        or len(counts) != len(texts)
        or not all(isinstance(n, int) and not isinstance(n, bool) for n in counts)
    ):
        raise Refused(f"the token counter printed {done.stdout[:200]!r}")
    return counts


def utf8_or_refuse(text: str, what: str) -> None:
    """Raise Refused when `text` cannot be UTF-8 (a lone surrogate)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as err:
        raise Refused(f"{what} is not valid UTF-8 text: {err}") from err


def loggable(text: str) -> str:
    """`text` with any lone surrogate escaped, so a log line can hold it."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


@dataclasses.dataclass
class Deps:
    """Everything that reaches outside the process. Tests replace them."""

    post: generate.Post = generate.urllib_post
    get: generate.Get = generate.urllib_get
    now: Callable[[], datetime.datetime] = generate.ny_now
    clock: Callable[[], float] = time.monotonic
    seed: Callable[[], int] = lambda: random.SystemRandom().randrange(SEED_LIMIT)
    claim: Callable[[], service_claim.Hold | None] = service_claim.held
    count_tokens: Counter = server_token_counts
    #: The rewrite LLM's chat endpoint (extend_prompt's HTTP boundary).
    rewrite_post: extend_prompt.Post = extend_prompt.urllib_post


@dataclasses.dataclass(frozen=True)
class RewriteSettings:
    """Where the rewrite goes. `make_clip(rewrite=None)` turns it off."""

    server: str = REWRITE_SERVER
    model: str = REWRITE_MODEL
    timeout: float = REWRITE_TIMEOUT_S
    #: The system prompt variant (#1567). v1 until the #1567 A/B decides.
    system: str = extend_prompt.DEFAULT_SYSTEM
    #: The rewrite check (#1576): off, heuristic or llm. Off until a blind
    #: A/B shows that a check helps.
    check: str = rewrite_check.OFF


#: The default for every caller, not only the CLI (#1566).
DEFAULT_REWRITE = RewriteSettings()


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


def check_prompt(
    prompt: str,
    count: Counter,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    arm: str | None = None,
) -> int:
    """The prompt's token count. Raise Refused if it is empty, not UTF-8, or
    too long."""
    arm = ARM if arm is None else arm
    text = prompt.strip()
    if not text:
        raise Refused("the prompt is empty")
    utf8_or_refuse(text, "the prompt")
    [tokens] = count([text], arms_file, arm)
    if tokens > MAX_PROMPT_TOKENS:
        raise Refused(
            f"the prompt is {tokens} tokens; the limit is {MAX_PROMPT_TOKENS} "
            "(the end token included), so that the text encoder keeps all of it"
        )
    return tokens


def build_request(
    prompt: str,
    seed: int,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    arm: str | None = None,
) -> Request:
    """The request for the arm: every field but the prompt and seed comes
    from the locked arms file, through generate.build_fields."""
    arm = ARM if arm is None else arm
    arms = generate.load_json(arms_file)
    generate.check_arms(arms)
    spec = arms["arms"][arm]
    block = arms["servers"][spec["server"]]
    fields = generate.build_fields(spec, prompt, seed, str(block["served_model_name"]))
    return Request(spec, block, fields, str(arms["version"]))


def default_server(
    arms_file: pathlib.Path = FAST_ARMS_FILE, arm: str | None = None
) -> str:
    """The arm's server on this machine, at the port its block names."""
    arm = ARM if arm is None else arm
    port, _model = clip_log.video_server(arm, arms_file)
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


def rewrite_or_raw(
    raw: str,
    raw_tokens: int,
    *,
    seed: int,
    settings: RewriteSettings,
    out_dir: pathlib.Path,
    arms_file: pathlib.Path,
    deps: Deps,
    row: dict[str, Any],
    arm: str | None = None,
) -> tuple[str, int]:
    """The prompt to send and its token count: the rewrite when it is good,
    else the raw prompt. Fill the rewrite fields of `row`. Never raises for a
    bad rewrite: a failure falls back to the raw prompt, with its reason."""
    arm = ARM if arm is None else arm
    server = settings.server.rstrip("/")
    row["rewrite_model"] = settings.model
    row["rewrite_server"] = server
    row["rewrite_system"] = settings.system
    row["rewrite_check"] = settings.check

    def fall_back(reason: str) -> tuple[str, int]:
        row["rewrite_outcome"] = REWRITE_FAILED
        row["rewrite_reason"] = loggable(reason[:PROMPT_LOG_CHARS])
        logger.warning(
            "the rewrite failed, so the clip uses the raw prompt: %s", reason
        )
        return raw, raw_tokens

    if settings.check not in REWRITE_CHECKS:
        return fall_back(
            f"{extend_prompt.REFUSED}: unknown rewrite check {settings.check!r}; "
            f"make_clip takes {', '.join(REWRITE_CHECKS)}"
        )
    try:
        system = extend_prompt.load_system_prompt(
            extend_prompt.variant_file(settings.system)
        )
    except Refused as err:
        return fall_back(f"{extend_prompt.REFUSED}: {err}")
    row["rewrite_system_sha256"] = system.sha256
    result = extend_prompt.extend(
        raw,
        server=server,
        model=settings.model,
        seed=seed,
        timeout=settings.timeout,
        log=out_dir / REWRITE_LOG_NAME,
        system_variant=settings.system,
        # make_clip logs the fallback as a WARNING; a handled failure is no
        # ERROR line on a clip that worked.
        failure_level=logging.INFO,
        deps=extend_prompt.Deps(post=deps.rewrite_post, now=deps.now, clock=deps.clock),
    )
    row["rewrite_s"] = result.seconds
    row["rewrite_attempts"] = 1
    if result.outcome != extend_prompt.OK or result.text is None:
        return fall_back(f"{result.outcome}: {result.error}")
    text = result.text
    row["rewrite"] = loggable(text[:PROMPT_LOG_CHARS])
    seconds = result.seconds
    if settings.check != rewrite_check.OFF:
        text, seconds = check_or_retry(
            raw,
            text,
            seconds,
            seed=seed,
            settings=settings,
            out_dir=out_dir,
            deps=deps,
            row=row,
        )
    t0 = deps.clock()
    try:
        [tokens] = deps.count_tokens([text], arms_file, arm)
    except Refused as err:
        return fall_back(f"{clip_log.COUNT_FAILED_PREFIX}: {err}")
    finally:
        row["rewrite_count_s"] = round(deps.clock() - t0, 3)
    row["rewrite_tokens"] = tokens
    if tokens > MAX_PROMPT_TOKENS:
        return fall_back(
            f"{clip_log.OVER_CAP_PREFIX}: the rewrite is {tokens} tokens; the limit is "
            f"{MAX_PROMPT_TOKENS} (the end token included)"
        )
    row["rewrite_outcome"] = REWRITE_OK
    # The seconds of the attempt whose text is sent (#1576 review).
    logger.info("rewrite: %.1f s, %d tokens: %s", seconds or 0.0, tokens, text)
    return text, tokens


def check_or_retry(
    raw: str,
    text: str,
    seconds: float | None,
    *,
    seed: int,
    settings: RewriteSettings,
    out_dir: pathlib.Path,
    deps: Deps,
    row: dict[str, Any],
) -> tuple[str, float | None]:
    """The rewrite check (#1576), failing open: the rewrite to send and the
    seconds of the attempt that made it.

    A rewrite that passes is sent. A flagged one is asked for once more,
    with a correction that names the misses. A retry that passes is sent.
    After two flags, or a flag and a failed retry, the FIRST rewrite is sent,
    unless the retry has strictly fewer misses; the row says so
    (`rewrite_check_failed`, `rewrite_check_reason`) and `rewrite_outcome`
    stays `ok`. Never the raw prompt: on #1562 the raw clips scored 0.350
    on the action items against 0.590 for the rewrite clips, so a raw
    fallback would make the check do harm.
    Fills `rewrite_check_verdicts` (one per attempt), `rewrite_attempts` and
    `rewrite_s` (both rewrites)."""
    verdicts: list[rewrite_check.Verdict] = []

    def check(candidate: str) -> rewrite_check.Verdict:
        verdict = rewrite_check.heuristic(raw, candidate)
        verdicts.append(verdict)
        row["rewrite_check_verdicts"] = [v.to_row() for v in verdicts]
        logger.info("rewrite check %s: %s", settings.check, verdict.summary())
        return verdict

    def keep(
        chosen: str, chosen_s: float | None, reason: str
    ) -> tuple[str, float | None]:
        row["rewrite_check_failed"] = True
        row["rewrite_check_reason"] = loggable(reason[:PROMPT_LOG_CHARS])
        logger.warning(
            "the rewrite failed its check twice; the clip uses the rewrite "
            "with fewer misses (the first on a tie): %s",
            reason,
        )
        return chosen, chosen_s

    first = check(text)
    if first.passed:
        row["rewrite_check_failed"] = False
        return text, seconds
    logger.warning(
        "the rewrite failed its %s check, so it is asked again: %s",
        settings.check,
        first.summary(),
    )
    row["rewrite_attempts"] = 2
    retry = extend_prompt.extend(
        raw,
        server=settings.server.rstrip("/"),
        model=settings.model,
        seed=seed,
        timeout=settings.timeout,
        log=out_dir / REWRITE_LOG_NAME,
        system_variant=settings.system,
        failure_level=logging.INFO,
        followup=[
            {"role": "assistant", "content": text},
            {"role": "user", "content": rewrite_check.correction(first)},
        ],
        deps=extend_prompt.Deps(post=deps.rewrite_post, now=deps.now, clock=deps.clock),
    )
    if retry.seconds is not None:
        row["rewrite_s"] = round((row["rewrite_s"] or 0.0) + retry.seconds, 3)
    if retry.outcome != extend_prompt.OK or retry.text is None:
        return keep(
            text,
            seconds,
            f"{first.summary()}; the retry failed: {retry.outcome}: {retry.error}",
        )
    second = check(retry.text)
    if second.passed:
        row["rewrite_check_failed"] = False
        row["rewrite"] = loggable(retry.text[:PROMPT_LOG_CHARS])
        return retry.text, retry.seconds
    if len(second.misses) < len(first.misses):
        row["rewrite"] = loggable(retry.text[:PROMPT_LOG_CHARS])
        return keep(retry.text, retry.seconds, f"retry sent: {second.summary()}")
    return keep(text, seconds, f"first sent: {first.summary()}")


def make_clip(
    prompt: str,
    *,
    seed: int | None = None,
    server: str | None = None,
    out_dir: pathlib.Path = CLIPS_DIR,
    timeout: float = TIMEOUT_S,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    source_prompt: str | None = None,
    rewrite: RewriteSettings | None = DEFAULT_REWRITE,
    deps: Deps | None = None,
    arm: str | None = None,
) -> Result:
    """Make one clip and write its log line. Never raises for a bad request.

    The prompt is rewritten first unless `rewrite` is None (#1566). With no
    `arm`, the arm is the one whose unit holds the machine (#1592).
    """
    deps = deps or Deps()
    no_arm: Refused | None = None
    if arm is None:
        got = arm_from_claim(deps.claim())
        if isinstance(got, Refused):
            # The row keeps its shape; its arm, model and server stay null.
            no_arm, arm = got, ARM
        else:
            arm = got
    out_dir = out_dir.expanduser()
    unit = unit_for(arm)
    server = (server or default_server(arms_file, arm)).rstrip("/")
    seed = deps.seed() if seed is None else seed
    started = deps.now()
    prompt = prompt.strip()
    source = source_prompt.strip() if source_prompt is not None else None
    request = build_request(prompt, seed, arms_file, arm)
    row: dict[str, Any] = {
        "time": generate.iso(started),
        # What was sent to FastWan: the raw prompt until a rewrite replaces it.
        "prompt": loggable(prompt[:PROMPT_LOG_CHARS]),
        "prompt_chars": len(prompt),
        "prompt_tokens": None,
        "raw_prompt": loggable(prompt[:PROMPT_LOG_CHARS]),
        "source_prompt": (
            loggable(source[:PROMPT_LOG_CHARS]) if source is not None else None
        ),
        "rewrite": None,
        "rewrite_outcome": REWRITE_OFF if rewrite is None else None,
        "rewrite_reason": REWRITE_OFF_REASON if rewrite is None else None,
        "rewrite_s": None,
        "rewrite_tokens": None,
        "rewrite_count_s": None,
        "rewrite_model": None,
        "rewrite_server": None,
        "rewrite_system": None,
        "rewrite_system_sha256": None,
        "rewrite_check": None,
        "rewrite_check_verdicts": None,
        "rewrite_attempts": None,
        "rewrite_check_failed": None,
        "rewrite_check_reason": None,
        "seed": seed,
        "arm": arm,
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
    if no_arm is not None:
        for key in ("arm", "arms_version", "model", "revision", "server"):
            row[key] = None
        return done(REFUSED, str(no_arm))
    try:
        if source is not None:
            utf8_or_refuse(source, "the source prompt")
            if rewrite is not None:
                raise Refused(
                    "a prompt with a source prompt is a rewrite already; "
                    "turn the rewrite off (--no-rewrite)"
                )
        row["prompt_tokens"] = check_prompt(prompt, deps.count_tokens, arms_file, arm)
    except Refused as err:
        return done(REFUSED, str(err))
    hold = deps.claim()
    if hold is None or hold.unit != unit:
        holder = f"service {hold.unit}" if hold else "no service"
        return done(
            REFUSED,
            f"{holder} holds the machine, not {unit}. Without its claim, the "
            "server on this port may be a benchmark's; start the unit first",
        )

    models = generate.served_models(server, deps.get)
    if models is None:
        return done(
            SERVER_DOWN,
            f"no answer from {server}/v1/models. Is {unit} running, and has "
            "it finished loading (115-148 s after a start)?",
        )
    if request.model not in models:
        return done(
            REFUSED,
            f"{server} serves {models}, not {request.model}; another server "
            "holds the port",
        )
    row["vllm"] = generate.vllm_version(server, deps.get)

    if rewrite is not None:
        sent, tokens = rewrite_or_raw(
            prompt,
            row["prompt_tokens"],
            seed=seed,
            settings=rewrite,
            out_dir=out_dir,
            arms_file=arms_file,
            deps=deps,
            row=row,
            arm=arm,
        )
        if row["rewrite_outcome"] == REWRITE_OK:
            row["prompt"] = loggable(sent[:PROMPT_LOG_CHARS])
            row["prompt_chars"] = len(sent)
            row["prompt_tokens"] = tokens
            row["source_prompt"] = row["raw_prompt"]
            request = build_request(sent, seed, arms_file, arm)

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
        help="read the prompt from this file instead; for a stored rewrite, "
        "add --no-rewrite",
    )
    p.add_argument(
        "--source-prompt",
        help="the short prompt a rewrite came from; logged beside the prompt "
        "sent. The prompt is a rewrite already, so this needs --no-rewrite",
    )
    p.add_argument(
        "--no-rewrite",
        action="store_true",
        help="send the prompt as given; by default an LLM rewrites it first",
    )
    p.add_argument(
        "--rewrite-server",
        default=REWRITE_SERVER,
        help=f"the rewrite LLM's base URL (default {REWRITE_SERVER})",
    )
    p.add_argument(
        "--rewrite-model",
        default=REWRITE_MODEL,
        help=f"the rewrite LLM's served model name (default {REWRITE_MODEL})",
    )
    p.add_argument(
        "--rewrite-system",
        choices=list(extend_prompt.SYSTEM_PROMPTS),
        default=extend_prompt.DEFAULT_SYSTEM,
        help="the rewrite's system prompt variant (default "
        f"{extend_prompt.DEFAULT_SYSTEM}; v2 is #1567's, opt-in)",
    )
    p.add_argument(
        "--rewrite-check",
        choices=list(REWRITE_CHECKS),
        default=rewrite_check.OFF,
        help="check the rewrite against the prompt (#1576): a flagged rewrite "
        "is asked for once more; after two flags the first rewrite is still "
        "sent, and the log says so (default off)",
    )
    p.add_argument(
        "--arm",
        choices=list(ARMS),
        help="the video arm; its unit must hold the machine (default: the arm "
        "whose unit holds it, #1592)",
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
    if args.no_rewrite and args.rewrite_check != rewrite_check.OFF:
        p.error("--rewrite-check checks a rewrite; it needs the rewrite on")
    if args.source_prompt is not None and not args.no_rewrite:
        p.error(
            "--source-prompt says the prompt is a rewrite already; "
            "add --no-rewrite to send it as given"
        )
    rewrite = (
        None
        if args.no_rewrite
        else RewriteSettings(
            server=args.rewrite_server,
            model=args.rewrite_model,
            system=args.rewrite_system,
            check=args.rewrite_check,
        )
    )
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
        rewrite=rewrite,
        arm=args.arm,
    ).exit_code


if __name__ == "__main__":
    sys.exit(main())
