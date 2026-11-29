"""The prompt-rewrite A/Bs on the always-loaded FastWan server (#1562, #1567).

Every clip is FastWan's (`AB_VIDEO_ARM`, #1592): make_clip refuses unless
the FastWan unit holds the head, also after a switch to A14B.

    rewrite_ab.py --ab AB rewrite --server URL --model NAME   # once, before any clip
    rewrite_ab.py --ab AB clips                          # both arms' clips, frames
    rewrite_ab.py --ab AB times                          # rewrite and clip seconds
    rewrite_ab.py --ab AB report --scores DIR [DIR ...]  # paired result per pass

`--ab` names the A/B file, and every command needs it: `rewrite-ab-v1` is
the #1562 A/B below; `rewrite-ab-v2` is #1567.
`rewrite-ab-v2` compares two rewrite arms, `rewrite-v1` and
`rewrite-v2`, on `prompts/meme-v2.json`: 10 prompts x 3 seeds. Each arm
names its system prompt variant (`extend_prompt.SYSTEM_PROMPTS`), and the
file names the control arm. Each prompt x seed x arm gets its own rewrite,
made with the pair's seed: 60 rewrites and 60 clips, under
`~/bench-logs/videogen/1567/`. Its `rewrites.json` has schema 3: one block
per arm, with the arm's variant, its system prompt sha256 and its rewrites.
The steps, the checks and the layout are the same as below, with the arm
names in place of `raw` and `rewrite`. An A/B has two arms: at most one
`raw` arm, and rewrite arms with different variants. `clips` also refuses
rewrites made with a system prompt whose sha256 is not the variant's now.

The A/B is `benchmarks/videogen/rewrite-ab-v1.json`: the short prompts of
`prompts/meme-v1.json`, seeds 1, 2 and 3, and two arms. `raw` sends the
short prompt. `rewrite` sends an LLM rewrite of it, made with Wan2.2's own
system prompt (`extend_prompt.py`). Each prompt x seed pair gets its own
rewrite, made with that seed, so the treatment is sampled per pair: 18
rewrites and 36 clips. Everything goes under one root, outside every git
work tree (default `~/bench-logs/videogen/1562/`):

- `rewrites.json`: every rewrite, made once by `rewrite` before any clip,
  with the engine's version and the request's sampling fields. `rewrite`
  refuses to replace it, and stores nothing unless all 18 rewrites are good
  and under the token cap. `rewrites.jsonl` is extend_prompt's log.
- `clips/`: make_clip's own output, with `clips.jsonl`. The rewrite clips
  log the short prompt as `source_prompt`.
- `out/<arm>/<prompt>-s<seed>/`: `clip.mp4` (a hard link to the clip in
  `clips/`) and `run.json`: the prompt sent, the short prompt, the token
  count, the seed, the A/B version, the sha256 of `rewrites.json`, the clip
  sha256 and make_clip's seconds.
- `frames-out/<arm>/<prompt>-s<seed>/`: `frames.py` output.

That is the layout `judge.py blind --arms raw rewrite --root ROOT` reads.
The judge scores each clip against the short prompt's checklist.

`clips` sends each request through `make_clip.make_clip` with the FastWan
arm (`AB_VIDEO_ARM`), so its checks hold: the FastWan unit's claim, the
served model, and the token cap. It turns
make_clip's own rewrite off (#1566): both arms send the stored prompts. Before the
first clip, it takes `clips.lock` (a second `clips` refuses), checks that
`rewrites.json` belongs to this A/B and its prompts, and counts every
prompt's tokens. One over the cap stops it before any request. The order is
fixed: each prompt, each seed, raw then rewrite. A run whose `run.json` and
clip are good, and that was made from the same prompt, seed, arm, A/B and
`rewrites.json`, is skipped, so a second `clips` resumes. A run made from
other rewrites, or a run directory in any other state, stops it: look at it,
and move it away yourself. The first failed clip stops it too; nothing
retries.

`report` reads the scores that `judge.py ingest --scores-root DIR` wrote for
one blind pass per DIR. Per pass: each pair's adherence fraction (raw and
rewrite, same prompt and seed), wins, losses and ties, the two-sided exact
sign test and Wilcoxon signed-rank p-values (`paired_stats.py`), the same for
the action items only (`action_items` in the prompt set's JSON), and the
means per prompt. With two or more passes, the agreement between passes: the
per-clip difference in fraction, and the share of items scored the same.

Exit codes: 0 done, 1 a request failed, 2 refused before any request.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import itertools
import json
import logging
import os
import pathlib
import re
import shutil
import statistics
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import batch, clip_log, extend_prompt, generate, make_clip, paired_stats
from videogen.common import (
    BENCH_DIR,
    DEFAULT_ROOT,
    FAST_ARMS_FILE,
    InsideRepo,
    Refused,
    refuse_inside_repo,
    sha256,
)

import logs

logger = logging.getLogger(__name__)

#: The video arm of these A/Bs: FastWan, as when they ran. Its server makes
#: every clip and its tokenizer counts every prompt, whichever video unit
#: holds the head (#1592), so a re-run never mixes in another model's clip.
AB_VIDEO_ARM = clip_log.FASTWAN_ARM

AB_FILE = BENCH_DIR / "rewrite-ab-v1.json"
AB_ROOT = DEFAULT_ROOT / "1562"
#: Rewrite v1 against rewrite v2 (#1567).
AB_V2_FILE = BENCH_DIR / "rewrite-ab-v2.json"
AB_V2_ROOT = DEFAULT_ROOT / "1567"
#: `--ab` name -> (the A/B file, its default root).
ABS = {
    "rewrite-ab-v1": (AB_FILE, AB_ROOT),
    "rewrite-ab-v2": (AB_V2_FILE, AB_V2_ROOT),
}
REWRITES = "rewrites.json"
REWRITE_LOG = "rewrites.jsonl"
CLIPS = "clips"
LOCK = "clips.lock"
RAW, REWRITE = "raw", "rewrite"
#: The #1562 A/B ran before the variants existed: its rewrite arm names no
#: system, and it used v1. A literal, so a new default cannot change it.
LEGACY_SYSTEM = "v1"
#: One path component: an arm name becomes a directory.
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
FAILED = 1
#: Seconds to wait for the rewrite server's /version and /v1/models.
INFO_TIMEOUT_S = 10.0


@dataclasses.dataclass(frozen=True)
class Setup:
    """The A/B as its file defines it."""

    version: str
    status: str
    prompts_version: str
    prompts_sha256: str
    prompts: dict[str, str]  # name -> the short prompt, in run order
    actions: dict[str, list[int]]  # name -> its action items (1-based)
    sizes: dict[str, int]  # name -> its checklist length
    seeds: list[int]
    arms: tuple[str, str]  # (control, treatment); each pair runs in this order
    systems: dict[str, str]  # rewrite arm -> its system prompt variant

    def pairs(self) -> list[tuple[str, int]]:
        """(prompt name, seed), in run order."""
        return [(name, seed) for name in self.prompts for seed in self.seeds]

    @property
    def control(self) -> str:
        return self.arms[0]

    @property
    def treatment(self) -> str:
        return self.arms[1]

    @property
    def legacy(self) -> bool:
        """The #1562 A/B: raw against one rewrite arm, rewrites.json schema 2."""
        return self.arms == (RAW, REWRITE)

    def rewrite_arms(self) -> list[str]:
        """The arms that send a stored rewrite, in arm order."""
        return [arm for arm in self.arms if arm in self.systems]


@dataclasses.dataclass
class ClipDeps:
    """The clip, the frames and the token count. Tests replace them."""

    clip: Callable[..., make_clip.Result] = make_clip.make_clip
    frames: batch.FramesRunner = batch.run_frames
    count_tokens: make_clip.Counter = make_clip.server_token_counts


def read_object(path: pathlib.Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{path} is not readable JSON: {err}") from err
    if not isinstance(data, dict):
        raise Refused(f"{path} must hold a JSON object")
    return data


def load_setup(ab_file: pathlib.Path = AB_FILE) -> Setup:
    """The A/B file and its prompts. Raise Refused if they do not fit."""
    ab = read_object(ab_file)
    arm_order, systems = load_arms(ab_file, ab)
    prompts_path = ab_file.parent / str(ab["prompts"])
    data = read_object(prompts_path)
    entries = {str(c["name"]): c for c in data.get("clips") or []}
    clips = [str(c) for c in ab.get("clips") or []]
    missing = [c for c in clips if not str(entries.get(c, {}).get("prompt", ""))]
    if not clips or missing:
        raise Refused(f"{ab_file}: no prompt in {prompts_path} for {missing or 'any'}")
    actions: dict[str, list[int]] = {}
    sizes: dict[str, int] = {}
    for name in clips:
        items = [int(n) for n in entries[name].get("action_items") or []]
        size = sizes[name] = len(entries[name].get("checklist") or [])
        if not items or not all(1 <= n <= size for n in items):
            raise Refused(f"{prompts_path}: {name} needs action_items in 1..{size}")
        actions[name] = items
    seeds = [int(s) for s in ab.get("seeds") or []]
    if not seeds:
        raise Refused(f"{ab_file} has no seeds")
    return Setup(
        version=str(ab["version"]),
        status=str(ab.get("status")),
        prompts_version=str(data.get("version")),
        prompts_sha256=sha256(prompts_path),
        prompts={c: str(entries[c]["prompt"]).strip() for c in clips},
        actions=actions,
        sizes=sizes,
        seeds=seeds,
        arms=arm_order,
        systems=systems,
    )


def load_arms(
    ab_file: pathlib.Path, ab: Mapping[str, Any]
) -> tuple[tuple[str, str], dict[str, str]]:
    """((control, treatment), rewrite arm -> its variant). Raise Refused if the
    arms do not make a paired A/B.

    An arm sends the `raw` prompt or a stored `rewrite`. A rewrite arm names
    its system prompt variant (`system`; LEGACY_SYSTEM when absent). Two
    rewrite arms with one variant would be the same treatment twice. The
    control is the file's `control`, else its raw arm.
    """
    arms = ab.get("arms") or {}
    if not isinstance(arms, dict) or len(arms) != 2:
        raise Refused(f"{ab_file}: an A/B has exactly two arms")
    systems: dict[str, str] = {}
    for name, cfg in arms.items():
        if not SAFE.match(name):
            raise Refused(f"{ab_file}: {name!r} is not a safe arm name")
        kind = cfg.get("prompt") if isinstance(cfg, dict) else None
        if name in (RAW, REWRITE) and kind != name:
            raise Refused(f"{ab_file}: arm {name} must send the {name} prompt")
        if kind == RAW:
            continue
        if kind != REWRITE:
            raise Refused(f"{ab_file}: arm {name} must send {RAW} or {REWRITE}")
        variant = str(cfg.get("system", LEGACY_SYSTEM))
        try:
            extend_prompt.variant_file(variant)
        except Refused as err:
            raise Refused(f"{ab_file}: arm {name}: {err}") from err
        systems[name] = variant
    if not systems:
        raise Refused(f"{ab_file}: no arm sends a rewrite")
    if len(set(systems.values())) != len(systems):
        raise Refused(
            f"{ab_file}: two rewrite arms use the same system prompt; "
            "they would be the same arm"
        )
    raws = [name for name in arms if name not in systems]
    control = ab.get("control", raws[0] if raws else None)
    if control not in arms:
        raise Refused(f"{ab_file}: 'control' must name one of the arms")
    if raws and control != raws[0]:
        raise Refused(f"{ab_file}: the raw arm is the control")
    [treatment] = [name for name in arms if name != control]
    return (str(control), treatment), systems


def write_json(path: pathlib.Path, data: Mapping[str, Any]) -> None:
    """Write `path` whole or not at all; refuse to replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
            fh.write("\n")
        # A link, not a rename: it fails on an existing file.
        os.link(tmp, path)
    finally:
        pathlib.Path(tmp).unlink(missing_ok=True)


# ---------------------------------------------------------------- rewrite ----


def engine_info(server: str, get: generate.Get) -> dict[str, Any]:
    """What the rewrite server says it is: its /version and its models."""
    version = None
    text = get(server + "/version", INFO_TIMEOUT_S)
    if text is not None:
        try:
            data = json.loads(text)
            version = data.get("version") if isinstance(data, dict) else None
        except ValueError:
            version = None
    return {
        "version_endpoint": "/version",
        "version": version,
        "served_models": generate.served_models(server, get),
    }


def make_rewrites(
    setup: Setup,
    *,
    root: pathlib.Path,
    server: str,
    model: str,
    timeout: float = extend_prompt.TIMEOUT_S,
    thinking_switch: bool = True,
    extend: Callable[..., extend_prompt.Rewrite] = extend_prompt.extend,
    count_tokens: make_clip.Counter = make_clip.server_token_counts,
    get: generate.Get = generate.urllib_get,
) -> int:
    """Rewrite every prompt x seed pair once per rewrite arm and store them
    all in rewrites.json.

    Nothing is stored unless every rewrite is ok and under the token cap: a
    partial file would make an A/B with fewer pairs than its file says.
    """
    root = root.expanduser()
    refuse_inside_repo(root)
    server = server.rstrip("/")
    path = root / REWRITES
    if path.exists():
        raise Refused(
            f"{path} exists. The A/B uses one stored rewrite per prompt, seed "
            "and arm; move it away first if you mean to make new ones"
        )
    arms = setup.rewrite_arms()
    systems = {arm: extend_prompt.load_variant(setup.systems[arm]) for arm in arms}
    # Fail closed before the LLM works: no count, no cap.
    count_tokens(list(setup.prompts.values()), FAST_ARMS_FILE, AB_VIDEO_ARM)
    engine = engine_info(server, get)
    rows: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        arm: {name: {} for name in setup.prompts} for arm in arms
    }
    keys = [(arm, name, seed) for name, seed in setup.pairs() for arm in arms]
    for arm, name, seed in keys:
        short = setup.prompts[name]
        result = extend(
            short,
            server=server,
            model=model,
            seed=seed,
            timeout=timeout,
            log=root / REWRITE_LOG,
            system_variant=setup.systems[arm],
            thinking_switch=thinking_switch,
        )
        if result.text is None:
            logger.error(
                "%s %s seed %d: %s; nothing stored", arm, name, seed, result.outcome
            )
            return result.exit_code
        row = rows[arm][name][str(seed)] = {
            "original": short,
            "rewrite": result.text,
            "seed": result.seed,
            "seconds": result.seconds,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "finish_reason": result.finish_reason,
            "words": len(result.text.split()),
        }
        logger.info(
            "%s %s seed %d: %.1f s, %d words",
            arm,
            name,
            seed,
            result.seconds or 0.0,
            row["words"],
        )
    counts = count_tokens(
        [rows[a][n][str(s)]["rewrite"] for a, n, s in keys],
        FAST_ARMS_FILE,
        AB_VIDEO_ARM,
    )
    over = []
    for (arm, name, seed), n in zip(keys, counts, strict=True):
        rows[arm][name][str(seed)]["t5_tokens"] = n
        if n > make_clip.MAX_PROMPT_TOKENS:
            over.append(f"{arm} {name} seed {seed}: {n} tokens")
    if over:
        logger.error(
            "over the %d-token cap, so nothing is stored: %s",
            make_clip.MAX_PROMPT_TOKENS,
            "; ".join(over),
        )
        return FAILED
    data: dict[str, Any] = {
        "schema": 2 if setup.legacy else 3,
        "made": generate.iso(generate.ny_now()),
        "ab": setup.version,
        "prompts": setup.prompts_version,
        "prompts_sha256": setup.prompts_sha256,
        "server": server,
        "model": model,
        "engine": engine,
        "request": {
            "endpoint": extend_prompt.ENDPOINT,
            "max_tokens": extend_prompt.MAX_TOKENS,
            "seed": "the pair's seed",
            "chat_template_kwargs": (
                {"enable_thinking": False} if thinking_switch else None
            ),
            "temperature": None,
            "top_p": None,
            "top_k": None,
        },
        "sampling_note": (
            "The request sends no temperature, top_p or top_k, as upstream "
            "sends none: sampling comes from the server's defaults, which "
            "for vLLM are the model's generation_config.json."
        ),
    }
    if setup.legacy:
        # The #1562 shape, unchanged: one rewrite arm, its rows at the top.
        data["system_prompt_sha256"] = systems[REWRITE].sha256
        data["upstream_commit"] = systems[REWRITE].commit
        data["rewrites"] = rows[REWRITE]
    else:
        data["arms"] = {
            arm: {
                "system": setup.systems[arm],
                "system_prompt_sha256": systems[arm].sha256,
                "upstream_commit": systems[arm].commit,
                "rewrites": rows[arm],
            }
            for arm in arms
        }
    write_json(path, data)
    logger.info("stored %d rewrites in %s", len(keys), path)
    return 0


def same_system(
    path: pathlib.Path, arm: str, variant: str, block: Mapping[str, Any]
) -> None:
    """Raise Refused unless the stored system prompt sha256 is the variant's
    sha256 now: the rewrites must come from the system prompt the A/B names."""
    now = extend_prompt.load_variant(variant).sha256
    if block.get("system_prompt_sha256") != now:
        raise Refused(
            f"{path}: arm {arm} was rewritten with system prompt sha256 "
            f"{block.get('system_prompt_sha256')}, but {variant} is {now} now"
        )


def load_rewrites(
    setup: Setup, root: pathlib.Path
) -> tuple[dict[tuple[str, str, int], str], str]:
    """((arm, name, seed) -> the stored rewrite, the file's sha256). Raise
    Refused if the file is not this A/B's."""
    path = root / REWRITES
    if not path.is_file():
        raise Refused(f"no {path}; run `rewrite_ab.py rewrite` first")
    data = read_object(path)
    if data.get("ab") != setup.version or data.get("prompts_sha256") != (
        setup.prompts_sha256
    ):
        raise Refused(
            f"{path} was made for {data.get('ab')} with prompts sha256 "
            f"{data.get('prompts_sha256')}, not {setup.version} with "
            f"{setup.prompts_sha256}"
        )
    by_arm: dict[str, Any] = {}
    if setup.legacy:
        same_system(path, REWRITE, setup.systems[REWRITE], data)
        by_arm[REWRITE] = data.get("rewrites") or {}
    else:
        blocks = data.get("arms") or {}
        for arm in setup.rewrite_arms():
            block = blocks.get(arm) or {}
            if block.get("system") != setup.systems[arm]:
                raise Refused(
                    f"{path}: arm {arm} was rewritten with system prompt "
                    f"{block.get('system')!r}, not {setup.systems[arm]!r}"
                )
            same_system(path, arm, setup.systems[arm], block)
            by_arm[arm] = block.get("rewrites") or {}
    out: dict[tuple[str, str, int], str] = {}
    for arm, rows in by_arm.items():
        for name, seed in setup.pairs():
            short = setup.prompts[name]
            row = (rows.get(name) or {}).get(str(seed)) or {}
            text = row.get("rewrite")
            if row.get("original") != short or not isinstance(text, str) or not text:
                where = name if setup.legacy else f"{arm} {name}"
                raise Refused(f"{path}: no good rewrite of {where!r} for seed {seed}")
            out[(arm, name, seed)] = text
    return out, sha256(path)


# ------------------------------------------------------------------ clips ----


GOOD, TODO = "good", "todo"
#: The run.json fields that must equal what this run would send now.
SAME = ("ab", "arm", "clip", "seed", "prompt", "rewrites_sha256")


def run_state(run_dir: pathlib.Path, expect: Mapping[str, Any]) -> str:
    """GOOD, TODO, or raise Refused for a run directory in another state.

    GOOD needs a good run.json and clip, made from the prompt, seed, arm,
    A/B and rewrites.json in `expect`: a clip made from older rewrites must
    not be scored as this A/B's.
    """
    if not run_dir.exists():
        return TODO
    run_json = run_dir / "run.json"
    clip = run_dir / "clip.mp4"
    if run_json.is_file() and clip.is_file():
        run = read_object(run_json)
        if run.get("status") == "ok" and run.get("clip_sha256") == sha256(clip):
            differ = [k for k in SAME if run.get(k) != expect[k]]
            if not differ:
                return GOOD
            raise Refused(
                f"{run_dir} was made with another {', '.join(differ)} than this "
                "A/B would send now (other rewrites, or another A/B). Move "
                "out/, frames-out/ and clips/ away to start a new A/B"
            )
    if not any(run_dir.iterdir()):
        return TODO
    raise Refused(
        f"{run_dir} holds a run that is not good. Look at it, and remove it "
        "if it should be made again"
    )


def link_clip(source: pathlib.Path, dest: pathlib.Path) -> None:
    """A hard link, or a copy across file systems. Never replaces."""
    try:
        os.link(source, dest)
    except FileExistsError:
        raise
    except OSError:
        with source.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)


@contextlib.contextmanager
def clips_lock(root: pathlib.Path) -> Iterator[None]:
    """Hold `root/clips.lock`, or raise Refused: one `clips` run at a time."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK).open("a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise Refused(
                f"another `clips` run holds {root / LOCK}; wait for it to end"
            ) from err
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def run_clips(
    setup: Setup,
    *,
    root: pathlib.Path,
    server: str | None = None,
    timeout: float = make_clip.TIMEOUT_S,
    deps: ClipDeps | None = None,
) -> int:
    """Make every missing clip of both arms, then its frames."""
    deps = deps or ClipDeps()
    root = root.expanduser()
    refuse_inside_repo(root)
    with clips_lock(root):
        return clips_locked(setup, root=root, server=server, timeout=timeout, deps=deps)


def clips_locked(
    setup: Setup,
    *,
    root: pathlib.Path,
    server: str | None,
    timeout: float,
    deps: ClipDeps,
) -> int:
    rewrites, rewrites_sha = load_rewrites(setup, root)
    sent: dict[tuple[str, str, int], str] = {}
    for name, seed in setup.pairs():
        for arm in setup.arms:
            sent[(arm, name, seed)] = (
                rewrites[(arm, name, seed)]
                if arm in setup.systems
                else setup.prompts[name]
            )
    keys = list(sent)
    counts = deps.count_tokens([sent[k] for k in keys], FAST_ARMS_FILE, AB_VIDEO_ARM)
    tokens = dict(zip(keys, counts, strict=True))
    over = [
        f"{arm} {name} seed {seed}: {n} tokens"
        for (arm, name, seed), n in tokens.items()
        if n > make_clip.MAX_PROMPT_TOKENS
    ]
    if over:
        raise Refused(
            f"over the {make_clip.MAX_PROMPT_TOKENS}-token cap, so no clip is "
            "made: " + "; ".join(over)
        )

    made = skipped = 0
    for name, seed in setup.pairs():
        short = setup.prompts[name]
        for arm in setup.arms:
            rewritten = arm in setup.systems
            run_dir = root / "out" / arm / f"{name}-s{seed}"
            expect = {
                "ab": setup.version,
                "arm": arm,
                "clip": name,
                "seed": seed,
                "prompt": sent[(arm, name, seed)],
                "rewrites_sha256": rewrites_sha,
            }
            if run_state(run_dir, expect) == TODO:
                result = deps.clip(
                    sent[(arm, name, seed)],
                    seed=seed,
                    server=server,
                    out_dir=root / CLIPS,
                    timeout=timeout,
                    source_prompt=short if rewritten else None,
                    # The A/B sends its own stored rewrites. make_clip's
                    # default rewrite (#1566) would rewrite the raw arm, or
                    # rewrite a stored rewrite again.
                    rewrite=None,
                    # Pinned: never the arm of whichever unit holds the head.
                    arm=AB_VIDEO_ARM,
                )
                if result.outcome != make_clip.OK or result.clip is None:
                    logger.error("%s %s-s%d: %s", arm, name, seed, result.error)
                    return result.exit_code
                run_dir.mkdir(parents=True, exist_ok=True)
                link_clip(result.clip, run_dir / "clip.mp4")
                run = {
                    **expect,
                    "schema": 2,
                    "status": "ok",
                    "arms_status": setup.status,
                    "source_prompt": short,
                    "system": setup.systems.get(arm),
                    "prompt_tokens": tokens[(arm, name, seed)],
                    "clip_sha256": sha256(run_dir / "clip.mp4"),
                    "clip_file": result.clip.name,
                    "generate_s": result.generate_s,
                    "video_arm": AB_VIDEO_ARM,
                }
                write_json(run_dir / "run.json", run)
                made += 1
            else:
                skipped += 1
            if not frames_ok(root, arm, name, seed, deps):
                return FAILED
    logger.info("%d clips made, %d already there", made, skipped)
    return 0


def frames_ok(
    root: pathlib.Path, arm: str, name: str, seed: int, deps: ClipDeps
) -> bool:
    """Extract a run's frames unless meta.json already names its clip."""
    clip = root / "out" / arm / f"{name}-s{seed}" / "clip.mp4"
    frames = root / "frames-out" / arm / f"{name}-s{seed}"
    meta = frames / "meta.json"
    try:
        data = json.loads(meta.read_text())
        if isinstance(data, dict) and data.get("clip_sha256") == sha256(clip):
            return True
    except (OSError, ValueError):
        pass  # no frames yet, or broken ones: make them again
    rc = deps.frames(clip, frames, frames.exists())
    if rc != 0:
        logger.error("frames.py exited %d on %s", rc, clip)
        return False
    return True


# ------------------------------------------------------------------ times ----


def times(setup: Setup, root: pathlib.Path) -> list[str]:
    """A markdown table per prompt: per rewrite arm, the mean rewrite seconds,
    the words and T5 tokens (min-max); per arm, the median (max) clip
    seconds."""
    root = root.expanduser()
    data = read_object(root / REWRITES) if (root / REWRITES).is_file() else {}
    arms = setup.rewrite_arms()
    if setup.legacy:
        stored = {REWRITE: data.get("rewrites") or {}}
        labels = {REWRITE: ""}
    else:
        blocks = data.get("arms") or {}
        stored = {arm: (blocks.get(arm) or {}).get("rewrites") or {} for arm in arms}
        labels = {arm: f"{arm} " for arm in arms}
    head = ["prompt"]
    for arm in arms:
        head += [
            f"{labels[arm]}rewrite s, mean",
            f"{labels[arm]}words",
            f"{labels[arm]}T5 tokens",
        ]
    head += [f"{arm} clip s" for arm in setup.arms]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def span(values: Sequence[Any]) -> str:
        nums = [v for v in values if isinstance(v, (int, float))]
        if not nums:
            return "-"
        return f"{min(nums)}-{max(nums)}" if min(nums) != max(nums) else str(nums[0])

    def clip_s(arm: str, name: str) -> str:
        found = []
        for seed in setup.seeds:
            path = root / "out" / arm / f"{name}-s{seed}" / "run.json"
            if path.is_file():
                value = read_object(path).get("generate_s")
                if isinstance(value, (int, float)):
                    found.append(float(value))
        if not found:
            return "-"
        return f"{statistics.median(found):.1f} ({max(found):.1f}), n={len(found)}"

    for name in setup.prompts:
        cells = [name]
        for arm in arms:
            per_seed = list((stored[arm].get(name) or {}).values())
            seconds = [r["seconds"] for r in per_seed if r.get("seconds") is not None]
            cells += [
                f"{statistics.mean(seconds):.1f}" if seconds else "-",
                span([r.get("words") for r in per_seed]),
                span([r.get("t5_tokens") for r in per_seed]),
            ]
        cells += [clip_s(arm, name) for arm in setup.arms]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


# ----------------------------------------------------------------- report ----


@dataclasses.dataclass(frozen=True)
class Score:
    """One clip's judged items: number -> true or false."""

    items: dict[int, bool]

    def fraction(self, only: Sequence[int] | None = None) -> Fraction:
        keys = list(only) if only is not None else sorted(self.items)
        return Fraction(sum(self.items[n] for n in keys), len(keys))


def load_pass(
    setup: Setup, root: pathlib.Path, scores: pathlib.Path
) -> dict[tuple[str, str, int], Score]:
    """(arm, name, seed) -> its score in one pass. Raise Refused if a score is
    missing, partial, or for another clip than the run on disk."""
    out: dict[tuple[str, str, int], Score] = {}
    errors: list[str] = []
    for name, seed in setup.pairs():
        for arm in setup.arms:
            path = scores / arm / f"{name}-s{seed}.json"
            run_json = root / "out" / arm / f"{name}-s{seed}" / "run.json"
            if not path.is_file():
                errors.append(f"no {path}")
                continue
            data = read_object(path)
            if run_json.is_file():
                run = read_object(run_json)
                if data.get("clip_sha256") != run.get("clip_sha256"):
                    errors.append(f"{path} scores another clip than {run_json}")
            else:
                errors.append(f"no {run_json}")
            items = {
                int(i["n"]): bool(i["true"])
                for i in data.get("items") or []
                if isinstance(i, dict)
            }
            if sorted(items) != list(range(1, setup.sizes[name] + 1)):
                errors.append(f"{path} does not score items 1..{setup.sizes[name]}")
                continue
            out[(arm, name, seed)] = Score(items)
    if errors:
        raise Refused("the pass is not complete:\n  " + "\n  ".join(errors))
    return out


def fmt(x: Fraction) -> str:
    return f"{float(x):.3f}"


def paired_lines(
    label: str, diffs: Sequence[Fraction], pairs: int, treatment: str = REWRITE
) -> list[str]:
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    ties = len(diffs) - wins - losses
    w_plus, kept, wp = paired_stats.wilcoxon(diffs)
    mean = fmt(sum(diffs, Fraction(0)) / len(diffs))
    counts = (
        f"{label}: {treatment} wins {wins}, loses {losses}, ties {ties} of {pairs} "
        f"pairs; mean difference {mean}"
    )
    tests = (
        f"{label}: sign test p = {paired_stats.sign_test(wins, losses):.4f} "
        "(two-sided, exact, ties dropped); Wilcoxon signed-rank W+ = "
        f"{float(w_plus):g} over {kept} pairs, p = {wp:.4f} (two-sided, exact)"
    )
    return [counts, tests]


def report_pass(
    setup: Setup, scores: Mapping[tuple[str, str, int], Score]
) -> list[str]:
    a, b = setup.arms
    lines = [
        f"| prompt | seed | {a} | {b} | difference | {a} action | {b} action |",
        "|---|---|---|---|---|---|---|",
    ]
    diffs: list[Fraction] = []
    action_diffs: list[Fraction] = []
    for name, seed in setup.pairs():
        acts = setup.actions[name]
        # raw: the control; rew: the treatment.
        raw, rew = scores[(a, name, seed)], scores[(b, name, seed)]
        d = rew.fraction() - raw.fraction()
        diffs.append(d)
        action_diffs.append(rew.fraction(acts) - raw.fraction(acts))
        lines.append(
            f"| {name} | {seed} | {fmt(raw.fraction())} | {fmt(rew.fraction())} | "
            f"{float(d):+.3f} | {fmt(raw.fraction(acts))} | "
            f"{fmt(rew.fraction(acts))} |"
        )
    lines.append("")
    lines += paired_lines("all items (primary)", diffs, len(diffs), b)
    lines += paired_lines("action items (secondary)", action_diffs, len(diffs), b)
    lines += [
        "",
        f"| prompt | {a} mean | {b} mean | {a} action mean | {b} action mean |",
        "|---|---|---|---|---|",
    ]
    for name in setup.prompts:
        acts = setup.actions[name]

        def mean(arm: str, only: Sequence[int] | None, name: str = name) -> str:
            values = [scores[(arm, name, s)].fraction(only) for s in setup.seeds]
            return fmt(sum(values, Fraction(0)) / len(values))

        lines.append(
            f"| {name} | {mean(a, None)} | {mean(b, None)} | "
            f"{mean(a, acts)} | {mean(b, acts)} |"
        )
    return lines


def agreement(
    a: Mapping[tuple[str, str, int], Score], b: Mapping[tuple[str, str, int], Score]
) -> tuple[Fraction, Fraction, int, int]:
    """(mean |fraction difference| per clip, max, items scored the same,
    items in all)."""
    gaps = [abs(a[k].fraction() - b[k].fraction()) for k in a]
    same = sum(a[k].items[n] == b[k].items[n] for k in a for n in a[k].items)
    total = sum(len(a[k].items) for k in a)
    return sum(gaps, Fraction(0)) / len(gaps), max(gaps), same, total


def report(
    setup: Setup, root: pathlib.Path, passes: Sequence[pathlib.Path]
) -> list[str]:
    root = root.expanduser()
    loaded = [load_pass(setup, root, p.expanduser()) for p in passes]
    lines: list[str] = []
    for n, (path, scores) in enumerate(zip(passes, loaded, strict=True), 1):
        lines += [f"## Pass {n}: {path}", ""]
        lines += report_pass(setup, scores)
        lines.append("")
    for (i, a), (j, b) in itertools.combinations(enumerate(loaded, 1), 2):
        mean, top, same, total = agreement(a, b)
        lines.append(
            f"Agreement, pass {i} and pass {j}: per-clip fraction differs by "
            f"{fmt(mean)} on average (max {fmt(top)}) over {len(a)} clips; "
            f"{same} of {total} items scored the same ({100 * same / total:.1f}%)"
        )
    return lines


# -------------------------------------------------------------------- cli ----


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument(
        "--ab",
        choices=list(ABS),
        required=True,
        help="the A/B file: rewrite-ab-v1 (#1562) or rewrite-ab-v2 (#1567). "
        "Required, so a command never runs on the wrong A/B by default",
    )
    p.add_argument(
        "--root",
        type=pathlib.Path,
        help=f"default: the A/B's own ({AB_ROOT} or {AB_V2_ROOT})",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rewrite", help="rewrite every prompt x seed once, and store")
    r.add_argument("--server", required=True, help="the rewrite LLM's base URL")
    r.add_argument("--model", required=True, help="its served model name")
    r.add_argument("--timeout", type=float, default=extend_prompt.TIMEOUT_S)
    r.add_argument(
        "--no-thinking-switch",
        action="store_true",
        help="leave chat_template_kwargs out, for a server that refuses it",
    )
    c = sub.add_parser("clips", help="make both arms' clips, and frames")
    c.add_argument("--server", help="default: the FastWan block's port here")
    c.add_argument("--timeout", type=float, default=make_clip.TIMEOUT_S)
    sub.add_parser("times", help="log the rewrite and clip seconds per prompt")
    rep = sub.add_parser("report", help="the paired result of each blind pass")
    rep.add_argument(
        "--scores",
        type=pathlib.Path,
        nargs="+",
        required=True,
        help="one judge.py ingest --scores-root per blind pass",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plain = args.cmd in ("times", "report")
    logs.configure(fmt=logs.PLAIN if plain else logs.FORMAT)
    ab_file, default_root = ABS[args.ab]
    if args.root is None:
        args.root = default_root
    try:
        setup = load_setup(ab_file)
        if args.cmd == "rewrite":
            return make_rewrites(
                setup,
                root=args.root,
                server=args.server,
                model=args.model,
                timeout=args.timeout,
                thinking_switch=not args.no_thinking_switch,
            )
        if args.cmd == "clips":
            return run_clips(
                setup, root=args.root, server=args.server, timeout=args.timeout
            )
        lines = (
            times(setup, args.root)
            if args.cmd == "times"
            else report(setup, args.root, args.scores)
        )
        for line in lines:
            logger.info("%s", line)
        return 0
    except (Refused, InsideRepo) as err:
        logger.error("%s", err)
        return generate.REFUSED


if __name__ == "__main__":
    sys.exit(main())
