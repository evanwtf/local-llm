"""The prompt-rewrite A/B on the always-loaded FastWan server (#1562).

    rewrite_ab.py rewrite --server URL --model NAME   # once, before any clip
    rewrite_ab.py clips                                # raw and rewrite clips, frames
    rewrite_ab.py times                                # rewrite and clip seconds

The A/B is `benchmarks/videogen/rewrite-ab-v1.json`: the short prompts of
`prompts/meme-v1.json`, seeds 1, 2 and 3, and two arms. `raw` sends the
short prompt. `rewrite` sends an LLM rewrite of it, made with Wan2.2's own
system prompt (`extend_prompt.py`). Everything goes under one root, outside
every git work tree (default `~/bench-logs/videogen/1562/`):

- `rewrites.json`: every rewrite, made once by `rewrite` before any clip.
  `rewrite` refuses to replace it, so each clip of the A/B uses the same
  text. `rewrites.jsonl` is extend_prompt's log, one line per call.
- `clips/`: make_clip's own output, with `clips.jsonl`. The rewrite clips
  log the short prompt as `source_prompt`.
- `out/<arm>/<prompt>-s<seed>/`: `clip.mp4` (a hard link to the clip in
  `clips/`) and `run.json`: the prompt sent, the short prompt, the token
  count, the seed, the clip sha256 and make_clip's seconds.
- `frames-out/<arm>/<prompt>-s<seed>/`: `frames.py` output.

That is the layout `judge.py blind --arms raw rewrite --root ROOT` reads.
The judge scores each clip against the short prompt's checklist.

`clips` sends each request through `make_clip.make_clip`, so its checks hold:
the FastWan unit's claim, the served model, and the token cap. Before the
first clip, it checks that `rewrites.json` belongs to this A/B and its
prompts, and counts every prompt's tokens. One over the cap stops it before
any request. The order is fixed: each prompt, each seed, raw then rewrite.
A run with a good `run.json` and its clip is skipped, so a second `clips`
resumes. A run directory in any other state stops it: look at it, and remove
it yourself. The first failed clip stops it too; nothing retries.

Exit codes: 0 done, 1 a request failed, 2 refused before any request.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import pathlib
import shutil
import statistics
import sys
import tempfile
from collections.abc import Callable, Mapping
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import batch, extend_prompt, generate, make_clip
from videogen.common import (
    BENCH_DIR,
    DEFAULT_ROOT,
    InsideRepo,
    Refused,
    refuse_inside_repo,
    sha256,
)

import logs

logger = logging.getLogger(__name__)

AB_FILE = BENCH_DIR / "rewrite-ab-v1.json"
AB_ROOT = DEFAULT_ROOT / "1562"
REWRITES = "rewrites.json"
REWRITE_LOG = "rewrites.jsonl"
CLIPS = "clips"
RAW, REWRITE = "raw", "rewrite"
FAILED = 1


@dataclasses.dataclass(frozen=True)
class Setup:
    """The A/B as its file defines it."""

    version: str
    status: str
    prompts_version: str
    prompts_sha256: str
    prompts: dict[str, str]  # name -> the short prompt, in run order
    seeds: list[int]


@dataclasses.dataclass
class ClipDeps:
    """The clip, the frames and the token count. Tests replace them."""

    clip: Callable[..., make_clip.Result] = make_clip.make_clip
    frames: batch.FramesRunner = batch.run_frames
    count_tokens: make_clip.Counter = make_clip.model_tokens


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
    arms = ab.get("arms") or {}
    if sorted(arms) != [RAW, REWRITE]:
        raise Refused(f"{ab_file}: the arms must be {RAW} and {REWRITE}")
    for name, cfg in arms.items():
        if cfg.get("prompt") != name:
            raise Refused(f"{ab_file}: arm {name} must send the {name} prompt")
    prompts_path = ab_file.parent / str(ab["prompts"])
    data = read_object(prompts_path)
    by_name = {
        str(c["name"]): str(c["prompt"]).strip() for c in data.get("clips") or []
    }
    clips = [str(c) for c in ab.get("clips") or []]
    missing = [c for c in clips if not by_name.get(c)]
    if not clips or missing:
        raise Refused(f"{ab_file}: no prompt in {prompts_path} for {missing or 'any'}")
    seeds = [int(s) for s in ab.get("seeds") or []]
    if not seeds:
        raise Refused(f"{ab_file} has no seeds")
    return Setup(
        version=str(ab["version"]),
        status=str(ab.get("status")),
        prompts_version=str(data.get("version")),
        prompts_sha256=sha256(prompts_path),
        prompts={c: by_name[c] for c in clips},
        seeds=seeds,
    )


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


def make_rewrites(
    setup: Setup,
    *,
    root: pathlib.Path,
    server: str,
    model: str,
    seed: int | None = None,
    timeout: float = extend_prompt.TIMEOUT_S,
    thinking_switch: bool = True,
    extend: Callable[..., extend_prompt.Rewrite] = extend_prompt.extend,
    count_tokens: make_clip.Counter | None = make_clip.model_tokens,
) -> int:
    """Rewrite every short prompt once and store them all in rewrites.json.

    Nothing is stored unless every rewrite is ok: a partial file would make
    an A/B with fewer prompts than its file says.
    """
    root = root.expanduser()
    refuse_inside_repo(root)
    path = root / REWRITES
    if path.exists():
        raise Refused(
            f"{path} exists. The A/B uses one stored rewrite per prompt; "
            "move it away first if you mean to make new ones"
        )
    system = extend_prompt.load_system_prompt()
    rows: dict[str, dict[str, Any]] = {}
    for name, short in setup.prompts.items():
        result = extend(
            short,
            server=server,
            model=model,
            seed=seed,
            timeout=timeout,
            log=root / REWRITE_LOG,
            thinking_switch=thinking_switch,
        )
        if result.text is None:
            logger.error("%s: %s; nothing stored", name, result.outcome)
            return result.exit_code
        tokens = None
        if count_tokens is not None:
            try:
                tokens = count_tokens(result.text)
            except Refused as err:
                logger.warning("%s: tokens not counted: %s", name, err)
        rows[name] = {
            "original": short,
            "rewrite": result.text,
            "seed": result.seed,
            "seconds": result.seconds,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "t5_tokens": tokens,
            "words": len(result.text.split()),
        }
        logger.info(
            "%s: %.1f s, %d words, %s T5 tokens",
            name,
            result.seconds or 0.0,
            rows[name]["words"],
            tokens,
        )
    write_json(
        path,
        {
            "schema": 1,
            "made": generate.iso(generate.ny_now()),
            "ab": setup.version,
            "prompts": setup.prompts_version,
            "prompts_sha256": setup.prompts_sha256,
            "server": server.rstrip("/"),
            "model": model,
            "thinking_switch": thinking_switch,
            "system_prompt_sha256": system.sha256,
            "upstream_commit": system.commit,
            "rewrites": rows,
        },
    )
    logger.info("stored %d rewrites in %s", len(rows), path)
    return 0


def load_rewrites(setup: Setup, root: pathlib.Path) -> dict[str, str]:
    """name -> the stored rewrite. Raise Refused if the file is not this A/B's."""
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
    rows = data.get("rewrites") or {}
    out: dict[str, str] = {}
    for name, short in setup.prompts.items():
        row = rows.get(name) or {}
        text = row.get("rewrite")
        if row.get("original") != short or not isinstance(text, str) or not text:
            raise Refused(f"{path}: no good rewrite of {name!r} ({short!r})")
        out[name] = text
    return out


# ------------------------------------------------------------------ clips ----


GOOD, TODO = "good", "todo"


def run_state(run_dir: pathlib.Path) -> str:
    """GOOD, TODO, or raise Refused for a run directory in another state."""
    if not run_dir.exists():
        return TODO
    run_json = run_dir / "run.json"
    clip = run_dir / "clip.mp4"
    if run_json.is_file() and clip.is_file():
        run = read_object(run_json)
        if run.get("status") == "ok" and run.get("clip_sha256") == sha256(clip):
            return GOOD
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
    rewrites = load_rewrites(setup, root)
    sent: dict[tuple[str, str], str] = {}
    for name, short in setup.prompts.items():
        sent[(RAW, name)] = short
        sent[(REWRITE, name)] = rewrites[name]
    tokens: dict[tuple[str, str], int] = {}
    over = []
    for key, text in sent.items():
        tokens[key] = deps.count_tokens(text)
        if tokens[key] > make_clip.MAX_PROMPT_TOKENS:
            over.append(f"{key[0]} {key[1]}: {tokens[key]} tokens")
    if over:
        raise Refused(
            f"over the {make_clip.MAX_PROMPT_TOKENS}-token cap, so no clip is "
            "made: " + "; ".join(over)
        )

    made = skipped = 0
    for name, short in setup.prompts.items():
        for seed in setup.seeds:
            for arm in (RAW, REWRITE):
                run_dir = root / "out" / arm / f"{name}-s{seed}"
                if run_state(run_dir) == TODO:
                    result = deps.clip(
                        sent[(arm, name)],
                        seed=seed,
                        server=server,
                        out_dir=root / CLIPS,
                        timeout=timeout,
                        source_prompt=short if arm == REWRITE else None,
                    )
                    if result.outcome != make_clip.OK or result.clip is None:
                        logger.error("%s %s-s%d: %s", arm, name, seed, result.error)
                        return result.exit_code
                    run_dir.mkdir(parents=True, exist_ok=True)
                    link_clip(result.clip, run_dir / "clip.mp4")
                    run = {
                        "schema": 1,
                        "status": "ok",
                        "arms_status": setup.status,
                        "ab": setup.version,
                        "arm": arm,
                        "clip": name,
                        "seed": seed,
                        "prompt": sent[(arm, name)],
                        "source_prompt": short,
                        "prompt_tokens": tokens[(arm, name)],
                        "clip_sha256": sha256(run_dir / "clip.mp4"),
                        "clip_file": result.clip.name,
                        "generate_s": result.generate_s,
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
    if meta.is_file():
        try:
            if json.loads(meta.read_text()).get("clip_sha256") == sha256(clip):
                return True
        except ValueError:
            pass
    rc = deps.frames(clip, frames, frames.exists())
    if rc != 0:
        logger.error("frames.py exited %d on %s", rc, clip)
        return False
    return True


# ------------------------------------------------------------------ times ----


def times(setup: Setup, root: pathlib.Path) -> list[str]:
    """A markdown table: each prompt's rewrite seconds and words, and the
    median (max) clip seconds per arm."""
    root = root.expanduser()
    rows = (
        (read_object(root / REWRITES).get("rewrites") or {})
        if (root / REWRITES).is_file()
        else {}
    )
    lines = [
        "| prompt | rewrite s | rewrite words | T5 tokens | raw clip s | rewrite clip s |",
        "|---|---|---|---|---|---|",
    ]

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
        row = rows.get(name) or {}
        seconds = row.get("seconds")
        lines.append(
            f"| {name} | {seconds if seconds is not None else '-'} | "
            f"{row.get('words', '-')} | {row.get('t5_tokens', '-')} | "
            f"{clip_s(RAW, name)} | {clip_s(REWRITE, name)} |"
        )
    return lines


# -------------------------------------------------------------------- cli ----


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument(
        "--root", type=pathlib.Path, default=AB_ROOT, help=f"default {AB_ROOT}"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rewrite", help="rewrite every prompt once, and store them")
    r.add_argument("--server", required=True, help="the rewrite LLM's base URL")
    r.add_argument("--model", required=True, help="its served model name")
    r.add_argument("--seed", type=int, help="default: a random seed per prompt")
    r.add_argument("--timeout", type=float, default=extend_prompt.TIMEOUT_S)
    r.add_argument(
        "--no-thinking-switch",
        action="store_true",
        help="leave chat_template_kwargs out, for a server that refuses it",
    )
    c = sub.add_parser("clips", help="make the raw and rewrite clips, and frames")
    c.add_argument("--server", help="default: the FastWan block's port here")
    c.add_argument("--timeout", type=float, default=make_clip.TIMEOUT_S)
    sub.add_parser("times", help="log the rewrite and clip seconds per prompt")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logs.configure(fmt=logs.PLAIN if args.cmd == "times" else logs.FORMAT)
    try:
        setup = load_setup()
        if args.cmd == "rewrite":
            return make_rewrites(
                setup,
                root=args.root,
                server=args.server,
                model=args.model,
                seed=args.seed,
                timeout=args.timeout,
                thinking_switch=not args.no_thinking_switch,
            )
        if args.cmd == "clips":
            return run_clips(
                setup, root=args.root, server=args.server, timeout=args.timeout
            )
        for line in times(setup, args.root):
            logger.info("%s", line)
        return 0
    except (Refused, InsideRepo) as err:
        logger.error("%s", err)
        return generate.REFUSED


if __name__ == "__main__":
    sys.exit(main())
