"""Wan2.2-T2V-A14B with the 4-step LoRA against FastWan, on the #1567 rewrites (#1585).

    a14b_ab.py inputs                       # print the inputs block, from the #1567 files
    a14b_ab.py run --dry-run                # the guards, then the 30 jobs; no request
    a14b_ab.py run                          # the A14B arm: 30 clips, then frames
    a14b_ab.py analyze --scores DIR         # the pre-registered numbers of one blind pass

The pre-registration is `benchmarks/videogen/a14b-vs-fastwan-prereg-v1.json`.
It is also the arms file that `judge.py blind --arms-file` reads: it names
both arms, the 10 meme-v2 prompts, the seeds and the prompts file.

**The two arms.** `fastwan-t2v` is the 30 clips of the #1567 arm
`rewrite-v1`, reused as they are. `wan-t2v-4step` is new: the same 30 stored
rewrites and seeds, sent to the A14B server with the recipe of
`fast-arms-v1.json` (`arms.wan-t2v-4step` and `servers.wan-t2v-4step`).
`run` asks no LLM for a rewrite: it reads each prompt from the #1567
`rewrites.json`, and refuses one that is missing or whose sha256 differs
from the prereg. This module does not import `extend_prompt`.

**The guards.** Before anything else, `run` refuses unless:

- the prereg file is tracked by git, the work tree holds no change to it,
  and its sha256 is `PREREG_SHA256` (the #1578 model: a pinned sha256, set
  in the commit that froze the file). An edit after the freeze needs a new
  version file and a new pin, which the git history shows;
- the recipe block in `fast-arms-v1.json` has the sha256 the prereg names;
- the #1567 `rewrites.json`, each of the 30 rewrites and each FastWan clip
  has the sha256 the prereg names, and each FastWan `run.json` sent that
  rewrite with that seed.

Without `--dry-run` it also refuses unless the worker's claim is `free`
(`worker_claim.refusal`, which reads `machine_claim.py status` over ssh):
the always-loaded rewrite unit holds the worker until the operator stops
it. It never stops or starts a unit and never takes a claim.

**The layout** (default root `~/bench-logs/videogen/1585/`, the only place
`run` writes):

- `out/fastwan-t2v/<prompt>-s<seed>/`: a hard link to the #1567 clip and a
  copy of its `run.json`; `frames-out/fastwan-t2v/...`: a copy of its frames.
- `out/wan-t2v-4step/<prompt>-s<seed>/`: `generate.run_one` output. Its
  `run.json` holds the wall seconds, the outlet Wh, the peak memory and the
  seed, and `a14b_ab` adds a block with the prompt sha256, the prereg and
  recipe sha256 and the #1567 token count.
- `frames-out/wan-t2v-4step/...`: `frames.py` output.

A good run (status ok, the clip's sha256, the same prompt sha256 and seed)
is skipped, so a second `run` resumes. A run directory in any other state
stops it. The first failed clip stops it; nothing retries.

`analyze` pairs the two arms by (prompt, seed) from one `judge.py ingest
--scores-root DIR`, and refuses a missing or extra score or run. It prints
the primary result with the prereg's verdict, the secondary results and the
report numbers. The statistics are `paired_stats.py`, through
`rewrite_ab.paired_lines`.

Exit codes: 0 done, 1 a request failed, 2 refused before any request.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import pathlib
import shutil
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import node_image
import worker_claim
from videogen import batch, generate, paired_stats, rewrite_ab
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

REPO = pathlib.Path(__file__).resolve().parents[2]
PREREG = BENCH_DIR / "a14b-vs-fastwan-prereg-v1.json"
#: The sha256 of the frozen prereg, set in the commit that froze it, before
#: the first A14B clip. `run` refuses any other file.
PREREG_SHA256 = "c557cf0018555403e14c26ba798fe6d1801cc5141a3b88ce335cf63dbb845c39"
ROOT = DEFAULT_ROOT / "1585"
SOURCE_ROOT = DEFAULT_ROOT / "1567"
#: The #1567 arm whose clips and rewrites this A/B reuses.
SOURCE_ARM = "rewrite-v1"
FASTWAN, A14B = "fastwan-t2v", "wan-t2v-4step"
ARMS = (FASTWAN, A14B)
DEFAULT_SERVER = f"http://{node_image.WORKER_IP}:8041"
FAILED, REFUSED = 1, 2
#: The run.json block this script adds to an A14B run.
BLOCK = "a14b_ab"
#: (args) -> stdout of `git -C REPO args`; raises on a nonzero exit.
Git = Callable[[Sequence[str]], str]


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tilde(path: pathlib.Path) -> str:
    """`path` with the home directory written as `~`: no user name in the file."""
    home = pathlib.Path.home()
    return (
        "~/" + str(path.relative_to(home)) if path.is_relative_to(home) else str(path)
    )


def recipe_sha256(arms_file: pathlib.Path = FAST_ARMS_FILE) -> str:
    """The sha256 of the A14B arm and its server block, as compact sorted JSON."""
    arms = rewrite_ab.read_object(arms_file)
    block = {"arm": arms["arms"][A14B], "server": arms["servers"][A14B]}
    return text_sha256(json.dumps(block, sort_keys=True, separators=(",", ":")))


# ---------------------------------------------------------------- prereg ----


@dataclasses.dataclass(frozen=True)
class Pair:
    prompt: str
    seed: int
    rewrite_sha256: str
    fastwan_clip_sha256: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.prompt, self.seed)

    @property
    def run(self) -> str:
        return f"{self.prompt}-s{self.seed}"


@dataclasses.dataclass(frozen=True)
class Prereg:
    data: dict[str, Any]
    setup: rewrite_ab.Setup
    pairs: list[Pair]

    @property
    def rewrites_sha256(self) -> str:
        return str(self.data["inputs"]["rewrites_sha256"])

    @property
    def recipe_sha256(self) -> str:
        return str(self.data["recipe"]["sha256"])


def load_setup(path: pathlib.Path, data: Mapping[str, Any]) -> rewrite_ab.Setup:
    """The prompts, checklists and seeds the prereg names."""
    prompts_path = path.parent / str(data["prompts"])
    if sha256(prompts_path) != data.get("prompts_sha256"):
        raise Refused(f"{prompts_path} is not the prompts file {path.name} names")
    entries = {str(c["name"]): c for c in rewrite_ab.read_object(prompts_path)["clips"]}
    clips = [str(c) for c in data["clips"]]
    seeds = [int(s) for s in data["seeds"]]
    setup = rewrite_ab.Setup(
        version=str(data["version"]),
        status=str(data["status"]),
        prompts_version=str(rewrite_ab.read_object(prompts_path).get("version")),
        prompts_sha256=sha256(prompts_path),
        prompts={c: str(entries[c]["prompt"]).strip() for c in clips},
        actions={c: [int(n) for n in entries[c]["action_items"]] for c in clips},
        sizes={c: len(entries[c]["checklist"]) for c in clips},
        seeds=seeds,
        arms=(FASTWAN, A14B),
        systems={},
    )
    return setup


def load_prereg(path: pathlib.Path = PREREG) -> Prereg:
    """The prereg and its prompts. Raise Refused if the file does not fit."""
    data = rewrite_ab.read_object(path)
    setup = load_setup(path, data)
    if list(data["arms"]) != list(ARMS) or data.get("control") != FASTWAN:
        raise Refused(f"{path}: the arms must be {list(ARMS)}, control {FASTWAN}")
    pairs = [
        Pair(
            prompt=str(p["prompt"]),
            seed=int(p["seed"]),
            rewrite_sha256=str(p["rewrite_sha256"]),
            fastwan_clip_sha256=str(p["fastwan_clip_sha256"]),
        )
        for p in data["inputs"]["pairs"]
    ]
    if [p.key for p in pairs] != setup.pairs():
        raise Refused(f"{path}: the pairs are not every prompt x seed, in order")
    return Prereg(data, setup, pairs)


def default_git(args: Sequence[str]) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout


def check_frozen(
    path: pathlib.Path = PREREG,
    *,
    pinned: str = PREREG_SHA256,
    git: Git = default_git,
) -> None:
    """Raise Refused unless `path` is tracked, unchanged against HEAD, and has
    the pinned sha256: the hypotheses are frozen before the first clip."""
    got = sha256(path)
    if got != pinned:
        raise Refused(
            f"{path.name} has sha256 {got}, not the frozen {pinned}. The prereg "
            "is frozen; a change is a new version file and a new pin"
        )
    try:
        git(["ls-files", "--error-unmatch", "--", str(path)])
        status = git(
            ["status", "--porcelain", "--untracked-files=all", "--", str(path)]
        )
    except (OSError, subprocess.CalledProcessError) as err:
        raise Refused(f"{path.name} is not committed (git: {err})") from err
    if status.strip():
        raise Refused(f"{path.name} differs from the commit: {status.strip()}")


def collect_inputs(
    setup: rewrite_ab.Setup, source_root: pathlib.Path = SOURCE_ROOT
) -> dict[str, Any]:
    """The inputs block, read from the #1567 files. Raise Refused if a rewrite
    or a FastWan clip is missing, or a clip did not send its rewrite."""
    path = source_root / rewrite_ab.REWRITES
    if not path.is_file():
        raise Refused(f"no stored rewrites at {path}")
    block = (rewrite_ab.read_object(path).get("arms") or {}).get(SOURCE_ARM) or {}
    stored = block.get("rewrites") or {}
    pairs: list[dict[str, Any]] = []
    for name, seed in setup.pairs():
        row = (stored.get(name) or {}).get(str(seed)) or {}
        text = row.get("rewrite")
        if (
            not isinstance(text, str)
            or not text
            or row.get("original") != (setup.prompts[name])
        ):
            raise Refused(f"{path}: no stored rewrite of {name!r} for seed {seed}")
        run_dir = source_root / "out" / SOURCE_ARM / f"{name}-s{seed}"
        clip = run_dir / "clip.mp4"
        if not clip.is_file() or not (run_dir / "run.json").is_file():
            raise Refused(f"no FastWan clip or run.json in {run_dir}")
        run = rewrite_ab.read_object(run_dir / "run.json")
        clip_sha = sha256(clip)
        if (
            run.get("prompt") != text
            or run.get("seed") != seed
            or run.get("status") != "ok"
            or run.get("clip_sha256") != clip_sha
        ):
            raise Refused(f"{run_dir} is not a good clip of the stored rewrite")
        pairs.append(
            {
                "prompt": name,
                "seed": seed,
                "rewrite_sha256": text_sha256(text),
                "fastwan_clip": tilde(clip),
                "fastwan_clip_sha256": clip_sha,
            }
        )
    return {
        "rewrites_file": tilde(path),
        "rewrites_arm": SOURCE_ARM,
        "rewrites_sha256": sha256(path),
        "pairs": pairs,
    }


@dataclasses.dataclass(frozen=True)
class Job:
    pair: Pair
    prompt: str  # the stored rewrite, sent as is
    tokens: int | None  # the #1567 run's T5 count

    @property
    def prompt_sha256(self) -> str:
        return text_sha256(self.prompt)


def check_inputs(
    prereg: Prereg,
    *,
    source_root: pathlib.Path = SOURCE_ROOT,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
) -> list[Job]:
    """The 30 jobs, in run order. Raise Refused unless every input on disk is
    the one the prereg names."""
    got = recipe_sha256(arms_file)
    if got != prereg.recipe_sha256:
        raise Refused(
            f"the {A14B} recipe in {arms_file.name} has sha256 {got}, not the "
            f"prereg's {prereg.recipe_sha256}"
        )
    now = collect_inputs(prereg.setup, source_root)
    if now["rewrites_sha256"] != prereg.rewrites_sha256:
        raise Refused(
            f"{now['rewrites_file']} has sha256 {now['rewrites_sha256']}, not "
            f"the prereg's {prereg.rewrites_sha256}"
        )
    stored = rewrite_ab.read_object(source_root / rewrite_ab.REWRITES)["arms"][
        SOURCE_ARM
    ]["rewrites"]
    jobs: list[Job] = []
    for pair, row in zip(prereg.pairs, now["pairs"], strict=True):
        if (row["rewrite_sha256"], row["fastwan_clip_sha256"]) != (
            pair.rewrite_sha256,
            pair.fastwan_clip_sha256,
        ):
            raise Refused(f"{pair.run}: the rewrite or the FastWan clip changed")
        run = rewrite_ab.read_object(
            source_root / "out" / SOURCE_ARM / pair.run / "run.json"
        )
        tokens = run.get("prompt_tokens")
        jobs.append(
            Job(
                pair,
                str(stored[pair.prompt][str(pair.seed)]["rewrite"]),
                tokens if isinstance(tokens, int) else None,
            )
        )
    return jobs


# ------------------------------------------------------------------- run ----


@dataclasses.dataclass
class RunDeps:
    """What reaches outside the process. Tests replace them."""

    generate: Callable[[generate.Plan, str, pathlib.Path], int] = dataclasses.field(
        default_factory=lambda: _generate
    )
    frames: batch.FramesRunner = batch.run_frames
    claim: Callable[[], str | None] = worker_claim.refusal


def _generate(plan: generate.Plan, server: str, out: pathlib.Path) -> int:
    return generate.run_one(
        plan, server, out, node="worker", metrics_host=node_image.WORKER_IP
    )


def make_plan(job: Job, arms_file: pathlib.Path = FAST_ARMS_FILE) -> generate.Plan:
    """The A14B request for one job: the recipe's fields, the stored rewrite."""
    arms = generate.load_json(arms_file)
    generate.check_arms(arms)
    arm = arms["arms"][A14B]
    server = arms["servers"][arm["server"]]
    return generate.Plan(
        arm_name=A14B,
        arm=arm,
        arms_status=str(arms["status"]),
        clip=job.pair.prompt,
        prompt_id=f"{job.pair.prompt}+{SOURCE_ARM}-s{job.pair.seed}",
        seed=job.pair.seed,
        fields=generate.build_fields(
            arm, job.prompt, job.pair.seed, str(server["served_model_name"])
        ),
        image=None,
        fallback=False,
        server=server,
        arms_file=arms_file,
    )


def link_fastwan(prereg: Prereg, root: pathlib.Path, source_root: pathlib.Path) -> None:
    """Put the #1567 clips, run.json and frames under `root` as the FastWan arm."""
    for pair in prereg.pairs:
        src = source_root / "out" / SOURCE_ARM / pair.run
        dest = root / "out" / FASTWAN / pair.run
        clip = dest / "clip.mp4"
        if clip.exists():
            if sha256(clip) != pair.fastwan_clip_sha256:
                raise Refused(f"{clip} is not the clip the prereg names")
        else:
            dest.mkdir(parents=True, exist_ok=True)
            rewrite_ab.link_clip(src / "clip.mp4", clip)
            shutil.copyfile(src / "run.json", dest / "run.json")
        frames = root / "frames-out" / FASTWAN / pair.run
        if not frames.exists():
            shutil.copytree(source_root / "frames-out" / SOURCE_ARM / pair.run, frames)


def run_state(run_dir: pathlib.Path, job: Job) -> str:
    """GOOD, TODO, or raise Refused for a run directory in another state."""
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return rewrite_ab.TODO
    run_json, clip = run_dir / "run.json", run_dir / "clip.mp4"
    if run_json.is_file() and clip.is_file():
        run = rewrite_ab.read_object(run_json)
        block = run.get(BLOCK) or {}
        if (
            run.get("status") == "ok"
            and (run.get("output") or {}).get("sha256") == sha256(clip)
            and block.get("prompt_sha256") == job.prompt_sha256
            and run.get("seed") == job.pair.seed
        ):
            return rewrite_ab.GOOD
    raise Refused(
        f"{run_dir} holds a run that is not a good clip of this job. Look at "
        "it, and move it away if it should be made again"
    )


def job_line(n: int, job: Job) -> str:
    return (
        f"{n:2d}/30 {A14B} {job.pair.run}: prompt sha256 {job.prompt_sha256[:12]}, "
        f"{len(job.prompt.split())} words, {job.tokens} T5 tokens"
    )


def run(
    *,
    root: pathlib.Path = ROOT,
    source_root: pathlib.Path = SOURCE_ROOT,
    server: str = DEFAULT_SERVER,
    dry_run: bool = False,
    prereg_path: pathlib.Path = PREREG,
    pinned: str = PREREG_SHA256,
    git: Git = default_git,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    deps: RunDeps | None = None,
) -> int:
    """Check every guard, then make the missing A14B clips and their frames."""
    deps = deps or RunDeps()
    root = root.expanduser()
    refuse_inside_repo(root)
    check_frozen(prereg_path, pinned=pinned, git=git)
    prereg = load_prereg(prereg_path)
    jobs = check_inputs(prereg, source_root=source_root, arms_file=arms_file)
    if dry_run:
        for n, job in enumerate(jobs, 1):
            logger.info("%s", job_line(n, job))
        logger.info(
            "dry run: %d jobs to %s, root %s; no request sent, nothing written, "
            "the worker claim not read",
            len(jobs),
            server,
            root,
        )
        return 0
    why = deps.claim()
    if why is not None:
        raise Refused(why)
    with rewrite_ab.clips_lock(root):
        link_fastwan(prereg, root, source_root)
        made = skipped = 0
        for n, job in enumerate(jobs, 1):
            out = root / "out" / A14B / job.pair.run
            if run_state(out, job) == rewrite_ab.TODO:
                logger.info("%s", job_line(n, job))
                rc = deps.generate(make_plan(job, arms_file), server, out)
                if rc != 0:
                    return rc
                run_json = out / "run.json"
                record = rewrite_ab.read_object(run_json)
                record[BLOCK] = {
                    "prereg": prereg.setup.version,
                    "prereg_sha256": sha256(prereg_path),
                    "recipe_sha256": prereg.recipe_sha256,
                    "rewrites_sha256": prereg.rewrites_sha256,
                    "rewrites_arm": SOURCE_ARM,
                    "prompts_sha256": prereg.setup.prompts_sha256,
                    "source_prompt": prereg.setup.prompts[job.pair.prompt],
                    "prompt_sha256": job.prompt_sha256,
                    "seed": job.pair.seed,
                    "prompt_tokens_1567": job.tokens,
                }
                generate.write_json(run_json, record)
                made += 1
            else:
                skipped += 1
            ok = rewrite_ab.frames_ok(
                root,
                A14B,
                job.pair.prompt,
                job.pair.seed,
                rewrite_ab.ClipDeps(frames=deps.frames),
            )
            if not ok:
                return FAILED
    logger.info("%d A14B clips made, %d already there", made, skipped)
    return 0


# --------------------------------------------------------------- analyze ----


@dataclasses.dataclass(frozen=True)
class Scored:
    score: rewrite_ab.Score
    defects: int


def load_scores(
    prereg: Prereg, root: pathlib.Path, scores: pathlib.Path
) -> dict[tuple[str, str, int], Scored]:
    """(arm, prompt, seed) -> its score. Raise Refused for a missing or extra
    score or run, or a score of another clip than the run on disk."""
    want = {f"{p.run}.json" for p in prereg.pairs}
    errors: list[str] = []
    for base, suffix in ((scores, ".json"), (root / "out", "")):
        if base.is_dir():
            extra_arms = sorted(d.name for d in base.iterdir() if d.name not in ARMS)
            errors += [f"extra arm {base / a}" for a in extra_arms]
        for arm in ARMS:
            if (base / arm).is_dir():
                names = {p.name for p in (base / arm).iterdir()}
                expect = {w.removesuffix(".json") + suffix for w in want}
                errors += [f"extra {base / arm / x}" for x in sorted(names - expect)]
    out: dict[tuple[str, str, int], Scored] = {}
    for pair in prereg.pairs:
        for arm in ARMS:
            path = scores / arm / f"{pair.run}.json"
            run_json = root / "out" / arm / pair.run / "run.json"
            if not path.is_file():
                errors.append(f"no {path}")
                continue
            if not run_json.is_file():
                errors.append(f"no {run_json}")
                continue
            data = rewrite_ab.read_object(path)
            run = rewrite_ab.read_object(run_json)
            clip_sha = run.get("clip_sha256") or (run.get("output") or {}).get("sha256")
            if data.get("clip_sha256") != clip_sha:
                errors.append(f"{path} scores another clip than {run_json}")
            if arm == FASTWAN and clip_sha != pair.fastwan_clip_sha256:
                errors.append(f"{run_json} is not the FastWan clip the prereg names")
            items = {
                int(i["n"]): bool(i["true"])
                for i in data.get("items") or []
                if isinstance(i, dict)
            }
            size = prereg.setup.sizes[pair.prompt]
            if sorted(items) != list(range(1, size + 1)):
                errors.append(f"{path} does not score items 1..{size}")
                continue
            out[(arm, pair.prompt, pair.seed)] = Scored(
                rewrite_ab.Score(items), int(data.get("defects") or 0)
            )
    if errors:
        raise Refused("the pass does not pair:\n  " + "\n  ".join(errors))
    return out


def verdict(diffs: Sequence[Fraction], alpha: float) -> str:
    """The prereg's decision on the primary differences (A14B minus FastWan).

    The sign test decides; a Wilcoxon result on the other side of alpha is
    named beside the verdict, which stays the sign test's.
    """
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    p = paired_stats.sign_test(wins, losses)
    _, _, wp = paired_stats.wilcoxon(diffs)
    if p < alpha and wins > losses:
        out = f"A14B BETTER (sign test p = {p:.4f} < {alpha}, {wins} wins, {losses} losses)"
    elif p < alpha and losses > wins:
        out = f"A14B WORSE (sign test p = {p:.4f} < {alpha}, {wins} wins, {losses} losses)"
    else:
        out = f"LEVEL: no difference shown (sign test p = {p:.4f}, not below {alpha})"
    if (p < alpha) != (wp < alpha):
        out += f"; Wilcoxon disagrees (p = {wp:.4f}), and the sign test decides"
    return out


def spread(values: Sequence[float]) -> str:
    if not values:
        return "not recorded"
    return (
        f"median {statistics.median(values):.2f}, max {max(values):.2f}, "
        f"total {sum(values):.2f}, n={len(values)}"
    )


def report_numbers(prereg: Prereg, root: pathlib.Path) -> list[str]:
    """Time per clip, Wh and peak memory per arm, from the run.json files."""

    def runs(arm: str) -> list[dict[str, Any]]:
        return [
            rewrite_ab.read_object(root / "out" / arm / p.run / "run.json")
            for p in prereg.pairs
        ]

    def nums(rows: Sequence[Mapping[str, Any]], get: Callable[..., Any]) -> list[float]:
        found = [get(r) for r in rows]
        return [float(v) for v in found if isinstance(v, (int, float))]

    fast, a14b = runs(FASTWAN), runs(A14B)

    def peak(r: Mapping[str, Any]) -> Any:
        return (r.get("memory") or {}).get("peak_used_gib")

    rows = [
        (
            f"{FASTWAN} seconds per clip (make_clip generate_s, #1567)",
            fast,
            "generate_s",
        ),
        (f"{A14B} seconds per clip (generate.py wall_s)", a14b, "wall_s"),
        (f"{A14B} Wh per clip (outlet energy_wh)", a14b, "energy_wh"),
    ]
    lines = [
        f"- {label}: {spread(nums(got, lambda r, k=key: r.get(k)))}"
        for label, got, key in rows
    ]
    lines.append(
        f"- {FASTWAN} Wh and peak memory: not recorded by the #1567 make_clip runs"
    )
    lines.append(
        f"- {A14B} peak memory GiB (node MemTotal minus lowest MemAvailable): "
        + spread(nums(a14b, peak))
    )
    return lines


def analyze(
    prereg: Prereg, root: pathlib.Path, scores: pathlib.Path, alpha: float
) -> list[str]:
    root, scores = root.expanduser(), scores.expanduser()
    got = load_scores(prereg, root, scores)
    setup = prereg.setup
    lines = [
        f"# {setup.version}: {A14B} against {FASTWAN}, one blind pass ({scores})",
        "",
        (
            f"| prompt | seed | {FASTWAN} action | {A14B} action | difference | "
            f"{FASTWAN} all | {A14B} all | {FASTWAN} defects | {A14B} defects |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    action: list[Fraction] = []
    every: list[Fraction] = []
    defect_diffs: list[Fraction] = []
    for pair in prereg.pairs:
        f, a = got[(FASTWAN, *pair.key)], got[(A14B, *pair.key)]
        acts = setup.actions[pair.prompt]
        d = a.score.fraction(acts) - f.score.fraction(acts)
        action.append(d)
        every.append(a.score.fraction() - f.score.fraction())
        # Fewer defects is better: FastWan's minus A14B's, so a win is positive.
        defect_diffs.append(Fraction(f.defects - a.defects))
        lines.append(
            f"| {pair.prompt} | {pair.seed} | {rewrite_ab.fmt(f.score.fraction(acts))} "
            f"| {rewrite_ab.fmt(a.score.fraction(acts))} | {float(d):+.3f} | "
            f"{rewrite_ab.fmt(f.score.fraction())} | "
            f"{rewrite_ab.fmt(a.score.fraction())} | {f.defects} | {a.defects} |"
        )
    n = len(prereg.pairs)
    total = {arm: sum(got[(arm, *p.key)].defects for p in prereg.pairs) for arm in ARMS}
    lines += [
        "",
        "## Primary",
        *rewrite_ab.paired_lines("action share (primary)", action, n, A14B),
        f"Verdict: {verdict(action, alpha)}",
        "",
        "## Secondary",
        *rewrite_ab.paired_lines("all items", every, n, A14B),
        *rewrite_ab.paired_lines("defects (fewer wins)", defect_diffs, n, A14B),
        (
            f"defects in all: {FASTWAN} {total[FASTWAN]}, {A14B} {total[A14B]} "
            f"over {n} clips each"
        ),
        "",
        "## Report",
        *report_numbers(prereg, root),
    ]
    return lines


# ------------------------------------------------------------------- cli ----


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--root", type=pathlib.Path, default=ROOT, help=f"default {ROOT}")
    p.add_argument(
        "--source-root",
        type=pathlib.Path,
        default=SOURCE_ROOT,
        help=f"the #1567 root (default {SOURCE_ROOT})",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "inputs", help="print the prereg's inputs block from the #1567 files"
    )
    r = sub.add_parser("run", help="the A14B arm: 30 clips, then frames")
    r.add_argument("--server", default=DEFAULT_SERVER, help=f"default {DEFAULT_SERVER}")
    r.add_argument(
        "--dry-run",
        action="store_true",
        help="check the guards and list the 30 jobs; no request, no write",
    )
    a = sub.add_parser("analyze", help="the prereg's numbers from one blind pass")
    a.add_argument(
        "--scores",
        type=pathlib.Path,
        required=True,
        help="the judge.py ingest --scores-root of the blind pass",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logs.configure(fmt=logs.FORMAT if args.cmd == "run" else logs.PLAIN)
    try:
        if args.cmd == "inputs":
            setup = load_setup(PREREG, rewrite_ab.read_object(PREREG))
            block = collect_inputs(setup, args.source_root.expanduser())
            logger.info("%s", json.dumps(block, indent=2))
            logger.info("recipe sha256: %s", recipe_sha256())
            return 0
        if args.cmd == "run":
            return run(
                root=args.root,
                source_root=args.source_root.expanduser(),
                server=args.server,
                dry_run=args.dry_run,
            )
        prereg = load_prereg(PREREG)
        alpha = float(prereg.data["decision_rule"]["alpha"])
        for line in analyze(prereg, args.root, args.scores, alpha):
            logger.info("%s", line)
        return 0
    except (Refused, InsideRepo) as err:
        logger.error("%s", err)
        return REFUSED


if __name__ == "__main__":
    sys.exit(main())
