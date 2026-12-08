"""Wan2.2-T2V-A14B with the 4-step LoRA against FastWan, on the #1567 rewrites (#1585).

    a14b_ab.py inputs                       # print the inputs block, from the #1567 files
    a14b_ab.py claim                        # take the worker's session claim (step 1)
    a14b_ab.py run --dry-run                # the guards, then the 30 jobs; no request
    a14b_ab.py run                          # the A14B arm: 30 clips, then frames
    a14b_ab.py release                      # drop the worker's session claim
    a14b_ab.py analyze --scores D1 D2       # the pre-registered numbers of two passes

The pre-registration is `benchmarks/videogen/a14b-vs-fastwan-prereg-v1.json`.
It is also the arms file that `judge.py blind --arms-file` reads: it names
both arms, the 10 meme-v2 prompts, the seeds and the prompts file.

**The two arms.** `fastwan-t2v` is the 30 clips of the #1567 arm
`rewrite-v1`, reused as they are. `wan-t2v-4step` is new: the same 30 stored
rewrites and seeds, sent to the A14B server with the recipe of
`fast-arms-v1.json` (`arms.wan-t2v-4step` and `servers.wan-t2v-4step`).
`run` asks no LLM for a rewrite: it reads each prompt from the #1567
`rewrites.json`, and refuses one that is missing or whose sha256 differs
from the prereg. This module does not import or call `extend_prompt` directly
(`rewrite_ab` imports it, but nothing here invokes it) (#1590).

**The worker claim (#1585 review M1).** The A14B server needs the whole
worker for about 75 min, and `serve.py --start --host` takes no claim. A
claim held only inside `run` would leave the worker FREE while the server
loads, so a peer's two-node launcher could pass its gate then. So the claim
is a session claim that outlives one process: `claim` takes it on the
worker (`machine_claim.py acquire --what "#1585 A14B arm"`, with this
agent's identity) BEFORE the server starts, and `release` drops it after the
server's scope stops. `run` checks, before the first clip and again before
each clip, that the worker holds exactly that claim; it refuses a FREE
worker, another claim, or a lost one. Only the agent that took the claim
can release it, and a forgotten release leaves the worker claimed: it fails
safe.

**The guards.** Before anything else, `run` refuses unless:

- the prereg file is tracked by git, the work tree holds no change to it,
  and its sha256 is `PREREG_SHA256` (the #1578 model: a pinned sha256, set
  in the commit that froze the file). An edit after the freeze needs a new
  version file and a new pin, which the git history shows;
- the recipe block in `fast-arms-v1.json` has the sha256 the prereg names;
- the #1567 `rewrites.json`, each of the 30 rewrites and each FastWan clip
  has the sha256 the prereg names, and each FastWan `run.json` sent that
  rewrite with that seed.

Without `--dry-run` it also refuses a dirty checkout, then checks the
worker claim, then reads the server log on the worker over ssh (bounded by
`timeout`) and fails closed unless it holds exactly two `N lora keys loaded
into WanTransformer3DModel` lines with N > 0 and no `Missing loading lora
key` or `Skip LoRA` line. Without the LoRA the server runs the base weights
at 4 steps, and the clips measure nothing. It never stops or starts a unit.

**The layout** (default root `~/bench-logs/videogen/1585/`, the only place
`run` writes):

- `out/fastwan-t2v/<prompt>-s<seed>/`: a hard link to the #1567 clip and a
  copy of its `run.json`; `frames-out/fastwan-t2v/...`: a copy of its frames.
- `out/wan-t2v-4step/<prompt>-s<seed>/`: `generate.run_one` output. Its
  `run.json` holds the wall seconds, the outlet Wh, the peak memory and the
  seed, and `a14b_ab` adds a block: the prompt sha256, the prereg and recipe
  sha256, the commit, the LoRA lines and the #1567 token count.
- `frames-out/wan-t2v-4step/...`: `frames.py` output.

A run is good only if its status is ok, its clip has the recorded sha256,
its seed is the job's, its block names the pinned prereg, the prereg's
recipe and this commit, and both the block's prompt sha256 and the sha256
of the prompt the request sent are the prereg's rewrite sha256. A good run
is skipped, so a second `run` resumes. Any other run directory stops it:
no mix of prereg, recipe, prompt or commit. The first failed clip stops it;
nothing retries.

`analyze` checks the freeze as `run` does, then pairs the two arms by
(prompt, seed) from the two blind passes the prereg names (`judge.py ingest
--scores-root`, one per pass). It refuses a missing or extra score or run in
either pass, a score of another clip than the run on disk, an A14B run that
fails the checks above, and A14B runs from more than one commit. Each
clip's share is the mean over the two passes. It prints the verdict by the
prereg's rule, the reported-only numbers and the report numbers. The
statistics are `paired_stats.py` (through `rewrite_ab.paired_lines`) and
the #1578 percentile bootstrap (`clip_judge_eval.bootstrap_interval`).

Exit codes: 0 done, 1 a request failed, 2 refused (before any request when an
upfront guard fails, or mid-run if the worker claim is lost or `generate`
refuses) (#1590).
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

import agent_identity
import node_claims
import node_image
import worker_claim
from videogen import (
    batch,
    clip_judge_eval,
    generate,
    lora_check,
    paired_stats,
    rewrite_ab,
)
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
#: the first A14B clip. `run` and `analyze` refuse any other file.
PREREG_SHA256 = "4e47ec387a0817b08aae3d7f80c3633871525d51964285df5ce5e4ed1d43ce4f"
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
#: The `what` of the worker's session claim for the whole run (M1).
CLAIM_WHAT = "#1585 A14B arm"
#: The A14B server's log on the worker (serve.py's default for the block).
#: `~` expands in the worker's shell: both nodes share the home layout.
SERVER_LOG = "~/bench-logs/videogen/logs/wan-t2v-4step-omni.log"
#: The ssh read of that log must answer within this time.
LOG_TIMEOUT_S = 60
#: The LoRA check lives in lora_check.py, one implementation for this A/B
#: and the A14B unit (#1592).
LORA_LOADED = lora_check.LORA_LOADED
LORA_BAD = lora_check.LORA_BAD
LORA_GREP = lora_check.LORA_GREP
lora_lines = lora_check.lora_lines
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


def repo_commit(git: Git = default_git) -> str:
    """HEAD, with `-dirty` when a tracked file changed or a file under
    scripts/ or benchmarks/videogen/ is untracked (L1)."""
    try:
        head = git(["rev-parse", "HEAD"]).strip()
        tracked = git(["status", "--porcelain", "--untracked-files=no"])
        new = git(
            [
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "scripts",
                "benchmarks/videogen",
            ]
        )
    except (OSError, subprocess.CalledProcessError) as err:
        raise Refused(f"cannot read the checkout's commit (git: {err})") from err
    return head + ("-dirty" if tracked.strip() or new.strip() else "")


# ------------------------------------------------------------------ claim ----


def ssh_run(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        p = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return 124, f"no answer in {timeout:g} s"
    except OSError as err:
        return 255, str(err)
    return p.returncode, (p.stdout + p.stderr).strip()


def claim_command(action: str, runner: node_claims.Runner = ssh_run) -> int:
    """`claim` or `release` the worker's session claim, with this agent's
    identity. Returns 0, or 2 when the node refused."""
    if not agent_identity.is_identified():
        logger.error(
            "the agent identity is not set, so the worker cannot be claimed: set "
            "LOCAL_LLM_AGENT, LOCAL_LLM_MODEL and LOCAL_LLM_EFFORT"
        )
        return REFUSED
    what = CLAIM_WHAT if action == "acquire" else None
    status, out = runner(
        [
            *node_claims.SSH,
            node_image.WORKER_IP,
            node_claims._claim_command(action, what),
        ],
        node_claims.CLAIM_TIMEOUT_S,
    )
    if status != 0:
        logger.error("%s on the worker failed (exit %d): %s", action, status, out)
        return REFUSED
    logger.info("%s on the worker: done (%s)", action, CLAIM_WHAT)
    return 0


def claim_refusal(claim: worker_claim.WorkerClaim) -> str | None:
    """None if the worker holds this run's session claim, else why not."""
    lock = claim.lock or {}
    if (
        claim.state in ("held", "ours")
        and lock.get("session_claim")
        and claim.field("what") == CLAIM_WHAT
    ):
        return None
    if claim.state == "free":
        return (
            "the worker is FREE. Take its claim first (`a14b_ab.py claim`), "
            "before the A14B server starts, so no other run loads beside it"
        )
    return (
        f"the worker is {claim.state} for {claim.field('what') or 'unspecified work'!r}"
        f", not for {CLAIM_WHAT!r}: {worker_claim.scrub(claim.why)}"
    )


def check_claim(read: Callable[[], worker_claim.WorkerClaim]) -> None:
    try:
        claim = read()
    except worker_claim.Unconfirmed as err:
        raise Refused(f"cannot read the worker's claim: {err}") from err
    why = claim_refusal(claim)
    if why is not None:
        raise Refused(why)


# ------------------------------------------------------------------- lora ----


def read_server_log() -> str:
    """The LoRA lines of the A14B server's log on the worker. Raise Refused if
    the log cannot be read."""
    remote = f"grep -E '{LORA_GREP}' {SERVER_LOG}"
    status, out = ssh_run(
        ["timeout", str(LOG_TIMEOUT_S), *node_claims.SSH, node_image.WORKER_IP, remote],
        LOG_TIMEOUT_S + 5,
    )
    if status == 1:
        return ""  # grep found no line: the check below refuses
    if status != 0:
        raise Refused(f"cannot read {SERVER_LOG} on the worker (exit {status}): {out}")
    return out


# ------------------------------------------------------------------- run ----


@dataclasses.dataclass
class RunDeps:
    """What reaches outside the process. Tests replace them."""

    generate: Callable[[generate.Plan, str, pathlib.Path], int] = dataclasses.field(
        default_factory=lambda: _generate
    )
    frames: batch.FramesRunner = batch.run_frames
    claim: Callable[[], worker_claim.WorkerClaim] = worker_claim.read
    server_log: Callable[[], str] = read_server_log


def _generate(plan: generate.Plan, server: str, out: pathlib.Path) -> int:
    return generate.run_one(
        plan, server, out, node="worker", metrics_host=node_image.WORKER_IP
    )


def make_plan(
    job: Job,
    arms_file: pathlib.Path = FAST_ARMS_FILE,
    prompts_file: pathlib.Path = generate.PROMPTS_FILE,
) -> generate.Plan:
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
        prompts_file=prompts_file,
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


def a14b_problems(
    run: Mapping[str, Any],
    pair: Pair,
    prereg: Prereg,
    *,
    pinned: str,
    clip_sha: str | None,
) -> list[str]:
    """Why an A14B run.json is not a good clip of `pair` under this prereg
    (M2); empty when it is. `clip_sha` is the clip's sha256 on disk."""
    block = run.get(BLOCK) or {}
    sent = ((run.get("request") or {}).get("fields") or {}).get("prompt")
    checks = {
        "status is not ok": run.get("status") == "ok",
        "clip sha256 differs": (run.get("output") or {}).get("sha256") == clip_sha,
        "another seed": run.get("seed") == pair.seed == block.get("seed"),
        "another prereg": block.get("prereg_sha256") == pinned,
        "another recipe": block.get("recipe_sha256") == prereg.recipe_sha256,
        "another stored prompt": block.get("prompt_sha256") == pair.rewrite_sha256,
        "the request sent another prompt": isinstance(sent, str)
        and text_sha256(sent) == pair.rewrite_sha256,
    }
    return [why for why, ok in checks.items() if not ok]


def run_state(
    run_dir: pathlib.Path, job: Job, prereg: Prereg, *, pinned: str, commit: str
) -> str:
    """GOOD, TODO, or raise Refused for a run directory in another state."""
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return rewrite_ab.TODO
    run_json, clip = run_dir / "run.json", run_dir / "clip.mp4"
    problems = ["no run.json and clip.mp4"]
    if run_json.is_file() and clip.is_file():
        run = rewrite_ab.read_object(run_json)
        problems = a14b_problems(
            run, job.pair, prereg, pinned=pinned, clip_sha=sha256(clip)
        )
        if (run.get(BLOCK) or {}).get("commit") != commit:
            problems.append("another commit")
        if not problems:
            return rewrite_ab.GOOD
    raise Refused(
        f"{run_dir} holds a run that is not a good clip of this job "
        f"({'; '.join(problems)}). Look at it, and move it away if it should "
        "be made again"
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
    commit = repo_commit(git)
    if dry_run:
        for n, job in enumerate(jobs, 1):
            logger.info("%s", job_line(n, job))
        logger.info(
            "dry run: %d jobs to %s, root %s, commit %s; no request sent, nothing "
            "written, the worker claim and server log not read",
            len(jobs),
            server,
            root,
            commit,
        )
        return 0
    if commit.endswith("-dirty"):
        raise Refused(f"the checkout is {commit}: a scored clip needs a clean commit")
    check_claim(deps.claim)
    loaded = lora_lines(deps.server_log())
    with rewrite_ab.clips_lock(root):
        link_fastwan(prereg, root, source_root)
        prompts_path = prereg_path.parent / str(prereg.data["prompts"])
        made = skipped = 0
        for n, job in enumerate(jobs, 1):
            out = root / "out" / A14B / job.pair.run
            if run_state(out, job, prereg, pinned=pinned, commit=commit) == (
                rewrite_ab.TODO
            ):
                # The claim must still be this run's before each request.
                check_claim(deps.claim)
                logger.info("%s", job_line(n, job))
                rc = deps.generate(
                    make_plan(job, arms_file, prompts_file=prompts_path), server, out
                )
                if rc != 0:
                    return rc
                run_json = out / "run.json"
                record = rewrite_ab.read_object(run_json)
                # #1590: keep top-level prompts_sha256 aligned with the prereg's
                # meme-v2 prompts file (not generate.py's v1.json default).
                record["prompts_sha256"] = prereg.setup.prompts_sha256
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
                    "commit": commit,
                    "claim": CLAIM_WHAT,
                    "lora_check": loaded,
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


@dataclasses.dataclass(frozen=True)
class Rule:
    """The prereg's decision rule, as numbers."""

    alpha: float
    resamples: int
    seed: int
    min_effect: Fraction
    passes: int

    @classmethod
    def of(cls, prereg: Prereg) -> Rule:
        rule = prereg.data["decision_rule"]
        return cls(
            alpha=float(rule["alpha"]),
            resamples=int(rule["bootstrap"]["resamples"]),
            seed=int(rule["bootstrap"]["seed"]),
            min_effect=Fraction(str(rule["min_effect"])),
            passes=int(prereg.data["judging"]["passes"]),
        )


def load_scores(
    prereg: Prereg, root: pathlib.Path, scores: pathlib.Path, *, pinned: str
) -> tuple[dict[tuple[str, str, int], Scored], set[str]]:
    """((arm, prompt, seed) -> its score, the A14B runs' commits). Raise
    Refused for a missing or extra score or run, a score of another clip than
    the run on disk, or an A14B run that fails `a14b_problems`."""
    want = {p.run for p in prereg.pairs}
    errors: list[str] = []
    for base, suffix in ((scores, ".json"), (root / "out", "")):
        if base.is_dir():
            extra_arms = sorted(d.name for d in base.iterdir() if d.name not in ARMS)
            errors += [f"extra arm {base / a}" for a in extra_arms]
        for arm in ARMS:
            if (base / arm).is_dir():
                names = {p.name for p in (base / arm).iterdir()}
                expect = {w + suffix for w in want}
                errors += [f"extra {base / arm / x}" for x in sorted(names - expect)]
    out: dict[tuple[str, str, int], Scored] = {}
    commits: set[str] = set()
    for pair in prereg.pairs:
        for arm in ARMS:
            path = scores / arm / f"{pair.run}.json"
            run_dir = root / "out" / arm / pair.run
            run_json = run_dir / "run.json"
            if not path.is_file():
                errors.append(f"no {path}")
                continue
            if not run_json.is_file():
                errors.append(f"no {run_json}")
                continue
            data = rewrite_ab.read_object(path)
            run = rewrite_ab.read_object(run_json)
            if arm == FASTWAN:
                clip_sha = run.get("clip_sha256")
                if clip_sha != pair.fastwan_clip_sha256:
                    errors.append(
                        f"{run_json} is not the FastWan clip the prereg names"
                    )
            else:
                clip = run_dir / "clip.mp4"
                clip_sha = (run.get("output") or {}).get("sha256")
                on_disk = sha256(clip) if clip.is_file() else None
                problems = a14b_problems(
                    run, pair, prereg, pinned=pinned, clip_sha=on_disk
                )
                errors += [f"{run_json}: {why}" for why in problems]
                commits.add(str((run.get(BLOCK) or {}).get("commit")))
            if data.get("clip_sha256") != clip_sha:
                errors.append(f"{path} scores another clip than {run_json}")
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
        raise Refused(f"{scores} does not pair:\n  " + "\n  ".join(errors))
    return out, commits


@dataclasses.dataclass(frozen=True)
class Decision:
    verdict: str
    wins: int
    losses: int
    ties: int
    sign_p: float
    wilcoxon_p: float
    mean: float
    low: float
    high: float


def decide(by_prompt: Mapping[str, Sequence[Fraction]], rule: Rule) -> Decision:
    """The prereg's verdict on the paired differences (A14B minus FastWan),
    grouped by prompt (M4).

    BETTER needs both: the pair-level exact sign test at p < alpha with A14B
    ahead, and a 95% percentile bootstrap interval of the mean difference,
    resampling the prompts (each prompt's seeds stay together), wholly above
    0. WORSE is the mirror. Anything else is LEVEL. With equal seeds per
    prompt, the mean of the prompt means is the mean of the pairs.
    """
    diffs = [d for ds in by_prompt.values() for d in ds]
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    p = paired_stats.sign_test(wins, losses)
    _, _, wp = paired_stats.wilcoxon(diffs)
    means = [float(sum(ds, Fraction(0)) / len(ds)) for ds in by_prompt.values()]
    low, high = clip_judge_eval.bootstrap_interval(
        means, n=rule.resamples, seed=rule.seed
    )
    mean = float(sum(diffs, Fraction(0)) / len(diffs))
    if p < rule.alpha and wins > losses and low > 0:
        verdict = "A14B BETTER"
    elif p < rule.alpha and losses > wins and high < 0:
        verdict = "A14B WORSE"
    elif high < float(rule.min_effect):
        verdict = (
            f"LEVEL: a gain of +{float(rule.min_effect):.2f} or more is ruled out "
            "(the interval's upper bound is below it). FastWan stays"
        )
    else:
        verdict = (
            f"LEVEL, inconclusive: a gain of +{float(rule.min_effect):.2f} is not "
            "ruled out. FastWan stays; A14B gets no more work without a new prereg"
        )
    return Decision(
        verdict, wins, losses, len(diffs) - wins - losses, p, wp, mean, low, high
    )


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
            (
                f"{FASTWAN} seconds per clip (make_clip generate_s, #1567; another "
                f"client than {A14B}'s, so not the same measurement)"
            ),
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


def mean_of(values: Sequence[Fraction]) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def analyze(
    prereg: Prereg,
    root: pathlib.Path,
    passes: Sequence[pathlib.Path],
    *,
    prereg_path: pathlib.Path = PREREG,
    pinned: str = PREREG_SHA256,
    git: Git = default_git,
) -> list[str]:
    check_frozen(prereg_path, pinned=pinned, git=git)
    rule = Rule.of(prereg)
    if len(passes) != rule.passes:
        raise Refused(f"the prereg names {rule.passes} blind passes, not {len(passes)}")
    root = root.expanduser()
    loaded: list[dict[tuple[str, str, int], Scored]] = []
    commits: set[str] = set()
    for path in passes:
        got, seen = load_scores(prereg, root, path.expanduser(), pinned=pinned)
        loaded.append(got)
        commits |= seen
    if len(commits) != 1 or any(c.endswith("-dirty") for c in commits):
        raise Refused(
            f"the A14B runs come from {sorted(commits)}, not one clean commit"
        )
    setup = prereg.setup

    def mean(arm: str, pair: Pair, only: Sequence[int] | None) -> Fraction:
        return mean_of([p[(arm, *pair.key)].score.fraction(only) for p in loaded])

    def defects(arm: str, pair: Pair) -> Fraction:
        return mean_of([Fraction(p[(arm, *pair.key)].defects) for p in loaded])

    lines = [
        f"# {setup.version}: {A14B} against {FASTWAN}",
        "",
        f"Passes: {', '.join(str(p) for p in passes)}. A14B commit: {commits.pop()}.",
        "Each share is the mean over the passes.",
        "",
        (
            f"| prompt | seed | {FASTWAN} action | {A14B} action | difference | "
            f"{FASTWAN} all | {A14B} all | {FASTWAN} defects | {A14B} defects |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    by_prompt: dict[str, list[Fraction]] = {name: [] for name in setup.prompts}
    every: list[Fraction] = []
    defect_diffs: list[Fraction] = []
    for pair in prereg.pairs:
        acts = setup.actions[pair.prompt]
        fa, aa = mean(FASTWAN, pair, acts), mean(A14B, pair, acts)
        by_prompt[pair.prompt].append(aa - fa)
        every.append(mean(A14B, pair, None) - mean(FASTWAN, pair, None))
        fd, ad = defects(FASTWAN, pair), defects(A14B, pair)
        # Fewer defects is better: FastWan's minus A14B's, so a win is positive.
        defect_diffs.append(fd - ad)
        lines.append(
            f"| {pair.prompt} | {pair.seed} | {rewrite_ab.fmt(fa)} | "
            f"{rewrite_ab.fmt(aa)} | {float(aa - fa):+.3f} | "
            f"{rewrite_ab.fmt(mean(FASTWAN, pair, None))} | "
            f"{rewrite_ab.fmt(mean(A14B, pair, None))} | {float(fd):.1f} | "
            f"{float(ad):.1f} |"
        )
    action = [d for ds in by_prompt.values() for d in ds]
    n = len(action)
    d = decide(by_prompt, rule)
    prompt_means = {name: mean_of(ds) for name, ds in by_prompt.items()}
    up = sum(m > 0 for m in prompt_means.values())
    down = sum(m < 0 for m in prompt_means.values())
    loo = [
        float(
            mean_of([x for other, ds in by_prompt.items() if other != name for x in ds])
        )
        for name in by_prompt
    ]
    carriers = sorted(
        {name for name, ds in by_prompt.items() if any(x > 0 for x in ds)}
    )
    lines += [
        "",
        "## Primary (gated)",
        (
            f"action share: {A14B} wins {d.wins}, loses {d.losses}, ties {d.ties} of "
            f"{n} pairs; mean difference {d.mean:+.3f}"
        ),
        (
            f"pair-level sign test p = {d.sign_p:.4f} (two-sided, exact, ties "
            f"dropped); 95% bootstrap interval of the mean, prompts resampled "
            f"({rule.resamples} resamples, seed {rule.seed}): "
            f"[{d.low:+.3f}, {d.high:+.3f}]"
        ),
        f"Verdict: {d.verdict}",
        "",
        "## Reported, not gated",
        (
            f"prompt-level sign test over the {len(prompt_means)} prompt means: "
            f"{A14B} ahead on {up}, behind on {down}, p = "
            f"{paired_stats.sign_test(up, down):.4f}"
        ),
        (f"leave-one-prompt-out mean difference: {min(loo):+.3f} to {max(loo):+.3f}"),
        f"prompts with at least one {A14B} win: {len(carriers)} ({', '.join(carriers)})",
        *rewrite_ab.paired_lines("action share (Wilcoxon here)", action, n, A14B),
        *rewrite_ab.paired_lines("all items", every, n, A14B),
        *rewrite_ab.paired_lines("defects (fewer wins)", defect_diffs, n, A14B),
    ]
    for i, got in enumerate(loaded, 1):
        per_pass = [
            got[(A14B, *p.key)].score.fraction(setup.actions[p.prompt])
            - got[(FASTWAN, *p.key)].score.fraction(setup.actions[p.prompt])
            for p in prereg.pairs
        ]
        lines += rewrite_ab.paired_lines(f"pass {i} action share", per_pass, n, A14B)
    if len(loaded) == 2:
        gap, top, same, total = rewrite_ab.agreement(
            {k: v.score for k, v in loaded[0].items()},
            {k: v.score for k, v in loaded[1].items()},
        )
        lines.append(
            f"agreement, pass 1 and pass 2: per-clip fraction differs by "
            f"{rewrite_ab.fmt(gap)} on average (max {rewrite_ab.fmt(top)}); "
            f"{same} of {total} items scored the same"
        )
    lines += ["", "## Report", *report_numbers(prereg, root)]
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
    # #1590: accept --root and --source-root after the subcommand as well as
    # before it, without letting subparser defaults clobber top-level values.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--root",
        type=pathlib.Path,
        default=argparse.SUPPRESS,
        help=f"default {ROOT}",
    )
    shared.add_argument(
        "--source-root",
        type=pathlib.Path,
        default=argparse.SUPPRESS,
        help=f"the #1567 root (default {SOURCE_ROOT})",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser(
        "inputs",
        parents=[shared],
        help="print the prereg's inputs block from the #1567 files",
    )
    sub.add_parser(
        "claim",
        parents=[shared],
        help=f"take the worker's session claim ({CLAIM_WHAT})",
    )
    sub.add_parser("release", parents=[shared], help="drop the worker's session claim")
    r = sub.add_parser(
        "run", parents=[shared], help="the A14B arm: 30 clips, then frames"
    )
    r.add_argument("--server", default=DEFAULT_SERVER, help=f"default {DEFAULT_SERVER}")
    r.add_argument(
        "--dry-run",
        action="store_true",
        help="check the guards and list the 30 jobs; no request, no write",
    )
    a = sub.add_parser(
        "analyze",
        parents=[shared],
        help="the prereg's numbers from the blind passes",
    )
    a.add_argument(
        "--scores",
        type=pathlib.Path,
        nargs="+",
        required=True,
        help="the judge.py ingest --scores-root of each blind pass, in order",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logs.configure(fmt=logs.PLAIN if args.cmd in ("inputs", "analyze") else logs.FORMAT)
    try:
        if args.cmd == "inputs":
            setup = load_setup(PREREG, rewrite_ab.read_object(PREREG))
            block = collect_inputs(setup, args.source_root.expanduser())
            logger.info("%s", json.dumps(block, indent=2))
            logger.info("recipe sha256: %s", recipe_sha256())
            return 0
        if args.cmd in ("claim", "release"):
            return claim_command("acquire" if args.cmd == "claim" else "release")
        if args.cmd == "run":
            return run(
                root=args.root,
                source_root=args.source_root.expanduser(),
                server=args.server,
                dry_run=args.dry_run,
            )
        for line in analyze(load_prereg(PREREG), args.root, args.scores):
            logger.info("%s", line)
        return 0
    except (Refused, InsideRepo) as err:
        logger.error("%s", err)
        return REFUSED


if __name__ == "__main__":
    sys.exit(main())
