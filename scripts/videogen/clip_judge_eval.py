"""Measure the clip judge's best-of-3 seed pick on stored clips (#1578).

    clip_judge_eval.py --set dev  [--out DIR] [--prompt-file FILE] [--clips a b]
    clip_judge_eval.py --set test
    clip_judge_eval.py --set test --reuse FILE.jsonl --out NEW_DIR

The pre-registration is `benchmarks/videogen/clip-judge-prereg-v1.json`.

**The sets.** `dev` is #1562 (`rewrite-ab-v1.json`: 6 prompts, arms `raw`
and `rewrite`, 3 seeds, 36 clips, under `~/bench-logs/videogen/1562`).
`test` is #1567 (`rewrite-ab-v2.json`: 10 prompts, arms `rewrite-v1` and
`rewrite-v2`, 3 seeds, 60 clips, under `~/bench-logs/videogen/1567`). A
set refuses to run when it holds a clip of a set named in its
`disjoint_from` (the test set names the dev set). Each
clip is found with judge.py's own `find_run` (its clip must match the frames'
`meta.json`) and judged by clip_judge.py from the same stills and strip the
blind judges read, against the short prompt's checklist.

**The run.** One request per clip, in order, never two at once. Each result
is one line of `<out>/eval.jsonl` (ids, image sha256s, verdicts, the raw
reply, seconds), written as it lands. A rerun skips the clips already in the
file, so an interrupted run resumes; it never judges a clip twice. An
`error` (no connection, a timeout, a 5xx) writes no line and stops the run.
Only a reply that does not parse is `unknown`. The file holds one judge
prompt: a rerun with another prompt is refused. Each row records the repo
commit, `-dirty` when a tracked file changed or a running script is
untracked or changed.

**Not reproducible.** Temperature 0 and a fixed seed do not make the
server's replies repeat: a re-run of a clip can flip an item. `eval.jsonl`
is the record; a re-run is a new measurement.

**The test set runs once, with the frozen prompt.** `--set test` refuses
`--clips`, any `--out` but the default, a server or model other than the
pre-registration's, any prompt but `clip-judge-prompt-v1.json` with sha256
`clip_judge.FROZEN_SHA256`, and any run once `<out>/eval.md` exists.

**The report** (`<out>/eval.md`, with the repo commit in its header) reads
`eval.jsonl` and the two blind passes (`scores-1/`, `scores-2/`):

- Selection: per prompt-arm, the seed with the highest judge action share;
  ties go to the higher judge all-items share, then the lowest seed. An
  `unknown` clip has judge shares 0.
- G: per pass, the mean over prompt-arms of (the pick's blind action share
  minus the mean blind action share of the seeds); G is the mean of the
  passes. The bar is G >= +0.040, and in each pass the pick must be above
  the seed mean in more prompt-arms than below.
- Not gated: per-item agreement and Cohen's kappa against each pass (all
  items and action items, `unknown` clips left out), the unknown count,
  seconds per judgment, the oracle ceilings (pick on one pass, score on the
  other), and a bootstrap interval for G over prompt-arms.
- Seed-neutral (not gated): the pre-registered rule breaks a full tie by the
  lowest seed, but a seed number means nothing in make_clip. The report
  gives the expected G of a uniform pick over each final tie set (closed
  form), an "always the lowest seed" baseline, the exact chance that
  uniform random picks reach the observed G, and the judge's share of true
  items against the blind passes'.
- Sensitivity (not gated): G without the topics another set shares, the
  leave-one-prompt-out range, the top 3 prompt-arms' share of the total,
  and how often the two blind passes agree.

`--reuse FILE --out NEW_DIR` rebuilds the report from a stored
`eval.jsonl` with no request. It refuses an existing `NEW_DIR/eval.md`: a
report is a record and is never overwritten.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import pathlib
import random
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import clip_judge, judge, rewrite_ab
from videogen.common import BENCH_DIR, DEFAULT_ROOT, Refused, refuse_inside_repo

import logs

logger = logging.getLogger(__name__)

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = DEFAULT_ROOT / "1578"
PREREG = BENCH_DIR / "clip-judge-prereg-v1.json"


@dataclasses.dataclass(frozen=True)
class EvalSet:
    ab_file: pathlib.Path
    root: pathlib.Path
    out: pathlib.Path
    #: Sets whose clips this set must not hold: a clip judged while the
    #: prompt was tuned cannot also be a held-out clip (#1578: one #1567 clip
    #: is byte-identical to a #1562 clip).
    disjoint_from: tuple[EvalSet, ...] = ()


DEV = EvalSet(BENCH_DIR / "rewrite-ab-v1.json", DEFAULT_ROOT / "1562", OUT_ROOT / "dev")
SETS = {
    "dev": DEV,
    "test": EvalSet(
        BENCH_DIR / "rewrite-ab-v2.json",
        DEFAULT_ROOT / "1567",
        OUT_ROOT / "test",
        disjoint_from=(DEV,),
    ),
}
#: The scripts whose code makes a judgment: an untracked or changed copy
#: makes the recorded commit `-dirty` (the #1578 dev draft 1 ran on code
#: that was not committed yet, and `--untracked-files=no` hid it).
RUNNING = (
    REPO / "scripts" / "videogen" / "clip_judge.py",
    REPO / "scripts" / "videogen" / "clip_judge_eval.py",
)
#: The pre-registered bar for G, and the oracle ceilings #1578 quotes.
BAR = Fraction(40, 1000)
ORACLE_QUOTED = {(1, 2): 0.078, (2, 1): 0.131}
BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 1578

Key = tuple[str, str, int]  # (arm, prompt, seed)


# ---------------------------------------------------------------- metrics ----


def share(items: Sequence[bool], only: Sequence[int] | None = None) -> Fraction:
    """The share of true items; `only` holds 1-based item numbers."""
    picked = [items[n - 1] for n in only] if only is not None else list(items)
    return Fraction(sum(picked), len(picked))


def judge_shares(
    items: Sequence[bool] | None, actions: Sequence[int]
) -> tuple[Fraction, Fraction]:
    """(action share, all-items share) of one judgment; unknown is (0, 0)."""
    if items is None:
        return Fraction(0), Fraction(0)
    return share(items, actions), share(items)


def select(shares: Mapping[int, tuple[Fraction, Fraction]]) -> int:
    """The picked seed: the highest action share, then the highest all-items
    share, then the lowest seed number."""
    return min(shares, key=lambda s: (-shares[s][0], -shares[s][1], s))


def final_ties(shares: Mapping[int, tuple[Fraction, Fraction]]) -> list[int]:
    """The seeds that tie on both shares at the top: the set the lowest-seed
    rule breaks. Seed numbers carry no information in make_clip, so a
    seed-neutral selector picks uniformly from this set."""
    best = max(shares.values())
    return sorted(s for s, v in shares.items() if v == best)


@dataclasses.dataclass(frozen=True)
class PassGain:
    """One blind pass: per prompt-arm (pick minus seed mean), and the mean."""

    diffs: dict[tuple[str, str], Fraction]
    seed_mean: Fraction  # the mean over prompt-arms of the seed mean
    pick_mean: Fraction

    @property
    def gain(self) -> Fraction:
        return sum(self.diffs.values(), Fraction(0)) / len(self.diffs)

    @property
    def above(self) -> int:
        return sum(d > 0 for d in self.diffs.values())

    @property
    def below(self) -> int:
        return sum(d < 0 for d in self.diffs.values())


def pass_gain(
    picks: Mapping[tuple[str, str], int],
    blind: Mapping[Key, Fraction],
    seeds: Sequence[int],
) -> PassGain:
    """The gain of `picks` scored on one pass's action shares `blind`."""
    diffs: dict[tuple[str, str], Fraction] = {}
    seed_means: list[Fraction] = []
    pick_values: list[Fraction] = []
    for (arm, name), seed in picks.items():
        mean = sum((blind[(arm, name, s)] for s in seeds), Fraction(0)) / len(seeds)
        pick = blind[(arm, name, seed)]
        diffs[(arm, name)] = pick - mean
        seed_means.append(mean)
        pick_values.append(pick)
    n = len(diffs)
    return PassGain(
        diffs, sum(seed_means, Fraction(0)) / n, sum(pick_values, Fraction(0)) / n
    )


def expected_pass_gain(
    tie_sets: Mapping[tuple[str, str], Sequence[int]],
    blind: Mapping[Key, Fraction],
    seeds: Sequence[int],
) -> PassGain:
    """The expected gain on one pass when the pick is uniform over each
    prompt-arm's final tie set: closed form, no sampling."""
    diffs: dict[tuple[str, str], Fraction] = {}
    seed_means: list[Fraction] = []
    pick_values: list[Fraction] = []
    for (arm, name), ties in tie_sets.items():
        mean = sum((blind[(arm, name, s)] for s in seeds), Fraction(0)) / len(seeds)
        pick = sum((blind[(arm, name, s)] for s in ties), Fraction(0)) / len(ties)
        diffs[(arm, name)] = pick - mean
        seed_means.append(mean)
        pick_values.append(pick)
    n = len(diffs)
    return PassGain(
        diffs, sum(seed_means, Fraction(0)) / n, sum(pick_values, Fraction(0)) / n
    )


def random_null_p(
    prompt_arms: Sequence[tuple[str, str]],
    blind: Mapping[int, Mapping[Key, Fraction]],
    seeds: Sequence[int],
    observed: Fraction,
) -> Fraction:
    """P(G >= observed) when each prompt-arm's pick is uniform over its seeds,
    independently. Exact: the distribution of the sum is convolved one
    prompt-arm at a time (len(seeds) ** n outcomes, counted, not listed)."""
    n = len(prompt_arms)
    passes = sorted(blind)
    dist: dict[Fraction, int] = {Fraction(0): 1}
    for arm, name in prompt_arms:
        values = []
        for s in seeds:
            total = Fraction(0)
            for p in passes:
                mean = sum(
                    (blind[p][(arm, name, t)] for t in seeds), Fraction(0)
                ) / len(seeds)
                total += blind[p][(arm, name, s)] - mean
            values.append(total / len(passes) / n)
        nxt: dict[Fraction, int] = {}
        for acc, count in dist.items():
            for v in values:
                nxt[acc + v] = nxt.get(acc + v, 0) + count
        dist = nxt
    hits = sum(c for g, c in dist.items() if g >= observed)
    return Fraction(hits, len(seeds) ** n)


def kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa of two binary raters; None when chance agreement is 1."""
    n = len(pairs)
    if n == 0:
        return None
    po = Fraction(sum(a == b for a, b in pairs), n)
    p1 = Fraction(sum(a for a, _ in pairs), n)
    p2 = Fraction(sum(b for _, b in pairs), n)
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    if pe == 1:
        return None
    return float((po - pe) / (1 - pe))


def bootstrap_interval(
    values: Sequence[float], n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    """A percentile 95% interval for the mean of `values`."""
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choices(values, k=k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


# -------------------------------------------------------------------- run ----


def read_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as err:
            raise Refused(f"{path}:{n} is not JSON: {err}") from err
        if not isinstance(row, dict):
            raise Refused(f"{path}:{n} is not a JSON object")
        rows.append(row)
    return rows


def row_key(row: Mapping[str, Any]) -> Key:
    return (str(row["arm"]), str(row["prompt"]), int(row["seed"]))


def checklists(setup: rewrite_ab.Setup, ab_file: pathlib.Path) -> dict[str, list[str]]:
    ab = rewrite_ab.read_object(ab_file)
    prompts_file = ab_file.parent / str(ab["prompts"])
    return {
        name: clip_judge.load_checklist(prompts_file, name) for name in setup.prompts
    }


def set_clip_hashes(eval_set: EvalSet) -> dict[str, str]:
    """clip sha256 -> "<arm> <prompt>-s<seed>" for every run of a set that
    has a run.json."""
    setup = rewrite_ab.load_setup(eval_set.ab_file)
    out: dict[str, str] = {}
    for name, seed in setup.pairs():
        for arm in setup.arms:
            run_json = eval_set.root / "out" / arm / f"{name}-s{seed}" / "run.json"
            if run_json.is_file():
                clip = rewrite_ab.read_object(run_json).get("clip_sha256")
                if isinstance(clip, str):
                    out[clip] = f"{arm} {name}-s{seed}"
    return out


def refuse_shared_clips(eval_set: EvalSet) -> None:
    """Refuse a set that holds a clip of one of its `disjoint_from` sets."""
    if not eval_set.disjoint_from:
        return
    mine = set_clip_hashes(eval_set)
    shared = []
    for other in eval_set.disjoint_from:
        theirs = set_clip_hashes(other)
        shared += [
            f"{mine[h]} is {theirs[h]} of {other.ab_file.name}"
            for h in sorted(mine.keys() & theirs.keys())
        ]
    if shared:
        raise Refused(
            "the set holds clips of a set it must not share with:\n  "
            + "\n  ".join(shared)
        )


def now_iso() -> str:
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def run_set(
    set_name: str,
    eval_set: EvalSet,
    out: pathlib.Path,
    prompt: clip_judge.JudgePrompt,
    *,
    server: str,
    model: str,
    clips: Sequence[str] | None = None,
    deps: clip_judge.Deps | None = None,
) -> pathlib.Path:
    """Judge every clip of the set not yet in `out/eval.jsonl`. Return its path."""
    refuse_inside_repo(out)
    refuse_shared_clips(eval_set)
    commit = repo_commit()
    setup = rewrite_ab.load_setup(eval_set.ab_file)
    lists = checklists(setup, eval_set.ab_file)
    names = list(clips) if clips else list(setup.prompts)
    unknown_names = [n for n in names if n not in setup.prompts]
    if unknown_names:
        raise Refused(f"{unknown_names} are not prompts of {eval_set.ab_file.name}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eval.jsonl"
    done: set[Key] = set()
    if path.exists():
        for row in read_rows(path):
            if row.get("prompt_sha256") != prompt.sha256:
                raise Refused(
                    f"{path} holds judgments from prompt {row.get('prompt_sha256')}, "
                    f"not {prompt.sha256}; give a new --out"
                )
            done.add(row_key(row))
    for name in names:
        for arm in setup.arms:
            for seed in setup.seeds:
                key = (arm, name, seed)
                if key in done:
                    continue
                run, why = judge.find_run(eval_set.root, arm, name, seed)
                if run is None:
                    raise Refused(f"{arm} {name}-s{seed}: {why}")
                started = now_iso()
                result = clip_judge.judge(
                    run.frames,
                    lists[name],
                    prompt=prompt,
                    server=server,
                    model=model,
                    deps=deps,
                )
                if result.outcome == clip_judge.ERROR:
                    raise Refused(
                        f"{arm} {name}-s{seed}: {result.reason}; nothing written "
                        "for it, rerun to resume"
                    )
                row = {
                    "set": set_name,
                    "ab": setup.version,
                    "arm": arm,
                    "prompt": name,
                    "seed": seed,
                    "clip_sha256": run.clip_sha256,
                    "frames": str(run.frames),
                    "images": result.images,
                    "checklist_size": len(lists[name]),
                    "prompt_version": prompt.version,
                    "prompt_sha256": prompt.sha256,
                    "model": model,
                    "server": server,
                    "repo_commit": commit,
                    "started": started,
                    "outcome": result.outcome,
                    "reason": result.reason,
                    "items": list(result.items) if result.items is not None else None,
                    "why": list(result.reasons) if result.reasons is not None else None,
                    "raw": result.raw,
                    "seconds": result.seconds,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "finish_reason": result.finish_reason,
                }
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                done.add(key)
    return path


# ----------------------------------------------------------------- report ----


@dataclasses.dataclass(frozen=True)
class Report:
    text: str
    gains: dict[int, PassGain]
    g: Fraction
    passed: bool


def fmt(x: Fraction | float) -> str:
    return f"{float(x):+.3f}"


def plain(x: Fraction | float) -> str:
    return f"{float(x):.3f}"


def repo_commit(
    repo: pathlib.Path = REPO, running: Sequence[pathlib.Path] = RUNNING
) -> str:
    """HEAD, with `-dirty` when a tracked file changed or a running script is
    untracked or changed."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        tracked = git("status", "--porcelain", "--untracked-files=no")
        scripts = git(
            "status", "--porcelain", "--untracked-files=all", "--", *map(str, running)
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if tracked or scripts else "")


def oracle(
    blind: Mapping[int, Mapping[Key, Fraction]],
    blind_all: Mapping[int, Mapping[Key, Fraction]],
    prompt_arms: Sequence[tuple[str, str]],
    seeds: Sequence[int],
    pick_on: int,
    score_on: int,
) -> PassGain:
    """Pick by one pass's blind action share (same tie rule), score on another."""
    picks = {
        (arm, name): select(
            {
                s: (blind[pick_on][(arm, name, s)], blind_all[pick_on][(arm, name, s)])
                for s in seeds
            }
        )
        for arm, name in prompt_arms
    }
    return pass_gain(picks, blind[score_on], seeds)


def build_report(
    rows: Sequence[Mapping[str, Any]],
    setup: rewrite_ab.Setup,
    passes: Mapping[int, Mapping[Key, rewrite_ab.Score]],
    *,
    header: Sequence[str] = (),
    shared: Sequence[str] = (),
) -> Report:
    """The prereg metrics over the prompt-arms whose seeds are all judged.

    `shared` names the prompts whose topic is also in another set (the
    sensitivity section reports G without them)."""
    by_key = {row_key(r): r for r in rows}
    prompt_arms = [
        (arm, name)
        for name in setup.prompts
        for arm in setup.arms
        if all((arm, name, s) in by_key for s in setup.seeds)
    ]
    if not prompt_arms:
        raise Refused("no prompt-arm has all its seeds judged")
    seeds = setup.seeds
    picks: dict[tuple[str, str], int] = {}
    jshare: dict[Key, tuple[Fraction, Fraction]] = {}
    for arm, name in prompt_arms:
        for s in seeds:
            items = by_key[(arm, name, s)].get("items")
            jshare[(arm, name, s)] = judge_shares(
                [bool(x) for x in items] if items is not None else None,
                setup.actions[name],
            )
        picks[(arm, name)] = select({s: jshare[(arm, name, s)] for s in seeds})
    blind = {
        p: {k: v.fraction(setup.actions[k[1]]) for k, v in sc.items()}
        for p, sc in passes.items()
    }
    blind_all = {
        p: {k: v.fraction() for k, v in sc.items()} for p, sc in passes.items()
    }
    gains = {p: pass_gain(picks, blind[p], seeds) for p in sorted(passes)}
    g = sum((pg.gain for pg in gains.values()), Fraction(0)) / len(gains)
    secondary = all(pg.above > pg.below for pg in gains.values())
    full = len(prompt_arms) == len(setup.prompts) * len(setup.arms)
    passed = full and g >= BAR and secondary

    judged = [by_key[(a, n, s)] for a, n in prompt_arms for s in seeds]
    unknown = [r for r in judged if r.get("outcome") != clip_judge.OK]
    seconds = [float(r["seconds"]) for r in judged if r.get("seconds") is not None]

    lines = [f"# Clip judge eval ({setup.version}, #1578)", "", *header, ""]
    lines += [
        (
            f"Prompt-arms with all {len(seeds)} seeds judged: {len(prompt_arms)} "
            f"of {len(setup.prompts) * len(setup.arms)}. Clips judged: {len(judged)}."
        ),
        "",
        "## Primary: G (bar G >= +0.040)",
        "",
        "| pass | seed mean | judge pick | G | pick above / below / equal the mean |",
        "|---|---|---|---|---|",
    ]
    for p, pg in gains.items():
        equal = len(pg.diffs) - pg.above - pg.below
        lines.append(
            f"| {p} | {plain(pg.seed_mean)} | {plain(pg.pick_mean)} | "
            f"{fmt(pg.gain)} | {pg.above} / {pg.below} / {equal} |"
        )
    per_arm = [
        float(sum((gains[p].diffs[pa] for p in gains), Fraction(0)) / len(gains))
        for pa in prompt_arms
    ]
    lo, hi = bootstrap_interval(per_arm)
    lines += [
        "",
        (
            f"**G (mean of the passes) = {fmt(g)}** (bootstrap 95% interval over "
            f"prompt-arms, not gated: {lo:+.3f} to {hi:+.3f})."
        ),
        f"Secondary (above > below in every pass): {'holds' if secondary else 'fails'}.",
        "",
        f"**Prereg result: {'PASS' if passed else 'FAIL'}**"
        + ("" if full else " (not every prompt-arm is judged, so not a result)"),
        "",
        *seed_neutral_lines(
            prompt_arms, seeds, jshare, picks, gains, g, blind, judged, passes
        ),
        *sensitivity_lines(prompt_arms, gains, shared, passes),
        "## Per prompt-arm",
        "",
        "| prompt | arm | judge action share s1/s2/s3 | pick | "
        + " | ".join(f"pass {p}: blind action s1/s2/s3, pick - mean" for p in gains)
        + " |",
        "|---|---|---|---|" + "---|" * len(gains),
    ]
    for arm, name in prompt_arms:
        js = "/".join(
            "?"
            if by_key[(arm, name, s)].get("outcome") != clip_judge.OK
            else plain(jshare[(arm, name, s)][0])
            for s in seeds
        )
        cells = [
            "/".join(plain(blind[p][(arm, name, s)]) for s in seeds)
            + f", {fmt(gains[p].diffs[(arm, name)])}"
            for p in gains
        ]
        lines.append(
            f"| {name} | {arm} | {js} | s{picks[(arm, name)]} | "
            + " | ".join(cells)
            + " |"
        )

    lines += [
        "",
        "## Agreement with the blind passes (not gated)",
        "",
        "Unknown clips are left out.",
        "",
        "| pass | items | all items: agree | kappa | action items: agree | kappa |",
        "|---|---|---|---|---|---|",
    ]
    for p, scores in sorted(passes.items()):
        all_pairs: list[tuple[bool, bool]] = []
        act_pairs: list[tuple[bool, bool]] = []
        for r in judged:
            items = r.get("items")
            if r.get("outcome") != clip_judge.OK or items is None:
                continue
            key = row_key(r)
            truth = scores[key].items
            for n, verdict in enumerate(items, 1):
                pair = (bool(verdict), truth[n])
                all_pairs.append(pair)
                if n in setup.actions[key[1]]:
                    act_pairs.append(pair)

        def agree(pairs: Sequence[tuple[bool, bool]]) -> str:
            same = sum(a == b for a, b in pairs)
            return f"{same}/{len(pairs)} ({same / len(pairs):.3f})" if pairs else "-"

        def kap(pairs: Sequence[tuple[bool, bool]]) -> str:
            k = kappa(pairs)
            return "-" if k is None else f"{k:.3f}"

        lines.append(
            f"| {p} | {len(all_pairs)} | {agree(all_pairs)} | {kap(all_pairs)} | "
            f"{agree(act_pairs)} | {kap(act_pairs)} |"
        )
    yes = sum(bool(x) for r in judged if r.get("items") is not None for x in r["items"])
    total = sum(len(r["items"]) for r in judged if r.get("items") is not None)
    lines += [
        "",
        f"The judge marked {yes} of {total} items true.",
        "",
        "## Unknowns and timing (not gated)",
        "",
        f"Unknown: {len(unknown)} of {len(judged)} clips.",
    ]
    for r in unknown:
        lines.append(
            f"- {r['arm']} {r['prompt']}-s{r['seed']}: {str(r.get('reason'))[:200]}"
        )
    if seconds:
        lines.append(
            f"Seconds per judgment: median {statistics.median(seconds):.1f}, "
            f"max {max(seconds):.1f}, total {sum(seconds):.0f} ({len(seconds)} requests)."
        )
    lines += [
        "",
        "## Oracle ceilings (not gated)",
        "",
        (
            "The blind judge picks on one pass (same tie rule); the pick is "
            "scored on the other."
        ),
        "",
        "| pick on | score on | seed mean | pick | gain | above / below | #1578 quoted |",
        "|---|---|---|---|---|---|---|",
    ]
    if len(passes) == 2:
        for i, j in ((1, 2), (2, 1)):
            og = oracle(blind, blind_all, prompt_arms, seeds, i, j)
            # The quoted ceilings are #1567's (rewrite-ab-v2) numbers.
            test_set = setup.version == "rewrite-ab-v2" and full
            quoted = ORACLE_QUOTED.get((i, j)) if test_set else None
            q = f"{quoted:+.3f}" if quoted is not None else "-"
            lines.append(
                f"| {i} | {j} | {plain(og.seed_mean)} | {plain(og.pick_mean)} | "
                f"{fmt(og.gain)} | {og.above} / {og.below} | {q} |"
            )
    return Report("\n".join(lines) + "\n", gains, g, passed)


def mean_of(gains: Sequence[PassGain]) -> Fraction:
    return sum((pg.gain for pg in gains), Fraction(0)) / len(gains)


def seed_neutral_lines(
    prompt_arms: Sequence[tuple[str, str]],
    seeds: Sequence[int],
    jshare: Mapping[Key, tuple[Fraction, Fraction]],
    picks: Mapping[tuple[str, str], int],
    gains: Mapping[int, PassGain],
    g: Fraction,
    blind: Mapping[int, Mapping[Key, Fraction]],
    judged: Sequence[Mapping[str, Any]],
    passes: Mapping[int, Mapping[Key, rewrite_ab.Score]],
) -> list[str]:
    """The pre-registered rule breaks a full tie by the lowest seed number.
    In make_clip a seed number carries no information, so this section gives
    the expected G of a uniform pick over each final tie set, an "always the
    lowest seed" baseline, and the chance that uniform random picks reach the
    observed G. Not gated."""
    by_arm = {pa: {s: jshare[(*pa, s)] for s in seeds} for pa in prompt_arms}
    action_tied = [
        pa
        for pa in prompt_arms
        if sum(
            v[0] == max(x[0] for x in by_arm[pa].values()) for v in by_arm[pa].values()
        )
        > 1
    ]
    ties = {pa: final_ties(by_arm[pa]) for pa in prompt_arms}
    to_rule = [pa for pa in action_tied if len(ties[pa]) > 1]
    lowest = min(seeds)
    to_lowest = [pa for pa in to_rule if picks[pa] == lowest]
    passes_sorted = sorted(gains)
    neutral = {p: expected_pass_gain(ties, blind[p], seeds) for p in passes_sorted}
    always = {
        p: pass_gain({pa: lowest for pa in prompt_arms}, blind[p], seeds)
        for p in passes_sorted
    }
    neutral_arm = [
        float(
            sum((neutral[p].diffs[pa] for p in passes_sorted), Fraction(0))
            / len(passes_sorted)
        )
        for pa in prompt_arms
    ]
    lo, hi = bootstrap_interval(neutral_arm)
    null_p = random_null_p(prompt_arms, blind, seeds, g)

    def row(label: str, per_pass: Mapping[int, PassGain]) -> str:
        cells = " | ".join(fmt(per_pass[p].gain) for p in passes_sorted)
        return f"| {label} | {cells} | {fmt(mean_of(list(per_pass.values())))} |"

    ok = [r for r in judged if r.get("outcome") == clip_judge.OK and r.get("items")]
    judge_true = sum(bool(x) for r in ok for x in r["items"])
    items = sum(len(r["items"]) for r in ok)
    blind_true = {
        p: sum(
            passes[p][row_key(r)].items[n]
            for r in ok
            for n in range(1, len(r["items"]) + 1)
        )
        for p in passes_sorted
    }
    lenient = (
        ", ".join(
            f"pass {p} {blind_true[p]}/{items} ({blind_true[p] / items:.3f})"
            for p in passes_sorted
        )
        if items
        else "-"
    )
    return [
        "## Seed-neutral selection (not gated)",
        "",
        (
            f"Ties: {len(action_tied)} of {len(prompt_arms)} prompt-arms tie on "
            f"judge action share; the all-items share breaks "
            f"{len(action_tied) - len(to_rule)}; {len(to_rule)} fall to the "
            f"lowest-seed rule ({len(to_lowest)} of them to s{lowest})."
        ),
        (
            f"Judge leniency: the judge marked {judge_true}/{items} items true "
            f"({judge_true / items:.3f}); the blind passes, on the same items: "
            f"{lenient}."
            if items
            else "Judge leniency: no judged items."
        ),
        "",
        "| selector | " + " | ".join(f"pass {p}" for p in passes_sorted) + " | mean |",
        "|---|" + "---|" * len(passes_sorted) + "---|",
        row("pre-registered rule (ties to the lowest seed)", gains),
        row("seed-neutral: uniform over the final ties (expected)", neutral),
        row(f"always s{lowest}", always),
        "",
        (
            f"Seed-neutral G, exact: {float(mean_of(list(neutral.values()))):+.4f}; "
            f"bootstrap 95% interval over prompt-arms {lo:+.3f} to {hi:+.3f}."
        ),
        (
            f"Random-pick null: with a uniform random seed per prompt-arm, "
            f"P(G >= {float(g):+.4f}) = {float(null_p):.4f} "
            f"({null_p.numerator}/{null_p.denominator}, exact)."
        ),
        "",
    ]


def sensitivity_lines(
    prompt_arms: Sequence[tuple[str, str]],
    gains: Mapping[int, PassGain],
    shared: Sequence[str],
    passes: Mapping[int, Mapping[Key, rewrite_ab.Score]],
) -> list[str]:
    """How much G rests on a few prompt-arms and on the shared topics."""
    passes_sorted = sorted(gains)

    def g_over(arms: Sequence[tuple[str, str]]) -> tuple[list[Fraction], Fraction]:
        per = [
            sum((gains[p].diffs[pa] for pa in arms), Fraction(0)) / len(arms)
            for p in passes_sorted
        ]
        return per, sum(per, Fraction(0)) / len(per)

    lines = ["## Sensitivity (not gated)", ""]
    kept = [pa for pa in prompt_arms if pa[1] not in shared]
    present = sorted({pa[1] for pa in prompt_arms} & set(shared))
    if present and kept:
        per, mean = g_over(kept)
        lines.append(
            f"- Without the topics shared with another set ({', '.join(present)}; "
            f"{len(kept)} prompt-arms): G "
            + " / ".join(fmt(x) for x in per)
            + f", mean {fmt(mean)}."
        )
    names = sorted({pa[1] for pa in prompt_arms})
    if len(names) > 1:
        loo = [g_over([pa for pa in prompt_arms if pa[1] != n])[1] for n in names]
        lines.append(
            f"- Leave one prompt out: G from {fmt(min(loo))} to {fmt(max(loo))}."
        )
    contrib = sorted(
        (
            sum((gains[p].diffs[pa] for p in passes_sorted), Fraction(0))
            / len(passes_sorted)
            for pa in prompt_arms
        ),
        reverse=True,
    )
    total = sum(contrib, Fraction(0))
    lines.append(
        f"- The top 3 prompt-arms give {plain(sum(contrib[:3], Fraction(0)))} of "
        f"the {plain(total)} total (per-arm gain, mean of the passes, summed)."
    )
    if len(passes) == 2:
        a, b = (passes[p] for p in sorted(passes))
        same = sum(a[k].items[n] == b[k].items[n] for k in a for n in a[k].items)
        size = sum(len(a[k].items) for k in a)
        lines.append(
            f"- The two blind passes agree on {same}/{size} items "
            f"({same / size:.3f}), so they are not two independent replications."
        )
    return [*lines, ""]


def shared_prompts(eval_set: EvalSet) -> list[str]:
    """This set's prompt names that another set in SETS also holds."""
    mine = set(rewrite_ab.load_setup(eval_set.ab_file).prompts)
    others: set[str] = set()
    for other in SETS.values():
        if other.ab_file != eval_set.ab_file and other.ab_file.is_file():
            others |= set(rewrite_ab.load_setup(other.ab_file).prompts)
    return sorted(mine & others)


def report_file(
    eval_path: pathlib.Path,
    eval_set: EvalSet,
    out_md: pathlib.Path,
    *,
    overwrite: bool = False,
) -> Report:
    """Write the report for `eval_path` to `out_md`. Without `overwrite`,
    refuse an existing `out_md`: a report already made is a record, not a
    cache. Only a dev run, which may resume, rewrites its own report; the
    test set's guard refuses a run once its report exists."""
    if out_md.exists() and not overwrite:
        raise Refused(f"{out_md} exists; give a new --out directory")
    rows = read_rows(eval_path)
    setup = rewrite_ab.load_setup(eval_set.ab_file)
    passes = {
        p: rewrite_ab.load_pass(setup, eval_set.root, eval_set.root / f"scores-{p}")
        for p in (1, 2)
    }
    shas = sorted({str(r.get("prompt_sha256")) for r in rows})
    starts = sorted(str(r.get("started")) for r in rows)
    commits = sorted({str(r.get("repo_commit", "not recorded")) for r in rows})
    header = [
        f"- Repo commit (this report): `{repo_commit()}`",
        f"- Repo commit (the judgments): {', '.join(commits)}",
        f"- Made: {now_iso()}",
        f"- eval.jsonl: `{eval_path}` ({len(rows)} rows)",
        f"- Judge prompt sha256: {', '.join(shas)}",
        f"- Model: {', '.join(sorted({str(r.get('model')) for r in rows}))}",
        f"- First request: {starts[0] if starts else '-'}",
        f"- Pre-registration: `{PREREG.relative_to(REPO)}`",
    ]
    report = build_report(
        rows, setup, passes, header=header, shared=shared_prompts(eval_set)
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report.text, encoding="utf-8")
    return report


def base_url(server: str) -> str:
    """A server URL without a trailing slash or `/v1`."""
    server = server.rstrip("/")
    return server.removesuffix("/v1")


def check_test_run(
    eval_set: EvalSet,
    out: pathlib.Path,
    prompt_file: pathlib.Path,
    prompt: clip_judge.JudgePrompt,
    *,
    server: str,
    model: str,
    clips: Sequence[str] | None,
) -> None:
    """Refuse a test-set run that is not the pre-registered one: a prompt
    subset, another output directory, another server or model, any prompt but
    the frozen file, or a run whose report already exists (the test set runs
    once)."""
    prereg = rewrite_ab.read_object(PREREG)["judge"]
    if clips:
        raise Refused("--clips is for the dev set only")
    if out != eval_set.out.resolve():
        raise Refused(f"the test set writes only to {eval_set.out}")
    if base_url(server) != base_url(str(prereg["server"])):
        raise Refused(f"the test set runs only on {prereg['server']}, not {server}")
    if model != prereg["model"]:
        raise Refused(f"the test set runs only with {prereg['model']}, not {model}")
    if (
        clip_judge.FROZEN_SHA256 is None
        or prompt.sha256 != clip_judge.FROZEN_SHA256
        or prompt_file.resolve() != clip_judge.PROMPT_FILE.resolve()
    ):
        raise Refused(
            "the test set runs only with the frozen prompt "
            f"{clip_judge.PROMPT_FILE.name} (sha256 {clip_judge.FROZEN_SHA256})"
        )
    if (out / "eval.md").exists():
        raise Refused(
            f"{out / 'eval.md'} exists: the test set has run; "
            "rebuild the report with --reuse into a new --out"
        )


def main(argv: list[str] | None = None) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--set", choices=sorted(SETS), required=True)
    p.add_argument(
        "--out",
        type=pathlib.Path,
        help="default ~/bench-logs/.../1578/<set>; required, and new, with --reuse",
    )
    p.add_argument("--prompt-file", type=pathlib.Path, default=clip_judge.PROMPT_FILE)
    p.add_argument("--clips", nargs="+", help="dev only: judge these prompts only")
    p.add_argument("--server", default=clip_judge.DEFAULT_SERVER)
    p.add_argument("--model", default=clip_judge.DEFAULT_MODEL)
    p.add_argument("--reuse", type=pathlib.Path, help="report from this eval.jsonl")
    args = p.parse_args(argv)
    eval_set = SETS[args.set]
    try:
        if args.reuse:
            if args.out is None:
                raise Refused("--reuse needs --out, a directory for the new report")
            eval_path = args.reuse.expanduser().resolve()
            out = args.out.expanduser().resolve()
            refuse_inside_repo(out)
        else:
            out = (args.out or eval_set.out).expanduser().resolve()
            prompt = clip_judge.load_prompt(args.prompt_file)
            if args.set == "test":
                check_test_run(
                    eval_set,
                    out,
                    args.prompt_file,
                    prompt,
                    server=args.server,
                    model=args.model,
                    clips=args.clips,
                )
            eval_path = run_set(
                args.set,
                eval_set,
                out,
                prompt,
                server=args.server,
                model=args.model,
                clips=args.clips,
            )
        report = report_file(
            eval_path, eval_set, out / "eval.md", overwrite=not args.reuse
        )
    except Refused as err:
        logger.error("%s", err)
        return 2
    logger.info(
        "G = %+.3f (%s); report %s",
        float(report.g),
        "PASS" if report.passed else "FAIL",
        out / "eval.md",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
