"""Measure the clip judge's best-of-3 seed pick on stored clips (#1578).

    clip_judge_eval.py --set dev  [--out DIR] [--prompt-file FILE] [--clips a b]
    clip_judge_eval.py --set test
    clip_judge_eval.py --set test --reuse ~/bench-logs/videogen/1578/test/eval.jsonl

The pre-registration is `benchmarks/videogen/clip-judge-prereg-v1.json`.

**The sets.** `dev` is #1562 (`rewrite-ab-v1.json`: 6 prompts, arms `raw`
and `rewrite`, 3 seeds, 36 clips, under `~/bench-logs/videogen/1562`).
`test` is #1567 (`rewrite-ab-v2.json`: 10 prompts, arms `rewrite-v1` and
`rewrite-v2`, 3 seeds, 60 clips, under `~/bench-logs/videogen/1567`). Each
clip is found with judge.py's own `find_run` (its clip must match the frames'
`meta.json`) and judged by clip_judge.py from the same stills and strip the
blind judges read, against the short prompt's checklist.

**The run.** One request per clip, in order, never two at once. Each result
is one line of `<out>/eval.jsonl` (ids, image sha256s, verdicts, the raw
reply, seconds), written as it lands. A rerun skips the clips already in the
file, so an interrupted run resumes; it never judges a clip twice. An
`error` (no connection) writes no line and stops the run. The file holds one
judge prompt: a rerun with another prompt is refused.

**The test set runs once, with the frozen prompt.** `--set test` refuses any
prompt but `clip-judge-prompt-v1.json` with sha256 `clip_judge.FROZEN_SHA256`,
and any `--out` but the default, so the result lands in one known place.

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

`--reuse FILE` rebuilds the report from a stored `eval.jsonl` with no
request.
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


SETS = {
    "dev": EvalSet(
        BENCH_DIR / "rewrite-ab-v1.json", DEFAULT_ROOT / "1562", OUT_ROOT / "dev"
    ),
    "test": EvalSet(
        BENCH_DIR / "rewrite-ab-v2.json", DEFAULT_ROOT / "1567", OUT_ROOT / "test"
    ),
}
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


def repo_commit() -> str:
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("-dirty" if dirty else "")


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
) -> Report:
    """The prereg metrics over the prompt-arms whose seeds are all judged."""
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


def report_file(
    eval_path: pathlib.Path, eval_set: EvalSet, out_md: pathlib.Path
) -> Report:
    rows = read_rows(eval_path)
    setup = rewrite_ab.load_setup(eval_set.ab_file)
    passes = {
        p: rewrite_ab.load_pass(setup, eval_set.root, eval_set.root / f"scores-{p}")
        for p in (1, 2)
    }
    shas = sorted({str(r.get("prompt_sha256")) for r in rows})
    starts = sorted(str(r.get("started")) for r in rows)
    header = [
        f"- Repo commit: `{repo_commit()}`",
        f"- Made: {now_iso()}",
        f"- eval.jsonl: `{eval_path}` ({len(rows)} rows)",
        f"- Judge prompt sha256: {', '.join(shas)}",
        f"- Model: {', '.join(sorted({str(r.get('model')) for r in rows}))}",
        f"- First request: {starts[0] if starts else '-'}",
        f"- Pre-registration: `{PREREG.relative_to(REPO)}`",
    ]
    report = build_report(rows, setup, passes, header=header)
    out_md.write_text(report.text, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--set", choices=sorted(SETS), required=True)
    p.add_argument(
        "--out", type=pathlib.Path, help="default ~/bench-logs/.../1578/<set>"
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
            eval_path = args.reuse.expanduser().resolve()
            out = eval_path.parent
        else:
            out = (args.out or eval_set.out).expanduser().resolve()
            prompt = clip_judge.load_prompt(args.prompt_file)
            if args.set == "test":
                if args.clips:
                    raise Refused("--clips is for the dev set only")
                if out != eval_set.out.resolve():
                    raise Refused(f"the test set writes only to {eval_set.out}")
                if (
                    clip_judge.FROZEN_SHA256 is None
                    or prompt.sha256 != clip_judge.FROZEN_SHA256
                    or args.prompt_file.resolve() != clip_judge.PROMPT_FILE.resolve()
                ):
                    raise Refused(
                        "the test set runs only with the frozen prompt "
                        f"{clip_judge.PROMPT_FILE.name} "
                        f"(sha256 {clip_judge.FROZEN_SHA256})"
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
        report = report_file(eval_path, eval_set, out / "eval.md")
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
