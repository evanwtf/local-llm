"""Measure the rewrite checks on the 78 stored, labeled rewrites (#1576).

    rewrite_check_eval.py                       # both checks; the llm one asks the server
    rewrite_check_eval.py --checks heuristic    # no server
    rewrite_check_eval.py --reuse-llm ~/bench-logs/videogen/1576/eval.jsonl

It reads the hand labels (`benchmarks/videogen/rewrite-check-labels-v1.json`),
the stored rewrites of #1567 and #1562 (`rewrites.json` under each root), and
the blind scores of the clip made from each rewrite (`scores-1/`,
`scores-2/`). It refuses a label whose rewrite sha256 or quote does not
match the stored text.

For each check it reports:
- **Against the labels** (any of categories a-d is a failure): the
  confusion table, precision and recall with Wilson 95% intervals, and
  F1. `unknown` counts as a flag (an unread check proves nothing); the
  table gives the unknown count too.
- **Ablation** (`--ablate`): the heuristic with each list removed or cut,
  to show where its true positives come from. No server.
- **Within each prompt**: the action share of the clips of labeled
  failures minus that of the passes, and the posture item of the #1562
  penguin, which the rubric cannot see.
- **Cost**: seconds per check (the LLM's round trip; the heuristic's CPU).
- **Against the blind scores**: per pass, the mean action-item score
  (the share of the prompt's `action_items` the judge marked true) of the
  clips whose rewrite the check flagged, and of those it passed. The labels
  get the same row, as a reference.

The report goes to `<out>/eval.md` and one JSON line per rewrite to
`<out>/eval.jsonl` (default `~/bench-logs/videogen/1576/`). It refuses an
output inside a git work tree, and an existing report unless
`--overwrite`. `--reuse-llm` reads the llm verdicts of an earlier
eval.jsonl instead of asking the server again.

Exit codes: 0 done, 2 refused.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import pathlib
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import extend_prompt, generate, make_clip, rewrite_check
from videogen.common import (
    BENCH_DIR,
    DEFAULT_ROOT,
    InsideRepo,
    Refused,
    refuse_inside_repo,
)

import logs

logger = logging.getLogger(__name__)

LABELS_FILE = BENCH_DIR / "rewrite-check-labels-v1.json"
PROMPTS = {
    "1567": BENCH_DIR / "prompts" / "meme-v2.json",
    "1562": BENCH_DIR / "prompts" / "meme-v1.json",
}
ROOTS = {"1567": DEFAULT_ROOT / "1567", "1562": DEFAULT_ROOT / "1562"}
OUT_DIR = DEFAULT_ROOT / "1576"
PASSES = (1, 2)


@dataclasses.dataclass(frozen=True)
class Case:
    """One labeled rewrite."""

    set: str
    arm: str
    prompt: str
    seed: int
    short: str
    rewrite: str
    fail: bool
    categories: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.set}/{self.arm}/{self.prompt}-s{self.seed}"


def stored_rewrite(data: Mapping[str, Any], arm: str, prompt: str, seed: int) -> Any:
    """The stored rewrite entry: schema 3 has arms, schema 2 one arm."""
    if data.get("schema") == 3:
        return data["arms"][arm]["rewrites"][prompt][str(seed)]
    if data.get("schema") == 2:
        return data["rewrites"][prompt][str(seed)]
    raise Refused(f"rewrites.json schema {data.get('schema')!r} is not 2 or 3")


def load_cases(
    labels_file: pathlib.Path, roots: Mapping[str, pathlib.Path]
) -> list[Case]:
    """Each label joined to its stored rewrite. Raise Refused when a label's
    sha256 or quote does not match the stored text, or a rewrite is missing."""
    labels = json.loads(labels_file.read_text(encoding="utf-8"))
    stores: dict[str, Any] = {}
    cases: list[Case] = []
    for label in labels["labels"]:
        s = str(label["set"])
        if s not in stores:
            stores[s] = json.loads((roots[s] / "rewrites.json").read_text("utf-8"))
        try:
            entry = stored_rewrite(
                stores[s], label["arm"], label["prompt"], int(label["seed"])
            )
        except KeyError as err:
            raise Refused(f"no stored rewrite for label {label}: {err}") from err
        text = str(entry["rewrite"])
        key = f"{s}/{label['arm']}/{label['prompt']}-s{label['seed']}"
        if hashlib.sha256(text.encode()).hexdigest() != label["rewrite_sha256"]:
            raise Refused(f"{key}: the stored rewrite is not the labeled text")
        if label["quote"] not in text:
            raise Refused(f"{key}: the quote is not in the rewrite")
        if bool(label["fail"]) != bool(label["categories"]):
            raise Refused(f"{key}: fail and categories disagree")
        cases.append(
            Case(
                s,
                str(label["arm"]),
                str(label["prompt"]),
                int(label["seed"]),
                str(entry["original"]),
                text,
                bool(label["fail"]),
                tuple(label["categories"]),
            )
        )
    return cases


def action_items(prompts_file: pathlib.Path) -> dict[str, list[int]]:
    data = json.loads(prompts_file.read_text(encoding="utf-8"))
    return {str(c["name"]): [int(n) for n in c["action_items"]] for c in data["clips"]}


def action_score(score: Mapping[str, Any], items: Sequence[int]) -> float:
    """The share of `items` (1-based checklist numbers) the judge marked true."""
    truth = {int(i["n"]): bool(i["true"]) for i in score["items"]}
    return sum(truth[n] for n in items) / len(items)


@dataclasses.dataclass(frozen=True)
class Scores:
    """The blind scores of the clips made from the labeled rewrites."""

    #: {case key: {pass: action-item share}}
    action: dict[str, dict[int, float]]
    #: {case key: {pass: {checklist number: true}}}
    items: dict[str, dict[int, dict[int, bool]]]
    #: The score files that were not on disk, as paths.
    missing: list[str]


def load_scores(cases: Sequence[Case], roots: Mapping[str, pathlib.Path]) -> Scores:
    """The scores of each case's clip in each pass. A missing file is
    listed in `missing` (the report counts it), never skipped silently."""
    items = {s: action_items(p) for s, p in PROMPTS.items()}
    action: dict[str, dict[int, float]] = {}
    truths: dict[str, dict[int, dict[int, bool]]] = {}
    missing: list[str] = []
    for case in cases:
        per: dict[int, float] = {}
        per_items: dict[int, dict[int, bool]] = {}
        for n in PASSES:
            path = (
                roots[case.set]
                / f"scores-{n}"
                / case.arm
                / f"{case.prompt}-s{case.seed}.json"
            )
            if not path.is_file():
                missing.append(str(path))
                continue
            score = json.loads(path.read_text(encoding="utf-8"))
            per[n] = action_score(score, items[case.set][case.prompt])
            per_items[n] = {int(i["n"]): bool(i["true"]) for i in score["items"]}
        action[case.key] = per
        truths[case.key] = per_items
    if missing:
        logger.warning("%d score files are missing", len(missing))
    return Scores(action, truths, missing)


# --- the math --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Confusion:
    """Flagged against labeled failures. An `unknown` verdict is a flag."""

    tp: int
    fp: int
    fn: int
    tn: int
    unknown: int

    @property
    def precision(self) -> float | None:
        flagged = self.tp + self.fp
        return self.tp / flagged if flagged else None

    @property
    def recall(self) -> float | None:
        failures = self.tp + self.fn
        return self.tp / failures if failures else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or p + r == 0:
            return None
        return 2 * p * r / (p + r)


def flagged(status: str) -> bool:
    """A fail or an unknown is a flag: an unread check proves nothing."""
    return status in (rewrite_check.FAIL, rewrite_check.UNKNOWN)


def confusion(statuses: Sequence[str], truth: Sequence[bool]) -> Confusion:
    if len(statuses) != len(truth):
        raise ValueError("statuses and labels differ in length")
    tp = fp = fn = tn = 0
    for status, fail in zip(statuses, truth, strict=True):
        f = flagged(status)
        if f and fail:
            tp += 1
        elif f:
            fp += 1
        elif fail:
            fn += 1
        else:
            tn += 1
    unknown = sum(s == rewrite_check.UNKNOWN for s in statuses)
    return Confusion(tp, fp, fn, tn, unknown)


@dataclasses.dataclass(frozen=True)
class Split:
    """Mean action-item scores of flagged and passed rewrites, in one pass."""

    flagged_n: int
    flagged_mean: float | None
    passed_n: int
    passed_mean: float | None


def mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def split_scores(flags: Sequence[bool], scores: Sequence[float | None]) -> Split:
    """Split the scores by flag; a missing score is left out."""
    yes = [s for f, s in zip(flags, scores, strict=True) if f and s is not None]
    no = [s for f, s in zip(flags, scores, strict=True) if not f and s is not None]
    return Split(len(yes), mean(yes), len(no), mean(no))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """The Wilson score interval of k successes in n (95% for z = 1.96)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


#: The words of TYPE_CONFLICTS that the rubric itself names as examples
#: (category d). They are cut together in one ablation.
RUBRIC_TYPE_WORDS = frozenset(
    ("cart", "double-bladed", "double bladed", "oar", "oars", "spatula")
)


def ablations() -> list[tuple[str, rewrite_check.Lists]]:
    """The heuristic with one part removed or cut, to show where its true
    positives come from (#1576 review). The module's lists stay as they are."""
    cut_types = {
        obj: tuple(w for w in words if w not in RUBRIC_TYPE_WORDS)
        for obj, words in rewrite_check.TYPE_CONFLICTS.items()
    }
    no_sled = {k: v for k, v in rewrite_check.POSTURE_CONFLICTS.items() if k != "sled"}
    return [
        ("full", rewrite_check.Lists()),
        ("word check only", rewrite_check.Lists(posture={}, types={})),
        ("without TYPE_CONFLICTS", rewrite_check.Lists(types={})),
        (
            "without cart, double-bladed, oar and spatula",
            rewrite_check.Lists(types=cut_types),
        ),
        (
            "and without the sled posture entry",
            rewrite_check.Lists(types=cut_types, posture=no_sled),
        ),
        ("without SYNONYMS", rewrite_check.Lists(synonyms={})),
    ]


def prompt_deltas(
    cases: Sequence[Case], action: Mapping[str, Mapping[int, float]]
) -> list[tuple[str, int, int, float]]:
    """Per prompt with labeled failures and passes: (prompt, fail clips,
    pass clips, mean action share of the fail clips minus that of the pass
    clips). Both passes are pooled; each set's prompt is its own group."""
    groups: dict[str, tuple[list[float], list[float]]] = {}
    for case in cases:
        fail, ok = groups.setdefault(f"{case.set}/{case.prompt}", ([], []))
        (fail if case.fail else ok).extend(action[case.key].values())
    out = []
    for name, (fail, ok) in groups.items():
        if fail and ok:
            out.append(
                (
                    name,
                    len(fail),
                    len(ok),
                    statistics.fmean(fail) - statistics.fmean(ok),
                )
            )
    return sorted(out, key=lambda r: -r[3])


#: Checklist items about a posture, read on their own in the report: the
#: 1562 penguin's item 4 (it sits or lies on the sled) is not one of
#: meme-v1's action items, so the action share does not show it.
POSTURE_ITEMS = {("1562", "penguin-sled"): 4}


def duplicate_texts(cases: Sequence[Case]) -> list[list[str]]:
    """Case keys whose rewrite text is the same, in groups of two or more."""
    by: dict[str, list[str]] = {}
    for case in cases:
        by.setdefault(hashlib.sha256(case.rewrite.encode()).hexdigest(), []).append(
            case.key
        )
    return [[sha[:8], *keys] for sha, keys in sorted(by.items()) if len(keys) > 1]


def repo_commit(repo: pathlib.Path = make_clip.REPO) -> str:
    """HEAD of the checkout that ran the eval, with -dirty when it differs."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as err:
        return f"unknown ({err})"
    return head + ("-dirty" if dirty else "")


# --- the run ---------------------------------------------------------------


def fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def reused_llm(path: pathlib.Path) -> dict[str, rewrite_check.Verdict]:
    """The llm verdicts of an earlier eval.jsonl, by case key. Raise Refused
    for a file that is not readable or a row without the verdict's fields."""
    out: dict[str, rewrite_check.Verdict] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as err:
        raise Refused(f"{path} is not readable: {err}") from err
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            v = row["llm"]
            if v is None:
                continue
            out[row["key"]] = rewrite_check.Verdict(
                v["check"],
                v["status"],
                tuple(rewrite_check.Miss(**m) for m in v["misses"]),
                v["error"],
                v["seconds"],
                v["raw"],
            )
        except (ValueError, KeyError, TypeError) as err:
            raise Refused(f"{path}:{n} is not an eval.jsonl row: {err!r}") from err
    return out


def run_checks(
    cases: Sequence[Case],
    checks: Sequence[str],
    settings: rewrite_check.LlmSettings | None,
    *,
    reuse: Mapping[str, rewrite_check.Verdict] | None = None,
    post: extend_prompt.Post = extend_prompt.urllib_post,
) -> dict[str, list[rewrite_check.Verdict]]:
    out: dict[str, list[rewrite_check.Verdict]] = {}
    for check in checks:
        verdicts: list[rewrite_check.Verdict] = []
        for n, case in enumerate(cases, 1):
            if check == rewrite_check.LLM and reuse is not None:
                if case.key not in reuse:
                    raise Refused(f"the reused llm verdicts have no {case.key}")
                verdict = reuse[case.key]
            else:
                verdict = rewrite_check.run_check(
                    check, case.short, case.rewrite, settings=settings, post=post
                )
            if check == rewrite_check.LLM:
                logger.info(
                    "%d/%d %s %s: %s",
                    n,
                    len(cases),
                    check,
                    case.key,
                    verdict.summary(),
                )
            verdicts.append(verdict)
        out[check] = verdicts
    return out


def interval(k: int, n: int) -> str:
    ci = wilson(k, n)
    return "—" if ci is None else f"{ci[0]:.2f}–{ci[1]:.2f}"


def confusion_row(name: str, c: Confusion) -> str:
    return (
        f"| {name} | {c.tp} | {c.fp} | {c.fn} | {c.tn} | {c.unknown} | "
        f"{fmt(c.precision)} | {interval(c.tp, c.tp + c.fp)} | "
        f"{fmt(c.recall)} | {interval(c.tp, c.tp + c.fn)} | {fmt(c.f1)} |"
    )


CONFUSION_HEAD = [
    "| check | TP | FP | FN | TN | unknown | precision | 95% CI | recall | 95% CI | F1 |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]


def report(
    cases: Sequence[Case],
    verdicts: Mapping[str, Sequence[rewrite_check.Verdict]],
    scores: Scores,
    *,
    header: Sequence[str] = (),
    ablate: bool = False,
) -> str:
    truth = [c.fail for c in cases]
    fail_prompts = sorted({c.prompt for c in cases if c.fail})
    lines = [
        "# Rewrite check: measured on 78 stored rewrites (#1576)",
        "",
        *header,
        f"Score files missing: {len(scores.missing)}"
        + (
            ": " + ", ".join(f"`{m}`" for m in scores.missing)
            if scores.missing
            else "."
        ),
        "",
        (
            f"Labels: {sum(truth)} of {len(cases)} rewrites fail by the rubric. "
            f"The failures come from {len(fail_prompts)} prompts: "
            f"{', '.join(fail_prompts)}."
        ),
        "A check's `unknown` counts as a flag. Intervals are Wilson 95%.",
    ]
    for dup in duplicate_texts(cases):
        lines.append(
            f"Same rewrite text (sha256 {dup[0]}…): "
            + ", ".join(f"`{k}`" for k in dup[1:])
            + "."
        )
    lines += ["", "## Against the labels", "", *CONFUSION_HEAD]
    for check, vs in verdicts.items():
        lines.append(confusion_row(check, confusion([v.status for v in vs], truth)))
    if ablate:
        lines += [
            "",
            "## Heuristic ablation",
            "",
            "The heuristic with one list removed or cut; the module's lists are",
            "unchanged. 'and without the sled posture entry' also cuts the",
            "example words of the row above it. The lists were written after",
            "the 78 rewrites were read; 7 of the 9 true positives come from the",
            "rubric's own examples (the sled posture, cart, double-bladed oar,",
            "spatula), so the full row's recall is an upper bound.",
            "",
            *CONFUSION_HEAD,
        ]
        for name, lists in ablations():
            statuses = [
                rewrite_check.heuristic(c.short, c.rewrite, lists).status for c in cases
            ]
            lines.append(confusion_row(name, confusion(statuses, truth)))
    lines += [
        "",
        "## Cost",
        "",
        "| check | median s | mean s | max s | total s |",
        "|---|---|---|---|---|",
    ]
    for check, vs in verdicts.items():
        secs = [v.seconds for v in vs if v.seconds is not None]
        if secs:
            lines.append(
                f"| {check} | {statistics.median(secs):.3f} | "
                f"{statistics.fmean(secs):.3f} | {max(secs):.3f} | {sum(secs):.1f} |"
            )
    lines += [
        "",
        "## Against the blind action-item scores",
        "",
        "Mean share of the prompt's action items the judge marked true, for",
        "the clip made from each rewrite. n is the number of clips.",
        "",
        "| flags from | pass | flagged n | flagged mean | passed n | passed mean |",
        "|---|---|---|---|---|---|",
    ]
    rows: list[tuple[str, list[bool]]] = [("labels", truth)]
    rows += [(k, [flagged(v.status) for v in vs]) for k, vs in verdicts.items()]
    for name, flags in rows:
        for n in PASSES:
            s = split_scores(flags, [scores.action[c.key].get(n) for c in cases])
            lines.append(
                f"| {name} | {n} | {s.flagged_n} | {fmt(s.flagged_mean)} | "
                f"{s.passed_n} | {fmt(s.passed_mean)} |"
            )
    lines += [
        "",
        "## Within each prompt",
        "",
        "Mean action share of the clips of labeled failures minus that of the",
        "clips of the passes of the same prompt, both passes pooled. A",
        "negative number means the failures scored lower.",
        "",
        "| prompt | fail clips | pass clips | fail − pass |",
        "|---|---|---|---|",
    ]
    for name, n_fail, n_ok, delta in prompt_deltas(cases, scores.action):
        lines.append(f"| {name} | {n_fail} | {n_ok} | {delta:+.3f} |")
    for (set_, prompt), item in POSTURE_ITEMS.items():
        group = [c for c in cases if c.set == set_ and c.prompt == prompt]
        if not group:
            continue
        marks = [
            t[item] for c in group for t in scores.items[c.key].values() if item in t
        ]
        flagged_c = sum("c" in c.categories for c in group)
        lines += [
            "",
            (
                f"`{set_}/{prompt}` checklist item {item} (the posture): true in "
                f"{sum(marks)} of {len(marks)} scored clips, while rubric c flags "
                f"{flagged_c} of its {len(group)} rewrites. A posture failure "
                "that the rewrite text does not state is outside the rubric."
            ),
        ]
    lines += ["", "## Each disagreement with the labels", ""]
    for check, vs in verdicts.items():
        for case, v in zip(cases, vs, strict=True):
            if flagged(v.status) != case.fail:
                kind = "FP" if flagged(v.status) else "FN"
                cats = ",".join(case.categories) or "-"
                lines.append(
                    f"- {check} {kind} `{case.key}` (label {cats}): {v.summary()}"
                )
    return "\n".join(lines) + "\n"


def jsonl_rows(
    cases: Sequence[Case],
    verdicts: Mapping[str, Sequence[rewrite_check.Verdict]],
    scores: Scores,
) -> list[dict[str, Any]]:
    rows = []
    for i, case in enumerate(cases):
        rows.append(
            {
                "key": case.key,
                "set": case.set,
                "arm": case.arm,
                "prompt": case.prompt,
                "seed": case.seed,
                "label_fail": case.fail,
                "label_categories": list(case.categories),
                "action_scores": {
                    str(k): v for k, v in scores.action[case.key].items()
                },
                rewrite_check.HEURISTIC: (
                    verdicts[rewrite_check.HEURISTIC][i].to_row()
                    if rewrite_check.HEURISTIC in verdicts
                    else None
                ),
                rewrite_check.LLM: (
                    verdicts[rewrite_check.LLM][i].to_row()
                    if rewrite_check.LLM in verdicts
                    else None
                ),
            }
        )
    return rows


def main(
    argv: list[str] | None = None,
    *,
    post: extend_prompt.Post = extend_prompt.urllib_post,
    now: Callable[[], Any] = generate.ny_now,
) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--labels", type=pathlib.Path, default=LABELS_FILE)
    p.add_argument("--root-1567", type=pathlib.Path, default=ROOTS["1567"])
    p.add_argument("--root-1562", type=pathlib.Path, default=ROOTS["1562"])
    p.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    p.add_argument(
        "--checks",
        nargs="+",
        choices=(rewrite_check.HEURISTIC, rewrite_check.LLM),
        default=[rewrite_check.HEURISTIC, rewrite_check.LLM],
    )
    p.add_argument("--server", default=make_clip.REWRITE_SERVER)
    p.add_argument("--model", default=make_clip.REWRITE_MODEL)
    p.add_argument(
        "--reuse-llm", type=pathlib.Path, help="an earlier eval.jsonl's llm verdicts"
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--ablate",
        action="store_true",
        help="add the heuristic with each list removed or cut (no server)",
    )
    args = p.parse_args(argv)
    out = args.out.expanduser()
    roots = {"1567": args.root_1567.expanduser(), "1562": args.root_1562.expanduser()}
    try:
        refuse_inside_repo(out)
        if not args.overwrite and (out / "eval.md").exists():
            raise Refused(f"{out / 'eval.md'} exists; --overwrite replaces it")
        cases = load_cases(args.labels, roots)
        prompt = rewrite_check.load_check_prompt()
        reuse = reused_llm(args.reuse_llm.expanduser()) if args.reuse_llm else None
    except (Refused, InsideRepo) as err:
        logger.error("%s", err)
        return 2
    scores = load_scores(cases, roots)
    settings = rewrite_check.LlmSettings(args.server, args.model)
    try:
        verdicts = run_checks(cases, args.checks, settings, reuse=reuse, post=post)
    except Refused as err:
        logger.error("%s", err)
        return 2
    header = [
        f"Made {generate.iso(now())}, from commit `{repo_commit()}`.",
        (
            f"Labels: `{args.labels.name}`, sha256 "
            f"`{hashlib.sha256(args.labels.read_bytes()).hexdigest()[:16]}`."
        ),
        (
            f"LLM check: `{prompt.version}`, prompt sha256 `{prompt.sha256}`, "
            f"model `{args.model}` at `{args.server}`"
            + (f", verdicts reused from `{args.reuse_llm}`" if reuse else "")
            + "."
        ),
    ]
    text = report(cases, verdicts, scores, header=header, ablate=args.ablate)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.md").write_text(text, encoding="utf-8")
    with (out / "eval.jsonl").open("w", encoding="utf-8") as fh:
        for row in jsonl_rows(cases, verdicts, scores):
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    logger.info("wrote %s and %s", out / "eval.md", out / "eval.jsonl")
    logger.info("\n%s", text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
