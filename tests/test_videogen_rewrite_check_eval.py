"""scripts/videogen/rewrite_check_eval.py and its labels (#1576).

The stored rewrites and blind scores live under ~/bench-logs, outside the
repo, so these tests build small stores in tmp_path. The labels file's shape
is checked here; its quotes and sha256s are checked by the eval itself,
against the stored text, before any check runs.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from collections import Counter
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import rewrite_check
from videogen import rewrite_check_eval as ev
from videogen.common import Refused

# --- the labels file ---------------------------------------------------------


def labels() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(ev.LABELS_FILE.read_text(encoding="utf-8"))
    return data


def test_there_is_one_label_per_stored_rewrite() -> None:
    rows = labels()["labels"]
    keys = {(r["set"], r["arm"], r["prompt"], r["seed"]) for r in rows}
    assert len(rows) == len(keys) == 78
    assert Counter(r["set"] for r in rows) == {"1567": 60, "1562": 18}
    assert Counter(r["arm"] for r in rows) == {
        "rewrite-v1": 30,
        "rewrite-v2": 30,
        "rewrite": 18,
    }


def test_each_label_is_well_formed() -> None:
    data = labels()
    assert set(data["rubric"]) >= {"a", "b", "c", "d"}
    for r in data["labels"]:
        assert set(r["categories"]) <= {"a", "b", "c", "d"}
        assert r["fail"] == bool(r["categories"])
        assert r["quote"].strip()
        assert len(r["rewrite_sha256"]) == 64


def test_the_label_counts_are_the_ones_reported() -> None:
    """Anchor the counts the #1576 report quotes: 11 of 78 fail."""
    rows = labels()["labels"]
    assert sum(r["fail"] for r in rows) == 11
    cats = Counter(c for r in rows for c in r["categories"])
    assert cats == {"c": 5, "d": 5, "b": 1}


def test_every_label_prompt_is_in_its_prompt_set() -> None:
    names = {s: set(ev.action_items(p)) for s, p in ev.PROMPTS.items()}
    for r in labels()["labels"]:
        assert r["prompt"] in names[r["set"]]


# --- loading, with a store in tmp_path ----------------------------------------

SHORT = "a penguin rides a sled"
TEXT = "A penguin rides a sled. It stands upright."


def store(root: pathlib.Path, text: str = TEXT) -> dict[str, pathlib.Path]:
    entry = {"original": SHORT, "rewrite": text}
    r67 = root / "1567"
    r62 = root / "1562"
    r67.mkdir(parents=True)
    r62.mkdir(parents=True)
    (r67 / "rewrites.json").write_text(
        json.dumps(
            {
                "schema": 3,
                "arms": {"rewrite-v1": {"rewrites": {"penguin-sled": {"2": entry}}}},
            }
        )
    )
    (r62 / "rewrites.json").write_text(
        json.dumps({"schema": 2, "rewrites": {"penguin-sled": {"1": entry}}})
    )
    return {"1567": r67, "1562": r62}


def label_file(tmp: pathlib.Path, **over: Any) -> pathlib.Path:
    row = {
        "set": "1567",
        "arm": "rewrite-v1",
        "prompt": "penguin-sled",
        "seed": 2,
        "rewrite_sha256": hashlib.sha256(TEXT.encode()).hexdigest(),
        "fail": True,
        "categories": ["c"],
        "quote": "It stands upright",
    }
    row.update(over)
    path = tmp / "labels.json"
    path.write_text(json.dumps({"labels": [row]}))
    return path


def test_a_label_joins_its_stored_rewrite(tmp_path: pathlib.Path) -> None:
    roots = store(tmp_path)
    [case] = ev.load_cases(label_file(tmp_path), roots)
    assert case.short == SHORT and case.rewrite == TEXT
    assert case.key == "1567/rewrite-v1/penguin-sled-s2"
    [case] = ev.load_cases(
        label_file(tmp_path, set="1562", arm="rewrite", seed=1), roots
    )
    assert case.rewrite == TEXT


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"rewrite_sha256": "0" * 64}, "not the labeled text"),
        ({"quote": "It sits"}, "quote is not in the rewrite"),
        ({"categories": []}, "fail and categories disagree"),
        ({"seed": 9}, "no stored rewrite"),
    ],
)
def test_a_label_that_does_not_match_is_refused(
    tmp_path: pathlib.Path, over: dict[str, Any], match: str
) -> None:
    roots = store(tmp_path)
    with pytest.raises(Refused, match=match):
        ev.load_cases(label_file(tmp_path, **over), roots)


def test_the_action_score_is_the_share_of_action_items() -> None:
    score = {"items": [{"n": n, "true": n in (1, 4, 5)} for n in range(1, 9)]}
    assert ev.action_score(score, [4, 5, 7, 8]) == 0.5
    assert ev.action_score(score, [4, 5]) == 1.0


# --- the math ------------------------------------------------------------------


def test_the_confusion_counts_unknown_as_a_flag() -> None:
    statuses = ["fail", "fail", "pass", "pass", "unknown", "unknown"]
    truth = [True, False, True, False, True, False]
    c = ev.confusion(statuses, truth)
    assert (c.tp, c.fp, c.fn, c.tn, c.unknown) == (2, 2, 1, 1, 2)
    assert c.precision == 0.5
    assert c.recall == 2 / 3
    assert c.f1 == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))


def test_precision_and_recall_are_none_with_nothing_to_divide() -> None:
    c = ev.confusion(["pass", "pass"], [False, False])
    assert c.precision is None and c.recall is None and c.f1 is None
    c = ev.confusion(["fail"], [False])
    assert c.precision == 0.0 and c.recall is None and c.f1 is None


def test_the_confusion_wants_equal_lengths() -> None:
    with pytest.raises(ValueError):
        ev.confusion(["pass"], [True, False])


def test_split_scores_leaves_missing_scores_out() -> None:
    s = ev.split_scores([True, True, False, False, False], [0.5, None, 1.0, 0.0, 0.5])
    assert (s.flagged_n, s.flagged_mean) == (1, 0.5)
    assert (s.passed_n, s.passed_mean) == (3, 0.5)
    empty = ev.split_scores([False], [0.25])
    assert empty.flagged_n == 0 and empty.flagged_mean is None


# --- the whole run, heuristic only, no server ----------------------------------


def test_main_writes_the_report_and_refuses_to_overwrite(
    tmp_path: pathlib.Path,
) -> None:
    roots = store(tmp_path / "data")
    score = roots["1567"] / "scores-1" / "rewrite-v1"
    score.mkdir(parents=True)
    items = [{"n": n, "true": n != 4} for n in range(1, 9)]
    (score / "penguin-sled-s2.json").write_text(json.dumps({"items": items}))
    out = tmp_path / "out"
    argv = [
        "--labels",
        str(label_file(tmp_path)),
        "--root-1567",
        str(roots["1567"]),
        "--root-1562",
        str(roots["1562"]),
        "--out",
        str(out),
        "--checks",
        "heuristic",
    ]

    def no_server(url: str, body: bytes, timeout: float) -> Any:
        raise AssertionError("the heuristic run sent a request")

    assert ev.main(argv, post=no_server) == 0
    text = (out / "eval.md").read_text()
    assert (
        "| heuristic | 1 | 0 | 0 | 0 | 0 | 1.000 | 0.21–1.00 | 1.000 | 0.21–1.00 "
        "| 1.000 |" in text
    )
    # One score file of two passes is on disk; the other is counted, not skipped.
    assert "Score files missing: 1: " in text
    assert "scores-2/rewrite-v1/penguin-sled-s2.json" in text
    assert "from commit `" in text
    # meme-v2 penguin-sled action items are 4, 5, 7, 8; item 4 is false.
    assert "| heuristic | 1 | 1 | 0.750 | 0 | — |" in text
    [row] = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()]
    assert row["heuristic"]["status"] == rewrite_check.FAIL
    assert row["llm"] is None
    assert row["action_scores"] == {"1": 0.75}
    assert ev.main(argv, post=no_server) == 2
    assert ev.main([*argv, "--overwrite"], post=no_server) == 0


def test_main_reuses_stored_llm_verdicts(tmp_path: pathlib.Path) -> None:
    roots = store(tmp_path / "data")
    out = tmp_path / "out"
    base = [
        "--labels",
        str(label_file(tmp_path)),
        "--root-1567",
        str(roots["1567"]),
        "--root-1562",
        str(roots["1562"]),
    ]
    earlier = tmp_path / "earlier.jsonl"
    verdict = rewrite_check.Verdict(
        "llm",
        rewrite_check.FAIL,
        (rewrite_check.Miss("posture", "stands upright", "posture conflict"),),
        None,
        3.5,
        "{}",
    )
    earlier.write_text(
        json.dumps({"key": "1567/rewrite-v1/penguin-sled-s2", "llm": verdict.to_row()})
        + "\n"
    )

    def no_server(url: str, body: bytes, timeout: float) -> Any:
        raise AssertionError("a reused run sent a request")

    argv = [*base, "--out", str(out), "--reuse-llm", str(earlier)]
    assert ev.main(argv, post=no_server) == 0
    text = (out / "eval.md").read_text()
    assert "| llm | 1 | 0 | 0 | 0 | 0 | 1.000 | 0.21–1.00 | 1.000 |" in text
    assert "| llm | 3.500 |" in text


def test_main_refuses_an_output_inside_the_repo(tmp_path: pathlib.Path) -> None:
    assert ev.main(["--out", str(ROOT / "scratch-1576"), "--checks", "heuristic"]) == 2
    assert not (ROOT / "scratch-1576").exists()


def test_reused_verdicts_without_a_case_are_refused(tmp_path: pathlib.Path) -> None:
    roots = store(tmp_path / "data")
    base = [
        "--labels",
        str(label_file(tmp_path)),
        "--root-1567",
        str(roots["1567"]),
        "--root-1562",
        str(roots["1562"]),
        "--out",
        str(tmp_path / "out"),
        "--reuse-llm",
    ]
    other = tmp_path / "other.jsonl"
    other.write_text(json.dumps({"key": "1567/x/y-s1", "llm": None}) + "\n")
    assert ev.main([*base, str(other)]) == 2
    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps({"key": "k", "llm": {"check": "llm"}}) + "\n")
    with pytest.raises(Refused, match="broken.jsonl:1"):
        ev.reused_llm(broken)
    assert ev.main([*base, str(broken)]) == 2
    with pytest.raises(Refused, match="not readable"):
        ev.reused_llm(tmp_path / "absent.jsonl")


# --- the review's additions: intervals, ablation, deltas ------------------------


def test_the_wilson_interval_matches_known_values() -> None:
    """Anchor the values the #1576 review computed by hand."""
    lo, hi = ev.wilson(9, 12) or (0, 0)
    assert (round(lo, 2), round(hi, 2)) == (0.47, 0.91)
    lo, hi = ev.wilson(9, 11) or (0, 0)
    assert (round(lo, 2), round(hi, 2)) == (0.52, 0.95)
    lo, hi = ev.wilson(1, 11) or (0, 0)
    assert (round(lo, 3), round(hi, 2)) == (0.016, 0.38)
    assert ev.wilson(0, 0) is None
    lo, hi = ev.wilson(0, 5) or (1, 1)
    assert lo == 0.0 and hi < 1.0


def test_the_ablations_leave_the_module_lists_alone() -> None:
    before = (
        dict(rewrite_check.TYPE_CONFLICTS),
        dict(rewrite_check.POSTURE_CONFLICTS),
        dict(rewrite_check.SYNONYM_INDEX),
    )
    names = [name for name, _ in ev.ablations()]
    assert names[0] == "full" and len(names) == 6
    after = (
        dict(rewrite_check.TYPE_CONFLICTS),
        dict(rewrite_check.POSTURE_CONFLICTS),
        dict(rewrite_check.SYNONYM_INDEX),
    )
    assert before == after


def test_each_ablation_turns_its_part_off() -> None:
    lists = dict(ev.ablations())
    short = "a bear pushes a wheelbarrow down a lane"
    cart = "A bear pushes a wheelbarrow down a lane. The cart rolls."
    assert not rewrite_check.heuristic(short, cart, lists["full"]).passed
    assert rewrite_check.heuristic(
        short, cart, lists["without cart, double-bladed, oar and spatula"]
    ).passed
    sled = "a penguin rides a sled"
    stands = "A penguin rides a sled. It stands."
    assert not rewrite_check.heuristic(sled, stands, lists["full"]).passed
    assert rewrite_check.heuristic(
        sled, stands, lists["and without the sled posture entry"]
    ).passed
    glides = "A penguin glides on a sled."
    assert rewrite_check.heuristic(sled, glides, lists["full"]).passed
    assert not rewrite_check.heuristic(sled, glides, lists["without SYNONYMS"]).passed


def case(prompt: str, seed: int, fail: bool, text: str = "t") -> ev.Case:
    return ev.Case("1567", "a", prompt, seed, "s", text, fail, ("c",) if fail else ())


def test_prompt_deltas_pool_the_passes_within_a_prompt() -> None:
    cases = [
        case("p", 1, True),
        case("p", 2, False),
        case("p", 3, False),
        case("q", 1, False),
    ]
    action = {
        cases[0].key: {1: 0.5, 2: 0.25},
        cases[1].key: {1: 1.0, 2: 0.5},
        cases[2].key: {1: 0.5},
        cases[3].key: {1: 0.0},
    }
    [(name, n_fail, n_ok, delta)] = ev.prompt_deltas(cases, action)
    assert (name, n_fail, n_ok) == ("1567/p", 2, 3)
    assert delta == pytest.approx(0.375 - 2.0 / 3)


def test_duplicate_texts_are_grouped() -> None:
    cases = [
        case("p", 1, False, "same"),
        case("q", 2, False, "same"),
        case("r", 3, False),
    ]
    [group] = ev.duplicate_texts(cases)
    assert group[0] == hashlib.sha256(b"same").hexdigest()[:8]
    assert group[1:] == ["1567/a/p-s1", "1567/a/q-s2"]


def test_the_repo_commit_is_a_sha() -> None:
    commit = ev.repo_commit()
    assert len(commit.removesuffix("-dirty")) == 40


def test_ablate_adds_its_table(tmp_path: pathlib.Path) -> None:
    roots = store(tmp_path / "data")
    out = tmp_path / "out"
    argv = [
        "--labels",
        str(label_file(tmp_path)),
        "--root-1567",
        str(roots["1567"]),
        "--root-1562",
        str(roots["1562"]),
        "--out",
        str(out),
        "--checks",
        "heuristic",
        "--ablate",
    ]
    assert ev.main(argv) == 0
    text = (out / "eval.md").read_text()
    assert "## Heuristic ablation" in text
    assert "| without SYNONYMS | 1 |" in text
    assert "7 of the 9 true positives" in text
