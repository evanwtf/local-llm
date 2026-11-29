"""scripts/videogen/clip_judge.py and clip_judge_eval.py (#1578).

Nothing here reaches a server or reads ~/bench-logs: the fake is at the HTTP
boundary (`Deps.post`), and the clips, frames and blind scores are small
files under tmp_path.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import clip_judge, clip_judge_eval, rewrite_ab
from videogen.common import Refused
from videogen.extend_prompt import HttpReply

SERVER = "http://127.0.0.1:9000"
MODEL = "some/vision-model"
CHECKLIST = ["There is a dog.", "The dog runs.", "The grass is green."]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def draft_prompt(tmp_path: pathlib.Path, **request: Any) -> pathlib.Path:
    data: dict[str, Any] = {
        "version": "test-prompt",
        "system": "You are a judge.",
        "still_label": "Frame {name}: second {second}.",
        "strip_label": "strip: 8 tiles.",
        "user": "Checklist ({count} items):\n{checklist}\nReply in JSON.",
        "request": {
            "temperature": 0,
            "seed": 7,
            "max_tokens": 512,
            "thinking": False,
            "response_format": "json_schema",
            "notes": False,
            **request,
        },
    }
    data["sha256"] = clip_judge.prompt_digest(data)
    path = tmp_path / "prompt.json"
    path.write_text(json.dumps(data))
    return path


def make_frames(folder: pathlib.Path, stills: int = 2, tag: str = "") -> dict[str, str]:
    """Stills, a strip and a meta.json that records their sha256s."""
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in [f"s{n:02d}.jpg" for n in range(1, stills + 1)] + ["strip.jpg"]:
        data = f"{tag}{name}".encode()
        (folder / name).write_bytes(data)
        hashes[name] = sha(data)
    (folder / "first.png").write_bytes(b"not sent")
    meta = {"clip_sha256": sha(f"clip{tag}".encode()), "outputs_sha256": hashes}
    (folder / "meta.json").write_text(json.dumps(meta))
    return hashes


def reply_items(verdicts: list[bool]) -> dict[str, Any]:
    return {
        "items": [
            {"n": n, "why": f"s01: item {n}", "true": v}
            for n, v in enumerate(verdicts, 1)
        ]
    }


def completion(content: str, finish: str = "stop") -> bytes:
    return json.dumps(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish,
                }
            ],
            "usage": {"prompt_tokens": 6000, "completion_tokens": 90},
        }
    ).encode()


class Fake:
    """The HTTP boundary: one reply per call, in order, or an error."""

    def __init__(
        self, replies: list[HttpReply] | None = None, error: BaseException | None = None
    ):
        self.replies = list(replies or [])
        self.error = error
        self.posts: list[tuple[str, dict[str, Any], float]] = []
        self.t = 0.0

    def post(self, url: str, body: bytes, timeout: float) -> HttpReply:
        self.posts.append((url, json.loads(body), timeout))
        if self.error is not None:
            raise self.error
        return self.replies.pop(0)

    def clock(self) -> float:
        self.t += 2.5
        return self.t

    def deps(self) -> clip_judge.Deps:
        return clip_judge.Deps(post=self.post, clock=self.clock)


def run_judge(tmp_path: pathlib.Path, fake: Fake, **kw: Any) -> clip_judge.Judgment:
    frames = tmp_path / "frames"
    if not frames.exists():
        make_frames(frames)
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path, **kw.pop("request", {})))
    return clip_judge.judge(
        frames,
        kw.pop("checklist", CHECKLIST),
        prompt=prompt,
        server=SERVER,
        model=MODEL,
        deps=fake.deps(),
        logprobs=kw.pop("logprobs", 0),
    )


# --- the prompt file ---------------------------------------------------------


def test_a_prompt_file_with_an_edited_field_is_refused(tmp_path) -> None:
    path = draft_prompt(tmp_path)
    data = json.loads(path.read_text())
    data["user"] += " Be lenient."
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="was changed"):
        clip_judge.load_prompt(path)


def test_a_changed_request_setting_changes_the_digest(tmp_path) -> None:
    a = clip_judge.load_prompt(draft_prompt(tmp_path))
    b = clip_judge.load_prompt(draft_prompt(tmp_path, seed=8))
    assert a.sha256 != b.sha256


# --- the frames --------------------------------------------------------------


def test_the_frames_are_the_stills_then_the_strip_checked_against_meta(
    tmp_path,
) -> None:
    hashes = make_frames(tmp_path / "f", stills=3)
    frames = clip_judge.load_frames(tmp_path / "f")
    assert [f.name for f in frames] == ["s01.jpg", "s02.jpg", "s03.jpg", "strip.jpg"]
    assert {f.name: f.sha256 for f in frames} == hashes


def test_a_frame_that_does_not_match_meta_is_refused(tmp_path) -> None:
    make_frames(tmp_path / "f")
    (tmp_path / "f" / "s02.jpg").write_bytes(b"another clip")
    with pytest.raises(Refused, match="does not match"):
        clip_judge.load_frames(tmp_path / "f")


def test_an_extra_still_on_disk_is_refused(tmp_path) -> None:
    make_frames(tmp_path / "f")
    (tmp_path / "f" / "s09.jpg").write_bytes(b"stale")
    with pytest.raises(Refused, match="stills on disk"):
        clip_judge.load_frames(tmp_path / "f")


# --- the request -------------------------------------------------------------


def test_the_request_sends_each_image_after_its_label_with_the_schema(tmp_path) -> None:
    fake = Fake(
        [HttpReply(200, completion(json.dumps(reply_items([True, False, True]))))]
    )
    result = run_judge(tmp_path, fake)
    assert result.outcome == clip_judge.OK
    [(url, body, _)] = fake.posts
    assert url == SERVER + "/v1/chat/completions"
    assert body["temperature"] == 0 and body["seed"] == 7
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["items"]["minItems"] == 3
    assert schema["properties"]["items"]["maxItems"] == 3
    content = body["messages"][1]["content"]
    texts = [c["text"] for c in content if c["type"] == "text"]
    assert texts[:3] == [
        "Frame s01: second 0.",
        "Frame s02: second 1.",
        "strip: 8 tiles.",
    ]
    assert "1. There is a dog.\n2. The dog runs." in texts[3]
    assert "(3 items)" in texts[3]
    urls = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
    assert len(urls) == 3  # first.png is not sent
    assert result.images["strip.jpg"] == sha(b"strip.jpg")


def test_no_response_format_when_the_prompt_says_none(tmp_path) -> None:
    fake = Fake([HttpReply(200, completion(json.dumps(reply_items([True] * 3))))])
    run_judge(tmp_path, fake, request={"response_format": "none"})
    assert "response_format" not in fake.posts[0][1]


# --- the parser --------------------------------------------------------------


def test_a_good_reply_gives_one_verdict_per_item(tmp_path) -> None:
    fake = Fake(
        [HttpReply(200, completion(json.dumps(reply_items([True, False, True]))))]
    )
    result = run_judge(tmp_path, fake)
    assert result.items == (True, False, True)
    assert result.reasons == ("s01: item 1", "s01: item 2", "s01: item 3")
    assert result.seconds == 2.5
    assert result.exit_code == 0


def test_a_thinking_block_is_removed_before_the_parse(tmp_path) -> None:
    text = "<think>hmm</think>" + json.dumps(reply_items([False, False, True]))
    result = run_judge(tmp_path, Fake([HttpReply(200, completion(text))]))
    assert result.items == (False, False, True)


BAD_REPLIES = {
    "code fence": "```json\n" + json.dumps(reply_items([True] * 3)) + "\n```",
    "text before": "Here: " + json.dumps(reply_items([True] * 3)),
    "two items": json.dumps(reply_items([True, True])),
    "four items": json.dumps(reply_items([True] * 4)),
    "number for bool": json.dumps(
        {"items": [{"n": n, "why": "", "true": 1} for n in (1, 2, 3)]}
    ),
    "string for bool": json.dumps(
        {"items": [{"n": n, "why": "", "true": "true"} for n in (1, 2, 3)]}
    ),
    "out of order": json.dumps(
        {"items": [{"n": n, "why": "", "true": True} for n in (2, 1, 3)]}
    ),
    "bool for n": json.dumps(
        {
            "items": [{"n": True, "why": "", "true": True}]
            + reply_items([True] * 3)["items"][1:]
        }
    ),
    "extra key": json.dumps({**reply_items([True] * 3), "score": 3}),
    "extra item key": json.dumps(
        {"items": [{"n": n, "why": "", "true": True, "x": 1} for n in (1, 2, 3)]}
    ),
    "missing why": json.dumps({"items": [{"n": n, "true": True} for n in (1, 2, 3)]}),
    "duplicate key": '{"items": [{"n": 1, "why": "", "true": true, "true": false},'
    ' {"n": 2, "why": "", "true": true}, {"n": 3, "why": "", "true": true}]}',
    "a list": json.dumps(reply_items([True] * 3)["items"]),
    "empty": "",
    "only thinking": "<think>" + json.dumps(reply_items([True] * 3)),
}


@pytest.mark.parametrize("name", sorted(BAD_REPLIES))
def test_a_bad_reply_is_unknown_with_a_reason(tmp_path, name: str) -> None:
    result = run_judge(tmp_path, Fake([HttpReply(200, completion(BAD_REPLIES[name]))]))
    assert result.outcome == clip_judge.UNKNOWN
    assert result.items is None
    assert result.reason
    assert result.exit_code == 1


def test_a_cut_off_reply_is_unknown(tmp_path) -> None:
    text = json.dumps(reply_items([True] * 3))
    result = run_judge(
        tmp_path, Fake([HttpReply(200, completion(text, finish="length"))])
    )
    assert result.outcome == clip_judge.UNKNOWN
    assert "length" in str(result.reason)


def test_an_http_error_and_a_non_completion_are_unknown(tmp_path) -> None:
    result = run_judge(tmp_path, Fake([HttpReply(400, b"bad image")]))
    assert result.outcome == clip_judge.UNKNOWN and "HTTP 400" in str(result.reason)
    result = run_judge(tmp_path, Fake([HttpReply(200, b"[1, 2]")]))
    assert result.outcome == clip_judge.UNKNOWN


def test_no_connection_a_timeout_and_a_5xx_are_error(tmp_path) -> None:
    # The pre-registration counts only a parse failure as unknown; a server
    # that cannot answer is an error, which stops the eval so it can resume.
    result = run_judge(tmp_path, Fake(error=TimeoutError("slow")))
    assert result.outcome == clip_judge.ERROR
    result = run_judge(tmp_path, Fake(error=ConnectionRefusedError("down")))
    assert result.outcome == clip_judge.ERROR
    for status in (500, 503):
        result = run_judge(tmp_path, Fake([HttpReply(status, b"overloaded")]))
        assert result.outcome == clip_judge.ERROR, status
        assert f"HTTP {status}" in str(result.reason)


def test_deep_nesting_is_unknown_not_a_crash(tmp_path) -> None:
    deep = "[" * 100000 + "]" * 100000
    result = run_judge(tmp_path, Fake([HttpReply(200, completion(deep))]))
    assert result.outcome == clip_judge.UNKNOWN
    assert "nests too deeply" in str(result.reason)


# --- selection ---------------------------------------------------------------


def F(a: int, b: int) -> Fraction:
    return Fraction(a, b)


def test_selection_takes_the_highest_action_share() -> None:
    shares = {1: (F(1, 2), F(1, 1)), 2: (F(1, 1), F(1, 2)), 3: (F(0, 1), F(1, 1))}
    assert clip_judge_eval.select(shares) == 2


def test_an_action_tie_goes_to_the_higher_all_items_share() -> None:
    shares = {1: (F(1, 2), F(1, 2)), 2: (F(1, 2), F(3, 4)), 3: (F(1, 2), F(2, 3))}
    assert clip_judge_eval.select(shares) == 2


def test_a_full_tie_goes_to_the_lowest_seed() -> None:
    shares = {3: (F(1, 2), F(1, 2)), 2: (F(1, 2), F(1, 2)), 1: (F(0, 1), F(1, 1))}
    assert clip_judge_eval.select(shares) == 2


def test_an_unknown_clip_has_shares_zero() -> None:
    assert clip_judge_eval.judge_shares(None, [1]) == (F(0, 1), F(0, 1))
    assert clip_judge_eval.judge_shares([True, False, True], [2, 3]) == (
        F(1, 2),
        F(2, 3),
    )


# --- kappa -------------------------------------------------------------------


def test_kappa_on_a_known_case() -> None:
    # po = 35/50 = 0.7; p1 = 0.5, p2 = 0.6, so pe = 0.3 + 0.2 = 0.5;
    # kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
    pairs = (
        [(True, True)] * 20
        + [(True, False)] * 5
        + [(False, True)] * 10
        + [(False, False)] * 15
    )
    assert clip_judge_eval.kappa(pairs) == pytest.approx(0.4)


def test_kappa_is_none_when_both_raters_never_vary() -> None:
    assert clip_judge_eval.kappa([(True, True)] * 4) is None
    assert clip_judge_eval.kappa([]) is None


# --- G and the secondary rule on a hand-made fixture -------------------------

T, X = True, False
#: Prompt p, 3 items, action items 2 and 3; arms x and y; seeds 1-3.
JUDGE = {
    ("x", "p", 1): [T, T, X],  # action 1/2, all 2/3
    ("x", "p", 2): [X, T, T],  # action 1,   all 2/3
    ("x", "p", 3): [T, T, T],  # action 1,   all 1     -> pick s3 (tie on action)
    ("y", "p", 1): None,  # unknown: 0, 0
    ("y", "p", 2): [T, X, X],  # action 0,   all 1/3   -> pick s2 (tie on action)
    ("y", "p", 3): [X, X, X],  # action 0,   all 0
}
BLIND = {
    1: {
        ("x", "p", 1): [T, X, X],  # 0
        ("x", "p", 2): [T, T, X],  # 1/2
        ("x", "p", 3): [T, T, T],  # 1    mean 1/2, pick s3: +1/2
        ("y", "p", 1): [T, T, T],  # 1
        ("y", "p", 2): [T, X, X],  # 0
        ("y", "p", 3): [T, T, X],  # 1/2  mean 1/2, pick s2: -1/2
    },
    2: {
        ("x", "p", 1): [X, X, X],  # 0
        ("x", "p", 2): [T, X, X],  # 0
        ("x", "p", 3): [X, T, T],  # 1    mean 1/3, pick s3: +2/3
        ("y", "p", 1): [X, X, X],  # 0
        ("y", "p", 2): [X, T, X],  # 1/2
        ("y", "p", 3): [X, X, T],  # 1/2  mean 1/3, pick s2: +1/6
    },
}


def fixture_setup() -> rewrite_ab.Setup:
    return rewrite_ab.Setup(
        version="test-ab",
        status="locked",
        prompts_version="test",
        prompts_sha256="0" * 64,
        prompts={"p": "a dog runs"},
        actions={"p": [2, 3]},
        sizes={"p": 3},
        seeds=[1, 2, 3],
        arms=("x", "y"),
        systems={},
    )


def fixture_rows() -> list[dict[str, Any]]:
    return [
        {
            "arm": a,
            "prompt": p,
            "seed": s,
            "outcome": "ok" if items is not None else "unknown",
            "reason": None if items is not None else "the reply does not parse",
            "items": items,
            "seconds": 3.0 + s,
        }
        for (a, p, s), items in JUDGE.items()
    ]


def fixture_passes(
    blind: dict[int, dict[tuple[str, str, int], list[bool]]],
) -> dict[int, dict[tuple[str, str, int], rewrite_ab.Score]]:
    return {
        p: {k: rewrite_ab.Score(dict(enumerate(v, 1))) for k, v in sc.items()}
        for p, sc in blind.items()
    }


def test_g_and_the_secondary_rule_on_a_hand_computed_fixture() -> None:
    report = clip_judge_eval.build_report(
        fixture_rows(), fixture_setup(), fixture_passes(BLIND)
    )
    g1, g2 = report.gains[1], report.gains[2]
    assert g1.diffs == {("x", "p"): F(1, 2), ("y", "p"): F(-1, 2)}
    assert g1.gain == 0 and (g1.above, g1.below) == (1, 1)
    assert g2.diffs == {("x", "p"): F(2, 3), ("y", "p"): F(1, 6)}
    assert g2.gain == F(5, 12) and (g2.above, g2.below) == (2, 0)
    assert report.g == F(5, 24)
    # G clears the bar, but pass 1 is not above > below: the prereg fails.
    assert not report.passed
    assert "**Prereg result: FAIL**" in report.text
    assert "Unknown: 1 of 6 clips." in report.text


def test_the_prereg_passes_when_both_rules_hold() -> None:
    blind = {p: dict(sc) for p, sc in BLIND.items()}
    blind[1][("y", "p", 2)] = [T, T, T]  # pick s2 now 1, mean 5/6: +1/6
    report = clip_judge_eval.build_report(
        fixture_rows(), fixture_setup(), fixture_passes(blind)
    )
    assert report.gains[1].gain == (F(1, 2) + F(1, 6)) / 2
    assert report.passed
    assert "**Prereg result: PASS**" in report.text


def test_g_below_the_bar_fails() -> None:
    blind = {p: dict(sc) for p, sc in BLIND.items()}
    # Pick s3 for x is now no better than the others in either pass.
    for p in (1, 2):
        for s in (1, 2, 3):
            blind[p][("x", "p", s)] = [T, T, T]
    report = clip_judge_eval.build_report(
        fixture_rows(), fixture_setup(), fixture_passes(blind)
    )
    assert report.g < clip_judge_eval.BAR
    assert not report.passed


def test_the_oracle_picks_on_one_pass_and_scores_on_the_other() -> None:
    passes = fixture_passes(BLIND)
    setup = fixture_setup()
    blind = {
        p: {k: v.fraction([2, 3]) for k, v in sc.items()} for p, sc in passes.items()
    }
    blind_all = {
        p: {k: v.fraction() for k, v in sc.items()} for p, sc in passes.items()
    }
    arms = [("x", "p"), ("y", "p")]
    # Pass 1 picks x: s3 (1), y: s1 (1). On pass 2: x +2/3, y 0 - 1/3.
    og = clip_judge_eval.oracle(blind, blind_all, arms, setup.seeds, 1, 2)
    assert og.diffs == {("x", "p"): F(2, 3), ("y", "p"): F(-1, 3)}


def test_a_partial_set_is_never_a_pass() -> None:
    rows = [r for r in fixture_rows() if r["arm"] == "x"]
    blind = {p: dict(sc) for p, sc in BLIND.items()}
    report = clip_judge_eval.build_report(rows, fixture_setup(), fixture_passes(blind))
    assert not report.passed
    assert "not a result" in report.text


# --- the run over a set ------------------------------------------------------


def make_set(
    tmp_path: pathlib.Path,
    subdir: str = "set",
    clip_prefix: str = "clip",
    scores: dict[int, dict[tuple[str, int], list[bool]]] | None = None,
) -> clip_judge_eval.EvalSet:
    """An A/B file, its prompts, and runs with frames for arms x and y,
    under tmp_path/subdir. A clip's bytes are clip_prefix + arm + seed, so two
    sets with one prefix share their clips. `scores` writes the blind passes:
    pass -> (arm, seed) -> items."""
    tmp_path = tmp_path / subdir
    bench = tmp_path / "bench"
    (bench / "prompts").mkdir(parents=True)
    (bench / "prompts" / "t.json").write_text(
        json.dumps(
            {
                "version": "t",
                "clips": [
                    {
                        "name": "p",
                        "prompt": "a dog runs",
                        "checklist": CHECKLIST,
                        "action_items": [2, 3],
                    }
                ],
            }
        )
    )
    arms = {
        "x": {"mode": "t2v", "prompt": "rewrite", "system": "v1"},
        "y": {"mode": "t2v", "prompt": "rewrite", "system": "v2"},
    }
    ab = bench / "ab.json"
    ab.write_text(
        json.dumps(
            {
                "version": "t-ab",
                "status": "locked",
                "prompts": "prompts/t.json",
                "clips": ["p"],
                "seeds": [1, 2],
                "control": "x",
                "arms": arms,
            }
        )
    )
    root = tmp_path / "root"
    for arm in ("x", "y"):
        for seed in (1, 2):
            name = f"p-s{seed}"
            out = root / "out" / arm / name
            out.mkdir(parents=True)
            clip = f"{clip_prefix}{arm}{seed}".encode()
            (out / "clip.mp4").write_bytes(clip)
            (out / "run.json").write_text(
                json.dumps(
                    {"status": "ok", "arms_status": "locked", "clip_sha256": sha(clip)}
                )
            )
            make_frames(root / "frames-out" / arm / name, tag=f"{arm}{seed}")
            meta_path = root / "frames-out" / arm / name / "meta.json"
            meta = json.loads(meta_path.read_text())
            meta["clip_sha256"] = sha(clip)
            meta_path.write_text(json.dumps(meta))
            for p, by_run in (scores or {}).items():
                score = root / f"scores-{p}" / arm / f"{name}.json"
                score.parent.mkdir(parents=True, exist_ok=True)
                items = [
                    {"n": n, "true": v, "why": ""}
                    for n, v in enumerate(by_run[(arm, seed)], 1)
                ]
                score.write_text(json.dumps({"clip_sha256": sha(clip), "items": items}))
    return clip_judge_eval.EvalSet(ab, root, tmp_path / "out")


def good(n: int = 4) -> list[HttpReply]:
    return [
        HttpReply(200, completion(json.dumps(reply_items([True, False, True]))))
        for _ in range(n)
    ]


def test_run_set_writes_one_row_per_clip_and_resumes(tmp_path) -> None:
    eval_set = make_set(tmp_path)
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    fake = Fake(good())
    path = clip_judge_eval.run_set(
        "dev",
        eval_set,
        eval_set.out,
        prompt,
        server=SERVER,
        model=MODEL,
        deps=fake.deps(),
    )
    rows = clip_judge_eval.read_rows(path)
    assert [(r["arm"], r["seed"]) for r in rows] == [
        ("x", 1),
        ("x", 2),
        ("y", 1),
        ("y", 2),
    ]
    assert all(r["prompt_sha256"] == prompt.sha256 for r in rows)
    assert rows[0]["images"]["strip.jpg"] == sha(b"x1strip.jpg")
    # A rerun judges nothing twice.
    again = Fake([])
    clip_judge_eval.run_set(
        "dev",
        eval_set,
        eval_set.out,
        prompt,
        server=SERVER,
        model=MODEL,
        deps=again.deps(),
    )
    assert again.posts == []


def test_run_set_stops_on_no_connection_and_writes_nothing_for_it(tmp_path) -> None:
    eval_set = make_set(tmp_path)
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    fake = Fake(error=ConnectionRefusedError("down"))
    with pytest.raises(Refused, match="rerun to resume"):
        clip_judge_eval.run_set(
            "dev",
            eval_set,
            eval_set.out,
            prompt,
            server=SERVER,
            model=MODEL,
            deps=fake.deps(),
        )
    assert len(fake.posts) == 1
    path = eval_set.out / "eval.jsonl"
    assert not path.exists() or path.read_text() == ""


def test_run_set_refuses_a_file_from_another_prompt(tmp_path) -> None:
    eval_set = make_set(tmp_path)
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    clip_judge_eval.run_set(
        "dev",
        eval_set,
        eval_set.out,
        prompt,
        server=SERVER,
        model=MODEL,
        deps=Fake(good()).deps(),
    )
    other = clip_judge.load_prompt(draft_prompt(tmp_path, seed=99))
    with pytest.raises(Refused, match="give a new --out"):
        clip_judge_eval.run_set(
            "dev",
            eval_set,
            eval_set.out,
            other,
            server=SERVER,
            model=MODEL,
            deps=Fake([]).deps(),
        )


def test_the_prereg_file_holds_the_bar() -> None:
    data = json.loads(clip_judge_eval.PREREG.read_text())
    assert data["primary"]["bar"] == "G >= +0.040"
    assert clip_judge_eval.BAR == Fraction(40, 1000)


# --- notes first -------------------------------------------------------------


def test_with_notes_the_schema_puts_notes_first_and_the_parser_needs_them(
    tmp_path,
) -> None:
    good_reply = {"notes": "s01: a dog; s02: it runs.", **reply_items([T, T, X])}
    fake = Fake([HttpReply(200, completion(json.dumps(good_reply)))])
    result = run_judge(tmp_path, fake, request={"notes": True})
    assert result.items == (True, True, False)
    schema = fake.posts[0][1]["response_format"]["json_schema"]["schema"]
    assert list(schema["properties"]) == ["notes", "items"]
    assert schema["required"] == ["notes", "items"]
    # Without the notes, or with notes that are not text: unknown.
    for bad in (reply_items([T, T, X]), {"notes": 3, **reply_items([T, T, X])}):
        fake = Fake([HttpReply(200, completion(json.dumps(bad)))])
        assert run_judge(tmp_path, fake, request={"notes": True}).outcome == "unknown"


def test_without_notes_a_notes_key_is_unknown(tmp_path) -> None:
    reply = {"notes": "x", **reply_items([T, T, X])}
    fake = Fake([HttpReply(200, completion(json.dumps(reply)))])
    assert run_judge(tmp_path, fake).outcome == "unknown"


# --- the frozen prompt -------------------------------------------------------


def test_the_frozen_prompt_matches_its_pinned_sha256() -> None:
    prompt = clip_judge.load_prompt(clip_judge.PROMPT_FILE)
    # A known absolute: an edited and re-sealed file fails here.
    assert prompt.sha256 == (
        "4d86991c19bf425ab953b14024646ae6334bcc4825c8f81bfbad13deea75bc93"
    )
    assert prompt.sha256 == clip_judge.FROZEN_SHA256
    assert prompt.request["temperature"] == 0
    assert prompt.request["thinking"] is False
    assert prompt.request["response_format"] == "json_schema"


# --- seed-neutral selection (#1578 review, H1) -------------------------------


def test_final_ties_are_the_seeds_tied_on_both_shares() -> None:
    shares = {1: (F(1, 2), F(1, 1)), 2: (F(1, 1), F(1, 2)), 3: (F(1, 1), F(1, 2))}
    assert clip_judge_eval.final_ties(shares) == [2, 3]
    shares[3] = (F(1, 1), F(2, 3))
    assert clip_judge_eval.final_ties(shares) == [3]


def tied_rows() -> list[dict[str, Any]]:
    """fixture_rows with x s2 = [T, T, T]: x's s2 and s3 now tie on both shares."""
    rows = fixture_rows()
    for r in rows:
        if (r["arm"], r["seed"]) == ("x", 2):
            r["items"] = [T, T, T]
    return rows


def test_the_seed_neutral_gain_is_the_mean_over_the_final_ties() -> None:
    passes = fixture_passes(BLIND)
    blind = {
        p: {k: v.fraction([2, 3]) for k, v in sc.items()} for p, sc in passes.items()
    }
    ties = {("x", "p"): [2, 3], ("y", "p"): [2]}
    # Pass 1, x: mean(1/2, 1) - 1/2 = 1/4; y: s2 0 - 1/2 = -1/2.
    one = clip_judge_eval.expected_pass_gain(ties, blind[1], [1, 2, 3])
    assert one.diffs == {("x", "p"): F(1, 4), ("y", "p"): F(-1, 2)}
    # Pass 2, x: mean(0, 1) - 1/3 = 1/6; y: 1/2 - 1/3 = 1/6.
    two = clip_judge_eval.expected_pass_gain(ties, blind[2], [1, 2, 3])
    assert two.diffs == {("x", "p"): F(1, 6), ("y", "p"): F(1, 6)}


def test_the_report_gives_the_seed_neutral_rows() -> None:
    report = clip_judge_eval.build_report(
        tied_rows(), fixture_setup(), fixture_passes(BLIND)
    )
    # The rule picks x s2 (lowest of the tie): pass 1 0, pass 2 -1/3.
    # Seed-neutral: pass 1 (1/4 - 1/2) / 2 = -1/8; pass 2 (1/6 + 1/6) / 2 = 1/6.
    assert (
        "| seed-neutral: uniform over the final ties (expected) | -0.125 | +0.167 "
        "| +0.021 |" in report.text
    )
    # Always s1: pass 1 (-1/2 + 1/2) / 2 = 0; pass 2 (-1/3 - 1/3) / 2 = -1/3.
    assert "| always s1 | +0.000 | -0.333 | -0.167 |" in report.text
    assert "Ties: 2 of 2 prompt-arms tie on judge action share" in report.text
    assert "1 fall to the lowest-seed rule (0 of them to s1)" in report.text


def test_the_random_null_is_exact_on_a_hand_computed_case() -> None:
    passes = fixture_passes(BLIND)
    blind = {
        p: {k: v.fraction([2, 3]) for k, v in sc.items()} for p, sc in passes.items()
    }
    # Per seed, the mean over passes of (pick - seed mean):
    # x: s1 -5/12, s2 -1/6, s3 7/12; y: s1 1/12, s2 -1/6, s3 1/12.
    # G = (x + y) / 2 >= 5/24 needs x + y >= 5/12: only x = s3 does it,
    # with any y. 3 of 9 equally likely outcomes.
    arms = [("x", "p"), ("y", "p")]
    p = clip_judge_eval.random_null_p(arms, blind, [1, 2, 3], F(5, 24))
    assert p == F(1, 3)
    assert clip_judge_eval.random_null_p(arms, blind, [1, 2, 3], F(-10, 1)) == 1


def test_the_report_states_the_judges_leniency() -> None:
    report = clip_judge_eval.build_report(
        fixture_rows(), fixture_setup(), fixture_passes(BLIND)
    )
    # Judge, on the 5 known clips: 2 + 2 + 3 + 1 + 0 = 8 of 15 true.
    # Pass 1 on the same clips: 1 + 2 + 3 + 1 + 2 = 9; pass 2: 0+1+2+1+1 = 5.
    assert (
        "the judge marked 8/15 items true (0.533); the blind passes, on the "
        "same items: pass 1 9/15 (0.600), pass 2 5/15 (0.333)." in report.text
    )


# --- agreement (#1578 review, L4) --------------------------------------------


def test_agreement_and_kappa_on_a_hand_computed_case() -> None:
    report = clip_judge_eval.build_report(
        fixture_rows(), fixture_setup(), fixture_passes(BLIND)
    )
    # Pass 1, the 5 known clips. All items: x1 2, x2 1, x3 3, y2 3, y3 1 =
    # 10 of 15 agree; judge 8 true, blind 9 true: pe = (72 + 42) / 225, so
    # kappa = (150 - 114) / (225 - 114) = 36/111 = 0.324. Action items 2-3:
    # x1 1, x2 1, x3 2, y2 2, y3 1 = 7 of 10; judge 5 true, blind 4: pe 0.5,
    # kappa 0.4. An item filter off by one (items 1-2) gives 6 of 10.
    assert "| 1 | 15 | 10/15 (0.667) | 0.324 | 7/10 (0.700) | 0.400 |" in report.text


# --- sensitivity -------------------------------------------------------------


def test_sensitivity_without_shared_topics_and_leave_one_out() -> None:
    gains = {
        1: clip_judge_eval.PassGain(
            {("a", "p"): F(1, 2), ("a", "q"): F(0, 1), ("a", "r"): F(-1, 4)},
            F(0, 1),
            F(0, 1),
        ),
        2: clip_judge_eval.PassGain(
            {("a", "p"): F(1, 4), ("a", "q"): F(1, 4), ("a", "r"): F(-1, 4)},
            F(0, 1),
            F(0, 1),
        ),
    }
    lines = clip_judge_eval.sensitivity_lines(
        [("a", "p"), ("a", "q"), ("a", "r")], gains, ["r"], {}
    )
    text = "\n".join(lines)
    # Without r: pass 1 (1/2 + 0) / 2 = 1/4, pass 2 1/4; mean 1/4.
    assert "(r; 2 prompt-arms): G +0.250 / +0.250, mean +0.250." in text
    # Per arm (mean of passes): p 3/8, q 1/8, r -1/4. Leave p out: -1/16;
    # leave q out: 1/16; leave r out: 1/4.
    assert "Leave one prompt out: G from -0.062 to +0.250." in text
    assert "The top 3 prompt-arms give 0.250 of the 0.250 total" in text


# --- the run over a set: shared clips (#1578 review, M4) ----------------------


def test_a_set_that_holds_a_clip_of_its_disjoint_set_is_refused(tmp_path) -> None:
    dev = make_set(tmp_path, "dev")
    same = make_set(tmp_path, "test")  # the same clip bytes as dev
    test_set = dataclasses.replace(same, disjoint_from=(dev,))
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    fake = Fake(good())
    with pytest.raises(Refused, match=r"x p-s1 is x p-s1 of ab.json"):
        clip_judge_eval.run_set(
            "test",
            test_set,
            test_set.out,
            prompt,
            server=SERVER,
            model=MODEL,
            deps=fake.deps(),
        )
    assert fake.posts == []
    other = make_set(tmp_path, "test2", clip_prefix="fresh")
    clean = dataclasses.replace(other, disjoint_from=(dev,))
    clip_judge_eval.run_set(
        "test", clean, clean.out, prompt, server=SERVER, model=MODEL, deps=fake.deps()
    )
    assert len(fake.posts) == 4


def test_each_row_records_the_repo_commit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(clip_judge_eval, "repo_commit", lambda: "abc123-dirty")
    eval_set = make_set(tmp_path)
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    path = clip_judge_eval.run_set(
        "dev",
        eval_set,
        eval_set.out,
        prompt,
        server=SERVER,
        model=MODEL,
        deps=Fake(good()).deps(),
    )
    rows = clip_judge_eval.read_rows(path)
    assert {r["repo_commit"] for r in rows} == {"abc123-dirty"}


def test_run_set_stops_on_a_timeout_and_a_5xx(tmp_path) -> None:
    for n, fake in enumerate(
        (Fake(error=TimeoutError("slow")), Fake([HttpReply(502, b"bad gateway")]))
    ):
        eval_set = make_set(tmp_path, f"s{n}")
        prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
        with pytest.raises(Refused, match="rerun to resume"):
            clip_judge_eval.run_set(
                "dev",
                eval_set,
                eval_set.out,
                prompt,
                server=SERVER,
                model=MODEL,
                deps=fake.deps(),
            )
        path = eval_set.out / "eval.jsonl"
        assert not path.exists() or path.read_text() == ""


# --- repo_commit (#1578 review, L1) -------------------------------------------


def git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def test_an_untracked_running_script_makes_the_commit_dirty(tmp_path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "README").write_text("x")
    git(repo, "add", "README")
    git(repo, "commit", "-q", "-m", "init")
    script = repo / "judge.py"
    other = repo / "notes.txt"
    other.write_text("an untracked file that is not a running script")
    assert not clip_judge_eval.repo_commit(repo, [script]).endswith("-dirty")
    script.write_text("print()")  # untracked, as dev draft 1's code was
    assert clip_judge_eval.repo_commit(repo, [script]).endswith("-dirty")
    git(repo, "add", "judge.py")
    git(repo, "commit", "-q", "-m", "add")
    assert not clip_judge_eval.repo_commit(repo, [script]).endswith("-dirty")
    script.write_text("print(1)")  # tracked and changed
    assert clip_judge_eval.repo_commit(repo, [script]).endswith("-dirty")


# --- report_file reads each pass from its own directory (L4) ------------------


def test_report_file_reads_pass_1_from_scores_1(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(clip_judge_eval, "SETS", {})
    # Action items 2-3. Pass 1: x s2 is best (1 vs 0); pass 2: x s1 is best.
    scores = {
        1: {
            ("x", 1): [T, X, X],
            ("x", 2): [T, T, T],
            ("y", 1): [T, X, X],
            ("y", 2): [T, X, X],
        },
        2: {
            ("x", 1): [T, T, T],
            ("x", 2): [T, X, X],
            ("y", 1): [T, X, X],
            ("y", 2): [T, X, X],
        },
    }
    eval_set = make_set(tmp_path, scores=scores)
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    # The judge says x s2 is best and sees nothing in y.
    replies = [
        HttpReply(200, completion(json.dumps(reply_items(v))))
        for v in ([T, X, X], [T, T, T], [T, X, X], [T, X, X])
    ]
    path = clip_judge_eval.run_set(
        "dev",
        eval_set,
        eval_set.out,
        prompt,
        server=SERVER,
        model=MODEL,
        deps=Fake(replies).deps(),
    )
    report = clip_judge_eval.report_file(path, eval_set, tmp_path / "r" / "eval.md")
    # Pick x s2: pass 1 1 - 1/2 = +1/2; pass 2 0 - 1/2 = -1/2. y: 0 both.
    assert report.gains[1].diffs[("x", "p")] == F(1, 2)
    assert report.gains[2].diffs[("x", "p")] == F(-1, 2)


def test_report_file_refuses_an_existing_report(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(clip_judge_eval, "SETS", {})
    out_md = tmp_path / "r" / "eval.md"
    out_md.parent.mkdir()
    out_md.write_text("a record")
    eval_set = make_set(tmp_path)
    with pytest.raises(Refused, match="exists"):
        clip_judge_eval.report_file(tmp_path / "none.jsonl", eval_set, out_md)
    assert out_md.read_text() == "a record"


# --- the test-set guard (#1578 review, M2, M3, L2, L8) ------------------------


class RunSetCalled(Exception):
    """run_set was reached: the guard let the run through."""


@pytest.fixture
def guarded(tmp_path, monkeypatch, caplog) -> pathlib.Path:
    """A test set under tmp_path, and a run_set that raises if reached."""
    out = tmp_path / "test-out"
    test_set = clip_judge_eval.EvalSet(
        clip_judge_eval.SETS["test"].ab_file, tmp_path / "root", out
    )
    monkeypatch.setattr(clip_judge_eval, "SETS", {"test": test_set})

    def boom(*args: Any, **kw: Any) -> pathlib.Path:
        raise RunSetCalled

    monkeypatch.setattr(clip_judge_eval, "run_set", boom)
    caplog.set_level("ERROR")
    return out


def refused(caplog: pytest.LogCaptureFixture, argv: list[str], match: str) -> None:
    caplog.clear()
    assert clip_judge_eval.main(argv) == 2
    assert match in caplog.text, caplog.text


def test_the_guard_lets_the_pre_registered_run_through(guarded) -> None:
    # The positive control: without it, every refusal below could be vacuous.
    with pytest.raises(RunSetCalled):
        clip_judge_eval.main(["--set", "test"])


def test_the_guard_refuses_a_draft_prompt(guarded, tmp_path, caplog) -> None:
    draft = draft_prompt(tmp_path)
    refused(
        caplog,
        ["--set", "test", "--prompt-file", str(draft)],
        "runs only with the frozen prompt",
    )


def test_the_guard_refuses_the_frozen_prompt_at_another_path(
    guarded, tmp_path, caplog
) -> None:
    copy = tmp_path / "copy.json"
    shutil.copyfile(clip_judge.PROMPT_FILE, copy)
    assert clip_judge.load_prompt(copy).sha256 == clip_judge.FROZEN_SHA256
    refused(
        caplog,
        ["--set", "test", "--prompt-file", str(copy)],
        "runs only with the frozen prompt",
    )


def test_the_guard_refuses_another_out(guarded, tmp_path, caplog) -> None:
    refused(
        caplog,
        ["--set", "test", "--out", str(tmp_path / "elsewhere")],
        "writes only to",
    )


def test_the_guard_refuses_clips(guarded, caplog) -> None:
    refused(
        caplog,
        ["--set", "test", "--clips", "goat-scooter"],
        "--clips is for the dev set only",
    )


def test_the_guard_refuses_another_server_or_model(guarded, caplog) -> None:
    refused(
        caplog,
        ["--set", "test", "--server", "http://127.0.0.1:9000"],
        "runs only on http://10.0.0.2:8030/v1",
    )
    refused(caplog, ["--set", "test", "--model", "other-vlm"], "runs only with")
    # The pre-registered URL with or without /v1 and a slash is the same one.
    for server in ("http://10.0.0.2:8030/", "http://10.0.0.2:8030/v1"):
        with pytest.raises(RunSetCalled):
            clip_judge_eval.main(["--set", "test", "--server", server])


def test_the_guard_refuses_a_second_test_run(guarded, caplog) -> None:
    guarded.mkdir()
    (guarded / "eval.md").write_text("the first run's report")
    refused(caplog, ["--set", "test"], "the test set has run")


def test_reuse_needs_a_new_out(tmp_path, caplog) -> None:
    caplog.set_level("ERROR")
    jsonl = tmp_path / "eval.jsonl"
    jsonl.write_text("")
    refused(caplog, ["--set", "test", "--reuse", str(jsonl)], "--reuse needs --out")
    out = tmp_path / "old"
    out.mkdir()
    (out / "eval.md").write_text("a record")
    refused(
        caplog,
        ["--set", "test", "--reuse", str(jsonl), "--out", str(out)],
        "exists; give a new --out",
    )
    assert (out / "eval.md").read_text() == "a record"


# --- token logprobs (#1583) --------------------------------------------------


def lp_completion(
    verdicts: list[bool],
    lps: Mapping[int, tuple[float, float | None]],
    *,
    whys: list[str] | None = None,
    tail: str = "<|im_end|>",
    logprobs: bool = True,
) -> bytes:
    """A reply whose tokens carry logprobs. Each item's value is one token
    (" true" or " false"); `lps[n]` = (logprob of the chosen value, logprob of
    the other value or None when it is not in the top list)."""
    data = reply_items(verdicts)
    for n, why in enumerate(whys or [], 1):
        data["items"][n - 1]["why"] = why
    content = json.dumps(data)
    pieces = [p for p in re.split(r'("true":)( true| false)', content) if p]
    tokens = []
    item = 0
    for piece in pieces:
        if piece in (" true", " false"):
            item += 1
            chosen, other = lps.get(item, (0.0, -9.0))
            alt = " false" if piece == " true" else " true"
            top = [{"token": piece, "logprob": chosen}]
            if other is not None:
                top.append({"token": alt, "logprob": other})
            tokens.append({"token": piece, "logprob": chosen, "top_logprobs": top})
        else:
            tokens.append(
                {"token": piece, "logprob": 0.0, "top_logprobs": [{"token": piece}]}
            )
    if tail:
        tokens.append({"token": tail, "logprob": 0.0, "top_logprobs": []})
    choice: dict[str, Any] = {
        "message": {"role": "assistant", "content": content},
        "finish_reason": "stop",
    }
    if logprobs:
        choice["logprobs"] = {"content": tokens}
    return json.dumps({"choices": [choice], "usage": {}}).encode()


def test_logprobs_give_p_true_at_each_items_value_token(tmp_path) -> None:
    lps = {1: (-0.1, -2.4), 2: (-0.5, -1.0), 3: (-0.01, -5.0)}
    fake = Fake([HttpReply(200, lp_completion([T, X, T], lps))])
    result = run_judge(tmp_path, fake, logprobs=20)
    [(_, body, _)] = fake.posts
    assert body["logprobs"] is True and body["top_logprobs"] == 20
    assert result.items == (True, False, True)
    assert result.p_true is not None
    # True chosen: 1 / (1 + e^(lp_false - lp_true)).
    assert result.p_true[0] == pytest.approx(1 / (1 + math.exp(-2.3)))
    # False chosen at -0.5, true at -1.0.
    assert result.p_true[1] == pytest.approx(1 / (1 + math.exp(0.5)))
    assert result.p_true[2] == pytest.approx(1 / (1 + math.exp(-4.99)))
    assert result.p_missing == () and result.p_note is None


def test_a_missing_alternative_counts_as_probability_zero(tmp_path) -> None:
    lps = {1: (-0.1, None), 2: (-0.2, None), 3: (-0.3, -3.0)}
    fake = Fake([HttpReply(200, lp_completion([T, X, T], lps))])
    result = run_judge(tmp_path, fake, logprobs=5)
    assert result.p_true is not None
    assert result.p_true[:2] == (1.0, 0.0)
    assert result.p_missing == (1, 2)


def test_a_true_key_inside_a_why_string_is_not_an_item(tmp_path) -> None:
    whys = ['it says "true": true here', "plain", 'and "true": false']
    lps = {1: (-0.1, -3.0), 2: (-0.2, -2.0), 3: (-0.3, -1.0)}
    fake = Fake([HttpReply(200, lp_completion([T, X, T], lps, whys=whys))])
    result = run_judge(tmp_path, fake, logprobs=5)
    assert result.p_note is None
    assert result.p_true is not None
    assert result.p_true[0] == pytest.approx(1 / (1 + math.exp(-2.9)))
    text = json.dumps({"why": 'a "true": true', "true": False})
    assert clip_judge.value_offsets(text) == [text.rindex("false")]


def test_logprobs_absent_leave_the_verdicts_and_say_why(tmp_path) -> None:
    fake = Fake([HttpReply(200, lp_completion([T, X, T], {}, logprobs=False))])
    result = run_judge(tmp_path, fake, logprobs=5)
    assert result.outcome == clip_judge.OK
    assert result.items == (True, False, True)
    assert result.p_true == (None, None, None)
    assert result.p_note == "the reply carries no token logprobs"


def test_tokens_that_do_not_rebuild_the_reply_give_no_p_true(tmp_path) -> None:
    fake = Fake([HttpReply(200, lp_completion([T, X, T], {}, tail="extra text"))])
    result = run_judge(tmp_path, fake, logprobs=5)
    assert result.p_true == (None, None, None)
    assert result.p_note == "the tokens do not rebuild the reply text"


def test_a_value_split_across_tokens_is_none_for_that_item() -> None:
    content = json.dumps(reply_items([T, X]))
    cut = content.index(" true}") + 3  # " tr" | "ue}..."
    tokens: list[clip_judge.Token] = [
        (content[:cut], 0.0, []),
        (content[cut : content.index(" false")], 0.0, []),
        (content[content.index(" false") :], -0.1, [(" false", -0.1)]),
    ]
    # Rebuild: the last token holds " false}]}" (value plus suffix).
    got = clip_judge.item_p_true(content, tokens, [T, X])
    assert got.p_true[0] is None and got.p_true[1] == 0.0
    assert got.missing == (2,)
    assert got.logprobs == (None, (None, -0.1))
    assert got.note is not None and "split across tokens" in got.note


def test_without_logprobs_the_request_and_result_are_unchanged(tmp_path) -> None:
    fake = Fake([HttpReply(200, lp_completion([T, X, T], {}))])
    result = run_judge(tmp_path, fake)
    [(_, body, _)] = fake.posts
    assert "logprobs" not in body and "top_logprobs" not in body
    assert result.p_true is None and result.p_note is None


# --- selector v2 on the spent sets (#1583) -----------------------------------

#: Pass 1 blind action shares: x s1 0, s2 1/2, s3 1; pass 2: x s1 0, s2 0, s3 1.
#: x sample 0 is a full v1 tie; sample 1 drops s1. P(true) breaks the ties.
SPENT_X: dict[tuple[int, int], tuple[list[bool], list[float]]] = {
    (1, 0): ([T, T, T], [0.9, 0.9, 0.9]),  # act P sum 1.8
    (2, 0): ([T, T, T], [0.9, 0.9, 0.95]),  # 1.85
    (3, 0): ([T, T, T], [0.9, 0.99, 0.99]),  # 1.98 -> (b) picks s3
    (1, 1): ([T, T, X], [0.9, 0.9, 0.1]),  # 1.0
    (2, 1): ([T, T, T], [0.9, 0.9, 0.9]),  # 1.8 -> (b) picks s2
    (3, 1): ([T, T, T], [0.9, 0.8, 0.8]),  # 1.6
}


def spent_rows(set_name: str = "S") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in (1, 2, 3):
        for sample in (0, 1):
            items, probs = SPENT_X[(seed, sample)]
            rows.append({"arm": "x", "items": items, "p_true": probs})
            # y: every seed and sample alike, so every selector ties.
            rows.append({"arm": "y", "items": [X, X, X], "p_true": [0.1] * 3})
            for r in rows[-2:]:
                r.update(
                    set=set_name,
                    prompt="p",
                    seed=seed,
                    sample=sample,
                    outcome="ok",
                    checklist_size=3,
                    p_missing=[],
                    p_note=None,
                    seconds=6.0,
                )
    return rows


def spent_results() -> dict[str, clip_judge_eval.SelectorResult]:
    rows_by = {clip_judge_eval.spent_key(r): r for r in spent_rows()}
    spent = clip_judge_eval.SpentSet("S", fixture_setup(), fixture_passes(BLIND))
    results, arms, fallbacks = clip_judge_eval.spent_selectors(rows_by, spent, 2)
    assert arms == [("x", "p"), ("y", "p")] and fallbacks == 0
    return results


def test_v1_breaks_ties_by_expected_value_on_each_sample() -> None:
    v1 = spent_results()["v1"]
    # Sample 0: x ties on all 3 seeds -> diff 0. Sample 1: ties {2, 3}:
    # pass 1 mean(1/2, 1) - 1/2 = 1/4; pass 2 mean(0, 1) - 1/3 = 1/6.
    assert v1.gains[1].diffs[("x", "p")] == F(1, 8)
    assert v1.gains[2].diffs[("x", "p")] == F(1, 12)
    assert v1.gains[1].diffs[("y", "p")] == 0
    assert v1.tied == (2, 2)
    # The lowest-seed rule: sample 0 s1 (pass 1: -1/2), sample 1 s2 (0).
    assert v1.lowest is not None
    assert v1.lowest[1].diffs[("x", "p")] == F(-1, 4)


def test_selector_a_pools_the_samples_before_it_picks() -> None:
    a = spent_results()["a"]
    # Mean action share: s1 3/4, s2 1, s3 1; all-items: s2 = s3 -> tie {2, 3}.
    assert a.gains[1].diffs[("x", "p")] == F(1, 4)
    assert a.gains[2].diffs[("x", "p")] == F(1, 6)
    assert a.tied == (2,)  # x {2, 3}, and y


def test_selector_b_uses_p_true_from_one_sample_at_a_time() -> None:
    b = spent_results()["b"]
    # Sample 0 picks s3 (pass 1 +1/2, pass 2 +2/3); sample 1 picks s2
    # (pass 1 0, pass 2 -1/3). The mean over the samples:
    assert b.gains[1].diffs[("x", "p")] == F(1, 4)
    assert b.gains[2].diffs[("x", "p")] == F(1, 6)
    assert b.tied == (1, 1)


def test_selector_c_averages_the_p_sums_over_the_samples() -> None:
    c = spent_results()["c"]
    # Mean action P: s1 1.4, s2 1.825, s3 1.79 -> s2: pass 1 0, pass 2 -1/3.
    assert c.gains[1].diffs[("x", "p")] == 0
    assert c.gains[2].diffs[("x", "p")] == F(-1, 3)
    assert c.tied == (1,)


def test_an_exact_tie_left_is_a_uniform_pick_in_expectation() -> None:
    blind = {1: {("x", "p", s): F(s - 1, 2) for s in (1, 2, 3)}}
    runs: list[dict[tuple[str, str], dict[int, clip_judge_eval.SeedKey]]] = [
        {("x", "p"): {1: (0.5, 1.0), 2: (0.5, 1.0), 3: (0.25, 1.0)}}
    ]
    r = clip_judge_eval.selector_result("t", runs, blind, [1, 2, 3])
    # Uniform over {1, 2}: mean(0, 1/2) - mean(0, 1/2, 1) = 1/4 - 1/2.
    assert r.gains[1].diffs[("x", "p")] == F(-1, 4)
    assert r.tied == (1,)


def test_an_unknown_row_scores_zero_and_a_missing_p_falls_back() -> None:
    assert clip_judge_eval.p_scores(
        {"outcome": "unknown", "items": None, "checklist_size": 3}
    ) == ([0.0, 0.0, 0.0], 0)
    # A row without a full P(true) scores as unknown, not as its verdicts.
    assert clip_judge_eval.p_scores(
        {"outcome": "ok", "items": [T, X], "p_true": [None, 0.2]}
    ) == ([0.0, 0.0], 1)
    assert clip_judge_eval.p_scores(
        {"outcome": "ok", "items": [T, X], "p_true": None}
    ) == ([0.0, 0.0], 1)


def spent_sets() -> list[clip_judge_eval.SpentSet]:
    return [
        clip_judge_eval.SpentSet(name, fixture_setup(), fixture_passes(BLIND))
        for name in ("1562", "1567")
    ]


def test_the_spent_report_states_the_gate_and_the_spent_caveat() -> None:
    rows = spent_rows("1562") + spent_rows("1567")
    report = clip_judge_eval.build_spent_report(rows, spent_sets(), 2)
    # (a): pass 1 (1/4 + 0) / 2 = 1/8, pass 2 1/12; mean 5/48 = +0.104.
    assert report.results["1567"]["a"].g == F(5, 48)
    assert report.best == "a" and report.passed
    assert "**Gate: PASS.** The best selector is (a)" in report.text
    assert "in-sample choice" in report.text
    # Flips: x s1 item 3 flips between the samples; 9 x-items + 9 y-items.
    assert "| #1567 | 18 | 1 | 0.056 |" in report.text
    assert report.summary["gate"]["verdict"] == "PASS"


def test_the_spent_gate_fails_below_the_bar(monkeypatch) -> None:
    monkeypatch.setattr(clip_judge_eval, "SPENT_GATE", Fraction(1, 2))
    rows = spent_rows("1562") + spent_rows("1567")
    report = clip_judge_eval.build_spent_report(rows, spent_sets(), 2)
    assert not report.passed
    assert "**Gate: FAIL.**" in report.text


def test_calibration_on_a_hand_computed_case() -> None:
    scores = {("x", "p", 1): rewrite_ab.Score({1: True, 2: False})}
    rows = [{"arm": "x", "prompt": "p", "seed": 1, "outcome": "ok"}]
    rows[0].update(items=[T, T], p_true=[0.8, 0.6])
    c = clip_judge_eval.calibration(rows, scores)
    assert (c.n_true, c.n_false) == (1, 1)
    assert c.mean_p_true == pytest.approx(0.8)
    assert c.mean_p_false == pytest.approx(0.6)
    assert c.brier_p == pytest.approx((0.04 + 0.36) / 2)
    assert c.brier_bool == pytest.approx(0.5)


# --- the spent run (#1583) ---------------------------------------------------


def test_run_spent_is_sample_major_resumable_and_records_p_true(
    tmp_path, monkeypatch
) -> None:
    sets = (
        ("1562", make_set(tmp_path, "a", "ca")),
        ("1567", make_set(tmp_path, "b", "cb")),
    )
    monkeypatch.setattr(clip_judge_eval, "SPENT_SETS", sets)
    monkeypatch.setattr(clip_judge_eval, "OUT_ROOT", tmp_path / "1578")
    prompt = clip_judge.load_prompt(draft_prompt(tmp_path))
    reply = HttpReply(200, lp_completion([T, X, T], {1: (-0.1, -2.0)}))
    out = tmp_path / "1583"
    fake = Fake([reply] * 8)
    # Two samples of 8 clips; stop after 8 requests (the fake runs dry).
    with pytest.raises(IndexError):
        clip_judge_eval.run_spent(
            out,
            prompt,
            server=SERVER,
            model=MODEL,
            samples=2,
            logprobs=5,
            deps=fake.deps(),
        )
    rows = clip_judge_eval.read_rows(out / "eval.jsonl")
    assert len(rows) == 8 and {r["sample"] for r in rows} == {0}
    assert [r["set"] for r in rows] == ["1562"] * 4 + ["1567"] * 4
    assert rows[0]["p_true"][0] == pytest.approx(1 / (1 + math.exp(-1.9)))
    assert rows[0]["logprobs"] == 5
    again = Fake([reply] * 8)
    clip_judge_eval.run_spent(
        out,
        prompt,
        server=SERVER,
        model=MODEL,
        samples=2,
        logprobs=5,
        deps=again.deps(),
    )
    assert len(again.posts) == 8
    rows = clip_judge_eval.read_rows(out / "eval.jsonl")
    assert sorted({clip_judge_eval.spent_key(r) for r in rows}) == sorted(
        clip_judge_eval.spent_key(r) for r in rows
    )
    assert len(rows) == 16
    # Another logprobs setting cannot share the file.
    with pytest.raises(Refused, match="logprobs 5, not 0"):
        clip_judge_eval.run_spent(
            out,
            prompt,
            server=SERVER,
            model=MODEL,
            samples=2,
            logprobs=0,
            deps=Fake([]).deps(),
        )


def test_the_spent_out_guard_refuses_the_1578_tree_and_the_set_roots() -> None:
    for record in (
        clip_judge_eval.OUT_ROOT,
        clip_judge_eval.OUT_ROOT / "test",
        clip_judge_eval.OUT_ROOT / "spent",
        clip_judge_eval.SETS["dev"].root / "x",
        clip_judge_eval.SETS["test"].root,
    ):
        with pytest.raises(Refused, match="a record"):
            clip_judge_eval.refuse_spent_out(record)
    clip_judge_eval.refuse_spent_out(clip_judge_eval.SPENT_OUT)


def test_main_spent_refuses_the_1578_out_before_any_request(
    monkeypatch, caplog
) -> None:
    def boom(*args: Any, **kw: Any) -> Any:
        raise AssertionError("no request may be sent")

    monkeypatch.setattr(clip_judge, "judge", boom)
    caplog.set_level("ERROR")
    refused(
        caplog,
        ["--set", "spent", "--out", str(clip_judge_eval.OUT_ROOT / "test")],
        "a record",
    )


def test_main_spent_refuses_a_draft_prompt(tmp_path, caplog) -> None:
    caplog.set_level("ERROR")
    refused(
        caplog,
        ["--set", "spent", "--prompt-file", str(draft_prompt(tmp_path))],
        "runs only with the frozen prompt",
    )


def test_the_1578_guard_still_refuses_a_second_test_run_after_1583(
    guarded, caplog
) -> None:
    # #1583 added --set spent; the #1578 test-set guard must not weaken.
    guarded.mkdir()
    (guarded / "eval.md").write_text("the first run's report")
    refused(caplog, ["--set", "test"], "the test set has run")
    refused(caplog, ["--set", "test", "--samples", "3"], "for --set spent only")


# --- the #1583 review fixes --------------------------------------------------


def test_the_qwen_token_split_with_a_decoy_on_the_key_token() -> None:
    """The tokens vLLM 0.32 gave for Qwen3.6: the key `true` is its own token,
    and its top list holds a decoy `false`. Only the value token counts."""
    pieces: list[clip_judge.Token] = [
        ('{"items": [{"n": 1, "why": "s01: a dog",', 0.0, []),
        (' "', 0.0, []),
        ("true", -0.01, [("true", -0.01), ("false", -0.2)]),  # the key: a decoy
        ('":', 0.0, []),
        (" true", -0.3, [(" true", -0.3), (" false", -1.5)]),
        ("},", 0.0, []),
        (' {"n": 2, "why": "s02: no ball",', 0.0, []),
        (' "', 0.0, []),
        ("true", 0.0, [("true", 0.0), ("false", -0.1)]),
        ('":', 0.0, []),
        (" false", -0.05, [(" false", -0.05), (" true", -3.0)]),
        ("}]}", 0.0, []),
        ("<|im_end|>", 0.0, []),
    ]
    content = "".join(t[0] for t in pieces[:-1])
    verdicts, _ = clip_judge.parse_verdicts(content, 2)
    got = clip_judge.item_p_true(content, pieces, verdicts)
    assert got.note is None and got.missing == ()
    assert got.p_true[0] == pytest.approx(1 / (1 + math.exp(-1.2)))
    assert got.p_true[1] == pytest.approx(1 / (1 + math.exp(2.95)))
    assert got.logprobs == ((-0.3, -1.5), (-3.0, -0.05))


def test_the_sigmoid_never_overflows() -> None:
    # vLLM writes -9999.0 for a -inf logprob; exp(9999) overflows.
    assert clip_judge.p_from_logprobs(0.0, -9999.0) == pytest.approx(1.0)
    assert clip_judge.p_from_logprobs(-9999.0, 0.0) == pytest.approx(0.0)
    assert clip_judge.p_from_logprobs(0.0, float("-inf")) == pytest.approx(1.0)
    assert clip_judge.p_from_logprobs(float("-inf"), 0.0) == pytest.approx(0.0)
    assert clip_judge.p_from_logprobs(-1e308, 1e308) == pytest.approx(0.0)


def test_extreme_or_nan_logprobs_never_raise(tmp_path) -> None:
    lps = {1: (0.0, -9999.0), 2: (-1e308, 1e308), 3: (0.0, None)}
    fake = Fake([HttpReply(200, lp_completion([T, X, T], lps))])
    result = run_judge(tmp_path, fake, logprobs=5)
    assert result.outcome == clip_judge.OK and result.p_true is not None
    assert result.p_true[0] == pytest.approx(1.0)
    nan = lp_completion([T, X, T], {}).replace(b'"logprob": 0.0', b'"logprob": NaN')
    fake = Fake([HttpReply(200, nan)])
    result = run_judge(tmp_path, fake, logprobs=5)
    assert result.outcome == clip_judge.OK
    assert result.p_note == "the reply carries no token logprobs"


def test_true_pairs_inside_a_thinking_block_are_not_items() -> None:
    reply = json.dumps(reply_items([T, X]))
    think = '<think>maybe {"true": false} or "true": true</think>\n'
    content = think + reply
    tokens: list[clip_judge.Token] = [(think, 0.0, [])]
    pos = 0
    for value in (" true", " false"):
        at = reply.index(value, pos)
        other = " false" if value == " true" else " true"
        tokens.append((reply[pos:at], 0.0, []))
        tokens.append((value, -0.2, [(value, -0.2), (other, -2.0)]))
        pos = at + len(value)
    tokens.append((reply[pos:], 0.0, []))
    got = clip_judge.item_p_true(content, tokens, [T, X])
    assert got.note is None
    assert got.p_true[0] == pytest.approx(1 / (1 + math.exp(-1.8)))
    assert got.p_true[1] == pytest.approx(1 / (1 + math.exp(1.8)))


def test_rows_without_p_true_never_pass_through_b_or_c(monkeypatch) -> None:
    rows = spent_rows("1562") + spent_rows("1567")
    for r in rows:
        r["p_true"] = None
    report = clip_judge_eval.build_spent_report(rows, spent_sets(), 2)
    assert report.summary["gate"]["candidates"] == ["a"]
    assert report.summary["gate"]["rows_without_p_true"] == 24
    assert "| b | not a candidate: no P(true) in 24 rows |" in report.text
    # Scored as unknown: every seed ties at 0, so (b) is a uniform pick.
    assert report.results["1567"]["b"].g == 0
    assert report.best == "a"
    # With (a) below the bar, nothing passes.
    monkeypatch.setattr(clip_judge_eval, "SPENT_GATE", Fraction(1, 2))
    report = clip_judge_eval.build_spent_report(rows, spent_sets(), 2)
    assert not report.passed
    assert "**Gate: FAIL.** None of (a) reaches +0.500 on #1567" in report.text
    assert "v1 is the reference, not a candidate." in report.text


def test_the_report_gives_each_runs_g() -> None:
    results = spent_results()
    # (b): sample 0 x +1/2 / +2/3 -> mean over arms 1/4, 1/3 -> 7/24;
    # sample 1 x 0 / -1/3 -> 0, -1/6 -> -1/12.
    assert results["b"].run_g == (F(7, 24), F(-1, 12))


def spent_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    sets = (
        ("1562", make_set(tmp_path, "a", "ca")),
        ("1567", make_set(tmp_path, "b", "cb")),
    )
    monkeypatch.setattr(clip_judge_eval, "SPENT_SETS", sets)
    monkeypatch.setattr(clip_judge_eval, "OUT_ROOT", tmp_path / "1578")
    monkeypatch.setattr(clip_judge_eval, "SPENT_OUT", tmp_path / "1583")
    return clip_judge.load_prompt(draft_prompt(tmp_path))


def run_two(out: pathlib.Path, prompt: Any, **kw: Any) -> None:
    reply = HttpReply(200, lp_completion([T, X, T], {}))
    args: dict[str, Any] = {
        "server": SERVER,
        "model": MODEL,
        "samples": 1,
        "logprobs": 5,
        "deps": Fake([reply] * 8).deps(),
    }
    args.update(kw)
    clip_judge_eval.run_spent(out, prompt, **args)


def test_a_finished_spent_run_is_never_judged_or_reported_again(
    tmp_path, monkeypatch
) -> None:
    prompt = spent_env(tmp_path, monkeypatch)
    out = tmp_path / "1583"
    run_two(out, prompt)
    rows = clip_judge_eval.read_rows(out / "eval.jsonl")
    assert rows[0]["samples"] == 1
    assert rows[0]["p_logprobs"][0] == [0.0, -9.0]
    (out / "eval.md").write_text("the record")
    with pytest.raises(Refused, match="that run is finished"):
        run_two(out, prompt, deps=Fake([]).deps())
    with pytest.raises(Refused, match="that run is finished"):
        run_two(out, prompt, samples=2, deps=Fake([]).deps())
    assert (out / "eval.md").read_text() == "the record"


def test_a_resume_refuses_other_samples_model_or_server(tmp_path, monkeypatch) -> None:
    prompt = spent_env(tmp_path, monkeypatch)
    out = tmp_path / "1583" / "run"
    run_two(out, prompt)
    with pytest.raises(Refused, match="samples 1"):
        run_two(out, prompt, samples=2, deps=Fake([]).deps())
    with pytest.raises(Refused, match="model"):
        run_two(out, prompt, model="other", deps=Fake([]).deps())
    with pytest.raises(Refused, match="server"):
        run_two(out, prompt, server="http://127.0.0.1:1", deps=Fake([]).deps())
    # Rows from before #1583's review carry no `samples`: their index counts.
    path = out / "eval.jsonl"
    old = [dict(r, sample=2) for r in clip_judge_eval.read_rows(path)]
    for r in old:
        del r["samples"]
    path.write_text("".join(json.dumps(r) + "\n" for r in old))
    with pytest.raises(Refused, match="sample index 2"):
        run_two(out, prompt, samples=2, deps=Fake([]).deps())


def test_the_spent_run_writes_only_to_its_tree_or_a_new_dir(
    tmp_path, monkeypatch
) -> None:
    prompt = spent_env(tmp_path, monkeypatch)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("someone else's")
    with pytest.raises(Refused, match="give a new or empty --out"):
        run_two(busy, prompt, deps=Fake([]).deps())
    empty = tmp_path / "empty"
    empty.mkdir()
    run_two(empty, prompt)  # new and empty: allowed
    run_two(empty, prompt, deps=Fake([]).deps())  # a partial run resumes


def test_spent_flags_are_refused_outside_spent_and_logprobs_bounded(
    tmp_path, caplog
) -> None:
    caplog.set_level("ERROR")
    refused(caplog, ["--set", "dev", "--samples", "2"], "for --set spent only")
    refused(caplog, ["--set", "test", "--logprobs", "5"], "for --set spent only")
    for n in ("0", "21"):
        refused(
            caplog,
            ["--set", "spent", "--logprobs", n, "--out", str(tmp_path / "x")],
            "--logprobs must be 1 to 20",
        )
