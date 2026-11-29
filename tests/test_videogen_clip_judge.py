"""scripts/videogen/clip_judge.py and clip_judge_eval.py (#1578).

Nothing here reaches a server or reads ~/bench-logs: the fake is at the HTTP
boundary (`Deps.post`), and the clips, frames and blind scores are small
files under tmp_path.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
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


def test_a_timeout_is_unknown_and_no_connection_is_error(tmp_path) -> None:
    result = run_judge(tmp_path, Fake(error=TimeoutError("slow")))
    assert result.outcome == clip_judge.UNKNOWN
    result = run_judge(tmp_path, Fake(error=ConnectionRefusedError("down")))
    assert result.outcome == clip_judge.ERROR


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


def make_set(tmp_path: pathlib.Path) -> clip_judge_eval.EvalSet:
    """An A/B file, its prompts, and runs with frames for arms x and y."""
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
            clip = f"clip{arm}{seed}".encode()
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


def test_the_test_set_refuses_an_unfrozen_prompt(tmp_path, monkeypatch) -> None:
    draft = draft_prompt(tmp_path)
    monkeypatch.setattr(clip_judge, "FROZEN_SHA256", "0" * 64)
    assert clip_judge_eval.main(["--set", "test", "--prompt-file", str(draft)]) == 2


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
