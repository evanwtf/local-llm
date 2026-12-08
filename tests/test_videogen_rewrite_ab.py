"""scripts/videogen/rewrite_ab.py: the prompt-rewrite A/B (#1562).

The LLM, the clip server, the token counter and frames.py are fakes. The A/B
file, the meme prompts and judge.py are real: one test blinds the fake runs
with `judge.blind` and checks that each clip is judged on the short
prompt's checklist.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import itertools
import json
import pathlib
import sys
from typing import Any

import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import extend_prompt, judge, make_clip, rewrite_ab
from videogen.common import Refused

NAMES = [
    "corgi-surf",
    "cat-laptop",
    "raccoon-dj",
    "hamster-chef",
    "retriever-cape",
    "penguin-sled",
]
MEME = rewrite_ab.AB_FILE.parent / "prompts" / "meme-v1.json"


def counts(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
    """The Counter shape: one token per word, plus the end token."""
    return [len(t.split()) + 1 for t in texts]


def long_form(short: str, seed: int, tag: str = "") -> str:
    return f"Sunset, wide shot{tag}, seed {seed}. {short}, in detail."


def fake_extend(
    calls: list[dict[str, Any]], fail_at: int | None = None, tag: str = ""
) -> Any:
    def extend(prompt: str, **kw: Any) -> extend_prompt.Rewrite:
        calls.append({"prompt": prompt, **kw})
        if len(calls) - 1 == fail_at:
            return extend_prompt.Rewrite(
                "timeout", prompt, None, kw["seed"], 300.0, None, None, None, "slow"
            )
        return extend_prompt.Rewrite(
            "ok",
            prompt,
            long_form(prompt, kw["seed"], tag),
            kw["seed"],
            4.5,
            900,
            60,
            "stop",
            None,
        )

    return extend


def fake_get(url: str, timeout: float) -> str | None:
    if url.endswith("/version"):
        return json.dumps({"version": "0.99.1"})
    return json.dumps({"data": [{"id": "some/instruct-model"}]})


@pytest.fixture
def setup() -> rewrite_ab.Setup:
    return rewrite_ab.load_setup()


def store(
    setup: rewrite_ab.Setup, root: pathlib.Path, tag: str = ""
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    rc = rewrite_ab.make_rewrites(
        setup,
        root=root,
        server="http://127.0.0.1:9000/",
        model="some/instruct-model",
        extend=fake_extend(calls, tag=tag),
        count_tokens=counts,
        get=fake_get,
    )
    assert rc == 0
    return calls


class FakeClips:
    """make_clip and frames.py: each clip gets unique bytes."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.frames: list[pathlib.Path] = []
        self.fail_at = fail_at
        self.n = itertools.count()

    def clip(self, prompt: str, **kw: Any) -> make_clip.Result:
        n = next(self.n)
        self.calls.append({"prompt": prompt, **kw})
        if n == self.fail_at:
            return make_clip.Result("server_down", kw["seed"], None, None, "down")
        out: pathlib.Path = kw["out_dir"]
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"clip{n}-{len(prompt)}-s{kw['seed']}.mp4"
        path.write_bytes(f"mp4 {n} {prompt}".encode())
        return make_clip.Result("ok", kw["seed"], path, 100.0 + n, None)

    def run_frames(self, clip: pathlib.Path, out: pathlib.Path, overwrite: bool) -> int:
        self.frames.append(out)
        out.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for i, name in enumerate(("s01.jpg", "s02.jpg", "strip.jpg")):
            buf = io.BytesIO()
            size = (64, 18) if name == "strip.jpg" else (32, 18)
            Image.new("RGB", size, (i * 50, 100, 150)).save(buf, format="JPEG")
            data = buf.getvalue()
            (out / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        meta = {
            "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "outputs_sha256": hashes,
        }
        (out / "meta.json").write_text(json.dumps(meta))
        return 0

    def deps(self, count: Any = counts) -> rewrite_ab.ClipDeps:
        return rewrite_ab.ClipDeps(
            clip=self.clip, frames=self.run_frames, count_tokens=count
        )


# --- the A/B file and its prompts --------------------------------------------


def test_the_ab_is_six_meme_prompts_three_seeds_two_arms(setup) -> None:
    assert setup.version == "rewrite-ab-v1"
    assert setup.status == "locked"
    assert setup.prompts_version == "meme-v1"
    assert list(setup.prompts) == NAMES
    assert setup.seeds == [1, 2, 3]
    assert len(setup.pairs()) == 18
    # The #1559 test prompts, word for word.
    assert setup.prompts["corgi-surf"] == "a corgi in sunglasses surfs a wave at sunset"
    assert setup.prompts["cat-laptop"] == (
        "a cat in a business suit slams a laptop shut and storms out of a meeting room"
    )
    assert setup.prompts["raccoon-dj"] == (
        "a raccoon DJ scratches vinyl at a neon nightclub while the crowd cheers"
    )
    assert setup.actions["cat-laptop"] == [6, 7, 8, 9]
    assert setup.sizes["cat-laptop"] == 10


def test_an_ab_file_with_other_arms_is_refused(tmp_path) -> None:
    data = json.loads(rewrite_ab.AB_FILE.read_text())
    data["arms"]["rewrite"]["prompt"] = "raw"
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "meme-v1.json").write_text(MEME.read_text())
    path = tmp_path / "ab.json"
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="must send the rewrite prompt"):
        rewrite_ab.load_setup(path)


def test_action_items_out_of_range_are_refused(tmp_path) -> None:
    (tmp_path / "prompts").mkdir()
    meme = json.loads(MEME.read_text())
    meme["clips"][0]["action_items"] = [99]
    (tmp_path / "prompts" / "meme-v1.json").write_text(json.dumps(meme))
    path = tmp_path / "ab.json"
    path.write_text(rewrite_ab.AB_FILE.read_text())
    with pytest.raises(Refused, match="action_items"):
        rewrite_ab.load_setup(path)


# --- rewrite -----------------------------------------------------------------


def test_rewrite_stores_one_rewrite_per_prompt_and_seed(setup, tmp_path) -> None:
    calls = store(setup, tmp_path)
    assert [(c["prompt"], c["seed"]) for c in calls] == [
        (setup.prompts[n], s) for n, s in setup.pairs()
    ]
    assert all(c["log"] == tmp_path / "rewrites.jsonl" for c in calls)
    data = json.loads((tmp_path / "rewrites.json").read_text())
    assert data["ab"] == "rewrite-ab-v1"
    assert data["prompts_sha256"] == setup.prompts_sha256
    assert data["upstream_commit"] == "1ea34ff48f87168174e12956e200b1d908b1c5ff"
    assert data["server"] == "http://127.0.0.1:9000"
    row = data["rewrites"]["corgi-surf"]["2"]
    assert row["original"] == setup.prompts["corgi-surf"]
    assert row["rewrite"] == long_form(setup.prompts["corgi-surf"], 2)
    assert row["seed"] == 2
    assert row["seconds"] == 4.5
    assert row["t5_tokens"] == len(row["rewrite"].split()) + 1
    assert sum(len(v) for v in data["rewrites"].values()) == 18


def test_rewrite_records_the_engine_and_the_sampling_fields(setup, tmp_path) -> None:
    store(setup, tmp_path)
    data = json.loads((tmp_path / "rewrites.json").read_text())
    assert data["model"] == "some/instruct-model"
    assert data["engine"] == {
        "version_endpoint": "/version",
        "version": "0.99.1",
        "served_models": ["some/instruct-model"],
    }
    req = data["request"]
    assert req["max_tokens"] == 512
    assert req["temperature"] is None and req["top_p"] is None
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert "generation_config" in data["sampling_note"]


def test_rewrite_refuses_to_replace_the_stored_rewrites(setup, tmp_path) -> None:
    store(setup, tmp_path)
    before = (tmp_path / "rewrites.json").read_bytes()
    with pytest.raises(Refused, match="exists"):
        store(setup, tmp_path)
    assert (tmp_path / "rewrites.json").read_bytes() == before


def test_one_failed_rewrite_stores_nothing(setup, tmp_path) -> None:
    calls: list[dict[str, Any]] = []
    rc = rewrite_ab.make_rewrites(
        setup,
        root=tmp_path,
        server="http://x",
        model="m",
        extend=fake_extend(calls, fail_at=7),
        count_tokens=counts,
        get=fake_get,
    )
    assert rc == 1
    assert len(calls) == 8
    assert not (tmp_path / "rewrites.json").exists()


def test_a_rewrite_over_the_token_cap_stores_nothing(setup, tmp_path) -> None:
    def count(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        return [600 if "seed 3" in t else 20 for t in texts]

    rc = rewrite_ab.make_rewrites(
        setup,
        root=tmp_path,
        server="http://x",
        model="m",
        extend=fake_extend([]),
        count_tokens=count,
        get=fake_get,
    )
    assert rc == 1
    assert not (tmp_path / "rewrites.json").exists()


def test_no_counter_refuses_before_the_llm_works(setup, tmp_path) -> None:
    def no_counter(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        raise Refused("no python at the venv")

    calls: list[dict[str, Any]] = []
    with pytest.raises(Refused, match="no python"):
        rewrite_ab.make_rewrites(
            setup,
            root=tmp_path,
            server="http://x",
            model="m",
            extend=fake_extend(calls),
            count_tokens=no_counter,
            get=fake_get,
        )
    assert calls == []


# --- clips -------------------------------------------------------------------


def test_clips_without_rewrites_are_refused(setup, tmp_path) -> None:
    fake = FakeClips()
    with pytest.raises(Refused, match="rewrite_ab.py rewrite"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_rewrites_for_other_prompts_are_refused(setup, tmp_path) -> None:
    store(setup, tmp_path)
    path = tmp_path / "rewrites.json"
    data = json.loads(path.read_text())
    data["rewrites"]["cat-laptop"]["2"]["original"] = "a cat"
    path.write_text(json.dumps(data))
    fake = FakeClips()
    with pytest.raises(Refused, match="cat-laptop"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_a_rewrite_over_the_token_cap_stops_before_any_clip(setup, tmp_path) -> None:
    store(setup, tmp_path)
    fake = FakeClips()

    def count(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        return [600 if t.startswith("Sunset") else 10 for t in texts]

    with pytest.raises(Refused, match="600 tokens"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps(count))
    assert fake.calls == []


def test_clips_makes_both_arms_with_the_same_seeds(setup, tmp_path) -> None:
    store(setup, tmp_path)
    fake = FakeClips()
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps()) == 0
    assert len(fake.calls) == 36
    first, second, fourth = fake.calls[0], fake.calls[1], fake.calls[3]
    short = setup.prompts["corgi-surf"]
    assert first["prompt"] == short and first["seed"] == 1
    assert first["source_prompt"] is None
    assert second["prompt"] == long_form(short, 1) and second["seed"] == 1
    assert second["source_prompt"] == short
    # Each seed gets its own rewrite.
    assert fourth["prompt"] == long_form(short, 2) and fourth["seed"] == 2
    assert all(c["out_dir"] == tmp_path / "clips" for c in fake.calls)
    # make_clip's own rewrite (#1566) is off: the raw arm stays raw.
    assert all(c["rewrite"] is None for c in fake.calls)
    # The FastWan arm, pinned: not the arm of whichever unit holds the head.
    assert all(c["arm"] == "fastwan-t2v" for c in fake.calls)
    run = json.loads(
        (tmp_path / "out" / "rewrite" / "corgi-surf-s1" / "run.json").read_text()
    )
    assert run["status"] == "ok"
    assert run["arms_status"] == "locked"
    assert run["ab"] == "rewrite-ab-v1"
    assert run["video_arm"] == "fastwan-t2v"
    assert run["prompt"] == long_form(short, 1)
    assert run["source_prompt"] == short
    assert run["prompt_tokens"] == len(long_form(short, 1).split()) + 1
    assert (
        run["rewrites_sha256"]
        == hashlib.sha256((tmp_path / "rewrites.json").read_bytes()).hexdigest()
    )
    clip = tmp_path / "out" / "rewrite" / "corgi-surf-s1" / "clip.mp4"
    assert run["clip_sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert clip.samefile(tmp_path / "clips" / run["clip_file"])
    assert len(fake.frames) == 36


def test_a_second_run_resumes_and_makes_nothing_twice(setup, tmp_path) -> None:
    store(setup, tmp_path)
    first = FakeClips(fail_at=5)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=first.deps()) == 1
    assert len(first.calls) == 6
    second = FakeClips()
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=second.deps()) == 0
    assert len(second.calls) == 36 - 5
    # Frames already made for a clip are not made again.
    assert len(second.frames) == 36 - 5


def test_new_rewrites_do_not_resume_onto_clips_of_old_ones(setup, tmp_path) -> None:
    """Review M1: rename rewrites.json, rewrite again, rerun clips. The old
    clips must not count as this A/B's."""
    store(setup, tmp_path)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps()) == 0
    (tmp_path / "rewrites.json").rename(tmp_path / "rewrites-old.json")
    store(setup, tmp_path, tag=" (new)")
    fake = FakeClips()
    with pytest.raises(Refused, match="raw/corgi-surf-s1 was made with another"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []
    # A rewrite run differs in its prompt too.
    run_dir = tmp_path / "out" / "rewrite" / "corgi-surf-s1"
    run = json.loads((run_dir / "run.json").read_text())
    expect = {k: run[k] for k in rewrite_ab.SAME}
    expect["prompt"] = long_form(setup.prompts["corgi-surf"], 1, " (new)")
    with pytest.raises(Refused, match="another prompt than"):
        rewrite_ab.run_state(run_dir, expect)
    assert rewrite_ab.run_state(run_dir, {k: run[k] for k in rewrite_ab.SAME}) == "good"


def test_the_same_text_in_a_new_rewrites_file_still_refuses(setup, tmp_path) -> None:
    """Same prompts, new file: the run records the file it came from."""
    store(setup, tmp_path)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps()) == 0
    path = tmp_path / "rewrites.json"
    data = json.loads(path.read_text())
    data["made"] = "2026-11-29T00:00:00-0500"
    path.unlink()
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="rewrites_sha256"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps())


def test_a_run_dir_in_a_bad_state_stops_the_clips(setup, tmp_path) -> None:
    store(setup, tmp_path)
    bad = tmp_path / "out" / "raw" / "corgi-surf-s1"
    bad.mkdir(parents=True)
    (bad / "clip.mp4").write_bytes(b"half a clip")
    fake = FakeClips()
    with pytest.raises(Refused, match="not good"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_a_second_clips_run_is_refused_while_one_holds_the_lock(
    setup, tmp_path
) -> None:
    store(setup, tmp_path)
    fake = FakeClips()
    with (tmp_path / "clips.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(Refused, match="another `clips` run"):
            rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []
    # Released: the next run goes ahead.
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps()) == 0


@pytest.mark.parametrize("meta", ["not json", "[1, 2]", None])
def test_broken_frames_are_made_again(setup, tmp_path, meta) -> None:
    store(setup, tmp_path)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps()) == 0
    path = tmp_path / "frames-out" / "raw" / "corgi-surf-s1" / "meta.json"
    if meta is None:
        path.unlink()
    else:
        path.write_text(meta)
    fake = FakeClips()
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps()) == 0
    assert fake.calls == []
    assert fake.frames == [path.parent]


def test_the_judge_reads_the_ab_as_two_arms_on_the_short_checklists(
    setup, tmp_path
) -> None:
    root = tmp_path / "ab"
    store(setup, root)
    assert rewrite_ab.run_clips(setup, root=root, deps=FakeClips().deps()) == 0
    out = tmp_path / "blind-1562-1"
    order = judge.blind([rewrite_ab.RAW, rewrite_ab.REWRITE], out=out, root=root)
    assert list(order) == NAMES
    assert all(len(ids) == 6 for ids in order.values())  # 3 seeds x 2 arms
    key = json.loads((root / "judge" / "keys" / "blind-1562-1.json").read_text())
    assert key["prompts"] == "meme-v1"
    meme = json.loads(MEME.read_text())
    by_name = {c["name"]: c for c in meme["clips"]}
    text = (out / "cat-laptop" / "PROMPT.md").read_text()
    for line in by_name["cat-laptop"]["checklist"]:
        assert line in text
    # Neither the arm nor the prompt sent reaches the judge.
    assert "rewrite" not in text and "Sunset" not in text
    assert {r["arm"] for r in key["runs"].values()} == {"raw", "rewrite"}


def test_times_lists_rewrite_and_clip_seconds(setup, tmp_path) -> None:
    store(setup, tmp_path)
    rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps())
    lines = rewrite_ab.times(setup, tmp_path)
    assert lines[0].startswith("| prompt | rewrite s, mean")
    # corgi-surf: raw clips are calls 0, 2, 4 -> 100, 102, 104 s.
    assert lines[2].startswith("| corgi-surf | 4.5 | ")
    assert "| 102.0 (104.0), n=3 | 103.0 (105.0), n=3 |" in lines[2]


# --- report ------------------------------------------------------------------


def write_scores(
    setup: rewrite_ab.Setup,
    root: pathlib.Path,
    scores: pathlib.Path,
    truths: Any,
) -> None:
    """A fake ingested pass: truths(arm, name, seed, n) -> the item's verdict."""
    for name, seed in setup.pairs():
        for arm in ("raw", "rewrite"):
            run = json.loads(
                (root / "out" / arm / f"{name}-s{seed}" / "run.json").read_text()
            )
            items = [
                {"n": n, "true": truths(arm, name, seed, n), "why": "s01"}
                for n in range(1, setup.sizes[name] + 1)
            ]
            path = scores / arm / f"{name}-s{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"items": items, "clip_sha256": run["clip_sha256"]})
            )


@pytest.fixture
def made(setup, tmp_path) -> pathlib.Path:
    store(setup, tmp_path)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps()) == 0
    return tmp_path


def test_report_14_of_18_wins_gives_sign_p_0_031(setup, made) -> None:
    pairs = setup.pairs()
    losers = set(pairs[:4])  # 4 losses, 14 wins, no ties

    def truths(arm: str, name: str, seed: int, n: int) -> bool:
        if n != 1:
            return False
        won = (name, seed) not in losers
        return (arm == "rewrite") == won

    write_scores(setup, made, made / "scores-1", truths)
    lines = rewrite_ab.report(setup, made, [made / "scores-1"])
    text = "\n".join(lines)
    assert "all items (primary): rewrite wins 14, loses 4, ties 0 of 18" in text
    assert "all items (primary): sign test p = 0.0309" in text
    # Item 1 is no action item in any prompt, so the action score ties.
    assert "action items (secondary): rewrite wins 0, loses 0, ties 18" in text
    assert "action items (secondary): sign test p = 1.0000" in text


def test_report_scores_action_items_on_their_own(setup, made) -> None:
    def truths(arm: str, name: str, seed: int, n: int) -> bool:
        # The rewrite passes every action item; raw passes everything else.
        is_action = n in setup.actions[name]
        return is_action if arm == "rewrite" else not is_action

    write_scores(setup, made, made / "scores-1", truths)
    text = "\n".join(rewrite_ab.report(setup, made, [made / "scores-1"]))
    assert "action items (secondary): rewrite wins 18, loses 0, ties 0" in text
    # 18 wins: p = 2 / 2**18.
    assert f"sign test p = {2 / 2**18:.4f}" in text
    assert "| cat-laptop | 0.600 | 0.400 | 0.000 | 1.000 |" in text


def test_report_two_passes_gives_their_agreement(setup, made) -> None:
    def one(arm: str, name: str, seed: int, n: int) -> bool:
        return n <= 4

    def two(arm: str, name: str, seed: int, n: int) -> bool:
        return n <= 3

    write_scores(setup, made, made / "scores-1", one)
    write_scores(setup, made, made / "scores-2", two)
    lines = rewrite_ab.report(setup, made, [made / "scores-1", made / "scores-2"])
    total = 2 * 3 * sum(setup.sizes.values())
    assert lines[-1] == (
        "Agreement, pass 1 and pass 2: per-clip fraction differs by "
        f"{sum(2 * 3 / setup.sizes[n] for n in NAMES) / 36:.3f} on average "
        f"(max {1 / 7:.3f}) over 36 clips; {total - 36} of {total} items scored "
        f"the same ({100 * (total - 36) / total:.1f}%)"
    )


def test_report_refuses_a_missing_or_stale_score(setup, made) -> None:
    write_scores(setup, made, made / "scores-1", lambda *a: True)
    (made / "scores-1" / "raw" / "corgi-surf-s2.json").unlink()
    stale = made / "scores-1" / "rewrite" / "penguin-sled-s3.json"
    data = json.loads(stale.read_text())
    data["clip_sha256"] = "0" * 64
    stale.write_text(json.dumps(data))
    with pytest.raises(Refused) as err:
        rewrite_ab.report(setup, made, [made / "scores-1"])
    assert "corgi-surf-s2.json" in str(err.value)
    assert "penguin-sled-s3.json scores another clip" in str(err.value)


def test_the_cli_report_logs_the_table(setup, made, caplog) -> None:
    write_scores(setup, made, made / "scores-1", lambda *a: True)
    rc = rewrite_ab.main(
        [
            "--ab",
            "rewrite-ab-v1",
            "--root",
            str(made),
            "report",
            "--scores",
            str(made / "scores-1"),
        ]
    )
    assert rc == 0


def test_the_cli_refuses_with_exit_2(tmp_path) -> None:
    assert (
        rewrite_ab.main(["--ab", "rewrite-ab-v1", "--root", str(tmp_path), "clips"])
        == 2
    )


def test_the_default_root_is_outside_the_repo() -> None:
    assert not rewrite_ab.AB_ROOT.is_relative_to(ROOT)
    assert rewrite_ab.AB_ROOT.name == "1562"
