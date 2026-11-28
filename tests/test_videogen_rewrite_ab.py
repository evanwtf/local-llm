"""scripts/videogen/rewrite_ab.py: the prompt-rewrite A/B (#1562).

The LLM, the clip server and frames.py are fakes. The A/B file, the meme
prompts and judge.py are real: the last test blinds the fake runs with
`judge.blind` and checks that each clip is judged on the short prompt's
checklist.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import pathlib
import sys
from typing import Any

import pytest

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


def words(text: str) -> int:
    return len(text.split()) + 1


def long_form(short: str) -> str:
    return f"Sunset, wide shot, warm colors. {short}, in detail, with motion."


def fake_extend(calls: list[dict[str, Any]], fail_on: str | None = None) -> Any:
    def extend(prompt: str, **kw: Any) -> extend_prompt.Rewrite:
        calls.append({"prompt": prompt, **kw})
        if prompt == fail_on:
            return extend_prompt.Rewrite(
                "timeout", prompt, None, 1, 300.0, None, None, None, "slow"
            )
        return extend_prompt.Rewrite(
            "ok", prompt, long_form(prompt), 11, 4.5, 900, 60, "stop", None
        )

    return extend


@pytest.fixture
def setup() -> rewrite_ab.Setup:
    return rewrite_ab.load_setup()


def store(setup: rewrite_ab.Setup, root: pathlib.Path) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    rc = rewrite_ab.make_rewrites(
        setup,
        root=root,
        server="http://127.0.0.1:9000",
        model="m",
        extend=fake_extend(calls),
        count_tokens=words,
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
        path = out / f"clip{n}-s{kw['seed']}.mp4"
        path.write_bytes(f"mp4 {n} {prompt}".encode())
        return make_clip.Result("ok", kw["seed"], path, 100.0 + n, None)

    def run_frames(self, clip: pathlib.Path, out: pathlib.Path, overwrite: bool) -> int:
        self.frames.append(out)
        out.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ("s01.jpg", "s02.jpg", "strip.jpg"):
            data = f"{name} {out}".encode()
            (out / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        meta = {
            "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "outputs_sha256": hashes,
        }
        (out / "meta.json").write_text(json.dumps(meta))
        return 0

    def deps(self, count: Any = words) -> rewrite_ab.ClipDeps:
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
    # The #1559 test prompts, word for word.
    assert setup.prompts["corgi-surf"] == "a corgi in sunglasses surfs a wave at sunset"
    assert setup.prompts["cat-laptop"] == (
        "a cat in a business suit slams a laptop shut and storms out of a meeting room"
    )
    assert setup.prompts["raccoon-dj"] == (
        "a raccoon DJ scratches vinyl at a neon nightclub while the crowd cheers"
    )


def test_an_ab_file_with_other_arms_is_refused(tmp_path) -> None:
    data = json.loads(rewrite_ab.AB_FILE.read_text())
    data["arms"]["rewrite"]["prompt"] = "raw"
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "meme-v1.json").write_text(
        (rewrite_ab.AB_FILE.parent / "prompts" / "meme-v1.json").read_text()
    )
    path = tmp_path / "ab.json"
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="must send the rewrite prompt"):
        rewrite_ab.load_setup(path)


# --- rewrite -----------------------------------------------------------------


def test_rewrite_stores_every_rewrite_once(setup, tmp_path) -> None:
    calls = store(setup, tmp_path)
    assert [c["prompt"] for c in calls] == list(setup.prompts.values())
    assert all(c["log"] == tmp_path / "rewrites.jsonl" for c in calls)
    data = json.loads((tmp_path / "rewrites.json").read_text())
    assert data["ab"] == "rewrite-ab-v1"
    assert data["prompts_sha256"] == setup.prompts_sha256
    assert data["upstream_commit"] == "1ea34ff48f87168174e12956e200b1d908b1c5ff"
    row = data["rewrites"]["corgi-surf"]
    assert row["original"] == setup.prompts["corgi-surf"]
    assert row["rewrite"] == long_form(setup.prompts["corgi-surf"])
    assert row["seconds"] == 4.5
    assert row["completion_tokens"] == 60
    assert row["t5_tokens"] == words(row["rewrite"])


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
        extend=fake_extend(calls, fail_on=setup.prompts["raccoon-dj"]),
        count_tokens=words,
    )
    assert rc == 1
    assert len(calls) == 3
    assert not (tmp_path / "rewrites.json").exists()


def test_rewrite_without_a_tokenizer_still_stores(setup, tmp_path) -> None:
    def no_tokenizer(text: str) -> int:
        raise Refused("no tokenizer")

    calls: list[dict[str, Any]] = []
    rc = rewrite_ab.make_rewrites(
        setup,
        root=tmp_path,
        server="http://x",
        model="m",
        extend=fake_extend(calls),
        count_tokens=no_tokenizer,
    )
    assert rc == 0
    data = json.loads((tmp_path / "rewrites.json").read_text())
    assert data["rewrites"]["corgi-surf"]["t5_tokens"] is None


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
    data["rewrites"]["cat-laptop"]["original"] = "a cat"
    path.write_text(json.dumps(data))
    fake = FakeClips()
    with pytest.raises(Refused, match="cat-laptop"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_a_rewrite_over_the_token_cap_stops_before_any_clip(setup, tmp_path) -> None:
    store(setup, tmp_path)
    fake = FakeClips()

    def count(text: str) -> int:
        return 600 if text.startswith("Sunset") else 10

    with pytest.raises(Refused, match="600 tokens"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps(count))
    assert fake.calls == []


def test_clips_makes_both_arms_with_the_same_seeds(setup, tmp_path) -> None:
    store(setup, tmp_path)
    fake = FakeClips()
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps()) == 0
    assert len(fake.calls) == 6 * 3 * 2
    first, second = fake.calls[0], fake.calls[1]
    short = setup.prompts["corgi-surf"]
    assert first["prompt"] == short and first["seed"] == 1
    assert first["source_prompt"] is None
    assert second["prompt"] == long_form(short) and second["seed"] == 1
    assert second["source_prompt"] == short
    assert all(c["out_dir"] == tmp_path / "clips" for c in fake.calls)
    run = json.loads(
        (tmp_path / "out" / "rewrite" / "corgi-surf-s1" / "run.json").read_text()
    )
    assert run["status"] == "ok"
    assert run["arms_status"] == "locked"
    assert run["prompt"] == long_form(short)
    assert run["source_prompt"] == short
    assert run["prompt_tokens"] == words(long_form(short))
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


def test_a_run_dir_in_a_bad_state_stops_the_clips(setup, tmp_path) -> None:
    store(setup, tmp_path)
    bad = tmp_path / "out" / "raw" / "corgi-surf-s1"
    bad.mkdir(parents=True)
    (bad / "clip.mp4").write_bytes(b"half a clip")
    fake = FakeClips()
    with pytest.raises(Refused, match="not good"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_the_judge_reads_the_ab_as_two_arms_on_the_short_checklists(
    setup, tmp_path
) -> None:
    root = tmp_path / "ab"
    store(setup, root)
    assert rewrite_ab.run_clips(setup, root=root, deps=FakeClips().deps()) == 0
    out = tmp_path / "blind-1"
    order = judge.blind([rewrite_ab.RAW, rewrite_ab.REWRITE], out=out, root=root)
    assert list(order) == NAMES
    assert all(len(ids) == 6 for ids in order.values())  # 3 seeds x 2 arms
    key = json.loads((root / "judge" / "keys" / "blind-1.json").read_text())
    assert key["prompts"] == "meme-v1"
    meme = json.loads(
        (rewrite_ab.AB_FILE.parent / "prompts" / "meme-v1.json").read_text()
    )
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
    assert lines[0].startswith("| prompt | rewrite s")
    # corgi-surf: raw clips are calls 0, 2, 4 -> 100, 102, 104 s.
    assert lines[2].startswith("| corgi-surf | 4.5 | ")
    assert "| 102.0 (104.0), n=3 | 103.0 (105.0), n=3 |" in lines[2]


def test_the_cli_refuses_with_exit_2(tmp_path) -> None:
    assert rewrite_ab.main(["--root", str(tmp_path), "clips"]) == 2


def test_the_default_root_is_outside_the_repo() -> None:
    assert not rewrite_ab.AB_ROOT.is_relative_to(ROOT)
    assert rewrite_ab.AB_ROOT.name == "1562"
