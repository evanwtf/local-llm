"""scripts/videogen/rewrite_ab.py: rewrite v1 against rewrite v2 (#1567).

Two rewrite arms, no raw arm. The LLM, the clip server, the token counter
and frames.py are fakes. The A/B file, meme-v2.json, the system prompt
files and judge.py are real. The #1562 raw-vs-rewrite path keeps its own
tests in test_videogen_rewrite_ab.py.
"""

from __future__ import annotations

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

V1, V2 = "rewrite-v1", "rewrite-v2"
NAMES = [
    "goat-scooter",
    "beaver-canoe",
    "bear-wheelbarrow",
    "owl-typewriter",
    "koala-rocker",
    "cat-vacuum",
    "pug-bicycle",
    "hedgehog-ladder",
    "retriever-cape",
    "penguin-sled",
]
MEME_V2 = rewrite_ab.AB_V2_FILE.parent / "prompts" / "meme-v2.json"


def counts(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
    return [len(t.split()) + 1 for t in texts]


def long_form(short: str, seed: int, variant: str) -> str:
    return f"Dusk, wide shot ({variant}), seed {seed}. {short}, in detail."


def fake_extend(calls: list[dict[str, Any]], fail_at: int | None = None) -> Any:
    def extend(prompt: str, **kw: Any) -> extend_prompt.Rewrite:
        calls.append({"prompt": prompt, **kw})
        if len(calls) - 1 == fail_at:
            return extend_prompt.Rewrite(
                "timeout", prompt, None, kw["seed"], 30.0, None, None, None, "slow"
            )
        text = long_form(prompt, kw["seed"], kw["system_variant"])
        return extend_prompt.Rewrite(
            "ok", prompt, text, kw["seed"], 2.5, 900, 60, "stop", None
        )

    return extend


def fake_get(url: str, timeout: float) -> str | None:
    if url.endswith("/version"):
        return json.dumps({"version": "0.32.0"})
    return json.dumps({"data": [{"id": "some/instruct-model"}]})


@pytest.fixture
def setup() -> rewrite_ab.Setup:
    return rewrite_ab.load_setup(rewrite_ab.AB_V2_FILE)


def store(setup: rewrite_ab.Setup, root: pathlib.Path) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    rc = rewrite_ab.make_rewrites(
        setup,
        root=root,
        server="http://127.0.0.1:9000/",
        model="some/instruct-model",
        extend=fake_extend(calls),
        count_tokens=counts,
        get=fake_get,
    )
    assert rc == 0
    return calls


class FakeClips:
    def __init__(self, fail_at: int | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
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
        out.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for i, name in enumerate(("s01.jpg", "s02.jpg", "strip.jpg")):
            buf = io.BytesIO()
            size = (64, 18) if name == "strip.jpg" else (32, 18)
            Image.new("RGB", size, (i * 50, 120, 180)).save(buf, format="JPEG")
            data = buf.getvalue()
            (out / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        meta = {
            "clip_sha256": hashlib.sha256(clip.read_bytes()).hexdigest(),
            "outputs_sha256": hashes,
        }
        (out / "meta.json").write_text(json.dumps(meta))
        return 0

    def deps(self) -> rewrite_ab.ClipDeps:
        return rewrite_ab.ClipDeps(
            clip=self.clip, frames=self.run_frames, count_tokens=counts
        )


@pytest.fixture
def made(setup, tmp_path) -> pathlib.Path:
    store(setup, tmp_path)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps()) == 0
    return tmp_path


# --- the A/B file ------------------------------------------------------------


def test_the_ab_is_two_rewrite_arms_on_meme_v2(setup) -> None:
    assert setup.version == "rewrite-ab-v2"
    assert setup.status == "locked"
    assert setup.prompts_version == "meme-v2"
    assert list(setup.prompts) == NAMES
    assert setup.seeds == [1, 2, 3]
    assert len(setup.pairs()) == 30
    assert setup.arms == (V1, V2)
    assert (setup.control, setup.treatment) == (V1, V2)
    assert setup.systems == {V1: "v1", V2: "v2"}
    assert setup.rewrite_arms() == [V1, V2]
    assert not setup.legacy


def test_the_1562_ab_is_raw_against_a_v1_rewrite() -> None:
    old = rewrite_ab.load_setup()
    assert old.arms == ("raw", "rewrite")
    assert old.systems == {"rewrite": "v1"}
    assert old.legacy


def test_the_v2_ab_uses_the_same_fastwan_arm_as_1562() -> None:
    v1 = json.loads(rewrite_ab.AB_FILE.read_text())
    v2 = json.loads(rewrite_ab.AB_V2_FILE.read_text())
    assert v2["base"] == v1["base"]
    for arm in v2["arms"].values():
        assert arm["model"] == v1["arms"]["rewrite"]["model"]
        assert arm["revision"] == v1["arms"]["rewrite"]["revision"]
        assert arm["mode"] == "t2v"


def write_ab(tmp_path: pathlib.Path, edit: Any) -> pathlib.Path:
    data = json.loads(rewrite_ab.AB_V2_FILE.read_text())
    edit(data)
    (tmp_path / "prompts").mkdir(exist_ok=True)
    (tmp_path / "prompts" / "meme-v2.json").write_text(MEME_V2.read_text())
    path = tmp_path / "ab.json"
    path.write_text(json.dumps(data))
    return path


def set_system(variant: str) -> Any:
    def edit(data: dict[str, Any]) -> None:
        data["arms"][V2]["system"] = variant

    return edit


def drop_control(data: dict[str, Any]) -> None:
    del data["control"]


def add_arm(data: dict[str, Any]) -> None:
    data["arms"]["rewrite-v3"] = dict(data["arms"][V2])


def make_raw_control(data: dict[str, Any]) -> None:
    data["arms"]["raw"] = {"prompt": "raw"}
    del data["arms"][V2]


def two_raw(data: dict[str, Any]) -> None:
    data["arms"] = {"a": {"prompt": "raw"}, "b": {"prompt": "raw"}}


def bad_prompt(data: dict[str, Any]) -> None:
    data["arms"][V2]["prompt"] = "image"


def unsafe_name(data: dict[str, Any]) -> None:
    data["arms"]["../v2"] = data["arms"].pop(V2)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (set_system("v1"), "same system prompt"),
        (set_system("v9"), "unknown system prompt variant 'v9'"),
        (drop_control, "'control' must name one of the arms"),
        (add_arm, "exactly two arms"),
        (make_raw_control, "the raw arm is the control"),
        (two_raw, "no arm sends a rewrite"),
        (bad_prompt, "must send raw or rewrite"),
        (unsafe_name, "not a safe arm name"),
    ],
)
def test_arms_that_make_no_paired_ab_are_refused(tmp_path, edit, match) -> None:
    with pytest.raises(Refused, match=match):
        rewrite_ab.load_setup(write_ab(tmp_path, edit))


def test_a_raw_arm_against_a_v2_rewrite_is_allowed(tmp_path) -> None:
    def raw_vs_v2(data: dict[str, Any]) -> None:
        data["arms"] = {"raw": {"prompt": "raw"}, V2: data["arms"][V2]}
        data["control"] = "raw"

    setup = rewrite_ab.load_setup(write_ab(tmp_path, raw_vs_v2))
    assert setup.arms == ("raw", V2)
    assert setup.systems == {V2: "v2"}
    assert not setup.legacy


# --- rewrite -----------------------------------------------------------------


def test_rewrite_makes_one_rewrite_per_prompt_seed_and_arm(setup, tmp_path) -> None:
    calls = store(setup, tmp_path)
    assert len(calls) == 60
    assert [(c["prompt"], c["seed"], c["system_variant"]) for c in calls] == [
        (setup.prompts[n], s, v) for n, s in setup.pairs() for v in ("v1", "v2")
    ]
    assert all(c["log"] == tmp_path / "rewrites.jsonl" for c in calls)
    data = json.loads((tmp_path / "rewrites.json").read_text())
    assert data["schema"] == 3
    assert data["ab"] == "rewrite-ab-v2"
    assert data["prompts"] == "meme-v2"
    assert "rewrites" not in data
    assert sorted(data["arms"]) == [V1, V2]
    for arm, variant in ((V1, "v1"), (V2, "v2")):
        block = data["arms"][arm]
        assert block["system"] == variant
        assert block["system_prompt_sha256"] == (
            extend_prompt.load_variant(variant).sha256
        )
        assert block["upstream_commit"] == "1ea34ff48f87168174e12956e200b1d908b1c5ff"
        row = block["rewrites"]["penguin-sled"]["2"]
        assert row["original"] == setup.prompts["penguin-sled"]
        assert row["rewrite"] == long_form(setup.prompts["penguin-sled"], 2, variant)
        assert row["seed"] == 2
        assert sum(len(v) for v in block["rewrites"].values()) == 30
    assert (
        data["arms"][V1]["system_prompt_sha256"]
        != data["arms"][V2]["system_prompt_sha256"]
    )


def test_one_failed_rewrite_in_either_arm_stores_nothing(setup, tmp_path) -> None:
    calls: list[dict[str, Any]] = []
    rc = rewrite_ab.make_rewrites(
        setup,
        root=tmp_path,
        server="http://x",
        model="m",
        extend=fake_extend(calls, fail_at=5),  # the v2 rewrite of pair 3
        count_tokens=counts,
        get=fake_get,
    )
    assert rc == 1
    assert calls[5]["system_variant"] == "v2"
    assert not (tmp_path / "rewrites.json").exists()


def test_a_v2_rewrite_over_the_cap_stores_nothing(setup, tmp_path) -> None:
    def count(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        return [600 if "(v2), seed 3" in t else 20 for t in texts]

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


# --- clips -------------------------------------------------------------------


def test_clips_sends_each_arms_own_rewrite_with_the_same_seed(setup, tmp_path) -> None:
    store(setup, tmp_path)
    fake = FakeClips()
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps()) == 0
    assert len(fake.calls) == 60
    short = setup.prompts["goat-scooter"]
    first, second, third = fake.calls[:3]
    assert first["prompt"] == long_form(short, 1, "v1") and first["seed"] == 1
    assert second["prompt"] == long_form(short, 1, "v2") and second["seed"] == 1
    assert third["prompt"] == long_form(short, 2, "v1") and third["seed"] == 2
    # Both arms send a stored rewrite of the short prompt.
    assert all(c["source_prompt"] in setup.prompts.values() for c in fake.calls)
    # make_clip must not rewrite the stored rewrite again.
    assert all(c["rewrite"] is None for c in fake.calls)
    # The FastWan arm, pinned: not the arm of whichever unit holds the head.
    assert all(c["arm"] == "fastwan-t2v" for c in fake.calls)
    for arm, variant in ((V1, "v1"), (V2, "v2")):
        run = json.loads(
            (tmp_path / "out" / arm / "goat-scooter-s1" / "run.json").read_text()
        )
        assert run["ab"] == "rewrite-ab-v2"
        assert run["arm"] == arm
        assert run["system"] == variant
        assert run["arms_status"] == "locked"
        assert run["prompt"] == long_form(short, 1, variant)
        assert run["source_prompt"] == short


def test_a_second_clips_run_resumes(setup, tmp_path) -> None:
    store(setup, tmp_path)
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips(7).deps()) == 1
    again = FakeClips()
    assert rewrite_ab.run_clips(setup, root=tmp_path, deps=again.deps()) == 0
    assert len(again.calls) == 60 - 7


def test_the_1562_rewrites_are_refused_in_a_v2_root(tmp_path) -> None:
    """A wrong --root: the #1562 rewrites.json must not feed the v2 A/B."""
    old = rewrite_ab.load_setup()
    calls: list[dict[str, Any]] = []
    rewrite_ab.make_rewrites(
        old,
        root=tmp_path,
        server="http://x",
        model="m",
        extend=fake_extend(calls),
        count_tokens=counts,
        get=fake_get,
    )
    new = rewrite_ab.load_setup(rewrite_ab.AB_V2_FILE)
    fake = FakeClips()
    with pytest.raises(Refused, match="was made for rewrite-ab-v1"):
        rewrite_ab.run_clips(new, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_an_arm_rewritten_with_another_variant_is_refused(setup, tmp_path) -> None:
    store(setup, tmp_path)
    path = tmp_path / "rewrites.json"
    data = json.loads(path.read_text())
    data["arms"][V2]["system"] = "v1"
    path.unlink()
    path.write_text(json.dumps(data))
    fake = FakeClips()
    with pytest.raises(Refused, match="rewrite-v2 was rewritten with system"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_a_missing_v2_rewrite_is_refused(setup, tmp_path) -> None:
    store(setup, tmp_path)
    path = tmp_path / "rewrites.json"
    data = json.loads(path.read_text())
    del data["arms"][V2]["rewrites"]["cat-vacuum"]["3"]
    path.unlink()
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="rewrite-v2 cat-vacuum"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=FakeClips().deps())


def test_the_judge_reads_the_v2_ab_on_the_short_checklists(setup, made) -> None:
    arms_file, prompts_file, media = judge.resolve([V1, V2], None, None)
    assert arms_file == judge.REWRITE_AB_V2_FILE == rewrite_ab.AB_V2_FILE
    assert prompts_file == MEME_V2
    assert media == "video"
    out = made.parent / "blind-1567-1"
    order = judge.blind([V1, V2], out=out, root=made)
    assert list(order) == NAMES
    assert all(len(ids) == 6 for ids in order.values())
    by_name = {c["name"]: c for c in json.loads(MEME_V2.read_text())["clips"]}
    text = (out / "cat-vacuum" / "PROMPT.md").read_text()
    for line in by_name["cat-vacuum"]["checklist"]:
        assert line in text
    assert "Dusk" not in text and "rewrite" not in text
    key = json.loads((made / "judge" / "keys" / "blind-1567-1.json").read_text())
    assert key["prompts"] == "meme-v2"
    assert {r["arm"] for r in key["runs"].values()} == {V1, V2}


def test_times_has_a_rewrite_block_per_arm(setup, made) -> None:
    lines = rewrite_ab.times(setup, made)
    assert lines[0] == (
        "| prompt | rewrite-v1 rewrite s, mean | rewrite-v1 words | "
        "rewrite-v1 T5 tokens | rewrite-v2 rewrite s, mean | rewrite-v2 words | "
        "rewrite-v2 T5 tokens | rewrite-v1 clip s | rewrite-v2 clip s |"
    )
    assert lines[1] == "|" + "---|" * 9
    # goat-scooter: v1 clips are calls 0, 2, 4 -> 100, 102, 104 s.
    assert lines[2].startswith("| goat-scooter | 2.5 | ")
    assert lines[2].endswith("| 102.0 (104.0), n=3 | 103.0 (105.0), n=3 |")


# --- report ------------------------------------------------------------------


def write_scores(
    setup: rewrite_ab.Setup, root: pathlib.Path, scores: pathlib.Path, truths: Any
) -> None:
    for name, seed in setup.pairs():
        for arm in setup.arms:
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


def test_report_names_the_arms_and_counts_v2_wins(setup, made) -> None:
    pairs = setup.pairs()
    losers = set(pairs[:9])  # 9 losses, 21 wins

    def truths(arm: str, name: str, seed: int, n: int) -> bool:
        if n != 1:
            return False
        won = (name, seed) not in losers
        return (arm == V2) == won

    write_scores(setup, made, made / "scores-1", truths)
    text = "\n".join(rewrite_ab.report(setup, made, [made / "scores-1"]))
    assert "all items (primary): rewrite-v2 wins 21, loses 9, ties 0 of 30" in text
    # Two-sided exact sign test, 21 of 30: p = 0.0428.
    assert "all items (primary): sign test p = 0.0428" in text
    assert "action items (secondary): rewrite-v2 wins 0, loses 0, ties 30" in text
    assert (
        "| prompt | seed | rewrite-v1 | rewrite-v2 | difference | "
        "rewrite-v1 action | rewrite-v2 action |"
    ) in text
    assert (
        "| prompt | rewrite-v1 mean | rewrite-v2 mean | rewrite-v1 action mean | "
        "rewrite-v2 action mean |"
    ) in text


def test_report_two_passes_gives_their_agreement(setup, made) -> None:
    write_scores(setup, made, made / "scores-1", lambda a, n, s, i: i <= 4)
    write_scores(setup, made, made / "scores-2", lambda a, n, s, i: i <= 3)
    lines = rewrite_ab.report(setup, made, [made / "scores-1", made / "scores-2"])
    total = 2 * 3 * sum(setup.sizes.values())
    assert lines[-1].startswith("Agreement, pass 1 and pass 2:")
    assert f"over 60 clips; {total - 60} of {total} items scored the same" in lines[-1]


def test_report_refuses_a_missing_v2_score(setup, made) -> None:
    write_scores(setup, made, made / "scores-1", lambda *a: True)
    (made / "scores-1" / V2 / "penguin-sled-s2.json").unlink()
    with pytest.raises(Refused, match="rewrite-v2/penguin-sled-s2.json"):
        rewrite_ab.report(setup, made, [made / "scores-1"])


# --- cli ---------------------------------------------------------------------


def test_the_cli_picks_the_ab_and_its_own_root(monkeypatch, tmp_path) -> None:
    seen: dict[str, Any] = {}

    def fake_times(setup: rewrite_ab.Setup, root: pathlib.Path) -> list[str]:
        seen["version"], seen["root"] = setup.version, root
        return []

    monkeypatch.setattr(rewrite_ab, "times", fake_times)
    assert rewrite_ab.main(["--ab", "rewrite-ab-v2", "times"]) == 0
    assert seen == {"version": "rewrite-ab-v2", "root": rewrite_ab.AB_V2_ROOT}
    assert rewrite_ab.main(["--ab", "rewrite-ab-v1", "times"]) == 0
    assert seen == {"version": "rewrite-ab-v1", "root": rewrite_ab.AB_ROOT}
    argv = ["--ab", "rewrite-ab-v2", "--root", str(tmp_path), "times"]
    assert rewrite_ab.main(argv) == 0
    assert seen["root"] == tmp_path


def test_the_v2_default_root_is_outside_the_repo() -> None:
    assert not rewrite_ab.AB_V2_ROOT.is_relative_to(ROOT)
    assert rewrite_ab.AB_V2_ROOT.name == "1567"
    assert rewrite_ab.AB_V2_ROOT != rewrite_ab.AB_ROOT


@pytest.mark.parametrize(
    "argv",
    [
        ["times"],
        ["clips"],
        ["report", "--scores", "x"],
        ["rewrite", "--server", "http://x", "--model", "m"],
    ],
)
def test_every_subcommand_needs_the_ab_named(argv) -> None:
    with pytest.raises(SystemExit) as exc:
        rewrite_ab.main(argv)
    assert exc.value.code == 2


def rewrite_file(root: pathlib.Path, edit: Any) -> None:
    path = root / "rewrites.json"
    data = json.loads(path.read_text())
    edit(data)
    path.unlink()
    path.write_text(json.dumps(data))


def test_a_stored_v2_sha_that_is_not_v2_now_is_refused(setup, tmp_path) -> None:
    """The v2 file changed after the rewrites were made: they are not v2's."""
    store(setup, tmp_path)

    def edit(data: dict[str, Any]) -> None:
        data["arms"][V2]["system_prompt_sha256"] = "0" * 64

    rewrite_file(tmp_path, edit)
    fake = FakeClips()
    with pytest.raises(Refused, match="arm rewrite-v2 was rewritten with system"):
        rewrite_ab.run_clips(setup, root=tmp_path, deps=fake.deps())
    assert fake.calls == []


def test_a_stored_1562_sha_that_is_not_v1_now_is_refused(tmp_path) -> None:
    """The same check on the #1562 shape: its sha is at the top level."""
    old = rewrite_ab.load_setup(rewrite_ab.AB_FILE)
    rewrite_ab.make_rewrites(
        old,
        root=tmp_path,
        server="http://x",
        model="m",
        extend=fake_extend([]),
        count_tokens=counts,
        get=fake_get,
    )
    data = json.loads((tmp_path / "rewrites.json").read_text())
    assert data["system_prompt_sha256"] == extend_prompt.load_variant("v1").sha256
    rewrite_ab.load_rewrites(old, tmp_path)  # the control: it loads

    def edit(data: dict[str, Any]) -> None:
        data["system_prompt_sha256"] = extend_prompt.load_variant("v2").sha256

    rewrite_file(tmp_path, edit)
    with pytest.raises(Refused, match="arm rewrite was rewritten with system"):
        rewrite_ab.load_rewrites(old, tmp_path)
