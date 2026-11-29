"""scripts/videogen/a14b_ab.py: A14B against FastWan on the #1567 rewrites (#1585).

The #1567 root, the clip server, the worker claim and frames.py are fakes.
The prereg file, meme-v2.json, fast-arms-v1.json and judge.py are real.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import a14b_ab, extend_prompt, generate, judge, make_clip, rewrite_ab
from videogen.common import Refused, sha256

MEME_V2 = a14b_ab.PREREG.parent / "prompts" / "meme-v2.json"


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def no_git(args: Sequence[str]) -> str:
    return ""


# ------------------------------------------------------------- the prereg ----


def test_the_committed_prereg_is_valid_and_names_30_pairs() -> None:
    prereg = a14b_ab.load_prereg()
    assert len(prereg.pairs) == 30
    assert len({p.key for p in prereg.pairs}) == 30
    assert prereg.setup.seeds == [1, 2, 3]
    assert len(prereg.setup.prompts) == 10
    assert sha256(a14b_ab.PREREG) == a14b_ab.PREREG_SHA256
    assert a14b_ab.recipe_sha256() == prereg.recipe_sha256
    rule = prereg.data["decision_rule"]
    assert rule["alpha"] == 0.05
    assert {"better", "worse", "level", "ties", "wilcoxon"} <= set(rule)
    # judge.py reads it as the arms file of the blind pass.
    arms, seeds = judge.load_arms(a14b_ab.PREREG)
    assert list(arms) == list(a14b_ab.ARMS) and seeds == [1, 2, 3]
    _, prompts, _ = judge.resolve(list(a14b_ab.ARMS), a14b_ab.PREREG, None)
    assert prompts == MEME_V2
    # No home path with a user name in a public file.
    assert "/home/" not in a14b_ab.PREREG.read_text()


# ------------------------------------------------------------- fixtures ----


def make_source(source: pathlib.Path, setup: rewrite_ab.Setup) -> None:
    """A fake #1567 root: rewrites.json, the rewrite-v1 clips and frames."""
    rows: dict[str, dict[str, Any]] = {}
    for name, seed in setup.pairs():
        text = f"Dusk, wide shot, seed {seed}. {setup.prompts[name]}, in detail."
        rows.setdefault(name, {})[str(seed)] = {
            "original": setup.prompts[name],
            "rewrite": text,
        }
        run_dir = source / "out" / a14b_ab.SOURCE_ARM / f"{name}-s{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "clip.mp4").write_bytes(f"fastwan {name} {seed}".encode())
        clip_sha = sha256(run_dir / "clip.mp4")
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "arms_status": "locked",
                    "prompt": text,
                    "seed": seed,
                    "clip_sha256": clip_sha,
                    "prompt_tokens": 120,
                    "generate_s": 108.0,
                }
            )
        )
        frames = source / "frames-out" / a14b_ab.SOURCE_ARM / f"{name}-s{seed}"
        frames.mkdir(parents=True)
        (frames / "meta.json").write_text(json.dumps({"clip_sha256": clip_sha}))
    data = {"arms": {a14b_ab.SOURCE_ARM: {"system": "v1", "rewrites": rows}}}
    (source / "rewrites.json").write_text(json.dumps(data))


@pytest.fixture
def env(tmp_path: pathlib.Path) -> dict[str, Any]:
    """A prereg copy whose inputs name a fake #1567 root."""
    bench = tmp_path / "bench"
    (bench / "prompts").mkdir(parents=True)
    shutil.copyfile(MEME_V2, bench / "prompts" / "meme-v2.json")
    data = json.loads(a14b_ab.PREREG.read_text())
    source = tmp_path / "1567"
    setup = a14b_ab.load_setup(a14b_ab.PREREG, data)
    make_source(source, setup)
    data["inputs"] = a14b_ab.collect_inputs(setup, source)
    prereg = bench / "prereg.json"
    prereg.write_text(json.dumps(data, indent=2))
    return {
        "prereg": prereg,
        "source": source,
        "root": tmp_path / "1585",
        "setup": setup,
    }


class FakeGen:
    """generate.run_one's outputs, with no request."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, plan: generate.Plan, server: str, out: pathlib.Path) -> int:
        self.prompts.append(plan.fields["prompt"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "clip.mp4").write_bytes(f"a14b {plan.clip} {plan.seed}".encode())
        run = {
            "status": "ok",
            "arms_status": plan.arms_status,
            "probe": False,
            "seed": plan.seed,
            "wall_s": 115.0,
            "energy_wh": 4.3,
            "memory": {"peak_used_gib": 79.6},
            "output": {"sha256": sha256(out / "clip.mp4")},
        }
        (out / "run.json").write_text(json.dumps(run))
        return 0


def fake_frames(clip: pathlib.Path, out: pathlib.Path, overwrite: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({"clip_sha256": sha256(clip)}))
    return 0


def run(env: dict[str, Any], **kw: Any) -> int:
    args: dict[str, Any] = {
        "root": env["root"],
        "source_root": env["source"],
        "prereg_path": env["prereg"],
        "pinned": sha256(env["prereg"]),
        "git": no_git,
    }
    args.update(kw)
    return a14b_ab.run(**args)


def no_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **kw: Any) -> Any:
        raise AssertionError("the rewrite LLM or make_clip was called")

    monkeypatch.setattr(extend_prompt, "extend", boom)
    monkeypatch.setattr(make_clip, "make_clip", boom)
    monkeypatch.setattr(generate, "urllib_post", boom)
    monkeypatch.setattr(generate, "urllib_get", boom)


# ------------------------------------------------------------- the guard ----


def git_repo(tmp_path: pathlib.Path) -> tuple[pathlib.Path, a14b_ab.Git]:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(args: Sequence[str]) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout

    git(["init", "-q"])
    git(["config", "user.email", "t@example.com"])
    git(["config", "user.name", "t"])
    return repo, git


def test_check_frozen_passes_a_committed_unchanged_file(tmp_path: pathlib.Path) -> None:
    repo, git = git_repo(tmp_path)
    path = repo / "prereg.json"
    path.write_text("{}\n")
    git(["add", "prereg.json"])
    git(["commit", "-q", "-m", "freeze"])
    a14b_ab.check_frozen(path, pinned=sha256(path), git=git)


def test_check_frozen_refuses_an_uncommitted_file(tmp_path: pathlib.Path) -> None:
    repo, git = git_repo(tmp_path)
    path = repo / "prereg.json"
    path.write_text("{}\n")
    with pytest.raises(Refused, match="not committed"):
        a14b_ab.check_frozen(path, pinned=sha256(path), git=git)


def test_check_frozen_refuses_a_changed_file(tmp_path: pathlib.Path) -> None:
    repo, git = git_repo(tmp_path)
    path = repo / "prereg.json"
    path.write_text("{}\n")
    git(["add", "prereg.json"])
    git(["commit", "-q", "-m", "freeze"])
    path.write_text('{"alpha": 0.1}\n')
    # The pin matches the edit, so only git can catch it.
    with pytest.raises(Refused, match="differs from the commit"):
        a14b_ab.check_frozen(path, pinned=sha256(path), git=git)


def test_check_frozen_refuses_a_file_that_is_not_the_pinned_one(
    tmp_path: pathlib.Path,
) -> None:
    repo, git = git_repo(tmp_path)
    path = repo / "prereg.json"
    path.write_text("{}\n")
    git(["add", "prereg.json"])
    git(["commit", "-q", "-m", "re-freeze"])
    with pytest.raises(Refused, match="not the frozen"):
        a14b_ab.check_frozen(path, pinned="0" * 64, git=git)


def test_run_refuses_a_changed_prereg_before_any_request(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    with pytest.raises(Refused, match="not the frozen"):
        run(env, pinned="0" * 64, deps=a14b_ab.RunDeps(generate=gen))
    assert gen.prompts == []
    assert not env["root"].exists()


def test_run_refuses_a_missing_stored_rewrite(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    path = env["source"] / "rewrites.json"
    data = json.loads(path.read_text())
    del data["arms"][a14b_ab.SOURCE_ARM]["rewrites"]["penguin-sled"]["3"]
    path.write_text(json.dumps(data))
    gen = FakeGen()
    with pytest.raises(Refused, match="no stored rewrite of 'penguin-sled' for seed 3"):
        run(env, deps=a14b_ab.RunDeps(generate=gen, claim=lambda: None))
    assert gen.prompts == []


def test_run_refuses_a_changed_fastwan_clip(env: dict[str, Any]) -> None:
    clip = env["source"] / "out" / a14b_ab.SOURCE_ARM / "goat-scooter-s2" / "clip.mp4"
    clip.write_bytes(b"another clip")
    with pytest.raises(Refused):
        run(env, dry_run=True)


def test_run_refuses_while_the_worker_is_claimed(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    deps = a14b_ab.RunDeps(generate=gen, claim=lambda: "held by the rewrite unit")
    with pytest.raises(Refused, match="held by the rewrite unit"):
        run(env, deps=deps)
    assert gen.prompts == []


def test_run_sends_the_stored_rewrites_and_never_the_llm(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    deps = a14b_ab.RunDeps(generate=gen, frames=fake_frames, claim=lambda: None)
    assert run(env, deps=deps) == 0
    stored = json.loads((env["source"] / "rewrites.json").read_text())
    rows = stored["arms"][a14b_ab.SOURCE_ARM]["rewrites"]
    want = [rows[n][str(s)]["rewrite"] for n, s in env["setup"].pairs()]
    assert gen.prompts == want
    one = env["root"] / "out" / a14b_ab.A14B / "goat-scooter-s1" / "run.json"
    block = json.loads(one.read_text())[a14b_ab.BLOCK]
    assert block["prompt_sha256"] == text_sha(want[0])
    assert block["seed"] == 1
    assert block["prereg_sha256"] == sha256(env["prereg"])
    fast = env["root"] / "out" / a14b_ab.FASTWAN / "goat-scooter-s1" / "clip.mp4"
    assert fast.read_bytes() == b"fastwan goat-scooter 1"
    # A second run resumes: every clip is good, so no request.
    again = FakeGen()
    deps.generate = again
    assert run(env, deps=deps) == 0
    assert again.prompts == []


def test_plan_uses_the_recipe_and_the_stored_rewrite(env: dict[str, Any]) -> None:
    prereg = a14b_ab.load_prereg(env["prereg"])
    jobs = a14b_ab.check_inputs(prereg, source_root=env["source"])
    plan = a14b_ab.make_plan(jobs[0])
    assert plan.fields["prompt"] == jobs[0].prompt
    assert plan.fields["seed"] == "1"
    assert plan.fields["width"] == "832" and plan.fields["num_frames"] == "81"
    assert plan.fields["num_inference_steps"] == "4"
    assert plan.arms_status == "locked"


def test_dry_run_lists_30_jobs_with_no_request(
    env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    no_llm(monkeypatch)

    def boom(*a: Any, **kw: Any) -> Any:
        raise AssertionError("the dry run reached outside")

    deps = a14b_ab.RunDeps(generate=boom, frames=boom, claim=boom)
    caplog.set_level("INFO")
    assert run(env, dry_run=True, deps=deps) == 0
    jobs = [r.getMessage() for r in caplog.records if "/30 " in r.getMessage()]
    assert len(jobs) == 30
    assert jobs[0].startswith(" 1/30 wan-t2v-4step goat-scooter-s1")
    assert jobs[-1].startswith("30/30 wan-t2v-4step penguin-sled-s3")
    assert not env["root"].exists()


# ------------------------------------------------------------ the pairing ----


def write_scores(
    env: dict[str, Any], scores: pathlib.Path, a14b_true: int, fast_true: int
) -> None:
    """Scores for every run: the first N items true per arm."""
    setup = env["setup"]
    for arm, n_true in ((a14b_ab.A14B, a14b_true), (a14b_ab.FASTWAN, fast_true)):
        for name, seed in setup.pairs():
            run_json = env["root"] / "out" / arm / f"{name}-s{seed}" / "run.json"
            run = json.loads(run_json.read_text())
            clip_sha = run.get("clip_sha256") or run["output"]["sha256"]
            size = setup.sizes[name]
            items = [{"n": i, "true": i > size - n_true} for i in range(1, size + 1)]
            path = scores / arm / f"{name}-s{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {"clip_sha256": clip_sha, "items": items, "defects": 1}
            path.write_text(json.dumps(data))


@pytest.fixture
def scored(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    no_llm(monkeypatch)
    deps = a14b_ab.RunDeps(generate=FakeGen(), frames=fake_frames, claim=lambda: None)
    assert run(env, deps=deps) == 0
    env["scores"] = env["root"] / "scores-1"
    # A14B passes the last 3 items (the action items of most prompts), FastWan 1.
    write_scores(env, env["scores"], 3, 1)
    return env


def test_analyze_pairs_by_prompt_and_seed(scored: dict[str, Any]) -> None:
    prereg = a14b_ab.load_prereg(scored["prereg"])
    lines = a14b_ab.analyze(prereg, scored["root"], scored["scores"], 0.05)
    text = "\n".join(lines)
    assert "Verdict: A14B BETTER" in text
    assert "action share (primary): wan-t2v-4step wins" in text
    assert "defects in all: fastwan-t2v 30, wan-t2v-4step 30" in text
    assert "Wh per clip (outlet energy_wh): median 4.30" in text
    rows = [ln for ln in lines if ln.startswith("| goat-scooter |")]
    assert [r.split(" | ")[1] for r in rows] == ["1", "2", "3"]


def test_analyze_refuses_a_missing_score(scored: dict[str, Any]) -> None:
    (scored["scores"] / a14b_ab.A14B / "cat-vacuum-s2.json").unlink()
    prereg = a14b_ab.load_prereg(scored["prereg"])
    with pytest.raises(Refused, match="no .*cat-vacuum-s2.json"):
        a14b_ab.analyze(prereg, scored["root"], scored["scores"], 0.05)


def test_analyze_refuses_an_extra_score(scored: dict[str, Any]) -> None:
    extra = scored["scores"] / a14b_ab.FASTWAN / "cat-vacuum-s4.json"
    extra.write_text("{}")
    prereg = a14b_ab.load_prereg(scored["prereg"])
    with pytest.raises(Refused, match="extra .*cat-vacuum-s4.json"):
        a14b_ab.analyze(prereg, scored["root"], scored["scores"], 0.05)


def test_analyze_refuses_an_extra_arm(scored: dict[str, Any]) -> None:
    (scored["scores"] / "rewrite-v2").mkdir()
    prereg = a14b_ab.load_prereg(scored["prereg"])
    with pytest.raises(Refused, match="extra arm"):
        a14b_ab.analyze(prereg, scored["root"], scored["scores"], 0.05)


def test_analyze_refuses_a_score_of_another_clip(scored: dict[str, Any]) -> None:
    path = scored["scores"] / a14b_ab.A14B / "owl-typewriter-s1.json"
    data = json.loads(path.read_text())
    data["clip_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    prereg = a14b_ab.load_prereg(scored["prereg"])
    with pytest.raises(Refused, match="scores another clip"):
        a14b_ab.analyze(prereg, scored["root"], scored["scores"], 0.05)


@pytest.mark.parametrize(
    ("wins", "losses", "ties", "want"),
    [
        (20, 2, 8, "BETTER"),
        (2, 20, 8, "WORSE"),
        (12, 10, 8, "LEVEL"),
        (0, 0, 30, "LEVEL"),
    ],
)
def test_verdict_follows_the_decision_rule(
    wins: int, losses: int, ties: int, want: str
) -> None:
    from fractions import Fraction

    diffs = [Fraction(1, 3)] * wins + [Fraction(-1, 3)] * losses + [Fraction(0)] * ties
    assert want in a14b_ab.verdict(diffs, 0.05)


def test_verdict_names_a_wilcoxon_disagreement() -> None:
    from fractions import Fraction

    # 12 large wins, 8 small losses: the sign test is level (p = 0.50), the
    # Wilcoxon is not; the verdict stays level and says so.
    diffs = [Fraction(2, 3)] * 12 + [Fraction(-1, 8)] * 8
    out = a14b_ab.verdict(diffs, 0.05)
    assert out.startswith("LEVEL")
    assert "Wilcoxon disagrees" in out
