"""scripts/videogen/a14b_ab.py: A14B against FastWan on the #1567 rewrites (#1585).

The #1567 root, the clip server, the worker claim, the server log, git and
frames.py are fakes. The prereg file, meme-v2.json, fast-arms-v1.json and
judge.py are real.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import agent_identity
import worker_claim
from videogen import (
    a14b_ab,
    extend_prompt,
    generate,
    judge,
    lora_check,
    make_clip,
    rewrite_ab,
)
from videogen.common import FAST_ARMS_FILE, Refused, sha256

MEME_V2 = a14b_ab.PREREG.parent / "prompts" / "meme-v2.json"
COMMIT = "c0ffee"
GOOD_LOG = (
    "INFO loader.py:332] 800 lora keys loaded into WanTransformer3DModel.\n"
    "INFO loader.py:332] 800 lora keys loaded into WanTransformer3DModel.\n"
)


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def fake_git(args: Sequence[str]) -> str:
    """A clean checkout at COMMIT."""
    return COMMIT + "\n" if args[0] == "rev-parse" else ""


def dirty_git(args: Sequence[str]) -> str:
    if args[0] == "rev-parse":
        return COMMIT + "\n"
    return " M scripts/x.py\n" if "--untracked-files=no" in args else ""


def claim(what: str = a14b_ab.CLAIM_WHAT, state: str = "held") -> Any:
    lock = {"session_claim": True, "what": what} if state != "free" else None
    return lambda: worker_claim.WorkerClaim(state, "", state != "free", lock)


# ------------------------------------------------------------- the prereg ----


def test_the_committed_prereg_is_valid_and_names_30_pairs() -> None:
    prereg = a14b_ab.load_prereg()
    assert len(prereg.pairs) == 30
    assert len({p.key for p in prereg.pairs}) == 30
    assert prereg.setup.seeds == [1, 2, 3]
    assert len(prereg.setup.prompts) == 10
    assert sha256(a14b_ab.PREREG) == a14b_ab.PREREG_SHA256
    assert a14b_ab.recipe_sha256() == prereg.recipe_sha256
    rule = a14b_ab.Rule.of(prereg)
    assert rule.alpha == 0.05 and rule.passes == 2
    assert rule.resamples == 10000 and rule.min_effect == Fraction(1, 10)
    assert {"better", "worse", "level", "on_level", "ties"} <= set(
        prereg.data["decision_rule"]
    )
    # judge.py reads it as the arms file of the blind passes.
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
        "tmp": tmp_path,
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
            "request": plan.request(),
            "wall_s": 115.0,
            "energy_wh": 4.3,
            "memory": {"peak_used_gib": 81.5},
            "output": {"sha256": sha256(out / "clip.mp4")},
        }
        (out / "run.json").write_text(json.dumps(run))
        return 0


def fake_frames(clip: pathlib.Path, out: pathlib.Path, overwrite: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({"clip_sha256": sha256(clip)}))
    return 0


def good_deps(gen: Any = None) -> a14b_ab.RunDeps:
    return a14b_ab.RunDeps(
        generate=gen or FakeGen(),
        frames=fake_frames,
        claim=claim(),
        server_log=lambda: GOOD_LOG,
    )


def run(env: dict[str, Any], **kw: Any) -> int:
    args: dict[str, Any] = {
        "root": env["root"],
        "source_root": env["source"],
        "prereg_path": env["prereg"],
        "pinned": sha256(env["prereg"]),
        "git": fake_git,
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


# ------------------------------------------------------------- the freeze ----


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


def test_repo_commit_marks_a_dirty_checkout() -> None:
    assert a14b_ab.repo_commit(fake_git) == COMMIT
    assert a14b_ab.repo_commit(dirty_git) == COMMIT + "-dirty"


# ------------------------------------------------------ the run's guards ----


def test_run_refuses_a_changed_prereg_before_any_request(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    with pytest.raises(Refused, match="not the frozen"):
        run(env, pinned="0" * 64, deps=good_deps(gen))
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
        run(env, deps=good_deps(gen))
    assert gen.prompts == []


def test_run_refuses_another_rewrites_file_with_the_same_rewrites(
    env: dict[str, Any],
) -> None:
    path = env["source"] / "rewrites.json"
    data = json.loads(path.read_text())
    data["note"] = "edited after the freeze"
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match=r"rewrites\.json has sha256"):
        run(env, dry_run=True)


def test_run_refuses_another_recipe(env: dict[str, Any]) -> None:
    arms = json.loads(FAST_ARMS_FILE.read_text())
    arms["arms"][a14b_ab.A14B]["form"]["flow_shift"] = 3.0
    copy = env["tmp"] / "fast-arms-v1.json"
    copy.write_text(json.dumps(arms))
    with pytest.raises(Refused, match="recipe in fast-arms-v1.json has sha256"):
        run(env, dry_run=True, arms_file=copy)


def test_run_refuses_a_changed_fastwan_clip(env: dict[str, Any]) -> None:
    clip = env["source"] / "out" / a14b_ab.SOURCE_ARM / "goat-scooter-s2" / "clip.mp4"
    clip.write_bytes(b"another clip")
    with pytest.raises(Refused):
        run(env, dry_run=True)


def test_run_refuses_a_dirty_checkout(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    with pytest.raises(Refused, match="-dirty"):
        run(env, git=dirty_git, deps=good_deps(gen))
    assert gen.prompts == []


@pytest.mark.parametrize(
    ("read", "why"),
    [
        (claim(state="free"), "FREE"),
        (claim(what="a two-node run"), "a two-node run"),
        (claim(what="local-llm-videogen-rewrite.service"), "rewrite"),
    ],
)
def test_run_refuses_without_its_own_worker_claim(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, read: Any, why: str
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    deps = good_deps(gen)
    deps.claim = read
    with pytest.raises(Refused, match=why):
        run(env, deps=deps)
    assert gen.prompts == []


def test_run_stops_when_the_claim_is_lost_mid_run(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    reads = {"n": 0}
    own, free = claim(), claim(state="free")

    def read() -> Any:
        reads["n"] += 1
        # The first read before the loop, then one per clip: lost at clip 3.
        return own() if reads["n"] <= 3 else free()

    deps = good_deps(gen)
    deps.claim = read
    with pytest.raises(Refused, match="FREE"):
        run(env, deps=deps)
    assert len(gen.prompts) == 2


def test_claim_command_takes_and_drops_the_named_session_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent_identity, "is_identified", lambda: True)
    calls: list[Sequence[str]] = []

    def runner(argv: Sequence[str], timeout: float) -> tuple[int, str]:
        calls.append(argv)
        return 0, ""

    assert a14b_ab.claim_command("acquire", runner) == 0
    assert a14b_ab.claim_command("release", runner) == 0
    assert calls[0][-2] == "10.0.0.2"
    assert "machine_claim.py acquire --what '#1585 A14B arm'" in calls[0][-1]
    assert calls[1][-1].endswith("machine_claim.py release")
    assert a14b_ab.claim_command("acquire", lambda a, t: (1, "held")) == 2


def test_the_lora_check_is_the_shared_one() -> None:
    """One implementation for this A/B and the A14B unit (#1592); its cases
    are in tests/test_videogen_lora_check.py."""
    assert a14b_ab.lora_lines is lora_check.lora_lines


def test_run_refuses_a_server_without_its_lora(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    deps = good_deps(gen)
    deps.server_log = lambda: GOOD_LOG.splitlines()[0]
    with pytest.raises(Refused, match="lora keys loaded"):
        run(env, deps=deps)
    assert gen.prompts == []


# --------------------------------------------------------------- the run ----


def test_run_sends_the_stored_rewrites_and_never_the_llm(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    no_llm(monkeypatch)
    gen = FakeGen()
    deps = good_deps(gen)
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
    assert block["commit"] == COMMIT
    assert len(block["lora_check"]) == 2
    fast = env["root"] / "out" / a14b_ab.FASTWAN / "goat-scooter-s1" / "clip.mp4"
    assert fast.read_bytes() == b"fastwan goat-scooter 1"
    # A second run resumes: every clip is good, so no request.
    again = FakeGen()
    deps.generate = again
    assert run(env, deps=deps) == 0
    assert again.prompts == []


def edit_run(env: dict[str, Any], run_name: str, change: Any) -> None:
    path = env["root"] / "out" / a14b_ab.A14B / run_name / "run.json"
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


MIXES = {
    "another prereg": lambda r: r[a14b_ab.BLOCK].update(prereg_sha256="0" * 64),
    "another recipe": lambda r: r[a14b_ab.BLOCK].update(recipe_sha256="0" * 64),
    "another stored prompt": lambda r: r[a14b_ab.BLOCK].update(prompt_sha256="0"),
    "the request sent another prompt": lambda r: r["request"]["fields"].update(
        prompt="a cat"
    ),
    "another seed": lambda r: r.update(seed=9),
    "another commit": lambda r: r[a14b_ab.BLOCK].update(commit="beef"),
}


@pytest.mark.parametrize("why", list(MIXES))
def test_run_refuses_a_run_made_under_other_terms(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    no_llm(monkeypatch)
    assert run(env, deps=good_deps()) == 0
    edit_run(env, "cat-vacuum-s2", MIXES[why])
    gen = FakeGen()
    with pytest.raises(Refused, match=why):
        run(env, deps=good_deps(gen))
    assert gen.prompts == []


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

    deps = a14b_ab.RunDeps(generate=boom, frames=boom, claim=boom, server_log=boom)
    caplog.set_level("INFO")
    assert run(env, dry_run=True, deps=deps) == 0
    jobs = [r.getMessage() for r in caplog.records if "/30 " in r.getMessage()]
    assert len(jobs) == 30
    assert jobs[0].startswith(" 1/30 wan-t2v-4step goat-scooter-s1")
    assert jobs[-1].startswith("30/30 wan-t2v-4step penguin-sled-s3")
    assert not env["root"].exists()


# ------------------------------------------------------------ the pairing ----


def write_scores(env: dict[str, Any], scores: pathlib.Path) -> None:
    """One pass. On every prompt, A14B wins seed 1 (all action items against
    none), loses seed 2 (the reverse) and ties seed 3 (both all). Non-action
    items are false for both."""
    setup = env["setup"]
    action_true = {
        (a14b_ab.A14B, 1): True,
        (a14b_ab.FASTWAN, 1): False,
        (a14b_ab.A14B, 2): False,
        (a14b_ab.FASTWAN, 2): True,
        (a14b_ab.A14B, 3): True,
        (a14b_ab.FASTWAN, 3): True,
    }
    for arm in a14b_ab.ARMS:
        for name, seed in setup.pairs():
            run_json = env["root"] / "out" / arm / f"{name}-s{seed}" / "run.json"
            run = json.loads(run_json.read_text())
            clip_sha = run.get("clip_sha256") or run["output"]["sha256"]
            acts = setup.actions[name]
            items = [
                {"n": i, "true": i in acts and action_true[(arm, seed)]}
                for i in range(1, setup.sizes[name] + 1)
            ]
            path = scores / arm / f"{name}-s{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            defects = 2 if arm == a14b_ab.FASTWAN else 1
            data = {"clip_sha256": clip_sha, "items": items, "defects": defects}
            path.write_text(json.dumps(data))


@pytest.fixture
def scored(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    no_llm(monkeypatch)
    assert run(env, deps=good_deps()) == 0
    env["passes"] = [env["root"] / "scores-1", env["root"] / "scores-2"]
    for path in env["passes"]:
        write_scores(env, path)
    return env


def analyze(env: dict[str, Any], **kw: Any) -> list[str]:
    args: dict[str, Any] = {
        "prereg_path": env["prereg"],
        "pinned": sha256(env["prereg"]),
        "git": fake_git,
    }
    args.update(kw)
    prereg = a14b_ab.load_prereg(env["prereg"])
    passes = kw.pop("passes", env["passes"])
    args.pop("passes", None)
    return a14b_ab.analyze(prereg, env["root"], passes, **args)


def test_analyze_pairs_by_prompt_and_seed(scored: dict[str, Any]) -> None:
    lines = analyze(scored)
    text = "\n".join(lines)
    assert "action share: wan-t2v-4step wins 10, loses 10, ties 10 of 30 pairs" in text
    assert "Verdict: LEVEL" in text
    rows = [ln for ln in lines if ln.startswith("| goat-scooter |")]
    assert [r.split(" | ")[4] for r in rows] == ["+1.000", "-1.000", "+0.000"]
    assert "defects (fewer wins): wan-t2v-4step wins 30, loses 0" in text
    assert "Wh per clip (outlet energy_wh): median 4.30" in text
    assert "not the same measurement" in text
    assert f"A14B commit: {COMMIT}." in text


def test_analyze_refuses_a_changed_prereg(scored: dict[str, Any]) -> None:
    with pytest.raises(Refused, match="not the frozen"):
        analyze(scored, pinned="0" * 64)


def test_analyze_needs_both_passes(scored: dict[str, Any]) -> None:
    with pytest.raises(Refused, match="2 blind passes, not 1"):
        analyze(scored, passes=scored["passes"][:1])
    (scored["passes"][1] / a14b_ab.A14B / "pug-bicycle-s3.json").unlink()
    with pytest.raises(Refused, match="no .*pug-bicycle-s3.json"):
        analyze(scored)


def test_analyze_refuses_a_missing_score(scored: dict[str, Any]) -> None:
    (scored["passes"][0] / a14b_ab.A14B / "cat-vacuum-s2.json").unlink()
    with pytest.raises(Refused, match="no .*cat-vacuum-s2.json"):
        analyze(scored)


def test_analyze_refuses_an_extra_score(scored: dict[str, Any]) -> None:
    extra = scored["passes"][0] / a14b_ab.FASTWAN / "cat-vacuum-s4.json"
    extra.write_text("{}")
    with pytest.raises(Refused, match="extra .*cat-vacuum-s4.json"):
        analyze(scored)


def test_analyze_refuses_an_extra_arm(scored: dict[str, Any]) -> None:
    (scored["passes"][0] / "rewrite-v2").mkdir()
    with pytest.raises(Refused, match="extra arm"):
        analyze(scored)


def test_analyze_refuses_a_partial_checklist(scored: dict[str, Any]) -> None:
    path = scored["passes"][1] / a14b_ab.A14B / "koala-rocker-s1.json"
    data = json.loads(path.read_text())
    data["items"] = data["items"][:-1]
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="does not score items"):
        analyze(scored)


def test_analyze_refuses_a_score_of_another_clip(scored: dict[str, Any]) -> None:
    path = scored["passes"][0] / a14b_ab.A14B / "owl-typewriter-s1.json"
    data = json.loads(path.read_text())
    data["clip_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="scores another clip"):
        analyze(scored)


def test_analyze_refuses_a_fastwan_clip_the_prereg_does_not_name(
    scored: dict[str, Any],
) -> None:
    # The run.json and both scores agree on another clip: only the prereg's
    # sha256 can tell.
    run_json = scored["root"] / "out" / a14b_ab.FASTWAN / "bear-wheelbarrow-s2"
    data = json.loads((run_json / "run.json").read_text())
    data["clip_sha256"] = "1" * 64
    (run_json / "run.json").write_text(json.dumps(data))
    for scores in scored["passes"]:
        path = scores / a14b_ab.FASTWAN / "bear-wheelbarrow-s2.json"
        s = json.loads(path.read_text())
        s["clip_sha256"] = "1" * 64
        path.write_text(json.dumps(s))
    with pytest.raises(Refused, match="not the FastWan clip the prereg names"):
        analyze(scored)


@pytest.mark.parametrize("why", [w for w in MIXES if w != "another commit"])
def test_analyze_refuses_an_a14b_run_made_under_other_terms(
    scored: dict[str, Any], why: str
) -> None:
    edit_run(scored, "hedgehog-ladder-s3", MIXES[why])
    with pytest.raises(Refused, match=why):
        analyze(scored)


def test_analyze_refuses_a14b_runs_from_two_commits(scored: dict[str, Any]) -> None:
    edit_run(scored, "hedgehog-ladder-s3", MIXES["another commit"])
    with pytest.raises(Refused, match="not one clean commit"):
        analyze(scored)


# ------------------------------------------------------------ the verdict ----


RULE = a14b_ab.Rule(
    alpha=0.05, resamples=2000, seed=1585, min_effect=Fraction(1, 10), passes=2
)


def by_prompt(per_prompt: Sequence[Sequence[float]]) -> dict[str, list[Fraction]]:
    return {
        f"p{i}": [Fraction(x).limit_denominator(1000) for x in ds]
        for i, ds in enumerate(per_prompt)
    }


@pytest.mark.parametrize(
    ("per_prompt", "want"),
    [
        ([[1 / 3, 1 / 3, 0]] * 10, "A14B BETTER"),
        ([[-1 / 3, -1 / 3, 0]] * 10, "A14B WORSE"),
        ([[0, 0, 0]] * 10, "ruled out"),
        ([[1, -1, 0]] * 10, "ruled out"),
        ([[1, 1, 1]] * 2 + [[-1, -1, -1]] * 2 + [[0, 0, 0]] * 6, "inconclusive"),
        # 27 small wins, 3 large losses on one prompt: the sign test favors
        # A14B, but the mean is below 0, so the interval does not clear 0.
        ([[0.01] * 3] * 9 + [[-1, -1, -1]], "LEVEL"),
    ],
)
def test_decide_follows_the_frozen_rule(
    per_prompt: Sequence[Sequence[float]], want: str
) -> None:
    d = a14b_ab.decide(by_prompt(per_prompt), RULE)
    assert want in d.verdict


def test_decide_needs_the_interval_as_well_as_the_sign_test() -> None:
    d = a14b_ab.decide(by_prompt([[0.01] * 3] * 9 + [[-1, -1, -1]]), RULE)
    assert d.sign_p < 0.05 and d.wins > d.losses
    assert d.low < 0
    assert d.verdict.startswith("LEVEL")


def test_cli_accepts_root_and_source_root_before_or_after_subcommand() -> None:
    """#1590: `--root` and `--source-root` work after the subcommand as well
    as before it."""
    p = a14b_ab.build_parser()
    before = p.parse_args(
        ["--root", "/tmp/a", "--source-root", "/tmp/s", "run", "--dry-run"]
    )
    after = p.parse_args(
        ["run", "--dry-run", "--root", "/tmp/a", "--source-root", "/tmp/s"]
    )
    assert (before.root, before.source_root) == (
        pathlib.Path("/tmp/a"),
        pathlib.Path("/tmp/s"),
    )
    assert (after.root, after.source_root) == (before.root, before.source_root)
    defaulted = p.parse_args(["run", "--dry-run"])
    assert (defaulted.root, defaulted.source_root) == (
        a14b_ab.ROOT,
        a14b_ab.SOURCE_ROOT,
    )


def test_a14b_run_stamps_prereg_prompts_sha256_at_top_level(
    env: dict[str, Any],
) -> None:
    """#1590: top-level `prompts_sha256` on run.json matches the prereg's
    meme-v2 prompts file, not generate.py's default v1.json."""
    plans: list[generate.Plan] = []

    def capture_gen(plan: generate.Plan, server: str, out: pathlib.Path) -> int:
        plans.append(plan)
        return FakeGen()(plan, server, out)

    deps = good_deps(capture_gen)
    assert run(env, deps=deps) == 0
    want_prompts_path = env["prereg"].parent / str(
        json.loads(env["prereg"].read_text())["prompts"]
    )
    assert plans and all(pl.prompts_file == want_prompts_path for pl in plans)
    one = env["root"] / "out" / a14b_ab.A14B / "goat-scooter-s1" / "run.json"
    record = json.loads(one.read_text())
    assert record["prompts_sha256"] == record[a14b_ab.BLOCK]["prompts_sha256"]
    assert record["prompts_sha256"] == sha256(want_prompts_path)
