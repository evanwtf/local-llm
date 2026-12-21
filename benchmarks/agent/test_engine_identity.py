"""Which engine build served a row (#192).

A row must name the engine build that produced it, the way the decode A/Bs
already do. Two kinds of engine have to work: a git tree (ds4, llama.cpp),
whose version is a sha, and a brew binary (ollama, mtplx, mlx-serve), whose
version is `--version` output. `engine_dirty` and `engine_built` are not
padding -- a sha names a commit, not a binary, and a tree rebuilt from
uncommitted changes reports a clean sha while running different code.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import time

import engine_identity
import pytest


def _git_tree(tmp_path, *, dirty: bool = False) -> pathlib.Path:
    """A throwaway git tree with one commit, optionally with uncommitted code."""
    tree = tmp_path / "tree"
    tree.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tree, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=tree, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tree, check=True)
    (tree / "f").write_text("one\n")
    subprocess.run(["git", "add", "f"], cwd=tree, check=True)
    subprocess.run(["git", "commit", "-qm", "one"], cwd=tree, check=True)
    if dirty:
        (tree / "f").write_text("two\n")
    return tree


def test_a_git_tree_reports_its_sha(tmp_path):
    tree = _git_tree(tmp_path)
    got = engine_identity.identity("ds4", tree=str(tree))
    assert got["engine_name"] == "ds4"
    assert got["engine_version"], "a git tree must report a sha"
    assert got["engine_tree"] == str(tree)
    assert "engine_dirty" not in got, "a clean tree is not dirty"


def test_an_engine_with_an_empty_entry_still_reports_its_git_sha(tmp_path):
    """exllamav3 (#1435) registers `{}`: a tree, no binary. Its rows must carry
    the overlay checkout's sha, not nothing."""
    tree = _git_tree(tmp_path)
    got = engine_identity.identity("exllamav3", tree=str(tree))
    assert got["engine_name"] == "exllamav3"
    assert got["engine_version"]
    assert got["engine_tree"] == str(tree)
    assert "engine_built" not in got


def test_hyperflare_is_a_tree_built_engine_with_a_binary(tmp_path):
    """#1459: Hyperflare is a cargo build in a git checkout. A row carries the
    checkout's sha and the mtime of `flare-cli/target/release/flare`."""
    tree = _git_tree(tmp_path)
    # cargo's target directory is ignored, as in the upstream checkout.
    (tree / ".gitignore").write_text("target/\n")
    subprocess.run(["git", "add", ".gitignore"], cwd=tree, check=True)
    subprocess.run(["git", "commit", "-qm", "ignore"], cwd=tree, check=True)
    binary = tree / "flare-cli" / "target" / "release" / "flare"
    binary.parent.mkdir(parents=True)
    binary.write_text("")
    got = engine_identity.identity("hyperflare", tree=str(tree))
    assert got["engine_name"] == "hyperflare"
    assert got["engine_version"], "a git tree must report a sha"
    assert got["engine_tree"] == str(tree)
    assert "engine_dirty" not in got, "a clean tree is not dirty"
    assert got["engine_built"], "the built binary's mtime must be recorded"


def test_a_dirty_git_tree_is_marked_dirty(tmp_path):
    tree = _git_tree(tmp_path, dirty=True)
    got = engine_identity.identity("ds4", tree=str(tree))
    assert got["engine_dirty"] is True, "uncommitted code must be recorded"


def test_an_unknown_engine_is_omitted_not_unrecorded():
    """`unrecorded` is a real answer for a server the harness did not start."""
    assert engine_identity.identity("no-such-engine") == {}


def test_a_brew_binary_reports_version_output(tmp_path, monkeypatch):
    """mlx-serve is a brew install; its version is --version, not a sha."""
    fake = tmp_path / "mlx-serve"
    fake.write_text("#!/bin/sh\necho 'mlx-serve 0.1.2'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda _: str(fake))
    got = engine_identity.identity("mlx-serve")
    assert got["engine_name"] == "mlx-serve"
    assert got["engine_version"] == "mlx-serve 0.1.2"
    assert "engine_dirty" not in got, "a brew binary has no tree to be dirty"
    assert got["engine_tree"] == str(fake.parent)


def test_mlx_serve_identity_records_the_draft_source_and_pld_tuning(
    tmp_path, monkeypatch
):
    """#262: an mlx-serve row must say which speculative source ran and its
    tuning, from the running server's argv."""
    model = tmp_path / "Qwen3.8-Flash-Next-MLX-Serve-mixed-4-8bit"
    model.mkdir()  # ships neither mtp/ nor drafter/ -> PLD
    argv = ["mlx-serve", "--model", str(model), "--serve"]
    monkeypatch.setattr(engine_identity, "_argv_of", lambda _name: argv)
    got = engine_identity.identity("mlx-serve")
    assert got["pld"] == "on"
    assert got["draft_source"] == "pld"
    assert got["pld_draft_len"] == 5
    assert got["pld_key_len"] == 3


def test_mlx_serve_identity_reads_the_argv_once(tmp_path, monkeypatch):
    """`pld` and `draft_source` must come from one argv snapshot -- a restart
    between two probes would otherwise pair fields from different processes."""
    model = tmp_path / "pack"
    model.mkdir()
    calls: list[str] = []

    def fake_argv(name: str) -> list[str]:
        calls.append(name)
        return ["mlx-serve", "--model", str(model)]

    monkeypatch.setattr(engine_identity, "_argv_of", fake_argv)
    engine_identity.identity("mlx-serve")
    assert calls == ["mlx-serve"], "the argv was probed more than once"


def test_no_running_mlx_serve_records_no_draft_source(monkeypatch):
    """No server means the fields are absent, not guessed. `pld` is n/a."""
    monkeypatch.setattr(engine_identity, "_argv_of", lambda _name: None)
    got = engine_identity.identity("mlx-serve")
    assert got["pld"] == "n/a"
    assert "draft_source" not in got


def test_ds4_identity_has_no_draft_source(tmp_path):
    """The draft fields are mlx-serve's; ds4's MTP state is #39, not this."""
    tree = _git_tree(tmp_path)
    got = engine_identity.identity("ds4", tree=str(tree))
    assert "draft_source" not in got
    assert "pld" not in got


def test_a_tree_based_mlx_serve_records_the_sha_not_the_brew_version(
    tmp_path, monkeypatch
):
    """#225 arm B is a git checkout; its rows must name the sha, not the brew
    --version. Passing the tree makes identity() take the git branch."""
    tree = _git_tree(tmp_path)
    fake = tmp_path / "brew-mlx-serve"
    fake.write_text("#!/bin/sh\necho 'mlx-serve 26.9.1'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda _: str(fake))
    got = engine_identity.identity("mlx-serve", tree=str(tree))
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=tree,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert got["engine_version"] == sha
    assert got["engine_version"] != "mlx-serve 26.9.1"
    assert got["engine_tree"] == str(tree)


def test_a_tree_based_mlx_serve_records_the_tree_binarys_mtime(tmp_path, monkeypatch):
    """engine_built must be the tree's own zig build, not the brew binary's.

    The mtime is the one fact that survives a rebuild from uncommitted code; a
    tree-based arm that records the brew binary's mtime would hide a rebuild
    exactly when the sha is unchanged. `binary_rel` is what makes _binary_path
    resolve to the tree's build rather than falling through to PATH.
    """
    tree = _git_tree(tmp_path)
    built = tree / "zig-out" / "bin" / "mlx-serve"
    built.parent.mkdir(parents=True)
    built.write_text("#!/bin/sh\necho hi\n")
    built.chmod(0o755)
    fake = tmp_path / "brew-mlx-serve"
    fake.write_text("#!/bin/sh\necho 'mlx-serve 26.9.1'\n")
    fake.chmod(0o755)
    # A distinct mtime, or the test is vacuous: two binaries created within the
    # same second have equal truncated-to-seconds mtimes, and the brew binary
    # would win without being noticed.
    os.utime(fake, (0, 0))
    monkeypatch.setattr(shutil, "which", lambda _: str(fake))
    got = engine_identity.identity("mlx-serve", tree=str(tree))
    m = int(built.stat().st_mtime)
    expected = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(m))
    assert got["engine_built"] == expected


def test_two_mlx_serve_builds_produce_different_engine_versions(tmp_path, monkeypatch):
    """#225: the two arms must be distinguishable after the fact.

    A brew arm (no tree) reports the --version string; a git arm (tree) reports
    the sha. If both reported the brew version the run would be worthless -- the
    field is the only thing separating the arms in the ledger.
    """
    tree = _git_tree(tmp_path)
    fake = tmp_path / "brew-mlx-serve"
    fake.write_text("#!/bin/sh\necho 'mlx-serve 26.9.1'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda _: str(fake))
    brew = engine_identity.identity("mlx-serve")
    git = engine_identity.identity("mlx-serve", tree=str(tree))
    assert brew["engine_version"] == "mlx-serve 26.9.1"
    assert git["engine_version"] != brew["engine_version"]


def test_the_two_mlx_serve_backends_are_distinguishable() -> None:
    """#225: arm A (brew) and arm B (git) must not pool in the ledger.

    Same URL and pack, different names; the git arm declares its tree so
    engine_identity stamps the sha, the brew arm does not.
    """
    import tomllib

    with (pathlib.Path(__file__).parent / "tasks.toml").open("rb") as fh:
        backends = tomllib.load(fh)["backend"]
    brew = backends["qwen38fnmlxserve"]
    git = backends["qwen38fnmlxserve-git"]
    assert brew["engine"] == git["engine"] == "mlx-serve"
    assert brew["base_url"] == git["base_url"], "same URL"
    assert brew["model"] == git["model"], "same pack"
    assert "engine_tree" not in brew, "the brew arm has no tree"
    assert git["engine_tree"] == "~/git/mlx-serve"


def test_engine_built_is_the_binary_mtime_in_iso(tmp_path):
    """A rebuilt binary has a new mtime even when the sha is unchanged.

    The mtime is written in ISO 8601 with an explicit offset, the same shape
    the harness uses for every timestamp, so a row is comparable across runs.
    """
    tree = _git_tree(tmp_path)
    binary = tree / "ds4-server"
    binary.write_text("#!/bin/sh\necho hi\n")
    binary.chmod(0o755)
    got = engine_identity.identity("ds4", tree=str(tree))
    m = int(binary.stat().st_mtime)
    expected = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(m))
    assert got["engine_built"] == expected


def test_a_failed_git_status_is_unknown_not_clean(tmp_path, monkeypatch):
    """A git that cannot answer must not read as a clean tree.

    `_git` returns None on failure and "" when clean; both are falsy, so a
    naive `if status:` would omit `engine_dirty` either way and a failed
    status would read as verified-clean. The tri-state keeps them apart.
    """
    tree = _git_tree(tmp_path)
    real = engine_identity._git

    def flaky(*args, **kw):
        if args and args[0] == "status":
            return None
        return real(*args, **kw)

    monkeypatch.setattr(engine_identity, "_git", flaky)
    got = engine_identity.identity("ds4", tree=str(tree))
    assert got["engine_dirty"] == "unknown"


def test_a_hosted_backend_has_no_engine() -> None:
    """opus5 is hosted Claude; stamping a local ds4 sha on it would be
    invented provenance on the baseline every local number is read against."""
    import tomllib

    with (pathlib.Path(__file__).parent / "tasks.toml").open("rb") as fh:
        backends = tomllib.load(fh)["backend"]
    assert "engine" not in backends["opus5"]


def _ds4_tree_from_description(desc: str) -> str | None:
    """The tree a ds4 description names, or None if it names none."""
    if "ds4-metal-228" in desc:
        return "~/git/ds4-metal-228"
    if "ds4-metal-head" in desc:
        return "~/git/ds4-metal-head"
    if "ds4-metal" in desc:
        return "~/git/ds4-metal"
    if "ivanfioravanti/ds4" in desc:
        return "~/git/ds4-ivan-qwen38fn"
    if "upstream/main" in desc:
        return "~/git/ds4-main"
    return None


def test_every_ds4_backend_whose_description_names_a_tree_declares_it() -> None:
    """A description that names a tree must declare it, or the row would
    resolve to nothing -- or, before #195, to the wrong fork. ds4 has four
    trees, so a wrong default is worse than none."""
    import tomllib

    with (pathlib.Path(__file__).parent / "tasks.toml").open("rb") as fh:
        backends = tomllib.load(fh)["backend"]
    for name, cfg in backends.items():
        if cfg.get("engine") != "ds4":
            continue
        expected = _ds4_tree_from_description(cfg.get("description", ""))
        if expected is None:
            continue
        assert cfg.get("engine_tree") == expected, (
            f"{name} names {expected!r} in its description but declares "
            f"{cfg.get('engine_tree')!r}"
        )


def test_pld_reads_the_running_argv_not_a_belief(monkeypatch):
    """--no-pld in the served process's argv is the only thing that means off."""
    monkeypatch.setattr(
        engine_identity, "_argv_of", lambda _b: ["mlx-serve", "--serve", "--no-pld"]
    )
    assert engine_identity.pld_state() == "off"
    monkeypatch.setattr(
        engine_identity, "_argv_of", lambda _b: ["mlx-serve", "--serve", "--ctx-size"]
    )
    assert engine_identity.pld_state() == "on"


def test_no_server_is_not_the_same_as_pld_off(monkeypatch):
    """The distinction this field exists for.

    "n/a" means nothing was running to ask. Collapsing that into "off" would
    label every ds4-only run as one that disabled PLD, which is the exact
    class of confusion #191 paid for -- the same discipline `engine_dirty`
    uses when it refuses to write false for an unknown.
    """
    monkeypatch.setattr(engine_identity, "_argv_of", lambda _b: None)
    assert engine_identity.pld_state() == "n/a"
    assert engine_identity.pld_state() != "off"


def test_only_mlx_serve_carries_a_pld_key(monkeypatch, tmp_path):
    """An absent key must not read as a negative answer.

    ds4 has no PLD concept; writing "off" onto its rows would assert something
    about a draft path this field does not measure. ds4's own MTP state is #39.
    """
    monkeypatch.setattr(engine_identity, "_argv_of", lambda _b: ["mlx-serve"])
    assert "pld" in engine_identity.identity("mlx-serve")
    tree = tmp_path / "ds4"
    (tree / ".git").mkdir(parents=True)
    assert "pld" not in engine_identity.identity("ds4", tree=str(tree))


def test_a_brew_binary_reports_its_version_not_homebrews_git_sha(monkeypatch):
    """The bug this ordering exists to prevent, found by reading a real log.

    /opt/homebrew is itself a git checkout, so `git rev-parse` inside the
    Cellar answers with HOMEBREW's HEAD. Probing git before the Cellar labelled
    the 26.9.1 arm `mlx-serve/08e85c4e42` -- a real sha, of the wrong repo --
    while the source arm reported its own. Two arms both labelled with a sha
    and no way to tell them apart is worse than no label, and #225 compares
    exactly those two builds.
    """
    monkeypatch.setattr(
        engine_identity,
        "_argv_of",
        lambda n: (
            ["/opt/homebrew/Cellar/mlx-serve/26.9.1/bin/mlx-serve", "--serve"]
            if n == "mlx-serve"
            else None
        ),
    )
    monkeypatch.setattr(engine_identity, "_sha_of_tree", lambda _p: "08e85c4e42")
    assert engine_identity.running_engine() == "mlx-serve/26.9.1"


def test_a_source_build_reports_its_sha(monkeypatch):
    monkeypatch.setattr(
        engine_identity,
        "_argv_of",
        lambda n: (
            ["/Users/x/git/mlx-serve/zig-out/bin/mlx-serve"]
            if n == "mlx-serve"
            else None
        ),
    )
    monkeypatch.setattr(engine_identity, "_sha_of_tree", lambda _p: "25de4d5")
    assert engine_identity.running_engine() == "mlx-serve/25de4d5"


def test_nothing_serving_says_so(monkeypatch):
    """ "none" is a fact. A blank would read as a missing field."""
    monkeypatch.setattr(engine_identity, "_argv_of", lambda _n: None)
    assert engine_identity.running_engine() == "none"


# --- vLLM: a wheel in a venv, neither a git tree nor a brew binary (#332) ----


def _fake_vllm_venv(tmp_path, version: str = "0.29.0") -> pathlib.Path:
    """A throwaway venv whose `bin/python` prints a vLLM version for any args."""
    venv = tmp_path / "venvs" / "vllm"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text(f"#!/bin/sh\necho {version}\n")
    py.chmod(0o755)
    vbin = venv / "bin" / "vllm"
    vbin.write_text("#!/bin/sh\n")
    vbin.chmod(0o755)
    return venv


def test_vllm_reports_the_wheel_version_from_its_own_venv(tmp_path):
    """#332: the build is the wheel version, read from the venv's interpreter,
    not a PATH lookup that could resolve a different venv."""
    venv = _fake_vllm_venv(tmp_path, "0.29.0")
    got = engine_identity.identity("vllm", tree=str(venv))
    assert got["engine_name"] == "vllm"
    assert got["engine_version"] == "0.29.0"
    assert got["engine_tree"] == str(venv)
    assert "engine_built" in got, "the console-script mtime survives a reinstall"
    assert "engine_dirty" not in got, "a wheel has no tree to be dirty"


def test_vllm_without_a_venv_is_name_only_not_a_guess(tmp_path):
    """An absent venv records the name, never a guessed version or a tree that
    is not on disk -- the same 'never guess' rule as the other engines."""
    got = engine_identity.identity("vllm", tree=str(tmp_path / "no-such-venv"))
    assert got == {"engine_name": "vllm"}


def test_sushi_is_a_tree_built_engine(tmp_path):
    """#749: Sushi is built from source at a tag, so a row carries its sha."""
    tree = _git_tree(tmp_path)
    got = engine_identity.identity("sushi", tree=str(tree))
    assert got["engine_name"] == "sushi"
    assert got["engine_version"], "a git tree must report a sha"
    assert got["engine_tree"] == str(tree)
    assert "sushi" in engine_identity.RESIDENT


def test_smalltide_is_a_release_archive_with_a_version_file(tmp_path):
    """#1790: SmallTide is an unpacked release archive, not a git tree. Its
    VERSION file is the version; the binary's mtime is the build."""
    (tmp_path / "VERSION").write_text("0.4.3\n")
    (tmp_path / "smalltide-cli").write_text("")
    got = engine_identity.identity("smalltide", tree=str(tmp_path))
    assert got["engine_name"] == "smalltide"
    assert got["engine_version"] == "0.4.3"
    assert got["engine_tree"] == str(tmp_path)
    assert got["engine_built"]


def test_a_smalltide_tree_without_a_version_file_names_no_version(tmp_path):
    got = engine_identity.identity("smalltide", tree=str(tmp_path))
    assert "engine_version" not in got
    assert "engine_built" not in got


REXL3_ASSET = "rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121"


def test_rexl3_takes_its_version_from_the_release_asset_name(tmp_path):
    """#1791: one prebuilt binary, no VERSION file and no git tree. The other
    release assets beside it do not count."""
    (tmp_path / REXL3_ASSET).write_text("")
    (tmp_path / "rexl3-cluster-0.1.5-5b710c61-linux-aarch64-sm121").write_text("")
    (tmp_path / "rexl3-engine-source-0.1.5-5b710c61.tar.gz").write_text("")
    got = engine_identity.identity("rexl3", tree=str(tmp_path))
    assert got["engine_name"] == "rexl3"
    assert got["engine_version"] == "0.1.5-5b710c61"
    assert got["engine_tree"] == str(tmp_path)
    assert got["engine_built"]
    assert engine_identity.release_binary("rexl3", tmp_path) == (
        tmp_path / REXL3_ASSET,
        "0.1.5",
        "5b710c61",
    )


@pytest.mark.parametrize(
    "names",
    [
        [],
        # Two releases side by side: neither is guessed.
        [REXL3_ASSET, "rexl3-serve-0.1.6-0123abcd-linux-aarch64-sm121"],
        # A partial download and a bare name carry no version.
        [f"{REXL3_ASSET}.part", "rexl3-serve"],
    ],
)
def test_a_rexl3_tree_without_one_release_binary_names_no_version(tmp_path, names):
    for name in names:
        (tmp_path / name).write_text("")
    got = engine_identity.identity("rexl3", tree=str(tmp_path))
    assert "engine_version" not in got
    assert "engine_built" not in got
    assert engine_identity.release_binary("rexl3", tmp_path) is None


def test_a_missing_rexl3_tree_names_no_version(tmp_path):
    assert engine_identity.release_binary("rexl3", tmp_path / "absent") is None
    assert engine_identity.release_binary("smalltide", tmp_path) is None
