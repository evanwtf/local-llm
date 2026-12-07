"""scripts/hf_pinned_fetch.py: the hashes and the verify step.

No network: the download is curl, untested here. What would corrupt data
silently is a wrong hash or a verify that passes a bad file, so those are
pinned against values from `git hash-object` and `sha256sum`.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import hf_pinned_fetch as hpf

HELLO = b"hello\n"
#: `printf 'hello\n' | git hash-object --stdin`
HELLO_BLOB_SHA1 = "ce013625030ba8dba906f756967f9e9ca394464a"
#: `printf 'hello\n' | sha256sum`
HELLO_SHA256 = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"


def test_git_blob_sha1_matches_git_hash_object(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "f"
    p.write_bytes(HELLO)
    assert hpf.git_blob_sha1(p) == HELLO_BLOB_SHA1


def test_sha256_of_a_known_string(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "f"
    p.write_bytes(HELLO)
    assert hpf.sha256(p) == HELLO_SHA256


def plain(size: int = len(HELLO), oid: str = HELLO_BLOB_SHA1) -> hpf.Entry:
    return hpf.Entry(path="config.json", size=size, oid=oid, lfs_sha256=None)


def lfs(sha: str = HELLO_SHA256) -> hpf.Entry:
    return hpf.Entry(
        path="w/model.safetensors", size=len(HELLO), oid="0" * 40, lfs_sha256=sha
    )


def put(dest: pathlib.Path, entry: hpf.Entry, data: bytes = HELLO) -> None:
    p = dest / entry.path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_verify_passes_a_good_plain_file_and_a_good_lfs_file(
    tmp_path: pathlib.Path,
) -> None:
    for e in (plain(), lfs()):
        put(tmp_path, e)
        assert hpf.verify(tmp_path, e) is None
    assert hpf.verify_all(tmp_path, [plain(), lfs()]) == []


def test_verify_reports_a_missing_file(tmp_path: pathlib.Path) -> None:
    assert hpf.verify(tmp_path, plain()) == "missing config.json"


def test_verify_reports_a_size_mismatch(tmp_path: pathlib.Path) -> None:
    e = plain(size=7)
    put(tmp_path, e)
    assert hpf.verify(tmp_path, e) == "size config.json: 6 != 7"


def test_verify_reports_a_hash_mismatch(tmp_path: pathlib.Path) -> None:
    e = plain()
    put(tmp_path, e, b"hellO\n")  # same size, other bytes
    got = hpf.verify(tmp_path, e)
    assert got is not None and got.startswith("hash config.json: ")
    assert got.endswith(f"!= {HELLO_BLOB_SHA1}")


def test_verify_checks_an_lfs_file_by_sha256_not_by_oid(
    tmp_path: pathlib.Path,
) -> None:
    """The LFS entry's `oid` is the pointer's SHA-1; the content is the lfs oid."""
    e = lfs(sha="f" * 64)
    put(tmp_path, e)
    assert hpf.verify(tmp_path, e) == (
        f"hash w/model.safetensors: {HELLO_SHA256} != {'f' * 64}"
    )


def test_parse_tree_keeps_files_and_reads_lfs() -> None:
    listing = [
        {"type": "directory", "oid": "1" * 40, "size": 0, "path": "w"},
        {"type": "file", "oid": HELLO_BLOB_SHA1, "size": 6, "path": "config.json"},
        {
            "type": "file",
            "oid": "2" * 40,
            "size": 6,
            "path": "w/model.safetensors",
            "lfs": {"oid": HELLO_SHA256, "size": 6, "pointerSize": 135},
        },
    ]
    got = hpf.parse_tree(listing)
    assert [e.path for e in got] == ["config.json", "w/model.safetensors"]
    assert got[0].lfs_sha256 is None and got[1].lfs_sha256 == HELLO_SHA256


def test_verify_only_exits_1_on_a_bad_file_and_0_when_all_good(
    tmp_path: pathlib.Path,
) -> None:
    tree = tmp_path / "tree.json"
    dest = tmp_path / "dest"
    tree.write_text(
        json.dumps(
            [{"type": "file", "oid": HELLO_BLOB_SHA1, "size": 6, "path": "config.json"}]
        )
    )
    args = ["org/repo", "abc123", str(dest), "--tree-json", str(tree), "--verify-only"]
    assert hpf.main(args) == 1  # missing
    put(dest, plain())
    assert hpf.main(args) == 0


# -- the file list must be complete (a partial list passed as success) ---------

#: The shape of `GET /api/models/<repo>/revision/<rev>?blobs=true`, read live
#: on TensorFold/Qwen4-35B-A3B-TFQ-4.60 at main on 2026-12-07 (64 siblings).
REVISION = {
    "id": "org/repo",
    "sha": "ecc9af014a43f7fe9d2774f008dae816544dfce4",
    "siblings": [
        {"rfilename": "config.json", "blobId": HELLO_BLOB_SHA1, "size": 6},
        {
            "rfilename": "w/model.safetensors",
            "blobId": "2" * 40,
            "size": 6,
            "lfs": {"sha256": HELLO_SHA256, "size": 6, "pointerSize": 135},
        },
    ],
}


def test_parse_revision_reads_siblings_and_the_resolved_sha() -> None:
    sha, got = hpf.parse_revision(REVISION)
    assert sha == REVISION["sha"]
    assert [e.path for e in got] == ["config.json", "w/model.safetensors"]
    assert got[0] == plain()
    assert got[1].lfs_sha256 == HELLO_SHA256 and got[1].oid == "2" * 40


def test_parse_revision_refuses_siblings_without_blobs() -> None:
    """Without ?blobs=true the siblings carry no size or hash."""
    bare = {"sha": "a" * 40, "siblings": [{"rfilename": "config.json"}]}
    with pytest.raises(ValueError, match="blobs=true"):
        hpf.parse_revision(bare)


def test_parse_tree_refuses_a_listing_of_a_full_page_or_more() -> None:
    """The tree API pages at 1,000 entries: a full page may be partial."""
    entry = {"type": "file", "oid": "1" * 40, "size": 1, "path": "f"}
    listing = [dict(entry, path=f"f{i}") for i in range(hpf.TREE_PAGE_LIMIT)]
    with pytest.raises(ValueError, match="1000"):
        hpf.parse_tree(listing)
    assert len(hpf.parse_tree(listing[:-1])) == hpf.TREE_PAGE_LIMIT - 1


def test_parse_tree_refuses_a_listing_with_a_next_page_link() -> None:
    with pytest.raises(ValueError, match="next"):
        hpf.parse_tree({"entries": [], "next": "https://huggingface.co/api/..."})


# -- paths from the listing never leave dest (L1) ------------------------------


@pytest.mark.parametrize(
    "rel", ["/etc/passwd", "../outside", "a/../../outside", "a/./../..", ""]
)
def test_a_path_that_could_leave_dest_is_refused(
    tmp_path: pathlib.Path, rel: str
) -> None:
    with pytest.raises(ValueError):
        hpf.safe_path(tmp_path, rel)


def test_a_symlink_inside_dest_cannot_lead_out(tmp_path: pathlib.Path) -> None:
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        hpf.safe_path(dest, "link/escaped")


def test_a_listing_with_a_bad_path_is_refused_at_parse() -> None:
    bad = [{"type": "file", "oid": "1" * 40, "size": 1, "path": "../x"}]
    with pytest.raises(ValueError):
        hpf.parse_tree(bad)
    rev = {"sha": "a" * 40, "siblings": [{"rfilename": "/x", "blobId": "1", "size": 1}]}
    with pytest.raises(ValueError):
        hpf.parse_revision(rev)


def test_the_resolve_url_quotes_the_path_and_keeps_slashes() -> None:
    url = hpf.resolve_url("org/repo", "abc", "dir/a b#c?.json")
    assert url == "https://huggingface.co/org/repo/resolve/abc/dir/a%20b%23c%3F.json"


# -- a file is skipped only when it verifies (L2) ------------------------------


class Curl:
    """Records curl calls; writes `data` to the -o file when it runs."""

    def __init__(self, data: bytes = HELLO) -> None:
        self.calls: list[list[str]] = []
        self.data = data

    def __call__(self, cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        out = pathlib.Path(cmd[cmd.index("-o") + 1])
        out.write_bytes(self.data)
        return subprocess.CompletedProcess(cmd, 0, "", "")


def test_a_good_file_is_skipped_without_curl(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    curl = Curl()
    monkeypatch.setattr(hpf.subprocess, "run", curl)
    put(tmp_path, plain())
    assert hpf.fetch("org/repo", "abc", tmp_path, plain()) is None
    assert curl.calls == []


def test_a_right_size_wrong_hash_file_is_fetched_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    curl = Curl()
    monkeypatch.setattr(hpf.subprocess, "run", curl)
    put(tmp_path, plain(), b"hellO\n")
    assert hpf.fetch("org/repo", "abc", tmp_path, plain()) is None
    assert len(curl.calls) == 1
    # the bad copy was removed first, so curl did not resume onto it
    assert hpf.verify(tmp_path, plain()) is None


def test_curl_gives_up_on_a_stalled_transfer_and_retries_all_errors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    curl = Curl()
    monkeypatch.setattr(hpf.subprocess, "run", curl)
    hpf.fetch("org/repo", "abc", tmp_path, plain())
    cmd = curl.calls[0]
    assert cmd[cmd.index("--speed-limit") + 1] == "1024"
    assert cmd[cmd.index("--speed-time") + 1] == "120"
    assert "--retry-all-errors" in cmd
