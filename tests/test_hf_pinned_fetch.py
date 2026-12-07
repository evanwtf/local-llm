"""scripts/hf_pinned_fetch.py: the hashes and the verify step.

No network: the download is curl, untested here. What would corrupt data
silently is a wrong hash or a verify that passes a bad file, so those are
pinned against values from `git hash-object` and `sha256sum`.
"""

from __future__ import annotations

import json
import pathlib
import sys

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
    args = ["org/repo", "abc123", str(tree), str(dest), "--verify-only"]
    assert hpf.main(args) == 1  # missing
    put(dest, plain())
    assert hpf.main(args) == 0
