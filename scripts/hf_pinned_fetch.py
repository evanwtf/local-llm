"""Fetch a Hugging Face repo at a pinned revision over plain resolve URLs, then verify.

Use it when `hf download --revision <sha>` fails on a renamed repository: its
resolve cache answers "File not found in repository" (#1624, 2026-12-05).
That message can also mean the revision is gone upstream (a squashed history);
check the repo's commit list first, and remember that an approval covers one
revision only (docs/approved-sources.md).

Input is the repo's tree listing at the revision, saved as JSON:

    curl -fsSL "https://huggingface.co/api/models/<repo>/tree/<rev>?recursive=true" > tree.json

The API pages a listing longer than 1,000 entries; this script reads one page.
It fetches public files only: it sends no token.

Each file downloads with `curl` (resumable, 5 retries, 8 at a time), then every
file is checked against the listing: LFS files by sha256, other files by git
blob SHA-1 (the `oid` the listing gives). `--verify-only` checks a tree that is
already on disk, for example the copy on the second node. Exit 1 on any missing
file, size mismatch, hash mismatch or curl failure.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import pathlib
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

#: curl exit 33: "range not satisfiable", which `-C -` returns on a file that
#: is already complete. Verification decides whether it is good.
CURL_RANGE_DONE = 33


@dataclass(frozen=True)
class Entry:
    """One file in the tree listing."""

    path: str
    size: int
    oid: str  # git blob SHA-1
    lfs_sha256: str | None  # set for an LFS file


def parse_tree(listing: object) -> list[Entry]:
    """The file entries of a Hub tree listing (directories are skipped)."""
    if not isinstance(listing, list):
        raise TypeError("the tree listing is not a JSON list")
    out: list[Entry] = []
    for raw in listing:
        if not isinstance(raw, dict) or raw.get("type") != "file":
            continue
        lfs = raw.get("lfs")
        out.append(
            Entry(
                path=str(raw["path"]),
                size=int(raw["size"]),
                oid=str(raw["oid"]),
                lfs_sha256=str(lfs["oid"]) if isinstance(lfs, dict) else None,
            )
        )
    return out


def git_blob_sha1(path: pathlib.Path) -> str:
    """The SHA-1 that `git hash-object` gives the file."""
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo: str, rev: str, dest: pathlib.Path, entry: Entry) -> str | None:
    """Download one file. Return an error line, or None."""
    out = dest / entry.path
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == entry.size:
        logger.info("skip %s (already %d bytes)", entry.path, entry.size)
        return None
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{entry.path}"
    cmd = ["curl", "-fsSL", "--retry", "5", "--retry-delay", "5"]
    cmd += ["-C", "-", "-o", str(out), url]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode not in (0, CURL_RANGE_DONE):
        return f"curl {entry.path}: rc={r.returncode} {r.stderr.strip()[:200]}"
    logger.info("got %s %d bytes", entry.path, entry.size)
    return None


def verify(dest: pathlib.Path, entry: Entry) -> str | None:
    """Check one file against the listing. Return an error line, or None."""
    p = dest / entry.path
    if not p.exists():
        return f"missing {entry.path}"
    size = p.stat().st_size
    if size != entry.size:
        return f"size {entry.path}: {size} != {entry.size}"
    if entry.lfs_sha256 is not None:
        got, want = sha256(p), entry.lfs_sha256
    else:
        got, want = git_blob_sha1(p), entry.oid
    return None if got == want else f"hash {entry.path}: {got} != {want}"


def verify_all(dest: pathlib.Path, entries: Sequence[Entry]) -> list[str]:
    with cf.ThreadPoolExecutor(4) as ex:
        return [m for m in ex.map(lambda e: verify(dest, e), entries) if m]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("repo", help="the Hub repo, <org>/<name>")
    ap.add_argument("rev", help="the full or short commit sha to fetch")
    ap.add_argument("tree_json", type=pathlib.Path, help="the tree listing at rev")
    ap.add_argument("dest", type=pathlib.Path, help="the target directory")
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="download nothing; check the files already in dest",
    )
    args = ap.parse_args(argv)
    logs.configure()

    entries = parse_tree(json.loads(args.tree_json.read_text()))
    total = sum(e.size for e in entries)
    logger.info("%d files, %d bytes, in %s", len(entries), total, args.dest)
    failed: list[str] = []
    if not args.verify_only:
        with cf.ThreadPoolExecutor(8) as ex:
            jobs = ex.map(lambda e: fetch(args.repo, args.rev, args.dest, e), entries)
            failed = [m for m in jobs if m]
        for m in failed:
            logger.error("%s", m)
        logger.info("download pass done; verifying")
    bad = verify_all(args.dest, entries)
    for m in bad:
        logger.error("%s", m)
    lfs_n = sum(e.lfs_sha256 is not None for e in entries)
    logger.info(
        "verified %d of %d files (%d by sha256, %d by git blob SHA-1); %d bad",
        len(entries) - len(bad),
        len(entries),
        lfs_n,
        len(entries) - lfs_n,
        len(bad),
    )
    return 1 if bad or failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
