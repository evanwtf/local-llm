"""Fetch a Hugging Face repo at a pinned revision over plain resolve URLs, then verify.

Use it when `hf download --revision <sha>` fails on a renamed repository: its
resolve cache answers "File not found in repository" (#1624, 2026-12-05).
That message can also mean the revision is gone upstream (a squashed history);
check the repo's commit list first, and remember that an approval covers one
revision only (docs/approved-sources.md).

The file list comes from one unpaged call,

    GET https://huggingface.co/api/models/<repo>/revision/<rev>?blobs=true

whose `siblings` carry each file's name, size, git blob id and LFS sha256. The
files are fetched at the sha that call resolves, so a moving branch name cannot
change under the download. `--tree-json FILE` reads a saved tree listing
(`/api/models/<repo>/tree/<rev>?recursive=true`) instead; the tree API pages at
1,000 entries, so a listing of 1,000 or more entries, or one with a next-page
link, is refused rather than fetched in part. It fetches public files only: it
sends no token.

Each file downloads with `curl` (resumable, retries on every error, gives up
on a transfer under 1 KiB/s for 2 minutes, 8 at a time). A file already on
disk is skipped only when its size and hash match. Then every file is checked:
LFS files by sha256, other files by git blob SHA-1. A path in the listing that
is absolute, has a `..` part, or resolves outside the target is refused.
`--verify-only` checks a tree that is already on disk, for example the copy on
the second node. Exit 1 on any missing file, size mismatch, hash mismatch or
curl failure.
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
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

#: curl exit 33: "range not satisfiable", which `-C -` returns on a file that
#: is already complete. Verification decides whether it is good.
CURL_RANGE_DONE = 33

#: The tree API returns at most this many entries per page.
TREE_PAGE_LIMIT = 1000

HUB = "https://huggingface.co"


@dataclass(frozen=True)
class Entry:
    """One file in the tree listing."""

    path: str
    size: int
    oid: str  # git blob SHA-1
    lfs_sha256: str | None  # set for an LFS file


def check_rel(rel: str) -> str:
    """Refuse a listing path that is empty, absolute, or has a `..` part."""
    parts = pathlib.PurePosixPath(rel).parts
    if not rel or rel.startswith("/") or ".." in parts:
        raise ValueError(f"unsafe path in the listing: {rel!r}")
    return rel


def safe_path(dest: pathlib.Path, rel: str) -> pathlib.Path:
    """`dest / rel`, refused unless it resolves inside dest (symlinks too)."""
    out = dest / check_rel(rel)
    if not out.resolve().is_relative_to(dest.resolve()):
        raise ValueError(f"path leaves the target: {rel!r}")
    return out


def resolve_url(repo: str, rev: str, rel: str) -> str:
    return f"{HUB}/{repo}/resolve/{rev}/{urllib.parse.quote(rel, safe='/')}"


def parse_tree(listing: object) -> list[Entry]:
    """The file entries of a Hub tree listing (directories are skipped).

    A full page (TREE_PAGE_LIMIT entries) or a next-page link means the
    listing may be partial, and a partial list would verify as a success.
    """
    if isinstance(listing, dict) and listing.get("next"):
        raise ValueError("the tree listing has a next-page link; it is partial")
    if not isinstance(listing, list):
        raise TypeError("the tree listing is not a JSON list")
    if len(listing) >= TREE_PAGE_LIMIT:
        raise ValueError(
            f"the tree listing has {len(listing)} entries; at {TREE_PAGE_LIMIT}"
            " the API pages, so it may be partial. Use the revision API."
        )
    out: list[Entry] = []
    for raw in listing:
        if not isinstance(raw, dict) or raw.get("type") != "file":
            continue
        lfs = raw.get("lfs")
        out.append(
            Entry(
                path=check_rel(str(raw["path"])),
                size=int(raw["size"]),
                oid=str(raw["oid"]),
                lfs_sha256=str(lfs["oid"]) if isinstance(lfs, dict) else None,
            )
        )
    return out


def parse_revision(meta: object) -> tuple[str, list[Entry]]:
    """The resolved sha and the files of a `revision/<rev>?blobs=true` answer."""
    if not isinstance(meta, dict) or not isinstance(meta.get("siblings"), list):
        raise TypeError("the revision answer has no siblings list")
    out: list[Entry] = []
    for raw in meta["siblings"]:
        if "size" not in raw or "blobId" not in raw:
            raise ValueError("a sibling has no size or blobId: ask with ?blobs=true")
        lfs = raw.get("lfs")
        out.append(
            Entry(
                path=check_rel(str(raw["rfilename"])),
                size=int(raw["size"]),
                oid=str(raw["blobId"]),
                lfs_sha256=str(lfs["sha256"]) if isinstance(lfs, dict) else None,
            )
        )
    return str(meta["sha"]), out


def read_revision(repo: str, rev: str) -> tuple[str, list[Entry]]:
    url = f"{HUB}/api/models/{repo}/revision/{urllib.parse.quote(rev)}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        return parse_revision(json.load(r))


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
    """Download one file. Return an error line, or None.

    A file on disk is skipped only when it verifies. One at full size (or
    larger) that does not is removed first: resuming onto it keeps the bad
    bytes. A shorter one resumes.
    """
    out = safe_path(dest, entry.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size >= entry.size:
        if verify(dest, entry) is None:
            logger.info("skip %s (%d bytes, verified)", entry.path, entry.size)
            return None
        logger.warning("refetch %s: on disk it does not verify", entry.path)
        out.unlink()
    cmd = ["curl", "-fsSL", "--retry", "5", "--retry-delay", "5"]
    cmd += ["--retry-all-errors", "--speed-limit", "1024", "--speed-time", "120"]
    cmd += ["-C", "-", "-o", str(out), resolve_url(repo, rev, entry.path)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode not in (0, CURL_RANGE_DONE):
        return f"curl {entry.path}: rc={r.returncode} {r.stderr.strip()[:200]}"
    got = out.stat().st_size if out.exists() else 0
    logger.info("got %s %d of %d bytes", entry.path, got, entry.size)
    return None


def verify(dest: pathlib.Path, entry: Entry) -> str | None:
    """Check one file against the listing. Return an error line, or None."""
    p = safe_path(dest, entry.path)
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
    ap.add_argument("rev", help="the commit sha (or branch) to fetch")
    ap.add_argument("dest", type=pathlib.Path, help="the target directory")
    ap.add_argument(
        "--tree-json",
        type=pathlib.Path,
        help="read a saved tree listing instead of the revision API",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="download nothing; check the files already in dest",
    )
    args = ap.parse_args(argv)
    logs.configure()

    rev = args.rev
    try:
        if args.tree_json is not None:
            entries = parse_tree(json.loads(args.tree_json.read_text()))
        else:
            rev, entries = read_revision(args.repo, args.rev)
    except (TypeError, ValueError) as e:
        logger.error("%s", e)
        return 1
    total = sum(e.size for e in entries)
    logger.info("%d files, %d bytes, at %s, in %s", len(entries), total, rev, args.dest)
    failed: list[str] = []
    if not args.verify_only:
        with cf.ThreadPoolExecutor(8) as ex:
            jobs = ex.map(lambda e: fetch(args.repo, rev, args.dest, e), entries)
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
