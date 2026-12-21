"""Refuse a batch while anything it measures through is out of date.

The operator's rule, 2026-09-28: "Preflight should be run at least once per
day, on any machine we're running. And it should not be 'advisory'. It should
require pulling the latest versions and using them."

It replaces the 2026-09-04 arrangement, in which versions were recorded but
nothing refused (#131). That arrangement ran a cluster day on OpenCode 1.18.32
while 1.18.33 was out, and on a GLM recipe 19 commits behind its upstream. The
version report existed, but only in the standalone preflight command, and it
never looked at the cluster recipes or the pinned client image.

What is checked, and where:

- **Client image pins** (OpenCode, uv, CPython, ripgrep), against their latest
  releases. `client_container.py` runs this before every client batch.
- **Engine recipe checkouts** (a backend's `recipe_dir`), against their
  upstream default branch after a fresh `git fetch`. `server_facts.py` runs
  this on the server before every server batch.
- **Serving images** (a backend's `image`), against the registry's current
  digest for the same tag. Also `server_facts.py`.

A component whose latest version cannot be read is **unknown**, and unknown
refuses like behind. Not knowing is not the same as being up to date.

Every check that passes writes a stamp, and `stamp_age_hours` lets a caller
refuse when no check has passed in the last day.
"""

from __future__ import annotations

import calendar
import dataclasses
import datetime
import hashlib
import json
import logging
import math
import pathlib
import re
import subprocess
import time
from collections.abc import Callable, Iterable
from typing import Any

import staleness

logger = logging.getLogger(__name__)

STAMP = pathlib.Path.home() / ".cache" / "local-llm" / "preflight-pass.json"
#: The operator's cadence: at least once per day on every machine in use.
MAX_STAMP_AGE_HOURS = 24.0
#: How old a server's currency record may be when a client batch starts. The
#: rule is "before every batch"; the facts are written just before launch, so
#: an older file is one being reused from an earlier batch.
MAX_FACTS_AGE_HOURS = 6.0
#: How old a server's currency record may grow during one uninterrupted long
#: series (#1608). The pass still has to be fresh (<= MAX_FACTS_AGE_HOURS) when
#: the series starts; `remote.check_instance` and `merge_servers` check that the
#: server did not restart or change identity underneath it.
MAX_SERIES_FACTS_AGE_HOURS = 48.0

# name -> GitHub repo whose latest release is the target version.
RELEASE_REPOS = {
    "uv": "astral-sh/uv",
    # #968: the `rg` the image puts on PATH for OpenCode's grep and glob.
    "ripgrep": "BurntSushi/ripgrep",
}
# name -> npm package whose `latest` dist-tag is the target version. OpenCode
# 2.x is published only there (#1086): its GitHub releases stop at 1.19.0.
NPM_RELEASES = {"opencode": staleness.NPM_PACKAGES["opencode"]}
#: Where uv gets its CPython builds. The newest patch release of the pinned
#: minor that this repo ships is the target: a CPython minor upgrade is a
#: deliberate change, a patch release is not.
PYTHON_BUILDS = "astral-sh/python-build-standalone"

Runner = Callable[[list[str], int], "str | None"]


@dataclasses.dataclass(frozen=True)
class Item:
    """One component: what is here, what is newest, and how to fix it."""

    name: str
    installed: str | None
    latest: str | None
    # current / behind / ahead / unknown / grace (tag builds) / pinned /
    # off-pin (a venv engine that is not the version its backend pins, #1744)
    state: str
    fix: str = ""
    # A pinned recipe or venv engine only: the release tags upstream has and
    # the pin lacks, newest first. Each one is a candidate to test against the
    # pin (#1257, #1744).
    newer_releases: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        # "ahead" is a build newer than the last release (a main-branch
        # install); it is not stale, so it passes.
        # "grace" is a tag build whose first newer tag is under
        # TAG_GRACE_HOURS old (#1089).
        # "pinned" is a recipe at the commit its backend declares, with a
        # reason: an older build that wins stays the winner (operator,
        # 2026-10-25, #1255). A venv engine at its `engine_pin` is also
        # "pinned": the newest release does not load (operator, 2026-12-15,
        # #1744).
        return self.state in ("current", "ahead", "grace", "pinned")


def _run(argv: list[str], timeout: int = 30) -> str | None:
    """stdout of `argv`, stripped; None only when the command failed."""
    try:
        got = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if got.returncode != 0:
        return None
    # "" is success with nothing to say (a quiet `git fetch`), not failure.
    return got.stdout.strip()


def _fetch_json(url: str) -> object | None:
    """The JSON body at `url`, or None on any failure."""
    import urllib.request

    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data: object = json.loads(resp.read())
            return data
    except (OSError, ValueError):
        return None


def _have_gh(run: Runner) -> bool:
    """Whether `gh` can answer: an injected runner (a test's fake) answers for
    it, and the real one needs `gh` on PATH. The worker Spark has none (#1192).
    """
    import shutil

    return run is not _run or shutil.which("gh") is not None


def latest_release(
    repo: str,
    run: Runner = _run,
    *,
    have_gh: bool | None = None,
    fetch: Callable[[str], object | None] | None = None,
) -> str | None:
    """The tag of `repo`'s latest GitHub release, or None.

    Where `gh` is not installed or gives no answer (the worker Spark had no
    `gh`, then an unauthenticated one, #1088), read the public REST API
    instead; without this, every venv engine served there reads "unknown" and
    the server gate refuses the batch.
    """
    if have_gh is None:
        have_gh = _have_gh(run)
    if have_gh:
        got = run(
            [
                "gh",
                "release",
                "view",
                "--repo",
                repo,
                "--json",
                "tagName",
                "-q",
                ".tagName",
            ],
            30,
        )
        if got or run is not _run:
            return got
    # Looked up at call time, so a test can stub the module's `_fetch_json`.
    body = (fetch or _fetch_json)(
        f"https://api.github.com/repos/{repo}/releases/latest"
    )
    tag = body.get("tag_name") if isinstance(body, dict) else None
    return tag if isinstance(tag, str) and tag else None


def _parse_version_tuple(version: str) -> tuple[int, ...] | None:
    parts = version.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _uv_python_patch(minor: str, uv_tag: str, run: Runner = _run) -> str | None:
    """Newest `minor`.N CPython downloadable by `astral-sh/uv` at `uv_tag`.

    `uv python install` resolves managed builds against the
    `download-metadata.json` compiled into `uv`, which lags
    `python-build-standalone` until the next `uv` release. Capping the target
    by what the latest `uv` release actually ships prevents the currency gate
    from demanding a CPython patch that `docker/opencode-client/Dockerfile`
    cannot yet install.
    """
    minor_parts = _parse_version_tuple(minor)
    if minor_parts is None or len(minor_parts) != 2:
        return None
    want_major, want_minor = minor_parts
    tag = uv_tag.lstrip("v")
    url = (
        f"https://raw.githubusercontent.com/astral-sh/uv/{tag}/"
        "crates/uv-python-managed/download-metadata.json"
    )
    body = run(["curl", "-fsSL", "--max-time", "20", url], 30)
    if not body:
        return None
    try:
        meta = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(meta, dict):
        return None
    by_arch: dict[str, set[int]] = {"x86_64": set(), "aarch64": set()}
    for entry in meta.values():
        if not isinstance(entry, dict):
            continue
        arch = entry.get("arch")
        arch_family = arch.get("family") if isinstance(arch, dict) else None
        arch_variant = arch.get("variant") if isinstance(arch, dict) else None
        patch = entry.get("patch")
        if (
            entry.get("name") == "cpython"
            and entry.get("os") == "linux"
            and entry.get("libc") == "gnu"
            and entry.get("variant") is None
            and not entry.get("prerelease")
            and arch_variant is None
            and arch_family in by_arch
            and entry.get("major") == want_major
            and entry.get("minor") == want_minor
            and isinstance(patch, int)
        ):
            by_arch[arch_family].add(patch)
    common = by_arch["x86_64"] & by_arch["aarch64"]
    if not common:
        return None
    return f"{want_major}.{want_minor}.{max(common)}"


def latest_python_patch(
    minor: str, run: Runner = _run, uv_tag: str | None = None
) -> str | None:
    """Newest `minor`.N CPython in python-build-standalone (capped by `uv_tag`)."""
    names = run(
        [
            "gh",
            "release",
            "view",
            "--repo",
            PYTHON_BUILDS,
            "--json",
            "assets",
            "-q",
            ".assets[].name",
        ],
        60,
    )
    pbs: tuple[int, ...] | None = None
    if names:
        found = {
            tuple(int(x) for x in m.split("."))
            for m in re.findall(rf"cpython-({re.escape(minor)}\.\d+)", names)
        }
        if found:
            pbs = max(found)
    uv_cap: tuple[int, ...] | None = None
    if uv_tag:
        uv_ver = _uv_python_patch(minor, uv_tag, run)
        if uv_ver:
            uv_cap = _parse_version_tuple(uv_ver)
    if pbs is not None and uv_cap is not None:
        chosen = min(pbs, uv_cap)
    elif pbs is not None:
        chosen = pbs
    elif uv_cap is not None:
        chosen = uv_cap
    else:
        return None
    return ".".join(str(x) for x in chosen)


def pin_items(pins: dict[str, str], run: Runner = _run) -> list[Item]:
    """The client image's pins against the newest release of each."""
    uv_latest = (
        latest_release(RELEASE_REPOS["uv"], run)
        if ("uv" in pins or "python" in pins)
        else None
    )
    items = []
    for name, have in sorted(pins.items()):
        if name == "python":
            minor = ".".join(have.split(".")[:2])
            want = latest_python_patch(minor, run, uv_tag=uv_latest)
        elif name == "uv":
            want = uv_latest
        elif name in NPM_RELEASES:
            want = staleness.npm_latest(NPM_RELEASES[name], run)
        elif name in RELEASE_REPOS:
            want = latest_release(RELEASE_REPOS[name], run)
        else:
            continue
        state = staleness.compare(have, want)
        fix = (
            f"bump {name} to {want} in docker/opencode-client/Dockerfile and "
            "scripts/build_client_image.py, then "
            "`uv run python scripts/build_client_image.py`"
            if state in ("behind", "unknown")
            else ""
        )
        items.append(Item(f"client image {name}", have, want, state, fix))
    return items


def recipe_item(path: pathlib.Path, run: Runner = _run, pin: str | None = None) -> Item:
    """A recipe checkout against its upstream default branch, freshly fetched.

    Local, uncommitted edits are allowed: several recipes carry a local patch
    (the #664 flags in the NVFP4 start.sh). What must be current is the commit
    they sit on. With `pin`, it must be that commit instead, and the item
    still names how far upstream has moved.
    """
    name = f"recipe {path}"
    if not (path / ".git").exists():
        return Item(name, None, None, "unknown", f"{path} is not a git checkout")
    g = ["git", "-C", str(path)]
    # A failed fetch is unknown even if an older FETCH_HEAD exists: stale
    # remote refs would compare "current" against an upstream nobody reached.
    if run([*g, "fetch", "--quiet", "origin"], 120) is None:
        return Item(name, None, None, "unknown", f"`git -C {path} fetch origin` failed")
    head = run([*g, "rev-parse", "--short", "HEAD"], 15)
    default = run([*g, "rev-parse", "--abbrev-ref", "origin/HEAD"], 15) or "origin/main"
    tip = run([*g, "rev-parse", "--short", default], 15)
    behind = run([*g, "rev-list", "--count", f"HEAD..{default}"], 15)
    if head is None or tip is None or behind is None or not behind.isdigit():
        return Item(
            name, head, tip, "unknown", f"could not compare HEAD with {default}"
        )
    if pin is not None:
        upstream = (
            tip if int(behind) == 0 else f"{tip} ({behind} commits ahead of HEAD)"
        )
        if head.startswith(pin) or pin.startswith(head):
            # Tags on upstream that the pin does not contain. A pin with local
            # commits (e5cc36f) sits off upstream, so `--contains` would miss
            # them; `--no-merged HEAD` does not (#1257).
            tags = run(
                [
                    *g,
                    "tag",
                    "--merged",
                    default,
                    "--no-merged",
                    "HEAD",
                    "--sort=-v:refname",
                ],
                15,
            )
            newer = tuple(t for t in (tags or "").split() if t)
            return Item(name, head, upstream, "pinned", newer_releases=newer)
        return Item(
            name,
            head,
            upstream,
            "behind",
            f"the backend pins {pin}: `git -C {path} checkout --detach {pin}`, "
            "then relaunch the server",
        )
    if int(behind) == 0:
        return Item(name, head, tip, "current")
    return Item(
        name,
        head,
        f"{tip} ({behind} commits ahead of HEAD)",
        "behind",
        f"`git -C {path} checkout --detach {default}` (re-apply any local patch), "
        "then relaunch the server",
    )


def image_digest_remote(ref: str, run: Runner = _run) -> str | None:
    """sha256 of the registry's top-level manifest for `ref`.

    Hashing the raw manifest gives the same digest docker records in
    RepoDigests for a pulled image, index or single-platform alike.
    """
    raw = run(["docker", "buildx", "imagetools", "inspect", "--raw", ref], 60)
    if not raw:
        return None
    return "sha256:" + hashlib.sha256(raw.encode()).hexdigest()


def image_digest_local(ref: str, run: Runner = _run) -> str | None:
    """The digest the local copy of `ref` was pulled at, or None."""
    got = run(
        ["docker", "image", "inspect", ref, "--format", "{{json .RepoDigests}}"], 30
    )
    if not got:
        return None
    try:
        digests = json.loads(got)
    except json.JSONDecodeError:
        return None
    repo = ref.rsplit(":", 1)[0] if ":" in ref.rsplit("/", 1)[-1] else ref
    for d in digests or []:
        if isinstance(d, str) and d.startswith(repo + "@"):
            return d.split("@", 1)[1]
    return None


def stale_containers(ref: str, run: Runner = _run) -> list[str] | None:
    """Running containers started from `ref` but not from its current image.

    Pulling a newer image moves the tag, not a container already running; a
    server launched before the pull still serves the old image while the tag
    reads current.

    None when any probe failed. "" from `docker ps -q` is success with no
    containers; None is a probe that could not run. Reading a failure as an
    empty list passed the gate while an old container might still serve.
    """
    tag_id = run(["docker", "image", "inspect", ref, "--format", "{{.Id}}"], 30)
    ids = run(["docker", "ps", "-q"], 30)
    if not tag_id or ids is None:
        return None
    stale = []
    for cid in ids.split():
        got = run(
            [
                "docker",
                "inspect",
                cid,
                "--format",
                "{{.Name}}|{{.Config.Image}}|{{.Image}}",
            ],
            30,
        )
        if not got or got.count("|") != 2:
            return None
        cname, image, running = got.split("|")
        if image == ref and running != tag_id:
            stale.append(cname.lstrip("/"))
    return stale


def image_item(ref: str, run: Runner = _run) -> Item:
    """A serving image against the registry's current digest for its tag, and
    every running container of that tag against the image the tag names."""
    here = image_digest_local(ref, run)
    there = image_digest_remote(ref, run)
    name = f"image {ref}"
    if there is None:
        return Item(
            name, here, None, "unknown", f"could not read {ref} from its registry"
        )
    if here == there:
        stale = stale_containers(ref, run)
        if stale is None:
            return Item(
                name,
                here[:19],
                there[:19],
                "unknown",
                f"could not list the running containers of {ref}; is docker up?",
            )
        if stale:
            return Item(
                name,
                f"{here[:19]}, but {', '.join(stale)} runs an older image",
                there[:19],
                "behind",
                "the image was pulled but the server was not relaunched; relaunch it",
            )
        return Item(name, here[:19], there[:19], "current")
    return Item(
        name,
        here and here[:19],
        there[:19],
        "behind",
        f"`docker pull {ref}` on every node, then relaunch the server",
    )


#: Engine image repository -> (engine name, GitHub repo whose latest release is
#: the target). #1049: the digest check above only proves a tag is not stale
#: for itself; a pinned `v0.30.0` passed it for a week after `v0.31.0` shipped.
ENGINE_IMAGE_REPOS = {
    "vllm/vllm-openai": ("vllm", "vllm-project/vllm"),
    "lmsysorg/sglang": ("sglang", "sgl-project/sglang"),
}

#: Engine image repositories whose latest release tag is read directly from the
#: container registry's OCI `/v2/<repo>/tags/list` endpoint, release candidates
#: included (#1475). TensorRT-LLM's 1.4 line ships as `nvcr.io` release
#: candidates (`1.4.0rc4`, `1.4.0rc5`, ...) ahead of GitHub's stable `v1.3.0`.
#: repo -> (engine name, anonymous token URL, tags list URL)
REGISTRY_ENGINE_REPOS = {
    "nvcr.io/nvidia/tensorrt-llm/release": (
        "trtllm",
        "https://nvcr.io/proxy_auth?scope=repository:nvidia/tensorrt-llm/release:pull",
        "https://nvcr.io/v2/nvidia/tensorrt-llm/release/tags/list",
    ),
}

#: Clean release or release-candidate tags in a registry's tag list (#1475).
#: Excludes nightly/dev/alpha builds such as `1.4.0rc6.dev202612040007` or
#: `1.4.0a0.dev202610171236`.
_REGISTRY_RELEASE_TAG = re.compile(
    r"^v?\d+(?:\.\d+)+(?:[.-]?rc\d+)?(?:[.-]?post\d+)?$",
    re.IGNORECASE,
)

#: Engines served from a venv (`engine_tree`), and their release repo (#1049).
VENV_ENGINE_REPOS = {"vllm": "vllm-project/vllm"}

#: Engines run from an unpacked release archive (`engine_tree`, with a `VERSION`
#: file at its root), and their release repo (#1066).
ARCHIVE_ENGINE_REPOS = {
    "tensorfold": "ashhart/TensorFold",
    # #1067: a tagged git checkout from `install.sh --ref`, VERSION at its root.
    "tandemllm": "0xBakeer/TandemLLM",
    # #1790: smalltide-v<v>-linux-aarch64-cuda.tar.gz, VERSION at its root.
    "smalltide": "raspy135/SmallTide",
    # #1791: one prebuilt binary, no VERSION file: its asset name carries the
    # release (`engine_identity.release_binary`).
    "rexl3": "REXL3/REXL3",
}

#: How to update an archive-style engine other than by a release tarball.
ENGINE_UPDATE_HINTS = {
    # #1790: the release publishes no checksum file, so the sha256 goes in
    # docs/approved-sources.md with the approval.
    "smalltide": (
        "download smalltide-v{v}-linux-aarch64-cuda.tar.gz from "
        "https://github.com/raspy135/SmallTide/releases/tag/v{v} (no checksum "
        "file is published: record its sha256 in docs/approved-sources.md), "
        "unpack it, and point the backend's `engine_tree` at it; a new version "
        "starts a new series"
    ),
    # #1791: the recipe's setup.sh checks the binary against a pinned sha256;
    # a new release needs a new approval and new sha256s in
    # docs/approved-sources.md.
    "rexl3": (
        "download rexl3-serve-{v}-<sha8>-linux-aarch64-sm121 from "
        "https://github.com/REXL3/REXL3/releases/tag/v{v} into a new directory "
        "~/rexl3/v{v} on both nodes, check its sha256 against the release's "
        "digest, and point the backend's `engine_tree` at it; a new version needs "
        "a new approval and starts a new series"
    ),
    "tandemllm": (
        "run TandemLLM's `install.sh --ref v{v} --dir <a new dir> --no-start`, and "
        "point the backend's `engine_tree` at its `src`; a new version starts a new "
        "series"
    ),
}


def _is_version_tag(tag: str) -> bool:
    return staleness.parse(tag) is not None and tag.lstrip("v")[:1].isdigit()


def is_tracked_engine_image(ref: str) -> bool:
    """Whether `ref` is a versioned tag from a tracked engine image repository."""
    repo, sep, tag = ref.rpartition(":")
    if not sep:
        return False
    if repo in REGISTRY_ENGINE_REPOS:
        return _REGISTRY_RELEASE_TAG.match(tag) is not None
    return repo in ENGINE_IMAGE_REPOS and _is_version_tag(tag)


def latest_registry_tag(repo: str, run: Runner = _run) -> str | None:
    """Newest release or RC tag in a registry repo's OCI tag list (#1475).

    Reads anonymous pull credentials from the registry's auth endpoint, then
    queries `/v2/.../tags/list`. Ignores `.dev*` / alpha / non-version tags and
    returns None on any lookup or parse failure so callers fail closed as
    `unknown`.
    """
    entry = REGISTRY_ENGINE_REPOS.get(repo)
    if entry is None:
        return None
    _engine, token_url, tags_url = entry
    tok_raw = run(["curl", "-fsSL", "--max-time", "20", token_url], 30)
    if not tok_raw:
        return None
    try:
        tok_body = json.loads(tok_raw)
    except json.JSONDecodeError:
        return None
    token = tok_body.get("token") if isinstance(tok_body, dict) else None
    if not isinstance(token, str) or not token:
        return None
    tags_raw = run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            "20",
            "-H",
            f"Authorization: Bearer {token}",
            tags_url,
        ],
        30,
    )
    if not tags_raw:
        return None
    try:
        tags_body = json.loads(tags_raw)
    except json.JSONDecodeError:
        return None
    raw_tags = tags_body.get("tags") if isinstance(tags_body, dict) else None
    if not isinstance(raw_tags, list):
        return None
    candidates: list[tuple[staleness.ReleaseVersion, str]] = []
    for tag in raw_tags:
        if not isinstance(tag, str) or not _REGISTRY_RELEASE_TAG.match(tag):
            continue
        parsed = staleness.parse_release(tag)
        if parsed is not None:
            candidates.append((parsed, tag))
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]


def engine_release_item(ref: str, run: Runner = _run) -> Item | None:
    """An engine image's version tag against the engine's newest release.

    None when the image is not a known engine's, or its tag is not a version
    (a nightly, dev build, or custom build): the digest check still covers those.
    """
    repo, sep, tag = ref.rpartition(":")
    if not sep:
        return None
    if repo in REGISTRY_ENGINE_REPOS:
        if not _REGISTRY_RELEASE_TAG.match(tag):
            return None
        engine = REGISTRY_ENGINE_REPOS[repo][0]
        want = latest_registry_tag(repo, run)
    elif repo in ENGINE_IMAGE_REPOS and _is_version_tag(tag):
        engine, release_repo = ENGINE_IMAGE_REPOS[repo]
        want = latest_release(release_repo, run)
    else:
        return None
    state = staleness.compare(tag, want)
    fix = (
        f"serve {repo}:{want} (pull it on every node, and point the backend's "
        "`image` and the launch at it); a new engine version starts a new series"
        if state in ("behind", "unknown")
        else ""
    )
    return Item(f"engine {engine} ({ref})", tag, want, state, fix)


def venv_engine(spec: dict[str, Any]) -> tuple[str, pathlib.Path] | None:
    """(engine, tree) when the backend serves a venv engine, else None."""
    engine = str(spec.get("engine") or "").lower()
    tree = spec.get("engine_tree")
    if spec.get("image") or engine not in VENV_ENGINE_REPOS or not tree:
        return None
    return engine, pathlib.Path(tree).expanduser()


def engine_pin_of(spec: dict[str, Any]) -> str | None:
    """The backend's `engine_pin` without a leading "v", or None (#1744).

    Raises ValueError when the pin has no `engine_pin_reason`, or when the
    backend is not a venv engine: only the venv check reads the pin, so
    anywhere else it would pass unread.
    """
    pin = spec.get("engine_pin")
    if not pin:
        return None
    if not spec.get("engine_pin_reason"):
        # A pin with no reason is the forgotten bump this gate exists to stop.
        raise ValueError("a backend with engine_pin must give engine_pin_reason")
    if venv_engine(spec) is None:
        raise ValueError("engine_pin needs a venv engine (engine + engine_tree)")
    return str(pin).strip().lstrip("v")


def _releases_after(
    repo: str, pin: str, latest: str | None, run: Runner
) -> tuple[str, ...]:
    """Release tags newer than `pin` and not newer than `latest`, newest first.

    The upper bound drops release candidates past the newest release. When
    the release list gives nothing, `latest` alone stands for them.
    """
    low, high = staleness.parse_release(pin), staleness.parse_release(latest)
    if low is None or high is None:
        return ()
    found = []
    for tag, _published in release_tags(repo, run):
        v = staleness.parse_release(tag)
        if v is not None and low < v <= high:
            found.append((v, tag))
    if not found:
        return (latest,) if latest and low < high else ()
    return tuple(tag for _v, tag in sorted(set(found), reverse=True))


def venv_engine_item(
    engine: str, tree: pathlib.Path, run: Runner = _run, pin: str | None = None
) -> Item:
    """A venv-served engine's installed version against its newest release.

    With `pin` (the backend's `engine_pin`, #1744), the installed version must
    equal the pin, else the state is "off-pin". At the pin the state is
    "pinned", and `newer_releases` lists each release past the pin (none when
    the pin is the newest). If the newest release cannot be read, the state
    is "unknown", pin or not.
    """
    name = f"engine {engine} (venv {tree})"
    have = run(
        [
            str(tree / "bin" / "python"),
            "-c",
            f"import {engine}; print({engine}.__version__)",
        ],
        60,
    )
    repo = VENV_ENGINE_REPOS[engine]
    want = latest_release(repo, run)
    if not have:
        return Item(
            name, None, want, "unknown", f"could not import {engine} from {tree}"
        )
    if pin is not None:
        pin = pin.lstrip("v")
        if have.lstrip("v") != pin:
            return Item(
                name,
                have,
                want,
                "off-pin",
                f"the backend pins {engine} {pin}: point `engine_tree` at a venv "
                f"with {engine}=={pin}, or change `engine_pin`",
            )
        if staleness.compare(have, want) == "unknown":
            return Item(
                name,
                have,
                want,
                "unknown",
                f"could not read the newest {engine} release from {repo}; the "
                f"backend pins {pin}, so keep it and rerun when the lookup works",
            )
        return Item(
            name,
            have,
            want,
            "pinned",
            newer_releases=_releases_after(repo, pin, want, run),
        )
    state = staleness.compare(have, want)
    fix = (
        f"`{tree}/bin/pip install -U {engine}=={(want or '').lstrip('v')}`"
        if state in ("behind", "unknown")
        else ""
    )
    return Item(name, have, want, state, fix)


def archive_engine_item(engine: str, tree: pathlib.Path, run: Runner = _run) -> Item:
    """A release-archive engine's `VERSION` against its newest release.

    An engine with a release binary instead (`engine_identity.release_binary`,
    #1791) has its version read from the binary's name.
    """
    import engine_identity

    name = f"engine {engine} (archive {tree})"
    repo = ARCHIVE_ENGINE_REPOS[engine]
    want = latest_release(repo, run)
    if "binary_pattern" in engine_identity.ENGINES.get(engine, {}):
        found = engine_identity.release_binary(engine, tree)
        if found is None:
            return Item(
                name,
                None,
                want,
                "unknown",
                f"no single {engine} release binary in {tree}",
            )
        have: str | None = found[1]
    else:
        version_file = tree / "VERSION"
        have = version_file.read_text().strip() if version_file.is_file() else None
    if not have:
        return Item(name, None, want, "unknown", f"no VERSION file in {tree}")
    state = staleness.compare(have, want)
    v = (want or "").lstrip("v")
    hint = ENGINE_UPDATE_HINTS.get(engine)
    fix = (
        (
            hint.format(v=v)
            if hint
            else f"download {engine}-{v}-linux-<arch>.tar.gz and its .sha256 from "
            f"https://github.com/{repo}/releases/tag/v{v}, check it, unpack it, and "
            "point the backend's `engine_tree` at it; a new version starts a new series"
        )
        if state in ("behind", "unknown")
        else ""
    )
    return Item(name, have, want, state, fix)


#: Engines built from a git checkout of a release tag (`engine_tree`), and the
#: repo whose newest release tag is the target (#1089). llama.cpp cuts a
#: `bNNNNN` build tag several times a day, but its "Latest" release flag sat
#: on v0.6.0 (2026-10-05), so `gh release view` would pass a weeks-old build.
#: The target is the newest tag in the release list instead.
TAG_ENGINE_REPOS = {"llama.cpp": "ggml-org/llama.cpp"}

#: How long a tag build stays current after the first newer tag appears
#: (#1089). Tags came 15 to 40 minutes apart on 2026-10-15 (b11632, b11635,
#: b11642, b11643), and a CUDA build takes about 25 minutes, so "the newest
#: tag only" never lets a launch through. Past the window the gate refuses;
#: every row still stamps the exact tag it ran.
TAG_GRACE_HOURS = 12.0


def release_tags(repo: str, run: Runner = _run) -> list[tuple[str, str]]:
    """(tag, publishedAt) for the newest releases by date, newest first.

    Ignores the "Latest" flag, which is not the newest release here. Where
    `gh` is missing or gives no answer (the worker Spark, #1192), reads the
    public REST API, which lists releases newest first as well.
    """
    out = None
    if _have_gh(run):
        out = run(
            [
                "gh",
                "release",
                "list",
                "--repo",
                repo,
                "--limit",
                "50",
                "--json",
                "tagName,publishedAt",
                "-q",
                '.[] | .tagName + " " + .publishedAt',
            ],
            30,
        )
    if not out and run is _run:
        body = _fetch_json(f"https://api.github.com/repos/{repo}/releases?per_page=50")
        return [
            (r["tag_name"], r["published_at"])
            for r in (body if isinstance(body, list) else [])
            if isinstance(r, dict)
            and isinstance(r.get("tag_name"), str)
            and isinstance(r.get("published_at"), str)
        ]
    pairs = []
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def _build_number(tag: str | None) -> int | None:
    if tag and tag[:1] == "b" and tag[1:].isdigit():
        return int(tag[1:])
    return None


def _hours_since(stamp: str, now: float) -> float | None:
    try:
        then = calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return None
    return (now - then) / 3600.0


def tag_engine_item(
    engine: str,
    tree: pathlib.Path,
    run: Runner = _run,
    now: float | None = None,
) -> Item:
    """A tag-built engine checkout against the newest release tag.

    `grace` (passes) while the first tag newer than ours is under
    TAG_GRACE_HOURS old; `behind` (refuses) after that.
    """
    name = f"engine {engine} (tag build {tree})"
    repo = TAG_ENGINE_REPOS[engine]
    have = run(["git", "-C", str(tree), "describe", "--tags", "--exact-match"], 30)
    # Build tags only: llama.cpp also publishes semver releases (v0.7.0) on
    # a commit that already has a build tag, and those are not newer (#1103).
    tags = [(t, at) for t, at in release_tags(repo, run) if _build_number(t)]
    want = tags[0][0] if tags else None
    h, w = _build_number(have), _build_number(want)
    if h is None or w is None:
        state = "unknown"
    elif h == w:
        state = "current"
    elif h > w:
        state = "ahead"
    else:
        newer = [(t, at) for t, at in tags if (_build_number(t) or 0) > h]
        first_newer_at = newer[-1][1] if newer else None
        age = (
            _hours_since(first_newer_at, time.time() if now is None else now)
            if first_newer_at
            else None
        )
        state = "grace" if age is not None and age < TAG_GRACE_HOURS else "behind"
    fix = (
        f"`git clone --depth 1 --branch {want} https://github.com/{repo}` into a new "
        "dir, build it with the backend's flags, and point the backend's "
        "`engine_tree` at it; a new build starts a new series"
        if state in ("behind", "unknown") and want
        else (
            f"could not read a build tag from {tree} or {repo}"
            if state == "unknown"
            else ""
        )
    )
    return Item(name, have, want, state, fix)


def backend_items(backend: dict[str, Any], run: Runner = _run) -> list[Item]:
    """The recipe, image and engine a backend declares. None declared, none
    checked."""
    items = []
    pin = backend.get("recipe_pin")
    if pin and not backend.get("recipe_pin_reason"):
        # A pin with no reason is the forgotten bump this gate exists to stop.
        raise ValueError("a backend with recipe_pin must give recipe_pin_reason")
    engine_pin = engine_pin_of(backend)
    local_image = backend.get("image_source") == "local"
    if local_image and not backend.get("recipe_dir"):
        # #1357: a locally built image has no registry to compare with, so the
        # checkout it is built from is its only currency. Without one, refuse.
        raise ValueError('image_source = "local" needs the recipe_dir it is built from')
    if backend.get("recipe_dir"):
        items.append(
            recipe_item(
                pathlib.Path(backend["recipe_dir"]).expanduser(),
                run,
                pin=str(pin) if pin else None,
            )
        )
    if backend.get("image") and local_image:
        pass  # checked through recipe_dir above; run.py still reads the container
    elif backend.get("image"):
        items.append(image_item(backend["image"], run))
        engine_item = engine_release_item(backend["image"], run)
        if engine_item is not None:
            items.append(engine_item)
    else:
        engine = str(backend.get("engine") or "").lower()
        if (venv := venv_engine(backend)) is not None:
            items.append(venv_engine_item(*venv, run, pin=engine_pin))
        elif engine in ARCHIVE_ENGINE_REPOS and backend.get("engine_tree"):
            tree = pathlib.Path(backend["engine_tree"]).expanduser()
            items.append(archive_engine_item(engine, tree, run))
        elif engine in TAG_ENGINE_REPOS and backend.get("engine_tree"):
            tree = pathlib.Path(backend["engine_tree"]).expanduser()
            items.append(tag_engine_item(engine, tree, run))
    return items


def refusal(items: Iterable[Item]) -> str | None:
    """None when every item passes, else the message to refuse with."""
    bad = [i for i in items if not i.ok]
    if not bad:
        return None
    head = (
        "preflight: out of date or off its pin -- apply each fix, then rerun:"
        if any(i.state == "off-pin" for i in bad)
        else "preflight: out of date -- pull the latest and use it, then rerun:"
    )
    lines = [head]
    for i in bad:
        lines.append(
            f"  {i.name}: {i.state.upper()} (here {i.installed or '?'}, "
            f"latest {i.latest or 'unknown'})"
        )
        if i.fix:
            lines.append(f"    fix: {i.fix}")
    return "\n".join(lines)


def log_items(items: Iterable[Item]) -> None:
    for i in items:
        logger.info(
            "preflight: %s: %s (here %s, latest %s)",
            i.name,
            i.state,
            i.installed or "?",
            i.latest or "unknown",
        )
        if i.newer_releases:
            # The pin still passes: the operator decides when a pin ends. But
            # a release the pin has not been measured against is how a pin
            # turns into a forgotten old build (#1257).
            logger.warning(
                "preflight: %s: pinned below upstream release(s) %s; run the "
                "newest as an arm against the pin before keeping it",
                i.name,
                ", ".join(i.newer_releases),
            )


def write_stamp(
    scope: str, items: Iterable[Item], path: pathlib.Path | None = None
) -> None:
    """Record that `scope`'s checks passed now."""
    path = path or STAMP
    try:
        data = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        data = {}
    data[scope] = {
        "passed_at": time.time(),
        "items": {i.name: i.installed for i in items},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def stamp_age_hours(scope: str, path: pathlib.Path | None = None) -> float | None:
    """Hours since `scope` last passed, or None if it never has."""
    path = path or STAMP
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    passed = (data.get(scope) or {}).get("passed_at")
    if not isinstance(passed, (int, float)):
        return None
    return (time.time() - passed) / 3600


def gate(
    scope: str, items: list[Item], stamp: pathlib.Path | None = None
) -> str | None:
    """Log every item; stamp and return None if all pass, else the refusal."""
    log_items(items)
    why = refusal(items)
    if why is None:
        write_stamp(scope, items, stamp)
    return why


def recipe_record(
    items: Iterable[Item], backend: dict[str, Any]
) -> dict[str, object] | None:
    """The recipe a server ran, for the rows' env: commit, state, upstream.

    A pinned recipe also carries its reason, so a reader of the ledger can
    tell a deliberate old build from a forgotten one (#1257). No local path:
    the ledger is public.
    """
    for item in items:
        if item.name.startswith("recipe "):
            rec: dict[str, object] = {
                "commit": item.installed,
                "state": item.state,
                "upstream": item.latest,
            }
            if item.state == "pinned":
                rec["pin_reason"] = backend.get("recipe_pin_reason")
            if item.newer_releases:
                rec["newer_releases"] = list(item.newer_releases)
            return rec
    return None


def engine_record(
    items: Iterable[Item], backend: dict[str, Any]
) -> dict[str, object] | None:
    """A pinned venv engine, for the rows' env: version, state, pin, reason.

    Keyed on the declared `engine_pin`, not on the state, so a pin stays in
    the record whatever the check found: `state` says what it found. None
    when the backend declares no pin. No local path: the ledger is public
    (#1744).
    """
    pin = engine_pin_of(backend)
    if pin is None:
        return None
    for item in items:
        if item.name.startswith("engine ") and "(venv " in item.name:
            rec: dict[str, object] = {
                "version": item.installed,
                "state": item.state,
                "upstream": item.latest,
                "pin": pin,
                "pin_reason": backend.get("engine_pin_reason"),
            }
            if item.newer_releases:
                rec["newer_releases"] = list(item.newer_releases)
            return rec
    return None


def facts_record(backend: str, items: Iterable[Item]) -> dict[str, Any]:
    """What `server_facts.py` stores in the facts file for the client to check."""
    return {
        "backend": backend,
        "passed_at": time.time(),
        "items": {i.name: i.installed for i in items},
    }


def parse_series_started_at(
    raw: float | str | datetime.datetime,
) -> float:
    """Parse a series-start timestamp to Unix seconds; reject naive or invalid values."""
    if isinstance(raw, bool):
        raise TypeError("boolean is not a timestamp")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("timestamp is not finite")
        return val
    if isinstance(raw, datetime.datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            raise ValueError("timestamp has no UTC offset")
        return raw.timestamp()
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("empty timestamp")
        when = datetime.datetime.fromisoformat(text)
        if when.tzinfo is None or when.utcoffset() is None:
            raise ValueError(
                "timestamp has no UTC offset (write e.g. 2026-12-01T17:20:00-05:00)"
            )
        return when.timestamp()
    raise TypeError(f"unsupported timestamp type {type(raw).__name__}")


def check_facts(
    facts: dict[str, Any],
    backend: str | None,
    now: float | None = None,
    *,
    series_started_at: float | str | datetime.datetime | None = None,
) -> str | None:
    """None if `facts` carries a fresh pass for `backend`, else the refusal.

    When `series_started_at` is set (#1608), a pass that was fresh when the
    series started (<= `MAX_FACTS_AGE_HOURS` old at `series_started_at`) is
    accepted for the duration of that series up to `MAX_SERIES_FACTS_AGE_HOURS`.
    """
    rec = facts.get("currency")
    if not isinstance(rec, dict) or not isinstance(rec.get("passed_at"), (int, float)):
        return (
            "preflight: the server facts carry no currency pass; regenerate them "
            "with scripts/server_facts.py on the server"
        )
    if backend and rec.get("backend") != backend:
        return (
            f"preflight: the server facts passed currency for {rec.get('backend')!r}, "
            f"not {backend!r}; regenerate them"
        )
    current = time.time() if now is None else now
    started: float | None = None
    if series_started_at is not None:
        try:
            started = parse_series_started_at(series_started_at)
        except (TypeError, ValueError) as exc:
            return f"preflight: invalid series_started_at {series_started_at!r}: {exc}"
        if started > current:
            return (
                f"preflight: series_started_at ({series_started_at}) is in the "
                "future; pass the real series start"
            )
    age = (current - rec["passed_at"]) / 3600
    if age <= MAX_FACTS_AGE_HOURS:
        return None
    if started is not None:
        age_at_start = (started - rec["passed_at"]) / 3600
        if age_at_start > MAX_FACTS_AGE_HOURS:
            return (
                f"preflight: the server's currency pass was already "
                f"{age_at_start:.1f} h old when the series started (limit "
                f"{MAX_FACTS_AGE_HOURS:.0f} h; now {age:.1f} h old); regenerate "
                "the facts before this batch"
            )
        if age > MAX_SERIES_FACTS_AGE_HOURS:
            return (
                f"preflight: the server's currency pass is {age:.1f} h old "
                f"(series limit {MAX_SERIES_FACTS_AGE_HOURS:.0f} h); regenerate "
                "the facts before continuing"
            )
        return None
    return (
        f"preflight: the server's currency pass is {age:.1f} h old (limit "
        f"{MAX_FACTS_AGE_HOURS:.0f} h); regenerate the facts before this batch"
    )
