#!/usr/bin/env python3
"""Write the facts a remote client needs about this server. #562

Run on the machine that serves the model, then copy the file to the client and
point `LOCAL_LLM_SERVER_FACTS` at it. The client's rows then describe this
machine's hardware and land in this machine's ledger, and carry the server's
launch argv for the #213 pooling guard, which the client cannot read from its
own process table. It refuses to write facts without that argv for an engine
whose argv it can read, unless `--no-argv-reason` says why (#213).

The facts also name the engine's version when nothing else does
(`fill_engine_version`): `git describe` of a source tree, or the package
version inside a container image. A version it cannot read is written as
`unknown (<reason>)`, with a warning.

    uv run python scripts/server_facts.py --backend <name> --out /tmp/server-facts.json
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import re
import shlex
import subprocess
import sys
from collections.abc import Callable
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "benchmarks" / "agent"))

import cluster_id
import currency
import hardware_id
import machine_header
import node_image
import preflight

sys.path.insert(0, str(REPO / "scripts" / "lib"))
import logs

logger = logging.getLogger(__name__)


def check_current(
    backend: str,
    spec: dict[str, Any],
    run: currency.Runner = currency._run,
    items: list[currency.Item] | None = None,
) -> str | None:
    """None if the backend's recipe and image are the latest, else the refusal.

    The operator's rule since 2026-09-28: the server does not serve a batch on
    a stale recipe or image. A remote backend that declares neither
    `recipe_dir` nor `image` refuses too -- otherwise a stack could skip the
    check just by not saying what it runs.

    `items` are the backend's checks when the caller already has them, so
    the gate and the facts read one lookup (#1744).
    """
    if items is None:
        items = currency.backend_items(spec, run)
    if not items:
        if spec.get("topology") == "remote":
            return (
                f"preflight: backend {backend!r} declares no recipe_dir or image in "
                "tasks.toml, so its currency cannot be checked; add them"
            )
        return None
    return currency.gate(f"server:{backend}", items)


#: Engines whose launch argv `run.capture_versions` reads on the server (#213):
#: vLLM, SGLang and TensorFold from their containers or processes, llama.cpp,
#: ds4, Hyperflare (#1529), SmallTide (#1790) and REXL3 (#1791) from the
#: process on the backend's port, TandemLLM from its checkout. Facts for one of these without a `server_argv` mean the
#: reader missed the server, so they refuse unless someone states why.
ARGV_ENGINES = frozenset(
    {
        "vllm",
        "tensorfold",
        "sglang",
        "llama.cpp",
        "tandemllm",
        "ds4",
        "hyperflare",
        "smalltide",
        "rexl3",
        "tesserax",
    }
)


def argv_gap(
    backend: str, engine: str, env: dict[str, Any], reason: str | None
) -> str | None:
    """The refusal for facts without a launch argv, or None (#213).

    A row records what the engine did, never what it was told, unless it
    carries `server_argv`; the pooling guard in results.py reads it. Every
    remote row gets one, or `server_argv_missing` with the reason, so a row
    never lacks argv silently. Sets `server_argv_missing` in `env`.
    """
    if env.get("server_argv"):
        return None
    reason = (reason or "").strip()
    if engine not in ARGV_ENGINES:
        env["server_argv_missing"] = reason or (
            f"no launch-argv reader for engine {engine!r} (#213)"
        )
        return None
    if reason:
        env["server_argv_missing"] = reason
        return None
    return (
        f"server_facts: no server_argv for backend {backend!r}: the {engine} "
        "launch-argv reader found no serving process or container for its "
        "model (#213). Check that the server runs on this machine under the "
        "backend's model name, or pass --no-argv-reason TEXT to record why "
        "the rows carry none."
    )


#: Where `run.capture_versions` records the tag of the head's serving
#: container, per engine reader. A peer container must run the same image.
HEAD_IMAGE_KEYS = ("vllm_image", "sglang_image", "tensorfold_image")
#: The rank-1 markers seen in the two-node launchers: vLLM's `--node-rank 1`,
#: a `--rank 1` flag, the TensorFold Zig worker's `follow` subcommand, and
#: its `org.tensorfold.rank` label. They only break ties.
RANK_FLAGS = ("--node-rank", "--rank")
RANK_LABEL_SUFFIX = ".rank"


def _rank(info: dict[str, Any]) -> str | None:
    """The node rank a container declares, or None when it declares none."""
    _, _, cmd = node_image.container_summary(info)
    for flag in RANK_FLAGS:
        if (value := node_image.flag_value(cmd, flag)) is not None:
            return value
    labels = (info.get("Config") or {}).get("Labels") or {}
    if isinstance(labels, dict):
        for key, value in labels.items():
            if str(key).endswith(RANK_LABEL_SUFFIX):
                return str(value)
    if "follow" in " ".join(cmd).split():
        return "1"
    return None


def _is_client(info: dict[str, Any]) -> bool:
    """True for a benchmark client such as `vllm bench serve`: not a server."""
    _, _, cmd = node_image.container_summary(info)
    return "bench" in " ".join(cmd).split()


def _other_model(info: dict[str, Any], models: set[str]) -> bool:
    """True when the container names a served model that is not ours."""
    _, _, cmd = node_image.container_summary(info)
    name = node_image.flag_value(cmd, "--served-model-name")
    return name is not None and name not in models


def head_images(env: dict[str, Any], spec: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(image IDs in the peer's store, image tags) of the head's serving image.

    The ID is the one `run.serving_image` read from the worker's rank-1
    container (`env.serving_image.rank1.id`). The IDs of one image differ
    between the two nodes' stores (`node_image`), so the head's own ID is no
    use here; its tag is.
    """
    ids: set[str] = set()
    record = env.get("serving_image")
    rank1 = record.get("rank1") if isinstance(record, dict) else None
    if isinstance(rank1, dict) and rank1.get("id"):
        ids.add(str(rank1["id"]))
    tags = {str(env[k]) for k in HEAD_IMAGE_KEYS if env.get(k)}
    if spec.get("image"):
        tags.add(str(spec["image"]))
    return ids, tags


def pick_peer_container(
    infos: list[dict[str, Any]],
    env: dict[str, Any],
    spec: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """The peer's serving container, or None and what was observed.

    One rule with `run.serving_image`: when it picked the worker's rank-1
    container, that container is the answer. Otherwise the candidates are
    the peer's containers that run the head's serving image. A client
    (`vllm bench`), a container that names another served model, and a
    rank-0 container are not candidates, even when alone. Rank-1 markers
    break a tie; a tie they cannot break is unknown, never a guess.
    """
    listed = f"{len(infos)} containers listed"
    record = env.get("serving_image")
    chosen = record.get("rank1_container") if isinstance(record, dict) else None
    if chosen:
        for info in infos:
            if str(info.get("Id", "")).startswith(str(chosen)):
                return info, ""
        return None, (
            f"the rank-1 container that serving_image read ({chosen}) is not "
            f"running on the peer ({listed})"
        )
    ids, tags = head_images(env, spec)
    if not ids and not tags:
        return None, (
            "the head's serving image is not recorded, so no peer container "
            f"can be matched to it ({listed})"
        )
    same = [
        i
        for i in infos
        if str(i.get("Image", "")) in ids or node_image.container_summary(i)[1] in tags
    ]
    if not same:
        return (
            None,
            f"no running container on the peer runs the head's image ({listed})",
        )
    models = {str(spec.get("model") or "")} - {""}
    head_name = node_image.flag_value(
        str(env.get("server_argv") or "").split(), "--served-model-name"
    )
    if head_name:
        models.add(head_name)
    fit = [
        i
        for i in same
        if not _is_client(i) and not _other_model(i, models) and _rank(i) != "0"
    ]
    if len(fit) == 1:
        return fit[0], ""
    if not fit:
        return None, (
            f"{len(same)} containers on the peer run the head's image, and each "
            f"is a client, rank 0, or serves another model ({listed})"
        )
    rank1 = [i for i in fit if _rank(i) == "1"]
    if len(rank1) == 1:
        return rank1[0], ""
    return None, (
        f"{len(fit)} containers on the peer run the head's image and "
        f"{len(rank1)} carry a rank-1 marker: cannot tell which serves ({listed})"
    )


def peer_container_settings(
    peer: str, env: dict[str, Any], spec: dict[str, Any]
) -> dict[str, Any]:
    """The worker's `server_env` and `server_cap_add`, read over ssh (#680).

    Finding 2, worker half: a two-node treatment can live in the worker's
    container env or CapAdd, so the head's inspect alone cannot show it. The
    filter is the head's own (`run.engine_settings_from`): engine variables
    only, secrets dropped by name, IPv4 and home paths masked. `server_env_image` names the
    chosen container's image, so a reader can audit the pick. When no
    container is picked, or ssh fails, `server_env_missing` says what was
    observed. The row gets a fixed phrase only; ssh's own text, which can
    name hosts and paths, goes to the log.
    """
    import run

    try:
        out = cluster_id.ssh(peer, node_image.PS_INSPECT)
    except cluster_id.ClusterVerificationError as exc:
        logger.warning("cannot read the peer's containers: %s", exc)
        if exc.returncode == 3:
            why = "docker ps failed on the peer, exit 3"
        elif exc.returncode is not None:
            why = f"the container listing failed on the peer, exit {exc.returncode}"
        else:
            why = exc.category
        return {"server_env_missing": f"cannot read the peer's containers: {why}"}
    info, why = pick_peer_container(node_image.parse_ps_inspect(out), env, spec)
    if info is None:
        return {"server_env_missing": why}
    got: dict[str, Any] = run.engine_settings_from(info)
    got["server_env_image"] = node_image.container_summary(info)[1]
    if "server_env" not in got:
        got["server_env_missing"] = (
            "the peer's serving container has no variables with a recorded prefix"
        )
    return got


#: The worker's process table, then for each `rexl3-serve` on it a
#: `@@environ <pid>` header, its environment, and `@@sha256 <hex>`, the hash
#: of the binary it runs (#1791). REXL3 runs natively, so there is no
#: container to inspect. The hash reads `/proc/<pid>/exe`, the file the
#: process runs even when its path was replaced.
PS_REXL3 = r"""ps ax -o pid=,command= || exit 3
for d in /proc/[0-9]*; do
  exe=$(tr '\0' '\n' < "$d/cmdline" 2>/dev/null | head -n 1)
  case "${exe##*/}" in
    rexl3-serve*)
      echo "@@environ ${d#/proc/}"
      tr '\0' '\n' < "$d/environ" 2>/dev/null
      echo "@@sha256 $(sha256sum < "$d/exe" 2>/dev/null | cut -d ' ' -f 1)"
      ;;
  esac
done
true
"""

#: The line that starts one process's environment in `PS_REXL3`'s output.
ENVIRON_HEADER = "@@environ "
#: The line that carries the hash of that process's binary.
SHA256_HEADER = "@@sha256 "


def parse_ps_rexl3(
    text: str,
) -> tuple[str, dict[int, dict[str, str]], dict[int, str]]:
    """(the `ps` text, pid -> environment, pid -> binary sha256) from
    `PS_REXL3`'s output. A hash that is not 64 hex digits is left out."""
    ps_lines: list[str] = []
    environs: dict[int, dict[str, str]] = {}
    hashes: dict[int, str] = {}
    current: dict[str, str] | None = None
    pid: int | None = None
    for line in text.splitlines():
        if line.startswith(ENVIRON_HEADER):
            given = line.removeprefix(ENVIRON_HEADER).strip()
            pid = int(given) if given.isdigit() else None
            current = environs.setdefault(pid, {}) if pid is not None else None
        elif line.startswith(SHA256_HEADER) and pid is not None:
            digest = line.removeprefix(SHA256_HEADER).strip()
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                hashes[pid] = digest
            current = None
        elif current is not None:
            name, eq, value = line.partition("=")
            if eq:
                current[name] = value
        elif not environs:
            ps_lines.append(line)
    return "\n".join(ps_lines), environs, hashes


def peer_rexl3_settings(peer: str) -> dict[str, Any]:
    """The worker rank's `server_argv`, `server_env` and `exe_sha256` (#1791).

    Read over ssh. The server refuses a rank whose model, slots, context,
    prefill chunk or drafting differ from rank 0's (the header of
    crates/server/src/main.rs at 5b710c61), but not one whose variables
    differ: rank 1 can run another REXL3_GLM_PDL or NCCL setting than rank
    0, and only this record shows it. (`--kv-dtype` overwrites
    REXL3_DSV41_KV at boot, `apply_kv_dtype` in main.rs.) The filter is the
    head's (`run.rexl3_server_env`); `run.rexl3_settings_gaps` compares the
    two ranks. When ssh fails, or the worker runs no single follower rank,
    `server_env_missing` says what was observed; ssh's own text goes to the
    log.
    """
    import run

    try:
        out = cluster_id.ssh(peer, PS_REXL3)
    except cluster_id.ClusterVerificationError as exc:
        logger.warning("cannot read the peer's processes: %s", exc)
        why = "ps failed on the peer, exit 3" if exc.returncode == 3 else exc.category
        return {"server_env_missing": f"cannot read the peer's processes: {why}"}
    ps_text, environs, hashes = parse_ps_rexl3(out)
    found = run.rexl3_follower(ps_text, lambda pid: environs.get(pid, {}))
    if found is None:
        return {
            "server_env_missing": (
                "the peer runs no single follower rexl3-serve "
                f"({len(environs)} rexl3-serve processes listed)"
            )
        }
    argv, env, pid = found
    got: dict[str, Any] = {"server_argv": argv}
    if pid in hashes:
        got["exe_sha256"] = hashes[pid]
    if env:
        got["server_env"] = env
    else:
        got["server_env_missing"] = (
            "the peer's rexl3-serve has no variables with a recorded prefix"
        )
    return got


#: The worker's process table, then for each tesserax process on it (the
#: executable names `preflight.TESSERAX_EXECUTABLE` matches) a `@@environ <pid>`
#: header, its environment, `@@sha256 <hex>` (the hash of the binary it runs),
#: `@@recipe <path>` (its `--recipe`, resolved on the worker: `~` to the
#: worker's home, relative paths against the process's directory, links and
#: `..` by `readlink -f`), then `@@paths` and the files under `/hf/` it maps
#: or holds open. Last, `@@root` and `@@head` (the checkout, resolved, and
#: its commit) and `@@status` with `git status --porcelain` of the whole
#: checkout, given only when git ran (#1792). The script's inputs are the
#: backend's `recipe_dir` and the executable names (`ps_tesserax`). tesserax
#: runs natively, so there is no container.
_PS_TESSERAX = r"""ps ax -o pid=,command= || exit 3
recipe_dir=@RECIPE_DIR@
case "$recipe_dir" in "~/"*) recipe_dir="$HOME/${recipe_dir#\~/}" ;; esac
root=$(readlink -f -- "$recipe_dir" 2>/dev/null)
for d in /proc/[0-9]*; do
  exe=$(tr '\0' '\n' < "$d/cmdline" 2>/dev/null | head -n 1)
  case "${exe##*/}" in
    @NAMES@) ;;
    *) continue ;;
  esac
  echo "@@environ ${d#/proc/}"
  tr '\0' '\n' < "$d/environ" 2>/dev/null
  echo "@@sha256 $(sha256sum < "$d/exe" 2>/dev/null | cut -d ' ' -f 1)"
  rec=$(tr '\0' '\n' < "$d/cmdline" 2>/dev/null \
    | awk '$0 == "--" || $0 == "--also" {exit} p {print; exit} $0 == "--recipe" {p = 1}')
  case "$rec" in "~/"*) rec="$HOME/${rec#\~/}" ;; esac
  real=""
  case "$rec" in
    "") ;;
    /*) real=$(readlink -f -- "$rec" 2>/dev/null) ;;
    *) real=$(cd "$d/cwd" 2>/dev/null && readlink -f -- "$rec" 2>/dev/null) ;;
  esac
  echo "@@recipe $real"
  echo "@@paths"
  { awk 'NF >= 6 {print $6}' "$d/maps"; for f in "$d"/fd/*; do readlink "$f"; done; } \
    2>/dev/null | grep '/hf/' | sort -u
done
echo "@@root $root"
echo "@@head $(git -C "$root" rev-parse HEAD 2>/dev/null)"
if [ -n "$root" ] && st=$(git -C "$root" status --porcelain 2>/dev/null); then
  echo "@@status"
  printf '%s\n' "$st"
fi
true
"""

#: The executable names `preflight.TESSERAX_EXECUTABLE` matches, for the
#: shell's `case` (#1792 review): `tesserax` or `tessera`, bare or with a
#: release asset's suffix. test_server_facts.py pins this to the regex.
TESSERAX_NAMES = tuple(
    f"{base}{suffix}"
    for base in ("tessera", "tesserax")
    for suffix in ("", "-linux-arm64", "-linux-x64", "-darwin-arm64")
)


def ps_tesserax(recipe_dir: str | None) -> str:
    """The worker listing for a tesserax backend whose checkout is `recipe_dir`.

    The value is quoted for the shell; a leading `~/` is expanded there, to
    the worker's home.
    """
    return _PS_TESSERAX.replace("@RECIPE_DIR@", shlex.quote(recipe_dir or "")).replace(
        "@NAMES@", "|".join(TESSERAX_NAMES)
    )


class TesseraxProcess:
    """One tesserax process in `ps_tesserax`'s output.

    A plain class, not a dataclass: some tests load this module from its
    path without registering it in `sys.modules`, where a dataclass with
    postponed annotations fails to build.
    """

    def __init__(self) -> None:
        self.environ: dict[str, str] = {}
        self.sha256: str | None = None
        self.recipe_real: str | None = None
        self.paths: list[str] = []


def parse_ps_tesserax(
    text: str,
) -> tuple[str, dict[int, TesseraxProcess], str | None, str | None, str | None]:
    """(the `ps` text, pid -> process, checkout root, checkout commit, the
    checkout's `git status --porcelain`) from `ps_tesserax`'s output. Empty
    values read as None, and so does the status when git did not run; a hash
    that is not 64 hex digits is left out."""
    ps_lines: list[str] = []
    procs: dict[int, TesseraxProcess] = {}
    root: str | None = None
    head: str | None = None
    status: str | None = None
    cur: TesseraxProcess | None = None
    section = ""
    for line in text.splitlines():
        if line.startswith(ENVIRON_HEADER):
            given = line.removeprefix(ENVIRON_HEADER).strip()
            cur = (
                procs.setdefault(int(given), TesseraxProcess())
                if given.isdigit()
                else None
            )
            section = "environ"
        elif line.startswith(SHA256_HEADER):
            digest = line.removeprefix(SHA256_HEADER).strip()
            if cur is not None and re.fullmatch(r"[0-9a-f]{64}", digest):
                cur.sha256 = digest
            section = ""
        elif line.startswith("@@recipe"):
            if cur is not None:
                cur.recipe_real = line.removeprefix("@@recipe").strip() or None
            section = ""
        elif line == "@@status":
            status = ""
            cur, section = None, "status"
        elif line == "@@paths":
            section = "paths"
        elif line.startswith("@@root"):
            root = line.removeprefix("@@root").strip() or None
            cur, section = None, ""
        elif line.startswith("@@head"):
            head = line.removeprefix("@@head").strip() or None
            cur, section = None, ""
        elif section == "status":
            if line:
                status = (status or "") + line + "\n"
        elif cur is None:
            if not procs:
                ps_lines.append(line)
        elif section == "environ":
            name, eq, value = line.partition("=")
            if eq:
                cur.environ[name] = value
        elif section == "paths" and line:
            cur.paths.append(line)
    return "\n".join(ps_lines), procs, root, head, status


def peer_tesserax_settings(peer: str, spec: dict[str, Any]) -> dict[str, Any]:
    """The worker rank's record for a two-Spark tesserax backend (#1792).

    `server_argv`, `server_env`, `tesserax_exe`, `tesserax_recipe` and
    `tesserax_weights`, in the shapes the head records them, so
    `run.tesserax_settings_gaps` checks both ranks with one function. Read
    over ssh in one call, because the recipe path, the checkout and the
    weight files must be resolved where the worker rank runs. When ssh
    fails, or the worker runs no single follower rank, `server_env_missing`
    says what was observed.
    """
    import run

    recipe_dir = spec.get("recipe_dir")
    try:
        out = cluster_id.ssh(peer, ps_tesserax(recipe_dir))
    except cluster_id.ClusterVerificationError as exc:
        logger.warning("cannot read the peer's processes: %s", exc)
        why = "ps failed on the peer, exit 3" if exc.returncode == 3 else exc.category
        return {"server_env_missing": f"cannot read the peer's processes: {why}"}
    ps_text, procs, root, head, status = parse_ps_tesserax(out)
    found = run.tesserax_follower(ps_text)
    if found is None:
        return {
            "server_env_missing": (
                "the peer runs no single follower tesserax serve "
                f"({len(procs)} tesserax processes listed)"
            )
        }
    argv, pid = found
    proc = procs.get(pid, TesseraxProcess())
    got: dict[str, Any] = {"server_argv": argv}
    got["tesserax_exe"] = {
        "sha256": proc.sha256,
        "release": run.TESSERAX_RELEASES.get(proc.sha256 or ""),
    }
    recipe = run.tesserax_flag(argv.split(), "--recipe")
    unreadable = run.tesserax_recipe_unreadable(recipe, recipe_dir)
    if unreadable is None and (not proc.recipe_real or not root):
        unreadable = "the peer could not resolve --recipe or recipe_dir"
    if unreadable is not None:
        got["tesserax_recipe"] = {"inside_recipe_dir": False, "why": unreadable}
    else:
        assert proc.recipe_real is not None and root is not None

        def git(_root: Any, *args: str) -> str | None:
            return head if args[0] == "rev-parse" else status

        got["tesserax_recipe"] = run.tesserax_recipe_resolved(
            pathlib.PurePosixPath(proc.recipe_real), pathlib.PurePosixPath(root), git
        )
    got["tesserax_weights"] = run.tesserax_weights(proc.paths)
    if env := run.tesserax_server_env(proc.environ):
        got["server_env"] = env
    else:
        got["server_env_missing"] = (
            "the peer's tesserax has no variables with a recorded prefix"
        )
    return got


def enrich_autotune_cache_digests(
    env: dict[str, Any], cluster_peer: str | None
) -> None:
    """Record per-node kernel digests on `env['autotune_cache']` after warmup (#1522).

    A `found` label says only that a cache file existed before launch; partial or
    per-rank caches still re-tune. Hashing the files (less `_generation`) gives
    the actual kernel set produced on each node.
    """
    cache = env.get("autotune_cache")
    if not isinstance(cache, dict):
        return
    key = cache.get("key")
    if not isinstance(key, str) or not key:
        return
    import vllm_two_node

    rank0 = vllm_two_node.autotune_cache_digest(
        pathlib.Path.home() / vllm_two_node.AUTOTUNE_SUBDIR / key
    )
    if rank0:
        cache["rank0_digest"] = rank0
    if cluster_peer:
        try:
            out = cluster_id.ssh(
                cluster_peer, vllm_two_node.autotune_cache_digest_command(key)
            )
        except cluster_id.ClusterVerificationError as exc:
            logger.warning("cannot read the peer's autotune cache digest: %s", exc)
            return
        rank1 = out.strip()
        if rank1:
            cache["rank1_digest"] = rank1


#: Runs one command; returns (exit status, stdout). -1 when it cannot start.
Runner = Callable[[list[str]], tuple[int, str]]


def _run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("cannot run %s: %s", cmd[0], exc)
        return -1, ""
    return done.returncode, done.stdout


def _recorded(backend: str, engine: str, env: dict[str, Any]) -> bool:
    """The `run.engine_provenance` test: does `env` name the engine's build?

    Any truthy key of `run.ENGINE_VERSION_KEYS` counts (an image tag
    included), and so does `servers[backend].engine_version`. A llama.cpp
    server with a sha in its servers entry is recorded, so it must not get
    "unknown (...)". A value starting "unknown" is a gap, not a record.
    """
    import run

    def real(value: Any) -> bool:
        return bool(value) and not str(value).startswith("unknown")

    keys = (*run.ENGINE_VERSION_KEYS.get(engine, (engine,)), f"{engine}_version")
    if any(real(env.get(k)) for k in keys):
        return True
    servers = env.get("servers") or {}
    entry = servers.get(backend) if isinstance(servers, dict) else None
    return isinstance(entry, dict) and real(entry.get("engine_version"))


def _tree(backend: str, engine: str, spec: dict[str, Any], env: dict[str, Any]) -> str:
    """The engine tree as configured: the spec, the servers entry, the default."""
    if spec.get("engine_tree"):
        return str(spec["engine_tree"])
    servers = env.get("servers") or {}
    entry = servers.get(backend) if isinstance(servers, dict) else None
    if isinstance(entry, dict) and entry.get("engine_tree"):
        return str(entry["engine_tree"])
    import engine_identity

    default = engine_identity._default_tree(engine)
    return str(default) if default else ""


def _interpreter(env: dict[str, Any]) -> str:
    """The Python the server launched with, else `python3`.

    The Quasar image runs `/opt/quasar/.venv/bin/python -m sglang...`; a bare
    `python3` there need not see the same packages.
    """
    argv = str(env.get("server_argv") or "").split()
    if argv and pathlib.PurePosixPath(argv[0]).name.startswith("python"):
        return argv[0]
    return "python3"


def _image_version(
    engine: str, image: str, env: dict[str, Any], run: Runner
) -> tuple[str, str] | str:
    """(version, source) for an engine in a container image, or the reason.

    In order: the engine's package metadata, read in a throwaway container
    (no pull, no network); a label that names the engine and a version; the
    image tag and digest. A generic `org.opencontainers.image.version` label
    is not used: on the Quasar image it is the Ubuntu base, "24.04".
    """
    code, out = run(["docker", "image", "inspect", "--format", "{{json .}}", image])
    try:
        info = json.loads(out) if code == 0 else None
    except ValueError:
        info = None
    if not isinstance(info, dict):
        return f"docker image inspect failed for {image}"
    snippet = f"import importlib.metadata as m; print(m.version({engine!r}))"
    code, out = run(
        [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "--entrypoint",
            _interpreter(env),
            image,
            "-c",
            snippet,
        ]
    )
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if code == 0 and lines:
        return lines[-1], f"{engine} package metadata inside image {image}"
    labels = (info.get("Config") or {}).get("Labels") or {}
    for key, value in sorted(labels.items()):
        low = str(key).lower()
        if engine in low and low.endswith("version") and str(value).strip():
            return str(value).strip(), f"label {key} of image {image}"
    digests = info.get("RepoDigests") or []
    digest = str(digests[0]).split("@")[-1] if digests else str(info.get("Id", ""))
    return f"image {image} {digest[:19]}".strip(), "image tag and digest"


def fill_engine_version(
    backend: str,
    spec: dict[str, Any],
    env: dict[str, Any],
    run: Runner = _run_cmd,
) -> str | None:
    """Write `<engine>_version` into `env` when the build is not recorded.

    Why: the client cannot see the server's engine, so it stamps
    `<engine>_version: unknown` (run.engine_provenance, #320). `remote.stamp`
    lets the server's facts replace that value, but rows from a Hyperflare
    tree and from the Quasar SGLang image kept "unknown": the facts named no
    version. A source tree gives `git describe --tags --always --dirty`; a
    container image gives `_image_version`. A gap is written as
    `unknown (<reason>)` with a warning, never a bare "unknown".

    "Recorded" is `_recorded`, the same test as run.engine_provenance: an
    image tag, a head sha, or a sha in the backend's servers entry. A
    recorded build still gets `<engine>_version` when the probe reads a real
    one, because `remote.stamp` replaces the client's "unknown" only from
    that key or `<engine>`. A failed probe on a recorded build writes
    nothing: never "unknown (...)" beside a sha, and never the tag twice.

    Returns the value written, or None. `<engine>_version_source` says where
    the value came from.
    """
    engine = str(spec.get("engine") or "").lower()
    if not engine:
        return None
    key = f"{engine}_version"
    have = env.get(key)
    if env.get(engine) or (have and not str(have).startswith("unknown")):
        return None
    image = env.get(f"{engine}_image") or spec.get("image")
    tree = _tree(backend, engine, spec, env)
    got: tuple[str, str] | str
    if image:
        got = _image_version(engine, str(image), env, run)
    elif tree:
        path = pathlib.Path(tree).expanduser()
        code, out = run(
            ["git", "-C", str(path), "describe", "--tags", "--always", "--dirty"]
        )
        described = out.strip()
        got = (
            (described, "git describe of the engine tree")
            if code == 0 and described
            else f"git describe failed in {tree}"
        )
    else:
        got = "the backend names no engine_tree or image"
    if _recorded(backend, engine, env):
        # Another key already names the build: add a real version or nothing.
        if isinstance(got, str) or got[1] == "image tag and digest":
            return None
    elif isinstance(got, str):
        env[key] = f"unknown ({got})"
        logger.warning("%s: %s is unknown: %s", backend, key, got)
        return str(env[key])
    if got[1] == "image tag and digest":
        logger.warning(
            "%s: could not read the %s package version inside %s; recording the "
            "image tag and digest",
            backend,
            engine,
            image,
        )
    env[key], env[f"{key}_source"] = got
    return str(env[key])


def collect(
    backend: str,
    tasks_file: pathlib.Path,
    cluster_peer: str | None = None,
    no_argv_reason: str | None = None,
    no_image_check_reason: str | None = None,
) -> dict[str, Any]:
    """The server's hardware facts and the engine provenance for `backend`.

    The engine half is `run.capture_versions` itself, run here on the server:
    the llama.cpp head, the vLLM wheel and torch versions and the launch argv
    all come from this machine's filesystem and process table, which a client
    cannot see.
    """
    import tomllib

    import run

    cfg = tomllib.loads(tasks_file.read_text())
    if backend not in cfg["backend"]:
        raise SystemExit(f"unknown backend {backend!r} in {tasks_file}")
    facts, platform = hardware_id.facts_for_this_machine()
    # A two-node server is a different machine from one Spark, and its rows
    # must not land in the single-Spark ledger (#647). The peer is verified
    # before the name is used, and a failed check raises rather than falling
    # back -- see cluster_id.
    directory = (
        cluster_id.verify_and_name(cluster_peer)
        if cluster_peer
        else hardware_id.directory_name(facts, platform)
    )
    # The other half of #647: the peer check proves a cluster exists, and this
    # proves the backend needs one. A two-node backend without --cluster-peer
    # gets the single-Spark name and its rows the single-Spark ledger, and a
    # one-node backend with it gets the cluster's. Refuse both here, before
    # the file exists; run.py checks again when it reads the file.
    import remote

    why = remote.tier_mismatch(backend, cfg["backend"][backend], directory)
    if why:
        raise SystemExit(f"server_facts: {why}")
    # #948: the marker of the server instance answering now. The client
    # refuses a batch when the live marker says the server restarted since.
    spec = cfg["backend"][backend]
    instance = remote.read_instance(
        str(spec.get("base_url", "")),
        str(spec.get("engine", "")),
        token=spec.get("auth_token") or None,
    )
    if instance is None:
        raise SystemExit(
            f"server_facts: no instance check is defined for engine "
            f"{spec.get('engine')!r} (#948). Add a probe to "
            "remote.INSTANCE_PROBES, or the reason it has none to "
            "remote.NO_INSTANCE_MARKER."
        )
    if instance["kind"] == "counter" and instance["value"] == 0:
        # #1790: a counter at 0 is a fresh server. A restart before the batch
        # starts lands at 0 again and reads as the same instance, so the
        # restart check sees nothing until the counter has grown.
        logger.warning(
            "server_facts: the %s instance counter is 0 at %s: send one request "
            "before writing the facts, or a restart before the batch goes unseen",
            instance["engine"],
            spec.get("base_url"),
        )
    if instance["kind"] != "none" and instance["value"] is None:
        raise SystemExit(
            f"server_facts: cannot read the {instance['engine']} instance marker "
            f"from {spec.get('base_url')}; start the server first (#948)."
            + remote.metrics_hint(instance["engine"])
        )
    # #1516: refuses a split or off-pin serving image unless the reason is given.
    env = run.capture_versions(
        cfg,
        {backend: cfg["backend"][backend]},
        allow_unstamped=True,
        no_image_check_reason=no_image_check_reason,
    )
    engine = str(spec.get("engine", "")).lower()
    if why := argv_gap(backend, engine, env, no_argv_reason):
        raise SystemExit(why)
    fill_engine_version(backend, spec, env)
    if instance["kind"] == "none":
        # #948: copied onto every row by remote.stamp, so a row never lacks
        # the restart check silently.
        env["instance_unchecked"] = instance["reason"]
    enrich_autotune_cache_digests(env, cluster_peer)
    if cluster_peer:
        # #680 finding 3: `facts` (memory_gib, cpu_count) describe the head
        # alone and stay per node, so a cluster row compares with the rows
        # before it. This says the server had two nodes and what the other had.
        # Finding 2: the worker's container env and CapAdd sit with its facts.
        # #1791: REXL3 runs natively; its worker rank is a process.
        # #1792: so does tesserax's.
        if engine == "rexl3":
            ranks = peer_rexl3_settings(cluster_peer)
        elif engine == "tesserax":
            ranks = peer_tesserax_settings(cluster_peer, spec)
        else:
            ranks = peer_container_settings(cluster_peer, env, spec)
        peer = {**cluster_id.peer_facts(cluster_peer), **ranks}
        env["cluster"] = {"nodes": 2, "peer": peer}
    return {
        "instance": instance,
        "directory": directory,
        # The worker's LAN name, so the client's memory gates read both nodes
        # (#680 finding 9). None on a single node.
        "peer_host": cluster_id.peer_lan_name(cluster_peer) if cluster_peer else None,
        "backend": backend,
        "facts": preflight.machine_facts(),
        # #305: firmware and OS facts for the remote ledger's machine-header
        # record, collected on the serving host because the client cannot read
        # them.
        "header_facts": machine_header.collect(),
        "env": env,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", required=True, help="the backend this server serves")
    p.add_argument(
        "--tasks-file",
        type=pathlib.Path,
        default=REPO / "benchmarks" / "agent" / "tasks.toml",
    )
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument(
        "--cluster-peer",
        metavar="HOST",
        help="this server spans two nodes: the peer to verify before naming "
        "the cluster. Refuses if the peer is unreachable, is different "
        "hardware, or has no ACTIVE RDMA link -- it never falls back to the "
        "single-node name (#647)",
    )
    p.add_argument(
        "--no-image-check-reason",
        metavar="TEXT",
        help="write the facts although the serving image check refuses (#1516), "
        "and record TEXT and the refusal on every row as "
        "env.serving_image_unchecked",
    )
    p.add_argument(
        "--no-argv-reason",
        metavar="TEXT",
        help="write the facts although the launch argv could not be read, and "
        "record TEXT on every row as env.server_argv_missing (#213)",
    )
    args = p.parse_args(argv)
    import tomllib

    logs.configure()
    spec = tomllib.loads(args.tasks_file.read_text())["backend"].get(args.backend)
    if spec is None:
        raise SystemExit(f"unknown backend {args.backend!r} in {args.tasks_file}")
    # One lookup for both the gate and the facts: a second one could read
    # differently (a failed release lookup) and drop the pin from the rows.
    items = currency.backend_items(spec)
    why = check_current(args.backend, spec, items=items)
    if why:
        print(why, file=sys.stderr)
        return 2
    data = collect(
        args.backend,
        args.tasks_file,
        args.cluster_peer,
        args.no_argv_reason,
        args.no_image_check_reason,
    )
    # Checked by client_container.py before every client batch, so a facts
    # file reused from an earlier batch cannot skip this server's gate.
    data["currency"] = currency.facts_record(args.backend, items)
    # Copied into each row's env by remote.stamp: which recipe commit ran, and
    # whether it was pinned on purpose (#1257).
    if (recipe := currency.recipe_record(items, spec)) is not None:
        data["env"]["recipe"] = recipe
    # A venv engine held below its newest release on purpose, and why (#1744).
    if (engine_pin := currency.engine_record(items, spec)) is not None:
        data["env"]["engine_pin"] = engine_pin
    args.out.write_text(json.dumps(data, indent=2, default=str) + "\n")
    print(
        json.dumps(
            {
                "directory": data["directory"],
                "backend": data["backend"],
                "server_argv": bool(data["env"].get("server_argv")),
                # #1514: which FlashInfer autotune cache the rows will name.
                "autotune_cache": data["env"].get("autotune_cache"),
                # #1516: the image each node serves.
                "serving_image": data["env"].get("serving_image"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
