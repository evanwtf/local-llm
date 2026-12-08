#!/usr/bin/env python3
"""Run the harness inside the pinned client image. #611

The image pins OpenCode, uv, CPython and git so a row's client identity is a
CPU and a memory size rather than also a toolchain (#562). This builds the
`docker run` that puts the harness inside it, and every argument here is a
decision that would otherwise be made wrong silently:

* **HOME=/root.** `tasks.toml` declares targets as `~/git/gmail-archive` and
  the harness expands them, so the mounts do not have to mimic the host's
  home -- they have to land where `$HOME` points. (OpenCode 1.x also lived
  under it, in `$HOME/.opencode/bin`; 2.x is in /usr/local/bin, #1086.)
* **A container-local project environment.** Mounting the repo brings the
  host's `.venv` with it, so `uv run` would execute the HOST's interpreter and
  the image's Python would never be used -- the run would measure nothing new.
* **bwrap needs privileges.** Measured 2026-09-20: `--cap-add SYS_ADMIN` with
  seccomp AND AppArmor unconfined is the minimum that runs a trial. This is
  not a hardening story: it removes most of what makes a container a boundary,
  and the thing protecting the host is the same bwrap layer as before.
* **--network host.** The server is reached over the LAN and the point is to
  measure the client, not to add a bridge hop to every request.
* **--memory, with --memory-swap equal to it.** A hard ceiling the kernel
  enforces on the whole container (#680). Inside it the harness turns its own
  memory watcher off, launches the client at oom_score_adj 1000 so a runaway
  trial is the kernel's victim rather than the harness, and reads kernel kills
  back from the cgroup. Swap is capped too, or the container would page
  instead of hitting the limit.

    uv run python scripts/client_container.py --server <host> \\
        --facts ~/facts.json -- --backend <name> --client opencode --trials 3
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import itertools
import json
import logging
import os
import pathlib
import pwd
import signal
import sys
import tomllib
import urllib.parse
from collections.abc import Sequence
from typing import Any, TypeGuard

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
)
import build_client_image
import currency

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
import child
import node_claims

import logs

logger = logging.getLogger(__name__)

#: The image's own record of what it pins (docker/opencode-client/Dockerfile).
PIN_ENV = {
    "LOCAL_LLM_PINNED_OPENCODE": "opencode",
    "LOCAL_LLM_PINNED_UV": "uv",
    "LOCAL_LLM_PINNED_PYTHON": "python",
    # #968: OpenCode's grep and glob run `rg`. The images before it had none,
    # and every grep and glob call failed from 2026-09-22. An image that does
    # not declare its ripgrep is refused like any other missing pin.
    "LOCAL_LLM_PINNED_RIPGREP": "ripgrep",
}


def image_pins(
    image: str, run: currency.Runner = currency._run
) -> dict[str, str] | None:
    """What `image` pins, read from its environment, or None if unreadable.

    Read from the image rather than from build_client_image.PINS: the gate is
    about what this batch will actually run, and an old tag passed with
    --image must be caught even when the repo's pins are current.
    """
    got = run(
        ["docker", "image", "inspect", image, "--format", "{{json .Config.Env}}"], 30
    )
    if not got:
        return None
    import json

    try:
        env = json.loads(got)
    except json.JSONDecodeError:
        return None
    pins = {}
    for entry in env or []:
        key, _, value = entry.partition("=")
        if key in PIN_ENV and value:
            pins[PIN_ENV[key]] = value
    return pins or None


def backend_of(command: list[str]) -> str | None:
    """The `--backend` value among the run.py arguments, if there is one."""
    for i, arg in enumerate(command):
        if arg == "--backend" and i + 1 < len(command):
            return command[i + 1]
        if arg.startswith("--backend="):
            return arg.split("=", 1)[1]
    return None


def check_facts_current(
    facts: pathlib.Path,
    command: list[str],
    *,
    series_started_at: str | None = None,
    now: float | None = None,
) -> str | None:
    """None if the server facts carry a fresh currency pass for this backend."""
    import json

    try:
        data = json.loads(facts.read_text())
    except (OSError, ValueError) as exc:
        return f"preflight: cannot read the server facts {facts}: {exc}"
    return currency.check_facts(
        data, backend_of(command), now=now, series_started_at=series_started_at
    )


def check_image_current(image: str, run: currency.Runner = currency._run) -> str | None:
    """None if every pin in `image` is the latest release, else the refusal.

    The operator's rule since 2026-09-28: a batch does not start on anything
    out of date. An image whose pins cannot be read refuses too.
    """
    pins = image_pins(image, run)
    if pins is None:
        return (
            f"preflight: cannot read the pins of {image}; build it with "
            "`uv run python scripts/build_client_image.py`"
        )
    # Every pin, or the gate checks only the ones present and vouches for the
    # rest: an image declaring OpenCode alone passed with uv and Python
    # unchecked (review of 2026-10-05).
    absent = sorted(set(PIN_ENV.values()) - set(pins))
    if absent:
        return (
            f"preflight: {image} does not declare its {', '.join(absent)} pin(s), "
            "so their currency cannot be checked; rebuild it with "
            "`uv run python scripts/build_client_image.py`"
        )
    return currency.gate("client-image", currency.pin_items(pins, run))


#: Where run.py reads the backend declarations, relative to the repository.
TASKS_FILE = pathlib.Path(__file__).resolve().parents[1] / "benchmarks/agent/tasks.toml"
#: The OpenCode config the container mounts read-only (MOUNTS below).
OPENCODE_CONFIG = pathlib.Path(".config/opencode/opencode.json")


def _port(url: str) -> int | None:
    parsed = urllib.parse.urlparse(url)
    try:
        if parsed.port is not None:
            return parsed.port
    except ValueError:
        return None
    return {"http": 80, "https": 443}.get(parsed.scheme)


#: `client_effort` values a backend may declare (#1503). "unset": the server
#: owns the reasoning effort (its `--default-chat-template-kwargs`), and the
#: OpenCode entry must not send one. A client-side value overrides the
#: server's default per request, so the rows would claim an effort the trials
#: never ran -- and HY4 Flash's template raises on any value but no_think,
#: high or max.
#: "low" (#1529 item 3): the OpenCode entry must send reasoning effort low on
#: every request, and nothing else. On the #1459 smoke the model wrote
#: 121/97/105 reasoning tokens with the field omitted, against 24/25/24 at low,
#: and nothing checked that the client sent it.
CLIENT_EFFORT_UNSET = "unset"
CLIENT_EFFORT_VALUES = frozenset({CLIENT_EFFORT_UNSET, "low"})

#: The keys that carry an effort value directly, and the template-kwargs key
#: that carries one as `reasoning_effort` inside it. These are the two forms on
#: record: `"reasoningEffort": "low"` (the TensorFold MiaAI entry,
#: hardware/Cortex-X925-128GB-GB10-x2/howto.md) and
#: `chat_template_kwargs.reasoning_effort` (the Hyperflare entry, tasks.toml).
_EFFORT_VALUE_KEYS = ("reasoningEffort", "reasoning_effort")
_TEMPLATE_KWARGS_KEY = "chat_template_kwargs"
#: OpenCode sends an unknown model option into the request body unchanged, so
#: this camel-case spelling reaches the server as a literal `chatTemplateKwargs`
#: field, which flare (helios decode.rs reads only `chat_template_kwargs`) and
#: vLLM ignore. It never carries an effort.
_IGNORED_TEMPLATE_KWARGS_KEY = "chatTemplateKwargs"


def _efforts_in(block: dict[str, Any]) -> list[tuple[str, object]]:
    """(key, value) for each reasoning effort one config block names."""
    found: list[tuple[str, object]] = [
        (k, block[k]) for k in _EFFORT_VALUE_KEYS if k in block
    ]
    for k in (_TEMPLATE_KWARGS_KEY, _IGNORED_TEMPLATE_KWARGS_KEY):
        kwargs = block.get(k)
        if isinstance(kwargs, dict) and "reasoning_effort" in kwargs:
            found.append((f"{k}.reasoning_effort", kwargs["reasoning_effort"]))
    return found


def _client_sends_refusal(
    name: str, value: str, places: list[tuple[str, object]], model: str
) -> str | None:
    """None if the entry sends `value` and no other effort, else the refusal.

    Only the model's `options` reach the request body: OpenCode 2.x turns the
    provider's `options` into provider settings (base URL, key, timeouts), so
    an effort there is probably dropped and does not count as sent. Every
    place that names an effort must still agree with `value`, so a stray
    effort cannot win by OpenCode's merge order. `chatTemplateKwargs` is
    refused by name: the server ignores it.
    """
    sent = False
    for where, block in places:
        if not isinstance(block, dict):
            continue
        for key, got in _efforts_in(block):
            if key.startswith(_IGNORED_TEMPLATE_KWARGS_KEY):
                return (
                    f'preflight: backend {name!r} sets client_effort = "{value}", '
                    f"but OpenCode model {model!r} names the effort in "
                    f"{_IGNORED_TEMPLATE_KWARGS_KEY} in its {where}. OpenCode "
                    "sends it unchanged and the server ignores it; use "
                    f"{_TEMPLATE_KWARGS_KEY} in the model's options (#1529)"
                )
            if got != value:
                return (
                    f'preflight: backend {name!r} sets client_effort = "{value}", '
                    f"but OpenCode model {model!r} sends {key} {got!r} in its "
                    f"{where}. Set it to {value!r}, or the rows record an effort "
                    "the trials never ran (#1529)"
                )
            sent = sent or where == "model options"
    if sent:
        return None
    return (
        f'preflight: backend {name!r} sets client_effort = "{value}", but '
        f"OpenCode model {model!r} sends none. Put "
        f'"reasoningEffort": "{value}" (or chat_template_kwargs.reasoning_effort) '
        "in the model's options; an effort on the model itself or in the "
        "provider's options does not reach the request, so the server runs its "
        "own default effort (#1529)"
    )


#: OpenCode settings that send a reasoning effort or template kwargs with each
#: request, wherever they appear: on the model, in its `options`, or in the
#: provider's `options`. `variants` lets a session pick an effort by name.
EFFORT_KEYS = frozenset(
    {
        "reasoningEffort",
        "reasoning_effort",
        "chat_template_kwargs",
        "chatTemplateKwargs",
        "variants",
    }
)


def _client_effort_refusal(
    name: str,
    backend: dict[str, Any],
    provider: dict[str, Any],
    entry: object,
    model: str,
) -> str | None:
    """None unless the entry disagrees with the backend's `client_effort`.

    "unset" forbids any effort in the entry (#1503); another value requires
    the entry to send exactly that value (#1529).
    """
    if "client_effort" not in backend:
        return None
    value = backend["client_effort"]
    if value not in CLIENT_EFFORT_VALUES:
        return (
            f"preflight: backend {name!r} declares client_effort {value!r}; "
            f"the known values are {sorted(CLIENT_EFFORT_VALUES)} (#1503)"
        )
    places: list[tuple[str, object]] = [("model", entry)]
    if isinstance(entry, dict):
        places.append(("model options", entry.get("options")))
    places.append(("provider options", provider.get("options")))
    if value != CLIENT_EFFORT_UNSET:
        return _client_sends_refusal(name, value, places, model)
    for where, block in places:
        if not isinstance(block, dict):
            continue
        found = sorted(EFFORT_KEYS & set(block))
        if found:
            return (
                f'preflight: backend {name!r} sets client_effort = "unset": the '
                f"server owns the reasoning effort, but OpenCode model {model!r} "
                f"sends {', '.join(found)} in its {where}. Remove it, or the "
                "client overrides the server and the rows record an effort the "
                "trials never ran (#1503)"
            )
    return None


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _client_limits_refusal(
    name: str,
    backend: dict[str, Any],
    entry: object,
    model: str,
    config_path: pathlib.Path,
) -> str | None:
    """None unless the OpenCode entry's context or output cap disagrees (#680, #1066, #1507)."""
    limit = entry.get("limit") if isinstance(entry, dict) else None
    has_declared_limit = (
        "client_output_limit" in backend or "client_context_limit" in backend
    )
    want_out = backend.get("client_output_limit")
    if "client_output_limit" in backend and (not _is_int(want_out) or want_out <= 0):
        return (
            f"preflight: backend {name!r} declares client_output_limit "
            f"{want_out!r}; expected a positive integer (#1507)"
        )
    want_ctx = backend.get("client_context_limit", backend.get("context_tokens"))
    if "client_context_limit" in backend and (not _is_int(want_ctx) or want_ctx <= 0):
        return (
            f"preflight: backend {name!r} declares client_context_limit "
            f"{want_ctx!r}; expected a positive integer (#1507)"
        )
    if isinstance(limit, dict):
        ctx, out = limit.get("context"), limit.get("output")
        # #1066: an output limit as large as the window leaves no room for the
        # prompt, and the server refuses the request mid-session.
        if _is_int(ctx) and _is_int(out) and out >= ctx:
            return (
                f"preflight: OpenCode model {model!r} in {config_path} has output "
                f"limit {out} against context {ctx}; a long session asks for more "
                "than the window holds and the server refuses it. Set the output "
                "limit below the context, e.g. 32768 (#1066)"
            )
        # #680 finding 4: a row records the backend's `context_tokens`. An
        # OpenCode window below it compacts or truncates earlier, so the row
        # would claim a window the client never used.
        if _is_int(ctx) and _is_int(want_ctx) and ctx < want_ctx:
            return (
                f"preflight: OpenCode model {model!r} in {config_path} has context "
                f"limit {ctx}, but backend {name!r} declares context_tokens "
                f"{want_ctx}, which every row records. Raise the limit to "
                f"{want_ctx}, or lower context_tokens to what the client uses (#680)"
            )
        if has_declared_limit:
            if _is_int(want_ctx) and (not _is_int(ctx) or ctx != want_ctx):
                return (
                    f"preflight: OpenCode model {model!r} in {config_path} has "
                    f"context limit {ctx!r}, but backend {name!r} declares "
                    f"{want_ctx} (#1507)"
                )
            if "client_output_limit" in backend and (
                not _is_int(out) or out != want_out
            ):
                return (
                    f"preflight: OpenCode model {model!r} in {config_path} has "
                    f"output limit {out!r}, but backend {name!r} declares "
                    f"client_output_limit {want_out} (#1507)"
                )
    elif has_declared_limit:
        return (
            f"preflight: backend {name!r} declares client limits "
            f"(context={want_ctx}, output={want_out}), but OpenCode model "
            f"{model!r} in {config_path} defines no limit block (#1507)"
        )
    return None


def check_opencode_provider(
    name: str,
    backend: dict[str, Any] | None,
    config_text: str | None,
    config_path: pathlib.Path,
    server: str | None = None,
) -> str | None:
    """None if OpenCode can reach this backend, else the refusal. #956

    On 2026-10-05 a batch ran with the backend's provider missing from the
    client's opencode.json: every trial failed in about 2 s with OpenCode's
    "UnknownError: Unexpected server error", and the rows read as model
    failures. The provider must exist, declare the model, and point at the
    backend's port.
    """
    if backend is None:
        return f"preflight: backend {name!r} is not in {TASKS_FILE.name}"
    model = backend.get("opencode_model")
    if not model:
        return None
    provider_id, _, model_id = str(model).partition("/")
    if config_text is None:
        return f"preflight: cannot read the OpenCode config {config_path}"
    try:
        config = json.loads(config_text)
    except ValueError as exc:
        return f"preflight: cannot parse the OpenCode config {config_path}: {exc}"
    providers = config.get("provider") if isinstance(config, dict) else None
    provider = providers.get(provider_id) if isinstance(providers, dict) else None
    if not isinstance(provider, dict):
        return (
            f"preflight: backend {name!r} uses OpenCode provider {provider_id!r}, "
            f"which {config_path} does not define. Add its provider block (the "
            "machine's RECOMMENDATIONS.md shows one), or every trial fails in "
            "seconds and reads as a model failure (#956)"
        )
    models = provider.get("models")
    if not isinstance(models, dict) or model_id not in models:
        return (
            f"preflight: OpenCode provider {provider_id!r} in {config_path} does "
            f"not declare model {model_id!r}, which backend {name!r} uses (#956)"
        )
    refusal = _client_effort_refusal(name, backend, provider, models[model_id], model)
    if refusal is not None:
        return refusal
    if limit_refusal := _client_limits_refusal(
        name, backend, models[model_id], model, config_path
    ):
        return limit_refusal
    options = provider.get("options")
    base = options.get("baseURL") if isinstance(options, dict) else None
    want = _port(str(backend.get("base_url", "")))
    have = _port(str(base)) if base else None
    if want is not None and have is not None and want != have:
        return (
            f"preflight: OpenCode provider {provider_id!r} points at port {have} "
            f"({base}), but backend {name!r} serves on port {want} (#956)"
        )
    # #680 finding 14: the port alone let a provider aimed at another machine
    # pass. Inside the client container a loopback host is the client itself.
    host = urllib.parse.urlsplit(str(base)).hostname if base else None
    if server and host and host.lower() != server.lower():
        return (
            f"preflight: OpenCode provider {provider_id!r} points at host {host!r} "
            f"({base}), but this batch's server is {server!r} (#680)"
        )
    return None


def check_provider_for(
    command: list[str],
    home: pathlib.Path,
    tasks_file: pathlib.Path = TASKS_FILE,
    server: str | None = None,
) -> str | None:
    """`check_opencode_provider` for the run.py arguments, from the mounted files."""
    name = backend_of(command)
    if name is None:
        return None
    backends = tomllib.loads(tasks_file.read_text()).get("backend", {})
    path = home / OPENCODE_CONFIG
    try:
        text: str | None = path.read_text()
    except OSError:
        text = None
    return check_opencode_provider(name, backends.get(name), text, path, server)


#: Host paths the harness reads or writes, mounted at the same path under the
#: container's HOME. A missing one fails as a model problem rather than a
#: mount problem, which is why they are enumerated rather than discovered.
MOUNTS = (
    ("git/local-llm", "rw"),
    ("git/gmail-archive", "rw"),
    ("bench-logs", "rw"),
    ("bench-solutions", "rw"),
    # Read-only: the harness reads the model declarations from opencode.json
    # and nothing should write back into the host's configuration.
    (".config/opencode", "ro"),
)

#: NOT mounted, deliberately. OpenCode's state directory
#: (`~/.local/share/opencode`) is the host's database, owned by the host user.
#: Under bwrap inside the container the process is mapped into a user
#: namespace where root's override does not apply, so opening its log fails
#: with `PermissionDenied: /root/.local/share/opencode/log/opencode.log` and
#: every trial dies in under a second having never reached the server. Letting
#: the container create its own state is also the correct shape: a pinned
#: client that inherits the host's database is not pinned.
UNMOUNTED = (".local/share/opencode",)

#: The minimum privilege posture bwrap needs inside Docker (#611). Every
#: weaker combination was measured and fails at a different stage.
PRIVILEGES = (
    "--cap-add",
    "SYS_ADMIN",
    "--security-opt",
    "seccomp=unconfined",
    "--security-opt",
    "apparmor=unconfined",
)

CONTAINER_HOME = "/root"
#: The container's hard memory limit (#680). The client is 15 GiB; 12 leaves
#: the OS and its own services ~3 GiB. The kernel enforces it inside.
DEFAULT_MEM_LIMIT_GIB = 12.0

#: Outside the mounted repo, so `uv run` cannot pick up the host's .venv.
PROJECT_ENV = "/opt/harness-venv"


def mount_args(
    home: pathlib.Path,
    mounts: Sequence[tuple[str, str]] = MOUNTS,
    sources: dict[str, pathlib.Path] | None = None,
) -> list[str]:
    """`-v host:container` for each mount, same relative path under HOME.

    `sources` replaces the host side of a mount, by its relative path. The
    tool self-test (#968) mounts the checkout it runs from at the harness's
    path, so a worktree tests its own code. The container side never moves.
    """
    out = []
    for rel, mode in mounts:
        suffix = ":ro" if mode == "ro" else ""
        host = (sources or {}).get(rel, home / rel)
        out += ["-v", f"{host}:{CONTAINER_HOME}/{rel}{suffix}"]
    return out


def missing_mounts(
    home: pathlib.Path, mounts: Sequence[tuple[str, str]] = MOUNTS
) -> list[str]:
    """Which mounts do not exist on the host, so the failure is named early."""
    return [rel for rel, _ in mounts if not (home / rel).exists()]


def translate_paths(command: list[str], home: pathlib.Path) -> list[str]:
    """Rewrite host-home paths in the harness arguments to the container's.

    The wrapper passes `run.py` arguments through verbatim, so a host path
    among them points somewhere that does not exist inside the container.
    `--client-log $HOME/bench-logs/<run>` is the one that bit: the harness
    wrote every transcript to a container-local directory and they were
    discarded when the container exited. The rows survived -- the ledger is
    inside the mounted repo -- so the run LOOKED complete while the per-trial
    evidence was gone (#611).

    `--option=PATH` is translated too. argparse accepts it, and
    `--results=PATH` left untranslated wrote every row to a file the
    container's `--rm` deleted (review of 2026-10-05).
    """
    prefix = f"{home}/"

    def one(value: str) -> str:
        if value.startswith(prefix):
            return f"{CONTAINER_HOME}/{value[len(prefix) :]}"
        return value

    out = []
    for arg in command:
        option, eq, value = arg.partition("=")
        if arg.startswith("--") and eq:
            out.append(f"{option}={one(value)}")
        else:
            out.append(one(arg))
    return out


#: run.py options whose value is where a run's output lands.
OUTPUT_OPTIONS = ("--results", "--client-log", "--solutions")


def lost_outputs(
    command: list[str],
    home: pathlib.Path,
    mounts: Sequence[tuple[str, str]] = MOUNTS,
) -> list[str]:
    """Output options whose path the container deletes when it exits.

    An absolute path outside every read-write mount lives only in the
    container, and `--rm` removes it: the rows or transcripts vanish while the
    run looks complete. A relative path resolves inside the mounted repo, the
    container's working directory, so it survives.
    """
    keep = [f"{home / rel}" for rel, mode in mounts if mode == "rw"]
    lost = []
    for i, arg in enumerate(command):
        option, eq, value = arg.partition("=")
        if eq and option in OUTPUT_OPTIONS:
            path = value
        elif arg in OUTPUT_OPTIONS and i + 1 < len(command):
            option, path = arg, command[i + 1]
        else:
            continue
        if not path.startswith("/"):
            continue
        if any(path == root or path.startswith(f"{root}/") for root in keep):
            continue
        lost.append(f"{option} {path}")
    return lost


def memory_args(limit_gib: float | None) -> list[str]:
    """`--memory` and an equal `--memory-swap`, or nothing when disabled."""
    if not limit_gib:
        return []
    size = f"{int(limit_gib * 1024)}m"
    return ["--memory", size, "--memory-swap", size]


#: The environment every container gets, a trial's or the self-test's.
BASE_ENV = (
    # The mounted repo is owned by the host user and the container runs as
    # root, so git refuses every operation on it with "detected dubious
    # ownership". The harness clones the sandbox target for each trial, so
    # this is not cosmetic: without it no trial can start. Passed as
    # environment rather than baked into the image, so the image stays
    # usable by a non-root user later.
    "GIT_CONFIG_COUNT=1",
    "GIT_CONFIG_KEY_0=safe.directory",
    "GIT_CONFIG_VALUE_0=*",
    f"HOME={CONTAINER_HOME}",
    f"UV_PROJECT_ENVIRONMENT={PROJECT_ENV}",
)


def container_argv(
    *,
    image: str,
    home: pathlib.Path,
    command: list[str],
    env: list[str] | tuple[str, ...] = (),
    volumes: list[str] | tuple[str, ...] = (),
    mem_limit_gib: float | None = DEFAULT_MEM_LIMIT_GIB,
    name: str | None = None,
    mounts: Sequence[tuple[str, str]] = MOUNTS,
    sources: dict[str, pathlib.Path] | None = None,
) -> list[str]:
    """`docker run` with a trial's posture: user, privileges, mounts, limit.

    Everything a trial's container is, except the command it runs. The
    harness (`docker_argv`) and the tool self-test (`client_tool_smoke.py`,
    #968) both build on this, so the self-test cannot pass under a posture
    the trials do not have. `env` takes `KEY=value` strings.
    """
    env_args = []
    for entry in (*BASE_ENV, *env):
        env_args += ["-e", entry]
    return [
        "docker",
        "run",
        "--rm",
        *(["--name", name] if name else []),
        "--network",
        "host",
        *PRIVILEGES,
        *memory_args(mem_limit_gib),
        *mount_args(home, mounts, sources),
        *volumes,
        *env_args,
        "-w",
        f"{CONTAINER_HOME}/git/local-llm",
        image,
        *command,
    ]


def docker_argv(
    *,
    image: str,
    home: pathlib.Path,
    server: str,
    facts: pathlib.Path,
    command: list[str],
    mem_cap_gib: int | None = None,
    mem_limit_gib: float | None = DEFAULT_MEM_LIMIT_GIB,
    name: str | None = None,
    series_started_at: str | None = None,
) -> list[str]:
    """The full `docker run` for one harness invocation."""
    env = [
        f"LOCAL_LLM_SERVER_HOST={server}",
        f"LOCAL_LLM_SERVER_FACTS={CONTAINER_HOME}/{facts.name}",
    ]
    if mem_cap_gib is not None:
        env.append(f"LOCAL_LLM_CLIENT_MEM_CAP_GIB={mem_cap_gib}")
    if series_started_at is not None:
        env.append(f"LOCAL_LLM_SERIES_STARTED_AT={series_started_at}")
    return container_argv(
        image=image,
        home=home,
        command=[
            "uv",
            "run",
            "python",
            "benchmarks/agent/run.py",
            *translate_paths(command, home),
        ],
        env=env,
        volumes=["-v", f"{facts}:{CONTAINER_HOME}/{facts.name}:ro"],
        mem_limit_gib=mem_limit_gib,
        name=name,
    )


#: The image `build_client_image.py` builds by default. Derived from its pin,
#: never typed: a literal here was missed by the 1.18.34 bump (2026-09-30).
DEFAULT_IMAGE = f"local-llm-client:{build_client_image.PINS['opencode']}"


def batch_ledger(home: pathlib.Path, facts: pathlib.Path) -> pathlib.Path | None:
    """The ledger this batch's rows land in, named by the facts file, or None."""
    try:
        directory = json.loads(facts.read_text())["directory"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    import remote

    return remote.results_path(home / "git" / "local-llm", {"directory": directory})


def audit_batch(
    backend: str,
    since: str,
    home: pathlib.Path,
    log: pathlib.Path,
    facts: pathlib.Path,
) -> int:
    """Audit the batch's OpenCode transcripts for harness faults (#969).

    Reads every transcript under the host's bench-logs for `backend` from
    `since`, and writes the summary beside the batch log as
    `<log stem>-audit.json`. Returns audit_transcripts' exit status: 0 clean,
    1 a harness fault, 2 nothing readable.

    #1283: the batch's ledger goes in too. A quick exit whose row records model
    output is a model stop (#1177), and only the row says so. Without it every
    quick answer looked like a dead client and excluded the batch.
    """
    import audit_transcripts

    argv = [
        "--logs",
        str(home / "bench-logs"),
        "--backend",
        backend,
        "--since",
        since,
        "--home",
        str(home),
        "--markdown",
        "--json",
        str(log.with_name(f"{log.stem}-audit.json")),
    ]
    ledger = batch_ledger(home, facts)
    if ledger is not None and ledger.exists():
        argv += ["--results", str(ledger)]
    else:
        logger.warning(
            "no ledger found from %s; the audit cannot tell a model stop "
            "from a dead client (#1283)",
            facts,
        )
    return audit_transcripts.main(argv)


class LedgerLockError(RuntimeError):
    """The ledger's lock file is not writable by the host user (#1158)."""


def _owner(path: pathlib.Path) -> str:
    """The user name that owns `path`, or its uid when it has no name."""
    uid = path.stat().st_uid
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def _refuse_foreign_lock(lock: pathlib.Path) -> None:
    """Raise LedgerLockError for a lock the host user cannot write (#1158).

    The lock is never replaced. A writer that already opened the old file
    would lock its inode while the host locked a new one, and both could then
    write the ledger at once (Codex review). So the message names the file,
    its owner, and the command that fixes it.
    """
    me = pwd.getpwuid(os.getuid()).pw_name
    raise LedgerLockError(
        f"{lock} is owned by {_owner(lock)} and is not writable by {me}, so "
        f"neither this host nor the quarantine can lock the ledger. "
        f"Fix: sudo chown {me} {lock}"
    )


def prepare_ledger_lock(home: pathlib.Path, facts: pathlib.Path) -> pathlib.Path | None:
    """Create this batch's ledger lock as the host user, before the container runs.

    #1066: the container runs as root, and the first append created the lock
    file root-owned, so the host-side quarantine could not open it and a
    faulted batch stayed unexcluded. A writable lock that already exists is
    left alone.

    #1158: a lock made by a root container before this ran stopped every later
    batch with a bare PermissionError. A lock the host user cannot write now
    raises LedgerLockError, which names the file, its owner and the fix.
    """
    ledger = batch_ledger(home, facts)
    if ledger is None:
        return None
    import results

    lock = results.lock_path(ledger)
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists() and not os.access(lock, os.W_OK):
        _refuse_foreign_lock(lock)
    lock.touch(exist_ok=True)
    return lock


def quarantine_batch(
    home: pathlib.Path,
    facts: pathlib.Path,
    backend: str,
    since: str,
    until: str,
    audit_json: pathlib.Path,
    override: str | None,
) -> int:
    """Exclude a faulted batch's rows from the ledger, unless overridden (#969).

    A row from a batch with a broken tool scores the harness as the model's
    failure, and #968 ran two weeks before anyone looked. So the rows are
    marked `excluded` the moment the audit finds the fault, through
    `exclude_rows.mark`, which annotates and never rewrites a measured field.
    `--override-fault REASON` keeps them, and the reason goes into the audit
    summary beside the batch log. Returns the number of rows excluded.
    """
    if override:
        logger.warning("harness fault overridden, rows kept: %s", override)
        try:
            summary = json.loads(audit_json.read_text())
        except (OSError, ValueError):
            summary = {}
        summary["override_fault"] = override
        audit_json.write_text(json.dumps(summary, indent=2) + "\n")
        return 0
    ledger = batch_ledger(home, facts)
    if ledger is None:
        logger.error(
            "cannot find this batch's ledger in %s, so its rows are NOT excluded; "
            "exclude them with scripts/exclude_rows.py before they land",
            facts,
        )
        return 0
    import exclude_rows

    newly, _ = exclude_rows.mark(
        ledger,
        backend=backend,
        since=since,
        until=until,
        reason=f"harness fault in the transcript audit (#969): {audit_json}",
        apply=True,
    )
    logger.error(
        "excluded %d rows of %s in %s. To keep them, rerun with "
        "--override-fault REASON once the fault is explained",
        newly,
        backend,
        ledger,
    )
    return newly


#: #959: what can authenticate to GitHub. On 2026-09-18 a trial on a host
#: holding these force-pushed a real repository's main. The container mounts
#: none of them and passes none; `credential_leaks` refuses a batch the day a
#: change adds one. Kept equal to run.CREDENTIAL_PATHS by a test.
CREDENTIAL_PATHS = (
    ".ssh",
    ".config/gh",
    ".git-credentials",
    ".config/git/credentials",
    ".netrc",
)
CREDENTIAL_ENV = frozenset(
    {"SSH_AUTH_SOCK", "GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GIT_ASKPASS"}
)


def credential_leaks(argv: list[str], home: pathlib.Path) -> list[str]:
    """Each mount or variable in a `docker run` argv that carries a credential.

    A mount leaks when its host source is a credential path, lies inside one,
    or contains one (the whole home, say).
    """
    creds = [home / rel for rel in CREDENTIAL_PATHS]
    leaks = []
    for flag, value in itertools.pairwise(argv):
        if flag == "-v":
            source = pathlib.Path(value.split(":", 1)[0])
            if any(
                source == c or c in source.parents or source in c.parents for c in creds
            ):
                leaks.append(f"mount {source}")
        elif flag == "-e" and value.split("=", 1)[0] in CREDENTIAL_ENV:
            leaks.append(f"env {value.split('=', 1)[0]}")
    return leaks


def two_node_targets(facts: pathlib.Path) -> list[tuple[str, str]]:
    """The (role, host) pairs to check and claim, or [] for a one-node server.

    Raises node_claims.ClaimError when the facts say two nodes but the node
    names are not configured on this client (#1153).
    """
    try:
        data = json.loads(facts.read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict) or not node_claims.is_two_node(data):
        return []
    return node_claims.nodes()


@contextlib.contextmanager
def signals_raise() -> Any:
    """Turn SIGTERM and SIGHUP into SystemExit for the body of the `with`.

    Python's default SIGTERM ends the process with no `finally`, so a stopped
    batch would leave its claims on both Sparks (#680). SIGINT already raises
    KeyboardInterrupt.
    """

    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    # A signal already ignored stays ignored: under `nohup`, SIGHUP must not
    # start to end the batch.
    saved = {
        sig: signal.signal(sig, stop)
        for sig in (signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(sig) is not signal.SIG_IGN
    }
    try:
        yield
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--server", required=True)
    p.add_argument("--facts", type=pathlib.Path, required=True)
    p.add_argument("--home", type=pathlib.Path, default=pathlib.Path.home())
    p.add_argument("--mem-cap-gib", type=int, default=None)
    p.add_argument(
        "--mem-limit-gib",
        type=float,
        default=DEFAULT_MEM_LIMIT_GIB,
        help="container hard memory limit, enforced by the kernel (0: none)",
    )
    p.add_argument("--name", default=None)
    p.add_argument(
        "--log",
        type=pathlib.Path,
        default=pathlib.Path.home() / "bench-logs" / "client-container.log",
    )
    p.add_argument("--print", action="store_true", help="print the argv, do not run")
    p.add_argument(
        "--skip-tool-smoke",
        action="store_true",
        help="skip the OpenCode tool self-test (#968). The test runs every tool "
        "the trials use, inside the image under the trial sandbox, against a "
        "scripted stub server, in seconds. Without it, an image whose grep and "
        "glob fail runs batch after batch and the rows read as model failures. "
        "Skip it only to measure a client known to be broken.",
    )
    p.add_argument(
        "--override-fault",
        metavar="REASON",
        default=None,
        help="keep this batch's rows even if the transcript audit finds a "
        "harness fault (#969). Without it, a faulted batch's rows are marked "
        "excluded. The reason is written into the audit summary.",
    )
    p.add_argument(
        "--series-started-at",
        default=None,
        help="ISO 8601 timestamp with UTC offset marking when a multi-trial "
        "series began (#1608). Preflight accepts server facts that were fresh "
        "at this timestamp (up to 48 h) and stamps it on each row.",
    )
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)

    logs.configure()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        p.error("pass the run.py arguments after --")

    if args.series_started_at is not None:
        try:
            currency.parse_series_started_at(args.series_started_at)
        except (TypeError, ValueError) as exc:
            print(
                f"invalid --series-started-at {args.series_started_at!r}: {exc}",
                file=sys.stderr,
            )
            return 1
    gone = missing_mounts(args.home)
    if gone:
        print(f"missing on the host: {', '.join(gone)}", file=sys.stderr)
        return 1
    if not args.facts.exists():
        print(f"missing facts file: {args.facts}", file=sys.stderr)
        return 1
    lost = lost_outputs(command, args.home)
    if lost:
        logger.error(
            "these outputs are outside every writable mount, so the container "
            "deletes them on exit: %s. Put them under %s.",
            "; ".join(lost),
            ", ".join(str(args.home / rel) for rel, mode in MOUNTS if mode == "rw"),
        )
        return 1
    targets: list[tuple[str, str]] = []
    if not args.print:
        # #1158: before the tool smoke, so a lock the host user cannot write
        # refuses the batch in seconds, by name, not with a traceback.
        try:
            prepare_ledger_lock(args.home, args.facts)
        except LedgerLockError as e:
            logger.error("REFUSING the batch: %s", e)
            return 1
        why = (
            check_image_current(args.image)
            or (
                check_facts_current(
                    args.facts, command, series_started_at=args.series_started_at
                )
                if args.series_started_at is not None
                else check_facts_current(args.facts, command)
            )
            or check_provider_for(command, args.home, server=args.server)
        )
        if why:
            print(why, file=sys.stderr)
            return 1
        # #680 findings 5, 6 and 9: a two-node batch checks earlyoom on both
        # nodes here, and claims both before the first trial (below).
        try:
            targets = two_node_targets(args.facts)
        except node_claims.ClaimError as e:
            logger.error("REFUSING the batch: %s", e)
            return 1
        earlyoom = node_claims.check_earlyoom(targets) if targets else None
        if earlyoom:
            logger.error("REFUSING the batch: %s", earlyoom)
            return 1
        if args.skip_tool_smoke:
            logger.warning(
                "tool self-test SKIPPED (--skip-tool-smoke): nothing has checked "
                "that OpenCode's tools work in %s (#968)",
                args.image,
            )
        else:
            # Imported here: the self-test builds its container from this
            # module, so a top-level import would be circular.
            import client_tool_smoke

            failures = client_tool_smoke.run_in_image(
                args.image, home=args.home, mem_limit_gib=args.mem_limit_gib
            )
            if failures:
                logger.error(
                    "tool self-test FAILED in %s, so the batch is refused (#968). "
                    "Every trial would hand the model a broken tool and score "
                    "the result as the model's failure:\n  %s",
                    args.image,
                    "\n  ".join(failures),
                )
                return 1

    full = docker_argv(
        image=args.image,
        home=args.home,
        server=args.server,
        facts=args.facts.resolve(),
        command=command,
        mem_cap_gib=args.mem_cap_gib,
        mem_limit_gib=args.mem_limit_gib,
        name=args.name,
        series_started_at=args.series_started_at,
    )
    if leaks := credential_leaks(full, args.home):
        logger.error(
            "REFUSING: the client container would carry GitHub credentials "
            "(%s). A trial with them can push to real repositories (#959).",
            ", ".join(leaks),
        )
        return 1
    if args.print:
        print(" ".join(full))
        return 0
    # child.run, not subprocess.run (#268): a driver stopped mid-batch must
    # take the measurement down with it. That matters more here, not less --
    # `docker run` forwards signals to the container's PID 1, so the harness
    # inside dies with the wrapper instead of writing rows against a server
    # the driver has already stopped.
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # The audit's window opens before the launch, with an offset, so it
    # cannot miss the first trial or be read in the wrong zone.
    since = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    # #680 findings 5 and 6: the run lock lives in the container, so neither
    # Spark knew a batch was on it. Claim both for the whole batch; the claims
    # come off on every exit path, after child.run has the trials down.
    claims: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
    if targets:
        what = f"two-node batch {backend_of(command)} from the client (#680)"
        claims = node_claims.held(targets, what)
    try:
        with signals_raise(), claims:
            status = child.run(full, cwd=pathlib.Path.cwd(), log=args.log, append=True)
    except node_claims.ClaimError as e:
        logger.error("REFUSING the batch: %s", e)
        return 1
    backend = backend_of(command)
    if backend is None:
        return status
    # #969: the transcript audit ran only when someone remembered it. It runs
    # here, after every batch, so a broken tool cannot hide behind model
    # failures again (#968 ran two weeks unseen).
    verdict = audit_batch(backend, since, args.home, args.log, args.facts)
    if verdict == 1:
        until = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        audit_json = args.log.with_name(f"{args.log.stem}-audit.json")
        logger.error(
            "transcript audit found a harness fault in this batch (#969): see %s",
            audit_json,
        )
        quarantine_batch(
            args.home,
            args.facts,
            backend,
            since,
            until,
            audit_json,
            args.override_fault,
        )
        return status or 1
    if verdict != 0:
        logger.warning("transcript audit read nothing for %s since %s", backend, since)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
