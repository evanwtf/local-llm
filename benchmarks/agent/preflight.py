"""What is already running, and what is it holding?

Run this before a benchmark batch. It answers one question the harness could
not previously ask: **is there an inference server up that this run does not
want?**

The case that prompted it. A GLM `llama-server` was left running after an
earlier session, holding 77.6 GiB of a 112 GiB Metal budget, serving nothing.
Start a benchmark against a different backend in that state and one of two
things happens, both bad:

  * the new model does not fit and fails to load, which is loud and cheap; or
  * it does fit, and the two contend for memory and bandwidth for hours. That
    is quiet and expensive -- the whole batch is a timing measurement of a
    machine that was doing something else. METHODOLOGY already records an hour
    lost to a 96 GB download overlapping a batch. A resident 77.6 GiB model is
    the same mistake with no download to notice.

The check is advisory. It warns and never refuses: the operator may be running
two servers deliberately, and a benchmark harness that will not start because it
disapproves of the process table is worse than one that says what it sees.

Standalone:

    uv run python benchmarks/agent/preflight.py

`run.py` calls it before the first trial with the selected backends' ports, so
a stale server is named at the top of the log rather than inferred from the
numbers a week later.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import functools
import json
import logging
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import currency as _currency
from urllib.parse import urlparse

import memcap
import metal_equivalence
import opencode_config
import provenance
import staleness

# scripts/lib holds service_claim, the one test for a claim held by a systemd
# service (#1559). Appended, not inserted: nothing there may shadow a module
# of this directory.
_LIB = str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "lib")
if _LIB not in sys.path:
    sys.path.append(_LIB)
import service_claim

logger = logging.getLogger(__name__)

# Substrings identifying a process that serves a model. Matched against the
# command line, so `./build/bin/llama-server` and a bare `ollama serve` both
# land. Deliberately not the shim: it holds no weights and its memory is noise.
#
# An engine missing from this tuple is not merely uncounted, it is INVISIBLE:
# `parse_ps` never sees it, so it is neither stale nor unmatched, and its
# residency is absent from the headroom line. A stale one -- the leftover from
# a killed run, which is the whole reason this gate exists -- would then be
# undetectable while under-reporting headroom by the size of a model. Add an
# engine here the moment it can run on this machine, not the moment it earns a
# row. `mlx-serve` was added for #191 before its first measurement.
# `tensorfold-dsv41` and `tf-dsv41-m1` are the native TensorFold Zig ranks
# (#919): rank 0 serves, rank 1 follows on the other node (#680 finding 21).
# `tensorfold-native` is the stock release archive's binary, which
# `scripts/tensorfold_native_two_node.py` runs on both ranks (#1095, #1469).
# It was missing for a month: on 2026-11-22 it held 95,538 MiB while
# machine_state said "Currently on GPU: idle" (#1481).
# `flare` is NVIDIA Hyperflare's native server (`flare run`), one rank per node
# (#1459); a cargo build names it `flare-cli/target/release/flare`, the Debian
# package `/usr/bin/flare`. On 2026-11-27 both ranks held a GLM model while
# machine_state said "no model server is resident". An orbit rank runs the
# cached `flare-<24 hex>` binary. It is matched by exact name and the `run`
# subcommand (`flare_server`), never by substring: a
# substring counted `cloudflared`, a cargo `build-script-build` in a
# hyperflare-inference tree, a Python in a Hyperflare venv and `flare download`
# as servers (#1529 item 2).
# `acemusic` is the ACE Music service's Rust binary, `acemusic serve` (#1732).
# It held 25.8 GiB on the DGX head while machine_state said FREE. It is matched
# by exact name and subcommand, like `flare`: `acemusic run` is a client.
# `smalltide-cli` is SmallTide's one binary (#1790). Every subcommand counts
# as busy except a few light ones (`SMALLTIDE_LIGHT_COMMANDS`): `serve`, `run`,
# `load-test` and `vision-check` load the model, and the packs and benches hold
# the GPU or the disk. On 2026-12-21 `smalltide-cli serve` held Mistral 5 Nano
# on the DGX head while machine_state said FREE.
# `rexl3-serve` is REXL3's server (#1791), one rank per node in a two-Spark
# group: rank 0 serves HTTP, rank 1 follows on the worker and holds its half
# of the model. The release names the binary
# `rexl3-serve-<version>-<sha8>-linux-aarch64-sm121`. It is matched by name
# (`rexl3_server`): the modes that print and exit are not servers.
# `tesserax` is tesserax's command (#1792), matched by name
# (`tesserax_server`): it serves, fetches 62 GB of weights, or runs a task.
INFERENCE = (
    "llama-server",
    "ollama",
    "ds4-server",
    "mtplx",
    "mlx-serve",
    "sushi",
    "tensorfold-dsv41",
    "tf-dsv41-m1",
    "tensorfold-native",
    "flare",
    "acemusic",
    "smalltide-cli",
    "rexl3-serve",
    "tesserax",
)

#: The executable names of tesserax (#1792): `tesserax`, and `tessera`, the
#: link its installer adds beside it, or the release asset's own name,
#: `tesserax-linux-arm64`.
TESSERAX_EXECUTABLE = re.compile(r"tesserax?(-linux-(arm64|x64)|-darwin-arm64)?")

#: The tesserax arguments that, given alone, print and exit and hold no model
#: (`USAGE` and `views` in frontend/command/src/lib.rs at 76a511fe, #1792).
#: With anything else beside them, the process may still load a recipe.
TESSERAX_NON_SERVING_FLAGS = frozenset({"--version", "--cli-json", "-h", "--help"})


def tesserax_server(tokens: Sequence[str]) -> bool:
    """True if this argv is a tesserax that may hold a model or the disk (#1792).

    The executable's name must match `TESSERAX_EXECUTABLE` exactly, so a log
    tail or a `.part` download does not count. Every verb counts, `fetch`
    too: a fetch of the Qwen4 recipe moves 62 GB, which is bulk traffic that
    never overlaps a benchmark. Only one of `TESSERAX_NON_SERVING_FLAGS`,
    given as the sole argument, does not.
    """
    if not tokens or not TESSERAX_EXECUTABLE.fullmatch(
        pathlib.PurePath(tokens[0]).name
    ):
        return False
    return not (len(tokens) == 2 and tokens[1] in TESSERAX_NON_SERVING_FLAGS)


#: The `rexl3-serve` arguments after which it prints and exits, and holds no
#: model: `NON_SERVING_FLAGS` in crates/server/src/main.rs at 5b710c61 (#1791).
REXL3_NON_SERVING_FLAGS = frozenset(
    {
        "--version",
        "-V",
        "-h",
        "--help",
        "--print-fingerprints",
        "--print-crc32",
        "--capabilities",
        "--pack-layout",
        "--plan",
    }
)

#: The executable names of a REXL3 server (#1791): `rexl3-serve` as the
#: recipe's setup.sh installs it, or the release asset's own name,
#: `rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121`.
REXL3_EXECUTABLE = re.compile(
    r"rexl3-serve(-\d+\.\d+\.\d+-[0-9a-f]{8}-linux-\w+-sm\d+)?"
)


def rexl3_server(tokens: Sequence[str]) -> bool:
    """True if this argv is a `rexl3-serve` that may hold a model (#1791).

    The executable's name must match `REXL3_EXECUTABLE` exactly, so a log
    tail or a `.part` download does not count, and no argument may be one of
    `REXL3_NON_SERVING_FLAGS`. Both ranks of a group count: rank 1 serves no
    HTTP, but it holds its half of the weights.
    """
    if not tokens or not REXL3_EXECUTABLE.fullmatch(pathlib.PurePath(tokens[0]).name):
        return False
    return not any(arg in REXL3_NON_SERVING_FLAGS for arg in tokens[1:])


#: The `smalltide-cli` subcommands that hold no model and no GPU for long
#: (#1790): a GPU probe, a tensor listing, a profile writer, a kernel check.
#: Anything else counts as busy: `serve`, `run`, `load-test` and
#: `vision-check` load the model (crates/smalltide-cli/src/main.rs `main` at
#: 49959b5c), and a new subcommand is busy until someone looks at it.
SMALLTIDE_LIGHT_COMMANDS = frozenset(
    {"probe", "inspect", "auto-profile", "smoke-kernels", "help"}
)


def smalltide_split(tokens: Sequence[str]) -> tuple[str | None, list[str]]:
    """(env path, remaining argv) the way SmallTide splits its argv (#1790).

    Mirrors `extract_env_flag` (crates/smalltide-cli/src/lib.rs at 49959b5c):
    `--env`/`-e`/`--env=` name the env file, and the last one wins;
    `--overlay`/`--overlay=` take a value; the value after `-p`/`--prompt` is
    never a flag; nothing after `--` is read. With no env flag, `serve <path>`
    names the file, unless the path starts with `-`. `tokens[0]` is the
    program and stays first in the remaining argv.
    """
    env_path: str | None = None
    out = list(tokens[:1])
    it = iter(tokens[1:])
    after_dd = False
    for arg in it:
        if after_dd:
            out.append(arg)
        elif arg == "--":
            after_dd = True
            out.append(arg)
        elif arg in ("-p", "--prompt"):
            out.append(arg)
            if (value := next(it, None)) is not None:
                out.append(value)
        elif arg in ("--env", "-e"):
            env_path = next(it, None) or env_path
        elif arg.startswith("--env="):
            env_path = arg.removeprefix("--env=") or env_path
        elif arg == "--overlay":
            next(it, None)
        elif not arg.startswith("--overlay="):
            out.append(arg)
    if (
        env_path is None
        and out[1:2] == ["serve"]
        and len(out) > 2
        and not out[2].startswith("-")
    ):
        env_path = out.pop(2)
    return env_path, out


def smalltide_subcommand(tokens: Sequence[str]) -> str | None:
    """The subcommand of a `smalltide-cli` argv, or None if it is not one."""
    if not tokens or pathlib.PurePath(tokens[0]).name != "smalltide-cli":
        return None
    _, rest = smalltide_split(tokens)
    return rest[1] if len(rest) > 1 else None


def smalltide_server(tokens: Sequence[str]) -> bool:
    """True if this argv is a `smalltide-cli` that may hold a model (#1790).

    No subcommand, or an option in its place (`--help`), prints the usage.
    """
    sub = smalltide_subcommand(tokens)
    if sub is None or sub.startswith("-"):
        return False
    return sub not in SMALLTIDE_LIGHT_COMMANDS


#: The global options of flare's top-level CLI that take a value as the next
#: token, so the subcommand can follow them. `--config` is the only one
#: (flare-cli/src/cli.rs `struct Cli` at d4a30dc0); the other `global = true`
#: options belong to the `models` and `orbit` subcommands.
FLARE_GLOBAL_VALUE_OPTIONS = frozenset({"--config"})

#: The executable names of a Hyperflare server: `flare`, or the cached binary
#: that `flare orbit run --executable X` starts on a peer rank,
#: `flare-<24 hex>` (`binary_name_from_digest` in flare-cli/src/core_cache.rs
#: at d4a30dc0: the first 12 digest bytes). Such a rank holds the model.
FLARE_EXECUTABLE = re.compile(r"flare(-[0-9a-f]{24})?")


def flare_server(tokens: Sequence[str]) -> bool:
    """True if this argv is `flare run`, the Hyperflare server (#1529).

    The executable's name must match `FLARE_EXECUTABLE` exactly, and its
    subcommand must be `run`, after the global options.
    """
    if not tokens or not FLARE_EXECUTABLE.fullmatch(pathlib.PurePath(tokens[0]).name):
        return False
    rest = list(tokens[1:])
    while rest and rest[0].startswith("-"):
        option = rest.pop(0)
        if option in FLARE_GLOBAL_VALUE_OPTIONS and rest:
            rest.pop(0)
    return bool(rest) and rest[0] == "run"


def _marker_matches(marker: str, command: str) -> bool:
    """The executable carries `marker`, by substring; `flare` must be exactly
    `flare run` (#1529 item 2) and `acemusic` exactly `acemusic serve` (#1732).
    Those two CLIs do many jobs; only one subcommand of each serves."""
    tokens = command.split()
    if not tokens:
        return False
    if marker == "flare":
        return flare_server(tokens)
    if marker == "smalltide-cli":
        return smalltide_server(tokens)
    if marker == "rexl3-serve":
        return rexl3_server(tokens)
    if marker == "tesserax":
        return tesserax_server(tokens)
    if marker == "acemusic":
        # `serve` is the first argument: the only global option is `--version`
        # (src/crates/acemusic/src/args.rs at bcd16f84).
        return pathlib.PurePath(tokens[0]).name == marker and tokens[1:2] == ["serve"]
    return marker in tokens[0]


# Engines that run as a Python program. Their executable is `python3`, so the
# executable match above never saw them: vLLM, SGLang and TensorFold were all
# invisible to this gate, and a stale one holding 48 GiB read as 0 GiB with no
# refusal (code review, 2026-10-05). They are matched on the module after `-m`
# or the console script after the interpreter -- an exact name, never a
# substring, so `python3 scripts/stack_agent_ab.py --engine vllm` and
# `pytest test_vllm_spec.py` stay what they are. Only with the default
# `INFERENCE` markers: a caller asking for its own list gets only that list.
PYTHON_SERVERS = ("vllm", "sglang", "tensorfold")

#: ACE Music's Python processes (#1732): `python -m acemusic.engine`, and the
#: model workers `python -m acemusic.backend.<...>` that it starts. The workers
#: hold the memory, and they can outlive the service. The package also has
#: modules that hold no model themselves (`acemusic.profile` starts workers that
#: match here), so the package name is not enough.
ACEMUSIC_MODULE = re.compile(r"acemusic\.(engine|backend\..+)")

# The tool shim's script name. The shim is not an inference process, but it
# knows where the real server lives: its --upstream names the port that a
# shim-backed run depends on (#132).
SHIM_SCRIPT = "ds4_qwen_tool_shim.py"

# This repository's CI, checked at preflight so a red main is learned at the
# start of a session instead of seventeen hours later (#129). CI is the only
# observer of breakage that needs a host other than this machine -- the local
# suite stays green through it.
CI_REPO = "evanwtf/local-llm"
CI_BRANCH = "main"
# Conclusions that count as red. Everything without a verdict --
# in progress, cancelled -- is not evidence either way.
CI_RED = frozenset({"failure", "timed_out", "startup_failure"})
CI_NO_VERDICT = frozenset({None, "", "in_progress", "cancelled"})

# The stock Metal working set on this machine, measured with a Metal probe
# before #30's sysctl was applied. Used when no override is in force.
STOCK_CEILING_GIB = 107.52

# Kept as the name other code imports; it is now the *stock* value and the real
# ceiling is computed per run by `ceiling_gib`.
DEFAULT_CEILING_GIB = STOCK_CEILING_GIB

KIB_PER_GIB = 1048576

# Below this, an unexpected server is an idle daemon rather than loaded weights.
# Ollama in particular runs persistently at a couple of GiB with nothing
# resident, and it is usually up on purpose. Warning about it on every run would
# make the warning routine, and a routine warning is one nobody reads. Anything
# holding this much has a model in memory and is worth a sentence.
SIGNIFICANT_GIB = 8.0


@dataclasses.dataclass(frozen=True)
class Proc:
    pid: int
    rss_gib: float
    command: str
    port: int | None = None
    age_s: int | None = None
    #: GPU memory from `nvidia-smi --query-compute-apps`. On GB10 unified
    #: memory a container's CUDA allocations do not show in RSS: a Docker
    #: llama-server held 19,440 MiB here while `ps` said 0.92 GiB (#935).
    gpu_gib: float = 0.0
    #: The engine for a Python-hosted server (`PYTHON_SERVERS`), whose
    #: executable is only `python3`; None for every other process.
    engine: str | None = None

    @property
    def resident_gib(self) -> float:
        """What the process holds: the larger of RSS and GPU memory."""
        return max(self.rss_gib, self.gpu_gib)

    @property
    def short(self) -> str:
        if self.engine is not None:
            return self.engine
        return self.command.split()[0].rsplit("/", 1)[-1]

    @property
    def age(self) -> str:
        return human_age(self.age_s)


def parse_etime(text: str) -> int | None:
    """`ps` ELAPSED into seconds. Shapes: `mm:ss`, `hh:mm:ss`, `dd-hh:mm:ss`.

    Returns None rather than guessing, so an unreadable field reads as
    "unknown" instead of "zero seconds" -- a brand-new server and an
    unparseable one must not look alike.
    """
    text = text.strip()
    days = 0
    if "-" in text:
        head, _, text = text.partition("-")
        if not head.isdigit():
            return None
        days = int(head)
    parts = text.split(":")
    if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        return None
    values = [int(p) for p in parts]
    if len(values) == 2:
        values = [0, *values]
    hours, minutes, seconds = values
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def human_age(seconds: int | None) -> str:
    """Two units at most. `4h13m` is readable; `15177s` is not."""
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        return f"{seconds // 3600}h{seconds % 3600 // 60}m"
    return f"{seconds // 86400}d{seconds % 86400 // 3600}h"


def _first_match(text: str, prefix: str) -> str | None:
    """The value after the first line beginning with `prefix`."""
    for line in text.splitlines():
        if line.strip().startswith(prefix):
            return line.split(":", 1)[1].strip() if ":" in line else None
    return None


def total_memory_gib() -> float | None:
    """Physical RAM, portably. None when it cannot be read.

    macOS reports bytes from a sysctl; Linux reports kB in /proc/meminfo. Both
    are cheap enough to read on every run, which is the point: the machine is a
    variable and it has to be on the row, not in a README.
    """
    if sys.platform == "darwin":
        raw = _capture(["sysctl", "-n", "hw.memsize"]).strip()
        try:
            return round(int(raw) / 1024**3, 1)
        except ValueError:
            return None
    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.exists():
        kb = _first_match(meminfo.read_text(), "MemTotal")
        if kb:
            try:
                return round(int(kb.split()[0]) / 1024**2, 1)
            except (ValueError, IndexError):
                return None
    return None


def cpu_model() -> str | None:
    """The CPU's own name for itself."""
    if sys.platform == "darwin":
        return _capture(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or None
    cpuinfo = pathlib.Path("/proc/cpuinfo")
    if cpuinfo.exists():
        return _first_match(cpuinfo.read_text(), "model name")
    return None


def gpu_description() -> str | None:
    """What will actually run the model.

    On Apple Silicon the GPU is the SoC, so the chip name is the honest answer
    and `cpu_model()` already has it. On a discrete-GPU box the VRAM is the
    binding constraint and it is nothing like the system RAM -- 12 GiB against
    30 GiB on the machine that motivated this -- so reporting only RAM would
    describe the wrong limit.
    """
    if sys.platform == "darwin":
        return cpu_model()
    try:
        raw = _capture(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ]
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return raw.splitlines()[0].strip() if raw else None


def client_image() -> str | None:
    """The pinned client image this is running in, or None on bare metal.

    Without this the container is invisible to every grouping in the repo
    (#611). `confinement` still reads "bwrap" inside the image -- correctly,
    because bwrap is still what confines the agent -- and arch, cpu and
    memory are the host's, so a containerised row and a bare-metal row from
    the same box carry an identical client identity and pool into one median.
    That is the hazard `results.client_identity` exists to prevent, one level
    deeper than #608 looked.

    The image sets these; nothing else does.
    """
    if not os.environ.get("LOCAL_LLM_CLIENT_IMAGE"):
        return None
    parts = [
        f"opencode={os.environ.get('LOCAL_LLM_PINNED_OPENCODE', '?')}",
        f"uv={os.environ.get('LOCAL_LLM_PINNED_UV', '?')}",
        f"python={os.environ.get('LOCAL_LLM_PINNED_PYTHON', '?')}",
    ]
    # #968: only the images that carry their own ripgrep declare it, and in
    # the ones before, OpenCode's grep and glob failed on every call. So the
    # pin splits a row's client identity at the fix, and rows from before it
    # cannot pool with rows after it on the same OpenCode version.
    if ripgrep := os.environ.get("LOCAL_LLM_PINNED_RIPGREP"):
        parts.append(f"ripgrep={ripgrep}")
    return " ".join(parts)


def client_mem_cap_gib() -> float | None:
    """The per-trial client memory cap in effect, or None when disabled.

    The cap kills a trial whose client process tree exceeds it, so it decides
    which tasks can finish at all -- `mbox-scan` peaks at 17.1 GiB on the
    desktop and is excluded under 16 and completes under 24. It was never
    stamped, so a row could not say which cap produced it and two arms taken
    at different caps pooled into one median looking identical (#477).

    Computed by `memcap.default_client_cap_gib`, the same function `run` uses,
    rather than imported from `run`, which imports this module: an explicit
    env override, else off inside a memory-limited container (the kernel
    enforces the limit, #680), else 24 GiB.
    """
    try:
        cap = memcap.default_client_cap_gib()
    except ValueError:
        return None
    return cap or None


def machine_facts() -> dict[str, object]:
    """Interrogate the machine on every run, rather than assuming last time's.

    Every field here was previously either hardcoded, macOS-only, or absent.
    `machine` came from a Darwin sysctl and was simply missing on Linux; the
    Metal ceiling was invented off Darwin (#81). A benchmark whose rows cannot
    say what hardware produced them cannot be compared across machines -- and
    #20 adds a second machine deliberately, so this stops being hypothetical.
    """
    facts: dict[str, object] = {
        "arch": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "memory_gib": total_memory_gib(),
        "gpu": gpu_description(),
        "confinement": confinement(),
    }
    image = client_image()
    if image:
        facts["client_image"] = image
    cap = client_mem_cap_gib()
    if cap is not None:
        facts["client_mem_cap_gib"] = cap
    ceiling, raised = metal_ceiling()
    if ceiling is not None:
        facts["metal_ceiling_gib"] = ceiling
        facts["metal_ceiling_raised"] = raised
    return {k: v for k, v in facts.items() if v is not None}


def has_metal() -> bool:
    """Whether a Metal ceiling is a meaningful thing to report here."""
    return sys.platform == "darwin"


def confinement() -> str:
    """What actually confined the agent, for the row to record.

    `workspace_escapes` and `source_repo_intact` are what make a pass mean
    something, and `sandbox-exec` is macOS-only. Without this, a Linux row and
    a macOS row look identical in results.jsonl while carrying different
    guarantees (#81).
    """
    if sys.platform == "darwin":
        return "sandbox-exec"
    # Linux trials run under bwrap whenever it can create its namespaces
    # (#476, #477); run.py falls back to unconfined only when it cannot (#516).
    # This said "none" on every Linux row header until 2026-09-19, while every
    # trial since 2026-09-17 was in fact confined.
    return "bwrap" if BWRAP.exists() and _bwrap_ok() else "none"


BWRAP = pathlib.Path("/usr/bin/bwrap")


def bwrap_probe(binary: pathlib.Path) -> bool:
    """Whether `binary` can create the namespaces a trial needs.

    Existing is not enough. On a host where unprivileged user namespaces are
    restricted (Ubuntu 24.04's `kernel.apparmor_restrict_unprivileged_userns`),
    bwrap exits with "setting up uid map: Permission denied" before it runs the
    child. So probe with the same namespace flags `run.bwrap_argv` uses.
    """
    try:
        probe = subprocess.run(
            [
                str(binary),
                "--dev-bind",
                "/",
                "/",
                "--unshare-pid",
                "--tmpfs",
                "/tmp",
                "--",
                "true",
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


@functools.cache
def _bwrap_ok() -> bool:
    return bwrap_probe(BWRAP)


def parse_wired_limit(text: str) -> float | None:
    """GiB from `sysctl iogpu.wired_limit_mb`, or None when no override is set.

    The sysctl reports the override in MB and **0 when there is none** -- which
    means "device default", not "no memory". Returning 0.0 GiB would be a lie
    that reads as a machine with no GPU budget at all.
    """
    if not text or ":" not in text:
        return None
    try:
        mb = int(text.split(":", 1)[1].strip())
    except ValueError:
        return None
    return mb / 1024 if mb > 0 else None


def ceiling_gib(text: str) -> float:
    """The Metal ceiling actually in force: the override, or the stock value."""
    got = parse_wired_limit(text)
    return got if got is not None else STOCK_CEILING_GIB


def parse_compute_apps(text: str) -> dict[int, float]:
    """Read `nvidia-smi --query-compute-apps=pid,process_name,used_memory
    --format=csv,noheader` into GPU GiB per pid.

    A row whose memory reads `[N/A]`, or any row that does not parse, is
    skipped rather than guessed (#935).
    """
    gpu: dict[int, float] = {}
    for line in text.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 3 or not fields[2].endswith(" MiB"):
            continue
        try:
            gpu[int(fields[0])] = int(fields[2].removesuffix(" MiB")) / 1024
        except ValueError:
            continue
    return gpu


def gpu_memory_by_pid() -> dict[int, float]:
    """GPU GiB per pid on this host; empty where there is no nvidia-smi."""
    try:
        return parse_compute_apps(
            _capture(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader",
                ]
            )
        )
    except (OSError, subprocess.SubprocessError):
        return {}


def _is_python(executable: str) -> bool:
    """`python`, `python3`, `python3.13`, or macOS's framework `Python`."""
    name = executable.lower()
    return name == "python" or (
        name.startswith("python") and name[6:].replace(".", "").isdigit()
    )


def python_server(command: str) -> str | None:
    """The `PYTHON_SERVERS` engine (or ACE Music) this command runs, else None.

    `python3 -m vllm.entrypoints.openai.api_server` is vLLM by its module;
    `/usr/bin/python3 /usr/local/bin/tensorfold serve` is TensorFold by its
    console script, which is how a shebang script appears in `ps`. A bare
    `vllm serve` is matched by its executable. `-c` code is never a server.
    """
    tokens = command.split()
    if not tokens:
        return None
    executable = pathlib.PurePath(tokens[0]).name
    if executable in PYTHON_SERVERS:
        return executable
    if not _is_python(executable):
        return None
    rest = tokens[1:]
    # Interpreter options come before the module or script. -X and -W take a
    # value as the next token.
    while rest and rest[0].startswith("-") and rest[0] != "-m":
        if rest[0] == "-c":
            return None
        rest = rest[2:] if rest[0] in ("-X", "-W") else rest[1:]
    if not rest:
        return None
    if rest[0] == "-m":
        module = rest[1] if len(rest) > 1 else ""
        if ACEMUSIC_MODULE.fullmatch(module):
            return "acemusic"
        target = module.split(".")[0]
    else:
        target = pathlib.PurePath(rest[0]).name
    return target if target in PYTHON_SERVERS else None


def parse_ps(text: str, markers: Sequence[str] = INFERENCE) -> list[Proc]:
    """Read `ps -eo pid,rss,etime,command`, keeping processes matching `markers`.

    `markers` defaults to the model servers (`INFERENCE`), which is every
    existing caller. `machine_state` passes its own list to find bare benchmark
    binaries that hold the GPU under no lock (#277); the parsing -- and, more
    importantly, the executable-not-argv match below -- is identical, so it is
    shared rather than copied and left to drift.

    The command column contains spaces, so the split is bounded at 3. RSS is
    KiB on macOS; ELAPSED is wall time since the process started (#145).

    A three-column listing is **refused, not parsed**. Splitting it four ways
    would put the binary in the elapsed field and truncate the command, and the
    check would go on passing while reporting the wrong thing -- the vacuous
    pass this module exists to prevent.
    """
    lines = text.splitlines()
    if lines and "ELAPSED" not in lines[0].upper():
        raise ValueError(
            f"ps header has no ELAPSED column, so this is not "
            f"`ps -eo pid,rss,etime,command`: {lines[0]!r}"
        )
    # Python-hosted engines only for the default census: `machine_state`'s
    # bench list and `samplers` ask for their own names and nothing else.
    python_hosted = tuple(markers) == INFERENCE
    procs = []
    for line in lines[1:]:  # skip the header
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, rss, etime, command = parts
        # Match the executable, not the whole command line. A shell running a
        # script that merely mentions llama-server has the marker in its
        # arguments, and matching those made this tool report the shell that
        # invoked it. That is the same self-match NEXT.md records for
        # `pgrep -f run.py`, and it is worth not rediscovering twice.
        engine = python_server(command) if python_hosted else None
        if engine is None and not any(_marker_matches(m, command) for m in markers):
            continue
        try:
            procs.append(
                Proc(
                    int(pid),
                    int(rss) / KIB_PER_GIB,
                    command.strip(),
                    age_s=parse_etime(etime),
                    engine=engine,
                )
            )
        except ValueError:
            continue
    return procs


#: Background samplers that are known, deliberate, and small (#214).
#:
#: monitord ran at 1 Hz inside every measurement for 20 hours on 2026-09-06
#: and nothing declared it: it holds 5 MB, so the server check above never saw
#: it. A sampler here is not refused. It is named on the row's `env.samplers`,
#: so a later reader can split runs that had one from runs that did not.
SAMPLERS = ("monitord",)
#: Containerized background samplers matched by running Docker container name
#: (#1530). sparkDash runs as `node server/index.js` inside the `sparkDash`
#: container as root, so its `/proc/<pid>/cwd` is unreadable to a non-root user
#: and executable-basename matching on `node` would be too broad.
SAMPLER_CONTAINERS = ("sparkDash",)
_SPARKDASH_ENTRY = "server/index.js"
_SPARKDASH_CWD = "/app"


def _is_sparkdash_node(command: str) -> bool:
    """True for `node ... server/index.js` (sparkDash's server process, #1530)."""
    parts = command.split()
    if len(parts) < 2:
        return False
    if pathlib.PurePath(parts[0]).name != "node":
        return False
    return _SPARKDASH_ENTRY in parts[1:]


def _proc_cwd(pid: int) -> str | None:
    """The working directory of `pid` on Linux, or None when unreadable."""
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return None


def docker_sampler_containers(
    capture: Callable[[list[str]], str] | None = None,
) -> list[tuple[str, int]]:
    """Running Docker containers that match `SAMPLER_CONTAINERS`, as `(name, pid)`.

    Degrades to an empty list when Docker is absent, unreachable, or times out:
    a sampler census must never fail on a machine without Docker (macOS, CI).
    """
    run_cmd = _capture if capture is None else capture
    canonical = {name.lower(): name for name in SAMPLER_CONTAINERS}
    try:
        names = run_cmd(["docker", "ps", "--format", "{{.Names}}"])
    except (OSError, subprocess.TimeoutExpired):
        return []
    found: list[tuple[str, int]] = []
    for raw in names.splitlines():
        name = raw.strip()
        if not name or name.lower() not in canonical:
            continue
        pid = 0
        try:
            pid_text = run_cmd(["docker", "inspect", "-f", "{{.State.Pid}}", name])
            pid = int(pid_text.strip())
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pid = 0
        found.append((canonical[name.lower()], pid))
    return found


def samplers(
    ps_text: str,
    containers: Sequence[tuple[str, int]] = (),
    cwd_of: Callable[[int], str | None] | None = None,
) -> list[str]:
    """The known samplers running now, as `name (pid N)`, from `ps -eo ...`.

    The match is on the executable, as in `parse_ps`: a shell that only
    mentions a sampler in its arguments is not one. Containerized samplers
    (`SAMPLER_CONTAINERS`, #1530) come from `containers`; when `sparkDash` is
    not already matched by container name, a `node ... server/index.js` line
    whose `cwd_of(pid)` is `/app` also counts.
    """
    found: list[str] = []
    seen_names: set[str] = set()
    for proc in parse_ps(ps_text, markers=SAMPLERS):
        binary = pathlib.PurePath(proc.command.split()[0]).name
        if binary in SAMPLERS:
            found.append(f"{binary} (pid {proc.pid})")
            seen_names.add(binary.lower())
    canonical = {name.lower(): name for name in SAMPLER_CONTAINERS}
    for raw_name, pid in containers:
        key = raw_name.strip().lower()
        if key not in canonical or key in seen_names:
            continue
        label = canonical[key]
        found.append(f"{label} (pid {pid})" if pid > 0 else label)
        seen_names.add(key)
    if "sparkdash" not in seen_names and cwd_of is not None:
        for line in ps_text.splitlines()[1:]:
            parts = line.split(None, 3)
            if len(parts) < 4:
                continue
            pid_s, _rss, _etime, command = parts
            if not _is_sparkdash_node(command):
                continue
            try:
                pid = int(pid_s)
            except ValueError:
                continue
            if cwd_of(pid) == _SPARKDASH_CWD:
                found.append(f"sparkDash (pid {pid})")
                seen_names.add("sparkdash")
                break
    return found


def detect_samplers(ps_text: str | None = None) -> list[str]:
    """Live background samplers on this machine, combining `ps` and Docker (#1530)."""
    text = (
        _capture(["ps", "-eo", "pid,rss,etime,command"]) if ps_text is None else ps_text
    )
    if not text:
        return []
    return samplers(text, containers=docker_sampler_containers(), cwd_of=_proc_cwd)


def parse_lsof(text: str) -> dict[int, int]:
    """Read `lsof -nP -iTCP -sTCP:LISTEN` into {port: pid}.

    The NAME column is `127.0.0.1:8030` or `*:49152`, so the port is what
    follows the last colon either way.
    """
    ports: dict[int, int] = {}
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2 or "(LISTEN)" not in line:
            continue
        for field in parts:
            if ":" not in field:
                continue
            try:
                port = int(field.rsplit(":", 1)[1])
                pid = int(parts[1])
            except ValueError:
                continue
            ports[port] = pid
            break
    return ports


def backend_ports(backends: dict[str, dict[str, Any]]) -> set[int]:
    """Every port the selected backends legitimately occupy.

    Includes `props_url` and `models_url`: a backend behind the Claude Code
    shim names the real server there, and both ends of that pair are ours
    (#78 -- `models_url` is `props_url`'s /v1/models twin).
    """
    ports = set()
    for backend in backends.values():
        for key in ("base_url", "props_url", "models_url"):
            url = backend.get(key)
            if not url:
                continue
            parsed = urlparse(url)
            if parsed.port:
                ports.add(parsed.port)
    return ports


def _argv_value(command: str, flag: str) -> str | None:
    """The value of `flag` in a command line: after it, or joined by `=`.

    Neither `--port 8101` nor `--upstream=http://…` is privileged, so both
    spellings parse. None when the flag is absent -- which is also the guard
    against the self-match trap: a line that merely mentions the shim script
    without both flags parses to nothing and shields nothing.
    """
    tokens = command.split()
    for i, token in enumerate(tokens):
        if token == flag:
            return tokens[i + 1] if i + 1 < len(tokens) else None
        if token.startswith(flag + "="):
            return token[len(flag) + 1 :]
    return None


def _argv_port(command: str) -> int | None:
    """The `--port` a command line names, or None."""
    value = _argv_value(command, "--port")
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def shim_upstream_ports(ps_text: str, selected_ports: set[int]) -> set[int]:
    """Ports held by the upstream of a selected backend's shim.

    A backend behind the tool shim names only the shim in `base_url`, so
    `backend_ports()` expects :8101 -- while the model lives in the ds4-server
    upstream on :8000, holding real memory. Warning about that server is right
    about the ports and wrong about the conclusion: stopping it would kill the
    run's only backend (#132). The running argv is the one place both ports are
    named truthfully, so the association is read from it and cannot drift from
    `tasks.toml`.

    Only a shim whose own --port is selected is honored: a shim left over
    from a different run must not shield its upstream.
    """
    ports: set[int] = set()
    for line in ps_text.splitlines():
        if SHIM_SCRIPT not in line:
            continue
        shim_port = _argv_value(line, "--port")
        upstream = _argv_value(line, "--upstream")
        if shim_port is None or upstream is None:
            continue
        try:
            if int(shim_port) not in selected_ports:
                continue
            parsed = urlparse(upstream)
        except ValueError:
            continue
        if parsed.port:
            ports.add(parsed.port)
    return ports


@dataclasses.dataclass(frozen=True)
class Report:
    stale: list[Proc]
    unmatched: list[Proc]
    total_gib: float
    headroom_gib: float

    def warnings(self) -> list[str]:
        out = []
        for p in self.stale:
            out.append(
                f"{p.short} (pid {p.pid}) is listening on :{p.port} and holding "
                f"{p.resident_gib:.1f} GiB after {p.age}, but no selected backend uses "
                f"that port. Stop it, or this batch measures a contended machine."
            )
        for p in self.unmatched:
            out.append(
                f"{p.short} (pid {p.pid}) is holding {p.resident_gib:.1f} GiB after "
                f"{p.age} and is not listening yet -- still loading, or wedged."
            )
        return out


def _owner(
    pid: int, known: Mapping[int, Proc], parent_of: Callable[[int], int | None] | None
) -> int | None:
    """`pid` or its nearest ancestor among the known servers, else None.

    A worker that renamed itself (`VLLM::EngineCore`, `ray::...`) matches no
    executable or module name, but it descends from the server that does
    (#953). The walk stops at init, at an unreadable parent, and at a loop.
    """
    seen: set[int] = set()
    while pid not in known:
        if parent_of is None or pid in seen or pid <= 1:
            return None
        seen.add(pid)
        parent = parent_of(pid)
        if parent is None:
            return None
        pid = parent
    return pid


def parent_pid(pid: int) -> int | None:
    """The parent of `pid` from /proc, or None where /proc cannot say."""
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The command name sits in parentheses and may contain spaces or ")";
    # the fields after the last ")" are state, then ppid.
    fields = stat[stat.rfind(")") + 1 :].split()
    try:
        return int(fields[1])
    except (IndexError, ValueError):
        return None


def check(
    ps_text: str,
    lsof_text: str,
    expected_ports: set[int] | None,
    ceiling_gib: float = DEFAULT_CEILING_GIB,
    *,
    gpu: Mapping[int, float] | None = None,
    parent_of: Callable[[int], int | None] | None = None,
) -> Report:
    """Compare what is running against what this run expects to use.

    `expected_ports=None` means "no run is being planned" -- the standalone
    case, where the tool is being asked what is up rather than whether it
    conflicts. Nothing is stale then, because nothing was selected. Passing an
    empty set instead would mark every running server stale and warn on a
    perfectly healthy machine, which is how a warning becomes noise.
    """
    listeners = parse_lsof(lsof_text)
    if expected_ports is not None:
        # A backend behind the tool shim names only the shim's port in its
        # spec; the shim's argv names the real server behind it. Both are
        # expected, or the run's only backend gets called stale (#132).
        expected_ports = expected_ports | shim_upstream_ports(ps_text, expected_ports)
    by_pid = {pid: port for port, pid in listeners.items()}
    stale, unmatched, total = [], [], 0.0
    # #953: memory held on the GPU counts, and goes to the server it belongs
    # to. On GB10 unified memory a server's weights are CUDA allocations that
    # RSS does not show, and a renamed worker holds them for its engine. A GPU
    # holder that descends from no known server is counted on its own.
    known = {p.pid: p for p in parse_ps(ps_text)}
    # #565: a server that descends from another is part of it. Ollama serves
    # each model through a bundled `llama-server`, a child of `ollama serve` on
    # a random port; matched by name it read as a stray llama.cpp server and
    # refused the next Ollama arm. Folded into Ollama, it is Ollama's model:
    # expected for an Ollama run, stale for any other.
    if parent_of is not None:
        for pid in sorted(known):
            parent = parent_of(pid)
            owner = _owner(parent, known, parent_of) if parent else None
            seen = {pid}
            while owner is not None and owner not in seen and owner in known:
                seen.add(owner)
                grand = parent_of(owner)
                up = _owner(grand, known, parent_of) if grand else None
                if up is None:
                    break
                owner = up
            if owner is None or owner == pid or owner not in known:
                continue
            child, root = known.pop(pid), known[owner]
            known[owner] = dataclasses.replace(
                root,
                rss_gib=root.rss_gib + child.rss_gib,
                gpu_gib=root.gpu_gib + child.gpu_gib,
            )
    orphans: list[Proc] = []
    for pid, gib in (gpu or {}).items():
        owner = _owner(pid, known, parent_of)
        if owner is None:
            orphans.append(Proc(pid, 0.0, f"pid {pid} (GPU memory only)", gpu_gib=gib))
        else:
            held = known[owner]
            known[owner] = dataclasses.replace(held, gpu_gib=held.gpu_gib + gib)
    for proc in [*known.values(), *orphans]:
        total += proc.resident_gib
        port = by_pid.get(proc.pid)
        if port is None and proc.engine is not None:
            # A Python-hosted engine runs in a root container here, and `lsof`
            # as the benchmark user sees no listener for it. Its own `--port`
            # is then the truthful answer: without it, the run's own TensorFold
            # on :8888 would read as "not listening" and refuse the run.
            port = _argv_port(proc.command)
        if port is None:
            # A server still loading holds real memory; a process holding
            # nothing is not worth a sentence either way.
            if proc.resident_gib >= SIGNIFICANT_GIB:
                unmatched.append(proc)
        elif (
            expected_ports is not None
            and port not in expected_ports
            and proc.resident_gib >= SIGNIFICANT_GIB
        ):
            stale.append(dataclasses.replace(proc, port=port))
    return Report(stale, unmatched, total, ceiling_gib - total)


def engines_a_run_would_need(
    backends: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    """Which distinct server each selected backend talks to, by name.

    Keyed by `host:port` of the thing that actually holds the weights --
    `engine_url` when the backend sits behind a shim, `base_url` otherwise
    (#211). Two backends on one key share a server and can be interleaved;
    two backends on two keys cannot, because both servers would have to be
    resident at once.
    """
    out: dict[str, list[str]] = {}
    for name, backend in backends.items():
        url = backend.get("engine_url") or backend.get("base_url") or ""
        parsed = urlparse(url)
        key = f"{parsed.hostname}:{parsed.port}" if parsed.port else url or "?"
        out.setdefault(key, []).append(name)
    return out


def refuse_unless_empty(
    report: Report, backends: dict[str, dict[str, Any]] | None
) -> str | None:
    """Refuse a measurement run unless the machine is empty but for its own model.

    **A model test runs at empty.** Every number this benchmark publishes is a
    wall-clock time on a machine with 128 GiB and a 112 GiB Metal ceiling, and
    a second loaded model does not degrade that gracefully -- it evicts, swaps,
    and moves the number being measured without appearing in any column of the
    row. There is no "mostly empty": either the model under test has the
    machine or the measurement is of something else.

    Two ways a run can violate that, and the second is the one that caught us
    on 2026-09-07:

    1. **Something else is already resident.** `report.stale` and
       `report.unmatched` already find these -- a server on a port no selected
       backend uses, or one holding memory and not listening yet.

    2. **The run's own plan needs two servers at once.** A `run.py` invocation
       naming two backends on two different engines has to hold both models
       resident for its whole length, because it alternates between them per
       task. This is invisible to check (1): both ports are *expected*, so
       neither server is stale. On 2026-09-07 a qwen38fnds4kimat-against-Ollama
       run was started this way with 14.6 GiB of headroom and a 29 GiB second
       model, and preflight reported the headroom without objecting to the
       plan that was about to exceed it.

    Two engines is not a harder version of one engine. It is a different
    experiment -- run them as sequential sweeps with a server swap between,
    which is what `scripts/stack_agent_ab.py` does.
    """
    foreign = report.stale + report.unmatched
    if foreign:
        lines = "; ".join(
            f"{p.short} (pid {p.pid}) holding {p.resident_gib:.1f} GiB" for p in foreign
        )
        # #565: Ollama keeps a model resident for its keep-alive after a run;
        # stopping the daemon is not the fix, unloading the model is.
        ollama = (
            " For Ollama, `ollama ps` names the resident model and "
            "`ollama stop <model>` unloads it."
            if any(p.short == "ollama" for p in foreign)
            else ""
        )
        return (
            f"REFUSING: the machine is not empty -- {lines}. A model test runs "
            "with only its own model resident; a second one evicts and swaps "
            "without appearing in any column of the row. Stop it and re-run."
            f"{ollama}"
        )
    if backends and len(backends) > 1:
        engines = engines_a_run_would_need(backends)
        if len(engines) > 1:
            plan = "; ".join(
                f"{key} <- {', '.join(sorted(names))}"
                for key, names in sorted(engines.items())
            )
            return (
                f"REFUSING: these backends span {len(engines)} engines and one "
                f"run would hold every one of them resident at once -- {plan}. "
                "Run them as sequential sweeps with a server swap between "
                "(scripts/stack_agent_ab.py), not as one interleaved batch."
            )
    return None


def _capture(argv: list[str]) -> str:
    got = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        timeout=30,
    )
    return got.stdout


def metal_ceiling() -> tuple[float | None, bool]:
    """(ceiling in GiB, whether an override is in force) for this machine now.

    This is the machine fact that silently decides whether a large model loads,
    and it was **not persisted until 2026-09-01**, when
    scripts/install-metal-ceiling.sh made it survive a reboot (#30). It
    explained an entire
    disagreement with upstream: ds4 plans a 108.01 GiB working set that fits
    under a raised 112 GiB ceiling and fails under the 107.52 GiB default, so
    the same binary and model "reproduced" for one machine and not another
    (antirez/ds4#890). Neither side checked it, because nothing reported it.
    """
    if not has_metal():
        # #81: on Linux the sysctl is absent, the fallback returned the macOS
        # 128 GiB-host default, and preflight printed "107.5 GiB headroom under
        # a 107.52 GiB Metal ceiling (stock)" on a 30 GiB box with no GPU
        # budget of that kind at all. A fabricated number is worse than an
        # absent one: it is the confident kind of wrong, on the machine fact
        # this project treats as load-bearing.
        return (None, False)
    raw = _capture(["sysctl", "iogpu.wired_limit_mb"])
    override = parse_wired_limit(raw)
    return (
        override if override is not None else STOCK_CEILING_GIB,
        override is not None,
    )


TENSOR_LINE = "has tensor"


def parse_metal_tensor(text: str) -> bool | None:
    """Whether llama.cpp's Metal backend has the tensor API on. None if unknown.

    On an M5 this decides whether prefill uses the Neural Accelerators or falls
    back to general-purpose shader ALUs. ggml-org/llama.cpp#27461 shipped a
    build where the probe failed on **every** M5: the tensor API compiled
    against a Metal language version that did not expose its headers, so
    `has_tensor` was cleared during device init and prefill quietly ran on the
    wrong units. The only symptom is one warning line and then normal output.

    We build with GGML_METAL_EMBED_LIBRARY=ON, which is why we are unaffected --
    and that is a build flag, not a law. #27461 also added a guard that clears
    `has_tensor` when the library comes from a pre-compiled metallib, so a
    future change to how we build could switch the M5's matmul units off with no
    error and no failing test. This is the check that would say so.
    """
    for line in text.splitlines():
        if TENSOR_LINE in line and "=" in line:
            return line.rsplit("=", 1)[1].strip() == "true"
    return None


def metal_tensor_api(llamacpp_root: pathlib.Path | None = None) -> bool | None:
    """Ask the local llama.cpp build whether the tensor API is live.

    `--list-devices` is the cheapest binary that initializes the Metal device;
    `--version` does not, so it reports nothing useful here.
    """
    root = (
        llamacpp_root
        or pathlib.Path(os.environ.get("LLAMACPP_ROOT", "~/git/llama.cpp")).expanduser()
    )
    for build in ("build2", "build"):
        binary = root / build / "bin" / "llama-bench"
        if binary.exists():
            try:
                # ggml logs device init to stderr, not stdout, so _capture()
                # alone reads an empty string and reports "unknown" for a
                # perfectly healthy build. Merge the streams.
                got = subprocess.run(
                    [str(binary), "--list-devices"],
                    capture_output=True,
                    text=True,
                    check=False,
                    stdin=subprocess.DEVNULL,
                    timeout=60,
                )
                return parse_metal_tensor(got.stdout + got.stderr)
            except (OSError, subprocess.SubprocessError):
                return None
    return None


def inspect(backends: dict[str, dict[str, Any]] | None = None) -> Report:
    """Run the check against this machine right now.

    `backends=None` reports without judging: see `check`.
    """
    return check(
        _capture(["ps", "-eo", "pid,rss,etime,command"]),
        _capture(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"]),
        None if backends is None else backend_ports(backends),
        ceiling_gib=metal_ceiling()[0] or DEFAULT_CEILING_GIB,
        gpu=gpu_memory_by_pid(),
        parent_of=parent_pid,
    )


def log_report(report: Report) -> None:
    """Say what was found, at a level matching how much it matters."""
    ceiling, raised = metal_ceiling()
    if ceiling is None:
        logger.info(
            "preflight: %.1f GiB held by model servers; no Metal ceiling on "
            "this platform (confinement: %s)",
            report.total_gib,
            confinement(),
        )
    else:
        logger.info(
            "preflight: %.1f GiB held by model servers, %.1f GiB headroom "
            "under a %.2f GiB Metal ceiling%s",
            report.total_gib,
            ceiling - report.total_gib,
            ceiling,
            " (RAISED by sysctl, persisted by scripts/install-metal-ceiling.sh)"
            if raised
            else " (stock)",
        )
    for warning in report.warnings():
        logger.warning("preflight: %s", warning)

    # #78. On an M5 this decides whether prefill uses the Neural Accelerators.
    # Reported every run because the failure mode is silence: llama.cpp#27461
    # shipped with the probe broken on every M5 and the only symptom was one
    # warning line during device init.
    tensor = metal_tensor_api()
    if tensor is False:
        logger.warning(
            "preflight: llama.cpp reports 'has tensor = false' -- prefill will "
            "run on general-purpose ALUs, not the M5 Neural Accelerators. "
            "Check GGML_METAL_EMBED_LIBRARY (llama.cpp#27461)"
        )
    elif tensor is None:
        logger.debug("preflight: could not read the Metal tensor API state")
    else:
        logger.info("preflight: llama.cpp Metal tensor API is on")

    report_ds4_equivalence()


def ds4_equivalence_state(
    tree: pathlib.Path | None = None, model: pathlib.Path | None = None
) -> tuple[str, dict[str, Any]]:
    """Has ds4's fast Metal route been checked against the reference kernels?

    Returns (state, summary). State is "pass", "fail", "stale" or "absent".

    #149: the route flips tokens on long prompts, on M5 it enables itself, and
    all four ds4 arms ran it -- while `ds4_test --metal-tensor-equivalence`,
    which answers exactly this, had never been run by anything. `metal_tensor_api`
    above logs whether llama.cpp's tensor API is on; **that is a different
    engine and a different question**, and having one line about tensors in the
    log is part of why nobody noticed the other was missing.
    """
    tree = tree or pathlib.Path(
        os.environ.get("DS4_TREE", pathlib.Path.home() / "git" / "ds4-metal")
    )
    model = model or pathlib.Path(
        os.environ.get(
            "DS4_TEST_MODEL", pathlib.Path.home() / "git" / "ds4" / "ds4flash.gguf"
        )
    )
    fp = metal_equivalence.fingerprint(pathlib.Path(tree) / "ds4_test", model)
    state = metal_equivalence.cached_verdict(metal_equivalence.DEFAULT_CACHE, fp)
    entry = metal_equivalence.cached_entry(metal_equivalence.DEFAULT_CACHE, fp) or {}
    return state, entry.get("summary") or {}


def ds4_server_running(ps_text: str | None = None) -> bool:
    """Is a ds4-server up on this machine right now?

    What decides whether the equivalence gate applies. A run that never touches
    ds4 must not be blocked by a verdict about ds4's kernels, and the backend
    table has no structured engine field to ask -- the description string says
    "ds4-metal ba01f5d" in prose, which is not a thing to branch on.
    """
    text = (
        ps_text
        if ps_text is not None
        else _capture(["ps", "-eo", "pid,rss,etime,command"])
    )
    return any("ds4-server" in proc.short for proc in parse_ps(text))


def report_ds4_equivalence() -> None:
    """Say where the equivalence check stands, at a level matching the risk."""
    # Metal exists only on macOS. On Linux the route cannot run, so a warning
    # that it is UNVERIFIED is noise in every run's header (#562's first remote
    # run printed it on a client that serves nothing).
    if sys.platform != "darwin":
        return
    state, summary = ds4_equivalence_state()
    if state == "pass":
        # Report the drift even on a pass. Greedy agreement is not
        # bit-exactness, and a reader who sees only "pass" will quote a ds4
        # Metal number as exact.
        logger.info(
            "preflight: ds4 Metal tensor route checked -- greedy agreement on "
            "%s cases, worst logit drift rms %s / max_abs %s (#149)",
            summary.get("cases", "?"),
            summary.get("worst_rms", "?"),
            summary.get("worst_max_abs", "?"),
        )
    elif state == "unsupported":
        logger.warning(
            "preflight: ds4's Metal route cannot be checked for this model -- "
            "ds4_test has no --ple option and Qwen3.8-Flash-Next needs one. "
            "The route is recorded on each row; its output is not asserted (#149)"
        )
    elif state == "fail":
        logger.warning(
            "preflight: ds4 Metal tensor route FAILED equivalence -- greedy_fail=%s "
            "top1_mismatch=%s. Rows taken on this route record different tokens "
            "than the reference kernels would (#149)",
            summary.get("greedy_fail", "?"),
            summary.get("top1_mismatch", "?"),
        )
    else:
        logger.warning(
            "preflight: ds4 Metal tensor route is UNVERIFIED (%s) -- run "
            "`uv run python scripts/check_metal_equivalence.py` before a run "
            "whose numbers anyone will quote (#149)",
            state,
        )


# Source builds this project measures through. Checked offline against
# whatever refs the local clone has already fetched.
BUILDS = {
    "llama.cpp": pathlib.Path.home() / "git/llama.cpp",
    "llama.cpp-glm52pr": pathlib.Path.home() / "git/llama.cpp-glm52pr",
    "llama.cpp-glm53": pathlib.Path.home() / "git/llama.cpp-glm53",
    "ds4": pathlib.Path.home() / "git/ds4",
    "mlx-serve": pathlib.Path.home() / "git/mlx-serve",
}

# A fetch older than this makes "0 commits behind" meaningless.
STALE_FETCH_DAYS = 2.0

# The reference implementations for this hardware, and the two whose upstream
# activity is loud rather than counted.
#
# ds4: antirez ships models here first, often on a preview branch --
# GLM-5.3-Flash landed on one while this project was benchmarking the model on
# an unsupported stack (#38).
#
# mlx-serve: same tier since 2026-09-08. It is the faster stack on this laptop
# (#191: 13 of 15 tasks) and may become the default, and its fixes arrive as
# open PRs from forks rather than as releases -- `ddalcu/mlx-serve#383` fixed
# an EOS-first speculative bug that leaves the whole prompt prefix uncommitted
# to the cache, on our exact model, while #191 spent three and a half hours
# measuring the five-day-old release that carried it.
#
# local build name -> the upstream repo its work lands in.
SHERPAS: dict[str, str] = {
    "ds4": "antirez/ds4",
    "mlx-serve": "ddalcu/mlx-serve",
}

#: Open PRs to name per sherpa before collapsing to a count.
SHERPA_PR_CAP = 6

# Repos whose GitHub notifications bear on this project. Everything else is
# noise here -- 41 of 41 notifications on this account were CI failures from
# unrelated repos, and the one that mattered (a mention on a ds4 PR citing our
# measurement) was buried under them and already marked read by email.
WATCHED_REPOS = {"antirez/ds4", "ggml-org/llama.cpp", "evanwtf/local-llm"}


# Work that cannot change a number on this machine. The same relevance rule
# the source-sweep skill applies by hand -- CUDA-only kernels, vision and
# audio, hardware we do not have -- applied here so a preflight warning means
# something. Without it the two sherpas alone produced twelve WARNING lines
# before every batch, of which the loudest were a CUDA KV gather and a Korean
# localization. Warning on a correct state is how a check becomes noise nobody
# reads, and a preflight nobody reads is worse than no preflight.
#
# A denylist, not an allowlist, and deliberately: an allowlist silently drops
# the fix nobody thought to name. Anything unrecognised stays loud.
NOT_FOR_THIS_MACHINE = (
    "cuda",
    "rocm",
    "hip:",
    "vulkan",
    "sycl",
    "webgpu",
    "musa",
    "cann",
    "opencl",
    "vision",
    "vlm",
    "flux",
    "diffusion",
    "image gen",
    "whisper",
    "audio",
    "tts",
    "localization",
    "i18n",
    "translation",
)


def bears_on_this_machine(title: str) -> bool:
    """False for work that cannot move a number on an M5 Max on Metal."""
    low = title.lower()
    return not any(marker in low for marker in NOT_FOR_THIS_MACHINE)


def _log_open_pulls(hours: float = 48.0) -> None:
    """Open PRs updated recently on the repos SOURCES.md names.

    `upstream_sweep.WATCHED` is the single source of truth SOURCES.md renders,
    so this cannot drift from the document. Advisory, like the rest of
    preflight, and network -- skipped under --offline.
    """
    try:
        sys.path.insert(
            0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "scripts")
        )
        import upstream_sweep
    except Exception:  # noqa: BLE001 -- preflight is advisory, never fatal
        logger.debug("preflight: upstream_sweep unavailable; skipping PR check")
        return
    since = (dt.datetime.now(dt.UTC) - dt.timedelta(hours=hours)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    loud = set(SHERPAS.values())
    for repo in upstream_sweep.WATCHED:
        try:
            pulls = upstream_sweep.open_pulls(repo, since)
        except Exception as exc:  # noqa: BLE001 -- advisory, never fatal
            logger.debug("preflight: open PRs for %s failed: %s", repo, exc)
            continue
        if not pulls:
            continue
        if repo in loud:
            pulls = [x for x in pulls if bears_on_this_machine(x)]
            if not pulls:
                continue
            for line in pulls[:SHERPA_PR_CAP]:
                logger.warning(
                    "preflight: %s PR %s  <- a fix here may not be in your build",
                    repo,
                    line,
                )
            if len(pulls) > SHERPA_PR_CAP:
                logger.warning(
                    "preflight: %s has %d more open PRs updated in %.0fh",
                    repo,
                    len(pulls) - SHERPA_PR_CAP,
                    hours,
                )
        else:
            logger.info(
                "preflight: %s has %d open PR(s) updated in %.0fh",
                repo,
                len(pulls),
                hours,
            )


def log_versions(offline: bool = False) -> None:
    """Report drift in the tools and builds a batch is about to measure through.

    Advisory, like the rest of preflight. These move several times a day, and a
    batch started today can be measuring a stack upstream replaced last week --
    which is fine, because every row records its own versions, but it should be
    a decision rather than a surprise.
    """
    have = staleness.installed_versions()
    latest = staleness.latest_versions(offline=offline)
    for name in sorted(have):
        state = staleness.compare(have[name], latest.get(name))
        line = (
            f"{name}: installed {have[name] or 'not found'}, "
            f"latest {latest.get(name) or 'unknown'}"
        )
        if state == "behind":
            logger.warning("preflight: %s  <- BEHIND", line)
            if name == "ollama":
                warn_if_ollama_upgrade_changes_the_sampler(have[name], latest.get(name))
        elif state == "unknown":
            logger.info("preflight: %s (could not compare)", line)
        else:
            logger.info("preflight: %s (%s)", line, state)

    for notif in staleness.interesting_notifications(
        staleness.fetch_notifications(), WATCHED_REPOS
    ):
        line = f"{notif['repo']} [{notif['reason']}] {notif['type']}: {notif['title']}"
        if notif["reason"] in ("mention", "review_requested", "assign"):
            logger.warning("preflight: %s  <- addressed to you", line)
        else:
            logger.info("preflight: %s", line)

    for name in SHERPAS:
        tree = BUILDS.get(name)
        if tree is None:
            continue
        for branch in staleness.new_remote_branches(tree):
            logger.warning(
                "preflight: %s has a recent branch %r you are not on "
                "-- this tier ships work on branches; check "
                "before concluding something does not run here",
                name,
                branch,
            )

    # Open PRs, for every repo SOURCES.md names. Commits and releases cannot
    # see these: a fix can sit in an open PR from a fork for days without
    # touching main or cutting a release, which is how #191 measured a build
    # with a known prefix-cache bug in it. The sherpas are loud; the rest are
    # a count, because llama.cpp alone can touch dozens in a day and a
    # preflight nobody reads is worse than no preflight.
    if not offline:
        _log_open_pulls()

    for name, path in BUILDS.items():
        got = staleness.git_drift(path)
        if not got:
            continue
        age = got["fetched_days_ago"]
        stale_fetch = age is not None and age > STALE_FETCH_DAYS
        note = ""
        if got["dirty"]:
            note += " [UNCOMMITTED CHANGES]"
        if stale_fetch:
            note += f" [last fetch {age:.0f} days ago -- run git fetch]"
        # `stale` comes from describe_drift, which knows a PR branch diverging
        # from master is not staleness. Warning on a correct state is how a
        # check becomes noise nobody reads.
        if got.get("stale"):
            logger.warning(
                "preflight: %s at %s is %s%s",
                name,
                got["head"],
                got.get("note", "behind"),
                note,
            )
        else:
            logger.info(
                "preflight: %s at %s -- %s%s",
                name,
                got["head"],
                got.get("note", "current"),
                note,
            )


def ci_streak(conclusions: list[str | None]) -> int:
    """Consecutive red conclusions, newest first -- the order `gh run list` gives.

    A run without a verdict (in progress, cancelled) neither extends nor
    breaks the streak: the reds behind it are still real, and a deliberate
    stop is not a red. Any other conclusion -- success, and anything this
    code has never heard of -- ends the streak. An unknown conclusion must
    not be read as 'no verdict', or a conclusion GitHub later invents could
    silence the warning.
    """
    streak = 0
    for conclusion in conclusions:
        if conclusion in CI_RED:
            streak += 1
        elif conclusion in CI_NO_VERDICT:
            continue
        else:
            break
    return streak


# ollama#16471 shipped in 0.33.3 and changed sampler precedence: model-authored
# GGUF and generation_config defaults now outrank Ollama's built-ins (#84).
# run.py holds the same constant for stamping rows; this one exists so
# preflight can say what crossing the line costs.
OLLAMA_SAMPLER_CHANGE = (0, 33, 3)


def _version_tuple(text: str | None) -> tuple[int, ...] | None:
    """Leading dotted integers of a version string, or None."""
    if not text:
        return None
    cleaned = text.strip().lstrip("v").split("-")[0]
    parts: list[int] = []
    for chunk in cleaned.split("."):
        if not chunk.isdigit():
            break
        parts.append(int(chunk))
    return tuple(parts) or None


def warn_if_ollama_upgrade_changes_the_sampler(
    installed: str | None, latest: str | None
) -> None:
    """Say what an Ollama upgrade past 0.33.3 would do to the sampler (#84).

    Preflight already reports version drift, and for every other tool BEHIND
    means "you should probably upgrade". For Ollama across this one boundary
    it does not: #36 measured a sampler default nobody chose halving a pass
    rate -- top_p 0.95 gave 20/21 and 0.90 gave 7/15 on the same task, model,
    engine and client. ollama#16471 changes which of those a row gets. So an
    unqualified BEHIND on this line nudges toward the single action that
    silently invalidates comparability with every row already held.

    Naming the boundary does not decide it. Upgrading is fine; upgrading
    mid-series and pooling the rows is not.
    """
    before = _version_tuple(installed)
    after = _version_tuple(latest)
    if before is None or after is None:
        return
    if before >= OLLAMA_SAMPLER_CHANGE or after < OLLAMA_SAMPLER_CHANGE:
        return
    logger.warning(
        "preflight: that ollama upgrade crosses %s, where ollama#16471 makes "
        "model-authored GGUF sampler defaults outrank ollama's built-ins "
        "(#84). Every row this repo holds was taken under the old precedence. "
        "Upgrading is fine; upgrading mid-series and pooling the rows is not",
        ".".join(str(n) for n in OLLAMA_SAMPLER_CHANGE),
    )


# #133. A claim that this machine is busy measuring. `preflight` sees the
# process table; it cannot see intent, and the restart-between-trials protocol
# spends minutes with the server deliberately down. In that window a process
# scan truthfully reports "all clear" while the machine is committed to a
# multi-hour A/B, and a second run started there ruins both.
#
# The lock is a claim on a MACHINE, so it lives at a machine-absolute path,
# never derived from `__file__`. A benchmark launched from a worktree used to
# resolve `__file__` into that worktree and take `.claude/worktrees/<name>/
# .run-lock.json` -- a different file from the main checkout's, so two agents
# each held a lock the other could not see and both reported the machine free
# (#160). `~/.local-llm-bench/` already holds harness state (the target-repo
# stash), so the lock joins it there, expanded from the home directory.
LOCK_PATH = pathlib.Path.home() / ".local-llm-bench" / "run-lock.json"

# Peer-status bookkeeping joins the lock here, out of the repo (#238). Stored
# in `.claude/peer/status.json` inside the tree, it was a tracked file that a
# `peer_status` run modified mid-benchmark, so every row written afterward
# carried `harness_dirty: true` -- state a tool writes for itself naming the
# run's own code as uncommitted. One constant, so the writer (`peer_status`)
# and the reader (`machine_state`) cannot drift to different paths (#265).
PEER_STATUS_PATH = pathlib.Path.home() / ".local-llm-bench" / "peer" / "status.json"


#: The checkouts a legacy `.run-lock.json` could sit in: the main repo and
#: every worktree under `.claude/worktrees/`. A legacy lock there means a
#: pre-fix process is still running or someone is on old code -- both worth a
#: line on the console rather than silence.
def _main_repo() -> pathlib.Path:
    """The checkout that owns this module, worktree or not.

    From a worktree, `__file__` resolves into `.claude/worktrees/<name>/`, and
    the legacy lock that matters sits in the main repo. Walk up from `__file__`
    to the first directory that contains `.claude/worktrees` -- that is the main
    repo. Fall back to the repo root, two levels above this module's own
    directory (`benchmarks/agent/`), when the marker is absent (a plain
    checkout). It used to be three levels, which resolved to the repo's PARENT
    and made the legacy scan look outside the checkout entirely; that path is
    never taken here because `.claude/worktrees` exists, which is how the
    off-by-one stayed hidden. `refuse_commit_during_benchmark._main_repo`
    mirrors this, and `test_the_legacy_lock_paths_agree_with_preflight` pins the
    two equal in both the marker-present and plain-checkout cases (#242).
    """
    here = pathlib.Path(__file__).resolve().parent
    for parent in (here, *here.parents):
        if (parent / ".claude" / "worktrees").is_dir():
            return parent
    return here.parent.parent


def _legacy_lock_paths() -> list[pathlib.Path]:
    repo = _main_repo()
    paths = [repo / ".run-lock.json"]
    worktrees = repo / ".claude" / "worktrees"
    if worktrees.is_dir():
        paths.extend(worktrees.glob("*/run-lock.json"))
    return paths


_legacy_warned = False


def warn_legacy_lock() -> None:
    """Warn once if a legacy `.run-lock.json` sits in any checkout.

    After the lock moved to `~/.local-llm-bench/run-lock.json`, a legacy lock
    in a checkout means either a pre-fix process is still running (and holds a
    lock the new path cannot see) or someone is on old code. Both are worth
    saying out loud, once, rather than letting the new path read "free".
    """
    global _legacy_warned
    if _legacy_warned:
        return
    found = [p for p in _legacy_lock_paths() if p.exists()]
    if found:
        _legacy_warned = True
        logger.warning(
            "preflight: legacy run lock(s) found in a checkout: %s. The lock "
            "now lives at %s; a legacy lock means a pre-fix process is still "
            "running or old code is in use -- check before starting a run",
            ", ".join(str(p) for p in found),
            LOCK_PATH,
        )


def _pid_alive(pid: int) -> bool:
    """Whether a process with this pid exists. Signal 0 checks, never kills."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists and belongs to somebody else. Alive is the safe reading.
        return True
    return True


def read_lock(path: pathlib.Path = LOCK_PATH) -> dict[str, object] | None:
    """The lock currently held, or None. A corrupt lock reads as held.

    An unparseable file is not evidence that nobody is running -- it is
    evidence that something went wrong while claiming the machine, which is
    exactly when a second run must not start.
    """
    warn_legacy_lock()
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except OSError:
        return {"corrupt": True}
    try:
        got = json.loads(text)
    except ValueError:
        return {"corrupt": True}
    return got if isinstance(got, dict) else {"corrupt": True}


def lock_state(
    lock: dict[str, object] | None, hostname: str, pid: int
) -> tuple[str, str]:
    """Classify a lock: (state, one-line explanation).

    States: `free`, `ours`, `held`, `stale`, `foreign`, `corrupt`.

    `stale` is never stolen here. A dead lock is reported with everything it
    recorded, because that is what turns "something crashed" into "the 03:00
    arm A died", and taking it silently would throw that away.
    """
    if lock is None:
        return "free", "no lock held"
    if lock.get("corrupt"):
        return "corrupt", "the lock file is unreadable; assuming the machine is busy"
    host = lock.get("hostname")
    if host != hostname:
        return "foreign", (
            f"lock belongs to {host!r}, not this machine ({hostname!r}) -- "
            "a lock is a claim on one machine and must not travel"
        )
    if lock.get("session_claim") and (hold := service_claim.holder(lock)):
        # #1559: a systemd service holds the machine for its whole life. Its
        # CLI pid is long gone; the server's pid and start time are what
        # count. Not an orphan: no "remove by hand" here.
        return "held", hold.describe()
    if lock.get("session_claim"):
        # #275: a claim held by an agent SESSION, not a process. The session
        # is not a pid, so there is nothing to check for liveness -- it is
        # held until the session releases it or a human clears it. Keying it
        # on a pid is what made `machine_claim.py acquire` read FREE the
        # instant its CLI process exited.
        what = lock.get("what") or "unspecified work"
        agent = lock.get("agent") or "an unidentified agent"
        finish = (
            f", expected finish {lock['expected_finish']}"
            if lock.get("expected_finish")
            else ""
        )
        return "held", (
            f"session claim by {agent} for {what} since "
            f"{lock.get('started', 'unknown')}{finish} -- held by an agent "
            f"session, not a process; release it or remove {LOCK_PATH} by hand"
        )
    holder = lock.get("pid")
    if not isinstance(holder, int):
        return "corrupt", "the lock records no usable pid"
    if holder == pid:
        return "ours", "this process already holds the lock"
    if _pid_alive(holder):
        what = lock.get("what") or "unspecified work"
        return "held", (
            f"pid {holder} is running {what} since {lock.get('started', 'unknown')}"
        )
    return "stale", (
        f"pid {holder} is gone. It recorded: {json.dumps(lock, sort_keys=True)}"
    )


def acquire_lock(
    what: str,
    path: pathlib.Path = LOCK_PATH,
    hostname: str | None = None,
    pid: int | None = None,
    agent: str | None = None,
    agent_model: str | None = None,
    agent_effort: str | None = None,
    expected_finish: str | None = None,
    quiet: bool = False,
    session_claim: bool = False,
    holder_pid: int | None = None,
    holder_start: str | None = None,
    service: str | None = None,
) -> tuple[bool, str]:
    """Claim the machine for `what`. Returns (acquired, message).

    Refuses -- hard -- when another live process on this machine holds it, or
    when the lock is corrupt or foreign. That is the one place this module is
    not advisory, and the asymmetry is deliberate: process detection is
    inferential and a resident server may be intentional, so it warns. A lock
    is an explicit declaration by a session that said what it was doing, so
    there is no ambiguity to be generous about.

    A stale lock is reported and NOT taken. Recovering from it is a decision
    with a name on it, not a side effect of the next run starting.

    The intent fields are #160's extension, written by machine_claim.py: who
    holds the machine (agent identity, never self-reported), when the work
    expects to finish, and a `quiet` flag meaning no CPU-heavy work by anyone
    because the holder is being timed. They are optional so the existing
    callers -- run.py, preflight's own --acquire-lock -- are unchanged.

    `holder_pid` (#1559) names the process a session claim holds the machine
    for, such as a systemd service's main pid, and `holder_start` its start
    time. The claim stays a session claim: it holds until released, whatever
    that process does. The fields let machine_state confirm the process and
    read its memory, so the "Currently on GPU" line names the claim and not
    an unrecorded server. `service` names the systemd unit; with the other
    two it marks the claim as a service's (`service_claim.holder`), which no
    reader may call stale.
    """
    if holder_pid is not None and not session_claim:
        raise ValueError("holder_pid needs a session claim")
    if (service is not None or holder_start is not None) and holder_pid is None:
        raise ValueError("service and holder_start need a holder_pid")
    hostname = hostname or platform.node()
    pid = pid or os.getpid()
    state, why = lock_state(read_lock(path), hostname, pid)
    if state in ("held", "corrupt", "foreign"):
        return False, f"cannot take the run lock: {why}"
    if state == "stale":
        return False, (
            f"a stale run lock is in the way: {why}\n"
            f"Nothing is running. Remove {path} to proceed -- deliberately not "
            "automatic, so a crashed run is noticed rather than paved over."
        )
    claim = {
        "hostname": hostname,
        "pid": pid,
        "what": what,
        "started": _now_iso(),
        "cwd": str(pathlib.Path.cwd()),
    }
    if agent is not None:
        claim["agent"] = agent
    if agent_model is not None:
        claim["agent_model"] = agent_model
    if agent_effort is not None:
        claim["agent_effort"] = agent_effort
    if expected_finish is not None:
        claim["expected_finish"] = expected_finish
    if quiet:
        claim["quiet"] = True
    if session_claim:
        # #275: the holder is an agent session, not this process. The pid is
        # recorded for forensics only; lock_state must not judge this claim by
        # its liveness, or the claim dies when the CLI that wrote it exits.
        claim["session_claim"] = True
    if holder_pid is not None:
        claim["holder_pid"] = holder_pid
    if holder_start is not None:
        claim["holder_start"] = holder_start
    if service is not None:
        claim["service"] = service
    try:
        # The lock owns its directory. It used to exist only as a side effect
        # of the target-repo stash, so a machine that had never stashed died
        # here on a bare errno -- after preflight passed and the model was
        # already resident (#269).
        path.parent.mkdir(parents=True, exist_ok=True)
        # O_EXCL so two processes racing here cannot both win.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False, "cannot take the run lock: another process took it just now"
    except OSError as exc:
        return False, f"cannot take the run lock: {exc}"
    with os.fdopen(fd, "w") as fh:
        json.dump(claim, fh, indent=2, sort_keys=True)
    if session_claim:
        return True, f"session claim taken for {what!r} by {agent or 'unidentified'}"
    return True, f"run lock taken for {what!r} (pid {pid})"


def release_lock(
    path: pathlib.Path = LOCK_PATH,
    hostname: str | None = None,
    pid: int | None = None,
    agent: str | None = None,
) -> tuple[bool, str]:
    """Drop our own lock. Never removes somebody else's.

    A pid-held run lock is ours when the pid matches. A session claim (#275)
    has no live pid, so ownership is the agent identity instead: an agent
    releases its own claim, and a different agent removing it is refused the
    same way a stale lock is -- a human clears it deliberately.
    """
    hostname = hostname or platform.node()
    pid = pid or os.getpid()
    lock = read_lock(path)
    if isinstance(lock, dict) and lock.get("session_claim"):
        owner = lock.get("agent")
        if agent is not None and owner == agent:
            try:
                path.unlink()
            except OSError as exc:
                return False, f"could not release the session claim: {exc}"
            return True, "session claim released"
        return False, (
            f"refusing to release a session claim held by {owner!r}, not "
            f"{agent!r} -- remove {path} by hand to override"
        )
    state, why = lock_state(lock, hostname, pid)
    if state == "free":
        return True, "no run lock to release"
    if state != "ours":
        return False, f"refusing to release a lock that is not ours: {why}"
    try:
        path.unlink()
    except OSError as exc:
        return False, f"could not release the run lock: {exc}"
    return True, "run lock released"


def _now_iso() -> str:
    """Local time with an explicit offset -- see results.now() for why %z."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def check_client_versions(offline: bool = False) -> bool:
    """Record every client's version and name any that moved (#131).

    Currency is now refused elsewhere (#726, 2026-09-28): see
    `currency.py`, called from `client_container.py` and `server_facts.py`.
    This function still only records.

    **This never refuses.** It used to: an installed client that differed
    from its pin returned True and `main` exited 1. On 2026-09-04 the
    operator removed the pinning and kept the recording, because this laptop
    is a daily driver first -- pinning the agent clients holds a developer's
    own tools back to serve a measurement, and a guard that gets overridden
    every time teaches people to type the override without reading it.

    What replaces it is not weaker, it is later: `client_version` is on every
    row and `results.py` refuses to write one without it, so a comparison can
    be split after the fact and the published tables caveat themselves.
    Prevention became recovery, deliberately.

    Returns False always, so the caller has nothing to decide. The bool is
    kept rather than dropped because test_preflight patches this name.
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
    try:
        import client_versions
    except ImportError:
        return False
    recorded = client_versions.load_recorded()
    if not recorded:
        return False
    for name, how in sorted(client_versions.autoupdate_status().items()):
        logger.info("preflight: %s self-update -- %s", name, how)
    installed = staleness.installed_versions()
    moved = client_versions.moved_since(installed, recorded)
    absent = [m for m in moved if m[2] == "not found"]
    changed = [m for m in moved if m[2] != "not found"]
    for name, want, _ in absent:
        logger.info(
            "preflight: %s recorded at %s but not installed here -- "
            "it cannot take a row (#131)",
            name,
            want,
        )
    for name, want, got in changed:
        # Not a warning and not an error: this line is the whole product of
        # not pinning, and it has to be findable in a log.
        logger.info(
            "preflight: SERIES BOUNDARY -- %s moved %s -> %s since "
            "client-versions.toml was written. Rows from here are a new "
            "series; client_version is on each one, so the split is "
            "recoverable (#131). Update client-versions.toml when convenient.",
            name,
            want,
            got,
        )
    if not moved:
        logger.info(
            "preflight: %d client versions match what is recorded", len(recorded)
        )
    _log_clients_behind(installed, offline=offline)
    return False


def _log_clients_behind(
    installed: dict[str, str | None], offline: bool = False
) -> None:
    """Warn when a client is older than its released version (#131).

    The operator's rule for this machine is to run the current version of
    everything -- it is a daily driver, and comparability is recovered from
    `client_version` on the row rather than bought by holding tools back. So
    the check that used to ask "has it drifted from the pin?" now asks the
    opposite question: **is it behind?**

    It warns and prints the upgrade command. It does not upgrade: that would
    move the version mid-batch, which is the failure #131 is about, and it is
    the operator's machine.
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
    try:
        import client_versions
    except ImportError:
        return
    latest = staleness.latest_versions(offline=offline)
    behind = client_versions.behind_latest(installed, latest)
    if not behind:
        logger.info("preflight: every client that could be checked is current")
        return
    for name, got, want in behind:
        logger.warning(
            "preflight: %s is %s, latest is %s -- this machine runs the current "
            "version of everything (#131). Upgrade with `%s`, and note that "
            "doing it mid-batch starts a new series.",
            name,
            got,
            want,
            client_versions.UPGRADE_COMMAND.get(name, f"upgrade {name}"),
        )


def log_ci_status(offline: bool = False) -> None:
    """Say whether this repository's CI on main is red (#129).

    Both red streaks this repo has had were found by a person going looking:
    the second ran 20 runs over 17 hours before anyone noticed, and the fix
    then took seven minutes. Preflight runs before every session, so this
    puts the check on the path that is always taken. Advisory like everything
    else here: it warns and never refuses, and a gh that is absent, failing,
    or answering garbage is an info line, not an error.
    """
    if offline:
        logger.info("preflight: CI status not checked (--offline)")
        return
    try:
        text = _capture(
            [
                "gh",
                "run",
                "list",
                "--repo",
                CI_REPO,
                "--branch",
                CI_BRANCH,
                "--limit",
                "5",
                "--json",
                "conclusion",
            ]
        )
        runs = json.loads(text)
        conclusions = [run.get("conclusion") for run in runs]
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        # Nothing here may break preflight, but a silent check is worse than
        # an honest one: say it could not tell.
        logger.info("preflight: could not read CI status (%s)", exc)
        return
    streak = ci_streak(conclusions)
    where = f"CI on {CI_REPO} {CI_BRANCH}"
    if streak >= 2:
        logger.warning(
            "preflight: %s is RED for the last %d runs -- "
            "gh run list --repo %s to see them. The local suite stays green "
            "through breakage only this host can see, so decide before "
            "building on this tree",
            where,
            streak,
            CI_REPO,
        )
    elif streak == 1:
        logger.info(
            "preflight: %s: 1 of the last %d runs is red -- could be a flake; "
            "look if it repeats",
            where,
            len(conclusions),
        )
    else:
        logger.info(
            "preflight: %s: no red in the last %d runs", where, len(conclusions)
        )


def engine_release_items(
    backends: dict[str, dict[str, Any]], run: _currency.Runner | None = None
) -> list[_currency.Item]:
    """Every engine this machine can serve, against its newest release (#1049).

    The operator, 2026-10-12: "Preflight should make sure we're on the latest
    version of all software." Until then nothing compared an engine with its
    releases: vllm/vllm-openai:v0.30.0 passed every gate for a week after
    v0.31.0 shipped. Covered here: the images of backends whose recipe is
    checked out on this machine, tracked versioned engine images without a
    `recipe_dir` that are pulled locally (#1475), and each venv engine tree
    that exists here.
    """
    import currency

    kwargs = {"run": run} if run else {}
    items, seen = [], set()
    # #1744: each venv's pin, and the backend that declared it. Backends that
    # share a venv must agree, or the first one read would decide for all.
    venv_pins: dict[str, tuple[str | None, str]] = {}
    for name, spec in backends.items():
        if spec.get("retired"):
            # Out of the matrix (run.py); its old engine is the record of its
            # rows, not something this machine will serve again.
            continue
        try:
            pin = currency.engine_pin_of(spec)
        except ValueError as e:
            raise ValueError(f"backend {name!r}: {e}") from e
        recipe = spec.get("recipe_dir")
        image = spec.get("image")
        if image and spec.get("image_source") != "local":
            if recipe:
                present = pathlib.Path(recipe).expanduser().is_dir()
            else:
                # #1475: backends without a recipe_dir (e.g. nvcr.io
                # TensorRT-LLM) are present on this machine when the image
                # itself is pulled locally.
                present = (
                    currency.is_tracked_engine_image(image)
                    and currency.image_digest_local(image, **kwargs) is not None
                )
            if present:
                if image in seen:
                    continue
                seen.add(image)
                item = currency.engine_release_item(image, **kwargs)
                if item is not None:
                    items.append(item)
            continue
        venv = currency.venv_engine(spec)
        if venv is None:
            continue
        engine, path = venv
        first = venv_pins.setdefault(str(path), (pin, name))
        if first[0] != pin:
            raise ValueError(
                f"backends {first[1]!r} and {name!r} share the venv {path} but "
                f"pin it differently ({first[0]} and {pin}); give them one pin"
            )
        if (path / "bin" / "python").exists() and str(path) not in seen:
            seen.add(str(path))
            items.append(currency.venv_engine_item(engine, path, pin=pin, **kwargs))
    return items


def check_engine_releases(
    backends: dict[str, dict[str, Any]], run: _currency.Runner | None = None
) -> bool:
    """Log each engine's release currency; False when any is behind or unknown."""
    items = engine_release_items(backends, run)
    for item in items:
        if item.ok:
            logger.info(
                "preflight: %s: %s (here %s, latest %s)",
                item.name,
                item.state,
                item.installed,
                item.latest,
            )
            if item.newer_releases:
                logger.warning(
                    "preflight: %s: pinned below upstream release(s) %s; run the "
                    "newest as an arm against the pin before keeping it",
                    item.name,
                    ", ".join(item.newer_releases),
                )
        else:
            logger.error(
                "preflight: %s is %s (here %s, latest %s) -- fix: %s (#1049)",
                item.name,
                item.state.upper(),
                item.installed or "unknown",
                item.latest or "unknown",
                item.fix,
            )
    return all(item.ok for item in items)


def main() -> int:
    # #54: a run killed mid-batch leaves the real repositories moved aside at
    # <name>-real with the export standing in their place. Restore before
    # anything else looks at them, so a crashed run never becomes a silent
    # wrong baseline.
    try:
        import run as _run

        restored = _run.restore_targets()
        if restored:
            logger.warning(
                "restored %s from a previous run that did not finish",
                ", ".join(restored),
            )
    except Exception as exc:  # noqa: BLE001 -- preflight must never hard-fail
        logger.error("could not check for stashed repositories: %s", exc)

    provenance.configure()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--offline",
        action="store_true",
        help="skip the network; use cached upstream versions",
    )
    p.add_argument(
        "--no-versions", action="store_true", help="report running servers only"
    )
    # #133. Acquisition and the memory check are one call on purpose: two
    # guards you can invoke separately are two guards somebody invokes zero of.
    p.add_argument(
        "--allow-client-drift",
        action="store_true",
        help="accepted and ignored: clients are recorded, not pinned, so "
        "nothing refuses on a client version any more (#131)",
    )
    p.add_argument(
        "--acquire-lock",
        metavar="WHAT",
        help="claim this machine for WHAT and exit non-zero if it is taken",
    )
    p.add_argument(
        "--release-lock", action="store_true", help="drop this process's run lock"
    )
    # preflight exits immediately, so recording ITS pid would make the lock
    # stale the moment it is written. The owner is whatever outlives this
    # call -- a shell script passes $$.
    p.add_argument(
        "--owner-pid",
        type=int,
        default=None,
        metavar="PID",
        help="process whose lifetime the lock tracks (default: this one)",
    )
    args = p.parse_args()

    if args.release_lock:
        ok, why = release_lock(pid=args.owner_pid)
        logger.info("preflight: %s", why) if ok else logger.error("preflight: %s", why)
        return 0 if ok else 1

    report = inspect()
    log_report(report)
    # #214, #1530: name a known sampler, so it is declared before a batch, not
    # found 20 hours into one. Never refuses.
    try:
        found = detect_samplers()
    except ValueError:
        found = []
    if found:
        logger.info(
            "preflight: sampler running, recorded on rows: %s", ", ".join(found)
        )
    # A directory listing of every model root, so "is the pack on disk?" is
    # always answered from the disk, not from a doc that drifts. Read-only and
    # readdir-only (no du), so it is cheap enough to run every time. Guarded:
    # preflight must never hard-fail because a model tree could not be read.
    try:
        import model_inventory

        model_inventory.log_inventory()
    except Exception as exc:  # noqa: BLE001 -- preflight must never hard-fail
        logger.error("could not list models on disk: %s", exc)
    if args.acquire_lock:
        ok, why = acquire_lock(args.acquire_lock, pid=args.owner_pid)
        if not ok:
            logger.error("preflight: %s", why)
            return 1
        logger.info("preflight: %s", why)
    if not args.no_versions:
        log_versions(offline=args.offline)
        # #131: clients are recorded, not pinned. This never refuses -- it
        # names the series boundary so a later reader can split on it.
        check_client_versions(offline=args.offline)
        # #305: notice when firmware or OS facts moved since the ledger's last
        # machine header. Never refuses; run.py writes the new header on the
        # next batch.
        try:
            import machine_header

            machine_header.check_ledger()
        except Exception as exc:  # noqa: BLE001 -- preflight must never hard-fail
            logger.error("could not check the machine header: %s", exc)
        # #129. Gated with the versions block deliberately: --no-versions
        # means "report running servers only", and that is not a mode that
        # should reach the network.
        log_ci_status(offline=args.offline)
    # #324: how each engine is obtained on this (OS, arch), or that it is not.
    import runtimes

    for line in runtimes.describe():
        logger.info(
            "preflight: runtime on %s: %s", runtimes.label(runtimes.host()), line
        )
    # #1049: an engine behind its newest release refuses, unlike the clients
    # above: the operator's rule is the latest version of all software.
    engines_ok = True
    if not args.no_versions and not args.offline:
        try:
            import tomllib

            with (pathlib.Path(__file__).parent / "tasks.toml").open("rb") as fh:
                engines_ok = check_engine_releases(tomllib.load(fh).get("backend", {}))
        except Exception as exc:  # noqa: BLE001 -- unreadable is not current
            logger.error("preflight: could not check engine releases: %s", exc)
            engines_ok = False
    # #69: an opencode_model that OpenCode cannot resolve makes the client
    # exit in 0.6s, and the row reads as a model failure. Cheap to check here.
    try:
        import tomllib

        with (pathlib.Path(__file__).parent / "tasks.toml").open("rb") as fh:
            opencode_config.log_report(tomllib.load(fh).get("backend", {}))
    except Exception as exc:  # noqa: BLE001 -- preflight must never hard-fail
        logger.error("could not check the opencode config: %s", exc)
    # #458: earlyoom is the box-wide OOM net, and its configuration lived only
    # in /etc/default/earlyoom until it was tracked. The one setting that
    # decides whether this machine survives an exhaustion was edited by hand
    # and silently wrong for days. Report drift where a launch will see it.
    if sys.platform != "darwin":
        try:
            sys.path.insert(
                0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts")
            )
            import setup_earlyoom

            differences = setup_earlyoom.drift()
            for line in differences:
                logger.warning("preflight: earlyoom drift -- %s", line)
            if differences:
                logger.warning(
                    "preflight: run `sudo -E uv run python "
                    "scripts/setup_earlyoom.py --apply`; until then the "
                    "box-wide OOM net may not match what the repo records"
                )
        except Exception as exc:  # noqa: BLE001 -- preflight must never hard-fail
            logger.error("could not check the earlyoom config: %s", exc)

    if not report.total_gib:
        logger.info("preflight: nothing is serving a model")
    elif not report.stale and not report.unmatched:
        logger.info("preflight: no unexpected server is holding memory")
    if report.total_gib:
        logger.info(
            "preflight: run this from run.py, or pass the backends you "
            "plan to use, to be told which of these is unexpected"
        )
    if not engines_ok:
        logger.error(
            "preflight: REFUSING -- an engine is behind its latest release, off "
            "its engine_pin, or unreadable; apply the fix above and rerun (#1049)"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --- served context (#79) --------------------------------------------------
#
# `context_tokens` in tasks.toml is what the backend ASKS for. Until 2026-09-02
# nothing checked what the server actually SERVED, and the two disagreed by 32x:
# Ollama serves a 4096 default unless a Modelfile sets `num_ctx`, while every
# desktop backend declared 131072 copied from the Mac's entries. A 9B model then
# ran a repository task in a 4096-token window, looped for 1566.9s, and wrote a
# row stamped `context_tokens: 131072`.
#
# That is the #78 family -- a server fact the row asserts without ever reading
# it back. The value only becomes observable once the model is resident, so this
# runs after the smoke gate rather than with the other preflight checks.


def served_context(model: str, base_url: str) -> int | None:
    """The context length Ollama has actually loaded `model` with.

    None when it cannot be determined -- the server is unreachable, the model is
    not resident, or the endpoint is not Ollama's. None means "cannot tell",
    which must never be reported as a mismatch.
    """
    import json
    import urllib.error
    import urllib.request

    url = base_url.rstrip("/") + "/api/ps"
    try:
        with urllib.request.urlopen(url, timeout=10) as fh:
            data = json.loads(fh.read())
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
        return None
    # The full name, tag included. Matching the part before the colon let
    # `qwen:8b` at 131072 vouch for `qwen:32b` at 4096 whenever it was listed
    # first (code review, 2026-10-05). Only the omitted default tag is
    # normalized: Ollama names `m` as `m:latest`.
    want = _ollama_tagged(model)
    for entry in data.get("models") or []:
        if _ollama_tagged(str(entry.get("name", ""))) == want:
            got = entry.get("context_length")
            return int(got) if got is not None else None
    return None


def _ollama_tagged(name: str) -> str:
    """`name` with Ollama's default `:latest` tag made explicit.

    The tag is after the last `/`, so a registry port (`host:5000/m`) is not
    mistaken for one.
    """
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def check_served_context(backends: dict[str, dict[str, Any]]) -> list[str]:
    """Backends whose served context is smaller than the one they declare.

    Returns a list of human-readable mismatches, empty when every backend agrees
    or cannot be checked. Smaller is the failure that matters: a window shorter
    than the declared one silently truncates the task.
    """
    bad = []
    for name, spec in sorted(backends.items()):
        want = spec.get("context_tokens")
        model, base_url = spec.get("model"), spec.get("base_url")
        if not want or not model or not base_url:
            continue
        got = served_context(model, base_url)
        if got is None:
            continue
        if got < want:
            bad.append(
                f"{name}: declares context_tokens={want} but the server loaded "
                f"{model} with {got}. Set num_ctx in a Modelfile, or lower "
                f"context_tokens to what the card can hold."
            )
    return bad
