"""systemd/local-llm-videogen-rewrite.service: the rewrite LLM on the worker (#1566).

The unit's ExecStart carries a JSON argument in single quotes. Two checks
prove that systemd hands vllm that JSON as one argument:

- `systemd_split` follows systemd's rules for the characters this unit
  uses (quotes, spaces, `%h`, `${MAINPID}`). It refuses any other escape
  or specifier, so a later edit cannot slip past a split it does not model.
- `systemd-analyze --user verify` parses a copy of the unit with systemd's
  own parser. The copy points each Exec line at /usr/bin/true, because
  verify refuses a missing executable and CI has no vllm venv.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import make_clip

UNIT = ROOT / "systemd" / "local-llm-videogen-rewrite.service"
FASTWAN_UNIT = ROOT / "systemd" / "local-llm-videogen-fastwan.service"
HOME = "/home/someone"
NO_SYSTEMD = "needs systemd-analyze to parse the unit with systemd's own parser"


def unit_lines(key: str, path: pathlib.Path = UNIT) -> list[str]:
    return [
        line.split("=", 1)[1]
        for line in path.read_text().splitlines()
        if line.startswith(key + "=")
    ]


def systemd_split(command: str, home: str = HOME) -> list[str]:
    """An Exec line's argv as systemd builds it, for this unit's characters.

    systemd expands specifiers (`%h` is the home directory), then splits on
    whitespace, with single and double quotes as a shell has them. A
    backslash, another specifier, or `$` other than `${MAINPID}` raises
    ValueError: this function does not model them.
    """
    if "\\" in command:
        raise ValueError("a backslash escape: not modelled")
    if re.search(r"%[^h]", command):
        raise ValueError("a specifier other than %h: not modelled")
    if re.search(r"\$(?!\{MAINPID\})", command):
        raise ValueError("a variable other than ${MAINPID}: not modelled")
    return shlex.split(command.replace("%h", home), posix=True)


def start_argv() -> list[str]:
    [start] = unit_lines("ExecStart")
    return systemd_split(start)


def flag(argv: list[str], name: str) -> str:
    assert argv.count(name) == 1, name
    return argv[argv.index(name) + 1]


# --- the split ---------------------------------------------------------------


def test_the_split_follows_systemd_quoting() -> None:
    assert systemd_split("""%h/x a 'b c' "d e" '{"k": false}'""") == [
        f"{HOME}/x",
        "a",
        "b c",
        "d e",
        '{"k": false}',
    ]


@pytest.mark.parametrize("command", [r"x 'a\nb'", "x %u", "x $HOME", "x ${PATH}"])
def test_the_split_refuses_what_it_does_not_model(command) -> None:
    with pytest.raises(ValueError, match="not modelled"):
        systemd_split(command)


# --- the server --------------------------------------------------------------


def test_the_unit_serves_the_1562_model_with_its_flags() -> None:
    argv = start_argv()
    assert argv[:3] == [
        f"{HOME}/venvs/vllm-0.32.0/bin/vllm",
        "serve",
        f"{HOME}/models/nvidia--Qwen3.6-35B-A3B-NVFP4-1355db6a",
    ]
    assert flag(argv, "--max-model-len") == "32768"
    assert flag(argv, "--max-num-seqs") == "8"
    assert flag(argv, "--kv-cache-dtype") == "fp8"
    assert flag(argv, "--reasoning-parser") == "qwen3"
    # Measured for #1566: about 33 GiB on the node, KV room for 10.64
    # requests of 32,768 tokens. #1562's 0.6 used about 76 GiB.
    assert flag(argv, "--gpu-memory-utilization") == "0.25"


def test_thinking_off_reaches_vllm_as_one_json_argument() -> None:
    value = flag(start_argv(), "--default-chat-template-kwargs")
    assert json.loads(value) == {"enable_thinking": False}


def test_the_unit_is_where_make_clip_sends_the_rewrite() -> None:
    """make_clip's defaults and the unit name the same port and model."""
    argv = start_argv()
    assert flag(argv, "--port") == str(make_clip.REWRITE_PORT)
    assert make_clip.REWRITE_SERVER.endswith(f":{make_clip.REWRITE_PORT}")
    assert flag(argv, "--served-model-name") == make_clip.REWRITE_MODEL
    assert UNIT.name == make_clip.REWRITE_UNIT


def test_the_unit_binds_every_address() -> None:
    """The head reaches it over the fabric; the worker checks 127.0.0.1."""
    assert flag(start_argv(), "--host") == "0.0.0.0"


def test_the_unit_execs_vllm_itself() -> None:
    """Not `uv run` or a shell: $MAINPID must be the server for the claim."""
    [start] = unit_lines("ExecStart")
    assert start.startswith("%h/venvs/vllm-0.32.0/bin/vllm serve ")


def test_the_unit_environment_has_cuda() -> None:
    env = unit_lines("Environment")
    [path] = [v for v in env if v.startswith("PATH=")]
    dirs = path.removeprefix("PATH=").split(":")
    assert "/usr/local/cuda/bin" in dirs
    assert "CUDACXX=/usr/local/cuda/bin/nvcc" in env
    # FlashInfer runs a bare `ninja`. The venv's bin is a fallback, last, so
    # it shadows no system tool.
    assert dirs[-1] == "%h/venvs/vllm-0.32.0/bin"


def test_the_unit_bounds_the_jit_build() -> None:
    """#406: FlashInfer's NVFP4 build with ninja's nproc+2 jobs exhausted
    memory twice. The default of dgx_server.DEFAULT_MAX_JOBS."""
    assert "MAX_JOBS=3" in unit_lines("Environment")


def test_the_unit_has_a_memory_ceiling_and_a_restart_policy() -> None:
    # A CPU-side cap only: on GB10 a cgroup's MemoryMax does not count CUDA
    # allocations (#456). Re-size it from memory.peak after the first deploy.
    assert unit_lines("MemoryMax") == ["48G"]
    assert unit_lines("MemorySwapMax") == ["0"]
    assert unit_lines("Restart") == ["on-failure"]
    assert unit_lines("RestartSec") == ["30"]
    assert unit_lines("StartLimitBurst") == ["3"]


def test_the_start_timeout_allows_a_cold_first_start() -> None:
    """A cold autotune cache took about 10 minutes in #1562."""
    [timeout] = unit_lines("TimeoutStartSec")
    assert int(timeout) >= 600
    # The claim is taken at once, with no wait for readiness: the load is
    # the window the claim protects.
    [post] = unit_lines("ExecStartPost")
    assert "/v1/models" not in post and "curl" not in post


# --- the claim ---------------------------------------------------------------


def test_the_unit_holds_a_claim_on_the_server_pid_for_its_life() -> None:
    [post] = unit_lines("ExecStartPost")
    argv = systemd_split(post)
    assert argv[-7:] == [
        "acquire",
        "--what",
        "prompt-rewrite LLM for make_clip, always loaded (#1566)",
        "--pid",
        "${MAINPID}",
        "--service",
        make_clip.REWRITE_UNIT,
    ]
    assert "scripts/machine_claim.py" in argv
    [stop] = unit_lines("ExecStopPost")
    assert stop.startswith("-") and stop.endswith("machine_claim.py release")
    for var in ("LOCAL_LLM_AGENT", "LOCAL_LLM_MODEL", "LOCAL_LLM_EFFORT"):
        assert any(v.startswith(var + "=") for v in unit_lines("Environment"))
    assert f"LOCAL_LLM_AGENT={make_clip.REWRITE_UNIT}" in unit_lines("Environment")


def test_the_claim_checks_are_the_fastwan_units() -> None:
    """Release a leftover claim, refuse a held machine, refuse a busy one:
    the same three lines, in the same order, as the FastWan unit."""
    assert unit_lines("ExecStartPre") == unit_lines("ExecStartPre", FASTWAN_UNIT)
    assert unit_lines("ExecStopPost") == unit_lines("ExecStopPost", FASTWAN_UNIT)


def test_the_unit_names_no_host_or_user() -> None:
    text = UNIT.read_text()
    assert not re.search(r"192\.168\.|/home/|\.internal\b|spark-", text)


# --- systemd's own parser ----------------------------------------------------


def verify(text: str, tmp_path: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """`systemd-analyze --user verify` on a copy whose Exec lines run
    /usr/bin/true (verify refuses a missing executable)."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^(Exec[A-Za-z]+=-?)\S+", r"\1/usr/bin/true", line)
        line = re.sub(r"^WorkingDirectory=.*", "WorkingDirectory=/", line)
        lines.append(line)
    copy = tmp_path / UNIT.name
    copy.write_text("\n".join(lines) + "\n")
    # `--user` needs a runtime directory. The CI runner has no user session,
    # so no XDG_RUNTIME_DIR, and verify fails with "Failed to lookup
    # RuntimeDirectory path" before it parses the unit (PR #1570). A fresh
    # 0700 directory is enough; a short name keeps socket paths short.
    runtime = tmp_path / "rt"
    runtime.mkdir(mode=0o700)
    return subprocess.run(
        ["systemd-analyze", "--user", "verify", str(copy)],
        env={**os.environ, "XDG_RUNTIME_DIR": str(runtime)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason=NO_SYSTEMD)
def test_systemd_parses_the_unit(tmp_path) -> None:
    done = verify(UNIT.read_text(), tmp_path)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason=NO_SYSTEMD)
def test_systemd_refuses_unbalanced_quotes(tmp_path) -> None:
    """The check above can fail: a quote left open is an error to systemd."""
    broken = UNIT.read_text().replace("""'{"enable_thinking": false}'""", "'{")
    done = verify(broken, tmp_path)
    assert done.returncode != 0
    assert "Unbalanced quoting" in done.stderr
