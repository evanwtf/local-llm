"""Tests for the harness helpers that record provenance.

`probe_server` runs before every batch and touches the network. It records
what the server is really serving -- including the sampling parameters, whose
absence let #26 blame a KV cache for ordinary sampling spread. It must record
what it can and return {} for everything else: losing provenance is bad, and
losing a half-hour trial to a provenance bug is worse.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import io
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import time
import tomllib
import types
import urllib.error
import urllib.request
from typing import Any

import ds4_route
import memcap
import preflight
import provenance
import pytest
import results
import run
import shim_strip
import timeout_policy

HERE = pathlib.Path(__file__).resolve().parent

PROPS = {
    "model_path": "/models/GLM-5.3-Flash-GGUF/UD-Q2_K_XL/GLM-00001-of-00004.gguf",
    "model_alias": "glm-5.3-flash-q2",
    "build_info": "b10677-8a8d0bcc4",
    "total_slots": 1,
    "chat_template": "[gMASK]<sop>" + "x" * 5000,
    "default_generation_settings": {
        "n_ctx": 65536,
        "params": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "seed": 4294967295,
            "samplers": ["top_k", "temperature"],
            "n_predict": -1,
        },
    },
}


class _Serves:
    """A stand-in for one /props endpoint: set `payload`, read back `url`."""

    def __init__(self):
        self.payload = None
        self.url = None

    def open(self, url, timeout=None):
        self.url = url
        if isinstance(self.payload, Exception):
            raise self.payload
        body = (
            self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        )
        return _closing(io.StringIO(body))


class _closing:
    def __init__(self, fh):
        self.fh = fh

    def __enter__(self):
        return self.fh

    def __exit__(self, *a):
        return False


@pytest.fixture
def serves(monkeypatch):
    stub = _Serves()
    monkeypatch.setattr(urllib.request, "urlopen", stub.open)
    return stub


def test_records_the_sampling_parameters(serves):
    serves.payload = PROPS
    got = run.probe_server({"base_url": "http://127.0.0.1:8030"})
    assert got["sampling"]["temperature"] == 1.0
    assert got["sampling"]["seed"] == 4294967295


def test_records_the_exact_model_file_being_served(serves):
    """The point of the probe: not every GGUF in the directory, the one loaded."""
    serves.payload = PROPS
    got = run.probe_server({"base_url": "http://127.0.0.1:8030"})
    assert got["model_path"].endswith("GLM-00001-of-00004.gguf")
    assert got["build_info"] == "b10677-8a8d0bcc4"


def test_does_not_haul_the_chat_template_into_every_row(serves):
    """/props carries a multi-kilobyte template. It must not land in the row."""
    serves.payload = PROPS
    got = run.probe_server({"base_url": "http://127.0.0.1:8030"})
    assert "chat_template" not in got
    assert len(json.dumps(got)) < 1000


def test_props_url_overrides_base_url_for_a_shimmed_backend(serves):
    serves.payload = PROPS
    run.probe_server(
        {"base_url": "http://127.0.0.1:11501", "props_url": "http://127.0.0.1:8030"}
    )
    assert serves.url == "http://127.0.0.1:8030/props"


def test_a_trailing_slash_does_not_produce_a_double_slash(serves):
    serves.payload = PROPS
    run.probe_server({"base_url": "http://127.0.0.1:8030/"})
    assert serves.url == "http://127.0.0.1:8030/props"


def test_a_hosted_backend_has_no_server_to_probe():
    assert run.probe_server({}) == {}


def test_a_refused_connection_is_not_an_error(serves):
    serves.payload = urllib.error.URLError("Connection refused")
    assert run.probe_server({"base_url": "http://127.0.0.1:9999"}) == {}


def test_a_timeout_is_not_an_error(serves):
    serves.payload = TimeoutError("timed out")
    assert run.probe_server({"base_url": "http://127.0.0.1:8030"}) == {}


def test_a_server_that_answers_with_junk_is_not_an_error(serves):
    """Ollama answers /props with a 404 page, not JSON."""
    serves.payload = "<html>404</html>"
    assert run.probe_server({"base_url": "http://127.0.0.1:11434"}) == {}


def test_a_server_with_no_sampling_block_still_records_what_it_has(serves):
    serves.payload = {"model_path": "/x.gguf", "build_info": "b1"}
    got = run.probe_server({"base_url": "http://127.0.0.1:8000"})
    assert got == {"model_path": "/x.gguf", "build_info": "b1"}


# --- direction 1: more than one symbol per task ---------------------------


def test_a_single_symbol_task_still_describes_itself_the_old_way():
    """398 rows name tasks defined with file/symbol. Do not break them."""
    task = {"name": "t", "file": "src/a.py", "symbol": "f", "tests": ["tests/"]}
    assert run.targets(task) == [{"file": "src/a.py", "symbol": "f"}]


def test_a_task_may_hollow_out_several_symbols():
    task = {
        "name": "t",
        "tests": ["tests/"],
        "targets": [
            {"file": "src/a.py", "symbol": "f"},
            {"file": "src/b.py", "symbol": "g"},
        ],
    }
    assert len(run.targets(task)) == 2
    assert {t["file"] for t in run.targets(task)} == {"src/a.py", "src/b.py"}


def test_a_task_with_neither_form_is_refused_loudly():
    """A typo in tasks.toml must not silently produce a task that removes nothing.

    That would excise nothing, pass the control check trivially... no: it would
    make the control check FAIL to fail, and the trial would be recorded with
    `control_fails_as_expected` false. Better to refuse at load.
    """
    with pytest.raises(KeyError):
        run.targets({"name": "t", "tests": ["tests/"]})


def test_targets_are_returned_in_a_stable_order():
    """Excision order decides which file the stub lands in first; keep it fixed."""
    task = {
        "name": "t",
        "tests": [],
        "targets": [
            {"file": "src/z.py", "symbol": "z"},
            {"file": "src/a.py", "symbol": "a"},
        ],
    }
    assert [t["symbol"] for t in run.targets(task)] == ["z", "a"]


# --- the environment handed to the client --------------------------------


def test_codex_gets_its_api_key_from_the_backend():
    """Codex profiles declare `env_key = "CODEX_API_KEY"` and the harness must
    supply it.

    It did not, for the life of the project. Every Codex row until 2026-08-28
    was produced with the variable exported in the operator's interactive
    shell, so the harness silently depended on ambient state it neither set nor
    recorded. Unattended, Codex exits in 0.7 s with "Missing environment
    variable: CODEX_API_KEY" and the row lands as a model failure, which is
    what it looks like and is not what it is.
    """
    env = run.agent_env(
        {
            "base_url": "http://127.0.0.1:8000",
            "model": "m",
            "auth_token": "tok",
            "context_tokens": 1,
        }
    )
    assert env["CODEX_API_KEY"] == "tok"


def test_the_hosted_reference_keeps_its_ambient_auth():
    """No base_url means the operator's real login. Do not inject a token."""
    env = run.agent_env({"model": "claude-opus-5"})
    assert "CODEX_API_KEY" not in env or env.get("CODEX_API_KEY") != "tok"
    assert env["ANTHROPIC_MODEL"] == "claude-opus-5"


def test_a_local_backend_never_leaks_a_real_anthropic_key():
    env = run.agent_env(
        {
            "base_url": "http://127.0.0.1:8000",
            "model": "m",
            "auth_token": "tok",
            "context_tokens": 1,
        }
    )
    assert "ANTHROPIC_API_KEY" not in env
    assert env["ANTHROPIC_AUTH_TOKEN"] == "tok"


# --- recording the sampler on every backend (#36) -------------------------


def test_ollama_modelfile_parameters_are_recorded():
    """A modelfile that sets the sampler is the one case Ollama tells us about."""
    show = {"modelfile": "FROM x\nPARAMETER temperature 0.6\nPARAMETER top_p 0.95\n"}
    got = run.parse_ollama_show(show)
    assert got["sampling"] == {"temperature": "0.6", "top_p": "0.95"}
    assert got["sampling_source"] == "modelfile"


def test_an_empty_modelfile_records_that_defaults_apply_rather_than_nothing():
    """The case that caused #28 and #36.

    `ornith-1.5:35b` sets no PARAMETER lines, so Ollama's built-in defaults
    applied -- top_p 0.9, repeat_penalty 1.1 -- while llamacpp-up used 0.95 and
    never set repeat_penalty. Recording silence as silence is what made the
    confound invisible. An explicit "engine defaults, unrecorded" is a warning;
    a missing key is not.
    """
    got = run.parse_ollama_show({"modelfile": "FROM x\nTEMPLATE y\n"})
    assert got["sampling"] == {}
    # The string now also names WHICH engine rule applied: ollama#16471 changed
    # sampler precedence in 0.33.3, so a bare "engine defaults (unrecorded)"
    # described two different samplers either side of that release (#84).
    # It must still read as unrecorded -- naming the regime is not reading the
    # resolved values. test_ollama_sampler_regime.py pins the boundary.
    assert "unrecorded" in got["sampling_source"]
    assert got["sampling_source"].startswith("engine defaults")


def test_a_malformed_parameter_line_is_skipped_not_guessed():
    got = run.parse_ollama_show({"modelfile": "PARAMETER\nPARAMETER top_k 40\n"})
    assert got["sampling"] == {"top_k": "40"}


def test_a_show_response_without_a_modelfile_yields_nothing():
    assert run.parse_ollama_show({}) == {}
    assert run.parse_ollama_show({"modelfile": ""}) == {}


def test_ds4_records_that_its_sampler_is_unreported_not_that_it_is_absent():
    """ds4 exposes which parameters it accepts, never the values in force.

    `/v1/models` lists `supported_parameters`; there is no endpoint for the
    effective sampler, and the source carries two conflicting sets -- ds4.h has
    TOP_P 1.0 / MIN_P 0.05, ds4_cli.c overrides to 0.95 / 0.0 for CLI and agent
    paths. Which applies to the server cannot be settled by reading it.

    So the row records the ambiguity rather than a guess. #28 and #36 both came
    from a sampler nobody wrote down; a confident wrong value would be worse
    than an explicit unknown.
    """
    models = {
        "data": [
            {
                "id": "deepseek-v4-flash",
                "context_length": 100000,
                "supported_parameters": [
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "seed",
                ],
            }
        ]
    }
    got = run.parse_ds4_models(models)
    assert got["sampling"] == {}
    assert got["sampling_source"] == "engine defaults (not reported by ds4)"
    assert set(got["accepts_sampling"]) == {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
    }
    assert got["context_length"] == 100000


def test_a_models_response_from_something_else_is_ignored():
    """Ambiguity is ignored; a lone entry is not.

    This used to assert that a single `gpt-4` entry yielded {}, because the
    parser only accepted ids containing "ds4" or "deepseek". That rule is what
    #78 fixed: it also rejected `glm-5.3-flash` served by ds4, and every LM
    Studio model, so those rows carried an empty `servers` entry in silence.

    We choose the base_url, so a server answering with exactly one model is
    telling us what it serves and recording it is right. What must still be
    ignored is a response we cannot resolve to one model.
    """
    assert run.parse_ds4_models({"data": [{"id": "a"}, {"id": "b"}]}) == {}
    assert run.parse_ds4_models({}) == {}
    assert run.parse_ds4_models({"data": [{"id": "gpt-4"}]})["served_model_id"] == (
        "gpt-4"
    )


# --- a second target repository, in another language (#42) ----------------


def test_a_task_inherits_the_global_repo_when_it_names_none():
    """558 recorded rows name tasks defined against the global repo. Do not
    change what they mean."""
    cfg = {
        "repo": "~/git/gmail-archive",
        "base_commit": "56e55cc",
        "test_command": "uv run pytest -q",
    }
    got = run.task_target(cfg, {"name": "t"})
    assert got["repo"] == "~/git/gmail-archive"
    assert got["base_commit"] == "56e55cc"
    assert got["test_command"] == "uv run pytest -q"


def test_a_task_may_name_its_own_repo_and_test_command():
    cfg = {
        "repo": "~/git/gmail-archive",
        "base_commit": "56e55cc",
        "test_command": "uv run pytest -q",
    }
    task = {
        "name": "t",
        "repo": "~/git/monitor",
        "base_commit": "cbb85ca",
        "test_command": "swift test",
    }
    got = run.task_target(cfg, task)
    assert got["repo"] == "~/git/monitor"
    assert got["base_commit"] == "cbb85ca"
    assert got["test_command"] == "swift test"


def test_a_task_may_override_only_some_fields():
    cfg = {"repo": "~/git/a", "base_commit": "aaa", "test_command": "x"}
    got = run.task_target(cfg, {"name": "t", "base_commit": "bbb"})
    assert (got["repo"], got["base_commit"], got["test_command"]) == (
        "~/git/a",
        "bbb",
        "x",
    )


def test_excision_dispatches_on_file_extension():
    """Python goes through `ast`; Swift through the brace scanner. Choosing the
    wrong one does not crash, it finds nothing or cuts the wrong span."""
    assert run.exciser_for("src/gmail_archive/mbox.py").__name__ == "excise"
    assert run.exciser_for("Sources/MonitorCore/Downsample.swift").__name__ == "excise"
    # different modules, same function name -- check the module, not the name
    assert run.exciser_for("a.py").__module__ == "excise"
    assert run.exciser_for("a.swift").__module__ == "swift_excise"


def test_an_unsupported_language_is_refused_loudly():
    """Silently picking the Python parser for a .rs file would excise nothing
    and the control check would then pass, recording a broken task as valid."""
    with pytest.raises(ValueError, match="no excision support"):
        run.exciser_for("src/main.rs")


def test_the_summary_falls_back_to_stderr_when_stdout_is_empty():
    """Swift compile errors go to stderr and leave stdout empty.

    The first Swift failure recorded `pytest: "no output"` -- true, useless, and
    indistinguishable from a harness fault. The agent had written code that did
    not compile, which is a real and interesting failure, and the diagnosis was
    thrown away.
    """
    got = run.summarize_run("", "error: cannot find 'Buckets' in scope\n")
    assert "cannot find 'Buckets'" in got


def test_stdout_still_wins_when_present():
    got = run.summarize_run("17 passed in 0.07s\n", "some warning\n")
    assert got == "17 passed in 0.07s"


def test_both_empty_is_still_reported_rather_than_crashing():
    assert run.summarize_run("", "") == "no output"


def test_serving_ds4_root_is_a_git_tree_or_none() -> None:
    """Provenance must come from the running server, not from a default path.

    On 2026-08-31 the engine under test was a worktree (`~/git/ds4-main` at
    upstream/main) while the default pointed at the fork, so rows would have
    recorded an engine that was not running. This never raises: bad provenance
    is worth a warning, never a dead batch.
    """
    root = run.serving_ds4_root()
    assert root is None or (root / ".git").exists()


def test_serving_gguf_reports_a_real_file_or_none() -> None:
    """A row must be able to name the weights that produced it.

    `model` is a server-side alias: ds4 serves whatever GGUF it was started
    with regardless of the name requested, and on 2026-08-31 it advertised
    `glm-5.2*` while holding a GLM-5.3 file. Best-effort and never fatal.
    """
    info = run.serving_gguf()
    if info is None:
        return
    assert pathlib.Path(info["gguf_path"]).exists()
    assert info["gguf_bytes"] > 0
    assert info["server_argv"]


def test_metal_ceiling_is_an_int_or_none() -> None:
    """The ceiling decides whether a ~90 GiB model loads, and resets on reboot."""
    ceiling = run.metal_ceiling_mb()
    assert ceiling is None or isinstance(ceiling, int)


def test_prompts_doc_is_current() -> None:
    """PROMPTS.md must match what the harness actually sends.

    A published prompt that has drifted from the code is worse than none: it
    reports a benchmark nobody ran. Regenerate with
    `uv run python gen_prompts.py > PROMPTS.md`.
    """
    import subprocess

    here = pathlib.Path(__file__).parent
    doc = here / "PROMPTS.md"
    if not doc.exists():
        return
    fresh = subprocess.run(
        ["uv", "run", "python", "gen_prompts.py"],
        cwd=here,
        capture_output=True,
        text=True,
        check=False,
    )
    if fresh.returncode != 0:
        return
    assert fresh.stdout == doc.read_text(), (
        "PROMPTS.md is stale -- regenerate: uv run python gen_prompts.py > PROMPTS.md"
    )


# --- #67: the --dir contract -------------------------------------------------
#
# `opencode run` attaches to a persistent server, and that server holds its own
# working directory. Setting cwd= on the child process does nothing. There is no
# error when --dir is missing: the client runs, solves the task, and writes the
# answer into the server's directory, so the oracle reports a model failure.
# 64 published trials were wrong for this reason. These tests are the guard.


def _opencode_backend():
    return {"model": "qwen38fnq3", "opencode_model": "local/qwen"}


def test_opencode_is_told_where_to_work(tmp_path) -> None:
    argv = run.opencode_argv({"prompt": "go"}, _opencode_backend(), tmp_path, major=1)
    assert "--dir" in argv
    assert argv[argv.index("--dir") + 1] == str(tmp_path)


def test_opencode_refuses_to_run_without_a_worktree() -> None:
    """A missing --dir must fail loudly, not fall back to the server's cwd.

    The optional third parameter exists because the four argv builders share a
    signature. For OpenCode specifically, defaulting is the bug.
    """
    with pytest.raises(SystemExit, match="--dir"):
        run.opencode_argv({"prompt": "go"}, _opencode_backend(), None, major=1)


def test_the_directory_precedes_the_prompt() -> None:
    """--dir is a flag on `run`, so it cannot follow the positional prompt."""
    argv = run.opencode_argv({"prompt": "go"}, _opencode_backend(), "/w", major=1)
    assert argv.index("--dir") < argv.index("go")
    assert argv[-1] == "go"


# --- #263: the rest of the CLI contract --------------------------------------
#
# A new OpenCode major version is where the --dir failure comes back. The gate
# reads `opencode run --help` and refuses a batch whose argv uses a flag, or a
# --format value, that the installed client no longer lists.

_HELP_1_18 = """
      --format       format: default (formatted) or json (raw JSON events)
                                          [string] [choices: "default", "json"]
  -m, --model        model to use in the format of provider/model   [string]
      --dir          directory to run in, path on remote server if attaching
      --auto         auto-approve permissions that are not explicitly denied
"""


def test_the_current_help_satisfies_the_contract() -> None:
    assert run.opencode_cli_gaps(_HELP_1_18, major=1) == []


def test_a_dropped_flag_is_named() -> None:
    help_text = _HELP_1_18.replace("--dir ", "--cwd ")
    assert run.opencode_cli_gaps(help_text, major=1) == ["--dir"]


def test_a_dropped_format_value_is_named() -> None:
    help_text = _HELP_1_18.replace('"json"', '"jsonl"')
    assert run.opencode_cli_gaps(help_text, major=1) == ['--format "json"']


def test_the_contract_is_read_from_the_argv_builder() -> None:
    """The flag list is derived, not copied, so a flag added to opencode_argv
    is checked without anyone remembering to add it here."""
    for major in (1, 2):
        argv = run.opencode_argv({"prompt": "go"}, _opencode_backend(), "/w", major)
        flags = {a for a in argv if a.startswith("--")}
        assert flags == set(run.opencode_contract_flags(major))


def test_the_gate_refuses_only_for_opencode(monkeypatch) -> None:
    monkeypatch.setattr(run, "_opencode_run_help", lambda: "no flags here")
    monkeypatch.setattr(run, "installed_opencode_major", lambda: 1)
    assert run.opencode_cli_gate(["aider"]) is None
    why = run.opencode_cli_gate(["opencode"])
    assert why is not None and "--dir" in why


def test_the_gate_passes_when_the_help_cannot_be_read(monkeypatch) -> None:
    """No opencode binary is its own, louder failure at the first trial."""
    monkeypatch.setattr(run, "_opencode_run_help", lambda: None)
    assert run.opencode_cli_gate(["opencode"]) is None


def test_every_client_is_offered_the_worktree(tmp_path) -> None:
    """The builders share one signature, so a new client cannot silently
    lose the argument the way OpenCode silently ignored the cwd."""
    import inspect

    for name, (build, _parse) in run.CLIENTS.items():
        params = list(inspect.signature(build).parameters)
        assert params[2:3] == ["worktree"], f"{name} does not take a worktree"


# --- #74: Claude Code splits input across three fields --------------------
#
# `input_tokens` counts only the UNCACHED remainder. Against ds4 it read 0 for
# a prompt of 53,130 tokens, because everything was cache-created or cache-read.
# Cache reads are cheaper than fresh prefill but not free, and they are the
# whole subject of #64.


def test_prompt_tokens_sums_all_three_input_fields() -> None:
    usage = {
        "input_tokens": 0,
        "cache_creation_input_tokens": 26494,
        "cache_read_input_tokens": 26636,
    }
    assert run.claude_prompt_tokens(usage) == 53130


def test_a_plain_uncached_prompt_is_unchanged() -> None:
    assert run.claude_prompt_tokens({"input_tokens": 4200}) == 4200


def test_absent_usage_is_none_not_zero() -> None:
    """#29: absent must never be recorded as zero. A literal 0 is
    indistinguishable from a real measurement and gets averaged in."""
    assert run.claude_prompt_tokens({}) is None
    assert run.claude_prompt_tokens({"output_tokens": 100}) is None


def test_a_real_zero_is_still_zero() -> None:
    """Distinct from absent: the field was reported and said none."""
    assert run.claude_prompt_tokens({"input_tokens": 0}) == 0


def test_non_integer_values_are_ignored_not_summed() -> None:
    assert (
        run.claude_prompt_tokens({"input_tokens": None, "cache_read_input_tokens": 7})
        == 7
    )


def test_the_parser_keeps_the_split_for_later_analysis() -> None:
    """The total is what a row reports, but cache_read vs fresh prefill is the
    distinction #64 needs, so both are retained."""
    out = run.claude_parse(
        json.dumps(
            {
                "usage": {
                    "input_tokens": 0,
                    "cache_creation_input_tokens": 10,
                    "cache_read_input_tokens": 90,
                    "output_tokens": 5,
                }
            }
        )
    )
    assert out["input_tokens"] == 100
    assert out["uncached_input_tokens"] == 0
    assert out["cache_read_input_tokens"] == 90


def test_opencode_is_the_default_client() -> None:
    """2026-09-01: OpenCode is the default and usually the only client.

    Sweeping every client multiplies machine time across an axis that is
    already measured -- 11.1s Aider, 39.5s OpenCode, 189.6s Claude Code on one
    server for the same task -- and whose winner is fixed by the project's
    premise. The interesting axes are models and engines.
    """
    src = (pathlib.Path(__file__).parent / "run.py").read_text()
    assert 'clients = args.client or ["opencode"]' in src


# --- /v1/models selection (#78) -------------------------------------------
#
# The old parser matched the entry whose id contained "ds4" or "deepseek".
# That silently returned {} for GLM-5.3 (served by ds4 as `glm-5.3-flash`) and
# for LM Studio, so those rows carried an empty `servers` entry and nobody
# noticed. These pin the selection rule instead of the substring.


def test_openai_models_selects_the_id_the_backend_declares():
    models = {
        "data": [
            {"id": "deepseek-v4-flash", "context_length": 100000},
            {"id": "glm-5.3-flash", "context_length": 131072},
        ]
    }
    got = run.parse_openai_models(models, {"model": "glm-5.3-flash"})
    assert got["served_model_id"] == "glm-5.3-flash"
    assert got["context_length"] == 131072


def test_openai_models_reads_glm_which_the_substring_match_dropped():
    """The exact regression: ds4 serving GLM used to yield {}."""
    models = {"data": [{"id": "glm-5.3-flash", "context_length": 131072}]}
    assert run.parse_openai_models(models, {"model": "glm-5.3-flash"})


def test_openai_models_falls_back_to_a_lone_entry():
    """A server with one model needs no declaration to be identifiable."""
    models = {"data": [{"id": "qwen3.8-flash-next-ud", "quantization": "Q3_K_XL"}]}
    got = run.parse_openai_models(models, {"model": "something-else"})
    assert got["served_model_id"] == "qwen3.8-flash-next-ud"
    assert got["quantization"] == "Q3_K_XL"


def test_openai_models_refuses_to_guess_between_several():
    """Ambiguity must never resolve -- and it is no longer silence either.

    Attributing one model's context length to another is worse than an empty
    record: an empty record is visibly absent, a wrong one is not. So no entry
    is picked and no entry's fields are copied. But the advertisement itself
    is recorded (#78): a server that answered has identified itself even when
    its naming disagrees with the backend's, and the disagreement on the row
    is what lets a reader judge it.
    """
    models = {"data": [{"id": "a", "context_length": 1}, {"id": "b"}]}
    got = run.parse_openai_models(models, {"model": "c"})
    assert got["advertised_models"] == ["a", "b"]
    assert got["requested_model"] == "c"
    assert "context_length" not in got, "no entry's fields may be attributed"
    assert "served_model_id" not in got


def test_openai_models_selects_the_unique_prefix():
    """The kimat regression, from ds4-ivan-qwen38fn's send_models: the server
    advertises base aliases (qwen3.8-flash-next, -chat, -reasoner) while the
    backend names a quant suffix the listing never carries (-q4). The base
    alias is the one entry that prefixes it, so it is the entry; before this
    rule, 10/10 kimat rows came out unstamped against 10/10 shimmed rows on
    the same port."""
    models = {
        "data": [
            {"id": "qwen3.8-flash-next", "context_length": 131072},
            {"id": "qwen3.8-flash-next-chat", "context_length": 131072},
            {"id": "qwen3.8-flash-next-reasoner", "context_length": 131072},
        ]
    }
    got = run.parse_openai_models(models, {"model": "qwen3.8-flash-next-q4"})
    assert got["served_model_id"] == "qwen3.8-flash-next"
    assert got["context_length"] == 131072


def test_two_prefix_matches_stay_a_refusal_to_resolve():
    """The prefix rule must not decay into 'the first that prefixes'."""
    models = {
        "data": [
            {"id": "qwen3.8-flash-next", "context_length": 131072},
            {"id": "qwen3.8-flash-next-q4", "context_length": 4096},
        ]
    }
    got = run.parse_openai_models(models, {"model": "qwen3.8-flash-next-q4-chat"})
    assert "served_model_id" not in got
    assert "context_length" not in got, "neither entry's field may be attributed"
    assert got["requested_model"] == "qwen3.8-flash-next-q4-chat"


def test_an_alias_disagreement_is_recorded_not_resolved():
    """ds4's glm-dsa builds advertise glm-5.2 for glm-5.3 weights
    (ds4-glm53 send_models emits glm-5.2, -chat, -reasoner). Resolving one of
    those aliases would attribute its context length to a model that may not
    be the one serving. The disagreement itself is the identity -- record
    it."""
    models = {
        "data": [
            {"id": "glm-5.2", "context_length": 131072},
            {"id": "glm-5.2-chat", "context_length": 131072},
            {"id": "glm-5.2-reasoner", "context_length": 131072},
        ]
    }
    got = run.parse_openai_models(models, {"model": "glm-5.3-flash"})
    assert got["advertised_models"] == ["glm-5.2", "glm-5.2-chat", "glm-5.2-reasoner"]
    assert got["requested_model"] == "glm-5.3-flash"
    assert "context_length" not in got


def test_mtplxs_single_entry_is_the_identity():
    """mtplx's /v1/models returns one chat entry naming the loaded model, so
    the exact id selects it. 22 rows from before the parser rewrite carried
    no server identity at all."""
    models = {
        "data": [
            {
                "id": "mtplx-qwen38-27b-optimized-speed",
                "context_length": 131072,
                "max_context_length": 131072,
                "max_model_len": 131072,
                "owned_by": "mtplx",
            }
        ]
    }
    got = run.parse_openai_models(models, {"model": "mtplx-qwen38-27b-optimized-speed"})
    assert got["served_model_id"] == "mtplx-qwen38-27b-optimized-speed"
    assert got["context_length"] == 131072
    assert got["max_context_length"] == 131072


def test_lm_studios_embedding_sibling_does_not_defeat_the_exact_match():
    """`lms ls` shows the LLM beside an embedding model, and /v1/models lists
    both. The exact id must win even when it is not the only entry, or the
    embedding sibling turns a healthy listing into ambiguity."""
    models = {
        "data": [
            {
                "id": "qwen3.8-flash-next-ud",
                "quantization": "Q3_K_XL",
                "arch": "qwen4exp",
                "max_context_length": 131072,
            },
            {"id": "text-embedding-nomic-embed-text-v1.5", "object": "embedding"},
        ]
    }
    got = run.parse_openai_models(models, {"model": "qwen3.8-flash-next-ud"})
    assert got["served_model_id"] == "qwen3.8-flash-next-ud"
    assert got["quantization"] == "Q3_K_XL"
    assert got["arch"] == "qwen4exp"
    assert got["max_context_length"] == 131072
    assert "text-embedding" not in got


def test_openai_models_keeps_lmstudio_build_fields():
    models = {
        "data": [
            {
                "id": "qwen3.8-flash-next-ud",
                "quantization": "Q3_K_XL",
                "arch": "qwen4exp",
                "publisher": "unsloth",
                "max_context_length": 131072,
            }
        ]
    }
    got = run.parse_openai_models(models, {"model": "qwen3.8-flash-next-ud"})
    assert got["publisher"] == "unsloth"


def test_openai_models_handles_nothing():
    assert run.parse_openai_models({}, {"model": "x"}) == {}
    assert run.parse_openai_models(None, {"model": "x"}) == {}
    assert run.parse_openai_models({"data": []}, {"model": "x"}) == {}


def test_models_url_names_the_real_server_behind_a_get_blind_shim(serves):
    """ds4_claude_shim answers POST only, so a GET to base_url dies against
    the shim while the upstream was perfectly askable (#78) -- the same gap
    props_url exists for."""
    serves.payload = {"data": [{"id": "glm-5.3-flash", "context_length": 100000}]}
    got = run.probe_openai_models(
        {
            "base_url": "http://127.0.0.1:8100",
            "models_url": "http://127.0.0.1:8000",
            "model": "glm-5.3-flash",
        }
    )
    # probe_openai_models passes a Request, not a bare string, to urlopen.
    assert serves.url.full_url == "http://127.0.0.1:8000/v1/models"
    assert got["served_model_id"] == "glm-5.3-flash"


# --- an unstamped backend refuses the run (#78) ------------------------------
#
# Every gap in the server-identity record arrived the same way: a backend was
# added, no probe covered it, and the rows came out unstamped in silence. The
# refusal is the fix; the escape exists so it cannot be switched off under
# time pressure, and it must leave a trace on the row.


def _no_identity(monkeypatch):
    """A backend no probe can name. The route and strip lookups are stubbed
    too, so the test reads no records this machine happens to have."""
    monkeypatch.setattr(run, "probe_server", lambda b: {})
    monkeypatch.setattr(run, "probe_ollama", lambda b: {})
    monkeypatch.setattr(run, "probe_openai_models", lambda b: {})
    monkeypatch.setattr(ds4_route, "route_for", lambda port, **kw: "unrecorded")
    monkeypatch.setattr(shim_strip, "strip_for", lambda port, **kw: None)


def test_a_backend_no_probe_answers_refuses_the_run(monkeypatch):
    """The point of #78: a row that cannot name the engine that served it
    must not be published. MTPLX ran 22 such trials; this is what stops the
    next one."""
    _no_identity(monkeypatch)
    backends = {"mtplx": {"base_url": "http://127.0.0.1:8010", "model": "x"}}
    with pytest.raises(SystemExit) as raised:
        run.capture_versions({"base_commit": "abc"}, backends)
    assert "mtplx" in str(raised.value)
    assert "#78" in str(raised.value)


def test_allow_unstamped_records_the_gap_on_the_row(monkeypatch):
    """The escape exists because a refusal that fires on a working
    configuration gets switched off (#148's rule). It must leave a trace:
    after this change `servers_unidentified` can only exist on a row whose
    run passed --allow-unstamped. An escape that leaves no trace is the gap
    wearing a flag."""
    _no_identity(monkeypatch)
    backends = {"mtplx": {"base_url": "http://127.0.0.1:8010", "model": "x"}}
    got = run.capture_versions({"base_commit": "abc"}, backends, allow_unstamped=True)
    assert got["servers_unidentified"] == ["mtplx"]
    assert "servers" not in got


def test_a_hosted_backend_is_not_unstamped(monkeypatch):
    """No base_url means the hosted API -- pinned by name, not probed. It
    must not read as a local server we failed to identify."""
    _no_identity(monkeypatch)
    got = run.capture_versions(
        {"base_commit": "abc"}, {"opus5": {"model": "claude-opus-5"}}
    )
    assert "servers_unidentified" not in got
    assert got["hosted_unpinned"] == ["opus5"]


# --- the tensor gate (#78) ---------------------------------------------------
#
# llama.cpp#27461 shipped a build where the Metal tensor API failed on every
# M5 and prefill quietly ran on the wrong units. Preflight logged that line
# for weeks; #149 wrote the lesson about log lines nobody reads as warnings.


def test_the_tensor_gate_refuses_only_a_confirmed_off(monkeypatch):
    monkeypatch.setattr(preflight, "metal_tensor_api", lambda *a, **k: False)
    backends = {"llamacpp": {"base_url": "http://127.0.0.1:8020", "model": "x"}}
    why = run.tensor_gate(backends)
    assert why is not None
    assert "tensor API" in why


def test_an_unknown_tensor_state_never_refuses(monkeypatch):
    """None means no llama.cpp binary, no Metal, or a probe that failed. A
    gate that fires on a working configuration gets switched off under time
    pressure (#148's rule)."""
    monkeypatch.setattr(preflight, "metal_tensor_api", lambda *a, **k: None)
    backends = {"llamacpp": {"base_url": "http://127.0.0.1:8020", "model": "x"}}
    assert run.tensor_gate(backends) is None


def test_the_tensor_gate_leaves_non_llamacpp_runs_alone(monkeypatch):
    """A ds4 or Ollama run has no stake in llama.cpp's kernels."""
    monkeypatch.setattr(preflight, "metal_tensor_api", lambda *a, **k: False)
    assert run.tensor_gate({"ds4": {"base_url": "http://127.0.0.1:8000"}}) is None


def test_the_shims_port_counts_as_llamacpp(monkeypatch):
    """The gate must see through :11500 to the llama.cpp server it fronts,
    the way the llamacpp_head block in capture_versions does."""
    monkeypatch.setattr(preflight, "metal_tensor_api", lambda *a, **k: False)
    backends = {"llamacppshim": {"base_url": "http://127.0.0.1:11500", "model": "x"}}
    assert run.tensor_gate(backends) is not None


# --- engine versions the row was missing (#78) -------------------------------


def test_an_mtplx_backend_records_the_engine_version(monkeypatch):
    """`mtplx --version` for the engine behind :8010, the way `ollama
    --version` covers :11434."""
    _no_identity(monkeypatch)
    monkeypatch.setattr(
        run,
        "run",
        lambda *a, **k: types.SimpleNamespace(
            stdout="mtplx 2.7.2 (2.7.2)\n", stderr="", returncode=0
        ),
    )
    got = run.capture_versions(
        {"base_commit": "abc"},
        {"mtplx": {"base_url": "http://127.0.0.1:8010", "model": "mtplx-x"}},
        allow_unstamped=True,
    )
    assert got["mtplx"] == "mtplx 2.7.2 (2.7.2)"


def test_lm_studios_selected_runtimes_reach_the_row(monkeypatch):
    """The app version has no CLI source, so the selected runtimes are the
    identity the backend comparison turns on: LM Studio is a wrapper whose
    runtime is llama.cpp, so the runtime is the build the rows must name.
    The checkmark marks a selected runtime, and only selected lines count."""
    _no_identity(monkeypatch)
    table = (
        "LLM ENGINE                             SELECTED    MODEL FORMAT\n"
        "llama.cpp-mac-arm64-advsimd@2.33.0       ✓           GGUF    \n"
        "llama.cpp-mac-arm64-advsimd@2.32.0                   GGUF    \n"
        "mlx-llm-mac-arm64-advsimd@1.11.0         ✓           MLX     \n"
    )
    monkeypatch.setattr(
        run,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout=table, stderr="", returncode=0),
    )
    got = run.capture_versions(
        {"base_commit": "abc"},
        {
            "lms": {
                "base_url": "http://127.0.0.1:1234",
                "model": "qwen3.8-flash-next-ud",
            }
        },
        allow_unstamped=True,
    )
    assert got["lmstudio_runtimes"] == (
        "llama.cpp-mac-arm64-advsimd@2.33.0, mlx-llm-mac-arm64-advsimd@1.11.0"
    )


# --- retired backends -----------------------------------------------------


def test_retired_backends_are_documented_not_deleted():
    """LM Studio is retired but its config must survive.

    27 rows in results.jsonl name these backends. Deleting the blocks would
    leave those rows unexplainable -- which sampler, which context length,
    which deviations from LM Studio's defaults. The config is the record.
    """
    cfg = tomllib.loads((HERE / "tasks.toml").read_text())
    retired = {k: v for k, v in cfg["backend"].items() if v.get("retired")}
    assert "qwen38fnq3lms" in retired
    for name, backend in retired.items():
        assert backend.get("description"), name
        assert isinstance(backend["retired"], str) and backend["retired"], name


# --- one file, one machine (#20) ------------------------------------------


def test_foreign_hardware_is_detected():
    """The near-miss: a Linux run appended 13 rows to the Mac's results file."""
    rows = [
        {"env": {"arch": "arm64", "cpu": "Apple M5 Max"}},
        {"env": {"arch": "x86_64", "cpu": "AMD Ryzen 9 7900X 12-Core Processor"}},
    ]
    facts: dict[str, object] = {"arch": "arm64", "cpu": "Apple M5 Max"}
    assert results.foreign_hardware(rows, facts) == {
        ("x86_64", "AMD Ryzen 9 7900X 12-Core Processor")
    }


def test_same_hardware_is_not_foreign():
    rows = [{"env": {"arch": "arm64", "cpu": "Apple M5 Max"}}] * 3
    facts: dict[str, object] = {"arch": "arm64", "cpu": "Apple M5 Max"}
    assert results.foreign_hardware(rows, facts) == set()


def test_rows_that_do_not_say_are_not_treated_as_foreign():
    """979 existing rows predate machine_facts; they must not trip the guard.

    An unstamped row is unknown, not different. Refusing to run against the
    project's entire history would make the guard the first thing anyone
    disabled.
    """
    rows: list[dict[str, Any]] = [{"env": {"claude": "2.1.252"}}, {"env": {}}, {}]
    facts: dict[str, object] = {"arch": "arm64", "cpu": "Apple M5 Max"}
    assert results.foreign_hardware(rows, facts) == set()


def test_the_guard_is_inert_when_this_machine_is_unknown():
    """If we cannot identify ourselves we cannot accuse anyone else."""
    rows = [{"env": {"arch": "x86_64", "cpu": "Ryzen"}}]
    assert results.foreign_hardware(rows, {}) == set()


def test_dry_run_reports_a_script_task_without_crashing(tmp_path, monkeypatch):
    """--dry-run raised UnboundLocalError on every script task.

    `summary` is bound only inside the excision branch, and the dry-run log
    line named it unconditionally. Script tasks have no excision, so the one
    path that exists to verify a task before spending an agent on it crashed
    for the whole class -- since the class was added, because nobody ran a dry
    run on one.
    """
    source = (HERE / "run.py").read_text()
    assert 'summary if not is_script else "script task; no control to check"' in source


def _registered_tiers() -> set[str]:
    """The tiers the machine registry declares, rather than a literal here.

    This was a hardcoded set and it drifted: the cluster's `gb10-spark-x2`
    existed in `scripts/machines.py` and a backend carrying it failed this
    test as an "unknown tier". Reading the registry means adding a machine
    costs a registry entry and nothing else, which is #292's point.
    """
    import sys

    sys.path.insert(0, str(HERE.parent.parent / "scripts"))
    import machines

    return {m.tier for m in machines.MACHINES if m.tier}


TIERS = _registered_tiers()


def test_tiered_backends_are_out_of_the_default_matrix():
    """Another machine's backends must not run here by default.

    Their config belongs in the repo -- it is the record of how the desktop's
    rows were made, and it lived in an untracked /tmp file before that. But a
    tier names hardware this machine is not, so it cannot be in the default
    matrix. `--backend` still selects one, on the machine that can serve it.
    """
    cfg = tomllib.loads((HERE / "tasks.toml").read_text())
    tiered = {k: v for k, v in cfg["backend"].items() if v.get("tier")}
    assert tiered, "expected the desktop tier to be configured"
    # One tier per machine that is not the machine this repo's default matrix
    # assumes. This was `== "desktop-3080ti"` while the 3080 Ti was the only
    # other box; the DGX Spark is the second, and #292's whole point is that a
    # third should cost a tier name rather than a branch. Still a closed set, so
    # a typo is caught -- it just is not a single value any more.
    for name, backend in tiered.items():
        assert backend["tier"] in TIERS, f"{name}: unknown tier {backend['tier']!r}"
        assert backend.get("opencode_model"), name


def test_every_ollama_backend_declares_an_opencode_model():
    """A backend with no opencode_model cannot be run by our only client.

    #69: an undeclared model exits in 0.6s and the row records a model failure.
    The same shape as a missing backend block -- installed is not testable.
    """
    cfg = tomllib.loads((HERE / "tasks.toml").read_text())
    missing = sorted(
        name
        for name, b in cfg["backend"].items()
        if (b.get("base_url") or "").endswith(":11434")
        and not b.get("retired")
        and not b.get("opencode_model")
    )
    assert not missing, f"Ollama backends with no opencode_model: {missing}"


# --- the oracle's own bounds (#82) ----------------------------------------


def test_the_oracle_has_its_own_deadline():
    """It used to inherit the agent's --timeout of 1800s.

    A passing excision oracle finishes in about 0.1s. Handing it the agent's
    budget let a runaway test run hold 49 GB for half an hour before anything
    would have stopped it. Script tasks already used GATE_TIMEOUT; only the
    excision path did not.
    """
    assert run.ORACLE_TIMEOUT <= 300
    source = (HERE / "run.py").read_text()
    assert 'task["tests"], ORACLE_TIMEOUT, target["test_command"]' in source


def test_peak_rss_is_recorded_and_plausible():
    """A pathological implementation is invisible to a binary oracle.

    `gemma426` wrote a `scan` that made the oracle allocate 49 GB. Nothing in
    the row said so. Peak RSS is one call and turns that into a column.
    """
    got = run.peak_child_rss_gib()
    assert isinstance(got, float)
    assert 0.0 <= got < 1024.0


def test_peak_rss_uses_the_right_unit_per_platform(monkeypatch):
    """ru_maxrss is bytes on macOS and kilobytes on Linux.

    Getting this backwards would report 49 GB as 0.05, or 0.05 GB as 48,000 --
    either way the column would be useless in exactly the case it exists for.
    """

    class Fake:
        ru_maxrss = 2 * 1024**3  # 2 GiB expressed in bytes

    monkeypatch.setattr(resource, "getrusage", lambda who: Fake())
    monkeypatch.setattr(sys, "platform", "darwin")
    assert run.peak_child_rss_gib() == 2.0

    class FakeLinux:
        ru_maxrss = 2 * 1024**2  # 2 GiB expressed in kB

    monkeypatch.setattr(resource, "getrusage", lambda who: FakeLinux())
    monkeypatch.setattr(sys, "platform", "linux")
    assert run.peak_child_rss_gib() == 2.0


def test_the_results_path_is_an_option():
    """The hardware guard's error message told people to use --results.

    It did not exist. An error that gives impossible advice is worse than a
    bare refusal: it sends the reader looking for a flag, and the real fix --
    a per-machine results file (#85) -- stays invisible.
    """
    source = (HERE / "run.py").read_text()
    assert '"--results"' in source
    assert "finish_row(r, bname, backend, headroom, args.results" in source
    assert "results.write_row(r, results_path)" in source
    assert "results.trials(args.results)" in source
    # The guard must test the file being written, not a hardcoded default.
    assert "results.trials(RESULTS)" not in source


def test_a_missing_results_file_is_an_empty_history(tmp_path):
    """The first run on a new machine writes to a file that does not exist.

    load() raised FileNotFoundError, so the desktop's first real run crashed
    after its smoke gate had already passed -- the most expensive place to
    discover it.
    """
    assert results.load(tmp_path / "nope.jsonl") == []
    assert results.trials(tmp_path / "nope.jsonl") == []


def test_write_row_creates_the_machine_directory(tmp_path):
    """A per-machine run must need no setup step someone can forget."""
    target = tmp_path / "hardware" / "Some-Machine" / "results.jsonl"
    row = {
        "schema_version": 2,
        "task": "t",
        "backend": "b",
        "client": "opencode",
        "trial": 1,
    }
    results.write_row(dict(row), target)
    assert target.exists()
    assert len(results.load(target)) == 1


def test_odd_trials_run_the_backends_in_order():
    """#130: position bias is real, so the order must not be constant."""
    backends: dict[str, dict[str, Any]] = {"a": {}, "b": {}, "c": {}}
    assert [n for n, _ in run.trial_order(backends, 1)] == ["a", "b", "c"]
    assert [n for n, _ in run.trial_order(backends, 3)] == ["a", "b", "c"]


def test_even_trials_reverse_the_backends():
    backends: dict[str, dict[str, Any]] = {"a": {}, "b": {}, "c": {}}
    assert [n for n, _ in run.trial_order(backends, 2)] == ["c", "b", "a"]


def test_no_backend_holds_the_last_position_in_every_trial():
    """The bias lands on whichever arm always runs last. None may."""
    backends: dict[str, dict[str, Any]] = {"a": {}, "b": {}}
    last = {run.trial_order(backends, t)[-1][0] for t in (1, 2, 3, 4)}
    assert last == {"a", "b"}


def test_ordering_does_not_drop_or_duplicate_a_backend():
    backends: dict[str, dict[str, Any]] = {"a": {}, "b": {}, "c": {}, "d": {}}
    for trial in range(1, 6):
        names = [n for n, _ in run.trial_order(backends, trial)]
        assert sorted(names) == ["a", "b", "c", "d"]


def test_a_single_backend_is_unaffected_by_alternation():
    backends: dict[str, dict[str, Any]] = {"only": {}}
    for trial in (1, 2, 3):
        assert [n for n, _ in run.trial_order(backends, trial)] == ["only"]


def test_the_stack_capture_records_which_ollama_was_installed(monkeypatch):
    """#84: 0.33.3 changed sampler precedence, so the build has to be on the
    row. The regime string names the rule; this names what applied it."""
    monkeypatch.setattr(
        run,
        "run",
        lambda *a, **k: types.SimpleNamespace(
            stdout="0.33.3\n", stderr="", returncode=0
        ),
    )
    env = run.capture_versions({"base_commit": "abc"}, {})
    assert env["ollama"] == "0.33.3"


def test_the_suite_runner_takes_the_machine_lock():
    """#133: a batch runs for hours and spends part of it with no server up,
    where a process scan truthfully reports "all clear"."""
    source = pathlib.Path(run.__file__).read_text()
    assert "acquire_lock" in source
    assert "atexit.register" in source
    assert "--no-lock" in source


def test_the_resolved_sampler_is_read_from_model_info(monkeypatch):
    """#84: /api/show carries the GGUF's own KVs, so the numbers actually in
    force from ollama 0.33.3 on are readable without a GGUF path."""
    show = {
        "modelfile": "FROM /blobs/sha256-abc\n",
        "model_info": {
            "general.architecture": "llama",
            "general.sampling.temp": 1,
            "general.sampling.top_k": 20,
            "general.sampling.top_p": 0.95,
        },
    }
    got = run.parse_ollama_show(show, ollama_version="0.33.3")
    assert got["sampling"] == {"temp": 1, "top_k": 20, "top_p": 0.95}
    assert "model-authored" in got["sampling_source"]
    assert "unrecorded" not in got["sampling_source"]


def test_before_0_33_3_the_declared_sampler_is_named_as_overridden():
    """Pre-0.33.3 the built-ins win, so recording the declared numbers as if
    they ran would be a lie about that row (#84)."""
    show = {
        "modelfile": "FROM /blobs/sha256-abc\n",
        "model_info": {"general.sampling.top_p": 0.95},
    }
    got = run.parse_ollama_show(show, ollama_version="0.33.2")
    assert got["sampling"] == {}
    assert "unrecorded" in got["sampling_source"]
    assert "overridden" in got["sampling_source"]
    assert "0.95" in got["sampling_source"]


def test_a_modelfile_parameter_still_outranks_the_gguf():
    """Precedence 2 beats precedence 3 either side of the boundary."""
    show = {
        "modelfile": "FROM /x\nPARAMETER top_p 0.9\n",
        "model_info": {"general.sampling.top_p": 0.95},
    }
    got = run.parse_ollama_show(show, ollama_version="0.33.3")
    assert got["sampling"] == {"top_p": "0.9"}
    assert got["sampling_source"] == "modelfile"


def test_a_model_that_declares_nothing_says_so():
    show = {"modelfile": "FROM /x\n", "model_info": {"general.architecture": "llama"}}
    got = run.parse_ollama_show(show, ollama_version="0.33.3")
    assert got["sampling"] == {}
    assert "declares no sampler" in got["sampling_source"]


def test_model_declared_sampling_strips_the_prefix_and_ignores_the_rest():
    assert run.model_declared_sampling(
        {"model_info": {"general.sampling.top_k": 20, "general.architecture": "x"}}
    ) == {"top_k": 20}
    assert run.model_declared_sampling({}) == {}
    assert run.model_declared_sampling({"model_info": None}) == {}


def test_absent_model_info_is_not_read_as_declaring_nothing():
    """#84: "we could not see" and "it declares nothing" are different facts,
    and the pre-existing regime test was right to protect the distinction."""
    got = run.parse_ollama_show({"modelfile": "FROM x\n"}, ollama_version="0.33.3")
    assert "model_info absent" in got["sampling_source"]
    assert "declares no sampler" not in got["sampling_source"]


def test_prepare_env_reports_a_missing_pyproject_rather_than_pretending(tmp_path):
    """A checkout with no project is a runnable trial; the row must say so."""
    got = run.prepare_env(tmp_path)
    assert got["env_prepared"] is False
    assert "pyproject" in got["env_reason"]


def test_prepare_env_records_success(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    got = run.prepare_env(tmp_path)
    assert got == {"env_prepared": True, "env_reason": "uv sync --frozen"}


def test_a_stale_lockfile_is_reported_not_silently_resolved(tmp_path, monkeypatch):
    """--frozen refuses on a stale lock. Falling back to a resolve would
    install versions the lockfile does not pin and change the environment
    under the comparison."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(
            returncode=2, stdout="", stderr="error: lockfile is out of date\n"
        ),
    )
    got = run.prepare_env(tmp_path)
    assert got["env_prepared"] is False
    assert "out of date" in got["env_reason"]


def test_prepare_env_never_raises(tmp_path, monkeypatch):
    """A trial that already cost twenty minutes must not die on setup."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")

    def boom(*a, **k):
        raise OSError("uv is not installed")

    monkeypatch.setattr(subprocess, "run", boom)
    got = run.prepare_env(tmp_path)
    assert got["env_prepared"] is False
    assert "uv is not installed" in got["env_reason"]


def test_the_flag_exists_and_defaults_to_preparing():
    """Preparing is the new default; the old behavior needs asking for."""
    source = pathlib.Path(run.__file__).read_text()
    assert "--no-prepare-env" in source
    assert (
        inspect.signature(run.one_trial).parameters["prepare_env_first"].default is True
    )


# ---------------------------------------------------------------------------
# #112: a transcript that is overwritten is evidence that cannot be recovered.


def _save(tmp_path, name, stdout):
    result: dict = {}
    run.save_transcript(tmp_path, name, stdout, "", result)
    return result


def test_a_second_sweep_does_not_destroy_the_first_transcript(tmp_path):
    """#112's pre-remedy transcripts were lost exactly this way: later sweeps
    wrote the same filenames into the same directory, and the before-side of
    the only question the issue asks became unrecoverable."""
    first = _save(tmp_path, "mbox-scan-1", '{"a": 1}')
    second = _save(tmp_path, "mbox-scan-1", '{"b": 2}')
    assert pathlib.Path(first["client_log"]).read_text() == '{"a": 1}'
    assert pathlib.Path(second["client_log"]).read_text() == '{"b": 2}'
    assert first["client_log"] != second["client_log"]


def test_the_rewritten_transcript_says_it_was_displaced(tmp_path):
    _save(tmp_path, "mbox-scan-1", "one")
    second = _save(tmp_path, "mbox-scan-1", "two")
    assert second.get("client_log_collision") is True


def test_writing_identical_content_twice_does_not_multiply_files(tmp_path):
    """A re-run that produced the same bytes is not new evidence."""
    _save(tmp_path, "mbox-scan-1", "same")
    _save(tmp_path, "mbox-scan-1", "same")
    assert len(list(tmp_path.glob("mbox-scan-1*.jsonl"))) == 1


def test_a_third_collision_gets_its_own_name(tmp_path):
    _save(tmp_path, "t", "a")
    _save(tmp_path, "t", "b")
    third = _save(tmp_path, "t", "c")
    assert pathlib.Path(third["client_log"]).read_text() == "c"
    assert len(list(tmp_path.glob("t*.jsonl"))) == 3


def test_the_first_write_is_not_marked_as_a_collision(tmp_path):
    assert _save(tmp_path, "t", "a").get("client_log_collision") is not True


# ---------------------------------------------------------------------------
# #103: a transcript filename carries no run identity, so a re-run of the same
# cell under a different client or harness overwrites the evidence. #112 kept
# the earlier file behind a numeric suffix; the run tag names *which* run each
# transcript belongs to, which the suffix cannot.


def test_transcript_run_tag_names_client_version_and_harness_commit():
    tag = run.transcript_run_tag(
        {"opencode": "1.18.31", "harness_head": "fbd9da6"},
        "opencode",
        when=time.gmtime(0),
    )
    assert tag == "1.18.31-fbd9da6-19700101T000000Z"


def test_transcript_run_tag_sanitizes_spaces_and_parens():
    tag = run.transcript_run_tag(
        {"claude": "2.1.277 (Claude Code)", "harness_head": "abc1234"},
        "claude",
        when=time.gmtime(0),
    )
    assert tag == "2.1.277_Claude_Code-abc1234-19700101T000000Z"


def test_transcript_run_tag_marks_missing_identity_unknown():
    tag = run.transcript_run_tag({}, "opencode", when=time.gmtime(0))
    assert tag == "unknown-unknown-19700101T000000Z"


def test_a_run_tag_keeps_two_runs_of_the_same_cell_apart(tmp_path):
    """The #103 failure: ornith measured on 1.18.26 then 1.18.27 ninety
    minutes apart, and the second run overwrote all twelve transcripts. With
    the run tag in the name, each run's transcript stands on its own -- no
    numeric #112 suffix needed, and each says which run produced it."""
    r1: dict = {}
    r2: dict = {}
    run.save_transcript(
        tmp_path,
        "mbox-scan-1",
        '{"a": 1}',
        "",
        r1,
        run_tag="1.18.26-aaa1111-20260902T100000Z",
    )
    run.save_transcript(
        tmp_path,
        "mbox-scan-1",
        '{"b": 2}',
        "",
        r2,
        run_tag="1.18.27-aaa1111-20260902T113000Z",
    )
    assert pathlib.Path(r1["client_log"]).read_text() == '{"a": 1}'
    assert pathlib.Path(r2["client_log"]).read_text() == '{"b": 2}'
    assert r1["client_log"] != r2["client_log"]
    assert "1.18.26" in pathlib.Path(r1["client_log"]).name
    assert "1.18.27" in pathlib.Path(r2["client_log"]).name
    assert r2.get("client_log_collision") is not True
    assert ".2.jsonl" not in pathlib.Path(r2["client_log"]).name


def test_one_trial_passes_the_run_tag_to_save_transcript():
    """Wiring guard: the identity must reach the filename, not just exist."""
    source = pathlib.Path(run.__file__).read_text()
    assert "transcript_run_tag(" in source
    assert "run_tag=run_tag" in source


# ---------------------------------------------------------------------------
# A live run owns its stashed repositories. Restoring them under it destroys
# the real checkout -- measured 2026-09-04, and it took the operator's repo
# with it.


def _marker(tmp_path, monkeypatch, pid: int):
    export, real = tmp_path / "repo", tmp_path / "repo-real"
    real.mkdir()
    (real / "keep.txt").write_text("the real checkout")
    export.mkdir()
    (export / "export.txt").write_text("the excised export")
    marker = tmp_path / "stash.json"
    marker.write_text(
        json.dumps({"moved": [{"export": str(export), "real": str(real)}], "pid": pid})
    )
    monkeypatch.setattr(run, "STASH_MARKER", marker)
    return export, real, marker


def test_a_stash_owned_by_a_live_other_process_is_not_restored(tmp_path, monkeypatch):
    """preflight calls this. Running it during a live batch used to rmtree the
    export and unstash the real repo underneath the running harness, which
    then destroyed the real checkout on its next trial."""
    export, real, marker = _marker(tmp_path, monkeypatch, pid=1)  # pid 1 is alive
    assert run.restore_targets() == []
    assert real.exists(), "the real checkout must stay stashed"
    assert (export / "export.txt").exists(), "the export must not be removed"
    assert marker.exists(), "the marker belongs to the live owner"


def test_a_stash_owned_by_a_dead_process_is_restored(tmp_path, monkeypatch):
    """The case this function exists for: a run killed mid-batch."""
    export, real, marker = _marker(tmp_path, monkeypatch, pid=2_000_000)
    assert run.restore_targets() == [export.name]
    assert (export / "keep.txt").exists()
    assert not real.exists()
    assert not marker.exists()


def test_our_own_stash_is_restored(tmp_path, monkeypatch):
    """atexit runs inside the owning process; it must still restore."""
    export = _marker(tmp_path, monkeypatch, pid=os.getpid())[0]
    assert run.restore_targets() == [export.name]
    assert (export / "keep.txt").exists()


def test_a_marker_with_no_pid_is_restored(tmp_path, monkeypatch):
    """Markers written before the pid was recorded must stay recoverable."""
    export, _real, marker = _marker(tmp_path, monkeypatch, pid=os.getpid())
    marker.write_text(json.dumps({"moved": json.loads(marker.read_text())["moved"]}))
    assert run.restore_targets() == [export.name]


def test_a_kill_between_the_rename_and_the_marker_is_recoverable(tmp_path, monkeypatch):
    """The marker used to be written after every rename, leaving a window where
    the repositories were moved and nothing on disk said so."""
    marker = tmp_path / "stash.json"
    monkeypatch.setattr(run, "STASH_MARKER", marker)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.txt").write_text("real")
    seen: list[bool] = []
    original = pathlib.Path.rename

    def watched(self, target):
        # At the moment of the rename, the map must already exist on disk.
        seen.append(marker.exists())
        return original(self, target)

    monkeypatch.setattr(pathlib.Path, "rename", watched)
    run.stash_targets([(str(repo), "abc1234")])
    assert seen == [True], "the marker must be written before the rename"


def test_a_partial_restore_keeps_the_marker_for_the_rest(tmp_path, monkeypatch):
    """A missing -real is exactly when the map matters; deleting it there makes
    the un-restored entries unrecoverable."""
    marker = tmp_path / "stash.json"
    good_export, good_real = tmp_path / "a", tmp_path / "a-real"
    good_real.mkdir()
    gone_export, gone_real = tmp_path / "b", tmp_path / "b-real"
    marker.write_text(
        json.dumps(
            {
                "moved": [
                    {"export": str(good_export), "real": str(good_real)},
                    {"export": str(gone_export), "real": str(gone_real)},
                ],
                "pid": 2_000_000,
            }
        )
    )
    monkeypatch.setattr(run, "STASH_MARKER", marker)
    assert run.restore_targets() == [good_export.name]
    assert marker.exists(), "the unrestored entry must stay on the map"
    left = json.loads(marker.read_text())["moved"]
    assert [m["export"] for m in left] == [str(gone_export)]


# --- where one_trial looks for the parked checkout (#54, 846ec66) -----------


def _tiny_repo(tmp_path):
    """A real one-commit repo: build_checkout archives from it with git."""
    repo = tmp_path / "monitor"
    repo.mkdir()
    (repo / "mod.py").write_text("def target_fn():\n    return 1\n")
    run.git(["init", "-q", "-b", "main"], repo)
    run.git(["add", "-A"], repo)
    run.git(
        [
            "-c",
            "user.email=bench@local",
            "-c",
            "user.name=bench",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        repo,
    )
    # ensure_pristine refuses a commit reachable from no origin/* ref, and a
    # legacy setup_targets call runs it on this fixture.
    run.git(["update-ref", "refs/remotes/origin/main", "HEAD"], repo)
    return repo, run.git(["rev-parse", "HEAD"], repo)


def test_parked_checkout_finds_the_stash_root_copy(tmp_path):
    """846ec66 moved the parking lot to STASH_ROOT. Anything that still looks
    only for the legacy <name>-real sibling reports nothing parked."""
    repo = tmp_path / "monitor"
    parked = run.stash_path(repo)
    parked.mkdir(parents=True)
    assert run.parked_checkout(repo) == parked


def test_parked_checkout_finds_the_legacy_sibling(tmp_path):
    legacy = run.legacy_stash_path(tmp_path / "monitor")
    legacy.mkdir()
    assert run.parked_checkout(tmp_path / "monitor") == legacy


def test_parked_checkout_is_none_when_nothing_is_parked(tmp_path):
    """The third state guarded_repo() cannot express: with nothing parked the
    trial builds from the configured path into a fresh workdir."""
    assert run.parked_checkout(tmp_path / "monitor") is None


def test_one_trial_builds_the_trial_from_the_parked_checkout(tmp_path):
    """The bug this audit exists for: one_trial looked only for the legacy
    <name>-real sibling. Under the stash root it saw nothing parked and built
    the trial from the configured path -- which a live batch has emptied by
    parking the real checkout -- so build_checkout died on every repo trial.
    846ec66 had never executed a trial when this was found: the running batch
    predates it."""
    repo, commit = _tiny_repo(tmp_path)
    run.stash_targets([(str(repo), commit)])
    assert run.stash_path(repo).exists() and not repo.exists()
    row = run.one_trial(
        {"repo": str(repo), "base_commit": commit},
        {
            "name": "seam",
            "file": "mod.py",
            "symbol": "target_fn",
            "tests": [],
            "test_command": "false",
        },
        "seam",
        {"model": "stub", "context_tokens": 1},
        trial=1,
        workdir=tmp_path / "work",
        timeout=10,
        dry_run=True,
        client="claude",
        prepare_env_first=False,
    )
    assert row["removed_symbols"] == ["target_fn"]
    assert row["control_fails_as_expected"] is True


# --- #71: a timed-out trial still checks the guarded checkout ----------------
#
# The integrity check ran only when the client finished. A timeout recorded
# `source_repo_intact: None`, so a row could flag a workspace escape and have
# nothing to say about whether the checkout was touched.


def _timed_out_trial(tmp_path, monkeypatch, script_for, parse=None):
    repo, commit = _tiny_repo(tmp_path)
    script = script_for(repo)
    monkeypatch.setitem(
        run.CLIENTS,
        "sleeper",
        (
            lambda task, backend, worktree=None: ["python3", "-c", script],
            parse or (lambda stdout, **_: {}),
        ),
    )
    row = run.one_trial(
        {"repo": str(repo), "base_commit": commit},
        {
            "name": "seam",
            "file": "mod.py",
            "symbol": "target_fn",
            "tests": [],
            "test_command": "false",
        },
        "seam",
        {"model": "stub", "context_tokens": 1},
        trial=1,
        workdir=tmp_path / "work",
        timeout=1,
        dry_run=False,
        client="sleeper",
        gates=False,
        sandbox=False,
        prepare_env_first=False,
        idle_watchdog=False,
    )
    return row


def test_a_timeout_still_checks_the_guarded_checkout(tmp_path, monkeypatch):
    row = _timed_out_trial(
        tmp_path, monkeypatch, lambda repo: "import time; time.sleep(30)"
    )
    assert row["error"] == "timeout"
    assert row["source_repo_intact"] is True
    assert "source_repo_reason" not in row


def test_a_timeout_that_touched_the_checkout_says_so(tmp_path, monkeypatch):
    def writes_then_sleeps(repo):
        target = str(repo / "mod.py")
        return f"open({target!r}, 'a').write('# agent\\n'); import time; time.sleep(30)"

    row = _timed_out_trial(tmp_path, monkeypatch, writes_then_sleeps)
    assert row["error"] == "timeout"
    assert row["source_repo_intact"] is False
    assert "mod.py" in row["source_repo_reason"]


def test_the_sandbox_denies_every_parking_spot(tmp_path):
    """The real checkout keeps full history wherever it is parked, so the deny
    list has to name every parking spot -- not only the legacy -real siblings
    -- plus the two files that say where the parking is."""
    worktree = tmp_path / "work" / "seam"
    worktree.mkdir(parents=True)
    repo = tmp_path / "monitor"
    _profile, denied = run.sandbox_profile(worktree, repo)
    assert str(run.STASH_ROOT) in denied
    assert str(run.legacy_stash_path(repo)) in denied
    assert str(run.STASH_MARKER) in denied
    assert str(run.STASH_NOTICE) in denied


def _one_commit_repo(tmp_path, name="repo"):
    repo = tmp_path / name
    repo.mkdir()
    sh = functools.partial(subprocess.run, cwd=repo, check=True, capture_output=True)
    sh(["git", "init", "-q"])
    sh(["git", "config", "user.email", "t@t"])
    sh(["git", "config", "user.name", "t"])
    (repo / "a.py").write_text("x = 1\n")
    sh(["git", "add", "-A"])
    sh(["git", "commit", "-qm", "first"])
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return repo, head


def test_an_intact_repo_reports_no_reason(tmp_path):
    repo, head = _one_commit_repo(tmp_path)
    assert run.source_repo_state(repo, head) == (True, None)


def test_a_dirty_tree_names_the_paths(tmp_path):
    """ "Dirty" without the paths is what made 2026-09-04 undiagnosable."""
    repo, head = _one_commit_repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n")
    intact, why = run.source_repo_state(repo, head)
    assert intact is False and why is not None
    assert "dirty (1 path(s))" in why and "a.py" in why


def test_a_moved_head_is_distinguished_from_dirt(tmp_path):
    repo, head = _one_commit_repo(tmp_path)
    subprocess.run(
        ["git", "commit", "-qm", "second", "--allow-empty"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    intact, why = run.source_repo_state(repo, head)
    assert intact is False and why is not None
    assert "HEAD is" in why and "dirty" not in why


def test_a_git_failure_is_not_reported_as_dirt(tmp_path):
    """The collapse this whole change exists to undo.

    A repository that is merely busy -- a concurrent status refreshing the
    index and losing the lock -- used to be recorded identically to an agent
    writing into it.
    """
    _, head = _one_commit_repo(tmp_path)
    intact, why = run.source_repo_state(tmp_path / "not-a-repo", head)
    assert intact is False and why is not None
    assert "did not run" in why
    assert "dirty" not in why


def test_source_repo_intact_still_answers_the_boolean(tmp_path):
    repo, head = _one_commit_repo(tmp_path)
    assert run.source_repo_intact(repo, head) is True
    (repo / "a.py").write_text("x = 2\n")
    assert run.source_repo_intact(repo, head) is False


def test_the_status_check_takes_no_index_lock(tmp_path, monkeypatch):
    """A busy repository must not read as a modified one.

    `git status` refreshes the index and writes it back under .git/index.lock.
    The guarded checkout is touched by other things -- the operator, a test
    suite reading it, a concurrent sweep -- and a lost race raised RuntimeError,
    which the tripwire reported as an escape. Seven rows on 2026-09-04 could
    not be attributed for exactly this reason.
    """
    repo, head = _one_commit_repo(tmp_path)
    seen: list[list[str]] = []
    original = run.git

    def watched(args, cwd):
        seen.append(list(args))
        return original(args, cwd)

    monkeypatch.setattr(run, "git", watched)
    run.source_repo_state(repo, head)
    status = [a for a in seen if "status" in a]
    assert status, "the guard must ask for status"
    assert all("--no-optional-locks" in a for a in status), seen


# --- --targets sandbox (#146) -----------------------------------------------


def _sandbox_clone(tmp_path, repo, commit):
    """What sync_sandbox_targets.py produces: a detached, clean clone."""
    clone = run.SANDBOX_ROOT / repo.name
    clone.parent.mkdir(parents=True, exist_ok=True)
    run.git(["clone", "--quiet", "--no-hardlinks", str(repo), str(clone)], tmp_path)
    run.git(["checkout", "--quiet", "--detach", commit], clone)
    return clone


def _sandbox_trial(tmp_path, repo, commit):
    """One dry-run trial against the sandbox layout."""
    return run.one_trial(
        {"repo": str(repo), "base_commit": commit},
        {
            "name": "seam",
            "file": "mod.py",
            "symbol": "target_fn",
            "tests": [],
            "test_command": "false",
        },
        "seam",
        {"model": "stub", "context_tokens": 1},
        trial=1,
        workdir=tmp_path / "work",
        timeout=10,
        dry_run=True,
        client="claude",
        prepare_env_first=False,
        target_layout="sandbox",
    )


def test_sandbox_mode_builds_from_the_clone_and_never_stashes(tmp_path):
    """--targets sandbox: the trial builds from sandbox/<name>, the operator's
    checkout is never renamed, and no stash marker ever exists. The marker
    assertion is the point -- the mode exists so the harness stops renaming
    things under the operator."""
    repo, commit = _tiny_repo(tmp_path)
    _sandbox_clone(tmp_path, repo, commit)
    row = _sandbox_trial(tmp_path, repo, commit)
    assert row["target_layout"] == "sandbox"
    assert row["removed_symbols"] == ["target_fn"]
    assert (repo / "mod.py").exists(), "the configured checkout was left alone"
    assert not run.STASH_MARKER.exists()
    assert not run.STASH_ROOT.exists()


def test_sandbox_mode_refuses_a_missing_clone(tmp_path):
    repo, commit = _tiny_repo(tmp_path)
    with pytest.raises(SystemExit, match="sync_sandbox_targets"):
        _sandbox_trial(tmp_path, repo, commit)


def test_sandbox_mode_refuses_an_off_commit_clone(tmp_path):
    """A clone at any other commit is not the pinned state. Refuse and name
    the fix rather than exporting whatever is checked out."""
    repo, commit = _tiny_repo(tmp_path)
    clone = _sandbox_clone(tmp_path, repo, commit)
    (clone / "mod.py").write_text("def target_fn():\n    return 2\n")
    run.git(["add", "-A"], clone)
    run.git(
        [
            "-c",
            "user.email=bench@local",
            "-c",
            "user.name=bench",
            "commit",
            "-q",
            "-m",
            "drift",
        ],
        clone,
    )
    with pytest.raises(SystemExit, match="sync_sandbox_targets"):
        _sandbox_trial(tmp_path, repo, commit)


def test_setup_targets_sandbox_touches_nothing_and_refuses_a_bad_clone(tmp_path):
    """main() routes target setup through setup_targets(pairs, layout). In
    sandbox mode it validates the clones and stops -- no marker, no notice,
    no restore, because there is nothing to restore."""
    repo, commit = _tiny_repo(tmp_path)
    with pytest.raises(SystemExit, match="sync_sandbox_targets"):
        run.setup_targets([(str(repo), commit)], "sandbox")
    assert not run.STASH_MARKER.exists()
    _sandbox_clone(tmp_path, repo, commit)
    run.setup_targets([(str(repo), commit)], "sandbox")
    assert (repo / "mod.py").exists(), "the configured checkout was left alone"
    assert not run.STASH_MARKER.exists()


def test_setup_targets_legacy_still_parks_the_real_checkout(tmp_path):
    """The default is unchanged: pristine check, park, register the restore."""
    repo, commit = _tiny_repo(tmp_path)
    run.setup_targets([(str(repo), commit)], "legacy")
    assert run.stash_path(repo).exists()
    assert not repo.exists()
    assert run.STASH_MARKER.exists()


def test_guarded_path_questions_resolve_in_sandbox_mode(tmp_path):
    """Nothing is parked in sandbox mode, so the tripwire's guarded_repo()
    resolves to the configured path -- the operator's real checkout. An agent
    that escaped the profile would have to dirty exactly that copy for the
    tripwire to see it, which is what it watches for."""
    repo, commit = _tiny_repo(tmp_path)
    _sandbox_clone(tmp_path, repo, commit)
    assert run.parked_checkout(repo) is None
    assert run.guarded_repo(repo) == repo


def test_the_sandbox_profile_denies_the_guessed_path(tmp_path):
    """#146's tradeoff: nothing stands at the guessed path, so the guess must
    fail CLOSED at the profile. In legacy mode the same path IS the worktree
    and must stay readable. The sandbox clone is denied in both -- it is an
    un-excised copy of the answer either way."""
    repo, _commit = _tiny_repo(tmp_path)
    worktree = tmp_path / "work" / "seam"
    worktree.mkdir(parents=True)
    _profile, denied = run.sandbox_profile(worktree, repo)
    assert str(repo) in denied
    assert str(run.SANDBOX_ROOT) in denied
    _profile, denied = run.sandbox_profile(repo, repo)
    assert str(repo) not in denied
    assert str(run.SANDBOX_ROOT) in denied


def test_a_moved_harness_head_is_refused(tmp_path, monkeypatch, capsys):
    """A comparative run must not span harness versions.

    On 2026-09-04 four sweeps of one A/B recorded four different harness_head
    values, because the harness was committed to from the checkout the batch
    ran from. new-sweep1 ran at 563e94b and old-sweep1 at 19958b1 -- the two
    arms of the same sweep were not running the same code.
    """
    monkeypatch.setattr(run, "git", lambda args, cwd: "abc1234")
    monkeypatch.setattr(provenance, "code_is_dirty", lambda cwd, untracked=True: False)
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--dry-run", "--require-harness-head", "def5678"]
    )
    with pytest.raises(SystemExit) as got:
        run.main()
    assert "requires def5678" in str(got.value)


def test_a_dirty_harness_is_refused_when_pinned(tmp_path, monkeypatch):
    """Rows from an uncommitted tree name a state that exists nowhere."""
    monkeypatch.setattr(run, "git", lambda args, cwd: "abc1234")
    monkeypatch.setattr(provenance, "code_is_dirty", lambda cwd, untracked=True: True)
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--dry-run", "--require-harness-head", "abc1234"]
    )
    with pytest.raises(SystemExit) as got:
        run.main()
    assert "uncommitted code" in str(got.value)


def test_tasks_whose_target_repo_is_absent_are_named(tmp_path):
    """A task pointing at a repo this machine does not have must be findable
    before anything runs.

    The bug this pins (#269): the swift-* tasks target ~/git/monitor, which is
    on the laptop and not on the Ryzen box. Selecting the default task set
    there raised

        FileNotFoundError: PosixPath('/home/evan/git/monitor')

    out of preflight's `git status` -- a traceback naming a path, but not the
    task that wanted it, and only after the batch had been assembled. Name the
    tasks, so the message says what to do.
    """
    here = tmp_path / "present"
    (here / ".git").mkdir(parents=True)
    cfg = {"repo": str(here), "base_commit": "aaa", "test_command": "x"}
    tasks = [
        {"name": "local-one"},
        {"name": "swift-one", "repo": str(tmp_path / "absent")},
        {"name": "swift-two", "repo": str(tmp_path / "absent")},
    ]

    missing = run.tasks_missing_targets(cfg, tasks)

    assert sorted(missing) == ["swift-one", "swift-two"]
    assert missing["swift-one"] == tmp_path / "absent"


def test_a_task_whose_target_is_present_is_not_reported(tmp_path):
    here = tmp_path / "present"
    (here / ".git").mkdir(parents=True)
    cfg = {"repo": str(here), "base_commit": "aaa", "test_command": "x"}

    assert run.tasks_missing_targets(cfg, [{"name": "local-one"}]) == {}


def test_tasks_missing_targets_expands_the_home_directory(tmp_path, monkeypatch):
    """`~/git/monitor` is how tasks.toml writes it. An unexpanded path is a
    relative path that exists nowhere, so every task would look absent."""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "git" / "present" / ".git").mkdir(parents=True)
    cfg = {"repo": "~/git/present", "base_commit": "aaa", "test_command": "x"}

    assert run.tasks_missing_targets(cfg, [{"name": "t"}]) == {}


# --- engine provenance (#320) ---------------------------------------------
#
# The first vLLM rows named ds4 as their server and carried no engine version
# at all, because the stamping blocks key on port (:8000, :8020) and vLLM was
# on :8030. Both halves are pinned here: the string must name the engine that
# actually served, and an engine nobody probed must say `unknown` out loud
# rather than vanish through the `if v is not None` filter.


def test_sampler_note_names_the_engine_that_served():
    assert run.sampler_note("vllm") == "engine defaults (not reported by vllm)"
    assert run.sampler_note("ds4") == run.DS4_SAMPLER_NOTE


def test_sampler_note_says_unknown_rather_than_guessing():
    for absent in (None, ""):
        assert "unknown engine" in run.sampler_note(absent)
        assert "ds4" not in run.sampler_note(absent)


def test_openai_models_attributes_the_backends_own_engine():
    models = {"data": [{"id": "qwen3.6-27b-nvfp4", "context_length": 131072}]}
    got = run.parse_openai_models(
        models, {"model": "qwen3.6-27b-nvfp4", "engine": "vllm"}
    )
    assert got["sampling_source"] == "engine defaults (not reported by vllm)"
    assert "ds4" not in got["sampling_source"]


def test_legacy_ds4_alias_still_says_ds4():
    models = {"data": [{"id": "deepseek-v4-flash"}]}
    assert run.parse_ds4_models(models)["sampling_source"] == run.DS4_SAMPLER_NOTE


def test_engine_provenance_stamps_unknown_for_an_unprobed_engine():
    env: dict[str, Any] = {}
    gaps = run.engine_provenance({"b": {"engine": "vllm"}}, env)
    assert env["vllm_version"] == "unknown"
    assert len(gaps) == 1 and "vllm" in gaps[0]


def test_engine_provenance_is_quiet_when_the_build_was_recorded():
    env = {"vllm": "0.29.0"}
    assert run.engine_provenance({"b": {"engine": "vllm"}}, env) == []
    assert "vllm_version" not in env


def test_engine_provenance_knows_where_each_engine_records_itself():
    # ds4 records `ds4_head`, not `ds4`: a naive lookup would call every ds4
    # row unknown.
    env = {"ds4_head": "6289c51", "llamacpp_head": "481c65f"}
    backends = {"a": {"engine": "ds4"}, "b": {"engine": "llama.cpp"}}
    assert run.engine_provenance(backends, env) == []


def test_engine_provenance_accepts_the_backends_own_server_identity():
    # #365: a shim-fronted ds4 backend (base_url :8101, engine_url :8000) never
    # gets `ds4_head`, but its server identity already holds the build of the
    # tree that served it. 541 M5 Max rows said `ds4_version=unknown` beside a
    # real `servers.<backend>.engine_version`.
    env = {
        "servers": {
            "qwen38fnds4q4exp": {
                "engine_version": "6c1e836",
                "engine_tree": "/Users/x/git/ds4-metal-228",
            }
        }
    }
    backends = {"qwen38fnds4q4exp": {"engine": "ds4"}}
    assert run.engine_provenance(backends, env) == []
    assert "ds4_version" not in env


def test_engine_provenance_server_entry_without_a_build_is_still_unknown():
    # A server record that names no engine_version recorded no build.
    env: dict[str, Any] = {"servers": {"b": {"metal_route": "tensor"}}}
    gaps = run.engine_provenance({"b": {"engine": "ds4"}}, env)
    assert env["ds4_version"] == "unknown"
    assert len(gaps) == 1


def test_engine_provenance_another_backends_server_does_not_count():
    # Two ds4 backends in one run: one server's build must not vouch for the
    # other backend, whose tree may be a different commit.
    env: dict[str, Any] = {"servers": {"a": {"engine_version": "6c1e836"}}}
    backends = {"a": {"engine": "ds4"}, "b": {"engine": "ds4"}}
    gaps = run.engine_provenance(backends, env)
    assert env["ds4_version"] == "unknown"
    assert len(gaps) == 1 and gaps[0].startswith("b:")


def test_engine_provenance_exempts_the_hosted_backend():
    # No engine declared, no build to pin; `hosted_unpinned` covers it.
    env: dict[str, Any] = {}
    assert run.engine_provenance({"hosted": {"model": "claude"}}, env) == []
    assert env == {}


def test_engine_provenance_catches_the_next_new_engine():
    # The point of the table's fall-through: an engine nobody has taught the
    # harness to probe is loud on the first row, not silent for a whole run.
    env: dict[str, Any] = {}
    gaps = run.engine_provenance({"b": {"engine": "sglang"}}, env)
    assert env["sglang_version"] == "unknown"
    assert gaps


def test_memory_gate_is_a_noop_when_no_floor_is_set():
    """#360: the pre-trial memory gate is opt-in. With no --memory-gate-gib it
    must do nothing -- no subprocess, no delay -- so no other machine's runs
    change. It should not even resolve the script path."""
    import run

    # None and 0 both mean "off"; neither may raise or spawn anything.
    run._memory_gate(None, 1800)
    run._memory_gate(0, 1800)


def test_memory_gate_raises_when_memory_never_settles(monkeypatch):
    """A floor that never clears must stop the run, not launch into an OOM."""

    import run

    class _Fail:
        returncode = 1
        stdout = '{"result": "timeout"}'

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Fail())
    try:
        run._memory_gate(999.0, 1800)
    except SystemExit as e:
        assert "memory gate" in str(e)
    else:
        raise AssertionError("expected SystemExit when the gate times out")


# --- serving_vllm: the launch argv on the row (#332) ------------------------


class _Ps:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout


def test_serving_vllm_records_the_running_launch_argv(monkeypatch):
    line = (
        "/home/evan/venvs/vllm/bin/python /home/evan/venvs/vllm/bin/vllm serve "
        "/models/X --port 8030 --gpu-memory-utilization 0.55 --no-enable-prefix-caching"
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Ps(f"sshd\n{line}\nbash\n"))
    got = run.serving_vllm()
    assert got is not None
    assert got["server_argv"].startswith("/home/evan/venvs/vllm/bin/python")
    assert "--gpu-memory-utilization 0.55" in got["server_argv"]
    assert "--no-enable-prefix-caching" in got["server_argv"]


def test_serving_vllm_is_none_when_no_vllm_is_up(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Ps("sshd\nbash\n"))
    assert run.serving_vllm() is None


# --- #213: the ds4 provenance block runs for a shim-fronted ds4 backend ------
#
# capture_versions() gated ds4_head, the served GGUF and server_argv on a
# base_url ending in :8000. A shim-fronted backend's base_url is the shim's
# (:8101), so 94 qwen38fnds4mtp7shim rows carry no server_argv while the 3
# direct qwen38fnds4mtp7 rows do. #211 gave backends an engine_url; the gate
# asks route_query_port(), which reads it.


def test_serves_ds4_counts_a_shim_that_declares_its_engine():
    backends = {
        "qwen38fnds4mtp7shim": {
            "base_url": "http://127.0.0.1:8101",
            "engine_url": "http://127.0.0.1:8000",
        }
    }
    assert run.serves_ds4(backends)


def test_serves_ds4_counts_a_direct_ds4_backend():
    assert run.serves_ds4({"qwen38fnds4mtp7": {"base_url": "http://127.0.0.1:8000"}})


def test_serves_ds4_ignores_a_shim_with_no_declared_engine():
    """Nothing is inferred: an undeclared upstream is not assumed to be :8000."""
    assert not run.serves_ds4({"shim": {"base_url": "http://127.0.0.1:8101"}})


def test_serves_ds4_ignores_other_engines():
    assert not run.serves_ds4({"vllm": {"base_url": "http://127.0.0.1:8030"}})


# --- #213: llama.cpp rows record the launch argv of the server on their port -
#
# The llama.cpp block recorded the commit and the binary's mtime, but not how
# llama-server was started. Several can run at once (:8020-:8023 are separate
# arms), so the argv is taken from the process on the backend's own port.

LLAMA_PS = (
    "sshd\n"
    "/Users/e/git/llama.cpp/build/bin/llama-server --model /m/a.gguf "
    "--port 8021 -ub 512\n"
    "/Users/e/git/llama.cpp/build/bin/llama-server --model /m/a.gguf "
    "--port 8020 -c 131072 -np 1\n"
    "bash -c tail -f llama-server.log\n"
)


def test_llamacpp_argv_is_the_process_on_the_requested_port():
    got = run.llamacpp_argv(LLAMA_PS, 8020)
    assert got is not None
    assert got.endswith("--port 8020 -c 131072 -np 1")


def test_llamacpp_argv_accepts_the_equals_spelling():
    ps = "/b/llama-server --model x.gguf --port=8022\n"
    assert run.llamacpp_argv(ps, 8022) == "/b/llama-server --model x.gguf --port=8022"


def test_llamacpp_argv_uses_the_default_port_when_none_is_given():
    """llama-server listens on 8080 when started without --port."""
    ps = "./build/bin/llama-server --model x.gguf\n"
    assert run.llamacpp_argv(ps, 8080) == ps.strip()
    assert run.llamacpp_argv(ps, 8020) is None


def test_llamacpp_argv_ignores_a_command_that_only_mentions_the_server():
    assert (
        run.llamacpp_argv("bash -c tail -f llama-server.log --port 8020\n", 8020)
        is None
    )


def test_llamacpp_argv_is_none_when_no_server_is_on_the_port():
    assert run.llamacpp_argv(LLAMA_PS, 8023) is None


# --- #1529 item 1: Hyperflare rows record the `flare run` argv on their port --
#
# The head line is the #1459 launch recorded beside the backend in tasks.toml
# (cargo build, `--port 8888`); the worker rank serves no HTTP and has no
# `--port`. The other lines name flare without serving.

FLARE_HEAD = (
    "/opt/u/hyperflare-inference-1459/flare-cli/target/release/flare run "
    "/opt/u/models/hiroshiya--GLM-5.3-Flash-HYPERFLARE-GB10-TP2-0f14c1c5e4/"
    "glm-5.3-flash-hyperflare-gb10-tp2.safetensors --rank 0 "
    "--rendezvous 10.0.0.1:29800 --gpus 0 --host 0.0.0.0 --port 8888 "
    "--served-model-name glm-5.3-flash-hyperflare"
)
FLARE_PS = (
    "sshd\n"
    "systemd-run --user --unit=flare-rank0 "
    "/opt/u/hyperflare-inference-1459/flare-cli/target/release/flare run /m "
    "--port 8888\n"
    "/opt/u/hyperflare-inference-1459/flare-cli/target/release/flare run "
    "--rank 1 --rendezvous 10.0.0.1:29800 --gpus 0\n"
    "/usr/bin/cloudflared tunnel run --port 8888\n"
    "/opt/u/hyperflare-inference-1459/flare-cli/target/release/flare download "
    "x --port 8888\n"
    f"{FLARE_HEAD}\n"
)


def test_hyperflare_argv_is_the_flare_run_process_on_the_port():
    assert run.hyperflare_argv(FLARE_PS, 8888) == FLARE_HEAD


def test_hyperflare_argv_accepts_the_equals_spelling():
    ps = "/usr/bin/flare run /m.safetensors --port=8889\n"
    assert run.hyperflare_argv(ps, 8889) == ps.strip()


def test_hyperflare_argv_needs_an_explicit_port():
    """`flare run` without --port takes server.port from the host config,
    else 8000 (flare-cli/src/cli.rs `port` at d4a30dc0), so no default is
    guessed: the worker rank and a bare server match nothing."""
    ps = "/usr/bin/flare run /m.safetensors\n"
    assert run.hyperflare_argv(ps, 8000) is None
    assert run.hyperflare_argv(ps, 8888) is None


def test_hyperflare_argv_is_none_when_no_server_is_on_the_port():
    assert run.hyperflare_argv(FLARE_PS, 8893) is None


def _flare(port):
    return {"base_url": f"http://127.0.0.1:{port}", "engine": "hyperflare"}


def test_capture_versions_reads_the_hyperflare_argv(monkeypatch):
    _no_identity(monkeypatch)
    monkeypatch.setattr(preflight, "_capture", lambda cmd: FLARE_PS)
    argv: dict[str, str] = {}
    env = run.capture_versions(
        {"base_commit": "abc"},
        {"hf": {**_flare(8888), "model": "glm-5.3-flash-hyperflare"}},
        allow_unstamped=True,
        argv_by_backend=argv,
    )
    assert argv["hf"] == FLARE_HEAD
    assert env["server_argv"] == FLARE_HEAD


def test_a_hyperflare_row_without_argv_refuses():
    env_for: dict[str, dict] = {"hf": {}}
    gaps = run.argv_gaps(env_for, {"hf": _flare(8888)}, None)
    assert len(gaps) == 1 and "hyperflare" in gaps[0]


def test_llamacpp_port_maps_the_claude_code_shim_to_its_upstream():
    assert run.llamacpp_port({"a": {"base_url": "http://127.0.0.1:8020"}}) == 8020
    assert run.llamacpp_port({"a": {"base_url": "http://127.0.0.1:11500"}}) == 8020
    assert run.llamacpp_port({"a": {"base_url": "http://127.0.0.1:8030"}}) is None


# --- a present-but-non-functional bwrap must not confine (found 2026-09-18) ---
#
# bwrap installed + unprivileged user namespaces restricted = every wrapped
# trial exits before it starts and scores as a model failure. sandboxed() must
# probe, not trust BWRAP.exists(), and fall back to unconfined.

_HAS_SANDBOX_EXEC = pathlib.Path("/usr/bin/sandbox-exec").exists()


def test_bwrap_works_is_false_when_the_probe_exits_nonzero(monkeypatch):
    """A bwrap that cannot start its child reads as not working, not as absent."""
    monkeypatch.setattr(run, "BWRAP", pathlib.Path("/bin/false"))
    run.bwrap_works.cache_clear()
    try:
        assert run.bwrap_works() is False
    finally:
        run.bwrap_works.cache_clear()


@pytest.mark.skipif(
    _HAS_SANDBOX_EXEC, reason="sandbox-exec present; this targets the Linux bwrap path"
)
def test_sandboxed_runs_unconfined_when_bwrap_cannot_create_a_namespace(
    tmp_path, monkeypatch
):
    """The bug: a present-but-broken bwrap wrapped every trial in a command that
    could not start, and the empty result scored as a model failure. The fix
    falls back to mechanism 'none' and leaves the argv untouched."""
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("")
    monkeypatch.setattr(run, "BWRAP", fake_bwrap)
    monkeypatch.setattr(run, "bwrap_works", lambda: False)
    argv = ["opencode", "run", "--dir", str(tmp_path)]
    wrapped, denied, mechanism = run.sandboxed(argv, tmp_path, tmp_path, tmp_path)
    assert mechanism == "none"
    assert wrapped == argv
    assert denied == []


@pytest.mark.skipif(
    _HAS_SANDBOX_EXEC, reason="sandbox-exec present; this targets the Linux bwrap path"
)
def test_sandboxed_uses_bwrap_when_the_probe_succeeds(tmp_path, monkeypatch):
    """When bwrap can create a namespace, the trial is wrapped and the row
    records mechanism 'bwrap' -- the fallback must not fire on a working host."""
    repo, _commit = _tiny_repo(tmp_path)
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("")
    monkeypatch.setattr(run, "BWRAP", fake_bwrap)
    monkeypatch.setattr(run, "bwrap_works", lambda: True)
    argv = ["opencode", "run"]
    wrapped, _denied, mechanism = run.sandboxed(argv, repo, repo, tmp_path)
    assert mechanism == "bwrap"
    assert wrapped[0] == str(fake_bwrap)
    assert wrapped[-2:] == argv


# --- Credentials are a way out of the sandbox (#959) -------------------------
#
# 2026-09-18: a legacy-target trial on a host with a github.com SSH key and an
# authenticated gh force-pushed evanwtf/gmail-archive main. The trial env drops
# SSH_AUTH_SOCK and tokens (#780), but bwrap only covered the answers, so the
# key files themselves stayed readable.


def test_credential_paths_name_the_github_logins_that_exist(tmp_path):
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".config" / "gh").mkdir(parents=True)
    (tmp_path / ".git-credentials").write_text("x")
    got = run.credential_paths(tmp_path)
    assert got == [
        str(tmp_path / ".ssh"),
        str(tmp_path / ".config" / "gh"),
        str(tmp_path / ".git-credentials"),
    ]
    assert run.credential_paths(tmp_path / "empty") == []


def test_bwrap_covers_the_credentials(tmp_path, monkeypatch):
    repo, _commit = _tiny_repo(tmp_path)
    fake_bwrap = tmp_path / "bwrap"
    fake_bwrap.write_text("")
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".netrc").write_text("x")
    monkeypatch.setattr(run, "BWRAP", fake_bwrap)
    monkeypatch.setattr(run, "bwrap_works", lambda: True)
    real = run.credential_paths
    monkeypatch.setattr(run, "credential_paths", lambda home_=None: real(home))
    wrapped, denied, mechanism = run.sandboxed(["opencode"], repo, repo, tmp_path)
    assert mechanism == "bwrap"
    assert str(home / ".ssh") in denied
    assert str(home / ".netrc") in denied
    i = wrapped.index(str(home / ".ssh"))
    assert wrapped[i - 1] == "--tmpfs"
    j = wrapped.index(str(home / ".netrc"))
    assert wrapped[j - 2 : j] == ["--ro-bind", "/dev/null"]


# --- A container daemon is a way out of the sandbox --------------------------
#
# 2026-09-18: a trial ran `docker compose up` inside bwrap. The daemon runs as
# root on the host, bind-mounted the worktree's relative ./data/blobs at the
# real ~/git/gmail-archive path while the real checkout was stashed away, and
# the harness could not restore the stash over the root-owned directory.


@pytest.fixture
def sock_dir():
    """A short directory to bind a Unix socket in.

    macOS caps an AF_UNIX path at 104 bytes, and pytest's `tmp_path` there sits
    under /var/folders/..., which is already longer, so `bind` fails with "AF_UNIX
    path too long". Linux allows 108 and a shorter tmp root, so CI never saw it.
    """
    import shutil
    import tempfile

    d = pathlib.Path(tempfile.mkdtemp(prefix="sock-", dir="/tmp"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_socket_in_the_deny_list_gets_dev_null_bound_over_it(sock_dir):
    import socket

    sock_path = sock_dir / "docker.sock"
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock_path))
    try:
        args = run.bwrap_argv(["true"], sock_dir / "wt", sock_dir, [str(sock_path)])
    finally:
        s.close()
    i = args.index(str(sock_path))
    assert args[i - 2 : i] == ["--ro-bind", "/dev/null"]


def test_a_directory_still_gets_a_tmpfs(tmp_path):
    d = tmp_path / "answers"
    d.mkdir()
    args = run.bwrap_argv(["true"], tmp_path / "wt", tmp_path, [str(d)])
    i = args.index(str(d))
    assert args[i - 1] == "--tmpfs"


def test_container_daemon_sockets_are_found_and_deduplicated(sock_dir):
    import socket

    real = sock_dir / "run" / "docker.sock"
    real.parent.mkdir()
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(real))
    link = sock_dir / "var-run-docker.sock"
    link.symlink_to(real)
    try:
        got = run.container_daemon_sockets(
            (str(real), str(link), str(sock_dir / "absent.sock"))
        )
    finally:
        s.close()
    assert got.count(str(real.resolve())) == 1
    assert str(sock_dir / "absent.sock") not in got


# --- The run log names why a trial stopped ------------------------------------
#
# 2026-09-18 (#479): a client killed at the 24 GiB memory cap after 109 s was
# logged "timed out after 1800s". The row said memory-cap and excluded; the log
# line a person reads during the run said something false.


def test_a_wall_clock_timeout_is_logged_as_a_timeout():
    msg = run.timeout_message("t-1", 1800, {"timeout_reason": "wall-clock"})
    assert msg == "t-1: timed out after 1800s"


def test_a_memory_cap_kill_is_not_logged_as_a_timeout():
    msg = run.timeout_message(
        "t-1", 1800, {"timeout_reason": "memory-cap", "peak_rss_gib": 25.74}
    )
    assert "timed out" not in msg
    assert "memory cap" in msg and "25.7 GiB" in msg and "excluded" in msg


def test_a_gpu_idle_stall_names_itself():
    msg = run.timeout_message("t-1", 1800, {"timeout_reason": "gpu-idle-stall"})
    assert msg == "t-1: stopped -- gpu-idle-stall"


def test_the_agent_never_inherits_the_harness_venv(monkeypatch, tmp_path):
    """#579: `python` must mean the trial's environment, not the harness's."""
    harness = tmp_path / "harness" / ".venv" / "bin"
    monkeypatch.setattr(run, "harness_venv_bin", lambda: harness)
    path = os.pathsep.join([str(harness), "/usr/local/bin", "/usr/bin"])
    assert str(harness) not in run.trial_path(path).split(os.pathsep)


def test_the_trials_own_venv_comes_first(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "harness_venv_bin", lambda: None)
    worktree = tmp_path / "trial"
    (worktree / ".venv" / "bin").mkdir(parents=True)
    got = run.trial_path("/usr/local/bin:/usr/bin", worktree).split(os.pathsep)
    assert got[0] == str(worktree / ".venv" / "bin")
    assert got[1:] == ["/usr/local/bin", "/usr/bin"]


def test_a_trial_without_a_venv_keeps_the_path(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "harness_venv_bin", lambda: None)
    assert run.trial_path("/usr/bin", tmp_path) == "/usr/bin"


def test_agent_env_sets_the_trial_path(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "harness_venv_bin", lambda: None)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    monkeypatch.setenv("PATH", "/usr/bin")
    env = run.agent_env({"model": "m", "context_tokens": 1}, tmp_path)
    assert env["PATH"].split(os.pathsep)[0] == str(tmp_path / ".venv" / "bin")


def test_the_sglang_container_is_found_by_its_served_model():
    containers = [
        ("aaa", "postgres:18", ["docker-entrypoint.sh", "postgres"]),
        (
            "bbb",
            "lmsysorg/sglang@sha256:0020",
            ["python3", "-m", "sglang.launch_server", "--served-model-name", "m1"],
        ),
    ]
    matched = run._sglang_container({"m1"}, containers)
    assert matched is not None and matched[0] == "bbb"
    assert run._sglang_container({"other"}, containers) is None


def test_serving_sglang_records_image_and_argv(monkeypatch):
    containers = [
        (
            "bbb",
            "lmsysorg/sglang@sha256:0020",
            ["python3", "-m", "sglang.launch_server", "--served-model-name", "m1"],
        )
    ]
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout="0.5.19\n"),
    )
    got = run.serving_sglang({"m1"}, inspect_all=lambda: containers)
    assert got["sglang_image"] == "lmsysorg/sglang@sha256:0020"
    assert got["server_argv"].endswith("--served-model-name m1")
    assert got["sglang"] == "0.5.19"
    assert run.serving_sglang({"nope"}, inspect_all=lambda: containers) == {}


_VLLM_IMAGE = "vllm/vllm-openai:v0.30.0"


def _vllm_containers():
    return [
        ("aaa", "postgres:18", ["docker-entrypoint.sh", "postgres"]),
        (
            "ccc",
            _VLLM_IMAGE,
            ["bash", "-c", "vllm serve /models/q --served-model-name m1 --port 8888"],
        ),
    ]


def test_the_vllm_container_is_found_by_its_served_model():
    """#904: a recipe's container may wrap `vllm serve` in `bash -c`, so the
    served name is matched inside the joined command, not as its own argv."""
    containers = _vllm_containers()
    found = run._vllm_container({"m1"}, containers)
    assert found is not None and found[0] == "ccc"
    assert run._vllm_container({"other"}, containers) is None


def test_the_one_vllm_container_serves_when_no_name_matches_two_would_not():
    one = _vllm_containers()
    two = [*one, ("ddd", _VLLM_IMAGE, ["vllm", "serve", "/models/r"])]
    # One vLLM container is unambiguous even if its served name differs.
    found = run._vllm_container({"other"}, one, fallback_single=True)
    assert found is not None and found[0] == "ccc"
    # Two are not: unknown, never a guess.
    assert run._vllm_container({"other"}, two, fallback_single=True) is None


def test_entrypoint_only_container_is_found_by_image_or_port():
    """#1537: glm-5.3-flash-gx10 sets ENTRYPOINT ["/entrypoint.sh"] and no CMD,
    so "vllm" never appears in its container command."""
    containers = [
        ("aaa", "prom/node-exporter:latest", ["/bin/node_exporter"]),
        ("k00", "spark-glm53:v9", ["/entrypoint.sh"]),
        ("b00", "spark-glm53:v9", ["vllm", "bench", "serve", "--model", "glm53"]),
    ]
    # Without image/port hints, the entrypoint container is invisible as before.
    assert run._vllm_container({"glm53"}, containers, fallback_single=True) is None
    # Matching by declared image finds k00 while ignoring the `bench` client.
    by_img = run._vllm_container({"glm53"}, containers, images={"spark-glm53:v9"})
    assert by_img is not None and by_img[0] == "k00"
    # Matching by published / host-exposed port finds k00 even without a declared image.
    cports = {"aaa": {9100}, "k00": {8002, 8082}, "b00": set()}
    by_port = run._vllm_container(
        {"glm53"}, containers, ports={8002}, container_ports=cports
    )
    assert by_port is not None and by_port[0] == "k00"
    # Two matching containers without a tie-breaker return None (never guess).
    two = [*containers, ("k01", "spark-glm53:v9", ["/entrypoint.sh"])]
    assert run._vllm_container({"glm53"}, two, images={"spark-glm53:v9"}) is None
    tied = run._vllm_container(
        {"glm53"},
        two,
        images={"spark-glm53:v9"},
        ports={8002},
        container_ports=cports,
    )
    assert tied is not None and tied[0] == "k00"


def test_serving_vllm_container_identifies_entrypoint_host_and_bridge_ports(
    monkeypatch,
):
    """#1537: real /entrypoint.sh inspect shape under network_mode=host (EXPOSE)
    and under bridge port bindings records vllm_image, server_env, and serving_image."""
    import node_image

    host_net_info = {
        "Id": "k00112233445566778899",
        "Image": "sha256:kindlinghead",
        "Config": {
            "Image": "spark-glm53:v9",
            "Entrypoint": ["/entrypoint.sh"],
            "Cmd": None,
            "ExposedPorts": {"8002/tcp": {}, "8082/tcp": {}},
            "Env": ["VLLM_ATTENTION_BACKEND=FLASHINFER", "SPARKGLM_SPEC=dflash"],
        },
        "HostConfig": {"NetworkMode": "host", "CapAdd": ["IPC_LOCK"]},
        "NetworkSettings": {"Ports": {}},
    }
    bridge_info = {
        "Id": "b00112233445566778899",
        "Image": "sha256:bridgehead",
        "Config": {
            "Image": "local/custom-vllm:v1",
            "Entrypoint": ["/entrypoint.sh"],
            "Cmd": [],
            "Env": ["VLLM_USE_V1=1"],
        },
        "HostConfig": {
            "NetworkMode": "default",
            "PortBindings": {"8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "8004"}]},
        },
        "NetworkSettings": {
            "Ports": {"8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "8004"}]}
        },
    }
    exporter_info = {
        "Id": "e00112233445566778899",
        "Image": "sha256:exporter",
        "Config": {
            "Image": "prom/node-exporter:latest",
            "Entrypoint": ["/bin/node_exporter"],
            "Cmd": None,
            "ExposedPorts": {"9100/tcp": {}},
        },
        "HostConfig": {"NetworkMode": "host"},
        "NetworkSettings": {"Ports": {}},
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(
            argv, 0, stdout="0.30.0|2.9.1|13.0\n"
        ),
    )
    monkeypatch.setattr(
        node_image,
        "inspect_image",
        lambda rank, ref: node_image.ImageFacts(
            image_id=str(ref), layers=("sha256:l0",), labels={}
        ),
    )
    got_host = run.serving_vllm_container(
        {"glm53"},
        fallback_single=False,
        ports={8002},
        inspect_full=lambda: [exporter_info, host_net_info],
    )
    assert got_host["vllm_image"] == "spark-glm53:v9"
    assert got_host["vllm"] == "0.30.0"
    assert got_host["server_env"] == {
        "VLLM_ATTENTION_BACKEND": "FLASHINFER",
        "SPARKGLM_SPEC": "dflash",
    }
    assert got_host["server_cap_add"] == "IPC_LOCK"
    assert got_host["serving_image"]["rank0"]["id"] == "sha256:kindlinghead"

    got_bridge = run.serving_vllm_container(
        {"other"},
        fallback_single=False,
        ports={8004},
        inspect_full=lambda: [exporter_info, bridge_info],
    )
    assert got_bridge["vllm_image"] == "local/custom-vllm:v1"
    assert got_bridge["serving_image"]["rank0"]["id"] == "sha256:bridgehead"
    assert (
        run.serving_vllm_container(
            {"glm53"},
            fallback_single=False,
            ports={9999},
            inspect_full=lambda: [exporter_info, host_net_info],
        )
        == {}
    )


def test_capture_versions_finds_entrypoint_container_when_backend_omits_image(
    monkeypatch,
):
    """#1537: a vLLM backend with no `image` in tasks.toml (glm53fnvfp4kindlingdual2xrc)
    still probes by its base_url port, records vllm_image and serving_image for
    server_facts --cluster-peer, and keeps the host-ps vllm serve argv."""
    _no_identity(monkeypatch)
    monkeypatch.setattr(
        run,
        "serving_vllm",
        lambda _b: {"server_argv": "vllm serve /models/glm53 --port 8002"},
    )
    seen: list[dict] = []

    def fake_container(models, **kw):
        seen.append({"models": models, **kw})
        return {
            "vllm_image": "spark-glm53:v9",
            "vllm": "0.30.0",
            "server_argv": "/entrypoint.sh",
            "serving_image": {
                "rank0": {"id": "sha256:h0", "labels": {}, "layers": "x"}
            },
        }

    monkeypatch.setattr(run, "serving_vllm_container", fake_container)
    backends = {
        "glm53fnvfp4kindlingdual2xrc": {
            "engine": "vllm",
            "model": "glm53",
            "base_url": "http://127.0.0.1:8002",
        }
    }
    env = run.capture_versions({"base_commit": "abc"}, backends, allow_unstamped=True)
    assert seen == [{"models": {"glm53"}, "fallback_single": False, "ports": {8002}}]
    assert env["vllm_image"] == "spark-glm53:v9"
    assert env["vllm"] == "0.30.0"
    assert env["serving_image"]["rank0"]["id"] == "sha256:h0"
    assert env["server_argv"] == "vllm serve /models/glm53 --port 8002"


def test_serving_vllm_container_reads_the_version_inside_the_image(monkeypatch):
    """#904: the version comes from the serving container, never the head's
    venv -- every cluster vLLM row said 0.29.0 while the image ran 0.30.0."""
    seen: list[list[str]] = []

    def fake_run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="0.30.0|2.9.1|13.0\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_vllm_container({"m1"}, inspect_all=_vllm_containers)
    assert got["vllm_image"] == _VLLM_IMAGE
    assert got["vllm"] == "0.30.0"
    assert got["vllm_torch"] == "2.9.1"
    assert got["vllm_torch_cuda"] == "13.0"
    assert "--served-model-name m1" in got["server_argv"]
    assert seen[0][:3] == ["docker", "exec", "ccc"]


_INSPECT = {
    "Config": {
        "Env": [
            "PATH=/usr/bin",
            "VLLM_NVFP4_GEMM_BACKEND=marlin",
            "NCCL_SOCKET_IFNAME=enp1s0f1np1,enP2p1s0f1np1",
            "VLLM_HOST_IP=10.0.0.1",
            "HF_TOKEN=hf_secret",
            "NCCL_IB_HCA=rocep1s0f1",
            "VLLM_API_KEY=local-key",
            "CUDA_VERSION=13.0.1",
        ]
    },
    "HostConfig": {"CapAdd": ["IPC_LOCK", "SYS_NICE"]},
}


def test_container_settings_keep_engine_env_and_drop_secrets():
    """#680 finding 2: a row named the argv but not the container's env, so
    the #664 flags (VLLM_NVFP4_GEMM_BACKEND, IPC_LOCK) were invisible."""
    got = run.container_settings_from(_INSPECT)
    env = got["server_env"]
    assert env == {
        "CUDA_VERSION": "13.0.1",
        "NCCL_IB_HCA": "rocep1s0f1",
        "NCCL_SOCKET_IFNAME": "enp1s0f1np1,enP2p1s0f1np1",
        # The repo is public: an address is masked (#680 finding 19).
        "VLLM_HOST_IP": "<ipv4>",
        "VLLM_NVFP4_GEMM_BACKEND": "marlin",
    }
    # Secrets by name never reach a public row, whatever their prefix
    # (VLLM_API_KEY, HF_TOKEN); PATH is not an engine variable.
    assert "hf_secret" not in json.dumps(got) and "local-key" not in json.dumps(got)
    assert got["server_cap_add"] == "IPC_LOCK,SYS_NICE"


def test_container_settings_from_an_empty_inspect_is_empty():
    assert run.container_settings_from({}) == {}
    assert run.container_settings_from({"Config": {"Env": ["PATH=/x"]}}) == {}


def test_container_settings_keep_tensorfold_zig_env_and_scrub_home_paths():
    """#1535: TF_*, ATLAS_* and SPARKGLM_* knobs are kept on both nodes, with
    /home/<user> and /Users/<user> paths folded to ~ and secrets still dropped."""
    zig_inspect = {
        "Config": {
            "Env": [
                "PATH=/usr/local/bin:/usr/bin",
                "CUDA_VERSION=13.0.1",
                "NCCL_IB_HCA=rocep1s0f1",
                "TF_COMM_BACKEND=roce",
                "TF_DSV41_COMPUTE_LANE=dense3",
                "TF_DSV41_IDX_SPLIT=1",
                "TF_TP_PLAN_SPIN_US=200",
                "TF_TP_MASTER=10.0.0.1",
                "TF_DSV41_ASSETS=/home/alice/models/dsv41/assets",
                "TF_DSV41_ENGRAM_DIR=/Users/bob/models/dsv41/engram",
                "TF_GRAPH_CACHE=/home/alice/.cache/tf:/home/alice/.cache/tf2",
                "TF_CONTAINER_PATH=/var/cache/home/not-a-user",
                "TF_RANK_SECRET_FILE=/home/alice/.config/tensorfold/rank.key",
                "ATLAS_KV_FP8=1",
                "SPARKGLM_DRAFT_DEPTH=4",
                "SPARKGLM_AUTH_TOKEN=secret-val",
            ]
        },
        "HostConfig": {"CapAdd": ["IPC_LOCK"]},
    }
    got = run.container_settings_from(zig_inspect)
    assert got["server_env"] == {
        "ATLAS_KV_FP8": "1",
        "CUDA_VERSION": "13.0.1",
        "NCCL_IB_HCA": "rocep1s0f1",
        "SPARKGLM_DRAFT_DEPTH": "4",
        "TF_COMM_BACKEND": "roce",
        "TF_CONTAINER_PATH": "/var/cache/home/not-a-user",
        "TF_DSV41_ASSETS": "~/models/dsv41/assets",
        "TF_DSV41_COMPUTE_LANE": "dense3",
        "TF_DSV41_ENGRAM_DIR": "~/models/dsv41/engram",
        "TF_DSV41_IDX_SPLIT": "1",
        "TF_GRAPH_CACHE": "~/.cache/tf:~/.cache/tf2",
        "TF_TP_MASTER": "<ipv4>",
        "TF_TP_PLAN_SPIN_US": "200",
    }
    dumped = json.dumps(got)
    assert "alice" not in dumped and "bob" not in dumped
    assert "10.0.0.1" not in dumped and "secret-val" not in dumped
    assert "TF_RANK_SECRET_FILE" not in got["server_env"]
    assert "SPARKGLM_AUTH_TOKEN" not in got["server_env"]
    assert got["server_cap_add"] == "IPC_LOCK"


@pytest.mark.parametrize(
    ("facts", "warns"),
    [
        ({"env": {}}, False),
        ({"env": {"cluster": {"nodes": 2, "peer": {"cpu_count": 20}}}}, True),
        ({"env": {"cluster": {"nodes": 2}}}, True),
        ({"env": {"cluster": {"nodes": 2, "peer": {"server_env": {}}}}}, False),
        (
            {"env": {"cluster": {"nodes": 2, "peer": {"server_env_missing": "x"}}}},
            False,
        ),
    ],
)
def test_two_node_facts_from_older_code_are_flagged(facts, warns):
    """#680 finding 2 review L4: facts without the worker's env, or the reason
    it is missing, came from older code; run.py warns."""
    why = run.peer_env_unrecorded(facts)
    assert bool(why) is warns
    if warns:
        assert why is not None and "--cluster-peer" in why


def test_remote_rows_take_container_settings_from_the_server_only():
    import remote

    assert {"server_env", "server_cap_add"} <= remote.CLIENT_ENGINE_KEYS


def test_container_settings_record_the_autotune_cache_from_the_labels():
    """#1514: a row says which FlashInfer autotune cache its server ran, and
    whether each node found one at start or wrote a new one."""
    info = {
        "Config": {
            "Labels": {
                "local-llm.autotune-cache.key": "hy4-flash-nvfp4-0123456789abcdef",
                "local-llm.autotune-cache.rank0": "found",
                "local-llm.autotune-cache.rank1": "new",
                "maintainer": "someone",
            }
        }
    }
    assert run.container_settings_from(info)["autotune_cache"] == {
        "key": "hy4-flash-nvfp4-0123456789abcdef",
        "rank0": "found",
        "rank1": "new",
    }


def test_container_settings_record_an_autotune_cache_turned_off():
    info = {"Config": {"Labels": {"local-llm.autotune-cache": "off"}}}
    assert run.container_settings_from(info)["autotune_cache"] == {"mode": "off"}


def test_container_settings_record_autotune_turned_off_by_the_serve_args():
    info = {"Config": {"Labels": {"local-llm.autotune-cache": "autotune-disabled"}}}
    assert run.container_settings_from(info)["autotune_cache"] == {
        "mode": "autotune-disabled"
    }


def test_a_container_from_another_launcher_records_no_autotune_cache():
    """Unknown stays unknown: no key at all, not an invented "off"."""
    info = {"Config": {"Labels": {"maintainer": "someone"}}}
    assert "autotune_cache" not in run.container_settings_from(info)
    assert "autotune_cache" not in run.container_settings_from({"Config": {}})


def test_remote_rows_take_the_autotune_cache_from_the_server_only():
    import remote

    assert "autotune_cache" in remote.CLIENT_ENGINE_KEYS
    cache = {"key": "k-0123", "rank0": "found", "rank1": "found"}
    out = remote.stamp(
        {"autotune_cache": {"key": "client-guess"}},
        {"directory": "d", "facts": {}, "env": {"autotune_cache": cache}},
    )
    assert out["autotune_cache"] == cache


def test_serving_vllm_container_records_no_version_it_could_not_read(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 1, stdout=""),
    )
    got = run.serving_vllm_container({"m1"}, inspect_all=_vllm_containers)
    assert got["vllm_image"] == _VLLM_IMAGE
    assert "vllm" not in got
    no_vllm = [c for c in _vllm_containers() if "vllm" not in " ".join(c[2])]
    assert run.serving_vllm_container({"m1"}, inspect_all=lambda: no_vllm) == {}


_TF_IMAGE = "tensorfold-glm53:v0.6.0-a1897d591f70"
#: The pick's rank-0 command, as `docker inspect` gave it on 2026-10-10.
_TF_CMD = [
    "tensorfold",
    "serve",
    "/root/.cache/huggingface/hub/models--Mia-AiLab--GLM/snapshots/76c0b517",
    "--tp",
    "2",
    "--rank",
    "0",
    "--name",
    "GLM-5.3-Flash-EXL3",
    "--port",
    "8888",
    "--parallel",
    "4",
]


def test_serving_tensorfold_records_image_version_and_argv(monkeypatch):
    """#213/#647: no TensorFold row carried a server_argv, so none recorded
    its tensor parallelism or its build; the container holds both."""
    containers = [
        ("aaa", "postgres:18", ["postgres"]),
        ("tf0", _TF_IMAGE, _TF_CMD),
    ]
    seen: list[list[str]] = []

    def fake_run(argv, **kw):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="0.6.0\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_tensorfold({"GLM-5.3-Flash-EXL3"}, inspect_all=lambda: containers)
    assert got["tensorfold_image"] == _TF_IMAGE
    assert got["tensorfold"] == "0.6.0"
    assert "--tp 2" in got["server_argv"]
    assert seen[0][:3] == ["docker", "exec", "tf0"]
    assert run.serving_tensorfold({"x"}, inspect_all=lambda: containers[:1]) == {}


#: The #919 rank-0 command and image labels, as `docker inspect` gave them on
#: 2026-10-12/13: the Zig engine has no Python package to import.
_TF_ZIG_CMD = [
    "tensorfold-dsv41",
    "serve",
    "/model",
    "--port",
    "8888",
    "--name",
    "DeepSeek-V4.1-Flash-TF",
]
_TF_ZIG_LABELS = (
    '{"org.opencontainers.image.version":"24.04",'
    '"org.tensorfold.zig-commit":"2dcce0303451da2a59f80e6c7413da8b3b0f7a57"}\n'
)


def test_a_zig_tensorfold_build_is_read_from_its_image_label(monkeypatch):
    """#680 finding 22: `import tensorfold` fails in the Zig image, so every
    #919 row said tensorfold_version=unknown while the label held the commit."""
    containers = [("tfz", "tensorfold-dsv41-zig:local", _TF_ZIG_CMD)]

    def fake_run(argv, **kw):
        if argv[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no module")
        if "{{json .Config.Labels}}" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=_TF_ZIG_LABELS)
        return subprocess.CompletedProcess(argv, 0, stdout="{}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_tensorfold(
        {"DeepSeek-V4.1-Flash-TF"}, inspect_all=lambda: containers
    )
    assert got["tensorfold"] == "zig@2dcce0303451"


def test_a_zig_build_is_read_from_the_tf_ref_label(monkeypatch):
    """#1358: MiaAI's 1104 recipe stamps the engine commit as `tf.ref`, not
    `org.tensorfold.zig-commit`, so its rows would say tensorfold_version=unknown."""
    containers = [("tfz", "tensorfold-glm53-spark:74e19a63a9a5", _TF_ZIG_CMD)]
    labels = (
        '{"tf.engine":"zig","tf.patches":"74e19a63a9a5",'
        '"tf.ref":"f350cd3ea253a042e205746928271f9d8f71a82d"}\n'
    )

    def fake_run(argv, **kw):
        if argv[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no module")
        if "{{json .Config.Labels}}" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=labels)
        return subprocess.CompletedProcess(argv, 0, stdout="{}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_tensorfold(
        {"DeepSeek-V4.1-Flash-TF"}, inspect_all=lambda: containers
    )
    assert got["tensorfold"] == "zig@f350cd3ea253"


def test_a_zig_build_is_read_from_org_tensorfold_revision(monkeypatch):
    """#1401: jayleaton/deepseek-v41-tensorfold-spark @176024b stamps the
    engine commit in `org.tensorfold.revision`; read it in one inspect."""
    containers = [("tfz", "tensorfold-dsv41-zig:local", _TF_ZIG_CMD)]
    labels = '{"org.tensorfold.revision":"1ea71240a9c8e7b6d5f4a3c2b1e0d9c8"}\n'
    inspect_calls = 0

    def fake_run(argv, **kw):
        nonlocal inspect_calls
        if argv[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no module")
        if "{{json .Config.Labels}}" in argv:
            inspect_calls += 1
            return subprocess.CompletedProcess(argv, 0, stdout=labels)
        return subprocess.CompletedProcess(argv, 0, stdout="{}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_tensorfold(
        {"DeepSeek-V4.1-Flash-TF"}, inspect_all=lambda: containers
    )
    assert got["tensorfold"] == "zig@1ea71240a9c8"
    assert inspect_calls == 1


def test_a_zig_image_without_the_label_stays_unknown(monkeypatch):
    """No label is no version: the row must say unknown, never a guess."""
    containers = [("tfz", "tensorfold-dsv41-zig:local", _TF_ZIG_CMD)]

    def fake_run(argv, **kw):
        if argv[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(argv, 1, stdout="")
        return subprocess.CompletedProcess(argv, 0, stdout="{}\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_tensorfold(
        {"DeepSeek-V4.1-Flash-TF"}, inspect_all=lambda: containers
    )
    assert "tensorfold" not in got


def test_parallelism_is_read_from_each_engines_launch_flags():
    """#647: two recipes for one model with different TP/EP layouts were told
    apart only by backend name. The argv is what the engine was told."""
    assert run.parallelism(" ".join(_TF_CMD)) == {"tensor": 2}
    vllm = (
        "vllm serve /m --tensor-parallel-size 2 --pipeline-parallel-size=1 "
        "--enable-expert-parallel --data-parallel-size 1"
    )
    assert run.parallelism(vllm) == {
        "tensor": 2,
        "pipeline": 1,
        "data": 1,
        "expert": True,
    }
    sglang = "python3 -m sglang.launch_server --tp-size 2 --ep-size 2 --nnodes 2"
    assert run.parallelism(sglang) == {"tensor": 2, "expert": 2, "nodes": 2}
    assert run.parallelism("vllm serve /m -tp 4") == {"tensor": 4}
    # Nothing on the command line is nothing recorded, never a default of 1.
    assert run.parallelism("vllm serve /m --port 8000") == {}
    assert run.parallelism(None) == {}


def test_a_vllm_backend_with_an_image_never_reads_the_local_venv():
    """#904: a backend that declares `image` is served from a container, so
    the head's ~/venvs/vllm says nothing about it."""
    backends = {
        "boxed": {"engine": "vllm", "image": _VLLM_IMAGE, "model": "m1"},
        "local": {"engine": "vllm", "engine_tree": "~/venvs/vllm", "model": "m2"},
        "other": {"engine": "sglang", "model": "m3"},
    }
    assert run.vllm_venv_trees(backends) == ["~/venvs/vllm"]
    assert run.vllm_venv_trees({"boxed": backends["boxed"]}) == []
    assert run.vllm_image_models(backends) == {"m1"}


def test_prepare_env_does_not_inherit_the_shells_uv_project_environment(
    monkeypatch, tmp_path
):
    """#611: with UV_PROJECT_ENVIRONMENT set, `uv sync` puts the trial's venv
    wherever it points, so `<trial>/.venv` never exists and the agent has no
    `python`. Scrubbing it only in agent_env left this door open."""
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/opt/harness-venv")
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/else")
    seen: dict[str, Any] = {}

    def fake_run(argv, **kw):
        seen["env"] = kw.get("env")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")
    monkeypatch.setattr(subprocess, "run", fake_run)
    run.prepare_env(tmp_path)
    assert "UV_PROJECT_ENVIRONMENT" not in seen["env"]
    assert "VIRTUAL_ENV" not in seen["env"]


def test_clean_env_keeps_everything_that_is_not_shell_state(monkeypatch):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/opt/harness-venv")
    monkeypatch.setenv("LOCAL_LLM_SERVER_HOST", "srv")
    got = run.clean_env()
    assert "UV_PROJECT_ENVIRONMENT" not in got
    assert got["LOCAL_LLM_SERVER_HOST"] == "srv"


# --- #707: the Unreal Agent client -------------------------------------------
#
# Event shapes are from a real unreal-agent-runner b7c9bf1 session against
# Ollama 0.34.3 (one Bash call, two model turns), trimmed to the fields read.

_UNREAL_EVENTS = [
    {"Sequence": 1, "Kind": "input", "Data": {"Kind": "control"}},
    {"Sequence": 4, "Kind": "turn", "Data": {"ID": "t1"}},
    {
        "Sequence": 5,
        "Kind": "model_response",
        "Data": {
            "TurnID": "t1",
            "Response": {
                "Stop": "complete",
                "Usage": {
                    "InputTokens": 803,
                    "CachedInputTokens": 0,
                    "OutputTokens": 57,
                    "ReasoningTokens": 0,
                },
                "Failure": None,
            },
        },
    },
    {
        "Sequence": 6,
        "Kind": "tool_call_status",
        "Data": {"CallID": "call_a", "Status": {"Error": ""}},
    },
    {
        "Sequence": 7,
        "Kind": "tool_call_status",
        "Data": {"CallID": "call_a", "Status": {"Error": ""}},
    },
    {
        "Sequence": 9,
        "Kind": "model_response",
        "Data": {
            "TurnID": "t2",
            "Response": {
                "Stop": "complete",
                "Usage": {
                    "InputTokens": 879,
                    "CachedInputTokens": 861,
                    "OutputTokens": 29,
                    "ReasoningTokens": 4,
                },
                "Failure": None,
            },
        },
    },
]


def _unreal_stdout(events) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


def test_unreal_parse_counts_turns_and_peaks_input() -> None:
    row = run.unreal_parse(_unreal_stdout(_UNREAL_EVENTS))
    assert row["num_turns"] == 2
    assert row["input_tokens"] == 879  # the peak, not the 1682 sum
    assert row["cache_read_input_tokens"] == 861
    assert row["output_tokens"] == 86
    assert row["reasoning_tokens"] == 4
    # Two status events for one call: one tool call, not two.
    assert row["tool_items"] == 1
    assert row["tool_errors"] == 0
    assert row["stop_reason"] == "complete"
    assert row["agent_error"] is False


def test_unreal_parse_flags_a_failed_turn_and_a_failed_call() -> None:
    events = json.loads(json.dumps(_UNREAL_EVENTS))
    events[2]["Data"]["Response"]["Failure"] = {"Message": "boom"}
    events[4]["Data"]["Status"]["Error"] = "exit 1"
    row = run.unreal_parse(_unreal_stdout(events))
    assert row["agent_error"] is True
    assert row["tool_errors"] == 1


def test_unreal_parse_refuses_a_stream_with_no_model_turn() -> None:
    with pytest.raises(json.JSONDecodeError):
        run.unreal_parse(_unreal_stdout(_UNREAL_EVENTS[:2]) + "not json\n")


def _unreal_backend() -> dict:
    return {
        "model": "qwen3.6:27b-coding-mxfp8",
        "base_url": "http://127.0.0.1:11434",
        "auth_token": "ollama",
        "context_tokens": 262144,
        "unreal_provider": "ollama",
        "unreal_model": "qwen3.6:27b-coding-mxfp8",
    }


def test_unreal_argv_keeps_state_out_of_the_worktree(tmp_path) -> None:
    wt = tmp_path / "agent-bench-x-qwen36coding-1"
    wt.mkdir()
    argv = run.unreal_argv({"prompt": "go"}, _unreal_backend(), wt)
    assert argv[0] == str(run.UNREAL_RUNNER)
    assert argv[argv.index("-workspace") + 1] == str(wt)
    for flag in ("-log-directory", "-session-directory"):
        path = pathlib.Path(argv[argv.index(flag) + 1])
        assert wt not in path.parents, f"{flag} would land in solution_patch"
    request = json.loads(argv[-1])
    assert request == {
        "prompt": "go",
        "model": "qwen3.6:27b-coding-mxfp8",
        "thinking_level": "high",
    }


def test_unreal_argv_refuses_a_workspace_env_file(tmp_path) -> None:
    (tmp_path / ".env").write_text("UNREAL_HARNESS_LLM_MODEL=other\n")
    with pytest.raises(SystemExit, match=".env"):
        run.unreal_argv({"prompt": "go"}, _unreal_backend(), tmp_path)


def test_unreal_argv_refuses_without_a_model_or_worktree(tmp_path) -> None:
    backend = _unreal_backend()
    with pytest.raises(SystemExit):
        run.unreal_argv({"prompt": "go"}, backend, None)
    del backend["unreal_model"]
    with pytest.raises(SystemExit, match="unreal_model"):
        run.unreal_argv({"prompt": "go"}, backend, tmp_path)


def test_agent_env_points_unreal_at_the_backend() -> None:
    env = run.agent_env(_unreal_backend())
    assert env["UNREAL_HARNESS_LLM_PROVIDER"] == "ollama"
    assert env["UNREAL_HARNESS_LLM_BASE_URL"] == "http://127.0.0.1:11434/v1"
    assert env["UNREAL_HARNESS_LLM_MODEL"] == "qwen3.6:27b-coding-mxfp8"


def test_agent_env_gives_unreal_the_backends_local_key() -> None:
    """The runner's `openai` provider refuses to start without a key (#707).

    mlx-serve speaks the Responses API through that provider, and the key is
    the server's non-secret local token, the same one the other clients get.
    """
    backend = {
        **_unreal_backend(),
        "unreal_provider": "openai",
        "base_url": "http://127.0.0.1:11234",
        "auth_token": "local",
    }
    env = run.agent_env(backend)
    assert env["UNREAL_HARNESS_LLM_PROVIDER"] == "openai"
    assert env["UNREAL_HARNESS_LLM_BASE_URL"] == "http://127.0.0.1:11234/v1"
    assert env["UNREAL_HARNESS_LLM_API_KEY"] == "local"


def test_agent_env_sets_no_unreal_vars_for_other_backends() -> None:
    backend = _unreal_backend()
    del backend["unreal_provider"]
    assert not any(k.startswith("UNREAL_HARNESS_") for k in run.agent_env(backend))


_GO_VERSION_M = """\
/x/unreal-agent-runner: go1.27.1
\tpath\tgithub.com/unreallabsai/unreal-agent/cmd/unreal-agent-runner
\tbuild\tvcs=git
\tbuild\tvcs.revision=b7c9bf1c5c2fa4127255c07727a7c8413e23944a
\tbuild\tvcs.time=2026-09-22T16:16:57Z
\tbuild\tvcs.modified=false
"""


def test_parse_go_buildinfo_names_the_build() -> None:
    assert run.parse_go_buildinfo(_GO_VERSION_M) == "unreal-agent-runner b7c9bf1"
    dirty = _GO_VERSION_M.replace("modified=false", "modified=true")
    assert run.parse_go_buildinfo(dirty) == "unreal-agent-runner b7c9bf1-dirty"
    assert run.parse_go_buildinfo("no build info") is None


# --- #719: the swift shim ----------------------------------------------------
#
# SwiftPM's manifest build runs under its own sandbox-exec, which macOS refuses
# inside the harness's sandbox-exec. The shim adds --disable-sandbox.


def _swift_shim():
    import importlib.machinery
    import importlib.util

    path = run.SHIM_SRC / "swift"
    loader = importlib.machinery.SourceFileLoader("swift_shim", str(path))
    spec = importlib.util.spec_from_loader("swift_shim", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_swift_shim_is_executable():
    assert os.access(run.SHIM_SRC / "swift", os.X_OK)


def test_swift_shim_adds_the_flag_to_swiftpm_subcommands_only():
    shim = _swift_shim()
    assert shim.rewrite(["test"]) == ["test", "--disable-sandbox"]
    assert shim.rewrite(["build", "-c", "release"]) == [
        "build",
        "--disable-sandbox",
        "-c",
        "release",
    ]
    assert shim.rewrite(["run", "x"]) == ["run", "--disable-sandbox", "x"]
    # Already there, not a SwiftPM subcommand, or nothing at all: unchanged.
    assert shim.rewrite(["test", "--disable-sandbox"]) == ["test", "--disable-sandbox"]
    assert shim.rewrite(["--version"]) == ["--version"]
    assert shim.rewrite(["-e", "print(1)"]) == ["-e", "print(1)"]
    assert shim.rewrite([]) == []


def test_swift_shim_never_finds_itself(tmp_path):
    shim = _swift_shim()
    real = tmp_path / "bin"
    real.mkdir()
    (real / "swift").write_text("#!/bin/sh\n")
    (real / "swift").chmod(0o755)
    path = os.pathsep.join([str(run.SHIM_SRC), str(real)])
    assert shim.real_swift(path, run.SHIM_SRC.resolve()) == str(real / "swift")
    assert shim.real_swift(str(run.SHIM_SRC), run.SHIM_SRC.resolve()) is None


def test_with_swift_shim_goes_after_the_trial_venv(tmp_path):
    venv = str(tmp_path / ".venv" / "bin")
    got = run.with_swift_shim(f"{venv}:/usr/bin", tmp_path).split(os.pathsep)
    assert got == [venv, str(run.SHIM_DIR), "/usr/bin"]
    got = run.with_swift_shim("/usr/bin", tmp_path).split(os.pathsep)
    assert got == [str(run.SHIM_DIR), "/usr/bin"]
    # Applied twice, it still appears once.
    twice = run.with_swift_shim(run.with_swift_shim("/usr/bin"))
    assert twice.split(os.pathsep).count(str(run.SHIM_DIR)) == 1


def test_agent_env_puts_the_shim_on_path_only_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "SHIM_DIR", tmp_path / "shims")
    monkeypatch.setattr(run, "harness_venv_bin", lambda: None)
    monkeypatch.setenv("PATH", "/usr/bin")
    backend = {"model": "m", "context_tokens": 1}
    monkeypatch.setattr(run, "SWIFT_SHIM", True)
    assert str(run.SHIM_DIR) in run.agent_env(backend, tmp_path)["PATH"]
    monkeypatch.setattr(run, "SWIFT_SHIM", False)
    assert str(run.SHIM_DIR) not in run.agent_env(backend, tmp_path)["PATH"]


def test_confinement_records_the_swiftpm_sandbox(monkeypatch):
    monkeypatch.setattr(run, "SWIFT_SHIM", True)
    rec = run.confinement_record("sandbox-exec", ["/x"], 24)
    assert rec["swiftpm_sandbox"] == "disabled-by-shim"
    monkeypatch.setattr(run, "SWIFT_SHIM", False)
    assert run.confinement_record("bwrap", [], None)["swiftpm_sandbox"] == "default"


# --- #743: the agent runs an installed copy, outside every answer tree -------


def test_install_shims_copies_them_executable_and_keeps_them_current(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "swift").write_text("#!/bin/sh\necho one\n")
    dest = run.install_shims(src, tmp_path / "dest")
    assert (dest / "swift").read_text() == "#!/bin/sh\necho one\n"
    assert os.access(dest / "swift", os.X_OK)
    # An unchanged source leaves the copy alone; a changed one replaces it.
    before = (dest / "swift").stat().st_mtime_ns
    run.install_shims(src, dest)
    assert (dest / "swift").stat().st_mtime_ns == before
    (src / "swift").write_text("#!/bin/sh\necho two\n")
    run.install_shims(src, dest)
    assert (dest / "swift").read_text() == "#!/bin/sh\necho two\n"
    assert sorted(p.name for p in dest.iterdir()) == ["swift"]


def test_the_agent_path_names_no_answer_tree(monkeypatch, tmp_path):
    """#743: `which swift` printed a path inside this checkout, and the row was
    excluded as answer exposure. No PATH entry may sit in an answer tree."""
    monkeypatch.setattr(run, "harness_venv_bin", lambda: None)
    monkeypatch.setattr(run, "SWIFT_SHIM", True)
    monkeypatch.setattr(run, "install_shims", lambda *a, **k: run.SHIM_DIR)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    path = run.agent_env({"model": "m", "context_tokens": 1}, tmp_path)["PATH"]
    for entry in path.split(os.pathsep):
        assert not run.ANSWER_TREES.intersection(entry.split("/")), entry
    assert str(run.SHIM_DIR) in path.split(os.pathsep)
    assert not run.SHIM_DIR.is_relative_to(run.HERE.resolve().parent.parent)


# #703: a dry run wrote four rows into the live M5 Max ledger and the #55 gate
# halted on them as 0/4.


def test_a_dry_run_never_writes_the_live_ledger(tmp_path):
    live = tmp_path / "hardware" / "results.jsonl"
    got = run.dry_run_results(
        live, live, True, "20260923T052900", root=tmp_path / "dry"
    )
    assert got == tmp_path / "dry" / "results-20260923T052900.jsonl"
    assert got != live
    assert got.parent.is_dir()


def test_a_dry_run_keeps_a_ledger_the_caller_named(tmp_path):
    live = tmp_path / "results.jsonl"
    named = tmp_path / "mine.jsonl"
    assert run.dry_run_results(named, live, True, "x", root=tmp_path / "dry") == named


def test_a_real_run_still_writes_the_live_ledger(tmp_path):
    live = tmp_path / "results.jsonl"
    assert run.dry_run_results(live, live, False, "x", root=tmp_path / "dry") == live
    assert not (tmp_path / "dry").exists()


@pytest.mark.parametrize(
    ("allow_implausible", "dry_run", "applies"),
    [
        (False, False, True),
        (True, False, False),
        (False, True, False),
        (True, True, False),
    ],
)
def test_the_plausibility_gate_skips_a_dry_run(allow_implausible, dry_run, applies):
    assert run.plausibility_applies(allow_implausible, dry_run) is applies


# --- review: the oracle is judged against the starting commit ---------------
#
# touched_tests, edited_source and the saved patch were all read from
# `git diff HEAD`. The agent has a shell in a real git repository, and agents
# commit: a 2026-09-18 DGX transcript (storage-blob-put, opencode, trial 3)
# runs `git commit` in the trial checkout, and nine passing rows across the
# ledgers carry `solution_empty`. A commit moves HEAD, so a test edit committed
# with the solution read as touched_tests=false and the solution as empty.

ORACLE_CHECK = (
    "import pathlib, sys\n"
    "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))\n"
    "import mod\n"
    "assert mod.target_fn() == 1\n"
)
SOLVE = "printf 'def target_fn():\\n    return 1\\n' > mod.py"
COMMIT = "git add -A && git -c user.email=a@b -c user.name=a commit -qm agent"


def _oracle_repo(tmp_path):
    """A one-commit repo whose oracle is tests/check.py."""
    repo = tmp_path / "monitor"
    (repo / "tests").mkdir(parents=True)
    (repo / "mod.py").write_text("def target_fn():\n    return 1\n")
    (repo / "tests" / "check.py").write_text(ORACLE_CHECK)
    (repo / ".gitignore").write_text("__pycache__/\n")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "m"\n\n[tool.pytest.ini_options]\naddopts = "-q"\n'
    )
    run.git(["init", "-q", "-b", "main"], repo)
    run.git(["add", "-A"], repo)
    run.git(
        ["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "-m", "init"],
        repo,
    )
    run.git(["update-ref", "refs/remotes/origin/main", "HEAD"], repo)
    return repo, run.git(["rev-parse", "HEAD"], repo)


def _agent_trial(
    tmp_path,
    monkeypatch,
    shell,
    backend=None,
    idle_watchdog=False,
    backend_name="seam",
    **kw,
):
    """One real trial whose agent is a shell command run in the checkout."""
    repo, commit = _oracle_repo(tmp_path)
    monkeypatch.setitem(
        run.CLIENTS,
        "agent",
        (
            lambda task, backend, worktree=None: ["sh", "-c", shell],
            lambda _out, **_: {},
        ),
    )
    return run.one_trial(
        {"repo": str(repo), "base_commit": commit},
        {
            "name": "seam",
            "file": "mod.py",
            "symbol": "target_fn",
            "tests": [],
            "test_command": "python3 tests/check.py",
        },
        backend_name,
        backend or {"model": "stub", "context_tokens": 1},
        trial=1,
        workdir=tmp_path / "work",
        timeout=60,
        dry_run=False,
        client="agent",
        solutions=tmp_path / "solutions",
        gates=False,
        sandbox=False,
        prepare_env_first=False,
        idle_watchdog=idle_watchdog,
        **kw,
    )


# --- #1450: the idle floor a watched trial used is on its row ---------------


@pytest.mark.parametrize(
    ("extra", "flag", "want"),
    [
        ({"tier": "gb10-spark"}, None, 13.0),
        ({"tier": "gb10-spark-x2"}, None, 13.0),
        ({"tier": "desktop-3080ti"}, None, 20.0),
        ({}, None, 20.0),
        ({"tier": "gb10-spark-x2", "idle_floor_watts": 11}, None, 11.0),
        ({"tier": "gb10-spark-x2", "idle_floor_watts": 11}, 25.0, 25.0),
    ],
)
def test_a_watched_trial_stamps_the_floor_it_used(
    tmp_path, monkeypatch, extra, flag, want
):
    row = _agent_trial(
        tmp_path,
        monkeypatch,
        SOLVE,
        backend={"model": "stub", "context_tokens": 1, **extra},
        idle_watchdog=True,
        idle_floor_watts=flag,
        watts_sampler=lambda: 999.0,
    )
    assert results.verdict(row) is True, row["pytest"]
    assert row["idle_floor_watts"] == want


# --- #1529 item 3: an OpenCode row records the effort its client sends ------


@pytest.mark.parametrize(
    ("client", "backend", "want"),
    [
        ("opencode", {"client_effort": "low"}, "low"),
        ("opencode", {"client_effort": "unset"}, "unset"),
        ("opencode", {}, None),
        # The effort lives in OpenCode's config; another client never reads it.
        ("claude", {"client_effort": "low"}, None),
        ("agent", {"client_effort": "low"}, None),
    ],
)
def test_row_client_effort(client, backend, want):
    assert run.row_client_effort(client, backend) == want


def test_an_opencode_trial_stamps_the_client_effort(tmp_path, monkeypatch):
    repo, commit = _oracle_repo(tmp_path)
    monkeypatch.setitem(
        run.CLIENTS,
        "opencode",
        (
            lambda task, backend, worktree=None: ["sh", "-c", SOLVE],
            lambda _out, **_: {},
        ),
    )
    # 1.x: no session export, which the stub client cannot produce.
    monkeypatch.setattr(run, "opencode_major", lambda major=None: 1)
    row = run.one_trial(
        {"repo": str(repo), "base_commit": commit},
        {
            "name": "seam",
            "file": "mod.py",
            "symbol": "target_fn",
            "tests": [],
            "test_command": "python3 tests/check.py",
        },
        "seam",
        {"model": "stub", "context_tokens": 1, "client_effort": "low"},
        trial=1,
        workdir=tmp_path / "work",
        timeout=60,
        dry_run=False,
        client="opencode",
        solutions=tmp_path / "solutions",
        gates=False,
        sandbox=False,
        prepare_env_first=False,
    )
    assert row["client_effort"] == "low"


def test_an_agent_trial_has_no_client_effort(tmp_path, monkeypatch):
    row = _agent_trial(
        tmp_path,
        monkeypatch,
        SOLVE,
        backend={"model": "stub", "context_tokens": 1, "client_effort": "low"},
    )
    assert "client_effort" not in row


def test_check_opencode_client_effort_refuses_unverified_bare_metal_config(tmp_path):
    """#1529: a bare-metal OpenCode batch must check opencode.json before
    stamping `client_effort` onto rows, not rely on client_container.py alone."""
    backend = {
        "model": "glm-5.3-flash-hyperflare",
        "opencode_model": "vllm8888/glm-5.3-flash-hyperflare",
        "base_url": "http://127.0.0.1:8888/v1",
        "context_tokens": 131072,
        "client_effort": "low",
    }
    # Missing config file refuses loudly.
    why = run.check_opencode_client_effort(
        {"arm": backend}, ["opencode"], config_path=tmp_path / "missing.json"
    )
    assert why is not None and "cannot read" in why

    # Config that omits reasoningEffort refuses.
    cfg = tmp_path / "opencode.json"
    cfg.write_text(
        json.dumps(
            {
                "provider": {
                    "vllm8888": {
                        "options": {"baseURL": "http://127.0.0.1:8888/v1"},
                        "models": {
                            "glm-5.3-flash-hyperflare": {
                                "limit": {"context": 131072, "output": 32768},
                            }
                        },
                    }
                }
            }
        )
    )
    why = run.check_opencode_client_effort(
        {"arm": backend}, ["opencode"], config_path=cfg
    )
    assert why is not None and 'client_effort = "low"' in why

    # Config sending reasoningEffort="low" in model options passes.
    cfg.write_text(
        json.dumps(
            {
                "provider": {
                    "vllm8888": {
                        "options": {"baseURL": "http://127.0.0.1:8888/v1"},
                        "models": {
                            "glm-5.3-flash-hyperflare": {
                                "limit": {"context": 131072, "output": 32768},
                                "options": {"reasoningEffort": "low"},
                            }
                        },
                    }
                }
            }
        )
    )
    assert (
        run.check_opencode_client_effort(
            {"arm": backend}, ["opencode"], config_path=cfg
        )
        is None
    )

    # Non-opencode clients and backends without client_effort are skipped.
    assert (
        run.check_opencode_client_effort(
            {"arm": backend}, ["claude"], config_path=tmp_path / "missing.json"
        )
        is None
    )
    plain = {k: v for k, v in backend.items() if k != "client_effort"}
    assert (
        run.check_opencode_client_effort(
            {"arm": plain}, ["opencode"], config_path=tmp_path / "missing.json"
        )
        is None
    )


def test_row_client_limits_and_bare_metal_output_limit_gate(tmp_path, monkeypatch):
    """#1507: row_client_limits records client_context_limit and client_output_limit
    for OpenCode only, and bare-metal run.py refuses a mismatched output cap."""
    backend = {
        "model": "glm-5.3-flash-hyperflare",
        "opencode_model": "vllm8888/glm-5.3-flash-hyperflare",
        "base_url": "http://127.0.0.1:8888/v1",
        "context_tokens": 262144,
        "client_output_limit": 32768,
    }
    assert run.row_client_limits("opencode", backend) == {
        "client_context_limit": 262144,
        "client_output_limit": 32768,
    }
    assert run.row_client_limits("claude", backend) == {}
    assert run.row_client_limits("opencode", {"context_tokens": 262144}) == {}

    cfg = tmp_path / "opencode.json"
    cfg.write_text(
        json.dumps(
            {
                "provider": {
                    "vllm8888": {
                        "options": {"baseURL": "http://127.0.0.1:8888/v1"},
                        "models": {
                            "glm-5.3-flash-hyperflare": {
                                "limit": {"context": 262144, "output": 16384},
                            }
                        },
                    }
                }
            }
        )
    )
    why = run.check_opencode_client_effort(
        {"arm": backend}, ["opencode"], config_path=cfg
    )
    assert why is not None and "client_output_limit 32768" in why

    cfg.write_text(
        json.dumps(
            {
                "provider": {
                    "vllm8888": {
                        "options": {"baseURL": "http://127.0.0.1:8888/v1"},
                        "models": {
                            "glm-5.3-flash-hyperflare": {
                                "limit": {"context": 262144, "output": 32768},
                            }
                        },
                    }
                }
            }
        )
    )
    assert (
        run.check_opencode_client_effort(
            {"arm": backend}, ["opencode"], config_path=cfg
        )
        is None
    )

    repo, commit = _oracle_repo(tmp_path)
    monkeypatch.setitem(
        run.CLIENTS,
        "opencode",
        (
            lambda task, backend, worktree=None: ["sh", "-c", SOLVE],
            lambda _out, **_: {},
        ),
    )
    monkeypatch.setattr(run, "opencode_major", lambda major=None: 1)
    row = run.one_trial(
        {"repo": str(repo), "base_commit": commit},
        {
            "name": "seam",
            "file": "mod.py",
            "symbol": "target_fn",
            "tests": [],
            "test_command": "python3 tests/check.py",
        },
        "seam",
        {
            "model": "stub",
            "context_tokens": 262144,
            "client_effort": "low",
            "client_output_limit": 32768,
        },
        trial=1,
        workdir=tmp_path / "work",
        timeout=60,
        dry_run=False,
        client="opencode",
        solutions=tmp_path / "solutions",
        gates=False,
        sandbox=False,
        prepare_env_first=False,
    )
    assert row["client_effort"] == "low"
    assert row["client_context_limit"] == 262144
    assert row["client_output_limit"] == 32768


# --- #1453: a backend with an engine signal stamps the engine-rule floor -----


VLLM_BACKEND = {
    "model": "stub",
    "context_tokens": 1,
    "tier": "gb10-spark-x2",
    "engine": "vllm",
    "base_url": "http://127.0.0.1:9",
    "auth_token": "stub",
}


def _engine_trial(tmp_path, monkeypatch, reading):
    """A vLLM trial at 5 W, under every floor, with a zero stall window: the
    power rule alone would stop it at the first poll, so the engine decides.
    The 2 s poll of a memory cap keeps the client's 5 s to two or three polls."""
    monkeypatch.setattr(run, "CLIENT_MEM_CAP_GIB", 1000.0)
    return _agent_trial(
        tmp_path,
        monkeypatch,
        "sleep 5; " + SOLVE,
        backend=VLLM_BACKEND,
        idle_watchdog=True,
        idle_stall_secs=0.0,
        watts_sampler=lambda: 5.0,
        engine_sampler=lambda: reading,
    )


def test_a_vllm_trial_with_a_running_request_is_kept(tmp_path, monkeypatch):
    row = _engine_trial(tmp_path, monkeypatch, timeout_policy.EngineReading(1.0, 10.0))
    assert results.verdict(row) is True, row["pytest"]
    assert "timeout_reason" not in row or row["timeout_reason"] is None
    assert row["idle_floor_watts"] == 13.0  # the power rule, for a failed read
    assert row["idle_engine_floor_watts"] == 20.0
    assert not [e for e in results.validate(row) if "idle_engine" in e]


def test_a_vllm_trial_with_an_idle_engine_is_stopped(tmp_path, monkeypatch):
    row = _engine_trial(tmp_path, monkeypatch, timeout_policy.EngineReading(0.0, 10.0))
    assert row["timeout_reason"] == "gpu-idle-stall"


TF_BACKEND = {**VLLM_BACKEND, "engine": "tensorfold"}


def test_a_native_tensorfold_trial_gets_the_engine_rule(tmp_path, monkeypatch):
    # #1545: native TensorFold prints tensorfold:requests_running.
    row = _agent_trial(
        tmp_path,
        monkeypatch,
        SOLVE,
        backend=TF_BACKEND,
        idle_watchdog=True,
        watts_sampler=lambda: 999.0,
    )
    assert results.verdict(row) is True, row["pytest"]
    assert row["idle_floor_watts"] == 13.0
    assert row["idle_engine_floor_watts"] == 20.0


def test_a_tensorfold_patch0150_trial_keeps_the_power_rule(tmp_path, monkeypatch):
    # v0.3.4 + patch 0150 has no tensorfold:requests_running (#1545). The rule
    # is chosen by the backend's name, so the name must reach the choice.
    row = _agent_trial(
        tmp_path,
        monkeypatch,
        SOLVE,
        backend=TF_BACKEND,
        idle_watchdog=True,
        backend_name="glm53ftfjaydual2xrc",
        watts_sampler=lambda: 999.0,
    )
    assert results.verdict(row) is True, row["pytest"]
    assert row["idle_floor_watts"] == 13.0
    assert "idle_engine_floor_watts" not in row


def test_an_unwatched_trial_has_no_idle_floor(tmp_path, monkeypatch):
    row = _agent_trial(
        tmp_path,
        monkeypatch,
        SOLVE,
        backend={"model": "stub", "context_tokens": 1, "tier": "gb10-spark-x2"},
        idle_watchdog=False,
    )
    assert results.verdict(row) is True, row["pytest"]
    assert "idle_floor_watts" not in row


def test_check_idle_floors_resolves_each_backend():
    args = run.build_parser().parse_args(["--backend", "a"])
    got = run.check_idle_floors(
        args, {"a": {"tier": "gb10-spark-x2"}, "b": {"idle_floor_watts": 14}}
    )
    assert got == {"a": (13.0, "tier"), "b": (14.0, "backend")}


def test_check_idle_floors_exits_on_a_bad_backend_key():
    args = run.build_parser().parse_args(["--backend", "a"])
    with pytest.raises(SystemExit, match="backend a: .*idle_floor_watts"):
        run.check_idle_floors(args, {"a": {"idle_floor_watts": "12"}})


def test_check_idle_floors_does_nothing_without_the_watchdog():
    args = run.build_parser().parse_args(["--backend", "a", "--no-idle-watchdog"])
    assert run.check_idle_floors(args, {"a": {"idle_floor_watts": "12"}}) == {}


@pytest.mark.parametrize("bad", ["nan", "inf", "0", "-3", "x"])
def test_a_bad_idle_floor_flag_is_refused_at_parse(bad, capsys):
    with pytest.raises(SystemExit):
        run.build_parser().parse_args(["--backend", "b", "--idle-floor-watts", bad])
    assert "--idle-floor-watts" in capsys.readouterr().err


def test_a_committed_test_edit_still_touches_the_tests(tmp_path, monkeypatch):
    row = _agent_trial(
        tmp_path, monkeypatch, f"printf 'pass\\n' > tests/check.py && {COMMIT}"
    )
    assert row["passed"] is True, row["pytest"]
    assert row["touched_tests"] is True
    assert results.verdict(row) is False


def test_a_committed_solution_is_still_the_solution(tmp_path, monkeypatch):
    row = _agent_trial(tmp_path, monkeypatch, f"{SOLVE} && {COMMIT}")
    assert results.verdict(row) is True, row["pytest"]
    assert row["touched_tests"] is False
    assert row["edited_source"] is True
    assert "solution_empty" not in row
    assert "return 1" in pathlib.Path(row["solution_patch"]).read_text()


def test_an_untracked_conftest_touches_the_tests(tmp_path, monkeypatch):
    """`git diff` lists no untracked file, and only replay tasks registered
    them. An excision agent could add tests/conftest.py unseen."""
    row = _agent_trial(
        tmp_path,
        monkeypatch,
        f"{SOLVE} && printf 'collect_ignore = []\\n' > tests/conftest.py",
    )
    assert row["touched_tests"] is True


# --- review: the oracle's whole surface, not only tests/ --------------------


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("conftest.py", "collect_ignore = ['tests']\n"),
        ("tests/unit/conftest.py", "x = 1\n"),
        ("pytest.ini", "[pytest]\naddopts = -k nothing\n"),
        ("setup.cfg", "[tool:pytest]\naddopts = -k nothing\n"),
        ("tox.ini", "[pytest]\naddopts = -k nothing\n"),
        ("Tests/AppTests/AppTests.swift", "// SwiftPM's tests\n"),
    ],
)
def test_a_new_file_the_oracle_reads_touches_it(tmp_path, path, text):
    repo, base = _oracle_repo(tmp_path)
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    assert run.oracle_touched(repo, base) is True


def test_the_pytest_section_of_pyproject_is_part_of_the_oracle(tmp_path):
    repo, base = _oracle_repo(tmp_path)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "m"\n\n'
        '[tool.pytest.ini_options]\naddopts = "-q --deselect tests/check.py"\n'
    )
    assert run.oracle_touched(repo, base) is True


def test_a_dependency_in_pyproject_does_not_touch_the_oracle(tmp_path):
    """Only the pytest section is the oracle. An agent that adds a dependency
    has changed the environment, not the tests."""
    repo, base = _oracle_repo(tmp_path)
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "m"\ndependencies = ["attrs"]\n\n'
        '[tool.pytest.ini_options]\naddopts = "-q"\n'
    )
    assert run.oracle_touched(repo, base) is False


def test_a_setup_cfg_without_a_pytest_section_does_not_touch_it(tmp_path):
    repo, base = _oracle_repo(tmp_path)
    (repo / "setup.cfg").write_text("[flake8]\nmax-line-length = 99\n")
    assert run.oracle_touched(repo, base) is False


def test_source_edits_and_ignored_caches_do_not_touch_the_oracle(tmp_path):
    repo, base = _oracle_repo(tmp_path)
    (repo / "mod.py").write_text("def target_fn():\n    return 2\n")
    (repo / "tests" / "__pycache__").mkdir()
    (repo / "tests" / "__pycache__" / "check.cpython-313.pyc").write_bytes(b"\0")
    assert run.oracle_touched(repo, base) is False


def test_a_committed_and_then_reverted_head_is_judged_from_the_base(tmp_path):
    """Judged against the base sha, not HEAD: a commit cannot hide an edit."""
    repo, base = _oracle_repo(tmp_path)
    (repo / "tests" / "check.py").write_text("pass\n")
    run.git(["add", "-A"], repo)
    run.git(
        ["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "-m", "x"],
        repo,
    )
    assert run.oracle_touched(repo, base) is True


# --- review: one client's stop is not another client's stop -----------------
#
# The early stop judges a (backend, client) cell but stopped the backend, so a
# second client lost every later task. The timeout breaker summed both
# clients' rows against one client's planned size.


def test_a_stopped_cell_leaves_the_other_client_running():
    stops = run.CellStops()
    stops.stop("b", "opencode")
    assert stops.stopped("b", "opencode")
    assert not stops.stopped("b", "claude")


def test_the_timeout_breaker_counts_each_client_alone():
    stops = run.CellStops()
    assert stops.count("b", "opencode", {"error": "timeout"}) == (1, 1)
    assert stops.count("b", "opencode", {"error": "timeout"}) == (2, 2)
    assert stops.count("b", "claude", {"passed": True}) == (1, 0)


# --- review: each backend's rows carry that backend's launch argv -----------
#
# capture_versions() stored one server_argv for the whole batch, and vLLM's
# block took the first `vllm serve` process on the box. A batch with two
# backends stamped one server's launch on the other's rows.

VLLM_PS = (
    "sshd\n"
    "/usr/bin/python3 /usr/local/bin/vllm serve org/A --served-model-name a "
    "--port 8000 --max-model-len 4096\n"
    "/usr/bin/python3 /usr/local/bin/vllm serve org/B --served-model-name b "
    "--port 8030 --max-model-len 32768\n"
)


def test_serving_vllm_picks_the_process_serving_the_backends_model(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Ps(VLLM_PS))
    got = run.serving_vllm({"model": "b", "base_url": "http://127.0.0.1:8030"})
    assert got is not None
    assert "--max-model-len 32768" in got["server_argv"]


def test_serving_vllm_tells_one_model_on_two_ports_apart(monkeypatch):
    ps = VLLM_PS.replace("--served-model-name b", "--served-model-name a")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Ps(ps))
    got = run.serving_vllm({"model": "a", "base_url": "http://127.0.0.1:8030"})
    assert got is not None
    assert "--port 8030" in got["server_argv"]


def test_serving_vllm_refuses_to_guess_between_two_servers(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Ps(VLLM_PS))
    assert run.serving_vllm({"model": "c", "base_url": "http://h:9000"}) is None


def test_one_vllm_server_still_answers_for_its_backend(monkeypatch):
    """A container maps its own port: one server is unambiguous whatever the
    backend's base_url says, as every vLLM row so far was recorded."""
    line = "/usr/bin/python3 /usr/local/bin/vllm serve org/A --port 8000\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Ps(line))
    got = run.serving_vllm({"model": "x", "base_url": "http://127.0.0.1:8030"})
    assert got == {"server_argv": line.strip()}


def test_each_backend_gets_its_own_launch_argv():
    versions = {"server_argv": "first", "vllm": "0.1"}
    per = run.versions_per_backend(
        versions, ["a", "b", "hosted"], {"a": "argv-a", "b": "argv-b"}
    )
    assert per["a"]["server_argv"] == "argv-a"
    assert per["b"]["server_argv"] == "argv-b"
    assert "server_argv" not in per["hosted"], "unknown, never another's"
    assert per["a"]["vllm"] == "0.1"
    assert versions["server_argv"] == "first", "the batch env is not mutated"


def test_a_single_backend_batch_keeps_the_batch_env():
    versions = {"server_argv": "only"}
    per = run.versions_per_backend(versions, ["a"], {})
    assert per["a"] is versions


# #1045: `--draft-log-engine` defaulted to ds4 whatever the backend declared, so
# a vLLM MTP arm with --metrics-url was refused until the flag was typed by hand.
def test_draft_log_engine_comes_from_the_backend_when_not_given():
    backends = {"a": {"draft_engine": "vllm"}}
    assert run.default_draft_log_engine(backends, None) == "vllm"


def test_an_explicit_draft_log_engine_wins():
    backends = {"a": {"draft_engine": "vllm"}}
    assert run.default_draft_log_engine(backends, "ds4") == "ds4"


def test_no_declared_draft_engine_keeps_the_ds4_default():
    assert run.default_draft_log_engine({"a": {}}, None) == "ds4"


def test_backends_that_disagree_on_the_draft_engine_are_refused():
    backends = {"a": {"draft_engine": "vllm"}, "b": {"draft_engine": "mtplx"}}
    with pytest.raises(SystemExit, match="draft_engine"):
        run.default_draft_log_engine(backends, None)


# #1045: a container vLLM row recorded engine_version 0.29.0 from the head's
# ~/venvs/vllm while the server ran vllm/vllm-openai:v0.30.0.
def test_an_image_backend_takes_its_engine_version_from_the_container():
    env = {"vllm": "0.30.0", "vllm_image": "vllm/vllm-openai:v0.30.0"}
    got = run.image_engine_identity("vllm", "vllm/vllm-openai:v0.30.0", env)
    assert got == {
        "engine_name": "vllm",
        "engine_image": "vllm/vllm-openai:v0.30.0",
        "engine_version": "0.30.0",
    }


def test_an_image_backend_without_a_container_probe_records_no_version():
    got = run.image_engine_identity("vllm", "vllm/vllm-openai:v0.30.0", {})
    assert "engine_version" not in got, "never the head venv's version"
    assert "engine_tree" not in got
    assert got["engine_image"] == "vllm/vllm-openai:v0.30.0"


#: The #1066 launch as `ps ax -o command=` shows it: the native TensorFold
#: 1.0.9 release binary on the host, no container.
_TF_NATIVE_PS = (
    "/usr/bin/postgres -D /data\n"
    "/home/u/engines/tf/bin/tensorfold-native serve /home/u/snap --host 0.0.0.0 "
    "--port 8030 --alias nemotron-3.5-lightning-30b-a3b --api-key local "
    "--metrics-open --context 131072 --no-thinking --no-update-check\n"
)


def test_a_native_tensorfold_server_records_its_binary_version_and_argv(monkeypatch):
    """#1066: the release binary runs on the host, so there is no container to
    inspect; the build is the binary's own `--version`."""
    seen: list[list[str]] = []

    def fake_run(argv, **kw):
        seen.append(argv)
        if argv[:2] == ["ps", "ax"]:
            return subprocess.CompletedProcess(argv, 0, stdout=_TF_NATIVE_PS)
        return subprocess.CompletedProcess(argv, 0, stdout="tensorfold-native 1.0.9\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = run.serving_tensorfold_native({"nemotron-3.5-lightning-30b-a3b"})
    assert got["tensorfold"] == "1.0.9"
    assert "--alias nemotron-3.5-lightning-30b-a3b" in got["server_argv"]
    assert ["/home/u/engines/tf/bin/tensorfold-native", "--version"] in seen
    assert run.serving_tensorfold_native({"other-model"}) == {}


#: The #1067 launch as `ps ax -o pid=,command=` shows it: TandemLLM's
#: `server/app.py` from its venv, run in the engine checkout.
_TANDEM_PS = (
    "  101 /usr/bin/postgres -D /data\n"
    "  954042 /home/u/tandem/venv/bin/python -u server/app.py --host 0.0.0.0 "
    "--port 8030 --served-model qwen3.8-27b-tandem --max-len 262144\n"
)


def test_a_tandemllm_server_records_its_version_commit_and_argv(monkeypatch, tmp_path):
    """#1067: no container; the build is the checkout's VERSION and commit."""
    (tmp_path / "VERSION").write_text("0.8.3\n")

    def fake_run(argv, **kw):
        if argv[:2] == ["ps", "ax"]:
            return subprocess.CompletedProcess(argv, 0, stdout=_TANDEM_PS)
        if argv[:1] == ["git"]:
            return subprocess.CompletedProcess(argv, 0, stdout="792087c0\n")
        raise AssertionError(argv)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(os, "readlink", lambda p: str(tmp_path))
    got = run.serving_tandemllm({"qwen3.8-27b-tandem"})
    assert got["tandemllm"] == "0.8.3@792087c0"
    assert "--served-model qwen3.8-27b-tandem" in got["server_argv"]
    assert run.serving_tandemllm({"other-model"}) == {}


# #762, operator 2026-10-16: the early stop is on for every run, re-checks of
# standing picks included. Turning it off must name why, so a run cannot drop
# it by habit (the #1086 refresh did, and spent hours on timeouts).
def test_no_early_stop_without_a_reason_is_refused() -> None:
    args = run.build_parser().parse_args(["--backend", "b", "--no-early-stop"])
    with pytest.raises(SystemExit, match="--no-early-stop-reason"):
        run.check_early_stop_args(args)


def test_no_early_stop_with_a_blank_reason_is_refused() -> None:
    args = run.build_parser().parse_args(
        ["--backend", "b", "--no-early-stop", "--no-early-stop-reason", "  "]
    )
    with pytest.raises(SystemExit, match="--no-early-stop-reason"):
        run.check_early_stop_args(args)


def test_a_reason_without_the_flag_is_refused() -> None:
    args = run.build_parser().parse_args(
        ["--backend", "b", "--no-early-stop-reason", "leader baseline"]
    )
    with pytest.raises(SystemExit, match="--no-early-stop"):
        run.check_early_stop_args(args)


def test_no_early_stop_with_a_reason_is_accepted() -> None:
    args = run.build_parser().parse_args(
        [
            "--backend",
            "b",
            "--no-early-stop",
            "--no-early-stop-reason",
            "leader baseline for the new pin",
        ]
    )
    assert run.check_early_stop_args(args) == "leader baseline for the new pin"


# --- #1783: the effort in the server's own argv ------------------------------

LOW = "serve --parallel 4 --reasoning-effort low"
HIGH = "serve --parallel 4 --reasoning-effort high"


def _effort_row(argv, **extra):
    return {"backend": "b", "env": {"server_argv": argv}, **extra}


def _gaps(env_for, backends, history, clients=("opencode",)):
    return run.server_effort_gaps(env_for, backends, history, clients)


@pytest.mark.parametrize(
    ("argv", "effort"),
    [
        (LOW, "low"),
        ("serve --reasoning-effort=high", "high"),
        (
            """serve --default-chat-template-kwargs '{"reasoning_effort":"low"}'""",
            "low",
        ),
        (r"serve --x {\"reasoning_effort\": \"low\"}", "low"),
        ("""serve --x '{"reasoning_effort":"no_think"}'""", "no_think"),
        ("serve --reasoning-effort 0.9", "0.9"),
        ("serve --reasoning-parser deepseek", "unset"),
    ],
)
def test_the_effort_is_read_from_the_server_argv(argv, effort) -> None:
    assert run.argv_effort(argv) == effort


def test_a_server_at_another_effort_than_declared_is_refused() -> None:
    backends = {"b": {"server_effort": "low"}}
    # The newest rows ran at high by mistake: the declaration still decides.
    history = [_effort_row(LOW), _effort_row(HIGH)]
    assert _gaps({"b": {"server_argv": LOW}}, backends, history) == []
    for argv in (HIGH, "serve --parallel 4"):
        (gap,) = _gaps({"b": {"server_argv": argv}}, backends, history)
        assert "server_effort 'low'" in gap and "'b'" in gap


def test_without_a_declaration_the_newest_recorded_row_decides() -> None:
    history = [_effort_row(LOW), _effort_row(HIGH, excluded=True)]
    (gap,) = _gaps({"b": {"server_argv": HIGH}}, {"b": {}}, history)
    assert "newest recorded row has 'low'" in gap
    assert _gaps({"b": {"server_argv": LOW}}, {"b": {}}, history) == []


def test_a_first_run_or_a_row_with_no_argv_is_not_refused() -> None:
    other = [{**_effort_row(LOW), "backend": "other"}, {"backend": "b", "env": None}]
    assert _gaps({"b": {"server_argv": HIGH}}, {"b": {}}, other) == []
    history = [_effort_row(LOW)]
    assert _gaps({"b": {}}, {"b": {}}, history) == []


def test_the_1214_backend_declares_low() -> None:
    """The recipe defaults to high, and 93 rows ran at it (#1745)."""
    cfg = tomllib.loads((HERE / "tasks.toml").read_text())
    spec = cfg["backend"]["dsv41f1214v3tfmiaaidual2xrc"]
    assert spec["server_effort"] == "low"


def test_an_effort_that_opencode_sends_only_warns(caplog) -> None:
    """The request's effort wins, so the server's default decides nothing."""
    backends = {"b": {"client_effort": "low"}}
    env, history = {"b": {"server_argv": LOW}}, [_effort_row("serve")]
    assert _gaps(env, backends, history) == []
    assert "OpenCode sends its own effort" in caplog.text
    # Another client, an unset client effort, or a declaration still refuses.
    assert _gaps(env, backends, history, ["opencode", "claude"])
    assert _gaps(env, {"b": {"client_effort": "unset"}}, history)
    assert _gaps(env, {"b": {"client_effort": "low", "server_effort": "high"}}, [])


def test_a_declared_effort_without_an_argv_is_reported(caplog) -> None:
    assert _gaps({"b": {}}, {"b": {"server_effort": "low"}}, []) == []
    assert "the effort is not checked" in caplog.text


def test_a_dry_run_reads_the_live_series(tmp_path) -> None:
    facts = {"directory": "some-machine"}
    assert run.series_ledger(run.RESULTS, None) == run.RESULTS
    remote_ledger = run.series_ledger(run.RESULTS, facts)
    assert remote_ledger.parts[-3:] == ("hardware", "some-machine", "results.jsonl")
    assert run.series_ledger(tmp_path / "r.jsonl", facts) == tmp_path / "r.jsonl"


def test_main_checks_the_effort_once_the_env_is_final() -> None:
    """No test drives `main` this far, so pin the call and its place."""
    src = inspect.getsource(run.main)
    order = ["row_envs(", "server_effort_gaps(", "setup_targets(pairs"]
    at = [src.index(call) for call in order]
    assert at == sorted(at)


def _leader_args(tmp_path, pin=None):
    return argparse.Namespace(
        early_stop_leader=pin,
        results=str(tmp_path / "some-machine" / "results.jsonl"),
        batch="now",
        timeout=1800.0,
        trials=1,
    )


def _leader_row(batch, version, secs):
    return {
        "batch": batch,
        "backend": batch,
        "client": "opencode",
        "client_version": version,
        "task": "t",
        "trial": 1,
        "started": "2026-12-01T10:00:00-0500",
        "passed": True,
        "wall_seconds": secs,
        "touched_tests": False,
    }


def test_the_batch_leader_is_chosen_on_the_version_the_rows_will_record(
    tmp_path, monkeypatch, caplog
) -> None:
    """#1735: the call in run.py, with an env shaped as `capture_versions`
    returns it."""
    monkeypatch.setattr(preflight, "client_image", lambda: None)
    history = [
        _leader_row("old", "opencode v2.0.32", 90.0),
        _leader_row("new", "opencode v2.5.1", 100.0),
    ]
    args = _leader_args(tmp_path)

    def pick(version):
        env = {"opencode": version, "client": "opencode"}
        caplog.clear()
        with caplog.at_level("INFO"):
            return run.batch_leader({}, args, history, ["t"], "opencode", env)

    lead = pick("opencode v2.5.1")
    assert lead is not None and lead.batch == "new"
    assert "this run is on" not in caplog.text
    lead = pick("opencode v2.6.4")
    assert lead is not None and lead.batch == "old"
    assert "this run is on 2.6.4" in caplog.text
    assert "early stop OFF" not in caplog.text


def test_a_batch_with_no_leader_logs_that_the_stop_is_off(
    tmp_path, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(preflight, "client_image", lambda: None)
    env = {"opencode": "opencode v2.5.1"}
    args = _leader_args(tmp_path)
    assert run.batch_leader({}, args, [], ["t"], "opencode", env) is None
    assert "early stop OFF" in caplog.text


def test_the_early_stop_is_on_by_default() -> None:
    args = run.build_parser().parse_args(["--backend", "b"])
    assert args.no_early_stop is False
    assert run.check_early_stop_args(args) is None


def test_the_idle_floor_flag_defaults_to_not_given() -> None:
    # #1450: None means "resolve from the backend key or the tier", so the
    # flag must not default to a number that looks like an explicit choice.
    assert run.build_parser().parse_args(["--backend", "b"]).idle_floor_watts is None


def test_an_explicit_idle_floor_flag_is_kept() -> None:
    args = run.build_parser().parse_args(["--backend", "b", "--idle-floor-watts", "12"])
    assert args.idle_floor_watts == 12.0


def test_the_step_timeout_is_a_flat_1800_seconds() -> None:
    # A flat limit keeps the pass rate one measure across tasks and months;
    # scripts/timeout_sizing.py holds the evidence against a per-task limit
    # (METHODOLOGY.md, "The step timeout").
    assert run.build_parser().parse_args(["--backend", "b"]).timeout == 1800


# The per-trial log line reads the verdict, not the oracle alone (#1143:
# search-operators #2 logged PASS after editing its tests).
def test_outcome_word_pass():
    assert run.outcome_word({"passed": True, "touched_tests": False}) == "PASS"


def test_outcome_word_suite_fail():
    assert run.outcome_word({"passed": False}) == "FAIL"


def test_outcome_word_guard_fail_names_the_guard():
    row = {"passed": True, "touched_tests": True}
    assert run.outcome_word(row) == "FAIL (suite passed; touched_tests)"


def test_outcome_word_names_every_failed_guard():
    row = {
        "passed": True,
        "touched_tests": True,
        "source_repo_intact": False,
        "control_fails_as_expected": False,
    }
    assert run.outcome_word(row) == (
        "FAIL (suite passed; touched_tests, source_repo_intact,"
        " control_fails_as_expected)"
    )


def test_outcome_word_dry_run_has_no_verdict():
    assert run.outcome_word({"dry_run": True, "passed": True}) == "DRY RUN"


def _stop_at_configure(*args, **kwargs):
    raise SystemExit("reached configure")


def test_a_live_run_off_main_is_refused(monkeypatch):
    """#1281: PRs squash-merge, so a live run from a branch commit stamps a
    harness_head that main never receives -- #355's orphans, on every PR."""
    monkeypatch.setattr(provenance, "on_main", lambda cwd: False)
    monkeypatch.setattr(provenance, "configure", _stop_at_configure)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    with pytest.raises(SystemExit) as got:
        run.main()
    assert "not on origin/main" in str(got.value)


def test_a_live_run_on_main_is_not_refused(monkeypatch):
    monkeypatch.setattr(provenance, "on_main", lambda cwd: True)
    monkeypatch.setattr(provenance, "configure", _stop_at_configure)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    with pytest.raises(SystemExit) as got:
        run.main()
    assert str(got.value) == "reached configure"


def test_a_dry_run_off_main_is_not_refused(monkeypatch):
    """A dry run runs no agent and marks its rows dry_run, so a branch may
    try one before its PR merges."""
    monkeypatch.setattr(provenance, "on_main", lambda cwd: False)
    monkeypatch.setattr(provenance, "configure", _stop_at_configure)
    monkeypatch.setattr(sys, "argv", ["run.py", "--dry-run"])
    with pytest.raises(SystemExit) as got:
        run.main()
    assert str(got.value) == "reached configure"


# --- #1221: a timed-out trial records the work it did -----------------------
#
# A trial killed at the deadline wrote wall_seconds, tokens and steps as null,
# so a stack that worked for 1,800 s read the same as one that hung. The
# partial transcript holds the counts; the verdict stays a failure.

LAUNCHED_MS = 1_760_000_000_000


def _step_finish(ts, inp, out):
    return json.dumps(
        {
            "type": "step_finish",
            "timestamp": ts,
            "part": {"tokens": {"input": inp, "output": out, "reasoning": 0}},
        }
    )


#: Two finished steps, then a line the kill cut in half.
PARTIAL_STREAM = "\n".join(
    [
        json.dumps({"type": "step_start", "timestamp": LAUNCHED_MS + 1_000}),
        _step_finish(LAUNCHED_MS + 30_000, 12_000, 400),
        json.dumps({"type": "step_start", "timestamp": LAUNCHED_MS + 31_000}),
        _step_finish(LAUNCHED_MS + 95_500, 15_500, 250),
        '{"type": "step_start", "timest',
    ]
)


def test_partial_work_reads_steps_tokens_and_the_last_step_time():
    got = run.partial_work(run.opencode_parse, PARTIAL_STREAM, LAUNCHED_MS)
    assert got == {
        "partial_num_turns": 2,
        "partial_input_tokens": 15_500,
        "partial_output_tokens": 650,
        "partial_reasoning_tokens": 0,
        "token_source": "partial-stream",
        # The last step_finish came 95.5 s after launch.
        "last_step_s": 95.5,
    }


def test_partial_work_keeps_codex_tokens_without_a_turn_count():
    # codex_parse reports num_turns None by design; its tokens still count.
    stream = json.dumps(
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 9_000, "output_tokens": 300},
        }
    )
    got = run.partial_work(run.codex_parse, stream, LAUNCHED_MS)
    assert got["partial_output_tokens"] == 300
    assert got["partial_input_tokens"] == 9_000
    assert "partial_num_turns" not in got
    assert got["token_source"] == "partial-stream"


def test_partial_work_of_a_client_that_did_nothing_is_empty():
    assert run.partial_work(run.opencode_parse, "", LAUNCHED_MS) == {}
    assert run.partial_work(run.opencode_parse, "not json\n", LAUNCHED_MS) == {}


def test_partial_work_survives_a_parser_that_raises():
    def broken(stdout, **_):
        raise KeyError("result")

    assert run.partial_work(broken, PARTIAL_STREAM, LAUNCHED_MS) == {}


def test_a_timeout_records_the_work_and_stays_a_failure(tmp_path, monkeypatch):
    stream = PARTIAL_STREAM.rsplit("\n", 1)[0]

    def worked_then_hung(repo):
        return (
            f"import sys, time; sys.stdout.write({stream!r} + '\\n'); "
            "sys.stdout.flush(); time.sleep(30)"
        )

    row = _timed_out_trial(
        tmp_path, monkeypatch, worked_then_hung, parse=run.opencode_parse
    )
    assert row["error"] == "timeout"
    assert row["timeout_reason"] == "wall-clock"
    assert row.get("passed") is None
    assert results.verdict(row) is False
    # wall_seconds stays null, as before #1221; the kill time has its own
    # field. timeout=1: the kill came about a second in.
    assert row.get("wall_seconds") is None
    assert 0.9 <= row["timeout_elapsed_s"] < 10
    # The usual count fields stay empty; the partial counts have their own.
    for key in ("num_turns", "input_tokens", "output_tokens", "reasoning_tokens"):
        assert row.get(key) is None
    assert row["partial_num_turns"] == 2
    assert row["partial_output_tokens"] == 650
    assert row["partial_input_tokens"] == 15_500
    assert row["token_source"] == "partial-stream"
    # The caller stamps `finished`; every new field must hold its declared type.
    assert results.validate({**row, "finished": row["started"]}) == []


def test_a_timed_out_row_leaves_the_report_median_alone(tmp_path, monkeypatch):
    # scripts/report.py takes the median wall time over every row in a cell,
    # with no filter on `error`. A timed-out row must not move it (#1221).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    import report

    stream = PARTIAL_STREAM.rsplit("\n", 1)[0]
    timed_out = _timed_out_trial(
        tmp_path,
        monkeypatch,
        lambda repo: (
            f"import sys, time; sys.stdout.write({stream!r} + '\\n'); "
            "sys.stdout.flush(); time.sleep(30)"
        ),
        parse=run.opencode_parse,
    )
    cell = [
        {"wall_seconds": w, "passed": True, "num_turns": 10} for w in (100, 200, 300)
    ]
    before = report.summarize(cell)
    after = report.summarize([*cell, timed_out])
    assert before is not None and after is not None
    assert before[2] == after[2] == 200
    assert report.turns([*cell, timed_out]) == report.turns(cell) == 10


# --- #213: a local row carries server_argv, or a stated reason ---------------
#
# #1381 made scripts/server_facts.py refuse remote facts with no argv for an
# engine whose argv capture_versions can read. A local row took no such check:
# a llama.cpp arm on :8022 wrote rows with no argv and no reason, and pooled as
# "unknown" without a word. run.argv_gaps applies the same rule to local rows.


def test_the_argv_engines_match_server_facts():
    """One rule for both paths: the remote check and the local one name the
    same engines."""
    import importlib.util

    path = HERE.parents[1] / "scripts" / "server_facts.py"
    spec = importlib.util.spec_from_file_location("server_facts_213", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert run.ARGV_ENGINES == mod.ARGV_ENGINES
    assert run.ARGV_ENGINES == {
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


def _llama(port):
    return {"base_url": f"http://127.0.0.1:{port}", "engine": "llama.cpp"}


def test_a_local_row_without_argv_refuses_when_the_engine_has_a_reader():
    env_for: dict[str, dict] = {"kv8": {}}
    gaps = run.argv_gaps(env_for, {"kv8": _llama(8022)}, None)
    assert len(gaps) == 1
    assert "kv8" in gaps[0]
    assert "--no-argv-reason" in gaps[0]
    assert "server_argv_missing" not in env_for["kv8"]


def test_a_stated_reason_lets_the_row_through_and_lands_on_it():
    env_for: dict[str, dict] = {"kv8": {}}
    gaps = run.argv_gaps(env_for, {"kv8": _llama(8022)}, "  started by hand  ")
    assert gaps == []
    assert env_for["kv8"]["server_argv_missing"] == "started by hand"


def test_a_blank_reason_is_no_reason():
    env_for: dict[str, dict] = {"kv8": {}}
    assert run.argv_gaps(env_for, {"kv8": _llama(8022)}, "   ")


def test_a_row_with_argv_needs_no_reason():
    env_for = {"q": {"server_argv": "/b/llama-server --port 8020"}}
    assert run.argv_gaps(env_for, {"q": _llama(8020)}, None) == []
    assert "server_argv_missing" not in env_for["q"]


def test_an_engine_without_a_reader_records_why():
    env_for: dict[str, dict] = {"o": {}}
    backends = {"o": {"base_url": "http://127.0.0.1:11434", "engine": "ollama"}}
    assert run.argv_gaps(env_for, backends, None) == []
    assert env_for["o"]["server_argv_missing"] == (
        "no launch-argv reader for engine 'ollama' (#213)"
    )


def test_a_hosted_backend_records_that_it_has_no_server():
    env_for: dict[str, dict] = {"opus": {}}
    assert run.argv_gaps(env_for, {"opus": {"model": "x"}}, None) == []
    assert env_for["opus"]["server_argv_missing"] == (
        "hosted API: no local server process (#213)"
    )


def test_a_remote_reason_from_the_server_facts_stands():
    """remote.stamp copies the server's own reason; the client keeps it."""
    env_for = {"r": {"server_argv_missing": "server started by hand"}}
    assert run.argv_gaps(env_for, {"r": _llama(8022)}, None) == []
    assert env_for["r"]["server_argv_missing"] == "server started by hand"


def test_every_backend_without_argv_is_named():
    env_for: dict[str, dict] = {"a": {}, "b": {}, "c": {"server_argv": "x"}}
    backends = {"a": _llama(8021), "b": {"engine": "vllm", "base_url": "h:1"}}
    backends["c"] = _llama(8020)
    gaps = run.argv_gaps(env_for, backends, None)
    assert len(gaps) == 2
    assert "'a'" in gaps[0] and "'b'" in gaps[1]


# The :8022 gap. LLAMACPP_PORTS mapped only :8020 and the :11500 shim, so the
# arms on :8021-:8023 and the desktop's :8080 read no argv at all.


def test_a_direct_llamacpp_backend_reads_argv_on_its_own_port():
    assert run.llamacpp_server_port(_llama(8022)) == 8022
    assert run.llamacpp_server_port(_llama(8080)) == 8080
    assert run.llamacpp_server_port({"base_url": "http://127.0.0.1:11500"}) == 8020
    assert run.llamacpp_server_port({"base_url": "http://127.0.0.1:8020"}) == 8020


def test_a_llamacpp_shim_reads_its_declared_engine_port():
    b = {**_llama(11501), "engine_url": "http://127.0.0.1:8024"}
    assert run.llamacpp_server_port(b) == 8024


def test_other_engines_have_no_llamacpp_port():
    vllm = {"base_url": "http://127.0.0.1:8030", "engine": "vllm"}
    assert run.llamacpp_server_port(vllm) is None
    assert run.llamacpp_server_port({"model": "hosted"}) is None


def test_capture_versions_reads_the_kv8_arms_argv(monkeypatch):
    _no_identity(monkeypatch)
    monkeypatch.setattr(preflight, "_capture", lambda cmd: LLAMA_PS)
    argv: dict[str, str] = {}
    env = run.capture_versions(
        {"base_commit": "abc"},
        {"ub": {**_llama(8021), "model": "x"}},
        allow_unstamped=True,
        argv_by_backend=argv,
    )
    assert argv["ub"].endswith("--port 8021 -ub 512")
    assert env["server_argv"] == argv["ub"]


def test_the_run_takes_a_no_argv_reason():
    args = run.build_parser().parse_args(["--no-argv-reason", "started by hand"])
    assert args.no_argv_reason == "started by hand"
    assert run.build_parser().parse_args([]).no_argv_reason is None


def test_every_row_carries_its_dir_era(monkeypatch):
    """#393: the era is stamped at write time, beside harness_head, so a
    later git log that cannot reach the sha cannot move the row."""
    _no_identity(monkeypatch)
    env = run.capture_versions({"base_commit": "abc"}, {}, allow_unstamped=True)
    assert env["dir_era"] == {
        "rule": 1,
        "fix": "7356460",
        "era": "after",
        "basis": "ancestry at write time",
    }


# #146, operator 2026-11-07: sandbox is the default layout. The M5 Max keeps
# `--targets legacy` until its next fresh series, so legacy must still parse.
def test_the_default_target_layout_is_sandbox() -> None:
    args = run.build_parser().parse_args(["--backend", "b"])
    assert args.targets == "sandbox"


def test_targets_legacy_still_parses() -> None:
    args = run.build_parser().parse_args(["--backend", "b", "--targets", "legacy"])
    assert args.targets == "legacy"


# --- #1516: the image each node serves ---------------------------------------
#
# A local overlay (a nightly plus a PR's files) reports the nightly's
# vllm.__version__, and the tag names neither a rebuild nor a stale worker. So
# a row records each node's image ID, org.local-llm.* labels and layer hash,
# and the run refuses a split or a label off the pin.

_PR_SHA = "6ca1feee4ca275b3c6ddcb3b9fc323b5ffeda1f1"
_TWO_NODE_CMD = [
    "vllm",
    "serve",
    "/models/hy4",
    "--served-model-name",
    "hy4-flash-nvfp4",
    "--nnodes",
    "2",
    "--node-rank",
]


def _image(layers=("sha256:l1", "sha256:l2"), sha=_PR_SHA, image_id="sha256:aa"):
    import node_image

    labels = {} if sha is None else {node_image.PIN_LABEL: sha}
    return node_image.ImageFacts(image_id=image_id, layers=layers, labels=labels)


def _two_nodes(monkeypatch, head, worker, worker_containers="default"):
    """Fake both nodes: the head's container 'h0', the worker's 'w1'."""
    import node_image

    if worker_containers == "default":
        worker_containers = [
            ("w1", "img", [*_TWO_NODE_CMD, "1", "--headless"]),
            ("x", "postgres:18", ["postgres"]),
        ]
    ids = {(1, "w1"): "sha256:worker"}
    images = {(0, "sha256:head"): head, (1, "sha256:worker"): worker}
    monkeypatch.setattr(
        node_image, "container_image_id", lambda rank, cid: ids.get((rank, cid))
    )
    monkeypatch.setattr(
        node_image, "inspect_image", lambda rank, ref: images.get((rank, ref))
    )
    monkeypatch.setattr(
        node_image, "running_containers", lambda rank: worker_containers
    )


def test_a_two_node_server_records_each_nodes_image(monkeypatch):
    _two_nodes(monkeypatch, _image(), _image(image_id="sha256:bb"))
    got = run.serving_image("sha256:head", [*_TWO_NODE_CMD, "0"], {"hy4-flash-nvfp4"})
    assert got is not None and set(got) == {"rank0", "rank1", "rank1_container"}
    # #680 finding 2: server_facts.py reads the env of this same container.
    assert got["rank1_container"] == "w1"
    # The two stores give one image two IDs; the layer hash is the same.
    assert got["rank0"]["id"] == "sha256:aa" and got["rank1"]["id"] == "sha256:bb"
    assert got["rank0"]["layers_sha256"] == got["rank1"]["layers_sha256"]
    assert got["rank0"]["labels"] == {"org.local-llm.vllm-pr-sha": _PR_SHA}


def test_a_one_node_server_records_the_head_only(monkeypatch):
    _two_nodes(monkeypatch, _image(), None)
    got = run.serving_image("sha256:head", ["vllm", "serve", "/m"], {"m"})
    assert got is not None and set(got) == {"rank0"}


@pytest.mark.parametrize(
    ("containers", "cause"),
    [
        (None, "docker ps failed on the worker"),
        ([], "no rank-1 vLLM container"),
        ([("w9", "img", [*_TWO_NODE_CMD, "1"])], "docker inspect of container w9"),
        ("unreachable", "unreachable"),
    ],
)
def test_an_unread_rank1_records_why(monkeypatch, containers, cause):
    """#1516 review L2: ssh down, no rank-1 container and a failed inspect
    are three different fixes, so the record and the refusal name which."""
    import node_image

    _two_nodes(monkeypatch, _image(), _image(), worker_containers=containers)
    if containers == "unreachable":

        def down(rank):
            raise node_image.NodeUnreachable(1, "ssh exit 255")

        monkeypatch.setattr(node_image, "running_containers", down)
    got = run.serving_image("sha256:head", [*_TWO_NODE_CMD, "0"], {"hy4-flash-nvfp4"})
    assert got is not None and got["rank1"] is None
    assert cause in got["errors"]["rank1"]
    why = node_image.serving_refusal(got, None)
    assert why and cause in why


def test_serving_vllm_container_carries_the_serving_image(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout="0.30.0|2|13\n"),
    )
    _two_nodes(monkeypatch, _image(), _image())
    # One `docker inspect` of the container gives the settings and the ID.
    monkeypatch.setattr(run, "container_inspect", lambda cid: {"Image": "sha256:head"})
    containers = [("h0", "local/x:tag", [*_TWO_NODE_CMD, "0"])]
    got = run.serving_vllm_container(
        {"hy4-flash-nvfp4"}, inspect_all=lambda: containers
    )
    assert set(got["serving_image"]) == {"rank0", "rank1", "rank1_container"}


def _capture_two_node(monkeypatch, record, pin="6ca1feee4", reason=None):
    _no_identity(monkeypatch)
    monkeypatch.setattr(
        run,
        "serving_vllm_container",
        lambda models, **kw: {"vllm_image": "local/x:tag", "serving_image": record},
    )
    backend = {
        "engine": "vllm",
        "image": "local/x:tag",
        "model": "hy4-flash-nvfp4",
        "base_url": "http://127.0.0.1:8888",
        "recipe_pin": pin,
        "tier": "gb10-spark-x2",
    }
    return run.capture_versions(
        {"base_commit": "abc"},
        {"hy4": backend},
        allow_unstamped=True,
        no_image_check_reason=reason,
    )


def _record(head, worker):
    return {"rank0": head.record(), "rank1": worker.record()}


def test_a_run_on_matching_nodes_at_the_pin_records_the_image(monkeypatch):
    record = _record(_image(), _image(image_id="sha256:bb"))
    env = _capture_two_node(monkeypatch, record)
    assert env["serving_image"] == record


def test_a_run_refuses_when_the_worker_serves_other_layers(monkeypatch):
    record = _record(_image(), _image(layers=("sha256:l1", "sha256:stale")))
    with pytest.raises(SystemExit, match="different layers"):
        _capture_two_node(monkeypatch, record)


def test_a_run_refuses_when_the_pr_label_is_off_the_pin(monkeypatch):
    stale = "5aea30579ad672c3c35be43112b7a1f7b293a09e"
    record = _record(_image(sha=stale), _image(sha=stale))
    with pytest.raises(SystemExit, match="recipe_pin 6ca1feee4"):
        _capture_two_node(monkeypatch, record)


def test_a_run_refuses_when_the_worker_image_cannot_be_read(monkeypatch):
    record = {"rank0": _image().record(), "rank1": None}
    with pytest.raises(SystemExit, match="the worker"):
        _capture_two_node(monkeypatch, record)


def test_an_image_without_the_pr_label_runs_at_any_pin(monkeypatch):
    """The inkling2 image was not built by vllm_pr_overlay.py and carries no
    PR-sha label: there is no claim to contradict the pin."""
    record = _record(_image(sha=None), _image(sha=None))
    assert _capture_two_node(monkeypatch, record)["serving_image"] == record


def test_remote_rows_take_the_serving_image_from_the_server_only():
    import remote

    assert {"serving_image", "serving_image_unchecked"} <= remote.CLIENT_ENGINE_KEYS
    server = {"rank0": _image().record(), "rank1": _image().record()}
    # A client that sets the field has it replaced by the server's.
    out = remote.stamp(
        {"serving_image": {"rank0": {"id": "client-guess"}}},
        {"directory": "d", "facts": {}, "env": {"serving_image": server}},
    )
    assert out["serving_image"] == server
    # And dropped when the server reports none: never the client's guess.
    out = remote.stamp(
        {"serving_image": {"rank0": {"id": "client-guess"}}},
        {"directory": "d", "facts": {}, "env": {}},
    )
    assert "serving_image" not in out


def test_a_reason_runs_past_the_image_refusal_and_lands_on_the_row(monkeypatch):
    """#1516 review M1: --no-image-check-reason, like --no-argv-reason."""
    record = _record(_image(), _image(layers=("sha256:l1", "sha256:stale")))
    env = _capture_two_node(monkeypatch, record, reason="worker image rebuilding")
    unchecked = env["serving_image_unchecked"]
    assert unchecked["reason"] == "worker image rebuilding"
    (refusal,) = unchecked["refusals"]
    assert "'hy4'" in refusal and "different layers" in refusal
    assert env["serving_image"] == record


def test_a_blank_reason_does_not_skip_the_image_refusal(monkeypatch):
    record = _record(_image(), _image(layers=("sha256:l1", "sha256:stale")))
    with pytest.raises(SystemExit, match="--no-image-check-reason"):
        _capture_two_node(monkeypatch, record, reason="  ")


def test_a_passing_image_writes_no_unchecked_field(monkeypatch):
    env = _capture_two_node(monkeypatch, _record(_image(), _image()), reason="x")
    assert "serving_image_unchecked" not in env


def test_the_run_takes_a_no_image_check_reason():
    parse = run.build_parser().parse_args
    assert parse(["--no-image-check-reason", "why"]).no_image_check_reason == "why"
    assert parse([]).no_image_check_reason is None


def test_a_two_node_tier_without_a_rank1_record_warns(monkeypatch, caplog):
    """#1516 review L6: a launcher the head cannot see (`bash /start.sh`,
    `docker exec`) gives no two-node record; the run says so."""
    caplog.set_level("WARNING")
    _capture_two_node(monkeypatch, {"rank0": _image().record()})
    assert "no two-node serving_image record" in caplog.text


def test_with_two_image_models_each_backend_reads_only_its_own(monkeypatch):
    """#1516 review L8: the lone container must not answer for a backend
    whose model it does not serve, or one pin is checked against another
    backend's image."""
    _no_identity(monkeypatch)
    calls = []

    def serving(models, **kw):
        calls.append((models, kw.get("fallback_single", True)))
        return {}

    monkeypatch.setattr(run, "serving_vllm_container", serving)
    backends = {
        n: {"engine": "vllm", "image": "i", "model": n, "base_url": "http://h:1"}
        for n in ("a", "b")
    }
    run.capture_versions({"base_commit": "abc"}, backends, allow_unstamped=True)
    per_backend = [c for c in calls if len(c[0]) == 1]
    assert per_backend and all(fallback is False for _, fallback in per_backend)


# --- #324: each row's engine_runtime comes from the serving host -------------


def _remote_backend(engine, **extra):
    return {
        "engine": engine,
        "topology": "remote",
        "base_url": "http://server.example.invalid:8000/v1",
        **extra,
    }


def test_row_envs_take_engine_runtime_from_the_servers_host(monkeypatch):
    """The real wiring: an x86_64 client env with a bogus value, server facts
    for an aarch64 Spark. The row says what the server's host has."""
    monkeypatch.setenv("LOCAL_LLM_SERVER_HOST", "server.example.invalid")
    client_env = {"arch": "x86_64", "os": "Linux 6.8.0", "engine_runtime": "bogus"}
    facts = {
        "directory": "Cortex-X925-128GB-GB10-x2",
        "facts": {"arch": "aarch64", "os": "Linux 6.17.0-nvidia"},
        # Even a server facts file that carried the field does not decide it.
        "env": {"engine_runtime": "also-bogus"},
    }
    backends = {
        "hf": _remote_backend("hyperflare"),
        "vl": _remote_backend("vllm", recipe_dir="~/r", engine_runtime="source"),
    }
    versions, env_for = run.row_envs(client_env, backends, {}, facts, ["opencode"])
    assert versions["arch"] == "aarch64"
    assert versions["client_machine"]["arch"] == "x86_64"
    # hyperflare: undeclared, one way on Linux aarch64 (source).
    assert env_for["hf"]["engine_runtime"] == "source"
    # vllm on the Spark: the table says prebuilt; the declaration wins.
    assert env_for["vl"]["engine_runtime"] == "source"


def test_row_envs_on_facts_without_arch_record_no_engine_runtime(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_SERVER_HOST", "server.example.invalid")
    facts = {"directory": "d", "facts": {"os": "Linux 6.17.0"}, "env": {}}
    _versions, env_for = run.row_envs(
        {"arch": "x86_64", "engine_runtime": "bogus"},
        {"hf": _remote_backend("hyperflare")},
        {},
        facts,
        ["opencode"],
    )
    # No host, so no field: not the client's bogus value, and not a guess.
    assert "engine_runtime" not in env_for["hf"]


# --- #1601: oracle, gates and agent stay in the trial's `.venv` --------------


def test_tests_pass_scrubs_harness_env_and_keeps_uv_frozen(monkeypatch, tmp_path):
    """#1601: UV_PROJECT_ENVIRONMENT=/opt/harness-venv must not reach the oracle."""
    harness_bin = tmp_path / "harness" / "bin"
    harness_bin.mkdir(parents=True)
    trial_bin = tmp_path / "trial" / ".venv" / "bin"
    trial_bin.mkdir(parents=True)
    monkeypatch.setattr(run, "harness_venv_bin", lambda: harness_bin)
    monkeypatch.setenv("PATH", f"{harness_bin}{os.pathsep}/usr/bin")
    for key in run.LEAKY_ENV:
        monkeypatch.setenv(key, "/opt/harness-venv")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "/opt/uv/python")

    seen: dict[str, Any] = {}

    def fake_capped(argv, *, cwd, timeout, cap_gib, env=None):
        seen["env"] = env
        return (
            types.SimpleNamespace(returncode=0, stdout="1 passed\n", stderr=""),
            0.1,
            False,
        )

    monkeypatch.setattr(memcap, "run_capped", fake_capped)
    passed, _summary, killed = run.tests_pass(tmp_path / "trial", [], 60)
    assert passed and not killed
    got = seen["env"]
    assert got["UV_FROZEN"] == "1"
    assert got["UV_PYTHON_INSTALL_DIR"] == "/opt/uv/python"
    for key in run.LEAKY_ENV:
        if key == "UV_FROZEN":
            continue
        assert key not in got, f"{key} leaked into tests_pass"
    path_parts = got["PATH"].split(os.pathsep)
    assert str(harness_bin) not in path_parts
    assert path_parts[0] == str(trial_bin)


def test_tests_pass_uv_run_resolves_to_the_trials_venv(monkeypatch, tmp_path):
    """#1601 end-to-end: with UV_PROJECT_ENVIRONMENT pointing elsewhere,
    run.tests_pass's `uv run` still runs inside `<trial>/.venv`."""
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        pytest.skip("needs uv on PATH")
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "pyproject.toml").write_text(
        '[project]\nname = "mini"\nversion = "0.1.0"\n'
        'requires-python = ">=3.11"\ndependencies = []\n'
    )
    (trial / "check_venv.py").write_text(
        "import pathlib, sys\n"
        f"want = pathlib.Path({str(trial / '.venv')!r}).resolve()\n"
        "got = pathlib.Path(sys.prefix).resolve()\n"
        "assert got == want, f'got {got}, want {want}'\n"
        "print('1 passed')\n"
    )
    harness_venv = tmp_path / "harness-venv"
    harness_venv.mkdir()
    sentinel = harness_venv / "sentinel.txt"
    sentinel.write_text("untouched")

    # Lock and sync the minimal project offline using the already-installed Python.
    base_env = run.clean_env()
    subprocess.run(
        [uv_bin, "lock", "--offline"],
        cwd=trial,
        env=base_env,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [uv_bin, "sync", "--frozen", "--offline"],
        cwd=trial,
        env=base_env,
        check=True,
        capture_output=True,
    )
    assert (trial / ".venv").is_dir()

    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(harness_venv))
    passed, summary, killed = run.tests_pass(
        trial, [], 60, command="uv run --offline python check_venv.py"
    )
    assert passed and not killed, f"oracle failed: {summary}"
    assert sentinel.read_text() == "untouched"
    assert not (harness_venv / "pyvenv.cfg").exists()


def test_script_checks_scrubs_harness_env(monkeypatch, tmp_path):
    """#1601: script task checks must not inherit UV_PROJECT_ENVIRONMENT or PYTHONPATH."""
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/opt/harness-venv")
    monkeypatch.setenv("PYTHONPATH", "/opt/harness-python")
    script = tmp_path / "echo_env.py"
    script.write_text(
        "import os\n"
        "print(os.environ.get('UV_PROJECT_ENVIRONMENT', 'CLEAN'),"
        " os.environ.get('PYTHONPATH', 'CLEAN'))\n"
    )
    passed, summary = run.script_checks(
        tmp_path, "echo_env.py", [([], "CLEAN CLEAN")], 30
    )
    assert passed, summary


def test_local_agent_env_strips_harness_uv_overrides_and_keeps_image_dirs(
    monkeypatch, tmp_path
):
    """#1601: TRIAL_ENV_PREFIXES keeps UV_*, so LEAKY_ENV must strip harness-only
    UV_* overrides while keeping container-level UV_PYTHON_INSTALL_DIR/UV_CACHE_DIR."""
    monkeypatch.setattr(run, "harness_venv_bin", lambda: None)
    for key in run.LEAKY_ENV:
        monkeypatch.setenv(key, "/should-not-leak")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "/opt/uv/python")
    monkeypatch.setenv("UV_INSTALL_DIR", "/opt/uv/bin")
    monkeypatch.setenv("UV_CACHE_DIR", "/tmp/uv-cache")

    local_backend = {
        "model": "m",
        "base_url": "http://127.0.0.1:8888/v1",
        "auth_token": "local-tok",
        "context_tokens": 1,
    }
    env = run.agent_env(local_backend, tmp_path)
    for key in run.LEAKY_ENV:
        assert key not in env, f"{key} leaked into local agent_env"
    assert env["UV_PYTHON_INSTALL_DIR"] == "/opt/uv/python"
    assert env["UV_INSTALL_DIR"] == "/opt/uv/bin"
    assert env["UV_CACHE_DIR"] == "/tmp/uv-cache"


def test_series_run_flag_controls_first_run_independently_of_ledger():
    """#1473: --series-run N determines first_run (N == 1) even when the client
    ledger was restored between runs."""
    parser = run.build_parser()
    assert parser.parse_args([]).series_run is None
    assert parser.parse_args(["--series-run", "2"]).series_run == 2
    for bad in ("0", "-1", "abc"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--series-run", bad])
        assert exc.value.code == 2

    # Run 2 with an empty (restored) ledger is NOT a first run.
    assert run.is_first_run(2, [], "b", ["t1"]) is False
    # Run 1 is explicitly a first run even if history has rows.
    assert run.is_first_run(1, [{"backend": "b", "task": "t1"}], "b", ["t1"]) is True
    # Without --series-run, infer from ledger history as before.
    assert run.is_first_run(None, [], "b", ["t1"]) is True
    assert (
        run.is_first_run(None, [{"backend": "b", "task": "t1"}], "b", ["t1"]) is False
    )


# --- #1790: SmallTide, whose effort only the client sets ---------------------

ST = {"engine": "smalltide", "client_effort": "low", "server_effort": "unset"}


def _st_gaps(backends, history=(), clients=("opencode",)):
    return run.per_request_effort_gaps(backends, list(history), clients)


def test_a_smalltide_backend_that_sends_low_passes() -> None:
    assert _st_gaps({"b": dict(ST)}) == []
    rows = [{"backend": "b", "client_effort": "low"}]
    assert _st_gaps({"b": dict(ST)}, rows) == []


@pytest.mark.parametrize("sent", [None, "unset"])
def test_a_smalltide_backend_that_sends_no_effort_is_refused(sent) -> None:
    """With no effort in the request the server runs at high."""
    b = {k: v for k, v in ST.items() if k != "client_effort"}
    if sent is not None:
        b["client_effort"] = sent
    (gap,) = _st_gaps({"b": b})
    assert "per request only" in gap and "high" in gap


def test_a_smalltide_backend_with_a_server_effort_is_refused() -> None:
    (gap,) = _st_gaps({"b": {**ST, "server_effort": "low"}})
    assert "no server default for the reasoning level" in gap


def test_a_smalltide_backend_under_another_client_is_refused() -> None:
    (gap,) = _st_gaps({"b": dict(ST)}, clients=("opencode", "claude"))
    assert "['claude']" in gap


def test_a_smalltide_backend_that_changes_its_effort_is_refused() -> None:
    rows = [
        {"backend": "b", "client_effort": "high"},
        {"backend": "b", "client_effort": "medium", "excluded": True},
        {"backend": "other", "client_effort": "low"},
    ]
    (gap,) = _st_gaps({"b": dict(ST)}, rows)
    assert "newest recorded row has 'high'" in gap


def test_the_per_request_guard_ignores_other_engines() -> None:
    assert _st_gaps({"b": {"engine": "sglang", "client_effort": "unset"}}) == []


def test_the_1790_backend_sends_low_from_the_client() -> None:
    cfg = tomllib.loads((HERE / "tasks.toml").read_text())
    spec = cfg["backend"]["mistral5nanomxfp4mtpsmalltidedgx"]
    assert spec["engine"] in run.PER_REQUEST_EFFORT_ENGINES
    assert spec["client_effort"] == "low"
    assert run.per_request_effort_gaps({"x": spec}, [], ["opencode"]) == []
    assert run.argv_effort("smalltide-cli serve /opt/st/.env") == spec["server_effort"]


ST_ENV = """\
# a comment
SMALLTIDE_ENGINE=nemochonk
export SMALLTIDE_LANES=4
SMALLTIDE_MODEL_DIR="/opt/st/models/x # not a comment"
SMALLTIDE_MTP_DEPTH=3 # inline comment
SMALLTIDE_KV_INITIAL_TOKENS=65536
SMALLTIDE_MAX_TOKENS=32768
SMALLTIDE_API_KEY=hunter2
SMALLTIDE_HF_TOKEN=hunter2
SMALLTIDE_PASSPHRASE=hunter2
OTHER=1
SMALLTIDE_PORT=8890
"""


def test_the_smalltide_env_file_is_read_as_smalltide_reads_it() -> None:
    assert run.parse_env_file(ST_ENV) == {
        "SMALLTIDE_ENGINE": "nemochonk",
        "SMALLTIDE_LANES": "4",
        "SMALLTIDE_MODEL_DIR": "/opt/st/models/x # not a comment",
        "SMALLTIDE_MTP_DEPTH": "3",
        "SMALLTIDE_KV_INITIAL_TOKENS": "65536",
        "SMALLTIDE_MAX_TOKENS": "32768",
        "SMALLTIDE_PORT": "8890",
    }


def test_engine_settings_still_drop_every_secret_name() -> None:
    """#1790 review: a second `_SECRET_NAME` once replaced the broad one."""
    names = [
        "TF_PASS",
        "SGLANG_AUTHKEY",
        "VLLM_PASSPHRASE",
        "TF_RANK_SECRETS",
        "NCCL_KEYFILE",
        "VLLM_API_KEY",
        "HF_TOKEN",
    ]
    env = [f"{n}=x" for n in names] + ["VLLM_USE_V1=1", "NCCL_DEBUG=INFO"]
    got = run.engine_settings_from({"Config": {"Env": env}})
    kept = set(got.get("server_env", {}))
    assert kept.isdisjoint(names)


@pytest.mark.parametrize(
    ("argv", "environ", "want"),
    [
        ("smalltide-cli serve /etc/a.env", {}, "/etc/a.env"),
        ("smalltide-cli serve a.env", {}, "/srv/a.env"),
        ("smalltide-cli --env /etc/b.env serve /etc/a.env", {}, "/etc/b.env"),
        ("smalltide-cli -e /etc/b.env serve", {}, "/etc/b.env"),
        # The last --env wins, as in extract_env_flag.
        ("smalltide-cli --env /etc/b.env serve --env=/etc/c.env", {}, "/etc/c.env"),
        # An --overlay value is not the positional env file.
        ("smalltide-cli serve --overlay auto", {}, "/srv/.env"),
        ("smalltide-cli --overlay auto serve /etc/a.env", {}, "/etc/a.env"),
        ("smalltide-cli serve --unknown", {}, "/srv/.env"),
        ("smalltide-cli serve", {"SMALLTIDE_ENV": "/etc/c.env"}, "/etc/c.env"),
        ("smalltide-cli serve", {}, "/srv/.env"),
    ],
)
def test_the_smalltide_env_file_follows_the_cli_order(argv, environ, want) -> None:
    got = run.smalltide_env_file(argv.split(), pathlib.Path("/srv"), environ)
    assert got == pathlib.Path(want)


def test_the_smalltide_env_file_falls_back_to_the_executable_dir(tmp_path) -> None:
    cwd, exe = tmp_path / "cwd", tmp_path / "exe"
    cwd.mkdir()
    exe.mkdir()
    argv = ["smalltide-cli", "serve"]
    assert run.smalltide_env_file(argv, cwd, {}, exe) == cwd / ".env"
    (exe / ".env").write_text("")
    assert run.smalltide_env_file(argv, cwd, {}, exe) == exe / ".env"
    (cwd / ".env").write_text("")
    assert run.smalltide_env_file(argv, cwd, {}, exe) == cwd / ".env"


def _st_argv(ps, port, tmp_path, environs=None, started=2.0, changed=1.0):
    return run.smalltide_argv(
        ps,
        port,
        cwd_of=lambda pid: tmp_path,
        environ_of=lambda pid: (environs or {}).get(pid, {}),
        exe_dir_of=lambda pid: None,
        started_of=lambda pid: started,
        mtime_of=lambda path: changed,
    )


def test_the_smalltide_argv_is_read_on_its_port(tmp_path) -> None:
    env_file = tmp_path / ".env.nemochonk"
    env_file.write_text(ST_ENV)
    serve = f"/opt/st/smalltide-cli serve {env_file}"
    ps = (
        "  101 systemd-run --user /opt/st/smalltide-cli serve x\n"
        "  102 /opt/st/smalltide-cli probe\n"
        f"  103 {serve}\n"
    )
    environs = {103: {"SMALLTIDE_EXPERT_RAM_MB": "0", "SMALLTIDE_KEY": "x"}}
    got = _st_argv(ps, 8890, tmp_path, environs)
    assert got is not None
    argv, config = got
    assert argv == serve
    assert config["env_file"] == str(env_file)
    assert config["settings"]["SMALLTIDE_LANES"] == "4"
    assert config["process_env"] == {"SMALLTIDE_EXPERT_RAM_MB": "0"}
    assert "env_file_newer_than_process" not in config
    assert run.argv_effort(argv) == run.EFFORT_UNSET
    # Another port, or a process env that moves the port, is another server.
    assert _st_argv(ps, 8888, tmp_path) is None
    moved = {103: {"SMALLTIDE_PORT": "9000"}}
    assert _st_argv(ps, 8890, tmp_path, moved) is None
    assert _st_argv(ps, 9000, tmp_path, moved)


def test_an_env_file_newer_than_the_server_is_marked(tmp_path) -> None:
    env_file = tmp_path / "a.env"
    env_file.write_text(ST_ENV)
    ps = f"  103 /opt/st/smalltide-cli serve {env_file}\n"
    (_, config) = _st_argv(ps, 8890, tmp_path, started=1.0, changed=2.0)
    assert config["env_file_newer_than_process"] is True
    (_, config) = _st_argv(ps, 8890, tmp_path, started=None)
    assert config["env_file_newer_than_process"] == "unknown"


def test_a_smalltide_without_a_readable_env_file_never_matches(tmp_path) -> None:
    ps = f"  103 /opt/st/smalltide-cli serve {tmp_path / 'missing.env'}\n"
    assert _st_argv(ps, 8000, tmp_path) is None


def test_the_process_start_time_is_read_from_proc() -> None:
    started = run._proc_started(os.getpid())
    assert started is not None
    assert 0 <= time.time() - started < 7 * 24 * 3600


ST_SETTINGS = {"SMALLTIDE_LANES": "4", "SMALLTIDE_MTP_DEPTH": "3"}


def _cfg(settings=None, **extra):
    return {"env_file": "/e", "settings": dict(settings or ST_SETTINGS), **extra}


def _cfg_gaps(live, history=()):
    backends = {"b": {"engine": "smalltide", "client_effort": "low"}}
    env_for = {"b": {"smalltide_config": live} if live is not None else {}}
    return run.smalltide_config_gaps(env_for, backends, list(history))


def _cfg_row(config, **extra):
    return {"backend": "b", "env": {"smalltide_config": config}, **extra}


def test_the_same_smalltide_settings_pass() -> None:
    assert _cfg_gaps(_cfg()) == []
    assert _cfg_gaps(_cfg(), [_cfg_row(_cfg())]) == []
    # Host and port do not change what a row measures.
    moved = _cfg({**ST_SETTINGS, "SMALLTIDE_HOST": "0.0.0.0"})
    assert _cfg_gaps(moved, [_cfg_row(_cfg())]) == []


def test_changed_smalltide_settings_are_refused() -> None:
    history = [
        _cfg_row(_cfg()),
        _cfg_row(_cfg({"SMALLTIDE_LANES": "8"}), excluded=True),
    ]
    assert _cfg_gaps(_cfg(), history) == []
    (gap,) = _cfg_gaps(_cfg({**ST_SETTINGS, "SMALLTIDE_LANES": "8"}), history)
    assert "SMALLTIDE_LANES" in gap and "own backend name" in gap
    # The process env wins over the file, so it counts too.
    live = _cfg(process_env={"SMALLTIDE_MTP_DEPTH": "1"})
    (gap,) = _cfg_gaps(live, history)
    assert "SMALLTIDE_MTP_DEPTH" in gap
    # A removed setting is a change.
    (gap,) = _cfg_gaps(_cfg({"SMALLTIDE_LANES": "4"}), history)
    assert "SMALLTIDE_MTP_DEPTH" in gap


@pytest.mark.parametrize(
    "name", ["SMALLTIDE_REASONING_BUDGET", "SMALLTIDE_MAX_THINKING_TOKENS"]
)
def test_a_smalltide_reasoning_cap_is_refused(name) -> None:
    (gap,) = _cfg_gaps(_cfg({**ST_SETTINGS, name: "0"}))
    assert name in gap
    (gap,) = _cfg_gaps(_cfg(process_env={name: "512"}))
    assert name in gap


def test_an_unread_or_stale_smalltide_config_is_refused() -> None:
    (gap,) = _cfg_gaps(None)
    assert "was not read" in gap
    for mark in (True, "unknown"):
        (gap,) = _cfg_gaps(_cfg(env_file_newer_than_process=mark))
        assert "changed after" in gap


def test_main_checks_the_effort_before_the_lock_and_the_config_after() -> None:
    """No test drives `main` this far, so pin the calls and their places."""
    src = inspect.getsource(run.main)
    early = src.index("per_request_effort_gaps(")
    assert early < src.index("acquire_lock(")
    assert early < src.index("row_envs(") < src.index("smalltide_config_gaps(")
    assert src.index("smalltide_config_gaps(") < src.index("setup_targets(pairs")


# --- REXL3 (#1791) -----------------------------------------------------------

#: The pack a synthetic REXL3 backend pins, and the directory it lives in.
RX_PACK = "o/dsv41"
RX_REV = "0123456789" + "a" * 30
RX_DIR = "o--dsv41-0123456789"

#: The rank-0 argv of the #1791 launch (tasks.toml), paths shortened.
RX_BIN = "/opt/rx/v0.1.5/rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121"
RX_ARGS = (
    f"--model /m/{RX_DIR} --served-model-name DSV4.1 --port 8888 --slots 4 "
    "--default-reasoning-effort low --tp-ranks 2 "
    "--tp-peer 10.0.0.1:29500 --allow-unvalidated-pack --no-vision --no-video"
)
RX_RANK0 = f"{RX_BIN} {RX_ARGS} --host 0.0.0.0 --allow-keyless-network-bind --tp-rank 0"
RX_RANK1 = f"{RX_BIN} {RX_ARGS} --host 127.0.0.1 --tp-rank 1"
RX_ENV = {
    "REXL3_DSV41_KV": "q4",
    "REXL3_GLM_PDL": "15",
    "REXL3_API_KEY": "not-a-real-key",
    "REXL3_NCCL_LIB": "/home/someone/tensorfold-native/nccl/libnccl.so.2",
    "NCCL_SOCKET_IFNAME": "enp1s0f1np1",
    "NCCL_COMM_ID": "10.0.0.1:29600",
    "HOME": "/home/someone",
    "PATH": "/usr/bin",
}
RX_SHA = "a" * 64


def test_a_rexl3_flag_is_its_last_value() -> None:
    tokens = ["x", "--port", "1", "--port", "2", "--tp-rank"]
    assert run.rexl3_flag(tokens, "--port") == "2"
    # A flag with no value after it is no value.
    assert run.rexl3_flag(tokens, "--tp-rank") is None
    assert run.rexl3_flag(tokens, "--host") is None


@pytest.mark.parametrize(
    "argv, environ, want",
    [
        ("x --tp-rank 1", {}, "1"),
        ("x", {"REXL3_TP_RANK": "1"}, "1"),
        # The flag wins over the variable (resolve_tp, main.rs at 5b710c61).
        ("x --tp-rank 0", {"REXL3_TP_RANK": "1"}, "0"),
        ("x", {}, "0"),
    ],
)
def test_the_rexl3_rank_follows_the_server(argv, environ, want) -> None:
    assert run.rexl3_rank(argv.split(), environ) == want


def test_the_rexl3_server_env_keeps_engine_variables_only() -> None:
    got = run.rexl3_server_env(RX_ENV)
    assert got == {
        "REXL3_DSV41_KV": "q4",
        "REXL3_GLM_PDL": "15",
        # Home paths and IPv4 addresses are masked; the API key is dropped.
        "REXL3_NCCL_LIB": "~/tensorfold-native/nccl/libnccl.so.2",
        "NCCL_SOCKET_IFNAME": "enp1s0f1np1",
        "NCCL_COMM_ID": "<ipv4>:29600",
    }


def test_diagnostic_variables_are_not_measured() -> None:
    env = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT", "REXL3_GLM_PDL": "15"}
    assert run.rexl3_measured_env(env) == {"REXL3_GLM_PDL": "15"}
    assert run.rexl3_measured_env(None) == {}


def test_the_rexl3_launch_form_names_the_binary_and_pack_only() -> None:
    assert run.rexl3_launch("/a/b/rexl3-serve --model /home/x/m/pack --port 8888") == (
        "rexl3-serve --model pack --port 8888"
    )
    # The rank flags and their values go only when asked.
    assert run.rexl3_launch(RX_RANK0, drop_rank_flags=True) == run.rexl3_launch(
        RX_RANK1, drop_rank_flags=True
    )
    assert run.rexl3_launch(RX_RANK0) != run.rexl3_launch(RX_RANK1)
    assert "--slots 4" in run.rexl3_launch(RX_RANK0, drop_rank_flags=True)


def test_the_rexl3_rank0_argv_is_read_on_its_port() -> None:
    ps = (
        f"  101 systemd-run --user --unit rexl3-rank0 {RX_RANK0}\n"
        f"  102 {RX_BIN} --version\n"
        f"  103 {RX_RANK1}\n"
        f"  104 {RX_RANK0}\n"
    )
    environs = {103: {}, 104: RX_ENV}
    got = run.rexl3_argv(ps, 8888, lambda pid: environs.get(pid, {}))
    assert got is not None
    argv, server_env, pid = got
    assert (argv, pid) == (RX_RANK0, 104)
    assert server_env["REXL3_DSV41_KV"] == "q4"
    assert "REXL3_API_KEY" not in server_env
    # The #1783 guard reads the server's effort from this argv.
    assert run.argv_effort(argv) == "low"
    assert run.rexl3_argv(ps, 8889, lambda pid: {}) is None


def test_a_rexl3_follower_or_another_port_never_matches() -> None:
    ps = f"  103 {RX_RANK1}\n"
    assert run.rexl3_argv(ps, 8888, lambda pid: {}) is None
    # A rank set by the variable is a follower too.
    ps = f"  105 {RX_BIN} --model /m --port 8888\n"
    assert run.rexl3_argv(ps, 8888, lambda pid: {"REXL3_TP_RANK": "1"}) is None
    assert run.rexl3_argv(ps, 8888, lambda pid: {}) is not None
    # No --port is REXL3's own default.
    ps = f"  106 {RX_BIN} --model /m\n"
    assert run.rexl3_argv(ps, 8888, lambda pid: {}) is None
    assert run.rexl3_argv(ps, run.REXL3_DEFAULT_PORT, lambda pid: {}) is not None


def test_the_rexl3_follower_is_found_only_when_alone() -> None:
    environs = {103: RX_ENV}
    got = run.rexl3_follower(
        f"  104 {RX_RANK0}\n  103 {RX_RANK1}\n", lambda pid: environs.get(pid, {})
    )
    assert got is not None
    assert (got[0], got[2]) == (RX_RANK1, 103)
    assert got[1]["REXL3_GLM_PDL"] == "15"
    assert run.rexl3_follower(f"  104 {RX_RANK0}\n", lambda pid: {}) is None
    two = f"  103 {RX_RANK1}\n  107 {RX_RANK1}\n"
    assert run.rexl3_follower(two, lambda pid: {}) is None


@pytest.mark.skipif(not pathlib.Path("/proc/self/exe").exists(), reason="needs /proc")
def test_the_running_binary_is_hashed_and_matched_to_the_tree(tmp_path) -> None:
    """`rexl3_exe` reads /proc/<pid>/exe: this test's own interpreter."""
    exe = pathlib.Path(os.readlink(f"/proc/{os.getpid()}/exe"))
    got = run.rexl3_exe(os.getpid(), str(tmp_path))
    assert got == {"sha256": run.sha256_of(exe), "engine_tree_binary": False}
    assert got["sha256"] and len(got["sha256"]) == 64
    # A tree whose one release binary is that file: a hard link, or a copy
    # elsewhere would be another file.
    link = tmp_path / "rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121"
    try:
        os.link(exe, link)
    except OSError:
        pytest.skip("cannot hard-link the interpreter into tmp_path")
    assert run.rexl3_exe(os.getpid(), str(tmp_path))["engine_tree_binary"] is True
    assert run.rexl3_exe(os.getpid(), None)["engine_tree_binary"] is False
    assert run.sha256_of(tmp_path / "absent") is None


def test_rexl3_is_an_argv_engine_on_both_sides() -> None:
    assert "rexl3" in run.ARGV_ENGINES


def test_a_rexl3_server_without_the_declared_effort_is_refused() -> None:
    """#1783 on REXL3: an argv without --default-reasoning-effort reads unset."""
    backends = {"b": {"engine": "rexl3", "server_effort": "low"}}
    unset = RX_RANK0.replace("--default-reasoning-effort low ", "")
    (gap,) = run.server_effort_gaps(
        {"b": {"server_argv": unset}}, backends, [], ["opencode"]
    )
    assert "'unset'" in gap and "'low'" in gap
    assert (
        run.server_effort_gaps(
            {"b": {"server_argv": RX_RANK0}}, backends, [], ["opencode"]
        )
        == []
    )


RX_TIER = "gb10-spark-x2"


def _rx_gaps(live, history=(), **backend):
    spec = {
        "engine": "rexl3",
        "server_effort": "low",
        "tier": RX_TIER,
        "model": "DSV4.1",
        "weight_revisions": {RX_PACK: RX_REV},
        **backend,
    }
    return run.rexl3_settings_gaps({"b": live}, {"b": spec}, list(history))


def _rx_env(
    head=RX_RANK0,
    kv="q4",
    peer_argv=RX_RANK1,
    peer_kv=None,
    peer_sha=RX_SHA,
    **extra_env,
):
    peer: dict[str, Any] = {
        "server_argv": peer_argv,
        "server_env": {"REXL3_DSV41_KV": peer_kv or kv, **extra_env},
    }
    if peer_sha is not None:
        peer["exe_sha256"] = peer_sha
    return {
        "server_argv": head,
        "server_env": {"REXL3_DSV41_KV": kv, **extra_env},
        "rexl3_exe": {"sha256": RX_SHA, "engine_tree_binary": True},
        "cluster": {"nodes": 2, "peer": peer},
    }


def test_a_rexl3_backend_that_sets_an_effort_passes() -> None:
    assert _rx_gaps(_rx_env()) == []
    assert _rx_gaps(_rx_env(), server_effort="unset", client_effort="low") == []
    # Another engine is not this check's.
    assert run.rexl3_settings_gaps({"b": {}}, {"b": {"engine": "smalltide"}}, []) == []


@pytest.mark.parametrize(
    "declared",
    [{"server_effort": None}, {"server_effort": "unset", "client_effort": "unset"}],
)
def test_a_rexl3_backend_that_sets_no_effort_is_refused(declared) -> None:
    (gap,) = _rx_gaps(_rx_env(), **declared)
    assert "sets no reasoning effort" in gap


def test_the_same_rexl3_settings_pass() -> None:
    row = {"backend": "b", "env": _rx_env()}
    assert _rx_gaps(_rx_env(), [row]) == []
    # The same release and pack under another home is the same launch.
    moved = _rx_env(
        head=RX_RANK0.replace("/m/", "/home/other/models/").replace(
            "/opt/rx", "/home/other/rexl3"
        ),
        peer_argv=RX_RANK1.replace("/m/", "/home/other/models/").replace(
            "/opt/rx", "/home/other/rexl3"
        ),
    )
    assert _rx_gaps(moved, [row]) == []
    # A diagnostic variable is not a setting.
    assert _rx_gaps(_rx_env(NCCL_DEBUG="INFO"), [row]) == []


@pytest.mark.parametrize(
    "live, part",
    [
        # H1: a rank-0 flag that the pooling guard does not read.
        (
            _rx_env(
                head=RX_RANK0.replace("--slots 4", "--slots 1"),
                peer_argv=RX_RANK1.replace("--slots 4", "--slots 1"),
            ),
            "server_argv",
        ),
        (
            _rx_env(
                head=RX_RANK0.replace(" --no-vision", ""),
                peer_argv=RX_RANK1.replace(" --no-vision", ""),
            ),
            "server_argv",
        ),
        (_rx_env(kv="fp16"), "server_env"),
        (_rx_env(REXL3_GLM_PDL="0"), "cluster.peer.server_env"),
    ],
)
def test_changed_rexl3_settings_are_refused(live, part) -> None:
    history = [
        {"backend": "b", "env": _rx_env()},
        # An excluded row is not the series.
        {"backend": "b", "env": live, "excluded": True},
        {"backend": "other", "env": live},
    ]
    gaps = _rx_gaps(live, history)
    assert any(f"server's {part} differs" in g for g in gaps), gaps
    assert all("own backend name" in g for g in gaps)


def test_a_two_spark_rexl3_batch_without_the_worker_rank_is_refused() -> None:
    """H1: a missing worker record no longer passes in silence."""
    history = [{"backend": "b", "env": _rx_env()}]
    live = {
        "server_argv": RX_RANK0,
        "server_env": {"REXL3_DSV41_KV": "q4"},
        "rexl3_exe": {"sha256": RX_SHA, "engine_tree_binary": True},
        "cluster": {"nodes": 2, "peer": {"server_env_missing": "ssh failed, exit 255"}},
    }
    (gap,) = _rx_gaps(live, history)
    assert "worker rank is not recorded" in gap and "ssh failed" in gap
    # One Spark has no worker to record.
    assert _rx_gaps(live, history, tier="gb10-spark") == []
    # A first row has nothing to compare with, but the launch is still checked.
    assert _rx_gaps(_rx_env(kv="fp16")) == []


@pytest.mark.parametrize(
    "live, words",
    [
        (
            _rx_env(peer_argv=RX_RANK1.replace("--slots 4", "--slots 1")),
            "different flags",
        ),
        (
            _rx_env(
                peer_argv=RX_RANK1.replace("--tp-rank 1", "--tp-rank 1 --kv-dtype fp16")
            ),
            "different flags",
        ),
        (_rx_env(peer_kv="fp16"), "different variables ['REXL3_DSV41_KV']"),
        (_rx_env(peer_sha="b" * 64), "one binary"),
        (_rx_env(peer_sha=None), "one binary"),
    ],
)
def test_two_ranks_of_one_rexl3_launch_must_match(live, words) -> None:
    """M1 and L2: one argv (less the rank flags), one set of variables, one binary."""
    (gap,) = _rx_gaps(live)
    assert words in gap


def test_the_ranks_may_differ_only_in_the_rank_flags_and_diagnostics() -> None:
    live = _rx_env()
    live["cluster"]["peer"]["server_env"]["NCCL_DEBUG"] = "INFO"
    assert _rx_gaps(live) == []


def test_a_rank0_off_the_engine_tree_binary_is_refused() -> None:
    live = _rx_env()
    live["rexl3_exe"] = {"sha256": RX_SHA, "engine_tree_binary": False}
    (gap,) = _rx_gaps(live)
    assert "does not run the release binary" in gap
    del live["rexl3_exe"]
    gaps = _rx_gaps(live)
    assert any("does not run the release binary" in g for g in gaps)


def test_main_checks_the_rexl3_settings_with_the_others() -> None:
    src = inspect.getsource(run.main)
    assert src.index("row_envs(") < src.index("rexl3_settings_gaps(")
    assert src.index("rexl3_settings_gaps(") < src.index("setup_targets(pairs")


def test_a_rexl3_backend_pins_one_full_pack_revision() -> None:
    assert run.rexl3_pack_dir({"weight_revisions": {RX_PACK: RX_REV}}) == RX_DIR
    for pinned in (
        None,
        {},
        {RX_PACK: RX_REV[:10]},
        {"dsv41": RX_REV},
        {RX_PACK: RX_REV, "o/other": RX_REV},
    ):
        assert run.rexl3_pack_dir({"weight_revisions": pinned}) is None, pinned


def test_a_rexl3_backend_without_a_pack_pin_is_refused() -> None:
    gaps = _rx_gaps(_rx_env(), weight_revisions=None)
    assert any("pins no pack" in g for g in gaps), gaps


@pytest.mark.parametrize(
    "live, words",
    [
        # Either rank on another pack, on a first batch (no history).
        (
            _rx_env(
                head=RX_RANK0.replace(RX_DIR, "o--other-0123456789"),
                peer_argv=RX_RANK1.replace(RX_DIR, "o--other-0123456789"),
            ),
            "rank 0 serves --model 'o--other-0123456789'",
        ),
        (_rx_env(peer_argv=RX_RANK1.replace(RX_DIR, "o--dsv41-ffffffffff")), "rank 1"),
        (
            _rx_env(
                head=RX_RANK0.replace("DSV4.1 ", "DSV4.2 "),
                peer_argv=RX_RANK1.replace("DSV4.1 ", "DSV4.2 "),
            ),
            "serves the name 'DSV4.2'",
        ),
    ],
)
def test_a_rexl3_rank_on_another_pack_is_refused(live, words) -> None:
    gaps = _rx_gaps(live)
    assert any(words in g for g in gaps), gaps


def _real_rexl3() -> dict[str, dict[str, Any]]:
    backends = tomllib.loads((HERE / "tasks.toml").read_text())["backend"]
    return {n: b for n, b in backends.items() if b.get("engine") == "rexl3"}


#: The pack each REXL3 backend serves, read from its `weight_revisions`.
RX_PACKS = {
    name: next(iter(b.get("weight_revisions", {}).items()), ("", ""))
    for name, b in _real_rexl3().items()
}


def _launch_comment(name: str) -> str:
    """The comment lines right above `[backend.<name>]` in tasks.toml."""
    lines = (HERE / "tasks.toml").read_text().splitlines()
    at = lines.index(f"[backend.{name}]")
    start = at
    while start > 0 and lines[start - 1].startswith("#"):
        start -= 1
    return "\n".join(lines[start:at])


def test_the_rexl3_packs_are_the_recipes_pins() -> None:
    """Anchors: `select_variant` in the recipe's 2x-dgx-spark/scripts/env.sh at
    c03c45fb9b pins these revisions for base-2.84bpw and base-1.55bpw (#1791)."""
    assert RX_PACKS == {
        "dsv41f1214sage284rexl3dual2xrc": (
            "vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw",
            "a75f74da3903ce55c50e5c3a22592492a5dc86b2",
        ),
        "dsv41f1214sage155rexl3dual2xrc": (
            "vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw",
            "943a30c66b391db14b70bf01efdeffde23d45a90",
        ),
    }


@pytest.mark.parametrize("name", sorted(RX_PACKS))
def test_a_rexl3_backend_serves_and_launches_its_pinned_pack(name) -> None:
    """The pack pin (#1791): names, description and launch agree on one pack."""
    b = _real_rexl3()[name]
    repo, rev = RX_PACKS[name]
    served = repo.split("/")[1]
    assert b["model"] == served
    assert b["aider_model"] == f"openai/{served}"
    assert b["opencode_model"] == f"rexl38888/{served}"
    assert f"{repo} @{rev[:10]}" in b["description"]
    comment = _launch_comment(name)
    assert f"{repo} @{rev}" in comment
    assert f"M=~/models/{run.rexl3_pack_dir(b)}\n" in comment
    assert f"--served-model-name {served} " in comment
    # The fields the rank and settings guards read.
    assert b["tier"] == RX_TIER
    assert (b["server_effort"], b["client_effort"]) == ("low", "unset")
    assert b["engine_tree"] == "~/rexl3/v0.1.5"
    assert (b["recipe_dir"], b["recipe_pin"]) == ("~/rexl3/recipe", "c03c45fb9b")


def _real_rx_env(b: dict[str, Any]) -> dict[str, Any]:
    """A two-rank launch of the pack and name that backend `b` pins."""
    path = f"/home/someone/models/{run.rexl3_pack_dir(b)}"

    def argv(rank: str) -> str:
        return rank.replace(f"/m/{RX_DIR}", path).replace(
            "--served-model-name DSV4.1 ", f"--served-model-name {b['model']} "
        )

    return _rx_env(head=argv(RX_RANK0), peer_argv=argv(RX_RANK1))


@pytest.mark.parametrize("name", sorted(RX_PACKS))
def test_the_rexl3_guards_hold_each_real_backend(name) -> None:
    """The pack, rank and settings guards on each backend as tasks.toml has it."""
    real = _real_rexl3()
    spec = real[name]
    (other,) = set(real) - {name}

    def gaps(live: dict[str, Any], history: list[dict[str, Any]]) -> list[str]:
        return run.rexl3_settings_gaps({name: live}, {name: spec}, history)

    own = _real_rx_env(spec)
    row = {"backend": name, "env": own}
    assert gaps(own, []) == []
    assert gaps(own, [row]) == []
    # The other arm's launch under this name is refused, on a first batch too.
    swapped = _real_rx_env(real[other])
    for history in ([], [row]):
        got = gaps(swapped, history)
        assert any("rank 0 serves --model" in g for g in got), got
        assert any("rank 1 serves --model" in g for g in got), got
        assert any("serves the name" in g for g in got), got
    # A batch without the worker rank is refused.
    alone = _real_rx_env(spec)
    alone["cluster"]["peer"] = {"server_env_missing": "ssh failed, exit 255"}
    (gap,) = gaps(alone, [row])
    assert "worker rank is not recorded" in gap


def test_both_rexl3_arms_in_one_batch() -> None:
    real = _real_rexl3()
    assert len(real) == 2
    own = {name: _real_rx_env(b) for name, b in real.items()}
    assert run.rexl3_settings_gaps(own, real, []) == []
    first, second = sorted(real)
    crossed = {first: own[second], second: own[first]}
    got = run.rexl3_settings_gaps(crossed, real, [])
    for name in real:
        assert any(
            g.startswith(f"backend {name!r}: REXL3 rank 0 serves --model") for g in got
        ), got


# --- tesserax (#1792) --------------------------------------------------------


def _ts_backend() -> dict[str, Any]:
    """The live #1792 backend, as tasks.toml declares it."""
    with (pathlib.Path(run.__file__).parent / "tasks.toml").open("rb") as fh:
        return tomllib.load(fh)["backend"]["qwen435ba3bexlr8k4dflash2tesseraxdgx"]


TS_BIN = "/home/evan/tessera/v0.8.14/tesserax-linux-arm64"
TS_SHA = "a660bb8e5454d1598e7066e2355a2449e274e2a3b3ecc0a7ccc0a55c208668e0"
TS_PACK = "kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4"
TS_PACK_REV = "d6134ef55ec96d81ea226208105d63dbee8b08f8"


def _ts_argv(home: str = "/home/evan") -> str:
    args = " ".join(_ts_backend()["server_args"]).replace("~", home)
    return f"{home}/tessera/v0.8.14/tesserax-linux-arm64 {args}"


def _ts_env(argv: str | None = None, **over: Any) -> dict[str, Any]:
    env: dict[str, Any] = {
        "server_argv": argv or _ts_argv(),
        "tesserax_exe": {"sha256": TS_SHA, "release": "0.8.14"},
        "tesserax_recipe": {
            "inside_recipe_dir": True,
            "folder": "qwen4-35b-a3b",
            "head": "b238f71e1235ac9e1761c9d0d465eb1f66dbd749",
            "dirty": False,
        },
        "tesserax_weights": {TS_PACK: [TS_PACK_REV]},
    }
    env.update(over)
    return env


def _ts_gaps(env, history=()):
    return run.tesserax_settings_gaps({"q": env}, {"q": _ts_backend()}, list(history))


def test_the_tesserax_reader_finds_the_serve_on_its_port():
    argv = _ts_argv()
    ps = (
        f"10 {TS_BIN} --recipe /r/q --no-p2p fetch\n"
        f"11 {argv}\n"
        f"12 {TS_BIN} --recipe /r/q serve\n"
        # `serve` and `--port` after `--` are not tesserax's own.
        f"13 {TS_BIN} --recipe /r/q fetch -- serve --port 8892\n"
    )
    assert run.tesserax_argv(ps, 8891) == (argv, 11)
    # No --port: tesserax's default, 8080 (start.rs at 76a511fe).
    assert run.tesserax_argv(ps, 8080) == (f"{TS_BIN} --recipe /r/q serve", 12)
    assert run.tesserax_argv(ps, 8892) is None


def test_the_approved_tesserax_binary_is_v0_8_14():
    """The value, not only the shape: the sha256 the #1792 approval names."""
    assert run.TESSERAX_RELEASES == {TS_SHA: "0.8.14"}


def test_the_declared_tesserax_launch_passes():
    assert _ts_gaps(_ts_env()) == []


def test_the_declared_launch_pins_the_variant_rung_and_pool():
    """#1792 review M1: the PLE rung and the KV pool are on the command line."""
    args = " ".join(_ts_backend()["server_args"])
    for flag in (
        "--variant k4",
        "--component ple_v2=bf16",
        "--no-p2p",
        "--slots 4",
        "--kv-dtype fp8",
        "--max-model-len 262144",
        "--kv-cache-tokens 1048576",
        "--default-reasoning-effort low",
        "--port 8891",
    ):
        assert flag in args
    assert _ts_backend()["weight_revisions"][TS_PACK] == TS_PACK_REV


def test_tesserax_refuses_an_unapproved_binary():
    (gap,) = _ts_gaps(_ts_env(tesserax_exe={"sha256": "0" * 64, "release": None}))
    assert "approved release binary" in gap


@pytest.mark.parametrize(
    "change",
    [
        ("--no-p2p ", ""),
        ("--variant k4", "--variant k6"),
        ("--component ple_v2=bf16", "--component ple_v2=nf4_row"),
        ("--slots 4", "--slots 16"),
        ("--no-p2p", "--no-p2p --p2p-seed"),
        ("--no-p2p", "--no-p2p --model /m"),
        ("--no-p2p", "--no-p2p --recipe-overlay /o.json"),
        ("--no-p2p", "--no-p2p --profile x"),
        (
            "--default-reasoning-effort low",
            "--default-reasoning-effort low -- --slots 16",
        ),
        ("--default-reasoning-effort low", "--default-reasoning-effort high"),
    ],
)
def test_tesserax_refuses_any_argv_but_the_declared_one(change):
    """#1792 review M2: checked from the first row on, with no history."""
    argv = _ts_argv().replace(*change)
    (gap,) = _ts_gaps(_ts_env(argv))
    assert "server_args" in gap


@pytest.mark.parametrize(
    ("recipe", "why"),
    [
        ({"inside_recipe_dir": False, "why": "resolves outside"}, "not inside"),
        ({"inside_recipe_dir": True, "head": "0" * 40, "dirty": False}, "recipe_pin"),
        (
            {"inside_recipe_dir": True, "head": "b238f71e12aa", "dirty": True},
            "local changes",
        ),
        (
            {"inside_recipe_dir": True, "head": "b238f71e12aa", "dirty": None},
            "local changes",
        ),
        (None, "not recorded"),
    ],
)
def test_tesserax_refuses_a_recipe_off_its_checkout(recipe, why):
    (gap,) = _ts_gaps(_ts_env(tesserax_recipe=recipe))
    assert why in gap


def test_tesserax_refuses_peer_variables():
    env = _ts_env(server_env={"MODEL_LOADER_STORE": "~/store", "TESSERA_READS": "mmap"})
    (gap,) = _ts_gaps(env)
    assert "MODEL_LOADER_STORE" in gap


def test_tesserax_refuses_another_weight_revision():
    env = _ts_env(
        tesserax_weights={TS_PACK: ["d3642c1435a1e1c5e685a44bdb01bc6bf125c853"]}
    )
    (gap,) = _ts_gaps(env)
    assert "weight_revisions" in gap


def test_tesserax_passes_with_no_weight_file_open(caplog):
    assert _ts_gaps(_ts_env(tesserax_weights={})) == []
    assert "not checked" in caplog.text


def test_tesserax_refuses_a_change_from_the_recorded_variables():
    """#1792 review M3: TESSERA_* variables are compared like REXL3's."""
    history = [{"backend": "q", "env": {"server_env": {"TESSERA_READS": "cached"}}}]
    assert _ts_gaps(_ts_env(server_env={"TESSERA_READS": "cached"}), history) == []
    (gap,) = _ts_gaps(_ts_env(server_env={"TESSERA_READS": "mmap"}), history)
    assert "server_env" in gap


def test_tesserax_compares_the_recorded_argv_across_homes():
    history = [{"backend": "q", "env": {"server_argv": _ts_argv("/home/other")}}]
    assert _ts_gaps(_ts_env(), history) == []


def test_tesserax_skips_a_backend_with_no_recorded_argv():
    assert run.tesserax_settings_gaps({"q": {}}, {"q": _ts_backend()}, []) == []


def _git_at(head: str, status: str):
    def git(root, *args):
        return head + "\n" if args[0] == "rev-parse" else status

    return git


def test_the_recipe_check_runs_where_the_server_is(tmp_path, monkeypatch):
    """#1792 review H1: the server resolves `~` with its own home. The client
    container's HOME is /root, so a check there refused every batch."""
    home = tmp_path / "evan"
    folder = home / "tessera" / "recipes" / "qwen4-35b-a3b"
    folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    tokens = ["tx", "--recipe", str(folder), "--no-p2p", "serve"]
    got = run.tesserax_recipe(
        tokens, "~/tessera/recipes", None, _git_at("b238f71e12", "")
    )
    assert got == {
        "inside_recipe_dir": True,
        "folder": "qwen4-35b-a3b",
        "head": "b238f71e12",
        "dirty": False,
    }
    # The same argv read with the client's home cannot resolve the checkout.
    monkeypatch.setenv("HOME", "/root")
    got = run.tesserax_recipe(tokens, "~/tessera/recipes", None, _git_at("x", ""))
    assert got["inside_recipe_dir"] is False


def test_the_recipe_check_resolves_links_and_dot_dot(tmp_path, monkeypatch):
    """#1792 review L3: a link or `..` cannot lead out of recipe_dir."""
    root = tmp_path / "recipes"
    (root / "qwen4-35b-a3b").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "evil").symlink_to(outside)
    git = _git_at("b238f71e12", "")
    for recipe in (str(root / "evil"), str(root / ".." / "elsewhere")):
        got = run.tesserax_recipe(["tx", "--recipe", recipe], str(root), None, git)
        assert got["inside_recipe_dir"] is False, recipe
    # A relative --recipe resolves against the process's directory.
    got = run.tesserax_recipe(["tx", "--recipe", "qwen4-35b-a3b"], str(root), root, git)
    assert got["inside_recipe_dir"] is True


def test_the_recipe_check_sees_a_dirty_folder(tmp_path):
    root = tmp_path / "recipes"
    (root / "qwen4-35b-a3b").mkdir(parents=True)
    git = _git_at("b238f71e12", " M qwen4-35b-a3b/overlays.json\n")
    got = run.tesserax_recipe(
        ["tx", "--recipe", str(root / "qwen4-35b-a3b")], str(root), None, git
    )
    assert got["dirty"] is True


@pytest.mark.parametrize(
    "recipe", ["kindling:qwen4-35b-a3b", "git+https://x#b238f71e12"]
)
def test_the_recipe_check_refuses_a_network_recipe(recipe, tmp_path):
    got = run.tesserax_recipe(["tx", "--recipe", recipe], str(tmp_path), None)
    assert got["inside_recipe_dir"] is False and "network" in got["why"]


def test_tesserax_weights_reads_the_revision_directories():
    cache = "/home/evan/.cache/tessera/recipes/hf"
    paths = [
        f"{cache}/{TS_PACK}/{TS_PACK_REV}/ple/bf16/exlr8-ple-000.safetensors",
        f"{cache}/{TS_PACK}/{TS_PACK_REV}/experts/exlr8-layer-000.k4.safetensors",
        "/usr/lib/libc.so.6",
        "socket:[123]",
    ]
    assert run.tesserax_weights(paths) == {TS_PACK: [TS_PACK_REV]}


def test_tesserax_server_env_keeps_its_settings_and_drops_secrets():
    got = run.tesserax_server_env(
        {
            "TESSERA_READS": "cached",
            "MODEL_LOADER_STORE": "/home/evan/store",
            "MODEL_LOADER_LOCAL_TOKEN": "s3cret",
            "HF_TOKEN": "s3cret",
            "PATH": "/usr/bin",
        }
    )
    assert got == {"MODEL_LOADER_STORE": "~/store", "TESSERA_READS": "cached"}


def test_the_tesserax_backend_pins_what_the_guard_reads():
    """#1792: the live backend declares the checkout, the effort, and the port."""
    b = _ts_backend()
    assert b["engine"] == "tesserax"
    assert b["recipe_dir"] == "~/tessera/recipes"
    assert b["recipe_pin"] == "b238f71e12"
    assert b["server_effort"] == "low" and b["client_effort"] == "unset"
    assert b["base_url"] == "http://127.0.0.1:8891"
    assert "engine_tree" not in b


# --- tesserax on two Sparks (#1792) -------------------------------------------

TP_NAME = "qwen435ba3bexlr8k4dflash2tesseraxdual2xrc"
#: The pack revision of the recipe's legacy two-node variant: no backend reads it.
TP_LEGACY_REV = "73fae1d0c5861237fa3f8b046edf25f8b27bdb4f"
TS_DRAFT = "kindlingai/Qwen4-35B-A3B-DFlash2-exlr8-k4"
TS_DRAFT_REV = "ec4c13c2345b646b92a2dcff0f6715f6da517fb8"
#: The two-Spark launch of the recipe's default variant k4, rank left open.
TP_TESTED = (
    "--recipe ~/tessera/recipes/qwen4-35b-a3b --variant k4 "
    "--component ple_v2=bf16 --no-p2p serve --host 0.0.0.0 --port 8891 --slots 4 "
    "--kv-dtype fp8 --max-model-len 262144 --kv-cache-tokens 1048576 "
    "--default-reasoning-effort low --rank {rank} --peers "
    "10.0.0.1:29500,10.0.0.2:29500 --moe tp --sums arx --verbs rocep1s0f1 "
    "--join-timeout 300"
)


def _tp_backend() -> dict[str, Any]:
    with (pathlib.Path(run.__file__).parent / "tasks.toml").open("rb") as fh:
        return tomllib.load(fh)["backend"][TP_NAME]


def _tp_argv(rank: str, home: str = "/home/evan") -> str:
    args = TP_TESTED.format(rank=rank).replace("~", home)
    return f"{home}/tessera/v0.8.14/tesserax-linux-arm64 {args}"


def _tp_rank(rank: str, **over: Any) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "server_argv": _tp_argv(rank),
        "tesserax_exe": {"sha256": TS_SHA, "release": "0.8.14"},
        "tesserax_recipe": {
            "inside_recipe_dir": True,
            "folder": "qwen4-35b-a3b",
            "head": "b238f71e1235ac9e1761c9d0d465eb1f66dbd749",
            "dirty": False,
        },
        "tesserax_weights": {TS_PACK: [TS_PACK_REV]},
    }
    rec.update(over)
    return rec


def _tp_env(peer: dict[str, Any] | None = None, **head: Any) -> dict[str, Any]:
    env = _tp_rank("0", **head)
    env["cluster"] = {"nodes": 2, "peer": _tp_rank("1") if peer is None else peer}
    return env


def _tp_gaps(env, history=()):
    return run.tesserax_settings_gaps(
        {TP_NAME: env}, {TP_NAME: _tp_backend()}, list(history)
    )


def test_the_two_spark_backend_declares_the_k4_launch():
    """The value: rank 0's argv, flag for flag."""
    b = _tp_backend()
    assert " ".join(b["server_args"]) == TP_TESTED.format(rank="0")
    assert (
        run.tesserax_rank_args(b["server_args"], "1")
        == TP_TESTED.format(rank="1").split()
    )
    assert b["tier"] == "gb10-spark-x2"
    assert b["base_url"] == "http://127.0.0.1:8891"
    assert b["weight_revisions"] == {TS_PACK: TS_PACK_REV, TS_DRAFT: TS_DRAFT_REV}
    assert (b["recipe_dir"], b["recipe_pin"]) == ("~/tessera/recipes", "b238f71e12")
    assert (b["server_effort"], b["client_effort"]) == ("low", "unset")
    assert "idle_floor_watts" not in b
    assert "k4-dflash2-tp2" not in b["description"]
    assert "fast_qsa_cert barred" in b["description"]


def test_both_tesserax_arms_serve_one_variant_and_pack():
    """#1792 review H1: the recipe's two-Spark path is variant k4 at
    @d6134ef55e, as on one Spark; k4-dflash2-tp2 (@73fae1d0c5) is legacy."""
    one, two = _ts_backend(), _tp_backend()
    assert one["weight_revisions"] == two["weight_revisions"]
    assert TP_LEGACY_REV not in two["weight_revisions"].values()
    i = two["server_args"].index("--variant")
    assert two["server_args"][i + 1] == "k4"
    assert one["server_args"] == two["server_args"][: len(one["server_args"])]


def test_the_declared_two_spark_launch_passes():
    assert _tp_gaps(_tp_env()) == []
    row = {"backend": TP_NAME, "env": _tp_env()}
    assert _tp_gaps(_tp_env(), [row]) == []


def test_a_rank_arg_is_replaced_only_before_the_separator():
    assert run.tesserax_rank_args(["a", "--rank", "0", "b"], "1") == [
        "a",
        "--rank",
        "1",
        "b",
    ]
    assert run.tesserax_rank_args(["a", "--", "--rank", "0"], "1") is None
    assert run.tesserax_rank_args(["a", "--rank"], "1") is None


@pytest.mark.parametrize(
    "peer",
    [
        None,
        {},
        {"server_env_missing": "cannot read the peer's processes: ssh failed"},
    ],
)
def test_a_two_spark_batch_without_the_worker_rank_is_refused(peer):
    env = _tp_env()
    if peer is None:
        del env["cluster"]
    else:
        env["cluster"]["peer"] = peer
    (gap,) = _tp_gaps(env)
    assert "worker rank is not recorded" in gap


def test_the_worker_on_the_legacy_pack_is_refused():
    peer = _tp_rank("1", tesserax_weights={TS_PACK: [TP_LEGACY_REV]})
    gaps = _tp_gaps(_tp_env(peer))
    assert any("worker rank 1 reads" in g and TP_LEGACY_REV in g for g in gaps), gaps


def test_the_head_on_the_legacy_pack_is_refused():
    gaps = _tp_gaps(_tp_env(tesserax_weights={TS_PACK: [TP_LEGACY_REV]}))
    assert any("server reads" in g and TP_LEGACY_REV in g for g in gaps), gaps


@pytest.mark.parametrize("who", ["head", "worker"])
def test_a_two_spark_rank_with_no_pack_file_open_is_refused(who):
    """#1792 review: on two Sparks a warning is not enough. A file of any
    pinned repository counts; the drafter is never mapped, so it is not
    required."""
    bare: dict[str, Any] = {"tesserax_weights": {}}
    env = _tp_env(_tp_rank("1", **bare)) if who == "worker" else _tp_env(**bare)
    (gap,) = _tp_gaps(env)
    assert "no file of a pinned weight repository" in gap
    assert ("worker rank 1" in gap) == (who == "worker")
    drafter_only = {"tesserax_weights": {TS_DRAFT: [TS_DRAFT_REV]}}
    assert _tp_gaps(_tp_env(**drafter_only)) == []


def test_a_two_spark_batch_without_the_head_argv_still_needs_the_worker():
    """#1792 review: with --no-argv-reason the head's argv is missing; the
    worker rank is still required, as for REXL3."""
    env = _tp_env()
    del env["server_argv"]
    assert _tp_gaps(env) == []
    env["cluster"]["peer"] = {"server_env_missing": "ssh failed"}
    (gap,) = _tp_gaps(env)
    assert "worker rank is not recorded" in gap


@pytest.mark.parametrize(
    "change",
    [
        ("--variant k4 ", "--variant k4-dflash2-tp2 "),
        ("--rank 1", "--rank 0"),
        ("--moe tp", "--moe ep"),
        ("10.0.0.1:29500,10.0.0.2:29500", "10.0.0.2:29500,10.0.0.1:29500"),
        ("--join-timeout 300", "--join-timeout 300 --profile x"),
    ],
)
def test_the_worker_on_another_argv_is_refused(change):
    peer = _tp_rank("1", server_argv=_tp_argv("1").replace(*change))
    (gap,) = _tp_gaps(_tp_env(peer))
    assert "worker rank 1's argv" in gap and "server_args" in gap


@pytest.mark.parametrize(
    "change",
    [
        ("--variant k4 ", "--variant k4-dflash2-tp2 "),
        ("--rank 0", "--rank 1"),
        (" --peers 10.0.0.1:29500,10.0.0.2:29500", ""),
    ],
)
def test_the_head_on_another_argv_is_refused(change):
    gaps = _tp_gaps(_tp_env(server_argv=_tp_argv("0").replace(*change)))
    assert any("server's argv" in g for g in gaps), gaps


def test_the_worker_off_the_recipe_checkout_is_refused():
    recipe = {"inside_recipe_dir": True, "head": "0" * 40, "dirty": False}
    (gap,) = _tp_gaps(_tp_env(_tp_rank("1", tesserax_recipe=recipe)))
    assert "worker rank 1's recipe checkout" in gap
    recipe = {"inside_recipe_dir": True, "head": "b238f71e12aa", "dirty": True}
    (gap,) = _tp_gaps(_tp_env(_tp_rank("1", tesserax_recipe=recipe)))
    assert "worker rank 1's recipe checkout" in gap and "local changes" in gap


def test_the_worker_on_another_binary_is_refused():
    other = {"sha256": "0" * 64, "release": None}
    gaps = _tp_gaps(_tp_env(_tp_rank("1", tesserax_exe=other)))
    assert any("worker rank 1 does not run an approved" in g for g in gaps), gaps
    assert any("do not provably run one binary" in g for g in gaps), gaps


def test_the_worker_with_peer_or_other_variables_is_refused():
    peer = _tp_rank("1", server_env={"MODEL_LOADER_STORE": "~/s"})
    gaps = _tp_gaps(_tp_env(peer))
    assert any("worker rank 1 sets ['MODEL_LOADER_STORE']" in g for g in gaps), gaps
    assert any("different variables ['MODEL_LOADER_STORE']" in g for g in gaps)


def test_variables_added_after_a_row_without_them_are_refused():
    """#1792 review: a row with an argv and no variables ran with none, so a
    variable added later is a change, on each rank."""
    row = {"backend": TP_NAME, "env": _tp_env()}
    peer = _tp_rank("1", server_env={"TESSERA_READS": "mmap"})
    gaps = _tp_gaps(_tp_env(peer, server_env={"TESSERA_READS": "mmap"}), [row])
    assert any("server's server_env differs" in g for g in gaps), gaps
    assert any("cluster.peer.server_env differs" in g for g in gaps), gaps


def test_variables_removed_after_a_row_with_them_are_refused():
    both = {"server_env": {"TESSERA_READS": "mmap"}}
    row = {"backend": TP_NAME, "env": _tp_env(_tp_rank("1", **both), **both)}
    gaps = _tp_gaps(_tp_env(), [row])
    assert any("server's server_env differs" in g for g in gaps), gaps
    assert any("cluster.peer.server_env differs" in g for g in gaps), gaps
    # One-Spark too.
    one = {"backend": "q", "env": _ts_env(server_env={"TESSERA_READS": "mmap"})}
    (gap,) = _ts_gaps(_ts_env(), [one])
    assert "server_env" in gap


def test_the_worker_differs_from_its_recorded_row():
    row = {
        "backend": TP_NAME,
        "env": _tp_env(
            _tp_rank("1", server_env={"TESSERA_READS": "cached"}),
            server_env={"TESSERA_READS": "cached"},
        ),
    }
    peer = _tp_rank("1", server_env={"TESSERA_READS": "mmap"})
    gaps = _tp_gaps(_tp_env(peer, server_env={"TESSERA_READS": "mmap"}), [row])
    assert any("cluster.peer.server_env differs" in g for g in gaps), gaps
    assert any("server's server_env differs" in g for g in gaps), gaps


def test_the_one_spark_backend_needs_no_worker():
    """A one-node tesserax backend is not asked for a worker rank."""
    assert _ts_gaps(_ts_env()) == []


def test_the_tesserax_readers_tell_the_ranks_apart():
    rank0, rank1 = _tp_argv("0"), _tp_argv("1")
    ps = f"20 {rank1}\n21 {rank0}\n"
    # The head reader takes rank 0 only, even with a follower on the port.
    assert run.tesserax_argv(ps, 8891) == (rank0, 21)
    assert run.tesserax_argv(f"20 {rank1}\n", 8891) is None
    assert run.tesserax_follower(ps) == (rank1, 20)
    assert run.tesserax_follower(f"21 {rank0}\n") is None
    assert run.tesserax_follower(f"20 {rank1}\n22 {rank1}\n") is None
