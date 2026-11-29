"""scripts/videogen/make_clip.py: one prompt, one clip, one log line (#1559).

Nothing here reaches a server: the HTTP calls (the clip and the rewrite),
the clock and the seed are fakes. The unit file tests read
systemd/local-llm-videogen-fastwan.service; the rewrite unit has its own file,
tests/test_videogen_rewrite_unit.py.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import re
import sys
import urllib.error
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import node_image
import service_claim
from videogen import clip_log, extend_prompt, generate, make_clip

UNIT = ROOT / "systemd" / "local-llm-videogen-fastwan.service"
MODEL = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"
#: The smallest body is_mp4 accepts: a box whose type is `ftyp`.
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64


def arm() -> dict[str, Any]:
    data: dict[str, Any] = generate.load_json(make_clip.FAST_ARMS_FILE)
    return data


#: The FastWan unit's claim, as service_claim.held returns it.
FASTWAN_HOLD = service_claim.Hold(
    clip_log.FASTWAN_UNIT, 4242, "FastWan video server, always loaded (#1559)"
)


@pytest.fixture(autouse=True)
def fastwan_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests are about the FastWan arm, whatever the default arm is
    (clip_log.VIDEO_ARM, #1592): make_clip reads ARM at call time.
    tests/test_videogen_a14b_unit.py covers the A14B arm and the default."""
    monkeypatch.setattr(make_clip, "ARM", clip_log.FASTWAN_ARM)
    monkeypatch.setattr(make_clip, "UNIT", clip_log.FASTWAN_UNIT)


def word_count(text: str) -> int:
    """A stand-in for the T5 tokenizer: one token per word, plus the end token."""
    return len(text.split()) + 1


def word_counts(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
    """The Counter shape: (texts, arms file, arm) -> counts."""
    assert arms_file == make_clip.FAST_ARMS_FILE
    return [word_count(t) for t in texts]


class Fake:
    """The HTTP boundary, the clock and the seed."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reply: generate.Reply | None = None,
        error: BaseException | None = None,
        hold: service_claim.Hold | None = FASTWAN_HOLD,
        chat: extend_prompt.HttpReply | None = None,
        chat_error: BaseException | None = None,
        ticks: list[float] | None = None,
    ) -> None:
        self.models = [MODEL] if models is None else models
        self.reply = reply or generate.Reply(200, {}, MP4)
        self.error = error
        self.hold = hold
        self.chat = chat or chat_reply(REWRITE)
        self.chat_error = chat_error
        #: Replies in order, for a test with more than one chat call (#1576).
        self.chat_seq: list[extend_prompt.HttpReply] = []
        self.gets: list[str] = []
        self.posts: list[tuple[str, bytes, str, float]] = []
        self.chats: list[tuple[str, dict[str, Any], float]] = []
        # Then one second a tick, for the calls a test does not time.
        self.ticks = itertools.chain(ticks or [100.0, 207.5], itertools.count(300.0))

    def chat_post(
        self, url: str, body: bytes, timeout: float
    ) -> extend_prompt.HttpReply:
        self.chats.append((url, json.loads(body), timeout))
        if self.chat_error is not None:
            raise self.chat_error
        if self.chat_seq:
            return self.chat_seq.pop(0)
        return self.chat

    def get(self, url: str, timeout: float) -> str | None:
        self.gets.append(url)
        if self.models == ["<down>"]:
            return None
        if url.endswith("/version"):
            return json.dumps({"version": "0.32.0"})
        return json.dumps({"data": [{"id": m} for m in self.models]})

    def post(
        self, url: str, body: bytes, content_type: str, timeout: float
    ) -> generate.Reply:
        self.posts.append((url, body, content_type, timeout))
        if self.error is not None:
            raise self.error
        return self.reply

    def deps(self) -> make_clip.Deps:
        return make_clip.Deps(
            post=self.post,
            get=self.get,
            now=lambda: generate.ny_now().replace(
                year=2026,
                month=11,
                day=28,
                hour=14,
                minute=5,
                second=6,
                microsecond=789000,
            ),
            clock=lambda: next(self.ticks),
            seed=lambda: 424242,
            claim=lambda: self.hold,
            count_tokens=word_counts,
            rewrite_post=self.chat_post,
        )


#: What the fake rewrite LLM answers by default.
REWRITE = "Golden hour, wide shot. A corgi in sunglasses rides a surfboard on a wave."
#: The rewrite server the tests name; never contacted.
LLM = "http://10.0.0.2:8030"


def chat_reply(content: str, finish: str | None = "stop") -> extend_prompt.HttpReply:
    """A chat completion as vLLM returns it."""
    body = {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 40},
    }
    return extend_prompt.HttpReply(200, json.dumps(body).encode())


def run(
    tmp_path: pathlib.Path, fake: Fake, prompt: str = "a corgi surfs", **kw: Any
) -> make_clip.Result:
    """One clip with the rewrite off, unless the test names one: the tests
    before #1566 are about the clip, not the rewrite."""
    kw.setdefault("rewrite", None)
    return make_clip.make_clip(
        prompt,
        server="http://127.0.0.1:8040",
        out_dir=tmp_path,
        deps=fake.deps(),
        **kw,
    )


def log_rows(tmp_path: pathlib.Path) -> list[dict[str, Any]]:
    lines = (tmp_path / make_clip.LOG_NAME).read_text().splitlines()
    return [json.loads(line) for line in lines]


# --- the request comes from the arm file -------------------------------------


def test_the_request_is_the_locked_arm_with_this_prompt_and_seed() -> None:
    data = arm()
    want = generate.build_fields(data["arms"]["fastwan-t2v"], "a corgi surfs", 9, MODEL)
    got = make_clip.build_request("a corgi surfs", 9)
    assert got.fields == want
    assert got.model == MODEL


def test_the_request_has_the_fastwan_card_values() -> None:
    """Anchor known absolutes, so a wrong arm cannot pass by agreeing with itself."""
    fields = make_clip.build_request("x", 1).fields
    assert fields["width"] == "1280"
    assert fields["height"] == "704"
    assert fields["num_frames"] == "121"
    assert fields["fps"] == "24"
    assert fields["num_inference_steps"] == "3"
    assert fields["seed"] == "1"


def test_the_default_server_is_the_blocks_port_on_this_machine() -> None:
    assert make_clip.default_server() == "http://127.0.0.1:8040"


def test_a_clip_is_saved_and_logged(tmp_path) -> None:
    fake = Fake(reply=generate.Reply(200, {"x-inference-time-s": "101.25"}, MP4))
    result = run(tmp_path, fake)
    assert result.outcome == make_clip.OK
    assert result.exit_code == 0
    assert result.seed == 424242
    assert result.clip is not None and result.clip.read_bytes() == MP4
    assert result.clip.name == "20261128T140506789-s424242.mp4"
    url, body, content_type, timeout = fake.posts[0]
    assert url == "http://127.0.0.1:8040/v1/videos/sync"
    assert timeout == 300.0
    boundary = content_type.split("boundary=", 1)[1]
    assert body == generate.encode_multipart(
        make_clip.build_request("a corgi surfs", 424242).fields, None, boundary
    )
    assert fake.gets == [
        "http://127.0.0.1:8040/v1/models",
        "http://127.0.0.1:8040/version",
    ]
    [row] = log_rows(tmp_path)
    assert row == {
        "time": "2026-11-28T14:05:06-0500",
        "prompt": "a corgi surfs",
        "prompt_chars": 13,
        "prompt_tokens": 4,
        "raw_prompt": "a corgi surfs",
        "source_prompt": None,
        "rewrite": None,
        "rewrite_outcome": "off",
        "rewrite_reason": "the rewrite is off (--no-rewrite, or rewrite=None)",
        "rewrite_s": None,
        "rewrite_tokens": None,
        "rewrite_count_s": None,
        "rewrite_model": None,
        "rewrite_server": None,
        "rewrite_system": None,
        "rewrite_system_sha256": None,
        "rewrite_check": None,
        "rewrite_check_verdicts": None,
        "rewrite_attempts": None,
        "rewrite_check_failed": None,
        "rewrite_check_reason": None,
        "seed": 424242,
        "arm": "fastwan-t2v",
        "arms_version": "fast-v1",
        "model": MODEL,
        "revision": "3e187042",
        "server": "http://127.0.0.1:8040",
        "vllm": "0.32.0",
        "generate_s": 107.5,
        "server_s": 101.25,
        "bytes": len(MP4),
        "file": "20261128T140506789-s424242.mp4",
        "outcome": "ok",
        "error": None,
    }
    assert not list(tmp_path.glob("*.partial"))


def test_a_given_seed_is_used(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, seed=7)
    assert result.seed == 7
    assert log_rows(tmp_path)[0]["seed"] == 7
    assert b'name="seed"\r\n\r\n7\r\n' in fake.posts[0][1]


def test_the_random_seed_fits_a_signed_32_bit_int() -> None:
    seeds = {make_clip.Deps().seed() for _ in range(50)}
    assert all(0 <= s < 2**31 for s in seeds)
    assert len(seeds) > 1


def test_each_call_appends_one_line(tmp_path) -> None:
    run(tmp_path, Fake())
    run(tmp_path, Fake(models=["<down>"]))
    assert [r["outcome"] for r in log_rows(tmp_path)] == ["ok", "server_down"]


# --- the error paths ---------------------------------------------------------


def test_a_server_that_is_not_up_is_server_down(tmp_path) -> None:
    fake = Fake(models=["<down>"])
    result = run(tmp_path, fake)
    assert result.outcome == make_clip.SERVER_DOWN
    assert result.exit_code == 1
    assert "local-llm-videogen-fastwan.service" in (result.error or "")
    assert fake.posts == []
    assert not list(tmp_path.glob("*.mp4"))
    assert log_rows(tmp_path)[0]["outcome"] == "server_down"


def test_a_refused_connection_during_the_request_is_server_down(tmp_path) -> None:
    result = run(tmp_path, Fake(error=ConnectionRefusedError(111, "refused")))
    assert result.outcome == make_clip.SERVER_DOWN
    assert "ConnectionRefusedError" in (result.error or "")


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out"))],
)
def test_a_timeout_is_reported_as_one(tmp_path, error) -> None:
    result = run(tmp_path, Fake(error=error), timeout=12.0)
    assert result.outcome == make_clip.TIMEOUT
    assert result.exit_code == 1
    assert "12 s" in (result.error or "")
    row = log_rows(tmp_path)[0]
    assert row["outcome"] == "timeout"
    assert row["generate_s"] == 107.5
    assert not list(tmp_path.glob("*.mp4"))


def test_an_http_error_fails_with_the_body(tmp_path) -> None:
    result = run(tmp_path, Fake(reply=generate.Reply(500, {}, b"CUDA out of memory")))
    assert result.outcome == make_clip.FAILED
    assert result.error == "HTTP 500: CUDA out of memory"
    assert not list(tmp_path.glob("*.mp4"))


def test_a_reply_that_is_not_a_clip_fails(tmp_path) -> None:
    result = run(tmp_path, Fake(reply=generate.Reply(200, {}, b'{"ok": true}')))
    assert result.outcome == make_clip.FAILED
    assert "not an MP4" in (result.error or "")
    assert not list(tmp_path.glob("*.mp4"))


def test_a_server_with_another_model_is_refused(tmp_path) -> None:
    fake = Fake(models=["MiniMaxAI/MiniMax-H3"])
    result = run(tmp_path, fake)
    assert result.outcome == make_clip.REFUSED
    assert result.exit_code == 2
    assert fake.posts == []


@pytest.mark.parametrize("prompt", ["", "   ", "x " * make_clip.MAX_PROMPT_TOKENS])
def test_an_empty_or_too_long_prompt_is_refused_before_any_request(
    tmp_path, prompt
) -> None:
    fake = Fake()
    result = run(tmp_path, fake, prompt=prompt)
    assert result.outcome == make_clip.REFUSED
    assert result.exit_code == 2
    assert fake.gets == [] and fake.posts == []
    assert log_rows(tmp_path)[0]["outcome"] == "refused"


def test_the_prompt_cap_is_512_tokens_with_the_end_token() -> None:
    """vllm_omni 0.32.0 encodes max_length=512 with add_special_tokens: 511
    text tokens plus `</s>` keep every token, 512 plus `</s>` lose one (#1562)."""
    assert make_clip.MAX_PROMPT_TOKENS == 512


def test_a_huge_refused_prompt_is_logged_bounded_with_its_length(tmp_path) -> None:
    run(tmp_path, Fake(), prompt="y " * 25_000)
    row = log_rows(tmp_path)[0]
    assert row["outcome"] == "refused"
    assert len(row["prompt"]) == make_clip.PROMPT_LOG_CHARS
    assert row["prompt_chars"] == 49_999


@pytest.mark.parametrize(
    "hold",
    [None, service_claim.Hold("local-llm-other.service", 7, "something else")],
)
def test_no_fastwan_unit_claim_refuses_before_any_request(tmp_path, hold) -> None:
    """Port 8040 is also H3's: never post a clip into a benchmark server."""
    fake = Fake(hold=hold)
    result = run(tmp_path, fake)
    assert result.outcome == make_clip.REFUSED
    assert result.exit_code == 2
    assert make_clip.UNIT in (result.error or "")
    assert fake.gets == [] and fake.posts == []


def test_an_existing_clip_is_never_replaced(tmp_path) -> None:
    (tmp_path / "20261128T140506789-s424242.mp4").write_bytes(b"older clip")
    result = run(tmp_path, Fake())
    assert result.outcome == make_clip.FAILED
    assert (tmp_path / "20261128T140506789-s424242.mp4").read_bytes() == b"older clip"
    assert not list(tmp_path.glob("*.partial"))


def test_a_prompt_at_the_limit_is_sent(tmp_path) -> None:
    # 511 words plus the end token: 512, the limit.
    prompt = "x " * (make_clip.MAX_PROMPT_TOKENS - 1)
    result = run(tmp_path, Fake(), prompt=prompt)
    assert result.outcome == make_clip.OK
    assert log_rows(tmp_path)[0]["prompt_tokens"] == 512


def test_one_token_over_the_limit_is_refused(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, prompt="x " * make_clip.MAX_PROMPT_TOKENS)
    assert result.outcome == make_clip.REFUSED
    assert "513 tokens" in (result.error or "")
    assert fake.gets == [] and fake.posts == []


def test_a_long_rewrite_in_characters_is_sent_when_its_tokens_fit(tmp_path) -> None:
    """The old cap was 500 characters; a 150-word rewrite is about 900."""
    prompt = " ".join(["cinematic"] * 150)
    assert len(prompt) > 500
    assert run(tmp_path, Fake(), prompt=prompt).outcome == make_clip.OK


def test_the_source_prompt_is_logged_beside_the_prompt_sent(tmp_path) -> None:
    run(
        tmp_path,
        Fake(),
        prompt="Golden hour, wide shot. A corgi rides a surfboard.",
        source_prompt="  a corgi surfs  ",
    )
    row = log_rows(tmp_path)[0]
    assert row["prompt"] == "Golden hour, wide shot. A corgi rides a surfboard."
    assert row["source_prompt"] == "a corgi surfs"


def test_a_lone_surrogate_is_refused_and_logged(tmp_path) -> None:
    """Python strings can hold a lone surrogate; UTF-8 cannot. Refuse it, and
    still write the log line (escaped), instead of crashing."""
    fake = Fake()
    result = run(tmp_path, fake, prompt="a corgi \ud800 surfs")
    assert result.outcome == make_clip.REFUSED
    assert "not valid UTF-8" in (result.error or "")
    assert fake.gets == [] and fake.posts == []
    row = log_rows(tmp_path)[0]
    assert row["prompt"] == "a corgi \\ud800 surfs"


def test_a_lone_surrogate_in_the_source_prompt_is_refused(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, source_prompt="a corgi \udfff")
    assert result.outcome == make_clip.REFUSED
    assert fake.posts == []
    assert log_rows(tmp_path)[0]["source_prompt"] == "a corgi \\udfff"


def test_the_count_uses_the_arms_file_given(tmp_path) -> None:
    seen: list[pathlib.Path] = []

    def count(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        seen.append(arms_file)
        return [3 for _ in texts]

    fake = Fake()
    deps = fake.deps()
    deps.count_tokens = count
    other = tmp_path / "arms.json"
    other.write_text(make_clip.FAST_ARMS_FILE.read_text())
    make_clip.make_clip(
        "a corgi",
        server="http://127.0.0.1:8040",
        out_dir=tmp_path / "out",
        arms_file=other,
        rewrite=make_clip.RewriteSettings(server=LLM),
        deps=deps,
    )
    # The raw prompt, then the rewrite: both against the file given.
    assert seen == [other, other]


# --- the counter in the server's venv ----------------------------------------


def fake_server(tmp_path: pathlib.Path, python_body: str | None) -> pathlib.Path:
    """An arms file whose FastWan block names a venv and a model under
    tmp_path. `python_body` is a shell script that stands in for the venv's
    python; None leaves the venv without one."""
    data = json.loads(make_clip.FAST_ARMS_FILE.read_text())
    block = data["servers"][data["arms"]["fastwan-t2v"]["server"]]
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    model = tmp_path / "model"
    (model / "tokenizer").mkdir(parents=True)
    block["argv"] = [str(venv / "vllm"), "serve", str(model), *block["argv"][3:]]
    if python_body is not None:
        python = venv / "python"
        python.write_text("#!/bin/sh\n" + python_body)
        python.chmod(0o755)
    path = tmp_path / "arms.json"
    path.write_text(json.dumps(data))
    return path


def test_the_counter_runs_the_venv_python_offline_on_the_model(tmp_path) -> None:
    # The stand-in echoes its argv and env, then answers two counts.
    arms = fake_server(
        tmp_path,
        'cat > "$0.stdin"; echo "$@" > "$0.argv"; env > "$0.env"; echo "[7, 9]"\n',
    )
    got = make_clip.server_token_counts(["a b", "c"], arms)
    assert got == [7, 9]
    python = tmp_path / "venv" / "bin" / "python"
    assert json.loads((tmp_path / "venv" / "bin" / "python.stdin").read_text()) == [
        "a b",
        "c",
    ]
    argv = (tmp_path / "venv" / "bin" / "python.argv").read_text().split()
    assert argv == ["-I", str(make_clip.COUNTER_SCRIPT), str(tmp_path / "model")]
    env = (tmp_path / "venv" / "bin" / "python.env").read_text().splitlines()
    assert "HF_HUB_OFFLINE=1" in env and "TRANSFORMERS_OFFLINE=1" in env
    assert python.is_file()


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (None, "no python at"),
        ("echo boom >&2; exit 3\n", "exited 3: boom"),
        ("echo not-json\n", "printed no JSON"),
        ('echo "[1]"\n', "printed"),  # one count for two texts
        ("sleep 5\n", "took over"),
    ],
)
def test_a_counter_that_cannot_count_is_refused(tmp_path, body, match) -> None:
    """Fail closed: without a count, no cap can be proved."""
    arms = fake_server(tmp_path, body)
    with pytest.raises(make_clip.Refused, match=match):
        make_clip.server_token_counts(["a", "b"], arms, timeout=1.0)


def test_a_missing_model_dir_is_refused(tmp_path) -> None:
    arms = fake_server(tmp_path, 'echo "[1]"\n')
    (tmp_path / "model" / "tokenizer").rmdir()
    with pytest.raises(make_clip.Refused, match="no tokenizer directory"):
        make_clip.server_token_counts(["a"], arms)


def test_no_counter_refuses_the_clip_before_any_request(tmp_path) -> None:
    fake = Fake()
    deps = fake.deps()
    deps.count_tokens = make_clip.server_token_counts
    arms = fake_server(tmp_path, None)
    result = make_clip.make_clip(
        "a corgi",
        server="http://127.0.0.1:8040",
        out_dir=tmp_path / "out",
        arms_file=arms,
        deps=deps,
    )
    assert result.outcome == make_clip.REFUSED
    assert "no python at" in (result.error or "")
    assert fake.gets == [] and fake.posts == []


def test_the_model_dir_and_venv_are_the_served_blocks() -> None:
    """`vllm serve DIR`, and the python beside the block's `vllm`."""
    got = make_clip.model_dir()
    assert got.name == "FastWan2.2-TI2V-5B-FullAttn-Diffusers"
    assert got.parent == pathlib.Path.home() / "models"
    venv = make_clip.venv_python()
    assert venv == pathlib.Path.home() / "venvs" / "vllm-omni-0.32.0" / "bin" / "python"


#: Read at import, before the fastwan_arm fixture: name the arm.
REAL_COUNTER = (
    make_clip.venv_python(arm=clip_log.FASTWAN_ARM).is_file()
    and (make_clip.model_dir(arm=clip_log.FASTWAN_ARM) / "tokenizer").is_dir()
)


@pytest.mark.skipif(
    not REAL_COUNTER,
    reason="needs the vLLM-Omni 0.32.0 venv and the FastWan model; only the "
    "head that serves FastWan has them (CI does not)",
)
def test_the_real_counter_matches_the_pipeline_at_the_511_512_boundary() -> None:
    """The server's own tokenizer code. Known values (#1562): the corgi prompt
    is 14 tokens with `</s>`; 'cat' is one token, so n words count n + 1."""
    pipeline = (
        make_clip.venv_python().parent.parent
        / "lib"
        / "python3.12"
        / "site-packages"
        / "vllm_omni"
        / "diffusion"
        / "models"
        / "wan2_2"
        / "pipeline_wan2_2.py"
    )
    # t5_count.prompt_clean is a copy of the pipeline's; check it still is.
    assert 'return " ".join(text.strip().split())' in pipeline.read_text()
    texts = [
        "a corgi in sunglasses surfs a wave at sunset",
        "  a corgi\n in sunglasses\tsurfs a wave at sunset  ",
        " ".join(["cat"] * 511),
        " ".join(["cat"] * 512),
    ]
    assert make_clip.server_token_counts(texts) == [14, 14, 512, 513]


def test_an_output_inside_a_git_work_tree_is_refused(tmp_path) -> None:
    fake = Fake()
    out = ROOT / "make-clip-test-must-not-exist"
    result = make_clip.make_clip(
        "a corgi", server="http://x:8040", out_dir=out, deps=fake.deps()
    )
    assert result.outcome == make_clip.REFUSED
    assert not out.exists()
    assert fake.gets == [] and fake.posts == []


def test_the_cli_passes_its_flags(monkeypatch, tmp_path) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw, prompt=prompt)
        return make_clip.Result(make_clip.TIMEOUT, 3, None, None, "slow")

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    rc = make_clip.main(
        ["a corgi", "--seed", "3", "--out-dir", str(tmp_path), "--timeout", "60"]
    )
    assert rc == 1
    assert got["prompt"] == "a corgi"
    assert got["seed"] == 3
    assert got["out_dir"] == tmp_path
    assert got["timeout"] == 60.0
    assert got["source_prompt"] is None
    # The rewrite is on by default, at the worker's rewrite server.
    assert got["rewrite"] == make_clip.RewriteSettings(
        server=make_clip.REWRITE_SERVER, model="qwen3.6-35b-a3b-nvfp4"
    )


def test_the_cli_reads_a_prompt_file_and_a_source_prompt(monkeypatch, tmp_path) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw, prompt=prompt)
        return make_clip.Result(make_clip.OK, 3, None, 1.0, None)

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    text = 'Golden hour. A corgi rides a board\non a wave, with "quotes".'
    (tmp_path / "p.txt").write_text(text)
    rc = make_clip.main(
        [
            "--prompt-file",
            str(tmp_path / "p.txt"),
            "--source-prompt",
            "a corgi",
            "--no-rewrite",
        ]
    )
    assert rc == 0
    assert got["prompt"] == text
    assert got["source_prompt"] == "a corgi"


@pytest.mark.parametrize("argv", [[], ["a corgi", "--prompt-file", "p.txt"]])
def test_the_cli_wants_exactly_one_prompt(argv) -> None:
    with pytest.raises(SystemExit) as exc:
        make_clip.main(argv)
    assert exc.value.code == 2


def test_an_unreadable_prompt_file_is_refused(tmp_path) -> None:
    assert make_clip.main(["--prompt-file", str(tmp_path / "missing.txt")]) == 2


# --- the unit file -----------------------------------------------------------


def unit_lines(key: str) -> list[str]:
    return [
        line.split("=", 1)[1]
        for line in UNIT.read_text().splitlines()
        if line.startswith(key + "=")
    ]


def test_the_unit_memory_limits_are_the_server_blocks_scope() -> None:
    """--exec runs no systemd-run scope, so the unit must carry the block's."""
    block = arm()["servers"][arm()["arms"]["fastwan-t2v"]["server"]]
    assert unit_lines("MemoryMax") == [block["scope"]["MemoryMax"]]
    assert unit_lines("MemorySwapMax") == [block["scope"]["MemorySwapMax"]]


def test_the_unit_path_has_cuda() -> None:
    path = [v for v in unit_lines("Environment") if v.startswith("PATH=")]
    assert len(path) == 1 and "/usr/local/cuda/bin" in path[0].split(":")


def test_the_unit_execs_the_fastwan_server_block() -> None:
    [start] = unit_lines("ExecStart")
    server = arm()["arms"]["fastwan-t2v"]["server"]
    assert start.endswith(f"scripts/videogen/serve.py --model {server} --exec")
    # Not `uv run`: uv would stay the parent, and $MAINPID would name it.
    assert start.startswith("%h/git/local-llm/.venv/bin/python ")


def test_the_unit_holds_a_claim_on_the_server_pid_for_its_life() -> None:
    [post] = unit_lines("ExecStartPost")
    # The whole line: no "-" prefix (it would ignore a failed claim), the
    # project's uv, and this unit's pid and name.
    assert post == (
        "%h/.local/bin/uv run --frozen --no-sync python scripts/machine_claim.py"
        ' acquire --what "FastWan video server, always loaded (#1559)"'
        f" --pid ${{MAINPID}} --service {make_clip.UNIT}"
    )
    assert UNIT.name == make_clip.UNIT
    pre = unit_lines("ExecStartPre")
    assert pre[0].startswith("-") and pre[0].endswith("machine_claim.py release")
    assert pre[1].endswith("machine_claim.py status")
    # FREE or refuse: machine_state exits non-zero when busy or uncertain.
    assert pre[2].endswith("scripts/machine_state.py")
    [stop] = unit_lines("ExecStopPost")
    assert stop.endswith("machine_claim.py release")
    for var in ("LOCAL_LLM_AGENT", "LOCAL_LLM_MODEL", "LOCAL_LLM_EFFORT"):
        assert any(v.startswith(var + "=") for v in unit_lines("Environment"))


def test_the_unit_names_no_host_or_user() -> None:
    text = UNIT.read_text()
    assert not re.search(r"192\.168\.|/home/|\.internal\b", text)


# --- the rewrite (#1566) -----------------------------------------------------
#
# make_clip rewrites the prompt by default. A failed rewrite never stops the
# clip: the clip is made from the raw prompt, and the row says why.


def rw_run(
    tmp_path: pathlib.Path, fake: Fake, prompt: str = "a corgi surfs", **kw: Any
) -> make_clip.Result:
    """One clip with the rewrite on, at the fake LLM."""
    kw.setdefault("rewrite", make_clip.RewriteSettings(server=LLM))
    return make_clip.make_clip(
        prompt,
        server="http://127.0.0.1:8040",
        out_dir=tmp_path,
        deps=fake.deps(),
        **kw,
    )


def sent_prompt(fake: Fake) -> str:
    """The prompt field of the one request sent to FastWan."""
    [(_, body, content_type, _)] = fake.posts
    boundary = content_type.split("boundary=", 1)[1]
    part = body.split(f"--{boundary}".encode())
    for chunk in part:
        if b'name="prompt"' in chunk:
            return chunk.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0].decode()
    raise AssertionError("no prompt field")


def system_sha() -> str:
    return extend_prompt.load_system_prompt().sha256


def test_the_default_rewrite_server_is_the_worker_on_the_fabric() -> None:
    """One definition of the worker's address: node_image.WORKER_IP."""
    assert make_clip.REWRITE_SERVER == f"http://{node_image.WORKER_IP}:8030"
    assert make_clip.REWRITE_SERVER == "http://10.0.0.2:8030"
    assert make_clip.REWRITE_MODEL == "qwen3.6-35b-a3b-nvfp4"
    assert make_clip.DEFAULT_REWRITE == make_clip.RewriteSettings(
        make_clip.REWRITE_SERVER, make_clip.REWRITE_MODEL, make_clip.REWRITE_TIMEOUT_S
    )


def test_the_rewrite_timeout_is_short() -> None:
    """A rewrite took 1.6-4.5 s in #1562. The clip falls back, so do not wait
    minutes for a rewrite that will not come."""
    assert make_clip.REWRITE_TIMEOUT_S <= 60.0
    assert make_clip.REWRITE_TIMEOUT_S < make_clip.TIMEOUT_S


def test_the_function_rewrites_by_default(tmp_path) -> None:
    """The default is the rewrite, for every caller, not only the CLI."""
    fake = Fake(ticks=[10.0, 12.5, 20.0, 23.25, 100.0, 207.5])
    result = make_clip.make_clip(
        "a corgi surfs",
        server="http://127.0.0.1:8040",
        out_dir=tmp_path,
        deps=fake.deps(),
    )
    assert result.outcome == make_clip.OK
    assert len(fake.chats) == 1
    assert fake.chats[0][0] == make_clip.REWRITE_SERVER + "/v1/chat/completions"
    assert sent_prompt(fake) == REWRITE


def test_a_good_rewrite_is_sent_and_logged(tmp_path) -> None:
    fake = Fake(ticks=[10.0, 12.5, 20.0, 23.25, 100.0, 207.5])
    result = rw_run(tmp_path, fake, seed=7)
    assert result.outcome == make_clip.OK
    assert result.generate_s == 107.5
    # The request #1562 used: upstream's messages and limit, the clip's seed,
    # thinking off, no sampling fields.
    [(url, body, timeout)] = fake.chats
    assert url == LLM + "/v1/chat/completions"
    assert timeout == make_clip.REWRITE_TIMEOUT_S
    assert body["seed"] == 7
    assert body["model"] == "qwen3.6-35b-a3b-nvfp4"
    assert body["max_tokens"] == 512
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][1] == {"role": "user", "content": "a corgi surfs"}
    assert body["messages"][0]["content"] == extend_prompt.load_system_prompt().text
    assert "temperature" not in body and "top_p" not in body
    # FastWan gets the rewrite.
    assert sent_prompt(fake) == REWRITE
    row = log_rows(tmp_path)[0]
    assert row["prompt"] == REWRITE
    assert row["prompt_chars"] == len(REWRITE)
    assert row["prompt_tokens"] == word_count(REWRITE)
    assert row["raw_prompt"] == "a corgi surfs"
    assert row["source_prompt"] == "a corgi surfs"
    assert row["rewrite"] == REWRITE
    assert row["rewrite_outcome"] == "ok"
    assert row["rewrite_reason"] is None
    assert row["rewrite_s"] == 2.5
    assert row["rewrite_tokens"] == word_count(REWRITE)
    # The second T5 count is about 3 s on the head: logged on its own.
    assert row["rewrite_count_s"] == 3.25
    assert row["rewrite_model"] == "qwen3.6-35b-a3b-nvfp4"
    assert row["rewrite_server"] == LLM
    assert row["rewrite_system"] == "v1"
    assert row["rewrite_system_sha256"] == system_sha()
    assert row["seed"] == 7
    # extend_prompt's own log goes beside clips.jsonl.
    [rw] = [
        json.loads(line)
        for line in (tmp_path / make_clip.REWRITE_LOG_NAME).read_text().splitlines()
    ]
    assert rw["outcome"] == "ok" and rw["seed"] == 7


def test_no_rewrite_sends_the_raw_prompt_and_asks_no_llm(tmp_path) -> None:
    fake = Fake()
    result = rw_run(tmp_path, fake, rewrite=None)
    assert result.outcome == make_clip.OK
    assert fake.chats == []
    assert sent_prompt(fake) == "a corgi surfs"
    row = log_rows(tmp_path)[0]
    assert row["prompt"] == row["raw_prompt"] == "a corgi surfs"
    assert row["source_prompt"] is None
    assert row["rewrite"] is None
    assert row["rewrite_outcome"] == "off"
    assert row["rewrite_reason"] == "the rewrite is off (--no-rewrite, or rewrite=None)"
    assert row["rewrite_model"] is None and row["rewrite_server"] is None
    assert not (tmp_path / make_clip.REWRITE_LOG_NAME).exists()


def assert_fell_back(
    tmp_path: pathlib.Path, fake: Fake, result: make_clip.Result, reason: str
) -> dict[str, Any]:
    """The clip is made from the raw prompt, and the row says why."""
    assert result.outcome == make_clip.OK
    assert result.exit_code == 0
    assert result.error is None
    assert sent_prompt(fake) == "a corgi surfs"
    row = log_rows(tmp_path)[0]
    assert row["prompt"] == row["raw_prompt"] == "a corgi surfs"
    assert row["prompt_tokens"] == 4
    assert row["source_prompt"] is None
    assert row["rewrite_outcome"] == "failed"
    assert reason in row["rewrite_reason"]
    assert row["rewrite_model"] == "qwen3.6-35b-a3b-nvfp4"
    assert row["rewrite_server"] == LLM
    assert row["outcome"] == "ok" and row["error"] is None
    return row


@pytest.mark.parametrize(
    "kw, reason",
    [
        ({"chat_error": ConnectionRefusedError(111, "refused")}, "server_down: "),
        ({"chat_error": TimeoutError("timed out")}, "timeout: no rewrite after 30 s"),
        (
            {"chat_error": urllib.error.URLError(TimeoutError("timed out"))},
            "timeout: ",
        ),
        (
            {"chat": extend_prompt.HttpReply(404, b"model not found")},
            "failed: HTTP 404: model not found",
        ),
        (
            {"chat": extend_prompt.HttpReply(200, b"<html>")},
            "failed: the reply is not a chat completion",
        ),
        ({"chat": chat_reply(REWRITE, "length")}, "truncated: "),
        ({"chat": chat_reply(REWRITE, "content_filter")}, "failed: the finish reason"),
        ({"chat": chat_reply(REWRITE, None)}, "failed: the finish reason"),
        ({"chat": chat_reply("")}, "empty: "),
        ({"chat": chat_reply("<think>only thinking</think>")}, "empty: "),
    ],
)
def test_every_rewrite_failure_falls_back_to_the_raw_prompt(
    tmp_path, kw, reason
) -> None:
    fake = Fake(**kw)
    result = rw_run(tmp_path, fake)
    row = assert_fell_back(tmp_path, fake, result, reason)
    assert row["rewrite"] is None
    assert row["rewrite_tokens"] is None


def test_the_rewrite_seconds_are_logged_on_a_failure_too(tmp_path) -> None:
    fake = Fake(chat_error=TimeoutError("x"), ticks=[10.0, 40.0, 100.0, 207.5])
    row = assert_fell_back(tmp_path, fake, rw_run(tmp_path, fake), "timeout")
    assert row["rewrite_s"] == 30.0


def test_a_rewrite_over_the_token_cap_falls_back(tmp_path) -> None:
    """The rewrite must fit the same 512-token T5 cap as any prompt."""
    long = " ".join(["fog"] * make_clip.MAX_PROMPT_TOKENS)  # 513 tokens, 2051 chars
    fake = Fake(chat=chat_reply(long))
    row = assert_fell_back(tmp_path, fake, rw_run(tmp_path, fake), "513 tokens")
    assert "512" in row["rewrite_reason"]
    # The rewrite that was not sent is kept, with its count.
    assert row["rewrite"] == long
    assert row["rewrite_tokens"] == 513


def test_a_rewrite_at_the_token_cap_is_sent(tmp_path) -> None:
    text = " ".join(["cinematic"] * (make_clip.MAX_PROMPT_TOKENS - 1))  # 512
    fake = Fake(chat=chat_reply(text))
    assert rw_run(tmp_path, fake).outcome == make_clip.OK
    assert sent_prompt(fake) == text
    assert log_rows(tmp_path)[0]["prompt_tokens"] == 512


def test_a_rewrite_the_counter_cannot_count_falls_back(tmp_path) -> None:
    calls: list[list[str]] = []

    def count(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        calls.append(list(texts))
        if len(calls) > 1:
            raise make_clip.Refused("the token counter exited 1: boom")
        return [word_count(t) for t in texts]

    fake = Fake()
    deps = fake.deps()
    deps.count_tokens = count
    result = make_clip.make_clip(
        "a corgi surfs",
        server="http://127.0.0.1:8040",
        out_dir=tmp_path,
        rewrite=make_clip.RewriteSettings(server=LLM),
        deps=deps,
    )
    assert calls == [["a corgi surfs"], [REWRITE]]
    row = assert_fell_back(tmp_path, fake, result, "could not be counted")
    assert "boom" in row["rewrite_reason"]


def test_a_changed_system_prompt_falls_back(tmp_path, monkeypatch) -> None:
    def refuse(path: pathlib.Path = extend_prompt.SYSTEM_PROMPT_FILE) -> Any:
        raise make_clip.Refused("the upstream copy was changed")

    monkeypatch.setattr(extend_prompt, "load_system_prompt", refuse)
    fake = Fake()
    assert_fell_back(tmp_path, fake, rw_run(tmp_path, fake), "upstream copy")
    assert fake.chats == []


def test_a_rewrite_failure_is_logged_as_a_warning(tmp_path, caplog) -> None:
    """A handled fallback on a good clip shows a WARNING and no ERROR line,
    from make_clip or from extend_prompt."""
    fake = Fake(chat_error=ConnectionRefusedError(111, "refused"))
    with caplog.at_level("INFO"):
        result = rw_run(tmp_path, fake)
    assert result.outcome == make_clip.OK
    assert any(
        r.levelname == "WARNING" and "raw prompt" in r.getMessage()
        for r in caplog.records
    )
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    # extend_prompt still says what failed, at INFO.
    assert any(
        r.name == extend_prompt.logger.name
        and r.levelname == "INFO"
        and r.getMessage().startswith("server_down: ")
        for r in caplog.records
    )


def test_the_count_seconds_are_logged_when_the_count_fails(tmp_path) -> None:
    calls = 0

    def count(texts: Any, arms_file: pathlib.Path, arm: str) -> list[int]:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise make_clip.Refused("the token counter took over 60 s")
        return [word_count(t) for t in texts]

    fake = Fake(ticks=[10.0, 12.5, 20.0, 80.0, 100.0, 207.5])
    deps = fake.deps()
    deps.count_tokens = count
    make_clip.make_clip(
        "a corgi surfs",
        server="http://127.0.0.1:8040",
        out_dir=tmp_path,
        rewrite=make_clip.RewriteSettings(server=LLM),
        deps=deps,
    )
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "failed"
    assert row["rewrite_count_s"] == 60.0
    assert row["generate_s"] == 107.5


def test_a_cut_off_reply_leaves_the_rewrite_field_null(tmp_path) -> None:
    """Only a reply that finished with `stop` is a rewrite; a cut-off text
    stays in rewrites.jsonl, not in clips.jsonl."""
    fake = Fake(chat=chat_reply(REWRITE, "length"))
    row = assert_fell_back(tmp_path, fake, rw_run(tmp_path, fake), "truncated")
    assert row["rewrite"] is None
    [rw] = [
        json.loads(line)
        for line in (tmp_path / make_clip.REWRITE_LOG_NAME).read_text().splitlines()
    ]
    assert rw["rewrite"] == REWRITE


@pytest.mark.parametrize(
    "fake_kw, prompt",
    [
        ({"models": ["<down>"]}, "a corgi surfs"),
        ({"models": ["MiniMaxAI/MiniMax-H3"]}, "a corgi surfs"),
        ({"hold": None}, "a corgi surfs"),
        ({}, ""),
        ({}, "x " * make_clip.MAX_PROMPT_TOKENS),
    ],
)
def test_no_rewrite_is_asked_for_when_no_clip_can_be_made(
    tmp_path, fake_kw, prompt
) -> None:
    """The raw prompt must fit (it is the fallback), and FastWan must be up
    and claimed, before the LLM does any work."""
    fake = Fake(**fake_kw)
    result = rw_run(tmp_path, fake, prompt=prompt)
    assert result.outcome != make_clip.OK
    assert fake.chats == []
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] is None
    assert row["rewrite"] is None


def test_a_source_prompt_with_the_rewrite_on_is_refused(tmp_path) -> None:
    """A prompt with a source prompt is a rewrite already; rewriting it again
    is a mistake, not a default."""
    fake = Fake()
    result = rw_run(tmp_path, fake, source_prompt="a corgi")
    assert result.outcome == make_clip.REFUSED
    assert "--no-rewrite" in (result.error or "")
    assert fake.chats == [] and fake.posts == [] and fake.gets == []


def test_a_failed_clip_after_a_good_rewrite_keeps_the_rewrite_fields(
    tmp_path,
) -> None:
    fake = Fake(
        reply=generate.Reply(500, {}, b"CUDA out of memory"),
        ticks=[10.0, 12.5, 20.0, 23.25, 100.0, 207.5],
    )
    result = rw_run(tmp_path, fake)
    assert result.outcome == make_clip.FAILED
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "ok"
    assert row["prompt"] == REWRITE


def test_the_prompt_file_help_says_a_stored_rewrite_needs_no_rewrite(
    capsys,
) -> None:
    with pytest.raises(SystemExit):
        make_clip.main(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "for a stored rewrite, add --no-rewrite" in help_text


def test_the_cli_turns_the_rewrite_off(monkeypatch) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw)
        return make_clip.Result(make_clip.OK, 3, None, 1.0, None)

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    assert make_clip.main(["a corgi", "--no-rewrite"]) == 0
    assert got["rewrite"] is None


def test_the_cli_names_the_rewrite_server_and_model(monkeypatch) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw)
        return make_clip.Result(make_clip.OK, 3, None, 1.0, None)

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    argv = ["a corgi", "--rewrite-server", LLM + "/", "--rewrite-model", "other"]
    assert make_clip.main(argv) == 0
    assert got["rewrite"] == make_clip.RewriteSettings(server=LLM + "/", model="other")


def test_the_cli_wants_no_rewrite_beside_a_source_prompt() -> None:
    with pytest.raises(SystemExit) as exc:
        make_clip.main(["a long rewrite", "--source-prompt", "a corgi"])
    assert exc.value.code == 2


# --- the system prompt variant (#1567) ---------------------------------------


def test_the_default_system_prompt_stays_v1() -> None:
    """v2 is opt-in until the #1567 A/B decides."""
    assert make_clip.RewriteSettings().system == "v1"
    assert make_clip.DEFAULT_REWRITE.system == "v1"


def test_v2_sends_the_v2_system_prompt_and_logs_it(tmp_path) -> None:
    fake = Fake(ticks=[10.0, 12.5, 20.0, 23.25, 100.0, 207.5])
    settings = make_clip.RewriteSettings(server=LLM, system="v2")
    result = rw_run(tmp_path, fake, seed=7, rewrite=settings)
    assert result.outcome == make_clip.OK
    v2 = extend_prompt.load_variant("v2")
    [(_, body, _)] = fake.chats
    assert body["messages"][0]["content"] == v2.text
    row = log_rows(tmp_path)[0]
    assert row["rewrite_system"] == "v2"
    assert row["rewrite_system_sha256"] == v2.sha256
    assert row["rewrite_system_sha256"] != system_sha()
    [rw] = [
        json.loads(line)
        for line in (tmp_path / make_clip.REWRITE_LOG_NAME).read_text().splitlines()
    ]
    assert rw["system_prompt_variant"] == "v2"


def test_an_unknown_variant_falls_back_to_the_raw_prompt(tmp_path) -> None:
    fake = Fake()
    settings = make_clip.RewriteSettings(server=LLM, system="v9")
    row = assert_fell_back(
        tmp_path, fake, rw_run(tmp_path, fake, rewrite=settings), "v9"
    )
    assert row["rewrite_system"] == "v9"
    assert row["rewrite_system_sha256"] is None
    assert fake.chats == []


def test_the_cli_takes_the_rewrite_system(monkeypatch) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw)
        return make_clip.Result(make_clip.OK, 3, None, 1.0, None)

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    assert make_clip.main(["a corgi", "--rewrite-system", "v2"]) == 0
    assert got["rewrite"].system == "v2"
    assert make_clip.main(["a corgi"]) == 0
    assert got["rewrite"].system == "v1"
    with pytest.raises(SystemExit):
        make_clip.main(["a corgi", "--rewrite-system", "v3"])


# --- the rewrite check (#1576) -------------------------------------------------

SLED = "a penguin rides a sled"
STANDS = "Wide shot. The penguin rides a sled down a hill. It stands upright."
SITS = "Wide shot. The penguin rides a sled down a hill, sitting low."
#: Two misses: the posture, and the sled is gone (the word check).
WORSE = "Wide shot. The penguin rides down a hill. It stands upright."


def checked(check: str = "heuristic") -> make_clip.RewriteSettings:
    return make_clip.RewriteSettings(server=LLM, check=check)


def test_the_check_is_off_by_default() -> None:
    """Off until a blind A/B shows that a check helps (#1576)."""
    assert make_clip.RewriteSettings().check == "off"
    assert make_clip.DEFAULT_REWRITE.check == "off"


def test_make_clip_offers_no_llm_check() -> None:
    """The llm check found 1 of 11 labeled failures (#1576)."""
    assert make_clip.REWRITE_CHECKS == ("off", "heuristic")


def test_with_the_check_off_the_row_says_so_and_one_rewrite_is_asked(
    tmp_path,
) -> None:
    fake = Fake()
    rw_run(tmp_path, fake)
    row = log_rows(tmp_path)[0]
    assert len(fake.chats) == 1
    assert row["rewrite_check"] == "off"
    assert row["rewrite_check_verdicts"] is None
    assert row["rewrite_check_failed"] is None
    assert row["rewrite_check_reason"] is None
    assert row["rewrite_attempts"] == 1


def test_a_rewrite_that_passes_the_heuristic_is_sent(tmp_path) -> None:
    fake = Fake(chat=chat_reply(SITS))
    result = rw_run(tmp_path, fake, SLED, rewrite=checked())
    assert result.outcome == make_clip.OK
    assert len(fake.chats) == 1
    assert sent_prompt(fake) == SITS
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "ok"
    assert row["rewrite_check"] == "heuristic"
    assert row["rewrite_attempts"] == 1
    assert row["rewrite_check_failed"] is False
    [verdict] = row["rewrite_check_verdicts"]
    assert verdict["status"] == "pass" and verdict["check"] == "heuristic"


def test_a_failed_check_retries_once_with_a_correction_naming_the_miss(
    tmp_path, caplog
) -> None:
    fake = Fake(ticks=[10.0, 12.5, 20.0, 24.0, 30.0, 33.0, 100.0, 207.5])
    fake.chat_seq = [chat_reply(STANDS), chat_reply(SITS)]
    with caplog.at_level("INFO", logger="videogen.make_clip"):
        result = rw_run(tmp_path, fake, SLED, rewrite=checked(), seed=7)
    assert result.outcome == make_clip.OK
    assert len(fake.chats) == 2
    retry = fake.chats[1][1]
    assert retry["seed"] == 7
    roles = [m["role"] for m in retry["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert retry["messages"][1]["content"] == SLED
    assert retry["messages"][2]["content"] == STANDS
    assert "'stands'" in retry["messages"][3]["content"]
    assert sent_prompt(fake) == SITS
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "ok"
    assert row["rewrite"] == SITS
    assert row["rewrite_attempts"] == 2
    assert row["rewrite_check_failed"] is False
    assert row["rewrite_s"] == 6.5
    assert [v["status"] for v in row["rewrite_check_verdicts"]] == ["fail", "pass"]
    assert row["rewrite_check_verdicts"][0]["misses"][0]["kind"] == "posture"
    # The log line gives the seconds of the rewrite it prints: the retry's.
    assert any(r.getMessage().startswith("rewrite: 4.0 s") for r in caplog.records)
    # Both rewrites are in extend_prompt's log; the retry's has its correction.
    lines = (tmp_path / make_clip.REWRITE_LOG_NAME).read_text().splitlines()
    rw = [json.loads(line) for line in lines]
    assert [r["correction"] is None for r in rw] == [True, False]


def test_two_flags_still_send_the_first_rewrite_not_the_raw_prompt(tmp_path) -> None:
    """Fail open (#1576 review): on #1562 the raw clips scored 0.350 on the
    action items, the rewrite clips 0.590."""
    fake = Fake()
    fake.chat_seq = [chat_reply(STANDS), chat_reply(WORSE)]
    result = rw_run(tmp_path, fake, SLED, rewrite=checked())
    assert result.outcome == make_clip.OK
    assert sent_prompt(fake) == STANDS
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "ok"
    assert row["rewrite_reason"] is None
    assert row["prompt"] == STANDS
    assert row["rewrite"] == STANDS
    assert row["rewrite_attempts"] == 2
    assert row["rewrite_check_failed"] is True
    assert row["rewrite_check_reason"].startswith("first sent: posture 'stands'")
    assert [v["status"] for v in row["rewrite_check_verdicts"]] == ["fail", "fail"]
    assert row["rewrite_tokens"] == word_count(STANDS)


def test_a_tie_sends_the_first_rewrite(tmp_path) -> None:
    fake = Fake()
    second = STANDS.replace("Wide shot.", "Close shot.")
    fake.chat_seq = [chat_reply(STANDS), chat_reply(second)]
    rw_run(tmp_path, fake, SLED, rewrite=checked())
    assert sent_prompt(fake) == STANDS
    assert log_rows(tmp_path)[0]["rewrite_check_reason"].startswith("first sent")


def test_a_retry_with_fewer_misses_is_sent(tmp_path) -> None:
    fake = Fake()
    fake.chat_seq = [chat_reply(WORSE), chat_reply(STANDS)]
    rw_run(tmp_path, fake, SLED, rewrite=checked())
    assert sent_prompt(fake) == STANDS
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "ok"
    assert row["rewrite"] == STANDS
    assert row["rewrite_check_failed"] is True
    assert row["rewrite_check_reason"].startswith("retry sent: posture 'stands'")


def test_a_failed_retry_sends_the_first_rewrite_and_says_why(tmp_path) -> None:
    fake = Fake()
    fake.chat_seq = [
        chat_reply(STANDS),
        extend_prompt.HttpReply(500, b"overloaded"),
    ]
    rw_run(tmp_path, fake, SLED, rewrite=checked())
    assert sent_prompt(fake) == STANDS
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "ok"
    assert row["rewrite_check_failed"] is True
    assert row["rewrite_check_reason"].startswith("posture 'stands'")
    assert "the retry failed: failed: HTTP 500" in row["rewrite_check_reason"]
    assert len(row["rewrite_check_verdicts"]) == 1


@pytest.mark.parametrize("check", ["llm", "vibes", ""])
def test_an_unknown_check_falls_back_without_asking_the_llm(tmp_path, check) -> None:
    """make_clip never raises for a bad request: an unknown check is refused
    like an unknown system prompt variant."""
    fake = Fake()
    result = rw_run(tmp_path, fake, SLED, rewrite=checked(check))
    assert result.outcome == make_clip.OK
    assert fake.chats == []
    assert sent_prompt(fake) == SLED
    row = log_rows(tmp_path)[0]
    assert row["rewrite_outcome"] == "failed"
    assert row["rewrite_reason"].startswith("refused: unknown rewrite check")
    assert row["rewrite_check"] == check


def test_the_cli_takes_the_rewrite_check(monkeypatch) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw)
        return make_clip.Result(make_clip.OK, 3, None, 1.0, None)

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    assert make_clip.main(["a corgi", "--rewrite-check", "heuristic"]) == 0
    assert got["rewrite"].check == "heuristic"
    assert make_clip.main(["a corgi"]) == 0
    assert got["rewrite"].check == "off"
    for bad in ("llm", "vibes"):
        with pytest.raises(SystemExit):
            make_clip.main(["a corgi", "--rewrite-check", bad])


def test_the_cli_wants_the_rewrite_on_for_a_check() -> None:
    with pytest.raises(SystemExit) as exc:
        make_clip.main(["a corgi", "--no-rewrite", "--rewrite-check", "heuristic"])
    assert exc.value.code == 2


def test_the_heartbeat_counts_a_fail_open_row_as_a_good_rewrite(tmp_path) -> None:
    """#1569's "Rewrites failing" warning reads rewrite_outcome. A check that
    fails open sends a rewrite, so it is no failed rewrite there; a refused
    check name is one, with the code "refused"."""
    import datetime as dt

    import cluster_heartbeat

    fake = Fake()
    fake.chat_seq = [chat_reply(STANDS), chat_reply(STANDS)]
    rw_run(tmp_path, fake, SLED, rewrite=checked())
    rw_run(tmp_path, Fake(), SLED, rewrite=checked("vibes"))
    rows = log_rows(tmp_path)
    assert rows[0]["rewrite_check_failed"] is True
    now = dt.datetime.fromisoformat(rows[0]["time"]) + dt.timedelta(minutes=1)
    share = cluster_heartbeat.read_rewrite_share(tmp_path / make_clip.LOG_NAME, now)
    assert share is not None
    assert (share.ok, share.failed) == (1, 1)
    assert [a.code for a in share.recent] == ["", "refused"]
