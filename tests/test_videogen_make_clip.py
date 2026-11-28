"""scripts/videogen/make_clip.py: one prompt, one clip, one log line (#1559).

Nothing here reaches a server: the HTTP calls, the clock and the seed are
fakes. The unit file tests read systemd/local-llm-videogen-fastwan.service.
"""

from __future__ import annotations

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

import service_claim
from videogen import generate, make_clip

UNIT = ROOT / "systemd" / "local-llm-videogen-fastwan.service"
MODEL = "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"
#: The smallest body is_mp4 accepts: a box whose type is `ftyp`.
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64


def arm() -> dict[str, Any]:
    data: dict[str, Any] = generate.load_json(make_clip.FAST_ARMS_FILE)
    return data


#: The FastWan unit's claim, as service_claim.held returns it.
FASTWAN_HOLD = service_claim.Hold(
    make_clip.UNIT, 4242, "FastWan video server, always loaded (#1559)"
)


def word_count(text: str) -> int:
    """A stand-in for the T5 tokenizer: one token per word, plus the end token."""
    return len(text.split()) + 1


class Fake:
    """The HTTP boundary, the clock and the seed."""

    def __init__(
        self,
        *,
        models: list[str] | None = None,
        reply: generate.Reply | None = None,
        error: BaseException | None = None,
        hold: service_claim.Hold | None = FASTWAN_HOLD,
    ) -> None:
        self.models = [MODEL] if models is None else models
        self.reply = reply or generate.Reply(200, {}, MP4)
        self.error = error
        self.hold = hold
        self.gets: list[str] = []
        self.posts: list[tuple[str, bytes, str, float]] = []
        self.ticks = iter([100.0, 207.5])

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
            count_tokens=word_count,
        )


def run(
    tmp_path: pathlib.Path, fake: Fake, prompt: str = "a corgi surfs", **kw: Any
) -> make_clip.Result:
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
        "source_prompt": None,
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


def test_no_tokenizer_refuses_before_any_request(tmp_path) -> None:
    """Fail closed: without the tokenizer, no cap can be proved."""
    fake = Fake()
    deps = fake.deps()
    missing = tmp_path / "no-model" / "tokenizer" / "tokenizer.json"
    deps.count_tokens = lambda text: make_clip.tokenizer_counter(missing)(text)
    result = make_clip.make_clip(
        "a corgi", server="http://127.0.0.1:8040", out_dir=tmp_path, deps=deps
    )
    assert result.outcome == make_clip.REFUSED
    assert "no tokenizer at" in (result.error or "")
    assert fake.gets == [] and fake.posts == []


def tiny_t5_like_tokenizer(path: pathlib.Path) -> pathlib.Path:
    """A word-level tokenizer that appends `</s>`, as T5's tokenizer.json does."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3, "corgi": 4, "surfs": 5}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    path.parent.mkdir(parents=True)
    tok.save(str(path))
    return path


def test_the_tokenizer_counter_counts_the_end_token_and_cleans_spaces(
    tmp_path,
) -> None:
    path = tiny_t5_like_tokenizer(tmp_path / "tokenizer" / "tokenizer.json")
    count = make_clip.tokenizer_counter(path)
    assert count("a corgi surfs") == 4
    assert count("  a\n corgi\t surfs  ") == 4
    assert count("unknown words here") == 4  # three <unk> and </s>


def test_a_broken_tokenizer_file_is_refused(tmp_path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text("not json")
    with pytest.raises(make_clip.Refused, match="not a tokenizer file"):
        make_clip.tokenizer_counter(path)


def test_the_tokenizer_is_the_served_model_directorys() -> None:
    """The model dir is the `vllm serve DIR` argument of the FastWan block."""
    got = make_clip.model_dir()
    assert got.name == "FastWan2.2-TI2V-5B-FullAttn-Diffusers"
    assert got.parent == pathlib.Path.home() / "models"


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


def test_the_cli_reads_a_prompt_file_and_a_source_prompt(monkeypatch, tmp_path) -> None:
    got: dict[str, Any] = {}

    def fake_make_clip(prompt: str, **kw: Any) -> make_clip.Result:
        got.update(kw, prompt=prompt)
        return make_clip.Result(make_clip.OK, 3, None, 1.0, None)

    monkeypatch.setattr(make_clip, "make_clip", fake_make_clip)
    text = 'Golden hour. A corgi rides a board\non a wave, with "quotes".'
    (tmp_path / "p.txt").write_text(text)
    rc = make_clip.main(
        ["--prompt-file", str(tmp_path / "p.txt"), "--source-prompt", "a corgi"]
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
    assert "scripts/machine_claim.py acquire" in post
    assert "#1559" in post
    assert post.endswith(f"--pid ${{MAINPID}} --service {make_clip.UNIT}")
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
