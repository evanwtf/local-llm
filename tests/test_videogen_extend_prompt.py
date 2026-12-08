"""scripts/videogen/extend_prompt.py: one short prompt, one Wan2.2-style rewrite (#1562).

Nothing here reaches a server: the fake is at the HTTP boundary (`Deps.post`),
so the request body, the reply parsing and the log line are the real code.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import sys
import urllib.error
import urllib.request
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import extend_prompt, generate
from videogen.common import Refused

SERVER = "http://127.0.0.1:9000"
MODEL = "some/instruct-model"
SHORT = "a corgi in sunglasses surfs a wave at sunset"
REWRITE = (
    "Sunset, warm colors, wide shot. A corgi in black sunglasses stands on a "
    "red surfboard and rides the face of a rolling wave."
)
UPSTREAM = "1ea34ff48f87168174e12956e200b1d908b1c5ff"


def completion(
    content: str | None = REWRITE,
    finish: str = "stop",
    usage: dict[str, Any] | None = None,
) -> bytes:
    return json.dumps(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish,
                }
            ],
            "usage": usage
            if usage is not None
            else {"prompt_tokens": 1234, "completion_tokens": 56},
        }
    ).encode()


class Fake:
    """The HTTP boundary, the clock, the time and the seed."""

    def __init__(
        self,
        reply: extend_prompt.HttpReply | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.reply = reply or extend_prompt.HttpReply(200, completion())
        self.error = error
        self.posts: list[tuple[str, dict[str, Any], float]] = []
        self.ticks = iter([10.0, 14.25])

    def post(self, url: str, body: bytes, timeout: float) -> extend_prompt.HttpReply:
        self.posts.append((url, json.loads(body), timeout))
        if self.error is not None:
            raise self.error
        return self.reply

    def deps(self) -> extend_prompt.Deps:
        return extend_prompt.Deps(
            post=self.post,
            now=lambda: generate.ny_now().replace(
                year=2026, month=11, day=28, hour=17, minute=1, second=2
            ),
            clock=lambda: next(self.ticks),
            seed=lambda: 777,
        )


def run(tmp_path: pathlib.Path, fake: Fake, **kw: Any) -> extend_prompt.Rewrite:
    kw.setdefault("log", tmp_path / "rewrites.jsonl")
    return extend_prompt.extend(
        kw.pop("prompt", SHORT), server=SERVER, model=MODEL, deps=fake.deps(), **kw
    )


def rows(tmp_path: pathlib.Path) -> list[dict[str, Any]]:
    text = (tmp_path / "rewrites.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


# --- the system prompt -------------------------------------------------------


def test_the_system_prompt_is_wans_t2v_english_prompt_at_a_pinned_commit() -> None:
    data = json.loads(extend_prompt.SYSTEM_PROMPT_FILE.read_text())
    assert data["commit"] == UPSTREAM
    assert data["symbol"] == "T2V_A14B_EN_SYS_PROMPT"
    assert data["license"] == "Apache-2.0"
    assert UPSTREAM in data["source"] and data["source"].startswith(
        "https://github.com/Wan-Video/Wan2.2/blob/"
    )
    assert "Copyright" in data["copyright"]
    # A known absolute, so a different upstream text cannot pass by
    # agreeing with its own recorded hash.
    assert data["text_sha256"] == (
        "9cc4646b4c6d2ce4c33c139a5050acceb99dc47729f0d23cc79a2e3ea910dd28"
    )
    assert hashlib.sha256(data["text"].encode()).hexdigest() == data["text_sha256"]
    # The upstream text asks for English output, 60-200 words.
    assert "输出必须是英文" in data["text"]
    assert "60-200" in data["text"]


def test_a_changed_system_prompt_is_refused(tmp_path) -> None:
    data = json.loads(extend_prompt.SYSTEM_PROMPT_FILE.read_text())
    data["text"] += " edited"
    path = tmp_path / "sys.json"
    path.write_text(json.dumps(data))
    fake = Fake()
    result = run(tmp_path, fake, system_file=path)
    assert result.outcome == extend_prompt.REFUSED
    assert result.exit_code == 2
    assert fake.posts == []


# --- the request -------------------------------------------------------------


def test_the_request_is_upstreams_messages_with_thinking_off(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, timeout=60.0)
    assert result.outcome == extend_prompt.OK
    [(url, body, timeout)] = fake.posts
    assert url == SERVER + "/v1/chat/completions"
    assert timeout == 60.0
    system = extend_prompt.load_system_prompt().text
    assert body == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": SHORT},
        ],
        "max_tokens": 512,
        "seed": 777,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    # Upstream sets no temperature; the server's default applies.
    assert "temperature" not in body


def test_the_thinking_switch_can_be_left_out(tmp_path) -> None:
    fake = Fake()
    run(tmp_path, fake, thinking_switch=False, seed=5)
    body = fake.posts[0][1]
    assert "chat_template_kwargs" not in body
    assert body["seed"] == 5
    assert rows(tmp_path)[0]["thinking_switch"] is False


def test_a_rewrite_is_returned_and_logged(tmp_path) -> None:
    result = run(tmp_path, Fake())
    assert result.text == REWRITE
    assert result.exit_code == 0
    assert result.seconds == 4.25
    [row] = rows(tmp_path)
    assert row == {
        "time": "2026-11-28T17:01:02-0500",
        "original": SHORT,
        "rewrite": REWRITE,
        "model": MODEL,
        "server": SERVER,
        "seed": 777,
        "max_tokens": 512,
        "thinking_switch": True,
        "correction": None,
        "system_prompt_variant": "v1",
        "system_prompt_sha256": extend_prompt.load_system_prompt().sha256,
        "upstream_commit": UPSTREAM,
        "seconds": 4.25,
        "prompt_tokens": 1234,
        "completion_tokens": 56,
        "finish_reason": "stop",
        "outcome": "ok",
        "error": None,
    }


def test_missing_usage_logs_null_tokens(tmp_path) -> None:
    reply = extend_prompt.HttpReply(200, completion(usage={}))
    result = run(tmp_path, Fake(reply=reply))
    assert result.outcome == extend_prompt.OK
    assert result.prompt_tokens is None and result.completion_tokens is None


# --- thinking ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "want"),
    [
        (f"<think>\nthe user wants a corgi\n</think>\n\n{REWRITE}", REWRITE),
        (f"<think></think>{REWRITE}", REWRITE),
        # The template opened the block, so only the close comes back.
        (f"plan: add light\n</think>\n{REWRITE}\n", REWRITE),
        (f"  {REWRITE}  ", REWRITE),
    ],
)
def test_a_think_block_is_removed(tmp_path, content, want) -> None:
    reply = extend_prompt.HttpReply(200, completion(content))
    result = run(tmp_path, Fake(reply=reply))
    assert result.outcome == extend_prompt.OK
    assert result.text == want
    assert rows(tmp_path)[0]["rewrite"] == want


@pytest.mark.parametrize(
    "content", ["", "   ", None, "<think>still thinking", "<think>x</think>  "]
)
def test_an_empty_reply_is_empty(tmp_path, content) -> None:
    reply = extend_prompt.HttpReply(200, completion(content))
    result = run(tmp_path, Fake(reply=reply))
    assert result.outcome == extend_prompt.EMPTY
    assert result.text is None
    assert result.exit_code == 1


def test_a_reply_cut_at_the_token_limit_is_truncated(tmp_path) -> None:
    reply = extend_prompt.HttpReply(200, completion(REWRITE[:40], finish="length"))
    result = run(tmp_path, Fake(reply=reply))
    assert result.outcome == extend_prompt.TRUNCATED
    assert result.text is None
    row = rows(tmp_path)[0]
    assert row["rewrite"] == REWRITE[:40].strip()  # kept in the log, for a look
    assert row["finish_reason"] == "length"


# --- errors ------------------------------------------------------------------


def test_a_failure_is_an_error_line_by_default(tmp_path, caplog) -> None:
    """The CLI's behavior: a failed rewrite is an ERROR."""
    err = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    with caplog.at_level("INFO", logger=extend_prompt.logger.name):
        run(tmp_path, Fake(error=err))
    assert [r.levelname for r in caplog.records if "server_down" in r.getMessage()] == [
        "ERROR"
    ]


def test_a_caller_can_log_a_failure_quieter(tmp_path, caplog) -> None:
    """make_clip falls back on its own and passes a quieter level (#1566)."""
    err = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    with caplog.at_level("INFO", logger=extend_prompt.logger.name):
        run(tmp_path, Fake(error=err), failure_level=logging.INFO)
    levels = [r.levelname for r in caplog.records if "server_down" in r.getMessage()]
    assert levels == ["INFO"]


def test_a_server_that_is_down_is_server_down(tmp_path) -> None:
    err = urllib.error.URLError(ConnectionRefusedError(111, "refused"))
    result = run(tmp_path, Fake(error=err))
    assert result.outcome == extend_prompt.SERVER_DOWN
    assert result.exit_code == 1
    assert "URLError" in (result.error or "")
    assert rows(tmp_path)[0]["outcome"] == "server_down"


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out"))],
)
def test_a_timeout_is_a_timeout(tmp_path, error) -> None:
    result = run(tmp_path, Fake(error=error), timeout=9.0)
    assert result.outcome == extend_prompt.TIMEOUT
    assert "9 s" in (result.error or "")
    assert rows(tmp_path)[0]["seconds"] == 4.25


def test_an_http_error_fails_with_its_body(tmp_path) -> None:
    reply = extend_prompt.HttpReply(400, b'{"error": "unknown field"}')
    result = run(tmp_path, Fake(reply=reply))
    assert result.outcome == extend_prompt.FAILED
    assert result.error == 'HTTP 400: {"error": "unknown field"}'


@pytest.mark.parametrize(
    "body",
    [b"not json", b"[]", b'{"choices": []}', b'{"choices": [{"message": 3}]}'],
)
def test_a_reply_that_is_not_a_completion_fails(tmp_path, body) -> None:
    result = run(tmp_path, Fake(reply=extend_prompt.HttpReply(200, body)))
    assert result.outcome == extend_prompt.FAILED
    assert "not a chat completion" in (result.error or "")


def test_an_empty_prompt_is_refused_before_any_request(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, prompt="   ")
    assert result.outcome == extend_prompt.REFUSED
    assert fake.posts == []
    assert rows(tmp_path)[0]["outcome"] == "refused"


def test_a_log_inside_a_git_work_tree_is_refused(tmp_path) -> None:
    fake = Fake()
    log = ROOT / "extend-prompt-test-must-not-exist.jsonl"
    result = run(tmp_path, fake, log=log)
    assert result.outcome == extend_prompt.REFUSED
    assert not log.exists()
    assert fake.posts == []


def test_urllib_post_returns_an_http_error_as_a_reply(monkeypatch) -> None:
    import email.message
    import io

    def fail(*a: Any, **kw: Any) -> Any:
        raise urllib.error.HTTPError(
            SERVER,
            500,
            "boom",
            email.message.Message(),
            io.BytesIO(b"server error"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    reply = extend_prompt.urllib_post(SERVER + "/x", b"{}", 1.0)
    assert reply == extend_prompt.HttpReply(500, b"server error")


def test_the_cli_passes_its_flags(monkeypatch, tmp_path) -> None:
    got: dict[str, Any] = {}

    def fake_extend(prompt: str, **kw: Any) -> extend_prompt.Rewrite:
        got.update(kw, prompt=prompt)
        return extend_prompt.Rewrite(
            "ok", prompt, REWRITE, 3, 1.0, None, None, "stop", None
        )

    monkeypatch.setattr(extend_prompt, "extend", fake_extend)
    rc = extend_prompt.main(
        [
            SHORT,
            "--server",
            SERVER,
            "--model",
            MODEL,
            "--seed",
            "3",
            "--log",
            str(tmp_path / "l.jsonl"),
            "--no-thinking-switch",
        ]
    )
    assert rc == 0
    assert got["prompt"] == SHORT
    assert got["seed"] == 3
    assert got["thinking_switch"] is False
    assert got["log"] == tmp_path / "l.jsonl"


# --- review fixes (#1562) ----------------------------------------------------


@pytest.mark.parametrize("finish", [None, "abort", "content_filter", "tool_calls"])
def test_only_finish_reason_stop_is_a_rewrite(tmp_path, finish) -> None:
    body = json.loads(completion())
    body["choices"][0]["finish_reason"] = finish
    reply = extend_prompt.HttpReply(200, json.dumps(body).encode())
    result = run(tmp_path, Fake(reply=reply))
    assert result.outcome == extend_prompt.FAILED
    assert result.text is None
    assert rows(tmp_path)[0]["rewrite"] == REWRITE  # kept in the log, for a look


def test_a_lone_surrogate_prompt_is_refused_and_logged(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, prompt="a corgi \ud800")
    assert result.outcome == extend_prompt.REFUSED
    assert fake.posts == []
    assert rows(tmp_path)[0]["original"] == "a corgi \\ud800"


def test_a_lone_surrogate_in_the_reply_fails_and_is_logged(tmp_path) -> None:
    # JSON may carry a lone surrogate as an escape; json.loads accepts it.
    body = completion("A corgi \ud800 surfs.")
    assert b"\\ud800" in body
    result = run(tmp_path, Fake(reply=extend_prompt.HttpReply(200, body)))
    assert result.outcome == extend_prompt.FAILED
    assert "UTF-8" in (result.error or "")
    assert rows(tmp_path)[0]["rewrite"] == "A corgi \\ud800 surfs."


def test_the_license_text_ships_beside_the_system_prompt() -> None:
    data = json.loads(extend_prompt.SYSTEM_PROMPT_FILE.read_text())
    license_file = extend_prompt.SYSTEM_PROMPT_FILE.parent / data["license_file"]
    text = license_file.read_text()
    assert "Apache License" in text and "Version 2.0, January 2004" in text
    assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in text


def test_the_note_says_upstream_defaults_to_zh_and_this_uses_en() -> None:
    data = json.loads(extend_prompt.SYSTEM_PROMPT_FILE.read_text())
    assert (
        "zh" in data["why_this_one"] and "en prompt on purpose" in data["why_this_one"]
    )


# --- system prompt variants (#1567) ------------------------------------------

V2_SHA = "e36fdd6c8a2da20a2928fd65bb7b515ff767f74541ec7c9f6ae53bcf82a64e57"
V2_RULE = (
    "11. Keep every character, object and action from the user's input. Do not "
    "add a prop, vehicle, material or style that changes how the action looks, "
    "and describe the user's own objects as given. Add detail to the scene, "
    "light, camera and motion instead."
)
EXAMPLES = "生成的 prompt 示例："
RULE_10_START = "10. 如果用户输入存在性别多元化"


def test_the_variants_are_v1_and_v2_and_the_default_is_v1() -> None:
    assert extend_prompt.DEFAULT_SYSTEM == "v1"
    assert list(extend_prompt.SYSTEM_PROMPTS) == ["v1", "v2"]
    assert extend_prompt.SYSTEM_PROMPTS["v1"] == extend_prompt.SYSTEM_PROMPT_FILE
    assert extend_prompt.variant_file("v2").name == "wan22-t2v-en-system-prompt-v2.json"


def test_v2_is_upstream_with_rule_11_inserted_before_the_examples() -> None:
    v1 = extend_prompt.load_system_prompt()
    v2 = extend_prompt.load_variant("v2")
    # Known absolutes: neither text passes by agreeing with its own hash.
    assert v2.sha256 == V2_SHA
    assert v2.text == v1.text.replace(EXAMPLES, V2_RULE + "\n" + EXAMPLES, 1)
    # A pure insertion: every upstream line is still there, in order.
    v2_lines = v2.text.split("\n")
    assert [line for line in v2_lines if line != V2_RULE] == v1.text.split("\n")
    # Rule 11 sits between rule 10 and the examples header, like rules 1-10.
    i = v2_lines.index(V2_RULE)
    assert v2_lines[i - 1].startswith(RULE_10_START)
    assert v2_lines[i + 1] == EXAMPLES
    assert v2.commit == v1.commit == UPSTREAM
    data = json.loads(extend_prompt.variant_file("v2").read_text())
    assert data["departs_from_upstream"] is True
    assert 1567 in data["issues"]
    assert data["inserted_rule"] == V2_RULE
    assert data["insert_before"] == EXAMPLES
    assert "appended_rule" not in data
    assert data["base_sha256"] == v1.sha256
    assert "NOT upstream" in data["note"]
    assert data["license_file"] == "LICENSE-wan22-apache-2.0.txt"


def v2_copy(tmp_path: pathlib.Path, edit: Any, base_edit: Any = None) -> pathlib.Path:
    """A copy of the v2 file and its base in tmp_path, after `edit`, with
    each text's sha recomputed so only the insertion check can refuse."""
    base = json.loads(extend_prompt.SYSTEM_PROMPT_FILE.read_text())
    if base_edit is not None:
        base_edit(base)
        base["text_sha256"] = hashlib.sha256(base["text"].encode()).hexdigest()
    data = json.loads(extend_prompt.variant_file("v2").read_text())
    (tmp_path / data["base_file"]).write_text(json.dumps(base, ensure_ascii=False))
    edit(data)
    data["text_sha256"] = hashlib.sha256(data["text"].encode()).hexdigest()
    path = tmp_path / "v2.json"
    path.write_text(json.dumps(data, ensure_ascii=False))
    return path


def edit_upstream_line(data: dict[str, Any]) -> None:
    data["text"] = data["text"].replace("电影导演", "导演", 1)


def edit_base(base: dict[str, Any]) -> None:
    base["text"] = base["text"].replace("电影导演", "导演", 1)


def edit_rule_key(data: dict[str, Any]) -> None:
    data["inserted_rule"] = data["inserted_rule"].replace("motion", "sound")


def drop_rule_key(data: dict[str, Any]) -> None:
    del data["inserted_rule"]


def move_rule_to_the_end(data: dict[str, Any]) -> None:
    rule = data["inserted_rule"] + "\n"
    data["text"] = data["text"].replace(rule, "", 1) + rule


@pytest.mark.parametrize(
    ("edit", "base_edit", "match"),
    [
        # An upstream line edited in v2, with a recomputed sha.
        (edit_upstream_line, None, "the text is not the base text"),
        # The base file edited, with its own sha recomputed.
        (lambda d: None, edit_base, "base_sha256 is"),
        # inserted_rule disagrees with the text.
        (edit_rule_key, None, "the text and inserted_rule disagree"),
        # A v2 file must name its rule.
        (drop_rule_key, None, "holds no inserted_rule"),
        # The rule somewhere else than before the examples.
        (move_rule_to_the_end, None, "the text is not the base text"),
    ],
)
def test_a_v2_that_is_not_a_pure_insertion_is_refused(
    tmp_path, edit, base_edit, match
) -> None:
    path = v2_copy(tmp_path, edit, base_edit)
    with pytest.raises(Refused, match=match):
        extend_prompt.load_system_prompt(path)


def test_the_unedited_v2_copy_loads(tmp_path) -> None:
    """The control for the refusals above: the copy itself is good."""
    path = v2_copy(tmp_path, lambda d: None)
    assert extend_prompt.load_system_prompt(path).sha256 == V2_SHA


def test_an_unknown_variant_is_refused_before_any_request(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, system_variant="v3")
    assert result.outcome == extend_prompt.REFUSED
    assert result.exit_code == 2
    assert "v3" in (result.error or "")
    assert fake.posts == []
    assert rows(tmp_path)[0]["system_prompt_variant"] == "v3"


def test_v2_sends_the_v2_text_and_logs_its_variant_and_sha(tmp_path) -> None:
    fake = Fake()
    result = run(tmp_path, fake, system_variant="v2")
    assert result.outcome == extend_prompt.OK
    body = fake.posts[0][1]
    assert V2_RULE + "\n" + EXAMPLES in body["messages"][0]["content"]
    [row] = rows(tmp_path)
    assert row["system_prompt_variant"] == "v2"
    assert row["system_prompt_sha256"] == V2_SHA
    assert row["upstream_commit"] == UPSTREAM


def test_the_cli_takes_a_system_variant(tmp_path, monkeypatch) -> None:
    seen: dict[str, Any] = {}

    def fake_extend(prompt: str, **kw: Any) -> extend_prompt.Rewrite:
        seen.update(kw)
        return extend_prompt.Rewrite(
            "ok", prompt, "x", 1, 1.0, None, None, "stop", None
        )

    monkeypatch.setattr(extend_prompt, "extend", fake_extend)
    argv = ["--server", SERVER, "--model", MODEL, "--log", str(tmp_path / "l")]
    assert extend_prompt.main([*argv, "--system", "v2", SHORT]) == 0
    assert seen["system_variant"] == "v2"
    assert extend_prompt.main([*argv, SHORT]) == 0
    assert seen["system_variant"] == "v1"
    with pytest.raises(SystemExit):
        extend_prompt.main([*argv, "--system", "v3", SHORT])


# --- the rewrite check's retry (#1576) ----------------------------------------


def test_followup_turns_go_after_the_prompt_and_the_correction_is_logged(
    tmp_path,
) -> None:
    fake = Fake()
    followup = [
        {"role": "assistant", "content": "The penguin stands on a sled."},
        {"role": "user", "content": "Keep the ride: it sits."},
    ]
    result = run(tmp_path, fake, followup=followup)
    assert result.outcome == extend_prompt.OK
    messages = fake.posts[0][1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1] == {"role": "user", "content": SHORT}
    assert messages[2:] == followup
    assert rows(tmp_path)[0]["correction"] == "Keep the ride: it sits."
