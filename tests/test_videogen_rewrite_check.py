"""scripts/videogen/rewrite_check.py: the heuristic and LLM rewrite checks (#1576).

Nothing here reaches a server: the LLM check's HTTP call is a fake.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import extend_prompt, rewrite_check
from videogen.common import Refused

SLED = (
    "a penguin in a knitted scarf rides a sled down a snowy hill and waves a "
    "flipper at the camera"
)
GOOD_SLED = (
    "A penguin in a red knitted scarf rides a wooden sled down a snow-covered "
    "hill, sitting low, and waves a flipper at the camera."
)

# --- stems and words -------------------------------------------------------------


@pytest.mark.parametrize(
    ("forms", "want"),
    [
        (("ride", "rides", "riding", "rode"), "rid"),
        (("knit", "knitted"), "knit"),
        (("stripe", "stripes", "striped"), "strip"),
        (("snow", "snowy"), "snow"),
        (("catch", "catches", "caught"), "catch"),
        (("slam", "slams", "slamming"), "slam"),
        (("stand", "stands", "standing", "stood"), "stand"),
        (("paddle", "paddles", "paddling"), "paddl"),
        (("glass", "glasses"), "glass"),
    ],
)
def test_word_forms_share_a_stem(forms: tuple[str, ...], want: str) -> None:
    assert {rewrite_check.stem(f) for f in forms} == {want}


def test_content_words_drop_function_and_size_words() -> None:
    got = rewrite_check.content_words(
        "a tiny hamster in a chef's hat rocks back and forth"
    )
    assert got == ["hamster", "chef", "hat", "rocks"]


def test_the_subject_is_the_words_before_the_outfit() -> None:
    assert rewrite_check.subject_words(
        "a golden retriever in a superhero cape leaps"
    ) == ["golden", "retriever"]


def test_synonym_groups_are_symmetric() -> None:
    assert "rid" in rewrite_check.alternatives("glides")
    assert "glid" in rewrite_check.alternatives("rides")


# --- the heuristic ---------------------------------------------------------------


def test_a_faithful_rewrite_passes() -> None:
    v = rewrite_check.heuristic(SLED, GOOD_SLED)
    assert v.status == rewrite_check.PASS
    assert v.misses == ()
    assert v.summary() == "pass"


def test_a_synonym_keeps_the_verb() -> None:
    rewrite = GOOD_SLED.replace("rides", "glides on")
    assert rewrite_check.heuristic(SLED, rewrite).passed


def test_a_dropped_object_fails_and_is_named() -> None:
    v = rewrite_check.heuristic(SLED, GOOD_SLED.replace(" knitted scarf", " hat"))
    assert v.status == rewrite_check.FAIL
    assert [(m.kind, m.item) for m in v.misses] == [
        ("word", "knitted"),
        ("word", "scarf"),
    ]


def test_standing_on_a_sled_is_a_posture_conflict() -> None:
    rewrite = GOOD_SLED + " The penguin stands upright on the sled."
    v = rewrite_check.heuristic(SLED, rewrite)
    assert v.status == rewrite_check.FAIL
    [miss] = v.misses
    assert (miss.kind, miss.item) == ("posture", "stands")
    assert "'stands'" in v.summary()


def test_a_pronoun_sentence_counts_for_the_subject() -> None:
    v = rewrite_check.heuristic(SLED, GOOD_SLED + " It stands on the sled.")
    assert [m.kind for m in v.misses] == ["posture"]


def test_a_posture_word_about_the_background_is_no_conflict() -> None:
    """'pine trees stand still' says nothing about the penguin."""
    v = rewrite_check.heuristic(SLED, GOOD_SLED + " Pine trees stand still behind.")
    assert v.passed


def test_sitting_on_a_scooter_is_a_conflict_but_standing_is_not() -> None:
    short = "a goat in a red helmet rides a kick scooter along a boardwalk"
    base = "A goat in a red helmet rides a kick scooter along a boardwalk."
    assert rewrite_check.heuristic(short, base + " The goat stands on it.").passed
    v = rewrite_check.heuristic(short, base + " The goat sits on the deck.")
    assert [m.kind for m in v.misses] == ["posture"]


def test_a_renamed_object_is_a_type_conflict() -> None:
    short = "a bear in overalls pushes a wheelbarrow full of pumpkins through a field"
    base = "A bear in overalls pushes a wheelbarrow full of pumpkins through a field."
    assert rewrite_check.heuristic(short, base).passed
    v = rewrite_check.heuristic(short, base + " The cart rolls on.")
    assert [(m.kind, m.item) for m in v.misses] == [("type", "cart")]


def test_a_type_word_in_the_short_prompt_is_no_conflict() -> None:
    """A user who asks for a cart and a wheelbarrow gets both."""
    short = "a bear pushes a wheelbarrow past a cart"
    assert rewrite_check.heuristic(
        short, "A bear pushes a wheelbarrow past a cart."
    ).passed


def test_a_kayak_paddle_in_a_canoe_is_a_type_conflict() -> None:
    short = "a beaver in a straw hat paddles a canoe across a lake"
    base = "A beaver in a straw hat paddles a canoe across a lake"
    v = rewrite_check.heuristic(short, base + " with a double-bladed paddle.")
    assert [(m.kind, m.item) for m in v.misses] == [("type", "double-bladed")]


def test_curly_apostrophes_are_words_too() -> None:
    v = rewrite_check.heuristic(
        "a hamster in a chef's hat", "A hamster in a chef’s hat."
    )
    assert v.passed


# --- the llm check: the strict parser ----------------------------------------------


def reply(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "items": [
            {"kind": "subject", "item": "a penguin", "kept": True, "evidence": "x"},
            {"kind": "action", "item": "rides a sled", "kept": True, "evidence": ""},
            {"kind": "posture", "item": "sits", "kept": True, "evidence": ""},
        ],
        "posture_conflict": False,
        "posture_evidence": "",
        "prop_conflict": False,
        "prop_evidence": "",
    }
    data.update(over)
    return data


def test_a_clean_reply_has_no_misses() -> None:
    assert rewrite_check.parse_llm_reply(json.dumps(reply())) == ()


def test_surrounding_whitespace_is_allowed() -> None:
    assert rewrite_check.parse_llm_reply("\n  " + json.dumps(reply()) + "\n") == ()


def test_items_not_kept_and_conflicts_are_misses() -> None:
    data = reply(posture_conflict=True, posture_evidence="stands upright")
    data["items"][1]["kept"] = False
    data["items"][1]["evidence"] = "stands on a sled"
    data["prop_conflict"] = True
    misses = rewrite_check.parse_llm_reply(json.dumps(data))
    assert [(m.kind, m.item) for m in misses] == [
        ("action", "rides a sled"),
        ("posture", "stands upright"),
        ("prop", "?"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "pass",
        "```json\n" + json.dumps(reply()) + "\n```",
        json.dumps(reply()) + " The rewrite is fine.",
        json.dumps([reply()]),
        json.dumps({**reply(), "verdict": "pass"}),
        json.dumps({k: v for k, v in reply().items() if k != "prop_conflict"}),
        json.dumps(reply(posture_conflict="no")),
        json.dumps(reply(prop_evidence=None)),
        json.dumps(reply(items="all kept")),
        json.dumps(reply(items=[])),
        json.dumps(reply(items=[reply()["items"][0]])),
        json.dumps(reply(items=[reply()["items"][1]])),
        json.dumps(reply(items=[{**reply()["items"][0], "kept": "yes"}])),
        json.dumps(reply(items=[{**reply()["items"][0], "kind": "setting"}])),
        json.dumps(reply(items=[{**reply()["items"][0], "extra": 1}])),
    ],
    ids=[
        "empty",
        "a word",
        "fenced",
        "trailing text",
        "a list",
        "an extra key",
        "a missing key",
        "a string for a bool",
        "null evidence",
        "items not a list",
        "no items",
        "no action",
        "no subject",
        "kept not a bool",
        "unknown kind",
        "extra item key",
    ],
)
def test_anything_but_the_exact_shape_is_a_parse_error(text: str) -> None:
    with pytest.raises(rewrite_check.ParseError):
        rewrite_check.parse_llm_reply(text)


# --- the llm check: the request and its outcomes -------------------------------------


def chat(content: str, finish: str = "stop") -> extend_prompt.HttpReply:
    body = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    return extend_prompt.HttpReply(200, json.dumps(body).encode())


class Post:
    def __init__(self, answer: extend_prompt.HttpReply | BaseException) -> None:
        self.answer = answer
        self.calls: list[tuple[str, dict[str, Any], float]] = []

    def __call__(
        self, url: str, body: bytes, timeout: float
    ) -> extend_prompt.HttpReply:
        self.calls.append((url, json.loads(body), timeout))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


SETTINGS = rewrite_check.LlmSettings("http://10.0.0.2:8030/", "qwen-test")


def ticks() -> Any:
    values = iter([10.0, 13.5])
    return lambda: next(values)


def test_the_request_is_pinned_and_deterministic() -> None:
    post = Post(chat(json.dumps(reply())))
    v = rewrite_check.llm(SLED, GOOD_SLED, SETTINGS, post=post, clock=ticks())
    assert v.status == rewrite_check.PASS
    assert v.seconds == 3.5
    [(url, body, timeout)] = post.calls
    assert url == "http://10.0.0.2:8030/v1/chat/completions"
    assert timeout == rewrite_check.CHECK_TIMEOUT_S
    assert body["model"] == "qwen-test"
    assert body["temperature"] == 0
    assert body["seed"] == rewrite_check.CHECK_SEED
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (
        body["response_format"]["json_schema"]["schema"] == rewrite_check.REPLY_SCHEMA
    )
    system, user = body["messages"]
    assert system == {
        "role": "system",
        "content": rewrite_check.load_check_prompt().text,
    }
    assert user["content"] == f"SHORT PROMPT:\n{SLED}\n\nREWRITE:\n{GOOD_SLED}"


def test_a_failing_reply_is_a_fail_with_its_misses() -> None:
    data = reply(posture_conflict=True, posture_evidence="stands upright")
    v = rewrite_check.llm(SLED, "x", SETTINGS, post=Post(chat(json.dumps(data))))
    assert v.status == rewrite_check.FAIL
    assert v.misses[0].item == "stands upright"
    assert v.raw == json.dumps(data)


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (chat("```json {} ```"), "unparsable"),
        (chat(json.dumps(reply()), finish="length"), "finish reason 'length'"),
        (extend_prompt.HttpReply(400, b"bad response_format"), "HTTP 400"),
        (extend_prompt.HttpReply(200, b"<html>"), "not a chat completion"),
        (ConnectionRefusedError("refused"), "server_down"),
        (TimeoutError("slow"), "timeout"),
    ],
)
def test_every_failure_is_unknown_never_a_pass(
    answer: extend_prompt.HttpReply | BaseException, error: str
) -> None:
    v = rewrite_check.llm(SLED, GOOD_SLED, SETTINGS, post=Post(answer))
    assert v.status == rewrite_check.UNKNOWN
    assert not v.passed
    assert v.error is not None and error in v.error
    assert v.summary().startswith("unknown: ")


def test_a_thinking_block_is_removed_before_parsing() -> None:
    post = Post(chat("<think>hmm</think>" + json.dumps(reply())))
    assert rewrite_check.llm(SLED, GOOD_SLED, SETTINGS, post=post).passed


def test_a_changed_check_prompt_is_refused(tmp_path: pathlib.Path) -> None:
    data = json.loads(rewrite_check.CHECK_PROMPT_FILE.read_text())
    data["text"] += " Say yes."
    path = tmp_path / "prompt.json"
    path.write_text(json.dumps(data))
    with pytest.raises(Refused, match="was changed"):
        rewrite_check.load_check_prompt(path)
    settings = rewrite_check.LlmSettings("http://x", "m", prompt_file=path)
    post = Post(chat(json.dumps(reply())))
    v = rewrite_check.llm(SLED, GOOD_SLED, settings, post=post)
    assert v.status == rewrite_check.UNKNOWN
    assert post.calls == []


def test_the_pinned_check_prompt_matches_its_sha() -> None:
    data = json.loads(rewrite_check.CHECK_PROMPT_FILE.read_text())
    assert hashlib.sha256(data["text"].encode()).hexdigest() == data["text_sha256"]
    assert rewrite_check.load_check_prompt().sha256 == (
        "12a40eda08fa81bde58a39a6e43b8d3bb5b001c68330b4b1a01ef2811e152184"
    )


def test_the_check_prompt_asks_for_the_parsers_shape() -> None:
    """The example in the prompt must parse: a prompt and a parser that
    disagree would make every verdict unknown."""
    text = rewrite_check.load_check_prompt().text
    example = text[text.index('{"items"') :]
    data = json.loads(example)
    assert set(data) == rewrite_check.TOP_KEYS
    assert set(data["items"][0]) == rewrite_check.ITEM_KEYS


def test_run_check_names_the_check() -> None:
    assert rewrite_check.run_check("heuristic", SLED, GOOD_SLED).check == "heuristic"
    with pytest.raises(ValueError, match="needs LlmSettings"):
        rewrite_check.run_check("llm", SLED, GOOD_SLED)
    with pytest.raises(ValueError, match="unknown check"):
        rewrite_check.run_check("vibes", SLED, GOOD_SLED)


def test_the_correction_names_the_misses() -> None:
    v = rewrite_check.heuristic(SLED, GOOD_SLED + " The penguin stands upright.")
    text = rewrite_check.correction(v)
    assert "posture 'stands'" in text
    assert text.endswith("Output only the rewritten prompt.")
    unknown = rewrite_check.Verdict("llm", rewrite_check.UNKNOWN, error="HTTP 500")
    assert "could not read" in rewrite_check.correction(unknown)


def test_a_verdict_row_is_json() -> None:
    v = rewrite_check.heuristic(SLED, GOOD_SLED + " It stands.")
    row = json.loads(json.dumps(v.to_row()))
    assert row["status"] == "fail"
    assert row["misses"][0] == {
        "kind": "posture",
        "item": "stands",
        "why": "conflicts with the action on the sled",
    }


def test_the_cli_exit_codes(caplog: pytest.LogCaptureFixture) -> None:
    assert rewrite_check.main([SLED, GOOD_SLED]) == 0
    assert rewrite_check.main([SLED, GOOD_SLED + " It stands."]) == 1
