"""Check an LLM rewrite against the user's short prompt (#1576).

    rewrite_check.py --check heuristic "SHORT PROMPT" "REWRITE"
    rewrite_check.py --check llm --server http://10.0.0.2:8030 "SHORT PROMPT" "REWRITE"

The rewrite LLM sometimes changes the action of a short prompt: "a penguin
... rides a sled" becomes "The penguin stands upright on a wooden sled", and
FastWan draws a standing penguin. An instruction in the system prompt did
not stop it (#1567). This module checks the rewrite's output instead. Two
checks, one verdict shape:

**heuristic** (no LLM, about a millisecond):
- *Words.* Each content word of the short prompt (subject, outfit, object,
  action verb, setting) must be in the rewrite, as itself or as a close
  synonym. Words are compared as crude stems (`stem`), so "rides", "riding"
  and "ride" agree. `SYNONYMS` lists the paraphrases that keep the same
  thing in a clip; each group says why. Function words (`STOPWORDS`) and
  size words (`SOFT`) are not required.
- *Posture.* `POSTURE_CONFLICTS` maps an object of the short prompt to the
  posture words that conflict with the action on it: "stands" on a sled, a
  canoe or a rocking chair; "sits" on a scooter or a surfboard. A conflict
  counts only in a sentence that names the subject or starts with a pronoun,
  so "pine trees stand still" is no conflict.
- *Object type.* `TYPE_CONFLICTS` maps an object to the words that make it
  another type or change how the action on it looks: a "cart" for a
  wheelbarrow, a "double-bladed" (kayak) paddle in a canoe, a "spatula" for
  a pancake flip in a pan.

These lists were written after the 78 stored rewrites were read and labeled
(benchmarks/videogen/rewrite-check-labels-v1.json), so the heuristic's
score on those rewrites is an optimistic, in-sample bound.

**llm**: one call to the rewrite server, with the pinned system prompt in
`benchmarks/videogen/rewrite-check-prompt-v1.json` (checked against its
sha256, like the rewrite system prompts). The LLM lists the short prompt's
subjects, outfits, objects, actions and the posture the action needs, says
for each whether the rewrite keeps it, and answers two questions: a posture
conflict and a prop conflict. Temperature 0, a fixed seed, thinking off, and
a JSON schema in `response_format`. The reply is parsed strictly
(`parse_llm_reply`): anything but the exact JSON shape, or a list with no
subject or no action, is `unknown`, never a pass. So is a request that
fails.
make_clip does not offer this check: on the 78 labeled rewrites it found
1 of 11 failures, because it reads the needed posture from the rewrite.

Every check returns a `Verdict`: `pass`, `fail` or `unknown`, the items that
missed and why, and the seconds it took.

Exit codes for the CLI: 0 pass, 1 fail, 3 unknown, 2 refused (a changed
check prompt).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.client
import json
import logging
import pathlib
import re
import sys
import time
from collections.abc import Callable, Mapping
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import extend_prompt
from videogen.common import BENCH_DIR, Refused

import logs

logger = logging.getLogger(__name__)

HEURISTIC, LLM, OFF = "heuristic", "llm", "off"
CHECKS = (OFF, HEURISTIC, LLM)
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

#: The LLM check's system prompt, pinned by sha256.
CHECK_PROMPT_FILE = BENCH_DIR / "rewrite-check-prompt-v1.json"
#: The LLM check's request. Temperature 0 and a fixed seed, so the same
#: pair gets the same answer. 1024 tokens hold about 15 items with quotes.
CHECK_SEED = 0
CHECK_MAX_TOKENS = 1024
#: Seconds for one check. A rewrite takes 1.5-4.5 s on the same server.
CHECK_TIMEOUT_S = 60.0
#: The reply text a verdict keeps, at most.
RAW_CHARS = 4000

# --- words ---------------------------------------------------------------

#: Words that carry no subject, object or action. "back", "forth", "out" and
#: "over" sit inside verb phrases ("rocks back and forth", "storms out",
#: "leaps over"); the verb is checked, not the particle.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "in",
        "on",
        "at",
        "to",
        "into",
        "onto",
        "with",
        "without",
        "its",
        "his",
        "her",
        "their",
        "it",
        "he",
        "she",
        "they",
        "them",
        "while",
        "as",
        "by",
        "for",
        "from",
        "is",
        "are",
        "was",
        "be",
        "down",
        "up",
        "over",
        "under",
        "across",
        "along",
        "through",
        "against",
        "out",
        "back",
        "forth",
        "full",
        "s",
    ]
)
#: Size words: a rewrite that says "small" for "tiny" keeps the clip.
SOFT = frozenset(["tiny", "small", "little", "big", "large"])
#: Irregular forms that the suffix rules miss.
IRREGULAR = {
    "leapt": "leap",
    "stood": "stand",
    "sat": "sit",
    "rode": "ride",
    "caught": "catch",
    "lay": "lie",
    "lying": "lie",
    "lies": "lie",
    "glasses": "glass",
    "jaws": "jaw",
}

#: Groups of words that keep the same thing in a clip. Each group is one
#: meaning; any word of a group stands for any other.
SYNONYMS: tuple[tuple[str, ...], ...] = (
    # Riding a vehicle: the rewrite says how it moves.
    ("ride", "glide", "slide", "scoot", "coast"),
    ("surf", "carve"),
    ("paddle", "stroke"),
    ("push", "propel", "shove"),
    # Typing: the strokes on the keys are the action.
    ("type", "tap", "strike", "press", "peck", "keystroke"),
    ("rock", "sway", "swing"),
    ("pedal", "cycle"),
    ("climb", "ascend", "clamber", "scale"),
    ("leap", "jump", "spring", "vault", "bound"),
    ("catch", "snatch", "grab", "clamp", "clasp", "snap", "seize"),
    ("slam", "bang"),
    ("shut", "close", "closed"),
    # Storming out of a room: a fast, angry exit.
    ("storm", "stride", "stomp", "march", "exit", "leave"),
    ("flip", "toss"),
    ("cheer", "celebrate", "applaud"),
    ("lean", "prop", "rest"),
    ("mouth", "jaw"),
    ("camera", "lens", "viewer"),
    ("hill", "slope"),
    ("glass", "spectacles"),
    ("sweater", "jumper", "pullover"),
    ("frisbee", "disc"),
    ("rug", "carpet"),
    ("misty", "mist", "fog", "foggy", "haze", "hazy"),
    ("boardwalk", "promenade", "pier"),
    ("seaside", "sea", "ocean", "shore", "beach", "coast"),
    ("nightclub", "club", "venue"),
    ("vinyl", "record"),
    ("sunny", "sun", "sunlight", "sunlit", "sunshine"),
    ("sunset", "dusk"),
    ("meeting", "conference"),
    ("room", "office"),
    ("lane", "road", "path"),
    ("snowy", "snow"),
    ("pan", "skillet"),
    ("farm", "farmland"),
)

#: Objects whose action needs a posture, and the words that conflict with
#: it. Riding a sled, paddling a canoe, rocking in a chair and pedaling a
#: bicycle need sitting; riding a scooter or a board needs standing; a
#: climb or a leap is neither sitting nor lying.
_SIT_CONFLICT = ("stand", "standing", "stands", "stood")
_STAND_CONFLICT = ("sit", "sits", "sitting", "seated", "kneel", "kneels", "lie")
POSTURE_CONFLICTS: dict[str, tuple[str, ...]] = {
    "sled": _SIT_CONFLICT,
    "toboggan": _SIT_CONFLICT,
    "canoe": _SIT_CONFLICT,
    "kayak": _SIT_CONFLICT,
    "rowboat": _SIT_CONFLICT,
    "chair": _SIT_CONFLICT,
    "bicycle": _SIT_CONFLICT,
    "bike": _SIT_CONFLICT,
    "swing": _SIT_CONFLICT,
    "scooter": _STAND_CONFLICT,
    "skateboard": _STAND_CONFLICT,
    "surfboard": _STAND_CONFLICT,
    "snowboard": _STAND_CONFLICT,
    "ladder": ("sit", "sits", "sitting", "seated", "lie"),
}

#: Objects, and the words that make them another type or change how the
#: action on them looks. Phrases match as written, in lower case.
TYPE_CONFLICTS: dict[str, tuple[str, ...]] = {
    "wheelbarrow": ("cart", "trolley", "wagon"),
    "canoe": ("kayak", "double-bladed", "double bladed", "oar", "oars"),
    "sled": ("snowboard", "ski", "skis"),
    "scooter": ("moped", "motor", "motorcycle", "vespa", "seat"),
    "bicycle": ("tricycle", "unicycle", "motorcycle", "motorbike"),
    "surfboard": ("boat", "raft", "jet ski"),
    "typewriter": ("laptop", "computer", "keyboard"),
    "laptop": ("typewriter",),
    "ladder": ("stairs", "staircase"),
    "pan": ("spatula", "griddle"),
    "vacuum": ("broom", "mop"),
    "frisbee": ("ball",),
}

WORD = re.compile(r"[a-z]+")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
PRONOUNS = frozenset(["it", "he", "she", "they", "its", "his", "her", "their"])


def stem(word: str) -> str:
    """A crude stem: enough to match "rides", "riding" and "ride".

    Not a linguist's stemmer, on purpose: the rules are few and visible, and
    the tests pin the forms the checks depend on.
    """
    w = word.lower()
    if w in IRREGULAR:
        w = IRREGULAR[w]
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ing"):
        w = w[:-3]
    elif (
        len(w) > 3
        and w.endswith("ed")
        or len(w) > 3
        and w.endswith(("ches", "shes", "sses", "xes", "zes"))
    ):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    # "snowy", "misty", "sunny": the adjective keeps the noun's stem.
    if len(w) > 4 and w.endswith("y") and w[-2] not in "aeiou":
        w = w[:-1]
    # "knitt", "slamm", "sunn": undo a doubled final consonant.
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouls":
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def words(text: str) -> list[str]:
    """The lower-case words of `text`; hyphens and apostrophes split words."""
    return WORD.findall(text.lower().replace("’", "'"))


def _synonym_index(
    synonyms: tuple[tuple[str, ...], ...] = SYNONYMS,
) -> dict[str, frozenset[str]]:
    index: dict[str, set[str]] = {}
    for group in synonyms:
        stems = {stem(w) for w in group}
        for s in stems:
            index.setdefault(s, set()).update(stems)
    return {k: frozenset(v) for k, v in index.items()}


SYNONYM_INDEX = _synonym_index()


def alternatives(
    word: str, index: Mapping[str, frozenset[str]] = SYNONYM_INDEX
) -> frozenset[str]:
    """The stems that keep `word`: its own and its synonyms'."""
    s = stem(word)
    return index.get(s, frozenset()) | {s}


def content_words(short: str) -> list[str]:
    """The short prompt's words that the rewrite must keep, in order, once."""
    seen: set[str] = set()
    out: list[str] = []
    for w in words(short):
        if w in STOPWORDS or w in SOFT or len(w) < 2:
            continue
        if stem(w) in seen:
            continue
        seen.add(stem(w))
        out.append(w)
    return out


def subject_words(short: str) -> list[str]:
    """The subject: the content words before the first "in", "with" or
    "wearing" (the meme template is "a SUBJECT in an OUTFIT VERBs ...")."""
    out: list[str] = []
    for w in words(short):
        if w in ("in", "with", "wearing"):
            break
        if w not in STOPWORDS:
            out.append(w)
    return out


# --- the verdict ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Miss:
    """One item the rewrite did not keep. `kind` is subject, outfit, object,
    action, posture, word, prop or type."""

    kind: str
    item: str
    why: str

    def short(self) -> str:
        return f"{self.kind} {self.item!r} ({self.why})"


@dataclasses.dataclass(frozen=True)
class Verdict:
    check: str
    status: str
    misses: tuple[Miss, ...] = ()
    error: str | None = None
    seconds: float | None = None
    #: The LLM's reply text (llm only), cut to RAW_CHARS.
    raw: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == PASS

    def summary(self) -> str:
        """One line: the misses, or the error, or 'pass'."""
        if self.status == UNKNOWN:
            return f"unknown: {self.error}"
        if not self.misses:
            return self.status
        return "; ".join(m.short() for m in self.misses)

    def to_row(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "status": self.status,
            "misses": [dataclasses.asdict(m) for m in self.misses],
            "error": self.error,
            "seconds": self.seconds,
            "raw": self.raw,
        }


# --- heuristic -----------------------------------------------------------


def _phrase_in(phrase: str, text: str) -> bool:
    return re.search(r"\b" + re.escape(phrase) + r"\b", text) is not None


@dataclasses.dataclass(frozen=True)
class Lists:
    """The heuristic's lists. The default is the module's lists; the eval's
    `--ablate` measures the check with a list removed or cut (#1576)."""

    synonyms: Mapping[str, frozenset[str]] = dataclasses.field(
        default_factory=lambda: SYNONYM_INDEX
    )
    posture: Mapping[str, tuple[str, ...]] = dataclasses.field(
        default_factory=lambda: POSTURE_CONFLICTS
    )
    types: Mapping[str, tuple[str, ...]] = dataclasses.field(
        default_factory=lambda: TYPE_CONFLICTS
    )


def heuristic(short: str, rewrite: str, lists: Lists | None = None) -> Verdict:
    """The word-level check. Never raises. An empty short prompt has nothing
    to check, so any rewrite passes it; an empty rewrite fails a short
    prompt with content words."""
    lists = lists or Lists()
    t0 = time.monotonic()
    misses: list[Miss] = []
    rewrite_stems = {stem(w) for w in words(rewrite)}
    for w in content_words(short):
        if not alternatives(w, lists.synonyms) & rewrite_stems:
            misses.append(Miss("word", w, "not in the rewrite, nor a synonym"))
    short_stems = {stem(w) for w in words(short)}
    subject = {stem(w) for w in subject_words(short)}
    lower = rewrite.lower().replace("’", "'")
    for obj, conflicts in lists.posture.items():
        if stem(obj) not in short_stems:
            continue
        for sentence in SENTENCE.split(lower):
            sw = words(sentence)
            names_subject = bool(subject & {stem(w) for w in sw})
            starts_pronoun = bool(sw) and sw[0] in PRONOUNS
            if not (names_subject or starts_pronoun):
                continue
            hit = next((c for c in conflicts if c in sw), None)
            if hit is not None:
                misses.append(
                    Miss("posture", hit, f"conflicts with the action on the {obj}")
                )
                break
    for obj, conflicts in lists.types.items():
        if stem(obj) not in short_stems:
            continue
        for c in conflicts:
            if _phrase_in(c, lower) and not _phrase_in(c, short.lower()):
                misses.append(Miss("type", c, f"changes the {obj}"))
                break
    return Verdict(
        HEURISTIC,
        FAIL if misses else PASS,
        tuple(misses),
        seconds=round(time.monotonic() - t0, 4),
    )


# --- llm -----------------------------------------------------------------

ITEM_KINDS = ("subject", "outfit", "object", "action", "posture")
TOP_KEYS = frozenset(
    ("items", "posture_conflict", "posture_evidence", "prop_conflict", "prop_evidence")
)
ITEM_KEYS = frozenset(("kind", "item", "kept", "evidence"))

#: The reply's JSON schema, sent as `response_format` so the server
#: constrains the output. The parser checks the same shape again.
REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": sorted(TOP_KEYS),
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": sorted(ITEM_KEYS),
                "properties": {
                    "kind": {"type": "string", "enum": list(ITEM_KINDS)},
                    "item": {"type": "string"},
                    "kept": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
            },
        },
        "posture_conflict": {"type": "boolean"},
        "posture_evidence": {"type": "string"},
        "prop_conflict": {"type": "boolean"},
        "prop_evidence": {"type": "string"},
    },
}


@dataclasses.dataclass(frozen=True)
class CheckPrompt:
    text: str
    sha256: str
    version: str


def load_check_prompt(path: pathlib.Path = CHECK_PROMPT_FILE) -> CheckPrompt:
    """The check's system prompt. Raise Refused if the text does not match
    its recorded sha256: a silent edit would change every verdict."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{path} is not readable JSON: {err}") from err
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise Refused(f"{path} holds no check prompt text")
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != data.get("text_sha256"):
        raise Refused(
            f"{path}: the text has sha256 {digest}, not the recorded "
            f"{data.get('text_sha256')}; the check prompt was changed"
        )
    return CheckPrompt(text, digest, str(data.get("version")))


def user_message(short: str, rewrite: str) -> str:
    return f"SHORT PROMPT:\n{short.strip()}\n\nREWRITE:\n{rewrite.strip()}"


def build_check_body(
    short: str, rewrite: str, *, model: str, system: str
) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message(short, rewrite)},
        ],
        "max_tokens": CHECK_MAX_TOKENS,
        "temperature": 0,
        "seed": CHECK_SEED,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "rewrite_check", "schema": REPLY_SCHEMA},
        },
    }


class ParseError(ValueError):
    """The LLM's reply is not the exact JSON shape the check asks for."""


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ParseError(f"{where} is not a string")
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise ParseError(f"{where} is not true or false")
    return value


def parse_llm_reply(text: str) -> tuple[Miss, ...]:
    """The misses in the LLM's reply. Raise ParseError for anything but the
    exact shape: one JSON object, no other text, no missing or extra key,
    every item a known kind, and at least one subject and one action (an
    empty list would pass every rewrite)."""
    body = text.strip()
    try:
        data = json.loads(body)
    except ValueError as err:
        raise ParseError(f"not one JSON object: {err}") from err
    if not isinstance(data, dict):
        raise ParseError("the reply is not a JSON object")
    if set(data) != TOP_KEYS:
        raise ParseError(f"keys {sorted(data)}; want {sorted(TOP_KEYS)}")
    items = data["items"]
    if not isinstance(items, list):
        raise ParseError("items is not a list")
    misses: list[Miss] = []
    kinds: set[str] = set()
    for n, item in enumerate(items):
        where = f"items[{n}]"
        if not isinstance(item, dict) or set(item) != ITEM_KEYS:
            raise ParseError(f"{where} does not have exactly {sorted(ITEM_KEYS)}")
        kind = _string(item["kind"], f"{where}.kind")
        if kind not in ITEM_KINDS:
            raise ParseError(f"{where}.kind {kind!r} is not one of {ITEM_KINDS}")
        name = _string(item["item"], f"{where}.item")
        kept = _bool(item["kept"], f"{where}.kept")
        evidence = _string(item["evidence"], f"{where}.evidence")
        kinds.add(kind)
        if not kept:
            misses.append(Miss(kind, name, evidence or "not kept"))
    for need in ("subject", "action"):
        if need not in kinds:
            raise ParseError(f"no {need} item: the list is incomplete")
    if _bool(data["posture_conflict"], "posture_conflict"):
        evidence = _string(data["posture_evidence"], "posture_evidence")
        misses.append(Miss("posture", evidence or "?", "posture conflict"))
    else:
        _string(data["posture_evidence"], "posture_evidence")
    if _bool(data["prop_conflict"], "prop_conflict"):
        evidence = _string(data["prop_evidence"], "prop_evidence")
        misses.append(Miss("prop", evidence or "?", "prop conflict"))
    else:
        _string(data["prop_evidence"], "prop_evidence")
    return tuple(misses)


@dataclasses.dataclass(frozen=True)
class LlmSettings:
    server: str
    model: str
    timeout: float = CHECK_TIMEOUT_S
    prompt_file: pathlib.Path = CHECK_PROMPT_FILE


def llm(
    short: str,
    rewrite: str,
    settings: LlmSettings,
    *,
    post: extend_prompt.Post = extend_prompt.urllib_post,
    clock: Callable[[], float] = time.monotonic,
) -> Verdict:
    """The LLM check: one request. Never raises; a failure is `unknown`."""

    def unknown(error: str, seconds: float | None, raw: str | None = None) -> Verdict:
        return Verdict(LLM, UNKNOWN, (), error, seconds, raw)

    try:
        prompt = load_check_prompt(settings.prompt_file)
    except Refused as err:
        return unknown(f"refused: {err}", None)
    body = build_check_body(short, rewrite, model=settings.model, system=prompt.text)
    url = settings.server.rstrip("/") + extend_prompt.ENDPOINT
    t0 = clock()
    try:
        reply = post(url, json.dumps(body).encode(), settings.timeout)
    except (OSError, ValueError, http.client.HTTPException) as err:
        seconds = round(clock() - t0, 3)
        if extend_prompt.is_timeout(err):
            return unknown(f"timeout: no answer after {settings.timeout:g} s", seconds)
        return unknown(f"server_down: {type(err).__name__}: {err}", seconds)
    seconds = round(clock() - t0, 3)
    if reply.status != 200:
        text = reply.body[:500].decode("utf-8", "replace")
        return unknown(f"HTTP {reply.status}: {text}", seconds)
    try:
        content, finish, _, _ = extend_prompt.parse_reply(reply.body)
    except (ValueError, TypeError, AttributeError) as err:
        return unknown(f"not a chat completion: {err}", seconds)
    content = extend_prompt.strip_thinking(content)
    raw = content[:RAW_CHARS]
    if finish != "stop":
        return unknown(f"finish reason {finish!r}, not 'stop'", seconds, raw)
    try:
        misses = parse_llm_reply(content)
    except ParseError as err:
        return unknown(f"unparsable: {err}", seconds, raw)
    return Verdict(LLM, FAIL if misses else PASS, misses, None, seconds, raw)


def run_check(
    check: str,
    short: str,
    rewrite: str,
    *,
    settings: LlmSettings | None = None,
    post: extend_prompt.Post = extend_prompt.urllib_post,
    clock: Callable[[], float] = time.monotonic,
) -> Verdict:
    """One check by name. `llm` needs `settings`."""
    if check == HEURISTIC:
        return heuristic(short, rewrite)
    if check == LLM:
        if settings is None:
            raise ValueError("the llm check needs LlmSettings")
        return llm(short, rewrite, settings, post=post, clock=clock)
    raise ValueError(f"unknown check {check!r}; known: {HEURISTIC}, {LLM}")


#: The retry's message, after the rewrite failed its check. It names the
#: misses, as #1576 asks, and restates the rule that #1567 put in v2.
CORRECTION = (
    "Your rewrite does not keep the user's input. The check found: {misses}. "
    "Write the rewrite again. Keep every character, outfit, object and action "
    "of the input as given. Give the character the posture that its action "
    "needs. Add no prop or vehicle that changes how the action looks. Output "
    "only the rewritten prompt."
)


def correction(verdict: Verdict) -> str:
    """The retry's user message for a failed (or unknown) verdict."""
    if verdict.status == UNKNOWN:
        found = "the check could not read the rewrite"
    else:
        found = "; ".join(m.short() for m in verdict.misses)
    return CORRECTION.format(misses=found)


def main(argv: list[str] | None = None) -> int:
    logs.configure()
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("short", help="the user's short prompt")
    p.add_argument("rewrite", help="the LLM's rewrite of it")
    p.add_argument("--check", choices=(HEURISTIC, LLM), default=HEURISTIC)
    p.add_argument("--server", help="the LLM's base URL (llm only)")
    p.add_argument(
        "--model", default="qwen3.6-35b-a3b-nvfp4", help="the served model name"
    )
    args = p.parse_args(argv)
    settings = None
    if args.check == LLM:
        if not args.server:
            p.error("--check llm needs --server")
        settings = LlmSettings(args.server, args.model)
        try:
            load_check_prompt()
        except Refused as err:
            logger.error("%s", err)
            return 2
    verdict = run_check(args.check, args.short, args.rewrite, settings=settings)
    logger.info("%s: %s", verdict.check, verdict.summary())
    return {PASS: 0, FAIL: 1}.get(verdict.status, 3)


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "CHECKS",
    "FAIL",
    "HEURISTIC",
    "LLM",
    "OFF",
    "PASS",
    "UNKNOWN",
    "LlmSettings",
    "Miss",
    "Verdict",
    "correction",
    "heuristic",
    "llm",
    "parse_llm_reply",
    "run_check",
]
