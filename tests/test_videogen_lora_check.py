"""scripts/videogen/lora_check.py: the A14B LoRA check, fail closed (#1585, #1592).

The cases are #1585's (M6). The server, the journal, the clock and the sleep
are fakes: nothing reaches a server.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from videogen import clip_log, lora_check
from videogen.common import Refused

GOOD_LOG = (
    "INFO loader.py:332] 800 lora keys loaded into WanTransformer3DModel.\n"
    "INFO loader.py:332] 800 lora keys loaded into WanTransformer3DModel.\n"
)
MODEL = "Wan-AI/Wan2.2-T2V-A14B-Diffusers+lightx2v-4step"


@pytest.mark.parametrize(
    ("log", "ok"),
    [
        (GOOD_LOG, True),
        ("", False),
        (GOOD_LOG.splitlines()[0], False),
        (GOOD_LOG.replace("800", "0", 1), False),
        (GOOD_LOG + "WARNING Missing loading lora key: blocks.0.attn\n", False),
        (GOOD_LOG + "WARNING Skip LoRA /x: target module 'y'\n", False),
        (GOOD_LOG + GOOD_LOG, False),
    ],
)
def test_lora_lines_need_two_loaded_lines_and_no_miss(log: str, ok: bool) -> None:
    if ok:
        assert len(lora_check.lora_lines(log)) == 2
    else:
        with pytest.raises(Refused):
            lora_check.lora_lines(log)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def test_check_start_waits_for_the_server_then_reads_this_start() -> None:
    clock = Clock()
    answers = iter([False, False, True])
    seen: list[str] = []

    def journal(inv: str) -> str:
        seen.append(inv)
        return "noise\n" + GOOD_LOG

    got = lora_check.check_start(
        "abc123",
        8041,
        MODEL,
        ready=lambda port, model: next(answers),
        journal=journal,
        clock=clock.now,
        sleep=clock.sleep,
    )
    assert len(got) == 2
    assert seen == ["abc123"]
    assert len(clock.sleeps) == 2


@pytest.mark.parametrize(
    "log",
    [
        GOOD_LOG.splitlines()[0],
        GOOD_LOG + "WARNING Skip LoRA /x: target module 'y'\n",
    ],
)
def test_check_start_refuses_a_ready_server_without_its_lora(log: str) -> None:
    with pytest.raises(Refused):
        lora_check.check_start(
            "abc123", 8041, MODEL, ready=lambda p, m: True, journal=lambda i: log
        )


def test_check_start_refuses_without_an_invocation_id() -> None:
    def journal(inv: str) -> str:
        raise AssertionError("no journal read without an id")

    for inv in (None, ""):
        with pytest.raises(Refused, match="INVOCATION_ID"):
            lora_check.check_start(
                inv, 8041, MODEL, ready=lambda p, m: True, journal=journal
            )


def test_check_start_refuses_a_server_that_never_lists_the_model() -> None:
    clock = Clock()
    with pytest.raises(Refused, match="did not list"):
        lora_check.check_start(
            "abc123",
            8041,
            MODEL,
            wait=30.0,
            ready=lambda p, m: False,
            journal=lambda i: GOOD_LOG,
            clock=clock.now,
            sleep=clock.sleep,
        )
    assert clock.t >= 30.0


def test_the_journal_read_is_this_start_only() -> None:
    argv = lora_check.journal_command("abc123")
    assert argv[:2] == ["journalctl", "--user"]
    assert "_SYSTEMD_INVOCATION_ID=abc123" in argv


def test_main_refuses_outside_a_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    assert lora_check.main(["--wait", "0"]) == 1


def test_the_default_arm_is_a14b() -> None:
    assert clip_log.video_server(clip_log.A14B_ARM) == (8041, MODEL)


def test_lora_lines_counts_matches_not_lines() -> None:
    """#1593: two matches sharing one journal entry (e.g. after a tqdm bar
    with no newline) still count as 2, while 3 matches or a 0-key match fail."""
    same_line = (
        "100%|####| 800 lora keys loaded into WanTransformer3DModel."
        "\rINFO loader.py:332] 800 lora keys loaded into WanTransformer3DModel.\n"
    )
    got = lora_check.lora_lines(same_line)
    assert len(got) == 2
    assert all("800 lora keys loaded into WanTransformer3DModel" in m for m in got)

    # Three matches across two lines still fails.
    with pytest.raises(Refused, match="3 'lora keys loaded"):
        lora_check.lora_lines(same_line + GOOD_LOG.splitlines()[0] + "\n")

    # A zero-count match sharing a line with a non-zero match still fails.
    with pytest.raises(Refused):
        lora_check.lora_lines(same_line.replace("800", "0", 1))
