"""Fail closed unless a Wan A14B server fused both 4-step LoRA files (#1585, #1592).

    lora_check.py                 # the A14B unit's ExecStartPost
    lora_check.py --wait 60       # by hand: needs $INVOCATION_ID

vLLM-Omni 0.32.0 writes one `N lora keys loaded into WanTransformer3DModel`
line per expert when it fuses a distill LoRA
(vllm_omni/diffusion/lora/loader.py). Without the LoRA the server runs the
base weights at 4 steps and makes a blurred clip with no error, so a server
passes only if its log has exactly two such lines, each with N > 0, and no
`Missing loading lora key` or `Skip LoRA` line (#1585 M6). `lora_lines` is
that check; `a14b_ab.py` uses it on the worker's log file.

The CLI is the readiness step of `systemd/local-llm-videogen-a14b.service`.
It runs as an ExecStartPost, after the claim: systemd sets $INVOCATION_ID
for it, and the journal tags each line of this start's server output with
that id. The CLI waits until `GET /v1/models` on 127.0.0.1 lists the arm's
served model (the load is done, so every LoRA line is in the journal), then
reads this start's lines and checks them. A refusal, or no ready server in
`--wait` seconds, exits 1: the start fails, and systemd stops the server.

Exit codes: 0 the LoRA is fused, 1 refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from videogen import clip_log
from videogen.common import FAST_ARMS_FILE, Refused

import logs

logger = logging.getLogger(__name__)

#: vllm_omni/diffusion/lora/loader.py in 0.32.0: one line per expert.
LORA_LOADED = re.compile(r"(\d+) lora keys loaded into WanTransformer3DModel")
LORA_BAD = ("Missing loading lora key", "Skip LoRA")
LORA_GREP = "lora keys loaded|Missing loading lora key|Skip LoRA"
#: The unit's readiness wait. The #1412 probe loaded in 114.7 s, the fuse
#: included; a cold page cache takes longer. systemd gives each ExecStartPost
#: its own TimeoutStartSec (900 s), which stays above this wait (#1593).
WAIT_S = 780.0
#: Seconds between two readiness reads.
POLL_S = 5.0
#: Seconds for one `GET /v1/models` and for the journal read.
GET_TIMEOUT_S = 5.0
JOURNAL_TIMEOUT_S = 30.0


def lora_lines(text: str) -> list[str]:
    """The two `lora keys loaded` matches. Raise Refused unless there are
    exactly two, each with a count above zero, and no miss or skip line (M6).

    Counts regex matches across the text rather than lines, so two messages
    joined in one journal entry (for example after a tqdm bar with no newline)
    still count as two (#1593).
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bad = [ln for ln in lines if any(b in ln for b in LORA_BAD)]
    if bad:
        raise Refused(f"the server log has a LoRA miss or skip: {bad[0]}")
    matches = list(LORA_LOADED.finditer(text))
    counts = [int(m.group(1)) for m in matches]
    if len(matches) != 2 or not all(c > 0 for c in counts):
        raise Refused(
            f"the server log has {len(matches)} 'lora keys loaded into "
            f"WanTransformer3DModel' matches (counts {counts}), not 2 above zero: "
            "the server may run the base weights"
        )
    return [m.group(0) for m in matches]


def journal_command(invocation: str) -> list[str]:
    """The journal read of one start of a user unit: its lines only."""
    return [
        "journalctl",
        "--user",
        f"_SYSTEMD_INVOCATION_ID={invocation}",
        "-o",
        "cat",
        "--no-pager",
    ]


def read_journal(invocation: str) -> str:
    """This start's lines. Raise Refused if the journal cannot be read."""
    try:
        done = subprocess.run(
            journal_command(invocation),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=JOURNAL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        raise Refused(f"cannot read the journal: {err}") from err
    if done.returncode != 0:
        raise Refused(
            f"journalctl exited {done.returncode}: {done.stderr.strip()[:500]}"
        )
    return done.stdout


def lists_model(port: int, model: str) -> bool:
    """True when `GET /v1/models` on 127.0.0.1:port lists `model`."""
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=GET_TIMEOUT_S) as reply:
            data = json.loads(reply.read())
    except (OSError, ValueError, urllib.error.URLError):
        return False
    rows = data.get("data") if isinstance(data, dict) else None
    return any(isinstance(r, dict) and r.get("id") == model for r in rows or [])


def check_start(
    invocation: str | None,
    port: int,
    model: str,
    *,
    wait: float = WAIT_S,
    ready: Callable[[int, str], bool] = lists_model,
    journal: Callable[[str], str] = read_journal,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Wait for the server, then check this start's LoRA lines. Raise
    Refused when there is no invocation id, no ready server in `wait`
    seconds, or a failed check."""
    if not invocation:
        raise Refused(
            "no $INVOCATION_ID, so this start's log cannot be found; run it "
            "from the unit's ExecStartPost"
        )
    deadline = clock() + wait
    while not ready(port, model):
        if clock() >= deadline:
            raise Refused(
                f"127.0.0.1:{port}/v1/models did not list {model} in {wait:g} s"
            )
        sleep(POLL_S)
    return lora_lines(journal(invocation))


def main(argv: list[str] | None = None) -> int:
    logs.configure(fmt=logs.PLAIN)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--arm",
        default=clip_log.A14B_ARM,
        help=f"the arm whose server block names the port and model "
        f"(default {clip_log.A14B_ARM})",
    )
    p.add_argument(
        "--wait",
        type=float,
        default=WAIT_S,
        help=f"seconds to wait for the server (default {WAIT_S:g})",
    )
    args = p.parse_args(argv)
    port, model = clip_log.video_server(args.arm, FAST_ARMS_FILE)
    try:
        loaded = check_start(
            os.environ.get("INVOCATION_ID"), port, model, wait=args.wait
        )
    except Refused as err:
        logger.error("LoRA check refused: %s", err)
        return 1
    for line in loaded:
        logger.info("LoRA check: %s", line)
    logger.info("LoRA check passed: %s on :%d has both LoRA files fused", model, port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
