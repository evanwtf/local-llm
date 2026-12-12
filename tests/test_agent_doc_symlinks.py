"""Every agent harness loads the same repo rules.

Claude Code reads `CLAUDE.md` and Gemini reads `GEMINI.md`. Both must be
relative symlinks to `AGENTS.md`: a copy drifts, and a missing link means a
harness starts with no repo rules at all.
"""

from __future__ import annotations

import os
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["CLAUDE.md", "GEMINI.md"])
def test_harness_doc_is_a_relative_symlink_to_agents_md(name: str) -> None:
    path = REPO / name
    assert (REPO / "AGENTS.md").is_file()
    assert path.is_symlink(), f"{name} must be a symlink to AGENTS.md"
    assert os.readlink(path) == "AGENTS.md"
