"""The lockfile round-trips, so a bare `uv run` no longer stamps every row
dirty. #101.

uv 0.12.9 rewrote `uv.lock` on **every** `uv run`: the 7-day supply-chain
cooldown lived in `uv.lock` as `[options] exclude-newer-span = "P7D"` while
being **undeclared** in `pyproject.toml`, so a bare invocation had no cooldown
to apply and stripped the `[options]` block. The harness runs under `uv run`
and samples `git status`, so the tree was dirty by the time it looked -- every
log line and every `results.jsonl` row on the Ryzen / RTX 3080 Ti desktop read
`-dirty`, and the flag distinguished nothing (`harness_dirty` had the same
defect). The cause and the four costs are in #101.

`6f9ef8e` fixed it by declaring `[tool.uv] exclude-newer = "P7D"` in
`pyproject.toml`. uv 0.9.17+ then applies the cooldown on every invocation, the
lock round-trips, and a bare `uv run` leaves it untouched.

These tests are the guard. Remove the declaration and a bare `uv run` prints
"Resolving despite existing lockfile due to removal of global exclude newer"
and rewrites the lock -- reintroducing the churn silently. The tests are
structural and offline: they read the two files, not the resolver.
"""

from __future__ import annotations

import pathlib
import re
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _minor_tuple(text: str) -> tuple[int, int]:
    match = re.search(r"(\d+)\.(\d+)", text)
    assert match, f"could not parse a Python major.minor version from {text!r}"
    return int(match.group(1)), int(match.group(2))


def test_pyproject_declares_the_supply_chain_cooldown() -> None:
    """`[tool.uv] exclude-newer` must be declared, or the churn returns.

    This is the exact line whose absence let a bare `uv run` strip the lock's
    `[options]` block on every call.
    """
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    exclude_newer = data.get("tool", {}).get("uv", {}).get("exclude-newer")
    assert exclude_newer, (
        "pyproject [tool.uv] exclude-newer is not declared -- a bare `uv run` "
        "will strip uv.lock's [options] block on every call and stamp every "
        "row dirty (#101)."
    )


def test_uv_lock_carries_the_matching_cooldown_span() -> None:
    """uv.lock's `[options]` block must carry the span the declaration applies.

    When the declaration is removed, uv rewrites the lock and drops this key.
    So a lock that still carries it is a lock that round-trips -- the two files
    agree, and the next `uv run` changes neither.
    """
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    span = lock.get("options", {}).get("exclude-newer-span")
    assert span == "P7D", (
        f"uv.lock [options] exclude-newer-span is {span!r}, not 'P7D'. If it is "
        "absent, the lock was written by a `uv run` with no cooldown declared "
        "and no longer round-trips (#101)."
    )


def test_requires_python_is_at_least_312_and_matches_lock_and_docs() -> None:
    """Code uses 3.12+ f-string syntax; pyproject, lock, .python-version, and
    AGENTS.md must all agree on a >=3.12 floor (#1627).
    """
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    req = str(pyproject["project"]["requires-python"])
    assert _minor_tuple(req) >= (3, 12), (
        f"pyproject.toml requires-python is {req!r}, below 3.12; 3.11 cannot "
        "parse the 3.12+ f-string syntax already in the repo (#1627)."
    )

    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    assert lock.get("requires-python") == req, (
        f"uv.lock requires-python ({lock.get('requires-python')!r}) disagrees "
        f"with pyproject.toml ({req!r}); regenerate uv.lock with `uv lock`."
    )

    pin_path = ROOT / ".python-version"
    assert pin_path.exists(), ".python-version is missing (#1627)"
    pin = pin_path.read_text().strip()
    assert pin, ".python-version is empty (#1627)"
    assert _minor_tuple(pin) >= _minor_tuple(req), (
        f".python-version ({pin!r}) is older than requires-python ({req!r})"
    )

    agents_md = (ROOT / "AGENTS.md").read_text()
    assert f'requires-python = "{req}"' in agents_md, (
        f'AGENTS.md does not declare `requires-python = "{req}"` (#1627)'
    )
