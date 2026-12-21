"""Move one series of rows to another backend name, and change nothing else.

A backend name stands for one server configuration. When a series ran on a
different configuration under the same name, its rows pool with rows they do
not match. On #1745 the recipe's default effort changed between two launches:
93 rows at `--reasoning-effort high` joined 258 rows at `low` under
`dsv41f1214v3tfmiaaidual2xrc`, and every table and early-stop leader for that
backend mixed the two. The fix is to give the odd series its own backend name
(the operator approved it on 2026-12-20).

**Only the `backend` value changes.** The script replaces the one
`"backend": "<old>"` pair in each selected line and writes every other byte
as it was. It does not re-serialize the row. It then parses the new line and
refuses unless the result equals the old row with only `backend` changed.
File paths inside the row (`client_log`, `solution_patch`) keep the old name,
because they name files that exist on disk.

Select by backend, a closed `--since`/`--until` window (each with a UTC
offset), and optionally `--client-version`. `--apply` needs `--expect N`, the
number of rows you counted, and refuses on any other count: a wrong window
must fail, not move the wrong rows. The new name must be a backend in
`tasks.toml`, so the rows never point at a name nothing explains. When the new
backend declares `server_effort`, every selected row that records
`env.server_argv` must have that effort, or the script refuses (#1783).

The window compares the `started` key by default. A file whose records carry
another time key takes `--time-key`: `screening-aborts.jsonl` uses `when`.

    uv run python scripts/relabel_rows.py <ledger> \\
        --backend dsv41f1214v3tfmiaaidual2xrc \\
        --to dsv41f1214v3tfmiaaidual2xrchigh \\
        --client-version "opencode v2.6.3" \\
        --since 2026-12-18T03:37:00+0000 --until 2026-12-18T16:47:00+0000 \\
        --expect 93 --apply

    uv run python scripts/relabel_rows.py <dir>/screening-aborts.jsonl \\
        --backend dsv41f1214v3tfmiaaidual2xrc \\
        --to dsv41f1214v3tfmiaaidual2xrchigh --time-key when \\
        --since 2026-12-18T03:37:00+0000 --until 2026-12-18T16:47:00+0000 \\
        --expect 2 --apply

A second run with the same `--expect` finds no row under the old name, so it
refuses and writes nothing. Run with `--expect 0` to confirm that the move is
done: it exits 0 and writes nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import pathlib
import re
import sys
import tomllib
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent")
)

import exclude_rows
import results
import run

import logs

logger = logging.getLogger(__name__)

TASKS = (
    pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "agent" / "tasks.toml"
)


@dataclasses.dataclass(frozen=True)
class Selection:
    """Which rows move, and where to."""

    backend: str
    to: str
    since: str
    until: str
    client_version: str | None = None
    time_key: str = "started"
    #: The target's declared `server_effort`; None when it declares none.
    effort: str | None = None


def selects(row: dict[str, Any], sel: Selection) -> bool:
    """Whether the row is in the series to move. Compared by instant.

    Raises ValueError when a selected row's time has no UTC offset.
    """
    if row.get("backend") != sel.backend:
        return False
    if (
        sel.client_version is not None
        and row.get("client_version") != sel.client_version
    ):
        return False
    at_raw = row.get(sel.time_key)
    if not isinstance(at_raw, str):
        return False
    at = exclude_rows.instant(at_raw, f"row {sel.time_key}")
    since = exclude_rows.instant(sel.since, "--since")
    until = exclude_rows.instant(sel.until, "--until")
    return since <= at < until


def check_effort(row: dict[str, Any], sel: Selection) -> None:
    """Raise ValueError when the row's argv effort is not the target's."""
    argv = (row.get("env") or {}).get("server_argv")
    if sel.effort is None or not isinstance(argv, str):
        return
    got = run.argv_effort(argv)
    if got != sel.effort:
        raise ValueError(
            f"row {row.get('task')}-{row.get('trial')} ran at effort {got!r}, "
            f"but {sel.to} declares server_effort {sel.effort!r}"
        )


def relabel_line(line: str, old: str, new: str) -> str:
    """The line with its `backend` value changed, every other byte kept.

    Raises ValueError when the pair is not there exactly once, or when the
    result parses to anything but the old row with a new `backend`.
    """
    pattern = re.compile(r'("backend"\s*:\s*)' + re.escape(json.dumps(old)))
    count = len(pattern.findall(line))
    if count != 1:
        raise ValueError(f"expected one backend {old!r} in the line, found {count}")
    out = pattern.sub(lambda m: m.group(1) + json.dumps(new), line)
    before, after = json.loads(line), json.loads(out)
    if after != dict(before, backend=new):
        raise ValueError("the rewritten line changes more than the backend")
    return out


def relabel(
    ledger: pathlib.Path,
    sel: Selection,
    *,
    expect: int | None = None,
    apply: bool,
) -> int:
    """Rows moved (or that would be). Writes only when `apply`.

    With `apply`, the ledger lock is held from the read to the replace, so a
    row `run.py` appends meanwhile waits instead of vanishing. A count other
    than `expect`, or a row at the wrong effort, raises ValueError before
    anything is written.
    """
    if apply:
        with results.ledger_lock(ledger):
            return _relabel(ledger, sel, expect, apply)
    return _relabel(ledger, sel, expect, apply)


def _relabel(
    ledger: pathlib.Path, sel: Selection, expect: int | None, apply: bool
) -> int:
    text = ledger.read_text()
    out: list[str] = []
    moved = 0
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        if not isinstance(row, dict) or not selects(row, sel):
            out.append(line)
            continue
        check_effort(row, sel)
        out.append(relabel_line(line, sel.backend, sel.to))
        moved += 1
    if expect is not None and moved != expect:
        raise ValueError(f"{moved} row(s) selected, --expect says {expect}")
    if apply and moved:
        # Atomic: a crash mid-write leaves the old file, never half of one.
        results.replace_ledger(ledger, "\n".join(out) + "\n")
    return moved


def backend_specs(tasks: pathlib.Path = TASKS) -> dict[str, dict[str, Any]]:
    backends: dict[str, dict[str, Any]] = tomllib.loads(tasks.read_text())["backend"]
    return backends


def main(argv: list[str] | None = None) -> int:
    logs.configure(fmt=logs.PLAIN)
    doc = __doc__ or ""
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    p.add_argument("ledger", type=pathlib.Path)
    p.add_argument("--backend", required=True, help="the name the rows have now")
    p.add_argument("--to", required=True, help="the name to give them")
    p.add_argument("--client-version", help="select only rows with this version")
    p.add_argument("--since", required=True, help="ISO start with offset, inclusive")
    p.add_argument("--until", required=True, help="ISO end with offset, exclusive")
    p.add_argument(
        "--time-key",
        default="started",
        help="the row key the window compares (default: started; aborts: when)",
    )
    p.add_argument("--expect", type=int, help="the row count; required for --apply")
    p.add_argument("--apply", action="store_true", help="write; otherwise report only")
    args = p.parse_args(argv)

    if args.to == args.backend:
        logger.error("refusing: --to is the same name as --backend")
        return 2
    specs = backend_specs()
    if args.to not in specs:
        logger.error("refusing: %s is not a backend in %s", args.to, TASKS)
        return 2
    if args.apply and args.expect is None:
        logger.error("refusing to --apply without --expect: count the rows first")
        return 2
    if args.apply and exclude_rows.harness_running():  # fails closed
        logger.error(
            "refusing to rewrite the ledger while a benchmark is running: "
            "run.py appends to it. Wait for the batch to finish."
        )
        return 2
    sel = Selection(
        backend=args.backend,
        to=args.to,
        since=args.since,
        until=args.until,
        client_version=args.client_version,
        time_key=args.time_key,
        effort=specs[args.to].get("server_effort"),
    )
    try:
        for flag, value in (("--since", args.since), ("--until", args.until)):
            exclude_rows.instant(value, flag)
        moved = relabel(args.ledger, sel, expect=args.expect, apply=args.apply)
    except ValueError as exc:
        logger.error("refusing: %s", exc)
        return 2
    logger.info(
        "%s %d row(s) from %s to %s",
        "moved" if args.apply else "would move",
        moved,
        args.backend,
        args.to,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
