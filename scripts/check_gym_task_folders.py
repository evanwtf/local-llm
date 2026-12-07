"""Prove exported Harbor task folders (#1599) build, fail at the start and pass with their solution.

For each folder that `scripts/export_gym_tasks.py` wrote, this:

1. builds `environment/Dockerfile` with `docker build --platform`, which also
   runs the control check (the build fails if the starting tree passes);
2. runs `tests/test.sh` in a fresh container of that image: the reward must
   be 0, because the starting tree fails;
3. runs `solution/solve.sh` and then `tests/test.sh` in another fresh
   container: the reward must be 1.

That is what `gym dataset validate` checks with its oracle, done with plain
docker so it needs no Gym install. `/tests`, `/solution` and `/logs/verifier`
are mounted the way Gym uploads them. It logs one markdown row per task, and
exits non-zero when any task fails a check. `--budget-min` stops starting new
builds after that many minutes, and the rows say which tasks did not run.

    uv run python scripts/check_gym_task_folders.py $OUT
    uv run python scripts/check_gym_task_folders.py $OUT --task replay-defang
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))

import logs

logger = logging.getLogger(__name__)

BUILD_TIMEOUT = 3600
RUN_TIMEOUT = 1200


def image_name(folder: pathlib.Path) -> str:
    return f"local-llm-gym-task/{folder.name}:check"


def platform_of(folder: pathlib.Path) -> str:
    meta = tomllib.loads((folder / "task.toml").read_text()).get("metadata", {})
    return str(meta.get("build_platform", "linux/arm64"))


def read_reward(logs_dir: pathlib.Path) -> tuple[str | None, dict[str, Any]]:
    """reward.txt's value, and reward.json's keys, from one verifier run."""
    txt = logs_dir / "reward.txt"
    reward = txt.read_text().strip() if txt.exists() else None
    js = logs_dir / "reward.json"
    data = json.loads(js.read_text()) if js.exists() else {}
    return reward, data


def run_in_image(
    image: str, folder: pathlib.Path, script: str, with_solution: bool
) -> tuple[str | None, dict[str, Any], str]:
    with tempfile.TemporaryDirectory(prefix="gym-verifier-") as logs_dir:
        mounts = [
            "-v",
            f"{folder / 'tests'}:/tests:ro",
            "-v",
            f"{logs_dir}:/logs/verifier",
        ]
        if with_solution:
            mounts += ["-v", f"{folder / 'solution'}:/solution:ro"]
        got = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                *mounts,
                image,
                "bash",
                "-c",
                script,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=RUN_TIMEOUT,
            check=False,
        )
        reward, data = read_reward(pathlib.Path(logs_dir))
        tail = (got.stdout + got.stderr).strip().splitlines()[-1:] or [""]
        return reward, data, tail[0][:160]


def check(folder: pathlib.Path, keep: bool) -> dict[str, Any]:
    image = image_name(folder)
    row: dict[str, Any] = {"task": folder.name}
    t0 = time.monotonic()
    built = subprocess.run(
        [
            "docker",
            "build",
            "--platform",
            platform_of(folder),
            "-t",
            image,
            str(folder / "environment"),
        ],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=BUILD_TIMEOUT,
        check=False,
    )
    row["build_s"] = round(time.monotonic() - t0)
    row["built"] = built.returncode == 0
    if not row["built"]:
        row["why"] = (built.stderr.strip().splitlines() or ["?"])[-1][:200]
        return row
    try:
        # The pinned OpenCode the overrides point Gym at (export_gym_tasks.py).
        ver = subprocess.run(
            ["docker", "run", "--rm", image, "/opt/opencode/opencode", "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=RUN_TIMEOUT,
            check=False,
        )
        row["opencode"] = (ver.stdout.strip() or ver.stderr.strip())[:40]
        start, start_json, start_tail = run_in_image(
            image, folder, "bash /tests/test.sh", with_solution=False
        )
        row["start_reward"] = start
        row["start"] = start_json
        row["start_tail"] = start_tail
        if (folder / "solution" / "solve.sh").exists():
            oracle, oracle_json, oracle_tail = run_in_image(
                image,
                folder,
                "bash /solution/solve.sh && bash /tests/test.sh",
                with_solution=True,
            )
            row["oracle_reward"] = oracle
            row["oracle"] = oracle_json
            row["oracle_tail"] = oracle_tail
    finally:
        if not keep:
            subprocess.run(
                ["docker", "image", "rm", image], capture_output=True, check=False
            )
    return row


def ok(row: dict[str, Any]) -> bool:
    return bool(
        row.get("built")
        and row.get("start_reward") == "0"
        and row.get("oracle_reward") == "1"
    )


def counts(data: dict[str, Any]) -> str:
    if not data:
        return "-"
    text = f"{data.get('visible_passed')}/{data.get('visible_total')}"
    if data.get("hidden_total"):
        text += f", hidden {data.get('hidden_passed')}/{data.get('hidden_total')}"
    return text


def table(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        "| task | image built | build s | opencode | starting tree fails | oracle passes | ok |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("skipped"):
            out.append(f"| {r['task']} | not run ({r['skipped']}) | | | | | |")
            continue
        start = (
            f"reward {r.get('start_reward')} ({counts(r.get('start', {}))})"
            if r.get("built")
            else r.get("why", "")
        )
        oracle = f"reward {r.get('oracle_reward')} ({counts(r.get('oracle', {}))})"
        out.append(
            f"| {r['task']} | {'yes' if r.get('built') else 'no'} | "
            f"{r.get('build_s')} | {r.get('opencode', '')} | {start} | {oracle if r.get('built') else ''} | "
            f"{'ok' if ok(r) else 'FAIL'} |"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("out", type=pathlib.Path, help="the --out of export_gym_tasks.py")
    p.add_argument("--task", action="append", default=[])
    p.add_argument("--budget-min", type=float, default=60.0)
    p.add_argument(
        "--allow-skips",
        action="store_true",
        help="exit 0 even when --budget-min skips tasks (#1600)",
    )
    p.add_argument("--keep-images", action="store_true")
    p.add_argument("--json", type=pathlib.Path, help="also write the rows here")
    args = p.parse_args(argv)
    logs.configure()
    folders = sorted(f for f in args.out.iterdir() if (f / "task.toml").exists())
    if args.task:
        folders = [f for f in folders if f.name in args.task]
    if not folders:
        raise SystemExit(f"no task folders under {args.out}")
    deadline = time.monotonic() + args.budget_min * 60
    rows = []
    for folder in folders:
        if time.monotonic() > deadline:
            rows.append({"task": folder.name, "skipped": "budget"})
            continue
        logger.info("%s: building and checking", folder.name)
        row = check(folder, args.keep_images)
        logger.info("%s: %s", folder.name, "ok" if ok(row) else f"FAIL {row}")
        rows.append(row)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    for line in table(rows):
        logger.info("%s", line)
    skipped = [r["task"] for r in rows if r.get("skipped")]
    if skipped and not args.allow_skips:
        logger.error(
            "%d task(s) skipped (%s); pass --allow-skips to exit 0 (#1600)",
            len(skipped),
            ", ".join(skipped),
        )
        return 1
    return 0 if all(ok(r) or r.get("skipped") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
