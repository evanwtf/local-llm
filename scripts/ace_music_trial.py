"""Time ACE Music V1 Flash songs, and summarize the trials (#1721).

    uv run python scripts/ace_music_trial.py batch --trials 3 \
        --acemusic ~/ace-music-v1-flash/target/release/acemusic \
        --engine ~/ace-music-v1-flash --weights-revision <hf sha> \
        --out ~/ace-music-out --songs ~/ace-music-out/songs/versions \
        --ledger ~/bench-logs/ace-1721/trials.jsonl
    uv run python scripts/ace_music_trial.py run --case instrumental-60 --trial 1 \
        --engine ~/ace-music-v1-flash --weights-revision <hf sha> \
        --songs ~/ace-music-out/songs/versions --ledger ~/bench-logs/ace-1721/trials.jsonl -- \
        ~/ace-music-v1-flash/target/release/acemusic run "..." --duration 60 \
        --seed 42 --json --quiet -o ~/ace-music-out/instrumental-60-1.flac
    uv run python scripts/ace_music_trial.py summarize --ledger ~/bench-logs/ace-1721/trials.jsonl

`run` starts one `acemusic run ... --json` command against a service that
already holds the models, and samples `MemAvailable` and the GPU's power and
temperature every half second while it works. When the command ends, it reads
the song's `events.jsonl` under `--songs`, which is `<the service's --out>/versions`.
The `first_pcm` event's `elapsed` is the time to first audio, counted from the
song's start in the service. One JSON line per trial goes to the ledger, a
failed trial too (with its `status`). Each row carries the script's, the
engine's and the weights' revisions.

`batch` runs the cases of `benchmarks/music/cases-v1.json` round-robin
(a, b, c, then again), `--trials` times, with the file's seed.

`summarize` prints the Markdown table that `MUSIC-GEN.md` publishes: the
median of each case with its range, in absolute seconds, and the wall time as
a percent of the audio's length. The project never writes "N times faster"
(docs/measurement-discipline.md). `tests/test_ace_music_trial.py` checks
that the table in the doc is this output for the committed fixture rows.

Audio stays out of the repository: `run` refuses a command with no output
path (`acemusic run --json` with no `-o` writes `<title>.flac` to the current
directory), and an output path inside this checkout.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import logging
import pathlib
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from typing import Any, Self

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
import logs

logger = logging.getLogger(__name__)

REPO = pathlib.Path(__file__).resolve().parents[1]
CASES_FILE = REPO / "benchmarks" / "music" / "cases-v1.json"
#: Seconds between samples of memory and GPU.
INTERVAL_S = 0.5
NVIDIA_QUERY = [
    "nvidia-smi",
    "--query-gpu=power.draw,temperature.gpu",
    "--format=csv,noheader,nounits",
]
#: The en dash of a range, as the doc writes it.
DASH = "–"


def mem_available_gib(meminfo: str) -> float:
    """`MemAvailable` from the text of /proc/meminfo, in GiB."""
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise ValueError("no MemAvailable line in meminfo")


def parse_gpu(line: str) -> tuple[float | None, float | None]:
    """(power W, temperature C) from one `nvidia-smi` CSV row; None for `[N/A]`."""

    def number(text: str) -> float | None:
        try:
            return float(text.strip())
        except ValueError:
            return None

    fields = line.strip().split(",")
    if len(fields) != 2:
        return None, None
    return number(fields[0]), number(fields[1])


def song_facts(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Time to first audio and the final status, from a song's events."""
    first_pcm = None
    status = None
    last_elapsed = None
    for event in events:
        last_elapsed = event.get("elapsed", last_elapsed)
        if event.get("event") == "first_pcm" and first_pcm is None:
            first_pcm = float(event["elapsed"])
        if event.get("event") == "status":
            status = event.get("status")
    return {
        "first_audio_s": first_pcm,
        "status": status,
        "song_elapsed_s": last_elapsed,
    }


def read_events(path: pathlib.Path) -> list[dict[str, Any]]:
    """The events of one song; a half-written last line is skipped."""
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def took_pct(wall_s: float, audio_s: float) -> float:
    """Wall time as a percent of the audio's length (100 = real time)."""
    if audio_s <= 0:
        raise ValueError("audio length must be positive")
    return 100.0 * wall_s / audio_s


def inside_repo(path: pathlib.Path, repo: pathlib.Path = REPO) -> bool:
    """True when `path` is in this checkout; audio never goes there."""
    try:
        path.resolve().relative_to(repo.resolve())
    except ValueError:
        return False
    return True


def parse_result(stdout: str) -> dict[str, Any]:
    """The one JSON result of `acemusic run --json`.

    The client pretty-prints it over many lines, so parse the whole output, not
    its last line (the first version of this script did, and lost a trial).
    """
    result = json.loads(stdout)
    if not isinstance(result, dict) or "id" not in result:
        raise ValueError("acemusic printed no song id")
    return result


def output_path(command: Sequence[str]) -> pathlib.Path | None:
    """The output path of an `acemusic run` command, in any of its forms.

    `-o X`, `--output X`, `--output=X` and `-oX` all name it. None when the
    command has none.
    """
    for flag, value in itertools.pairwise(command):
        if flag in ("-o", "--output"):
            return pathlib.Path(value).expanduser()
    for arg in command:
        if arg.startswith("--output="):
            return pathlib.Path(arg.removeprefix("--output=")).expanduser()
        if arg.startswith("-o") and len(arg) > 2:
            return pathlib.Path(arg[2:]).expanduser()
    return None


def git_head(directory: pathlib.Path) -> str | None:
    """`git rev-parse HEAD` in `directory`, with `-dirty` when tracked files changed."""
    try:
        head = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            [
                "git",
                "-C",
                str(directory),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return head + ("-dirty" if dirty else "")


def revisions(engine: pathlib.Path, weights_revision: str) -> dict[str, Any]:
    """The revisions a row was produced with: this script, the engine, the weights.

    `script_sha256` pins the exact file even when the checkout is dirty.
    """
    script = pathlib.Path(__file__).resolve()
    return {
        "harness_head": git_head(REPO),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "engine_revision": git_head(engine.expanduser()),
        "weights_revision": weights_revision,
    }


class Sampler:
    """Sample `MemAvailable`, GPU power and temperature on a thread."""

    def __init__(self, interval: float = INTERVAL_S) -> None:
        self.interval = interval
        self.mem: list[float] = []
        self.power: list[float] = []
        self.temp: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self) -> None:
        self.mem.append(mem_available_gib(pathlib.Path("/proc/meminfo").read_text()))
        try:
            out = subprocess.run(
                NVIDIA_QUERY, capture_output=True, text=True, timeout=5, check=False
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            return
        power, temp = parse_gpu(out.splitlines()[0] if out else "")
        if power is not None:
            self.power.append(power)
        if temp is not None:
            self.temp.append(temp)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self) -> Self:
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=10)
        self.sample()


def append_row(ledger: pathlib.Path, row: dict[str, Any]) -> None:
    ledger = ledger.expanduser()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def run_trial(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        logger.error("no command given after --")
        return 2
    out = output_path(command)
    if out is None:
        logger.error("refusing a command with no -o: acemusic would write into the cwd")
        return 2
    if inside_repo(out):
        logger.error("refusing an output path inside the repository: %s", out)
        return 2
    row: dict[str, Any] = {
        "case": args.case,
        "trial": args.trial,
        **revisions(args.engine, args.weights_revision),
        "command": command,
    }
    baseline = mem_available_gib(pathlib.Path("/proc/meminfo").read_text())
    row["started"] = (
        datetime.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")
    )
    logger.info("trial %s #%d starts: %s", args.case, args.trial, " ".join(command))
    proc: subprocess.CompletedProcess[str] | None
    with Sampler() as sampler:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            proc = None
        wall = time.perf_counter() - t0
    row["wall_s"] = round(wall, 2)
    if proc is None:
        row["status"] = "timeout"
        append_row(args.ledger, row)
        logger.error("trial %s #%d timed out after %.0f s", args.case, args.trial, wall)
        return 1
    if proc.returncode != 0:
        row["status"] = f"exit {proc.returncode}"
        append_row(args.ledger, row)
        logger.error(
            "command exited %d: %s", proc.returncode, proc.stderr.strip()[-2000:]
        )
        return 1
    try:
        result = parse_result(proc.stdout)
        events_path = args.songs.expanduser() / str(result["id"]) / "events.jsonl"
        facts = song_facts(read_events(events_path))
    except (ValueError, OSError) as error:
        row["status"] = f"parse error: {error}"
        append_row(args.ledger, row)
        logger.error("trial %s #%d: %s", args.case, args.trial, error)
        return 1
    audio_s = float(result.get("seconds") or 0.0)
    file = result.get("file")
    row.update(
        {
            "song_id": result["id"],
            "seed": result.get("seed"),
            "file": file,
            "file_bytes": pathlib.Path(file).stat().st_size if file else None,
            "audio_s": audio_s,
            "first_audio_s": facts["first_audio_s"],
            "song_elapsed_s": facts["song_elapsed_s"],
            "status": facts["status"],
            "took_pct": round(took_pct(wall, audio_s), 1) if audio_s > 0 else None,
            "mem_available_start_gib": round(baseline, 2),
            "mem_available_min_gib": round(min(sampler.mem), 2),
            "mem_drop_gib": round(baseline - min(sampler.mem), 2),
            "power_max_w": max(sampler.power, default=None),
            "power_median_w": statistics.median(sampler.power)
            if sampler.power
            else None,
            "temp_max_c": max(sampler.temp, default=None),
            "plan": result.get("plan"),
        }
    )
    append_row(args.ledger, row)
    logger.info(
        "trial %s #%d: %.1f s wall, first audio %s s, %.1f s of audio (took %s%%), "
        "mem drop %.2f GiB, power max %s W, temp max %s C",
        args.case,
        args.trial,
        wall,
        facts["first_audio_s"],
        audio_s,
        row["took_pct"],
        row["mem_drop_gib"],
        row["power_max_w"],
        row["temp_max_c"],
    )
    return 0 if facts["status"] == "complete" else 1


def load_cases(path: pathlib.Path = CASES_FILE) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def case_command(
    acemusic: str,
    case: dict[str, Any],
    seed: int,
    output: pathlib.Path,
    lyrics_file: pathlib.Path | None,
) -> list[str]:
    """The `acemusic run` argv for one case."""
    command = [acemusic, "run", *case["args"]]
    if lyrics_file is not None:
        command += ["--lyrics-file", str(lyrics_file)]
    return [*command, "--seed", str(seed), "--json", "--quiet", "-o", str(output)]


def batch(args: argparse.Namespace) -> int:
    """Every case once per round, `--trials` rounds: a, b, c, a, b, c, ..."""
    data = load_cases(args.cases)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for trial in range(1, args.trials + 1):
        for case in data["cases"]:
            lyrics_file = None
            if case.get("lyrics"):
                lyrics_file = out / f"lyrics-{case['name']}.txt"
                lyrics_file.write_text(case["lyrics"], encoding="utf-8")
            command = case_command(
                str(args.acemusic.expanduser()),
                case,
                int(data["seed"]),
                out / f"{case['name']}-{trial}.flac",
                lyrics_file,
            )
            trial_args = argparse.Namespace(
                case=case["name"],
                trial=trial,
                ledger=args.ledger,
                songs=args.songs,
                engine=args.engine,
                weights_revision=args.weights_revision,
                timeout=args.timeout,
                command=command,
            )
            failures += run_trial(trial_args) != 0
    logger.info("batch done: %d failed trials", failures)
    return 1 if failures else 0


def _range(values: list[float], fmt: str, suffix: str = "") -> str:
    """`median (min–max)`, each formatted with `fmt`."""
    med, low, high = statistics.median(values), min(values), max(values)
    return f"{format(med, fmt)}{suffix} ({format(low, fmt)}{DASH}{format(high, fmt)})"


def summary_table(
    rows: Sequence[dict[str, Any]], labels: dict[str, str] | None = None
) -> str:
    """The Markdown table MUSIC-GEN.md publishes: one line per case.

    Only rows with status `complete` count. Ranges are min–max over the trials.
    Power is the median of the per-trial medians, then the maximum of the
    per-trial maxima.
    """
    labels = labels or {}
    cases: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") == "complete":
            cases.setdefault(str(row["case"]), []).append(row)

    def col(items: list[dict[str, Any]], key: str) -> list[float]:
        return [float(r[key]) for r in items]

    lines = [
        (
            "| case | first audio (s) | wall (s) | audio (s) "
            "| wall as % of the audio's length | peak `MemAvailable` drop (GiB) "
            "| GPU power: median / max (W) | GPU temp max (°C) |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for case, items in cases.items():
        lines.append(
            f"| {labels.get(case, case)} "
            f"| {_range(col(items, 'first_audio_s'), '.2f')} "
            f"| {_range(col(items, 'wall_s'), '.2f')} "
            f"| {statistics.median(col(items, 'audio_s')):.2f} "
            f"| {_range(col(items, 'took_pct'), '.1f', '%')} "
            f"| {max(col(items, 'mem_drop_gib')):.2f} "
            f"| {statistics.median(col(items, 'power_median_w')):.1f} "
            f"/ {max(col(items, 'power_max_w')):.1f} "
            f"| {max(col(items, 'temp_max_c')):.0f} |"
        )
    return "\n".join(lines)


def case_labels(path: pathlib.Path = CASES_FILE) -> dict[str, str]:
    """Case name to the label the doc's table uses."""
    return {str(c["name"]): str(c["label"]) for c in load_cases(path)["cases"]}


def summarize(args: argparse.Namespace) -> int:
    text = args.ledger.expanduser().read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    for line in summary_table(rows, case_labels(args.cases)).splitlines():
        logger.info("%s", line)
    return 0


def _trial_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ledger", type=pathlib.Path, required=True)
    parser.add_argument(
        "--songs",
        type=pathlib.Path,
        required=True,
        help="<the service's --out>/versions, where each song's events.jsonl lives",
    )
    parser.add_argument(
        "--engine",
        type=pathlib.Path,
        required=True,
        help="the engine checkout, for its revision",
    )
    parser.add_argument(
        "--weights-revision",
        required=True,
        help="the Hugging Face revision of the weights",
    )
    parser.add_argument("--timeout", type=float, default=1800.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="time one song")
    run.add_argument("--case", required=True)
    run.add_argument("--trial", type=int, required=True)
    _trial_options(run)
    run.add_argument("command", nargs=argparse.REMAINDER)
    bat = sub.add_parser("batch", help="run the cases file round-robin")
    bat.add_argument("--trials", type=int, default=3)
    bat.add_argument("--acemusic", type=pathlib.Path, required=True)
    bat.add_argument(
        "--out", type=pathlib.Path, required=True, help="where the FLAC files go"
    )
    bat.add_argument("--cases", type=pathlib.Path, default=CASES_FILE)
    _trial_options(bat)
    summ = sub.add_parser("summarize", help="the published table, as Markdown")
    summ.add_argument("--ledger", type=pathlib.Path, required=True)
    summ.add_argument("--cases", type=pathlib.Path, default=CASES_FILE)
    args = parser.parse_args(argv)
    if args.action == "summarize":
        # Plain lines: the output is the Markdown table, pasted as is.
        logs.configure(fmt=logs.PLAIN)
        return summarize(args)
    logs.configure()
    if args.action == "batch":
        return batch(args)
    return run_trial(args)


if __name__ == "__main__":
    raise SystemExit(main())
