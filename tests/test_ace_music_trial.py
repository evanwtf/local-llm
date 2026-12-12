"""Tests for scripts/ace_music_trial.py (#1721)."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import ace_music_trial as amt

MEMINFO = "MemTotal:       127600000 kB\nMemAvailable:   104857600 kB\n"
FIXTURE = ROOT / "tests" / "fixtures" / "ace_music" / "trials-1721.jsonl"
DOC = ROOT / "hardware" / "Cortex-X925-128GB-GB10" / "MUSIC-GEN.md"
WEIGHTS = "24af681c6be59f85cca8213a898de2e0b854ea04"


def test_mem_available_reads_kib_as_gib() -> None:
    assert amt.mem_available_gib(MEMINFO) == pytest.approx(100.0)


def test_mem_available_refuses_meminfo_without_the_line() -> None:
    with pytest.raises(ValueError):
        amt.mem_available_gib("MemTotal: 1 kB\n")


def test_parse_gpu_reads_power_and_temperature() -> None:
    assert amt.parse_gpu("42.17, 61\n") == (42.17, 61.0)


def test_parse_gpu_gives_none_for_not_available() -> None:
    assert amt.parse_gpu("[N/A], 45") == (None, 45.0)
    assert amt.parse_gpu("") == (None, None)


def test_song_facts_takes_the_first_pcm_and_the_last_status() -> None:
    events = [
        {"event": "status", "status": "running", "elapsed": 0.01},
        {"event": "first_pcm", "elapsed": 3.25, "samples": 100},
        {"event": "first_pcm", "elapsed": 9.0, "samples": 100},
        {"event": "status", "status": "complete", "elapsed": 20.5},
    ]
    assert amt.song_facts(events) == {
        "first_audio_s": 3.25,
        "status": "complete",
        "song_elapsed_s": 20.5,
    }


def test_song_facts_without_audio_has_no_first_audio() -> None:
    facts = amt.song_facts([{"event": "status", "status": "failed", "elapsed": 1.0}])
    assert facts["first_audio_s"] is None


def test_read_events_skips_a_half_written_line(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps({"event": "first_pcm", "elapsed": 1.5}) + '\n{"event": "s'
    )
    assert amt.read_events(path) == [{"event": "first_pcm", "elapsed": 1.5}]


def test_took_pct_is_wall_over_audio() -> None:
    assert amt.took_pct(30.0, 60.0) == pytest.approx(50.0)
    assert amt.took_pct(90.0, 60.0) == pytest.approx(150.0)


def test_took_pct_refuses_zero_audio() -> None:
    with pytest.raises(ValueError):
        amt.took_pct(1.0, 0.0)


def test_inside_repo_refuses_paths_in_the_checkout(tmp_path: pathlib.Path) -> None:
    assert amt.inside_repo(ROOT / "benchmarks" / "song.flac")
    assert not amt.inside_repo(tmp_path / "song.flac")


@pytest.mark.parametrize(
    "command",
    [
        ["acemusic", "run", "x", "-o", "/a/b.flac", "--json"],
        ["acemusic", "run", "x", "--output", "/a/b.flac"],
        ["acemusic", "run", "x", "--output=/a/b.flac"],
        ["acemusic", "run", "x", "-o/a/b.flac"],
    ],
)
def test_output_path_reads_every_form(command: list[str]) -> None:
    assert amt.output_path(command) == pathlib.Path("/a/b.flac")


def test_output_path_is_none_without_one() -> None:
    assert amt.output_path(["acemusic", "run", "x", "--json"]) is None


def _trial_options(tmp_path: pathlib.Path) -> list[str]:
    return [
        "--ledger",
        str(tmp_path / "l.jsonl"),
        "--songs",
        str(tmp_path / "versions"),
        "--engine",
        str(tmp_path),
        "--weights-revision",
        WEIGHTS,
    ]


def _run_args(tmp_path: pathlib.Path, *command: str, timeout: str = "60") -> list[str]:
    return [
        "run",
        "--case",
        "c",
        "--trial",
        "1",
        *_trial_options(tmp_path),
        "--timeout",
        timeout,
        "--",
        *command,
    ]


def _rows(tmp_path: pathlib.Path) -> list[dict[str, object]]:
    return [
        json.loads(line) for line in (tmp_path / "l.jsonl").read_text().splitlines()
    ]


@pytest.mark.parametrize("form", ["-o {}", "--output={}", "-o{}"])
def test_run_refuses_audio_inside_the_repo(tmp_path: pathlib.Path, form: str) -> None:
    output = form.format(ROOT / "song.flac").split(" ")
    assert amt.main(_run_args(tmp_path, "true", *output)) == 2
    assert not (tmp_path / "l.jsonl").exists()


def test_run_refuses_a_command_with_no_output(tmp_path: pathlib.Path) -> None:
    # acemusic run --json with no -o writes <title>.flac to the cwd.
    assert amt.main(_run_args(tmp_path, "true", "--json")) == 2
    assert not (tmp_path / "l.jsonl").exists()


FAKE = """
import json, pathlib, sys
out = pathlib.Path(sys.argv[sys.argv.index("-o") + 1])
out.write_bytes(b"x" * 1234)
print(json.dumps({"id": "song1", "seconds": 60.0, "seed": 42, "file": str(out),
                  "plan": {"bpm": 96}}, indent=2))
"""


def test_run_trial_writes_a_full_row(tmp_path: pathlib.Path) -> None:
    song = tmp_path / "versions" / "song1"
    song.mkdir(parents=True)
    events = [
        {"event": "status", "status": "running", "elapsed": 0.0},
        {"event": "first_pcm", "elapsed": 31.5},
        {"event": "status", "status": "complete", "elapsed": 58.0},
    ]
    (song / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    out = tmp_path / "song.flac"
    code = amt.main(_run_args(tmp_path, sys.executable, "-c", FAKE, "-o", str(out)))
    assert code == 0
    (row,) = _rows(tmp_path)
    assert row["case"] == "c"
    assert row["trial"] == 1
    assert row["song_id"] == "song1"
    assert row["seed"] == 42
    assert row["file"] == str(out)
    assert row["file_bytes"] == 1234
    assert row["audio_s"] == 60.0
    assert row["first_audio_s"] == 31.5
    assert row["song_elapsed_s"] == 58.0
    assert row["status"] == "complete"
    assert row["plan"] == {"bpm": 96}
    assert isinstance(row["wall_s"], float)
    assert row["took_pct"] == round(100 * row["wall_s"] / 60.0, 1)
    assert row["weights_revision"] == WEIGHTS
    assert row["engine_revision"] is None  # tmp_path is not a git checkout
    assert row["script_sha256"] == amt.revisions(tmp_path, WEIGHTS)["script_sha256"]
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", str(row["harness_head"]))
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d{4}", str(row["started"]))


@pytest.mark.parametrize(
    ("code", "status"),
    [("import sys; sys.exit(3)", "exit 3"), ("print('not json')", "parse error")],
)
def test_a_failed_trial_still_writes_a_row(
    tmp_path: pathlib.Path, code: str, status: str
) -> None:
    command = [sys.executable, "-c", code, "-o", str(tmp_path / "song.flac")]
    assert amt.main(_run_args(tmp_path, *command)) == 1
    (row,) = _rows(tmp_path)
    assert str(row["status"]).startswith(status)
    assert row["weights_revision"] == WEIGHTS
    assert "wall_s" in row


def test_a_timed_out_trial_writes_a_timeout_row(tmp_path: pathlib.Path) -> None:
    command = [sys.executable, "-c", "import time; time.sleep(5)", "-o", "/x.flac"]
    assert amt.main(_run_args(tmp_path, *command, timeout="0.5")) == 1
    (row,) = _rows(tmp_path)
    assert row["status"] == "timeout"


def test_revisions_name_the_engine_commit_and_a_dirty_tree(
    tmp_path: pathlib.Path,
) -> None:
    def git(*a: str) -> str:
        return subprocess.run(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *a,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "f").write_text("a")
    git("add", "f")
    git("commit", "-q", "-m", "x", "--no-verify")
    head = git("rev-parse", "HEAD")
    assert amt.revisions(tmp_path, WEIGHTS)["engine_revision"] == head
    (tmp_path / "f").write_text("b")
    assert amt.revisions(tmp_path, WEIGHTS)["engine_revision"] == head + "-dirty"


def test_parse_result_reads_pretty_printed_json() -> None:
    stdout = json.dumps({"id": "abc", "seconds": 60.0, "seed": 42}, indent=2) + "\n"
    assert len(stdout.splitlines()) > 1
    assert amt.parse_result(stdout) == {"id": "abc", "seconds": 60.0, "seed": 42}


def test_parse_result_refuses_output_without_an_id() -> None:
    with pytest.raises(ValueError):
        amt.parse_result('{"seconds": 1}')


def _fixture_rows() -> list[dict[str, object]]:
    return [
        json.loads(line) for line in FIXTURE.read_text().splitlines() if line.strip()
    ]


def test_summary_pins_the_published_values() -> None:
    table = amt.summary_table(_fixture_rows(), amt.case_labels()).splitlines()
    assert len(table) == 5
    assert table[2] == (
        "| (a) `--example 009` | 34.84 (34.84\u201334.92) | 294.41 (294.01\u2013295.97) "
        "| 297.52 | 99.0% (98.8\u201399.5) | 0.23 | 17.3 / 43.6 | 66 |"
    )
    assert table[4] == (
        "| (c) custom lyrics, 120 s | 31.73 (31.68\u201331.73) | 114.13 (114.07\u2013114.43) "
        "| 119.80 | 95.3% (95.2\u201395.5) | 0.10 | 17.2 / 39.1 | 65 |"
    )
    assert "faster" not in "\n".join(table)


def test_doc_table_is_the_summary_of_the_fixture() -> None:
    table = amt.summary_table(_fixture_rows(), amt.case_labels())
    assert table in DOC.read_text()


def test_summary_leaves_out_failed_trials() -> None:
    labels = amt.case_labels()
    failed = {"case": "example-009", "status": "exit 1", "wall_s": 1.0}
    assert amt.summary_table([*_fixture_rows(), failed], labels) == amt.summary_table(
        _fixture_rows(), labels
    )


def test_summarize_prints_plain_markdown() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ace_music_trial.py"), "summarize",
         "--ledger", str(FIXTURE)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout  # fmt: skip
    assert out == amt.summary_table(_fixture_rows(), amt.case_labels()) + "\n"


def test_doc_lyrics_are_the_cases_file_lyrics() -> None:
    lyrics = next(c["lyrics"] for c in amt.load_cases()["cases"] if c.get("lyrics"))
    assert f"```text\n{lyrics}```" in DOC.read_text()


def test_case_command_builds_the_published_lines() -> None:
    cases = {c["name"]: c for c in amt.load_cases()["cases"]}
    command = amt.case_command(
        "acemusic", cases["example-009"], 42, pathlib.Path("o.flac"), None
    )
    assert command == [
        "acemusic", "run", "--example", "009", "--seed", "42", "--json", "--quiet", "-o", "o.flac",
    ]  # fmt: skip
    lyrics = amt.case_command(
        "acemusic",
        cases["lyrics-120"],
        42,
        pathlib.Path("o.flac"),
        pathlib.Path("l.txt"),
    )
    assert lyrics[lyrics.index("--lyrics-file") + 1] == "l.txt"
    assert lyrics[lyrics.index("--duration") + 1] == "120"


def test_batch_runs_the_cases_round_robin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, int]] = []

    def fake(args: argparse.Namespace) -> int:
        seen.append((args.case, args.trial))
        return 0

    monkeypatch.setattr(amt, "run_trial", fake)
    argv = ["batch", "--trials", "2", "--acemusic", "acemusic", "--out", str(tmp_path)]
    assert amt.main([*argv, *_trial_options(tmp_path)]) == 0
    names = ["example-009", "instrumental-60", "lyrics-120"]
    assert seen == [(n, t) for t in (1, 2) for n in names]
    lyrics = amt.load_cases()["cases"][2]["lyrics"]
    assert (tmp_path / "lyrics-lyrics-120.txt").read_text() == lyrics
