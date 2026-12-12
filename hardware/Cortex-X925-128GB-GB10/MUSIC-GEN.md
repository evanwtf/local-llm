# ACE Music V1 Flash text-to-music on one DGX Spark

A use case beyond coding agents, after video generation (#385, #1412):
text-to-music (#1721; operator, 2026-12-12). This
page records how ACE Music V1 Flash was installed on **the DGX Spark head**
(GB10, 128 GB unified) and what it measured on 2026-12-12. It is a screen:
three cases, three trials each, on one Spark.

## What ran

| part | version |
|---|---|
| engine | `ACE-Music/ACE-Music-V1-Flash` @`bcd16f8446` (= tag `v0.1.1`), from source; the code is Apache-2.0 |
| weights | `ACE-Music/ACE-Music-V1-Flash` @`24af681c6b` on Hugging Face: `lm/` (BF16), `dit/`, `decoder/`, `drafter/` (12.71 GiB, sha256 checked); the weights are under the "ACE Music v1 Flash Community License" (Hub `license: other`), not Apache-2.0 |
| Python | 3.13.15, the engine's `uv.lock`: torch 2.14.0+cu130, vLLM 0.34.0, transformers 5.20.2, flashinfer-python 0.7.3, flash-linear-attention 0.6.0, triton 3.8.0 |
| CLI and service | `acemusic` 0.1.1, built with `cargo build --release --locked` (Rust 1.99.1) |
| system | driver 580.178.04, CUDA 13.0, kernel 7.0.0-1025-nvidia; torch sees the GB10 as `(12, 1)` |
| backends | language model on **vLLM** (BF16, no drafter, FLASH_ATTN); DiT and audio decoder on **PyTorch CUDA** |

vLLM was the documented NVIDIA path and it installed from PyPI's aarch64
wheels with no change, so the `--lm-backend transformers` fallback was not
needed.

## Install, as it ran

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash.git ~/ace-music-v1-flash
cd ~/ace-music-v1-flash && git checkout bcd16f844619e1e64dbceabc0e8018a17cb61d8d
uv sync --frozen --python 3.13 --extra pytorch --extra vllm
cargo build --release --locked
export REV=24af681c6be59f85cca8213a898de2e0b854ea04
hf download ACE-Music/ACE-Music-V1-Flash --revision $REV --local-dir models \
  --include 'lm/*' 'lm/loop/*' 'dit/*' 'dit/tokenizer/*' 'decoder/*' 'drafter/*' config.json
hf download ACE-Music/ACE-Music-V1-Flash --revision $REV --local-dir models \
  lm/chat_template.jinja lm/config.json lm/model.safetensors lm/preprocessor_config.json \
  lm/processor_config.json lm/tokenizer.json lm/tokenizer_config.json
```

The second command is needed: with these patterns the first one fetched
`lm/loop/` but none of the files directly in `lm/`.

**The service finds no GPU on a GB10.** `acemusic hardware` prints "GPU none
found": `nvidia-smi` reports `memory.total` as `[N/A]` on unified memory, and
the parser skips that row. So the service chooses no plan. Give it the plan
for a card above 24 GB by hand, with a smaller vLLM share: on unified memory
the share is of the whole 121 GiB pool.

```sh
ACEMUSIC_PYTHON=$PWD/.venv/bin/python ACEMUSIC_AUTO_CONFIG=0 \
  ./target/release/acemusic serve --models models --out ~/ace-music-out/songs \
  --backend pytorch --lm-backend vllm --precision bf16 \
  --kv-cache-memory-bytes 4294967296 --gpu-memory-utilization 0.3
```

Run it as a `systemd-run --user --property=KillMode=process` unit. The first
start took 2 min 17 s to load both workers (vLLM `torch.compile` is most of
it), then about 60 s for the built-in warmup song.

Stop it with `acemusic service stop` (with `ACEMUSIC_HOST` set to its
address). A unit stop under `KillMode=process` signals only the main
process, so the Python workers can outlive it. Then check that
`MemAvailable` comes back to about 115 GiB; on 2026-12-12 it read
115.43 GiB after the stop.

## Method

- One service, models resident, one song at a time, in round-robin order:
  a, b, c, then a, b, c twice more. Each trial is one `acemusic run` command,
  timed by [`scripts/ace_music_trial.py`](../../scripts/ace_music_trial.py).
- With one seed, each case is one song made three times; the trials measure
  timing spread only.
- **First audio** is the `first_pcm` event's `elapsed` in the song's
  `events.jsonl`: seconds from the song's start in the service to the first
  streamed PCM. **Wall** is the client command's wall time.
- `MemAvailable`, GPU power and temperature are sampled every 0.5 s during
  the trial. The memory drop is measured from the value at the trial's start,
  with the service already resident.
- The cases are in
  [`benchmarks/music/cases-v1.json`](../../benchmarks/music/cases-v1.json).
  (a) is the README's built-in example; the model picks its length.
- Nothing else ran on the head: no download, copy or other model server
  (the Ollama daemon was up and idle, with no model on the GPU).

### The commands, as they ran

Trial `N` of each case, with the service at `ACEMUSIC_HOST`:

```sh
acemusic run --example 009 --seed 42 --json --quiet -o ~/ace-music-out/example-009-N.flac
acemusic run "Warm jazz piano trio, brushed drums, upright bass, relaxed late-night club, instrumental" --duration 60 --seed 42 --json --quiet -o ~/ace-music-out/instrumental-60-N.flac
acemusic run "Upbeat indie pop, bright female vocal, jangly guitars, 120 BPM" --lyrics-file lyrics.txt --duration 120 --seed 42 --json --quiet -o ~/ace-music-out/lyrics-120-N.flac
```

`lyrics.txt` for case (c), byte for byte (it ends with a newline):

```text
[Verse]
Fans are humming in the quiet room
Two small boxes glowing through the gloom
Every token falls like summer rain
Run the tests and try it all again

[Chorus]
Green lights, green lights, carry me home
Local and steady, we run on our own

[Verse]
Logs are scrolling past the midnight hour
Ninety watts of borrowed power
When the suite goes green we sing along
Every failure turns into a song

[Chorus]
Green lights, green lights, carry me home
Local and steady, we run on our own
```

To rerun all nine, with the service up (`batch` writes the lyrics file
itself and puts the flags in a different order, which `acemusic` ignores):

```sh
export ENGINE=~/ace-music-v1-flash OUT=~/ace-music-out
uv run python scripts/ace_music_trial.py batch --trials 3 \
  --acemusic $ENGINE/target/release/acemusic --engine $ENGINE \
  --weights-revision 24af681c6be59f85cca8213a898de2e0b854ea04 \
  --out $OUT --songs $OUT/songs/versions --ledger ~/bench-logs/ace-1721/trials.jsonl
uv run python scripts/ace_music_trial.py summarize --ledger ~/bench-logs/ace-1721/trials.jsonl
```

## Results

Medians of 3 trials, with the range (min–max). 2026-12-12T14:43-0500 to
15:07-0500. The table is the output of `ace_music_trial.py summarize` for
the nine rows, which are committed in
[`tests/fixtures/ace_music/trials-1721.jsonl`](../../tests/fixtures/ace_music/trials-1721.jsonl)
(without the local file paths). Those rows ran with the engine at
`bcd16f8446` and the weights at `24af681c6b`. The timing script was not on
any commit at the time: it was uncommitted in a worktree on `9493839e`. Its
later edits did not change what it measures (see the commit that added this
note). Rows written after that commit carry the three revisions themselves.

| case | first audio (s) | wall (s) | audio (s) | wall as % of the audio's length | peak `MemAvailable` drop (GiB) | GPU power: median / max (W) | GPU temp max (°C) |
|---|---|---|---|---|---|---|---|
| (a) `--example 009` | 34.84 (34.84–34.92) | 294.41 (294.01–295.97) | 297.52 | 99.0% (98.8–99.5) | 0.23 | 17.3 / 43.6 | 66 |
| (b) instrumental, 60 s | 31.48 (31.47–31.53) | 58.33 (58.27–58.39) | 59.92 | 97.3% (97.2–97.4) | 0.27 | 17.2 / 41.5 | 65 |
| (c) custom lyrics, 120 s | 31.73 (31.68–31.73) | 114.13 (114.07–114.43) | 119.80 | 95.3% (95.2–95.5) | 0.10 | 17.2 / 39.1 | 65 |

- **It runs just inside real time.** Each song took 95–99% of its own
  length to make. The music stage's `stage_end` events give 26.9–27.0 music
  tokens/s for (a), 30.0 for (b) and 28.6 for (c). The audio needs 25
  frames/s, so the language model sets the pace.
- **First audio comes after about 31–35 s.** That is close to the time to
  sample the first 768-frame window (30.7 s of audio) at that rate, plus
  the plan: 6.15–6.16 s for (a), 4.8 s for (b) and 4.6 s for (c), from the
  plan stage's `stage_end` events. It does not shrink for a shorter song.
- **Memory: about 25.8 GiB while resident.** `MemAvailable` read 115.43 GiB
  with the service stopped and 89.64 GiB with it loaded and idle. A song
  added at most 0.27 GiB on top.
- **The GPU does the work.** Power rose from the 4.1–4.2 W idle floor to a
  median of 17.2–17.3 W and peaks of 38–44 W in every trial; the temperature
  peaked at 63–66 °C.
- **A fixed seed repeats exactly.** The three FLAC files of each case are
  byte-identical (sha256).
- The audio (9 FLAC files, 11.5 MB for 60 s, 24.1 MB for 120 s, 58.3 MB for
  297.5 s) stays on the head, outside the repository. Nobody listened for
  quality; this screen measures speed and memory only.

Not measured: the drafter on NVIDIA (`acemusic setup --with-drafter`), the
INT8, FP8 or MXFP8 language models (not downloaded), more than one song at a
time (`--concurrency`), and the M5 Max's MLX path.
