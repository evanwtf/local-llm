# scripts/videogen/

Tools that make the reference material for the video-generation judge
([#1402](https://github.com/evanwtf/local-llm/issues/1402),
[#1404](https://github.com/evanwtf/local-llm/issues/1404)). Each model gets a
prompt written from a real reference clip. The judge scores the model's output
against that clip, so a rerun must give the same clip and the same frames.

**Clips and frames never go in this repository.** The repository is public. The
source videos are the operator's own, and a phone video can carry its GPS
position in a tag. Keep every clip, frame and `first.png` in
`~/bench-logs/videogen/`. Only code, prompts, checklists, names and hashes go
in git. Four guards hold this rule:

- Both scripts refuse an output path inside any git work tree.
- `.gitignore` ignores the video extensions (`mp4`, `mov`, `m4v`, `mkv`,
  `webm`, `avi`, `heic`, `heif`, `avif`, `3gp`, `mts`, `m2ts`, `hevc`, `y4m`)
  in any letter case, and images under `benchmarks/videogen/`.
- The `refuse-video-files` pre-commit hook refuses a commit that stages one of
  those files, even with `git add -f`.
- `tests/test_no_media_files.py` reads the first bytes of every tracked file
  and refuses video and image content, whatever the file name. The pre-push
  hook and CI both run it.

The frozen prompts and checklists are in
[`benchmarks/videogen/prompts/v1.json`](../../benchmarks/videogen/prompts/v1.json).
Do not edit v1. A change is a new version file.
[`benchmarks/videogen/refs-v1.json`](../../benchmarks/videogen/refs-v1.json)
records how each v1 reference clip was cut, and the sha256 of the clip and of
every frame `frames.py` makes from it.

## The scripts

| script | what it does |
|---|---|
| `cut.py` | Cuts a window from a source video, crops it if you ask, and re-encodes it to 1920x1080 at 30 fps (libx264, CRF 14, 8 threads). It removes audio, every tag and every chapter. `--strip-only` does the same with no re-encode. It writes to a `.partial` file first and reads the tags back with ffprobe. Only a clean file gets the output name. It also writes `<out>.json`: the source name, the window, the crop, the ffmpeg version, the argv, the CPU architecture and the output sha256. |
| `frames.py` | From a clip, writes one frame per second (`s01.jpg`, ...; 1280 px wide), `first.png` (the first frame, the image-to-video input), `strip.jpg` (the busiest 2 s at 4 fps, 640 px wide, tiled 4x2, with the clip time on each tile) and `meta.json` (the parameters, the versions and the sha256 of every output). The busiest 2 s is the window with the largest sum of per-frame luma change (ffmpeg `signalstats` YDIF). |
| `generate.py` | Makes one clip: one `POST /v1/videos/sync` to a vLLM-Omni server, with the prompt from `prompts/v1.json` and every other field from [`benchmarks/videogen/arms-v1.json`](../../benchmarks/videogen/arms-v1.json). An I2V arm attaches `frames/<clip>/first.png`, and the script refuses a frame whose sha256 differs from `refs-v1.json`. It refuses a server that serves another model, and a GPU that does not fall to idle within 120 s. It writes `clip.mp4` and `run.json`: the request, the server block, the seed, start and end, wall seconds, outlet energy (Wh), mean and peak GPU power, peak memory, what ffprobe found, the node role and the output sha256. A failure, a clip unlike the arm included, writes `run.json` with the error, leaves no `clip.mp4`, and exits 1. |
| `batch.py` | Runs `generate.py` for every clip and seed of one arm, in a fixed order. It skips a run whose `run.json` is good, stops at the first failure, and then runs `frames.py` on each clip. |
| `serve.py` | Logs, or with `--start` launches, the exact vLLM-Omni server command for one model, from the `servers` block of `arms-v1.json`. It refuses a `--boundary-ratio` flag. `--exec` makes the process become the server, for a systemd service (#1559). |
| `make_clip.py` | Makes one clip from your own prompt on the always-loaded video server (#1559). The request is the arm whose unit holds the head's claim (FastWan, or A14B after #1592; `--arm` names one), with a random seed unless `--seed` gives one. By default an LLM on the worker node rewrites the prompt first (#1566); a failed rewrite falls back to the raw prompt, and `--no-rewrite` turns it off. It refuses a prompt over 512 tokens, counted with the server's own tokenizer code. It writes the clip and one line in `clips.jsonl` per call. |
| `extend_prompt.py` | Rewrites a short prompt into Wan2.2's long form with a local LLM on an OpenAI-compatible endpoint, with Wan2.2's own text-to-video system prompt (#1562). `--system v2` uses that prompt with one inserted rule (#1567). It turns thinking off and logs one line per rewrite, with the variant and its sha256. |
| `rewrite_ab.py` | The prompt-rewrite A/Bs: two arms, each the raw prompt or a rewrite with system prompt v1 or v2. `--ab rewrite-ab-v1` is raw against rewrite v1 (#1562); `--ab rewrite-ab-v2` is rewrite v1 against rewrite v2 (#1567). It stores one rewrite per prompt, seed and rewrite arm, makes both arms' clips per prompt and seed through `make_clip.py` in the layout `judge.py` reads, and reports the paired result of each blind pass. |
| `lora_check.py` | Fails closed unless a Wan A14B server fused both 4-step LoRA files: exactly two `N lora keys loaded into WanTransformer3DModel` lines with N > 0, and no miss or skip line (#1585 M6). `a14b_ab.py` uses it on the worker's log; the A14B unit runs it as an `ExecStartPost`, on the journal of that start (#1592). |
| `t5_count.py` | Counts prompt tokens with the server's own tokenizer code. `make_clip.py` runs it with the vLLM-Omni venv's python. |
| `a14b_ab.py` | Wan2.2-T2V-A14B with the 4-step LoRA against FastWan on the #1567 stored rewrites (#1585). `claim` and `release` take and drop the worker's session claim. `run` makes the 30 A14B clips from the stored rewrites and seeds, with no new rewrite, after it checks the frozen prereg, the inputs' sha256, a clean commit, the claim and the LoRA lines in the server log; `--dry-run` lists the 30 jobs and sends nothing. `analyze` pairs two blind passes by prompt and seed and prints the prereg's verdict and numbers. |
| `paired_stats.py` | The exact two-sided sign test and Wilcoxon signed-rank test, with the standard library only (#1562). |
| `outlet.py` | Reads a node's smart plug from InfluxDB over a window, in chunks under Grafana's point cap, and integrates it to Wh. It says whether the readings cover the window. |
| `gallery.py` | Builds a static web gallery of every clip in `~/bench-logs/videogen/gallery/` (#1413). It groups the clips by prompt: the reference clip first, then each arm and seed. It links the videos with symlinks and does not copy them. `batch.py` runs it after each clip. |
| `metrics.py` | Writes the clips' throughput, time, energy and memory from each `run.json` to `videogen.prom` in node_exporter's textfile directory, for Prometheus (#1406). `batch.py` runs it after each clip. |
| `judge.py` | `blind` copies each scored run's frames into folders with random ids, writes one judge prompt per clip, and writes the key outside the folders. `ingest` checks a judge reply and writes the score files the gallery reads (#1406). |
| `gallery_serve.py` | Serves the gallery at `:8043` behind a login, read-only, with HTTP Range so a browser can seek in a video. It checks the `Host` header and sends the page's CSP. `set-password` writes the credentials file. |
| `gallery_auth.py` | The login gate's parts: the YAML credentials file (scrypt hash, session secret, mode 0600), the signed session cookie, the client address behind a trusted proxy, and the lockout after failed logins. |
| `imagegen.py` | The image arms (#1424): one `POST /v1/images/generations` (text-to-image, JSON) or `POST /v1/images/edits` (an edit, a form with one or more input images) per run. It writes `image.png` and `run.json`. `generate.py` and `batch.py` call it for an image arm; it has no CLI of its own. |
| `common.py` | Shared code: the default output root, the guard on output paths, the ffmpeg runner, the prompt name, and the PNG size reader. |

Both scripts need `ffmpeg` and `ffprobe` on `PATH`. `frames.py` also needs the
DejaVu Sans font (`fonts-dejavu-core` on Debian and Ubuntu).

## Commands

Set the variables, then paste the commands. `START` and `DUR` are in seconds.
`CROP` is `W:H:X:Y` in source pixels.

```sh
export VG=~/bench-logs/videogen
export SRC=$VG/source/IMG_0001.MOV
export NAME=dog-a
export START=12.0
export DUR=8.0

# Cut, strip and re-encode the reference clip.
uv run python scripts/videogen/cut.py "$SRC" "$VG/ref/$NAME.mp4" \
    --start "$START" --duration "$DUR"

# The same, cropped to 16:9 from a portrait source. --overwrite replaces the
# clip from the line above; without it, cut.py refuses an existing output.
export CROP=1080:608:0:700
uv run python scripts/videogen/cut.py "$SRC" "$VG/ref/$NAME.mp4" \
    --start "$START" --duration "$DUR" --crop "$CROP" --overwrite

# Only remove audio, tags and chapters, with no re-encode.
uv run python scripts/videogen/cut.py "$SRC" "$VG/source/$NAME-stripped.mov" --strip-only

# Extract frames. The default output is $VG/frames/$NAME/.
uv run python scripts/videogen/frames.py "$VG/ref/$NAME.mp4"
```

`frames.py` refuses a directory that holds an earlier run's outputs. Add
`--overwrite` to replace them.

## Generating the arms (#1406, #1407)

`arms-v1.json` holds the fixed settings of the four arms (`h3-t2v`, `h3-i2v`,
`wan-t2v`, `wan-i2v`), the seeds (1, 2, 3), a fallback size per model, and
one `servers` block per model. Each value names its source in the file. The
file is `locked` (2026-11-17), after one timing probe per model. Its `locked`
block records the probes and the verdict: H3 keeps 1280x704, and both Wan
arms use 832x480, because 1280x720 took about 2.3 h per clip. The two models
are compared at different resolutions, so the report names each model's size
beside every score. A change is a new version file, not an edit.
`generate.py` and `batch.py` refuse a scored run from a file that is not
locked; `--allow-draft` overrides this, and such a clip does not count.

**Start each server with `serve.py`.** H3 runs on the head (:8040) and Wan 2.2
on the worker (:8041) (#1405). The `servers` block holds the exact command:
the env, the memory scope and the argv. Two parts of it matter most:

- `VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200`. The default is 600 s, which is shorter
  than one 50-step H3 clip.
- `--served-model-name` with the Hugging Face id. Each request names that
  model, and `generate.py` reads `/v1/models` first and refuses a server that
  serves another model.

The Wan server must not set `--boundary-ratio`. A value set at startup
overrides the `boundary_ratio` in each request, so `wan-t2v` (0.875) and
`wan-i2v` (0.9) would both get the startup value. `serve.py` and the arms
check refuse it. Run `serve.py` on the node that the block names. If that
node has no checkout, run it without `--start` on the head, and run the
logged line on the node over ssh.

Before each request, `generate.py` waits for the node's GPU to fall to the
idle floor (20 W, from `scripts/heartbeat.py`). It reads the power once a
second for up to 120 s, because the GPU still draws its working power for a
few seconds after the last clip ends. If the GPU is still above the floor
after 120 s, another job is running, so the script refuses: the clip's time
and energy would include that job. If the power cannot be read, it warns and
goes on. `run.json` records the passing reading, the wait and every reading. The I2V arms need the first frames, so run
`frames.py` on the three reference clips first.

```sh
export VG=~/bench-logs/videogen
# Replace HEAD_HOST with the head's name.
export H3=http://HEAD_HOST:8040
export WAN=http://10.0.0.2:8041

# Log the exact server command (on the head), or start it.
uv run python scripts/videogen/serve.py --model h3
uv run python scripts/videogen/serve.py --model h3 --start
# On the worker: wan-t2v first, then wan-i2v for the I2V arm.
uv run python scripts/videogen/serve.py --model wan-t2v --start

# One timing probe per model. It writes to $VG/probe/ and is not scored.
uv run python scripts/videogen/generate.py --arm h3-t2v --clip dog-a --seed 1 \
    --server "$H3" --probe
uv run python scripts/videogen/generate.py --arm wan-t2v --clip dog-a --seed 1 \
    --server "$WAN" --probe

# The same probe at the fallback size.
uv run python scripts/videogen/generate.py --arm wan-t2v --clip dog-a --seed 1 \
    --server "$WAN" --probe --fallback

# One scored clip, into $VG/out/<arm>/<clip>-s<seed>/.
uv run python scripts/videogen/generate.py --arm h3-i2v --clip dog-b --seed 2 \
    --server "$H3"

# A whole arm: 3 clips x 3 seeds, then frames into $VG/frames-out/<arm>/.
uv run python scripts/videogen/batch.py --arm h3-t2v --server "$H3"
uv run python scripts/videogen/batch.py --arm wan-t2v --server "$WAN"
```

**What makes a clip count.** ffprobe must find the arm's frame count (H3 124,
Wan 81), the width and height sent, and the fps sent. H3 must also have an
audio stream. A mismatch fails the run. `batch.py` counts a run as done only
when its clip still has the recorded sha256, its request and server block
match the arms file, the file was locked (or `--allow-draft`), and the outlet
energy is complete.

**Power and memory.** During the request, a thread reads the GPU power from
the node's DCGM exporter (`:9400`) and MemAvailable from its node_exporter
(`:9100`) once a second. It reads them on the `--server` host; pass
`--metrics-host` if the exporters answer on another name. Peak memory is
MemTotal minus the lowest MemAvailable, for the whole node.

**Outlet energy.** The outlet meter is a smart plug that Home Assistant
records into InfluxDB about every 5 s. After the request, `outlet.py` reads
the plug's readings for the request window through `gcx` and integrates them.
Grafana refuses an answer over 1,000 points (about 83 minutes of readings),
so it reads in chunks of 60 minutes. A `gcx` error is an error, not an empty
answer. The reading is complete only when readings cover both ends of the
window and no gap is over 30 s. An incomplete reading keeps its partial Wh
under `outlet`, and the top-level `energy_wh` is null. The arm's server
`node` (`head` or `worker`) picks the plug; `--node` overrides it. `gcx`
needs `~/.config/gcx/token`.

## The few-step arms (#1412)

[`fast-arms-v1.json`](../../benchmarks/videogen/fast-arms-v1.json) holds the
two few-step video arms for the meme-bot screen. It uses the same prompts,
clips and seeds as `arms-v1.json`. The file is `locked` (2026-11-28), after
one timing probe per model. Its `locked` block records the probes: dog-a,
seed 1, FastWan in 105.4 s and Wan with the LoRA in 115.8 s. Both arms keep
their primary size. A change is a new version file, not an edit.

| arm | server (node, port) | settings |
|---|---|---|
| `fastwan-t2v` | `fastwan` (head, :8040) | FastWan2.2-TI2V-5B, BF16. 1280x704, 121 frames at 24 fps, 3 DMD steps |
| `wan-t2v-4step` | `wan-t2v-4step` (worker, :8041) | Wan 2.2 T2V A14B with the lightx2v 4-step distill LoRA, BF16. 832x480, 81 frames at 16 fps, 4 Euler steps at shift 5.0, guidance 1.0 |

Three facts from the vLLM-Omni 0.32.0 source set these arms. The file's
`verified_against` block cites each one.

- The server runs FastWan's three DMD timesteps (1000, 757, 522) for every
  request. The step count in the request does not change them.
- `--lora-backend distill` fuses the LoRA after the weights load, and online
  quantization runs during the load. FP8 fails at startup; INT8 can drop the
  LoRA on square layers with no error.
  [vllm-project/vllm-omni#10162](https://github.com/vllm-project/vllm-omni/pull/10162)
  (open) would refuse both. The `wan-t2v-4step` server runs BF16, and
  `generate.check_server` refuses a block that sets `--lora-backend distill`
  with `-q`, `--quantization` or `--diffusion-quantization-config`, in
  either `-` or `_` spelling. A pre-quantized checkpoint does not show in
  the argv, so a server block must name an unquantized one.
- `--lora-path` takes the high-noise file first, then the low-noise file.

Put the weights on the node that runs the server:
`~/models/FastWan2.2-TI2V-5B-FullAttn-Diffusers` on the head, and the two
T2V LoRA files in `~/models/Wan2.2-Distill-Loras/` on the worker, beside the
base model.

```sh
# Replace HEAD_HOST with the head's name.
export FAST=http://HEAD_HOST:8040
export WAN4=http://10.0.0.2:8041

uv run python scripts/videogen/serve.py --model fastwan --start
uv run python scripts/videogen/serve.py --model wan-t2v-4step --start --host 10.0.0.2

uv run python scripts/videogen/generate.py --arm fastwan-t2v --clip dog-a --seed 1 \
    --server "$FAST" --probe
uv run python scripts/videogen/generate.py --arm wan-t2v-4step --clip dog-a --seed 1 \
    --server "$WAN4" --probe
```

**Check that the LoRA loaded before you count a `wan-t2v-4step` result or
lock the file.** The server log on the worker must hold two `lora keys
loaded` lines, one per expert, each with a count above zero, and no
`Missing loading lora key` or `Skip LoRA` line (`vllm_omni/diffusion/lora/loader.py:330-336`
and `:508-513` in 0.32.0). Without them the server runs the base weights at
4 steps, and the clip measures nothing.

```sh
grep -E 'lora keys loaded|Missing loading lora key|Skip LoRA' ~/bench-logs/videogen/logs/wan-t2v-4step-omni.log
```

`run.json` records the arm's `lora` (repo, revision and files) and its
`precision` at the top level.

## FastWan server and make_clip.py (#1559)

`systemd/local-llm-videogen-fastwan.service` keeps the `fastwan` server
(the `fastwan-t2v` arm) loaded on the head, at `:8040`.
`make_clip.py` sends it one prompt and saves the clip.

**While the unit runs, it holds the machine.** It takes a machine claim
(`scripts/machine_claim.py`) on the server's pid. No benchmark can start on
the head, and two-node benchmarks cannot run. `dgx_server.py start` and
`serve.py --start` refuse to start a second server on the head.
`machine_state.py` shows the server as the occupant:

```
Currently on GPU: FastWan video server, always loaded (#1559) pid N, 39.4 GiB for 2h5m
```

The claim is not an orphan, even though its lock records a pid that has
exited. Never delete its lock file, and never stop the server. Only the
operator stops the unit.

The unit does not start unless the machine is free. It tries again after
30 s, and stops after 3 tries (about 60 s).

Install and start it once, on the head, as the operator's user (linger
must be on). The model must be at
`~/models/FastWan2.2-TI2V-5B-FullAttn-Diffusers`, and vLLM-Omni 0.32.0 at
`~/venvs/vllm-omni-0.32.0`.

```sh
export REPO=~/git/local-llm
export UNIT=local-llm-videogen-fastwan.service

cd "$REPO" && uv sync
cp "$REPO/systemd/$UNIT" ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now "$UNIT"

# The model takes 115-148 s to load. It is ready when this lists it.
curl -s http://127.0.0.1:8040/v1/models
uv run python scripts/machine_state.py

# The server log goes to the journal.
journalctl --user -u "$UNIT" -n 50 --no-pager
```

Make a clip. A clip takes about 108 s. The script waits 300 s at most
(`--timeout`).

```sh
export CLIPS=~/bench-logs/videogen/clips
export PROMPT="a corgi in sunglasses surfs a wave at sunset"

uv run python scripts/videogen/make_clip.py "$PROMPT"
uv run python scripts/videogen/make_clip.py "$PROMPT" --seed 7
tail -n 1 "$CLIPS/clips.jsonl"
```

- The size, frames, fps and steps come from the locked arm. Only the
  prompt and the seed change.
- A prompt has at most 512 tokens, the end token included (511 tokens of
  text). The text encoder reads 512 and drops the rest without a word. The
  count uses the server's own tokenizer code: `t5_count.py` runs with the
  vLLM-Omni venv's python (beside the block's `vllm`), offline, loads the
  model's tokenizer as the pipeline does, and cleans the text as the
  pipeline does (whitespace collapsed, `</s>` added). Without that venv or
  the model directory, or if the counter fails or takes over 60 s, the
  script refuses: it cannot prove the prompt fits. A rewrite of 80-150
  English words is far over 500 characters but well under 512 tokens.
- A prompt that is not valid UTF-8 (a lone surrogate) is refused.
- `--prompt-file FILE` reads a long prompt from a file. `--source-prompt`
  logs the short prompt that a rewrite came from. Both mark a stored
  rewrite, so add `--no-rewrite` (#1566): without it, the LLM rewrites the
  rewrite, and `--source-prompt` is refused.
- The script refuses to send unless the unit's claim holds the machine.
  Port 8040 is also H3's, and a clip must never go to a benchmark server.
- Each call writes one line to `clips.jsonl`: the time, `prompt` (the
  prompt sent to FastWan) and its token count, `raw_prompt` (the prompt as
  given), `source_prompt` (the short prompt that `prompt` was rewritten
  from, or null), the rewrite fields (see the next section), the seed, the
  arm, the model and its revision, the server and its vLLM version, the
  generate seconds, the server's own seconds, the bytes, the file, the
  outcome and the error. The clip is `<time>-s<seed>.mp4` in the
  same directory; the time has milliseconds, and an existing clip is never
  replaced.
- `server_down` means no answer from `/v1/models`: the unit is stopped, or
  the model is still loading. `timeout` means no clip in time. The server
  keeps working on that clip, so the next request waits behind it.
- Exit codes: 0 a clip, 1 a failed request, 2 refused before any request.

**Stop the unit only when the operator asks.** A benchmark needs the
machine, but the operator decides when the clips stop. The stop releases
the claim. Start the unit again when the operator says so.

```sh
systemctl --user stop "$UNIT"
uv run python scripts/machine_state.py      # FREE, before you start the benchmark

# When the operator says to start it again:
systemctl --user reset-failed "$UNIT"
systemctl --user start "$UNIT"
```

`disable` keeps the unit stopped after a reboot. If a reboot leaves the
claim behind, the next start of the unit releases it. Only the unit's own
identity can release it.

**A two-node run needs both always-loaded units stopped**: this one on the
head, and `local-llm-videogen-rewrite.service` on the worker (#1566). Four
launchers read the worker's claim first (`scripts/worker_claim.py`, #1568):
`vllm_two_node.py start`, `inkling2_two_node.py start`, `ling31_two_node.py
start` and `prepare --rank 1`, and `tensorfold_native_two_node.py start`.
Each refuses while the worker unit, or any other claim, holds the worker,
and the refusal names the unit. Each also refuses when it cannot read the
claim; a worker checkout older than `machine_claim.py status --json` needs
a `git pull`. A recipe's own `start.sh` does not check: run
`uv run python scripts/worker_claim.py` before it (exit 0 means free). No
launcher checks the head. Check both nodes before the run. These commands
were not run when this section was written.

```sh
export REPO=~/git/local-llm
export WORKER=10.0.0.2      # the worker's fabric address
export REWRITE_UNIT=local-llm-videogen-rewrite.service
export VIDEO_UNIT=local-llm-videogen-fastwan.service   # or ...-a14b.service: the enabled one (#1592)

systemctl --user stop "$VIDEO_UNIT"
ssh "$WORKER" systemctl --user stop "$REWRITE_UNIT"
cd "$REPO" && uv run python scripts/machine_state.py                     # FREE on the head
ssh "$WORKER" "cd ~/git/local-llm && ~/.local/bin/uv run python scripts/machine_state.py"   # FREE on the worker

# On the operator's word only: tell the heartbeat the operator ordered the stop
# (#1579). Quote the operator in "reason"; "until" is at most 24 h ahead.
uv run scripts/cluster_heartbeat.py --set '{"units_stopped": {"units": ["'"$VIDEO_UNIT"'", "'"$REWRITE_UNIT"'"], "reason": "operator: \"<their words>\"", "until": "<ISO 8601 with offset>"}}'

# When the operator says to start them again:
systemctl --user start "$VIDEO_UNIT"
ssh "$WORKER" systemctl --user start "$REWRITE_UNIT"
uv run scripts/cluster_heartbeat.py --set '{"units_stopped": null}'
```

## The rewrite LLM and make_clip.py (#1566)

`make_clip.py` rewrites every prompt by default, as #1562 measured: the
rewrite raised adherence in both blind passes. The rewrite LLM is
`systemd/local-llm-videogen-rewrite.service`, always loaded on the **worker
node**: vLLM 0.32.0 serves Qwen3.6-35B-A3B NVFP4 at `:8030`, with thinking
off. The head reaches it over the fabric, at `make_clip.REWRITE_SERVER`.

**While the unit runs, it holds the worker.** It takes the worker's machine
claim on the server's pid, as the FastWan unit does on the head. Never
delete its lock file, and never stop the server. Only the operator stops
the unit.

Install and start it once, on the worker node, as the operator's user
(linger must be on). The model must be at
`~/models/nvidia--Qwen3.6-35B-A3B-NVFP4-1355db6a`, and vLLM 0.32.0 at
`~/venvs/vllm-0.32.0`. These commands were not run when the unit was
written; the first install checks them.

```sh
export REPO=~/git/local-llm
export UNIT=local-llm-videogen-rewrite.service
export LLM=http://127.0.0.1:8030

# The unit's ExecStartPost needs `machine_claim.py acquire --service`,
# which landed in 6f4fce2c. The log line must show a commit at or after it.
git -C "$REPO" pull --ff-only
git -C "$REPO" log -1 --oneline
cd "$REPO" && uv sync
cp "$REPO/systemd/$UNIT" ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now "$UNIT"

# Ready when this lists qwen3.6-35b-a3b-nvfp4.
curl -s "$LLM/v1/models"
uv run python scripts/machine_state.py
journalctl --user -u "$UNIT" -n 50 --no-pager
```

From the head, one rewrite by hand checks the fabric path (not run when
this section was written):

```sh
export REPO=~/git/local-llm
export LLM=http://10.0.0.2:8030
export TRY=$(mktemp -d)

cd "$REPO"
uv run python scripts/videogen/extend_prompt.py --server "$LLM" \
    --model qwen3.6-35b-a3b-nvfp4 --log "$TRY/try.jsonl" \
    "a corgi in sunglasses surfs a wave at sunset"
```

**Stop the unit only when the operator asks**, as for the FastWan unit. The
stop releases the worker's claim. A two-node run needs this unit AND the
FastWan unit stopped (see the FastWan section); the four gated two-node
launchers refuse while this unit holds the worker (#1568), and a recipe's
`start.sh` does not. On the worker node:

```sh
export REPO=~/git/local-llm
export UNIT=local-llm-videogen-rewrite.service

systemctl --user stop "$UNIT"
cd "$REPO" && uv run python scripts/machine_state.py      # FREE

# When the operator says to start it again:
systemctl --user reset-failed "$UNIT"
systemctl --user start "$UNIT"
```

While the unit is stopped, make_clip makes each clip from the raw prompt
(`rewrite_reason` starts with `server_down`).

Make a clip as before; the rewrite is on by default (these commands were
not run when this section was written: they use the live servers).
`--no-rewrite` sends the raw prompt. A prompt given with `--source-prompt` is a rewrite
already, so it needs `--no-rewrite`.

```sh
export CLIPS=~/bench-logs/videogen/clips
export PROMPT="a corgi in sunglasses surfs a wave at sunset"

uv run python scripts/videogen/make_clip.py "$PROMPT"
uv run python scripts/videogen/make_clip.py "$PROMPT" --no-rewrite
tail -n 1 "$CLIPS/clips.jsonl"
tail -n 1 "$CLIPS/rewrites.jsonl"
```

- The rewrite is `extend_prompt.extend()`: Wan2.2's system prompt
  (unchanged), at most 512 new tokens, no sampling fields, thinking off,
  and the clip's seed. A rewrite took 1.6-4.5 s in #1562. make_clip waits
  30 s at most for it (`REWRITE_TIMEOUT_S`).
- **A good rewrite adds about 5 s to a clip**: about 2 s for the LLM
  (`rewrite_s`), then about 3 s for the second T5 count
  (`rewrite_count_s`). The worst case before a fallback is 30 s for the
  LLM plus 60 s for the count.
- The rewrite must fit the same 512-token cap as any prompt. The raw
  prompt must fit too, because it is the fallback.
- **A failed rewrite does not stop the clip.** No connection, a timeout,
  an HTTP error, a finish reason other than `stop`, no text, or a rewrite
  over the cap: the clip is made from the raw prompt, and the log line says
  why. A bot gets a plain clip rather than no clip. The console shows one
  WARNING for the fallback; extend_prompt's line about the failure is at
  INFO.
- make_clip asks for the rewrite only when a clip can be made: after the
  raw prompt passes the cap, the FastWan claim holds and the server answers.
- The rewrite fields in `clips.jsonl`: `rewrite` (the LLM's text when its
  reply finished with `stop`, also when it was over the cap and not sent;
  null for a cut-off reply, whose text is in `rewrites.jsonl` only),
  `rewrite_outcome` (`ok`: the rewrite
  was sent; `failed`: the raw prompt was sent; `off`: `--no-rewrite`; null:
  the call stopped before the rewrite step), `rewrite_reason`, `rewrite_s`,
  `rewrite_tokens`, `rewrite_count_s`, `rewrite_model`, `rewrite_server`,
  `rewrite_system` (the system prompt variant) and `rewrite_system_sha256`.
  `prompt` is always what FastWan got.
- `--rewrite-system v2` uses the #1567 system prompt (see "Rewrite v2
  (#1567)"). The default stays `v1`, upstream's text, until that A/B
  decides.
  extend_prompt's own line (finish reason, LLM token counts) goes to
  `rewrites.jsonl` in the same directory.
- `rewrite_ab.py` turns make_clip's rewrite off: the A/B sends its own
  stored prompts.

## A14B on the head (#1592)

#1585 found that `wan-t2v-4step` (Wan2.2-T2V-A14B with the lightx2v 4-step
LoRA) follows the action better than FastWan on the meme prompts.
`systemd/local-llm-videogen-a14b.service` can replace the FastWan unit as
the head's video unit. **Only the operator decides the switch, and only the
operator stops the FastWan unit.**

- **The recipe:** the unit runs `serve.py --model wan-t2v-4step --exec`.
  That is the locked #1412 block of `fast-arms-v1.json`, unchanged, so the
  #1585 recipe sha256 still matches. The block names the worker, where
  #1412 and #1585 ran it; `--exec` runs it on the machine it runs on, at
  `127.0.0.1:8041`.
- **One at a time:** A14B peaks at about 82 GiB, FastWan holds about
  26 GiB, and the head has about 110 GiB. Each unit's claim stops the other
  from starting.
- **The claim** works as for the FastWan unit. Never delete its lock file.
- **The LoRA check fails closed.** After the claim, the unit runs
  `lora_check.py`. It waits until `/v1/models` lists
  `Wan-AI/Wan2.2-T2V-A14B-Diffusers+lightx2v-4step`, then reads that
  start's lines from the journal. It passes only on exactly two `N lora
  keys loaded into WanTransformer3DModel` lines with N > 0 and no `Missing
  loading lora key` or `Skip LoRA` line. A refusal fails the start, and
  systemd stops the server. So the unit stays `activating` while the model
  loads (about 115 s in #1412), and `systemctl --user start` returns only
  when the check is done. After 3 failed starts in 60 minutes, systemd
  stops trying.
- **The machine picks the arm; no code change.** make_clip takes the arm
  whose unit holds the head's claim: FastWan or A14B. With neither, it
  refuses and names both units and `--arm`. `--arm` names an arm; it still
  refuses unless that arm's unit holds the claim. The heartbeat reports the
  video unit that is enabled, with its readiness. With both enabled, it
  warns. With none enabled, each stopped video unit reads "off (disabled)"
  and does not warn: a disabled unit is off on the operator's word (#1620).
  Take a unit off with `systemctl --user disable --now <unit>`; if it then
  reads `failed`, run `systemctl --user reset-failed <unit>`, or it warns.
  `rewrite_ab.py` always uses FastWan: its A/Bs ran on it.

The weights are on the head (the operator copied them on 2026-11-29; the
sha256 of all 161 files matched the worker). Before the first start, check
that both nodes still hold the same files. Copy over the fabric only on a
mismatch, never while a benchmark runs (`CONVENTIONS.md`).

```sh
export WORKER=10.0.0.2      # the worker's fabric address
export WAN=Wan2.2-T2V-A14B-Diffusers
export LORAS=Wan2.2-Distill-Loras
export SUMS=$(mktemp -d)

cd ~/models && find "$WAN" "$LORAS" -type f -print0 | sort -z | xargs -0 sha256sum > "$SUMS/head"
ssh "$WORKER" "cd ~/models && find $WAN $LORAS -type f -print0 | sort -z | xargs -0 sha256sum" > "$SUMS/worker"
wc -l < "$SUMS/head"                               # 161
diff "$SUMS/head" "$SUMS/worker" && echo same      # no diff lines, then "same"

# Only on a mismatch: copy again, then check again.
rsync -a --info=progress2 "$WORKER:models/$WAN/" ~/models/$WAN/
rsync -a --info=progress2 "$WORKER:models/$LORAS/" ~/models/$LORAS/
```

**Install the unit file once**, on the head, as the operator's user.
Nothing starts.

```sh
export REPO=~/git/local-llm

git -C "$REPO" pull --ff-only
cd "$REPO" && uv sync
cp "$REPO/systemd/local-llm-videogen-a14b.service" ~/.config/systemd/user/
systemctl --user daemon-reload
```

**The switch**, on the head, on the operator's word, in this order:

```sh
export REPO=~/git/local-llm
export OLD=local-llm-videogen-fastwan.service
export NEW=local-llm-videogen-a14b.service
export PORT=8041

cd "$REPO"
# 1. Stop and disable FastWan. The stop releases its claim.
systemctl --user disable --now "$OLD"
uv run python scripts/machine_state.py          # FREE

# 2. Enable and start A14B. The start returns after the load and the LoRA
#    check (at most 900 s). A failed check fails the start.
systemctl --user enable --now "$NEW"

# 3. Readiness.
systemctl --user is-active "$NEW"               # active
curl -s "http://127.0.0.1:$PORT/v1/models"      # lists ...A14B-Diffusers+lightx2v-4step
journalctl --user -u "$NEW" --no-pager | grep -E "lora keys loaded|LoRA check"
uv run python scripts/machine_state.py          # the A14B server holds the head

# 4. One clip. make_clip takes the A14B arm from the claim.
uv run python scripts/videogen/make_clip.py "a corgi in sunglasses surfs a wave at sunset"
tail -n 1 ~/bench-logs/videogen/clips/clips.jsonl    # "arm": "wan-t2v-4step"
```

**The switch back** is the mirror:

```sh
export REPO=~/git/local-llm
export OLD=local-llm-videogen-a14b.service
export NEW=local-llm-videogen-fastwan.service
export PORT=8040

cd "$REPO"
systemctl --user disable --now "$OLD"
uv run python scripts/machine_state.py          # FREE
systemctl --user reset-failed "$NEW"
systemctl --user enable --now "$NEW"
systemctl --user is-active "$NEW"               # active
curl -s "http://127.0.0.1:$PORT/v1/models"      # lists FastWan, 115-148 s after the start
uv run python scripts/videogen/make_clip.py "a corgi in sunglasses surfs a wave at sunset"
```

Between step 1 and the end of step 2, make_clip refuses: no video unit
holds the claim. The heartbeat then shows the enabled unit as `activating`
or `failed`. It warns when both video units are enabled.

**Stop the A14B unit only when the operator asks**, as for the FastWan unit.
A two-node run needs it stopped too.

## Prompt rewrite (#1562)

Does an LLM rewrite of a short prompt raise FastWan's adherence? The A/B is
`benchmarks/videogen/rewrite-ab-v1.json`: the six short prompts of
`prompts/meme-v1.json`, seeds 1, 2 and 3, and two arms. `raw` sends the short
prompt. `rewrite` sends a stored LLM rewrite of it. Each prompt and seed has
its own rewrite, made with that seed, so the rewrite is sampled per pair:
18 rewrites and 36 clips. The judge scores every clip against the short
prompt's checklist.

`extend_prompt.py` makes the rewrite. It sends the short prompt to an
OpenAI-compatible chat endpoint with Wan2.2's English text-to-video system
prompt, which upstream also gives TI2V-5B. The text, its source and its
license are in `benchmarks/videogen/wan22-t2v-en-system-prompt.json`, from
Wan2.2 at `1ea34ff4`; the Apache-2.0 text is beside it in
`LICENSE-wan22-apache-2.0.txt`. The request follows upstream's local
extender: the system and user messages, at most 512 new tokens, no
temperature, and the pair's seed. Sampling therefore comes from the
server's defaults (for vLLM, the model's `generation_config.json`). It asks
the template to turn thinking off (`enable_thinking: false`) and removes a
`<think>` block that still comes back. Only finish reason `stop` with text
is a rewrite.

**The decision rule, set before the run.**

- **Primary:** the paired per-clip adherence fraction (items passed /
  items in the checklist), rewrite against raw, for the same prompt and
  seed. Two-sided exact sign test over the 18 pairs, ties dropped. The
  rewrite helps if p < 0.05 and it wins more pairs than it loses.
- **Secondary:** the same, on the action items only (`action_items` in
  `meme-v1.json`: the items about each prompt's verb). The report also
  gives the Wilcoxon signed-rank test, as a check, not as the rule.
- **Two independent blind passes:** a new blind directory with new ids for
  each, scored by a new judge. The report gives each pass's result and the
  agreement between them.
- **Scope:** the result covers these rewrites, made by this LLM with this
  system prompt, on FastWan. It says nothing about another LLM or another
  rewrite of the same prompts.

**Steps.**

1. Start the rewrite LLM yourself, on an OpenAI-compatible endpoint.
2. Rewrite the set once. `rewrite` first checks that the token counter
   works, then makes the 18 rewrites. It stores them in `$AB/rewrites.json`,
   with the engine's `/version`, its served models and the request's
   sampling fields, or stores nothing if one rewrite fails or is over the
   token cap. It refuses to replace that file.
3. Make the clips on the always-loaded FastWan server (the unit must hold
   the machine). `clips` takes `$AB/clips.lock` (a second `clips` refuses),
   checks that the stored rewrites match the prompts, counts every prompt's
   tokens before the first clip, and goes in a fixed order: each prompt,
   each seed, raw then rewrite. 36 clips take about 65 minutes. A second
   `clips` skips the good runs. It refuses a run made from another prompt,
   seed, A/B or `rewrites.json`: move `out/`, `frames-out/` and `clips/`
   away to start again.
4. Blind and judge twice. Put each blind directory outside `$AB`, so a
   listing of `$AB/out/` beside it cannot show the arms. Ingest each pass
   into its own scores directory.
5. `report` gives the paired result per pass and their agreement.

```sh
export REPO=~/git/local-llm
export AB=~/bench-logs/videogen/1562
export LLM=http://127.0.0.1:PORT        # the rewrite LLM you started
export LLM_MODEL=SERVED_MODEL_NAME
export BLIND1=~/bench-logs/videogen/blind-1562-1
export BLIND2=~/bench-logs/videogen/blind-1562-2

cd "$REPO"
# One rewrite by hand, to check the server and the model.
uv run python scripts/videogen/extend_prompt.py --server "$LLM" --model "$LLM_MODEL" \
    --log "$AB/try.jsonl" "a corgi in sunglasses surfs a wave at sunset"

# 2. Rewrite the set once.
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v1 --root "$AB" rewrite \
    --server "$LLM" --model "$LLM_MODEL"

# 3. The clips and their frames.
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v1 --root "$AB" clips
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v1 --root "$AB" times

# 4. Two blind passes. Give each $BLIND1/<prompt>/PROMPT.md to a new subagent,
#    then the same for $BLIND2 with other subagents. Save each reply as
#    $BLIND1-answers/<prompt>.json (6 replies per pass); ingest them all.
uv run python scripts/videogen/judge.py blind --arms raw rewrite --root "$AB" --out "$BLIND1"
uv run python scripts/videogen/judge.py blind --arms raw rewrite --root "$AB" --out "$BLIND2"
mkdir -p "$BLIND1-answers" "$BLIND2-answers"
for ANSWERS in "$BLIND1-answers"/*.json; do
    # Skip hand-made copies; ingest the judge's own file.
    case "$ANSWERS" in *.numbered.json | *.raw.json | *.as-judged.json) continue ;; esac
    uv run python scripts/videogen/judge.py ingest --root "$AB" --blind "$BLIND1" \
        --scores-root "$AB/scores-1" \
        --answers "$ANSWERS" --judge "blind judge meme-v1 pass 1"
done
for ANSWERS in "$BLIND2-answers"/*.json; do
    # Skip hand-made copies; ingest the judge's own file.
    case "$ANSWERS" in *.numbered.json | *.raw.json | *.as-judged.json) continue ;; esac
    uv run python scripts/videogen/judge.py ingest --root "$AB" --blind "$BLIND2" \
        --scores-root "$AB/scores-2" \
        --answers "$ANSWERS" --judge "blind judge meme-v1 pass 2"
done

# 5. The result.
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v1 --root "$AB" report \
    --scores "$AB/scores-1" "$AB/scores-2"
```

The key of each blind pass goes to `$AB/judge/keys/`, outside the blind
directory. `report` refuses a pass with a missing score, or a score for
another clip than the run on disk. `times` logs each prompt's mean rewrite
seconds, words and T5 tokens, and the median (max) clip seconds per arm.

`--no-thinking-switch` leaves `chat_template_kwargs` out, for a server that
refuses the field. Then check the rewrites for leftover reasoning.

## Rewrite v2 (#1567)

In #1562 the rewrite sometimes invented a detail that broke the action.
Every penguin rewrite asked for a "wooden sled": FastWan drew a wooden
frame, and the penguin stood on it instead of sitting. Rewrite v2 tries to
stop that with one rule.

- **v1** is Wan2.2's system prompt, unchanged
  (`wan22-t2v-en-system-prompt.json`, upstream `1ea34ff4`).
- **v2** is the same text with one inserted rule
  (`wan22-t2v-en-system-prompt-v2.json`). It departs from upstream. The
  rule is rule 11, on its own line in the format of rules 1-10, just before
  the examples header; every upstream line is unchanged: "11. Keep every
  character, object and action from the user's input. Do not add a prop,
  vehicle, material or style that changes how the action looks, and
  describe the user's own objects as given. Add detail to the scene, light,
  camera and motion instead." `extend_prompt.py` refuses v2 unless its text
  is the v1 text with that rule inserted, and matches its own sha256.
- `extend_prompt.py --system v2` and `make_clip.py --rewrite-system v2`
  choose it. The default stays v1 until the A/B decides.

The A/B is `benchmarks/videogen/rewrite-ab-v2.json`: rewrite v1 against
rewrite v2, with no raw arm. It uses a new prompt set,
`prompts/meme-v2.json`: eight new prompts, plus `penguin-sled` and
`retriever-cape` from meme-v1. Each new prompt names an object whose shape
sets how the action looks (a scooter, a canoe, a wheelbarrow, a typewriter,
a rocking chair, a vacuum cleaner, a bicycle, a ladder). 10 prompts x seeds
1-3 make 30 pairs: 60 rewrites and 60 clips. Each arm's rewrite of a pair
uses the pair's seed, which is also the clip's seed.

`rewrite_ab.py --ab rewrite-ab-v2` runs it with the same steps and checks
as #1562. Its root defaults to `~/bench-logs/videogen/1567`. The arms are
`rewrite-v1` (the control) and `rewrite-v2`. `rewrites.json` has schema 3:
one block per arm, with its variant, its system prompt sha256 and its 30
rewrites. `clips` refuses a `rewrites.json` made for another A/B, or an arm
rewritten with another variant or with a system prompt whose sha256 is not
the variant's sha256 now. `--ab` is required on every command, for both
A/Bs.

**The decision rule** goes on #1567 before any clip is made. The format is
the #1562 one: the paired per-clip adherence fraction, v2 against v1, with
a two-sided exact sign test over the 30 pairs (ties dropped) as the
primary metric; the action items as the secondary metric; Wilcoxon as a
check; and two independent blind passes with their agreement.

The rewrite LLM is the always-loaded unit on the worker node (see "The
rewrite LLM and make_clip.py (#1566)"), so there is no LLM step to start or
stop. The FastWan unit must hold the head. These commands were not run
when this section was written: they use the live servers.

```sh
export REPO=~/git/local-llm
export AB=~/bench-logs/videogen/1567
export LLM=http://10.0.0.2:8030
export LLM_MODEL=qwen3.6-35b-a3b-nvfp4
export BLIND1=~/bench-logs/videogen/blind-1567-1
export BLIND2=~/bench-logs/videogen/blind-1567-2

cd "$REPO"
# 1. One v2 rewrite by hand, to check the server and the variant.
uv run python scripts/videogen/extend_prompt.py --server "$LLM" --model "$LLM_MODEL" \
    --system v2 --log "$AB/try.jsonl" \
    "a penguin in a knitted scarf rides a sled down a snowy hill and waves a flipper at the camera"

# 2. Rewrite the set once: 30 pairs x 2 arms.
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v2 --root "$AB" rewrite \
    --server "$LLM" --model "$LLM_MODEL"

# 3. The clips and their frames: 60 clips.
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v2 --root "$AB" clips
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v2 --root "$AB" times

# 4. Two blind passes. Give each $BLIND1/<prompt>/PROMPT.md to a new subagent,
#    then the same for $BLIND2 with other subagents. Save each reply as
#    $BLIND1-answers/<prompt>.json (10 replies per pass); ingest them all.
uv run python scripts/videogen/judge.py blind --arms rewrite-v1 rewrite-v2 --root "$AB" --out "$BLIND1"
uv run python scripts/videogen/judge.py blind --arms rewrite-v1 rewrite-v2 --root "$AB" --out "$BLIND2"
mkdir -p "$BLIND1-answers" "$BLIND2-answers"
for ANSWERS in "$BLIND1-answers"/*.json; do
    # Skip hand-made copies; ingest the judge's own file.
    case "$ANSWERS" in *.numbered.json | *.raw.json | *.as-judged.json) continue ;; esac
    uv run python scripts/videogen/judge.py ingest --root "$AB" --blind "$BLIND1" \
        --scores-root "$AB/scores-1" \
        --answers "$ANSWERS" --judge "blind judge meme-v2 pass 1"
done
for ANSWERS in "$BLIND2-answers"/*.json; do
    # Skip hand-made copies; ingest the judge's own file.
    case "$ANSWERS" in *.numbered.json | *.raw.json | *.as-judged.json) continue ;; esac
    uv run python scripts/videogen/judge.py ingest --root "$AB" --blind "$BLIND2" \
        --scores-root "$AB/scores-2" \
        --answers "$ANSWERS" --judge "blind judge meme-v2 pass 2"
done

# 5. The result.
uv run python scripts/videogen/rewrite_ab.py --ab rewrite-ab-v2 --root "$AB" report \
    --scores "$AB/scores-1" "$AB/scores-2"
```

## Rewrite check (#1576)

The rewrite LLM sometimes changes the action of a short prompt: "a penguin
... rides a sled" becomes "The penguin stands upright on a wooden sled", and
FastWan draws a standing penguin. A rule in the system prompt did not stop
it (#1567). `rewrite_check.py` checks the rewrite's output against the
short prompt instead. **make_clip leaves it off by default.**

- **`heuristic`**: no LLM. Each content word of the short prompt (or a
  synonym in `SYNONYMS`) must be in the rewrite. `POSTURE_CONFLICTS` flags
  a posture that conflicts with the action on an object ("stands" on a
  sled), in a sentence about the subject. `TYPE_CONFLICTS` flags a word
  that makes an object another type ("cart" for a wheelbarrow).
- **`llm`**: one call to the rewrite server, with the pinned system prompt
  `benchmarks/videogen/rewrite-check-prompt-v1.json` (refused when its
  text does not match its sha256). Temperature 0, seed 0, thinking off and
  a JSON schema. The reply is parsed strictly: any other shape is
  `unknown`, never a pass. It stays in `rewrite_check.py` and the eval for
  later work. **make_clip does not offer it**: it found 1 of the 11
  labeled failures, because it reads the posture that the action needs
  from the rewrite, not from the short prompt.
- Each check returns `pass`, `fail` or `unknown`, the items that missed,
  and the seconds.

**In make_clip**, `--rewrite-check heuristic` turns it on (`off` is the
default; `RewriteSettings.check` takes the same two values, and any other
value falls back to the raw prompt as a refused setting). A flagged
rewrite is asked for once more, with the first rewrite and a correction
that names the misses. **The check fails open.** After two flags, or a
flag and a failed retry, the clip still gets a rewrite, never the raw
prompt: on #1562 the raw clips scored 0.350 on the action items, the
rewrite clips 0.590. It gets the first rewrite, unless the retry has
strictly fewer misses. `rewrite_outcome` stays `ok`. `clips.jsonl` logs
`rewrite_check`, `rewrite_check_verdicts` (one per attempt),
`rewrite_attempts`, `rewrite_check_failed` (true after two flags),
`rewrite_check_reason` (which rewrite was sent, and its misses), and
`rewrite_s` for both rewrites. The retry's correction is in
`rewrites.jsonl` (`correction`).

**The measurement.** `rewrite_check_eval.py` runs both checks on the 78
stored rewrites of #1567 and #1562. The ground truth is
`benchmarks/videogen/rewrite-check-labels-v1.json`: each rewrite labeled by
hand with a rubric (a dropped subject or object, a changed action, a
conflicting posture, a prop that changes the action), before any check
ran. It reports precision and recall with Wilson 95% intervals, the
seconds per check, the mean blind action-item score of the clips whose
rewrite each check flagged or passed, the same difference within each
prompt, and (`--ablate`) the heuristic with each list removed. The header
gives the repo commit and counts any missing score file. The eval refuses
a label whose quote or sha256 does not match the stored rewrite.

```sh
export REPO=~/git/local-llm
export OUT=~/bench-logs/videogen/1576

cd "$REPO"
# Both checks; the llm check sends one request per rewrite (78) to the
# always-loaded rewrite unit.
uv run python scripts/videogen/rewrite_check_eval.py --out "$OUT" --ablate
# The report again from the stored llm verdicts, with no request.
uv run python scripts/videogen/rewrite_check_eval.py --out "$OUT" --overwrite \
    --ablate --reuse-llm "$OUT/eval-llm-run-1.jsonl"
# One check by hand.
uv run python scripts/videogen/rewrite_check.py --check heuristic \
    "a penguin rides a sled" "The penguin stands upright on a sled."
```

Result on 2026-11-29. 11 of 78 rewrites fail by the labels, from 6
prompts. Two of the 78 are the same text (1562 retriever s3 and 1567 v1
retriever s3).

| check | TP | FP | FN | TN | precision (95% CI) | recall (95% CI) | seconds per check |
|---|---|---|---|---|---|---|---|
| heuristic | 9 | 3 | 2 | 64 | 0.750 (0.47–0.91) | 0.818 (0.52–0.95) | under 0.001 |
| llm | 1 | 0 | 10 | 67 | 1.000 (0.21–1.00) | 0.091 (0.02–0.38) | 3.55 median (4.73 max) |

The heuristic's ablation (the module's lists unchanged):

| heuristic | TP | FP | FN |
|---|---|---|---|
| full | 9 | 3 | 2 |
| word check only | 1 | 3 | 10 |
| without TYPE_CONFLICTS | 4 | 3 | 7 |
| without cart, double-bladed, oar and spatula | 4 | 3 | 7 |
| and without the sled posture entry | 1 | 3 | 10 |
| without SYNONYMS | 9 | 19 | 2 |

- **The 0.818 recall is an upper bound.** The lists were written after the
  78 rewrites were read, and 7 of the 9 true positives come from the
  rubric's own examples (the sled posture, cart, double-bladed oar,
  spatula). The 3 false flags are setting words or a secondary verb
  ("meeting", "farm", "cheers"). It misses both goat rewrites.
- **The LLM check** takes the posture from the rewrite: for "The penguin
  stands upright on a wooden sled" it lists the needed posture as
  "standing on the sled", kept.
- **The clip scores barely move.** The clips of the 11 labeled failures
  score 0.583 on the action items in both passes, against 0.624 and 0.632
  for the other 67. Within each prompt, fail minus pass: bear +0.125,
  beaver +0.062, goat 0.000, penguin −0.083, cat-laptop −0.250, hamster
  −0.375. The sign is mixed.
- **Rubric c misses the real posture failure.** On #1562 the penguin did
  not sit in any of the 3 rewrite clips (checklist item 4, 0 of 6 scores),
  but none of those rewrites says "stands".

Known limits, not fixed here, because any change now would be tuned to
the same 78 rewrites: the word check requires setting words too; a
posture or type word counts anywhere in a sentence about the subject, not
only in the object's clause; labels v2 would revisit the two "cart"
rewrites and retriever v2 s3 ("clasp").

## Images and image edits (#1424)

The image screen uses the same scripts. Two more arms files hold its
settings, and each names its own prompts file:

| file | arms | prompts |
|---|---|---|
| [`image-arms-v1.json`](../../benchmarks/videogen/image-arms-v1.json) | `qwen-image`, `hidream-o1`, `z-image-turbo`, `flux2-klein-4b` | [`prompts/image-v1.json`](../../benchmarks/videogen/prompts/image-v1.json): `meme-text`, `photo-dog`, `cartoon`, `crowded` |
| [`edit-arms-v1.json`](../../benchmarks/videogen/edit-arms-v1.json) | `qwen-image-edit`, `flux2-klein-4b-edit` | [`prompts/edit-v1.json`](../../benchmarks/videogen/prompts/edit-v1.json): `caption-swap`, `restyle`, `face-swap` |

Both files are `draft`. Lock each one after one timing probe per model, as
for video. Each arm's `sources` names where its steps and guidance come
from (the model card at the pinned revision). Each file's
`verified_against` cites the vLLM-Omni 0.32.0 source for every field it
sends. Two facts from that source matter:

- The image endpoints send no `x-inference-time-s`. `server_metrics`
  keeps the `metrics` object of the reply (`peak_memory_mb`,
  `stage_durations`). `server_s` is the sum of the `stage_<id>_<what>_ms`
  keys of `stage_durations`, in seconds, and `server_s_from` lists the
  keys it summed.
- vLLM-Omni 0.32.0 runs HiDream-O1 with its UniPC scheduler at shift 3.0
  for every request. The Dev model card's recipe (flash scheduler, shift
  1.0) is not available, so `hidream-o1` is not the upstream recipe.
- vLLM-Omni 0.32.0 snaps every HiDream-O1 size to the nearest aspect ratio
  in a fixed list, and the smallest is 2048x2048
  (`pipeline_hidream_o1_image.py:42-75`, `:540-552`). So `hidream-o1`
  asks for 2048x2048, and the other arms ask for 1024x1024. **HiDream-O1
  draws 4x the pixels: its seconds and Wh are not like-for-like** with the
  other arms. The judge sees every candidate at 1024x1024 (see the judge
  section).
- Qwen-Image-2.1's card lists sizes of about 4 MP. `qwen-image` asks for
  1024x1024 (1 MP), the size a chat bot posts.

**Weights** go to `~/models/imagegen/<server name>` on the node that the
server block names. `serve.py` reads every arms file; a server that serves
arms in two files (`flux2-klein-4b`) must have the same block in both, and
a test holds that.

**Input images** of the edit prompts live in
`~/bench-logs/videogen/ref/imagegen/` (`--inputs-root`), never in this
repository. `prompts/edit-v1.json` pins each one by sha256, in the order
the request sends them, and `generate.py` refuses an input with another
hash. `face-swap` sends two images: image 1 is the still, image 2 is the
face. No file here names or describes a person in an input image.

**What makes an image count.** The reply must be JSON with exactly one
base64 PNG. The PNG must have the size the arm asked for (1024x1024 for
text-to-image, 2048x2048 for `hidream-o1`, 1024x576 for an edit).
Anything else fails the run, and the run leaves no `image.png`. `run.json`
records the same measurements as a clip (wall seconds, outlet reading, GPU
power samples, peak memory), plus `media: image`, the PNG size, and
`inputs`: the name, path, size and sha256 of each input image.
`request.inputs` holds the name and sha256 only, so a move of the input
root is not a new request.

**Energy is per block, not per image.** One image takes a few seconds,
and the outlet reports about every 5 s. So:

- A run's own `energy_wh` is null unless its outlet window is complete,
  holds at least 3 readings and lasts at least 30 s. `outlet` (with its
  `readings` count) stays in `run.json` either way.
- `batch.py` runs an arm as one block on one server start: one discarded
  warm-up request (its wall time is logged, never scored), one GPU settle,
  then every request back to back with no settle between them. After the
  block, one outlet read writes `out/<arm>/block.json`: the block's Wh,
  image count, Wh per image, readings and duration. Wh per image is null
  when the reading is incomplete or a request in the block failed.
- The gallery and the metrics report the block's Wh per image for an image
  arm, and say so.
- A run under 10 s keeps its GPU power samples (`gpu_power.readings`) but
  has no GPU mean: the sampler reads about once a second and lags the load,
  so a 3 s image read only the idle 7 W.

Run one `batch.py` per server start: the warm-up is once per batch.

```sh
export VG=~/bench-logs/videogen
# Replace HEAD_HOST with the head's name.
export HEAD=http://HEAD_HOST:8040
export WORKER=http://10.0.0.2:8041

# Log the server command, or start it (one model per Spark).
uv run python scripts/videogen/serve.py --model z-image-turbo
uv run python scripts/videogen/serve.py --model z-image-turbo --start
uv run python scripts/videogen/serve.py --model flux2-klein-4b --start

# One timing probe per model, into $VG/probe/.
uv run python scripts/videogen/generate.py --arm z-image-turbo --prompt meme-text \
    --seed 1 --server "$HEAD" --probe
uv run python scripts/videogen/generate.py --arm flux2-klein-4b-edit \
    --prompt face-swap --seed 1 --server "$WORKER" --probe

# A whole arm: every prompt x seed, into $VG/out/<arm>/<prompt>-s<seed>/.
uv run python scripts/videogen/batch.py --arm z-image-turbo --server "$HEAD"
uv run python scripts/videogen/batch.py --arm flux2-klein-4b --server "$WORKER"
```

## The gallery (#1413)

`gallery.py` builds one page, `index.html`, in `~/bench-logs/videogen/gallery/`.
The page groups the clips by prompt. Each group shows the prompt text, the
reference clip, and then every run in `out/` and `probe/`, in order of arm,
then seed. Filters select a model, an arm, probe or scored, and a seed. The
page makes no external request, so it works with no internet.

Each card shows the video and a short summary: the model, the size, the
status, the wall time, the energy, the peak memory, the date and the scores.
Under the summary, collapsed groups hold the full metadata from `run.json`.
Tap a group to open it.

| group | what it shows |
|---|---|
| Request | T2V or I2V, the full prompt, the negative prompt (folded when long), the size, the frames or the length, fps, steps, `guidance_scale`, `guidance_scale_2`, `flow_shift`, `boundary_ratio`, `task`, `audio_flow_shift`, the seed, and for I2V the first frame sent (`frames/<clip>/first.png`) |
| Server | the model and revision, the served model id, the vLLM-Omni version, the quantization, the node role, the memory cap and the server argv |
| Measurements | the wall time, the server's inference time (`x-inference-time-s`), the stage durations, the energy and whether it is complete (with the largest gap), the outlet and GPU power, the GPU power before the request, and the peak memory |
| Clip check | what ffprobe found (frames, size, fps, audio, codec), the sha256 and the file size |
| Raw run.json | the whole file, pretty-printed |

An image run (#1424) gets an image card in its own part of the page, under
"Images" or "Image edits", after the video prompts. The card shows the PNG,
the same summary as a clip plus the steps and the seed, and the groups
Request, Server, Measurements, Image check and Raw run.json. An edit card
shows its input images beside the output, as image 1 and image 2. The
page links them from `ref/imagegen/` as `media/inputs/<file>`. An image
prompt gets a section only once it has a run. The energy row of an image
card is "block energy": the Wh per image from its arm's `block.json`. The
filters count "items shown", and hide a part heading when they hide every
section under it.

A field that `run.json` does not hold shows "—". The first probes wrote
schema 1, which has fewer fields; they still render. The reference card shows
how the clip was cut (source, window, crop, sha256), from
[`refs-v1.json`](../../benchmarks/videogen/refs-v1.json).

- The page does not copy a video. `media/` holds relative symlinks into
  `out/`, `probe/`, `ref/` and `frames/`.
- The arm, clip and seed of a card come from its directory names, not from
  `run.json`. A name with a character outside `[A-Za-z0-9_-]` is skipped.
- A rebuild is safe to run at any time. It writes `index.html` through a temp
  file and a rename, it does not touch an unchanged page, and it removes the
  link of a run that is gone.
- `gallery.py` refuses an output inside a git work tree, like the other
  scripts here.
- `batch.py` rebuilds the gallery after each clip it makes. A failed rebuild
  logs a warning and the batch continues. `--no-gallery` turns it off.
  `generate.py` does not rebuild it, so run `gallery.py` after a probe.

**Scores.** The judge writes one file per run to
`$VG/scores/<arm>/<run dir name>.json`. For a scored run that is
`$VG/scores/<arm>/<clip>-s<seed>.json`. A run with no file shows "not
scored"; a bad file shows why and does not stop the build.

```json
{"schema": 1, "adherence": {"passed": 11, "total": 12}, "defects": 0,
 "judge": "blind judge v1", "notes": "optional free text"}
```

**The login gate.** The gallery can be reached from the internet through a
reverse proxy, so every request needs a login. Only the login form itself
(`GET /login` and `POST /login`) is open.

- Without a session, the page gets a 303 to `login`, and any other file gets
  401. Every link and redirect is relative, so the site works under a path
  prefix such as `/videogen/` and at the root.
- The form has a username, a password and one button. A failure says "Wrong
  username or password." and does not say which field was wrong.
- The credentials live in `~/.config/local-llm/videogen-gallery/auth.yaml`
  (`--auth-file`), never in this repository. The file holds one user, a
  salted scrypt hash of the password (never the password) and the session
  secret. The server refuses to start when the file is missing, or when its
  mode is not 0600. There is no open mode.
- A session is a signed cookie that lasts 30 days (`HttpOnly`,
  `SameSite=Lax`, and `Secure` when a trusted proxy says the client used
  HTTPS). The cookie has no `Path`, so the browser scopes it to the
  directory of the login URL. The **log out** button on the page ends it:
  the server refuses that cookie from then on, until it would have expired.
  It keeps that list in memory, so a restart forgets it.
- A login over plain HTTP on the LAN (`http://<head IP>:8043/`) sends the
  password and the cookie in cleartext. Prefer the HTTPS URL.
- A login or logout POST from another site is refused (403), by its
  `Sec-Fetch-Site` and `Origin` headers.
- `set-password` makes a new session secret, so a new password ends every
  session. The server reads the file again when it changes; no restart is
  needed.
- After 5 failed logins from one client in 10 minutes, the server refuses
  logins from that client for 10 minutes (429). An IPv6 client counts by
  its /64. At most 2 password checks run at once; more get 429. The client
  is the peer address. Only when the peer is a `--trusted-proxy` does the server read the
  client from `X-Forwarded-For` (the entry that the proxy added) and the
  scheme from `X-Forwarded-Proto`.
- The server logs each login, good or bad, with the client address. It never
  logs a password.

**The server.** `gallery_serve.py` uses the Python standard library, and
PyYAML for the credentials file.

- It answers GET and HEAD for files, POST only for `login` and `logout`, and
  405 to every other method.
- It serves a file only from the gallery directory. It refuses a `..`
  segment, a hidden name, a directory, and a file type other than HTML, CSS,
  JS, MP4, PNG and JPEG (an edit's input image). The link name and the real
  file must have the same type.
- It refuses a symlink whose real path is outside `~/bench-logs/videogen/`
  (`--allow`).
- It answers only a `Host` that is an IP literal, `localhost`, or a name
  given with `--host-name`. Any other `Host` gets 421. This blocks a
  DNS-rebinding page in a LAN browser.
- It sends the Content-Security-Policy that `gallery.py` writes to
  `gallery/.csp`. The policy names the page's own CSS and JS by sha256,
  allows nothing from another origin, and lets a form post only to this
  server. The login page has its own policy of the same kind.
- It closes a connection that is idle for 30 s, and it serves at most 64
  connections at once.
- It binds `0.0.0.0:8043`.

The systemd **user** unit `systemd/local-llm-videogen-gallery.service` runs
the server from `~/git/local-llm` on the head. Linger must be on
(`loginctl show-user "$USER" -p Linger`).

**Browsing adds load.** A video streams from the head's disk and CPU. Do not
browse the gallery while a scored clip runs on the head. If you must, note
the time, so the run can record it as background load.

```sh
export VG=~/bench-logs/videogen

# Build or refresh the gallery by hand.
uv run python scripts/videogen/gallery.py

# The same, into another directory (for a test build).
uv run python scripts/videogen/gallery.py --root "$VG" --out "$(mktemp -d)/gallery"
```

**Deploy or update the server** (on the head, as the operator's user). The
unit runs `uv run --frozen --no-sync`, so it never installs a package. Run
`uv sync` first: the server needs PyYAML in `~/git/local-llm/.venv`.

```sh
cd ~/git/local-llm
git pull
uv sync

# Set the one user and password. It asks twice, with no echo. Piped input
# works too (one line). It writes auth.yaml at mode 0600, in a 0700 directory.
export GALLERY_USER=NAME
uv run python scripts/videogen/gallery_serve.py set-password --user "$GALLERY_USER"

cp systemd/local-llm-videogen-gallery.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now local-llm-videogen-gallery.service
systemctl --user restart local-llm-videogen-gallery.service

# Check it: without a session, the page redirects to the login form.
systemctl --user status local-llm-videogen-gallery.service
curl -sI http://127.0.0.1:8043/ | head -n 3
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8043/login
journalctl --user -u local-llm-videogen-gallery.service -n 20
```

To change the password, run `set-password` again. Every open session ends at
once.

**Host names and the proxy.** The server answers an IP address with no more
setup: `http://<head IP>:8043/`. To use a name, or to serve through a reverse
proxy, add a drop-in. This repository is public, so it holds no host name and
no LAN address. The unit passes `$GALLERY_HOST_ARGS` to the server, and an
unset variable adds nothing.

- `--host-name NAME`: a name that the browser or the proxy sends in `Host`.
  Add the proxy's public name too.
- `--trusted-proxy IP`: the reverse proxy's address. Without it, the server
  ignores `X-Forwarded-For` and `X-Forwarded-Proto`: the lockout then counts
  every internet client as the proxy, and the cookie never gets `Secure`.

```sh
# Opens an editor on a drop-in. Add the two lines below, with your values.
systemctl --user edit local-llm-videogen-gallery.service
#   [Service]
#   Environment="GALLERY_HOST_ARGS=--host-name NAME --host-name PUBLIC_NAME --trusted-proxy PROXY_IP"
systemctl --user restart local-llm-videogen-gallery.service
```

The proxy must pass the path below its prefix (`/videogen/x` to `/x`) and set
`X-Forwarded-For` and `X-Forwarded-Proto`.

## Prometheus metrics (#1406)

vLLM-Omni's own `/metrics` has the latency of each request and the seconds
per step. It has no count of video frames or video seconds, and its token
counters read 0 for a diffusion model. `metrics.py` takes those facts from
each `run.json` and writes them to
`/var/lib/node_exporter/textfile_collector/videogen.prom`. node_exporter on
the DGX head reads that directory (`--collector.textfile.directory`), and
Prometheus already scrapes node_exporter.

- It reads the scored runs in `out/`. `--include-probes` adds `probe/`, with
  `kind="probe"`.
- The file is a function of the `run.json` files only (and the build time),
  so a rerun writes the same series.
- It writes a temp file (`.videogen.prom.tmp.<pid>`) in the same directory,
  syncs it and renames it. A scrape never reads half a file, and
  node_exporter does not read the temp file, because its name does not end
  in `.prom`.
- It skips a `run.json` that is not a JSON object, that has no status, or
  that says ok but lacks the ffprobe frames (at least 1), the fps, `wall_s`
  or `end`. It logs a warning for each, and goes on. The first schema-1
  probe has no ffprobe block; it logs that one at INFO.
- `batch.py` runs it after each clip, after the gallery and outside the timed
  request. A missing or unwritable directory logs one warning per batch, and
  the batch goes on. `--no-metrics` turns it off.
- Two batches (head and worker) write the same file, so the scan and the
  write hold an exclusive lock on `$VG/.metrics.lock`. A writer waits up to
  60 s for it, then gives up with an error.

Each series has these labels: `arm`, `model` (the served model id), `node`
(`head` or `worker`), `mode` (`t2v` or `i2v`), `kind` (`scored` or `probe`),
`width`, `height` and `fps` (the output fps). The size is what the run asked
for (`expected`, then the request, then ffprobe), and never 0. A throughput
compares only at one size, so the size is a label. There is no clip or seed
label, so the number of series stays small.

**Every series is a gauge.** The file is a snapshot of the `run.json` files
on disk now, not a running count, and its sums can fall. A remake deletes the
old `run.json` at the start of its request and writes the new one about 40
minutes later. The other node's batch writes the file in that gap, so the
sums dip by one clip and then come back. A counter that falls looks like a
reset to Prometheus, and `rate()` would then count the whole sum again. With
a gauge, use `delta()`: over a window that holds the dip and its recovery,
the two cancel, and the net change is zero, which is the truth.

The units are Prometheus base units: seconds, joules and bytes.

| metric | what it is |
|---|---|
| `videogen_clips` | Runs with a `run.json`, with a `status` label (`ok`, `failed`). |
| `videogen_frames` | Output frames (ffprobe), summed over the ok runs. |
| `videogen_video_seconds` | Seconds of output video (frames ÷ fps), summed over the ok runs. |
| `videogen_wall_seconds` | Client wall seconds, summed over the ok runs. |
| `videogen_server_seconds` | Server inference seconds (`x-inference-time-s`), summed over the ok runs that report it. |
| `videogen_server_clips` | The ok runs that report the server time. |
| `videogen_energy_joules` | Outlet energy (J), summed over the ok runs with a complete reading. |
| `videogen_energy_clips` | The ok runs with a complete energy reading. |
| `videogen_steps` | Denoising steps requested (`num_inference_steps`), summed over the ok runs that record it. |
| `videogen_step_clips` | The ok runs that record the steps. |
| `videogen_last_frames_per_second` | The latest ok run: output frames ÷ wall seconds. |
| `videogen_last_wall_seconds` | The latest ok run: wall seconds. |
| `videogen_last_realtime_factor` | The latest ok run: wall seconds ÷ video seconds. |
| `videogen_last_peak_memory_bytes` | The latest ok run: peak used memory of the node, bytes. |
| `videogen_last_energy_joules` | The latest ok run: outlet energy (J), only when the reading is complete. |
| `videogen_last_timestamp_seconds` | The latest ok run: its end time. |
| `videogen_metrics_build_timestamp_seconds` | When `metrics.py` last wrote the file. |

**Images (#1424)** have their own families, with the labels `arm`,
`model`, `node`, `mode` (`t2i` or `edit`), `kind`, `width` and `height`.
An image has no frames, no fps and no video seconds. A `kind` label on the
clip families would add image wall seconds to `videogen_wall_seconds`, and
every query above that divides by it would mix clips and images. The image
families appear only when there is an image run. There is no image server
time, because the image endpoints do not send it. The energy families
report the arm's latest block (`out/<arm>/block.json`), not one request.

| metric | what it is |
|---|---|
| `videogen_images` | Image runs with a `run.json`, with a `status` label. |
| `videogen_image_wall_seconds` | Client wall seconds, summed over the ok images. |
| `videogen_image_block_energy_joules_per_image` | Block energy per image (J): the latest block's outlet joules over its images. Absent when the reading is incomplete or a request in the block failed. |
| `videogen_image_block_energy_joules` | The latest block's outlet energy (J), when the reading is complete. |
| `videogen_image_block_images` | The images in the latest block. |
| `videogen_image_block_seconds` | The latest block, first start to last end, in seconds. |
| `videogen_image_steps` | Denoising steps requested, summed over the ok images that record them. |
| `videogen_image_step_images` | The ok images that record the steps. |
| `videogen_image_last_wall_seconds` | The latest ok image: wall seconds. |
| `videogen_image_last_peak_memory_bytes` | The latest ok image: peak used memory of the node, bytes. |
| `videogen_image_last_timestamp_seconds` | The latest ok image: its end time. |

"Latest" is by the run's end time, per label set. **Frames per second
counts output frames**, the frames in the MP4, not the latent frames that
the model denoises.

**Divide like with like.** `videogen_server_seconds`, `videogen_energy_joules`
and `videogen_steps` sum only the runs that have the value. Divide each by its
own count (`videogen_server_clips`, `videogen_energy_clips`,
`videogen_step_clips`), not by `videogen_clips` and not by
`videogen_wall_seconds`.

**Queries.** One clip takes about 40 minutes, and the file changes only when
a clip ends. Use a window of several clips.

```promql
# Output frames per wall second over a window.
delta(videogen_frames[6h]) / delta(videogen_wall_seconds[6h])

# Real-time factor over a window: wall seconds per second of video.
delta(videogen_wall_seconds[6h]) / delta(videogen_video_seconds[6h])

# The same over every run on disk.
videogen_frames / videogen_wall_seconds
videogen_wall_seconds / videogen_video_seconds

# Energy per clip in Wh, from complete readings only.
videogen_energy_joules / videogen_energy_clips / 3600

# Server seconds per clip, from the runs that report it.
videogen_server_seconds / videogen_server_clips

# The latest run's energy in Wh and peak memory in GiB.
videogen_last_energy_joules / 3600
videogen_last_peak_memory_bytes / 2^30
```

**One-time setup** (on the head). The textfile directory belongs to root.
The script writes a temp file in it and renames it, so the operator's user
needs write access to the directory itself, not only to `videogen.prom`.
Give it once with an ACL:

```sh
sudo setfacl -m u:$USER:rwx /var/lib/node_exporter/textfile_collector
getfacl /var/lib/node_exporter/textfile_collector
```

```sh
export VG=~/bench-logs/videogen

# Write the file by hand.
uv run python scripts/videogen/metrics.py

# A test run into a scratch directory, with the probes.
export PROM_DIR="$(mktemp -d)"
uv run python scripts/videogen/metrics.py --root "$VG" --textfile-dir "$PROM_DIR" --include-probes
cat "$PROM_DIR/videogen.prom"

# Check what node_exporter serves (port 9100 on the head).
curl -s http://127.0.0.1:9100/metrics | grep '^videogen_'
```

## The blind judge (#1402, #1406)

A Claude subagent scores each clip from its frames. It must not know which
model made a clip. `judge.py blind` hides it:

- Each run gets a random 6-character id from Python's `secrets`. Nothing
  seeds it, so the public code cannot rebuild the map. The key is the only
  record.
- It copies only `s*.jpg` and `strip.jpg` to `OUT/<clip>/<id>/`, in a random
  order. Then it sets every file and folder to one fixed mtime. It does not
  copy `first.png` or `meta.json`.
- No path or file that the judge reads names the arm, the model or the seed.
  It refuses an `--out` path that names an arm or a model (from
  `arms-v1.json`), an `--out` that is not empty, and an `--out` inside a git
  work tree.
- It expects every seed in `arms-v1.json` for each arm and clip. It logs
  each missing run, or a run whose `run.json` status is not `ok`. It refuses
  to go on unless you add `--allow-missing`.
- The stills on disk must be exactly the stills in `meta.json`. Each copy
  must match its sha256 in `meta.json`, and the run's `clip.mp4` must match
  `clip_sha256`. Stale frames stop the command.
- `OUT/<clip>/PROMPT.md` is the prompt for one judge: the clip's folders in
  a random order, its checklist, and the numbered fixed defect list from
  the prompts file.
- The key maps each id to its arm, clip, seed, clip path and clip sha256. It
  goes to `$VG/judge/keys/<OUT name>.json`, mode 0600, outside the blind
  tree. Do not give it to the judge.

Give one subagent one `PROMPT.md`. Save its reply as JSON in a sibling
folder, `<OUT>-answers/<clip>.json`, never inside the blind tree.

`judge.py ingest` checks the whole reply before it writes anything:

- Each id must be in the key, once. A key repeated at any level of the JSON
  is an error.
- The reply must answer every id of each clip that it touches.
- Each checklist number must occur exactly once.
- Each defect type must name one entry of the fixed list. The prompt asks
  for the list number. These forms also count, with case and extra spaces
  ignored (#1565):
  - the list number: `2`, `"2"` or `"2."`;
  - the full label, or the text before " (" (`body morph`);
  - a prefix of two words or more that only one label starts with. A
    leading "a", "an" or "the" does not count as a word, and a prefix that
    ends on "or", "that", "is", "and" or "of" does not count;
  - a name in `DEFECT_ALIASES` in `judge.py` (`identity change`);
  - `"N <name>"` or `"N. <name>"` (`"3 identity change"`), when the name
    is entry N.

  One trailing `(note)` is kept as a note (`"identity change (outfit)"`),
  but only after a number, a full label, a short form or an alias. A note
  word that is in another entry's label and not in this one is an error
  (`"visible artifacts (watermark)"`), and so is a second trailing group. A
  name that matches two entries, or a number that disagrees with its name,
  is an error. A defect whose `frame` and `note` are both `...` is the
  template's example, and is an error. The refusal names the
  answer file, the clip id and the bad string, and lists every accepted
  form. The score file stores the full label as `type`, the list number as
  `type_number`, the judge's own text as `type_as_written` when it differs,
  and the note as `type_note`.
- Each clip must still have the sha256 it had at `blind`. A run remade since
  then is an error.

One error refuses the whole file. It then writes
`$VG/scores/<arm>/<clip>-s<seed>.json` for each run, in the gallery's schema,
with the items, the defects (`defect_list`) and the `clip_sha256` added. The
gallery shows "score is for another clip" when that hash differs from the
run's `run.json`. `ingest` refuses to replace a score file unless you add
`--overwrite`, and refuses a `--scores-root` outside the key's root unless
you add `--force-scores-root`. It logs the mean adherence and the total
defects for each arm.

```sh
export VG=~/bench-logs/videogen
export BLIND=$VG/judge/t2v-v1

uv run python scripts/videogen/judge.py blind --arms h3-t2v wan-t2v --out "$BLIND"
# Give $BLIND/dog-a/PROMPT.md to a subagent; save its reply.
mkdir -p "$BLIND-answers"
uv run python scripts/videogen/judge.py ingest --blind "$BLIND" \
    --answers "$BLIND-answers/dog-a.json" --judge "blind judge v1"
uv run python scripts/videogen/gallery.py
```

**Images (#1424).** `blind` works the same way for the image arms. Name
arms from one arms file; `--arms-file`, `--prompts` and `--clips` then
default to that file, its prompts file and its prompt list.

- The image is the evidence: `blind` writes `image.png` to
  `OUT/<prompt>/<id>/image.png`, with no frame extraction. The image must
  match the sha256 that its `run.json` records.
- `blind` does not copy the server's PNG. It re-encodes it: RGB, alpha
  flattened on white, LANCZOS to 1024x1024 (text-to-image) or 1024x576
  (edits), one compress level, and no ancillary chunk. The encoder, the
  chunks and the 2048x2048 size of `hidream-o1` would each name a model.
  The key records the source sha256 and the blind copy's own sha256, and
  `ingest` refuses a reply when the blind copy changed.
- An edit prompt's input images go once to
  `OUT/<prompt>/input/image-1.jpg`, `image-2.jpg`, and so on, in the order
  the request sent them. Each must match the sha256 that `edit-v1.json`
  pins. `PROMPT.md` names them as the reference, not as candidates.
- The random ids, the fixed mtime, the random order, the key outside `OUT`
  and every `ingest` check are the same as for clips.

```sh
export VG=~/bench-logs/videogen
export BLIND=$VG/judge/image-v1
uv run python scripts/videogen/judge.py blind \
    --arms qwen-image hidream-o1 z-image-turbo flux2-klein-4b --out "$BLIND"
export BLIND=$VG/judge/edit-v1
uv run python scripts/videogen/judge.py blind \
    --arms qwen-image-edit flux2-klein-4b-edit --out "$BLIND"
```

The first blind directories kept the key inside the tree, as `key.json`,
with no root and no clip paths. `ingest` still reads that format: pass
`--key "$BLIND/key.json"`. It then takes the root from `--root` (default
`$VG`) and finds each clip at `out/<arm>/<clip>-s<seed>/clip.mp4`.

## Clip judge: the best of 3 seeds (#1578)

`clip_judge.py` scores one clip's checklist with a local vision LLM. The
LLM is the rewrite LLM on the worker node (`http://10.0.0.2:8030`,
`qwen3.6-35b-a3b-nvfp4`, #1566). It reads the same images as the blind
judges: the stills `s*.jpg` and `strip.jpg`, checked against `meta.json`.
It gives one boolean per checklist item, as strict JSON.

- The judge prompt is `benchmarks/videogen/clip-judge-prompt-v1.json`. Its
  sha256 covers the text and the request settings: temperature 0, seed
  1578, thinking off, a JSON schema reply. `FROZEN_SHA256` in
  `clip_judge.py` pins it.
- A reply that does not parse is `unknown`, with a reason. No connection, a
  timeout or a 5xx is `error`. The script does not raise for a bad reply.
- **The replies are not reproducible.** Temperature 0 and a fixed seed do
  not make the server repeat itself. In the review, 6 re-runs matched no
  stored raw reply. On one clip, an action item flipped in 1 of 4 samples.
  `eval.jsonl` is the record; a re-run is a new measurement.

`clip_judge_eval.py` runs the judge over a stored set and writes
`eval.jsonl` (one row per clip, with the repo commit) and `eval.md` (the
metrics). `--reuse` rebuilds a report from `eval.jsonl` and sends no
request. It needs a new `--out`: it does not overwrite a report. The test
set runs once: the eval refuses a second run, another prompt, server, model
or output directory, and a set that holds a dev-set clip.

```sh
export VG=~/bench-logs/videogen
uv run python scripts/videogen/clip_judge.py \
    --frames $VG/1567/frames-out/rewrite-v1/bear-wheelbarrow-s1 \
    --prompts benchmarks/videogen/prompts/meme-v2.json --clip bear-wheelbarrow
uv run python scripts/videogen/clip_judge_eval.py --set test \
    --reuse $VG/1578/test/eval.jsonl --out "$(mktemp -d)/report"
```

**The pre-registration** is `benchmarks/videogen/clip-judge-prereg-v1.json`,
committed before the prompt work started.

- For each prompt-arm, the judge picks the seed with the highest action
  share. A tie goes to the higher all-items share, then to the lowest seed.
- G is the gain of the pick over the seed mean, in blind action share,
  averaged over the 20 prompt-arms and then over the two blind passes.
- The bar is G >= +0.040. In each pass, the pick must also beat the seed
  mean in more prompt-arms than it loses.

**How the prompt was made.** Three drafts on the #1562 dev set (36 clips).
There were 109 dev requests: 3 runs of 36, and 1 single-clip check with the
CLI before the first run.

| draft | change | dev G | action-item kappa (pass 1 / 2) |
|---|---|---|---|
| 1 | no `notes` field and fewer rules | +0.009 | 0.430 / 0.440 |
| 2 | a `notes` field first; rules for hidden parts and real actions | +0.009 | 0.511 / 0.530 |
| 3 | rules for who does the action and for its start and result | +0.131 | 0.688 / 0.707 |

- Draft 3 became v1. The dev numbers are in-sample.
- Each draft's prompt file is in `$VG/1578/dev/d1`, `d2` and `d3`, as
  `prompt.json`. Its sha256 matches the `prompt_sha256` of that run's rows.
- Draft 1 ran on code that was not committed yet. That code went into
  90cc8d54 at 02:57, together with the `notes` option and a report fix. The
  eval now marks a commit `-dirty` when a running script is untracked.

**Result on the #1567 test set (60 clips, one run, 2026-11-29): PASS under
the pre-registered rule.**

| pass | seed mean | judge pick | G | pick above / below / equal |
|---|---|---|---|---|
| 1 | 0.628 | 0.713 | +0.085 | 11 / 3 / 6 |
| 2 | 0.635 | 0.671 | +0.036 | 9 / 5 / 6 |

- G = +0.060. A bootstrap 95% interval over the prompt-arms is +0.004 to
  +0.114. This interval is not part of the bar.
- Pass 2 alone is +0.036, below the bar. The bar applies to the mean.
- The oracle ceilings are +0.078 and +0.131: the blind judge picks on one
  pass, and the pick is scored on the other. The eval recomputed both from
  the stored scores, and they match #1578.
- Agreement with the blind items: 0.861 and 0.857 (kappa 0.521 and 0.495).
  On the action items: 0.806 and 0.767 (kappa 0.563 and 0.479). The test
  kappa is lower than the dev kappa.
- Unknown: 0 of 60. Seconds per judgment: median 6.5, max 8.1, total 403.

**The gain to expect in make_clip is about +0.03, and it is not clearly
above zero.** The PASS stands, but much of it comes from the tie rule:

- The judge is lenient. It marked 400 of 462 items true (0.866). The blind
  passes marked 364 (0.788) and 368 (0.797) true on the same items.
- So the seeds often tie. 10 of 20 prompt-arms tie on judge action share.
  The all-items share breaks 3. The other 7 fall to the lowest seed, 6 of
  them to s1, and s1 was the best blind seed in several of them.
- In make_clip a seed number carries no information. With a uniform pick
  among the final ties, the expected G is +0.053 (pass 1) and +0.004
  (pass 2): a mean of +0.028 (exact 0.0285). Its bootstrap 95% interval is
  -0.024 to +0.081.
- "Always s1" gives +0.006. With a uniform random seed per prompt-arm, the
  chance of G >= +0.060 is 0.0335 (exact: 1443440/43046721).

**How much the result rests on a few prompts:**

- One test clip is also a dev clip. `rewrite-v1/retriever-cape-s3` (#1567)
  is byte-identical to `rewrite/retriever-cape-s3` (#1562): the same clip
  sha256, the same 6 image hashes, the same checklist. The eval now refuses
  a set that holds a clip of its dev set.
- Without the two topics that both sets hold (penguin-sled and
  retriever-cape, 16 prompt-arms): G is +0.115 and +0.043, mean +0.079.
- Leave one prompt out: G is +0.049 to +0.079.
- The top 3 prompt-arms give 0.694 of the 1.208 total gain.
- The two blind passes agree on 442 of 462 items (95.7%). They are not two
  independent replications.
- In retriever-cape, s3 scores 0.333 and s1 and s2 score 0.000, in both
  arms and both passes. The oracle gains +0.222 there. The judge picks a
  0.000 seed in both arms (-0.111 per arm per pass). This is a judge miss,
  not a limit of best of N.

The test run used commit 4247cf1e. The report is
`$VG/1578/test/eval.md` (sha256 `f1b1c9f1…`), and the rows are in
`eval.jsonl` (sha256 `910d12ed…`). The seed-neutral and sensitivity
numbers come from the same rows, rebuilt with `--reuse` into a new
directory. The v1 selector does not go into make_clip.

## Clip judge: selector v2 on the spent clips (#1583, step 1)

Step 1 of #1583 asks one question: can the tie-break use information
instead of the seed number? It compares three scores on the 96 spent clips
(#1562: 36, #1567: 60). Every request uses the frozen v1 judge prompt, so
only the scoring differs.

- `clip_judge.py --logprobs N` asks for the top N token logprobs. Each
  item then also gets P(true), read at the token of its `true`/`false`
  value. The verdicts still come from the strict parser. vLLM 0.32 returns
  logprobs under the JSON schema: the value is one token (` true` or
  ` false`), and the other value is in the top list.
- `clip_judge_eval.py --set spent` judges each clip 3 times (sample-major,
  resumable). It refuses an output inside `$VG/1578/`, `$VG/1562/` or
  `$VG/1567/`, any prompt but the frozen one, and `--logprobs` outside 1-20.
  It writes only under `$VG/1583/` or into a new or empty directory. It
  refuses a directory whose `eval.md` exists: a finished run is a record.
  A resume must use the same samples, logprobs, model and server.
- A row with no full P(true) scores as unknown for (b) and (c). Any such
  row drops (b) and (c) from the gate.
- The scores: (a) the mean action share over the 3 samples, then the mean
  all-items share; (b) the sum of the action items' P(true), then of all
  items', from one sample; (c) the mean of the (b) sums over the samples.
  An exact tie left is a uniform pick, scored by its expected value.

```sh
export VG=~/bench-logs/videogen
# Rebuild the report from the stored rows. It sends no request.
uv run python scripts/videogen/clip_judge_eval.py --set spent \
    --reuse $VG/1583/eval.jsonl --out "$(mktemp -d)/report"
# A new run: 288 requests to the rewrite unit, into a new directory.
uv run python scripts/videogen/clip_judge_eval.py --set spent \
    --out "$(mktemp -d)/spent"
```

**Result (2026-11-29, 288 requests, 0 unknown, commit 07dff2c5): FAIL.**
The gate was: the best of (a), (b) and (c) has a seed-neutral G of at
least +0.050 on #1567 (the mean of both blind passes) and above 0 on #1562.

| score | #1567 G (pass 1 / 2, mean) | #1562 G (mean) | prompt-arms still tied on #1567 |
|---|---|---|---|
| v1, one sample (reference) | +0.069 / +0.034, **+0.052** | +0.072 | 10, 10, 11 |
| (a) 3 samples | +0.056 / +0.019, **+0.037** | +0.058 | 7 |
| (b) P(true), one sample | +0.056 / +0.026, **+0.041** | +0.104 | 0 |
| (c) P(true), 3 samples | +0.056 / +0.024, **+0.040** | +0.044 | 0 |

- None of (a), (b) and (c) reaches +0.050 on #1567. The highest is (b),
  at +0.041. v1 is the reference, not a candidate.
- On #1567, (b) and (c) remove every tie but do not beat v1 with a random
  tie-break. On #1562, (b) does: +0.104 against +0.072. P(true) is nearly
  binary: only 33 of 2286 items fall between 0.05 and 0.95.
- One run cannot resolve differences of this size. (b) on each #1567
  sample alone gives +0.040, +0.023 and +0.060: a range of 0.037. That is
  more than twice the 0.015 spread between the selectors. The third sample
  alone would have passed the gate.
- v1 with a random tie-break gives +0.051, +0.053 and +0.050 on the 3 new
  samples of #1567. The #1578 run gave +0.028. These data do not show why
  that run differs.
- The judge is not stable from one sample to the next. On #1567, 30 of 462
  items flip in at least one of the 3 samples (22 of 180 action items). On
  #1562, 29 of 300 items flip (20 of 102 action items).
- P(true) is not well calibrated. On items that the blind passes mark false,
  its mean is 0.54 on #1567 and 0.28 to 0.29 on #1562. On #1567, its Brier
  score (0.140) is almost the same as the plain verdict's (0.142).
- These sets are spent: #1562 tuned the prompt, and #1567 measured it in
  #1578. The choice among the scores is in-sample, so a pass would only
  have justified the A/B. Under the #1583 plan, the work stops at step 1.

The report is `$VG/1583/eval.md` (sha256 `b5da07b0…`), with
`selectors.json` beside it. The rows are in `eval.jsonl` (sha256
`e02b4dc6…`). These rows predate the review fixes: they carry no `samples`
or `p_logprobs` field. `$VG/1583/reuse-review/` holds the same report
rebuilt with the review's wording and the G of each sample.

## A14B against FastWan on the stored rewrites (#1585)

Does a second model follow the action better than FastWan on the meme
prompts? The A14B arm is `wan-t2v-4step` of `fast-arms-v1.json` (the #1412
recipe: BF16, 4 Euler steps, 832x480, 81 frames at 16 fps), on the worker
at `:8041`. The 9 scored #1412 clips peaked at 79.61-81.5 GiB, 8 of them at
81.13-81.5 GiB, so plan for 81.5 GiB. The worker's always-loaded rewrite
unit must stop for the run, about 75 min. Only the operator stops it.

The hypotheses are frozen in
[`a14b-vs-fastwan-prereg-v1.json`](../../benchmarks/videogen/a14b-vs-fastwan-prereg-v1.json),
before the first A14B clip. `PREREG_SHA256` in `a14b_ab.py` pins it, and
`run` and `analyze` refuse unless it is committed and unchanged.

- **Primary:** per (prompt, seed), A14B's action share minus FastWan's,
  each the mean over two blind passes; 30 pairs. The pair shares the stored
  rewrite text; the seed carries no shared noise across the two models.
- **The verdict:** BETTER only if the pair-level exact sign test gives
  p < 0.05 with A14B ahead AND the 95% bootstrap interval of the mean
  difference (10000 resamples of the 10 prompts, seeds kept together,
  seed 1585) lies wholly above 0. WORSE is the mirror. Anything else is
  LEVEL.
- **On LEVEL:** FastWan stays, and A14B gets no more work without a new
  prereg. The report says "a gain of +0.10 or more is ruled out" when the
  interval's upper bound is below +0.10 (the minimum effect of interest),
  else "inconclusive".
- **Reported, not gated:** a sign test over the 10 prompt means, the
  leave-one-prompt-out range, the prompts with an A14B win, Wilcoxon, all
  items, defects, each pass alone and the agreement between passes.
- **Report:** seconds per clip, Wh and peak memory.

The FastWan arm is the 30 clips of #1567 `rewrite-v1`, reused as they are.
The A14B arm sends the same 30 stored rewrites with the same seeds. The
prereg names each FastWan clip by path and sha256, each rewrite by sha256,
the `rewrites.json` sha256 and the recipe block's sha256. `run` never asks
the rewrite LLM for anything, and writes only under `$VG/1585/`. The prereg
is also the arms file of the blind passes, so the judge sees the meme-v2
checklists.

**The worker claim.** `serve.py --start --host` takes no claim, so without
one the worker reads FREE for the whole run, and a peer's two-node launcher
would pass its gate. `a14b_ab.py claim` takes a session claim on the worker
(`#1585 A14B arm`) before the server starts; it needs `LOCAL_LLM_AGENT`,
`LOCAL_LLM_MODEL` and `LOCAL_LLM_EFFORT`. `run` refuses unless the worker
holds exactly that claim, before the first clip and before each clip.
`a14b_ab.py release` drops it after the server's scope stops. Only the
agent that took it can release it.

**The LoRA check.** Before the first request, `run` reads the server log on
the worker over ssh and refuses unless it holds exactly two `N lora keys
loaded into WanTransformer3DModel` lines with N > 0, and no `Missing loading
lora key` or `Skip LoRA` line. Each run.json keeps the two lines.

These commands were not run when this section was written: they need the
operator's word and the worker.

```sh
export REPO=~/git/local-llm
export VG=~/bench-logs/videogen
export AB=$VG/1585
export BLIND1=$VG/blind-1585-1
export BLIND2=$VG/blind-1585-2
export PREREG=benchmarks/videogen/a14b-vs-fastwan-prereg-v1.json
cd "$REPO"

# 0. The operator stops local-llm-videogen-rewrite.service on the worker.
#    Their step, not yours.

# 1. Claim the worker. It refuses unless the worker is free.
uv run python scripts/videogen/a14b_ab.py claim

# 2. Start the A14B server on the worker, under that claim.
uv run python scripts/videogen/serve.py --model wan-t2v-4step --start --host 10.0.0.2
# Ready when this lists Wan-AI/Wan2.2-T2V-A14B-Diffusers+lightx2v-4step.
curl -s http://10.0.0.2:8041/v1/models

# 3. The 30 jobs with no request, then the run: 30 clips, about 58 min.
#    run checks the claim and the LoRA lines itself.
uv run python scripts/videogen/a14b_ab.py run --dry-run
uv run python scripts/videogen/a14b_ab.py run

# 4. Stop the A14B server (the scope serve.py started), then release the claim.
ssh 10.0.0.2 systemctl --user stop wan-omni.scope
uv run python scripts/videogen/a14b_ab.py release

# 5. The operator starts local-llm-videogen-rewrite.service again now:
#    judging needs no worker.

# 6. Two blind passes of both arms: 60 clips each, new ids each. Give each
#    $BLIND1/<prompt>/PROMPT.md to a new subagent, then the same for $BLIND2
#    with other subagents. Save each reply as $BLIND1-answers/<prompt>.json
#    (10 replies per pass).
uv run python scripts/videogen/judge.py blind --arms fastwan-t2v wan-t2v-4step \
    --arms-file "$PREREG" --root "$AB" --out "$BLIND1"
uv run python scripts/videogen/judge.py blind --arms fastwan-t2v wan-t2v-4step \
    --arms-file "$PREREG" --root "$AB" --out "$BLIND2"
mkdir -p "$BLIND1-answers" "$BLIND2-answers"

# 7. Ingest every reply, each pass into its own scores directory.
for PASS in 1 2; do
    BLIND=$VG/blind-1585-$PASS
    for ANSWERS in "$BLIND-answers"/*.json; do
        case "$ANSWERS" in *.numbered.json | *.raw.json | *.as-judged.json) continue ;; esac
        uv run python scripts/videogen/judge.py ingest --root "$AB" --blind "$BLIND" \
            --scores-root "$AB/scores-$PASS" \
            --answers "$ANSWERS" --judge "blind judge a14b-vs-fastwan pass $PASS"
    done
done

# 8. The pre-registered verdict and numbers.
uv run python scripts/videogen/a14b_ab.py analyze --scores "$AB/scores-1" "$AB/scores-2"
```

`run` resumes: a good A14B run is skipped. A run made under another prereg,
recipe, prompt, seed or commit stops it. `analyze` refuses a missing or
extra score or run in either pass, a score of another clip than the run on
disk, and A14B runs from more than one commit.
