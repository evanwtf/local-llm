# What to run on one DGX Spark

**This page is for you if you have one NVIDIA DGX Spark and want a coding agent
that runs on it, not in the cloud.** It names the model and server to run,
gives the commands, and shows the tests behind each choice. With two Sparks,
read [the two-Spark page](../Cortex-X925-128GB-GB10-x2/RECOMMENDATIONS.md).

**The results span 2026-09-11 to 2026-10-24 and a December 2026 refresh
(2026-12-08 to 2026-12-11).** Each row gives its own dates and client version.
Models and servers change every week, so treat older rows as a starting point.

> **Review this agent's work.** In one run, Inkling 2 Mini + DFlash2 passed
> every hidden test on 5 of 21 hard tasks (October: at most 1 of 21). Single-Spark
> stacks still trail the two-Spark pick (97–99% of hidden tests).

---

## How we test

We give a coding agent real programming work, and we let the project's own
tests decide whether it did the work. No model grades another model.

**The agent.** [OpenCode](https://opencode.ai). In October it ran on a separate
laptop and sent its requests to the Spark over the network, as you would use
it. The September rows ran it on the Spark itself, so they leave out the
network round trip, which costs the fast rows the most ([#342]).

**The project.** [gmail-archive](https://github.com/evanwtf/gmail-archive) is
a real Python program that archives Gmail and serves it in a web page. Its
tests were written before this benchmark existed.

**The tasks.** There are three sets:

- **The standard set (10 tasks).** In 8 tasks we delete the body of one or two
  functions. We keep the name and the types, and usually the description, and
  ask the agent to write the body again. In 2 tasks the agent writes a small
  command-line script from a description.
- **Replay (7 tasks).** We take a real commit that added a feature, undo it,
  describe the feature in plain words, and ask the agent to build it again.
  The features change 37 to 583 lines across 1 to 9 files.
- **Hard (7 tasks).** Five replay features again, but we hide some of the
  tests from the agent. Two more tasks undo five commits at once: a rebuild of
  the web interface, 1,643 added lines across 17 files. One of the two does not
  tell the agent which tests to run.

**Pass or fail.** A trial passes when the tests the agent could see pass. A
trial fails if the agent edits a test, or if it does not finish in 30 minutes.
Every task runs 3 times. The September rows ran the standard set only, often
9 times a task.

**The hidden re-grade.** After a hard task, we put the hidden tests back and
run them ([#726]). An agent can pass the visible tests and still fail the
hidden ones: it wrote code to fit the tests it saw, not the feature.

**Time.** Each time on this page is a median over a set's passing trials: how
long one task takes.

**What this does not show.** It shows whether the agent finishes the job, not
whether the code is good. gmail-archive is public, so a model may have seen
these commits in training. The full method is in
[`METHODOLOGY.md`](../../benchmarks/agent/METHODOLOGY.md).

---

## 1. Run the choice that passed every visible test

**Qwen3.6-35B-A3B, NVFP4, on SGLang, with thinking off** ([#553], [#1087]).

**On the Spark.** This is SGLang's official image, pinned by digest.
`--moe-runner-backend flashinfer_cutlass` is required: the default runner
refuses this model's format on the GB10.

```sh
# SGLang nightly (nightly-cu134-20260909-708f51e) serving Qwen3.6-35B-A3B-NVFP4 (~22 GiB)
docker run --rm --name a3b-sglang --gpus all --network host --ipc=host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp/home -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" \
  lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927 \
  python3 -m sglang.launch_server \
  --model-path nvidia/Qwen3.6-35B-A3B-NVFP4 --served-model-name qwen3.6-35b-a3b-nvfp4 \
  --host 0.0.0.0 --port 8030 --context-length 262144 --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.60 --max-running-requests 8 \
  --moe-runner-backend flashinfer_cutlass \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

**On the laptop.** Replace `SPARK-IP` with the Spark's address on your network:

```sh
curl -fsSL https://opencode.ai/install | bash
mkdir -p ~/.config/opencode
cat > ~/.config/opencode/opencode.json <<'JSON'
{
  "$schema": "https://opencode.ai/config.json",
  "model": "spark/qwen3.6-35b-a3b-nvfp4",
  "provider": {
    "spark": {
      "name": "DGX Spark (LAN)",
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://SPARK-IP:8030/v1", "apiKey": "local" },
      "models": { "qwen3.6-35b-a3b-nvfp4": { "tool_call": true, "reasoning": false } }
    }
  }
}
JSON
cd ~/some/project
opencode run --standalone "add a --verbose flag to the CLI and a test for it"
```

**Run it from the project directory, with `--standalone`.** Without
`--standalone`, OpenCode 2 attaches to a background service that can hang the
next run ([#1086]). Without Docker, see [`howto.md`](howto.md).

**Why this one.** On 2026-10-20 it passed every visible test: standard 30/30,
replay 21/21, hard 21/21. But it passed only 58.4% of the hidden tests.
Inkling 2 Mini + DFlash2 (section 2) tied it on time: replay + hard 5,356.2 s
against 5,381.7 s, one run each, on OpenCode 2.5.1 against 2.0.32. It passed
39/42 visible and 70.5% hidden. A retest is in progress ([#1711]).

---

## 2. Or choose by what you need

These rows ran from the laptop across all three task sets (October rows on
OpenCode 2.0.29–2.1.1; December row on OpenCode 2.5.0–2.5.1).

| choose this if | model and server | tested | standard | replay | hard | hidden tests passed |
|---|---|---|---|---|---|---|
| **you want every visible test to pass** (section 1) | Qwen3.6-35B-A3B NVFP4, thinking off, on SGLang ([#1087]) | 2026-10-20 | 30/30, 34.8 s | **21/21**, 219.4 s | **21/21**, 377.2 s | 223 of 382 (58.4%); 0 of 21 tasks whole |
| **you want more hidden tests to pass** (one run; retest in progress) | Inkling 2 Mini NVFP4 + DFlash2 (`reasoning_effort=low`), MiaAI TensorFold ([#1688], [#1711]) | 2026-12-09 to 12-11 | 30/30, 26.1 s | 20/21, 114.2 s | 19/21, 249.3 s | 249 of 353 (70.5%); 5 of 21 tasks whole |
| **you want GLM-5.3-Flash on one Spark** | GLM-5.3-Flash EXL3 2.5bpw + DFlash2 (`reasoning_effort=low`), MiaAI TensorFold ([#1716]) | 2026-12-11 | 30/30, 38.4 s | **21/21**, 192.7 s | 19/21, 366.4 s | 266 of 361 (73.7%), not separated from Inkling (one run each); 1 of 21 tasks whole |
| **you want an NVIDIA model that finishes long tasks** | Nemotron-3.5-Bolt-74B-A9B (IQ2 QAT GGUF), thinking off, on llama.cpp b11669 + LiLiCorr DFlash ([#1103]) | 2026-10-15 to 10-16 | 30/30, 85.7 s | 19/21, 435.5 s | 18/21, 780.1 s | 203 of 315 (64.4%); 0 of 21 |
| **you want a dense model** | Qwen3.8-27B NVFP4, thinking off, on SGLang + DFlash2 ([#1091]) | 2026-10-20 | 30/30, 78.2 s | 20/21, 500.2 s | 16/21, 946.2 s | 172 of 266 (64.7%); 0 of 21 |
| **you want one binary, no Python** | Qwen3.8-Flash-Next UD-Q3_K_XL, thinking off, on llama.cpp ([#1089]) | 2026-10-15 | 29/30, 70.5 s | 20/21, 413.0 s | 12/21, 823.4 s | 150 of 199 (75.4%); 1 of 21 |

"Tasks whole" counts hard tasks (out of 21) where every hidden test passed. A
trial that times out gets no hidden score, so percentage alone favors setups
that skip long tasks; "tasks whole" avoids that bias.

**For a dense model, use NVIDIA's checkpoint.** `nvidia/Qwen3.8-27B-NVFP4`
(@`482ca0f3`) matched or beat the row above (replay + hard 37/42 vs. 34/41) and
is 11 GB smaller ([#1220]).

---

## 3. Tested and not chosen

| model and server | tested | result | issue |
|---|---|---|---|
| Qwen4-35B-A3B-FP8 + DFlash2, thinking on (`low`), MiaAI TensorFold | 2026-12-08 to 12-11 | standard 30/30 (934.2 s sum); replay 21/21, hard 14/21 (**186 of 206, 90.3% hidden; 7 of 14 scored whole** on single-commit tasks), but 0/6 on multi-commit span tasks (30-min timeouts at 29,098 median reasoning tokens); screened out (35/42) | [#1685], [#1712] |
| Qwen4-35B-A3B-FP8 + DFlash2, thinking off, MiaAI TensorFold | 2026-12-08 to 12-09 | standard 30/30 (225.9 s sum, one run); replay + hard 18/28 (64.3%), hidden 90 of 132 (68.2%), stopped early | [#1685], [#1701] |
| Inkling 2 Mini NVFP4 + DSpark, stock TensorFold v1.4.0 | 2026-12-08 | standard 30/30, 432.3 s sum (201.3% of MiaAI DFlash2's 214.8 s) | [#1688] |
| Qwen4-35B-A3B-FP8 + DFlash2, thinking off, Quasar v0.19.9+1 (`70ef02f`) SGLang | 2026-12-09 | standard 30/30, 594.9 s sum (277.0% of Inkling 2 Mini's 214.8 s) | [#1678] |
| Qwen3.6-35B-A3B NVFP4 on vLLM 0.32.0 | 2026-10-22 | replay + hard 41/42 (5,676.3 s sum); hidden 192 of 361 (53.2%). No gain | [#1088] |
| Flash-Next Q3 with `q8_0` KV cache, llama.cpp b11827 | 2026-10-23 | standard 30/30; replay + hard 17/26, all 9 failures 30-min timeouts | [#1090] |
| Nemotron-3.5-Bolt on TensorFold | 2026-10-18 | standard 29/30; replay 20/21; hard 15/21; hidden 156 of 222 (70.3%) | [#1127] |
| Qwen3.8-Flash-Next FP4-Local on vLLM and TensorFold | 2026-10-17, 10-21 | stopped for too many failures (vLLM 27/37; TensorFold 18/28) | [#1108], [#1143] |
| Flash-Next EXL3 (vllm-exl3 + MTP); GLM-5.3-Flash EXL3 K2 (vLLM); Ollama `qwen3.6:27b-coding` | September | corrupt output; out of memory beside agent; 59/70 (84%, no NVFP4/MXFP8) | [#434], [#298], [#293] |

---

## 4. Older results: the standard set only

Ran 2026-09-11 to 09-19 on the Spark (OpenCode 1.18) and 2026-10-14 from the
laptop (OpenCode 1.19.0), standard set only. "Worst" is the slowest pass.

| setup | tested | passed | median | worst | issue |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B NVFP4 on SGLang (October fastest) | 2026-09-19 | **90/90** | **28.5 s** | 136 s | [#553] |
| Qwen3.6-35B-A3B NVFP4 on vLLM 0.29.0 (452 tok/s at 16 req) | 2026-09-14 to 09-19 | 379/402 (94%) | 35.3 s | 318 s | [#335], [#477] |
| Flash-Next Q3 on llama.cpp (simplest server) | 2026-09-12 to 09-19 | **331/331** | 67.3 s | 1,059 s | [#524] |
| Flash-Next Q3, `q8_0` KV cache | 2026-09-12 to 09-14 | 90/90 | 61.4 s | 1,528 s | [#344] |
| Qwen3.8-27B NVFP4 on SGLang + DFlash2 (dense) | 2026-09-18 to 09-19 | 90/90 | 44.2 s | 279 s | [#303], [#350] |
| Flash-Next NVFP4 (NVIDIA) on vLLM + MTP-3 (262K ctx) | 2026-09-18 | 90/90 | 68.0 s | 1,115 s | [#493] |
| Flash-Next Q3 on llama.cpp, thinking on | 2026-09-11 to 09-14 | 118/119 | 127.4 s | 394 s | [#333] |
| Nemotron-3.5-Lightning-30B-A3B NVFP4, TensorFold 1.0.11 | 2026-10-14 | 30/30 | 33.7 s | 236.5 s | [#1066], [#1093] |

What still holds:

- **Fast turns beat fast tokens.** vLLM took more turns than Q3 (11 vs. 9) in
  half the time (2.8 s vs. 6.2 s/turn); Flash-Next NVFP4 had higher tok/s
  (39–50) at 193% of vLLM's time ([#317], [#354]).
- **Cap reasoning effort.** Uncapped thinking cost 356% time on Qwen3.8-27B
  ([#303]) and caused 0/6 span timeouts on Qwen4-35B-A3B despite 90.3%
  single-commit hidden accuracy ([#1712]). Keep `max_tokens` > 256 ([#349]).
- **Leave memory for the agent** if running locally ([#485]); llama.cpp has no
  FP8 KV here ([#344]).

---

## Where the rest went

| for | see |
|---|---|
| this page before 2026-10-27, with the full reasoning | [`recommendations-archive-2026-10-27.md`](recommendations-archive-2026-10-27.md) (frozen) |
| every row, step by step from a clean Spark | [`howto.md`](howto.md) |
| running the box: ports, Prometheus, the vLLM setup | [`docs/dgx-spark-runbook.md`](../../docs/dgx-spark-runbook.md) |
| every trial, one JSON line each | [`results.jsonl`](results.jsonl) |
| a section 4 row, again | `uv run python scripts/reco_rows.py --results hardware/Cortex-X925-128GB-GB10/results.jsonl <backend>...` |

This page stays at or under 2,000 words: `tests/test_recommendations_budget.py`
fails CI past that, and its docstring says where new evidence goes.

[#293]: https://github.com/evanwtf/local-llm/issues/293
[#298]: https://github.com/evanwtf/local-llm/issues/298
[#303]: https://github.com/evanwtf/local-llm/issues/303
[#317]: https://github.com/evanwtf/local-llm/issues/317
[#333]: https://github.com/evanwtf/local-llm/issues/333
[#335]: https://github.com/evanwtf/local-llm/issues/335
[#342]: https://github.com/evanwtf/local-llm/issues/342
[#344]: https://github.com/evanwtf/local-llm/issues/344
[#349]: https://github.com/evanwtf/local-llm/issues/349
[#350]: https://github.com/evanwtf/local-llm/issues/350
[#354]: https://github.com/evanwtf/local-llm/issues/354
[#434]: https://github.com/evanwtf/local-llm/issues/434
[#477]: https://github.com/evanwtf/local-llm/issues/477
[#485]: https://github.com/evanwtf/local-llm/issues/485
[#493]: https://github.com/evanwtf/local-llm/issues/493
[#524]: https://github.com/evanwtf/local-llm/issues/524
[#553]: https://github.com/evanwtf/local-llm/issues/553
[#726]: https://github.com/evanwtf/local-llm/issues/726
[#1066]: https://github.com/evanwtf/local-llm/issues/1066
[#1086]: https://github.com/evanwtf/local-llm/issues/1086
[#1087]: https://github.com/evanwtf/local-llm/issues/1087
[#1088]: https://github.com/evanwtf/local-llm/issues/1088
[#1089]: https://github.com/evanwtf/local-llm/issues/1089
[#1090]: https://github.com/evanwtf/local-llm/issues/1090
[#1091]: https://github.com/evanwtf/local-llm/issues/1091
[#1093]: https://github.com/evanwtf/local-llm/issues/1093
[#1103]: https://github.com/evanwtf/local-llm/issues/1103
[#1108]: https://github.com/evanwtf/local-llm/issues/1108
[#1127]: https://github.com/evanwtf/local-llm/issues/1127
[#1143]: https://github.com/evanwtf/local-llm/issues/1143
[#1220]: https://github.com/evanwtf/local-llm/issues/1220
[#1678]: https://github.com/evanwtf/local-llm/issues/1678
[#1685]: https://github.com/evanwtf/local-llm/issues/1685
[#1688]: https://github.com/evanwtf/local-llm/issues/1688
[#1701]: https://github.com/evanwtf/local-llm/issues/1701
[#1711]: https://github.com/evanwtf/local-llm/issues/1711
[#1712]: https://github.com/evanwtf/local-llm/issues/1712
[#1716]: https://github.com/evanwtf/local-llm/issues/1716
