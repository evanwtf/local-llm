# What to run on two DGX Sparks

**This page is for you if you have two NVIDIA DGX Sparks joined by their
ConnectX-7 cable and want a coding agent that runs on them, not in the cloud.**
It names the model and server to run, gives the commands, and shows the tests
behind each choice. With one Spark, read
[the single-Spark page](../Cortex-X925-128GB-GB10/RECOMMENDATIONS.md).

**The results span 2026-10-19 to 2026-12-12**, with the 1,900 MHz clock cap
active since 2026-10-31. Each row gives its own dates; models and servers move
fast, so older rows are starting points.

---

## How we test

We give a coding agent real programming work, and we let the project's own
tests decide whether it did the work. No model grades another model.

**The agent.** [OpenCode](https://opencode.ai), on a separate laptop, sends
its requests to the Sparks over the network. That is how you would use it.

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
Every task runs 3 times.

**The hidden re-grade.** After a hard task, we put the hidden tests back and
run them ([#726][i726]). An agent can pass the visible tests and still fail the hidden ones:
it wrote code to fit the tests it saw, not the feature. That second check is
what separates the best stacks.

**Time.** We take each task's median time over its 3 trials, and add them up
over the 14 replay and hard tasks. That total is how long you wait.

**What this does not show.** It shows whether the agent finishes the job, not
whether the code is good. gmail-archive is public, so a model may have seen
these commits in training; section 3 says how much that matters. The full
method is in [`METHODOLOGY.md`](../../benchmarks/agent/METHODOLOGY.md).

---

## 1. Run the best all-around choice

**DeepSeek-V4.1-Flash-1017, quantized to 2.7 bits per weight (EXL3), served by
vLLM with ExLlamaV3** ([#1160][i1160]). These are the steps we ran. Do steps 1
and 3 on both Sparks, and the rest on the first one (the head).

```sh
# 1. The server recipe, at the commit we tested (a later one measured worse: section 4)
git clone https://github.com/sudoingX/dgx-spark-deepseek-v41 ~/dsv41_recipe
cd ~/dsv41_recipe && git checkout cc59c360

# 2. Build the images, with no other GPU container running
PEER=<worker> ./install.sh

# 3. The model, plus two files from DeepSeek, at the same path on both Sparks
hf download 0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw \
  --revision e34ef55bda7c37d17d8dcc86a8a64e7cb875481e --local-dir ~/models/dsv41-1017-exl3
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir ~/models/dsv41-1017-exl3

# 4. Start the server on both Sparks, with reasoning effort low (the default is high)
HEAD=<head> WORKER=<worker> PORT=8888 SERVED=DeepSeek-V4.1-Flash-1017-EXL3 \
  MODEL_DIR=$HOME/models/dsv41-1017-exl3 \
  EXTRA='--default-chat-template-kwargs {"reasoning_effort":"low"}' \
  ./scripts/launch/dsv41_tp2.sh up          # stop: ./scripts/launch/dsv41_tp2.sh down
```

The first start took 9 minutes. On the laptop, point an OpenCode provider at
`http://<head>:8888/v1` with model `DeepSeek-V4.1-Flash-1017-EXL3` and
`"limit": { "context": 262144, "output": 16384 }`. Do not set a reasoning
effort in OpenCode; the server sets it. Every row in section 2, step by step
from two clean Sparks, is in [`howto.md`](howto.md).

---

## 2. Or choose by what you need

Each row answers one need. "Replay + hard" is 14 tasks × 3 trials. Times are
the sum of task medians; a percentage compares it with the best all-around
choice.

| choose this if | model and server | tested | replay + hard | hidden tests passed | standard set | standard set at 1,900 MHz |
|---|---|---|---|---|---|---|
| **you want the best all-around agent** | DeepSeek-V4.1-Flash-1017, EXL3 2.7 bpw ([0xSero][w-sero1017]), on vLLM + ExLlamaV3 ([sudoingX recipe][r-sudoingx] @`cc59c360`) · [#1160][i1160] | 2026-10-19 to 10-26, 3 runs, uncapped, OpenCode 2.0.32 and 2.1.4 | **41/41**, 4,782.4 s (the slowest run) | **369 of 380 (97.1%)**; 17 of 20 tasks whole | 30/30, 504.4 s | 10/10, 545.1 s, stopped early |
| **you want about half the time on short tasks, and your tests cover the job** | GLM-5.3-Flash, EXL3 4 bpw ([Mia-AiLab][w-tfq]), on TensorFold v0.6.0 ([MiaAI-Lab recipe][r-tf-mia] @`3906ac6`) · [#1095][i1095], [#1465][i1465] | 2026-10-19 to 11-22 | 41/42, 4,048.3 s against the pick's capped 4,135.6 s (97.9%), one run, different clients | 289 of 390 (74.1%); 4 of 21 tasks whole | 90/90, **245.7 s** (2026-11-22) against the pick's 504.4 s | 30/30, **256.6 s** against the pick's 545.1 s, same day (47.1%; an earlier GLM build) |
| **hidden tests matter most, and you can retry a stalled task** | DeepSeek-V4.1-Flash-1017, EXL3-EAQ-v1 2.9 bpw ([Mia-AiLab][w-eaq1017]), on TensorFold ([MiaAI-Lab recipe][r-dsv41-1017-mia]) · [#1168][i1168] | 2026-10-19; again 2026-10-25 | 38/42, 6,226.4 s (130.2%) | **361 of 361 (100.0%)**; 19 of 21 tasks whole | 10/10, 660.4 s, stopped early | 10/10, 641.6 s, stopped early |
| **you need image input** | DeepSeek-V4-Flash-Vision-Exp on vLLM ([MiaAI-Lab recipe][r-dsv4v]) · [#1097][i1097] | 2026-10-24 | not run | — | 10/10, 871.2 s (332.0% of GLM's 262.4 s that day), stopped early | 10/10, 970.0 s, stopped early |
| **you have one Spark** | [the single-Spark page](../Cortex-X925-128GB-GB10/RECOMMENDATIONS.md) | | | | | |

"Tasks whole" counts hard tasks where every hidden test passed. **Context:**
the best all-around choice serves 262,144 tokens. DeepSeek on TensorFold
serves up to 1,048,576, but the agent sent at most 262,144, so we have not
measured long context. Only the vision row takes images.

**The 1,900 MHz cap.** Both Sparks cap the GPU clock at 1,900 MHz since
2026-10-31 ([#1319][i1319]). Standard-set re-runs on 2026-11-01 ([#1334][i1334])
passed every trial in the same order: GLM held steady, DeepSeek-1017 ran up to
~10% slower, and vision 11%–22% slower. On replay + hard under the cap
([#1348][i1348]), the pick went **42/42** in **4,135.6 s**, **386 of 390
(99.0%)** hidden tests, **20 of 21** whole — within its uncapped range
(4,098.8–4,782.4 s).

---

## 3. Why this order

Rule: pure correctness wins, while cutting ~50% of time is also valuable.

- **Hidden tests separate the leaders.** Visible rates overlap (41/41, 42/42,
  38/42), while hidden tests split DeepSeek (97.1%–100.0%) from GLM (72.8%–74.1%).
- **Why not the 100% row?** It stalled in 4/42 trials (two empty first turns
  [#1177][i1177], one timeout, one `touched_tests`) and repeated 35/39 visible
  ([#1246][i1246]). The pick passed 161/161 across four runs (4,098.8–4,782.4 s;
  97.1%–99.0% hidden; [#1255][i1255], [#1262][i1262], [#1348][i1348]).
- **Keep the claim small.** Both DeepSeek rows restored ~43% of replay files
  verbatim vs. ~1% for GLM, so part of DeepSeek's lead may be training recall.
  They also use different quantizers.
- **Set reasoning effort to `low`.** DeepSeek defaults to high and GLM falls
  back to max; on GLM, `high` took 171% of `low`'s time and passed 0/6 web-UI
  trials ([#840][i840]).

---

## 4. Tested and not chosen

| model and server | tested | result | issue |
|---|---|---|---|
| Inkling 2 Mini NVFP4 on vLLM (TP=2, main / DSpark) | 2026-11-21 to 11-22 | fastest standard (90/90, 210.5 s / 212.5 s); replay + hard 42/42, 4,303.5 s, hidden 279/390 (71.5%, 5/21 whole); runs almost as fast on one Spark | [#1438][i1438], [#1448][i1448], [#1458][i1458] |
| Inkling 2 Small EXL3 2.55 bpw, MiaAI TensorFold v1.2 | 2026-12-08 to 12-09 | standard 30/30 (283.9 s); replay + hard 38/42, 5,356.9 s (126.7% of GLM `3fd60df`'s 4,227.4 s), hidden 214/274 (78.1%, 3/17 scored whole), cut; older evanguo build 100/100 at 526.2 s | [#1687][i1687], [#1700][i1700], [#1435][i1435] |
| GLM-5.3-Flash EXL3 v2 4 bpw + DFlash2, TensorFold Zig ([recipe][r-glm-zig] @`ccfc2be6`) | 2026-12-12, one run | kept after one run, tied with `3906ac6` on time: replay + hard 41/42, 3,993.1 s against 4,048.3 s (98.6%; OpenCode 2.5.1 against 2.3.2); hidden 290/390 (74.4%, 1/21 whole); standard 30/30, 271.7 s against 245.7 s (110.6%). Vision not measured. Retest in progress | [#1718][i1718] |
| GLM-5.3-Flash EXL3 4 bpw + DFlash2, stock TensorFold v1.4.2 | 2026-12-12 | standard 30/30, 332.1 s (135.2% of 245.7 s), cut; the Zig v2 row took 81.8% of its time (271.7 s against 332.1 s, one run each) | [#1717][i1717] |
| GLM-5.3-Flash NVFP4, stock TensorFold v1.4.0 (+ DFlash2) and Hyperflare `v0.7.1-1-gf95c6d6f` | 2026-12-08 | standard 30/30 at 308.5 s and 323.1 s (both cut behind rank 3's 245.7 s). Hyperflare: reasoning effort client-side only (hard-rule deviation: the server argv has no effort) | [#1684][i1684], [#1548][i1548] |
| DeepSeek-1017, sudoingX v2.0 (2.8 bpw) | 2026-10-25 | 41/41, 5,348.7 s; hidden 345/380 (90.8%), so section 1 pins `cc59c360` | [#1244][i1244] |
| DeepSeek-1017, EXL3 2.5 bpw (bertholomus TensorFold TP2) | 2026-10-27 to 10-28 | 118/119 (3 runs, 4,153.4 s); hidden 94.9%, 95.2%, 93.3% (below pick) | [#930][i930] |
| DeepSeek-1017, jayleaton EXL3 2.8 bpw; MiaAI EAQ v1.1 `c7f2b85` | 2026-10-18, 11-21 | jayleaton crashed (`PoolExhausted` at 5 h 7 min); EAQ v1.1 stopped at 201%–203% of GLM | [#1142][i1142], [#1168][i1168] |
| GLM-5.3-Flash: MiaAI 1104 (TF 1.3.0); stock TF 1.1.3 & 1.3.4; vLLM FP4 / E192 | 2026-10-21 to 11-26 | 1104 cut at 340.8–346.1 s; stock TF 425.4–460.3 s; vLLM FP4 6,704.7 s replay+hard (72.6% hidden) | [#1358][i1358], [#1432][i1432], [#1469][i1469], [#1128][i1128], [#1011][i1011] |
| HY4 Flash NVFP4; Ling-3.2-Air; Ling-3.1-Flash; Nemotron-3.5-Super-VL; MiMo-V2.6-Flash | 2026-10-24 to 11-28 | all screened out on standard-set time or failures | [#1503][i1503], [#1505][i1505], [#1309][i1309], [#1231][i1231], [#1032][i1032] |
| GLM TR3 4 bpw; Qwen3.8-Flash-Next (older client) | 2026-10-06 to 10-12 | TR3 122/126 (4,271.0 s) vs. chosen 124/126 (4,111.1 s); Flash-Next 188%–265% of GLM (14k–17k reasoning tokens/trial) | [#970][i970], [#865][i865], [#897][i897], [#977][i977] |

"Older client" means OpenCode before 2.0.32; its times do not compare. Untested
stacks and results from before the 2026-10-06 client fix ([#968][i968]) are in
the archive below.

---

## Where the rest went

| for | see |
|---|---|
| this page before 2026-10-27: every stack table, tool versions, open questions | [`recommendations-archive-2026-10-27.md`](recommendations-archive-2026-10-27.md) (frozen) |
| every row, step by step from two clean Sparks | [`howto.md`](howto.md) |
| the cluster: hardware, cable, RoCE, NCCL | [`README.md`](README.md) · [`docs/dgx-cluster-setup.md`](../../docs/dgx-cluster-setup.md) |
| every trial, one JSON line each | [`results.jsonl`](results.jsonl) |
| the numbers on this page, again | `uv run python scripts/screen_stacks.py --results hardware/Cortex-X925-128GB-GB10-x2/results.jsonl --since 2026-10-18T00:00:00-0400 --mix-client-versions` (`--standard`: the standard set). This page pools clients; without the flag, the script ranks per client |
| what runs next | `uv run python scripts/make_next.py --platform nvidia` |

This page stays at or under 2,000 words: `tests/test_recommendations_budget.py`
fails CI past that, and its docstring says where new evidence goes.

[r-sudoingx]: https://github.com/sudoingX/dgx-spark-deepseek-v41
[r-tf-mia]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold
[r-glm-zig]: https://github.com/MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark
[r-dsv41-1017-mia]: https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks
[r-dsv4v]: https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark
[w-sero1017]: https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw
[w-eaq1017]: https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw
[w-tfq]: https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold
[i726]: https://github.com/evanwtf/local-llm/issues/726
[i840]: https://github.com/evanwtf/local-llm/issues/840
[i865]: https://github.com/evanwtf/local-llm/issues/865
[i897]: https://github.com/evanwtf/local-llm/issues/897
[i930]: https://github.com/evanwtf/local-llm/issues/930
[i968]: https://github.com/evanwtf/local-llm/issues/968
[i970]: https://github.com/evanwtf/local-llm/issues/970
[i977]: https://github.com/evanwtf/local-llm/issues/977
[i1011]: https://github.com/evanwtf/local-llm/issues/1011
[i1032]: https://github.com/evanwtf/local-llm/issues/1032
[i1095]: https://github.com/evanwtf/local-llm/issues/1095
[i1097]: https://github.com/evanwtf/local-llm/issues/1097
[i1128]: https://github.com/evanwtf/local-llm/issues/1128
[i1142]: https://github.com/evanwtf/local-llm/issues/1142
[i1160]: https://github.com/evanwtf/local-llm/issues/1160
[i1168]: https://github.com/evanwtf/local-llm/issues/1168
[i1309]: https://github.com/evanwtf/local-llm/issues/1309
[i1319]: https://github.com/evanwtf/local-llm/issues/1319
[i1334]: https://github.com/evanwtf/local-llm/issues/1334
[i1348]: https://github.com/evanwtf/local-llm/issues/1348
[i1177]: https://github.com/evanwtf/local-llm/issues/1177
[i1231]: https://github.com/evanwtf/local-llm/issues/1231
[i1244]: https://github.com/evanwtf/local-llm/issues/1244
[i1246]: https://github.com/evanwtf/local-llm/issues/1246
[i1255]: https://github.com/evanwtf/local-llm/issues/1255
[i1262]: https://github.com/evanwtf/local-llm/issues/1262
[i1358]: https://github.com/evanwtf/local-llm/issues/1358
[i1432]: https://github.com/evanwtf/local-llm/issues/1432
[i1435]: https://github.com/evanwtf/local-llm/issues/1435
[i1438]: https://github.com/evanwtf/local-llm/issues/1438
[i1448]: https://github.com/evanwtf/local-llm/issues/1448
[i1458]: https://github.com/evanwtf/local-llm/issues/1458
[i1465]: https://github.com/evanwtf/local-llm/issues/1465
[i1469]: https://github.com/evanwtf/local-llm/issues/1469
[i1503]: https://github.com/evanwtf/local-llm/issues/1503
[i1505]: https://github.com/evanwtf/local-llm/issues/1505
[i1548]: https://github.com/evanwtf/local-llm/issues/1548
[i1684]: https://github.com/evanwtf/local-llm/issues/1684
[i1687]: https://github.com/evanwtf/local-llm/issues/1687
[i1700]: https://github.com/evanwtf/local-llm/issues/1700
[i1717]: https://github.com/evanwtf/local-llm/issues/1717
[i1718]: https://github.com/evanwtf/local-llm/issues/1718
