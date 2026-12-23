# The measured results, and how much to trust them

**Split out of `RECOMMENDATIONS.md` on 2026-09-08 ([#232](https://github.com/evanwtf/local-llm/issues/232)).**
The tables between the `BEGIN GENERATED` / `END GENERATED` markers below are
written by `benchmarks/agent/splice_tables.py` from `results.jsonl` — **do not
edit them by hand**, run the script. Everything around them is prose that
moved here unchanged.

Start at [`RECOMMENDATIONS.md`](../RECOMMENDATIONS.md) for what to run. This
file is what the recommendation rests on: what the benchmark measures, every
backend's numbers, what the figures cannot say, and how to reproduce them.

---

## What is being measured

Every number below comes from a real coding agent doing a real task, timed end
to end. There are two kinds of task, and they measure different things.

**Excision tasks.** The agent gets a checkout of a real Python repository
([`gmail-archive`](https://github.com/evanwtf/gmail-archive), pinned at one
commit) in which **one function body has been deleted** and replaced with
`raise NotImplementedError`. The repository's own test suite is the only oracle.
No test is shown to the agent as a target, and editing tests is forbidden and
checked afterwards. This measures whether a stack can find its way around code
it has never seen.

| task | what the agent is asked to do |
|---|---|
| [`mbox-strip-envelope`](../benchmarks/agent/PROMPTS.md#mbox-strip-envelope) | implement `strip_envelope` in an mbox parser |
| [`parser-mbox-quoting`](../benchmarks/agent/PROMPTS.md#parser-mbox-quoting) | implement `unquote_mbox`, which must round-trip with `requote_mbox` |
| [`storage-blob-put`](../benchmarks/agent/PROMPTS.md#storage-blob-put) | implement `BlobStore.put` |
| [`parser-date`](../benchmarks/agent/PROMPTS.md#parser-date) | implement `_date`, an email date parser |
| [`mbox-scan`](../benchmarks/agent/PROMPTS.md#mbox-scan) | implement `scan`, which walks an mbox file |

**Script tasks.** The agent starts in an **empty directory** and must produce a
working command-line program — the right filename, reading `argv`, printing to
stdout. Trivial logic, real boilerplate, and no repository to navigate.

| task | what the agent is asked to do |
|---|---|
| [`script-reverse`](../benchmarks/agent/PROMPTS.md#script-reverse) | write `reverse.py`: take a string, print it reversed |
| [`script-transform`](../benchmarks/agent/PROMPTS.md#script-transform) | write `transform.py`: `--input` plus `--reverse`, `--sort` and `--sha256`, applied in a fixed order whatever order the flags arrive in |

**The exact prompt for every task is published** in
[`benchmarks/agent/PROMPTS.md`](../benchmarks/agent/PROMPTS.md), generated from the
file the harness actually reads, with a test that fails if the two drift. If a
number here looks surprising, read the prompt that produced it.

**Why both kinds.** The script tasks have almost no variance (1.0–2.1x between
the best and worst run of the same task) because there is no codebase to get
lost in, which makes them the fair way to compare stacks. The excision tasks are
noisier but closer to real work. A stack that does well on one and badly on the
other is telling you something.

## Measured results

<!-- BEGIN GENERATED -->

### Cortex-X925-128GB-GB10

*Generated from `hardware/Cortex-X925-128GB-GB10/results.jsonl` — 6646 rows, sha256 6d632dd4d34e.*

#### Every stack measured under OpenCode

**The timing columns count only trials that passed.** A trial that dies early is quick, so counting failures would reward a stack for failing fast and lift it up a table sorted by median. Read the `passed` column first.

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| qwen435ba3bfp8tfmiaainothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 30/30 | 26s | 49s | 2.0x | 1.5x | 5.8x |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0) | 30/30 | 26s | 44s | 2.0x | 1.4x | 5.2x |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 90/90 | 27s | 52s | 2.9x | 2.3x | 6.5x |
| qwen36a3bsglangdgx | 90/90 | 28s | 136s | 4.5x | 3.1x | 17.3x |
| qwen36a3bsglangfmrcdgx @ Ryzen9-7900X-32GB+image | 89/89 | 30s | 207s | 11.3x | 2.7x | 25.5x |
| nemotron35ltf1011c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 30/30 | 34s | 236s | 16.5x | 2.5x | 22.7x |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.2) | 30/30 | 35s | 148s | 3.0x | 1.9x | 10.9x |
| qwen36a3bnvfp4dgx | 379/402 | 35s | 318s | 23.4x | 3.8x | 31.5x |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 90/90 | 36s | 94s | 3.8x | 2.4x | 7.8x |
| qwen38fnfp4localtfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.1 uv=0.13.4) | 30/30 | 37s | 191s | 6.4x | 1.6x | 14.8x |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 30/30 | 38s | 88s | 2.6x | 1.8x | 7.3x |
| qwen36a3bnvfp4fmrcdgx @ Corei3-7100-16GB | 82/89 | 39s | 104s | 3.9x | 2.5x | 7.9x |
| qwen36a3bsglangfmrcdgx @ Corei3-7100-16GB | 89/90 | 39s | 226s | 12.9x | 2.7x | 19.2x |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 90/90 | 40s | 243s | 11.3x | 2.8x | 18.7x |
| qwen38fnfp4localnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 30/30 | 40s | 229s | 5.3x | 1.7x | 14.6x |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 89/89 | 41s | 102s | 4.2x | 2.1x | 7.3x |
| qwen36a3bsglangrcdgx @ Corei3-7100-16GB | 89/89 | 41s | 158s | 6.7x | 2.9x | 12.7x |
| inkling2mininvfp4dflash2tfnative142rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 30/30 | 43s | 68s | 2.0x | 1.4x | 3.6x |
| nemotron35ltf1011c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 30/30 | 44s | 191s | 6.7x | 2.1x | 16.9x |
| qwen3827bsglangdflash2nothinkdgx | 90/90 | 44s | 279s | 12.0x | 3.5x | 22.0x |
| qwen36a3bnvfp4vllm032dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 30/30 | 46s | 100s | 2.2x | 1.6x | 5.9x |
| inkling2mininvfp4tfnative140rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 30/30 | 47s | 69s | 1.8x | 1.3x | 4.2x |
| ornith15a3bdgx | 30/30 | 49s | 571s | 16.7x | 1.9x | 28.8x |
| qwen3827bsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 29/30 | 53s | 145s | 3.2x | 2.0x | 5.2x |
| qwen3827bsglangdsparkpinnednothinkdgx | 89/90 | 54s | 191s | 5.3x | 2.6x | 12.3x |
| qwen38fnq3nothinktopkdgx | 30/30 | 54s | 136s | 3.3x | 1.3x | 3.8x |
| qwen38fnnvfp4miaainothinkdgx | 88/90 | 55s | 1657s | 33.7x | 6.7x | 71.4x |
| qwen435ba3bfp8quasardflash2nothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0) | 30/30 | 60s | 154s | 4.1x | 2.0x | 5.3x |
| qwen38fnq3nothinkkv8b11700rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.31) | 30/30 | 62s | 138s | 1.8x | 1.4x | 5.5x |
| qwen38fnq3nothinkrcdgx @ Ryzen9-7900X-32GB+image | 180/181 | 63s | 394s | 12.3x | 3.1x | 17.6x |
| qwen38fnq3nothinkkv8dgx | 120/120 | 63s | 1528s | 36.5x | 2.4x | 43.9x |
| qwen38fnq3nothinkkv8b11827rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 30/30 | 64s | 212s | 4.6x | 1.7x | 10.3x |
| qwen3827bsglangdsparknothinkdgx | 90/90 | 66s | 278s | 8.0x | 3.1x | 11.7x |
| qwen3827bsglangdflash2nothinkfmrcdgx @ Corei3-7100-16GB | 90/90 | 66s | 260s | 4.8x | 3.4x | 10.1x |
| qwen38fnnvidianvfp4nothinkfmrcdgx @ Ryzen9-7900X-32GB+image | 89/90 | 66s | 772s | 14.1x | 5.7x | 35.9x |
| qwen38fnq3nothinkub2048dgx | 33/34 | 66s | 475s | 10.4x | 1.7x | 19.0x |
| qwen38fnq3nothinkdgx | 331/331 | 67s | 1059s | 37.3x | 5.2x | 43.8x |
| qwen38fnnvidianvfp4nothinkdgx | 90/90 | 68s | 1115s | 28.1x | 3.6x | 48.5x |
| qwen38fnnvidianvfp4nothinkfmrcdgx @ Corei3-7100-16GB | 89/90 | 69s | 1627s | 26.5x | 2.5x | 63.8x |
| qwen38fnq3nothinkb11642rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 29/30 | 70s | 438s | 5.7x | 1.4x | 18.9x |
| comet60bnvfp4mtpnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 30/30 | 76s | 226s | 4.9x | 1.7x | 9.3x |
| qwen3827bsglangdflash2nothink1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.3) | 30/30 | 78s | 256s | 3.3x | 1.6x | 10.0x |
| qwen3827bnvfp4headsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 30/30 | 80s | 805s | 15.2x | 2.1x | 26.9x |
| qwen38fnexl3nothinkrcdgx @ Ryzen9-7900X-32GB+image@24g | 25/29 | 81s | 1713s | 32.3x | 1.8x | 51.1x |
| qwen3827btandem083nvfp4nothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 8/10 | 82s | 132s | — | — | 2.6x |
| qwen38fnq3nothinkrcdgx @ Corei3-7100-16GB+image | 91/91 | 82s | 225s | 3.7x | 2.4x | 8.8x |
| nemotron35boltdflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 30/30 | 86s | 124s | 1.6x | 1.4x | 4.8x |
| qwen38fnq3nothinkrcdgx @ Corei3-7100-16GB | 179/180 | 88s | 792s | 12.8x | 2.3x | 19.6x |
| qwen38fnnvfp4dgx | 60/60 | 95s | 338s | 6.1x | 2.7x | 9.5x |
| nemotron35bolttfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 29/30 | 96s | 198s | 6.3x | 2.0x | 11.5x |
| qwen38fnq3nothinkkv8rcdgx @ Corei3-7100-16GB | 90/90 | 96s | 594s | 6.6x | 2.5x | 13.0x |
| qwen38fnnvidianvfp4nothinkfmrcdgx @ Corei3-7100-16GB+image | 90/90 | 97s | 757s | 13.1x | 5.7x | 28.8x |
| qwen38fnq3nothinkrcdgx @ Ryzen9-7900X-32GB | 179/180 | 98s | 612s | 9.0x | 2.4x | 16.8x |
| gptoss20bdgx | 24/30 | 99s | 159s | 2.1x | 1.6x | 4.6x |
| qwen435ba3bfp8tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 30/30 | 104s | 239s | 2.3x | 1.4x | 7.0x |
| nemotron35supervldflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 30/30 | 107s | 236s | 2.4x | 1.6x | 7.9x |
| qwen3827bnvfp4miaainothinkdgx | 30/30 | 113s | 317s | 2.7x | 1.7x | 7.6x |
| museglimmer15nvfp4dflashdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.4 uv=0.14.0) | 30/30 | 114s | 241s | 1.7x | 1.3x | 3.3x |
| qwen38fnnvidianvfp4dgx | 90/90 | 121s | 281s | 3.1x | 2.2x | 7.5x |
| nemotron35lightninga3bdgx | 26/30 | 125s | 377s | 5.9x | 2.6x | 11.8x |
| qwen38fnq3dgx | 118/119 | 127s | 394s | 4.0x | 2.6x | 8.9x |
| qwen38fnexl3nothinkdgx | 4/5 | 132s | 1768s | — | — | 20.5x |
| qwen36nvfp4nothinkdgx | 60/60 | 136s | 268s | 2.1x | 1.7x | 5.2x |
| qwen36codinggguf | 49/50 | 147s | 286s | 2.4x | 2.0x | 4.1x |
| qwen38fnnvfp4miaaidgx | 30/30 | 150s | 367s | 2.7x | 1.7x | 6.5x |
| qwen3827bsglangdflash2dgx | 89/90 | 157s | 581s | 11.2x | 3.6x | 18.3x |
| qwen38fnq3rcdgx @ Corei3-7100-16GB | 90/90 | 162s | 452s | 2.7x | 2.1x | 7.7x |
| qwen38fnfp4localrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 10/10 | 170s | 367s | — | — | 3.2x |
| qwen36nvfp4dgx | 60/60 | 175s | 845s | 6.6x | 1.8x | 13.2x |
| nemotron35boltdflashrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 10/10 | 185s | 257s | — | — | 3.9x |
| qwen36nvfp4v1dgx | 29/30 | 190s | 832s | 2.8x | 1.6x | 12.3x |
| glm53flashexl3k2nothinkrcdgx @ Ryzen9-7900X-32GB+image@24g | 14/18 | 190s | 570s | 3.6x | 2.7x | 3.7x |
| nemotroncascade2 | 2/10 | 197s | 197s | — | — | 1.0x |
| nemotron35supervldflashrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.31) | 10/10 | 205s | 346s | — | — | 4.8x |
| nemotron3super120bdgx | 28/30 | 212s | 1364s | 5.2x | 1.7x | 12.3x |
| qwen36nvfp4specdgx | 28/42 | 241s | 1094s | 9.0x | 2.4x | 24.3x |
| ds4dgx | 60/60 | 248s | 493s | 3.7x | 2.0x | 6.1x |
| qwen38fnexl3nomtpnothinkdgx | 3/6 | 260s | 1696s | 6.5x | 6.5x | 16.5x |
| glm53flashexl3k2nothinkdgx | 1/1 | 274s | 274s | — | — | 1.0x |
| dsv41f1017sage162exl3rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 4/6 | 304s | 1063s | — | — | 16.2x |
| nemotron3super120bmtpnopcdgx | 29/30 | 374s | 1154s | 3.1x | 1.7x | 7.7x |
| qwen36bf16dgx | 30/30 | 432s | 1335s | 3.0x | 1.4x | 6.7x |
| nemotron3nano | 8/10 | 580s | 1212s | — | — | 8.5x |
| glm53flashexl3k2nothinkrcdgx @ Ryzen9-7900X-32GB+image | 1/1 | 1379s | 1379s | — | — | 1.0x |
| nemotron33 | 1/10 | — | — | — | — | — |

**Rows here were not all taken under one client.** ds4dgx, nemotron33, nemotron3nano, nemotroncascade2, ornith15a3bdgx, qwen36a3bnvfp4dgx, qwen36bf16dgx, qwen36codinggguf, qwen36nvfp4dgx, qwen36nvfp4nothinkdgx, qwen36nvfp4specdgx, qwen36nvfp4v1dgx, qwen38fnnvfp4dgx, qwen38fnq3dgx, qwen38fnq3nothinkdgx, qwen38fnq3nothinkkv8dgx, qwen38fnq3nothinktopkdgx, qwen38fnq3nothinkub2048dgx under 1.18.30; nemotron35ltf1010c262rcdgx, nemotron35ltf1011c262rcdgx, nemotron35lvllm262rcdgx, qwen3827btandem083nvfp4nothinkrcdgx under 1.19.0; nemotron35ltf1011c262rcdgx, qwen38fnq3nothinkb11642rcdgx under opencode v2.0.29; nemotron35boltdflashnothinkrcdgx, nemotron35boltdflashrcdgx, nemotron35supervldflashnothinkrcdgx under opencode v2.0.30; nemotron35supervldflashrcdgx, qwen38fnq3nothinkkv8b11700rcdgx under opencode v2.0.31; comet60bnvfp4mtpnothinkrcdgx, nemotron35bolttfnothinkrcdgx, qwen36a3bsglang1017dgx, qwen3827bsglangdflash2nothink1017dgx, qwen38fnfp4localnothinkrcdgx, qwen38fnfp4localrcdgx under opencode v2.0.32; qwen3827bsglangdflash2nothink1017dgx under opencode v2.1.0; qwen38fnfp4localtfnothinkrcdgx under opencode v2.1.1; dsv41f1017sage162exl3rcdgx, qwen36a3bnvfp4vllm032dgx, qwen38fnq3nothinkkv8b11827rcdgx under opencode v2.1.3; qwen3827bnvfp4headsglangdflash2nothink1021dgx, qwen3827bsglangdflash2nothink1021dgx under opencode v2.1.4; inkling2mininvfp4tfnative140rcdgx, qwen435ba3bfp8tfmiaainothinkrcdgx, qwen435ba3bfp8tfmiaaircdgx under opencode v2.4.6; inkling2mininvfp4dflash2tfmiaaircdgx, qwen435ba3bfp8quasardflash2nothinkrcdgx, qwen435ba3bfp8tfmiaainothinkrcdgx under opencode v2.5.0; glm53fexl325dflash2tfmiaaircdgx, inkling2mininvfp4dflash2tfmiaaircdgx, inkling2mininvfp4dflash2tfnative142rcdgx, qwen36a3bnvfp4vllm034dgx, qwen36a3bsglang1017dgx, qwen435ba3bfp8tfmiaaircdgx under opencode v2.5.1; museglimmer15nvfp4dflashdgx under opencode v2.6.4; mistral5nanomxfp4mtpsmalltidedgx, qwen435ba3bexlr8k4dflash2tesseraxdgx under opencode v2.6.6; the rest under 1.18.31. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: inkling2mininvfp4dflash2tfmiaaircdgx (opencode v2.5.0, opencode v2.5.1); nemotron35ltf1011c262rcdgx (1.19.0, opencode v2.0.29); qwen36a3bnvfp4dgx (1.18.30, 1.18.31); qwen36a3bsglang1017dgx (opencode v2.0.32, opencode v2.5.1); qwen3827bsglangdflash2nothink1017dgx (opencode v2.0.32, opencode v2.1.0); qwen38fnq3nothinkdgx (1.18.30, 1.18.31); qwen435ba3bfp8tfmiaainothinkrcdgx (opencode v2.4.6, opencode v2.5.0); qwen435ba3bfp8tfmiaaircdgx (opencode v2.4.6, opencode v2.5.1).

Excision tasks only; `script-*` excluded because they are a different class.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Replay tasks: rebuild a real commit from its tests (#714)

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 20/21 | 114s | 308s | 1.7x | 1.3x | 20.6x |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 63/63 | 129s | 389s | 2.0x | 1.8x | 27.8x |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.16) | 41/41 | 180s | 1066s | 2.7x | 2.3x | 49.6x |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 63/63 | 181s | 590s | 5.5x | 2.0x | 35.7x |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 21/21 | 193s | 573s | 2.8x | 1.6x | 33.7x |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 59/61 | 200s | 766s | 4.1x | 2.4x | 43.7x |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 19/19 | 200s | 932s | 2.2x | 1.8x | 39.7x |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.2) | 21/21 | 219s | 817s | 1.9x | 1.7x | 41.0x |
| nemotron35lvllm262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 3/7 | 238s | 330s | — | — | 10.9x |
| mistral5nanomxfp4mtpsmalltidedgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 21/21 | 241s | 853s | 3.1x | 1.5x | 47.4x |
| nemotron35ltf1011c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 18/21 | 243s | 586s | 2.7x | 1.5x | 41.9x |
| qwen38fnfp4localnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 16/20 | 250s | 1743s | 9.1x | 2.0x | 34.1x |
| qwen36a3bnvfp4vllm032dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 21/21 | 250s | 818s | 2.3x | 1.8x | 37.7x |
| qwen38fnfp4localtfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.1 uv=0.13.4) | 11/14 | 264s | 1389s | 2.4x | 1.2x | 25.1x |
| nemotron35ltf1010c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 16/21 | 277s | 1323s | 3.2x | 1.8x | 102.6x |
| nemotron35supervldflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 19/21 | 399s | 989s | 1.5x | 1.2x | 19.7x |
| qwen38fnq3nothinkb11642rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 20/21 | 413s | 1570s | 2.6x | 1.3x | 19.9x |
| qwen38fnq3nothinkkv8b11827rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 10/14 | 416s | 1349s | 1.3x | 1.1x | 16.7x |
| nemotron35boltdflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 19/21 | 436s | 1380s | 1.5x | 1.3x | 34.9x |
| museglimmer15nvfp4dflashdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.4) | 21/21 | 456s | 882s | 3.5x | 1.3x | 14.8x |
| qwen3827bsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 20/20 | 494s | 1094s | 9.0x | 1.9x | 34.6x |
| nemotron35bolttfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 20/21 | 497s | 945s | 3.7x | 1.3x | 51.6x |
| qwen3827bsglangdflash2nothink1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.0 uv=0.13.3) | 20/21 | 500s | 1432s | 5.9x | 1.8x | 24.8x |
| qwen3827bnvfp4headsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 20/21 | 518s | 1463s | 2.4x | 1.6x | 38.9x |
| qwen435ba3bexlr8k4dflash2tesseraxdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 21/21 | 529s | 967s | 1.8x | 1.3x | 23.0x |
| comet60bnvfp4mtpnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 19/21 | 543s | 1532s | 1.9x | 1.2x | 72.9x |
| qwen435ba3bfp8tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 21/21 | 577s | 1315s | 2.5x | 1.5x | 22.3x |
| qwen38fnq3nothinkkv8b11700rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.31) | 12/14 | 639s | 1661s | 1.5x | 1.2x | 19.0x |
| qwen435ba3bfp8tfmiaainothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0 uv=0.13.13) | 10/14 | 854s | 1570s | 3.4x | 1.6x | 136.6x |

**Rows here were not all taken under one client.** nemotron35ltf1010c262rcdgx, nemotron35lvllm262rcdgx under 1.19.0; nemotron35ltf1011c262rcdgx, qwen38fnq3nothinkb11642rcdgx under opencode v2.0.29; nemotron35boltdflashnothinkrcdgx, nemotron35supervldflashnothinkrcdgx under opencode v2.0.30; qwen38fnq3nothinkkv8b11700rcdgx under opencode v2.0.31; comet60bnvfp4mtpnothinkrcdgx, nemotron35bolttfnothinkrcdgx, qwen36a3bsglang1017dgx, qwen38fnfp4localnothinkrcdgx under opencode v2.0.32; qwen3827bsglangdflash2nothink1017dgx under opencode v2.1.0; qwen38fnfp4localtfnothinkrcdgx under opencode v2.1.1; qwen36a3bnvfp4vllm032dgx, qwen38fnq3nothinkkv8b11827rcdgx under opencode v2.1.3; qwen3827bnvfp4headsglangdflash2nothink1021dgx, qwen3827bsglangdflash2nothink1021dgx under opencode v2.1.4; qwen435ba3bfp8tfmiaainothinkrcdgx under opencode v2.5.0; museglimmer15nvfp4dflashdgx under opencode v2.6.4; mistral5nanomxfp4mtpsmalltidedgx, qwen435ba3bexlr8k4dflash2tesseraxdgx under opencode v2.6.6; the rest under opencode v2.5.1. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: qwen36a3bsglang1017dgx (opencode v2.0.32, opencode v2.5.1).

Seven commits from gmail-archive's history, 60-600 changed lines each. The target repo is public, so a pass may be partly recall; see each row's `replay` record.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Harder replay tasks: held-out tests and commit spans (#726)

| stack | passed | hidden passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|---|
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 19/21 | 5/21 | 249s | 1750s | 1.5x | 1.3x | 20.9x |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 53/63 | 13/63 | 254s | 1776s | 2.3x | 1.5x | 23.6x |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.16) | 38/41 | 1/41 | 296s | 1281s | 2.2x | 1.5x | 10.4x |
| nemotron35ltf1011c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 13/21 | 0/21 | 324s | 992s | 3.0x | 2.2x | 10.0x |
| qwen36a3bnvfp4vllm032dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 20/21 | 0/21 | 353s | 1708s | 1.6x | 1.3x | 13.8x |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 19/21 | 0/21 | 365s | 1666s | 2.0x | 1.3x | 13.3x |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 19/21 | 1/21 | 366s | 1585s | 1.8x | 1.3x | 13.2x |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.2) | 21/21 | 0/21 | 377s | 1332s | 4.0x | 1.8x | 10.4x |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 60/62 | 1/62 | 384s | 1753s | 3.2x | 2.2x | 15.6x |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 56/63 | 3/63 | 421s | 1554s | 2.6x | 1.4x | 12.6x |
| nemotron35supervldflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 12/20 | 1/20 | 514s | 1748s | 1.6x | 1.6x | 6.2x |
| qwen3827bnvfp4headsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 17/21 | 0/21 | 656s | 1731s | 2.4x | 1.6x | 6.6x |
| mistral5nanomxfp4mtpsmalltidedgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 16/21 | 5/21 | 675s | 1624s | 2.3x | 1.6x | 8.0x |
| nemotron35bolttfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 15/21 | 0/21 | 681s | 1633s | 2.2x | 1.4x | 6.3x |
| qwen3827bsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 14/21 | 0/21 | 695s | 1705s | 2.2x | 2.0x | 7.0x |
| qwen435ba3bexlr8k4dflash2tesseraxdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 17/21 | 8/21 | 758s | 1142s | 1.9x | 1.3x | 4.8x |
| qwen435ba3bfp8tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 14/21 | 7/21 | 779s | 1676s | 5.0x | 1.5x | 5.0x |
| nemotron35boltdflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 18/21 | 0/21 | 780s | 1565s | 1.5x | 1.4x | 6.8x |
| qwen38fnq3nothinkkv8b11700rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.31) | 5/13 | 1/13 | 802s | 1768s | 1.8x | 1.7x | 8.3x |
| comet60bnvfp4mtpnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 14/21 | 1/21 | 821s | 1800s | 1.6x | 1.2x | 5.2x |
| qwen38fnq3nothinkb11642rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 12/21 | 1/21 | 823s | 1655s | 3.5x | 1.7x | 7.6x |
| qwen38fnq3nothinkkv8b11827rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 7/12 | 1/12 | 834s | 1486s | 2.2x | 1.1x | 4.2x |
| qwen38fnfp4localnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 11/17 | 1/17 | 940s | 1597s | 4.9x | 1.3x | 9.4x |
| qwen3827bsglangdflash2nothink1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.0 uv=0.13.3) | 16/21 | 0/21 | 946s | 1781s | 4.0x | 2.5x | 9.2x |
| museglimmer15nvfp4dflashdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.4) | 15/21 | 6/21 | 955s | 1279s | 1.4x | 1.2x | 3.1x |
| qwen38fnfp4localtfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.1 uv=0.13.4) | 7/14 | 1/14 | 1150s | 1604s | 2.0x | 1.9x | 5.5x |
| qwen435ba3bfp8tfmiaainothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0 uv=0.13.13) | 8/14 | 2/14 | 1296s | 1743s | 2.1x | 1.6x | 8.0x |

**Rows here were not all taken under one client.** nemotron35ltf1011c262rcdgx, qwen38fnq3nothinkb11642rcdgx under opencode v2.0.29; nemotron35boltdflashnothinkrcdgx, nemotron35supervldflashnothinkrcdgx under opencode v2.0.30; qwen38fnq3nothinkkv8b11700rcdgx under opencode v2.0.31; comet60bnvfp4mtpnothinkrcdgx, nemotron35bolttfnothinkrcdgx, qwen36a3bsglang1017dgx, qwen38fnfp4localnothinkrcdgx under opencode v2.0.32; qwen3827bsglangdflash2nothink1017dgx under opencode v2.1.0; qwen38fnfp4localtfnothinkrcdgx under opencode v2.1.1; qwen36a3bnvfp4vllm032dgx, qwen38fnq3nothinkkv8b11827rcdgx under opencode v2.1.3; qwen3827bnvfp4headsglangdflash2nothink1021dgx, qwen3827bsglangdflash2nothink1021dgx under opencode v2.1.4; qwen435ba3bfp8tfmiaainothinkrcdgx under opencode v2.5.0; museglimmer15nvfp4dflashdgx under opencode v2.6.4; mistral5nanomxfp4mtpsmalltidedgx, qwen435ba3bexlr8k4dflash2tesseraxdgx under opencode v2.6.6; the rest under opencode v2.5.1. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: qwen36a3bsglang1017dgx (opencode v2.0.32, opencode v2.5.1).

`passed` is the tests the agent could see. **`hidden passed` is tests it never saw**, run only by the oracle, over the trials whose task holds tests out; a dash means none did. Kept apart from the table above so its seven tasks stay comparable.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### How fast each stack actually serves tokens

| stack | seconds per 1k output tokens |
|---|---|
| nemotron35ltf1011c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 9s |
| nemotron35ltf1011c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 9s |
| nemotron35ltf1010c262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 12s |
| nemotron33 | 15s |
| qwen435ba3bfp8tfmiaainothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0) | 16s |
| nemotroncascade2 | 17s |
| nemotron35bolttfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 18s |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.2) | 18s |
| qwen36a3bsglang1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 19s |
| qwen36a3bsglangfmrcdgx @ Ryzen9-7900X-32GB+image | 19s |
| qwen36a3bnvfp4vllm032dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 19s |
| nemotron3nano | 19s |
| nemotron35boltdflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 20s |
| nemotron35lightninga3bdgx | 20s |
| mistral5nanomxfp4mtpsmalltidedgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 20s |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 20s |
| qwen36a3bnvfp4vllm034dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.16) | 20s |
| qwen36a3bsglangdgx | 20s |
| qwen36a3bnvfp4dgx | 22s |
| qwen435ba3bfp8tfmiaainothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 22s |
| qwen36a3bsglangrcdgx @ Corei3-7100-16GB | 23s |
| nemotron35lvllm262rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 24s |
| qwen36a3bnvfp4fmrcdgx @ Corei3-7100-16GB | 24s |
| qwen36a3bsglangfmrcdgx @ Corei3-7100-16GB | 24s |
| gptoss20bdgx | 25s |
| qwen38fnfp4localtfnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.1 uv=0.13.4) | 26s |
| nemotron35boltdflashrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 26s |
| qwen38fnfp4localnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 27s |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0) | 28s |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 28s |
| inkling2mininvfp4dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 29s |
| comet60bnvfp4mtpnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 29s |
| nemotron35supervldflashnothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.30) | 31s |
| qwen3827bnvfp4headsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 32s |
| qwen435ba3bfp8quasardflash2nothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.0) | 33s |
| qwen3827bsglangdflash2nothink1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.0) | 33s |
| qwen3827bsglangdflash2dgx | 35s |
| ornith15a3bdgx | 35s |
| qwen3827bsglangdflash2nothink1021dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4) | 35s |
| qwen3827bsglangdflash2nothink1017dgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.3 python=3.14.8 ripgrep=15.2.0) | 37s |
| qwen3827bsglangdflash2nothinkdgx | 39s |
| qwen38fnnvfp4miaainothinkdgx | 43s |
| qwen38fnnvidianvfp4nothinkfmrcdgx @ Ryzen9-7900X-32GB+image | 45s |
| qwen3827btandem083nvfp4nothinkrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 47s |
| qwen435ba3bexlr8k4dflash2tesseraxdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 47s |
| qwen3827bsglangdsparkpinnednothinkdgx | 47s |
| qwen38fnexl3nothinkrcdgx @ Ryzen9-7900X-32GB+image@24g | 48s |
| qwen435ba3bfp8tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 48s |
| qwen3827bsglangdsparknothinkdgx | 48s |
| qwen38fnnvidianvfp4nothinkdgx | 49s |
| qwen3827bsglangdflash2nothinkfmrcdgx @ Corei3-7100-16GB | 50s |
| qwen38fnq3nothinkb11642rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.29) | 50s |
| qwen38fnnvidianvfp4nothinkfmrcdgx @ Corei3-7100-16GB+image | 50s |
| qwen435ba3bfp8tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 50s |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 51s |
| glm53fexl325dflash2tfmiaaircdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 53s |
| qwen38fnq3nothinkkv8b11827rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 53s |
| qwen38fnnvidianvfp4nothinkfmrcdgx @ Corei3-7100-16GB | 55s |
| inkling2mininvfp4dflash2tfnative142rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 55s |
| qwen38fnexl3nothinkdgx | 56s |
| qwen38fnq3nothinkkv8b11700rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.31) | 56s |
| qwen38fnq3dgx | 59s |
| qwen38fnnvfp4dgx | 59s |
| qwen38fnq3nothinkrcdgx @ Ryzen9-7900X-32GB+image | 61s |
| inkling2mininvfp4tfnative140rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 62s |
| qwen38fnq3nothinkub2048dgx | 63s |
| qwen38fnexl3nomtpnothinkdgx | 66s |
| qwen38fnq3nothinkrcdgx @ Corei3-7100-16GB+image | 69s |
| qwen38fnq3nothinkkv8dgx | 71s |
| qwen38fnq3nothinktopkdgx | 71s |
| qwen36codinggguf | 73s |
| qwen38fnq3rcdgx @ Corei3-7100-16GB | 73s |
| qwen38fnq3nothinkdgx | 73s |
| museglimmer15nvfp4dflashdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.4) | 74s |
| qwen38fnfp4localrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1 python=3.14.8 ripgrep=15.2.0) | 75s |
| nemotron3super120bdgx | 75s |
| qwen3827bnvfp4miaainothinkdgx | 81s |
| ds4dgx | 88s |
| qwen38fnq3nothinkkv8rcdgx @ Corei3-7100-16GB | 90s |
| qwen38fnq3nothinkrcdgx @ Ryzen9-7900X-32GB | 91s |
| qwen38fnq3nothinkrcdgx @ Corei3-7100-16GB | 93s |
| qwen38fnnvfp4miaaidgx | 100s |
| qwen36nvfp4nothinkdgx | 105s |
| qwen38fnnvidianvfp4dgx | 105s |
| nemotron3super120bmtpnopcdgx | 109s |
| nemotron35supervldflashrcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.31) | 111s |
| qwen36nvfp4specdgx | 119s |
| qwen36nvfp4dgx | 150s |
| qwen36nvfp4v1dgx | 160s |
| dsv41f1017sage162exl3rcdgx @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.3) | 181s |
| glm53flashexl3k2nothinkrcdgx @ Ryzen9-7900X-32GB+image@24g | 293s |
| glm53flashexl3k2nothinkrcdgx @ Ryzen9-7900X-32GB+image | 358s |
| qwen36bf16dgx | 409s |
| glm53flashexl3k2nothinkdgx | 463s |

**Rows here were not all taken under one client.** ds4dgx, nemotron33, nemotron3nano, nemotroncascade2, ornith15a3bdgx, qwen36a3bnvfp4dgx, qwen36bf16dgx, qwen36codinggguf, qwen36nvfp4dgx, qwen36nvfp4nothinkdgx, qwen36nvfp4specdgx, qwen36nvfp4v1dgx, qwen38fnnvfp4dgx, qwen38fnq3dgx, qwen38fnq3nothinkdgx, qwen38fnq3nothinkkv8dgx, qwen38fnq3nothinktopkdgx, qwen38fnq3nothinkub2048dgx under 1.18.30; nemotron35ltf1010c262rcdgx, nemotron35ltf1011c262rcdgx, nemotron35lvllm262rcdgx, qwen3827btandem083nvfp4nothinkrcdgx under 1.19.0; nemotron35ltf1011c262rcdgx, qwen38fnq3nothinkb11642rcdgx under opencode v2.0.29; nemotron35boltdflashnothinkrcdgx, nemotron35boltdflashrcdgx, nemotron35supervldflashnothinkrcdgx under opencode v2.0.30; nemotron35supervldflashrcdgx, qwen38fnq3nothinkkv8b11700rcdgx under opencode v2.0.31; comet60bnvfp4mtpnothinkrcdgx, nemotron35bolttfnothinkrcdgx, qwen36a3bsglang1017dgx, qwen3827bsglangdflash2nothink1017dgx, qwen38fnfp4localnothinkrcdgx, qwen38fnfp4localrcdgx under opencode v2.0.32; qwen3827bsglangdflash2nothink1017dgx under opencode v2.1.0; qwen38fnfp4localtfnothinkrcdgx under opencode v2.1.1; dsv41f1017sage162exl3rcdgx, qwen36a3bnvfp4vllm032dgx, qwen38fnq3nothinkkv8b11827rcdgx under opencode v2.1.3; qwen3827bnvfp4headsglangdflash2nothink1021dgx, qwen3827bsglangdflash2nothink1021dgx under opencode v2.1.4; inkling2mininvfp4tfnative140rcdgx, qwen435ba3bfp8tfmiaainothinkrcdgx, qwen435ba3bfp8tfmiaaircdgx under opencode v2.4.6; inkling2mininvfp4dflash2tfmiaaircdgx, qwen435ba3bfp8quasardflash2nothinkrcdgx, qwen435ba3bfp8tfmiaainothinkrcdgx under opencode v2.5.0; glm53fexl325dflash2tfmiaaircdgx, inkling2mininvfp4dflash2tfmiaaircdgx, inkling2mininvfp4dflash2tfnative142rcdgx, qwen36a3bnvfp4vllm034dgx, qwen36a3bsglang1017dgx, qwen435ba3bfp8tfmiaaircdgx under opencode v2.5.1; museglimmer15nvfp4dflashdgx under opencode v2.6.4; mistral5nanomxfp4mtpsmalltidedgx, qwen435ba3bexlr8k4dflash2tesseraxdgx under opencode v2.6.6; the rest under 1.18.31. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: inkling2mininvfp4dflash2tfmiaaircdgx (opencode v2.5.0, opencode v2.5.1); nemotron35ltf1011c262rcdgx (1.19.0, opencode v2.0.29); qwen36a3bnvfp4dgx (1.18.30, 1.18.31); qwen36a3bsglang1017dgx (opencode v2.0.32, opencode v2.5.1); qwen3827bsglangdflash2nothink1017dgx (opencode v2.0.32, opencode v2.1.0); qwen38fnq3nothinkdgx (1.18.30, 1.18.31); qwen435ba3bfp8tfmiaainothinkrcdgx (opencode v2.4.6, opencode v2.5.0); qwen435ba3bfp8tfmiaaircdgx (opencode v2.4.6, opencode v2.5.1).

### Cortex-X925-128GB-GB10-x2

*Generated from `hardware/Cortex-X925-128GB-GB10-x2/results.jsonl` — 5656 rows, sha256 6a2354fc2cb4.*

#### Every stack measured under OpenCode

**The timing columns count only trials that passed.** A trial that dies early is quick, so counting failures would reward a stack for failing fast and lift it up a table sorted by median. Read the `passed` column first.

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| inkling2mininvfp4vllmmaindual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 90/90 | 24s | 54s | 4.0x | 2.1x | 8.4x |
| inkling2mininvfp4vllmdsparkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 90/90 | 25s | 40s | 3.4x | 2.1x | 6.3x |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 90/90 | 26s | 92s | 4.5x | 2.5x | 8.8x |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 30/30 | 26s | 85s | 2.4x | 1.5x | 7.0x |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 90/90 | 26s | 94s | 3.6x | 2.2x | 9.9x |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 90/90 | 28s | 47s | 2.3x | 1.8x | 4.6x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 30/30 | 30s | 50s | 1.9x | 1.2x | 2.4x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 30/30 | 30s | 56s | 2.4x | 1.4x | 5.4x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 30/30 | 30s | 50s | 1.5x | 1.2x | 2.6x |
| glm53fnvfp4tfnative140dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 30/30 | 31s | 104s | 5.1x | 1.6x | 7.4x |
| inkling2sexl3255tfmiaaiv12dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 30/30 | 33s | 47s | 1.7x | 1.3x | 2.6x |
| glm53ffp4localdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.2 uv=0.13.4) | 30/30 | 34s | 77s | 2.9x | 1.5x | 4.1x |
| glm53fexl3dflash2tfnative142dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 30/30 | 35s | 69s | 2.4x | 1.5x | 3.4x |
| glm53ffp4hyperflarev071dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.5) | 30/30 | 35s | 51s | 1.7x | 1.3x | 3.4x |
| glm53fexl3tfmiaai1104p4dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 30/30 | 36s | 76s | 1.8x | 1.3x | 3.0x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.17) | 90/90 | 37s | 65s | 2.1x | 1.6x | 5.0x |
| glm53fexl3tfmiaai1104p4ct0dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 30/30 | 37s | 81s | 2.2x | 1.5x | 4.6x |
| glm53fexl3tfmiaai1104dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 30/30 | 38s | 71s | 1.7x | 1.6x | 4.9x |
| glm53fexl3tfmiaai1104tf130p4dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 30/30 | 40s | 65s | 2.7x | 1.3x | 3.0x |
| glm53ffp4hyperflaredual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 10/10 | 44s | 53s | — | — | 3.1x |
| dsv41f1017exl3sudov2dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 29/29 | 44s | 108s | 2.2x | 1.3x | 3.5x |
| glm53fnvfp4vllmmainpcdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 12/12 | 47s | 104s | 2.6x | 1.9x | 2.8x |
| glm53fexl3tfnative113dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 30/30 | 47s | 78s | 1.9x | 1.4x | 3.5x |
| glm53fexl3dual2xrcctx @ Corei3-7100-16GB+image (opencode=1.18.32) | 30/30 | 48s | 96s | 2.0x | 1.5x | 4.0x |
| glm53fnvfp4vllmmaindual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 10/10 | 49s | 149s | — | — | 4.2x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 21/21 | 49s | 129s | 3.3x | 1.3x | 3.9x |
| dsv41f1017tfzigjay176024bdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 27/29 | 49s | 137s | 1.9x | 1.4x | 5.0x |
| glm53fexl3dual2xrcctx @ Corei3-7100-16GB+image (opencode=1.18.31) | 30/30 | 49s | 123s | 2.2x | 1.5x | 4.0x |
| dsv41f1017tfzigjay176024bdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.7) | 25/29 | 49s | 142s | 2.1x | 1.3x | 7.3x |
| inkling2sexl3255evanguodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 100/100 | 49s | 118s | 1.6x | 1.2x | 2.8x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 30/30 | 50s | 115s | 2.3x | 1.4x | 4.2x |
| glm53fexl3tfnative134dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 30/30 | 52s | 84s | 1.9x | 1.5x | 2.9x |
| beam10tfbertdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.2) | 29/30 | 52s | 77s | 1.7x | 1.3x | 3.2x |
| dsv41f1017tfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 28/28 | 53s | 77s | 2.1x | 1.7x | 2.7x |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 25/25 | 55s | 123s | 1.6x | 1.3x | 3.5x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 10/10 | 56s | 137s | — | — | 3.8x |
| nemotron35supervldflashnothinkdual2xv032 @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 14/14 | 57s | 104s | 2.0x | 1.2x | 5.2x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 10/10 | 59s | 122s | — | — | 3.9x |
| hy4flashnvfp4vllmpr68387nothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 10/10 | 60s | 110s | — | — | 2.5x |
| glm53fexl3dual2xrc @ Corei3-7100-16GB+image@24g | 30/30 | 62s | 130s | 2.9x | 1.5x | 4.3x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 10/10 | 63s | 187s | — | — | 4.6x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.2) | 10/10 | 68s | 116s | — | — | 2.6x |
| dsv41fexl3dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.31) | 30/30 | 75s | 214s | 2.1x | 1.8x | 5.8x |
| dsv41fexl3dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 60/60 | 77s | 330s | 2.5x | 1.9x | 9.4x |
| dsv41f1017tfzigjay13db91edual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 10/10 | 78s | 241s | — | — | 3.7x |
| dsv4flashvisiondspark2xrc @ Corei3-7100-16GB+image@10g | 40/40 | 82s | 187s | 2.3x | 1.8x | 6.6x |
| dsv4flashvisiondspark2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 60/60 | 85s | 347s | 4.3x | 2.0x | 13.5x |
| qwen38fnnvfp4dual2xrcflags @ Corei3-7100-16GB+image@10g | 30/30 | 86s | 412s | 3.3x | 1.7x | 12.4x |
| mimo26fdual2xrc @ Corei3-7100-16GB+image@10g | 23/28 | 86s | 862s | 12.4x | 2.9x | 24.0x |
| dsv4flashvisiondspark2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 10/10 | 90s | 183s | — | — | 3.6x |
| qwen38fnfp8dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 30/30 | 93s | 278s | 2.8x | 1.7x | 6.3x |
| qwen38fnnvfp4dual2xrc @ Corei3-7100-16GB+image@10g | 30/30 | 99s | 178s | 2.2x | 1.3x | 5.5x |
| qwen38fnnvfp4dual2xrcflags @ Corei3-7100-16GB+image (opencode=1.18.32) | 30/30 | 114s | 304s | 2.4x | 1.9x | 8.9x |
| dsv4flashvisiondspark2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 10/10 | 115s | 217s | — | — | 5.4x |
| glm53fe192nvfp4vllmdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 10/10 | 133s | 503s | — | — | 15.2x |
| mimov26flashrlexl3tfdflashdual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.5 python=3.14.9) | 10/10 | 160s | 251s | — | — | 3.5x |
| mimo26fdual2xrcthink @ Corei3-7100-16GB+image@10g | 30/30 | 211s | 796s | 4.1x | 2.2x | 11.7x |
| ling32airfp8vllmdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 10/10 | 220s | 470s | — | — | 2.7x |
| ripple65bnvfp4dflash2vllmprdual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 10/10 | 263s | 489s | — | — | 4.3x |
| mimo26fdual2xrcthink @ Corei3-7100-16GB+image (opencode=1.18.32) | 30/30 | 310s | 749s | 2.6x | 1.4x | 6.9x |
| mimo26fdual2xrc @ Corei3-7100-16GB+image (opencode=1.18.31) | 2/2 | 370s | 592s | — | — | 4.0x |
| ripple65bnvfp4vllmprdual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 4/4 | 490s | 1189s | — | — | 7.3x |
| ling31f1019exl3tfbertnothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 5/8 | 791s | 1308s | — | — | 3.8x |
| ling31f1019exl3tfbertnothinknomtpdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 3/3 | 946s | 1089s | — | — | 1.2x |

**Rows here were not all taken under one client.** dsv41fexl3dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3dual2xrc, glm53fexl3dual2xrcctx, mimo26fdual2xrc, mimo26fdual2xrcthink, qwen38fnnvfp4dual2xrc, qwen38fnnvfp4dual2xrcflags under 1.18.31; dsv41fexl3dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3dual2xrcctx, glm53fexl3dual2xrclatest, ling30fdual2xrc, mimo26fdual2xrcthink, qwen38fnfp8dual2xrc, qwen38fnnvfp4dual2xrcflags, qwen38fnnvfp4dual2xrcv030 under 1.18.32; glm53fexl3dual2xrclatest, glm53fexl3dual2xrclatestout64k, glm53ftfjaydual2xrc, qwen38fnhibrid48dual2xrc under 1.18.33; glm53fexl3tfmiaaiv18dual2xrc, glm53fexl3tfqmiaai20261010dual2xrc, glm53fexl3tfqmiaaiv110dual2xrc, glm53fexl3tfqmiaaiv18dual2xrc, glm53fnvfp4sparkglmdual2xrc, qwen38fnhibrid48v52dual2xrc, qwen38fnhibrid48v52nothinkdual2xrc, qwen38fnnvfp4tfmiaaidual2xrc under 1.18.35; dsv41ftfzigjaydual2xrc, qwen38fnnvfp4nv2xspec, qwen38fnnvfp4nv2xspecmain under 1.19.0; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017tfzigjaydual2xrc, glm53fexl3tfqmiaai20261010dual2xrc under opencode v2.0.32; glm53ffp4localdual2xrc under opencode v2.1.2; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017exl3sudov2dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3tfnative113dual2x, glm53fexl3tfqmiaai20261010dual2xrc, mimov26flashrlexl3tfdflashdual2x, mm31fexl3jaydual2xrc, nemotron35supervldflashnothinkdual2xv032 under opencode v2.1.4; dsv41f1017eaq11tfmiaaidual2xrc, dsv41f1017tfbertdual2xrc under opencode v2.2.0; dsv41f1017eaq11tfmiaaidual2xrc under opencode v2.2.1; beam10tfbertdual2xrc under opencode v2.2.2; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3tfmiaai1104dual2x, glm53fexl3tfmiaai1104p4ct0dual2x, glm53fexl3tfmiaai1104p4dual2x, glm53fexl3tfqmiaai20261010dual2xrc, ripple65bnvfp4dflash2vllmprdual2x, ripple65bnvfp4vllmprdual2x under opencode v2.2.5; dsv41f1017tfzigjay176024bdual2xrc under opencode v2.2.7; dsv41f1017eaq11tfmiaaidual2xrc, dsv41f1017tfzigjay13db91edual2xrc, dsv41f1017tfzigjay176024bdual2xrc, glm53fexl3tfmiaai1104tf130p4dual2x, glm53fexl3tfmiaai3906dual2xrc, glm53fexl3tfnative134dual2x, glm53fexl3tfqmiaai20261010dual2xrc, glm53fnvfp4vllmmaindual2xrc, glm53fnvfp4vllmmainpcdual2xrc, inkling2mininvfp4vllmdsparkdual2xrc, inkling2mininvfp4vllmmaindual2xrc, inkling2sexl3255evanguodual2xrc under opencode v2.3.2; glm53fe192nvfp4vllmdual2xrc, glm53ffp4hyperflaredual2xrc, hy4flashnvfp4vllmpr68387nothinkdual2xrc, ling31f1019exl3tfbertnothinkdual2xrc, ling31f1019exl3tfbertnothinknomtpdual2xrc, ling32airfp8vllmdual2xrc under opencode v2.4.2; glm53ffp4hyperflarev071dual2xrc under opencode v2.4.5; glm53fnvfp4tfnative140dual2x, inkling2sexl3255tfmiaaiv12dual2xrc under opencode v2.4.6; dsv41f1214v3tfmiaaidual2xrc, glm53fexl3dflash2tfnative142dual2x, glm53fexl3tfmiaai3906dual2xrc, glm53fexl3v2dflash2tfmiaaidual2x under opencode v2.5.1; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.0; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.1; dsv41f1214v3tfmiaaidual2xrchigh under opencode v2.6.3; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.6; dsv41f1214sage155rexl3dual2xrc, qwen435ba3bexlr8k4dflash2tesseraxdual2xrc under opencode v2.6.7; the rest under 1.18.34. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: dsv41f1017eaq11tfmiaaidual2xrc (opencode v2.2.0, opencode v2.2.1, opencode v2.3.2); dsv41f1017eaqtfmiaaidual2xrc (opencode v2.0.32, opencode v2.1.4, opencode v2.2.5); dsv41f1017exl3serodual2xrc (opencode v2.0.32, opencode v2.1.4, opencode v2.2.5); dsv41f1017tfzigjay176024bdual2xrc (opencode v2.2.7, opencode v2.3.2); dsv41f1214v3tfmiaaidual2xrc (opencode v2.5.1, opencode v2.6.0, opencode v2.6.1, opencode v2.6.6); dsv41fexl3dual2xrc (1.18.31, 1.18.32, 1.18.34); dsv4flashvisiondspark2xrc (1.18.31, 1.18.32, opencode v2.1.4, opencode v2.2.5); glm53fexl3dual2xrcctx (1.18.31, 1.18.32); glm53fexl3dual2xrclatest (1.18.32, 1.18.33); glm53fexl3tfmiaai3906dual2xrc (opencode v2.3.2, opencode v2.5.1); glm53fexl3tfmiaaiv18dual2xrc (1.18.34, 1.18.35); glm53fexl3tfqmiaai20261010dual2xrc (1.18.35, opencode v2.0.32, opencode v2.1.4, opencode v2.2.5, opencode v2.3.2); glm53fexl3tfqmiaaiv18dual2xrc (1.18.34, 1.18.35); mimo26fdual2xrcthink (1.18.31, 1.18.32); qwen38fnnvfp4dual2xrcflags (1.18.31, 1.18.32).

Excision tasks only; `script-*` excluded because they are a different class.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Replay tasks: rebuild a real commit from its tests (#714)

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| glm53fnvfp4sparkglmdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 3/5 | 61s | 129s | — | — | 5.2x |
| inkling2mininvfp4vllmdsparkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 21/21 | 102s | 319s | 4.2x | 1.7x | 28.7x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 63/63 | 110s | 396s | 2.5x | 1.8x | 30.4x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.1) | 42/42 | 113s | 384s | 3.6x | 2.0x | 33.4x |
| glm53fexl3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 21/21 | 113s | 353s | 2.7x | 1.6x | 18.5x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.0) | 21/21 | 116s | 368s | 3.3x | 1.5x | 23.0x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.13.0 python=3.14.8 ripgrep=15.2.0) | 63/63 | 120s | 330s | 2.6x | 1.3x | 18.1x |
| glm53fexl3tfqmiaaiv171dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 21/21 | 122s | 338s | 2.3x | 1.3x | 17.8x |
| glm53fexl3tfmiaaiv132dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 21/21 | 124s | 344s | 2.9x | 1.2x | 17.8x |
| glm53fexl3tfablitmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 20/21 | 130s | 432s | 2.6x | 1.6x | 22.6x |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 63/63 | 131s | 362s | 3.2x | 2.0x | 25.9x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 20/21 | 131s | 343s | 2.1x | 1.5x | 20.4x |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 21/21 | 132s | 388s | 2.8x | 1.6x | 25.9x |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 20/21 | 132s | 312s | 2.7x | 1.4x | 21.8x |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 40/42 | 133s | 417s | 2.6x | 1.6x | 22.5x |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 20/21 | 133s | 386s | 1.8x | 1.2x | 21.3x |
| glm53fexl3tfmiaaiv15dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 42/42 | 134s | 362s | 2.7x | 1.7x | 19.4x |
| beam10tfbertdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.2) | 18/21 | 136s | 221s | 1.3x | 1.1x | 4.0x |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 21/21 | 140s | 350s | 1.9x | 1.3x | 19.4x |
| glm53fexl3tfqmiaaiv110dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 63/63 | 141s | 422s | 3.2x | 2.1x | 23.4x |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 62/63 | 141s | 408s | 3.2x | 2.0x | 31.4x |
| glm53fexl3tfmiaaiv14dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 42/42 | 144s | 351s | 2.8x | 1.8x | 19.0x |
| inkling2sexl3255tfmiaaiv12dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6 uv=0.13.13) | 21/21 | 144s | 301s | 1.6x | 1.1x | 11.8x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.1 uv=0.13.17 python=3.14.11 ripgrep=16.0.0) | 21/21 | 144s | 350s | 2.5x | 1.3x | 20.0x |
| glm53fexl3tfmiaaiv17dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 21/21 | 145s | 434s | 2.4x | 1.7x | 18.6x |
| glm53ftfjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.33) | 42/42 | 145s | 402s | 2.1x | 1.6x | 18.3x |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 21/21 | 147s | 387s | 1.6x | 1.4x | 20.6x |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 21/21 | 149s | 371s | 1.9x | 1.3x | 20.0x |
| dsv41f1017tfbertdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.0) | 63/63 | 149s | 576s | 3.0x | 1.9x | 30.5x |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 42/42 | 156s | 320s | 3.4x | 1.7x | 16.3x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 21/21 | 157s | 360s | 3.7x | 1.2x | 24.8x |
| glm53ftfjaydual2xrc @ Corei3-7100-16GB+image (uv=0.12.20) | 20/21 | 157s | 470s | 1.7x | 1.5x | 21.4x |
| glm53fnvfp4kindlingdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 63/63 | 157s | 408s | 2.6x | 1.7x | 18.2x |
| glm53fexl3tfmiaaiv132dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 21/21 | 162s | 328s | 1.8x | 1.2x | 17.8x |
| glm53fexl3tfmiaaiv15dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 21/21 | 162s | 319s | 2.4x | 1.4x | 16.9x |
| dsv41f1214v3tfmiaaidual2xrchigh @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.3) | 49/49 | 187s | 657s | 3.5x | 1.7x | 45.3x |
| glm53fexl3dual2xrclatest @ Corei3-7100-16GB+image (uv=0.12.21) | 20/21 | 189s | 548s | 2.3x | 1.3x | 19.0x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 42/42 | 193s | 648s | 2.4x | 1.8x | 28.4x |
| dsv41f1017exl3sudov2dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 21/21 | 198s | 687s | 2.3x | 1.2x | 30.7x |
| dsv41f1017tfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 21/21 | 201s | 845s | 5.0x | 1.5x | 37.4x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5) | 21/21 | 211s | 521s | 1.4x | 1.2x | 10.9x |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.1) | 3/3 | 213s | 232s | 1.7x | 1.7x | 1.7x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 21/21 | 213s | 775s | 2.3x | 1.5x | 32.3x |
| glm53fexl3dual2xrcctx @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 63/63 | 216s | 608s | 2.6x | 1.9x | 23.9x |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.0) | 19/21 | 222s | 624s | 1.8x | 1.3x | 13.2x |
| dsv41ftfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 21/21 | 228s | 475s | 2.3x | 1.4x | 21.1x |
| glm53ftfjaydual2xrchigh @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 21/21 | 243s | 511s | 1.3x | 1.2x | 10.0x |
| glm53ffp4localdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.2 uv=0.13.4) | 21/21 | 252s | 503s | 3.7x | 1.4x | 27.2x |
| glm53fexl3dual2xrclatest @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 19/21 | 261s | 592s | 2.3x | 2.1x | 18.7x |
| qwen38fnhibrid48v52nothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 7/7 | 289s | 1330s | — | — | 24.7x |
| qwen38fnnvfp4nv2xspecmain @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 7/7 | 291s | 668s | — | — | 17.6x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 20/21 | 291s | 856s | 5.9x | 1.5x | 26.0x |
| qwen38fnhibrid48v52dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 7/7 | 294s | 703s | — | — | 10.2x |
| qwen38fnnvfp4tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 14/14 | 308s | 685s | 1.6x | 1.2x | 12.5x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 19/21 | 309s | 949s | 1.9x | 1.7x | 12.0x |
| qwen38fnhibrid48dual2xrc @ Corei3-7100-16GB+image (uv=0.12.20) | 21/21 | 344s | 693s | 2.2x | 1.4x | 14.2x |
| dsv41f1214sage155rexl3dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.7) | 7/7 | 350s | 910s | — | — | 36.4x |
| qwen38fnnvfp4nv2xspec @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 7/7 | 396s | 607s | — | — | 9.6x |
| qwen38fnnvfp4dual2xrcflags @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 63/63 | 404s | 1082s | 3.5x | 1.8x | 24.9x |
| dsv41fexl3dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 21/21 | 409s | 1002s | 1.9x | 1.4x | 21.9x |
| dsv41fexl3dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 63/63 | 410s | 999s | 2.0x | 1.7x | 23.8x |
| dsv4flashvisiondspark2xrc @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 63/63 | 435s | 923s | 3.1x | 1.8x | 31.0x |
| qwen38fnnvfp4dual2xrcv030 @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 21/21 | 438s | 1081s | 1.7x | 1.4x | 21.4x |
| mm31fexl3jaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 6/7 | 477s | 1029s | — | — | 10.5x |
| qwen38fnfp8dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 21/21 | 502s | 1152s | 1.7x | 1.3x | 20.9x |
| ling30fdual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 3/4 | 530s | 633s | — | — | 1.9x |
| mimo26fdual2xrcthink @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 11/19 | 531s | 1467s | 1.7x | 1.5x | 12.1x |
| qwen435ba3bexlr8k4dflash2tesseraxdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.7) | 7/7 | 634s | 1536s | — | — | 30.7x |

**Rows here were not all taken under one client.** dsv41fexl3dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3dual2xrcctx, glm53fexl3dual2xrclatest, ling30fdual2xrc, mimo26fdual2xrcthink, qwen38fnfp8dual2xrc, qwen38fnnvfp4dual2xrcflags, qwen38fnnvfp4dual2xrcv030 under 1.18.32; glm53fexl3dual2xrclatest, glm53ftfjaydual2xrc, qwen38fnhibrid48dual2xrc under 1.18.33; glm53fexl3tfmiaaiv18dual2xrc, glm53fexl3tfqmiaai20261010dual2xrc, glm53fexl3tfqmiaaiv110dual2xrc, glm53fexl3tfqmiaaiv18dual2xrc, glm53fnvfp4sparkglmdual2xrc, qwen38fnhibrid48v52dual2xrc, qwen38fnhibrid48v52nothinkdual2xrc, qwen38fnnvfp4tfmiaaidual2xrc under 1.18.35; dsv41ftfzigjaydual2xrc, qwen38fnnvfp4nv2xspec, qwen38fnnvfp4nv2xspecmain under 1.19.0; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017tfzigjaydual2xrc, glm53fexl3tfqmiaai20261010dual2xrc under opencode v2.0.32; glm53ffp4localdual2xrc under opencode v2.1.2; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017exl3sudov2dual2xrc, mm31fexl3jaydual2xrc under opencode v2.1.4; dsv41f1017eaq11tfmiaaidual2xrc, dsv41f1017tfbertdual2xrc under opencode v2.2.0; dsv41f1017eaq11tfmiaaidual2xrc under opencode v2.2.1; beam10tfbertdual2xrc under opencode v2.2.2; dsv41f1017exl3serodual2xrc under opencode v2.2.5; glm53fexl3tfmiaai3906dual2xrc, glm53fexl3tfqmiaai20261010dual2xrc, inkling2mininvfp4vllmdsparkdual2xrc under opencode v2.3.2; inkling2sexl3255tfmiaaiv12dual2xrc under opencode v2.4.6; dsv41f1214v3tfmiaaidual2xrc, glm53fexl3tfmiaai3906dual2xrc, glm53fexl3v2dflash2tfmiaaidual2x under opencode v2.5.1; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.0; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.1; dsv41f1214v3tfmiaaidual2xrchigh under opencode v2.6.3; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.6; dsv41f1214sage155rexl3dual2xrc, qwen435ba3bexlr8k4dflash2tesseraxdual2xrc under opencode v2.6.7; the rest under 1.18.34. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: dsv41f1017eaq11tfmiaaidual2xrc (opencode v2.2.0, opencode v2.2.1); dsv41f1017eaqtfmiaaidual2xrc (opencode v2.0.32, opencode v2.1.4); dsv41f1017exl3serodual2xrc (opencode v2.0.32, opencode v2.1.4, opencode v2.2.5); dsv41f1214v3tfmiaaidual2xrc (opencode v2.5.1, opencode v2.6.0, opencode v2.6.1, opencode v2.6.6); dsv41fexl3dual2xrc (1.18.32, 1.18.34); glm53fexl3dual2xrclatest (1.18.32, 1.18.33); glm53fexl3tfmiaai3906dual2xrc (opencode v2.3.2, opencode v2.5.1); glm53fexl3tfmiaaiv18dual2xrc (1.18.34, 1.18.35); glm53fexl3tfqmiaai20261010dual2xrc (1.18.35, opencode v2.0.32, opencode v2.3.2); glm53fexl3tfqmiaaiv18dual2xrc (1.18.34, 1.18.35).

Seven commits from gmail-archive's history, 60-600 changed lines each. The target repo is public, so a pass may be partly recall; see each row's `replay` record.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Harder replay tasks: held-out tests and commit spans (#726)

| stack | passed | hidden passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|---|
| beam10tfbertdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.2) | 11/21 | 3/21 | 156s | 203s | 1.3x | 1.2x | 1.5x |
| glm53fexl3tfablitmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 15/21 | 1/21 | 175s | 1019s | 3.3x | 1.5x | 14.8x |
| inkling2mininvfp4vllmdsparkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 21/21 | 5/21 | 197s | 1631s | 2.3x | 1.5x | 24.0x |
| inkling2sexl3255tfmiaaiv12dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6 uv=0.13.13) | 17/21 | 3/21 | 238s | 1428s | 1.6x | 1.3x | 14.8x |
| glm53fexl3tfmiaaiv132dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 20/21 | 4/21 | 250s | 1131s | 1.7x | 1.2x | 10.8x |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 40/42 | 3/42 | 254s | 1282s | 2.0x | 1.8x | 18.6x |
| glm53fexl3tfqmiaaiv171dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 19/21 | 2/21 | 258s | 895s | 1.6x | 1.4x | 8.7x |
| glm53fexl3tfmiaaiv15dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 20/21 | 1/21 | 262s | 1178s | 1.6x | 1.3x | 15.9x |
| glm53fexl3tfmiaaiv14dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 40/42 | 0/42 | 266s | 1143s | 2.1x | 1.6x | 16.9x |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 20/21 | 0/21 | 269s | 1358s | 1.7x | 1.4x | 12.5x |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 40/42 | 3/42 | 270s | 1234s | 2.0x | 1.6x | 12.3x |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 20/21 | 1/21 | 272s | 1029s | 2.2x | 1.3x | 15.6x |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.1) | 6/7 | 5/7 | 273s | 576s | 2.2x | 1.2x | 3.8x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.13.0 python=3.14.8 ripgrep=15.2.0) | 63/63 | 3/63 | 275s | 1655s | 2.4x | 1.7x | 31.4x |
| glm53fexl3tfqmiaaiv110dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 60/63 | 6/63 | 276s | 1064s | 2.3x | 1.7x | 17.2x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5) | 20/20 | 19/20 | 277s | 747s | 4.0x | 1.5x | 6.5x |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 62/63 | 7/63 | 282s | 1206s | 2.2x | 1.6x | 15.9x |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 21/21 | 0/21 | 284s | 1190s | 1.6x | 1.3x | 15.9x |
| glm53fexl3tfmiaaiv15dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 41/42 | 3/42 | 286s | 1061s | 1.8x | 1.4x | 14.2x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 20/21 | 1/21 | 293s | 1180s | 1.8x | 1.3x | 17.4x |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 21/21 | 2/21 | 294s | 1112s | 1.9x | 1.3x | 14.7x |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 63/63 | 2/63 | 295s | 1216s | 3.3x | 1.9x | 19.0x |
| glm53fexl3tfmiaaiv17dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 21/21 | 3/21 | 298s | 1388s | 1.7x | 1.4x | 11.7x |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 21/21 | 4/21 | 298s | 989s | 2.2x | 1.5x | 10.5x |
| glm53fexl3tfmiaaiv132dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 20/21 | 3/21 | 302s | 1130s | 1.4x | 1.3x | 10.9x |
| glm53fexl3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 21/21 | 2/21 | 310s | 1030s | 1.4x | 1.3x | 18.5x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 37/37 | 32/37 | 317s | 953s | 6.0x | 1.8x | 7.1x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 19/21 | 19/21 | 319s | 1206s | 3.6x | 1.4x | 6.3x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.1 uv=0.13.17 python=3.14.11 ripgrep=16.0.0) | 21/21 | 8/21 | 325s | 1554s | 1.7x | 1.4x | 14.6x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 62/63 | 23/63 | 330s | 1305s | 3.6x | 1.8x | 12.2x |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 21/21 | 2/21 | 332s | 1120s | 1.9x | 1.4x | 14.2x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.1) | 42/42 | 19/42 | 334s | 1382s | 7.8x | 2.2x | 16.0x |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 21/21 | 1/21 | 336s | 1244s | 2.5x | 1.4x | 13.5x |
| dsv41f1017tfbertdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.0) | 55/56 | 42/56 | 339s | 1426s | 5.7x | 3.0x | 11.5x |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.0) | 21/21 | 7/21 | 342s | 1613s | 2.0x | 1.5x | 14.3x |
| glm53fexl3dual2xrclatestout64k @ Corei3-7100-16GB+image (uv=0.12.20) | 20/21 | 2/21 | 355s | 1596s | 1.6x | 1.2x | 9.7x |
| glm53ftfjaydual2xrc @ Corei3-7100-16GB+image (uv=0.12.20) | 20/21 | 2/21 | 355s | 1297s | 2.2x | 1.5x | 16.9x |
| glm53fnvfp4kindlingdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 57/63 | 7/63 | 364s | 1478s | 3.4x | 1.8x | 13.7x |
| glm53ftfjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.33) | 41/42 | 4/42 | 366s | 1376s | 1.9x | 1.3x | 12.8x |
| dsv41f1017tfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 13/14 | 12/14 | 392s | 1289s | 4.5x | 2.4x | 14.6x |
| qwen38fnhibrid48v52dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 6/7 | 2/7 | 422s | 1709s | — | — | 8.5x |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.0.32 uv=0.13.1) | 20/20 | 17/20 | 443s | 1396s | 5.2x | 1.7x | 9.3x |
| dsv41f1017exl3sudov2dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 20/20 | 14/20 | 456s | 1537s | 1.7x | 1.2x | 12.0x |
| glm53ftfjaydual2xrchigh @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 15/21 | 1/21 | 459s | 965s | 2.1x | 2.1x | 5.6x |
| dsv41f1214v3tfmiaaidual2xrchigh @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.3) | 36/44 | 13/44 | 468s | 1762s | 2.1x | 1.4x | 13.3x |
| glm53fexl3dual2xrclatest @ Corei3-7100-16GB+image (uv=0.12.21) | 21/21 | 2/21 | 505s | 1659s | 1.5x | 1.3x | 13.6x |
| glm53fexl3dual2xrclatest @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 18/21 | 4/21 | 511s | 2046s | 2.0x | 1.1x | 15.6x |
| glm53ffp4localdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.2 uv=0.13.4) | 20/21 | 3/21 | 513s | 1750s | 2.1x | 1.4x | 12.5x |
| glm53fexl3dual2xrcctx @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 40/42 | 4/42 | 518s | 2067s | 1.8x | 1.4x | 14.3x |
| qwen38fnnvfp4tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 11/11 | 0/11 | 528s | 1321s | 2.0x | 1.7x | 4.7x |
| dsv41ftfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 18/19 | 12/19 | 557s | 1711s | 2.8x | 2.2x | 8.6x |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 15/18 | 15/18 | 567s | 1541s | 3.7x | 2.0x | 8.1x |
| qwen38fnhibrid48v52nothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 5/7 | 1/7 | 577s | 1625s | — | — | 4.3x |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.0) | 12/19 | 9/19 | 616s | 1591s | 5.4x | 2.4x | 7.0x |
| qwen38fnhibrid48dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.33) | 20/21 | 2/21 | 743s | 1714s | 2.9x | 1.3x | 7.9x |
| qwen435ba3bexlr8k4dflash2tesseraxdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.7) | 5/7 | 1/7 | 756s | 1025s | — | — | 2.1x |
| qwen38fnnvfp4nv2xspecmain @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 6/7 | 1/7 | 765s | 1671s | — | — | 5.6x |
| dsv4flashvisiondspark2xrc @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 40/42 | 0/42 | 786s | 3557s | 2.0x | 1.6x | 12.7x |
| qwen38fnnvfp4nv2xspec @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 6/7 | 0/7 | 787s | 1663s | — | — | 6.6x |
| qwen38fnnvfp4dual2xrcflags @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 40/42 | 2/42 | 788s | 2557s | 4.1x | 1.6x | 9.4x |
| dsv41f1214sage155rexl3dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.7) | 5/7 | 4/7 | 836s | 939s | — | — | 2.5x |
| mm31fexl3jaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 4/7 | 1/7 | 909s | 1608s | — | — | 4.4x |
| dsv41fexl3dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 13/19 | 5/19 | 1005s | 1428s | 1.9x | 1.4x | 3.9x |
| dsv41fexl3dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32 uv=0.12.13 python=3.14.4) | 16/17 | 2/17 | 1140s | 3471s | 3.2x | 1.7x | 9.6x |

**Rows here were not all taken under one client.** dsv41fexl3dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3dual2xrcctx, glm53fexl3dual2xrclatest, qwen38fnnvfp4dual2xrcflags under 1.18.32; glm53fexl3dual2xrclatest, glm53fexl3dual2xrclatestout64k, glm53ftfjaydual2xrc, qwen38fnhibrid48dual2xrc under 1.18.33; glm53fexl3tfmiaaiv18dual2xrc, glm53fexl3tfqmiaai20261010dual2xrc, glm53fexl3tfqmiaaiv110dual2xrc, glm53fexl3tfqmiaaiv18dual2xrc, qwen38fnhibrid48v52dual2xrc, qwen38fnhibrid48v52nothinkdual2xrc, qwen38fnnvfp4tfmiaaidual2xrc under 1.18.35; dsv41ftfzigjaydual2xrc, qwen38fnnvfp4nv2xspec, qwen38fnnvfp4nv2xspecmain under 1.19.0; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017tfzigjaydual2xrc, glm53fexl3tfqmiaai20261010dual2xrc under opencode v2.0.32; glm53ffp4localdual2xrc under opencode v2.1.2; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017exl3sudov2dual2xrc, mm31fexl3jaydual2xrc under opencode v2.1.4; dsv41f1017eaq11tfmiaaidual2xrc, dsv41f1017tfbertdual2xrc under opencode v2.2.0; dsv41f1017eaq11tfmiaaidual2xrc under opencode v2.2.1; beam10tfbertdual2xrc under opencode v2.2.2; dsv41f1017exl3serodual2xrc under opencode v2.2.5; glm53fexl3tfmiaai3906dual2xrc, glm53fexl3tfqmiaai20261010dual2xrc, inkling2mininvfp4vllmdsparkdual2xrc under opencode v2.3.2; inkling2sexl3255tfmiaaiv12dual2xrc under opencode v2.4.6; dsv41f1214v3tfmiaaidual2xrc, glm53fexl3tfmiaai3906dual2xrc, glm53fexl3v2dflash2tfmiaaidual2x under opencode v2.5.1; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.0; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.1; dsv41f1214v3tfmiaaidual2xrchigh under opencode v2.6.3; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.6; dsv41f1214sage155rexl3dual2xrc, qwen435ba3bexlr8k4dflash2tesseraxdual2xrc under opencode v2.6.7; the rest under 1.18.34. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: dsv41f1017eaq11tfmiaaidual2xrc (opencode v2.2.0, opencode v2.2.1); dsv41f1017eaqtfmiaaidual2xrc (opencode v2.0.32, opencode v2.1.4); dsv41f1017exl3serodual2xrc (opencode v2.0.32, opencode v2.1.4, opencode v2.2.5); dsv41f1214v3tfmiaaidual2xrc (opencode v2.5.1, opencode v2.6.0, opencode v2.6.1, opencode v2.6.6); dsv41fexl3dual2xrc (1.18.32, 1.18.34); glm53fexl3dual2xrclatest (1.18.32, 1.18.33); glm53fexl3tfmiaai3906dual2xrc (opencode v2.3.2, opencode v2.5.1); glm53fexl3tfmiaaiv18dual2xrc (1.18.34, 1.18.35); glm53fexl3tfqmiaai20261010dual2xrc (1.18.35, opencode v2.0.32, opencode v2.3.2); glm53fexl3tfqmiaaiv18dual2xrc (1.18.34, 1.18.35).

`passed` is the tests the agent could see. **`hidden passed` is tests it never saw**, run only by the oracle, over the trials whose task holds tests out; a dash means none did. Kept apart from the table above so its seven tasks stay comparable.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### How fast each stack actually serves tokens

| stack | seconds per 1k output tokens |
|---|---|
| dsv41ftfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 17s |
| dsv41f1017tfzigjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 19s |
| nemotron35supervldflashnothinkdual2xv032 @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 20s |
| qwen38fnhibrid48v52nothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 21s |
| inkling2mininvfp4vllmdsparkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 24s |
| glm53ftfjaydual2xrchigh @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 25s |
| dsv4flashvisiondspark2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 27s |
| dsv4flashvisiondspark2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 29s |
| glm53ftfjaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.33) | 29s |
| inkling2mininvfp4vllmmaindual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 29s |
| dsv4flashvisiondspark2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 29s |
| dsv4flashvisiondspark2xrc @ Corei3-7100-16GB+image@10g | 30s |
| glm53ftfjaydual2xrc @ Corei3-7100-16GB+image (uv=0.12.20) | 31s |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.5.1 uv=0.13.17 python=3.14.11 ripgrep=16.0.0) | 34s |
| dsv41f1017tfzigjay176024bdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 35s |
| dsv41f1017tfzigjay176024bdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.7) | 35s |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.1) | 36s |
| dsv41f1017tfbertdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.0) | 36s |
| dsv41f1017exl3sudov2dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 36s |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 36s |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.0) | 37s |
| inkling2sexl3255tfmiaaiv12dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 37s |
| mimo26fdual2xrc @ Corei3-7100-16GB+image@10g | 38s |
| dsv41f1214v3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.6) | 38s |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 38s |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 38s |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.13.0 python=3.14.8 ripgrep=15.2.0) | 39s |
| glm53fexl3v2dflash2tfmiaaidual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 39s |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 39s |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.1) | 39s |
| hy4flashnvfp4vllmpr68387nothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 39s |
| glm53fexl3dual2xrclatestout64k @ Corei3-7100-16GB+image (uv=0.12.20) | 39s |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.15) | 40s |
| glm53fexl3tfqmiaaiv171dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 40s |
| mimo26fdual2xrc @ Corei3-7100-16GB+image (opencode=1.18.31) | 40s |
| dsv41f1017exl3serodual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 40s |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 40s |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 41s |
| glm53fexl3tfmiaaiv15dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 41s |
| glm53fexl3tfqmiaaiv110dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 41s |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 41s |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.2) | 41s |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 42s |
| glm53fexl3tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 42s |
| glm53fexl3tfmiaaiv14dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 42s |
| glm53fexl3tfmiaaiv15dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 42s |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 42s |
| glm53fexl3tfmiaai3906dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 42s |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 43s |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 43s |
| glm53fexl3dual2xrclatest @ Corei3-7100-16GB+image (uv=0.12.21) | 43s |
| glm53fexl3tfmiaaiv132dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 43s |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 43s |
| glm53fexl3tfmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 43s |
| dsv41f1214v3tfmiaaidual2xrchigh @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.3) | 44s |
| mimo26fdual2xrcthink @ Corei3-7100-16GB+image@10g | 44s |
| glm53fexl3tfqmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 44s |
| glm53fexl3tfmiaaiv17dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 45s |
| glm53fexl3tfablitmiaaiv18dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.23 python=3.14.8) | 45s |
| glm53fexl3dual2xrclatest @ Corei3-7100-16GB+image (opencode=1.18.32) | 45s |
| glm53fexl3tfmiaaiv132dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 45s |
| qwen38fnhibrid48dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.33) | 45s |
| glm53fexl3tfqmiaai20261010dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 45s |
| ling30fdual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 45s |
| mimo26fdual2xrcthink @ Corei3-7100-16GB+image (opencode=1.18.32) | 45s |
| dsv41f1017eaq11tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.0) | 46s |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 47s |
| dsv41f1017eaqtfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.1) | 48s |
| qwen38fnhibrid48v52dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 48s |
| glm53fnvfp4kindlingdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.12.22) | 49s |
| glm53fexl3dual2xrcctx @ Corei3-7100-16GB+image (opencode=1.18.32) | 50s |
| qwen38fnnvfp4tfmiaaidual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 52s |
| dsv41f1017tfzigjay13db91edual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 52s |
| glm53fnvfp4tfnative140dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.6) | 52s |
| glm53fnvfp4sparkglmdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.35 uv=0.12.23 python=3.14.8 ripgrep=15.2.0) | 53s |
| qwen38fnhibrid48dual2xrc @ Corei3-7100-16GB+image (uv=0.12.20) | 53s |
| glm53fexl3tfmiaai1104dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 54s |
| glm53fexl3tfmiaai1104p4ct0dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 55s |
| glm53ffp4hyperflarev071dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.5) | 55s |
| glm53fexl3tfmiaai1104p4dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 56s |
| ling31f1019exl3tfbertnothinkdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 57s |
| qwen38fnnvfp4nv2xspecmain @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 57s |
| glm53fexl3tfmiaai1104tf130p4dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 60s |
| glm53ffp4hyperflaredual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 61s |
| glm53ffp4localdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.2 uv=0.13.4) | 62s |
| qwen38fnnvfp4dual2xrcv030 @ Corei3-7100-16GB+image (opencode=1.18.32) | 62s |
| qwen435ba3bexlr8k4dflash2tesseraxdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.7) | 64s |
| glm53fexl3dflash2tfnative142dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.14) | 64s |
| dsv41f1214sage155rexl3dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.6.7) | 66s |
| qwen38fnnvfp4dual2xrcflags @ Corei3-7100-16GB+image (opencode=1.18.32) | 68s |
| dsv41fexl3dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.31) | 68s |
| qwen38fnnvfp4nv2xspec @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.19.0) | 70s |
| glm53fexl3tfnative113dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 71s |
| qwen38fnnvfp4dual2xrcflags @ Corei3-7100-16GB+image@10g | 76s |
| dsv41fexl3dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 77s |
| qwen38fnnvfp4dual2xrc @ Corei3-7100-16GB+image@10g | 78s |
| glm53fexl3tfnative134dual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 81s |
| mimov26flashrlexl3tfdflashdual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (uv=0.13.5 python=3.14.9) | 83s |
| qwen38fnfp8dual2xrc @ Corei3-7100-16GB+image (opencode=1.18.32) | 83s |
| glm53fexl3dual2xrcctx @ Corei3-7100-16GB+image (opencode=1.18.31) | 85s |
| dsv41fexl3dual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=1.18.34 uv=0.12.21 python=3.14.7) | 86s |
| glm53fexl3dual2xrc @ Corei3-7100-16GB+image@24g | 88s |
| ling32airfp8vllmdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 88s |
| glm53fnvfp4vllmmaindual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 96s |
| glm53fnvfp4vllmmainpcdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.3.2 uv=0.13.9) | 102s |
| ripple65bnvfp4dflash2vllmprdual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 110s |
| glm53fe192nvfp4vllmdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 116s |
| ling31f1019exl3tfbertnothinknomtpdual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.4.2 uv=0.13.10) | 118s |
| mm31fexl3jaydual2xrc @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.1.4 uv=0.13.6 python=3.14.10 ripgrep=15.2.0) | 119s |
| ripple65bnvfp4vllmprdual2x @ 13th-Gen-Intel-Corei9-13900H-64GB+image (opencode=2.2.5 uv=0.13.7 python=3.14.10 ripgrep=15.2.0) | 347s |

**Rows here were not all taken under one client.** dsv41fexl3dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3dual2xrc, glm53fexl3dual2xrcctx, mimo26fdual2xrc, mimo26fdual2xrcthink, qwen38fnnvfp4dual2xrc, qwen38fnnvfp4dual2xrcflags under 1.18.31; dsv41fexl3dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3dual2xrcctx, glm53fexl3dual2xrclatest, ling30fdual2xrc, mimo26fdual2xrcthink, qwen38fnfp8dual2xrc, qwen38fnnvfp4dual2xrcflags, qwen38fnnvfp4dual2xrcv030 under 1.18.32; glm53fexl3dual2xrclatest, glm53fexl3dual2xrclatestout64k, glm53ftfjaydual2xrc, qwen38fnhibrid48dual2xrc under 1.18.33; glm53fexl3tfmiaaiv18dual2xrc, glm53fexl3tfqmiaai20261010dual2xrc, glm53fexl3tfqmiaaiv110dual2xrc, glm53fexl3tfqmiaaiv18dual2xrc, glm53fnvfp4sparkglmdual2xrc, qwen38fnhibrid48v52dual2xrc, qwen38fnhibrid48v52nothinkdual2xrc, qwen38fnnvfp4tfmiaaidual2xrc under 1.18.35; dsv41ftfzigjaydual2xrc, qwen38fnnvfp4nv2xspec, qwen38fnnvfp4nv2xspecmain under 1.19.0; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017tfzigjaydual2xrc, glm53fexl3tfqmiaai20261010dual2xrc under opencode v2.0.32; glm53ffp4localdual2xrc under opencode v2.1.2; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv41f1017exl3sudov2dual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3tfnative113dual2x, glm53fexl3tfqmiaai20261010dual2xrc, mimov26flashrlexl3tfdflashdual2x, mm31fexl3jaydual2xrc, nemotron35supervldflashnothinkdual2xv032 under opencode v2.1.4; dsv41f1017eaq11tfmiaaidual2xrc, dsv41f1017tfbertdual2xrc under opencode v2.2.0; dsv41f1017eaq11tfmiaaidual2xrc under opencode v2.2.1; dsv41f1017eaqtfmiaaidual2xrc, dsv41f1017exl3serodual2xrc, dsv4flashvisiondspark2xrc, glm53fexl3tfmiaai1104dual2x, glm53fexl3tfmiaai1104p4ct0dual2x, glm53fexl3tfmiaai1104p4dual2x, glm53fexl3tfqmiaai20261010dual2xrc, ripple65bnvfp4dflash2vllmprdual2x, ripple65bnvfp4vllmprdual2x under opencode v2.2.5; dsv41f1017tfzigjay176024bdual2xrc under opencode v2.2.7; dsv41f1017eaq11tfmiaaidual2xrc, dsv41f1017tfzigjay13db91edual2xrc, dsv41f1017tfzigjay176024bdual2xrc, glm53fexl3tfmiaai1104tf130p4dual2x, glm53fexl3tfmiaai3906dual2xrc, glm53fexl3tfnative134dual2x, glm53fexl3tfqmiaai20261010dual2xrc, glm53fnvfp4vllmmaindual2xrc, glm53fnvfp4vllmmainpcdual2xrc, inkling2mininvfp4vllmdsparkdual2xrc, inkling2mininvfp4vllmmaindual2xrc under opencode v2.3.2; glm53fe192nvfp4vllmdual2xrc, glm53ffp4hyperflaredual2xrc, hy4flashnvfp4vllmpr68387nothinkdual2xrc, ling31f1019exl3tfbertnothinkdual2xrc, ling31f1019exl3tfbertnothinknomtpdual2xrc, ling32airfp8vllmdual2xrc under opencode v2.4.2; glm53ffp4hyperflarev071dual2xrc under opencode v2.4.5; glm53fnvfp4tfnative140dual2x, inkling2sexl3255tfmiaaiv12dual2xrc under opencode v2.4.6; dsv41f1214v3tfmiaaidual2xrc, glm53fexl3dflash2tfnative142dual2x, glm53fexl3tfmiaai3906dual2xrc, glm53fexl3v2dflash2tfmiaaidual2x under opencode v2.5.1; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.0; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.1; dsv41f1214v3tfmiaaidual2xrchigh under opencode v2.6.3; dsv41f1214v3tfmiaaidual2xrc under opencode v2.6.6; dsv41f1214sage155rexl3dual2xrc, qwen435ba3bexlr8k4dflash2tesseraxdual2xrc under opencode v2.6.7; the rest under 1.18.34. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: dsv41f1017eaq11tfmiaaidual2xrc (opencode v2.2.0, opencode v2.2.1, opencode v2.3.2); dsv41f1017eaqtfmiaaidual2xrc (opencode v2.0.32, opencode v2.1.4, opencode v2.2.5); dsv41f1017exl3serodual2xrc (opencode v2.0.32, opencode v2.1.4, opencode v2.2.5); dsv41f1017tfzigjay176024bdual2xrc (opencode v2.2.7, opencode v2.3.2); dsv41f1214v3tfmiaaidual2xrc (opencode v2.5.1, opencode v2.6.0, opencode v2.6.1, opencode v2.6.6); dsv41fexl3dual2xrc (1.18.31, 1.18.32, 1.18.34); dsv4flashvisiondspark2xrc (1.18.31, 1.18.32, opencode v2.1.4, opencode v2.2.5); glm53fexl3dual2xrcctx (1.18.31, 1.18.32); glm53fexl3dual2xrclatest (1.18.32, 1.18.33); glm53fexl3tfmiaai3906dual2xrc (opencode v2.3.2, opencode v2.5.1); glm53fexl3tfmiaaiv18dual2xrc (1.18.34, 1.18.35); glm53fexl3tfqmiaai20261010dual2xrc (1.18.35, opencode v2.0.32, opencode v2.1.4, opencode v2.2.5, opencode v2.3.2); glm53fexl3tfqmiaaiv18dual2xrc (1.18.34, 1.18.35); mimo26fdual2xrcthink (1.18.31, 1.18.32); qwen38fnnvfp4dual2xrcflags (1.18.31, 1.18.32).

### MacBook-Pro-M5-Max-128GB-Z1MZ0002NLL_A

*Generated from `hardware/MacBook-Pro-M5-Max-128GB-Z1MZ0002NLL_A/results.jsonl` — 4798 rows, sha256 d52a1d512b2b.*

#### Every stack measured under OpenCode

**The timing columns count only trials that passed.** A trial that dies early is quick, so counting failures would reward a stack for failing fast and lift it up a table sorted by median. Read the `passed` column first.

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| qwen38fnsushi4 | 132/135 | 28s | 155s | 7.2x | 1.9x | 14.4x |
| qwen38fnmlxservenopld | 74/75 | 47s | 1391s | 35.7x | 2.4x | 68.2x |
| qwen38fnmlxserve | 624/630 | 50s | 1377s | 41.6x | 7.8x | 67.5x |
| qwen38fnmlxserve-git | 74/75 | 52s | 402s | 9.7x | 1.8x | 18.5x |
| ornith15 | 60/66 | 61s | 573s | 14.7x | 2.8x | 36.5x |
| qwen38fnds4kimat | 586/586 | 91s | 775s | 13.9x | 3.2x | 27.0x |
| qwen38fnds4main | 222/225 | 102s | 329s | 9.8x | 2.6x | 9.8x |
| Qwen3.8-Flash-Next Q3 - llama.cpp | 180/180 | 108s | 361s | 4.1x | 2.8x | 9.5x |
| DeepSeek-V4-Flash - ds4 (Anthropic wire) | 18/18 | 110s | 221s | 2.6x | 1.3x | 4.3x |
| qwen38fnq3reap | 21/21 | 110s | 261s | 1.8x | 1.6x | 6.8x |
| qwen38fniq4 | 45/45 | 111s | 310s | 2.5x | 1.5x | 6.2x |
| DeepSeek-V4-Flash - ds4 | 30/30 | 115s | 230s | 1.8x | 1.3x | 4.3x |
| Qwen3.8-Flash-Next Q3 - LM Studio | 21/21 | 122s | 261s | 1.9x | 1.5x | 4.2x |
| qwen38fnds4shim | 387/427 | 123s | 792s | 14.3x | 5.2x | 25.5x |
| qwen38fnds4greedy | 64/70 | 142s | 806s | 6.6x | 2.1x | 18.2x |
| qwen38fnds4q4exp | 151/151 | 149s | 572s | 4.0x | 2.2x | 11.7x |
| qwen38fnds4q4exppr5 | 44/45 | 149s | 367s | 1.8x | 1.4x | 7.4x |
| gemma426 | 11/11 | 150s | 160s | 1.6x | 1.4x | 1.7x |
| qwen36 | 11/12 | 159s | 352s | 3.6x | 2.4x | 3.6x |
| qwen38fnds4mtpauto | 60/60 | 168s | 310s | 1.9x | 1.3x | 3.3x |
| qwen38fnds4mtp7shim | 72/127 | 177s | 638s | 3.4x | 2.1x | 11.4x |
| qwen38fnds4mtp7greedy | 72/90 | 194s | 1003s | 3.6x | 2.0x | 21.3x |
| qwen | 56/57 | 240s | 479s | 4.3x | 1.8x | 10.6x |
| Qwen3.6-27B-coding - Ollama | 79/84 | 269s | 1371s | 14.3x | 3.4x | 24.6x |
| bonsai2mlxserve | 27/44 | 326s | 1718s | 8.6x | 5.3x | 38.5x |
| GLM-5.3-Flash - ds4 | 22/24 | 369s | 1227s | 10.1x | 1.9x | 18.0x |
| gemma4 | 12/12 | 383s | 1316s | 4.1x | 2.8x | 4.8x |

**Rows here were not all taken under one client.** qwen38fnq3reap under 1.18.26; qwen38fnds4kimat, qwen38fnds4mtp7shim, qwen38fnds4shim under 1.18.27; qwen38fnds4greedy, qwen38fnds4kimat, qwen38fnds4mtp7greedy, qwen38fnds4mtp7shim, qwen38fnds4shim, qwen38fnmlxserve, qwen38fnmlxserve-git, Qwen3.8-Flash-Next Q3 - llama.cpp under 1.18.29; qwen38fnds4greedy, qwen38fnds4kimat, qwen38fnds4mtp7greedy, qwen38fnds4mtpauto, qwen38fnds4q4exp, qwen38fnds4q4exppr5, qwen38fnds4shim, qwen38fniq4, qwen38fnmlxserve, qwen38fnmlxservenopld under 1.18.30; bonsai2mlxserve, ornith15, qwen38fnds4kimat, qwen38fnds4main, qwen38fnmlxserve, Qwen3.8-Flash-Next Q3 - llama.cpp under 1.18.31; qwen, Qwen3.6-27B-coding - Ollama, qwen38fnmlxserve, qwen38fnsushi4 under 1.18.32; qwen38fnds4main, qwen38fnmlxserve, Qwen3.8-Flash-Next Q3 - llama.cpp under 1.18.33; the rest under 1.18.25. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: ornith15 (1.18.25, 1.18.31); qwen (1.18.25, 1.18.32); Qwen3.6-27B-coding - Ollama (1.18.25, 1.18.32); qwen38fnds4greedy (1.18.29, 1.18.30); qwen38fnds4kimat (1.18.27, 1.18.29, 1.18.30, 1.18.31); qwen38fnds4main (1.18.31, 1.18.33); qwen38fnds4mtp7greedy (1.18.29, 1.18.30); qwen38fnds4mtp7shim (1.18.27, 1.18.29); qwen38fnds4shim (1.18.27, 1.18.29, 1.18.30); qwen38fnmlxserve (1.18.29, 1.18.30, 1.18.31, 1.18.32, 1.18.33); Qwen3.8-Flash-Next Q3 - llama.cpp (1.18.25, 1.18.29, 1.18.31, 1.18.33).

**The `bonsai2mlxserve`, `qwen38fnmlxserve`, `qwen38fnmlxserve-git`, `qwen38fnmlxservenopld` rows are PLD-on.** mlx-serve turns on Prompt Lookup Decoding by default, and every mlx-serve row here was taken with it on. The `qwen38fnmlxserve`, `qwen38fnmlxserve-git`, `qwen38fnmlxservenopld` pack ships no MTP head or drafter, so PLD is its only draft source ([#262](https://github.com/evanwtf/local-llm/issues/262)). For `bonsai2mlxserve`, mlx-serve also grafts an MTP head (depth 2, from ddalcu/Qwen3.8-27B-MLX-Serve-4bit; [#479](https://github.com/evanwtf/local-llm/issues/479)). That is the engine's own default — "what you get when you install it," which is what this project measures — but the speculation was never recorded, so these rows are not a no-speculation baseline against the ds4 arms whose MTP state we set explicitly.

Excision tasks only; `script-*` excluded because they are a different class.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Replay tasks: rebuild a real commit from its tests (#714)

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| qwen38fnsushi4 | 36/41 | 213s | 1460s | 8.7x | 3.4x | 61.9x |
| qwen38fnmlxserve | 36/41 | 288s | 1726s | 5.8x | 3.4x | 32.1x |

Seven commits from gmail-archive's history, 60-600 changed lines each. The target repo is public, so a pass may be partly recall; see each row's `replay` record.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Harder replay tasks: held-out tests and commit spans (#726)

| stack | passed | hidden passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|---|
| qwen38fnsushi4 | 26/42 | 3/42 | 552s | 1597s | 7.2x | 2.8x | 12.8x |
| qwen38fnmlxserve | 25/41 | 2/41 | 590s | 1594s | 4.4x | 2.0x | 7.3x |

`passed` is the tests the agent could see. **`hidden passed` is tests it never saw**, run only by the oracle, over the trials whose task holds tests out; a dash means none did. Kept apart from the table above so its seven tasks stay comparable.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### Same weights, two engines

| task | what it asks for | llama.cpp | LM Studio |
|---|---|---|---|
| [`mbox-scan`](../benchmarks/agent/PROMPTS.md#mbox-scan) | implement `scan`, which walks an mbox file | 105s | 140s |
| [`mbox-strip-envelope`](../benchmarks/agent/PROMPTS.md#mbox-strip-envelope) | implement `strip_envelope` in an mbox parser | 54s | 94s |
| [`parser-date`](../benchmarks/agent/PROMPTS.md#parser-date) | implement `_date`, an email date parser | 198s | 238s |
| [`parser-mbox-quoting`](../benchmarks/agent/PROMPTS.md#parser-mbox-quoting) | implement `unquote_mbox`, round-tripping with `requote_mbox` | 87s | 93s |
| [`script-reverse`](../benchmarks/agent/PROMPTS.md#script-reverse) | write `reverse.py` from nothing: read argv, print reversed | 43s | 57s |
| [`script-transform`](../benchmarks/agent/PROMPTS.md#script-transform) | write `transform.py`: `--input` plus three composable flags | 51s | 70s |
| [`storage-blob-put`](../benchmarks/agent/PROMPTS.md#storage-blob-put) | implement `BlobStore.put` | 99s | 124s |

#### How fast each stack actually serves tokens

| stack | seconds per 1k output tokens |
|---|---|
| ornith15 | 19s |
| gemma426 | 21s |
| qwen38fnsushi4 | 26s |
| qwen | 30s |
| qwen38fnds4kimat | 33s |
| qwen38fnds4main | 35s |
| qwen38fnq3reap | 38s |
| qwen38fnmlxservenopld | 39s |
| qwen38fnmlxserve-git | 39s |
| qwen38fnmlxserve | 40s |
| Qwen3.8-Flash-Next Q3 - llama.cpp | 43s |
| qwen38fniq4 | 44s |
| qwen36 | 50s |
| qwen38fnds4q4exppr5 | 51s |
| qwen38fnds4q4exp | 53s |
| DeepSeek-V4-Flash - ds4 (Anthropic wire) | 54s |
| GLM-5.3-Flash - ds4 | 55s |
| qwen38fnds4mtpauto | 60s |
| qwen38fnds4shim | 65s |
| DeepSeek-V4-Flash - ds4 | 71s |
| qwen38fnds4greedy | 77s |
| bonsai2mlxserve | 79s |
| gemma4 | 84s |
| qwen38fnds4mtp7shim | 84s |
| qwen38fnds4mtp7greedy | 90s |
| Qwen3.6-27B-coding - Ollama | 104s |
| Qwen3.8-Flash-Next Q3 - LM Studio | 115s |

**Rows here were not all taken under one client.** qwen38fnq3reap under 1.18.26; qwen38fnds4kimat, qwen38fnds4mtp7shim, qwen38fnds4shim under 1.18.27; qwen38fnds4greedy, qwen38fnds4kimat, qwen38fnds4mtp7greedy, qwen38fnds4mtp7shim, qwen38fnds4shim, qwen38fnmlxserve, qwen38fnmlxserve-git, Qwen3.8-Flash-Next Q3 - llama.cpp under 1.18.29; qwen38fnds4greedy, qwen38fnds4kimat, qwen38fnds4mtp7greedy, qwen38fnds4mtpauto, qwen38fnds4q4exp, qwen38fnds4q4exppr5, qwen38fnds4shim, qwen38fniq4, qwen38fnmlxserve, qwen38fnmlxservenopld under 1.18.30; bonsai2mlxserve, ornith15, qwen38fnds4kimat, qwen38fnds4main, qwen38fnmlxserve, Qwen3.8-Flash-Next Q3 - llama.cpp under 1.18.31; qwen, Qwen3.6-27B-coding - Ollama, qwen38fnmlxserve, qwen38fnsushi4 under 1.18.32; qwen38fnds4main, qwen38fnmlxserve, Qwen3.8-Flash-Next Q3 - llama.cpp under 1.18.33; the rest under 1.18.25. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: ornith15 (1.18.25, 1.18.31); qwen (1.18.25, 1.18.32); Qwen3.6-27B-coding - Ollama (1.18.25, 1.18.32); qwen38fnds4greedy (1.18.29, 1.18.30); qwen38fnds4kimat (1.18.27, 1.18.29, 1.18.30, 1.18.31); qwen38fnds4main (1.18.31, 1.18.33); qwen38fnds4mtp7greedy (1.18.29, 1.18.30); qwen38fnds4mtp7shim (1.18.27, 1.18.29); qwen38fnds4shim (1.18.27, 1.18.29, 1.18.30); qwen38fnmlxserve (1.18.29, 1.18.30, 1.18.31, 1.18.32, 1.18.33); Qwen3.8-Flash-Next Q3 - llama.cpp (1.18.25, 1.18.29, 1.18.31, 1.18.33).

### Ryzen9-7900X-32GB-RTX3080Ti-12GB

*Generated from `hardware/Ryzen9-7900X-32GB-RTX3080Ti-12GB/results.jsonl` — 505 rows, sha256 d06813b28568.*

#### Every stack measured under OpenCode

**The timing columns count only trials that passed.** A trial that dies early is quick, so counting failures would reward a stack for failing fast and lift it up a table sorted by median. Read the `passed` column first.

| stack | passed | median | worst | spread (worst task) | spread (typical task) | range (all tasks) |
|---|---|---|---|---|---|---|
| dtgemma4e4b | 14/42 | 26s | 32s | 1.7x | 1.7x | 1.7x |
| dtqwen359b | 21/42 | 85s | 156s | 2.4x | 1.4x | 2.7x |
| dtternarybonsai27b | 33/41 | 86s | 422s | 13.4x | 8.6x | 13.4x |
| dtornith159b | 49/67 | 93s | 534s | 16.2x | 1.9x | 16.2x |
| dtbonsai27bllamacpp | 26/38 | 117s | 335s | 6.0x | 4.6x | 6.0x |
| dtqwen359bq8 | 20/41 | 120s | 157s | 1.8x | 1.4x | 1.8x |
| dtbonsai27b | 18/38 | 132s | 132s | — | — | 1.0x |
| dtsparkx254b | 21/54 | 173s | 207s | 1.1x | 1.1x | 1.3x |
| dtgemma412b | 9/42 | 209s | 209s | — | — | 1.0x |
| dtternarybonsai227b | 14/30 | 273s | 711s | 3.5x | 2.5x | 15.7x |
| dtternarybonsai2ptq127b | 17/30 | 353s | 1036s | 11.7x | 3.2x | 11.7x |
| dtmistralnemo | 0/12 | — | — | — | — | — |

**Rows here were not all taken under one client.** dtbonsai27b, dtbonsai27bllamacpp, dtsparkx254b, dtternarybonsai27b under 1.18.27; dtbonsai27b, dtgemma412b, dtgemma4e4b, dtmistralnemo, dtornith159b, dtqwen359b, dtqwen359bq8 under unrecorded; the rest under 1.18.31. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: dtbonsai27b (1.18.27, unrecorded); dtgemma412b (1.18.31, unrecorded); dtgemma4e4b (1.18.31, unrecorded); dtornith159b (1.18.31, unrecorded); dtqwen359b (1.18.31, unrecorded); dtqwen359bq8 (1.18.31, unrecorded); dtsparkx254b (1.18.27, 1.18.31).

Excision tasks only; `script-*` excluded because they are a different class.

**spread (worst task)** is the slowest pass of one task over its fastest pass, for the task where that ratio is largest: how bad one task can get. **spread (typical task)** is the median of the same per-task ratios: how consistent the stack usually is. Both need a task with two passes, or show a dash. **range (all tasks)** is the slowest pass of any task over the fastest pass of any task: how different the tasks are. It is mostly task mix, not consistency.

#### How fast each stack actually serves tokens

| stack | seconds per 1k output tokens |
|---|---|
| dtgemma4e4b | 10s |
| dtornith159b | 11s |
| dtsparkx254b | 16s |
| dtgemma412b | 18s |
| dtternarybonsai227b | 19s |
| dtbonsai27bllamacpp | 24s |
| dtternarybonsai2ptq127b | 25s |
| dtternarybonsai27b | 35s |
| dtmistralnemo | 36s |
| dtqwen359b | 40s |
| dtbonsai27b | 42s |
| dtqwen359bq8 | 63s |

**Rows here were not all taken under one client.** dtbonsai27b, dtbonsai27bllamacpp, dtsparkx254b, dtternarybonsai27b under 1.18.27; dtbonsai27b, dtgemma412b, dtgemma4e4b, dtmistralnemo, dtornith159b, dtqwen359b, dtqwen359bq8 under unrecorded; the rest under 1.18.31. A comparison across that split also compares the client ([#137](https://github.com/evanwtf/local-llm/issues/137)). No (backend, task) cell here holds both versions, so the client's own effect is unmeasured on this machine — there is nothing to correct for, only a boundary to name. Measured under more than one: dtbonsai27b (1.18.27, unrecorded); dtgemma412b (1.18.31, unrecorded); dtgemma4e4b (1.18.31, unrecorded); dtornith159b (1.18.31, unrecorded); dtqwen359b (1.18.31, unrecorded); dtqwen359bq8 (1.18.31, unrecorded); dtsparkx254b (1.18.27, 1.18.31).

<!-- END GENERATED -->

**One batch above is unbalanced, and the table does not say so.** The rows
tagged `greedy-mtp-ab-py` were taken while the Python port of the driver was
being validated, and the run was stopped before the control arm finished:
**15 trials on `qwen38fnds4mtp7greedy` against 10 valid on
`qwen38fnds4greedy`** (13 taken, 3 excluded -- they were written against a
server the driver had already stopped,
[#268](https://github.com/evanwtf/local-llm/issues/268)). Every surviving row
is a real trial and belongs in the per-backend totals, which is why they are
here. But those two backends are the two arms of an A/B, they sit next to each
other in a table sorted by median, and **their gap in this table is not that
A/B's result** -- the arms have different n and the treatment arm alone
carries a full sweep. Read the effect from `greedy-mtp-ab-paired`, which ran
30 against 30.


**Three conditions apply to the `qwen38fnds4*` rows, and a reproduction that
misses them will not get these numbers.** They are set out at the end of this
file rather than here because they are long, but they are not footnotes — each
one changes what you would have to build to see the same result:

* [The shim's scaffolding strip is load-bearing](#the-shims-scaffolding-strip-is-load-bearing-not-tidying)
  — worth **23 points of pass rate** where it has been measured. Proxy the shim
  without it and trials end with no tool call and no code, which reads as the
  model failing rather than the plumbing.
* [Five rows cannot be reproduced from upstream sources](#five-rows-here-cannot-be-reproduced-from-upstream-sources)
  — they need a PLE sidecar that exists only on ivanfioravanti's forks.
  `antirez/ds4` main will not load these weights at all.
* [The build behind `qwen38fnds4shim` has been withdrawn](#the-ds4-shim-rows-were-measured-on-a-build-its-author-has-withdrawn)
  — the Q4_0 file it measured is no longer offered on Hugging Face.

**Reading the spread columns.** *Spread (worst task)* is the slowest passing
run divided by the fastest passing run of the same task, taken on the stack's
least consistent task. *Spread (typical task)* is the median of those per-task
ratios. *Range (all tasks)* compares different tasks, so it mostly shows how
varied the task set is. A worst-task spread near 4x is ordinary: these models
sample at temperature and sometimes write four times as much code for the same
problem. GLM-5.3 on ds4 is different in kind: on `mbox-strip-envelope` it
passed in **68 seconds once and 687 seconds another time** (10.1x), though its
typical task is steady at 1.9x.

*Correction (2026-10-05):* an earlier version said GLM-5.3 took 99 s and
1,227 s on one task and passed both times. The 99 s run failed. The 12x and
18x it quoted were all-task ranges, not same-task spreads.

**That variance is the agent, not the machine.** We checked. Across 113 trials,
wall time correlates with output tokens at **0.97** and with turns taken at
0.77, while seconds-per-turn — the part the hardware controls — varies only
1.18x. A slow run is one where the agent wrote more and took more turns, not one
where the computer was busy.

**Which is why GLM-5.3-Flash is not in the top three.** It serves tokens faster
than almost anything here (47s per 1k) and it passes 16/18. But one of its
tasks ran ten times slower on one pass than on another, so a task that usually
takes about a minute can occasionally take more than ten.

---

## How much should you trust this?

**The pass rates are strong; the speed rankings are weaker than they look.**

- Three trials pins a task's median to about **±28%**, so two stacks need to
  differ by roughly 56% before the difference is real. Qwen3.8-Flash-Next
  (90s) and DeepSeek-V4-Flash (115s) are **not** reliably distinguishable.
  Qwen3.6-27B-coding (167s) is.
- A perfect run of 21/21 supports "above 85%" at 95% confidence, not "100%".
  Nothing here has run the ~35 consecutive trials a >90% claim needs.
- Every stack was measured on **one machine**, on **one repository**, on six
  tasks. Your code is not our code.

**What we are confident about**: all three stacks work, none of them is a trap,
and **the client you drive them with matters more than the model you pick** —
see below.

## The client matters more than the model

Three clients, same server, same model, same session, same task, interleaved so
none of them got a warmer server. `script-transform` on Qwen3.8-Flash-Next Q3:

| client | median | slowest run | prompt sent | turns |
|---|---|---|---|---|
| **Aider** | **11.1s** | 11.9s | **737 tokens** | 1 |
| **OpenCode** | 39.5s | 55.3s | 11,721 tokens | 5 |
| **Claude Code** | 189.6s | 339.4s | **85,413 tokens** | 3 |

Aider used **6%** of Claude Code's time. All nine runs produced correct output.

**The cause is how much prompt the client sends.** This task starts in an empty
directory and writes one file — there is no repository to read. Claude Code
still sends 85,000 tokens of its own scaffolding, and the server prefills that
on every turn. Output volume does not explain the gap: Claude Code wrote 1,524
tokens against Aider's 395, under four times as many, for seventeen times the
clock.

This is why the gap grows with model size. Prefill cost scales with the model,
so an oversized prompt is nearly free on a 31 GB model and expensive on a 90 GB
one.

### So should you use Aider?

**For a self-contained script, yes — it is dramatically cheaper.** For changing
code inside an existing repository, no:

| client | one-file script tasks | tasks inside a repository |
|---|---|---|
| OpenCode | 15/15 | **91/93** |
| Aider | 15/15 | **22/34** |

Aider's speed comes partly from doing less — one turn, no exploration. That is
exactly right for "write me this script" and not enough for "find where this
behavior lives and change it". **The recommendation stays OpenCode**, with
Aider worth reaching for on small self-contained jobs.

**Claude Code is the reference point, not a recommendation here.** It is
proprietary, so it cannot be part of a fallback that survives a vendor, and on
these measurements it is both the slowest and the least consistent (152.5s,
339.4s, 189.6s on the same task).

## Reproducing this

```sh
git clone https://github.com/evanwtf/local-llm && cd local-llm
uv sync
uv run python benchmarks/agent/preflight.py        # checks servers, versions, config
uv run python benchmarks/agent/run.py --client opencode --backend qwen38fnq3 --trials 3
```

The tables above are generated from `benchmarks/agent/results.jsonl` by
`gen_tables.py` and spliced in by `splice_tables.py` — they are never typed by
hand, and a test fails if this file drifts from the data.

### The ds4 shim rows were measured on a build its author has withdrawn

`qwen38fnds4shim`'s 135 trials ran against
`Qwen3.8-Flash-Next-Q40RoutedExperts-…gguf` — **Q4_0 routed experts**. On
2026-09-04 that file was replaced on Hugging Face by a Q4_K imatrix build, its
author describing the Q4_0 one as *"faster, less accurate"*. The file we
measured is no longer offered.

Measured against it, four runs
([#138](https://github.com/evanwtf/local-llm/issues/138)): the replacement is
**+9.5% decode and −24.5% prefill**, and both builds answer 6/6 on a
six-question `ds4-eval` gate. That gate ranks nothing — it says neither is
broken — so **the accuracy claim that motivated the change is still
unmeasured here.**

Two cautions on those figures. Neither engine loads the other's weights, so
the quant and the engine move together and neither can be credited alone. And
prefill is prompt-dependent ([#140](https://github.com/evanwtf/local-llm/issues/140));
that −24.5% is one prompt at 1298 KiB and must not be pooled with a figure
taken on another.

Nothing here changes the recommendation — the llama.cpp stack is still the one
to install — but a reader reproducing our ds4 numbers should know they are
pinned to a file the upstream author has moved on from.

### Five rows here cannot be reproduced from upstream sources

The `qwen38fnds4shim`, `qwen38fnds4kimat`, `qwen38fnds4mtp7shim`, `qwen38fnds4q4exp` and `qwen38fnds4mtpauto` rows all
need **PLE sidecar support**, and that exists only on ivanfioravanti's forks:
[`ivanfioravanti/ds4-metal`](https://github.com/ivanfioravanti/ds4-metal) and
[`ivanfioravanti/ds4`](https://github.com/ivanfioravanti/ds4) branch
`qwen3.8-flash-next`. `antirez/ds4` main has no `ple_path` anywhere, so a
build from upstream **will not load these weights at all** — it fails with
`required tensor is missing: per_layer_token_embd.weight`.

`qwen38fnds4main` is the exception: upstream ds4 main with upstream's own
`qwen38-q4k` GGUF, which carries its n-grams inside, so it takes no `--ple` and
reproduces from upstream sources alone (#158).

Two consequences worth stating plainly rather than discovering:

* Cloning upstream `ds4` and following this file will not reproduce those
  rows. Clone the fork named above.
* Those rows depend on one person's branches staying available. That is a real
  durability risk for a recommendation, tracked as
  [#141](https://github.com/evanwtf/local-llm/issues/141), and it is a reason
  to prefer the llama.cpp stack when either would do.

The `--ple` flag is also undocumented — it is absent from `ds4-bench --help`
and present in the parser. Passing no sidecar produces the same missing-tensor
error as an upstream build, which reads exactly like the model being
unsupported. It is not.

### The shim's scaffolding strip is load-bearing, not tidying

**All six** `qwen38fnds4*` rows — `qwen38fnds4shim`, `qwen38fnds4kimat`,
`qwen38fnds4mtp7shim`, `qwen38fnds4q4exp`, `qwen38fnds4mtpauto` and `qwen38fnds4main` — run behind `ds4_qwen_tool_shim.py`, which removes the
bare `<tool_call>` tags from the content it hands back after it has recovered a
tool call. That looked like hygiene when it shipped. It is worth **23 points of
pass rate**, measured 2026-09-06 as an A/B over 8 runs of 15 tasks with the arm
alternating A B B A and the server restarted before each run:

| shim | passed | trials with no solution |
|---|---|---|
| strip on (shipped) | **53/60, 88%** | 7 |
| strip off (`SHIM_NO_STRIP=1`) | **39/60, 65%** | 21 |

Every strip-on run scored higher than every strip-off run — 15, 12, 14, 12
against 9, 11, 10, 9 — so the gap does not rest on pooling
([#112](https://github.com/evanwtf/local-llm/issues/112)).

**The 23 points were measured on `qwen38fnds4shim` only** — all 120 A/B rows
carry that backend. The other two run behind the same shim and so carry the
same dependency, but neither has been measured with the strip off, and the size
of the effect there is unknown. `qwen38fnds4kimat` is the point that matters:
it is the strongest of the three (90/90, 97s) and therefore the one a reader is
most likely to reproduce.

**A reproduction that proxies this shim without the strip will not get these
numbers**, and the failure will look like the model rather than the plumbing:
the trial ends with no tool call and no code, not with wrong code. What the
experiment does not establish is *why* — whether the echoed tags poison the
model's context or break the client's own handling of the message.
