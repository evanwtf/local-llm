# Approved sources

**An approval covers one artifact at one revision.** It does not cover the
account, the organization, another quant, another fork, or a later revision,
unless the row says "future commits". Ask before you download anything that no
row covers.

The project runs weights, recipes, engines and container images only from
known-good sources. A source outside that set needs the operator's approval
first ([`CONVENTIONS.md`](../CONVENTIONS.md), opener §2). This file lists the
approvals, one row per artifact. The issue holds the full record.

## Rules

- **A renamed repository keeps its approval only at the same revision.** A
  rewritten history (a squash or force-push upstream) deletes the revision;
  the new revision needs a new approval (#1624).
- **Build approved recipes' images locally.** Never pull the recipe author's
  prebuilt image unless the row names it.
- **Fine without asking:** the Ollama official library, `unsloth/*` GGUFs
  already in the corpus, and the project's own `ds4` downloader. Nothing
  else: `nvidia/*` weights got explicit approvals (#1220, #1231, #1207,
  #383). Whether first-party organization weights are pre-approved is an open
  question for the operator.
- **Ask first:** any Hugging Face account not in this file, any third-party
  container image, and any recipe that wants `--trust-remote-code` or host
  networking. A hash in a manifest is not an approval.
- **An approval can carry its own limits** (a disk floor, a size over the
  download cap, one run). The limit holds for that artifact only.
- **Add a row in the same PR that first uses an approval.**

## How this list was built

Each row was read from the issue's body and comments with
`gh issue view N --comments` on 2026-12-07. Agents post as the operator's
account, so the issue usually records the approval in an agent's words
("Approved by the operator, <date>"). A quotation in the "words" column is the
operator's own text as the issue quotes it. "Not found" means the comments
hold no approval: ask before any re-use.

Status: **live** (approved, not yet used up, or the approval covers future
commits), **used** (it ran; a new run of the same revision needs no new
approval), **screened out** (it ran and the #762 screen cut it), **deleted**
(weights removed from the nodes), **revision gone** (upstream removed the
approved revision), **paused** or **not approved**.

## DGX cluster

| issue | artifact @ revision | approved for | operator's words, date | status |
|---|---|---|---|---|
| #331 | `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (byte-identical to `Mia-AiLab/...` @`925d7be6`) | one-Spark vLLM row | not found; the issue calls it "the approved source", 2026-09-14 | used (one-Spark testing stopped 2026-10-23) |
| #648, #650 | `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` (mirror of `brandonmusic/GLM-5.3-Flash-tr3-4bpw`) | the GLM two-node arm | "Operator source ruling, 2026-09-22": approved | used; the repo left the Hub (#937) |
| #648, #650 | `incoai/GLM-5.3-Flash-DFlash2` @`7d74cdd` | drafter only; not the `incoai` org (#531) | "try the incoai one too", 2026-09-22 | used |
| #650 | `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` @`86f746b3` and `ghcr.io/anemll/dspark-vllm-gx10:0.1.1` @`sha256:a8394849` | that recipe's default path only | the operator chose the recipe; the agent took it as approval of that path, 2026-09-22 | used |
| #685 | `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw` @`64ba41b`, plus shards 47-48 of `deepseek-ai/DeepSeek-V4.1-Flash` @`dba1be0` | one arm; 385 GiB, over the download cap for this arm only; `earlyoom` off for that run only | "Operator decision, 2026-09-22: approved", then "approved the full 385 GiB download" | used |
| #798 | TensorFold (`ashhart/TensorFold`) and `Vontra/GLM-5.3-Flash-MLX-4bit-MTP` @`76add2a` | a two-Spark screen; not the `Vontra` namespace | "Operator approved, 2026-09-26: screen TensorFold for GLM-5.3-Flash on the two-Spark cluster" | used (context ceiling at v0.3.5) |
| #806 | recipe `myllmbox/qwen38-flash-next-cluster-recipe` @`4e4747b`, `myllmbox/Qwen3.8-Flash-Next-hibrid48` @`e316057ddc`, image `myllmbox/qwen38-flash-next-cluster-vllm:v6` (digest `861ac752`) | the recipe, hibrid48 weights and image; the recipe's INT4-AutoRound default is **not** approved (#977) | "the myllmbox recipe, hibrid48 weights and image (operator, 2026-09-29, #806)", as #977's body records it | screened out on time (replay 21/21, hard set 20/21) |
| #840 | recipe `jayleaton/glm53-tensorfold-spark` @`e9c8cbb` and `neko-legends/GLM-5.3-Flash-Uncensored-EXL3` @`07135ec` | the recipe and the abliterated weights | "Approval: operator, 2026-09-29, for the recipe and the weights" | used |
| #892 | recipe `MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold` from `ed026ef`, weights @`9eaebb7` | **future commits** (extended 2026-10-01); image always built locally, never MiaAI's ghcr image | "Approved by the operator, 2026-10-01", then "Approval extended by the operator, 2026-10-01: this recipe's later commits are approved too" | live (recipe) |
| #896 | `kindlingai/glm-5.3-flash-gx10` recipe, `nvidia/GLM-5.3-Flash-NVFP4`, and its vLLM nightly image | TP=2 on both Sparks | "Approved by the operator, 2026-10-01T23:15-0400" | screened out |
| #897 | MiaAI-Lab's two-Spark Qwen3.8-Flash-Next TensorFold recipe and the weights it pins | once published; image built locally | "Approved by the operator, 2026-10-01T23:15-0400 ... once the recipe is published" | never published; closed 2026-10-22 (no new single-Spark candidates) |
| #912 | `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` @`76c0b517` (recipe v1.7 pins `078455ff`) | A/B against the pick | "Approval (Evan, 2026-10-05 about 06:31 EDT, in the DGX operator session): approved both" | used (124/126, #970) |
| #940 | `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold-Ablit` @`57edefd2` | download; a gated repo | "download is approved", 2026-10-05 about 07:10 EDT | screened out ("Ablit has a coding cost") |
| #999 | `Enntity/sparkglm` recipe and the `Enntity/atlas` fork @`7838b34c` | build from source; never `ghcr.io/enntity/atlas-sparkglm` | "Approved by the operator, 2026-10-08 about 07:00 EDT" | used |
| #919 | recipe `jayleaton/deepseek-v41-tensorfold-spark` @`199ea20` and jayleaton's 2.8 bpw quant | that recipe and quant only; not the dealignai pack | "Operator approval, 2026-10-12: ... approved" | used (41 of 42) |
| #1101 | `unsloth/Qwen3.8-Flash-Next-GGUF` shared MTP GGUF and Unsloth's llama.cpp branch | one A/B arm against the S3 row, early stop on | "Approved by the operator, 2026-10-15T05:45 EDT" | used; shelved 2026-10-23 |
| #1105 | Magnitude engine (`magnitudedev/magnitude`) and the Hugging Face weights its catalog pulls | install on the worker; screen on one Spark | "Operator approval, 2026-10-16T00:10 EDT: the engine and the HF weights its catalog pulls" (comment of 2026-10-16T04:23Z) | live, not run on two Sparks (open, P3; one-Spark testing stopped 2026-10-23) |
| #1108 | image `eugr/spark-vllm-b12x`; `nvidia/Qwen3.8-Flash-Next-FP4-Local` @`b9ce18a688` | one-Spark screen on the worker | "Try the worker", 2026-10-17 about 00:05 EDT | used; shelved 2026-10-23 |
| #1128 | `eugr/spark-vllm-b12x` and recipe `eugr/spark-vllm-docker` (`recipes/glm-5.3-flash.yaml`) for `nvidia/GLM-5.3-Flash-FP4-Local` @`76348ddb2b` | two Sparks; record the image digest and recipe commit at launch | "Approved by the operator, 2026-10-17 about 00:05 EDT" | screened out |
| #1111 | `MultiverseComputingCAI/Comet_60B_A12B_NVFP4` @`16aaedf9ec` | one-Spark screen; not other Multiverse models | "Operator approval, 2026-10-16T06:05 EDT: the third-party weights at `16aaedf9ec`" (comment of 2026-10-16T10:23Z) | used; shelved 2026-10-23 |
| #1127 | recipe `MiaAI-Lab/Nemotron-3.5-Bolt-TensorFold-DGX-Spark` @`6f61d7727a` and `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` @`c6cc2e8ffa` | TensorFold built locally from the recipe's pin | "Approved by the operator, 2026-10-17 about 00:05 EDT" | closed 2026-10-22 (no new single-Spark candidates) |
| #1142 | recipe `jayleaton/deepseek-v41-tensorfold-spark` at main (PR #41 and later); `jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw` @`9e7c02ec06` | the jayleaton quant replaced LibertAI's 2.9 bpw build the same day; not dealignai builds | "Approved by the operator, 2026-10-18 at about 07:05 EDT"; "Weights changed by the operator, 2026-10-18 at about 09:10 EDT" | used |
| #1142 | `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` @`c178a01284` | replaced before download, 2026-10-18 | approved 07:05, replaced 09:10 EDT, 2026-10-18 | not used |
| #1143 | recipe `MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold` @`06df57f8a7` | built locally (`PULL=0`) | "Approved by the operator, 2026-10-18 at about 07:05 EDT" | used; closed 2026-10-22 |
| #1160 | `0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw` @`e34ef55bda`, `sudoingX/dgx-spark-deepseek-v41` @`cc59c360`, and the sybil-solutions recipe | image built locally; never the sybil ghcr image | "Approved by the operator, 2026-10-18 20:40 EDT" | used (the cluster pick) |
| #1168 | recipe `MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks` and `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` @`2004dfdbfd` | recipe **future commits**; image built locally | "Approved by the operator, 2026-10-19 07:10 EDT: the recipe, including its future commits, and the EAQ-v1 weights" | used |
| #1168 | `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1.1-2.9-bpw` @`aee640e2af` | that revision | "EAQ v1.1 approved by Evan, 2026-10-27" | screened out (2026-11-21) |
| #930 | `bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10` @`503b64e66d`, `bertholomus/TensorFold` `deepseek-v41-zig-tp2` @`a57deb9d47`, `bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw` @`b8054f701a` | those revisions | "Approved by Evan, 2026-10-27" ("Yes" to a two-Spark screen) | used (three runs, PR #1290) |
| #1207 | `nvidia/GLM-5.3-Flash-FP4-Local` @`5b865baa418c` for NVIDIA Flare `5f37bd1` | both nodes | "Operator decision, 2026-10-22: download ..." | closed 2026-10-22 (Flare failed two-Spark GLM) |
| #1208 | `vcruz305/DSV4.1-Flash-1017-SAGE-EXL3-1.62bpw` @`c852150e06`; recipe `vcruz305/DSV4.1-Flash-1017-EXL3-Spark-recipe` from `63220db` | single-Spark screen; 304.2 GiB over the cap for this artifact only; recipe **future commits**; base image built locally | "approved"; "Weight is authorized."; 2026-10-22 | stopped by the operator, 2026-10-22 (too slow) |
| #1220 | `nvidia/Qwen3.8-27B-NVFP4` @`482ca0f383` | the run and the checkpoint | "Operator approval, 2026-10-22: the run is approved, and so is the checkpoint" | used |
| #1231 | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` @`da5b2650a8` | two Sparks | "Yes to both", 2026-10-24 | used |
| #1032 | `ajensenwaud/MiMo-V2.6-Flash-RL-exl3-3.0bpw` @`139d9a4e1e` and recipe `ajensenwaud/MiMo-V2.6-2x-DGX-Spark-TensorFold` @`a6292a2f92` | two Sparks | "Yes to both", 2026-10-24 | screened out (stopped on time) |
| #1245 | `jayleaton/MiniMax-M3.1-Flash-EXL3-3.55bpw-mm31` @`4576da0c1d` and recipe `jayleaton/minimax-m31-tensorfold-spark` @`7ff046b84c` | a screen | "Approved by Evan, 2026-10-26 21:01 EDT"; then "Delete - no archive", 2026-10-27 | screened out; deleted |
| #1308 | `bertholomus/Beam-1.0-501B-A23B-EXL3-3bpw-2xGB10` @`fb04dd6990`; recipe `bertholomus/beam-1.0-2x-dgx-spark` (later commits too); drafter `reflection/Beam-1.0-501B-A23B-DFlash2` @`163b276be7` | two Sparks | "Approved by the operator, 2026-10-29 17:46 EDT"; drafter 18:40 EDT | screened out; archived to the NAS and deleted |
| #1309 | `bertholomus/Ling-3.1-flash-1019-EXL3-3.03bpw` @`15d305cc66` and recipe `bertholomus/ling-3.1-tensorfold-tp2-2xgb10` | after #1308, once the recipe fixed the reasoning hang; reasoning off ("Yes, run it", 2026-11-27) | "Approved by the operator, 2026-10-29 17:46 EDT" | used; deleted 2026-11-28 on the operator's approval |
| #1357 | vLLM built from vllm-project/vllm PR #65745 @`d53dfbc2c7` | Ripple-65B Preview, until the PR merges | "add Ripple-65B Preview to the queue and test it as soon as it is available", 2026-11-05 06:14; the build was the operator's choice | used |
| #1358 | recipe `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104` @`94b72f5572` | built locally | the operator sent the recipe link, 2026-11-05 07:2x; the agent took it as the request to test. No "future commits" wording found | used (arms A-C) |
| #383 | `nvidia/GLM-5.3-Flash-NVFP4` @`1d00738646` (re-download) | later revisions need a new approval | "Weights re-download approved by the operator, 2026-11-22 about 11:25 EST" | used; 191 GB on the head |
| #1435 | `Evanguo12/Inkling-2-Small-EXL3-2.55bpw-2Spark` @`0265bcd7`; engine `oracle9i88/inkling2-exl3` branch `spark` @`299eeaf3` | pinned | "Both sources are approved, pinned", 2026-11-20 about 23:58 EST | screened out; archived to the NAS and deleted 2026-11-21 |
| #1412 | `Lightricks/LTX-2.5-Diffusers` @`4791a110`, `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` @`3e187042`, `lightx2v/Wan2.2-Distill-Loras` @`57adea58` | video-gen timing probes | "Operator approval, 2026-11-26: all three step-1 picks are approved as sources" | FastWan and the LoRA used (the video units); LTX: the repo moved to `6c8059af7e`, which needs a new approval |
| #1459 | hiroshiya GLM-5.3-Flash Hyperflare GB10 TP2 package @`0f14c1c5e4` (publisher key on the issue) | two Sparks; the 2026-11-26 sweep approval (below the table) | "The download is now approved" (issue sweep, 2026-11-26); publisher `hiroshiya` and its key approved, 2026-11-27 | screened out (cut at stage 2); 168 GB on the head |
| #1503 | `atakans/Hy4-flash-NVFP4` @`5d9383f300` and vLLM built at PR 68387 (`6ca1feee4`) | two Sparks; the 2026-11-26 sweep approval (below the table) | recorded in the 2026-11-26 issue sweep | screened out (stopped on time at 290.9%); 154 GB on each node |
| #1512 | the GLM-5.3-Flash TFQ checkpoint (was `TensorFold/GLM-5.3-Flash-TFQ3`, then `...-TFQ-Pro`; now HTTP 401) | download once on the head, copy over the fabric, sha256 on both nodes; the 2026-11-26 sweep floor of 300 GB holds for this checkpoint only (below the table); a TFP6 pack also needs a TensorFold release that names it | approved by the operator in chat, 2026-12-02 08:5x EST; recorded in the issue comment of 2026-12-02T13:59Z | **live, waiting**: TensorFold withdrew every TFQ checkpoint on 2026-12-03 |
| #1624 | `TensorFold/Qwen4-35B-A3B-TFQ-4.60` (was `...-TFQ-Ultra-4.50bpw`) @`76b5c11840` | one-GB10 check on TensorFold 1.3.10 | approved by the operator in chat, 2026-12-05 19:34 EST; recorded in the issue comment of 2026-12-06T00:39Z | **revision gone** (squashed 2026-12-05 18:25 EST); replaced by `ecc9af014a` below |
| #1624 | `TensorFold/Qwen4-35B-A3B-TFQ-4.60` @`ecc9af014a` | one-GB10 check on TensorFold 1.4.0 | "approved" in chat, 2026-12-07T17:49-0500; recorded in the issue comment of 2026-12-07T23:02Z | used (passed on GB10 CUDA with `--spill-gib 0 --no-drafts`; 42 GiB on the head) |
| #1685 | `Qwen/Qwen4-35B-A3B-FP8` @`96ea0a8503` (56.07 GiB), drafter `RadixArk/Qwen4-35B-A3B-Dflash2` @`162f0a55c9` (0.74 GiB), and recipe `MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark` @`9d5ad0d914` | single-Spark screen (TensorFold v1.4.0 / MiaAI recipe) and replay+hard follow-up | "do 1 and 2" in chat, 2026-12-08T10:47-0500; replay+hard approved 2026-12-08T17:35-0500 | used (thinking off: standard 30/30, 225.9 s, one run; a "#1 on 1x Spark" claim (#1693) compared it with a September run on OpenCode 1.18.31 with the client on the Spark itself; screened out on replay + hard, 18/28; 56.81 GiB on head) |
| #1687 | `Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw` @`d67aa25095` (191.16 GiB) and recipe `MiaAI-Lab/Inkling-2-Small-DGX-Sparks` @`bea5f8f8e0` | two-Spark screen (`WORKER_WEIGHTS=check`, local copy on both Sparks, no NFS) and replay+hard follow-up | "do 1 and 2" in chat, 2026-12-08T10:47-0500; cleanup + replay+hard approved 2026-12-08T17:35-0500 | used (Rank 5/41 two-Spark keep, 283.9 s; 191.16 GiB on each Spark) |
| #1688 | recipe `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold` @`e4e3193977` and drafter `incoai/Inkling-2-Mini-DFlash2` @`4f9088ea66` (0.92 GiB) | single-Spark Arm 2 screen (reuses existing `thinkingmachines/Inkling-2-Mini` @`ed40e7da62`) | "first do the disk cleanup (8) then work through the whole list" in chat, 2026-12-08T17:35-0500 | used (single-Spark standard 30/30 in 214.8 s, one run; 0.92 GiB drafter on head) |
| #1678 | `Lesilva/quasar` @`70ef02f249` (`v0.19.9-1-g70ef02f`, Apache-2.0) | single-Spark GB10 evaluation (reusing approved local weights) | "first do the disk cleanup (8) then work through the whole list" in chat, 2026-12-08T17:35-0500 | used (screened out on single-Spark standard: 30/30 in 594.9 s vs #1685 TensorFold 225.9 s; `quasar:70ef02f-gb10`) |
| #1721 | Hugging Face weights `ACE-Music/ACE-Music-V1-Flash` @`24af681c6b` (ungated; Hub `license: other`, the "ACE Music v1 Flash Community License": an acceptable-use policy and a USD 500k revenue threshold); only `lm/`, `dit/`, `decoder/`, `drafter/` fetched, 12.71 GiB, sha256 checked against the Hub | a single-Spark text-to-music screen on the head, a use case beyond coding agents; not other revisions or other ACE-Music models | "I want to use this project to test other use cases. Specifically this", in chat to the lead, 2026-12-12, before 14:29-0500; "this" was the post https://x.com/DidoofficialM/status/2131446563113406763. The agent pinned the revisions current that day | used ([`MUSIC-GEN.md`](../hardware/Cortex-X925-128GB-GB10/MUSIC-GEN.md)) |
| #1721 | engine `ACE-Music/ACE-Music-V1-Flash` on GitHub @`bcd16f8446` (= tag `v0.1.1`; the code is Apache-2.0), installed from source with its own lock files | the same screen | the same words and pin | used |
| #1716 | `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` @`f286c77ace` (97 GiB) | the retests of the Neon claims (one Spark) | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1716 | live; for the retests of the Neon claims. Earlier use (2026-12-11/12, PR #1722) had no recorded approval |
| #1718 | `Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw` @`d07468e7a8` (150 GiB) | the retests of the Neon claims (two Sparks) | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1718 | live; for the retests of the Neon claims. Earlier use (2026-12-12, PR #1726) had no recorded approval |
| #1716, #1718 | recipe `MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark` @`ccfc2be6` | the retests of the Neon claims; that commit only. The words name weights; the recipe approval is the lead's reading of "retest them", for these retests only | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1716 and #1718 | live; for the retests of the Neon claims. Earlier use (2026-12-11/12) had no recorded approval, though `tasks.toml` calls the commit "operator-approved" |
| #1716, #1718 | `incoai/GLM-5.3-Flash-DFlash2` @`bf582e4eac` | drafter only; not the `incoai` org (#531) | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1716 and #1718 | live; for the retests of the Neon claims. In use since October 2026 (first ledger row that names it: 2026-10-10) with no recorded approval; only @`7d74cdd` had a row |
| #1711 | `thinkingmachines/Inkling-2-Mini` @`ed40e7da62` | the retests of the Neon claims | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1711 | live; for the retests of the Neon claims. Earlier use (from 2026-11-21) followed #1438: operator, 2026-11-21 about 00:50 EST: "make sure we test both inkling small and mini" |
| #1711 | `nvidia/Qwen3.6-35B-A3B-NVFP4` @`1355db6a` | the retests of the Neon claims (the single-Spark comparator) | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1711 | live; for the retests of the Neon claims. Earlier use (first ledger row that names this revision: 2026-10-20, #1087) had no recorded approval |
| #1711 | image `lmsysorg/sglang:nightly-cu134-20261017-a126e8d` @`sha256:522ef38b7b0ae9d3e23dbe30f83e6607032e270e273826e8e4487d7421530a29` | the retests of the Neon claims (the single-Spark comparator). The words name weights; the image approval is the lead's reading of "retest them", for these retests only | "For any claims neon made that you think should be retested, retest them. Download any weights needed." in chat, 2026-12-12T14:55-0500; recorded in the issue comment on #1711 | used; deleted from the head 2026-12-19 on the operator's approval (#1773). Earlier use (2026-10-20, #1087, #1091) had no recorded approval |
| #1745 | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` @`d6b31baf10` (198.3 GiB) | the 1214 two-Spark arm against the 1017 pick | "approved", in chat, 2026-12-15 about 09:50 EST, answering the heartbeat ask "Approve the 1214 arm: pull f740dc9 + download the Mia-AiLab 1214 EXL3 2.9bpw (198.3 GiB)? Or pin the 1017 recipe at c7f2b85?"; recorded on #1745 | approved; download after the C2 batch (#1718), never during a benchmark |
| #1745 | recipe `MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks` @`f740dc9` (1214 EXL3 mul1 TP2, TensorFold 83b5b7f1 + patches 0001-0074), then `67f7fe4` and **future commits** | the 1214 arm only; the weights stay at the row above | f740dc9: the same words. Later commits: "approved", in chat, 2026-12-15 about 14:15 EST, answering "Approve 67f7fe4 and later commits of this recipe for the 1214 arm?" | approved; at `67f7fe4` on 2026-12-15, at `3f1096c` on 2026-12-16 |
| #1745 | shards 47 and 48 (plus the index and config) of `deepseek-ai/DeepSeek-V4.1-Flash-1214` @`1589ebaa` (203 GB) | the Engram tables for the 1214 two-Spark arm; the 1017 shards do not match it | "download is approved", in chat, 2026-12-16 about 17:05 EST, answering "Do you approve the 203 GB download of Engram shards 47 and 48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214` at revision 1589ebaa?" | approved; download started 2026-12-16 17:08 EST |
| #1773 | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @`10be8b0abc62ea899ac715f7d9ad29517b203604`, drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @`29586efd3008f8df8f0c6fd573ec283e3cd85e43`, and image `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (index @`sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587`, arm64 @`sha256:cb274be032b4430ab38383ef7ae80b16ef3e9db783088dc5e64b0aef79ff6b7c`; SGLang `871b8b40bb`, a pre-merge build of sgl-project/sglang#59492) | the #1773 one-Spark screen | sources: "Approved", in chat, 2026-12-19; the image and anything further for this model: "approved and yes - don't ask me for approval for anything needed to get muse glimmer 1.5 running - it's preapproved.", in chat, 2026-12-19; recorded on #1773 | live |
| #1790 | SmallTide engine `raspy135/SmallTide` release `v0.4.3` (tag commit `49959b5c00`; archive `smalltide-v0.4.3-linux-aarch64-cuda.tar.gz`, sha256 `df511dc0c339b2eed1c0a36e9b21cb97b625947a47bdaa1705b3c89799133602`, read on the head; it matches the digest GitHub reports for the release asset, and the release publishes no checksum file), and `mistralai/NemoChonk-Nano-95B-A7B-Preview` @`8b1fcd46ea` (already on disk; HF `main` is now `001e8a39c5`, which changes only `README.md`) | a single-Spark screen, `mistral5nanomxfp4mtpsmalltidedgx`; another release or revision needs a new approval | "approved", in chat, 2026-12-21T09:05-0500, answering the heartbeat ask "approve SmallTide v0.4.3 (raspy135) to serve the Mistral 5 Nano checkpoint already on the head (#1778, no new download)"; recorded on #1790 | live |

**The 2026-11-26 sweep approval.** On 2026-11-26 the operator approved downloads for that sweep's DGX leads (#1459, #1503, #1505, #1512) down to 300 GB free per node, recorded in an agent's words. Only #1512 is open, so 300 GB holds for its checkpoint only. Every other download keeps both nodes above 600 GB. A download from a "fine without asking" source also needs 1.5 TB free. Free space never replaces a row ([`CONVENTIONS.md`](../CONVENTIONS.md)).

## M5 Max

| issue | artifact @ revision | approved for | operator's words, date | status |
|---|---|---|---|---|
| #479 | `prism-ml/Ternary-Bonsai-2-27B-gguf` and `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit` @`3f926b41` | Bonsai 2 as a model source | "Operator decision, 2026-09-18: `prism-ml` is approved as a model source for Bonsai 2" | used |
| #531 | `incoai/Splash` (Homebrew tap and model packages) | - | "Paused (2026-09-18)": waiting for independent sources | **paused, not approved** |
| #749 | Sushi engine (`beamivalice/sushi`, built from source at a release tag) and `beamster/Qwen3.8-Flash-Next-Sushi-4bpw` | an A/B against mlx-serve; at most once a week (#762) | "approved by the operator 2026-09-25" | used; open |

## Not approved

These were filed as leads and closed without an approval. Ask before any use.

| issue | artifact |
|---|---|
| #897 | `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound` |
| #1142 | `dealignai/*` DeepSeek-V4.1-Flash-1017 builds |
| #1512 | `TensorFold/GLM-5.3-TFQ-4.50`, `TensorFold/GLM-5.3-TFQ-Ultra-4.50bpw` (full GLM-5.3, 408.31 GiB, does not fit two GB10s), `TensorFold/Qwen4-35B-A3B-TFQ-3.55`, the Inkling-2-Mini TFP6 tiers |
