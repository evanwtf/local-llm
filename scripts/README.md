# scripts/

One line per script, taken from its own docstring so this file cannot drift into describing something the script no longer does. The **platform** column is the machine a script must run on -- `any` unless it drives one machine's engine or sensors. Regenerate with:

    uv run python scripts/make_scripts_readme.py

Each script explains itself in full at the top of its own file -- what it computes, and why that and not a neighbouring thing. This is an index, not documentation. **Check it before writing analysis code**: the tool you need may already be here (`gguf_meta.py` reads GGUF metadata without loading the model; a heredoc that re-derives it is the drift this index exists to prevent).

| script | platform | what it does |
|---|---|---|
| `ab_driver.py` | any | The arm-alternation loop every A/B driver in this repo re-implements. #235 stage 3. |
| `ab_status.py` | any | One status line for a set of decode-A/B run directories. |
| `ace_music_trial.py` | nvidia | Time ACE Music V1 Flash songs, and summarize the trials (#1721). |
| `archive_manifest.py` | any | Merge model-archive manifests without losing the archive's own copy (#999). |
| `archive_pre_dir_rows.py` | any | Move every pre---dir OpenCode row out of results.jsonl into the archive. |
| `arm_order_effect.py` | any | How much does running second inside a rep cost? (#130) |
| `audit_labels.py` | any | Check every open issue's labels against the rules the queue depends on. |
| `audit_transcripts.py` | any | Audit OpenCode trial transcripts for harness faults and tool-call breaks (#969). |
| `backfill_client_version.py` | any | Fill `client_version` on rows that predate it, and only where it is known. |
| `backfill_gates_inapplicable.py` | any | Mark the Python-gate results on Swift rows as not measured (#46). |
| `backfill_iso8601.py` | any | Convert existing timestamps to ISO 8601 with an explicit offset. |
| `backfill_prompt_meta.py` | any | Write an inferred prompt sidecar for runs measured before #140. |
| `bitexact_ab.py` | mac | Bit-exact A/B for two ds4 engine trees: the output-equality check #143 lacked. |
| `bonsai_quant_report.py` | any | Ternary-Bonsai on the 3080 Ti: is it the quantization, or the engine? #269 |
| `build_client_image.py` | any | Build the pinned OpenCode client image and verify it from inside. #611 |
| `calibrate_settle.py` | mac | What slope does an already-settled die actually show? #276 |
| `check_gym_task_folders.py` | any | Prove exported Harbor task folders (#1599) build, fail at the start and pass with their solution. |
| `check_metal_equivalence.py` | mac | Run ds4's Metal tensor-route equivalence test and cache the verdict (#149). |
| `check_release_version.py` | any | Refuse a release whose tag disagrees with the declared version. |
| `client_container.py` | any | Run the harness inside the pinned client image. #611 |
| `client_effort.py` | any | Turns and tokens per task, per client, for one backend (#707). |
| `client_preflight.py` | any | Check a remote client is fit to run trials against the server. #562/#579 |
| `client_tool_smoke.py` | any | Run every OpenCode tool the trials use, in the client image, with no GPU. #968 |
| `client_version_split.py` | any | Which client version took which rows, and what that confounds (#137, #131). |
| `client_versions.py` | any | Read the recorded agent client versions, and say which have moved (#131). |
| `clock_cap_ab.py` | any | Fixed-work load test at several GPU clock caps on both Sparks (#1319). |
| `clock_cap_evidence.py` | any | Evidence pack for the #1319 clock-cap A/B: sensor time series and charts. |
| `clock_cap_report.py` | any | Report the #1319 clock-cap A/B: throughput, power and heat per arm. |
| `clock_cap_site.py` | any | Build the data file behind the #1319 clock-cap web page. |
| `cluster_allreduce.py` | any | Measure NCCL all-reduce bandwidth across the DGX Spark cluster's nodes. |
| `cluster_heartbeat.py` | any | Render the two-Spark cluster heartbeat; a timer keeps its sensor book fresh. |
| `cluster_id.py` | any | Derive the dual-Spark cluster's machine identity, and refuse to guess it. |
| `coherence_check.py` | mac | Greedy coherence check before trusting any new GGUF (#25, #48). |
| `cohort_split.py` | any | Split one backend's rows at a moment in time and compare the halves. |
| `compare_gym_ours.py` | any | Run our harness and NeMo Gym head to head, then summarize both arms (#1599). |
| `connectx_iommu.py` | nvidia | Inspect and switch ConnectX-7 NIC IOMMU domain modes on DGX Spark (#1754). |
| `daemons_idle.py` | mac | Wait until macOS's background daemons are idle before a timed run. #499, #214 |
| `decode_ab.py` | mac | Paired decode-rate A/B for two GGUFs of the same model (#48). #235 stage 4. |
| `decode_ab_engine.py` | mac | Paired decode-rate A/B for two ENGINE BUILDS of the same GGUF. #118 |
| `decode_ab_repeat.py` | mac | Run the same decode A/B N times, into numbered directories (#136). |
| `decode_ab_report.py` | any | Summarize a paired decode A/B produced by scripts/decode_ab.py (#48). |
| `decode_ab_stack.py` | mac | Paired decode-rate A/B for two whole STACKS -- engine tree and weights together. #138 |
| `degeneration_cascade.py` | any | Measure the #112 tool-call degeneration from captured OpenCode transcripts. |
| `degeneration_cascade_run.py` | mac | A fresh, transcript-capturing run of the `qwen38fnds4shim` cell for #112. |
| `dgx_metrics.py` | any | DGX Spark vLLM app-level metrics snapshot from Prometheus, via gcx. |
| `dgx_server.py` | any | Control every long-lived DGX Spark server by recorded systemd scope. #429 |
| `disk_baseline.py` | any | Measure the internal NVMe: read bandwidth and random-read latency. |
| `disk_kv_mechanism.py` | mac | Is the disk-KV budget what makes arm A decline by trial 3? #112 |
| `ds4_serve.py` | mac | Start ds4-server on one of two Metal kernel routes, and prove which one ran. |
| `ds4serve_turns.py` | any | Per-turn re-prefill from a ds4-server log, bucketed by context. #158 |
| `early_stop_check.py` | any | Would the #762 early stop end this run now? For a run already in flight. |
| `engine_timing.py` | any | Per-request engine timing from a llama.cpp server log, for #346. |
| `env_file.py` | any | Set and verify keys in a shell-sourced `.env`, so a value cannot go missing. |
| `equiv_five_report.py` | any | Report the argv/env equivalence diff for the five non-route_agent ports. #235, #264, #149 |
| `eval_trace.py` | mac | Read a `ds4-eval` trace: pass rate, and tokens spent reaching each answer. |
| `evidence.py` | any | Re-run a finding's claims and say whether they still hold. #160 |
| `exclude_rows.py` | any | Mark rows from an aborted or void run as excluded, so they cannot publish. |
| `export_gym_tasks.py` | any | Export tasks.toml tasks as Harbor task folders, so NeMo Gym runs the same tasks (#1599). |
| `fan_ab.py` | mac | Fans auto vs fans max, interleaved, on one build. #276 (parent #116) |
| `fan_ab_collate.py` | mac | One tidy CSV for a fan A/B run: every datapoint, on every row. #276 |
| `fan_ab_report.py` | mac | Read a `fan_ab.py` run: does forced cooling change anything? #276 (parent #116) |
| `gen_equiv_fixtures.py` | any | Generate the argv/env equivalence fixtures for the #235 port. #235, #264, #149 |
| `gguf_meta.py` | any | Print a GGUF file's metadata without loading the model. |
| `gpu_utilization.py` | nvidia | Record what the GPU is actually doing, and say whether the box is earning it. |
| `greedy_mtp_ab.py` | mac | The first ds4 MTP arm that can actually draft, against its own control. |
| `hardware_id.py` | any | Derive a machine's results-directory name from the machine itself. |
| `heartbeat.py` | any | Render the 30-minute operator heartbeat, and flag a session that stopped working. |
| `heartbeat_gate.py` | any | Stop hook: a tick turn must end with the heartbeat script's own output. |
| `hf_pinned_fetch.py` | any | Fetch a Hugging Face repo at a pinned revision over plain resolve URLs, then verify. |
| `hf_sweep.py` | any | Watch Hugging Face for new quants of the models we actually run. |
| `hidden_test_candidates.py` | any | Pick a replay task's held-out tests (#726) by measuring each test, not guessing. |
| `idle_floor_evidence.py` | any | Evidence for the GB10 GPU-idle-stall floor: how each floor would judge history. |
| `inkling2_two_node.py` | any | Serve Inkling 2 Small EXL3 on both DGX Sparks with the inkling2-exl3 engine. |
| `kv_prefix_audit.py` | mac | Measure how much prefill a stalled KV prefix costs (#64, #50). |
| `kv_prefix_reuse.py` | mac | Measure how much of a prompt ds4 reuses from its prefix cache (#190). |
| `ling31_two_node.py` | any | Serve Ling-3.1-flash-1019 EXL3 on both DGX Sparks with bertholomus's TensorFold TP2. |
| `llama_log_requests.py` | any | Sum llama-server's own per-request timings inside time windows. |
| `load_matrix.py` | mac | Load each of a set of gguf files with the PLE sidecar, serially, and |
| `local_agent.py` | any | Start a recommended local stack and drop into a coding agent. #235 |
| `mac_dash.py` | any | M5 Max GPU / thermal / power snapshot from the local exporter; history via gcx. |
| `machine_claim.py` | any | Claim the machine with intent, and make contention impossible to miss. #160 |
| `machine_health.py` | any | Is this machine in a state to start work, and did the work actually start? |
| `machine_state.py` | any | Is the machine busy, and who says so? One answer, for every agent. |
| `machines.py` | any | The hardware this project manages -- the single source of truth (#302). |
| `macos_settled_rerun.py` | any | Rerun #499's three stacks on macOS 27 once it has settled, in order. #834 |
| `make_next.py` | any | Print what to do next, live from the open issues' labels. |
| `make_scripts_readme.py` | any | Generate scripts/README.md from each script's own first docstring line. |
| `memory_gate.py` | nvidia | Wait for memory to be safe before starting the next trial. |
| `metal_knob_ab.py` | mac | Paired decode-rate A/B for one Metal knob env var within one tree. #162 |
| `mlxserve_turns.py` | any | Per-turn prefill and decode from an mlx-serve log, bucketed by context. #479 |
| `model_probe.py` | any | Check a served model's answers in code, never by reading them. |
| `moe_tile_ab.py` | mac | Paired prefill/decode A/B for the ds4 MoE tensor-tile level, one tree. #328 |
| `mtp_draft_audit.py` | mac | Audit an MTP arm's drafting counters: the server log beside the ledger. |
| `mtp_engagement.py` | mac | Does the engine engage MTP on the traffic we actually send it? (#148, #151) |
| `mtp_log_split.py` | mac | Did MTP draft during the batch, or only before it? (#39, #151, #210) |
| `mtp_recovery_attribution.py` | mac | Attribute the #39 recovery-failed events to trials, one row per trial (#39). |
| `mtp_replay_probe.py` | mac | Replay a captured agent request and bisect what switches ds4's MTP off (#151). |
| `mtp_treatment_gate.py` | mac | Prove the MTP refusal fires, then take rows that carry the treatment (#210). |
| `node_image.py` | any | Read and compare a serving image on both DGX Sparks (#1515, #1516). |
| `nvme_coalescing_ab.py` | any | A/B NVMe interrupt coalescing on a DGX Spark with fio (#884). |
| `oom_watchdog.py` | any | Notice an OOM kill and put the box's reachability back. #459 |
| `opencode_request_capture.py` | any | Record the request bodies a client sends, to prove its reasoning effort (#1790). |
| `opencode_step_caps.py` | any | Count OpenCode steps that ran to the client's output-token cap. #672 |
| `os_compare.py` | any | Build the macOS 26-vs-27 dataset for the M5 Max (#499). |
| `paired_ab_report.py` | any | Read out a paired two-arm A/B from the ledger. #240 |
| `peer_brief.py` | any | Generate the state half of a handoff as Markdown. #160 |
| `peer_status.py` | any | One deterministic status line for the peer work. #160 |
| `platform_guard.py` | any | Refuse to run a Metal-lane tool off macOS (#325). |
| `post_ab_run.py` | any | Post one completed decode-A/B run to a GitHub issue, once. |
| `prefill_chunk_ab.py` | mac | Paired A/B for one ds4-bench --prefill-chunk value within one tree. #267 |
| `prefill_depth.py` | any | Cold prefill against appended-token prefill at depth, one ds4 tree. #158 |
| `prefix_stability.py` | mac | Find which cached prefix block changes between two requests (#50, #64). |
| `prefix_stall.py` | mac | Measure the live-KV prefix stall across a corpus of ds4-server logs (#64). |
| `preflight_daily.py` | any | The daily currency check, for every machine in use. #726 |
| `prompt_meta.py` | any | Which prompt a decode/prefill A/B was measured on (#140). |
| `prune_models.py` | any | Delete local model weights that are superseded and re-downloadable (#111). |
| `qwen38_metal_suites.py` | mac | Run ds4#990's model-free Qwen3.8-Flash-Next Metal suites and report (#170). |
| `reasoning_budget_signature.py` | any | Does an empty agent solution coincide with a spent reasoning budget? (#349) |
| `reasoning_budget_sweep.py` | any | Does a short max_tokens with thinking ON return empty content? (#349) |
| `reco_rows.py` | any | The numbers a RECOMMENDATIONS row quotes, regenerated from a ledger. #524 |
| `record_proxy.py` | any | Record every chat exchange between an agent client and a server, byte for byte. |
| `refuse_commit_during_benchmark.py` | any | Refuse a commit while a benchmark holds the run lock (#227, #237). |
| `refuse_session_ids.py` | any | Refuse a commit message or PR text that carries a Claude session URL or ID. |
| `relabel_rows.py` | any | Move one series of rows to another backend name, and change nothing else. |
| `release_notes.py` | any | Print the changelog section for a release, or refuse. |
| `relevance_score.py` | any | Score how relevant an outside claim is to THIS project, procedurally (#230). |
| `report.py` | any | Summarize and compare measured cells, with the resolution rule applied. |
| `rescore_hidden.py` | any | Re-grade the hidden tests of saved replay patches with the current grader. |
| `restart_between_trials.py` | any | Restart-between-trials: does server state degrade a session? #112, #77. |
| `route_ab_report.py` | mac | Attribute #149 route-A/B rows to sweep windows and evaluate the screens. |
| `route_agent_ab.py` | mac | ds4's Metal 4 TensorOps route against the withheld one, on the agent bench. |
| `run_envelope.py` | any | The thermal and power envelope of a two-Spark run window, one line per node. |
| `screen_stacks.py` | any | #762 Stage 2: which stacks earn more runs after one full run, and which are cut. |
| `sensor_windows.py` | mac | Join a monitord sensor series to benchmark sweep windows. |
| `series_readout.py` | any | Read out an interleaved two-arm series from saved row files (#970). |
| `server_facts.py` | any | Write the facts a remote client needs about this server. #562 |
| `session_decay.py` | any | Does a session get worse the longer the server runs? (#120) |
| `setup_earlyoom.py` | any | Put earlyoom's configuration in the repo, and check the box still matches. #458 |
| `shell_debt.py` | any | How much shell is left, and how much of it can still misidentify a process. |
| `stack_agent_ab.py` | mac | Interleaved agent-suite A/B for two whole STACKS -- engine + weights. #138 |
| `stack_agent_report.py` | mac | Read out for the #138 stack A/B: two whole stacks, four sweeps, one screen. |
| `stack_agent_report_191.py` | mac | Read out for the #191 stack A/B: mlx-serve against ds4, one screen. |
| `stamp_dir_era.py` | any | Stamp the `--dir` era onto the #355 orphan rows, once (#393). |
| `strip_ab_report.py` | any | Read out the #112 strip-toggle A/B. |
| `strip_toggle_ab.py` | mac | Does echoing the shim's own scaffolding back carry the tool-call loop? #112 |
| `stuck_clock_capture.py` | nvidia | Capture the readings that tell the two stuck-GPU-clock theories apart (#1677). |
| `sync_sandbox_targets.py` | any | Clone the harness's own copies of the task repositories into `sandbox/`. |
| `tail_events.py` | any | Count num_turns > 20 events across the ledger, by task and by backend (#191). |
| `targets_ab.py` | any | Does the sandbox target layout change the pass rate? #146 |
| `tcp_relay.py` | any | Relay a TCP port byte for byte, from one address to another. #999 |
| `tensorfold_native_two_node.py` | any | Serve GLM-5.3-Flash on both DGX Sparks with TensorFold's native release binary. |
| `tensorfold_watchdog_replay.py` | any | Replay TensorFold trials through the GPU-idle-stall watchdog, old rule and new (#1545). |
| `test_build_client_image.py` | any | The client image's pins are only worth having if a drift is a test failure. |
| `test_client_container.py` | any | The container invocation is where a silent confound would hide. #611 |
| `test_client_tool_smoke.py` | any | The OpenCode tool self-test must fail loudly on a broken tool. #968 |
| `test_install_opencode.py` | any | The image's OpenCode installer must refuse anything it cannot verify (#1086). |
| `test_opencode_request_capture.py` | any | The request-capture stub reads the effort as SmallTide does (#1790). |
| `test_server_facts.py` | any | The server facts decide which ledger a remote row joins. #562, #647 |
| `thermals.py` | mac | Read this machine's temperatures, with a timestamp, without sudo. |
| `thermals_summary.py` | any | Summarize a `thermals.py --watch --json` log into a run's thermal envelope. |
| `timeout_sizing.py` | any | Would a lower or per-task step timeout cost passes? The evidence for the flat 1,800 s. |
| `tm_model_guard.py` | mac | Fail if Time Machine would back up a model file. #440 |
| `tool_error_conditional.py` | any | Does a tool error make the NEXT tool call more likely to fail? (#112) |
| `tool_retry_count.py` | any | Count tool-call outcomes from an OpenCode client transcript. |
| `ttft_probe.py` | any | Time-to-first-token against a vLLM endpoint, client-observed vs engine (#346). |
| `unitctl.py` | any | start / stop / status for the processes this repo runs. #234 |
| `upstream_sweep.py` | any | Sweep the repositories this project depends on, in one command. |
| `validate_ledgers.py` | any | Validate EVERY committed hardware ledger, independent of the runner (#394). |
| `verify_hf_weights.py` | any | Check a local checkpoint against the Hub's own hashes for one revision. |
| `verify_posts.py` | any | Verify X posts against the source, for the claims that earned an issue. |
| `verify_push.py` | any | Verify a push landed, instead of trusting that `git push` reported success (#255). |
| `verify_replay_tasks.py` | any | Check that each replay task (#714, #726) is a valid task before any trial runs it. |
| `videogen/a14b_ab.py` | nvidia | Wan2.2-T2V-A14B with the 4-step LoRA against FastWan, on the #1567 rewrites (#1585). |
| `videogen/batch.py` | any | Make every clip x seed of one video-gen arm, then extract their frames (#1406, #1407). |
| `videogen/clip_judge.py` | any | Score one clip's checklist from its stored frames with a local VLM (#1578). |
| `videogen/clip_judge_eval.py` | any | Measure the clip judge's best-of-3 seed pick on stored clips (#1578). |
| `videogen/cut.py` | any | Cut a reference clip: strip metadata and audio, crop, re-encode to 1080p30 (#1404). |
| `videogen/extend_prompt.py` | any | Rewrite a short video prompt into Wan2.2's long form with a local LLM (#1562). |
| `videogen/frames.py` | any | Extract a reference clip's frames, first frame, busiest-2 s strip and meta.json (#1404). |
| `videogen/gallery.py` | any | Build a static gallery of every video-gen clip, for a browser on the LAN (#1413). |
| `videogen/gallery_serve.py` | any | Serve the video-gen gallery behind a login, with HTTP Range for video seeking (#1413). |
| `videogen/generate.py` | any | Generate one video-gen eval clip from a vLLM-Omni server and record it (#1406, #1407). |
| `videogen/judge.py` | any | Blind the scored clips for the judge, and ingest its scores (#1406). |
| `videogen/lora_check.py` | nvidia | Fail closed unless a Wan A14B server fused both 4-step LoRA files (#1585, #1592). |
| `videogen/make_clip.py` | nvidia | Make one clip from a prompt on the always-loaded video server (#1559, #1592). |
| `videogen/metrics.py` | any | Export video-gen throughput to Prometheus through node_exporter's textfile collector (#1406). |
| `videogen/rewrite_ab.py` | nvidia | The prompt-rewrite A/Bs on the always-loaded FastWan server (#1562, #1567). |
| `videogen/rewrite_check.py` | any | Check an LLM rewrite against the user's short prompt (#1576). |
| `videogen/rewrite_check_eval.py` | any | Measure the rewrite checks on the 78 stored, labeled rewrites (#1576). |
| `videogen/serve.py` | nvidia | Print, or start, the exact vLLM-Omni server command for a video-gen model (#1406). |
| `videogen/t5_count.py` | nvidia | Count prompt tokens with the video server's own tokenizer code (#1562). |
| `vllm_compat_proxy.py` | any | Strip non-standard fields from a vLLM fork's chat responses so a strict |
| `vllm_load.py` | nvidia | Aggregate throughput against a vLLM server at a given concurrency (#334). |
| `vllm_pr_overlay.py` | nvidia | Build a vLLM image from a pinned base plus the Python files of one open PR. |
| `vllm_prefix_hits.py` | any | Measure prefix-cache hits on a running vLLM server, by prompt length (#626). |
| `vllm_two_node.py` | any | Serve one vLLM model across both DGX Sparks, tensor parallel over the fabric. |
| `weights_report.py` | any | Advisory report: every model on disk, its size, and a verdict with a reason. #464 |
| `worker_claim.py` | any | Read the worker node's claim before a two-node launch, and refuse while held (#1568). |
| `ds4-fast.sh` | mac | Metal 4 TensorOps: ~21% faster, not bit-exact. See scripts/ds4_serve.py. |
| `ds4-vanilla.sh` | mac | Reference kernels: bit-exact, slower. See scripts/ds4_serve.py. |
| `install-metal-ceiling.sh` | mac | Persist the Metal wired limit across reboots. |
| `local-agent.sh` | any | Start a recommended local stack and drop into a coding agent (see RECOMMENDATIONS.md). |
