# Handoff, 2026-12-07: the DGX cluster operator, from Claude to Neon

This document hands the operator role for the two-node DGX Spark cluster
(`hardware:Cortex-X925-GB10-x2`) from a Claude Code session to Neon, a
different agent harness. It is a snapshot, written 2026-12-07 about 00:40
America/New_York. The issues are current; this file is not. Where it disagrees
with `AGENTS.md` or the opener on `origin/main`, those win.

Neon reads files only. Everything it needs is in this repo, in the issues, and
in the private evanwtf/baseline repo (host names, addresses and credential
locations, which this public repo never holds).

## 1. How to start

### Prerequisites (the operator checks these first)

1. **One operator at a time.** The outgoing Claude session runs the closer
   (`hardware/agent-closer-prompt.md`; its step 5 deletes the tick job and
   stops the watchdog), or Evan ends that session. Deleting only the tick job
   is not enough: a watchdog wake re-arms it. Two loops on one cluster send
   two heartbeats and race for the run lock.
2. **Clear the Claude loop's arm time,** so the 6-day **Loop expiring** flag
   does not fire for ever (the outgoing closer runs this itself; run it again
   if the flag shows):
   `uv run python scripts/heartbeat.py --set '{"loop_armed_at": null}'`
3. **The handoff PR is merged,** and the head's checkout has it:
   `grep -c 'Any harness with no loop job' ~/git/local-llm/hardware/agent-opener-prompt.md`
   prints a number above 0.
4. **A 20-minute channel trial.** Evan starts Neon and confirms two things:
   (1) text that Neon writes in the middle of a turn reaches him, and (2) a
   message he sends in the middle of a turn reaches Neon. Evan names the
   channel Neon uses for the heartbeat and for questions, and records it
   below. **If either check fails,** Neon does not run "never end your
   turn": a `systemd --user` timer starts Neon for one tick per invocation
   (opener §0). One tick per invocation is also the fallback when one long
   turn's context grows too large.

   **The channel (Evan fills this in after the trial):** not yet recorded.
5. `gh auth status` succeeds on the head. `gh` is logged in on both nodes
   today, with the account the outgoing session used.
6. `uv` is at `~/.local/bin/uv` on both nodes. Over a non-interactive ssh it
   is not on the worker's `PATH`, so a command sent to the worker names
   `~/.local/bin/uv`.
7. A Hugging Face token file is present on both nodes (mode 600). Check by
   metadata only; never print it.
8. **The worker's name.** The scripts read it from `LOCAL_LLM_DGX_WORKER`, or
   from `[dgx] worker` in `~/.config/local-llm/hosts.toml` on the head
   (`scripts/lib/dgx_hosts.py`, #1153). The ssh alias for the worker's fabric
   address is in evanwtf/baseline, `facts/hosts.toml`, table `[hosts.dgx2]`.
9. **The TensorFold rank key** is at `~/.config/tensorfold/rank.key` on each
   node (mode 600). Neither node has the 1Password CLI; the key is the
   TensorFold rank secret in 1Password (see evanwtf/baseline
   `facts/secrets.toml`), and only Evan writes it. Check it by metadata only:
   `scripts/tensorfold_native_two_node.py` runs `stat -L` and `test -r` on
   both nodes before a launch and refuses a bad mode or size.
10. **The model archive.** Its host, path and access key are in
    evanwtf/baseline facts. Before any delete of an archived model, compare
    the copy with `rsync --checksum --dry-run` (and the sha256 manifest); an
    empty transfer list means the copy matches.
11. Neon's environment exports `LOCAL_LLM_AGENT=neon`, `LOCAL_LLM_MODEL` (its
    model name) and `LOCAL_LLM_EFFORT` (its effort, or `default`). See #1626.

### The stub to paste into Neon

```text
You are the autonomous operator for evanwtf/local-llm on the DGX Spark cluster head.
Your harness has no loop job, so your own control flow is the loop. First:

1. If ~/git/local-llm is missing, git clone https://github.com/evanwtf/local-llm ~/git/local-llm. If no benchmark run is live (uv run python scripts/machine_state.py), run: git -C ~/git/local-llm pull --ff-only. Then read ~/git/local-llm/hardware/agent-opener-prompt.md. Follow §0 "Any harness with no loop job" for the loop, waits, peers, skills, the heartbeat and identity.
2. Read ~/git/local-llm/docs/handoff/2026-12-07-claude-to-neon.md for the state you inherit, and the channel recorded in its §1.
3. Run §1 (the opening routine) in the first tick, then §3 (the tick) every 10 minutes for as long as you run. If the channel trial passed, never end your turn; wait between ticks with a bounded command of at most 10 minutes. If it failed, run one tick per invocation and end.
4. After you send a heartbeat to me, run: uv run python scripts/heartbeat.py --mark-sent
5. Sign every issue and PR comment with a final line: --neon

Focus (optional): {FOCUS}
```

## 2. What runs now

### The tick, every 10 minutes

The outgoing session ran the opener's §3 tick. Its state checks, in order
(public form; the commands that need host names read them from the private
config):

1. `git fetch`; the last `origin/main` commit; the conclusion of `main` CI;
   open PRs.
2. The latest release of `ashhart/TensorFold` and of `NVIDIA/TensorRT-LLM`
   (on 2026-12-07: TensorFold v1.3.10; TensorRT-LLM v1.4.0rc5, a
   pre-release).
3. `uv run python scripts/machine_state.py` on the head: the VERDICT line.
4. Free disk on the worker over ssh.
5. Open issues updated since the last tick.
6. The HTTP code of `https://huggingface.co/api/models/TensorFold/GLM-5.3-Flash-TFQ-Pro`
   (401 since 2026-12-03, #1512).
7. The `main` sha of `TensorFold/Qwen4-35B-A3B-TFQ-4.60` (`ecc9af014a` plus
   README-only commits, #1624).
8. The TensorFold Hugging Face org: model count, TFQ/TFP repo count, and any
   new non-MLX GLM repo. Known: `TensorFold/GLM-5.3-TFQ-Ultra-4.50bpw` and
   `TensorFold/GLM-5.3-TFQ-4.50` (full GLM-5.3, not Flash; not approved).
9. On the head, `systemctl is-active nfs-server rpcbind rpc-statd nfsdcld
   nfs-blkmap` and `cat /etc/exports`. `nfs-server` must read `inactive`.
   NFS is only partly off: see §5.

Then: `scripts/cluster_heartbeat.py --set` with a `task` line that starts
`idle:` and says why; `scripts/heartbeat.py --tick`;
`scripts/cluster_heartbeat.py --dry-run`; and, when `heartbeat.py --due` says
"due", send that dry-run output unedited, with short event lines below it.
Then `heartbeat.py --mark-sent` (Neon has no Stop hook; see §6).

### The heartbeat timer

`local-llm-cluster-heartbeat.timer` (`systemd --user`, on the head) runs
`scripts/cluster_heartbeat.py` at :07 and :37. It records sensor readings in
`~/.local-llm-bench/heartbeat.json` and posts nowhere. It keeps running
whichever agent operates. Check it each tick (opener §10, step 0).

### The queue check, every 4 hours

- Run `uv run python scripts/make_next.py --platform nvidia`.
- Read new comments on the 9 watched issues: #1402, #1412, #1206, #1612,
  #1613, #1475, #1512, #1617, #1624.
- The last check ran 2026-12-07 00:03 (no new comments since 20:00; all 9
  open). The next is due 04:00.
- The heartbeat state keeps **one** "queue check" note. Each check replaces
  it, sets `eta` to the next check, and moves "the queue check at HH:00" in
  `next`.

### The state file

`~/.local-llm-bench/heartbeat.json` (mode 600) is shared by the session and
the timer. On 2026-12-07 it held: `task` "idle: both Sparks free by design
...", the #1624 question in `questions`, an empty `needs_you`, `eta` 04:00,
`units_stopped` null. Its `loop_armed_at` belonged to the Claude loop;
prerequisite 2 clears it.

## 3. In flight

### #1512: GLM-5.3-Flash TFQ on two Sparks (approved, waiting)

- **Approval:** approved by the operator in chat, 2026-12-02 08:5x EST, for
  the GLM-5.3-Flash TFQ checkpoint only; the issue comment of
  2026-12-02T13:59Z records it. On 2026-11-26 the operator approved downloads for that sweep's DGX leads (#1459, #1503, #1505, #1512) down to 300 GB free per node, recorded in an agent's words. Only #1512 is open, so 300 GB holds for its checkpoint only. Every other download keeps both nodes above 600 GB, and an unapproved download needs 1.5 TB free.
- **Blocker:** TensorFold withdrew every TFQ checkpoint on 2026-12-03. The old
  name `TensorFold/GLM-5.3-Flash-TFQ-Pro` returns HTTP 401. The model card
  says TensorFold is rebuilding them in a new format, TFP6.
- **When a GLM-5.3-Flash TFQ or TFP6 repo appears:**
  1. Check its size against the cap (200% of memory, about 243 GiB per node)
     and the disk on both nodes.
  2. Check the format. **V5:** TensorFold serves it; go on. **TFP6:** it also
     needs a TensorFold release whose notes name that pack. Until then, wait.
  3. Download once, on the head. If `hf download` fails with "File not
     found in repository", use `scripts/hf_pinned_fetch.py` (below).
  4. Copy to the worker over the fabric (ssh cipher `aes128-gcm`, parallel
     streams), then verify sha256 on both nodes
     (`scripts/hf_pinned_fetch.py --verify-only` on the worker).
  5. The worker needs the same TensorFold release (#1632). The two-node
     launcher passes the rank key and checks it on both nodes (PR #1621).
     The key is the TensorFold rank secret in 1Password; see evanwtf/baseline
     `facts/secrets.toml`. Check it by metadata only; never hash or print
     it, and never write or rotate it.

### #1624: Qwen4-35B-A3B TFQ-4.60 (approved revision deleted)

- **Approval:** approved by the operator in chat, 2026-12-05 19:34 EST, for
  revision `76b5c11840` only, for a one-GB10 check on TensorFold 1.3.10; the
  issue comment of 2026-12-06T00:39Z records it.
- **What happened:** TensorFold squashed the repo's history at 18:25 that day
  and deleted that revision. Nothing ran. 5.1 MB of metadata landed (18 of 71
  files, verified) in `~/models/TensorFold--Qwen4-35B-A3B-TFQ-4.60-76b5c11840`.
  It is kept; do not delete it without the operator.
- **The new `main` is `ecc9af014a`** (2026-12-05 22:14 EST; the same weights
  as `205a293abe`; later commits change only the README): 44.4 GB, TFP6 MoE
  plus FP8/Q8 non-MoE, its own tokenizer. No TensorFold release names it.
- **Open question to Evan** (in the heartbeat since 2026-12-06): approve
  `ecc9af014a` for the same one-GB10 check on TensorFold 1.3.10? Unanswered at
  handoff.
- **If yes:**
  1. Download 44.4 GB to `~/models/TensorFold--Qwen4-35B-A3B-TFQ-4.60-ecc9af014a`
     as a unit with a log, so the download outlives the turn:
     `systemd-run --user --unit=qwen4-tfq-fetch -p StandardOutput=append:$HOME/bench-logs/qwen4-tfq-fetch.log -p StandardError=append:$HOME/bench-logs/qwen4-tfq-fetch.log ~/.local/bin/uv run --project ~/git/local-llm python ~/git/local-llm/scripts/hf_pinned_fetch.py TensorFold/Qwen4-35B-A3B-TFQ-4.60 ecc9af014a ~/models/TensorFold--Qwen4-35B-A3B-TFQ-4.60-ecc9af014a`.
     Poll `systemctl --user is-active qwen4-tfq-fetch` and the log's last
     line ("verified N of N files ... 0 bad") in each tick.
  2. Claim the head (`scripts/machine_claim.py acquire`).
  3. Start the server as a unit:
     `systemd-run --user --property=KillMode=process --unit=qwen4-tfq-check ~/tensorfold-native/tensorfold-1.3.10-linux-aarch64/bin/tensorfold-native serve <dir> --port 8090 --name qwen4-ultra --context 4096 --parallel 1 --no-drafts --no-thinking --no-update-check`
     (any free port; every flag is in the 1.3.10 `serve --help`). The binary
     is not on `PATH`.
  4. Send "Name one primary color in English." greedy, with an 8-token cap,
     twice.
  5. Stop the server, release the claim, post the result on #1624.
- **If no:** record it on #1624 and leave the issue for a release that names
  a TFP6 pack.

### `hf download` and the fetch script

`hf download --revision <sha>` fails on the renamed TensorFold repos: the
resolve cache answers "File not found in repository". The same message also
means a revision is gone after a squash. `scripts/hf_pinned_fetch.py` (new in
this handoff) reads the complete file list from one unpaged call
(`/api/models/<repo>/revision/<rev>?blobs=true`), downloads each file at the
resolved sha over a plain resolve URL with `curl`, and verifies LFS files by
sha256 and other files by git blob SHA-1. It refuses a path that could leave
the target, and skips a file on disk only when its size and hash match.
`--help` gives the usage; `--verify-only` checks a copy. It sends no token, so
it fetches public repos only.

### Engines and checkouts

- TensorFold native 1.3.10 is on the head (sha256 checked). The worker has
  1.1.3 and 1.3.4 only (#1632).
- The worker's checkout is 10 commits behind `origin/main` (#1632). Pull it
  when no run is live, before any two-node launch that reads the worker
  claim.
- Nothing else ran upstream: TensorFold also posted, unapproved,
  `GLM-5.3-TFQ-4.50` (full GLM-5.3, 408.31 GiB, TFP6; does not fit two
  GB10s), `Qwen4-35B-A3B-TFQ-3.55` (TFP6) and Inkling-2-Mini TFP6 tiers.
  Nothing downloads without an approval
  ([`approved-sources.md`](../approved-sources.md)).

## 4. The queues

Read live on 2026-12-07 00:33 (`make_next.py`):

- **NVIDIA:** 0 P0, 0 P1, 4 P2, 45 P3 (42 before this handoff filed 3 P3
  issues).
- **macOS:** 0 P0, 0 P1, 18 P2, 15 P3. No M5 Max session ran during the
  audit; those wait for that lane.
- 9 P2 issues carry no platform label (repo and harness work); they are in no
  machine's queue.
- Open PRs: none.

### Each P2, with its blocker and who acts

**NVIDIA lane (`hardware:Cortex-X925-GB10-x2`):**

| # | title (short) | blocker | next action | who |
|---|---|---|---|---|
| #1548 | Hyperflare v0.4.0 re-screen of GLM-5.3-Flash FP4 | the operator's go | ask; then build Hyperflare v0.4.0 or newer and run the #1459 screen | Evan decides, agent runs |
| #1529 | Hyperflare backend follow-ups | items 1-3 done (PR #1623); the rest score under 5 | none soon | agent (low) |
| #1266 | UEFI Display Reserved Memory = Auto, both Sparks | needs Evan at the console | Evan changes it; the agent runs the after-checks in the issue | Evan, then agent |
| #1206 | sparkDash 2.70 on the cluster | needs a live LLM server | check the LLM panels when a server runs | agent |

**Repo and harness lane (no machine label):**

| # | title (short) | blocker | next action | who |
|---|---|---|---|---|
| #1607 | conftest leaves the engine host unguarded in remote-client runs | none | a lock or claim check that `conftest.py` honors on the engine host | agent |
| #1601 | client container runs the target in `/opt/harness-venv` | none | fix `UV_PROJECT_ENVIRONMENT` handling | agent |
| #1484 | 207 committed sweep logs carry a home path | none | stop the sweep scripts logging it; scrub the files | agent |
| #1400 | audit: count a tool call returned as text as a format break | none | extend `audit_transcripts` | agent |
| #1172 | scoring rubric for RECOMMENDATIONS | Evan's view on the draft | ask | Evan |
| #947 | widen mypy to `--strict` (5,591 errors) | size | per-module strictness | agent (low) |
| #305 | machine/firmware header record per JSONL | step 2 merged | read the issue for the rest | agent |
| #213 | rows lack `server_argv` | item 2 merged | the remaining "Done when" items | agent |
| #70 | preflight calls ds4 "current" while behind upstream | still carries M5 labels | compare against `upstream` | agent (M5 lane) |

**M5 Max lane:** #1433, #1272, #799, #749, #704, #694, #692, #630, #531, #451,
#280, #220, #162, #80, #46, #7, #3. Most wait on Evan (a hold, an approval, an
app update, `sudo`) or on an M5 Max session. Not this operator's queue.

### The watched issues, in one line each

| # | state | next |
|---|---|---|
| #1402 | video-gen eval; steps 1-4 done; P3 since the Discord bot was dropped | nothing unless the meme generator (a separate project) asks for video |
| #1412 | video-gen model screen; FastWan and A14B met the 3-minute target | the LTX probe only if asked; the LTX repo moved, so it needs a new approval |
| #1206 | sparkDash installed on the head, loopback only | check the LLM panels when a server runs |
| #1612 | Amazon Ergo, smallest build 626.1 GB | close as "does not fit" at a sweep, or a quant of 220 GB or less appears |
| #1613 | Nemotron 4 Super, weights expected early 2027 | record size and formats when the weights appear |
| #1475 | TensorRT-LLM nvcr.io release candidates | teach the currency check rc-aware nvcr.io tags |
| #1512 | approved, waiting on TensorFold (§3) | watch; then the procedure in §3 |
| #1617 | clock-cap reports miss the inlet reading | use the heartbeat's #1616 rule |
| #1624 | approved revision gone; question to Evan (§3) | wait for Evan's answer |

## 5. Thresholds and practice

| what | rule (repo) | practice the outgoing operator added |
|---|---|---|
| idle power | each node's 30-min outlet peak against 90 W (`OUTLET_IDLE_W`) | check the head's processes when a current head reading is 60 W or more, or its 30-min peak passes 66 W. Idle baselines: head 48-57 W, peaks 54-64 W; pair 96-106 W |
| fabric RTT | 5-ping average under 2 ms | a 5-ping average over 1.5 ms, or any lost ping: take a 30-ping sample |
| GPU temperature, idle | - | head 42-43 °C, worker 40-41 °C at 4-5 W; check the head's processes at 50 °C with no load |
| inlet air | - | 68.2-70.3 °F; a flat reading is normal (the sensor writes on change); check its last write after 2 h flat |
| disk | under 600 GB free on either node is critical | head about 733 GB and worker about 808 GB free on 2026-12-07 |
| downloads | no approval: 1.5 TB free and at most 200% of memory; keep both nodes above 600 GB | On 2026-11-26 the operator approved downloads for that sweep's DGX leads (#1459, #1503, #1505, #1512) down to 300 GB free per node, recorded in an agent's words. Only #1512 is open, so 300 GB holds for its checkpoint only. Every other download keeps both nodes above 600 GB, and an unapproved download needs 1.5 TB free. |
| reboots | the operator reboots a node (operator, 2026-11-11) | never reboot either node; when a reboot would help, stop and ask |
| deleting weights | only on Evan's approval | suggest deleting a screened-out model once, with its size and the free space |

**The head's `nfs-server` is off** on Evan's order (2026-12-06: "Stop the nfs
server."). A two-node recipe that wants NFS needs Evan's go first; copy
weights over the fabric instead.

**NFS is only partly off.** `nfs-server` started `rpcbind`, `rpc.statd`,
`nfsdcld` and `nfs-blkmap`, and stopping it did not stop them: on 2026-12-07
all four were active, `rpcbind` on port 111 and `rpc.statd` on a high port.
An export line remains in `/etc/exports`, so a start of `nfs-server` exports
again at once. Check each tick:
`systemctl is-active nfs-server rpcbind rpc-statd nfsdcld nfs-blkmap` and
`cat /etc/exports`. Do not stop those services, and do not edit
`/etc/exports`, on your own: the operator decides (filed privately).

These rules are in the opener (§10) and `CONVENTIONS.md`.

## 6. Claude-only mechanisms and what Neon does instead

| Claude Code mechanism | what it did | Neon's replacement |
|---|---|---|
| `/loop 10m` (a `CronCreate` job), `CronList`, `CronDelete`, `ScheduleWakeup` | re-prompted the session every 10 minutes | Neon's own control flow: a tick, then one bounded wait of at most 10 minutes, forever. A `systemd --user` timer only if the harness must be started from outside |
| `heartbeat.py --armed`, the "Loop expiring" flag, the watchdog (`heartbeat.py --watchdog` under `run_in_background`) | warned of the 7-day job expiry; woke the session after a missed tick | not needed: skip `--armed` and the watchdog |
| `run_in_background`, `Monitor` | woke the session when a job exited | launch long jobs as `systemd-run --user` units; poll `is-active` and the log's finish line inside each tick, each command under `timeout` |
| the Stop hook `scripts/heartbeat_gate.py` | refused a tick turn without a signed heartbeat; **the only writer of `sent_at`** | send the script's output unedited by your own discipline, then `uv run python scripts/heartbeat.py --mark-sent` |
| `ListAgents`, `SendMessage` | found and messaged peer sessions | `scripts/machine_state.py`, `scripts/machine_claim.py status`, `ps` (`claude|codex|neon`), the `wip` label and issue comments |
| the Skills tool (`issue-sweep`, `source-sweep`) | loaded a procedure by name | read and follow `.claude/skills/<name>/SKILL.md`; use `timeout` and `curl` where it names Claude tools; never `xurl` |
| memory folder and `sync_memories.py` (the closer) | kept lessons between Claude sessions | lessons go into the closer log, an issue, or a PR to `AGENTS.md` |

The opener's §0 "Any harness with no loop job" holds the same list as rules.

## 7. Repo health at handoff

- **Checks** on `c02948e3` (the review, 2026-12-07): `ruff format --check`
  776 files formatted; `ruff check` passed; `mypy` no issues in 584 source
  files (not `--strict`, #947); `pytest -q` 7,348 passed, 45 skipped in
  436 s; the fast gate collects 278.
- **CI:** the last 10 `main` runs passed (2026-11-30 to 2026-12-03).
- **Release:** the latest is v1.2.0 (2026-10-04). 490 PRs merged since, with
  no changelog section (#1630).
- **Branches:** 223 local branches track a gone remote; stale remote branches;
  `feat/383-trtllm-two-node` has 6 commits not on `main` and no PR. Ask Evan
  before anything touches it (#1631).
- **Main checkout:** 3 untracked `logs/sweeps/verify-posts-*.log` files. The
  `~/git/local-llm-wt` directory is empty and not a git tree (#1631).
- **Timers:** `local-llm-preflight.service` failed on 2026-12-06 with 20
  refusals (#1625).
- **Identity:** `LOCAL_LLM_AGENT`, `LOCAL_LLM_MODEL` and `LOCAL_LLM_EFFORT`
  are unset on the head (#1626).
- **Stale local files to ignore:** `~/.local-llm-bench/resume-after-reboot.md`
  (2026-10-12; it says `/loop 30m`), three STALE `beam-1308-*` unit records.

## 8. Open questions for Evan

The handoff does not decide these. The current practice stays until Evan
answers.

1. **First-party weights.** Are weights from a model's own organization
   (`nvidia/*`, `deepseek-ai/*`) pre-approved? The known-good list names only
   the Ollama library, `unsloth/*` GGUFs already in the corpus and the ds4
   downloader, and `nvidia/*` weights got explicit approvals (#1220, #1231,
   #1207, #383). **Current practice: ask first.**
2. **GitHub identity.** The operator's global standard is that agents act on
   GitHub as the `evan-agent[bot]` app. The DGX head has no app key, and every
   agent comment on the watched issues is by Evan's own account. AGENTS.md
   says every agent pushes as the admin account. **Current practice: Neon
   uses the identity `gh auth status` and `git config` show on the head.**
3. **Review gate.** AGENTS.md: "No human review is required; a green CI is
   the whole gate." Evan's Claude setup also ran a reviewer agent on local
   commits before each push. **Current practice: AGENTS.md (green CI).**
4. **One-Spark stacks on the worker.** An older practice routed one-Spark
   stacks at 80% memory or more to the worker. AGENTS.md retired one-Spark
   testing on 2026-10-23. **Current practice: AGENTS.md (two Sparks only).**
5. **NFS leftovers.** Does "Stop the nfs server." also cover `rpcbind`,
   `rpc.statd` and the cache export in `/etc/exports` (§5)? Filed privately.
   **Current practice: leave them as they are, and never start
   `nfs-server`.**
6. **#1624:** approve revision `ecc9af014a` (44.4 GB, TFP6, named by no
   TensorFold release) for the same one-GB10 check on TensorFold 1.3.10? If
   yes, the procedure is in §3.

## 9. Issues filed for this handoff

| # | title |
|---|---|
| [#1625](https://github.com/evanwtf/local-llm/issues/1625) | The daily preflight timer fails on the DGX head (20 refusals), and the tick never reads it |
| [#1626](https://github.com/evanwtf/local-llm/issues/1626) | LOCAL_LLM_AGENT/MODEL/EFFORT are unset on the DGX head |
| [#1627](https://github.com/evanwtf/local-llm/issues/1627) | requires-python says >=3.11, but the code needs 3.12+; add .python-version |
| [#1628](https://github.com/evanwtf/local-llm/issues/1628) | pre-commit: add the standard safety hooks |
| [#1629](https://github.com/evanwtf/local-llm/issues/1629) | release.yml checks less than test.yml |
| [#1630](https://github.com/evanwtf/local-llm/issues/1630) | Changelog and release: 490 merged PRs since v1.2.0 |
| [#1631](https://github.com/evanwtf/local-llm/issues/1631) | Branch hygiene and `feat/383-trtllm-two-node` |
| [#1632](https://github.com/evanwtf/local-llm/issues/1632) | DGX worker: install TensorFold 1.3.10 and keep its checkout current |

`mypy --strict` already has an issue: [#947](https://github.com/evanwtf/local-llm/issues/947).

Changed in the repo with this handoff: `scripts/heartbeat.py --mark-sent`,
`scripts/hf_pinned_fetch.py`, the opener's §0 for any harness,
[`approved-sources.md`](../approved-sources.md), and the rules the outgoing
operator kept outside the repo (opener §2-§10, `CONVENTIONS.md`, the cluster
docs, `METHODOLOGY.md`).
