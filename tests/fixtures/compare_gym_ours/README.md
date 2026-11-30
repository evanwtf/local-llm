# Result rows for `compare_gym_ours.py` tests (#1599)

Cut from real rows; only the keys the summary reads are kept.

| file | source |
|---|---|
| `ours-results.jsonl` | `hardware/Cortex-X925-128GB-GB10/results.jsonl`: the last `qwen38fnq3nothinkdgx` row for `mbox-strip-envelope` (2026-09-19), and the last row with hidden-test counts (`replay-gmail-api-sources-hidden`) |
| `gym-rollouts.jsonl` | NeMo Gym `rollouts.jsonl` rows from the #1599 pilot on 2026-11-30: `prove-plus-comm` (reward 1, completed) and `cobol-modernization` (900 s timeout: status `incomplete`, error_type `timeout`) |
| `gym-failure-timeout/` | The #1599 full run on 2026-11-30, trial r1-05 `replay-gmail-api-sources-hidden`, Gym arm: OpenCode 2.4.3 hit the 1,800 s agent timeout, and Gym 5398501 wrote no rollout row, only this `rollouts_failures.jsonl` row (`environment_server_failed`, 502, `MessageAbortedError` "Step interrupted"). Kept: the failure keys, the event reasons, the invocation status, and the start and end time of each of the 79 model calls and tool calls. `tasks_opencode_agent.jsonl` keeps only `agent_timeout_sec`. `trial.json` is the driver's row, with `log` set to `ART/driver.log` (the test points it at its copy) |
| `ours-timeout.jsonl` | The same run, trial r1-04 `mbox-quoting-both-halves`, our arm: results line 5268, `error: timeout`, `timeout_reason: wall-clock`, no `passed` key |
