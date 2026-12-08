# The M5 Max MacBook Pro (128 GB)

**An Apple MacBook Pro with an M5 Max SoC and 128 GB unified memory (macOS 27, arm64, Metal).** It is the default untiered machine in `benchmarks/agent/tasks.toml` and carries the GitHub label `hardware:M5-Max-128GB` ([`../MACHINES.md`](../MACHINES.md)). This directory holds the machine's results, logs, firmware inventory, and notes; rows from this machine are never pooled with any other host.

| document | holds |
|---|---|
| [`RECOMMENDATIONS.md`](RECOMMENDATIONS.md) | what to run on the M5 Max, and the tests behind it |
| [`howto.md`](howto.md) | each recommended stack, step by step |
| [`RESULTS-agent.md`](RESULTS-agent.md) | agent benchmark write-ups (archive: [`results-agent-archive-2026-10-28.md`](results-agent-archive-2026-10-28.md)) |
| [`VERSIONS.md`](VERSIONS.md) | hand-captured firmware, Metal toolchain, and `iogpu.wired_limit_mb` inventory across macOS 26.6.2 and 27.0 |
| [`docs/m5max-runbook.md`](../../docs/m5max-runbook.md) | operating the Mac: thermals, Metal ceiling, `Models` volume, cross-machine comparison rules |
| [`../agent-opener-prompt.md`](../agent-opener-prompt.md), §9 | the operating routine for an agent session on the M5 Max |
| [`results.jsonl`](results.jsonl) | the M5 Max agent ledger (untiered default matrix) |

## Hardware

Facts recorded in [`VERSIONS.md`](VERSIONS.md) (serial number, hardware UUID, and provisioning UDID omitted):

| | |
|---|---|
| Model | MacBook Pro (`Mac17,6`, model number `Z1MZ0002NLL/A`) |
| Chip | Apple M5 Max, 18 CPU cores (6 efficiency "Super", 12 performance) |
| Memory | **128 GB installed, unified** (`137,438,953,472` bytes); `iogpu.wired_limit_mb = 114688` (112 GiB wired GPU ceiling) |
| Arch / OS | arm64, macOS 27.0 (`26A428`; earlier rows on macOS 26.6.2 `25G83`) |
| Accelerator | Apple M5 Max GPU (Metal) |

Name derived by `scripts/hardware_id.py` (`<Model Name>-<Chip>-<Memory>-<Model Number>`, `/` -> `_`), never typed:

```text
MacBook-Pro-M5-Max-128GB-Z1MZ0002NLL_A
```

Versions live in [`VERSIONS.md`](VERSIONS.md) and in the ledger rows, never in the directory name.
