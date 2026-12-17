# The ConnectX slowdown: what we know and what we do not

Tracker: [#1754](https://github.com/evanwtf/local-llm/issues/1754). Last
updated: 2026-12-16. All times are EST.

**How to repeat the tests:** [exact commands, versions and
parameters](connectx-slowdown-methods.md).

**The symptom.** The all-reduce between the two Sparks loses speed, and a
reboot of both nodes brings it back: about 194 to 197 Gb/s fresh, about 178
slow. The two nodes share a
direct cable with no switch, so the link itself has no reason to vary.

**The short answer.** It shows up on the ConnectX link, but the evidence does
not point to the cable or the cards. On 2026-12-16 heavy file work and builds
brought on the slow state in under an hour, with no model server. GPU memory
became more scattered and address translation misses rose at the same time.
Memory fragmentation is therefore the leading explanation. It is **not proven**.

## Setup

| item | value |
|---|---|
| nodes | 2 × DGX Spark (GB10), 128 GB unified memory |
| link | ConnectX-7, RoCE v2, two direct cables, four interfaces per node, each up at 200 Gb/s |
| PCIe | Gen5 x4 for each NIC function checked |
| software | driver 580.178.04, kernel 7.0.0-1025-nvidia, 4 KiB pages |
| GPU clock | capped at 1900 MHz on both nodes ([#1319](clock-cap-1319/README.md)) |
| IOMMU | translated (`iommu.passthrough=0`, `DMA-FQ`) |
| test image | `nvcr.io/nvidia/pytorch:26.07-py3` |

The gate is a 1 GiB all-reduce (`scripts/cluster_allreduce.py`) above
180 Gb/s.

## Measurements

### All-reduce, 1 GiB

| when | head up | worker up | Gb/s | median |
|---|---|---|---|---|
| 2026-12-13 06:53 | 6.0 days | 12 h | 174.7, 175.9, 180.5 | 175.9 |
| 2026-12-13 10:39 | 1 min | 16 h | 187.6, 197.6, 194.9 | 194.9 |
| 2026-12-14 19:53 | 1.4 days | 2.0 days | 183.6, 183.0, 180.9 | 183.0 |
| 2026-12-15 07:35 | 1.9 days | 2.5 days | 179.5, 179.9, 179.8 | 179.8 |
| 2026-12-15 07:42 | 1.9 days | 2.5 days | 180.9, 178.7, 183.0 | 180.9 |
| 2026-12-16 15:12 | 3.2 days | 3.8 days | 177.1, 181.0, 179.4, 176.7, 179.1, 180.8 | 179.3 |
| 2026-12-16 16:57 | 1 min | 3.9 days | 184.2, 191.0, 185.4, 182.6, 186.8, 184.3 | 184.8 |

### Clean baseline and a reproduced slowdown, 2026-12-16

No model server ran between the reboots and the last row. Median of 10
all-reduce runs, or 8 for the last two rows.

| state | all-reduce, 1 GiB | blocks in full 2 MiB regions, head | same, worker |
|---|---|---|---|
| both fresh, 17:48, head GPU clock stuck at 552 MHz | 196.9 | 72.4% | 75.7% |
| both fresh, 17:58, clocks normal | 193.6 | 86.5% | 73.8% |
| after 30 idle minutes, 18:33 | 196.1 | 82.4% | 72.3% |
| **after image build, table packing, copies and compiles, 19:25** | **177.6** | 48.7% | 8.2% |
| page cache dropped on both, 19:32 | 187.6 | 52.4% | 0.0% |
| memory compacted on both, 19:36 | 185.1 | 52.4% | 0.0% |

Then the 1214 model server ([#1745](https://github.com/evanwtf/local-llm/issues/1745))
started once, answered three requests and stopped. Median of 6 all-reduce runs:

| state | all-reduce, 1 GiB | in full 2 MiB regions, head | same, worker | GPU copy, head | GPU copy, worker |
|---|---|---|---|---|---|
| **after one server launch, 20:06** | 180.2 | 0.0% | 0.0% | 902.8 (1 run) | 910.1 (1 run) |
| after a failed driver unload on the worker, 20:17 | 172.2 | not read | 0.0% | not read | 902.1 |
| after a second failed unload, 20:21 | 172.2 | not read | 0.0% | not read | 907.2 |

Before the launch the copy read about 974 on the head and 940 on the worker.
After it, almost all free memory is of the Unmovable type: 108.8 GiB on the head
and 107.4 GiB on the worker, against about 9 GiB and 8 GiB before.

Address translation (SMMU TLB) misses per test window, mean of 5: head 43.3 M
before the file work and 48.7 M after; worker 44.0 M and 47.5 M.

By message size, medians of 24 slow runs before the reboots and of the 10 runs
at 17:58:

| size | slow | fast |
|---|---|---|
| 16 MiB | 144.1 | 145.5 |
| 64 MiB | 173.6 | 172.9 |
| 256 MiB | 147.5 | 154.7 |
| 1 GiB | 179.2 | 193.6 |

### GPU-to-GPU copy on one node, 1 GiB

This test uses no network.

| node and state | Gb/s | median |
|---|---|---|
| head, up 3.2 days | 894.4, 892.5, 892.8 | 892.8 |
| worker, same session | 980.5, 934.6, 970.7 | 970.7 |
| head, just rebooted | 981.0, 915.0, 961.5, 980.7, 981.9, 977.9 | 979.3 |
| worker, not rebooted | 982.3, 961.3, 977.3 | 977.3 |

Copies between GPU and host memory read about 374 Gb/s on both nodes, before
and after the reboot.

### Driver reload on the worker, 2026-12-16 17:18

A download ran on the head during all three steps.

| step | worker GPU copy | GPU to host | all-reduce, 1 GiB | median |
|---|---|---|---|---|
| before | 970.1, 979.8, 974.4 | 374 | 184.5, 187.2, 181.1 | 184.5 |
| partial unload, clock cap lost | 974.0, 941.0, 949.2 | 490, 490, 473 | 181.2, 186.5, 185.6 | 185.6 |
| full reload, clock cap restored | 977.5, 968.6, 933.3 | 374 | 181.1, 178.1, 175.5 | 178.1 |

### Raw RDMA while the all-reduce was slow

`ib_write_bw`, host memory, 2026-12-16 before the reboot:

| test | Gb/s |
|---|---|
| one interface at a time | 109.19, 109.16, 109.17, 109.05 |
| all four, head to worker | 214.4 (1 MiB), 216.6 (32 MiB) |
| all four, worker to head | 218.4 (1 MiB), 207.0 (32 MiB) |
| healthy reference, all four ([how-to](dgx-cluster-howto.md)) | 218.36 |

### Free memory

| node and state | free blocks of 32 MiB (order 13) | free Unmovable memory in smaller blocks |
|---|---|---|
| head, up 3.2 days | 161 | not read |
| head, after `compact_memory` | 198 | not read |
| head, just rebooted | 3467 | about 1.8 GiB (5 minutes after boot) |
| worker, up 3.9 days | not counted here | about 3.1 GiB |

## Known

1. **The link and the cards deliver full speed in the slow state.** Raw RDMA
   ran at 207 to 218 Gb/s, against a healthy 218.36. The RoCE sequence,
   ordering and timeout error counters read 0 on both nodes. **Limit:**
   `ib_write_bw` reuses one small buffer, so it does not clear the path through
   memory.
2. **The head's GPU memory was slow, and a reboot fixed it.** Its copy speed
   went from 892.8 to 979.3 Gb/s, level with the worker.
3. **A head reboot raised the all-reduce both times:** 175.9 to 194.9, then
   179.3 to 184.8. On 2026-12-13 the worker had been up only 12 hours, and the
   all-reduce was still slow.
4. **NCCL copies through host memory here.** It logs `GPU Direct RDMA
   Disabled` on all four cards. NVIDIA's
   [porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html)
   describes host buffers as the route for RDMA on this machine. The all-reduce
   therefore depends on memory speed, and raw RDMA much less so.
5. **Memory compaction did not help:** 177.3, 175.8, 179.7 Gb/s after it.
6. **A container limited to the fast CPU cores did not help:** 179.1, 175.4,
   179.3 Gb/s.
7. **Another owner reports the same pattern.**
   [Petronella](https://petronellatech.com/blog/dgx-spark-shutdown-under-load-our-8-unit-gb10-diagnosis/)
   (2026-09-26) measured GPU reads at 262 to 263 GB/s on three units and 238 to
   242 on five. A reboot took one unit from 239.3 to 262.3. Dropping caches
   plus compaction did not help, nor did `cma=128M`. They tie the loss to
   engine launches, not to uptime.
8. **A driver reload works without a reboot, but did not raise the all-reduce**
   on the worker, which was not slow. It also left the small free blocks in
   place.
9. **A driver reload drops the 1900 MHz clock cap.** Restart
   `gpu-clock-cap.service` after it, and check the clock under load.
10. **The all-reduce can be slow while GPU copy speed is normal on both nodes:**
    median 178.1 on 2026-12-16 at 17:23, during a download on the head. Slow GPU
    memory is therefore not the only cause.
11. **The clean baseline is about 194 to 197 Gb/s**, with both nodes fresh. A
    fresh head with a worker up 3.9 days read 184.8, so the worker's state
    matters too.
12. **Thirty idle minutes do not slow the link:** 193.6 before, 196.1 after.
13. **A model server is not needed.** File work and builds took the median from
    196.1 to 177.6.
14. **Only large messages are slower.** At 64 MiB and below, slow and fast read
    about the same.
15. **Copy speed on one node does not track the slow all-reduce.** One set of
    three runs can also read about 4% low, then recover without a reboot.
16. **One server launch scattered GPU memory on both nodes and cut the GPU copy
    speed**, from about 974 to 903 Gb/s on the head and from about 940 to 910 on
    the worker. This is one launch, so it needs a repeat.
17. **Raw RDMA stays fast in the slow state with large buffers and both ways at
    once.** Two runs each, four paths added: 1 MiB 213 and 219, 64 MiB 216 and
    206, 1 GiB 203 and 203. Both ways: 1 MiB 387 and 387, 1 GiB 387 and 387.
    There is no fast-state reference yet for the sizes above 1 MiB or for both
    ways.
18. **The login screen can block a driver reload.** On the slow worker, `Xorg`
    and `gnome-shell` held the driver, and both tries failed.

## Likely, not proven

- **Fragmentation is the cause of the slow GPU memory.** Petronella infers that the driver backs GPU
  memory with unmovable kernel pages, and that each engine launch leaves small
  free blocks which the next launch uses first. Our free-block counts fit. But a
  reboot resets much more than free memory, so this is a correlation.
- **Use drives it, not time.** Known 12 and 13 fit. Which kind of work does it is
  open: file writes, network copies, builds or launches.
- **It slows decode too.** Petronella measured 4.2% for one user and 5.0% for
  32 users on one rebooted unit. We have not measured decode before and after a
  reboot.

## Unknown

| # | question | test that answers it |
|---|---|---|
| U1 | Is fragmentation the cause? | log copy speed and `/proc/pagetypeinfo` before and after each engine launch |
| U2 | Does a reload of the NVIDIA driver modules restore a **slow** node without a reboot? The reload itself works on the worker. | next time a node is slow: stop GPU users, reload, measure, and only then reboot |
| U3 | Why did the all-reduce reach only 184.8 after the second reboot, against 194.9 after the first? Copy speed was back in full. | **Mostly answered:** the worker's state matters. See known 11. |
| U4 | Does GPU throttling play a part in the slow state? Clocks under load were read only after the reboot (1891 MHz on both nodes, no throttle reason). | read clocks during a copy on a slow node |
| U5 | How much decode speed do our own stacks lose? | one stack, same prompts, before and after a reboot |
| U6 | Which earlier results are affected? | compare each run's date and launch count with the node's boot time |
| U7 | What free-memory figure marks a slow node? Petronella uses about 2 GiB of small Unmovable blocks. Our worker reads 3.1 GiB and is fast. | the log from U1 |
| U8 | Did the core limit move NCCL's proxy threads to the fast cores? The container was limited, but the thread placement was not read back. | repeat with `NCCL_DEBUG=INFO` |
| U9 | Does raw RDMA change after a reboot? It was measured only in the slow state. | **Answered:** no. Fresh 209 to 218, slow 207 to 218. |
| U10 | Does other work on the head, such as a download or a full page cache, slow the all-reduce? | repeat the gate after the download, with the cache full and then dropped |
| U11 | Which setup step brings on the slow state? | from a fresh pair: file writes alone, network copy alone, image build alone, with a full pass after each |
| U12 | Does raw RDMA slow down when it touches more memory, or in both directions at once? Not in the slow state: see known 17. | repeat the 64 MiB, 1 GiB and `-b` runs on a fresh pair |

## Effect on benchmark results

S3 (SGLang) and S4 (vLLM) in
[#1711](https://github.com/evanwtf/local-llm/issues/1711) differ by 5.3% on the
sum of medians. Petronella's decode loss is about that size, and S4 ran on the
head two to three days after its reboot. Treat that gap as unresolved until U5
and U6 are answered.

## What to do when the gate fails

This is a proposal. The standing rule in the
[operator prompt](../hardware/agent-opener-prompt.md) is still to ask the
operator to reboot the worker.

1. Run `ib_write_bw` on all four interfaces. Under about 200 Gb/s, look at the
   link: see [the cluster setup](dgx-cluster-setup.md).
2. Run the copy test below on both nodes. Read the GPU clocks while it runs.
3. Save `/proc/pagetypeinfo` and `/proc/buddyinfo` from both nodes.
4. Try the driver reload (U2) on the slower node. Restart
   `gpu-clock-cap.service`, and measure again.
5. If that fails, ask the operator to reboot the slower node.

The copy test is test 3 in
[the methods page](connectx-slowdown-methods.md#test-3-memory-copy-on-one-node).

## Log

- **2026-12-16:** slow gate investigated, head rebooted, sources checked, this
  page written. Driver reload tested on the worker.
- **2026-12-16, evening:** both nodes rebooted, clean baseline measured, slow
  state reproduced without a model server, methods page added.
