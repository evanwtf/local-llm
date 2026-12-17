# The ConnectX slowdown: what we know and what we do not

Tracker: [#1754](https://github.com/evanwtf/local-llm/issues/1754). Last
updated: 2026-12-16. All times are EST.

**The finished write-up** (problem, data, fix, risks, prior work):
[`dgx-spark-connectx-iommu.md`](dgx-spark-connectx-iommu.md). This page is
the investigation log.

**How to repeat the tests:** [exact commands, versions and
parameters](connectx-slowdown-methods.md).

**The symptom.** The all-reduce between the two Sparks loses speed, and a
reboot of both nodes brings it back: about 194 to 197 Gb/s fresh, about 178
slow. The two nodes share a
direct cable with no switch, so the link itself has no reason to vary.

**The short answer.** Two separate mechanisms were present and have now been
separated:

1. **The ConnectX all-reduce slowdown (194–197 → ~172 Gb/s) — solved without a
   reboot.** ~94% of all SMMU TLB misses during the gate occur on the
   ConnectX-7 NIC SMMU (`arm-smmu-v3.0`), not the GPU SMMU. Default NCCL opens
   64 channels with 4–4.69 MiB host staging buffers mapped as 4 KiB SMMU PTEs,
   triggering ~23–24 M TCU page-table walks per gate and Ethernet pause frames
   (`SecPageTables` also grows, from 11.9 / 13.8 MiB fresh to 27.4 / 33.4
   MiB). Why a fresh pair is faster in the same `DMA-FQ` mode is still open (U3). Switching only the four ConnectX-7 singleton IOMMU
   groups to `identity` (unbind `mlx5_core`, write `identity`, rebind) cuts NIC
   SMMU TBU misses to **0**, drops pause frames to **0**, raises the unmodified
   1 GiB gate from 174.4 to **203.4 Gb/s** (256 MiB from 144.7 to **190.7
   Gb/s**) at zero memory cost, and held at **203.1 Gb/s** through a full
   two-node model server launch, inference, and shutdown. A userspace-only
   fallback (`NCCL_BUFFSIZE=1048576`, optionally with 16 channels) also reaches
   **198.7–205.4 Gb/s** in `DMA-FQ`.
2. **The single-node GPU-to-GPU copy slowdown (~985 → ~905 Gb/s) — separate
   mechanism.** The NVIDIA open driver allocates GPU memory in 64 KiB
   (`order=4`) `Unmovable` chunks, and Linux hands out the smallest fitting
   free blocks first. Draining `Unmovable` orders 4–9 with 24 GiB of GPU
   ballast restores 2 MiB contiguity to 99.4% / 99.0% and GPU copy speed to
   987.0 / 990.8 Gb/s across processes, yet leaves the `DMA-FQ` all-reduce
   unchanged at 172.0 Gb/s. Neither `drop_caches` + `compact_memory` nor a
   96 GiB `vm.nr_hugepages` cycle clears those `Unmovable` scraps.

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

### Ballast isolation, per-SMMU breakdown, and non-reboot fixes, 2026-12-16 evening

All measurements below ran with both nodes in the post-launch slow state (no
reboot). GPU clocks under load (`copyload.py`) were checked in each pass and
read **1891 MHz** with `0x0000000000000000` (no throttle reasons) on both nodes.

**1. GPU ballast recovers single-node GPU copy, not the all-reduce.**

Repeated 3× per size (`ballast_copy.py`, 1 GiB `d2d` copy, Gb/s):

| ballast | head new tensors (3 runs, median) | head first ballast pair (median) | worker new tensors (3 runs, median) | worker first ballast pair (median) |
|---|---|---|---|---|
| 0 GiB | 910.4, 912.1, 912.4 (**912.1**) | — | 906.7, 871.5, 900.9 (**900.9**) | — |
| 4 GiB | 969.0, 967.0, 964.8 (**967.0**) | 905.3, 911.5, 910.7 (**910.7**) | 961.2, 913.4, 963.7 (**961.2**) | 860.3, 903.8, 906.3 (**903.8**) |
| 8 GiB | 966.5, 965.2, 971.0 (**966.5**) | 912.6, 911.8, 909.4 (**911.8**) | 973.2, 971.3, 966.3 (**971.3**) | 907.8, 865.8, 907.4 (**907.4**) |
| 16 GiB | 978.7, 975.9, 976.5 (**976.5**) | 913.7, 910.2, 910.6 (**910.6**) | 984.4, 983.6, 987.4 (**984.4**) | 858.9, 907.8, 908.1 (**907.8**) |

In a separate container while `hold.py 24` held 24 GiB of GPU memory on both
nodes (`Unmovable` orders 4–9 drained to 0–1 blocks):
- `copybw.py` (3 runs): head `d2d` **987.0** (`987.0, 988.0, 985.8`) vs control
  **911.5** (`911.5, 912.0, 910.9`); worker `d2d` **990.8** (`990.8, 941.5,
  993.9`) vs control **904.0** (`902.5, 906.0, 904.0`). `d2h`/`h2d` stayed
  ~374 Gb/s.
- `contig.sh`: 64 KiB blocks in full 2 MiB regions rose from 0.0% to **99.4%**
  (head) and **99.0%** (worker).

Yet the unmodified 1 GiB all-reduce did not move under GPU ballast, host
(`Movable`) ballast, `THP=always`, or combined GPU + host ballast:

| test (both nodes) | 1 GiB all-reduce runs (Gb/s) | median (Gb/s) | 256 MiB median | head NIC TCU `13802` misses | head GPU TCU `13002` misses |
|---|---|---|---|---|---|
| 24 GiB GPU ballast (`hold.py 24`) | 172.3, 172.7, 171.3, 173.1, 171.6, 168.8 | **172.0** | 143.9 | — | — |
| control after releasing GPU ballast | 172.1, 173.2, 172.7, 175.3, 173.7, 174.6 | **173.5** | 147.8 | — | — |
| 4 GiB host ballast (`hold_host.py 4`, `Movable` <2 MiB: 0.00 / 0.02 GiB) | 169.0, 169.7, 167.9, 171.5, 170.1, 169.7 | **169.7** | 141.3 | 24.55 M | 1.51 M |
| control after releasing host ballast | 172.3, 176.1, 173.1 | **173.1** | 145.6 | — | — |
| `transparent_hugepage/enabled=always` | 171.5, 174.1, 171.9, 172.0, 170.6, 171.1 | **171.7** | 145.9 | 22.44 M | 3.77 M |
| control after restoring `madvise` | 174.5, 170.7, 173.8 | **173.8** | 147.8 | — | — |
| combined 24 GiB GPU + 4 GiB host ballast | 170.3, 168.1, 169.4, 169.7 | **169.6** | 143.7 | 24.18 M | 1.50 M |

**2. Per-SMMU PMCG breakdown and NCCL working-set test.**

Separating the ConnectX-7 NIC SMMU (`arm-smmu-v3.0`, PMCGs `13802/13882/138c2`)
from the GB10 GPU SMMU (`arm-smmu-v3.1`, PMCG `13002`) during a slow gate
(172.65 Gb/s) showed ~94% of SMMU TLB misses hit the NIC SMMU:
- Head NIC SMMU: `13882` 13.06 M / 146.97 M txns, `138c2` 13.08 M / 147.01 M
  txns, TCU `13802` **23.91 M** misses (24.27 M walks). GPU TCU `13002`: 2.95 M
  misses. Total: 53.0 M (vs 42.8 M fresh).
- Worker NIC SMMU: `13882` 12.61 M / 146.95 M, `138c2` 12.87 M / 147.00 M, TCU
  `13802` **23.19 M** misses (23.53 M walks). GPU TCU `13002`: 2.67 M. Total:
  51.3 M (vs 42.5 M fresh).
- `bpftrace` on `ib_umem_get`, `iommu:map`, and `arm_lpae_map_pages` showed
  NCCL registers 256 × 4 MiB and 256 × 4.69 MiB buffers mapped as **4 KiB**
  SMMU PTEs (2.51 M × 4 KiB, zero 2 MiB blocks; even under `hold_host.py 4`,
  565 calls >= 2 MiB had `iova` and `paddr` misaligned mod 2 MiB, leaving 3.34 M
  × 4 KiB and only 8 × 2 MiB blocks).

Shrinking NCCL's staging working set in the slow `DMA-FQ` state (3 runs per
arm, Gb/s):

| NCCL setting | 1 GiB (3 runs, median) | 256 MiB median | 64 MiB median | head NIC TCU `13802` | worker NIC TCU `13802` |
|---|---|---|---|---|---|
| default control (64 ch, 4 MiB) | 173.3, 174.4, 174.8 (**174.4**) | 144.7 | 171.4 | 23.16 M | 23.33 M |
| `NCCL_BUFFSIZE=1048576` | 198.7, 199.1, 198.6 (**198.7**) | 191.6 | 175.8 | 11.24 M | 12.47 M |
| `NCCL_MIN/MAX_NCHANNELS=16` + `NCCL_BUFFSIZE=1048576` | 205.4, 205.0, 205.8 (**205.4**) | 199.1 | 190.7 | 1.42 M | 0.35 M |

**3. ConnectX-7 NIC IOMMU reset and `identity` passthrough (unmodified gate).**

| state (no reboot, unmodified gate) | 1 GiB runs (Gb/s) | median | 256 MiB median | NIC TBU misses (head / worker) | NIC TCU `13802` (head / worker) | `SecPageTables` (head / worker) |
|---|---|---|---|---|---|---|
| slow baseline (`DMA-FQ`) | 173.3, 174.4, 174.8 | **174.4** | 144.7 | 25.4 M / 25.8 M | 23.2 M / 23.3 M | 27.4 / 33.4 MiB |
| after NIC IOMMU reset (`DMA-FQ → DMA → DMA-FQ`) | 181.1, 182.5, 174.5, 177.4, 184.7, 180.5 | **180.8** | 145.1 | 24.9 M / 24.3 M | 23.0 M / 22.2 M | 15.9→19.0 / 18.2→21.6 MiB |
| **ConnectX-7 groups `7, 8, 10, 11` set to `identity`** | 202.4, 203.9, 203.8, 202.4, 204.2, 202.7, 203.3, 203.4, 203.8, 203.4 | **203.4** | **190.7** | **0 / 0** | **0.013 M / 0.014 M** | **11.6 / 14.1 MiB** |
| **same, after full 1214 model launch + 3 requests + stop** | 203.0, 202.6, 202.9, 203.1, 203.7, 203.1 | **203.1** | **190.8** | **0 / 0** | **0.027 M / 0.031 M** | **13.7 / 14.1 MiB** |

Under `identity`:
- `ethtool -S` pause-frame deltas across a 1 GiB gate dropped from +78–91 TX
  and +19–20 RX pause frames per port (`DMA-FQ`) to **0** on all four ports.
- Raw RDMA (`ib_write_bw`, 1 MiB, 4 paths added): head→worker **218.16 Gb/s**,
  worker→head **204.33 Gb/s**. Zero `dmesg` IOMMU or `mlx5` errors on either
  node.
- Single-node GPU copy stayed slow after the launch (`908.7, 907.7, 908.7` head
  and `894.0, 896.7, 895.5` worker; `Unmovable` < 2 MiB rose to 13.46 / 11.65
  GiB), while the all-reduce stayed at **203.1 Gb/s**.

**4. Non-reboot memory-fragmentation candidates (single-node GPU copy).**

| step (both nodes, after launch) | head `d2d` 3 runs (median) | worker `d2d` 3 runs (median) | `in_full_2MiB` (head / worker) | `Unmovable` < 2 MiB (head / worker) |
|---|---|---|---|---|
| baseline under `identity` | 917.0, 911.6, 911.4 (**911.6**) | 898.8, 897.6, 897.3 (**897.6**) | — | 10.82 / 8.71 GiB |
| `drop_caches=3` + 3× `compact_memory` | 912.6, 913.3, 911.8 (**912.6**) | 896.5, 899.1, 898.3 (**898.3**) | 0.0% / 0.0% | 11.14 / 9.01 GiB |
| `vm.nr_hugepages=48000` (96 GiB) → `0` | 913.3, 914.5, 912.5 (**913.3**) | 898.0, 865.9, 897.3 (**897.3**) | 0.0% / 0.0% | 11.08 / 8.71 GiB |

Reserving and freeing 96 GiB of 2 MiB huge pages converted ~87 GiB of >= 2 MiB
free `Unmovable` pageblocks back to `Movable` (~98 GiB free `Movable`), but
could not clear the ~11 / 8.7 GiB of `Unmovable` scraps because Linux
compaction cannot migrate `Unmovable` pages. Inspecting the installed open
driver source (`nvidia-580.178.04`, `nvidia/nv-vm.c` and `nvidia/nv.c`)
confirms `nv_alloc_system_pages` allocates `GFP_KERNEL` (`Unmovable`) at
`order=4` (64 KiB); RM exposes `RMSysmemPageSize` / `RMAllowSysmemLargePages` /
`RmEnableLargePageSizeSysmemDefault`, which require a driver reload (`gdm` stop
or reboot) to test.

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
19. **The ConnectX all-reduce slowdown and the single-node GPU copy slowdown
    are separate mechanisms.** Draining `Unmovable` orders 4–9 (`hold.py 24`)
    completely restores GPU 2 MiB contiguity (99.4% / 99.0%) and GPU copy speed
    (987.0 / 990.8 Gb/s) across processes, yet leaves the `DMA-FQ` all-reduce
    at 172.0 Gb/s. Conversely, switching the four ConnectX-7 NICs to `identity`
    restores the unmodified all-reduce to 203.1–203.4 Gb/s while GPU copy stays
    at ~900–912 Gb/s.
20. **ConnectX-7 NIC SMMU (`arm-smmu-v3.0`) TLB thrashing causes the all-reduce
    slowdown, and `identity` mode on groups `7, 8, 10, 11` eliminates it without
    a reboot.** ~94% of SMMU misses hit the NIC SMMU (~23–24 M TCU walks per
    gate). Resetting the NIC `DMA-FQ` domains frees 11.5 / 15.2 MiB of
    `SecPageTables` (head / worker) and
    recovers 174.4 → 180.8 Gb/s; switching the four 64-bit-DMA ConnectX-7
    functions to `identity` drops NIC TBU misses and Ethernet pause frames to 0,
    reaches **203.4 Gb/s** on the unmodified gate, and holds at **203.1 Gb/s**
    after a full 1214 model server launch and shutdown.
21. **Shrinking NCCL's staging working set works even in `DMA-FQ`.**
    `NCCL_BUFFSIZE=1048576` reaches **198.7 Gb/s** median (head TCU misses
    23.2 M → 11.2 M); adding `NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16`
    reaches **205.4 Gb/s** median (TCU misses → 1.42 M head / 0.35 M worker).
22. **Neither `drop_caches` + `compact_memory` nor a 96 GiB `vm.nr_hugepages`
    cycle clears `Unmovable` GPU memory scraps.** Both leave `in_full_2MiB` at
    0.0% and single-node `d2d` copy at ~913 / 898 Gb/s.
23. **An independent A/B/A run confirms the `identity` fix, but not the aging
    explanation** (2026-12-16 22:00, no reboot, default gate unless noted):

    | arm, in order | 1 GiB runs (Gb/s) | median | 256 MiB median | NIC TCU misses per run | pause frames per port, per run |
    |---|---|---|---|---|---|
    | `identity` | 203.1, 202.6, 204.3, 203.7, 201.8, 202.9 | 203.0 | 192.2 | 0.01–0.26 M | 0 |
    | `DMA-FQ`, new domains | 180.1, 175.4, 175.7, 182.8, 176.0, 180.6 | 178.1 | 145.6 | 21.9–23.4 M | 24–101 |
    | `DMA-FQ`, 16 channels, 1 MiB buffers | 205.0, 205.7, 206.0, 206.0 | 205.9 | 200.6 | 0.11–1.64 M | 0 |
    | `DMA-FQ`, default again | 179.0, 176.0, 183.8 | 179.0 | 148.7 | 21.8–22.9 M | 37–87 |
    | `identity` again | 202.1, 203.1, 203.8, 203.2, 203.6, 201.9 | 203.2 | 191.8 | 0.01 M | 0 |

    New domains start with small page tables and still read about 178, against
    193.6 to 196.9 for a fresh pair. So `identity` removes a cost that `DMA-FQ`
    has from the start. What makes that cost grow after a boot is not known.
    `SecPageTables` growth slowed from 2.3 / 2.7 MiB in the first gate to 0.1 /
    0.2 MiB in the sixth (head / worker).

## Likely, not proven

- **Fragmentation is the cause of the slow single-node GPU copy (proven for
  copy, not the all-reduce).** Repeated 3× `ballast_copy.py` and cross-process
  `hold.py 24` prove that `Unmovable` order 4–8 fragmentation directly causes
  the ~985 → ~905 Gb/s `d2d` copy loss, independent of a reboot.
- **Single-node GPU copy fragmentation may also slow decode.** Petronella
  measured 4.2% for one user and 5.0% for 32 users on one rebooted unit. We
  have not measured decode before and after a reboot (U5).

## Unknown

| # | question | test that answers it |
|---|---|---|
| U1 | Is fragmentation the cause? | **Answered and separated:** `Unmovable` order 4–8 fragmentation causes the single-node GPU copy loss (proven by cross-process `hold.py 24`); ConnectX-7 NIC SMMU (`arm-smmu-v3.0`, `DMA-FQ`) TLB misses limit the all-reduce (eliminated by NIC `identity` mode or smaller NCCL staging buffers). |
| U2 | Does a reload of the NVIDIA driver modules restore single-node GPU copy speed on a slow node without a reboot? | stop GPU users (including `gdm`, with operator approval), reload, measure `copybw.py` and `pagetype.sh`, or test RM registry keys (`RMSysmemPageSize` / `RMAllowSysmemLargePages`) |
| U3 | Why did the all-reduce reach only 184.8 after the second reboot, against 194.9 after the first? Copy speed was back in full. | **Open again (2026-12-16 audit).** An old `DMA-FQ` domain does not explain it: new domains on both nodes still read 175.4 to 183.8 (known 23). No per-SMMU reading exists from a fresh boot. Test: per-SMMU counters right after a reboot, then after each setup step. |
| U4 | Does GPU throttling play a part in the slow state? | **Answered:** no. Clocks under load (`copyload.py`) read 1891 MHz with `0x0000000000000000` (no throttle reasons) on both nodes across every slow-state pass. |
| U5 | How much decode speed do our own stacks lose from single-node GPU memory fragmentation? | one stack, same prompts, before and after a reboot (with ConnectX-7 `identity` active in both) |
| U6 | Which earlier results are affected? | compare each run's date and launch count with the node's boot time |
| U7 | What free-memory figure marks a slow GPU copy state? Petronella uses about 2 GiB of small Unmovable blocks. Our worker reads 3.1 GiB and is fast. | log `copybw.py` and `/proc/pagetypeinfo` around each engine launch |
| U8 | Did the core limit move NCCL's proxy threads to the fast cores? | repeat with `NCCL_DEBUG=INFO` (lower priority now that NIC `identity` restores 203 Gb/s) |
| U9 | Does raw RDMA change after a reboot? | **Answered:** no. Fresh 209 to 218, slow 207 to 218, `identity` 204 to 218. |
| U10 | Does other work on the head, such as a download or a full page cache, slow the all-reduce? | repeat the gate with the cache full and dropped (with `identity` active) |
| U11 | Which setup step ages the `DMA-FQ` NIC IOMMU domain or creates `Unmovable` scraps? | from a fresh pair: file writes alone, network copy alone, image build alone, logging `SecPageTables`, `pagetype.sh`, and `copybw.py` after each |
| U12 | Does raw RDMA slow down when it touches more memory, or in both directions at once? Not in the slow state: see known 17. | repeat the 64 MiB, 1 GiB and `-b` runs on a fresh pair |
| U13 | Should ConnectX-7 `identity` mode be persisted at boot (e.g. via a systemd unit or udev rule), while keeping `iommu.passthrough=0` for all other devices? | **Answered:** yes, operator decision 2026-12-16, by [`connectx-iommu-identity.service`](../hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service) on both nodes. Installed, and tested with one reboot per node: the gate read 203.2 to 204.1 Gb/s in six runs. |

## Effect on benchmark results

S3 (SGLang) and S4 (vLLM) in
[#1711](https://github.com/evanwtf/local-llm/issues/1711) differ by 5.3% on the
sum of medians. Petronella's decode loss is about that size, and S4 ran on the
head two to three days after its reboot. Treat that gap as unresolved until U5
and U6 are answered.

## What to do when the gate fails

The standing rule is in the
[operator prompt](../hardware/agent-opener-prompt.md) (step 2b; operator,
2026-12-16). The healthy `status` on each node is four rows, each `identity`,
`up/200000M/mtu9000` and `RoCE v2`. Check it every time, not only after a failed
gate: a fresh pair on `DMA-FQ` reads 193 to 197 and passes, then slows down.

1. Check that the GPU clock cap is active and reads ~1891 MHz under load
   ([test 4](connectx-slowdown-methods.md#test-4-gpu-clock-under-load)).
2. Run `uv run python scripts/connectx_iommu.py status` on both nodes. If a card
   is not `identity`, stop only the engines that you started. Run
   `sudo systemctl restart connectx-iommu-identity.service` on each node
   ([install](connectx-slowdown-methods.md#keep-it-across-reboots)). Connect to
   the worker over the LAN interface, not the fabric link. The script refuses
   and changes nothing while any process holds the cards. If it names a PID that
   is not yours, ask the operator.
3. Read `status` again on both nodes and wait until all four rows are healthy.
   Then run the gate. Expect ~202–204 Gb/s.
4. If the unit is missing or fails, fewer than four functions are listed, or a
   link stays down, report that to the operator. Do not restart in a loop.
5. If root changes are unavailable for a given run, a userspace-only workaround
   is `NCCL_BUFFSIZE=1048576` (optionally with `NCCL_MIN_NCHANNELS=16
   NCCL_MAX_NCHANNELS=16`), which reaches ~199–205 Gb/s even in `DMA-FQ`.
6. If the gate is under 180 with all rows healthy on both nodes, run
   `ib_write_bw` on all four interfaces; under ~200 Gb/s, check the link
   ([cluster setup](dgx-cluster-setup.md)). Then ask the operator for a reboot.
7. If single-node GPU copy speed (`copybw.py`,
   [test 3](connectx-slowdown-methods.md#test-3-memory-copy-on-one-node)) is
   under ~930 Gb/s, save `/proc/pagetypeinfo`; draining `Unmovable` orders 4–9
   restores copy speed, whereas `drop_caches` + `compact_memory` and
   `vm.nr_hugepages` cycles do not.

## Log

- **2026-12-16:** slow gate investigated, head rebooted, sources checked, this
  page written. Driver reload tested on the worker.
- **2026-12-16, evening:** both nodes rebooted, clean baseline measured, slow
  state reproduced without a model server, methods page added.
- **2026-12-16, late evening:** separated GPU copy fragmentation from the
  ConnectX all-reduce slowdown; isolated ConnectX-7 NIC SMMU (`arm-smmu-v3.0`)
  TLB thrashing; verified ConnectX-7 `identity` IOMMU mode (174.4 → 203.4 Gb/s
  unmodified gate, held at 203.1 Gb/s through a full 1214 model server launch
  and stop) and NCCL working-set fallback (198.7–205.4 Gb/s in `DMA-FQ`).
- **2026-12-16, 22:00:** independent audit. Fix confirmed, U3 open again,
  `SecPageTables` figures corrected (kB had been divided by 1000), and the RDMA
  guard in `scripts/connectx_iommu.py` fixed to see containers.
- **2026-12-16, after the audit:** the operator approved `identity` at boot on
  both nodes (U13). Unit file added, and the rule for a failed gate changed.
- **2026-12-16, 23:00:** the boot service installed on both nodes, then one
  reboot per node, worker first. Each node set all four cards to `identity`
  without help, 35.9 s (worker) and 37.2 s (head) after the kernel start. Gate
  after the worker reboot: 203.8, 203.4, 203.9 Gb/s. After the head reboot:
  203.2, 204.1, 203.9. NIC TBU misses and pause frames were 0, and the GPU clock
  under load was 1891 MHz on both. Docker now starts at about 37 to 39 s, not 13
  to 14 s, because it waits for the switch.
