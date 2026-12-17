# DGX Spark: the ConnectX-7 IOMMU slowdown and its fix

A complete write-up for other DGX Spark owners and for NVIDIA engineers.
Tracker: [#1754](https://github.com/evanwtf/local-llm/issues/1754). Written
2026-12-16, revised 2026-12-17. The investigation log, with every reading in
the order we took it, is [`connectx-slowdown.md`](connectx-slowdown.md). The
exact commands are in
[`connectx-slowdown-methods.md`](connectx-slowdown-methods.md).

## Summary

- **Symptom.** On two DGX Sparks joined by ConnectX-7 cables, a 1 GiB NCCL
  all-reduce reads 193.6 to 196.9 Gb/s after a reboot of both nodes. Work on
  the nodes slows it: to 177.6 Gb/s after about 52 minutes of builds and file
  writes, and to medians of about 170 to 183 Gb/s over the days we watched it.
  Raw RDMA (`ib_write_bw`) stays at about 200 to 218 Gb/s the whole time.
- **Cause.** IOMMU address translation for the ConnectX-7. In the default
  `DMA-FQ` mode, the TCU of the ConnectX-7's SMMU misses about 22 to 25
  million times per test, and its TBUs about 24 to 26 million times. Of the
  TCU misses on the two TCUs we read, about 89% (head) and 90% (worker) are on
  the ConnectX-7's SMMU.
- **Fix.** Switch only the four ConnectX-7 PCI functions to the `identity`
  IOMMU mode at runtime. Every other device stays translated.
- **Result.** In an A/B/A test without a reboot, the median went from 178.1 to
  203.0 and 203.2 Gb/s (+14%). TBU misses fell to 0, TCU misses to 0.01 to
  0.26 million, and pause frames to 0. A boot service keeps the mode, and it
  passed one reboot on each node.
- **Who is affected.** Most likely any multi-node DGX Spark setup on a stock
  DGX OS image with `iommu.passthrough=0`. We tested one pair only.

## Terms

| term | meaning here |
|---|---|
| NCCL | NVIDIA Collective Communications Library: the library that runs the all-reduce |
| RDMA | Remote Direct Memory Access: one machine writes into another machine's memory through the network card |
| RoCE v2 | RDMA over Converged Ethernet, version 2 |
| GID | the RoCE address table entry that NCCL and `ib_write_bw` select by index |
| IOMMU | the unit that translates the addresses a PCIe device uses for memory access (DMA) |
| SMMU | System MMU, Arm's IOMMU. On GB10, `arm-smmu-v3.0` serves the ConnectX-7 and the other PCIe devices (NVMe, LAN, Wi-Fi). `arm-smmu-v3.1` serves the GPU |
| TLB | Translation Lookaside Buffer: a cache of recent translations. A miss costs a walk through page tables in memory |
| TCU | Translation Control Unit: the part of an SMMU that walks page tables |
| TBU | Translation Buffer Unit: a TLB near a PCIe root port. A TBU miss goes to the TCU |
| PMCG | Performance Monitor Counter Group: an SMMU counter block, read with `perf` |
| `DMA-FQ` | a translated IOMMU domain with a flush queue (lazy invalidation) |
| `identity` | an IOMMU domain with no translation: device addresses are physical addresses |
| card, function | one ConnectX-7 card per node. The card shows four PCI functions, and each function has its own IOMMU group |
| the gate | our 1 GiB two-node all-reduce test, with a pass mark of 180 Gb/s |
| head, worker | node 1 (rank 0) and node 2 (rank 1) |

## Who this affects

**Tested system** (both nodes the same, read on 2026-12-16):

| item | value |
|---|---|
| machine | 2 × NVIDIA DGX Spark (GB10), 128 GB unified memory |
| OS | Ubuntu 24.04.5 LTS (DGX OS) |
| kernel | `7.0.0-1025-nvidia`, 4 KiB pages |
| IOMMU setting | `iommu.passthrough=0`, written to `/etc/default/grub.d/iommu.cfg` by package `nv-iommu` 25.12-1 |
| GPU driver | 580.178.04, open kernel module |
| network card | ConnectX-7, firmware 28.50.1002, PCI ID `15b3:1021`, four PCI functions per node |
| link | two direct cables, no switch, four interfaces per node at 200 Gb/s each, RoCE v2, MTU 9000 |
| NCCL | 2.30.7, in `nvcr.io/nvidia/pytorch:26.07-py3` |
| GPU Direct RDMA | off. NCCL logs `GPU Direct RDMA Disabled`, so it stages all network traffic through host memory |
| GPU clock | capped at 1900 MHz; reads 1891 MHz under load |

**Why the setting matters.** This kernel is built with
`CONFIG_IOMMU_DEFAULT_PASSTHROUGH=y`, so without a boot option every device
runs untranslated. The `nv-iommu` package adds `iommu.passthrough=0`, which
puts every device in a translated domain (`DMA-FQ` on this kernel). The stock
file was on ASUS GX10 units by September 2026
([forum topic 384436](https://forums.developer.nvidia.com/t/aer-storm-on-gx10/384436)).
Another user reports that the package arrived with an update on 2026-11-10,
and that the boot message changed from `Default domain type: Passthrough` to
`Default domain type: Translated`
([forum topic 388215](https://forums.developer.nvidia.com/t/dgx-spark-kernel-7-0-0-1025-nvidia-memory-corruption-and-system-freezes/388215)).
So a pair that was fast before that package can be slower after it.

**Not tested:**

- other kernels, including the 64 KiB-page kernel;
- a switch between the nodes, or more than two nodes;
- other GB10 machines (ASUS, Dell, HP, Lenovo, MSI);
- other NCCL versions, and other engines' own NCCL builds;
- `iommu.passthrough=1` for the whole machine.

## Symptoms

1. The two-node all-reduce is slower than the link. At 1 GiB it reads about
   170 to 183 Gb/s after work on the nodes, against 202 to 204 Gb/s for the
   same pair with the fix.
2. The loss is largest at large messages. At 256 MiB, translated mode reads
   about 141 to 149 Gb/s, and `identity` reads about 190 to 192 Gb/s (medians).
3. Raw RDMA looks healthy: about 200 to 218 Gb/s with four paths added, in
   both modes.
4. A reboot of both nodes seems to help, then the speed drops again after
   work. This hides the cause, because a fresh pair passes a 180 Gb/s check.
5. Both nodes send and receive Ethernet pause frames during the all-reduce.
   With the fix there are none.

### Why `ib_write_bw` hides it (inference)

We took no SMMU counters during `ib_write_bw`, so this section is inference.
Buffer size alone does not explain it: `ib_write_bw` with 1 GiB buffers read
203.3 Gb/s twice in the slow `DMA-FQ` state. The likely difference is the
access pattern. `ib_write_bw` runs one queue pair per path over one buffer.
NCCL keeps many channels and buffers in flight at once: a `bpftrace` trace
counted 256 registrations of 4 MiB and 256 of 4.69 MiB, all mapped with 4 KiB
page entries. We infer that NCCL opens 64 channels here, but no
`NCCL_DEBUG=INFO` log confirms it (U8 in the log).

## How to check for it

### 1. Read the IOMMU mode of the ConnectX-7 functions

No root needed:

```bash
for d in /sys/bus/pci/devices/*; do
  if [ "$(cat $d/vendor)" = 0x15b3 ] && [ "$(cat $d/device)" = 0x1021 ]; then
    echo "$(basename $d) group=$(basename "$(readlink -f $d/iommu_group)") type=$(cat $d/iommu_group/type)"
  fi
done
```

On a stock image each line reads `type=DMA-FQ`. With the fix each reads
`type=identity`. On our nodes the functions are `0000:01:00.0`,
`0000:01:00.1`, `0002:01:00.0` and `0002:01:00.1`, in groups 7, 8, 10 and 11.

With this repository checked out, the same check also shows the link state:

```bash
python3 scripts/connectx_iommu.py status
```

### 2. Run the all-reduce

Use [test 1 of the methods page](connectx-slowdown-methods.md#test-1-all-reduce-the-gate).
It runs `scripts/cluster_allreduce.py` in the PyTorch 26.07 container on both
nodes at once: sizes from 1 MiB to 1 GiB, 5 warmup and 20 timed passes each,
median pass reported as bus bandwidth. Repeat it 5 to 10 times.

| state | 1 GiB median | 256 MiB median |
|---|---|---|
| `identity` | 202 to 204 Gb/s | about 190 to 192 Gb/s |
| `DMA-FQ`, both nodes just rebooted | 193.6 to 196.9 Gb/s | 154.7 Gb/s (one set of 10 runs) |
| `DMA-FQ`, after work on the nodes | about 170 to 183 Gb/s | about 141 to 149 Gb/s |

### 3. Read the SMMU counters

Run this on both nodes just before the all-reduce. It needs root. The PMCG
names are from our GB10 nodes: `13802` is the TCU of `arm-smmu-v3.0` (the
ConnectX-7's SMMU), `13882` and `138c2` are two of its TBUs, and `13002` is
the TCU of the GPU's SMMU. Each node has 17 PMCGs, and we read only these
four. List yours with `ls /sys/bus/event_source/devices/ | grep smmu`.

```bash
NIC_EV="smmuv3_pmcg_13802/tlb_miss/,smmuv3_pmcg_13802/transaction/,smmuv3_pmcg_13802/trans_table_walk_access/"
NIC_EV+=",smmuv3_pmcg_13882/tlb_miss/,smmuv3_pmcg_13882/transaction/"
NIC_EV+=",smmuv3_pmcg_138c2/tlb_miss/,smmuv3_pmcg_138c2/transaction/"
GPU_EV="smmuv3_pmcg_13002/tlb_miss/,smmuv3_pmcg_13002/transaction/"
sudo perf stat -a -x, -e "${NIC_EV},${GPU_EV}" -- sleep 16
```

The window covers the whole run, container start included, so compare counts
only between runs of the same test. A TBU miss becomes a TCU transaction, so
do not add TBU misses to TCU misses.

| reading per all-reduce run | `DMA-FQ` | `identity` |
|---|---|---|
| NIC TCU `13802` misses | about 22 to 25 million | 0.01 to 0.26 million |
| NIC TBU `13882` + `138c2` misses | about 24 to 26 million | 0 |

### 4. Read the pause frames

Take the counters before and after one all-reduce run, and subtract:

```bash
for i in enp1s0f0np0 enp1s0f1np1 enP2p1s0f0np0 enP2p1s0f1np1; do
  sudo ethtool -S $i | grep -E '(tx|rx)_global_pause:|(tx|rx)_prio[0-7]_pause:' | sed "s/^/$i /"
done
```

In `DMA-FQ` each node sent 24 to 101 pause frames per port per run, and
received 24 to 101. Both nodes send them, and one node's TX count equals the
other node's RX count on the same port: in the first `DMA-FQ` run, the head
sent 101 on one port and the worker received 101. In `identity` both counts
were 0. Two interfaces share each physical port, so each port's count shows
twice. Do not add all four.

### 5. Read the IOMMU page-table memory

```bash
grep -E '^(SecPageTables|PageTables):' /proc/meminfo
```

`SecPageTables` counts IOMMU page tables. In `DMA-FQ` it grows during
all-reduce runs. In `identity` it stays flat.

## Data

All runs are on the pair above, on 2026-12-16, with no model server running
unless the table says so. Each all-reduce reading is the median pass of one
run, in Gb/s. "Median" is the median of the runs in the row. Sources are named
under each table.

### A fresh pair, then the slowdown

| state, in order | 1 GiB median, Gb/s | runs |
|---|---|---|
| both nodes just rebooted, head GPU clock stuck at 552 MHz | 196.9 | 10 |
| both nodes rebooted again, clocks normal | 193.6 | 10 |
| after 30 idle minutes (2026-12-16T18:33:00-0500) | 196.1 | 10 |
| after an image build, about 190 GiB of file writes, a 94 GiB copy and GPU kernel compiles (2026-12-16T19:25:00-0500) | 177.6 | 10 |
| page cache dropped on both nodes | 187.6 | 8 |
| memory compacted on both nodes | 185.1 | 8 |
| after one model server start, three requests and a stop | 180.2 | 6 |

Source: [`connectx-slowdown.md`, clean baseline](connectx-slowdown.md#clean-baseline-and-a-reproduced-slowdown-2026-12-16).
Earlier slow medians, from days of uptime, were 175.9 to 183.0
([`connectx-slowdown.md`, all-reduce](connectx-slowdown.md#all-reduce-1-gib)).

The loss is at large messages only. Medians of 24 slow runs and of the 10 runs
at 193.6:

| size | slow, Gb/s | fresh, Gb/s |
|---|---|---|
| 16 MiB | 144.1 | 145.5 |
| 64 MiB | 173.6 | 172.9 |
| 256 MiB | 147.5 | 154.7 |
| 1 GiB | 179.2 | 193.6 |

Source: [`connectx-slowdown.md`, by message size](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening).

### Raw RDMA stays fast

`ib_write_bw`, host memory, four paths added, in the slow state:

| test | Gb/s |
|---|---|
| one interface at a time, 1 MiB | 109.19, 109.16, 109.17, 109.05 |
| all four, head to worker, 1 MiB / 32 MiB | 214.4 / 216.6 |
| all four, worker to head, 1 MiB / 32 MiB | 218.4 / 207.0 |
| all four, 64 MiB, two runs | 215.9, 205.8 |
| all four, 1 GiB, two runs | 203.3, 203.3 |
| both directions at once, 1 MiB, two runs | 387.3, 386.8 |

For reference, the same test read 218.36 Gb/s when we added the second cable
on 2026-09-22 ([second-cable write-up](second-cable-dgx-spark-cluster.md)).

Sources: [`connectx-slowdown.md`, raw RDMA](connectx-slowdown.md#raw-rdma-while-the-all-reduce-was-slow);
[#1754, comment of 2026-12-16 on one model server launch](https://github.com/evanwtf/local-llm/issues/1754).

### Where the TLB misses come from

Per-SMMU counters during one slow all-reduce run (1 GiB: 172.65 Gb/s):

| PMCG | head misses / transactions | worker misses / transactions |
|---|---|---|
| NIC TBU `13882` | 13.06 M / 146.97 M | 12.61 M / 146.95 M |
| NIC TBU `138c2` | 13.08 M / 147.01 M | 12.87 M / 147.00 M |
| NIC TCU `13802` | 23.91 M / 26.16 M (24.27 M walks) | 23.19 M / 25.49 M (23.53 M walks) |
| GPU TCU `13002` | 2.95 M / 4.68 M (3.47 M walks) | 2.67 M / 4.51 M (3.15 M walks) |
| sum of the four PMCGs read | 53.0 M | 51.3 M |

How to read it:

- The sum in the last row adds TBU misses to TCU misses, and those overlap.
  The two NIC TBUs missed 26.14 M times on the head. The NIC TCU took
  26.16 M transactions. Each TBU miss is one TCU lookup.
- Compare TCU to TCU. Of the TCU misses on the two TCUs we read, the NIC's
  share is 89% on the head (23.91 of 26.86 M) and 90% on the worker
  (23.19 of 25.86 M). Of the page-table walks, it is 87.5% and 88%.
- 13 of the 17 PMCGs on each node were not read. `arm-smmu-v3.0` also serves
  the NVMe drive, the LAN card and the Wi-Fi card, so the NIC TCU count can
  include a little of their traffic.
- In the audit's `DMA-FQ` runs (below), the NIC TCU's share of these two TCUs
  read 82% to 89%.

A `bpftrace` trace of `ib_umem_get`, `iommu:map` and `arm_lpae_map_pages`
showed NCCL's buffers mapped as 4 KiB entries, with no 2 MiB blocks. That
trace and the raw counters of this run have no saved log; the numbers come
from the issue comment.

Sources: [`connectx-slowdown.md`, section 2](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening);
[#1754, per-SMMU comment of 2026-12-16](https://github.com/evanwtf/local-llm/issues/1754).

### Memory layout changes that did not help

Each row ran in the slow state, on both nodes. None of them moved the
all-reduce or the NIC TCU misses.

| change | 1 GiB median, Gb/s | head NIC TCU misses |
|---|---|---|
| 24 GiB of GPU memory held, to use up the small free blocks | 172.0 | not read |
| control after release | 173.5 | not read |
| 4 GiB of host memory held | 169.7 | 24.55 M |
| `transparent_hugepage/enabled=always` | 171.7 | 22.44 M |
| GPU and host memory held together | 169.6 | 24.18 M |

Source: [`connectx-slowdown.md`, section 1](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening).

### First fix test

No reboot, the default gate, slow state:

| state | 1 GiB median, Gb/s | 256 MiB median | NIC TBU misses, head / worker | NIC TCU misses, head / worker | `SecPageTables`, head / worker |
|---|---|---|---|---|---|
| `DMA-FQ`, slow | 174.4 (3 runs) | 144.7 | 25.4 M / 25.8 M | 23.2 M / 23.3 M | 27.4 / 33.4 MiB |
| `DMA-FQ`, new domains (`DMA-FQ` → `DMA` → `DMA-FQ`) | 180.8 (6 runs: 174.5 to 184.7) | 145.1 | 24.9 M / 24.3 M | 23.0 M / 22.2 M | 15.9 → 19.0 / 18.2 → 21.6 MiB |
| `identity` | 203.4 (10 runs, 202.4 to 204.2) | 190.7 | 0 / 0 | 0.013 M / 0.014 M | 11.6 / 14.1 MiB |
| `identity`, after a full two-node model server start, three requests and a stop | 203.1 (6 runs) | 190.8 | 0 / 0 | 0.027 M / 0.031 M | 13.7 / 14.1 MiB |

Source: [`connectx-slowdown.md`, section 3](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening).

### Independent A/B/A test

A second agent repeated the test from scratch, from
2026-12-16T21:57:00-0500 to 2026-12-16T22:30:00-0500. No reboot. The worker
was controlled over its LAN interface. The arms ran in this order:

| arm | 1 GiB runs, Gb/s | median | 256 MiB median |
|---|---|---|---|
| A `identity` | 203.1, 202.6, 204.3, 203.7, 201.8, 202.9 | 203.0 | 192.2 |
| B `DMA-FQ`, new domains | 180.1, 175.4, 175.7, 182.8, 176.0, 180.6 | 178.1 | 145.6 |
| C `DMA-FQ`, 16 channels, 1 MiB buffers | 205.0, 205.7, 206.0, 206.0 | 205.9 | 200.6 |
| B2 `DMA-FQ`, default again | 179.0, 176.0, 183.8 | 179.0 | 148.7 |
| D `identity` again | 202.1, 203.1, 203.8, 203.2, 203.6, 201.9 | 203.2 | 191.8 |

Counters per run (the first 4 runs of A, B, C and D, and all 3 of B2):

| arm | NIC TBU misses, head / worker | NIC TCU misses, head / worker | GPU TCU misses, head / worker | pause frames per port, each way |
|---|---|---|---|---|
| A | 0 / 0 | 0.01–0.26 M / 0.01–0.02 M | 2.8–3.2 M / 3.3–3.6 M | 0 |
| B | 24.6–25.7 M / 24.2–25.4 M | 22.2–23.4 M / 21.9–23.3 M | 2.9–3.4 M / 3.7–4.8 M | 24 to 101 |
| C | 17.2–18.8 M / 18.3–19.3 M | 0.11–0.14 M / 0.47–1.64 M | 0.6–0.8 M / 0.9 M | 0 |
| B2 | 24.5–24.9 M / 24.1–25.2 M | 22.3–22.7 M / 21.8–22.9 M | 3.0–3.3 M / 4.0–4.7 M | 37 to 87 |
| D | 0 / 0 | 0.01 M / 0.01 M | 2.8–3.1 M / 3.3–4.1 M | 0 |

Other readings in the same test:

- `SecPageTables` stayed at 12.5 to 13.5 MiB in A and D. In B it grew from
  17.0 to 20.3 MiB on the head and from 17.6 to 21.1 MiB on the worker over 6
  runs. The growth slowed from 2.3 / 2.7 MiB in the first run to 0.1 / 0.2 MiB
  in the sixth.
- Raw RDMA, 4 paths, 3 runs each way. Head to worker: 215.7, 215.8, 216.7 in
  `identity`, against 206.0, 203.4, 197.6 in `DMA-FQ`. Worker to head: 206.5,
  215.8, 211.8 in `identity`, against 216.3, 214.5, 213.2 in `DMA-FQ`. So
  `DMA-FQ` read lower in one direction here.
- GPU clock 1891 MHz with no throttle reason on both nodes after each arm. No
  new SMMU, `mlx5` or `swiotlb` faults in `dmesg`. RoCE sequence, timeout and
  retry counters read 0.
- The head's single-node GPU copy read 922.6 to 925.6 Gb/s in both modes, so
  the mode does not change it.

Sources: [`connectx-slowdown.md`, known 23](connectx-slowdown.md#known);
[#1754, audit comment of 2026-12-16](https://github.com/evanwtf/local-llm/issues/1754).

### The NCCL workaround

Shrink NCCL's staging buffers, in the slow `DMA-FQ` state. One run per row
first. This sweep has no saved raw log; the numbers come from the issue
comment:

| NCCL setting | 64 MiB | 256 MiB | 1 GiB | NIC TCU misses, head / worker |
|---|---|---|---|---|
| `NCCL_MAX_NCHANNELS=32` | 157.1 | 151.8 | 177.1 | 21.56 M / 23.38 M |
| `NCCL_MAX_NCHANNELS=16` | 155.2 | 161.2 | 184.9 | 22.68 M / 20.69 M |
| `NCCL_MAX_NCHANNELS=8` | 175.1 | 192.4 | 198.8 | 10.88 M / 6.53 M |
| `NCCL_BUFFSIZE=1048576` | 173.5 | 188.7 | 200.7 | 10.87 M / 11.57 M |
| 16 channels and `NCCL_BUFFSIZE=1048576` | 187.7 | 198.9 | 204.1 | 1.33 M / 0.26 M |

Then 3 runs per row. The counters in this table come from one run per row:

| NCCL setting | 1 GiB runs | median | 256 MiB median | 64 MiB median | NIC TCU misses, head / worker |
|---|---|---|---|---|---|
| default | 173.3, 174.4, 174.8 | 174.4 | 144.7 | 171.4 | 23.16 M / 23.33 M |
| `NCCL_BUFFSIZE=1048576` | 198.7, 199.1, 198.6 | 198.7 | 191.6 | 175.8 | 11.24 M / 12.47 M |
| `NCCL_MIN_NCHANNELS=16`, `NCCL_MAX_NCHANNELS=16`, `NCCL_BUFFSIZE=1048576` | 205.4, 205.0, 205.8 | 205.4 | 199.1 | 190.7 | 1.42 M / 0.35 M |

Sources: [`connectx-slowdown.md`, section 2](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening);
[#1754, comment of 2026-12-16 on the NCCL working set](https://github.com/evanwtf/local-llm/issues/1754).

### The boot service across a reboot

The boot service was installed on both nodes, then each node rebooted once,
worker first, from 2026-12-16T23:00:00-0500 to 2026-12-16T23:13:00-0500.

| after | 1 GiB, Gb/s | 256 MiB, Gb/s | functions in `identity`, after kernel start | Docker active, after kernel start: before the service / with it |
|---|---|---|---|---|
| worker reboot | 203.8, 203.4, 203.9 | 191.3, 193.2, 192.2 | 35.9 s | 12.9 s / 36.9 s |
| head reboot | 203.2, 204.1, 203.9 | 189.9, 195.3, 197.0 | 37.2 s | 14.4 s / 39.3 s |

NIC TBU misses and pause frames were 0 in all six runs. The GPU clock under
load read 1891 MHz with no throttle reason on both nodes.

Sources: [`connectx-slowdown.md`, log](connectx-slowdown.md#log);
[#1754, boot service comment of 2026-12-16](https://github.com/evanwtf/local-llm/issues/1754).

## Root cause

**Proven by the data above:**

1. Translation for the ConnectX-7 limits the default all-reduce. The
   `identity` A/B/A test shows it: A and D read 203.0 and 203.2, B and B2 read
   178.1 and 179.0. The NIC TBU misses and the pause frames go to 0 with
   `identity` and come back with `DMA-FQ`.
2. The link and the cables are not the limit. Raw RDMA reaches 197.6 to
   218.4 Gb/s in both modes.
3. The GPU and its SMMU are not the limit. GPU TCU misses are about 3 to 5
   million per run in both modes. Changes to GPU memory layout did not move the
   all-reduce.
4. Page-table memory growth in `DMA-FQ` is not the main cost. New `DMA-FQ`
   domains start small and still read 178.1 (arm B) and 180.8.

**Inference, not proven:**

- The smaller NCCL staging set works on the same layer. It cut the NIC TCU
  misses from about 23 M to 0.35 to 1.64 M and removed the pause frames. But
  it is a different change from `identity`, and its result does not prove the
  same mechanism:
  - Arm C (205.9) read higher than `identity` with default NCCL (203.0 and
    203.2). We did not run the same NCCL setting in `identity`.
  - Arm C still had 17.2 to 19.3 M NIC TBU misses per run.
  - `NCCL_MAX_NCHANNELS=16` alone left the TCU misses at 22.68 / 20.69 M.
- The miss counts partly fit this reading: NCCL's working set fits in the NIC
  TCU's TLB only with both 16 channels and 1 MiB buffers. We do not know the
  TLB's size on GB10.
- The pause frames come from the NIC's receive side, which stalls on page-table
  walks and pushes back on the sender. We did not measure the stall directly.
- A fresh pair in `DMA-FQ` has the same cost, but smaller. We have no
  per-SMMU reading from a fresh boot (see the unknowns).

## Solution

### a. Switch the ConnectX-7 functions to `identity` at runtime

The kernel lets you change a group's domain type only while no driver is bound
to the device in it. So, for each of the four ConnectX-7 functions: unbind
`mlx5_core`, write `identity` to the group's `type` file, and bind `mlx5_core`
again.

> **CAUTION:** Each fabric link drops for about 2 s in turn. Some path is down
> for about 15 s per node, and the command takes about 17 s. Stop every
> process that uses the card first. Connect to the node over its LAN
> interface, not over the fabric.

**Check your SSH path.** On the node, run:

```bash
echo "$SSH_CONNECTION"
ip -br -4 addr show
```

The third field of `SSH_CONNECTION` is the address that you connected to. It
must not be an address on any of the four ConnectX-7 interfaces. If it is, the
session drops for about 15 s during the switch. The script still finishes,
because it ignores SIGHUP, but you lose your view of it.

**Check that nothing holds an RDMA device.** No output means idle. `fuser`
cannot see a process inside a container, so read the fd links:

```bash
sudo find /proc/[0-9]*/fd -lname '/dev/infiniband/*' 2>/dev/null
```

**Use the script.** [`scripts/connectx_iommu.py`](../scripts/connectx_iommu.py)
uses only the Python standard library, so run it with the system `python3`:

```bash
python3 scripts/connectx_iommu.py status                  # read only
sudo python3 scripts/connectx_iommu.py set --mode identity
sudo python3 scripts/connectx_iommu.py set --mode DMA-FQ    # revert
```

Before it changes anything, the script:

- finds the functions by PCI ID `15b3:1021`, so it does not touch the LAN card
  or the GPU;
- refuses if a group holds more than one device, if a function's DMA mask is
  not 64 bits, or if a function is bound to a driver other than `mlx5_core`;
- refuses if any process holds `/dev/infiniband/*`. It reads `/proc/*/fd`, so
  it sees processes in containers. Without root it refuses, because it cannot
  see other users' files;
- with `--expect-devices N`, refuses if it finds a different number of
  functions;
- changes nothing, and unbinds nothing, if every function already has the
  mode.

While it switches a function, the script:

- ignores SIGHUP, SIGTERM and SIGINT, so a dropped SSH session or a stop
  request does not leave a function with no driver;
- binds the driver again even if the mode write fails, and tries the bind a
  second time after 2 s;
- stops after the first failure, so it does not take down the next link.

After the switch, it waits up to 8 s and then checks each function:

- the IOMMU mode and the driver;
- link state `up`, MTU 9000, and speed of at least 200000 Mb/s;
- that GID index 3 has the type `RoCE v2`. It checks the type only, not the
  address in the entry.

`--skip-link-verify` turns off the link and GID checks. If your MTU or GID index
differs, change the constants at the top of the script. Check the GID table yourself
with `show_gids`. An NVIDIA moderator wrote in forum topic 384436 that a move
from GID index 3 to 4 "is expected behavior when a RoCE port resets and the
GID table is rebuilt on the next link-up". A check of the GID's address, not
only its type, is a possible improvement to the script.

The script does not check your SSH path. Our Ansible role does: it refuses to
run when the SSH session arrives on a ConnectX address.

**By hand, if you cannot use the script.** This does the same switch with
fewer checks. Run it inside `tmux`, or under `setsid` or `nohup`, so a
dropped session does not stop it between the unbind and the bind. It runs in
its own `bash`, so a failed check stops the script and not your login shell.
If a write fails after the unbind, the `trap` binds the driver again.

```bash
sudo bash -s <<'EOF'
set -euo pipefail
DRV=/sys/bus/pci/drivers/mlx5_core
for dev in 0000:01:00.0 0000:01:00.1 0002:01:00.0 0002:01:00.1; do
  grp=$(basename "$(readlink -f "/sys/bus/pci/devices/$dev/iommu_group")")
  # Stop if the group holds another device, or the function cannot reach all memory.
  [ "$(ls "/sys/kernel/iommu_groups/$grp/devices" | wc -l)" -eq 1 ]
  [ "$(cat "/sys/bus/pci/devices/$dev/dma_mask_bits")" -eq 64 ]
  [ "$(cat "/sys/kernel/iommu_groups/$grp/type")" = identity ] && continue
  echo "If this stops, bind the driver again with: echo $dev > $DRV/bind"
  trap "echo $dev > $DRV/bind || true" ERR
  echo "$dev" > "$DRV/unbind"
  echo identity > "/sys/kernel/iommu_groups/$grp/type"
  echo "$dev" > "$DRV/bind"
  trap - ERR
done
EOF
```

Use your own PCI addresses: find them with the check in
[step 1](#1-read-the-iommu-mode-of-the-connectx-7-functions). Then confirm
that each function reads `identity`, and that each link is back at 200 Gb/s
with MTU 9000 and RoCE v2 on your GID index. The
[methods page](connectx-slowdown-methods.md#fix-connectx-7-nic-iommu-identity-mode-no-reboot)
has the read-back commands.

### b. Keep the mode across reboots

A reboot returns the functions to `DMA-FQ`.
[`connectx-iommu-identity.service`](../hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service)
sets `identity` at each boot:

- It runs after NetworkManager. It first runs `nm-online -s`, which waits up
  to 30 s for NetworkManager to finish its startup. The wait gives the LAN
  time to come up, so a hang in the switch is less likely to cut off remote
  access.
- It runs before Docker, so no engine container can hold the card during the
  switch. This is order only: Docker still starts if the unit fails.
- It runs a root-owned copy of the script from `/usr/local/sbin`, with
  `python3 -I`. A root service must not run a script from a user's checkout.
- It passes `--expect-devices 4`, so a function that does not appear fails
  the unit.
- It passes `--skip-link-verify`. On a direct cable, a peer that is off has no
  carrier, so a link check would fail the unit although the mode was set.
  Check the links with `status` or the all-reduce.
- It has no stop command. A stop or a shutdown does not drop the links.

Install on each node, from the root of this repository, with every engine
stopped and over the LAN interface:

```bash
sudo install -o root -g root -m 644 scripts/connectx_iommu.py /usr/local/sbin/connectx_iommu.py
sudo install -o root -g root -m 644 \
  hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service \
  /etc/systemd/system/connectx-iommu-identity.service
sudo systemctl daemon-reload
sudo systemctl enable --now connectx-iommu-identity.service
systemctl status --no-pager connectx-iommu-identity.service
```

The unit assumes four ConnectX-7 functions. Change `--expect-devices` if yours
differs.

We install the same two files with an Ansible role. It downloads each file at a
pinned commit, checks its sha256, and refuses to run over a fabric
connection.

### c. The no-root workaround

If you cannot change the IOMMU mode, set these in the environment of every
NCCL process (for a container, `-e` on `docker run`):

```bash
NCCL_BUFFSIZE=1048576
NCCL_MIN_NCHANNELS=16
NCCL_MAX_NCHANNELS=16
```

In `DMA-FQ` this read 205.4 and 205.9 Gb/s at 1 GiB, against 174.4 and 178.1
for the default. `NCCL_BUFFSIZE=1048576` alone read 198.7.

We tested this only with the all-reduce test above, on two nodes. We did not
test:

- small messages, such as the 16 to 64 KiB all-reduces of tensor-parallel
  decode;
- a model server, or any engine's own NCCL build;
- more than two nodes, or a switch.

Test small sizes before you rely on it.

### d. Revert

With every engine stopped, on each node, over the LAN interface:

```bash
sudo systemctl disable --now connectx-iommu-identity.service
sudo /usr/bin/python3 -I /usr/local/sbin/connectx_iommu.py set --mode DMA-FQ
sudo rm /etc/systemd/system/connectx-iommu-identity.service /usr/local/sbin/connectx_iommu.py
sudo systemctl daemon-reload
```

A stop of the unit alone does not change the mode. Without the unit, the next
reboot also returns the functions to `DMA-FQ`. The script accepts the modes
`identity`, `DMA-FQ` and `DMA` only, not `auto`.

## Risks

- **The NIC loses DMA isolation.** In `identity` mode the ConnectX-7 can reach
  all of memory. A fault in the card's firmware or driver is no longer
  contained. The Linux documentation for the `type` file says `identity` gives
  "Maximum performance but zero protection"
  ([sysfs-kernel-iommu_groups](https://raw.githubusercontent.com/torvalds/linux/master/Documentation/ABI/testing/sysfs-kernel-iommu_groups)).
  RDMA peers are still limited by memory registration. For two machines that
  you own, on direct cables, we accept this. On a shared fabric or with peers
  you do not trust, do not use it.
- **The IOMMU stops reporting stray NIC writes.** With translation on, a bad
  DMA address from the card is a logged fault. In `identity` it is silent
  memory corruption. The gist below makes the same point: "Under bypass you
  get no report when a driver DMAs somewhere it should not". This matters more
  on kernel `7.0.0-1025-nvidia`, which has open reports of memory corruption
  on DGX Spark:
  [forum topic 388215](https://forums.developer.nvidia.com/t/dgx-spark-kernel-7-0-0-1025-nvidia-memory-corruption-and-system-freezes/388215)
  ("repeated kernel-memory corruption and system freezes after updating to
  kernel 7.0.0-1025-nvidia") and
  [forum topic 391815](https://forums.developer.nvidia.com/t/dgx-spark-on-7-0-0-1025-nvidia-bursts-of-sigsegv-sigbus-in-unrelated-userspace-processes-host-containers-memtester-passes/391815)
  ("We see what looks like silent memory corruption on one DGX Spark running
  7.0.0-1025-nvidia."). Nothing links those reports to the NIC. But if you see
  corruption, switch back to `DMA-FQ` before you debug it.
- **NVIDIA's guidance points both ways.** `nv-iommu` sets
  `iommu.passthrough=0` from the `dgx_spark` entry of its platform
  configuration. One NVIDIA moderator called global `iommu.passthrough=1` "the
  recommended setting" (forum topic 384436). NVIDIA has not commented on
  `identity` for the NIC only. This fix leaves translation on for every other
  device.
- **A re-enumeration reverts the mode.** After you reseat a cable, NVIDIA's
  hot-plug service removes the PCI functions and scans for them again. They
  come back in `DMA-FQ`. Read `status` and restart the unit.
- **A switch under load breaks the links.** Unbinding `mlx5_core` while a job
  holds the card can hang or abort that job. The script refuses in that case.
  A hand-run unbind does not.
- **Docker starts later.** Docker now waits for the switch. On our nodes it
  became active 36.9 s and 39.3 s after kernel start, against 12.9 s and
  14.4 s before: about 24 to 25 s later.

## Prior work, and how this differs

- **NVIDIA forum topic 384436** ([AER Storm on GX10](https://forums.developer.nvidia.com/t/aer-storm-on-gx10/384436),
  2026-09-26). An ASUS GX10 owner, on a 6.17 kernel, wrote: "`iommu.passthrough=0`
  (the stock `/etc/default/grub.d/iommu.cfg`) caps ConnectX-7 DMA at ~13 Gb/s
  per PCIe function." With `iommu.passthrough=1` they measured "~112 Gb/s per
  function and ~196 Gb/s across both (`ib_write_bw`)", and wrote that it "cut
  prefill time-to-first-token ~27%" for two-node serving. NVIDIA moderator
  zneill replied on 2026-09-28: "iommu.passthrough=1 throughput improvement is
  expected (SMMU translation overhead on Arm with large RDMA MRs — this is the
  recommended setting)". This is likely the same layer, translation for the
  NIC. It may be a different mechanism: there `ib_write_bw` and even TCP were
  slow, at about 13 Gb/s. The fix there is global, at boot.
- **A GB10 IOMMU write-up** ([gist by randomvariable](https://gist.github.com/randomvariable/2cbbdd18069454470e0a315e07b0cfbb)).
  It measures SMMU costs on one Spark, mostly on the GPU path. It argues
  against global passthrough, which it calls "Measurement A/B only, not a
  setting." It also says: "If you need isolation for some devices and speed
  for one, the surgical form is a per-group `identity` write, not a global
  flag". It does not apply that to the NIC or measure NCCL.
- **[@fuminori_rakuda on X](https://x.com/fuminori_rakuda/status/2115945224614936958)**
  (2026-10-29). Prefill on four Sparks ran at half speed for about three days.
  He wrote: "原因はdgx1〜3のIOMMU設定（`iommu.passthrough=0`）らしい。" ("The cause
  seems to be the IOMMU setting, `iommu.passthrough=0`, on dgx1 to dgx3.")
- **NCCL tuning on Sparks.** [@FT_IOxCS on X](https://x.com/FT_IOxCS/status/2114376735718355411)
  (2026-10-25, four Sparks and a switch) found that "64 channels were simply too
  aggressive for the medium-size AllReduce path" and set
  `NCCL_MAX_NCHANNELS=8`. The
  [dgx-spark-networking NCCL profiles](https://github.com/christopherowen/dgx-spark-networking/blob/main/docs/nccl.md)
  already combine a 1 MiB buffer with a channel cap: at most 8 channels, or
  exactly 4. They note that "A 256 KiB buffer hurt bulk traffic." Neither ties
  the buffer or channel count to SMMU misses.
- **GPU-side SMMU page tables.** [@christopherowen on X](https://x.com/christopherowen/status/2128020389724876998)
  (2026-12-02): "Every second boot was 1.2% slower. The cause: page tables that
  never die." That is the GPU's SMMU and memory layout, not the NIC.
- **The same mechanism on x86.** Farshin, Rizzo, Elmeleegy and Kostić,
  "Overcoming the IOTLB wall for multi-100-Gbps Linux-based networking",
  PeerJ Computer Science, 2023 ([doi:10.7717/peerj-cs.1385](https://doi.org/10.7717/peerj-cs.1385)).
  They measured a "throughput drop (up to 20% compared to the no-IOMMU case in
  our experiments)" at 200 Gbps.

**What is new here,** as far as we found:

1. A translation cost that shows in NCCL while `ib_write_bw` stays at full
   speed. The GX10 report above saw a slow NIC in every test. Here a 180 Gb/s
   check passes on a fresh pair, so the fault hides.
2. Counter evidence: per-SMMU PMCG readings that put about 89% to 90% of the
   TCU misses of the two TCUs we read on the ConnectX-7's SMMU, with pause
   frames, and an `identity` A/B/A test that removes both.
3. A fix for the NIC only, at runtime, with no reboot. The GPU, the LAN card
   and every other device stay translated.
4. A tie between NCCL's buffer and channel settings and the NIC's SMMU
   misses. The settings themselves are not new (see dgx-spark-networking
   above).
5. A boot service that keeps the fix, tested with one reboot per node.

## Unknowns

- **Why a fresh pair is faster in `DMA-FQ`** (U3 in the log). A fresh pair
  reads 193.6 to 196.9 Gb/s. New `DMA-FQ` domains on a pair that has done work
  read 174.5 to 184.7. So the age of the IOMMU domain does not explain it. We
  have no per-SMMU reading from a fresh boot.
  - *Ruled out on this kernel:* the Arm page-table contiguous hint (CONT)
    bit, which lets 16 adjacent 4 KiB entries share one TLB entry. The kernel
    config `/boot/config-7.0.0-1025-nvidia` has no
    `CONFIG_IOMMU_IO_PGTABLE_CONTIG_HINT`. Mainline `io-pgtable-arm.c` at
    v7.0 has no contiguous-hint support, and the NIC's mappings go through
    `arm_lpae_map_pages` in that file. A patch to add the hint was posted in
    June 2026; the [reply on LKML](https://lkml.iu.edu/2607.0/07142.html)
    pushes back on it.
  - *Not tested:* with less fragmented memory, the SMMU can map more of
    NCCL's buffers with 2 MiB blocks. Our trace in the slow state found none.
  - *Not tested:* page-table walks are faster when the page tables sit close
    together in memory, which is more likely on a fresh node.
  - A per-SMMU counter reading right after a fresh boot, with the page-size
    trace, would tell these apart.
- **Long runs under load.** The longest test in `identity` is one model server
  start with three requests, then the all-reduce tests.
- **Both nodes booting together.** We rebooted one node at a time.
- **A separate GPU copy slowdown.** On both nodes, GPU-to-GPU copy speed fell
  after one model server start: from about 974 to about 903 Gb/s on the head,
  and from about 940 to about 910 Gb/s on the worker. That is a GPU memory
  layout effect, and this fix does not change it. Details are in the
  [log](connectx-slowdown.md#known), items 16, 19 and 22.

## Reproduce

The [methods page](connectx-slowdown-methods.md) has every command, version
and parameter. The core A/B, on two Sparks with no engine running:

1. Set the variables in
   [Set these first](connectx-slowdown-methods.md#set-these-first) on both
   nodes, with your own fabric addresses.
2. Read the mode on both nodes
   ([step 1](#1-read-the-iommu-mode-of-the-connectx-7-functions)).
3. Run the all-reduce
   ([test 1](connectx-slowdown-methods.md#test-1-all-reduce-the-gate)) at
   least 3 times, with the SMMU counters
   ([step 3](#3-read-the-smmu-counters)) and the pause counters
   ([step 4](#4-read-the-pause-frames)).
4. Switch both nodes to the other mode, over the LAN interface:
   `sudo python3 scripts/connectx_iommu.py set --mode identity`, or
   `--mode DMA-FQ`.
5. Read the mode again, then repeat step 3.
6. Switch back and repeat step 3 once more, to see the effect reverse.

## Links

- Tracker: [#1754](https://github.com/evanwtf/local-llm/issues/1754)
- Investigation log: [`connectx-slowdown.md`](connectx-slowdown.md)
- Methods: [`connectx-slowdown-methods.md`](connectx-slowdown-methods.md)
- Script: [`scripts/connectx_iommu.py`](../scripts/connectx_iommu.py)
- Boot unit: [`connectx-iommu-identity.service`](../hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service)
- Pull requests: [#1758](https://github.com/evanwtf/local-llm/pull/1758)
  (measurements and fix), [#1759](https://github.com/evanwtf/local-llm/pull/1759)
  (the script), [#1760](https://github.com/evanwtf/local-llm/pull/1760) (the
  container-aware busy check, and the audit),
  [#1761](https://github.com/evanwtf/local-llm/pull/1761) (the boot service),
  [#1762](https://github.com/evanwtf/local-llm/pull/1762) (the reboot test)
