# DGX Spark: the ConnectX-7 IOMMU slowdown and its fix

A complete write-up for other DGX Spark owners and for NVIDIA engineers.
Tracker: [#1754](https://github.com/evanwtf/local-llm/issues/1754). Written
2026-12-16. The investigation log, with every reading in the order we took it,
is [`connectx-slowdown.md`](connectx-slowdown.md). The exact commands are in
[`connectx-slowdown-methods.md`](connectx-slowdown-methods.md).

## Summary

- **Symptom.** On two DGX Sparks joined by ConnectX-7 cables, a 1 GiB NCCL
  all-reduce reads 193.6 to 196.9 Gb/s after a reboot of both nodes. After
  hours of normal work it reads about 170 to 181 Gb/s. Raw RDMA
  (`ib_write_bw`) stays at about 200 to 218 Gb/s the whole time.
- **Cause.** IOMMU address translation for the network card. In the default
  `DMA-FQ` mode, about 94% of all SMMU TLB misses during the test come from the
  ConnectX-7's SMMU. Its TCU alone misses 21.8 to 23.4 million times per test.
- **Fix.** Switch only the four ConnectX-7 PCI functions to the `identity`
  IOMMU mode at runtime. Every other device stays translated.
- **Result.** In an A/B/A test without a reboot, the median went from 178.1 to
  203.0 and 203.2 Gb/s (+14%). The misses fell to 0, and pause frames fell to 0.
  A boot service keeps the mode, and it passed one reboot on each node.
- **Who is affected.** Most likely any multi-node DGX Spark setup on a stock
  DGX OS image with `iommu.passthrough=0`. We tested one pair only.

## Terms

| term | meaning here |
|---|---|
| IOMMU | the unit that translates the addresses a PCIe device uses for memory access (DMA) |
| SMMU | Arm's IOMMU (System MMU). GB10 has one for the ConnectX-7 (`arm-smmu-v3.0`) and one for the GPU (`arm-smmu-v3.1`) |
| TLB | the SMMU's cache of recent translations. A miss costs a walk through page tables in memory |
| TCU, TBU | parts of an SMMU. The TCU walks page tables; each TBU caches translations near a PCIe root port |
| PMCG | the SMMU's performance counter group, read with `perf` |
| `DMA-FQ` | a translated IOMMU domain with a flush queue (lazy invalidation). The default on this kernel |
| `identity` | an IOMMU domain with no translation: device addresses are physical addresses |
| RoCE v2 | RDMA over Converged Ethernet, version 2 |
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

**Why the setting matters.** A DGX OS update adds `nv-iommu`, which turns
translation on for every device. A user in the NVIDIA forum reports that the package arrived
on 2026-11-10 and changed the boot message from `Default domain type:
Passthrough` to `Default domain type: Translated`
([forum topic 388215](https://forums.developer.nvidia.com/t/dgx-spark-kernel-7-0-0-1025-nvidia-memory-corruption-and-system-freezes/388215)).
So a pair that was fast before that update can be slower after it.

**Not tested:**

- other kernels, including the 64 KiB-page kernel;
- a switch between the nodes, or more than two nodes;
- other GB10 machines (ASUS, Dell, HP, Lenovo, MSI);
- other NCCL versions, and other engines' own NCCL builds;
- `iommu.passthrough=1` for the whole machine.

## Symptoms

1. The two-node all-reduce is slower than the link. At 1 GiB it reads about
   170 to 181 Gb/s, against 202 to 204 Gb/s for the same pair with the fix.
2. The loss is largest at large messages. At 256 MiB, translated mode reads
   about 141 to 149 Gb/s, and `identity` reads about 190 to 192 Gb/s (medians).
3. Raw RDMA looks healthy: about 200 to 218 Gb/s with four paths added, in
   both modes.
4. A reboot of both nodes seems to help, then the speed drops again after some
   hours of work. This hides the cause, because a fresh pair passes a 180 Gb/s
   check.
5. The NIC sends Ethernet pause frames during the all-reduce. With the fix it
   sends none.

### Why `ib_write_bw` hides it

`ib_write_bw` sends one 1 MiB buffer again and again. Its translations stay in
the SMMU's TLB. NCCL's default on this pair opens 64 channels. It registers
256 buffers of 4 MiB and 256 of 4.69 MiB in host memory, and the SMMU maps
them with 4 KiB page entries. That working set does not fit in the TLB, so the
SMMU walks page tables for most accesses.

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
uv run python scripts/connectx_iommu.py status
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
| `DMA-FQ`, after some hours of work | about 170 to 181 Gb/s | about 141 to 149 Gb/s |

### 3. Read the SMMU counters

Run this on both nodes just before the all-reduce. It needs root. The PMCG
names are from our GB10 nodes: `13802` is the TCU of the ConnectX-7's SMMU,
`13882` and `138c2` are its TBUs, and `13002` is the GPU SMMU's TCU. List
yours with `ls /sys/bus/event_source/devices/ | grep smmu`.

```bash
NIC_EV="smmuv3_pmcg_13802/tlb_miss/,smmuv3_pmcg_13802/transaction/,smmuv3_pmcg_13802/trans_table_walk_access/"
NIC_EV+=",smmuv3_pmcg_13882/tlb_miss/,smmuv3_pmcg_13882/transaction/"
NIC_EV+=",smmuv3_pmcg_138c2/tlb_miss/,smmuv3_pmcg_138c2/transaction/"
GPU_EV="smmuv3_pmcg_13002/tlb_miss/,smmuv3_pmcg_13002/transaction/"
sudo perf stat -a -x, -e "${NIC_EV},${GPU_EV}" -- sleep 16
```

The window covers the whole run, container start included, so compare counts
only between runs of the same test.

| reading per all-reduce run | `DMA-FQ` | `identity` |
|---|---|---|
| NIC TCU `13802` misses | 21.8 to 23.4 million | 0.01 to 0.26 million |
| NIC TBU `13882` + `138c2` misses | 24.1 to 25.7 million | 0 |

### 4. Read the pause frames

Take the counters before and after one all-reduce run, and subtract:

```bash
for i in enp1s0f0np0 enp1s0f1np1 enP2p1s0f0np0 enP2p1s0f1np1; do
  sudo ethtool -S $i | grep -E '(tx|rx)_global_pause:|(tx|rx)_prio[0-7]_pause:' | sed "s/^/$i /"
done
```

In `DMA-FQ` we counted 24 to 101 pause frames per port per run. In `identity`
we counted 0. Two interfaces share each physical port, so each port's count
shows twice. Do not add all four.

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
| after 30 idle minutes | 196.1 | 10 |
| after an image build, about 190 GiB of file writes, a 94 GiB copy and kernel compiles | 177.6 | 10 |
| page cache dropped on both nodes | 187.6 | 8 |
| memory compacted on both nodes | 185.1 | 8 |
| after one model server start, three requests and a stop | 180.2 | 6 |

Source: [`connectx-slowdown.md`, clean baseline](connectx-slowdown.md#clean-baseline-and-a-reproduced-slowdown-2026-12-16).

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
| healthy reference, all four | 218.36 |

Sources: [`connectx-slowdown.md`, raw RDMA](connectx-slowdown.md#raw-rdma-while-the-all-reduce-was-slow);
[#1754, comment of 2026-12-16 on one model server launch](https://github.com/evanwtf/local-llm/issues/1754).

### Where the TLB misses come from

Per-SMMU counters during one slow all-reduce run (1 GiB: 172.65 Gb/s):

| PMCG | head misses / transactions | worker misses / transactions |
|---|---|---|
| NIC TBU `13882` | 13.06 M / 146.97 M | 12.61 M / 146.95 M |
| NIC TBU `138c2` | 13.08 M / 147.01 M | 12.87 M / 147.00 M |
| NIC TCU `13802` | 23.91 M (24.27 M walks) | 23.19 M (23.53 M walks) |
| GPU TCU `13002` | 2.95 M | 2.67 M |
| all SMMUs | 53.0 M | 51.3 M |

About 94% of the misses are on the ConnectX-7's SMMU. A `bpftrace` trace of
`ib_umem_get`, `iommu:map` and `arm_lpae_map_pages` showed NCCL's buffers mapped
as 4 KiB entries, with no 2 MiB blocks. That trace has no saved raw log.

Source: [`connectx-slowdown.md`, section 2](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening).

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
| `DMA-FQ`, new domains (`DMA-FQ` → `DMA` → `DMA-FQ`) | 180.8 (6 runs) | 145.1 | 24.9 M / 24.3 M | 23.0 M / 22.2 M | 15.9 → 19.0 / 18.2 → 21.6 MiB |
| `identity` | 203.4 (10 runs, 202.4 to 204.2) | 190.7 | 0 / 0 | 0.013 M / 0.014 M | 11.6 / 14.1 MiB |
| `identity`, after a full two-node model server start, three requests and a stop | 203.1 (6 runs) | 190.8 | 0 / 0 | 0.027 M / 0.031 M | 13.7 / 14.1 MiB |

Source: [`connectx-slowdown.md`, section 3](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening).

### Independent A/B/A test

A second agent repeated the test from scratch on 2026-12-16 between 21:57 and
22:30 EST. No reboot. The worker was controlled over its LAN interface. The
arms ran in this order:

| arm | 1 GiB runs, Gb/s | median | 256 MiB median |
|---|---|---|---|
| A `identity` | 203.1, 202.6, 204.3, 203.7, 201.8, 202.9 | 203.0 | 192.2 |
| B `DMA-FQ`, new domains | 180.1, 175.4, 175.7, 182.8, 176.0, 180.6 | 178.1 | 145.6 |
| C `DMA-FQ`, 16 channels, 1 MiB buffers | 205.0, 205.7, 206.0, 206.0 | 205.9 | 200.6 |
| B2 `DMA-FQ`, default again | 179.0, 176.0, 183.8 | 179.0 | 148.7 |
| D `identity` again | 202.1, 203.1, 203.8, 203.2, 203.6, 201.9 | 203.2 | 191.8 |

Counters per run (the first 4 runs of A, B, C and D, and all 3 of B2):

| arm | NIC TBU misses, head / worker | NIC TCU misses, head / worker | GPU TCU misses, head / worker | pause frames per port |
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
- Raw RDMA, 4 paths, 3 runs each way, head to worker then back: `identity`
  215.7, 215.8, 216.7 and 206.5, 215.8, 211.8; `DMA-FQ` 206.0, 203.4, 197.6 and
  216.3, 214.5, 213.2.
- GPU clock 1891 MHz with no throttle reason on both nodes after each arm. No
  SMMU, `mlx5` or `swiotlb` faults in `dmesg`. RoCE sequence, timeout and retry
  counters read 0.
- The head's single-node GPU copy read 922.6 to 925.6 Gb/s in both modes, so
  the mode does not change it.

Sources: [`connectx-slowdown.md`, known 23](connectx-slowdown.md#known);
[#1754, audit comment of 2026-12-16](https://github.com/evanwtf/local-llm/issues/1754).

### The NCCL workaround

Shrink NCCL's staging buffers, in the slow `DMA-FQ` state. One run per row
first:

| NCCL setting | 64 MiB | 256 MiB | 1 GiB | NIC TCU misses, head / worker |
|---|---|---|---|---|
| `NCCL_MAX_NCHANNELS=32` | 157.1 | 151.8 | 177.1 | 21.56 M / 23.38 M |
| `NCCL_MAX_NCHANNELS=16` | 155.2 | 161.2 | 184.9 | 22.68 M / 20.69 M |
| `NCCL_MAX_NCHANNELS=8` | 175.1 | 192.4 | 198.8 | 10.88 M / 6.53 M |
| `NCCL_BUFFSIZE=1048576` | 173.5 | 188.7 | 200.7 | 10.87 M / 11.57 M |
| 16 channels and `NCCL_BUFFSIZE=1048576` | 187.7 | 198.9 | 204.1 | 1.33 M / 0.26 M |

Then 3 runs per row:

| NCCL setting | 1 GiB runs | median | 256 MiB median | 64 MiB median | NIC TCU misses, head / worker |
|---|---|---|---|---|---|
| default (64 channels, 4 MiB) | 173.3, 174.4, 174.8 | 174.4 | 144.7 | 171.4 | 23.16 M / 23.33 M |
| `NCCL_BUFFSIZE=1048576` | 198.7, 199.1, 198.6 | 198.7 | 191.6 | 175.8 | 11.24 M / 12.47 M |
| `NCCL_MIN_NCHANNELS=16`, `NCCL_MAX_NCHANNELS=16`, `NCCL_BUFFSIZE=1048576` | 205.4, 205.0, 205.8 | 205.4 | 199.1 | 190.7 | 1.42 M / 0.35 M |

Sources: [`connectx-slowdown.md`, section 2](connectx-slowdown.md#ballast-isolation-per-smmu-breakdown-and-non-reboot-fixes-2026-12-16-evening);
[#1754, comment of 2026-12-16 on the NCCL working set](https://github.com/evanwtf/local-llm/issues/1754).

### The boot service across a reboot

The boot service was installed on both nodes, then each node rebooted once,
worker first, on 2026-12-16 between 23:00 and 23:13 EST.

| after | 1 GiB, Gb/s | 256 MiB, Gb/s | cards in `identity`, after kernel start | Docker active, after kernel start: before the service / with it |
|---|---|---|---|---|
| worker reboot | 203.8, 203.4, 203.9 | 191.3, 193.2, 192.2 | 35.9 s | 12.9 s / 36.9 s |
| head reboot | 203.2, 204.1, 203.9 | 189.9, 195.3, 197.0 | 37.2 s | 14.4 s / 39.3 s |

NIC TBU misses and pause frames were 0 in all six runs. The GPU clock under
load read 1891 MHz with no throttle reason on both nodes.

Sources: [`connectx-slowdown.md`, log](connectx-slowdown.md#log);
[#1754, boot service comment of 2026-12-16](https://github.com/evanwtf/local-llm/issues/1754).

## Root cause

**Proven by the data above:**

1. The ConnectX-7's SMMU limits the default all-reduce. Two unrelated changes
   remove the loss: `identity` mode for the NIC, and a smaller NCCL staging
   set. Each change also removes the NIC TCU misses and the pause frames. The
   effect reverses both ways in the A/B/A test.
2. The link, the cables and the NIC are not the limit. Raw RDMA runs at full
   speed in both modes.
3. The GPU and its SMMU are not the limit. GPU SMMU misses are about 3 to 5
   million per run in both modes. Changes to GPU memory layout did not move the
   all-reduce.
4. Page-table memory growth in `DMA-FQ` is not the main cost. New `DMA-FQ`
   domains start small and still read 178.1 (arm B) and 180.8.

**Inference, not proven:**

- The pause frames are the NIC's receive side stalling on page-table walks and
  pushing back on the sender. We did not measure the stall directly.
- The 1 MiB buffer and 16-channel setting works because NCCL's working set
  then fits in the TCU's cache of translations. The miss counts fit this
  reading, but we do not know the TLB's size on GB10.
- A slow all-reduce on a fresh pair is the same mechanism at a lower cost. We
  have no per-SMMU reading from a fresh boot (see the unknowns).

## Solution

### a. Switch the ConnectX-7 functions to `identity` at runtime

The kernel lets you change a group's domain type only while no driver is bound
to the device in it. So, for each of the four ConnectX-7 functions: unbind
`mlx5_core`, write `identity` to the group's `type` file, and bind `mlx5_core`
again.

> **CAUTION:** Each fabric link drops for about 2 s in turn. Some path is down
> for about 15 s per node, and the command takes about 17 s. Stop every
> process that uses the cards first. Connect to the node over its LAN
> interface, not over the fabric.

Check that nothing holds an RDMA device. No output means idle. `fuser` cannot
see a process inside a container, so read the fd links:

```bash
sudo find /proc/[0-9]*/fd -lname '/dev/infiniband/*' 2>/dev/null
```

Then, on each node:

```bash
set -euo pipefail
for dev in 0000:01:00.0 0000:01:00.1 0002:01:00.0 0002:01:00.1; do
  grp=$(basename "$(readlink -f "/sys/bus/pci/devices/$dev/iommu_group")")
  # Stop if the group holds another device, or the card cannot reach all memory.
  [ "$(ls "/sys/kernel/iommu_groups/$grp/devices" | wc -l)" -eq 1 ]
  [ "$(cat "/sys/bus/pci/devices/$dev/dma_mask_bits")" -eq 64 ]
  if [ "$(cat "/sys/kernel/iommu_groups/$grp/type")" != "identity" ]; then
    echo "$dev" | sudo tee /sys/bus/pci/drivers/mlx5_core/unbind >/dev/null
    echo identity | sudo tee "/sys/kernel/iommu_groups/$grp/type" >/dev/null
    echo "$dev" | sudo tee /sys/bus/pci/drivers/mlx5_core/bind >/dev/null
  fi
done
```

Use your own PCI addresses: find them with the check in
[step 1](#1-read-the-iommu-mode-of-the-connectx-7-functions). Then confirm
that each function reads `identity`, and that each link is back at 200 Gb/s
with MTU 9000 and RoCE v2 on your GID index. The
[methods page](connectx-slowdown-methods.md#fix-connectx-7-nic-iommu-identity-mode-no-reboot)
has the read-back commands.

**The script.** [`scripts/connectx_iommu.py`](../scripts/connectx_iommu.py)
does the same switch with more checks. It uses only the Python standard
library.

```bash
uv run python scripts/connectx_iommu.py status                  # read only
sudo uv run python scripts/connectx_iommu.py set --mode identity
sudo uv run python scripts/connectx_iommu.py set --mode DMA-FQ    # revert
```

Before it changes anything, the script:

- finds the cards by PCI ID `15b3:1021`, so it does not touch the LAN card or
  the GPU;
- refuses if a group holds more than one device, if a card's DMA mask is not
  64 bits, or if a card is bound to a driver other than `mlx5_core`;
- refuses if any process holds `/dev/infiniband/*`. It reads `/proc/*/fd`, so
  it sees processes in containers. Without root it refuses, because it cannot
  see other users' files;
- with `--expect-devices N`, refuses if it finds a different number of cards;
- changes nothing, and unbinds nothing, if every card already has the mode.

While it switches a card, the script:

- ignores SIGHUP, SIGTERM and SIGINT, so a dropped SSH session or a stop
  request does not leave a card with no driver;
- binds the driver again even if the mode write fails, and tries the bind a
  second time after 2 s;
- stops after the first failure, so it does not take down the next link.

After the switch, it reads back the mode, the driver, the link state, the
speed, the MTU and the RoCE v2 GID type.

The script does not check how you are connected. That check is yours. Our
Ansible role refuses to run when the SSH session arrives on a ConnectX
address.

### b. Keep the mode across reboots

A reboot returns the cards to `DMA-FQ`.
[`connectx-iommu-identity.service`](../hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service)
sets `identity` at each boot:

- It runs after NetworkManager, and waits up to 30 s for the LAN, so a hang in
  the switch does not cut off remote access.
- It runs before Docker, so no engine container can hold the cards during the
  switch. This is order only: Docker still starts if the unit fails.
- It runs a root-owned copy of the script from `/usr/local/sbin`, with
  `python3 -I`. A root service must not run a script from a user's checkout.
- It passes `--expect-devices 4`, so a card that does not appear fails the
  unit.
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
```

A stop of the unit alone does not change the mode. Without the unit, the next
reboot also returns the cards to `DMA-FQ`.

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
  get no report when a driver DMAs somewhere it should not". This matters more on kernel `7.0.0-1025-nvidia`, which
  has open reports of memory corruption on DGX Spark:
  [forum topic 388215](https://forums.developer.nvidia.com/t/dgx-spark-kernel-7-0-0-1025-nvidia-memory-corruption-and-system-freezes/388215)
  ("repeated kernel-memory corruption and system freezes after updating to
  kernel 7.0.0-1025-nvidia") and
  [forum topic 391815](https://forums.developer.nvidia.com/t/dgx-spark-on-7-0-0-1025-nvidia-bursts-of-sigsegv-sigbus-in-unrelated-userspace-processes-host-containers-memtester-passes/391815)
  ("We see what looks like silent memory corruption on one DGX Spark running
  7.0.0-1025-nvidia."). Nothing links those reports to the NIC. But if you see
  corruption, switch back to `DMA-FQ` before you debug it.
- **NVIDIA chose translation on purpose.** `nv-iommu` sets it from the
  `dgx_spark` entry of its platform configuration. NVIDIA has not said why on
  that page. This fix leaves the setting in place for every other device.
- **A re-enumeration reverts the mode.** After you reseat a cable, NVIDIA's
  hot-plug service removes the PCI functions and scans for them again. They
  come back in `DMA-FQ`. Read `status` and restart the unit.
- **A switch under load breaks the links.** Unbinding `mlx5_core` while a job
  holds the cards can hang or abort that job. The script refuses in that case.
  A hand-run unbind does not.
- **Docker starts later.** Docker now waits for the switch. On our nodes it
  became active 36.9 s and 39.3 s after kernel start, against 12.9 s and
  14.4 s before: about 24 to 25 s later.

## Prior work, and how this differs

- **NVIDIA forum topic 384436** ([AER Storm on GX10](https://forums.developer.nvidia.com/t/aer-storm-on-gx10/384436),
  2026-09-26). An ASUS GX10 owner, on a 6.17 kernel, wrote: "`iommu.passthrough=0`
  (the stock `/etc/default/grub.d/iommu.cfg`) caps ConnectX-7 DMA at ~13 Gb/s
  per PCIe function." With `iommu.passthrough=1` they measured "~112 Gb/s per
  function and ~196 Gb/s across both (`ib_write_bw`)". NVIDIA moderator zneill
  replied on 2026-09-28: "iommu.passthrough=1 throughput improvement is
  expected (SMMU translation overhead on Arm with large RDMA MRs — this is the
  recommended setting)". That report is the same cause in a stronger form:
  there `ib_write_bw` was slow too. The fix there is global, at boot.
- **A GB10 IOMMU write-up** ([gist by randomvariable](https://gist.github.com/randomvariable/2cbbdd18069454470e0a315e07b0cfbb)). It measures SMMU costs on one Spark, mostly on the GPU path. It
  argues against global passthrough, which it calls "Measurement A/B only, not
  a setting." It also says: "If you need isolation for some devices and speed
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
  use a 1 MiB buffer in most profiles and note that "A 256 KiB buffer hurt bulk
  traffic." Neither ties the buffer or channel count to SMMU misses.
- **GPU-side SMMU page tables.** [@christopherowen on X](https://x.com/christopherowen/status/2128020389724876998)
  (2026-12-02): "Every second boot was 1.2% slower. The cause: page tables that
  never die." That is the GPU's SMMU and memory layout, not the NIC.
- **The same mechanism on x86.** Farshin, Rizzo, Elmeleegy and Kostić,
  "Overcoming the IOTLB wall for multi-100-Gbps Linux-based networking",
  PeerJ Computer Science, 2023 ([doi:10.7717/peerj-cs.1385](https://doi.org/10.7717/peerj-cs.1385)).
  They measured a "throughput drop (up to 20% compared to the no-IOMMU case in
  our experiments)" at 200 Gbps.

**What is new here,** as far as we found:

1. A slowdown that shows only in NCCL, while `ib_write_bw` stays at full speed.
   A 180 Gb/s check passes on a fresh pair, so the fault hides.
2. Counter evidence: per-SMMU PMCG readings that put about 94% of the misses
   on the ConnectX-7's SMMU, with pause frames, and an A/B/A test that removes
   both.
3. A fix for the NIC only, at runtime, with no reboot. The GPU, the LAN card
   and every other device stay translated.
4. A workaround that needs no root: `NCCL_BUFFSIZE=1048576` with 16 channels.
5. A boot service that keeps the fix, tested with one reboot per node.

## Unknowns

- **Why a fresh pair is faster in `DMA-FQ`** (U3 in the log). A fresh pair
  reads 193.6 to 196.9 Gb/s. New `DMA-FQ` domains on a pair that has done work
  read 175.4 to 183.8. So the age of the IOMMU domain does not explain it. We
  have no per-SMMU reading from a fresh boot.
  - *Hypothesis, not tested:* the Arm page-table format has a contiguous hint
    (CONT) bit. With it, 16 adjacent 4 KiB entries that map 64 KiB of
    physically contiguous, aligned memory can share one TLB entry. A fresh
    node has more contiguous free memory, so NCCL's buffers could get more of
    those runs. A patch to add the bit to the kernel's SMMU page-table code
    was under review in July 2026
    ([LKML](https://lkml.iu.edu/2607.0/07142.html)). We have not checked
    whether this kernel sets the bit. If it does not, this hypothesis is
    wrong.
- **Long runs under load.** The longest test in `identity` is one model server
  start with three requests, then the all-reduce tests.
- **Both nodes booting together.** We rebooted one node at a time.
- **A separate GPU copy slowdown.** On one node, GPU-to-GPU copy speed fell
  from about 985 to about 905 Gb/s after a model server start. That is a GPU
  memory layout effect, and this fix does not change it. Details are in the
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
   `sudo uv run python scripts/connectx_iommu.py set --mode identity`, or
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
