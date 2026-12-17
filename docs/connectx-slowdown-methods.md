# ConnectX slowdown: how we measure it

This page holds everything needed to repeat the tests in
[the ConnectX slowdown](connectx-slowdown.md) on another pair of DGX Sparks.
Tracker: [#1754](https://github.com/evanwtf/local-llm/issues/1754).

## Test system

Both nodes are the same except where the table says so. Read on 2026-12-16.

| item | value |
|---|---|
| machine | 2 × `NVIDIA_DGX_Spark`, GB10, 128 GB unified memory |
| BIOS | head `5.36_0ACUM018`, worker `5.36_0ACUM028` |
| GPU VBIOS | head `9A.0B.2D.00.00`, worker `9A.0B.34.00.00` |
| OS | Ubuntu 24.04.5 LTS |
| kernel | `7.0.0-1025-nvidia`, 4 KiB pages |
| kernel options that matter here | `init_on_alloc=0 iommu.passthrough=0 pci=pcie_bus_safe` |
| transparent huge pages | `enabled` = madvise, `defrag` = madvise |
| GPU driver | 580.178.04, open kernel module |
| GPU clock | capped with `nvidia-smi -lgc 0,1900`; reads 1891 MHz under load |
| network card | ConnectX-7, firmware 28.50.1002, board `NVD0000000087` |
| PCIe | 32 GT/s x4 for each of the four card functions |
| link | two direct cables, no switch, four interfaces per node, 200 Gb/s each, RoCE v2, MTU 9000 |
| GPU Direct RDMA | off; NCCL logs `GPU Direct RDMA Disabled` |
| `ib_write_bw` | 6.20, package `perftest` 24.01.0+0.38-1build2; `rdma-core` 50.0-2ubuntu0.2 |
| Docker | 29.6.2 |
| test image | `nvcr.io/nvidia/pytorch:26.07-py3`, `sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c` |
| in the image | PyTorch `2.13.0a0+9186a08b2c.nv26.07`, CUDA 13.3, NCCL 2.30.7 |

The two cables carry four interfaces, because each cage is reached over two
PCIe paths. One path alone tops out at about 109 Gb/s.

**What else runs.** No model server is up during a test. Monitoring stays on:
DCGM and node exporters on both nodes, and a dashboard that polls `nvidia-smi`
about once a second.

## Set these first

Run the same block on both nodes. Use your own fabric addresses. Each
interface pair has its own subnet.

```bash
export IMG=nvcr.io/nvidia/pytorch:26.07-py3
export REPO=$HOME/local-llm          # git clone https://github.com/evanwtf/local-llm
export OUT=$HOME/fabric-test
export NICS=enp1s0f1np1,enP2p1s0f1np1,enp1s0f0np0,enP2p1s0f0np0
export HCAS=rocep1s0f1,roceP2p1s0f1,rocep1s0f0,roceP2p1s0f0
export HEAD_IPS="192.0.2.1 192.0.2.5 192.0.2.9 192.0.2.13"     # head, in the order of HCAS
export WORKER_IPS="192.0.2.2 192.0.2.6 192.0.2.10 192.0.2.14"  # worker, same order
export MASTER=${HEAD_IPS%% *}
mkdir -p $OUT
```

`NCCL_IB_GID_INDEX=3` and `-x 3` below select the RoCE v2 IPv4 address on our
cards. Check yours with `show_gids` or
`/sys/class/infiniband/*/ports/1/gid_attrs/types/`.

## Test 1: all-reduce (the gate)

This is the number behind "fast", "slow" and the 180 Gb/s rule. Run it on both
nodes at about the same time, with `RANK=0` on the head and `RANK=1` on the
worker.

```bash
RANK=0   # 1 on the worker
docker run --rm --name allreduce-gate --network host --ipc host \
  --device /dev/infiniband --ulimit memlock=-1 --gpus all \
  -v $REPO/scripts:/w:ro -v $OUT:/logs \
  -e NCCL_SOCKET_IFNAME=$NICS -e GLOO_SOCKET_IFNAME=$NICS \
  -e NCCL_IB_HCA=$HCAS \
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_SUBNET_PREFIX_LEN=30 \
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_CROSS_NIC=1 \
  -e NCCL_NET_PLUGIN=none -e NCCL_DEBUG=WARN \
  $IMG torchrun --nnodes 2 --node-rank $RANK --nproc-per-node 1 \
  --master-addr $MASTER --master-port 29500 \
  /w/cluster_allreduce.py --json /logs/allreduce-rank$RANK.json
```

| parameter | value |
|---|---|
| script | [`scripts/cluster_allreduce.py`](../scripts/cluster_allreduce.py), defaults (`--iters 20 --warmup 5`) |
| sizes | 1, 4, 16, 64, 256 MiB and 1 GiB, in that order, in one process |
| passes | 5 warmup and 20 timed per size |
| timed work | about 44 ms per pass at 1 GiB, so about 0.9 s in total |
| result | median pass, as bus bandwidth: `bytes * 8 / seconds` for two nodes |
| repeats | 5 to 10 whole runs per state, 4 s apart; we report each run and the median |

Every other NCCL setting is at its default.

## Test 2: raw RDMA

Host memory to host memory, with no GPU. Start the receiver first, then the
sender. All four paths run at once and the results are added. Swap the nodes for
the other direction.

On the receiver:

```bash
p=18550
for d in ${HCAS//,/ }; do
  ib_write_bw -d $d -x 3 -s 1048576 -D 8 --report_gbits -p $p > $OUT/recv-$d.txt &
  p=$((p+1))
done; wait
```

On the sender, within about 30 s (here the worker receives):

```bash
p=18550; set -- $WORKER_IPS
for d in ${HCAS//,/ }; do
  ib_write_bw -d $d -x 3 -s 1048576 -D 8 --report_gbits -p $p $1 > $OUT/send-$d.txt &
  p=$((p+1)); shift
done; wait
awk '$1==1048576{print FILENAME, $4; s+=$4} END{print "total", s}' $OUT/send-*.txt
```

| parameter | value |
|---|---|
| message | 1 MiB (`-s 1048576`) |
| duration | 8 s (`-D 8`); perftest leaves out 2 s at each end by default, so about 4 s count |
| queue pairs | 1 per path (default) |
| send queue depth | 128 (default) |
| direction | one way at a time |
| result | the average column, added over the four paths |
| repeats | one per direction per state |

**Limit of this test.** It sends from one small buffer again and again. It
touches little memory, so it can miss a fault that grows with the memory
touched. The all-reduce also sends both ways at once, and this test does not.

**Variants.** For large buffers, use `-s 67108864` or `-s 1073741824` with
`-D 12`, and change the size in the `awk` line to match. For both ways at once,
add `-b` on both nodes. The result then counts both directions.

## Test 3: memory copy on one node

No network. Run it on each node, three times.

```bash
cat > $OUT/copybw.py <<'PY'
import json, time, torch

n = 1 << 30
gpu = torch.empty(n, dtype=torch.uint8, device="cuda")
host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
gpu2 = torch.empty_like(gpu)


def speed(copy, reps=20):
    copy()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        copy()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return round(n * 8 / sorted(times)[reps // 2] / 1e9, 1)


print(json.dumps({
    "gpu_to_host": speed(lambda: host.copy_(gpu, non_blocking=True)),
    "host_to_gpu": speed(lambda: gpu.copy_(host, non_blocking=True)),
    "gpu_to_gpu": speed(lambda: gpu2.copy_(gpu)),
}))
PY
docker run --rm --gpus all --ipc host -v $OUT:/s:ro $IMG python /s/copybw.py
```

It prints Gb/s: 1 GiB per copy, one warmup, median of 20.

## Test 4: GPU clock under load

A stuck GPU clock ([#1677](https://github.com/evanwtf/local-llm/issues/1677))
looks like a slow node, so check it each time. Run this while a sustained copy
runs, about 10 s after the container starts:

```bash
cat > $OUT/copyload.py <<'PY'
import time, torch

a = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
b = torch.empty_like(a)
start = time.perf_counter()
while time.perf_counter() - start < 12:
    for _ in range(20):
        b.copy_(a)
    torch.cuda.synchronize()
PY
docker run --rm --gpus all --ipc host -v $OUT:/s:ro $IMG python /s/copyload.py &
sleep 10
nvidia-smi --query-gpu=clocks.gr,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv
wait
```

## Test 5: how scattered GPU memory is

The driver backs GPU memory with 64 KiB blocks of system memory. This test
records the physical address of each block behind two 1 GiB tensors. It then
reports how many blocks sit in 2 MiB regions that are fully used. It needs
`bpftrace` and root.

```bash
cat > $OUT/alloc.py <<'PY'
import time, torch

time.sleep(1)
a = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
b = torch.empty_like(a)
b.copy_(a)
torch.cuda.synchronize()
PY
cat > $OUT/contig.py <<'PY'
import collections, re, sys

pairs = re.findall(r"@p\[(\d+)\]: (\d+)", open(sys.argv[1]).read())
pfns = [p for _, p in sorted((int(ts), int(p)) for p, ts in pairs)]
near = sum(abs(b - a) == 16 for a, b in zip(pfns, pfns[1:]))
count = collections.Counter(p >> 9 for p in pfns)
full = sum(v for v in count.values() if v >= 32)
print(f"blocks {len(pfns)}, next is adjacent {100 * near / (len(pfns) - 1):.1f}%, "
      f"in full 2 MiB regions {100 * full / len(pfns):.1f}%")
PY
sudo env BPFTRACE_MAX_MAP_KEYS=200000 timeout 30 bpftrace -e \
  'tracepoint:kmem:mm_page_alloc /comm=="python" && args->order==4 && args->migratetype==0/ { @p[args->pfn]=nsecs; }' \
  > $OUT/blocks.txt 2>&1 &
sleep 6
docker run --rm --gpus all --ipc host -v $OUT:/s:ro $IMG python /s/alloc.py
wait
python3 $OUT/contig.py $OUT/blocks.txt
```

Free memory per type, and the part in pieces under 2 MiB:

```bash
sudo cat /proc/pagetypeinfo | awk '/^Node/ && /zone +Normal, type/ && NF>10 {
  a=0; s=0
  for (i=7; i<=NF; i++) { b=$i; sub(/^>/,"",b); m=b*2^(i-7)*4/1048576; a+=m; if (i-7<9) s+=m }
  printf "%-12s free %.2f GiB, under 2 MiB %.2f GiB\n", $6, a, s }'
```

## Test 6: address translation misses

Run this on both nodes just before you start test 1. It counts for 14–16 s,
which covers the whole run, container start included. So compare the counts
only between runs of the same test.

Total across all SMMU units:

```bash
sudo perf stat -a -e smmuv3_pmcg/tlb_miss/,smmuv3_pmcg/transaction/,smmuv3_pmcg/trans_table_walk_access/ -- sleep 14
```

To separate the ConnectX-7 NIC SMMU (`arm-smmu-v3.0`, base `0x13800000`: TCU
`13802`, PCIe root-port TBUs `13882` and `138c2`) from the GB10 GPU SMMU
(`arm-smmu-v3.1`, base `0x13000000`: TCU `13002`), query the individual PMCGs:

```bash
NIC_EV="smmuv3_pmcg_13802/tlb_miss/,smmuv3_pmcg_13802/transaction/,smmuv3_pmcg_13802/trans_table_walk_access/"
NIC_EV+=",smmuv3_pmcg_13882/tlb_miss/,smmuv3_pmcg_13882/transaction/"
NIC_EV+=",smmuv3_pmcg_138c2/tlb_miss/,smmuv3_pmcg_138c2/transaction/"
GPU_EV="smmuv3_pmcg_13002/tlb_miss/,smmuv3_pmcg_13002/transaction/"
sudo perf stat -a -x, -e "${NIC_EV},${GPU_EV}" -- sleep 16
```

Note that `trans_table_walk_access` exists only on the TCU PMCGs (`13802`,
`13002`), not the TBU PMCGs (`13882`, `138c2`). Also record IOMMU secondary
page tables before and after a pass:

```bash
grep -E '^(SecPageTables|PageTables):' /proc/meminfo
```

## Test 7: memory ballast isolation

To test whether `Unmovable` order 4–9 scraps cause single-node GPU copy loss
in one process (`ballast_copy.py`), allocate `N` GiB of GPU memory first and
compare a 1 GiB copy between two new tensors against the first two ballast
tensors:

```bash
cat > $OUT/ballast_copy.py <<'PY'
import sys, time, torch

gib = int(sys.argv[1])
hold = [torch.empty(1 << 30, dtype=torch.uint8, device="cuda") for _ in range(gib)]
n = 1 << 30
a = torch.empty(n, dtype=torch.uint8, device="cuda")
b = torch.empty_like(a)


def speed(dst, src):
    times = []
    for _ in range(21):
        t0 = time.perf_counter()
        dst.copy_(src)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return round(n * 8 / sorted(times[1:])[10] / 1e9, 1)


first = speed(hold[1], hold[0]) if gib >= 2 else None
print(f"ballast={gib}GiB new_tensors={speed(b, a)} first_ballast_pair={first}")
PY
for gib in 0 4 8 16; do
  for run in 1 2 3; do
    docker run --rm --gpus all --ipc host -v $OUT:/s:ro $IMG python /s/ballast_copy.py $gib
  done
done
```

For cross-process GPU or host (`Movable`) ballast while running tests 1, 3, or
5 in another container:

```bash
cat > $OUT/hold.py <<'PY'
import sys, time, torch
h = [torch.empty(1 << 30, dtype=torch.uint8, device="cuda") for _ in range(int(sys.argv[1]))]
print("held", flush=True)
time.sleep(100000)
PY

cat > $OUT/hold_host.py <<'PY'
import mmap, sys, time
bufs = []
for _ in range(int(sys.argv[1])):
    m = mmap.mmap(-1, 1 << 30)
    for off in range(0, 1 << 30, 4096):
        m[off] = 1
    bufs.append(m)
print("held_host", flush=True)
time.sleep(100000)
PY
```

## Fix: ConnectX-7 NIC IOMMU `identity` mode (no reboot)

On the DGX Spark, the four ConnectX-7 PCIe functions (`0000:01:00.0`,
`0000:01:00.1`, `0002:01:00.0`, `0002:01:00.1`) each occupy a singleton IOMMU
group (groups `7, 8, 10, 11`), support 64-bit DMA, and are separate from the
LAN interface (`0007:01:00.0`) and the GPU (`000f:01:00.0`). Switching only
these four functions from `DMA-FQ` to `identity` eliminates NIC SMMU TLB
misses and restores the unmodified all-reduce gate without a reboot and at zero
memory cost.

**Important:** run the worker command over the separate LAN interface, not over
the ConnectX fabric link, because unbinding `mlx5_core` temporarily takes the
fabric interfaces down, each for about 2 s in turn. Some path is down for about
15 s per node, and the command takes about 17 s. Confirm
no model server or RDMA process holds an RDMA device first. `fuser` cannot see a
process in a container, so read the fd links instead; no output means idle:

```bash
sudo find /proc/[0-9]*/fd -lname '/dev/infiniband/*' 2>/dev/null
```

Run on each node using the committed, tested helper script
([`scripts/connectx_iommu.py`](../scripts/connectx_iommu.py)), which discovers
ConnectX-7 functions by PCI ID (`15b3:1021`), enforces the singleton IOMMU
group, 64-bit DMA mask, and idle `/dev/infiniband/*` guards, and reads back
IOMMU mode, link speed (200 Gb/s), MTU (9000), and RoCE v2 GID index 3 after
rebinding:

```bash
# Inspect current state and SecPageTables (read-only, no root needed)
uv run python scripts/connectx_iommu.py status

# Switch all four ConnectX-7 functions to identity and verify read-back
sudo uv run python scripts/connectx_iommu.py set --mode identity

# Revert to DMA-FQ without a reboot
sudo uv run python scripts/connectx_iommu.py set --mode DMA-FQ

# Reset bloated DMA-FQ domains (DMA-FQ -> DMA -> DMA-FQ) without identity
sudo uv run python scripts/connectx_iommu.py reset
```

Equivalent manual commands (for reproduction outside this repository):

```bash
set -euo pipefail
for dev in 0000:01:00.0 0000:01:00.1 0002:01:00.0 0002:01:00.1; do
  grp=$(basename "$(readlink -f "/sys/bus/pci/devices/$dev/iommu_group")")
  # Verify singleton group and 64-bit DMA before touching the device
  [ "$(ls "/sys/kernel/iommu_groups/$grp/devices" | wc -l)" -eq 1 ]
  [ "$(cat "/sys/bus/pci/devices/$dev/dma_mask_bits")" -eq 64 ]
  if [ "$(cat "/sys/kernel/iommu_groups/$grp/type")" != "identity" ]; then
    echo "$dev" | sudo tee /sys/bus/pci/drivers/mlx5_core/unbind >/dev/null
    echo identity | sudo tee "/sys/kernel/iommu_groups/$grp/type" >/dev/null
    echo "$dev" | sudo tee /sys/bus/pci/drivers/mlx5_core/bind >/dev/null
  fi
done
sleep 5
```

Verify immediately on both nodes that every fabric interface came back at
200 Gb/s, MTU 9000, RoCE v2 on GID index 3, and `identity` mode:

```bash
for dev in 0000:01:00.0 0000:01:00.1 0002:01:00.0 0002:01:00.1; do
  echo "$dev type=$(cat "/sys/bus/pci/devices/$dev/iommu_group/type")"
done
for i in ${NICS//,/ }; do
  echo "$i mtu=$(cat /sys/class/net/$i/mtu) speed=$(cat /sys/class/net/$i/speed)"
done
for h in ${HCAS//,/ }; do
  echo "$h gid3=$(cat /sys/class/infiniband/$h/ports/1/gid_attrs/types/3)"
done
```

To revert back to `DMA-FQ` without a reboot, run the same loop writing `DMA-FQ`
instead of `identity`. To reset a bloated `DMA-FQ` domain without switching to
`identity`, cycle `DMA` then `DMA-FQ` between `unbind` and `bind`.

**Userspace-only fallback (no root, works in `DMA-FQ`):** add
`-e NCCL_BUFFSIZE=1048576` (or also `-e NCCL_MIN_NCHANNELS=16 -e
NCCL_MAX_NCHANNELS=16`) to the container environment in test 1 so NCCL's host
staging buffers fit in the NIC SMMU TCU TLB.

### Keep it across reboots

A reboot without this unit returns the cards to `DMA-FQ`.
[`connectx-iommu-identity.service`](../hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service)
sets `identity` at boot, before Docker starts. It expects four ConnectX-7
functions, and checks their mode and driver. It does not check the links: the
cables are direct, so a peer that is off would fail the unit. Read `status` for
the links. Stop every engine, then run this on each
node from the root of this repository. Connect over the LAN interface:

```bash
sudo install -o root -g root -m 644 scripts/connectx_iommu.py /usr/local/sbin/connectx_iommu.py
sudo install -o root -g root -m 644 \
  hardware/Cortex-X925-128GB-GB10-x2/systemd/connectx-iommu-identity.service \
  /etc/systemd/system/connectx-iommu-identity.service
sudo systemctl daemon-reload
sudo systemctl enable --now connectx-iommu-identity.service
systemctl status --no-pager connectx-iommu-identity.service
```

After you reseat a cable, read `status` and restart the unit, because NVIDIA's
hot-plug service removes the PCI devices and scans for them again.

To revert, stop every engine, then disable the unit and switch the cards back.
A stop of the unit alone does not change the mode:

```bash
sudo systemctl disable --now connectx-iommu-identity.service
sudo /usr/bin/python3 -I /usr/local/sbin/connectx_iommu.py set --mode DMA-FQ
```

## Independent verification protocol

To independently verify the cause and fix on a pair of Sparks in either state
(no reboot required):

1. Check `uv run python scripts/connectx_iommu.py status` on both nodes and
   verify GPU clocks under load (test 4: ~1891 MHz, `0x0000000000000000`).
2. Run test 1 (unmodified gate, >= 3 runs) with per-SMMU PMCG counters (test 6)
   and `ethtool -S` pause-frame deltas under `identity`: expect 1 GiB median
   ~202–204 Gb/s, 256 MiB ~190 Gb/s, 0 NIC TBU misses (`13882`/`138c2`), and 0
   TX/RX pause frames.
3. Revert both nodes to `DMA-FQ` (`sudo uv run python scripts/connectx_iommu.py
   set --mode DMA-FQ`, via LAN on the worker) and repeat test 1 (>= 3 runs)
   with per-SMMU PMCG counters and `ethtool -S` pause deltas: expect NIC TCU
   `13802` misses to jump back to ~22–24 M, TX/RX pause frames to return, and
   1 GiB / 256 MiB bandwidth to drop (~174–181 / ~145 Gb/s).
4. Optional control while in `DMA-FQ`: repeat test 1 (>= 3 runs) with
   `-e NCCL_MIN_NCHANNELS=16 -e NCCL_MAX_NCHANNELS=16 -e NCCL_BUFFSIZE=1048576`
   to confirm TCU misses drop to ~0.3–1.5 M and 1 GiB reaches ~204–206 Gb/s.
5. Re-apply `identity` on both nodes (`sudo uv run python
   scripts/connectx_iommu.py set --mode identity`), confirm all four links
   return cleanly (`status`), and re-run test 1 (>= 3 runs) plus test 4 clock
   check to confirm recovery to ~203 Gb/s.

## Order of a full pass

1. Check that no model server runs, and that all four links are up at 200 Gb/s.
2. Test 1, ten times.
3. Test 3 three times on the head, then three times on the worker.
4. Test 5 on each node.
5. Test 4 on each node.
6. Test 2, head to worker, then worker to head.

A full pass takes about 5 minutes.

## How to bring on the slow state

This is what came before the slow state on 2026-12-16. We have not separated
the steps yet, and we have done it once.

1. Reboot both nodes. Run a full pass. We read a median of 193.6 Gb/s.
2. Leave both idle for 30 minutes and repeat. We read 196.1.
3. Run the `scripts/prepare.sh` of
   [this recipe](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)
   at commit `3f1096c`. The model weights and the source shards were already on
   disk. The script built an image, wrote about 190 GiB of packed tables on the
   head, copied about 94 GiB to the worker, and compiled GPU kernels.
4. Run a full pass again. We read 177.6.
5. Start the recipe's server once with `REASONING_EFFORT=low
   POOL_TOKENS=1048576 ./start.sh`, send a few requests, and stop it with
   `./stop.sh`. GPU copy speed then read about 905 on both nodes.
