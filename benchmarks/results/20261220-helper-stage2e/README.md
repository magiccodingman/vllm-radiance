# Stage 2E · Qwen4 IQ5R expert placement on one R9700

Workstation GPU 1 only, PCI 0000:18:00.0. Keep the [Stage 2D
candidate](../20261220-helper-stage2d/global.json) intact. All launcher
arguments here follow `bash upstream/iqr-preview/run-tp1.sh` with its
[existing mounts](../../../upstream/iqr-preview/README.md). Experimental
performance screens only. No change to production or MXFP4.

## Placement choices

StillDeadcode main matched [127f1647](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43/core/place)
at kickoff. Its heat policy scores prior routing and migrates experts.
Its mover uses mapped pinned memory, device slabs, and optionally
direct disk reads into staging buffers. The CPU tail targets rotated
INT8. This TP1 IQ5R experiment keeps computation on the GPU.

The IQ5R bridge owns packed weight and scale tensors outside the
module's named parameters. The v0.35 whole-parameter offloader cannot
select them by name. Reuse its mapped accelerator view primitive.
Other leads reviewed at kickoff are open proposals, without adoption:

| vLLM PR | Head | Relevance |
| --- | --- | --- |
| [57943](https://github.com/vllm-project/vllm/pull/57943) | 68bb3c0919aa4cfff76945b53e9033e712397e7b | Host bank primitives. Our ABI already indexes row pointers by parity. |
| [37190](https://github.com/vllm-project/vllm/pull/37190) | c66868c8c12f10fa931e108c3a8128ccddfdcdbb | Frequency and recency cache. Compare against static before adding migration. |
| [49321](https://github.com/vllm-project/vllm/pull/49321) | f0722a2be8a28d73a7cd1a2a2ae00ebbfd505caf | Draft RDNA3 W4A16 gather uses different packed weights. |
| [66374](https://github.com/vllm-project/vllm/pull/66374) | df971011b7ff74e05c17313e7e1bf9862c80ec36 | Draft XPU staged prefetch. Prefill overlap is relevant, hardware results do not transfer. |

## Calibration and held-out controls

At 7981f51f run `trace-ceiling`. [Request records](trace.rows).
For each layer record the actual top-eight IDs for each small
forward (up to 32 rows, including graph padding and speculative
verification). Count larger forwards separately. These are executed
kernel inputs, including discarded drafts. Do not interpret them as
the final generated sequence. Regenerate the frozen order with
`python3 upstream/iqr-preview/heat.py /mnt/world7/Scratch/radiance-helper-v035-01/tp1/stage2e benchmarks/results/20261220-helper-stage2e`.
Only the first four tenant coding waves C1/C2/C4/C8 contribute to
[placement](plan.json). Reserve the solo coding, review and mixed
four-agent tasks for evaluation. All 32 protected BF16 experts stay
on device. Scale tensors also stay on device. Both packed projections
total 1,967,104 bytes per expert.

[Trace replay](heat.rows) estimates bytes by charging one full pair
per distinct cold activation per step plus one pair per simulated
promotion. This global simulation uses 0.97 decay, a one-point
hysteresis and 0/8/32 moves. It excludes prefill from miss counts.
It measures neither actual PCIe traffic nor attainable speed.
At 2,048 hosted experts the training C8 wave estimates 14.0 MiB
per step, held-out C4 estimates 212.0 MiB. The latter falls to
97.2 MiB with up to 32 simulated moves. This motivates a bounded
graph-compatible mover. The device implementation limits migration
to a single swap per layer and adds 32 pinned backup rows per
participating layer. Fixed rows remain untouched.

At 7a93a7e9 run `tier-check`. [Layer 22 controls](pilot.rows)
compare resident and host-mapped graphs at 4, 32 and 256 rows with
hot, mixed, protected, cold and restored routes. No differences.
At M256 the random mixed operation took 9.63 ms vs 1.25 ms resident.
Dense prefill warrants a separate transfer path if this cost persists.

## Whole model with 4,608 MiB FP8 KV

The migration control at 9ce2ed42 (`move-check`) excludes protected
ID 140 after the initial fixture selected it and was rejected. All
[21 graph comparisons](move2.rows) matched including eviction and
reentry with [28 promotions](move2.txt). A single stream updates the
two parity tables for both projections then copies the incoming pair
from an immutable mapped source before GEMM. Only inactive experts
can surrender their slot. The dense and protected weights stay local.

Run e60a9ad8 with the arguments below. The numeric argument counts
hosted experts across all 40 layers. Each cell gives aggregate wall
TPS except the 8K fresh request (8,064 in / 128 out) and device peak.

| Launcher | Peak GiB | C8 training bursts | Mixed C4 held out | Review | Solo 768 | 8K wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [tier-ceiling 0](resident.rows) | 30.33 | 476–479 | 285.5 | 140.1 | 112.2 | 3.52 |
| [tier-ceiling 2048](fixed2048.rows) | 26.47 | 474–476 | 206.6 | 133.8 | 146.0 | 4.13 |
| [migrate-ceiling 2048](move2048.rows) | 26.41 | 466–472 | 258.0 | 133.4 | 145.2 | 3.94 |

The migration arm preserves 90% of resident mixed throughput and
recovers 25% versus fixed. It costs 6.10 GiB pinned including 2.35 GiB
of backup copies, compared with 3.75 GiB fixed. These are tensor bytes,
excluding allocator overhead. [Movement counts](move2048.txt) give
cold hits before promotion, actual swaps and total small layer calls
per wave. The first warm row includes startup. The mixed wave moved
1,039 pairs in 4,440 layer calls. Counted promotions are distinct
from bus counters. Physical PCIe bytes were not available here.
Fixed placement also gave 206.1 TPS on an [earlier run](host2048.rows)
at aa54981d. All four runs matched all 55 trace text hashes and had
zero preemptions. The resident solo rate varied from previous runs
as in Stage 2D. Do not infer a solo speedup from different engines.

## Prefill and disk screens

At 6eb14cd5 use `stage-check` for the [layer 22 comparison](stage-check.txt).
The arrays cover resident, staged and mapped. With 64 hosted rows
the double buffer took 240.1 MiB. M512 and M2048 matched but a
one-layer synchronous dependency cost more than mapped reads. Only
overlap across layers could justify this extra buffer.

Run `python3 upstream/iqr-preview/check_disk_tier.py "$rad" "$results/plan.json" "$trace"`
with the pinned RAD file, this results directory and the trace folder.
[Eight-thread O_DIRECT reads](disk.rows) cover only cold projection
code planes at four predetermined decode steps per workload. Each
aligned byte count matched process storage reads. Mixed steps took
114–207 ms even before pack, transfer, Engram contention or inference.
This excludes the small scale and encoding planes and reads selected
rows in parallel with advance knowledge. No disk-backed model TPS
claim. Retain disk as possible overflow for a larger model. Avoid it
for decode here while pinned RAM is available.
