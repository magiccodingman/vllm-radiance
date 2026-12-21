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

## Reinvesting VRAM in active sequences

At 6eb14cd5 use `scale-ceiling 2048`. At 92d8b56e repeat with
`scale-ceiling 3072`. The [wider gather test](wider.rows) covers
M=48/64/80/96 in addition to Stage 2D. Four-lane accumulation matched
the torch reference on every sampled graph output. Only wide mode
raises the dispatch limit in the engine.

| Hosted | KV MiB | Max active observed | Peak KV at max | Short aggregate TPS at max | 8 × 8K wall s | 4 × 32K wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2,048](scale2048.rows) | 7,680 | 16 | 89.7% | 620 / 626 / 630 | 30.28 | 51.91 |
| [3,072](scale3072.rows) | 9,472 | 20 | 90.9% | 656 / 643 / 654 | 30.26 | 55.58 |

C16 overlap was at least 5.39 s across all three bursts. Submitting
20 to the 16-slot engine gave 443 TPS with 8.22 s p95 first delivery.
The parallel long requests include 256 output tokens each. Both
engines had all eight or four decoding simultaneously for only part
of those waves. At 92d8b56e `stage-ceiling 2048` uses the fixed
tier and eight slots. [Staging](stage2048.rows) yielded 4.61 s for
one 8K vs 4.13 s fixed mapped. The eight-way wave used 94.6% KV
and took 37.48 s. 1,443 of 1,480 layer calls used a scheduled
prefetch. The scheduled copies totalled 149,059,272,704 bytes
including startup. Keep direct mapped reads. The C8 prefill
results across different cache budgets do not isolate staging.

## Disjoint coding and operations jobs

Use 3139f4ef and `agents-ceiling N`. [Task list](../../../upstream/iqr-preview/mix.py).
The set covers distinct jobs spanning development, operations and
debugging with a 256-token output cap. All short jobs reached that
cap in the paired sixteen-request waves. One fresh engine per budget.
Each experiment changes both residency and admission. This measures
the trade between capacity and speed. The smaller matched controls
above isolate the migration policy. Peak KV is for the largest
mixed wave. TPS includes all submitted jobs, prefill and queueing.

| Hosted | KV MiB | Slots | Mixed C8 | Mixed C16 repeated | Mixed at largest submission | Peak KV |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| [0](agent0.rows) | 4,608 | 8 | 438 | 401 / 410 | 16 submitted, 8 active | 74.9% |
| [1,024](agent1024.rows) | 7,168 | 16 | 425 | 517 / 527 | 16 active | 96.2% |
| [2,304](agent2304.rows) | 8,960 | 20 | 366 | 392 / 426 | 464 at 20 active | 96.2% |
| [3,328](agent3328.rows) | 10,752 | 24 | 260 | 314 / 333 | 368 at 24 active | 96.0% |

No preemptions. All 44 common request text hashes agreed between
the three RAM configurations. Versus resident, all 12 at C4/C8
agreed. At C16 each of the 32 across two repetitions differed when
the resident engine queued jobs behind eight active slots. Each
arm repeated its own C16 text exactly by request ID. This is a
schedule-dependent comparison. It cannot certify numerical parity
or attribute a difference to storage alone.

A homogeneous 20-way coding wave peaked at 694 TPS. A 24-way wave
peaked at 671. Both exceed the diverse rates substantially. More
offload increases observed concurrency but hurts mixed throughput.
Do not use that peak to size general agent traffic.

## Balanced 16-slot run

At 24ef9e777a766066722b9b8edc0a00a41141292f run `ram-global`.
[Raw records](final.rows) · [Placement and process counters](final.txt).
1,536 hosted experts, 2.81 GiB payload, 5.16 GiB pinned tensors
including immutable backup rows, 7,808 MiB device KV. Other settings
match Stage 2D except 16 slots, graph sizes up to 64, mapping and
migration. The loopback companion is `ram-http`. GPU 1 only.

The varied agent panel before and after long prompts ran 16 jobs
concurrently in all four C16 waves, 447/493 then 505/514 TPS. Peak
KV was 88.4%. Repeated short tenant prompts reached 637–645 TPS.
Solo coding (768 tokens) reached 160.4 TPS. All 30 engine records
completed without preemption. Deltas in IQMOVES are since the last
short wave, including long work in the first wave after the stretch.
IQMEM shows sampled process status in KiB except device_bytes, which
is device-wide allocated bytes. VmPin does not count all ROCm pins.
All sampled VmSwap readings were zero. The machine had existing swap
usage. No synthetic pressure or swap manipulation was performed.

All long workloads below use seeded synthetic tokens and reserve
512 tokens of each total for output. Submitting four independent 128K requests
does not mean four were simultaneously generating. Report full overlap
as time spent in engine steps with every job already generating.
Latest first output includes the time waiting behind other prompts.

| Total tokens | Submitted | Peak decode | Full overlap s | Peak KV | Latest first output s | Wall s | Wall TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 12 | 12 | 5.15 | 82.6% | 34.6 | 45.96 | 133.69 |
| 32,768 | 8 | 8 | 0.97 | 81.7% | 94.6 | 99.77 | 41.05 |
| 65,536 | 6 | 5 | 0 | 86.9% | 144.5 | 149.34 | 20.57 |
| 128,000 | 4 | 3 | 0 | 89.0% | 190.4 | 193.36 | 10.59 |
| 128,000 prime | 1 | 1 | 2.84 | 24.1% | 50.0 | 52.85 | 9.69 |
| 128,000 shared | 8 | 8 | 3.26 | 82.0% | 58.0 | 64.29 | 63.72 |
| 128,000 edited | 8 | 8 | 5.34 | 81.1% | 4.1 | 11.33 | 361.57 |
| 262,144 | 2 | 2 | 0.26 | 82.8% | 219.7 | 222.57 | 4.60 |

The shared branches have a 112,000-token common prefix. Edited calls
change the last 512 prompt tokens. The 256K pair fit but did very
little concurrent decoding. No retrieval or task-quality conclusion.

[Candidate manifest](ram.json) · [Loopback HTTP](http.rows).
The eight-job mix measured 401 TPS streamed and 413 non-streamed.
At 16 submitted it measured 489 and 500 respectively. Solo coding
was 161–166 TPS across four streamed and unstreamed calls. Client
submissions do not measure active decode. These are short performance
screens, without a service uptime or output-quality claim.

### Larger prefill batches

At 15e33692 use `ram-prefill` for the [4,096-token experiment](bulk.rows).
The [control](scale2048.rows) has the same 2,048 hosted experts, 16
slots and 7,680 MiB device KV with 2,048 batched tokens. Matched
8 × 8K and 4 × 32K prompts took 30.64 vs 30.28 s and 54.48 vs
51.91 s. Engines had different warmup histories and replay rates.
The [larger batch](bulk.txt) left only about 222 MiB of device
headroom at 64K. Peak concurrent decoding on six independent 64K
or four 128K jobs remained five or three respectively. The latter
comparisons against ram-global include a different offload budget.
Keep the 2,048-token prefill batch.

### Repeatability and target replay waits

The 1,536-pair setup matched the 1,024-pair setup on all 44 common
mixed request text hashes both before and after the long panel. Match
by request ID within wave. Peak observed device usage after the stretch
was about 31.13 GiB. C16 p95 first output ranged from 0.33 to 0.46 s.

At a15962f2517402bfc674875675501e82ebac4364 use `ram-history`.
[History records](history.rows) · [Process and migration data](history.txt).
Four 256-token bursts per row, with a target graph wait in only
the middle two. Each set reproduced the same per-request text hashes by batch position.

| Coding jobs | Async TPS | Wait TPS | Wait TPS | Async TPS |
| --- | ---: | ---: | ---: | ---: |
| 1 early | 83.0 | 151.5 | 151.6 | 153.3 |
| 8 | 466.6 | 470.3 | 471.7 | 475.6 |
| 16 | 639.7 | 613.8 | 611.5 | 644.7 |
| 1 late | 151.9 | 150.5 | 150.3 | 151.9 |

The early slow result did not recur in the closing asynchronous arm.
This does not isolate its cause. Waiting hurt saturated performance.
Keep asynchronous execution. The following long runs restore that mode.

### Independent histories with longer outputs

Each total includes 2,048 generated tokens. The engine checks every
prompt and output length. Generation ignores EOS. The synthetic
histories are not task completions. Wall TPS includes all prefill,
waiting and decode. All four waves finished with zero preemptions.

| Total tokens each | Submitted | Peak decode | Full overlap s | Peak KV | Latest first output s | Wall s | Aggregate wall TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 8 | 8 | 20.05 | 80.5% | 91.8 | 121.54 | 134.81 |
| 65,536 | 6 | 6 | 15.57 | 88.4% | 142.4 | 165.92 | 74.06 |
| 128,000 | 4 | 4 | 11.48 | 95.3% | 189.0 | 209.19 | 39.16 |
| 262,144 | 2 | 2 | 13.23 | 82.3% | 202.5 | 227.27 | 18.02 |

These establish overlap at the sampled counts. A single wave does
not establish a sustainable maximum. At 128,000, plan for three
independent fresh jobs if headroom matters. That is a recommendation
based on four-job pressure, not a separately qualified service limit.
Large shared histories favor prefix reuse over increasing admission.

Keep the 16-slot candidate for mixed traffic experiments. Further
offload lost mixed throughput. The larger prefill batch and explicit
waits did not remove the fresh prompt cost. Next compare on two cards
when authorized, beginning with resident weights. Keep the single-card
resident engine for workloads that already fit and for rollback.

For the engine runs, save stdout and stderr together to a log. To
recover the JSON Lines records use
`sed -n 's/^IQWORK //p;s/^IQRESULT //p' run.log > run.rows`.
The companion text files retain placement, memory and movement counts
and selected engine startup messages. No user prompts were used.
