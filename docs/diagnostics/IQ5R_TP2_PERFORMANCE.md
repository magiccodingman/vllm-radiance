# Radiance Helper • Dual R9700 performance catalog

December 20, 2026 · ai-deploy only · draft !113 · research results

## First decision

Continue IQ5R for concurrent agents and retain native Quark MXFP4.
On the same fixed prompts with 512 output tokens requested per job,
IQ5R was faster at 16 × 8K, effectively tied at 4 × 32K and slower at
1 × 128,000. The solo coding request also favored MXFP4. Neither
checkpoint has inherited the old release qualification.

[Evidence and reproduction](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/31011d7aa903e2d73ca70cdbf140dd98ae941759/benchmarks/results/20261220-helper-stage3)
· [Prior workstation catalog](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/31011d7aa903e2d73ca70cdbf140dd98ae941759/docs/diagnostics/IQ5R_TP1_PERFORMANCE.md)
· [Matrix Hail Mary research](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/50ac64f6bfa3a44cf76b5c15ef418199b7ebf3cd/docs/diagnostics/MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

## TP2-01 • Exact R4D reductions

At dc0055a6 compare the helper v0.35 port of main against its own
shared-memory control at 624425f9. Use 16 slots, 10 GiB FP8 KV per GPU,
DFlash2 BF16 width three, full decode graphs, 16 io_uring readers
and resident experts. No compressed collective. Wall output tokens/s
include fresh prefill and queueing. One wave per cell.

| Requests × total tokens | IQ5R RCCL | IQ5R exact R4D | MXFP4 W4A16 exact R4D |
| --- | ---: | ---: | ---: |
| 16 × 8,192 | 199.0 | 235.1 | 194.3 |
| 4 × 32,768 | 50.4 | 55.3 | 54.8 |
| 1 × 128,000 | 12.1 | 13.0 | 14.0 |

All 21 fixed-token output digests agreed across the IQ5R transports.
At 16 × 8K the median decode rate per request dipped from 26.69 to
25.66 even as aggregate wall throughput improved. Rank-zero isolated
BF16 four-row replay fell from 30.46 µs including an RCCL input copy
to 8.04 µs. The integrated service uses PyNCCL as fallback.
Keep exact R4D for the next comparisons.

Short 16-agent chat peaked at 534 aggregate output TPS with IQ5R.
Greedy response hashes varied across repeats within both transports.
First-use costs also varied. Treat this as a screening result. No
production change, maximum capacity or repeatability claim.

## TP2-02 • Host expert migration

At 53b54269 the graph mover copies only rank-local expert bytes,
including the per-rank headers. Both ranks matched resident on all
42 sampled graph comparisons combined, with 28 moves per rank.
The next decision depends on recovered KV capacity versus measured
latency on both hot and cold routes.

## TP2-03 • Memory versus throughput

[Integrated runs at 85e6772f](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/85e6772f/benchmarks/results/20261220-helper-stage3)
covered static and migrating RAM experts. At 24 × 8192 with 512 generated,
resident reached 249.64 wall TPS versus 234.26 static and 239.09 with
migration. All 24 synthetic digests matched. Moving 2048 experts to RAM
freed 1.97 GiB per rank at model load. Static required 3.75 GiB host,
migration 6.10 GiB. Reinvesting 1.75 GiB per GPU in KV yielded 240.98
TPS with 56% peak KV instead of 66%. Use this as a capacity option.
The HC trial reached 93.8 solo TPS but changed the solo digest and
showed no 24 × 8192 gain. Keep HC disabled.

## TP2-04 • Draft and batching

[Matched variants at 52757698](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/52757698/benchmarks/results/20261220-helper-stage3)
favor a single width-three BF16 DFlash2 profile. Solo coding rose
from 30.7 without a draft to 87.4 TPS. Width seven reduced the
observed active 8K jobs from 24 to 20. FP8 draft saved 0.14 GiB
at load without an aggregate win. Paired GDN flags achieved 720/735
short-chat TPS but tied at 8K. Dispatch remains unproven. Keep the
inherited GDN path. Always distinguish warmed decode from full prompt cost.

## TP2-05 • Shared histories and operating choices

[Session evidence, launch settings and reproduction at d51284fc](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/d51284fcbab64c37000029c8c385d8144f4ca4a6/benchmarks/results/20261220-helper-stage3)
include the control preset and branches.py. Keep 10 GiB FP8 KV per GPU
and 24 slots in research. The 11.5 GiB trial peaked at 31.72 GiB and
left too little margin. Two striped TP1 engines peaked at 522 short-chat
TPS at 24 submitted versus 698 for TP2 with a lower first-token delay.

| History | Active peak | Each | Wall TPS | p95 first token |
| --- | ---: | ---: | ---: | ---: |
| Fresh, 11.5 GiB | 8 | 128000 | 25.27 | 308.74 s |
| Shared, 10 GiB | 16 | 128000 | 794.45 | 4.47 s |
| Fresh, 10 GiB | 4 | 262144 | 8.79 | 451.91 s |
| Shared, 10 GiB | 8 | 262144 | 349.64 | 9.23 s |

Each produced 1024 tokens. The shared rows exclude one 33.57 s or 86.09 s
prime. Including it gives about 302 and 75 TPS. Exactly 126208 or 258944
tokens hit per branch. These are different workloads and concurrency
levels. Do not divide the rows to estimate a fixed speedup. Use a common
history when multiple agents can safely reuse identical input. Budget for
fresh prefill otherwise. No sustained maximum or deployment approval.

## TP2-06 • Quark selective CPU placement

[UVA and failed prefetch receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/7e6545aee19e04e174077f4236c828308c8875a8/benchmarks/results/20261220-helper-stage3)
use only expert parameters. The 1 GiB UVA budget reduced model load by
1.11 GiB per rank with all 16 synthetic output hashes retained. Solo
throughput fell to 78.9 from 96.5. The 8K concurrent wave improved wall
time despite slightly slower median decode. Keep resident when it fits.
Reject grouped prefetch on this combination. The first eight-chat wave
hit a GPU hang and a recovered driver reset. Cause undetermined.

## TP2-07 • Selected IQ5R research profile

[Ten GiB follow-up](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/a8e85c3fdeb1a972e9ba0ceb168b8c50d657f7b7/benchmarks/results/20261220-helper-stage3/README.md)
supports 24 slots with 6144 batched prefill tokens and graphs, width three,
resident IQ5R, exact R4D, direct disk lookup and FP8 KV. Across 192 short
agent chats in eight waves the service averaged 603 output TPS over 81.55 s.
The independent cases below exclude shared history.

| Total each | Active peak | Aggregate TPS | p95 first token |
| ---: | ---: | ---: | ---: |
| 8192 | 24 | 249.64 | 38.18 s |
| 32768 | 16 | 61.27 | 124.26 s |
| 65536 | 8 | 28.74 | 134.30 s |
| 128000 | 8 | 25.28 | 308.26 s |
| 262144 | 4 | 8.79 | 451.91 s |

The middle three rows reached 28.50 GiB peak board usage and averaged
95% busy per GPU. The first three rows generated 512 tokens each, the last
two generated 1024. Prefer 128000 as a configured per-agent budget,
reserve the larger window for latency-tolerant work and meter admission
by uncached input. Peaks reflect brief simultaneous activity. Do not
promise these rates to sustained workloads. The original experimental
endpoint was restored and the production container remained stopped.

## TP2-08 • Flash-Next tiered experts

[Reference code identity, configuration, experiments and exact receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/e030a71d0cef6a287c1ba5bae7130ed7c1f27272/benchmarks/results/20261220-helper-stage3)
use StillDeadcode 2.11.0 at 127f1647, IQR-V4 at 679c9432, lossy WHT6
communication, I8 KV and MTP3. This is a separate serving engine and model.
With about 6 GiB of RAM experts per rank, dynamic placement reached 244
solo and 589–604 short C8 TPS. Pinning a quarter by the same panel's decode
profile reduced traffic back to the host but barely moved C8. Raising both
batch and checkpoint interval to 4096 cut forward mover traffic from
401 to 257 GiB across the panel while long C8 fell from 69 to 66 TPS.
Prefer dynamic at 2048. At 7168 MiB host pool the optional disk tier
could not represent the rank-local layout of 1287 required units.
Keep RAM. No disk expert rate or quality claim.

Observed card caps were 210 W and 300 W. They were left intact.
No promotion, change to numerical tolerances or host KV enablement.
