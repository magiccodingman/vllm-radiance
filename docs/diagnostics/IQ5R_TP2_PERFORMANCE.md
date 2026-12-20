# Radiance Helper • Dual R9700 performance catalog

December 20, 2026 · ai-deploy only · draft !113 · interim research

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
