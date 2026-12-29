# R9700 capacity and performance tables

## Measured capacity on two 32 GiB R9700s

These values include FP8 KV, TP2, no CPU/KV offload, and deliberate VRAM headroom. They are model- and
profile-specific; larger models and different drafters must be requalified.

### Native FP8 target plus selective-FP8 DFlash drafter

Measured at 85% GPU allocation with prefix caching disabled for the capacity laboratory:

| Maximum context | Conservative `MAX_NUM_SEQS` | Highest completed burst |
|---:|---:|---:|
| 8K | 8 | 8 |
| 16K | 7 | 8 |
| 32K | 5 | 6 |
| 64K | 3 | 3 |
| 128K | 2 | 2 |
| 256K | 1 | 1 |

Every submission completed; minimum observed physical headroom was 4.41 GiB per GPU.

### Quark MXFP4/W4A8 target plus matched DFlash drafter

Measured at 90% GPU allocation. The target payload is 18.44 GiB versus 28.75 GiB for the native-FP8
regression target, a 10.31 GiB (35.9%) reduction.

| Maximum context | Conservative production C | Highest completed burst |
|---:|---:|---:|
| 32K | 8 | 11 |
| 64K | 6 | 7 |
| 128K | 4 | 4 |
| 256K | 2 | 2 |

The recommended long-context deployment is **128K/C4**, 90% allocation, prefix caching enabled,
`MAMBA_CACHE_MODE=align`, and DFlash K7. The capacity qualification itself used K5 (the draft depth does not
change the reserved model/KV capacity): it exposed 576,001 GPU KV tokens (4.39 full 128K requests), completed
four simultaneous full-context requests without OOM or preemption, and retained 5.17 GiB minimum physical
headroom per GPU. A repeated 32K prefix reduced TTFT from 9.04 seconds cold to 0.70–0.71 seconds warm. Prefer
K5 only for a workload that remains dominated by steady c8 traffic.

Full methodology and run IDs are in the
[Compose capacity report](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/COMPOSE_CAPACITY.md).

### Optional CPU KV offload

Set `RADIANCE_KV_OFFLOADING_SIZE` (GiB) only when the required long-context
envelope exceeds the GPU KV tier. Radiance coordinates mmap host registration
across TP workers and defaults `RADIANCE_KV_OFFLOAD_PIN_POLICY=auto`: every rank
uses pinned DMA only when all ranks register successfully; otherwise the failed
HIP error is drained and all ranks coherently use slower pageable DMA. Use
`required` when silently losing pinned-transfer performance is unacceptable, or
`disabled` as a diagnostic control.

`RADIANCE_KV_OFFLOAD_REGISTER_CHUNK_GIB=0` is the shipped default and preserves
one whole-region registration. Positive chunk sizes are experimental until
qualified on the deployment host. The dual-R9700 32/36 GiB investigation and
reproducible maintenance probe are documented in
[ROCm KV-offload registration hardening](../ROCM_KV_OFFLOAD_REGISTRATION.md).

## Measured performance

### Muse Glimmer 1.5 30B • INT4 Efficient DFlash2 on one or two R9700s

[One R9700](../diagnostics/MUSE_SINGLE_GPU.md) delivered **124.3 weighted BetterBench decode TPS** and 332.4 aggregate TPS at C8. The adaptive short-prompt wave reached 615.7 TPS at C32. A separate single request completed 131,072 total tokens. [TP1 build and profiles](../../performance/README.md#single-card-efficient).

[Experimental profiles](../../performance/README.md#muse-int4-efficient-on-dual-r9700) · [BetterBench report](../../benchmarks/results/20261222-muse-peak/betterbench/report.md) · [Tuning and evidence](../diagnostics/MUSE_FLAGSHIP.md) · [Experimental live DFlash2 scheduling](../diagnostics/MUSE_SCHEDULER.md)

**204.6 weighted decode TPS** and **123 ms weighted median TTFT** on the
shared-head TP2 profile. This uses standalone Radiance with the !118 packed
INT4 conversion, mixed-bit assistant, !117 grouped vocabulary kernel, exact
TP transport, INT8 KV and a 4096-token batch budget. Text only. The assistant
shares the target output projection, saving 1.26 GiB of static weights per GPU.

| BetterBench v0.2.2 | C1 | C2 | C4 | C8 |
|---|---:|---:|---:|---:|
| Aggregate output TPS | 172.9 | 259.6 | 406.3 | **577.0** |
| Median decode TPS per request | 220.2 | 168.3 | 119.1 | 93.1 |
| Median TTFT, ms | 122.9 | 161.6 | 147.8 | 179.3 |
| Completed | 24/24 | 24/24 | 24/24 | 24/24 |

22 December 2026, AI Deploy. Corpus v1.0, greedy cold nonces, ten measured
passes per category after two warmups. Median single-stream decode ranged
from 138.4 TPS on reasoning to 277.0 on file edits. The 12 prefill runs
measured 3669–3803 median prompt TPS by depth. All 80 single streams reached
their caps and bundled tokens. These are speed measurements including reasoning.
For natural stops, the separate low-effort checks passed 8/8 including tools.
[Earlier exact speculative agreement](../diagnostics/MUSE_EFFICIENT.md)
was 30/33. No production or numerical promotion.


**Specialized profiles** use the same model file. With 127488 input tokens
and 512 generated, `--route long` reached **82.1 decode TPS** versus 28.3
on shared. Total time fell from 60.8 to 49.1 seconds fresh and 18.0 to
6.5 seconds on an exact repeat. For 32 concurrent short coding prompts,
`--route short2` hit **1003 aggregate TPS** at 256 outputs and 961–964
at 512 outputs. Those forced streams are separate from BetterBench.
Two natural-stop 32-request waves averaged 472 TPS on shared, 481 on
short2 and 485 on the separate FP8 draft. All 192 task checks passed.
The 512-output comparisons finished before a later unsupported six-row
test failed in the same session. See the [evidence and rollback guidance](../diagnostics/MUSE_FLAGSHIP.md).

[vLLM 0.30 benchmark tables](../research/vllm-0.30/BENCHMARK_SUMMARY.md) · [Earlier results](../HISTORICAL_PERFORMANCE.md)

For v0.30 use non-speculative serving. MTP failed the tool gate. DFlash2 remains experimental.
