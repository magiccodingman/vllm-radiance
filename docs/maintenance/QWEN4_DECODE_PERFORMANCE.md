# Qwen4 decode performance

The baseline is the ai-deploy dual-R9700 Qwen4 qualification profile. It
uses the official Qwen4-35B-A3B FP8 target, FP8 KV, ROCm io_uring Engram,
unpacked Triton GDN and native MTP3. See
[Qwen4 qualification](QWEN4_QUALIFICATION.md) for the model, image and host
pins. Performance work uses separate Compose projects on ai-deploy.

## DFlash2 prototype

The pinned vLLM source contains the DFlash2 speculator and draft model.
Qwen4's ROCm target needs auxiliary states at the post-hyperconnection
attention input. The prototype captures those states after any
sequence-parallel gather. The
[RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/commit/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)
provides the five target-layer indices. The
[CUDA reference](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090#what-the-patch-does)
describes the matching tap boundary. The patch permits external DFlash
on ROCm with pipeline parallel size one.

Build the separate experimental image from the verified local Qwen4
runtime. The recipe checks the two source files before and after patching.
Use the separate [draft mount override](../../docker-compose.qwen4.dflash2.example.yml)
with the standalone Qwen4 Compose file. Set `QWEN4_IMAGE` to the
experimental build, `QWEN4_DFLASH2_DRAFT_DIR` to the pinned local draft
directory, and `QWEN4_SPECULATIVE_CONFIG` to this JSON value in the
experiment’s environment file. The override mounts the draft read-only
at `/models/qwen4-dflash2`.

```json
{"method":"dflash","model":"/models/qwen4-dflash2","num_speculative_tokens":3,"draft_tensor_parallel_size":2}
```

```bash
docker build --network none --pull=false \
  --build-arg QWEN4_RUNTIME_IMAGE="$VERIFIED_QWEN4_RUNTIME_TAG" \
  --tag radiance-local:qwen4-dflash2-experiment \
  -f upstream/vllm-qwen4-engram/Dockerfile.dflash2 \
  upstream/vllm-qwen4-engram
```

Render the experimental settings before starting an isolated project:

```bash
docker compose --project-name qwen4-dflash2 --env-file "$QWEN4_EXPERIMENT_ENV" \
  -f docker-compose.qwen4.example.yml \
  -f docker-compose.qwen4.dflash2.example.yml config
```

The draft weights are supplied separately. The image contains only the
runtime adaptation. Use the inherited device FP8 KV and disk Engram
settings for the matched comparison.

## Measured status

The initial 2K C# comparison used the same target image, settings, prompts
and output limit with speculation off, MTP3, DFlash2 at draft width seven,
and DFlash2 at draft width three. The median warmed single-request rates
including prefill were 39.1, 69.1, 156.3 and 119.3 output tok/s respectively.
Width seven failed six of twelve strict greedy witnesses versus target-only
decode. Width three passed all twelve. The broader C#, prose, context and
serving checks are tracked separately.
[Matched short-context receipt](../../benchmarks/results/20261205-qwen4-decode-performance/speculative-tier0.json).

MTP3 local argmax passed exact parity but lost single-request throughput
in the same workload. It remains disabled.
[Local argmax receipt](../../benchmarks/results/20261205-qwen4-decode-performance/mtp-local-argmax.json).

## Upstream candidates reviewed

The kickoff comparison from vLLM `937ab3837e9b1` to `f3698f2ce752`
contained 48 new commits. The December 5 recheck found v0.34.0 still
the latest stable release. Main `43dbbf4cd56b` added one
[SleepMode CPU-backup allocation fix](https://github.com/vllm-project/vllm/pull/72037)
since kickoff, outside the active decode path.

- [vLLM #71999](https://github.com/vllm-project/vllm/pull/71999) wires
  the quantization config into the AMD target and MTP output heads.
  The official FP8 checkpoint index has a head weight and no head
  scale tensor. Treat this as a quantized-head compatibility fix.
  A throughput experiment would also need a verified quantization
  path for the head.
- [vLLM #69442](https://github.com/vllm-project/vllm/pull/69442) updates
  AITER to v0.1.30.post2 with FlyDSL 0.5.3 and adjusts MXFP4 dispatch.
  Keep that stack change separate from the official FP8 DFlash2
  comparison so dispatch and speculative effects remain attributable.
- [vLLM #72079](https://github.com/vllm-project/vllm/pull/72079) changes
  the NVIDIA hyperconnection combine/norm implementation. The AMD
  kernel uses a separate file with a tiled reduction. The RDNA4
  experiment tests scalar injection independently from the full-width
  tile and checks exact BF16 outputs against the installed AMD kernel.
- [machddev's Radiance fork](https://github.com/machddev/radiance-r9700-qwen4/tree/6258fac456616aa55c78df2d164c8099695f2a24)
  offers an external reference for launch chains, QSA selection and
  DFlash2 scheduling. Its DFlash2 profile uses BF16 KV, RAM Engram
  and a different TP transport. Compare kernel ideas under the
  selected FP8 KV and disk-backed profile before porting them.

## Matched context comparison

The wider comparison uses explicit 2,048-, 32,512- and 65,024-token
prompts, a 128-token generation cap, fresh cache salts, and two measured
waves per shape after warmup. Streaming token IDs identify the first
and last output chunks. Decode throughput excludes the first chunk,
while whole-wave output throughput includes prefill and queuing.

DFlash2 at width seven produced identical token IDs and finish reasons
to MTP3 for 32 of 32 requests in this matrix. At 2,048 C# input tokens,
its single-request decode rate was 208.7–208.8 tok/s against 92.7–93.9
for MTP3. At 65,024 C# tokens, the corresponding ranges were 135.5–143.7
and 87.8–88.8 tok/s. The independent strict witnesses in the shorter
suite still disagree for width seven. Keep it as a profiling control.
[Context matrix and profiler receipt](../../benchmarks/results/20261205-qwen4-decode-performance/decode-context-matrix-k7.json).

The short decode traces show GEMM, MoE, and collective kernels among
the largest duration groups. The rank with the longer collective
duration changes between the two drafters. These are GPU event-duration
sums across a fixed iteration window. They include wait time and do not
directly identify critical-path duration or the cause of the rank skew.

The packaged three-token image matched all 32 comparative outputs.
Its single-stream C# decode measured 182–183 tok/s at 2K, 177–183
at 32K, and 171–176 at 65K. MTP3 measured 93–94, 92, and 88–89
tok/s respectively. Three-token DFlash2 also passed three exact GDN
prefix resumes, two streaming retrieval cases through 65,024 input
tokens, and eight open-object tool wire cases.
[Packaged three-token receipt](../../benchmarks/results/20261205-qwen4-decode-performance/decode-context-matrix-k3.json).

## External dual-R9700 reference

The pinned machddev Radiance 2.5.0 fork reports 318.8 tok/s for short
DFlash2 generation, 256.0 tok/s averaged over five domains, and 154.1
tok/s at 128K. Its fast MTP profile reports 199.2 tok/s at 128K and
999.5 aggregate generation tok/s at concurrency 16. These measurements
use a separate engine, converted weights, BF16 KV, RAM-backed embeddings
and 96 GB of host RAM. Compare on identical input IDs, generation caps,
context, and concurrency before attributing the gap to any one kernel.

The fork's draft-width and verification-depth selection is relevant to
our observed width sensitivity. Any adaptation must pass the strict
output witnesses at each width it can select. Its fused draft-side
QKV/RoPE/KV path is a separate comparison. Measure draft-side launches
and their share of iteration time before adapting that fusion to FP8 KV.

## BetterBench mixed workloads

BetterBench 0.2.2 used an 8,192-token server context and matched
settings on both arms. Each of eight categories had four measured
requests. The category-weighted median decode score rose from 82.2 to
147.3 tok/s with DFlash2, a 79% gain. Code rose from 85.2 to 163.1,
JSON from 93.5 to 180.4, and prose from 65.2 to 111.7 tok/s.
All 32 single-stream requests passed on each arm, with matching
category-level completion lengths and finish-reason counts. This
benchmark measures speed and HTTP completion. Use the separate exact
token and functional gates for output correctness.

| Client concurrency | MTP3 aggregate output tok/s | DFlash2 aggregate output tok/s |
| ---: | ---: | ---: |
| 1 | 74.0 | 139.7 |
| 2 | 112.1 | 151.3 |
| 4 | 180.9 | 291.2 |
| 8 | 240.2 | 299.9 |

Each load level completed 12 of 12 requests. Throughput includes
prefill and queuing. At concurrency eight, median TTFT was roughly
2.1 seconds on both arms. The measured prefill prompts contained about
1.5K, 3K, and 5.2K tokens, with similar median TTFT in both modes.
[Matched BetterBench receipt](../../benchmarks/results/20261205-qwen4-decode-performance/betterbench-pair.json).

## 128K restart and capacity check

The same packaged image loaded cold and restarted at 131,072 context
with concurrency two, 2.5 GiB of device FP8 KV per rank, direct
io_uring Engram, and zero host KV offloading. Both waves completed two
uncached 130,048-token C# prompts and generated 128 tokens per request
without preemptions, container swap use, or OOM events. Sampled host
available memory stayed above 41 GiB. Streaming structured retrieval
at 130,048 tokens and the interleaved request-local whitespace gate
passed after restart.

These waves validate capacity. They took 52–60 seconds end to end,
with the second request's prefill overlapping the first request's
decode. Use the matched matrix through 65K for throughput comparisons.
Host-KV-offloaded DFlash2 and higher concurrency at 128K need their
own qualification. The existing MTP3 configuration remains the
default.
[Restart and capacity receipt](../../benchmarks/results/20261205-qwen4-decode-performance/dflash2-128k-qualification.json).
