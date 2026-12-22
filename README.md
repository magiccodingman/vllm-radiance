# vllm-radiance

[Performance profiles and tuning](performance/README.md) · Resolve measured settings, inspect limits and register a new model.

[Documentation index](docs/README.md) · [Numerical diagnostics](docs/diagnostics/README.md)

[![Docker Hub](https://img.shields.io/docker/v/magiccodingman/vllm-radiance?sort=semver&label=Docker%20Hub&logo=docker)](https://hub.docker.com/r/magiccodingman/vllm-radiance)
[![Docker Pulls](https://img.shields.io/docker/pulls/magiccodingman/vllm-radiance?logo=docker)](https://hub.docker.com/r/magiccodingman/vllm-radiance)

A vLLM inference-server image for the **AMD Radeon AI PRO R9700 (gfx1201 / RDNA4)**.
This branch upgrades the source platform to **stable vLLM 0.35.0** and a pinned ROCm 10.0 /
AMD Torch 2.13 / Triton 3.8 / AITER 0.1.26 stack. It retains Radiance's MXFP4 W4A8,
GDN correction, FP8 GEMM, structured-output and opt-in speculative paths.

> **Upgrade candidate.** See the [0.35 reconciliation and remaining gates](docs/maintenance/V035_UPGRADE.md).
> Prior GPU results apply to their original images. Device validation is pending.

The primary qualified production topology remains two R9700s (TP2), native FP8 or AMD Quark
MXFP4 weights, and FP8 KV. Source/MR updates do not publish or deploy an image. NVFP4→MXFP4
remains default-off load-time requantization, with unqualified NVFP4A16 conversion rejected.
Speculative modes remain opt-in; strict cross-mode output equivalence has not been established.

This fork credits StillDeadcode's maintained [radiance](https://codeberg.org/StillDeadcode/radiance)
kernels and its retired vLLM/libr4d lineage. The current attention and GDN scan families are
adapted to our retained Python ABI; private extensions and collectives still use the legacy
compatibility base. This is a selective kernel migration, not adoption of the standalone engine.
[Upgrade provenance and compatibility boundaries](docs/V033_UPGRADE.md) also record selected
GGZ14/amittell and vLLM follow-ups. Published images remain at
[`magiccodingman/vllm-radiance`](https://hub.docker.com/r/magiccodingman/vllm-radiance).

Two additional opt-in laboratories preserve the qualified default: immutable,
checkpoint-bound FP8 attention/KV calibration sidecars for fidelity work, and
an offline collect → tune → verified-serve PyTorch TunableOp workflow for
residual BLAS GEMMs. Neither is enabled until its exact model/profile passes
the normal correctness and benchmark gates. See
[FP8-KV calibration and persisted TunableOp](docs/FP8_KV_TUNABLEOP.md).

Native LFM3 FP8 text is experimental: exact greedy batch parity fails. See
[LFM3 source, configuration and qualification](docs/LFM3.md).

## Runtime defaults and optional research

[Qwen4 MXFP4 · qwen4-sha-REV](docs/numerical-assurance/IE027_RC1.md)

Qwen4 FP8 has a separate [dual-R9700 qualification profile](docs/maintenance/QWEN4_QUALIFICATION.md)
with a pinned development image, native MTP, and RAM or disk-backed Engram.
Use [the Qwen4 Compose example](docker-compose.qwen4.example.yml) in its own
project. It starts at TP2 with FP8 KV, zero general CPU weight offload, a
32,768-token context, two sequences, and one MTP draft token. Choose the
Engram mode explicitly. Direct io_uring uses the scoped Docker seccomp profile.
The example defaults to shared-memory RCCL. The qualification notes compare
that transport with peer IPC for coding and mixed-context workloads.
The qualification notes give the measured limits for longer contexts and
mixed workloads, including the current restriction on concurrent host KV.
The unpacked Triton GDN candidate uses three draft tokens and explicit
graph and recurrence overrides. Its live tool and JSON gates and
216-request soak are indexed in the qualification notes.

The [opt-in Qwen4 DFlash2 profile](docs/maintenance/QWEN4_DECODE_PERFORMANCE.md)
uses a separate image and a pinned three-token drafter. On dual R9700s
with FP8 KV and disk-backed Engram, it raised matched BetterBench decode
from 82 to 147 tok/s and single-stream C# decode at 65K from 88–89 to
171–176 tok/s. The packaged image passed restart and two concurrent
130,048-token requests without host KV offload. The profile links to
setup steps, correctness checks, benchmark receipts, and tested limits.
Native MTP remains the Qwen4 default.

Portable defaults remain non-speculative (`RADIANCE_FAST_DRAFT=0`, no speculative config).
The native GDN extreme-decay correction is included; rebuild state computed under the old scan.
Verify-head acceleration requires `RADIANCE_FAST_DRAFT=1`; TP2 keeps the full target head,
while TP1's approximate shortlist remains experimental.

[Runtime/research boundaries](docs/RUNTIME_AND_RESEARCH.md) explain optional conformance and
D7 tooling, configuration and qualification. They do not alter serving defaults.
[Current TP2/DFlash-7 qualification](benchmarks/results/20261008-pr8-11-production-qualification/README.md)
records corrected-reference agreement, tool/capacity gates and the measured prefill cost.

## Quick start

The portable Compose file contains no machine-local paths. Copy the environment template and point it at
your model directory:

```bash
git clone https://gitlab.sayou.io/lance-wright/vllm-radiance.git
cd vllm-radiance
cp .env.example .env
# Edit MODELS, MODEL_PATH, and SERVED_MODEL_NAME in .env.
mkdir -p vllm-cache
docker compose up -d
docker compose logs -f
```

The reusable baseline is native FP8 weights, FP8 KV, TP2, 16K maximum context, 85% GPU allocation, an
eight-request admission ceiling, and automatic prefix caching with hybrid-GDN state alignment. It listens
on `0.0.0.0:8000`, retains language and vision support, enables Qwen tool/reasoning parsers, loads the
checkpoint-native chat template and generation defaults, and allows clients to override request-level
sampling and reasoning effort.

`MAX_NUM_SEQS` is an admission ceiling—not a promise that every admitted request can simultaneously reach
`MAX_MODEL_LEN`. Select both from the measured capacity tables below.

Common operations:

```bash
docker compose up -d
docker compose ps
docker compose logs -f vllm
curl -fsS http://localhost:8000/health
docker compose down
```

Host paths, GPU IDs, private image tags, and local overrides belong in the gitignored `.env` or an ignored
`docker-compose.dev.yml`, never in the public Compose file. See `.env.example` and
`docker-compose.dev.example.yml` in the
[source repository](https://gitlab.sayou.io/lance-wright/vllm-radiance).

## Target formats

### Native FP8

The default Compose profile expects a native-FP8 checkpoint:

```dotenv
WEIGHT_QUANTIZATION=fp8
GPU_UTIL=0.85
MAX_MODEL_LEN=16384
MAX_NUM_SEQS=8
```

Radiance keeps its preshuffled block-FP8 dispatcher, fused RMSNorm/FP8 quantization, split-K fixes, R4D
attention/GDN, and custom TP2 all-reduce. Replacing the FP8 dispatcher with the generic upstream AITER
linear path was 9–11% slower in matched controls.

### AMD Quark MXFP4 with native W4A8

For [`amd/Qwen3.8-27B-Quark-AWQ-MXFP4`](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4), point
`MODEL_PATH` at the checkpoint and use:

```dotenv
WEIGHT_QUANTIZATION=auto
RADIANCE_MXFP4=1
RADIANCE_MXFP4_W4A8=1
RADIANCE_MXFP4_W4A8_MIN_M=0
RADIANCE_MXFP4_DECODE_MAX_M=64
RADIANCE_MXFP4_TN4_MIN_M=2048
RADIANCE_MXFP4_WPERM=1
RADIANCE_MXFP4_DECODE_NT=1
```

`auto` lets vLLM consume the checkpoint's Quark metadata. On gfx1201, W4A8 retains packed OCP group-32
MXFP4 weights and dynamically quantizes activations to FP8 E4M3 so the kernels use RDNA4's native FP8 WMMA
path. Keep `RADIANCE_MXFP4_W4A8_MIN_M=0`: the generic AITER W4A4 fallback is numerically incorrect for one
of the qualified Qwen GDN projections. The decode-shaped kernel covers `M<=64`; larger batches use the
prefill kernel.

The final two switches are the qualified RX5-safe decode subset. They store
weights in the kernel's fragment order and use non-temporal decode loads. The
more aggressive RX5 A-tiled, norm-quant, and FP8-stream paths remain available
only as disabled experiments; do not infer that `RX5` as a whole is qualified.

The checkpoint's embedded MTP tensors are BF16. Add `RADIANCE_QUARK_BF16_MTP=1` only when selecting its MTP
profile. Non-spec and DFlash do not need that override.

Implementation, numerical controls, provenance, and immutable runs are documented in
[MXFP4/W4A8 on dual R9700](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/MXFP4_W4A8_R9700.md).

The later ggz14 RX4 traced-quant and FP8 residual-stream kernels are included
but remain off by default. On this dual-R9700 qualification they produced only
a mixed +2.1% weighted single-stream signal, regressed ITL 1%-low by 21%, did
not improve c1/c2/c8 or prefill, and failed strict greedy/tool-call gates. Do
not enable `RADIANCE_NORMQUANT_FUSION` or `RADIANCE_FP8_STREAM` in production;
see the [RX4 continuation report](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/MXFP4_RX4_CONTINUATION.md).
The subsequent safe-kernel selection, FP8-KV calibration work, and complete
RX5 negative results are recorded in the
[RX5 continuation report](docs/research/rdna4-mxfp4/MXFP4_RX5_FP8KV_CONTINUATION.md).

### Qwen3.5-35B-A3B Quark MXFP4

Use the dedicated dual-R9700 profile for AMD's
[Qwen3.5-35B-A3B-MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.5-35B-A3B-MXFP4):

```bash
docker compose -f docker-compose.yml -f docker-compose.quark-moe.yml up -d
```

Set `MODELS` to the directory containing the checkpoint. The profile defaults to
`MODEL_PATH=/models/Qwen3.5-35B-A3B-MXFP4-amd`, TP2, an 8,192-token context,
four concurrent sequences, FP8 KV and non-speculative decoding. It selects
Triton attention for this model's GQA=8 geometry and AITER Triton W4A16 for
the eligible routed experts. The packed weights remain MXFP4 and expert
activations use BF16. Set `RADIANCE_QUARK_MXFP4_MOE=0` to use the stock
checkpoint dispatch. In the historical matched TP2 tests, the native path increased
single-stream decode from 9.76 to 66.72 tok/s. On the four-request 8K wave,
stock had lower median time to first token, 2.65 s versus 8.63 s. The
activation-precision change can change generated text. Use stock dispatch
when long-prompt TTFT or stock output behavior takes priority. Final candidate
TP2 gates and the separate single-card evidence are in the
[RDNA4 qualification report](docs/maintenance/RDNA4_UPSTREAM_QUALIFICATION.md).

## Serving modes

Choose exactly one mode. `RADIANCE_SPECULATIVE_CONFIG` contains either MTP or DFlash; the modes are not
cumulative.

When moving an existing deployment to vLLM 0.35, remove `VLLM_USE_V2_MODEL_RUNNER`
from environment overrides and `disable_padded_drafter_batch` from speculative JSON.
Check both private Compose overrides and command-line flags.

| Mode | Separate drafter | Required profile |
|---|---|---|
| Qualified non-spec | No | Leave speculative variables unset |
| Fast MTP | No; head is stored in the target | MTP JSON plus `RADIANCE_FAST_DRAFT=1` |
| Experimental DFlash2 | Yes | V2 runner, `PIECEWISE` graphs, draft TP2, matched context, fast draft |

### Fast MTP

For a Qwen checkpoint with an in-checkpoint MTP head:

```dotenv
RADIANCE_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":8,"attention_backend":"R4D"}'
RADIANCE_FAST_DRAFT=1
```

K8 is a ceiling. Radiance's dynamic controller may select a shallower depth based on confidence and active
batch size. Fast draft uses an INT2-g128 LM-head copy with exact top-64 reranking; target verification remains
in place.

### DFlash2

For the native-FP8 ARA target and its selective-FP8 drafter:

```dotenv
MAX_MODEL_LEN=8192
RADIANCE_COMPILATION_CONFIG='{"cudagraph_mode":"PIECEWISE"}'
RADIANCE_FAST_DRAFT=1
RADIANCE_SPECULATIVE_CONFIG='{"method":"dflash","model":"/models/Qwen3.8-27B-heretic-ara-DFlash2-fp8-magiccodingman","num_speculative_tokens":7,"draft_tensor_parallel_size":2,"attention_backend":"TRITON_ATTN","max_model_len":8192}'
```

For AMD's Quark MXFP4 target, use the target-matched
[`tcclaviger/Qwen3.8-27B-DFlash2-FP8`](https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8)
drafter. `RADIANCE_FAST_DRAFT=1` runtime-quantizes eligible draft linears to W4 and uses the INT2 exact-rerank
head. The target retains R4D attention while the drafter uses Triton attention. The current image also
merges GDN input projections, uses libr4d's fused speculative GDN update, increases exact-rerank width to
64, and narrows DFlash verification per request only at c5 and above when observed acceptance says the
full K7 target verification is wasteful. Every optimization is independently reversible through the
controls documented in `benchmarks/README.md`.

Prefix caching remains enabled; v0.33 hybrid state caching follows APC. Disable it only for a cold,
nonce-disjoint benchmark or a deliberate maximum-capacity experiment. Recreate the container after changing
modes:

```bash
docker compose down
docker compose up -d
```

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
[ROCm KV-offload registration hardening](docs/ROCM_KV_OFFLOAD_REGISTRATION.md).

## Measured performance

### Muse Glimmer 1.5 30B • INT4 Efficient DFlash2 on one or two R9700s

[One R9700](docs/diagnostics/MUSE_SINGLE_GPU.md) delivered **124.3 weighted BetterBench decode TPS** and 332.4 aggregate TPS at C8. The adaptive short-prompt wave reached 615.7 TPS at C32. A separate single request completed 131,072 total tokens. [TP1 build and profiles](performance/README.md#single-card-efficient).

[Experimental profiles](performance/README.md#muse-int4-efficient-on-dual-r9700) · [BetterBench report](benchmarks/results/20261222-muse-peak/betterbench/report.md) · [Tuning and evidence](docs/diagnostics/MUSE_FLAGSHIP.md) · [Experimental live DFlash2 scheduling](docs/diagnostics/MUSE_SCHEDULER.md)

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
[Earlier exact speculative agreement](docs/diagnostics/MUSE_EFFICIENT.md)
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
test failed in the same session. See the [evidence and rollback guidance](docs/diagnostics/MUSE_FLAGSHIP.md).

### Current vLLM 0.30 publication — 2026-09-22

BetterBench v0.2.2 / corpus v1, **10 measured passes/category**, two warmups/category,
greedy cold nonce prompts, TP2, FP8 KV, 8K/C8, 85% GPU allocation, 4,096 batch tokens,
PIECEWISE, prefix off, safe WPERM/decode-NT profile. Same Quark target and matched
tcclaviger DFlash2 revisions throughout; fixed depths, no tuning. Each mode completed
80/80 category measurements, 24/24 requests at each concurrency, and 12/12 prefill measurements.

| Mode | Weighted TPS | ITL 1%-low TPS | TTFT p50 ms | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-spec — recommended | 53.9 | 51.7 | 64 | 53.3 | 101.8 | 181.4 | 304.1 |
| Fast MTP K4 — **tool gate FAIL** | 135.6 | 109.7 | 67 | 128.7 | 227.3 | 360.2 | 463.9 |
| Fast DFlash2 K5 — experimental | 172.3 | 139.0 | 65 | 154.2 | 281.3 | 414.6 | **610.4** |
| Fast DFlash2 K7 — experimental | **186.7** | **143.5** | 64 | **173.5** | **293.7** | **446.6** | 510.2 |

Concurrency columns are **aggregate** TPS, not per-request TPS. All speculative modes
matched only **1/8** strict non-spec fixed outputs; K5/K7 matched 6/8 each other.
Non-spec and both DFlash lanes passed **30/30** sampled required-tool checks.
MTP passed **29/30**: one unfinished tool JSON entered a whitespace loop and hit its
1,024-token limit. Its numbers are retained as experimental measurements, **not
successful tool-serving qualification**. No gate was relaxed. Non-spec is the safe
recommendation; K7 is the fastest measured single-stream option only when these
speculative limitations are acceptable. K5 performed better at c8.

Category medians for the recommended control and fastest experimental lane:

| Category | Non-spec TPS | Non-spec ITL low | Non-spec TTFT ms | K7 TPS | K7 ITL low | K7 TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| Chat | 53.7 | 45.7 | 64.8 | 134.3 | 105.9 | 66.6 |
| Code | 53.9 | 52.2 | 63.2 | 190.5 | 116.1 | 63.1 |
| File edit | 53.9 | 51.8 | 66.0 | 222.1 | 175.5 | 67.4 |
| JSON | 53.9 | 52.0 | 64.8 | 249.1 | 220.6 | 64.3 |
| Math | 54.0 | 51.9 | 63.0 | 238.9 | 189.8 | 62.4 |
| Prose | 54.0 | 51.9 | 63.6 | 130.5 | 104.6 | 63.2 |
| Reasoning | 53.7 | 51.7 | 64.4 | 144.7 | 112.3 | 63.5 |
| Summarization | 54.0 | 52.6 | 67.7 | 210.3 | 187.8 | 68.4 |

Standard cold-prefill throughput (prompt tokens / TTFT):

| Mode | nominal 2K | nominal 4K | nominal 7K |
|---|---:|---:|---:|
| Non-spec | 4,056.4 | 4,480.0 | 4,367.2 |
| MTP K4 — tool gate failed | 4,239.0 | 4,531.3 | 4,348.2 |
| DFlash2 K5 — experimental | 4,040.9 | 4,458.4 | 4,283.7 |
| DFlash2 K7 — experimental | 4,044.1 | 4,456.5 | 4,280.8 |

Actual median prompt lengths were **1,556 / 3,023.5 / 5,226**, not exact 2K/4K/7K.
See the [publication report](docs/research/vllm-0.30/V030_PUBLICATION_20260922.md) for every mode's category
table, acceptance, per-request concurrency TPS, caveats and immutable artifacts.
These are current platform results; older source/profile results are historical
context, not an isolated “v0.30 improved by X%” experiment.

See the [historical performance report](docs/HISTORICAL_PERFORMANCE.md)
for the safe RX5 and earlier Radiance benchmarks, including the associated
configuration, negative results, and run artifacts.

## What is included

- **libr4d 0.5.0:** RDNA4 attention, GDN prefill/decode/spec-state handling, vision flash attention, exact and
  rotated-six-bit TP2 all-reduce, BF16/DFlash GEMMs, and DFlash-specific kernels.
- **Radiance FP8 paths:** preshuffled block-FP8 GEMMs, split-K alignment fixes, fused RMSNorm/quantization,
  and guarded fallbacks.
- **Native Quark MXFP4/W4A8:** packed OCP group-32 weights with dynamic FP8 activation quantization and
  separate small-M decode and prefill kernels.
- **Fast speculative drafting:** dynamic MTP depth, verbatim n-gram tails, INT2 exact-rerank heads, and W4
  DFlash draft linears.
- **Hybrid-safe prefix caching:** automatic prefix caching with GDN convolution/recurrent-state restoration
  through native hybrid prefix caching (APC).
- **Spec-safe structured output:** upstream XGrammar termination and reasoning-boundary fixes prevent
  speculative draft batches from overrunning or desynchronizing the tool-call grammar; Qwen structural-tag
  normalization also preserves open nested objects used by generic deferred-tool wrappers.
- **Topology qualification:** a background startup sweep reports GPU enumeration, P2P access, NUMA distance,
  and peer-copy bandwidth.

Unsupported geometries fall back per operator. AITER, FLA, Triton, and RCCL controls remain available for
matched experiments.

## Build

The candidate source build uses these pins. Published tags may refer to earlier versions;
use explicit image digests and inspect the source/version labels.

| Component | Version/pin |
|---|---|
| vLLM | 0.35.0, `4cc0dd4cb95e7cbe783e2532778520cfda95b914` |
| AMD PyTorch | 2.13.0, `0e8e47fd5bb5cd734b6194b92e941075e932c925` |
| AMD Triton | 3.8.0, `669b31acc1dd1b3fd93286afd5db67f65d9f7557` |
| AITER | 0.1.26, `84077b3c0461dac1f0f3f8b9590a9282e2035a2f` |
| libr4d attention/GDN scan | maintained `451b136874084650992668bed9e8662deb58de88`; Python ABI base `e8de4bc1f3dbd608dcb8d3ffceb6b48acdf83bb7` |
| ROCm userspace | 10.0.0, digest pinned in Dockerfile |
| Transformers / XGrammar / FlyDSL | 5.18.0 / 0.2.9 / 0.4.0 |

```bash
docker build \
  --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
  --label "org.opencontainers.image.version=$(cat VERSION)" \
  -t vllm-radiance:$(cat VERSION) \
  --build-arg RADIANCE_VERSION=$(cat VERSION) \
  .
```

The multi-stage build compiles the stack for `gfx1201`, prunes unrelated ROCm device code, builds libr4d with
the image's `hipcc`, and copies only the runtime into the release stage. A compiler and headers remain in the
release image because AITER JIT-compiles kernels on first use. An older pruned image measured 3.66 GiB compressed,
down from 9.35 GiB before pruning; those sizes do not describe this candidate. A full build takes hours; `Dockerfile.patch` provides a guarded overlay for
ordinary Radiance/libr4d iteration without rebuilding PyTorch and the compiler stack.

Do not independently bump PyTorch, Triton, torchvision, or vLLM. The qualified versions are a compiler stack,
and an earlier mismatched combination caused sustained TP hangs.

## Documentation

- [ROCm idle CPU workaround and validation](docs/ROCM_IDLE_CPU.md)
- [DFlash sampling and GDN prefill numerical corrections](docs/NUMERICAL_CORRECTIONS.md)
- [Upgrade and reproducibility history](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/UPGRADE_PROGRESS.md)
- [Stable vLLM v0.28 upgrade and qualification](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/V028_UPGRADE.md)
- [Radiance 0.9.3 / libr4d 0.5.0 qualification](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/RADIANCE_093_R4D050_MXFP4.md)
- [MXFP4/W4A8 implementation and validation](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/MXFP4_W4A8_R9700.md)
- [RX4 MXFP4 continuation and qualification](docs/research/rdna4-mxfp4/MXFP4_RX4_CONTINUATION.md)
- [Compose capacity and prefix-cache qualification](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/COMPOSE_CAPACITY.md)
- [DFlash2 optimization and correctness investigation](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/DFLASH2_OPTIMIZATION.md)
- [XGrammar speculative-decoding backport](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/XGRAMMAR_SPECULATIVE_BACKPORT.md)
- [Qwen open nested-object tool-call fix](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/QWEN_OPEN_OBJECT_TOOL_FIX.md)
- [BetterBench methodology and earlier mode comparison](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/docs/LIBR4D_BETTERBENCH.md)
- [Benchmark laboratory usage](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/benchmarks/README.md)
- [Complete runtime knob reference](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/main/DOCKERHUB.md)

The source repository is the canonical location for detailed qualification evidence. This landing page is
intentionally concise so the same content can be published as the Docker Hub repository overview.

## Upstream and attribution

This fork exists on top of two unusually strong RDNA4 efforts:

- [StillDeadcode/vllm-radiance](https://codeberg.org/StillDeadcode/vllm-radiance) and
  [StillDeadcode/libr4d](https://codeberg.org/StillDeadcode/libr4d) provide the core Radiance runtime and
  hand-written gfx1201 kernels.
- [ggz14/radiance-vllm-mxfp4](https://codeberg.org/ggz14/radiance-vllm-mxfp4), authored by Brian, is the
  source of the native Quark MXFP4/W4A8 work and the RX3/RX4 optimization series adapted here. Its original
  authorship is preserved in the Git history.

The continuation pins the exact audited ggz14 upstream commit in its qualification report. Changes are
ported selectively because this fork carries a different vLLM/libr4d base and additional DFlash and
correctness patches; attractive results from incompatible or failed experiments are not silently copied.

### Experimental verify-head selection

See [global candidate selection](docs/VERIFY_HEAD_GLOBAL_TOPK.md) for
configuration, measured recall, numerical differences and qualification
limits. Acceleration remains approximate; use `RADIANCE_VERIFY_HEAD=0`
for the full target head.
