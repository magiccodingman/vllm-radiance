# vllm-radiance

[Start here](docs/getting-started.md) · Compose runs vLLM. Muse and Nanbeige RAD2 use standalone Radiance.

[Profiles](performance/README.md) · [Tune another GPU](docs/performance/OPTIMIZATION_PLAYBOOK.md) · [Validate](docs/maintenance/VALIDATION_WORKFLOW.md) · [2.14 candidate](upstream/standalone-214/GPU.md) · [2.13 control](upstream/standalone-213/README.md)

[Documentation index](docs/README.md) · [Numerical diagnostics](docs/diagnostics/README.md)

[![Docker Hub](https://img.shields.io/docker/v/magiccodingman/vllm-radiance?sort=semver&label=Docker%20Hub&logo=docker)](https://hub.docker.com/r/magiccodingman/vllm-radiance)
[![Docker Pulls](https://img.shields.io/docker/pulls/magiccodingman/vllm-radiance?logo=docker)](https://hub.docker.com/r/magiccodingman/vllm-radiance)

A vLLM inference-server image for the **AMD Radeon AI PRO R9700 (gfx1201 / RDNA4)**.
This branch upgrades the source platform to **stable vLLM 0.35.0** and a pinned ROCm 10.0 /
AMD Torch 2.13 / Triton 3.8 / AITER 0.1.26 stack. It retains Radiance's MXFP4 W4A8,
GDN correction, FP8 GEMM, structured-output and opt-in speculative paths.

> **Upgrade candidate.** See the [0.35 reconciliation and remaining gates](docs/maintenance/V035_UPGRADE.md).
> Prior GPU results apply to their original images. Check device coverage per profile.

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

## Muse Glimmer 1.5 30B INT4 QAD IQR V4

[Download the IQR V4 family](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4).
The **IQ4R V4 DFlash2 Vision** file uses the [concurrent numerical build](upstream/standalone-214/CONCURRENCY.md)
on qualified R9700 profiles. Keep GPU count fixed for greedy replay. At each
GPU count, target and draft matched all 151 continuation probes, 96 streamed
requests, 64 short and 32 long boundary checks.

Aggregate output tokens/s including prompt time. C is submitted concurrency.
Short uses a shared 171-token prompt and 256 forced outputs. Mixed uses
distinct 512-token histories and 128 forced outputs.

| R9700 | Workload | C1 | C4 | C8 | C16 | C32 |
|---|---|---:|---:|---:|---:|---:|
| One | Short | 161 | 341 | 460 | 605 | 662 |
| One | Mixed | 67 | 169 | 244 | 303 | 343 |
| Two, TP2 | Short | 309 | 596 | 790 | 1,058 | 1,169 |
| Two, TP2 | Mixed | 126 | 315 | 427 | 520 | 593 |

Mixed C1 and C32 average two prompts or waves. On two GPUs the corrected
reference averaged 500 TPS at mixed C32. Two-turn tool tasks reached 275 TPS
and short C# tasks reached 993 TPS at C32, with natural stops. These are
separate workloads. The historical speed profile changed answers with batching.

In a separate TP2 text test at **256K per request**, 16 cached agents
sustained 385 aggregate TPS in shared decode (23.6 median per agent).
Loading all 16 histories from scratch and emitting 384 tokens each took
31 minutes. Budget for cold prefill before planning sustained workloads.

All throughput rows use greedy decoding, adaptive DFlash2, INT8 KV and media
disabled. Pass `--set mm-max-patches=0` to the
[profile resolver](performance/README.md#refreshed-muse-iqr-v4).
See [controls, failures and results](benchmarks/results/20261229-iq4r-concurrency/README.md)
and [earlier measurements across all tiers](benchmarks/results/20261229-muse-iqr-v4/README.md).

### Historical Muse INT4 QAD control (formerly Efficient)

On two R9700s with DFlash2 and INT8 KV, short C32 averaged **1,081 aggregate TPS**
vs 1,048 on 2.13. Mixed C32 measured **526** vs 522. BetterBench weighted decode
including reasoning reached **226 TPS** vs 220. An immediate 261,120-token repeat
reused 258,048 tokens and started in 1.81 seconds, after a 114.75-second cold start.
These tests use different workloads. Greedy output changed between versions.
See [results and limits](upstream/standalone-214/GPU.md) and the
[opt-in resolver](performance/README.md#standalone-214-on-one-or-two-r9700s).
Existing defaults and the ABI 53 rollback remain available.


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

Prefix caching remains enabled; hybrid state caching follows APC. Disable it only for a cold,
nonce-disjoint benchmark or a deliberate maximum-capacity experiment. Recreate the container after changing
modes:

```bash
docker compose down
docker compose up -d
```

## Measured capacity on two 32 GiB R9700s

[Capacity, CPU KV offload and performance tables](https://github.com/magiccodingman/vllm-radiance/blob/main/docs/performance/R9700_TABLES.md)
cover FP8 and Quark MXFP4, context limits, concurrency, and earlier Muse BetterBench results.
Choose a tested configuration for your model and reserve VRAM headroom.

## Measured performance

On the earlier Muse file, the standalone numerical build matched greedy target and DFlash2
on 151/151 paired continuations at each GPU count. At C32 it delivered 494 aggregate
TPS on two R9700s versus 526 for the speed profile (512 input, 128 output).
Keep GPU count fixed for repeatability.
[Scope and tradeoffs](https://github.com/magiccodingman/vllm-radiance/blob/main/upstream/standalone-214/INVARIANCE.md).

For supported Muse vision files, the standalone 2.14 profile defaults
to local NVMe with a five-minute RAM hold. The Docker image includes the
[standalone build kit and startup generator](https://github.com/magiccodingman/vllm-radiance/blob/main/upstream/standalone-214/STARTUP.md)
under `/opt/radiance-kit`. The default server remains vLLM.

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
