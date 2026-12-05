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
