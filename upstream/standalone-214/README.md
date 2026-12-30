# Standalone Radiance 2.14.0 (ABI 54)
See [IQR recipe reuse and dual-card conversion](iqr/README.md).
See [NVMe vision startup and overrides](STARTUP.md).
See [hardware findings, limitations and rollback](GPU.md).
See [the original numerical overlay](INVARIANCE.md).
For refreshed IQ4R V4 use the [concurrent numerical build](CONCURRENCY.md)
instead of the speed-only preparation below. Keep the ABI homes separate.


Isolated qualification kit. Use a clean checkout of
[StillDeadcode v2.14.0](https://git.stilldeadco.de/radiance/radiance-ro/src/tag/v2.14.0)
at `9de96b5faed138c869a36611e8f269d229454c4c`. Preparation archives
the exact Git commit and ignores the working tree. Six unrelated golden/media
fixtures trigger LFS pointer warnings. No media fixture qualification is implied.

Keep the [2.13 control](../standalone-213/README.md), ABI 53 plugins and model
files intact. Use separate homes including kernel databases. Never mix ABIs.
This kit tracks the entire source release through a pinned build, not vendoring.
It does not change the vLLM distribution, Qwen4 overlays, Kubernetes or release images.

## Reproduction

Set SRC to that clean checkout and OUT to a nonexistent scratch directory.
Use Python 3.11+, PyYAML, CMake 3.30+, Ninja and GCC 13.

```bash
set -euo pipefail
kit=$PWD/upstream/standalone-214
python3 "$kit/prepare.py" "$SRC" "$OUT"
bash "$kit/plugins.sh" "$OUT"
bash "$kit/check.sh" "$OUT"
python3 "$kit/trials.py" "$OUT/plan"
python3 "$kit/variants.py" "$OUT/plan"
for pair in "plain:$SRC" "candidate:$OUT/src"; do
    b="$OUT/${pair%%:*}"
    cmake -S "${pair#*:}" -B "$b" -G Ninja -DRAD_WITH_HIP=OFF \
        -DRAD_BUILD_TESTS=ON -DRAD_WITH_FFMPEG=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build "$b" -j 6 --target radiance llama_fp8 museglimmer_test \
        rad_suite_core rad_suite_sched rad_suite_misc rad_suite_format generator_lora_engine_test
    ctest --test-dir "$b" --output-on-failure \
        -R '^(gen_lora|lora_ops|lora|sched|generator_lora_engine|museglimmer|cvec|vision_cache|projection)_test$'
done
"$OUT/candidate/tests/rad_suite_format" --suite lora_test radiance214
for cfg in "$OUT"/plan/*.yaml; do
    RAD_TRIAL_KEY=offline-parse "$OUT/candidate/bin/radiance" --config "$cfg" --check
done
```

Offline gfx1201 compilation uses an explicit target. Run in a build environment with
ROCM_PATH set to the compiler root. Never expose devices to a build container.
Before any serving trial use the
same ABI-compatible development environment for core, libraries and plugins and
record compiler, image digest and binary hashes together.

```bash
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
export CXX="$ROCM_PATH/llvm/bin/clang++"
cmake -S "$OUT/src" -B "$OUT/hip" -G Ninja -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=OFF \
    -DRAD_WITH_FFMPEG=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$CXX"
cmake --build "$OUT/hip" -j 6 --target radiance libr4d libgeneric spechub \
    museglimmer llama_fp8 qwen4exp_fp8 qwen35_fp8
CXX="$CXX" bash "$kit/plugins.sh" "$OUT" cross
```


Build libref and libavx as well. For vision compile with RAD_WITH_FFMPEG=ON
using development headers matching the runtime FFmpeg libraries. Use
container_check.py INPUT OUTDIR with the original Efficient DF file and pass
OUTDIR as the second argument to check.sh for the actual directory checks.
Mount the matching plugin as architectures/museglimmer.so and grouped.so as
kernels/museqad.so. Use the patched llama_fp8.so for Nanbeige. Read plan.json for
plugin mapping. Extra variants are private experiments, not production defaults.
Use auto.so for vision, context, queue, target and vector, shared.so for upstream
adaptive and hybrid. Mount the synthetic vector read-only at /settings/synthetic.gguf.
It exercises mechanics only.

## Overlay decisions

- Keep packed QAD lookup, vocabulary projection, grouped HIP kernel and
  shared draft head. These weights still require the private plugin.
- Take upstream's trellis-aware FFN partitioner. The actual Efficient directory
  passed 1,230 recording checks, including both ranks across 52 layers, unequal
  10,240/9,728 cuts, shared head and negative drafter. Hardware required separately.
- Preserve the private 16/8/4/2 speculative controller, without changing other
  drafters. Recheck depth versus native scheduling and preserve fixed controls.
- Retain the narrow BF16-scale FP8 draft reader, signed Q/V LoRA fixture
  and single-rank Nanbeige shape exception. Use upstream rotated LoRA dispatch.
- Retain original and Trial 535 containers separately. A vector is not a replacement
  for edited weights. Defer IQ6R conversion and Mistral dual-drafter qualification.
- Inherit new architectures through the source pin. Build their plugins separately
  before use. A source upgrade alone cannot qualify unrelated models.

## Repeating the hardware checks

Read [measured results and selection](GPU.md). Keep the GPU lease and the previous
service definition outside this kit. Check idle cards, record the rollback inputs,
set a fresh private RAD_TRIAL_KEY and run a single isolated candidate. On a bridge
set the server bind address inside the container to 0.0.0.0 and publish only to
127.0.0.1:19883. For replicas use another isolated TP1 on 19884, pinned by its
own ROCr UUID. Set PAIR=1 only for the matrix client against those two servers.
The model and plugin mounts must match the plan. The text model, vision-bearing
model and vision-bearing replacement weights for Trial 535 are separate files.

The following examples assume a fresh server with the matching plan per command.
Use an environment with httpx, tokenizers, Pillow, DejaVu fonts and PyYAML.
RAD_TOKENIZER_ROOT contains the two pinned tokenizer directories in client.py.
Capture stdout JSONL and preserve server logs privately. Do not save credentials.

```bash
cd upstream/standalone-214
p=muse-int4-efficient-tp2-auto
python3 client.py "$p" 1,512,128,21 1,512,128,22 {2,4,8,16,32},512,128,21 32,512,128,22
python3 client.py tp2-context 1,8192,256,81 1,32768,256,82 1,65536,256,83 \
    1,130048,256,84 1,261120,256,85 1,261120,256,85
python3 client.py "$p" fixed >after.jsonl
python3 client.py muse-int4-efficient-tp2-shared-slots >muse.jsonl
python3 client.py nanbeige-tp1-draft-slots >nano.jsonl
python3 review.py before.jsonl after.jsonl muse.jsonl nano.jsonl
python3 probe.py "$p"
python3 probe.py tp2-vector
python3 probe.py tp1-vision-disk
python3 probe.py tp2-fleet-ram
python3 client.py tp2-fleet-ram fleet
```

For before.jsonl run the same fixed client with 2.13 and its own home and plugins.
The signed adapter fixtures are described in the [2.13 notes](../standalone-213/GPU.md).
The vector fixture deliberately uses direction.1 through direction.51. The loader
rejects direction.52. Pass it only to the vector plan.

For the short wave test reuse ../muse-meta/traffic.py and its JSON fixtures in a
scratch copy, set the tasks file in the output folder to chat, change both local
ports 18746/18747 to 19883/19884 and set the httpx client's Authorization header
from RAD_TRIAL_KEY (Bearer scheme, trust_env=False). Keep the endpoint private.
For BetterBench use benchmarks/bin/run_betterbench.sh with standard, model muse15,
the same private base URL ending in /v1, and bearer authentication scoped to that
loopback port. The receipts count generated reasoning tokens. Inspect visible
answers independently with probe.py.

Rollback by stopping the experimental instance, verifying devices and locks are
released, checking the previous files against the pre-run hashes and restoring the
previous unit definitions and devices. Verify both aliases with real completions.
Never reuse a candidate cache, plugin or architecture directory in the control.

Run answers.py against an already running text plan to measure exact short answers.
It issues eight C1 prompts and one C8 wave after warmup, asks for low effort and
allows 1,024 tokens. This complements BetterBench without changing its budget.
