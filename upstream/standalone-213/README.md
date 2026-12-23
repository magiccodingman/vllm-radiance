# Standalone Radiance 2.13.0 candidate

See [AI Deploy results](GPU.md) for the measured subset, limitations and launch instructions.

**Research only.** Use a new scratch root. Do not replace the installed binary or add these
hashes to the [measured registry](../../performance/registry.yaml). The control is
[2.11.0](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43)
on downstream 741c743. The candidate is
[2.13.0](https://codeberg.org/StillDeadcode/radiance/src/commit/fdf733d9307ee462d1ac270973b7b7c18fde8609).
This is a separate standalone build. The vLLM 0.35 distribution, its component pins,
Qwen4 overlays, release images and existing profile resolver stay at their measured revisions.

## Reproduce offline

Set SRC to the standalone checkout at the linked commit, OUT to a nonexistent path on
a scratch volume. Run from the downstream repository root with CMake 3.30+, Ninja,
GCC 13, Python 3.11+ and PyYAML. Preparation archives the pinned commit and ignores
uncommitted files. The tag has five unrelated golden/data safetensors with Git LFS
attribute warnings. Do not use this build as evidence for those media fixtures.

```bash
set -euo pipefail
kit=$PWD/upstream/standalone-213
python3 "$kit/prepare.py" "$SRC" "$OUT"
bash "$kit/plugins.sh" "$OUT"
bash "$kit/check.sh" "$OUT"
python3 "$kit/trials.py" "$OUT/plan"
for pair in "plain:$SRC" "candidate:$OUT/src"; do
    b="$OUT/${pair%%:*}"
    cmake -S "${pair#*:}" -B "$b" -G Ninja -DRAD_WITH_HIP=OFF \
        -DRAD_BUILD_TESTS=ON -DRAD_WITH_FFMPEG=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build "$b" -j 6 --target radiance llama_fp8 museglimmer_test \
        rad_suite_core rad_suite_sched rad_suite_format generator_lora_engine_test
    ctest --test-dir "$b" --output-on-failure \
        -R '^(gen_lora|lora_ops|lora|sched|generator_lora_engine|museglimmer)_test$'
done
"$OUT/candidate/tests/rad_suite_format" --suite lora_test radiance213
for cfg in "$OUT"/plan/*.yaml; do
    RAD_TRIAL_KEY=offline-parse "$OUT/candidate/bin/radiance" --config "$cfg" --check
done
```

Offline gfx1201 compilation uses an explicit target. Run in a build environment with
ROCM_PATH set to the compiler root. Never expose devices to a build container.
The local 7.2.4 build checks source compatibility. Before any serving trial use the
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

## What carries forward

| Area | 2.13 decision | Evidence required on hardware |
|---|---|---|
| Rotated text LoRA | Use upstream core/lora/lora.cpp and docs/LORA-ROTATED.md. Omit the 2.11 generator-scope bypass in the candidate. The new predicate checks transform, op, layout and group. | Prove slot isolation, Q/V placement, scaling and actual shrink/expand dispatch. Check fusion loss even for base rows with slots. |
| Muse Efficient | Reuse !118 vocabulary dtype, grouped lookup/head and full-run partition planner. Native uneven rotation groups alone can split 512-row trellis runs. Reuse upstream span wiring and reject unequal calibration. | Packed INT4 vocab kernel selection and actual row coverage. TP2 gate/up and down must agree at 10,240 + 9,728 rows. |
| Shared head | Native automatic sharing covers identical unsharded BF16. For this packed artifact select the target before declaration and let upstream allocate FP32 logits once. Retain the explicit draft multiplier and softcap. | Confirm TP1 full and TP2 sharded vocabulary and draft acceptance. |
| Dynamic proposals | Only auto.so has the private four-shape header. The core checks the drafter name, chain, block and threshold. Preserve 2.13 full-mask behavior. | Check 16/8/4/2 rows under real admission and departures. Leave MUSE_TRIAL_FEEDBACK unset. |
| FP8 | Separate BF16-scale draft reader and split gate path for the FP8 experiment and Nanbeige. Keep the Nanbeige native FP8 exception TP1-only. | Never mix up draft FP8, target FP8 and KV precision. The optional [FP32 scale plugin](../nanbeige43/scale.sh) for the official FP8 target is separate from IQ8R. |
| Admission | New throughput priority, automatic busy prefill and interleave. Old sched-policy, long-prefill-token-threshold, prefill-room-gate and mixed-step-target-ms are removed. The 120 s aging and 3600 s cache TTL values already existed. | Measure queue tails and cold joins. Admission order can differ even with matched clients. |

## Trial handoff after explicit GPU clearance

1. Recheck agent ownership, device leases, host pressure and disk. Keep production isolated.
   Use the [existing controls](../../performance/README.md) unchanged. For the new
   binaries read plan/plan.json, verify each RAD2 digest and select only its indicated
   architecture plus grouped.so for Muse. Install into an isolated 2.13 runtime tree
   under architectures/museglimmer.so or architectures/llama_fp8.so and kernels/museqad.so.
   Bind the same verified Muse template. Never load all variants together. The plan is
   a configuration preview, with no hardware discovery or admission. Keep the endpoint
   private and supply a fresh RAD_TRIAL_KEY. Discard the candidate tree to roll back.
2. Run the [step-51 control](../nanbeige43/LORA.md) and [TP2 checks](../nanbeige43/TP2.md)
   first. Reuse profiles.verify_adapter from that kit. Require 88 tensors, 44 Q/V
   pairs, rank 8, alpha 16. Check off/on/off/reloaded forced logits, rank-local placement,
   identical histories, base versus adapted rows in both orders and repeated loads.
   Compare target-only before DFlash2. Separate no slots, reserved slots and live adapters.
   Use the base:adapter model name. Keep KV at i8. Record every mismatch.
3. For Muse use `python3 "$kit/fixture.py" "$INT4/config.json" "$OUT/cards"` with the
   original pinned INT4 config. Synthetic plus/minus cards have opposite B matrices
   on the first and last layer. Check for missing or ignored sites, distinct deltas,
   reload and isolation. Opposite parameter signs do not imply antisymmetric full logits.
   Treat unsupported mappings as findings. No universal LoRA claim.
4. Match shared, original and auto against their own historical controls. Start with
   C1 and C32 then C4/8/16 and the 8K, 32K, 64K, 128K ladder. Use the separate
   [long-context guidance](../../performance/README.md) for 256K where capacity permits.
   Reuse the [scheduler transitions](../../docs/diagnostics/MUSE_SCHEDULER.md) and
   [BetterBench reference](../../benchmarks/results/20261222-muse-peak/betterbench/report.md).
   Record active versus queued, wall and per-stream TPS, p50/p95 TTFT, token latency,
   acceptance, peak memory and dispatch. Match prompt IDs, seeds, cache state and sampling.
   Use greedy overrides on both sides for parity. Historical sampling stays in the speed plans.
5. Hybrid prompt lookup changed from off to on. Start with it explicitly off, fixed
   depth, token verification and coupling off. Then isolate hybrid. Test native adaptive
   depth separately on the ordinary chain, since it implies coupling and normally
   traversal. Do not combine it with the custom auto policy. Preserve failed cases.
   Withhold promotion, catalog speed claims and PDF results until measured.

## CPU checkpoint, December 23

For the exact measured Muse Efficient DFlash2 file, set RAD to mix-efficient-df.rad
or the identical renamed file. Requires NumPy for the existing RAD2 directory reader.
The script verifies SHA-256 before generating a private header with model metadata,
shapes and encoding descriptors. Keep it and the signed adapters in scratch.
The synthetic Q/V matrices exercise adapter plumbing only. They contain no trained updates.

```bash
python3 "$kit/container_check.py" "$RAD" "$OUT/efficient"
bash "$kit/check.sh" "$OUT" "$OUT/efficient"
RAD213_SIGNED_CARDS="$OUT/efficient/cards" \
    "$OUT/candidate/tests/rad_suite_format" --suite lora_test radiance213
```

| Local check | Observed result |
|---|---|
| Stock and candidate CPU CTest | 6/6 each. Native rotated LoRA, scheduler, generator and Muse tests. |
| Recording builder | 218 assertions with synthetic descriptors and 1,230 with the pinned RAD2 directory, including unrelated drafter refusal. Full 52-layer FFN sweep in the latter. |
| Native adapter packer | 160 assertions with synthetic Q/V inputs, 232 including signed cards. These are nested counts. |
| Offline plan | 22 YAMLs passed the CPU binary's config parser. No model opened by the parser. |

The test builder uses upstream recording fakes, so declaration does not prove actual
tensor reads or device behavior. The file has 32 query heads, two KV heads and a
128-wide head. The draft carries five layers and eight KV heads. Its metadata lacks
a separate draft softcap. The synthetic case also checks a nonzero cap of 20.
The layer 0 and 51 adapter sites model U4 Q and U5 V. The native test checks both
ranks, rank 8 and alpha/r of 2, and excludes layer 52 from the trunk. The Nanbeige
case checks the untouched K slice of fused 6144/1024/1024 QKV. Synthetic results
do not establish trained adapter quality, hot switching or serving isolation.

Two fixture mistakes were fixed during bring-up. Rotated stacked gate/up records
one shared span and two part widths. Testing for separate spans incorrectly failed.
The generic two-layer test metadata also excluded layer 51 as a draft site. Using the
52-layer boundary and keeping layer 52 as a negative control fixed the test.

The new U6 projection in libr4d/r4d_gemm_iqr.hip needs M=6 and a specific trellis
form and alignment. There is no basis for a general IQ4R speedup claim. The ROCm
7.2.4 compiler warned that some IQR specializations missed requested occupancy.
Record the kernels actually selected before attributing any measured change.
