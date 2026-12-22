# Nanbeige4.3 3B on one Radeon AI PRO R9700

For two cards, see the [IQ8R TP2 adapter experiment](TP2.md) and its numerical limits.

Research only. Standalone Radiance 2.11.0, gfx1201, one card, four assigned CPU cores, 64 GB class host. No production settings or other plugins are replaced. Start with [the measurements](results.csv) and [numerical observations](evidence/numerical.txt).

For IQ8R without adapters, see the [higher concurrency experiment](PERFORMANCE.md) and its separate **throughput** profile. This follow-up includes an experimental E4M3 cache plugin.

For live adapter switching, see the [step-51 LoRA profile and matched measurements](LORA.md). This separate profile disables speculation.

## Inputs and precision

[pins.json](pins.json) contains the three official Nanbeige revisions and file identities. The source models are [BF16](https://huggingface.co/Nanbeige/Nanbeige4.3-3B), [FP8](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-FP8) and [DFlash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2). The IQ8R recipe starts from BF16. Only the target backbone projections get rotated INT8 weights with group size 256, FWHT128 and search rounding. Vocabulary and target output weights stay BF16. Each RAD2 file also contains the assistant. Setting speculation to zero keeps the same file for a target-only run.

The assistant originates from the official BF16 download. The block drafter requires quantized projections in this runtime. Both recipes use E4M3 blocks of 128 by 128 with BF16 scales on the draft projections and a UINT2 candidate head with target BF16 reranking. No result here measures an unchanged BF16 drafter. The plain BF16 and FP8 targets do not use IQR. KV is INT8 in the original comparison. Explicit FP8 KV was rejected by llama_fp8 at startup. Do not count this as a head-to-head KV win.

## Reproduce in a disposable build directory

Pin the [standalone source](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43) and the local image IDs recorded in evidence and scale.sh. The overlay uses this revision's native block FP8 path on Nanbeige TP1 with two passes over 22 physical layers, and reuses the existing Muse draft patch on private header copies. No FP8 target scale conversion is permitted. The stock plugin had no gfx1201 gemm_nt_q for fp8a8f32. The scale plugin adapts the stock small-M split-K and tiled WMMA kernels, reads original FP32 scales in both, and registers only block128 E4M3 with FP32 scales. Weight codes retain the existing fragment order. The scalar layout walk is a build dependency simplification. Its cost is at load time. The fixture selects one activation per row and distinguishes original scales from rounded ones. A successful load by itself cannot establish this.

From the repository root with Python 3.11+, g++, patch, Docker and a verified local ROCm development image, set SRC to the pinned standalone source, STORE to an empty model root, and WORK to a fresh scratch directory. Keep generated files outside Git.

```bash
KIT=$PWD/upstream/nanbeige43
python3 upstream/muse-meta/acquire.py "$STORE" "$KIT/pins.json"
mkdir -p "$WORK"
cp "$KIT"/*.{recipe,cpp,hip} "$WORK/"
cd "$WORK"
bash "$KIT/build.sh" "$SRC" "$KIT/../muse-meta/spec/fp8.patch"
bash "$KIT/scale.sh" "$SRC"
python3 "$KIT/convert.py" "$STORE" bf16 fp8 iq8r
PYTHONPATH="$KIT" python3 -c 'from matrix import Path,verify;import sys;[verify(Path(sys.argv[1]),k) for k in ("BF16","FP8")]' "$STORE"
```

The conversion timer uses a monotonic clock around the CPU container including assistant packing, excluding download and subsequent hashing. The BF16 and FP8 verifier compares all 88 grouped projection payloads in source order including FP32 scales where present. IQ8R is lossy by design.

On an assigned R9700, run the fixture from WORK with the same development image and the assigned render node only. The HIP runtime must see just the leased GPU. Run the service only in a dedicated container. Use the reference profiles from the [registry](../../performance/README.md) or print the YAML and required read-only mounts for an exact artifact below.

```bash
LD_LIBRARY_PATH="$PWD:/opt/rocm/lib:$LD_LIBRARY_PATH" ./fixture
BUNDLE="$STORE/Nanbeige4.3-3B-RAD2-2840e39d/Nanbeige4.3-3B-FP8-DFlash2.rad"
python3 "$KIT/profiles.py" fp8 draft "$BUNDLE" "$WORK" > config.yaml
```

Choose bf16, fp8 or iq8r and target or draft. Use the matching bundle. Run radiance --config /settings/config.yaml with config.yaml mounted read-only at that path, the printed mounts and loopback 18746 mapped to container 8000. Never run multiple arms on that port. Exact hashes are specific to the measured builds. If a rebuild differs, use a separate research receipt and rerun its validation before replacing any pin.

## Benchmark and numerical procedure

Use httpx and tokenizers on the client. Copy the BF16 tokenizer.json to a run directory. Create plan as a JSON array of arms such as [["fp8","i8",0,2048,"full"],["fp8","i8",7,2048,"full"]]. For each arm i create directory a0, a1, etc., write the mode to its tasks file, and start the corresponding isolated profile. Use the same budget and optional sixth field for draft-short-from as recorded in the plan. Run the following from the run directory for each server, substituting the current arm directory.

```bash
echo full >a0/tasks
python3 "$KIT/probe.py" a0 >a0/rows
```

Full includes the fixed cases and the nine-cell timing panel. Bench runs timings alone. Prefill and short use their own subsets. The initial two-trial screen used a fixed prompt without the Trial label. It is excluded from the timing summaries. A warmup shared an 8K prefix with an earlier cell and the harness stopped. The completed zero-hit measurements were retained. Resume uses disjoint IDs for the remaining long cases. All reported cells have three zero-hit 128-token waves after a 24-token warmup. Timings cover simultaneous client submissions with synthetic order records and code, planning, SQL or explanation tasks, greedy sampling and EOS suppressed. Submitted load does not prove simultaneous scheduler residency. Rate is output tokens over wave wall time. Per-request share divides that by client count. Decode is the median stream rate after the first token burst, and TTFT the median first-token delay. CSV values take medians across waves. Acceptance pools engine counter deltas. The probe checks actual IDs and usage.

Run reference.py inside a CPU Torch container with the official BF16 directory mounted at /target and tokenizers and safetensors installed. It evaluates the first continuation in FP32. The eight greedy probes allow EOS and compare up to 32 tokens, plus a separate chat arithmetic check. Forced-history replays re-prefill the common prefix, which can change kernel geometry compared with incremental decoding. Neither token agreement on short prompts nor a forced replay certifies arithmetic across all shapes.

```bash
python3 "$KIT/summarize.py" "$KIT/evidence/runs.jsonl"
python3 "$KIT/numerical.py"
python3 -m unittest discover -s "$KIT" -p test_campaign.py
```

The exported receipts include per-request timings, output digests, short greedy token histories, probe scores and selected runtime messages. Peak VRAM includes the reserved KV pool. Reported KV token counts are planner capacities only. Remove the experimental container and private plugin mounts to revert.

## Findings

Each cell is aggregate output tokens per second for 512 fresh input tokens plus 128 generated per request. The draft profiles set draft-short-from to 2. They start with seven draft tokens solo and use three when at least two sequences decode. C1 below comes from the full block control. C32 short is the switching policy itself.

| Target | C1 off | C1 full | C32 off | C32 full | C32 short | Short per client at C32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 37.7 | 121.4 | 389.8 | 470.3 | 499.4 | 15.6 |
| FP8 | 68.9 | 193.8 | 714.0 | 688.2 | 788.8 | 24.7 |
| IQ8R | 70.1 | 193.0 | 704.2 | 659.7 | 780.2 | 24.4 |

The two compressed targets are close in throughput. With fixed full blocks, drafting hurt both at C32. Short blocks lifted acceptance from about 31–32% to 54–55%. BF16 at C16 favored full depth. Increasing the target-only prefill budget from 2048 to 4096 helped at C8 but barely moved solo or 8192-input performance. Keep 2048 for the common research profiles. IQ8R conversion took 193.032 seconds. The [receipts](evidence/runs.jsonl) cover 75 measured cells plus the preliminary screens. Use results.csv for measured TTFT, individual post-first-burst decode, range, client share and context comparisons.

### Numerical limits

Every baseline passed the eight solo repeats, first-token FP32 top-1 comparison, reversed-group comparison and the arithmetic chat smoke. The seven-token block changed 1 BF16, 3 FP8 and 1 IQ8R grouped answers relative to each grouped target. Switching to short blocks removed all five discrepancies in this small panel. IQ8R target-only still changed two answers between solo and grouped. Re-prefilling the same history on the sequence task at position 13 changed the winner from ID 12768 to 46998 in a group. The top-two margin moved from 0.0046 to 0.0739 log probability in the opposite direction. This does not require speculative decoding.

Do not infer long-output parity. On 180 matched 128-token outputs across C4/8/16/32, short drafting matched target-only byte-for-byte on the serialized ID lists in 57 BF16, 6 FP8 and 31 IQ8R cases. These are strict whole-response counts with EOS ignored. They cannot quantify quality loss or isolate an operator. The standalone specification describes shape-dependent accumulation. Attention dispatch and verification geometry also differ. No cache corruption or erroneous scale conversion has been established. Use target-only and a fixed request geometry for comparisons. Avoid promoting a performance profile as a numerical fix.

### Replay after the speed runs

The [audit](evidence/audit.json) used three identical 512-token histories per format, three execution modes and two repetitions. All 27 pairs repeated. Every target-only and full-depth digest matched the earlier timed stream. DFlash2 exactly matched only one of nine target outputs at each depth. None reached EOS before the mismatch. Full-depth FP8 first differed at zero-based positions 67, 111 and 64. A logprob query on the common prefix is a new prefill operation and cannot establish the original incremental margin.

For reproduction use mode audit in consecutive triplets for fp8, iq8r and bf16. Each triplet uses target-only, seven-token draft and seven-token draft with draft-short-from set to 1, all at 2048. From the kit run python3 audit.py RUN_DIRECTORY. The diagnostic 64-token IQ8R target-only prefill cap made the three [forced probes](evidence/iq8r64-forced.json) agree on the winner, but [generation](evidence/iq8r64.json) still changed two grouped answers. No recommendation to use this cap. The last diagnostic saved those two files before the client tried to read a short panel from a long-only audit. The comparison now excludes arms without short panels. No timing or replay data were lost. Other failed starts included a config mount typo and a missing HIP library path in the fixture container. Both were corrected before measurements.
