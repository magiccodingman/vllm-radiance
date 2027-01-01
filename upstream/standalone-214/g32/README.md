# Muse fractional KV

Start with the [dual-model fleet results](TP2.md) and the [TP2 defaults and limits](LOCKIN.md). The original test procedure follows.

This opt-in build tests Meta's [fractional Q4 cache specification](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/qat_quantization_spec.json) on the IQ4R V4 + DFlash2 + Vision release, R9700 TP2. It leaves the base runtime unchanged outside the selected profile. Keep a separate home, modules and executable. Never combine the new dtype with an older engine or reuse old cache files.

Apply to the pinned 2.14.0 source with `python prepare_concurrency.py REPO OUT --tp 2 --returning --muse-g32` from the parent directory. Build the returning profile, including shared.cpp and both libgeneric and libr4d, in that tree. Set `RAD_MUSE_GLOBAL_KV=g32` only for the isolated process. The existing KV dtype selects the sliding layers. Leave the variable unset for controls. Use exact TP, KV streaming off, and the 13 global/39 sliding layer architecture. No mixed-model fleet, active KV streaming or other hardware is qualified here.

Each global layer stores 128-dimensional K and V per head. In each group of 32, store a binary16 scale and signed fractional offset for each plane. Pack adjacent codes low nibble first. A row holds K[64], V[64], K metadata[16], V metadata[16]. The prefill and decode kernels read this directly. With two KV heads and 13 full layers the global slope is 4,160 bytes/token. INT8 is 6,760 and BF16 is 13,312. Sliding history has its own bounded cost. Deployment capacity also depends on checkpoint slots, scratch, allocator reserves and the draft.

## Reproducing the tests

Use a private loopback service at port 19883 with model name muse15, a fresh RAD_TRIAL_KEY, and RAD_TOKENIZER_ROOT containing Muse-Glimmer-1.5-30B-INT4-a40eef96/tokenizer.json. Run the scripts in a clean directory with a data subdirectory. Use Python with httpx, numpy and tokenizers. Use fresh tags for new runs. Keep credentials and raw datasets out of version control.

- ladder.py TAG SEED MAX_K generates nested histories for exact answer checks. Use 0 256 and 1 1024. Each length reserves 2,048 tokens for the suffix and response. Compare like seeds and prompt hashes. The log is synthetic, with eight correlated questions per length.
- mr_inputs.py uses pyarrow on the first 4- and 8-needle parquet shards of [MRCR](https://huggingface.co/datasets/openai/mrcr/tree/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d), renamed 4.parquet and 8.parquet. Move mrcr.jsonl into data. Run mr.py TAG 32 64 128 214. These are selection bins. Report actual server tokens. A missing random prefix scores zero.
- ruler_inputs.py expects [RULER](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a) in ruler and Muse tokenizer.json in the working directory. Install nltk, tqdm and wonderwords. Run rtest.py TAG 32 128 256. These selected UUID and variable tracking items use the supplied answer prefix and substring recall. They do not constitute a leaderboard score.
- aa.py TAG expects AA-LCR_Dataset.csv as aa.csv and the extracted text zip as aa.zip from [AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/tree/9a77ef56b717057ade24ceab4d273712a0b4f19e). Score short answers separately. This is a local subset.
- kl_inputs.py emits JSONL for --kld-corpus. Record separate --kld-record data/TAG.kl directories without sparse mode. Run compare_kl.py TAG1 TAG2 ... to verify tokens and report directional KL in nats. Both tails are FP16 with the original FP32 top entries restored and normalized. The teacher-forced histories are distinct from the free-running MRCR chat cases.
- codec_check.py cpp emits a HIP test from live/src. Build with hipcc --offload-arch=gfx1201 -O3 -std=c++20. Run codec_check.py to generate check.in. Run the binary with check.in on stdin and check.bin on stdout, then rerun the Python check.
- perf.py TAG runs two sweeps of fixed output bursts. Calculate aggregate throughput from complete wall time and distinguish this from per-request model decode.

## Handoff for a second experiment

Use the build flag and runtime variable together. In the isolated model YAML keep `tp: 2`, `tp-wire: exact`, `kv-streaming: 'off'` and start with `num-speculative-tokens: 0`. Use `kv-cache-dtype: i8` for G32/I8 or `kv-cache-dtype: bf16` for G32/BF16. For a test with batch size 4096, set `max-num-batched-tokens: 4096`. Check the startup log **before** accepting a score. With 16 tokens per page, each rank must report 32.50 KiB for kv_full. A 52.81 or 104.00 KiB full page means the override is absent. Check kv_sliding independently for 158.44 KiB (I8) or 312 KiB (BF16). Do not set a generic int4 or i4r config key. Unset the variable and restart for an unchanged control.

Single-model preliminary evidence on the IQ4R V4 target includes 80/80 correct values on G32/I8 and I8/I8, 79/80 on G32/BF16, and 80/80 on BF16/BF16. All four had the same additional formatting deviation. The one missed value on G32/BF16 repeated twice at the 1M length on the exact question and recovered with three alternate prompts. See trace_probe.py. These are correlated synthetic cases. No production promotion is implied.

Additional MRCR bins 245 and 500 use fixed shard indices (4.91, 8.90 and 8.263). Only run the latter with a sufficiently large context and 2,048 tokens reserved for output. evidence.py DIRECTORY reads the raw JSONL files and kl.json, checks common prompt identities where available and produces the metric tables without copying the source conversations.

## Completed comparison

See [the December TP2 measurements](MEASUREMENTS.md) for the decision, test boundaries and numerical exceptions. The machine-readable results sit alongside the summary. This evidence does not change serving defaults.

- Use separate service restarts for each arm. The raw file prefixes are `bf` for BF16, `int8` for INT8, `gb` for G32/BF16 and `gi2` for G32/INT8. The last name distinguishes the repaired fused writer from an earlier failed test. Hold model, tokenizer, generator seeds and request order fixed.
- Run `aa_follow.py TAG` on a fresh service with the same AA-LCR files. It repeats question 44 cold, warm and after three disambiguation controls and then adds 23 items. Greedy, low effort, 1,536 output limit. The script records diagnostic hashes. A manual grade binds to SHA-256 of the UTF-8 prompt digest string concatenated with the exact answer. Changed answers get null grades and need fresh independent scoring. Do not count repeats or alternate wording as additional items.
- For each short route run `perf.py TAGtarget` and `perf.py TAGdf` on separate launches. The pre-change INT8 control uses TAG=orig. Save BetterBench JSON to data/TAGdf-bb (a file). Use the eight weights in the results, 10 passes, 2 warm-ups, greedy, no concurrency or prefill subtest. Use `ladder.py TAGreplay 0 256` with draft enabled for the long replay. Concatenate the suffix to the actual tag.
- For the vision smoke test install Pillow and DejaVu Sans. Verify render nodes 128 and 129 correspond to the tested GPUs before using the optional VRAM samples. Run `python vision.py > data/TAGvis-vision.jsonl` after restarting with disk vision and a 4096 patch limit. Values are snapshots after responses, unsuitable for peak planning.
- Run `python evidence.py data > results.json` from a clean capture directory with all files present. The summarizer also accepts partial captures for diagnosis. Verify counts against the report before comparing. A null first_change means all token IDs matched. Target versus draft uses the same arm. Regression compares the installed and candidate INT8 engines.

## Follow-up research

The [frozen protocol](PROTOCOL.md), [numerical harness](quality.md) and
[panel results](panel.json) separate calibration, development, held-out
validation and historical diagnostics. Keep the all-position metric. In
the historical study 134 of 768 scored positions preceded the requested
answer. Compare the 634 remaining positions separately. These are
predictions under forced history, not independent task passes.

For the experimental capacity bundle use the [profile guide](../../../performance/README.md).
Verify the asset digests in assets.json in addition to the unchanged
returning-profile dependencies. Stage the measured generic and R4D
libraries under hip/radiance_home/kernels and the measured Muse plugin
in both live/auto.so and hip/radiance_home/architectures/museglimmer.so.
The grouped head lives at live/grouped.so. Keep the stock INT8 tree.
Do not set the G32 environment flag system-wide. It affects all eligible
Muse instances in the process and does not authenticate model identity.

### Research-only tools

- writer_trial.py generates an alternate gen_qkv_norm_rope.hip under extra/TRIAL from the staged live/src. Recompile just that translation unit with the original compiler flags and relink libgeneric against its original objects in an isolated home. Change neither attention reader nor local KV. Do not serve these variants. The checkpoint identity does not distinguish same-size alternative scale policies. Use fresh KLD-only processes with prefix caching disabled.
- packed_screen.py TAG uses the existing lab environment and an empty extra output path. Use target-only, 65,536 limit, four slots, 4096 prefill, 2048 MiB prefix, and 192 greedy tokens. Compare all six digests. An earlier experimental unpacker folded stray high bits into keys. It failed the digest check. The corrected one did not improve speed. Neither patch is shipped.
- functional.py TAG uses the immutable held-out file. It submits the same 40 arithmetic and JSON cases in two waves. The automatic money check requires the last signed numeric value to match. Review misses for equivalent formatting and contradictory answers. The strict JSON check requires a bare object matching the target fields, types and values. Do not count these prompts twice as independent evidence.
- validate_aa.py TAG runs the disjoint document questions on a fresh service and skips completed items. It repairs filenames with misdecoded ZIP metadata but requires an exact normalized match and byte-identical duplicates.
- stream_smoke.sh is an AI Deploy lab recipe using private env, start and configuration inputs. stream_smoke.py checks receipts and content after an NVMe restart. Never reuse a snapshot after any model, binary, plugin, writer, template or cache-policy change. Namespace private files by these inputs. The rejection gate tests an incompatible dtype, not all such changes.

Run `python generation_summary.py CAPTURE_ROOT` on a private copy of
`heldout.jsonl` and `extra/live{int8,gi2,gb}-gen.jsonl`. The supplemental
alias column checks for a different top-level key (`tool` in place of
`name`) with the same exact argument requirements. It never overrides
an original failure. See [the follow-up](FOLLOWUP.md) before interpreting
these counts. `functional.py TAG --explicit` is a separate post-hoc test.
