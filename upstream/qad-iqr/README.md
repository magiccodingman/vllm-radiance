# QAD source grids and dense IQR on RDNA4

This is a research overlay for **standalone Radiance 2.11.0**, pinned at
`127f164786e107d2c93c7021d9711db1c06a4a43`. Its output needs both private
plugins. Nothing installs into the release image. The downstream vLLM
IQ5R routed-expert integration does not load dense Muse RAD2. Keep the
[stock performance controls](../../docs/diagnostics/MUSE_GLIMMER_PERFORMANCE.md)
and [scheduling recommendations](../../docs/diagnostics/MUSE_SCHEDULING.md)
separate. No defaults are changed.

## What transfers

* Source inspection, independent reconstruction, held-out token identity,
  loss attribution, byte budgeting, absolute offset relocation, matched
  run boundaries and same-target replay apply to other families.
* INT4 here means low nibble first with FP16 fractional offsets and scales
  per 256 inputs. Decode as `(code + offset) * scale`. NVFP4 uses low nibble
  first, signed E2M1, positive finite E4M3FN block scales per 16 and one
  FP32 tensor scale. Multiply in that order in FP32 and round once to BF16.
  Inspect actual tensors. A filename or a four-bit marketing label is insufficient.
  The vocabulary reader and independent Torch teacher use different decoders.
* The Muse adapter assumes 52 layers, 6,656 inputs, 202,048 tokens, stacked
  gate/up, 128-wide rotations, a BPE tokenizer and TP1 or TP2. Checkpoint
  keys, chat, local/global attention, softcap, rank layout and launch
  contracts require an adapter for a new family. No implicit padded layout.
  The original packed vocabulary stays on device in three planes per weight.
  The mixed trunk uses the existing V4 MAD trellis kernels. The packed head
  uses one wave per row for M1, shared weight decode for M2–4 and WMMA at
  larger M. Exact small-M agreement does not guarantee graph or generation parity.

## Partition failure and prevention

The trellis state reads predecessor rows, wrapping within a circular run.
The old TP2 cut at 9,984 bisected a 512-row run. A rank-local wrap
then used the wrong predecessor. The original compact development KL
was 0.029723 with that split and 0.008166 with whole runs. With both
vocabulary matrices packed, the same comparison was 0.029696 vs 0.008161.
These are development results, separate from the final panel below.

`trellis_partition.h` takes the least common multiple of all required
boundaries across the shared workspace. Each rank gets whole units, with
any extra units assigned to low ranks. Reuse the same interval on each
stacked part and on the down projection's input columns. For 19,968 this
is [0,10240) and [10240,19968). Down's output-row trellis is local to
each column shard. Do not impose its row length on the input dimension.
The adapter uses LinearQ's explicit spans. Unsupported descriptors and
uneven runtime calibration fail closed. Weight calibration takes place
offline before sharding. Validate the full geometry before reusing
this planner. The planner alone cannot establish kernel compatibility.

## INT4 controls preserved

Meta target `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`, assistant
`1966a87abdb368b106ae19d1382667ecf6d0b928`. Use only authorized copies.
The four-bit donor protects attention outputs at five bits. Measure
relative output L2 per projection on the development panel. Aggregate
squared errors across fused pieces weighted by output rows. Subtract
the five-bit value from the four-bit value. Rank positive gains by
gain divided by incremental 4,096-byte-aligned cost to the chosen exponent.
Greedy allocation is a heuristic. The new allocator recovered the exact
117 Efficient choices and 14,362,222,592 file bytes. Keep negative gains
only for the full five-bit comparator.

| Text target | GiB | Mean additional KL, TP1 | Top-1 flips with teacher margin above 1 |
|---|---:|---:|---:|
| Packed base | 13.240 | 0.014050 | 107 |
| Efficient | 13.376 | 0.012995 | 97 |
| Balanced | 13.740 | 0.010478 | 71 |
| Quality | 16.005 | 0.005112 | 12 |

Efficient TP2 reached 0.013131 on the same 65,536 scored positions.
The original short C# TP2 wall panel measured 56.94 to 193.65 output
tokens/s at C1 and 202.24 to 259.39 at C4 with speculative width 15.
Only three of four C4 speculative texts repeated. Keep strict target-only
comparisons. The prior small-M WMMA alternative showed insufficient C4
benefit. The earlier pre-relocation composer is invalid because tokenizer
arrays contain absolute file offsets. Never repair a published artifact
in place.

See [scores](evidence/int4/scores.json), [planes and SHA-256](evidence/int4/ledger.json),
[allocations](evidence/int4/allocation.json), [timing](evidence/int4/speed.json),
[chat limitations](evidence/int4/wire.json) and [kernel checks](evidence/vocab-gfx1201.txt).
All original controls and detailed receipts remain in the isolated INT4 lab.

## Reproducing in an isolated lab

The file [image pins](evidence/images.txt) lists the Torch, HIP build and
standalone image IDs in that order. Use a directory under your own storage.
Commands below assume the lab is mounted at /lab, the plugin sources at
/src, output at /out and the official files under checkpoints follow
their license. Run GPU steps only inside an admitted lease. Reserve room
for the temporary unpacked converter view and calibration moments. Avoid
running two independent converters against the same journal.

1. Copy this folder into a fresh lab. Place the pinned standalone checkout
   under source/radiance. Mount target NVFP4 at checkpoints/NVFP4 and its
   assistant at checkpoints/NVFP4-assistant. Save pinned HF revision and
   file metadata as manifests/NVFP4.json and manifests/NVFP4-assistant.json.
   Verify shard lengths and SHA-256 against the publisher before use. The
   INT4 tokenizer in checkpoints/INT4 is byte identical to NVFP4. Use the BF16
   checkpoint index as the canonical list of decoded keys in checkpoints/BF16
   with matching text geometry. It supplies no values. Keep the original
   files read-only. Use the original split in [panels.json](panels.json).
   Corpus and model bytes are not included. The lab paths for the private
   inputs are recorded in the report. Changing documents creates a new panel.
2. In the build image run `bash /src/build.sh /lab/source/radiance /lab/overlay`
   once on a fresh path. Mount the resulting architecture and kernel files at
   the corresponding paths under /opt/radiance/share/radiance only in a
   disposable container. Use the same mount points for CPU metadata inspection
   and GPU tests. On a build host run `python -m unittest discover -s
   upstream/qad-iqr -p test_qad.py`. The full checkpoint fixture expects
   /out/vocab and /out/int4-vocab and runs as /lab/overlay/test_vocab in
   the HIP image with /opt/rocm/lib on LD_LIBRARY_PATH. It simulates both
   shard layouts on one device. Distributed serving is a separate test.
3. In the lab, with Python 3.11+ and NumPy for inspection, use the Torch
   image for source scripts. Keep assertions enabled. Preserve manifests,
   recipes, logs, measured weights and tokenizer IDs with every run.

```sh
mkdir -p calibration/inputs scratch recipes candidates manifests evaluation
cp panels.json manifests/corpus.json
python grids.py checkpoints/NVFP4 /out/vocab
python grids.py checkpoints/INT4 /out/int4-vocab
python source/reconstruct.py NVFP4
python verify_vocab.py scratch/NVFP4-unpacked /out/vocab
python source/unpack_draft.py
python source/recipes.py
```

4. Set CALIB=/lab/calibration/NVFP4-full in the converter environment.
   Use the same variable in both planning and conversion. Run the plan for
   each of screen4 and screen5 before auditing the calibration. The plans
   include vision and vocabulary even when the actual writer defers them.

```sh
src=/lab/scratch/NVFP4-unpacked
common=( "$src" --recipe "/lab/recipes/$k.recipe"
 --set quantization_config.quant_method=compressed-tensors
 --tokenizer "$src/tokenizer.json" --chat-template "$src/chat_template.jinja" )
rad-convert "${common[@]}" --plan-only --sources "/lab/manifests/$k-plan.jsonl" -o /tmp/test.rad
# Once for both plans, in the Torch image
python source/grams.py NVFP4 full
python source/gram_audit.py NVFP4
# Per recipe in the standalone image
rad-convert "${common[@]}" --gpus 0,1 --large-f32-bytes 1048576 \
 --defer 'v.*' --defer output.weight --defer token_embd.weight -o "/out/$k.rad"
rad-info --planes '*' "/out/$k.rad" > "manifests/NVFP4-$k-complete.planes"
```

   These are argument examples for the individual executables. The distroless
   standalone image has no shell. Use explicit binary entry points. The
   checkpoint tag selects the architecture adapter, while the recipe describes
   the actual new encoding. Do not claim conversion of the source activation
   quantizer. The teacher here is the decoded **weights** on BF16 activations.
   Preserve the log in scratch/NVFP4-$k-complete.log and use a manifest
   manifests/NVFP4-$k-complete.json containing file bytes as `bytes`, command
   array `argv`, and `text_trunk_only` true. Expose each output at
   candidates/NVFP4-$k.rad. Reject any missing calibration, fallback or
   outstanding journal. A partial donor is never a serving artifact.

5. Use development data exclusively to rank upgrades. The optional grid
   screen measures how much coefficient error a best-case local scalar or
   offset could remove before accounting for its own storage or runtime.
   The 52-layer replay holds the reference vocabulary and attention code
   constant. The native recordings then include the actual runtime effects.

```sh
python source/verify_native.py "$k" NVFP4
python grid_screen.py checkpoints/NVFP4 "/out/$k.rad" "manifests/$k-plan.jsonl" "scratch/$k-grid.json"
# Create a development reference once if absent
python source/hidden.py NVFP4 development 1024
python source/replay.py "$k" NVFP4
# After both donors
python compose.py /out/screen4.rad /out/screen4.rad /out/vocab /out/base.rad
python allocate.py /out/base.rad /out/screen5.rad manifests/screen4-plan.jsonl \
 evaluation/NVFP4-screen{4,5}-complete-replay.json scratch/selection.json --limit 15670526768
python compose.py /out/screen4.rad /out/screen5.rad /out/vocab /out/efficient.rad \
 --selection scratch/selection.json
```

6. Freeze candidate identities before scoring held-out. Generate or verify
   scratch/NVFP4-heldout-1024.hidden. The hidden-state file stores the
   source revision, ordered IDs and normalized rows. The original output
   projection regenerates all logits at grading time. Use the native
   kld-corpus and kld-record options on evaluation/heldout/kld.jsonl.
   Require the recorded IDs, document descriptors, number of rows and
   record length to match. No generated text is used for teacher forcing.

```sh
python source/hidden.py NVFP4 heldout 1024
python source/grade.py /out/held heldout scratch/NVFP4-heldout-1024.hidden /record
```

   KL is teacher to candidate in nats, using full-vocabulary FP64
   renormalization of logits or recorded FP16 log probabilities. Include
   PPL on the same next tokens, top-1, margin flips and category tails.
   Keep target-only runs for greedy comparisons on each configuration.
   Do not infer identical generation from teacher-forced KL.
