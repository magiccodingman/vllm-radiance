# Muse Glimmer 1.5 INT4 QAD fidelity experiments

**Research status.** These opt-in tools leave the runtime and published model
unchanged. The block allocation reduced paired historical mean KL by 12.36%.
On [fresh data](evidence/fresh/distribution.json) the gain was 1.42% and
high-margin disagreements increased from 71 to 85. All three [timing rounds, application, history and vision checks](native/RESULTS.md)
are complete. The trial lost three TP2 target tasks. Keep the published IQ3R as the serving reference.

Develop on IQ3R at 12,428,255,232 text bytes. The [previous source comparison](../SOURCE_COMPARISON.md)
reports 0.026670 mean forward KL against the decoded INT4 teacher on 65,536 positions.
The target SHA-256 is 652844024fe13109ec76fd57267b2ae4b854da09a0eef53542cfa7078c06a289.

## Frozen panels

Use the comparison research environment with NumPy, tokenizers and the original
INT4 tokenizer. Copy panels into an isolated lab with checkpoints/INT4/tokenizer.json,
calibration/inputs/expected.i32 and the original evaluation/development and
evaluation/heldout directories. Run from the lab root.

```sh
python panels/make.py
python panels/dedup.py > current.json
diff -u panels/overlap.json current.json
```

Each record scores its last 512 next-token labels. Use screen (8,192) for selection,
confirm (8,192) for independent development checks and fresh (24,576) once the
finalist is frozen. These are templated synthetic probes. Require broad historical
regression checks and executable tasks for a model recommendation.

The [overlap report](panels/overlap.json) found zero shared 32-token sequences
between each new split and preceding splits or calibration. Historical held-out
inputs share 67 distinct 32-token sequences with calibration. These counts cover
all input tokens including unscored prompts. Keep historical results intact.

## First allocation screen

One trial changed 48 K matrices from four to five bits, paid for by three
attention downgrades. Another raised eight queries and reduced eight attention
gates. Both preserve the 12,428,255,232-byte aligned text budget. The evaluator
streams each layer once, shares identical decoded weights, and keeps separate
hidden histories for each candidate. A virtual digest identifies the donor
selection. Measure final file identity separately.

| Change | Mean KL | p99 | High-margin disagreements | Improved records |
| --- | ---: | ---: | ---: | ---: |
| Original | .027359 | .45366 | 16 | baseline |
| K, 48 sites | .026423 | .43879 | 11 | 5 of 16 |
| V, 48 sites | .027348 | .49863 | 17 | 10 of 16 |
| Query | .026673 | .43192 | 18 | 10 of 16 |

[Paired analysis](evidence/screen/screen-paired.json) uses 10,000 within-category
document resamples, seed 214. K saved 3.42% mean KL, concentrated in the long
records. The 95% interval spans a 3.37% loss through a 9.41% gain. Query saved
2.51% with a 1.10% to 4.02% interval. With two synthetic records per category,
treat intervals as descriptive. These are selection results.

## Reproduction

Use the original [comparison kit](../SOURCE_COMPARISON.md) with Muse source
and manifest paths. Copy this directory into the lab root. Put the parent
compose.py and grids.py on PYTHONPATH along with the parent source directory
and lab root. The source directory should be lab/source so weights.ROOT points
at the lab. Mount the original mixed-model directory as /old and the prior
INT4 research directory as /v5, both read-only. Use the lab's matching
scratch/decode.so built from decode.cpp with libquant, the INT4 vocabulary
manifest and INT4-donor3-plan.jsonl. Supply one visible R9700 per command
inside the isolated research image. Record all file hashes before reuse.

```sh
python pricing/test_prices.py
python refit/test_fit.py
python source/hidden.py INT4 screen 1024
python scan.py screen control v48 k48 gate4 down4 query random4
python paired.py screen v48 k48 gate4 down4 query random4
python asymmetric.py /old/IQ3R-plus.rad refit/asym.npz
python source/grams.py INT4 full
python refit/fit.py /old/IQ3R-plus.rad refit/static.npz
python scan.py screen static-all-1 static-attn-1 static-ffn-1
python scan.py screen asym-all-1 asym-all-0.25 asym-ffn-0.5 asym-attn-0.5
```

Static refitting uses per-layer second moments from the source. The asymmetric
pilot uses 16 calibration sequences and independent teacher and candidate
histories. Both change only existing static row scales and exclude the dynamic
attention output. The asymmetric pilot verifies the original INT4 code, scale
and offset bytes of both vocabulary matrices. The scale pilot compared the
first 256 layer-zero K multipliers against a CPU FP64 calculation with maximum
absolute difference 1.01e-7. Run refit/verify_pilot.py after producing
refit/iq3-pilot.npz with the static command plus --layers 0 1.

## Independent development check

| Change | Screen mean KL reduction | Confirm mean KL reduction | Confirm p99 | Confirm flips with teacher margin > 1 |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | — | — | 0.2830 | 22 |
| k48 | 3.42% | 4.69% | 0.2761 | 19 |
| query | 2.51% | 2.40% | 0.2793 | 19 |
| joint8+gate4 | 6.01% | −4.46% | 0.3085 | 22 |

The [second panel](evidence/confirm/confirm-paired.json) favored k48 in
11/16 documents, with a descriptive reduction interval of 0.55–9.33%.
Agent and multi-turn means rose on this panel. The apparent winner on
screen regressed on confirm. Avoid treating the improvements as additive.
The assembled k48 text file has SHA-256
`d4f985afbb1988a1123455c358e67ba43ac07ab202e8eedda5cf12bc36eed202`.
All 575 encoded weight spans matched the selected donors and descriptors.
The larger historical panel is a regression comparison. Keep fresh sealed
through candidate selection.

```sh
python scan.py screen keys16 keys32 keys48 joint4 joint8 joint8+gate4 kv96
python source/hidden.py INT4 confirm 1024
python scan.py confirm control query k48 keys48 joint4 joint8 joint8+gate4
python paired.py confirm query k48 keys48 joint4 joint8 joint8+gate4
python pricing/prices.py k48 --build /models/k48.rad
python replay_gpu.py INT4 heldout /models/k48.rad
python compare_gpu.py k48-reg heldout /prior/scratch/BF16-heldout-1024.hidden /prior/scratch/INT4-heldout-1024.hidden scratch/k48-gpu-heldout-1024.hidden
```

## Row scale screening

All seven [fits](evidence/screen/refits-paired.json) increased mean screen
KL relative to the identical packed IQ3R control. Static full strength on
all matrices moved the median from 0.000722 to 0.000703 but increased p99
from 0.454 to 0.494. Even a quarter-strength asymmetric adjustment regressed
on the mean. This rejects these specific updates. A smaller local squared
projection error alone is insufficient for selecting deployed scales.
Leave the original scale bytes intact for allocation comparisons.

## Full replay and bundle checks

Keep the two teacher paths in the order shown above. Copy
[evidence/heldout/gpu-refs.sha256](evidence/heldout/gpu-refs.sha256) into manifests.
Use the historical comparison directory for the original INT4-IQ3R prefix,
including its JSON receipt and three row matrices. Regressions require
identical token IDs, teacher margins, teacher label log probabilities and
BF16-to-INT4 scores. Resample the 60 complete documents with replacement,
retaining all positions from each sampled document. For unequal lengths,
use the ratio of summed losses. The tail diagnostic fixes the 655 worst
original positions rather than choosing new positions per trial.

```sh
python regression.py /comparison/evaluation/INT4-IQ3R evaluation/k48-reg
python -m unittest test_regression
python package.py /models/k48.rad /old/IQ3R-plus-DF2-Vision.rad /models/k48-DF2-Vision.rad
```

The [K48 package receipt](evidence/heldout/k48-bundle.json) records the exact
text SHA recovered from the combined file and saved compressed text header.
Use only in the isolated research workspace. Package validation does not
qualify the model for serving.

### K48 regression result

[Historical replay](evidence/heldout/k48-reg.json) and
[paired comparison](evidence/heldout/k48-paired.json) cover 65,536 positions.
Mean own-teacher KL fell 0.749% from 0.02667023 to 0.02647049. 37/60
documents improved, with a descriptive 95% document interval of 0.048% to
1.419%. P99 fell from 0.37513 to 0.37136. Top-1 agreement rose from 95.148%
to 95.183%, while high-margin flips rose from 264 to 266. Math and JSON KL
rose 4.31% and 2.23%. The agent reduction was only 0.11%. Treat K48 as a
research comparator. A much stronger effect on the short development panels
did not carry to this distribution.

## Offline readback and training experiments

Use one R9700, PyTorch ROCm and the existing Triton package in the
comparison environment. Run from the lab with the same read-only baseline.

```sh
python fast_decode.py
python gradfit.py /old/IQ3R-plus.rad refit/grad.npz
python scan.py screen grad-all-0.5 grad-all-1 grad-all-2 grad-attn-1
python scan.py --fast screen control static-all-1 grad-all--0.5 grad-all-0.125 grad-ffn-0.25 grad-attn-0.25
```

The optional accelerator recognizes seven static trellis descriptors by exact
hash. Every other layout and overridden donor reader retains the original
decoder. A program reconstructs a 128-column block, wraps history within
the encoded run, applies the FP32 row and column scales before seven butterfly
stages and rounds once to BF16. [One paired observation](evidence/decoder/paired.txt)
per layout checked 853,671,936 output words bitwise. Columns are site, words,
host decode plus transfer in seconds, then warm device decode including packed
transfer in seconds. Compilation and initial allocation can affect the two
routes differently. This measurement does not predict total conversion or
inference speed. Accelerated scans require a previously recorded control,
replayed first. Scoring rechecks both the token hash and full row array.

The gradient experiment optimizes multiplicative projection gains as a proxy
for static row scales. It replays each original layer exactly before trusting
its adjoint. Evaluate the actual rounded weights independently. The two halves
of the eight calibration samples had gradient cosine 0.0337 and sign agreement
50.03%. The reversed half step is a negative control. Keep the training
objective separate from full-vocabulary FP64 evaluation.

## Source attribution at three bits

Mount the frozen BF16 IQ3R text directory at /prev and its calibration
workspace at /low. Run `python source_probe.py`. The
[paired probe](evidence/decoder/source-probe.json) uses the same 131,072
calibration token IDs, source-specific second moments, and matching static
three-bit descriptors at 12 sites. Each site samples 512 evenly spaced
output rows. Pairs in the JSON give relative squared weight error and
relative squared output error under the calibration Gram. Each table
entry averages the latter across sites with equal site weight.

| Reconstruction | INT4 QAD | BF16 |
| --- | ---: | ---: |
| Min/max affine, 128 columns | 0.011751 | 0.011506 |
| Same rule in FWHT128 basis | 0.010634 | 0.011014 |
| Existing calibrated trellis with FWHT128 | 0.000918 | 0.000910 |

Both sources benefit from the full encoder. These local measurements
show no substantial INT4 advantage under the complete encoder. They do
not explain the earlier end-to-end gap. The scalar references use ideal
FP32 endpoints, without calibration or serialized metadata. This comparison
cannot isolate trellis from calibration or compare final artifact budgets.
The diagnostic excludes the vocabulary, activation execution, and propagation
across layers. No BF16 recipe was tuned or rebuilt.

## Residual-aware cyclic trellis pilot

```sh
python trellis_probe.py refit/probe.npz 0 11 25 38 51
python trellis_probe.py refit/exact.npz --exact 0 11 25 38 51
python scan.py screen codes_exact
```

At four bits the 16-bit state spans four symbols. Changing one symbol
alters four consecutive outputs in its column, wrapping inside the
128-row run. Check the original reconstruction against native BF16.
Price alternatives against full calibration second moments, using
the diagonal in the rotated basis for the quadratic term of one
coordinate. The [first attempt](evidence/decoder/trellis-simultaneous.txt)
failed at all ten sites. Non-overlap along a column still allows many
simultaneous edits in the same output row, so cross terms and rounding
can invalidate the sum of predicted gains. Rejected matrices revert to the
original bytes. In that log, kept counts refer to edits in the last trial
before this revert.

The [second attempt](evidence/decoder/trellis-individual.txt) re-scores
one change through the BF16 boundary using its 128-column error block
and full-row residual gradient. It disallows changes affecting the same
row, then verifies the complete matrix through the original reader.
All ten local squared errors fell, by 0.048% to 0.144%. The small gains
alone do not justify wide recoding. The raw experiments leave the output
projection's dynamic layout untouched.

## Measuring allocation costs inside a decoder block

For each of the 52 layers, run the teacher on eight calibration sequences
and propagate its state to the next layer. Hold the input fixed, compare
the entire decoded IQ3R block with the teacher, then exchange one compatible
projection and re-evaluate its output. Record the change in relative squared
error per sequence. Layer prices reflect the complete block at that point.
They cannot measure interactions across blocks.

```sh
python layer_prices.py
PYTHONPATH=.:source python pricing/allocate.py
python -m unittest pricing.test_allocate
```

The solver groups equal signed byte costs. At a fixed count the best
additive choice from one group is its highest-ranked prefix. A dynamic
program compares prefixes while tracking exact net aligned bytes, ending
at zero. Check the solver against exhaustive enumeration on small cases.
Two variants subtract one or two standard errors as a heuristic noise
penalty. This penalty does not supply confidence guarantees. All variants
still require model-level comparisons. The K and V options have five-bit
donors. The static-only control excludes dynamic output swaps. Other maps can use
the existing mixed donor for six- or seven-bit dynamic attention outputs.

### Replay caveat

The first six-way accelerated scan reached its 24 GiB host cgroup limit.
Use a bounded copy of each packed plane before GPU transfer to avoid
faulting file-backed private pages into anonymous memory. The subsequent
control replay finished the layers but did not reproduce the original
score array. The two-way check measured 0.026883 rather than 0.027359
mean screen KL. All 312 static matrices matched the original reader
bitwise on a separate complete check. An original-reader query replay
also failed an exact score check on confirm. No accelerated result is
accepted from these runs. Keep the initial rankings provisional and use
the original decoder for block pricing. The larger matched control
replay is required before interpreting small improvements.

### Block prices and limitations

The [layer measurements](evidence/pricing/layer-prices.json) cover 364
individual substitutions. [Exact byte exchanges](evidence/pricing/exchanges.json)
are additive predictions. The stable and static-only maps are identical.
No exchange selected the expensive dynamic output upgrade. Avoid duplicate
runs of the identical maps.

```sh
PYTHONPATH=.:source python pricing/check_proxy.py
python scan.py screen control query priced_mlp priced_attention priced_block priced_stable priced_strict
```

The [exploratory comparison](evidence/pricing/proxy.json) predicted the
direction for only 8/13 screen and 4/6 confirm trials. Spearman correlations
were 0.20 and 0.49 respectively. These are small, overlapping intervention
sets, and confirm cases were selected after screening. This is insufficient
to rank new models from reconstruction scores. Use the solver to generate
candidates, and always evaluate paired full-model outputs before selection.

### Cross-process investigation

The original reader subsequently reproduced both screen control and query
records exactly on GPU 0. Changes to FFN-only, attention-only, and global
allocations did not improve on K48. BF16-aware K/V edits reduced local
error but increased screen mean KL to 0.028073. The double gradient step
improved the screen and regressed on confirm. Its accompanying query
control failed, so do not select that update.

[Process receipts](evidence/repeat/layer0.json) cover two full repeated
screen forwards on one GPU. Each repeated its own 260 block calls exactly,
but the first outputs differed between processes. Three original-reader
runs on the first layer reproduced identical inputs and the first seven
hook outputs. The next output changed in one process. The hooks follow
execution order and include two invocations of the shared Q/K norm.
Read this as a boundary from attention inputs through the output projection.
The earlier trace recorded module registration order separately, which
does not match invocation order. The current script records names as called.

```sh
python repeat.py twin0
python repeat.py twin1
python repeat.py tracecpu0
python repeat.py tracecpu1
python repeat.py tracecpu2
```

### Independent historical replay

Replaying the original IQ3R-plus with the original reader in a fresh process
on the K48 grading device reproduced all 436,207,616 BF16 normalized
elements from the saved 65,536-position replay. The three new score matrices
were byte-identical to the saved historical results. See the
[comparison](evidence/heldout/control-reg.json) and [array checksums](evidence/heldout/control-reg.sha256).
This validates the ability to reproduce the baseline and does not establish
that every fresh launch uses identical attention arithmetic.

```sh
python replay_gpu.py INT4 heldout /old/IQ3R-plus.rad
python compare_gpu.py control-reg heldout /prior/scratch/BF16-heldout-1024.hidden /prior/scratch/INT4-heldout-1024.hidden scratch/IQ3R-plus-gpu-heldout-1024.hidden
sha256sum -c evidence/heldout/control-reg.sha256
```

### Isolating the attention variation

Six fresh model processes reached the same layer-zero attention input
digests. Four produced one output and two produced another. See
[SDPA observations](evidence/repeat/sdpa.txt). On the saved Q/K/V tensors,
[three isolated processes](evidence/repeat/isolated.jsonl) matched exactly
in default, math and deterministic modes. In a later
[series](evidence/repeat/math.jsonl), all six processes differed from
the saved output at 590 of 8,388,608 elements (max absolute 0.03125).
The explicit FP32 score, softmax and value product reproduced each of
those six processes after BF16 conversion. Both tested BLAS preferences
yielded the same alternate answer. Preferences do not identify the actual
kernel. The observation isolates divergence inside attention at fixed
inputs. The specific operation and cause remain open.

~~~sh
python attention_probe.py capture
for i in 1 2 3; do python attention_probe.py "$i"; done
for i in 1 2 3 4 5 6; do python attention_probe.py "sample$i"; done
for i in 1 2 3 4 5 6; do python attention_math.py; done
python scan.py confirm control query k48 priced_attention priced_block --diagnostic pairedconfirm --fast
~~~

The initial screen reproduced both controls. The block-price allocation
scored .026656 against .027359, and attention alone scored .026645.
The ordinary confirm attempt stopped at control drift (.016837 against
.016915). Keep the separate [paired diagnostic](evidence/pricing/pairedconfirm)
outside the historical series. It preserved all teacher columns, but the
control, query and K48 candidate did not reproduce their previous scores.
The block map saved 1.71% versus its simultaneous control while its p99
worsened. K48 lost 1.39% here despite improving in the original test.
Do not claim a robust gain from these development results.

### Three-bit encoder pilots

Freeze layer 7, 32 and 46 query, attention gate, feed-forward gate/up
and feed-forward down sites. Use identical trained grids, code width,
calibration token identities and evaluation histories. Compare original
gain 1.08 with 1.02 and 1.14, damping .01 with .003, and original sequence
boundaries with a mixture of 512, 1,024 and 2,048. Each group of four
original sequences contributes two half-sequences, one untouched sequence
and a concatenated pair. This isolates a boundary change at a fixed token
budget. Concatenated records may be unrelated. [Moment hashes](evidence/encoding/multi.json)
cover only the selected sites.

The initial encoder invocation found no feed-forward down moments in
the earlier attention-only directory and began rounding without calibration.
That run was stopped and excluded. Use the complete lab calibration
directory and verify all sites before opening output. Never evaluate
a run with missing Hessians. The new original recipe reproduces the
archived three-bit descriptors, but [the payloads differ](evidence/encoding/encoding-identity.json).
Compare to both controls and decode each separately.

~~~sh
python multiscale.py
# Converter image with patched rad-convert, split.so and one visible device.
# Mount INT4-unpacked under /controls, previous recipe directory under
# /comparison/recipes, new artifacts under /models and the lab at /lab.
export RAD_IQR_SPLIT=32 RAD_IQR_LANES=3 RAD_IQR_SHARED_GRAM=1 RAD_LQ_LAPACK=1
sh encode_probe.sh original low high
sh encode_probe.sh multi damp
# Matching research image
python pilot_identity.py
python pilot_error.py original low high multi damp
python test_pilots.py
~~~

The residual-branch experiment uses 32 of the original calibration
sequences. Estimate a channel multiplier for centered post-attention and
post-MLP norms. Use the smaller change agreed by two disjoint halves,
clipped to three percent. Test least squares and matching activation power
separately. Fold each change through the existing centered BF16 weight.
The source file is privately mapped and never modified.

~~~sh
python norm_balance.py
python scan.py screen control query k48 norm_fit_all norm_power_all norm_fit_attn norm_fit_ffn norm_power_attn norm_power_ffn --fast --diagnostic balanced
~~~

### Selecting a calibration trial

[Independent projection errors](evidence/encoding/probe_original_low_high_multi_damp.json)
are squared errors relative to teacher output energy, expressed as ratios
to the original recipe rebuilt with the same converter. Each matrix has
equal weight. The archived control uses IQ3R when its encoding matches and
the earlier IQ3R-S donor for remaining three-bit sites. A first check that
assumed IQ3R-S would cover every site stopped because its layer-seven
attention gate has a different width.

| Change | Mean error ratio | Improved sites |
| --- | ---: | ---: |
| Gain 1.02 | 1.01026 | 0/12 |
| Gain 1.14 | 1.00892 | 0/12 |
| Damping .003 | 1.01077 | 1/12 |
| Mixed lengths | 0.98591 | 12/12 |
| Archived three-bit weights | 0.99992 | 6/12 |

Mixed lengths beat the archived control at every measured site too, by
1.40% on average. [Converter weight errors](evidence/encoding/local-error.json)
alone showed little difference. These results justify one full three-bit
replacement trial. They do not predict percentage changes in KL.
The separate [norm screen](evidence/encoding/balanced) had a weak gain on
feed-forward power matching with higher p99 and a worse median. Other
normalization trials were flat or worse, so retain original BF16 norms.

Use the original three-bit recipe pinned by the pilot manifest. The
[104 replacements](evidence/encoding/context3.json) preserve all descriptor
bytes, the other 471 weight payloads and the original file length. The
dual converter receives read-only mounts at /src, /cal, /recipes for
the reconstructed INT4 source, new multi-full moments and recipes. Use
the same patched converter with six lanes, split 32 and shared Gram
factorization. Keep CPU assembly separate.

~~~sh
cp /comparison/recipes/donor3.recipe recipes/context3.recipe
python context_plan.py plan
python multiscale.py --full
# Dual-device converter container
sh encode_context.sh
# Confirm no outstanding journal, missing calibrations or fallback
sha256sum /models/context3.rad > manifests/context3.sha256
python context_plan.py assemble
~~~

### Block allocation and interaction check

The [frozen comparison](evidence/heldout/priced_block-regression.json)
covers 65,536 positions in 60 documents. Against decoded INT4 QAD, KL
fell from 0.02667023 to 0.02322152 at 12,428,255,232 text bytes.
50 documents improved. The document bootstrap gives a 10.19–15.37%
interval for the relative reduction within this pair. It excludes
between-launch variability. Against BF16, KL fell from 0.11080591 to
0.10718927. That second comparison includes the source checkpoint gap.

We also run both models in the same process. Keeping both complete sets
of hidden states on device exceeded the 46% allocator cap at the first
full attention layer. Stage inactive states in host memory between layers
and preserve attention batch shape, token order, and teacher identity.
The diagnostic writes separately and reports exact historical control
reproduction. Do not pool this with historical results as new documents.

~~~sh
python scan.py heldout control priced_block --fast --diagnostic historical_block2
python package.py /models/priced_block.rad /old/IQ3R-plus-DF2-Vision.rad /models/priced_block-DF2-Vision.rad
for panel in screen confirm; do
  python scan.py "$panel" control query priced_block ctx3 blockctx --fast --diagnostic "ctx$panel"
done
~~~

The text SHA-256 is `3307f48b941c0ff41cd1f16ea423e3f408c52e5b1486d575dfcacc998a9bc9c0`.
The 18,104,958,976-byte bundle SHA-256 is
`3f5b3d8816b95a0a9de8159a41d94d4a6cec71d630cbd8c4305870f8e19c3c6e`.
Packaging verified recovery of the text digest and preservation of the
original drafter and vision components. The combined development trial
gives allocator changes precedence. Of 104 mixed-context sites, 89 remain
eligible. All other weights come from the block allocation control.

### Coordinate descent

Run `sh cd_probe.sh` inside the converter with the one-device mounts,
then `python cd_error.py` in the scoring environment. On the layer-seven
query the [one-pass trial](evidence/encoding/cd7.json) changed 30,075
bytes in the code plane only. With original calibration input moment G,
the ratio of residual to teacher energy (both evaluated as the trace of
W G Wᵀ) improved by 0.0297% relative. This probe took 85 seconds from
converter invocation through the file checksum. It does not justify
applying coordinate descent to every site. The mixed-length donor is
0.47% worse on this original training moment despite better independent
screen activations. Keep these local tests separate from likelihood.
The [full mixed-context receipt](evidence/encoding/multi-full.json) pins
the resulting per-layer calibration moments.

The [same-process replay](evidence/heldout/paired/paired.json) on these
same 60 documents measured 0.02668143 → 0.02338410, a 12.36% reduction
(9.51–14.89% paired document interval), with 49 documents improved.
High-margin disagreements fell from 270 to 223 and p99 from 0.38125 to
0.32732. The control differed from the archive, consistent with the attention
variability above. Retain both measurements. They are correlated.

### Frozen IQ3R choice

The full dual encoder ran 17m57s from entry to return. Assembly verified
575 tensors, including all 104 three-bit replacements. The resulting text
SHA-256 is `7f1f56befb967a1818593a5a33d1e67d4e5a84b3441f3c1cb9b789d7fd386dbe`.
The cut test passed. [Paired development records](evidence/encoding/interaction)
compare 8,192 positions per panel in one process per column.

| Model | Screen KL | Confirmation KL |
| --- | ---: | ---: |
| Control | 0.027359 | 0.017393 |
| Query | 0.026673 | 0.016297 |
| Block price | 0.026656 | 0.016857 |
| Mixed-context calibration | 0.028297 | 0.019031 |
| Block price with mixed contexts | 0.029101 | 0.020473 |

Reject both mixed-context variants. Their local error improvement failed to
transfer to full-model fidelity on both panels. Freeze the block-price
artifact before fresh evaluation. Check tail risk explicitly. On the
[paired historical records](evidence/heldout/paired/distribution.json), the
relative reduction stayed between 11.95% and 12.94% leaving out any one
document, but agent p99 rose from 0.566 to 0.599 and the two biggest
increases came from this slice. The original separate-process comparison
also saw worse agent p99. Do not optimize on these individual examples.

~~~sh
python scan.py fresh control blockfile
python distribution.py fresh evaluation blockfile
python distribution.py heldout evaluation/diagnostics/historical_block2 priced_block
~~~

### Fresh evidence for the locked candidate

The [fresh score](evidence/fresh/distribution.json) compared the
[original](evidence/fresh/fresh-control.json) against the
[assembled file](evidence/fresh/fresh-blockfile.json), with independent
native libquant decoding of every body matrix. On 24,576 positions the
mean fell from 0.0227890 to 0.0224662 (1.42%). 32/48 documents improved.
The stratified 95% interval for relative reduction is −4.09 to +6.47%.
The historical 12% improvement does not generalize at the same magnitude.

P99 went from 0.39680 to 0.39963. Top-1 agreement fell from 96.49% to
96.34% and high-margin disagreements rose from 71 to 85. Agent mean
improved 9.8%, tools and math each lost about 4.5%, and the long slice
was essentially flat. Keep the exact file as an experiment following
native validation. Do not use fresh results to tune individual layers.

## Applying the allocation to another tier

Use the same donor library, QAD teacher and disjoint panels. Each tier
starts from its own pinned file. Recompute the effect of exchanging a
matrix at that starting precision. Reusing the IQ3R layer list would
change both the budget and the optimization problem. The solver in
[pricing/tiers.py](pricing/tiers.py) considers one eligible donor per
site and demands exactly equal file sizes. Its optimum applies only
to those options and the additive block objective.

From the isolated lab root with the historical source, review directory
and mounts described above, run once per new tier in clean output paths.

~~~sh
export PYTHONPATH=review:source
tier=IQ3R-L
python review/layer_prices.py --tier "$tier" --fast
python -m pricing.tiers "$tier"
for panel in screen confirm; do
  python review/scan.py "$panel" control trial --tier "$tier" --fast
done
# Only after freezing a finalist
python review/scan.py heldout control trial --tier "$tier" --fast
python review/scan.py fresh control trial --tier "$tier" --fast
python review/package.py "/models/$tier-block.rad" "/old/$tier-plus-DF2-Vision.rad" "/models/$tier-block-DF2-Vision.rad"
PYTHONPATH=review:source python review/native/shards.py "/models/$tier-block.rad"
~~~

Use the [native runner](native/README.md) for the actual packed artifacts.
The fast layer-streamed comparison is a paired reconstruction diagnostic.
Keep original historical grades separate. A reduction on one development
panel cannot establish a serving improvement.

[Transfer receipts](evidence/transfer.json) contain aligned artifact sizes,
donor maps, tensor payload totals, token and model hashes, panel summaries,
IQ3R-L task outcomes and the IQ3R C4 follow-up. The retained
[calibration prices](evidence/pricing/transfer/) allow replay of the byte
solver without another GPU calibration. Serialize assembly jobs that
share a CPU container name. The initial parallel IQ3R-S assembly collided
with IQ2R-L before starting. The completed IQ3R-S prices were reused.

| Tier | Exchanges | Screen mean KL reduction | Confirm reduction |
|---|---:|---:|---:|
| IQ2R | 41 | -3.58% | -2.97% |
| IQ2R-L | 107 | 6.70% | 5.13% |
| IQ3R-S | 130 | 4.27% | 2.65% |
| IQ3R-L | 149 | 2.77% | 6.94% |
| IQ4R | 157 | -9.58% | 5.66% |

IQ2R lost twice and IQ4R changed direction. Retain the originals.
The IQ3R-L paired historical replay improved in 53/60 documents,
0.016462 to 0.015007 mean KL, 0.2354 to 0.2090 p99 and 141 to 108
high-margin disagreements. Its fresh mean fell 5.10%, but the 95%
document interval spans -2.03% to +11.31%. Fresh p99 rose from
0.278 to 0.317, and disagreements from 59 to 61. The original
IQ3R-L assistant and vision payloads survived packaging. The extracted
text digest matched. TP2 partition checks covered 104 projections and
2,215,116,800 decoded words. In 35 TP2 tasks, target-only improved
32 to 34 (merge and limit recovered, JSON still failed). Adaptive tied
at 33 with both missing merge and JSON. These are single task sweeps.

### Smaller finalists

| Tier | Historical KL, control / trial | Fresh KL, control / trial | Fresh high-margin flips | TP2 adaptive tasks |
|---|---:|---:|---:|---:|
| IQ2R-L | .069912 / .057626 | .042661 / .040936 | 116 / 101 | 34 / 33 |
| IQ3R-S | .040824 / .039194 | .031273 / .027269 | 100 / 91 | 33 / 32 |

The paired historical reductions were 17.57% and 3.99% respectively.
Fresh document bootstrap intervals were -0.18 to +8.12% for IQ2R-L
and +8.19 to +17.21% for IQ3R-S. IQ3R-S improved 40/48 fresh documents
but historical maximum KL rose from 4.35 to 10.13 and fresh perplexity
rose from 2.2320 to 2.2377. The IQ2R-L trial missed limit in addition
to merge. IQ3R-S added a JSON miss to merge and limit.

The initial native shard test rejected two-bit descriptors. The two
observed descriptor digests now select the native 32 KiB table only in
the offline partition checker. Fast GPU decoding is unchanged. Both
files passed 104 projection checks each, then recovered the exact
text hash from their vision and DFlash2 bundles. See files, shards and
smaller in the [receipts](evidence/transfer.json). Reproduce each
screen via native/run with TP2, width 15, timing and apps, round 1.
One adaptive pair per tier is exploratory. Shared C16 aggregate TPS
fell from 734 to 655 for IQ2R-L and 736 to 706 for IQ3R-S. Independent
C4 rose from 277 to 298 and 299 to 313. No TP1 or target-only speed
claim for these two transfers. Retain all published defaults.

See [second-generation allocation results](ALLOCATION.md) for the follow-up on IQ2R and IQ4R.

[Final output-sensitive allocation and fallback study](OUTPUT_SENSITIVITY.md) covers all six tiers.
