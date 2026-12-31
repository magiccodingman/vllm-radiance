# Muse Glimmer 1.5 INT4 QAD fidelity experiments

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
