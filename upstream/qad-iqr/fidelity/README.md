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
