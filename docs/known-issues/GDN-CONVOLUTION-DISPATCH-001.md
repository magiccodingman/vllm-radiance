# GDN-CONVOLUTION-DISPATCH-001 — serial and verifier split convolution

On the pinned Qwen3.8 FP8 TP2 eager image, serial packed decode and
the four-row native verifier produced different BF16 split Q/K/V
outputs from identical current values, logical history, weights and
bias. The discrepancy recurred at several layers. A later layer with
an already unequal projection is evidence of downstream divergence
until the current values are matched independently.

The stock native replay reconstructed both outputs. Single-row R4D
matched the verifier at held-out position 12, including layers 2, 4,
5 and 6. It preserved the serial logical next convolution state on
both ranks. These observations qualify a scoped experimental
substitution at the measured geometry. They leave general runtime
adoption and full-logit parity open.

## Repeat the diagnostic

1. Compare the native Q/K/V split and consumed history fingerprints
   after establishing matched scheduler position and token history.
2. Capture bounded private operands and bind current values, history,
   weights, bias, and output to the frozen trace on both ranks.
3. Reproduce both stock outputs and the logical update in the pinned
   image, then check the candidate's output and resulting state.
4. In serving, preserve both frozen wire controls and verify the
   successor recurrence separately. A correct convolution output can
   still enter an independently different recurrent precision path.

The [regression guide](../numerical-assurance/REGRESSION_SUITE.md)
contains the capture and replay entry points.
[Layer-6 native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer6-native-conv.json),
[layer-6 live recurrence](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer6-recurrent-native.json),
[successor cohort](../../benchmarks/results/20261208-ie-026/qwen38-holdout-successor-family.json),
[GDN-RECURRENCE-BETA-001](GDN-RECURRENCE-BETA-001.md).
