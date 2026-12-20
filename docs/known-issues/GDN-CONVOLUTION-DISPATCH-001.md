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

## Cross-site evidence and limits

- At position 15, the [native cohort](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-cohort-native.json)
  replayed layers 8, 9, 10, 12, 13, and 14 on both ranks.
  The [combined live cohort](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-cohort-live.json)
  first differed at decoder layer 16 on both ranks.
- At held-out position 12, the [combined layer-16 run](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer16-joint.json)
  matched the decoder through layer 16. The [successor grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer17-successor.json)
  isolates the first difference to layer-17 split convolution on both ranks,
  with matching current QKVZ, history, weights, bias, and effective recurrence
  entry. Layer 17 still needs raw-operand native replay and an independent
  convolution-state check. Layer 18 receives already-divergent input.

Use the validated cohort to design and test a common convolution path. Keep
site admission tied to exact operand geometry, preserve logical convolution
state, and grade recurrence independently. A matching layer output does not
establish end-to-end logit parity.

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

## Shared candidate to qualify

The existing `radiance_gdn._plan` admits pure speculative decode and
prefill. A pure serial decode reaches the fallback, which calls the stock
packed convolution and recurrent kernels. The verified substitution already
uses the same `conv_update` and `recurrent_update` primitives as the
speculative route. A shared experimental serial route can extend that planner
with an explicit pure-decode descriptor and reuse those primitives.

Begin with the observed TP2 BF16 descriptor, a single query row per active
sequence, width-four SiLU convolution, and FP32 recurrent slots. Derive the
serial slot and query-start tensors from native metadata. Check the weight,
output, gate and cache strides before either kernel mutates state. Qualify
the existing two-kernel route first so each stage has the same observable
boundary as the verifier. The diagnostic scratch pool remains the reference
for comparing state updates before testing direct writes into scheduler-owned
slots. Cover slot zero, negative and repeated slots, padded physical strides,
unsupported metadata and preservation of nonparticipating slots. Compare
output and next state against the isolated verifier at both historical
positions before any full-model grade. Keep the current serial path as the
default pending review.

The [layer-18 successor grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer18-successor.json)
establishes a third consecutive matched-operand convolution mismatch at
position 12. The [layer-17 recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer17-native-recurrent.json)
also establishes exact agreement when the verifier update receives the
serial entry state, so the shared candidate needs to cover both operations.

## Shared candidate evidence

`RADIANCE_GDN_SERIAL_VERIFY=1` enables the experimental eager, single-row
TP2 descriptor. In a [direct-state replay](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-direct-write.json),
it reproduced verifier output and next recurrent state on both ranks, preserved
the expected convolution update, and left adjacent slots unchanged. Four
invalid-slot controls and the flag-off control left both caches unchanged.

In the [marked live witness](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-live.json),
the same route dispatched at layers 16–18 on both ranks. Every observed GDN
stage and decoder layer through layer 18 matched the verifier. Both surrounding
stock controls matched. Layer 19 is full attention and contains the first
remaining decoder difference. Full logits still differ. Live use was limited
to one marked request at position 12, with no integrated throughput
measurement or graph, TP1, or production qualification.
