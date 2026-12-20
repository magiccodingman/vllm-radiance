# GDN-RECURRENCE-BETA-001 — beta precision in serial and verifier recurrence

**Status** · Reproduced on the Qwen3.8 27B FP8 TP2 vLLM 0.28 image in
eager mode. The beta cast explains the dominant local difference. Exact
state and serving parity remain separate qualification gates.

When the same committed row disagrees under serial and speculative GDN,
freeze convolution Q/K/V, logical predecessor state, gate logits,
decay parameters and selected state slot before comparing the recurrent
outputs. The [single-row convolution diagnostic](../../benchmarks/results/20261208-ie-026/qwen38-mtp-single-row-live.json)
matched verifier Q/K/V at position 14 while leaving a recurrent mismatch.
Do not infer a recurrence defect from a whole physical cache-slot
comparison or from a row after the committed histories split.

The [same-state replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-recurrence-replay.json)
reproduced the serial output and next state and reproduced R4D's frozen
verifier output at both M1 and M4. The packed decoder rounds the sigmoid
beta to the gate input dtype. Independent FP64 controls distinguished
rounded from unrounded beta. The [single-expression discriminator](../../benchmarks/results/20261208-ie-026/qwen38-mtp-unrounded-beta.json)
reduced next-state relative L2 versus R4D below 7e-8 on both ranks.
It left an output difference on one rank and state differences on both.

Reproduce with the [capture and replay tooling](../numerical-assurance/REGRESSION_SUITE.md#native-mtp-first-divergence-analysis).
Preserve the exact serial and verifier contracts for the original
image. A change in precision must be independently qualified even
when it reduces one witness's error. Recheck logical histories, full
scores and recurrent states before extending the result to other
models, newer kernels or cached serving.

The [combined layer-zero diagnostic](../../benchmarks/results/20261208-ie-026/qwen38-mtp-combined-r4d-live.json)
used the same R4D convolution and recurrence implementations for the
target-only row. At position 14 all observed layer-zero GDN stages
and complete layer-zero outputs matched frozen MTP on both ranks.
The first unequal decoder boundary moved to layer 1, and full scores
still differed. The natural leading 28-token match with MTP did not
increase over convolution-only. At position 26 previously diverged
history and recurrent state prevent equivalent single-row attribution.

The [GDN family diagnostic](../../benchmarks/results/20261208-ie-026/qwen38-mtp-r4d-family-live.json)
applied the pair to all 48 admitted GDN layers at the same marked
position-14 step on each rank. The first unequal decoder boundary
moved to layer 3, the first full-attention layer. The full logits
remained different, and natural MTP agreement returned to a 13-token
prefix from 28 under the narrower intervention. The unmarked same
prompt reproduced stock exactly. Local GDN parity improvements do
not establish end-to-end improvement. Follow the first full-attention
boundary with a matched input and avoid expanding the diagnostic route
based on token count alone.

At position 15, an [authenticated layer-2 replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-recurrent-replay.json)
reproduced both native routes and their effective entries on both ranks.
Patching the serial entry to the verifier entry retained the output and
next-state mismatch. Running the compact verifier update after the
matched convolution [restored live parity through layer 3](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-joint-live.json)
at that position. In the [held-out layer-4 trace](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer4-passive.json),
input normalization, projections, logical convolution operands and
effective recurrent entry were equal on both ranks. The split convolution
was the first unequal output. Layer 4 follows the full-attention layer
where the position-14 family diagnostic first differed. Preserve the two
positions as separate witnesses.

When repeating this investigation, authenticate the raw convolution
operands before intervening, replay both stock routes from the same
operands, and compare the compact candidate against the frozen verifier
for output and committed state. A family check should preserve separate
stock, convolution-only and joint controls, and report the first
remaining unequal stage. Admission requires matching model, weight and
cache layouts, logical history and actual request-owned slots.

On the pinned position-15 witness, [ordered cohort admission](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-final-live.json)
eventually matched every decoder boundary and the committed full logits
on both ranks. Each admitted site checked the live convolution operands
and effective recurrent entry before modifying its request-owned slot.
The full response still differed, with the first remaining committed
logit mismatch at position 16 under the same token history. Use a
separate passive observer for that row so the established position-14
and position-15 wire controls remain reproducible. Compare the logical
convolution history and the verifier's actual post-position-15 state
before attributing any position-16 difference to recurrence arithmetic.

The held-out position-12 results reproduced the matched-state signature
at both [layer 2](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer2-recurrent-native.json)
and [layer 4](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer4-recurrent-native.json)
after correcting the independent split-convolution mismatch. The native
verifier row entered with the serial state and reproduced the grouped
output and next state on both ranks. The
[layer-2 live R4D intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer2-joint-live.json)
then restored the measured GDN stages and decoder boundary. These are
descriptor- and witness-scoped results.

The [layer-14 position-12 live arm](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-live-conv.json)
matched the verifier's convolution on both ranks while the retained
recurrent core differed. Effective input states and recurrence operands
matched. The [isolated native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-native-recurrent.json)
reproduced the four-row packet and the first row in isolation. Substituting
the serial entry preserved the verifier output and next-state bytes. This
is another independent site with the same measured recurrence signature.
It establishes a candidate for the layer-14 joint intervention. Full
decoder parity for the held-out position and later rollover still require
their separate gates.

## Qwen3.8 natural serving witness

For the transaction-isolation prompt, the stock-convolution/R4D-recurrence
arm held packed Q/K/V, gate inputs, and recurrent entry state exact at
output token two, but changed the recurrent output and exit state on both
ranks. Replaying that row on the pinned image reproduced both live paths.
The FP64 diagnostic with rounded sigmoid beta followed stock, while
unrounded beta followed R4D. The historical D7 beta-only ablation matched
the live R4D BF16 output exactly on both ranks, with residual FP32
next-state relative L2 of 4.64e-8 and 5.09e-8. Bitwise next-state identity
remains a separate qualification gate. The beta-only change stays
diagnostic and retains the stock reference.
[Matched native replay](../../benchmarks/results/20261208-ie-026/qwen38-focal-recurrence-native.json)
and [ablation receipt](../../benchmarks/results/20261208-ie-026/qwen38-focal-beta-ablation.json).

The pinned stock packed-decode source uses Triton reductions for
normalization and state contraction, whereas the retained libr4d HIP
source uses per-lane accumulation followed by a lane exchange. The
source also uses different normalization and transcendental primitives.
These are potential sources of the residual FP32 state difference.
The measured beta ablation does not isolate one of them. The CPU
regression classifies the actual receipt as exact output with unequal
next state and rejects it if the live R4D replay control is broken.
