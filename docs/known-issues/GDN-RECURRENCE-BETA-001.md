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
