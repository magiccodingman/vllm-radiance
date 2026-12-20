# RMSNORM-BATCH-SHAPE-001 — GemmaRMSNorm residual-path numerical drift

**Status.** Reproduced on the retained Qwen3.8 eager FP8 TP2 fixture on
two gfx1201 R9700s, image `sha256:d948325639106aeee3d6b56860d1a4b3c89ae921e27877aa64caba53748df2cf`.
A fused FP64 diagnostic candidate passed the isolated panel, and a live
focal substitution restored the following gate projection. Wider rollout,
graph support and full scored parity against serial remain open.

At committed position 17, layer 14 rejected recurrence gate B on rank
0 and A on rank 1. Layer-13 outputs, convolution inputs and recurrent
entry state were exact. Projection weights also matched. The gate
projection matched rounded FP64 on its own inputs in each mode. Its
inputs inherited a one-word difference at GemmaRMSNorm index 1962.
Replaying the stock native IR directly reproduced that shape-dependent
difference. The exact GPU instruction or reduction order that caused
the mismatch remains unverified.

## Diagnostic procedure

1. Bind the committed token to the real packet. This fixture's first
   position-17 observation is tentative.
2. Capture hidden state and residual before normalization, using a
   pre-hook when an implementation can overwrite either input.
   Authenticate both against the previous decoder boundary. Separately
   retain normalized output, returned residual, weight and epsilon.
3. Compare equal focal operands across M1 and a verifier packet.
   Relocate the focal row and vary peers. Distinguish gate projection
   arithmetic from the normalization that produces its input.
4. Evaluate GemmaRMSNorm with `1 + weight`, the unrounded sum for the
   normalized output, and a separate BF16 cast for the returned
   residual. Preserve the BF16-rounded-sum negative control and the
   original stock results. Compare both output tensors.

The fused FP64 route matched the CPU FP64 panel at M1, M4 and M8.
Fixed FP32 used the same row geometry across shapes and still differed
from stock serial by one word. Normalizing the rounded residual sum
differed by 1,958 focal words. The live FP64 replacement preserved peer
rows and restored all 48 serial gate outputs per rank. The verifier's
layer-14 boundary and scored wire remained exact against its preceding
candidate run. This is evidence for the isolated mechanism and local
intervention. The user-visible impact of this single mismatch remains
unmeasured.

[Capture and independent reference](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm.json)
at `78c517cd` · [Fixed-row replay](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-fixed-row.json)
at `cb22a1ae` · [Live focal intervention](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-causal.json)
at `3d5f4b97` · [Performance and reproduction](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#r-p66--fused-gemmarsmnorm-for-the-retained-qwen38-rows).

A second real midpoint case occurred at Qwen3.8 layer 5, held-out
position 12. With identical inputs and residuals, the serial path and
CPU tensor cast selected BF16 word 15910 at column 2455. The native
verifier and row-fixed FP64 candidate selected word 15909. A 100-digit
direct calculation placed the unrounded value closer to word 15909.
This held for both ranks, M1, M4, relocated focal placement, and both
focal copies in M8. The replay checks the disputed words directly.
Further live and broader rounding qualification remains open.
[Layer-five midpoint receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer5-norm-rounding.json)
