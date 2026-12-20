# GDN-QKVZ-PLACEMENT-001

Qwen4 AMD Quark MXFP4 on dual gfx1201 R9700s can produce different BF16
QKVZ projection words for byte-identical focal prefill rows when the
packed batch changes from solo M2164 to mixed M2292. The
[layer-five live trace](../../benchmarks/results/20261208-ie-026/a12-layer5-gdn-history.json)
locates the first difference at QKVZ on both ranks. Its input and BA
projection agree. Post-convolution, recurrent and normalization
differences occur downstream on that witness.

## Diagnose

1. Freeze the checkpoint, installed image, prompt history, both GPU ranks,
   and focal placement. Preserve the original solo, primary mixed, and
   short-peer responses. Prove that tracing preserves the full responses
   and the decoder history.
2. Compare the logical focal input at the GDN boundary first. If it
   differs, trace the upstream producer before interpreting QKVZ output.
3. Retain the real packed inputs and verify the loaded rank shards against
   the checkpoint. Replay the native operation at the original shapes
   before comparing against independently rounded BF16.
4. Record which Q/K/V/Z sections differ. Check stock agreement,
   cross-placement canonical output, and sampled integer rounding
   separately. Carry any candidate through convolution, recurrent
   state, normalization, peer responses and raw scores before claiming
   serving parity.

The [layer-five capture verifier](../../benchmarks/results/20261208-ie-026/verify_layer5_qkvz_capture.py)
binds the packed inputs to the passive trace. The
[checkpoint-backed replay](../../benchmarks/results/20261208-ie-026/replay_qkvz_family.py)
reuses the rank-local projection reconstruction used at earlier sites.
The [layer-five receipt](../../benchmarks/results/20261208-ie-026/a12-layer5-qkvz-certified.json)
reports both native stock repeatability and the canonical comparison.

## Boundaries

The tiled exact comparator passed at the two matched placements and the
independent integer sample on both ranks. Some disputed words matched
neither stock result. Reproducing one stock placement alone would
preserve those rounding differences. M2168 is a stock bypass with a
different focal operand and does not participate in the equality gate.
The live hook is research-only and depends on an authenticated,
workload-specific plan. Broader scheduler shapes, sampled decoding,
speculative verification and packaged defaults require their own checks.

For divergence starting after recurrence or at the final projection,
see [GDN output projection](GDN-PROJECTION-STOCK-001.md) and
[recurrent beta precision](GDN-RECURRENCE-BETA-001.md).
