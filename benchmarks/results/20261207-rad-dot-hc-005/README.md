# Timestamp layer-3 HyperConnection down projection

RAD-DOT-HC-005 used one guarded sequential ai-deploy lease on the packaged
image sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5,
with the inherited Q-only/stock-K controls and the same AMD Quark checkpoint.
The instrumented source was based on the frozen !80 runtime, with the
diagnostic branch stacked on !81 at 281891fa4539ed6ced3ef56917fb438b09568aaa.

The new observer filters by exact native Timestamp owner and absolute
position 12298. It records only the selected rows and the executed dispatch.
It never enables the previous witness marker or its layer-1 arithmetic
control. All six attempts reproduced their prior exact receipts, including
forced history, the 10,880-token cache hit, native scheduler geometry, wire
digest, both vocabulary-head inputs, and full logits. In particular, each
probe-on arm matched its own repeated probe-off arm.

Both ranks entered the regular layer-3 MLP HyperConnection route with its
two-stage threshold disabled. The total activation batch was one row in solo
and 1,418 in mixed. The residual, attention output, injection and combined
normalized row all matched bit-for-bit. The first differing tensor was the
low-rank slice from the checkpoint-backed down projection, before SiLU.
The returned injection and residual still matched. The SiLU, up projection
and final MLP input differed. The up projection selected the batch-invariant
path on both arms and received already-different inputs.

This identifies the first differing suboperation under matched live
checkpoint-backed operands. It does not identify the exact ROCm GEMM backend
or accumulation behavior selected underneath the linear module. A next
isolated experiment could hash the actual loaded down-projection weights,
reconstruct the exact normalized input from the retained three operands,
verify its digest, and compare the dispatched GEMM and a numerical reference
at M=1 and M=1418. No repair was applied and the existing mixed-logit gate
still fails.

To reanalyze, run the local assessor with the shared conformance source in
PYTHONPATH, the HC run directory, and the original Timestamp factorial JSON.
Sealed receipts and the exact operand bytes remain under the private scratch
leaf qwen4-phase2-9hTy70hW/rad-dot-hc-005-6uvT5h6l. The Git result includes
verified digests, geometry, and dispatch observations.

The lease exited 0 and released its lock. The original experimental service
returned HTTP 200 and passed inference, smoke receipt SHA-256
3bce0d8c1a6a99fbf154dec1cc9980be88738ab291d74995b7a4a28d048d45f2.
The watchdog remained clear with 37571868 KiB minimum available RAM
and peak full memory PSI avg10 of 0.36. CPU tests passed 256/256 and
control-plane validation passed.
