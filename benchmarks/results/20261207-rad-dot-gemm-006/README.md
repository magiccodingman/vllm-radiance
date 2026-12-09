# Checkpoint-backed layer-3 HyperConnection replay

RAD-DOT-GEMM-006 ran a single sequential guarded lease on ai-deploy, on
base !82 at 0300b1490631569cc8d2d2817957afdc3aa7d978. Image
sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5
and the stock AMD checkpoint from the prior witness were retained. The
Q-only and stock-K controls remained independent. Four probe-off runs
preceded the two replay runs, and all six reproduced their frozen receipts
including the cache hit, exact history, native schedule and raw logits.

The native Timestamp row at position 12298 was reconstructed from the three
retained operands. The normalized BF16 row matched the prior and live
digest on both ranks. The loaded merged weight was BF16, shape 272 by 8192,
stride (8192, 1). Both populated slices were compared independently to
safetensors from the mounted checkpoint, and the full packed loaded weight
fingerprint was equal across shapes and ranks. The mixed activation replay
kept all 1417 actual Key rows and their layout. A byte check established
that reconstruction matched the entire live input matrix.

| Projection shape | Matches native replay | Matches FP64 rounded to BF16 | Relative L2 to FP64 |
| --- | --- | --- | --- |
| M=1 | Bit-exact on both ranks | 256/256 | 0.1519876% |
| M=1418 | Bit-exact on both ranks | 254/256 | 0.1519880% |

Taking the same reconstructed row from the mixed call and replaying it at
M=1 reproduced the solo result on both ranks. Two of 256 low-rank BF16
values changed with M=1418. The controlled comparison reproduces the
projection discrepancy with identical focal operands. It used the
installed UnquantizedLinearMethod, with no lower-level kernel trace, so
the exact ROCm kernel names and reduction behavior remain open. The
numeric reference uses FP64 accumulation over the loaded BF16 weights and
reconstructed BF16 row, followed separately by BF16 output rounding.
No repair or wider qualification was attempted.

The scratch leaf qwen4-phase2-9hTy70hW/rad-dot-gemm-006-aGDiPafM retains the
frozen operands, exact launch, raw replay and observer receipts. Rerun the
offline assessor with the shared conformance source on PYTHONPATH, this
run directory, and the prior Timestamp factorial JSON. The reported
projection delta does not change the serving acceptance criteria.

Lease exited 0 and released its lock. Original experimental endpoint passed
HTTP 200 and inference. Smoke receipt SHA-256
4d5821002fe1d2ab740e926bc52ab87260f25b64a77ae39fe8be17d1c55d8a0f.
Watchdog stayed clear (minimum available 37475332 KiB, peak full PSI avg10
0.51). CPU validation passed 258/258 tests and control-plane validation.
