# Fixed-accumulation layer-3 HyperConnection trial

RAD-DOT-DOWN-007 used one guarded ai-deploy lease and kept the !83 runtime,
checkpoint and prior exact controls. Against the original Timestamp witness
at 12298, all six frozen receipts matched, including raw logits and model
head inputs. The stock replay reproduced the 2/256 down-projection delta
across M=1 and M=1418 on both ranks, with identical verified focal row and
packed checkpoint weights. Mixed replay preserved the true peer matrix.

The isolated candidate called the installed linear_batch_invariant on the
low-rank weight slice. It agreed bit-for-bit across both observed shapes and
ranks. Its output matched stock M=1418, with 254/256 BF16 outputs matching the
rounded FP64 reference. Stock M=1 matched 256/256. The isolated gate requires
both shape invariance and exact agreement with the established solo oracle.
The candidate failed that gate. The serving opt-in was never enabled.
Natural, within-mode serving and cross-model candidate tests were not run.

| Geometry | Stock GPU-event median, rank range | Candidate GPU-event median, rank range |
| --- | --- | --- |
| M=1 | 44–50 µs | 134–144 µs |
| M=1418 | 135–136 µs | 157–158 µs |

Three warm operation samples per arm and rank. The stock call computed the
full merged projection, while the candidate call computed the low-rank slice.
These diagnostics do not measure end-to-end overhead. The dormant serving
candidate preserves stock injection by keeping the full merged projection and
substituting only the low-rank slice, which would add work. The exact lower-level
ROCm kernels were not observed.

The existing row-invariant linear is unsuitable as a drop-in under the
current solo-oracle contract. A future bounded comparison can use the actual
single-row oracle for the frozen focal row to confirm causality downstream
before designing a scalable implementation that preserves those numerics.
Do not promote this candidate based on shape invariance alone.

Exact run leaf qwen4-phase2-9hTy70hW/rad-dot-down-007-KliD6mqd. It retains
the frozen operands, launch scripts and stock matrix. The committed receipt
contains both ranks' numerical and timing evidence. CPU suite passed 259/259
and control-plane validation passed.

Lease exited 0 and released the lock. The original experimental service
returned HTTP 200 and passed inference. Smoke receipt SHA-256
91cb32a545bbf465bddd04b2b34a08e09eab2a4e50c6ecb91cd972723cb04712.
The watchdog stayed clear, with minimum available 37489928 KiB and peak full
memory PSI avg10 of 1.15.
