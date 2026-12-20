# Timestamp mixed-prefill isolation

RAD-DOT-TSTAMP-003 used one sequential ai-deploy lease. Experimental parent
aebc92f74fa24d8cad8843e0fe69ef8046e9c7ce kept the Q-only candidate and stock K.
All arms used image sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5.
The forced Timestamp history, 10880-token device cache hit and six committed
positions were verified in every trial. Forced tokens, finish reason and
wire-text SHA-256 matched. Both repetitions in each arm were internally exact.

| Arm | Native focal step at 12298 | Logits matching target solo per repeat |
| --- | --- | --- |
| Target solo | Timestamp 1 row | 6/6 |
| Target with Key prefill | Timestamp 1 row and Key 1417-row prefill | 2/6 |
| DFlash2 width 1 solo | Timestamp 2 rows starting at 12297 | 6/6 |
| DFlash2 width 3 solo | Timestamp 4 rows starting at 12297 | 6/6 |

The mixed target first diverged at 12298, at or before the input to the vocabulary
head on both ranks. Positions 12298–12301 differed in both repeats. Changing the
solo verification width produced exact parity at all observed head inputs and
logits. This isolates an effect of concurrent prefill in this witness and
establishes the solo verifier as a matched control. The first offending model
operation is still open. A next bounded discriminator would hold Timestamp's
native decode state and position fixed and compare the earliest saved
intermediate in solo and mixed target execution, then vary peer prefill row count
or ordering to distinguish dispatch geometry from per-request state handling.

The prior Q-only and stock controls remain in the parent evidence. The mixed
exact-logits gate still fails, so the result carries no broader qualification.
No natural workload expansion or performance runs were performed.

## Reanalysis

On ai-deploy, the immutable scratch leaf is
`qwen4-phase2-9hTy70hW/rad-dot-tstamp-003-agwQqEwr` under the Qwen4 qualification
scratch directory. It retains the exact launch scripts, input hashes, witness
driver, matrix, native observer receipts, memory monitor and restoration logs.
Set `PYTHONPATH` to the checkout's `benchmarks/conformance/src` and run
`python3 benchmarks/results/20261207-rad-dot-tstamp-003/assess_timestamp.py RUN_DIR`
with read access to the sealed histories. The committed JSON contains digests
and schedule geometry. The CPU tests reject wrong-position and stale-history
comparisons and verify that head-input and logit differences are reported separately.

## Restoration and validation

The lease returned 0 and released its lock. The original experimental image
sha256:d08e2271326f6870d62d304e7eedd63b50bad004494b4473135ef1e1c6f4db1f
returned HTTP 200 and passed the inference smoke. The restored smoke receipt
hash is 2b520fee8a6b9fd14da21aebdec6938bf3f7c4bc0998fff716564b37ec162085.
The watchdog did not trip. Its observed minimum available RAM was 36954004 KiB
and peak full memory PSI avg10 was 1.48. All eight driver receipts exited 0.
The CPU suite passed 252 tests and control-plane validation passed.
