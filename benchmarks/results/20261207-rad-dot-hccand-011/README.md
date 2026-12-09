# Batched FP64 HyperConnection diagnostic reference

RAD-DOT-HCCAND-011 used one guarded ai-deploy lease from !87
(7c3fa5d6d541874e113571ad5989a97d3dc634ed). The candidate performed one
batched FP64 matrix multiplication on the measured low-rank slice,
with FP64 operand conversion and BF16 result conversion. It had no
serving writeback. The inherited layer-3 causal substitution and
paired passive controls remained exactly as previously qualified.
The real mixed peer matrix, native layout, and verified checkpoint
weight slices were retained. Stock injection and residual were unchanged,
and the complete previous causal/replay assessment reproduced.

The candidate matched the exact stock one-row result at all 256 values
for both measured sites, both shapes M=1 and M=1418, on both ranks.
At layer 4, the first Key prefill row also matched in the mixed candidate
and its one-row replay against the stock one-row oracle, both ranks.
These checks do not establish parity at unsampled rows or sites.

| Shape | Stock three-sample GPU-event median range | FP64 candidate median range |
| --- | --- | --- |
| M=1 | 0.024–0.050 ms | 0.772–6.510 ms |
| M=1418 | 0.139–0.154 ms | 9.160–11.864 ms |

Ranges span the two sites and two ranks. Candidate measurements include
conversion of both operands and the return conversion; stock computes
the full packed projection, including injection. The rank spread,
especially at M=1, was not isolated. Raw timings are retained; they
measure the isolated operation under the diagnostic setup, not an
end-to-end workload or a sustained throughput estimate.

The diagnostic numerical gate passed. Keep the FP64 implementation as
a batched oracle, given the roughly 62–80× paired cost at M=1418.
Serving now requires a separate faster accumulation design tested with
the same stock numerical oracle. The layered forced-logit result remains
unchanged and candidate serving parity was not tested.

Scratch leaf qwen4-phase2-9hTy70hW/rad-dot-hccand-011-jS2B9E0q preserves
the scripts and raw receipts. The Git result contains all four
site/shape combinations on both ranks and the held-out evidence.
Reanalysis follows assess_hccand.py with the shared conformance source
on PYTHONPATH and the prior Timestamp, ORACLE-008, HC4-009 and HCFAMILY-010
assessments. CPU suite passed 263/263 and control-plane validation passed.

The lease exited 0, lock released and memory watchdog clear. The original
experimental endpoint returned HTTP 200 and passed chat, reasoning and
tool checks. Smoke receipt SHA-256
09d42247527e05944f9ae2006afe236ca378ee9d4d8fca2ca3f9fe46710522c1.
