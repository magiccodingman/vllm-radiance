# Exact custody for the remaining HyperConnection CPU witnesses

RAD-DOT-HCRAW-016 recovered the two raw rows absent from !92 at
9568c2df87d9597caf0e7ce76fc9b7a6b579e8c9. The single guarded ai-deploy
lease began at 12:34:31 UTC, before the 13:00 UTC cutoff. The pinned
HCFAMILY runtime and exact layer-3 oracle were retained. Existing raw
layer-3 operand writes were disabled for this run. The capture added
only the normalized BF16 row and stock one-row BF16 output for layer-4
Timestamp and the first mixed Key peer row, per rank.

All eight driver cases and the full preceding family assessment matched.
The four captured normalized rows and four output arrays matched their
historical digests. Stock solo layer-4 Timestamp came from native row
zero in the one-row arm. The held-out Key input came from native row one
in the actual 1,418-row mixed batch; its stock output was the original
unquantized linear call at M=1 with the same packed checkpoint weight.
No substitute values were used for either row.

After the lease ended, the CPU skinny-order model agreed with every
stock output, 256/256 for each site on each rank. The independently read
BF16 checkpoint weight matched the previously verified slice. Together
with !92, the exact CPU prerequisite is now satisfied for the two
focal sites and the one held-out input. These are three measured rows.
A later authorized isolated candidate can use their stock bytes and
the existing frozen M=1/M=1418 matrix, with timings only after exact
parity. This assignment ended after custody and CPU replay.

Raw data remains only in the private ai-deploy scratch leaf
qwen4-phase2-9hTy70hW/rad-dot-hcraw-016-R4EJgOgi. The committed JSON
contains shapes, hashes, exactness and difference lists. Reanalysis
uses assess_capture.py with the shared conformance PYTHONPATH and the
original Timestamp, ORACLE-008, HC4-009 and HCFAMILY-010 receipts.

Lease exit 0, lock released, watchdog clear. The original experimental
image d08e2271326f returned HTTP 200 and passed chat, reasoning and tool
checks. Smoke receipt SHA-256
1ff96fdce55195ffb3efb60af1cbc9f53744bd703588d6266c933e757a257bc5.
CPU suite passed 268/268 and control-plane validation passed.
