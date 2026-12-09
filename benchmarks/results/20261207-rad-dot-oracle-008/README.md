# One-row oracle substitution at the layer-3 HC down projection

RAD-DOT-ORACLE-008 used one guarded sequential lease on ai-deploy and
stacked on !84 at f8a6d1f4343ea1269157eeffee23918ae8ba8ba7. It reused the
stock !83 runtime and exact checkpoint replay. The rejected invariant
linear candidate never ran. The intervention recomputed the native solo
oracle from authenticated checkpoint weights and operands. It selected
only layer 3's post-attention HC low-rank projection for Timestamp's
position 12298, at native row zero with exactly 1418 total rows.
Both ranks verified the frozen normalized input, native result and oracle.
The intervention cloned the low-rank result, replaced its one focal row,
and checked exact equality of every other row. The no-op used the same
copy/replace mechanism with the original mixed value.

All seven controls matched their frozen forced history, cache hit, raw
logits, head inputs, wire and schedule. The no-op matched the traced
mixed arm across all 150 ordered downstream observations per rank.
The actual intervention preserved the schedule, cache, history and wire.

The one-row substitution restored exact parity to the solo control at
layer 3's MLP input/output and layer 4's input. The first remaining
difference on both ranks was layer 4's attention input. The intervened
logits still differed from solo and from the original mixed run at all
four positions 12298–12301. This establishes one-case causality for the
layer-3 difference and shows that repairing it alone is insufficient
for full-logit parity. It does not identify the operation responsible
for the remaining discrepancy. The next discriminator is an
owner-bound read-only capture of all three operands to layer 4's
attention HyperConnection and its actual dispatch with the layer-3
oracle still in place.

Scratch leaf qwen4-phase2-9hTy70hW/rad-dot-oracle-008-lMF8vyWk holds the
exact scripts and complete rank traces. The result JSON preserves the
gate decisions and first boundaries, with the full report digest.
Reanalysis uses assess_oracle.py with the conformance src on PYTHONPATH,
the exact run directory and the original Timestamp factorial JSON.
No candidate promotion or broader qualification was run.

Lease exited 0, lock released, watchdog clear, and the original experimental
service returned HTTP 200 and passed inference. Smoke receipt SHA-256
ac8a14fa30f5113e35b8ffe4ada65ffaee051269ca2d236349c4524e7adfb173.
Minimum available RAM 37319748 KiB, peak full memory PSI avg10 0.78.
All 260 CPU tests and control-plane validation passed.
