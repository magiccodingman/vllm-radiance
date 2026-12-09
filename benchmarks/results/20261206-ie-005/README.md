# IE-005 natural failure state capture

On the pinned AMD Qwen4 MXFP4 TP2 replay, instrumentation preserved both
natural peer outputs, arrival order, scheduler geometry, and native verifier
decision for the selected 12,297-token prompt. At position 12,298 the target
committed token 13 and the width-three verifier committed token 198 after
accepting one proposal. The sealed fidelity receipts bind to the same
private witness.

At shared query entry, position 12,297, the real serial target and native
verification recurrent inputs matched byte for byte across layers 0–2 and both
ranks (six one-MiB operands). The maintained operator frame loader substituted
the serial target recurrence values into the verifier operand set. This was
an operand substitution check. No recurrence kernel or full model was
re-executed with the substituted operand. The adjacent convolution slot
candidate was excluded because the recurrence slot is not authoritative for
logical convolution history.

At decision position 12,298, both ranks first differed at the layer-3
full-attention output among captured boundaries. The layer-3 input matches.
At position 12,297 the first captured difference was the layer-8
linear-attention output. These results distinguish the selected decision
position from the preceding accepted proposal. The next discriminator is
matched layer-3 selector, query, sparse-attention core, and output projection
capture. A boundary fingerprint by itself does not identify the faulty
operation or prove that replacing it repairs complete requests.

Matched QSA suboperation capture then showed byte-identical QKV, query,
selector, sparse-attention output, and gated projection input at the
decision position on both ranks. The projection output differed on both
ranks. This moves the investigation to the layer-3 row-parallel projection.
The follow-up separates local GEMM differences from the TP reduction and
compares stock, single-row, and independent dot-product results before
selecting a repair.

The live projection was reproduced from actual TP shards and the same BF16
input on both ranks. Rank 1 differed by two elements between the native
two-row and eight-row GEMMs. Independent FP64 dot products rounded once to
BF16 matched the rank-1 two-row result and the single-row result. Rank 0
was batch-invariant for this operand, with one discrepancy against the
independent reference in both stock and single-row execution. Reconstructing
the TP reduction from the captured stock local products exactly matched
the observed output in both arms. This identifies a local projection
geometry effect for this witness and supplies a narrow single-row repair
to test in context. It does not establish complete request parity.

The single-row trial restored layer-3 projection parity at the selected
decision in both live ranks. Both arms then committed token 198 at that
position. The target changed from its original token 13 and the failing
request still had different complete token histories. This was a diagnostic
repair on both arms and failed the original target-preservation and full
request parity requirements.

The complete four-wave device-only gate repeated the stock result after the
single-row trial. Both arms still passed 4/8 cross-mode checks, with 4/4
target and 3/4 verifier repeatability. The modified target matched the
original target on 4/8 requests. The single-row serving override is
rejected for promotion. The sealed operator replay and failure-to-witness
workflow remain available for the next evidence-led investigation.
