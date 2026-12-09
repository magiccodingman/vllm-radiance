# IE-015 RDNA4 numerical invariance

[Contract](CONTRACT.md) · [Upstream and architecture audit](ARCHITECTURE.md)

## Qualified primitive scope

On physical gfx1201 PCI 0000:03:00.0, the installed invariant BF16
linear helper passed exact row invariance and the independent FP64
oracle for both captured QSA rank shards at M1, M2, M8, M1418 and
M2834, with two owner placements at M2834. The generated owner
permutation matched and the wrong-owner result differed. Each rank
shard was replayed sequentially on the same device. The screen does
not cover the live TP collective, Quark expert arithmetic or sparse KV.
See [native operator receipt](native-bf16.json).

The largest independent relative L2 error across retained operator
descriptors was 0.0172%. At M2834, invariant QKV took
0.68–0.71 ms versus 0.43–0.46 ms stock. Output projection took
0.33–0.34 ms versus 0.21–0.23 ms stock. These values are warmed local
GPU events. They are not end-to-end latency or throughput.

## End-to-end forced witness

Both native modes reproduced the original Key position 12296, forced
history, device prefix hit and real Timestamp peer. The target batch
was [1, 1417] and the width-three verifier batch was [4, 1417].
A scheduler-triggered submission reproduced the width-three geometry
after a fixed time-gap run produced [1417, 1417] in all four attempts.

For each mode, two probe-on executions exactly matched two probe-off
controls on native schedule, wire output, committed history, full
logits and rank-local vocabulary input hashes. The probe records GPU
tensors in a bounded arena and drains them in a later request.
The [first bracket](prefill-bracket.json) matched all 24 sampled
prefill boundaries per rank through layer 31. Key differed at all six
full-logit positions, already at the vocabulary input on both ranks.

The [tail bracket](tail-bracket.json) compared 36 boundaries per rank
across layers 32–39 and final mixing. In all four matched probe-on
pairings, layer 36 attention output was the first sampled difference
on both ranks. Its sampled attention input matched. The pinned
checkpoint identifies layer 36 as linear attention (GDN). This locates
a failure boundary, with distinct possibilities at the projection,
convolution, recurrent state or gated output. The record does not
prove those inputs and states were all equal, or which kernel caused
the mismatch. An unobserved difference may precede a sampled boundary.

No new combined policy is approved. The next bounded discriminator
should reuse the existing GDN native slot replay to compare layer 36's
QKV/Z and BA operands, entry convolution and recurrent states, recurrence
output and post-projection result for this exact pair. Substitute a
reference operand or state only after uninjected native replay is exact.
Keep the existing wrong-position and stale-state controls. This
work can rule in one independently incorrect transition before any
shared runtime policy or expensive serving qualification. Earlier
IE-013 canonical and IE-014 rejected candidate evidence remain intact.

## Reproduction

On ai-deploy, obtain the phase directory and the IE-015 checkout,
then assess the immutable run directories. Proof requires matching
both native peers, ordered schedule, raw logits and on/off fidelity.
The redacted receipts omit private tokens and tensors.

```bash
scratch=/nvme/lexar-1/workspace/scratch/qwen4-qualification
phase=$(cat "$scratch/latest-qwen4-phase2.txt")
worktrees=$(cat "$phase/verified-recovered-worktrees.txt")
cd "$worktrees/ie-015"
results=benchmarks/results/20261206-ie-015
for run in ie015-prefill-bracket ie015-tail-bracket; do
  sudo -n env PYTHONPATH="$PWD/benchmarks/conformance/src" \
    python3 "$results/assess_deferred.py" "$(cat "$phase/$run.txt")"
done
python3 tools/validate_control_plane.py
```

The guarded launchers and immutable fingerprints remain in the
corresponding scratch directories. Preserve the IE-013 worker helper
ABI when assembling the private overlay. The initial assembly omitted
the canonical module and a second attempt used a mismatched
capture_raw_logits signature. Both attempts restored the experimental
endpoint. The preflight now checks those dependencies.

## Continuation — layer 36 native GDN

With both original geometries and the same forced histories, the
[native component check](layer36-native.json) matched on both ranks for
last-row QKV, A/B, Z and prepared Q/K/V/g/beta, and for the complete
resident recurrent entry. The tensor returned by the recurrent core
differed. The rank-local gated norm and output projection then also
differed. This does not independently implicate their arithmetic.

The [prepared-chunk comparison](layer36-prepared.json) showed that
the complete Q/K/V and beta inputs to recurrence differed on both ranks.
The complete g input differed on rank 1. Both arms configured the Triton
prefill backend with no checkpoint branch, but the target peeled the
decode row while the verifier took the unsplit non-spec prefill branch.

The [projected-chunk comparison](layer36-projected.json) identified one
earlier differing row at index 1276 of 1417 in all three projections on
both ranks. Its absolute token position is 12156. The three logical
convolution history columns matched. The raw convolution slot layouts
were [4096,3] and [4096,6] and were kept as distinct native ABIs. The
difference in prepared recurrence input is therefore preceded by
an input-projection-boundary difference. Substituting the otherwise
matching recurrent state would not isolate its source. No native
state was injected and no numerical policy or production path changed.

The deferred device arena remains limited to 2 MiB. Complete-chunk
evidence retained only references to prepared or projected tensors,
capped at 16 MiB aggregate for the one focal request. Hashes were
computed after the scheduled work drained. The two sets were captured
in separate guarded runs to stay within the cap.

The [producer trace](layer36-producer.json) held the focal position at
12156 rather than at the final prefill token. All sampled layer
input tensors through layer 35 matched on both ranks. The first
sampled mismatch was the incoming multi-stream hidden state at layer
36, before its attention projection. The isolated earlier token
difference propagates through the layer-36 projections and prepared
sequence entering the recurrent core. A layer-36 GDN repair cannot
be justified from this witness.

The [layer 35 bracket](layer35-producer.json) found the first sampled
difference in that token's QSA indexer selection on both ranks, after
equal layer input, attention input and main QKV projection. This is an
earlier producer-path difference that propagates into layer 36's
prefill. The selection hash alone cannot identify distinct valid sets,
ordering or ties. Internal indexer Q/K, compressed-key cache bytes,
ownership and score intermediates were not captured. The existing
projection, recurrence and selector controls should remain separate.

The next independent test should compare valid logical selected IDs and
their order, normalized indexer query, cache-key bytes and row ownership.
If all selector inputs match, replay the native scoring and top-k
routes against an independent scored fixture with explicit tie handling.
If an input differs, replay the relevant compression or cache update
before interpreting the top-k result. No numerical repair is supported
by this witness yet, and the failed strict full-logit gate precludes
held-out throughput or promotion claims.

Read the continuation scratch receipts using the same assessor.
The projected and prepared probes use logical position 12296.
The producer probes take the additional position argument 12156.
The scratch pointers are ie015-layer36-native, ie015-layer36-full,
ie015-layer36-projected, ie015-layer36-producer, and ie015-layer35-boundary.
