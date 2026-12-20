# ATTENTION-PAGED-FIDELITY-001 — Qwen3.8 grouped attention and observer fidelity

The Qwen3.8 FP8 TP2 eager held-out verifier at context position 12
produced a different layer-3 attention-core output than serial decode.
QKV projections, attention-core inputs, FP8 scales and the first 13
logical cache entries agreed across both ranks. The paged single-row
shadow returned the same focal output on both arms.

The serial shadow process changed full-logit hashes at four positions
on both ranks, including a position before the marked correction.
Hidden values, decoder fingerprints and scored wire responses agreed.
A sealed observer-off repeat and a passive-only repeat preserved every
original logit hash. The experiment establishes the fidelity boundary
for these observer configurations. The reason the serial shadow changed
raw logits is unresolved.

## Diagnostic procedure

1. Freeze the input token history, graph mode, scheduler geometry, and
   full-logit traces before adding any attention observer.
2. Collect serial projection and attention fingerprints with passive
   taps. Require exact wire, decoder, and full-logit agreement.
3. Compare QKV and FP8 logical cache prefix against a grouped verifier
   shadow whose frozen trace also passes. Keep rejected shadow traces
   as diagnostic evidence and keep the strict gate.
4. In an isolated causal test, guard the focal replacement by the
   original grouped outputs, cache and serial reference. Check both
   ranks, peer rows, preceding raw trace and unmarked responses.

The scoped verifier replacement restored exact attention output and
decoder parity through layer 3. The next mismatch occurred at the
layer-4 GDN split convolution. Full-logit and serving qualification
remain open. The verified scope is one held-out row on the pinned
dual-R9700 image in the linked receipts.

- [Rejected serial shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-attention-fidelity-stop.json)
- [Observer-off repeat](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-observer-off-fidelity.json)
- [Passive-only fidelity](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-passive-fidelity.json)
- [Verifier-only causal test](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-paged-causal.json)

The [layer-7 successor shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer7-attention-shadow.json)
reproduced the same signature after the layer-6 GDN correction. Both
frozen full-logit traces passed with cache-only serial observation
and verifier-only paged replay. QKV, attention-core inputs and the
logical FP8 cache prefix matched on both ranks. The grouped attention
output differed, and the verifier's paged shadow exactly matched the
serial attention-core output. Live causality at layer 7 is still open.

The [layer-15 passive trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer15-attention.json)
reproduced the matching QKV and logical FP8 cache signature after
the layer-14 GDN correction. The attention-core output was the first
measured difference on both ranks. Both frozen wires and decoder
traces survived observation. Layer 15 requires its own verifier-only
shadow check before considering a live substitution.

The [verifier-only layer-15 replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer15-paged-shadow.json)
matched the serial attention output on both ranks, with exact query,
logical FP8 cache bytes and scales. The frozen speculative response
and traces remained exact. To reproduce it, use
`stage_qwen38_holdout_attention_successor.py SOURCE mtp --layer 15 --paged-shadow`
against the pinned worker overlay. Replay the position-12 held-out
request, retain the passive serial reference, and grade with
`assess_qwen38_holdout_attention_successor.py RUN SERIAL VERIFIER --layer 15 --paged-shadow`.
The replay establishes an isolated attention result. The live
focal replacement and downstream full-logit comparisons are separate.

The [layer-19 passive grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer19-attention.json)
reproduced the same first-difference boundary on both ranks after the
shared serial GDN route matched through decoder layer 18. Focal QKV
projection and core inputs matched, as did the logical FP8 cache keys,
values, and scales. Core outputs differed while both frozen rank traces
and wires remained exact. This evidence localizes the discrepancy to
attention core execution. The serial-matched paged shadow still needs
independent qualification at this site.

The first layer-19 paged-shadow attempt, `ie026-q38-layer19-paged-shadow.oWC5sNUA`,
stopped on the initial unmarked verifier request. The request completed with
HTTP 200 and the expected speculative counters, but failed the frozen-wire
comparison. The marked hook never ran and no attention capture was emitted.
The image and launch configuration matched the passing passive observer.
The only changed model source was the additional paged call inside the
marked hook. This leaves the source of the unmarked drift unproven. The
experimental endpoint passed restoration. The diagnostic retry retains the
exact gate and records token-ID and score-row equality on failure.

The [diagnostic retry](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer19-paged-shadow.json)
passed both frozen requests and the complete raw trace comparison. Its
verifier-side paged replay exactly reproduced the serial core output on both
ranks and differed from the stock verifier on both. The retry preserved the
original verifier output and passed endpoint restoration. This establishes
the layer-19 operation-level candidate for that witness. The earlier
unmarked failure remains unexplained.

The [layer-19 live substitution](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer19-paged-causal.json)
preserved the verifier's peer rows and restored serial decoder parity through
layer 19 on both ranks. The first remaining difference moved to layer 20.

The [layer-23 combined observer and paged shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer23-paged-shadow.json)
reproduced the same attention signature after the shared serial GDN route
restored parity through layer 22. It captured the serial reference and
verifier-only shadow in one guarded run. Both frozen wires and rank traces
matched. With identical query and FP8 cache bytes and scales, the shadow
matched serial on both ranks while the grouped core output differed. The
isolated arithmetic result supports a focal causal test at layer 23.

The [layer-23 live substitution](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer23-paged-causal.json)
preserved peer rows and restored exact serial decoder parity through layer
23 on both ranks. The first remaining difference moved to layer 24, and
full logits still differed. The experimental endpoint passed restoration.

The [layer-27 combined observer and paged shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer27-paged-shadow.json)
reproduced the same mismatch after the shared serial GDN route restored
parity through layer 26. Both ranks had identical attention-core inputs and
logical FP8 cache contents. The paged output matched serial exactly while
the grouped output differed. Both frozen wires and rank traces matched, and
endpoint restoration passed. This adds a held-out site to the recurring
attention pattern. The live substitution determines whether the isolated
match carries through the decoder at this site.
