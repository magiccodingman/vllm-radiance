# QSA-K-PLACEMENT-001 — packed BF16 selector projection depends on geometry

**Status** · Reproduced under the sealed Qwen4 AMD MXFP4 TP2 runtime on two
Radeon AI PRO R9700 GPUs. Keep the stock outputs, canonical arithmetic
reference and integrated serving gates as distinct evidence.

## Signature and triggering conditions

Changing the peer can change the physical placement of an identical focal
operand in the packed selector GEMM. In the layer-7 witness, stock packed K
and sliced K returned the same placement-sensitive value. At layers 15 and
19, both packed Q and packed K differ between M2846 and M2853 for the same
authenticated input span. The relevant projection is a bias-free BF16
weight with 640 output channels and 2048 input features.

## Diagnostic and resolution boundary

1. Authenticate logical ownership and both stock placements with the
   [projection sealing tool](../../benchmarks/conformance/native/stock_order/seal_qsa_projection_panel.py).
2. Classify each rank and projection shard with the shared
   [stock contradiction check](../../benchmarks/conformance/src/qwen_r9700_lab/invariance_screen.py).
3. Compare the candidate to the direct FP64-to-BF16 oracle and check reversal,
   changed/restored graph input and native selector/state effects separately.

The [layer-15 full-span intervention](../../benchmarks/results/20261207-ie-025/layer15-span-causal.json)
restored the scoped selector and layer-16 recurrent-state equality. The
candidate baseline differs from stock, and a later-peer divergence remains
at layer 20. [Layer-19 isolated replay](../../benchmarks/results/20261207-ie-025/layer19-exact-operation.json)
reproduces exact arithmetic on different operands and weights within the
same request. Independent serving requests and an implementation with
acceptable serving cost remain open.

The [approximate group-two replay](../../benchmarks/results/20261207-ie-025/a02-group2-causal.json)
held the measured indices while changing state and verifier fingerprints.
The exact static path takes about 7 ms versus about 0.12 ms for stock in the
sealed packed operation. Wider partitions, compaction, on-chip accumulation
and a tighter error certificate remain diagnostic controls. Their matched
limitations are recorded in the [performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md).


The [shared exact-reference screen](../../benchmarks/results/20261207-ie-025/qsa-exact-reference-adjudication.json)
checks that stock, canonical and independent arms have the same focal operand
and weight fingerprint at each physical geometry. At layer 19 both saved
ranks on both GPUs reproduced the frozen stock output and classified its
two placements as inconsistent. The canonical output matched independent
directly rounded FP64 in both placements. The pre-existing stock oracle and
downstream differences remain in force. This classification applies to the
sealed geometry and does not establish a general runtime dispatch policy.

The [full-span rounding certificate](../../benchmarks/results/20261207-ie-025/qsa-focal-rounding-certificate.json)
checks 911,360 distinct output words per layer on the sealed layers 15 and
19. A conservative FP64 interval resolved every word except layer 19
focal row 860, packed projection channel 434. Exact rational BF16 products
confirmed that word. Both completed reference digests match the earlier
GPU exact-operation receipts. Repeated rank and placement aliases reuse
identical focal bytes. These are two checkpoint layers in the same retained
request. The certificate verifies direct arithmetic and does not extend the
serving, throughput, or downstream applicability of the candidate.

The [fresh-request receipt](../../benchmarks/results/20261207-ie-025/qsa-fresh-request-placement.json)
uses an independent 128-token greedy request with exact observer-off/on
response equality. Its layer-19 activation and stock output were captured
from eager TP1. Both devices reproduced the captured stock output and each
offline repacking result. With the same focal activations and weight,
stock packed M2846 and M2853 differed from each other and from the
independent reference by 9 and 13 words, respectively. The independent
interval certified all 81,920 directly rounded reference words. The packed
geometries were constructed offline using controlled peers. This transfers
the stock inconsistency to new authentic operands without qualifying
canonical serving or real concurrent request performance.

The [paired exact candidate replay](../../benchmarks/results/20261207-ie-025/qsa-fresh-request-canonical.json)
reproduced both frozen stock placements and matched all 81,920 independent
canonical words in each of the four placement/device cells, including after
full input reversal. The changed/restored M8 graph also passed on both
devices. Isolated timings for the width-16 staged path were 6.27–6.76 ms,
versus 0.112–0.117 ms stock. This establishes arithmetic and geometry
transfer to a distinct real request's layer-19 activations. The large
batch neighbors were constructed for replay. Candidate serving dispatch,
full request equivalence and workload performance remain unqualified.

The [guarded live intervention](../../benchmarks/results/20261207-ie-025/qsa-fresh-request-live-canonical.json)
replayed the same independent request on eager TP1. Its stock anchor
matched the archived wire response and sealed operands. One layer-19
prefill projection changed six Q and three K values to the certified
reference. The complete returned choice, including token IDs, text and
exposed logprobs, plus usage remained identical. This does not establish
full-logit equality or a result for mixed concurrent serving. The physical
batch was 128 at the intervention, and subsequent decode used stock.

A [raw-logit follow-up](../../benchmarks/results/20261207-ie-025/qsa-fresh-live-raw.json)
reproduced the same projection and visible response. The full-vocabulary
logit and head-input hashes were exact at the causal predecessor of all
eight emitted tokens. Both arms used the same observer. The result is
limited to one eager TP1 request, one intervention at prefill and stock
decode. It does not extend to concurrent admissions, long cache-resumed
histories or changed QSA block selection.

The [owner-proven two-request stock panel](../../benchmarks/results/20261207-ie-025/qsa-stock-owned-prefill-pair.json)
observed both 128-token prompts in one 256-row eager TP1 prefill and
verified raw output coverage for each owner in both admitted orders.
Changing order changed both owners' layer-19 projection input
fingerprints and subsequent raw head inputs and logits. This live pair
therefore does not establish a same-operand contradiction at layer 19.
Keep the two stock orders as independent controls. A causal QSA-only
intervention must match each order's own projection input rather than
treating the stock orders as equivalent at that boundary.

The [paired live canonical intervention](../../benchmarks/results/20261207-ie-025/qsa-owned-prefill-pair-canonical.json)
reproduced each admission order's own frozen stock operands and output
before substituting its independent 256-row reference. All four responses
were exact against their same-order stock controls, including all 32
causal head-input and full-vocabulary logit rows in each stream. Decode
remained stock. This isolates the effect of one layer-19 prefill operation
for these two orders. The stock orders still disagree with each other
upstream of that operation. Cached, long-context, and broader serving
qualification remain open.

The [upstream boundary trace](../../benchmarks/results/20261207-ie-025/qsa-pair-first-producer.json)
held both frozen stock projection and raw logit receipts. Across the
first 20 decoder layers, both requests first differed at the observed
layer-0 MLP output. Layer-0 entry, attention input and output, and MLP
input and injection remained exact by owner. The result localizes the
earliest observed boundary to the MLP call. It does not identify the
first internal route, expert, combine, or kernel operation.


The [natural TP2 K-only score trace](../../benchmarks/results/20261207-ie-025/qsa-natural-tp2-k-scores.json)
separately authenticated each order's stock operands on both ranks.
K-only prefill substitution changed logical cache group 21 in the focal-last
request and changed 41 score rows starting at that group's first visibility.
The normalized queries, selected indices, emitted head and logit rows, and
visible responses stayed exact. This trace provides an eager TP2
applicability point. Graph prefill, cache restoration, wider natural
workloads, and practical exact-path serving cost remain open.

The [matched-history QSA audit](../../benchmarks/results/20261207-ie-025/qsa-natural-tp2-target-fidelity.json)
separates selector fidelity from score and emitted-logit fidelity. In
the retained TP2 K-only pair, 41 of 500 initialized score rows differed
on each rank. All four owner/order selector outputs per rank and all
32 driver-rank emitted logit rows matched stock. This covers the two
128-token prompts and their captured continuation. The score drift
still matters for unmeasured histories where selection margins may be
different.

The [selector-cutoff audit](../../benchmarks/results/20261207-ie-025/qsa-tp2-selector-cutoff-coverage.json)
checked the deployed model's 2,048-token selector budget and the native
compression ratio of four. The short natural pair had at most 32
visible groups against a 512-group budget. None of its 500 initialized
rows per rank could eject an eligible group at the selection cutoff.
The observed selector and logit equality remains valid for this short
pair. The separate long-history compressed-group fixture has 2,743
visible groups. Use a matched natural long-history pair with competitive
rows and sealed candidate inputs to qualify cutoff behavior.

The [long-history cutoff replay](../../benchmarks/results/20261207-ie-025/qsa-long-competitive-cutoff-margin.json)
measured the actual selection boundary at layer 11, position 11513.
With 2,878 visible groups and a 512-group budget, the weakest admitted
score exceeded the strongest excluded score by 0.0008593 in baseline
and swap, and 0.0003366 in the later-peer arm. Both ranks matched. The
observer reproduced the prior selector fingerprints and forced-response
receipts. This establishes a sensitive competitive witness. The
later-peer arm changes both Q and K, so it does not isolate canonical K.

The [isolated long-history K replay](../../benchmarks/results/20261207-ie-025/qsa-long-competitive-key-only.json)
substituted the independently checked key at logical token 11487 and
kept Q exact. At competitive query 11513, compressed key and score bytes
changed in baseline and swap, while selected blocks, selected token
indices and the 0.0008593 cutoff margin matched stock on both ranks.
The later-peer key already matched its canonical value. Forced
committed outputs and cache counts matched across all three arms. This
qualifies the single measured K-only competitive query under the retained
history. Natural and wider-span long-context applicability remains open.

The [full owner-span K replay](../../benchmarks/results/20261207-ie-025/qsa-long-competitive-k-span.json)
kept packed Q intact and applied independently rounded K over all 1,424
sealed rows. It changed 48 projected K rows in baseline and swap and
46 in later-peer, with 19 and 16 respectively at or before the measured
query. At query 11513, compressed-key and score bytes changed in
baseline and swap. Selected blocks, selected token indices and the
cutoff margin remained exact in every arm on both ranks. The later-peer
arm's measured compressed-key and score bytes also held. Forced outputs
and cache accounting matched. This increases the perturbation over the
earlier one-key experiment while retaining its one-query, forced-history
observation boundary.

A [second matched full-span replay](../../benchmarks/results/20261207-ie-025/qsa-long-competitive-k-span-11976.json)
observed position 11976 with 2,994 visible compressed groups and a 512-group
budget. Compressed key and score bytes changed in all three placements on
both ranks. The normalized query, selected blocks and selected token
indices stayed exact. The cutoff margins also held, including the
later-peer margin of about 0.00006056. Frozen committed outputs and cache
counts matched. This adds a tighter cutoff at a second observed query
under the same forced histories.

The [paired natural continuation](../../benchmarks/results/20261207-ie-025/qsa-long-competitive-k-span-natural.json)
reused the authenticated prefixes and device cache anchor at query 11976.
Both naturally generated eight-token completions in each wave matched
stock in token IDs, text and finish reason. Compressed keys and scores
changed on both ranks in all three placements. The selected blocks,
token indices and cutoff margins remained exact. The assessor binds
each cutoff to its native request ID and checks M2846/M2853 geometry.
Run `run_cache_native_window_matrix.py ROOT FIXTURE --natural`, then
`assess_qsa_cutoff_key_only.py STOCK CANDIDATE --full-span --natural`.
Raw verifier logits, sampling and graph execution need separate evidence.

A first verifier-observer control captured two distinct full-vocabulary
fingerprints for one stock token and position. The draft verifier can
revisit a position, so position and consumed token alone cannot identify
the row that emitted the token. The [commit-aware observer patch](../../benchmarks/results/20261207-ie-025/qsa-natural-committed-observer.patch)
keeps pre-sampler fingerprints only for the sampler's committed span and
binds them to private wire token receipts. The committed-row comparison
requires the earlier passive wire and selector controls. Select the held
prompt explicitly with `--natural --held-qsa-prompt --verifier-wire`.
A control built without that held-prompt transformation was rejected by
the existing layer-7 operand guard before any parity claim.

The corrected [committed-verifier replay](../../benchmarks/results/20261207-ie-025/qsa-long-natural-committed-verifier.json)
kept all passive selector fingerprints and wire outcomes exact in both
arms. Across 48 emitted decisions, the 48 rank-zero full-vocabulary
logit fingerprints and 96 two-rank head-input fingerprints all matched
stock. The sampler commit receipts attribute each decision to the returned
wire token, including after a rejected draft revisits a position. The
comparison is for the sealed TP2 eager greedy panel. Sampled decoding,
other histories, graphs and offloaded KV remain separate gates.

A [seeded sampled continuation](../../benchmarks/results/20261207-ie-025/qsa-long-competitive-k-span-sampled.json)
repeated the cutoff on the same prompts with temperature 0.7, top-p 0.9
and a fixed seed per request identity. All six paired sampled outputs
matched stock, as did selected blocks and tokens on both ranks. One
stock sampled output differed from its greedy counterpart. This checks
one seed per identity. The comparison does not establish sampled
full-logit or distributional parity.

The [sampled committed-verifier replay](../../benchmarks/results/20261207-ie-025/qsa-long-sampled-committed-verifier.json)
matched the 48 full-vocabulary and 96 rank-local head fingerprints on
the same seeded sample paths, including the response that differs from
greedy. The observer preserved each arm's passive wire and selector
receipts. This extends full-vector hash agreement to the observed sampled
histories. Sampling across different seeds and serving configurations
remains outside the measured panel.

The [retained execution-mode audit](../../benchmarks/results/20261207-ie-025/qsa-long-committed-execution-mode-audit.json)
corrects the earlier eager-only wave description. The K substitution
occurs in the eager prefill hook, and the runner records FULL graph mode
for all seven subsequent committed decisions per request in both the
greedy and sampled pairs. All 42 decode positions per arm were joined to
the verifier receipts on both ranks. The first decision is outside the
decode trace. Captured prefill and a matched graph-versus-eager latency
comparison remain separate.

The [isolated exact K graph screen](../../benchmarks/results/20261207-ie-025/qsa-key-projection-graph.json)
verified original, reversed and restored replay on the sealed layer-19
packed operands at both shapes, on both devices and both retained ranks.
The K-only result matches the corresponding packed candidate slice and
the independently rounded BF16 reference for all rows. The experiment
measures the projection itself. Captured serving needs a runtime owner
mask populated before replay, stock Q and unchanged peer rows, and
independent verification at layer 11 on the retained long histories.

The [isolated owned-graph composition](../../benchmarks/results/20261207-ie-025/qsa-key-owned-projection-graph.json)
kept the packed stock Q/K projection inside the capture and selected
exact K through a persistent device row mask. Across both devices,
shards and packed shapes, the same graph preserved stock Q everywhere
and stock K on all unowned rows as the caller cleared, complemented,
reversed and restored the mask. The owned rows matched the independent
reference, with nonzero stock differences confirming the controls.
The caller supplied these diagnostic masks. The live runner still needs
to bind each mask to authentic scheduler ownership before prefill replay
and the layer-11 serving evidence remains open.

The [layer-11 transfer](../../benchmarks/results/20261207-ie-025/qsa-layer11-key-owned-graph.json)
uses private operands retained after the live sealed-owner guard. The
capture reproduced the frozen natural outputs and cutoff fingerprints.
The isolated graph independently produced the same focal K as the
earlier eager substitution on both shards and packed shapes. Clearing,
complementing, reversing and restoring the mask preserved stock Q and
all peer K rows. This qualifies the projection and handoff mask on
authentic layer-11 tensors. The next serving check must derive the mask
from actual scheduler metadata and prove projection execution within
the same captured prefill as its selector.

The [live scheduler-mask audit](../../benchmarks/results/20261207-ie-025/qsa-layer11-scheduler-owner.json)
joins the admitted native request to its physical rows using the
runner's query starts and device positions. Both ranks select precisely
1,424 rows. The M2846 arms begin at physical row 1422 and the M2853
later-peer arm begins at row 0. All frozen wire and selector receipts
match. This is a passive eager prefill audit. The captured integration
must refresh a stable device mask outside the captured launch, reject
partial and wrong-geometry owners, and separately observe the masked K
projection executing inside PIECEWISE replay.

The [matched long-prefill stock control](../../benchmarks/results/20261207-ie-025/qsa-layer11-piecewise-stock-control.json)
uses the same repaired Engram seam, image and worker sources in both
arms. Only the configured graph mode differs. The eager arm reproduces
the earlier outputs. The other arm selects PIECEWISE in all three
placements on both ranks and preserves the scheduler mask and cache
anchor, but changes all six token and text fingerprints. The canonical K
substitution is disabled in both arms. Keep this as a negative control
and localize the first mismatch with identical prompt support before
trying a captured K intervention.

The [committed qualifier for the stock graph control](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-first-verifier.json)
preserved both earlier wire panels. On each of the six identical initial
prompt histories, the first committed decision already had different
head-input fingerprints on both ranks and different full-vocabulary
logits. All 42 comparable surface observations differed. Another
102 observations used divergent generated prefixes and were excluded
from same-history comparison. The failure is present before the first
sampler decision. A targeted hidden-state boundary comparison is
needed to distinguish the first bad producer, earlier cache restore
state, and graph wrapper behavior.

The [paired hidden-state trace](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-hidden-boundaries.json)
localizes the first measured difference to layer 3's attention output,
the first full-attention layer in the checkpoint. The two prompt-tail
rows in every wave match from embedding through layers 0–2 and at the
layer-3 attention input, then differ at its output on both ranks.
All measured vectors are finite, and both passive verifier outcomes
are preserved. The counters confirm all captured boundary writes ran.
The trace does not establish that earlier peer rows or cached state
match. Compare layer-3 Q/K/V and selector or cache inputs before
attributing the difference to a projection or attention kernel.

The [layer-3 attention trace](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-layer3-selector-boundary.json)
observed every scheduled tap in both modes. At both request tails in
all three waves, stock packed main QKV, raw selector Q/K, prepared
selector Q, and prepared main Q matched on both ranks. Selected token
indices differed in every cell, followed by sparse attention and
output-projection input. One main-cache slot fingerprint also differed
on both ranks. A physical slot difference alone does not establish a
logical KV mismatch. The next comparison needs the selector's logical
visible lengths, compressed key bytes and input scores for the same
request tails. The measured raw K rows do not establish agreement
across earlier context.

The [selector-width trace](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-selector-width.json)
identifies the mismatch before ranking. The runtime device metadata
reports 3,075–3,077 visible compressed groups in both modes. Eager
scores 3,076–3,078 columns, while PIECEWISE provides only 45 columns.
The corresponding 45 compressed keys and scores match exactly on
both ranks for all six tails. The current selector bounds score
allocation using the host max-length supplied during capture. A stale
capture-time bound is the leading explanation for the 45-column
workspace. Verify that specific host field or move its lookup to a
runtime graph boundary and rerun the frozen controls. The unscored
suffix is outside the key-byte comparison.

The [QSA-PIECEWISE-WIDTH-001](QSA-PIECEWISE-WIDTH-001.md) candidate
restores the full stock selector domain before enabling canonical K.
Its eager boundary is a separate graph correctness repair and still
needs packaged qualification.

The [live PIECEWISE owned-K replay](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-live-owned-key.json)
composes the authenticated scheduler span with the GPU exact projection
inside the repaired eager QSA callback. It changes 48, 48 and 46 owned
layer-11 key rows on both ranks across the three waves, with stock Q and
peer K preserved. Each realized K slice matches the independent seal and
the previously qualified eager substitution. The downstream receipt
matches the repaired stock-edge control exactly, including all 144
committed verifier fingerprints and six wire outcomes. The surrounding
prefill is PIECEWISE. The layer-11 K projection itself runs inside the
eager callback. Packaged integration, other histories, and measured
runtime cost remain open.

The [matched PIECEWISE competitive cutoff](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-owned-cutoff.json)
binds the layer-11 selector directly to the native owner at position
11976. It observes 2,994 visible groups competing for 512 slots.
The stock and canonical arms each reproduce their matching eager
selector fingerprints on both ranks. Canonical K changes key and
score bytes in every placement while query, selected blocks and
token indices, and margins remain exact. The smallest observed margin
is approximately 0.00006056. Both arms preserve all 144 committed
verifier fingerprints and the complete measured greedy wire outputs.

The [live operator timing](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-owned-key-cost.json)
places the exact projection and owner assembly at 1.086–1.202 ms per
rank for the sealed workload. Output certification remains enabled
outside those CUDA events, and every timed wave reproduces the known
cutoff and wire evidence. Whole-run overhead from the ownership and
certification path is a separate measurement.

The [second long-prefix holdout](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-owned-independent-holdout.json)
changes 32 uncached focal tokens while retaining the cache anchor and
packed geometry. New independent BF16 K seals and live GPU results
agree. The measured position-11976 selection and all greedy wire
fields also agree. However, the later-peer focal request first differs
at its prefill decision at position 12303. Every one of its eight head
and logit decisions differs on all three observed surfaces, even with
identical committed histories. The other five requests preserve
committed fingerprints. The earlier parity claim stays scoped to the
original fixture. This new case rules out broad stock parity and is a
retained negative control.

The [held-out prompt-tail trace](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-holdout-tail.json)
preserves the earlier verifier mismatch. At the later-peer focal
decision, layer-11 selected blocks and tokens reorder while their
memberships, cutoff margin, sparse attention output and projection
input remain exact on both ranks. The focal final hidden carry differs.
This excludes the measured layer-11 tail's attention output as the
direct differing value. Earlier rows can feed later attention
layers, so compare the broader owned span and later producer
boundaries before assigning a mechanism.

The [full-span propagation trace](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-holdout-propagation.json)
finds exactly one changed layer-11 sparse and projected output row,
logical position 12095 of the later-peer focal request. Both ranks
observe the same row. The focal tail remains exact through layer 12's
attention input and first differs at that linear-attention output.
The peer and all other placements stay exact at the measured stages.
A guarded replacement of the single layer-11 output row with its
stock value would test whether it causes the tail and verifier changes.

The [guarded one-row replacement](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-holdout-row-causality.json)
establishes causality on this held-out width-three witness. The no-op
replays the original disagreement. With canonical K still enabled,
replacing only the projected value at position 12095 restores the
layer-12 attention output on both ranks and all measured committed
verifier fingerprints. All arms emit the same greedy wire response.
The intervention leaves the earlier sparse output unchanged. Inspect
the selector and selected-value reduction at position 12095 to
explain how the producer diverges. Broad canonical K qualification
remains open.

The [producer-row trace](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-producer-row.json)
identifies a selection change at position 12095 on both ranks. Of
3,024 visible compressed keys, four change bytes and exactly those
four scores change. Block 2858 moves from 4.016181 to 4.017197 and
passes unchanged block 463 at 4.017191. Its four tokens replace the
four tokens from block 463. The main query remains exact. This cutoff
crossing differs from the tail's order-only change. The comparison
preserves frozen full-span, verifier and wire outcomes. Independently
score the two competing blocks to assess fidelity at this cutoff.

The [independent CPU score replay](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-producer-score-reference.json)
recovers all 512 selected blocks in each arm on both ranks. It uses
the same query bytes and each arm's captured compressed keys. FP64
matrix scores and scalar summation agree that block 2858 trails block
463 by 0.00100926 on stock keys and leads by 0.00000631017 on
canonical keys. The maximum native error over visible blocks is
0.000000956013 per arm. This witness localizes the selection change to
the changed key operands. It supports each arm's selector ranking and
leaves cross-placement invariance and broader downstream parity open.

The [matched focal-history A/B](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-peer-placement.json)
compares placement within each numerical mode. Submission-order swap
keeps the physical placement and all 24 verifier fingerprints exact.
The alternate peer changes the packed shape from 2846 to 2853 and
moves the focal request from the second to the first packed segment.
It preserves greedy output but changes all 24 committed verifier
fingerprints within stock and within canonical. The added passive
taps locate the first measured focal-tail difference at layer 8 GDN
attention output on both ranks in both arms. The measured layer 8
attention input matches. This discrepancy reaches layer 11 before its
canonical K projection. The run changes both peer and packing, so it
does not identify which change triggers the GDN difference or establish
equality of all earlier rows and carried state.

The [layer 8 component trace](../../benchmarks/results/20261207-ie-025/gdn8-peer-component-boundaries.json)
finds exact carried recurrent state, equal 1,424-token focal chunks,
and exact focal-tail Q, K, V, g and beta at the native recurrence
entry on both ranks. The recurrent output is the first measured
unequal component of the tail. Whole convolution-slot hashes differ
even in the swap control with exact downstream results. That snapshot
includes storage whose consumption has not been verified. The
recurrence depends on the entire chunk, so compare the full focal
prepared operands and effective convolution history before attributing
the discrepancy to recurrence arithmetic.

The [full 1,424-row layer 8 trace](../../benchmarks/results/20261207-ie-025/gdn8-peer-full-span.json)
finds one changed convolution input at logical position 12146 on
both ranks. Prepared Q, K and V differ at four consecutive positions
starting there, and g and beta change only at 12146. The carried
recurrent state and the captured convolution width band are exact.
The recurrence emits 158 changed row fingerprints beginning at 12146.
The swap control is exact on all seven full-span surfaces. This
comparison exposes an earlier operand difference, so it cannot
establish recurrence arithmetic divergence for identical inputs.
The next trace should locate the producer of the changed row at 12146.

The [position 12146 producer trace](../../benchmarks/results/20261207-ie-025/qsa-layer7-peer-row12146.json)
finds the first measured unequal layer output at layer 7 QSA on both
ranks. The focal input and measured query operands match. The selector
replaces tokens 11740–11743 with 2552–2555, and the sparse attention
output already differs before its output projection. The submission
swap control stays exact. This earlier cross-placement QSA membership
change precedes the layer 8 GDN propagation and is distinct from the
layer 11 stock-to-canonical cutoff change. Trace the cached keys and
scores for the two competing layer 7 blocks before assigning a cause.

The [layer 7 independent cutoff replay](../../benchmarks/results/20261207-ie-025/qsa-layer7-peer-cutoff-reference.json)
finds exact query bytes and four changed compressed keys at blocks
2725, 2911, 2935 and 2958. Exactly those scores change on both ranks.
Independent FP64 scoring reproduces all 512 selected blocks in all
three placements. In the later-peer run, unchanged block 638 moves
above block 2935 by about 0.000044715 in the independent scores. This
assigns the crossing to changed key operands for the measured case.
The upstream producer of those bytes still needs adjudication.

The [layer 7 producer replay](../../benchmarks/results/20261207-ie-025/qsa-layer7-peer-producer-reference.json)
finds the first measured difference at the native raw K projection.
Identical input rows and a shared checkpoint weight give one changed
BF16 word in each affected group. Independent FP64 projection with
direct BF16 rounding is invariant. Baseline matches the reference
on three affected groups and later-peer matches it on the fourth.
Four neighboring controls and the submission-order swap remain
exact. Recomputing the group mean in FP64 from the native raw K
shows a change in each affected group, and only those four live
compressed keys change. This supports a descriptor-scoped layer 7
reference trial while leaving stock receipts intact. The exact device
kernel symbol and fused internal pooling/normalization boundaries
were outside this capture.

The [layer 7 owned-K reference trial](../../benchmarks/results/20261207-ie-025/qsa-layer7-owned-reference-holdout.json)
seals all 1,424 focal projection rows against the independent
reference. Both ranks realize the same K across both packed
geometries. At position 12146 the candidate stabilizes compressed
keys, scores and selected tokens across the three placements. Layer
11 remains stock in both arms. The first measured focal-tail
difference moves from layer 8 to layer 12. The candidate fails the
later-peer greedy parity gate. Nine verifier surfaces compare on the
same histories and all nine differ. Fifteen later observations have
different histories. The layer 7 projection result is positive at its
declared scope, while integrated parity remains unqualified.

The [coupled layer 7 and layer 11 trial](../../benchmarks/results/20261207-ie-025/qsa-coupled-key-reference-holdout.json)
recertifies the layer 11 operands after applying canonical K at layer
7. The layer 11 focal hidden span and independent K reference are
byte-identical between packed geometries. Stock raw Q and K disagree.
Applying both sealed K references makes all measured visible keys and
scores exact at the layer 11 focal tail and clears the earlier sparse
output difference at position 12095. Sparse outputs still differ at
positions 11479 and 11756 on both ranks. The first measured focal-tail
difference remains at layer 12, and the later-peer continuation still
diverges at generated token 3. Compare both remaining producer rows
and the stock raw Q disparity before changing the numerical route.

The [two-row layer 11 selector replay](../../benchmarks/results/20261207-ie-025/qsa-layer11-residual-reference.json)
shows exact visible keys at positions 11479 and 11756 with both K
references active. Stock raw index Q is the first changed measured
selector operand. Prepared index Q changes, while the main attention
query stays exact. Each position exchanges one compressed block,
2316 for 705 and 1539 for 504 respectively. Independent all-visible
FP64 scoring recovers each arm's native membership on both ranks.
The evidence supports a layer 11 index-Q candidate validated against
a fresh independent projection reference. It gives no basis to
change sparse-attention scoring or replace the stock receipts.

The [joint index-Q/K trial](../../benchmarks/results/20261207-ie-025/qsa-layer11-joint-reference-holdout.json)
seals independent index Q over the same 1,424 focal rows after
layer 7 canonical K. Stock Q differs between geometries with exact
hidden inputs. The joint GPU projection realizes both seals and
keeps peer Q and K intact. Both previously differing layer 11 sparse
and projected rows become exact, and the whole measured layer 11
focal span and greedy continuation agree. The alternate peer still
changes all 24 compared verifier fingerprints on matched histories.
The earliest measured focal-tail difference moves to layer 16 GDN
attention output. Keep this negative integrated gate together with
the passing scoped reference results.

The [layer 15 and 16 span trace](../../benchmarks/results/20261207-ie-025/qsa15-gdn16-propagation.json)
finds the same three changed positions in layer 15 sparse and
projected output and in layer 16 convolution input on both ranks.
The positions are 11456, 11622 and 11666. Prepared Q, K and V differ
across four positions beginning at each of the three inputs. The
captured convolution width band and carried recurrent state stay
exact. The recurrence emits 848 changed rows. The swap control is
exact on each measured output. This repeats the observed
QSA-to-GDN propagation pattern. The trace leaves the three upstream
selector decisions and their producing operations open.

The [layer 15 joint reference](../../benchmarks/results/20261207-ie-025/qsa-layer15-joint-reference-holdout.json)
identifies changed visible keys at all three producer positions and
changed index Q at 11666. Independent FP64 selector scores recover
the stock membership in each geometry. All 1,424 hidden input rows
match across placements, while stock raw Q and K disagree. Both
independent projection references are invariant. Applying the joint
reference makes the measured layer 15 selector operands exact and
clears all nine observed layer 15 and layer 16 span differences.
The alternate peer still changes generated token 3. The first
measured tail difference is now layer 23 post-PLE. Inspect the
remaining QSA sites and intermediate boundaries together before
selecting another scoped intervention.

The [remaining QSA census](../../benchmarks/results/20261207-ie-025/qsa-late-layer-census.json)
measures all later sparse-attention sites together. Layer 19 has
identical focal indexer inputs, while stock raw Q differs on 175
rows and raw K on 49 rows on each rank. Layer 19 sparse output
changes at 11217, 11722, 11939 and 12021. With all intervening
tail boundaries covered, the first measured focal-tail difference
is layer 20 GDN attention output. Layer 23 has 1,090 changed
sparse rows and layers 27 through 39 have 1,353 each. Those later
differences can include upstream propagation. Certify layer 19
on matched operands before assigning a local cause at later sites.

The [joint layer 19 trial](../../benchmarks/results/20261207-ie-025/qsa-layer19-joint-reference-holdout.json)
realizes independent Q and K on all focal rows in both geometries
and clears every measured layer 19 sparse-output difference. The
layer 23 sparse differences fall from 1,090 rows to nine on each
rank. The later-peer greedy continuation matches again. All 24
verifier fingerprints still differ on matching histories, and the
first measured tail difference is now layer 24 GDN attention output.
Verify matched operands at layer 23 before attributing its residual
rows to the same projection family.

The [joint layer 23 trial](../../benchmarks/results/20261207-ie-025/qsa-layer23-joint-reference-holdout.json)
realizes independent Q and K on both ranks and clears all nine
measured layer 23 sparse-output differences. Greedy continuation
matches. All 24 later-peer verifier fingerprints still differ on
matching histories. The earliest measured focal-tail difference is
now layer 28 attention output, and layer 27 has one changed sparse
row at position 11070. The same run captured layer 27 with stock
projection on identical focal operands. Stock raw Q and K differ
between placements, while the independent references agree. The
retained certificate can drive the next scoped trial.

The [layer 27 and 31 sealed continuation](../../benchmarks/results/20261207-ie-025/qsa-layer27-31-joint-reference-holdout.json)
clears the single layer 27 sparse difference and then all six layer
31 differences. Each run applies only certified projections and
collects the next stock certificate with that layer's owned route
disabled. Layer 35 has five residual sparse rows after the layer 31
trial, and its stock contradiction and independent reference are
certified on matched operands. The first measured focal-tail
difference is now layer 36 GDN. Greedy output matches, while all
24 later-peer verifier fingerprints still differ on matching
histories.

The [layer 35 and 39 paired continuation](../../benchmarks/results/20261207-ie-025/qsa-layer35-39-joint-reference-holdout.json)
clears the five layer 35 sparse rows and then the two layer 39
sparse rows. The layer 35 candidate already achieves matching
greedy output and all 24 later-peer verifier fingerprints on the
same histories. Adding independently sealed layer 39 Q/K preserves
both passes and makes all six captured late sparse spans exact on
both ranks. The swap control also passes all 24 comparisons. This
qualifies the fixed long-prefix placement witness under the declared
reference. Other histories, sampled output, non-PIECEWISE paths,
matched serving cost, and production adoption have separate gates.
