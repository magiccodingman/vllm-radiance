# HC-UP-PLACEMENT-001 · Stock HyperConnection up projection changes with packed placement

The Qwen4 layer-1 BF16 up projection (K256/N8192) returned different
words for identical activations and checkpoint weights on gfx1201. The
M1737 and M1738 owner spans share 1,735 bit-identical rows per rank. Seven
of those rows contain 11 disputed words on each rank. Two other aligned
rows have changed input bytes and are outside the contradiction. Direct
BF16 rounding agrees with the M1737 stock output on nine disputed words
and with M1738 on two. The current pinned image replayed the frozen
aligned stock words and disputed coordinates on both physical R9700s.
The numerical disagreement is established without assigning a specific
kernel or reduction order.

Start with the [historical stock receipt](../../benchmarks/results/20261207-ie-025/hc-up-stock-contradiction.json)
and the [current-stack replay](../../benchmarks/results/20261207-ie-025/hc-up-current-stock-contradiction.json).
Use the sealed inputs, weights and original owner spans. Apply the
independent interval and exact rational check to equal-input rows and
keep stock outputs from both placements. The previously investigated
layer-0 experimental invariant gate is a distinct control. Its
numerical contract remains recorded in the
[paired gate receipt](../../benchmarks/results/20261207-ie-025/a02-mhm-live-hc-up.json).

The [fused integer screen](../../benchmarks/results/20261207-ie-025/hc-up-fused-exact.json)
matched independently rounded results and full row reversal for both
entire packed inputs, retained ranks and devices. Its isolated cost
exceeded stock by about 433–514×. Use the
[replay program](../../benchmarks/conformance/native/stock_order/mhm_exact_hc_up.py)
with the pinned MHM overlay as an offline comparator. Cover additional
checkpoint weights and peers, graph replay, and live downstream
effects before proposing any runtime replacement. No held-out family,
serving qualification, or change to the historical gate follows from
the current screen.

The [fused-stage profile](../../benchmarks/results/20261207-ie-025/hc-up-fused-stage-profile.json)
retained exact output under instrumentation. Across sixteen sampled
full tiles, the fused product and FP64 center accounted for a median
52% of the instrumented tile time. Median stage times were 203 µs for
the fused center, 81 µs for compacted fallback, 45 µs for the interval,
44 µs for the error bound and 15 µs for input preparation. These are
per-stage medians from isolated tile samples. Prioritize the fused
center and validate against held-out weights before growing the
live intervention scope.

The [retained peer variation](../../benchmarks/results/20261207-ie-025/hc-up-fused-peer-holdout.json)
also passed frozen stock, exact rounding, packed reversal and standalone
M8 graph checks on both devices. It changes only two or three input rows
per packed arm and reuses the same checkpoint weights and request case.
A different checkpoint weight or layer remains necessary for any
operation-family claim.

The [checkpoint-weight holdout](../../benchmarks/results/20261207-ie-025/hc-up-fused-weight-holdout.json)
paired a distinct layer-4 attention HC-up weight with the retained
layer-1 operands. Exact rounding, full reversal and independent M8 graph
controls passed on both devices. The original stock fidelity controls
still used the captured weight. Exact fallback rose from 1.63% to 3.12%,
with isolated candidate time rising to 10.56–10.71 ms. This expands
weight coverage for the descriptor. Live layer-4 activations, downstream
effects and serving remain open.

At the full captured M1737/M1738 sizes, the [standalone N64 graph replay](../../benchmarks/results/20261207-ie-025/hc-up-fused-packed-graph.json)
preserved the original, reversed and restored outputs for both weight
panels and devices. The diagnostic PyTorch allocator peaked at about
218 MiB allocated and at most 264 MiB reserved. The graph included
operand and output recording and ran outside the serving engine. Live
serving integration, downstream effects and graph latency remain open.

The [native gate-mix sensitivity screen](../../benchmarks/results/20261207-ie-025/hc-up-gate-mix-sensitivity.json)
isolated the next operation using authenticated stock gates and a fixed
synthetic normalized input per seed. One or two output words still
differed between stock placements in every seed, with maximum absolute
difference up to 0.001953125. The two placements with independently
certified gates produced identical mixed outputs. This establishes that
the native gate mix can transmit the difference. Live normalized inputs,
recurrent state, logits and request effects remain unmeasured.

The [native activation capture](../../benchmarks/results/20261207-ie-025/hc-up-native-capture.json)
reproduced the frozen low-rank inputs and gates bit-for-bit. Among 1,735
aligned rows with both equal low-rank inputs and equal native normalized
inputs, those seven disputed gate rows produced three differing native
mix output words on three rows per rank. The four replayed request pairs
preserved historical generated IDs, returned logprobs and cached-token
counts under the observation hook. This capture measures propagation
under stock. A canonical intervention with downstream state capture
remains a separate experiment.

The [isolated M1737 live intervention](../../benchmarks/results/20261207-ie-025/hc-up-causal-m1737.json)
changed only the seven certified gate rows on each rank. The following
M1738 chunk ran stock. The layer-0 mix, MLP input and MLP output
fingerprints changed on both ranks. One of the two affected requests
changed its first generated token, and the other matched the historical
response. All three nonintervention pairs matched generation, returned
logprobs and cache counts. Among first-step tokens returned in both
top-logprob lists, the largest absolute logprob change was about 1.268.
The result establishes downstream sensitivity on a historical witness.
Full logits, recurrent state and independent live holdouts remain open.

The [complementary M1738 intervention](../../benchmarks/results/20261207-ie-025/hc-up-causal-m1738.json)
kept M1737 stock and changed only the seven certified rows at M1738.
The other request in the same pair first differed at generated token 4
and stopped there, while stock ran to its 12-token limit. Its peer and
all three nonintervention pairs matched historical output, returned
logprobs and cache counts. Same-history returned alternatives differed
by up to 1.484 logprob units. The two isolated interventions show that
both placements can causally change output after canonical substitution.
They provide no basis to treat this candidate as stock-preserving.

The [M1737 full-logit comparison](../../benchmarks/results/20261207-ie-025/hc-up-full-logits-m1737.json)
verified that the observer preserved the prior intervention responses.
At identical prompt history, 247,204 of 248,320 scores changed for the
affected request. The maximum absolute difference was 3.719, RMS was
0.774, and stock-to-candidate KL was 0.514 nats. The stock winner led by
1.375 logits, and the new winner led by 0.875. The observed token flip
therefore occurred with clear margins in both score vectors. All four
captured positions for the unaffected peer were bit-identical. Later
positions for the affected request had diverging token histories.

The [M1738 full-logit comparison](../../benchmarks/results/20261207-ie-025/hc-up-full-logits-m1738.json)
found full-vocabulary changes on the affected request at all four
same-history positions. The maxima ranged from 3.246 to 4.715 logits.
The winner first changed at token 4. Stock had a tie at that position,
and the new winner led by 0.875 logits. The peer's four score vectors
were bit-identical. Before either intervention, both ranks matched the
stock layer-4 primer checkpoint, convolution and recurrent fingerprints
after excluding physical slot numbers. Post-intervention recurrent
states and routing remain to be localized.

With the [layer-4 state observer](../../benchmarks/results/20261207-ie-025/hc-up-recurrent-m1737.json),
the M1737 intervention changed every monitored GDN input fingerprint,
the core output, and both recurrent and convolution writes on both
ranks. The following M1738 prefill's observed state fingerprints and
both owned layer-0 router score blocks matched stock. All eight
full-vocabulary vectors matched the earlier candidate capture. The
state changes are downstream of the intervention. Their contribution
to the token flip requires a separate causal state experiment.

The [M1738 state replay](../../benchmarks/results/20261207-ie-025/hc-up-recurrent-m1738.json)
showed the complementary layer-4 recurrent change on both ranks. The
earlier M1737 writes and both layer-0 router score blocks matched stock.
Convolution for M1738 remains unbound because a decode peer shared the
call. All eight full-vocabulary vectors matched the earlier intervention
capture. These two interventions establish owner-scoped state and logits
sensitivity for the historical model. Keep the canonical path available
for offline and bounded diagnostics. The stock-preserving serving
contract failed on both arms.

The [shared state-producer audit](../../benchmarks/conformance/src/qwen_r9700_lab/state_producer_trace.py)
requires a declared tensor set and matching descriptors before comparing
sealed digests. The HC-up assessor uses that contract for both
interventions. Reanalysis of the retained receipts reproduced the
original results byte-for-byte. CPU regressions cover missing fields,
mismatched shapes or dtypes, and invalid digests.

The [target-fidelity audit](../../benchmarks/results/20261207-ie-025/hc-up-target-fidelity.json)
classifies both canonical interventions as non-preserving from matched
full-logit observations. The M1737 audit carries three history-diverged
positions explicitly. Missing or unmatched evidence cannot yield a
passing result, while an observed mismatch is sufficient to disprove
preservation within its scope.

## Mixed-prefill DFlash2 witness

The [IE-026 attention-mix trace](../../benchmarks/results/20261208-ie-026/a12-attention-mix-history.json)
observed layer-zero attention at M2164 solo and M2168/M2292 with an
active peer. Both ranks had byte-identical causal histories at layer
entry, normalized HC input, HC-down output, and SiLU output through
position 2048. The first changed 64-row block at HC-up was [64,128)
for M2168 and [0,64) for M2292. Both geometries had the same first
changed block at the GDN input. The instrumented wire matched the
earlier capture exactly, including the solo-versus-mixed logprob
differences. Generated tokens matched for these short responses.

This extends the observed failure family to a different layer, geometry
and serving workload. The next discriminator is checkpoint-backed
isolated replay of the affected stock words at the observed full
geometries, with identical focal operands and the actual packed peer
layout. Separately measure downstream effects before considering an
experimental reference. The first differing kernel and accumulation
order remain unverified for this witness.

The [isolated checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-replay.json)
recovered every frozen BF16 word over the first 128 focal rows in all
six packed executions on each device. Identical focal inputs produced
2 disputed words at M2168 and 93 at M2292. The shared integer-product
oracle rounded directly to BF16. At M2168 both differences favored
mixed. At M2292 it agreed with mixed on 70, solo on 22, and neither
on one, repeated on both ranks. Neither stock geometry is a defensible
canonical reference. This narrows future exact intervention work to the
existing HC-up contract, while leaving downstream parity and cost open.

The [guarded M2292 intervention](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-causal.json)
replaced the 23 noncanonical mixed words among the disputed coordinates
in focal rows 0–127, twice on both ranks. The complete measured
attention-input history, sampled downstream boundaries, tokens and
returned scores all stayed exact against the matching stock runs.
The frozen solo and M2168 controls also stayed exact. This negative
result limits causal attribution to the observed output differences.
It leaves other focal rows, full logits, and independently differing
later operations untested.

The [full causal-span stock replay](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-full-history.json)
then recovered each live HC-up block fingerprint through position 2048
at the original packed geometries. Relative to solo, M2168 has 54
disputed words across 16 blocks and M2292 has 1,424 across 32 blocks.
Every block with a live layer-zero attention-input difference also has
an HC-up difference. This makes a full-span, descriptor-scoped
intervention a stronger discriminator than repeating the first-128-row
case. Preserve both stock receipts and compare full downstream values
at matched reference inputs before attributing all remaining drift to
HC-up.

A [sealed full-span substitution](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-full-causal.json)
used the exact BF16 oracle on the union of 1,424 disputed coordinates.
The M2292 repetitions on both ranks reached the same canonical gate
digest as canonical solo. All measured layer-zero attention-input
blocks through position 2048 became exact. At position 2048 the first
remaining sampled difference moved to layer 1 attention input. Later
positions still showed layer-zero or layer-one differences, and returned
focal logprobs remained different. Both matched peer responses remained
exact against stock. The scheduler did not reproduce the M2168 arm.
The complete geometry gate stopped, leaving the observed M2292 result
as bounded causal evidence. Remaining investigation should cover the
focal tail through position 2163 before attributing later differences
to a new operation family.

The [complete prompt pair](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-prompt-causal.json)
used a [sealed 2,164-position plan](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-prompt-plan.json).
Ninety additional disputed words were in the tail beyond the earlier
span. The matched M2292 arms again converged to the canonical gate and
matched layer-zero GDN input over the entire prompt. All sampled
layer-zero differences cleared on both devices. At position 2048 the
first remaining difference was layer 1 attention input. At the other
five sampled positions it was layer 1 attention output. Both focal
outputs retained their token IDs, while 29 selected scores still
differed versus canonical solo. The maximum observed difference was
0.0009542. Peer responses remained exact to stock. This isolates
residual layer 1 behavior within the matched pair. M2168 remains
absent and the strict full-panel gate still stops. Layer 1 materializes
the pending residual, applies PLE, and then mixes the attention input,
so those are distinct boundaries for the next passive observer.

The [layer-one bridge trace](../../benchmarks/results/20261208-ie-026/a12-layer1-ple-bridge.json)
preserved the exact matched canonical responses and sampled
fingerprints. In both M2292 repetitions and ranks, the separate layer-one
entry tensor and pending injection matched canonical solo throughout
the prompt. The pending layer-zero MLP output differed in all 34
64-row blocks, beginning at [0,64). These producer differences predate
residual combination and PLE. The earlier sampled layer-zero parity
through six positions remains valid and did not cover the full MLP
output history. Use complete layer-zero GDN and MLP producer history
before attributing a fresh defect to PLE or to layer-one arithmetic.

The [layer-zero producer trace](../../benchmarks/results/20261208-ie-026/a12-layer0-producer-history.json)
returned exact full-span GDN input, QKVZ, BA, convolution, recurrent
core, gate, normalization and outer attention-output fingerprints in
the matched canonical pair. MLP residual and injection were exact.
The earliest measured difference was the MLP input after
HyperConnection combine-and-mix, in 33 of 34 blocks. The resulting MLP
output differed in all 34. This places the first remaining producer
difference before expert execution for the measured pair. A scheduled
M2168 request stayed on stock and was excluded from this diagnostic.

The [native MLP mix trace](../../benchmarks/results/20261208-ie-026/a12-layer0-mlp-mix.json)
identified a second layer-zero HC-up site under the retained
attention-mix substitution. The native decomposed route returned exact
combined, normalized, down-projection and SiLU histories for the full
prompt. The MLP up projection diverged in all 34 blocks and the
following gate mix in 33. The matched group and solo wire evidence
stayed exact against the prior run. Extend the same checkpoint-backed
HC-up replay and independent arithmetic reference to the MLP weight,
then test both interventions together. This result favors a shared
operation-family policy and leaves integrated correctness open.

The [MLP checkpoint plan](../../benchmarks/results/20261208-ie-026/a12-layer0-mlp-hcup-plan.json)
reproduced each frozen MLP gate block over the complete focal prompt.
Its independent exact oracle identified 1,461 disputed coordinates.
The plan changes 765 stock words at M2164 and 763 at M2292 to reach
one gate digest on both ranks. The attention and MLP plans have
different checkpoint weights, despite sharing the BF16 K256/N8192
descriptor. The joint diagnostic hashes the actual MLP weight before
admission and uses the same stock-operand, per-word readback, and
canonical-output checks at both sites.

The [joint attention and MLP substitution](../../benchmarks/results/20261208-ie-026/a12-layer0-joint-hcup.json)
restored exact layer-zero MLP inputs across all 2,164 focal tokens in
both matched M2292 repetitions on both ranks. The MLP output still
differed in all 34 history blocks, and the joint mixed arm differed from
joint solo on all 32 selected logprobs (maximum absolute delta
0.001274). Greedy generated tokens matched and peer wires stayed exact
against the attention-only control. Treat the two HC-up sites as
established contributors to upstream input drift. The remaining MoE
output calls for an independent router, shared and routed expert
diagnostic under the exact joint input.

The [joint PLE K/V correction](../../benchmarks/results/20261208-ie-026/a12-layer1-ple-joint.json)
cleared the PLE contribution at layer 1 for both matched M2292
repetitions. The input to PLE, canonical K/V, gate, convolution input
and post-PLE residual agree over the full focal prompt. The first
remaining new boundary is the **layer-1 attention input** after
HyperConnection mix, which differs throughout the full span even
when the six sampled positions match there. The attention output
differs at those six positions. A source-checked probe extends the
existing normalization/down/SiLU/up witness to this site, with all
layer-zero interventions retained. The full prompt evidence is more
specific than the sampled boundary and should guide the next test.

The [layer-one attention HC trace](../../benchmarks/results/20261208-ie-026/a12-layer1-attention-hc-mix.json)
preserved the matched post-PLE wires and bridge fingerprints. At both
ranks and both M2292 repetitions, normalization, down projection, and
SiLU matched the M2164 solo input history through the complete prompt.
HC-up output differed in all 34 blocks. This is an independent
K256/N8192 checkpoint-weight site under the accumulated corrections and
a second live attention HC-up occurrence. It uses the same bounded
capture and replay machinery as the layer-zero attention and MLP
sites. The full geometry and concurrent serving gates still require
their own evidence.

The [layer-one checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer1-attention-hc-plan.json)
reproduced all frozen output blocks and independently rounded 1,466
disputed words for each rank at the distinct layer-one attention
weight. Live capture and isolated replay ran sequentially in one
guarded lease: the model worker stopped and both GPUs were verified
idle before the replay container launched. The prior endpoint was
restored once after the complete receipt. The two-geometry plan
changes 766 solo and 751 mixed words to reach one canonical digest.
The strict outer gate still lacks its M2168 observation.

The [third live HC-up substitution](../../benchmarks/results/20261208-ie-026/a12-layer1-attention-hc-joint.json)
restored exact layer-one attention input, output and all observed GDN
producer stages over the full 2,164-position prompt in both matched
M2292 repetitions and ranks. The largest difference in returned focal
logprobs was 0.0001861 versus 0.0014053 before this substitution.
All 32 selected scores still differed. Greedy tokens and peer responses
held. The earliest remaining sampled difference at token 2048 was the
layer-one MLP input. Later sampled positions first differed at layer-two
attention output, whose causal input history must be compared before
attribution. The next passive MLP probe also gathers the full downstream
layer-two attention boundaries, without rerouting the native model.

The layer-one MLP probe found the same first difference at a fourth
checkpoint-weight site. In both matched M2292 runs and on both TP ranks,
the combined input, normalized input, down projection and SiLU matched
the M2164 solo controls. The up projection differed in all 34 focal
history blocks. The layer-one MLP input and output and the layer-two
attention input and output also differed across all 34 blocks. The
layer-two entry residual stayed exact. This establishes an upstream
difference that must be cleared before attributing the layer-two
attention delta to a separate defect.

The [fourth live HC-up substitution](../../benchmarks/results/20261208-ie-026/a12-layer1-mlp-hc-joint.json)
restored the layer-one MLP input to bitwise parity across all 2,164
positions on both ranks and both matched M2292 runs. The MLP output
still differs in 33 of 34 blocks, and the layer-two attention input
and output still differ in all 34. Greedy response and peer wire
comparisons held, but all 32 focal selected logprobs differed, with
maximum absolute delta 0.0009377. This is larger than 0.0001861 before
the fourth substitution. Exact local restoration is insufficient for
serving parity. The next discriminator is the layer-one MoE router,
shared expert and routed expert under the now-exact MLP input.

The strict whole-geometry check rejected the first nominal group because
its observed geometry was M2164 instead of M2168. The linked receipt
was recovered offline from the two predeclared matched M2292 repetitions
and the three solo controls. It leaves the whole-geometry gate open.

The [layer-one MoE branch trace](../../benchmarks/results/20261208-ie-026/a12-layer1-moe-branches.json)
preserved the frozen matched response and decoder fingerprints. Both
ranks and both M2292 repetitions showed router changes in 22 blocks and
shared-expert down-projection changes in all 34. The shared gate/up
projection and scalar gate matched. The integrated experts output
differed in 33 blocks. Router score drift alone does not establish a
change in selected experts. The shared-down path is a distinct witness
because its preceding shared gate/up output matched. Packed input
custody and checkpoint replay are needed to attribute either difference
to a specific projection implementation.

The [layer-one MoE joint intervention](../../benchmarks/results/20261208-ie-026/a12-layer1-moe-joint.json)
restored exact layer-one MLP output. The [passive layers two and three
trace](../../benchmarks/results/20261208-ie-026/a12-attention-family.json)
preserved both matched wires and decoder receipts and found a fifth
HC-up witness. At layer two the pending output and injection, combined
and normalized streams, down projection, and SiLU inputs match over the
complete history. The up projection changes in 34 of 34 blocks, and
its mixed output changes in 32. Layer three differs at entry, so this
trace cannot assign a separate layer-three mechanism. Layer two uses
the native pending-combine route. That extends the shared HC-up
evidence beyond the earlier separate attention mix and MLP call sites.
Preserve that distinction in any family qualification.

The [layer-two combine intervention](../../benchmarks/results/20261208-ie-026/a12-layer2-attention-hc-joint.json)
made the combined output and attention input exact in every focal block
on both ranks in the two matched M2292 batches. The attention output
still differed in all 34 blocks. This establishes a downstream
difference despite the exact attention input, while layer three still
receives different inputs. Greedy response and peer wire comparisons
held. Thirty selected focal logprobs differed, with maximum absolute
delta 0.0007607. The retained exact plans are diagnostic substitutions.
The separate installed batch-invariant projection screen uses authentic
layer-one MLP and layer-two attention weights and operands to test
whether a whole-operation implementation can replace per-witness
substitution under a separately evaluated numerical contract.

The [installed batch-invariant GEMM screen](../../benchmarks/results/20261208-ie-026/a12-hcup-installed-invariant-screen.json)
reproduced the frozen stock projections first, then checked the
installed persistent GEMM on the same checkpoint weights and packed
operands. It was repeatable across M2164/M2292 and packed-row reversal.
The direct-rounding checks still failed at 845 of 1,499 disputed
coordinates on the layer-one MLP and 733 of 1,269 at the layer-two
attention combine, on both ranks and geometries. The 64 fixed held-out
coordinates per site matched. This demonstrates why an invariance-only
check cannot qualify an implementation under the direct-rounded BF16
contract. The screen skipped timing after the numerical gate failed.

The [layer-two MLP trace](../../benchmarks/results/20261208-ie-026/a12-layer2-mlp-family.json)
is a sixth distinct checkpoint site after the certified layer-two GDN
repair. The full attention output, combined input, normalized operands,
down projection and SiLU were exact on both ranks and both matched
mixed runs. Up projection differed in all 34 blocks and the resulting
MoE input in 31. The expert outputs therefore cannot independently
locate a new MoE fault. The [sealed checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer2-mlp-hc-plan.json)
reproduces stock and adjudicates 969 disputed coordinates per rank,
changing 478 solo and 509 mixed values to a single digest. That receipt
certifies the two sealed geometries. The broader geometry gate and
portable serving implementation remain separate.

The [sixth live substitution](../../benchmarks/results/20261208-ie-026/a12-layer2-mlp-hc-joint.json)
made the layer-two MoE input exact in all 34 history blocks. Router
outputs still differed in 15 blocks and shared-down outputs differed
in all 34, while the shared gate/up projection and scalar gate matched.
Both ranks and mixed repeats agree. This reproduces the router and
shared-down failure family under a second distinct checkpoint site.
It does not determine whether routed expert IDs or mixing weights
changed, and the whole-geometry assessor still lacks its required
M2168 witness.


The [layer-two MoE readback](../../benchmarks/results/20261208-ie-026/a12-layer2-moe-joint.json)
verified the sealed router and shared-down substitutions. Both valid M2292
repeats matched the solo layer-two MLP output on both ranks. Layer-three
attention HC up was the first unequal stage in the local attention trace,
with 34 differing history blocks. Focal tokens, text and finish reason
matched. The selected logprobs differed at 29 positions with a maximum
absolute difference of 0.00118018.

The full gate failed with four M2164 and two M2292 sweeps on each rank.
The first submitted grouped wave ran the focal prefill separately from
its peer. The scoped readback retains the two actual mixed repeats.
Require observed batch geometry before counting a submitted grouped wave.
The original experimental endpoint was restored and the lease released.

### Recurrence on the layer-four MLP

On the AMD Qwen4 checkpoint at M2164/M2292, stock replay reproduced
1,255 disputed BF16 words across an identical focal input on each TP2
rank. The scoped live substitution then made the downstream layer-four
MLP input exact in both observed mixed waves. The MLP output still
differed in 33 of 34 blocks and all 32 selected focal log probabilities
differed. See the [isolated replay](../../benchmarks/results/20261208-ie-026/a12-layer4-mlp-hc-full-reference.json)
and [live readback](../../benchmarks/results/20261208-ie-026/a12-layer4-mlp-hc-joint.json).

For a new site, first compare the normalized and post-SiLU focal
operands and verify the actual grouped geometry on both ranks.
The [geometry-aware assessor](../../benchmarks/results/20261208-ie-026/assess_qwen4_prefill_boundary.py)
accepts a required mixed width and reports chronological sweep indices.
It distinguishes separately scheduled requests from actual mixed waves.
A changed expert output under identical MLP inputs warrants separate
router, selected-expert, shared-expert and reduction checks.

### Dense projection shadow at layer-two attention

The [passive live shadow](../../benchmarks/results/20261208-ie-026/a12-layer2-attention-hc-shadow.json)
produced the same digest for all 2,164 focal rows in packed and
focal-only execution. Three solo and two mixed observations per rank
agreed across the two GPUs. The third grouped request executed at M2168
and bypassed the shadow. All six complete wire objects and all 3,360
rank-local decoder boundary records matched the frozen no-shadow control.

The dense candidate differed from the historical sparse intervention.
A separate [integer-dot audit](../../benchmarks/results/20261208-ie-026/a12-hcup-stock-consensus-witness.json)
proved that the sparse intervention retains some incorrectly rounded
words on which stock agrees. The shadow receipt contains hashes only.
Read the candidate words at the independently evaluated coordinates
to attribute that difference. The diagnostic computes both routes
and leaves native output in place. Deployment and throughput gates
remain open.
