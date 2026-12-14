# MOE-SHARED-PLACEMENT-001 · Layer-zero shared expert output depends on owner placement

On gfx1201 with the AMD Quark MXFP4 Qwen4 checkpoint, two 128-token
owner spans were admitted together in either order in eager TP1. The
256-row layer-0 MLP receives identical BF16 inputs per owner after
restoring the order. The runner produced identical router logits and
routed expert outputs. Both shared expert output spans differed. The
router used the monolithic Quark method, so the diagnostic did not
independently observe internal top-k. Both frozen layer-19 projection
and full head/logit receipts held with tracing enabled.
[First boundary](../../benchmarks/results/20261207-ie-025/qsa-pair-first-producer.json)
· [Internal MoE trace](../../benchmarks/results/20261207-ie-025/qsa-pair-layer0-moe.json)

This identifies the shared expert as the first measured unequal MoE
branch for this witness. The specific gate/up, activation, down projection,
or shared gate mechanism remains open. Start from the earlier
[rank-local shared verifier panel](../../benchmarks/results/20261207-ie-025/moe-shared-verifier-graph.json)
and reuse its one-row and independent numerical references only when the
descriptor and weights match. This witness uses full-width TP1 and a
packed M256 call. The smaller TP2 gate/up results do not cover it.

The [internal shared expert panel](../../benchmarks/results/20261207-ie-025/qsa-pair-layer0-shared.json)
reproduced all raw controls. Gate/up and SiLU outputs matched for both
owners. On equal BF16 activations, the 2048-by-512 down projection differed
in 67 focal and 99 peer output words across admission orders. The separate
2048-input scalar shared gate differed in one peer word and none for the
focal request. The gated output differed for both owners. The independent
FP64 interval and rational adjudicator quantified each stock arm against
the matching checkpoint weight. A down-only repair still needs to hold the
separate shared gate fixed or explicitly measure its contribution.

The [exact route screen](../../benchmarks/results/20261207-ie-025/shared-expert-exact-route-screen.json)
reproduced both packed stock arms on both R9700s. For the down projection,
the upstream batch-invariant path removed all placement differences but
missed 165 independent reference words in each order. Direct FP64 matched
the independent reference and graph controls, at about 0.85–0.89 ms
versus about 0.04 ms stock. For the scalar gate, directly rounding a
dedicated FP64 reduction retained exact bits and graph controls at
0.018–0.022 ms versus 0.040–0.043 ms stock. These are isolated operations.
Keep the scalar route as a candidate for a gate-only causal serving
experiment and preserve the full-width down problem separately.

The [K512 selective screen](../../benchmarks/results/20261207-ie-025/shared-down-selective-screen.json)
matched all independent words and graph controls on both devices at
partition widths 16, 64 and 128. Width 16 took 1.24–1.26 ms, slower than
the matched direct FP64 path at 0.85–0.91 ms. Wider partitions regressed
further. For a bounded causal experiment, use the faster direct FP64
operation as a diagnostic and retain the selective paths as controls.

The [combined causal intervention](../../benchmarks/results/20261207-ie-025/shared-layer0-combined-causal.json)
certified and replaced both layer-0 operations in both live owner orders.
The earliest unequal observed stage moved from layer-0 MLP output to
layer-1 MLP output for both requests. The downstream raw rows still
differed across orders. Focal greedy tokens were stable and the peer
still changed tokens. This confirms that the measured layer-0
operations contributed to the first divergence without establishing a
complete model repair. The next useful discriminator is a matched
shared-expert descriptor check at layer 1, followed by independently
held-out sites before broadening dispatch.

The [held-out layer-family trace](../../benchmarks/results/20261207-ie-025/shared-family-layer1-heldout.json)
held the sealed layer-0 intervention fixed and reproduced its downstream
controls. Layer 1 has independent checkpoint weights. Both owned inputs,
router logits, routed output, gate/up, activation, and scalar gate matched
across orders. The first unequal operation was the shared down projection
for both owners. Layer 5 has the same observed descriptor but already
receives different inputs, so its live outputs cannot classify placement
sensitivity. Its captured operands permit a same-input offline repacking
control without extending the live intervention.

The [held-out repacking replay](../../benchmarks/results/20261207-ie-025/shared-family-heldout-repacked.json)
reproduced each frozen stock output on both R9700s, then swapped the two
128-row blocks within each authenticated input. This isolates placement
from the different input values already present at layer 5. Stock down
projection changed across placements at both held-out layers. The direct
FP64 control matched the independent BF16 reference in all eight cells
and passed changed/restored graph inputs. This extends the measured
descriptor family to layers 0, 1 and 5. The direct FP64 route remains a
diagnostic because of its measured operation cost and the untested
integrated cost and TP2 behavior.

A [matched MHM screen](../../benchmarks/results/20261207-ie-025/shared-family-mhm-repacked.json)
tested dual WMMA and group-two as independent alternatives. Both preserved
the row permutation and graph replay on all eight held-out cells. Dual
WMMA differed from the certified reference by 64–105 words per cell.
Group-two differed by 46–76 words per cell. Both are useful fast
comparators and fail the canonical reference at this descriptor.

Use `assess_projection_placement.py BASELINE TRIAL --require-exact CANDIDATE`
to reject a candidate if any held-out cell fails custody, placement,
reference fidelity, one-row agreement, or changed/restored graph replay.
The retained [verdict](../../benchmarks/results/20261207-ie-025/shared-family-mhm-verdict.json)
exercises the failure case in which placement and graph checks both pass.

The [layer-1 causal intervention](../../benchmarks/results/20261207-ie-025/shared-layer1-combined-causal.json)
kept both layer-0 contracts fixed and added only the certified layer-1
down output in each M256 owner order. All six interventions matched
their input, stock, weight and canonical output seals. The first
observed difference moved to layer-2 MLP output for both owners. Their
greedy token IDs and text now matched across orders, while all eight
emitted positions still had unequal full raw head and logit rows.
This strengthens the case for an operation-family diagnostic and
leaves the downstream correctness gate open.

The [layer-2 census](../../benchmarks/results/20261207-ie-025/shared-layer2-census.json)
reproduced the previous raw and wire output for each owner order. Layer 2
had exact per-owner input, router logits, routed output, gate/up, SiLU
activation and scalar gate. The first unequal shared operation was the
down projection for both owners. This is the third live occurrence of the
same observed boundary. Layers 3 and 5 already received unequal inputs.
Their sealed activation and stock tensors support same-input repacking
without treating those live comparisons as placement witnesses.

The [same-input replay of layers 2, 3 and 5](../../benchmarks/results/20261207-ie-025/shared-layer2-census-repacked.json)
reproduced all sealed stock outputs on both devices before repacking each
input. Stock changed 93–117 words per case after restoring owner order.
The independent BF16 reference matched the direct FP64 output on all 12
cases, including changed and restored graph controls. Layers 3 and 5
therefore have independent offline placement witnesses even though their
live inputs differ. This supports a shared descriptor investigation
across the observed sites and does not certify other geometries or
tensor-parallel placements.

A [bounded checkpoint-header census](../../benchmarks/results/20261207-ie-025/shared-down-checkpoint-descriptors.json)
found the BF16 2048-by-512 shared-down weight at all 40 layers for the
tested checkpoint index. This is an inventory of compatible weight
shapes. The observed M256 TP1 arithmetic witnesses cover layers 0, 1,
2, 3 and 5. Dispatch, input layout and correctness still require runtime
evidence before a wider intervention.

The [descriptor-scoped family intervention](../../benchmarks/results/20261207-ie-025/shared-down-family-causal.json)
reused both sealed layer-0 operations and the sealed layer-1 down
operation. Layers 2, 3 and 5 each required an allowlisted checkpoint
weight and an independent CPU rounding certificate for the live inputs.
All six new site/order checks passed. The first observed unequal row
moved from layer-2 MLP output to layer-4 MLP output. Both owners still
differed in all eight emitted raw head and logit rows, and the peer
changed its third greedy token. The result establishes joint causality
for the scoped family intervention while leaving full parity open.

The [checkpoint-wide operator screen](../../benchmarks/results/20261207-ie-025/shared-down-checkpoint-family.json)
transferred one sealed layer-2 activation panel to all 40 shared-down
weights. The layer-2 stock output matched the live capture exactly.
Every weight reproduced 63–109 placement-dependent stock words on
each R9700 with identical inputs. Direct FP64 matched the independent
CPU reference in all 80 weight/device cells. Graph controls also passed
at layers 4, 12, 24 and 39 on both GPUs. This establishes a checkpoint-wide
operator witness for M256 TP1. Live inputs elsewhere, wider geometries
and end-to-end parity still require their own checks.

The [checkpoint-wide causal replay](../../benchmarks/results/20261207-ie-025/shared-down-checkpoint-causal.json)
retained stock QSA and held both original layer-0 operations fixed.
The staged QSA overlay only captured the layer-19 projection, and no
canonical substitution journal was present. It exercised every shared-down site in both TP1 M256 owner orders.
Each of the 76 new layer/order interventions matched an independent CPU
certificate on the actual live inputs and an allowlisted checkpoint
weight. There was no remaining observed layer-boundary difference.
Both owners matched in all eight emitted raw head and logit rows, greedy
tokens, text, exposed logprobs, finish reason and usage. This establishes
causal sufficiency for the combined intervention on this pair. Exact
serving performance, separate held-out requests and other runtime modes
remain open.

The [fresh paired transfer](../../benchmarks/results/20261207-ie-025/shared-down-fresh-pair.json)
used two independent tokenized C# and SQL prompts with matched stock
and diagnostic runs. Stock first differed at layer 0 MLP output for
both requests. With 41 independently certified replacements in each
order, the C# request matched across orders in all measured raw and wire
fields. The SQL request's first unequal boundary moved to layer 18 MLP
output, and its raw rows and third generated token still differed.
Both lanes retained stock QSA. The earlier frozen pair remains a clean
causal witness, and this transfer establishes an independent limit.

The [layer-18 residual trace](../../benchmarks/results/20261207-ie-025/shared-down-fresh-layer18-gate.json)
reproduced the fresh diagnostic responses and every same-order raw
fingerprint. Inputs, router logits, routed output, and shared gate/up
activations matched across orders. The already-corrected down projection
had differing stock intermediates. The remaining unequal peer word was
in the separate scalar gate on identical BF16 inputs. The independent
CPU interval certified all 256 outputs. Stock focal-last missed one
peer word, while focal-first matched all words. The next causal control
can replace only that layer's scalar gate while holding the original
down and layer-zero scalar contracts fixed.

The [sealed layer-18 intervention](../../benchmarks/results/20261207-ie-025/shared-down-fresh-layer18-causal.json)
matched the certified scalar reference in both orders. All 41 existing
operations per order passed their live certificates with stock QSA.
The focal-first no-op reproduced both prior outputs and raw streams.
In focal-last, only the SQL request changed. It now reproduced all eight
emitted raw head and logit rows and all measured wire fields from the
opposite order. There was no remaining observed layer-boundary
difference for either request. This is causal sufficiency on the fresh
M256 pair, with TP2, graph serving and production cost still open.

The [checkpoint-wide scalar screen](../../benchmarks/results/20261207-ie-025/shared-scalar-checkpoint-family.json)
transferred the sealed layer-18 BF16 input to all 40 gate weights. It
reproduced both original layer-18 stock arms and found one
placement-dependent word each at layers 10 and 18 on both R9700s. The
dedicated scalar kernel matched the independent reference in all 80
cells and passed changed/restored graphs at four layers on each GPU.
This establishes an operator-family witness and leaves live coverage of
the other inputs and runtime geometries open.

The [TP2 shard arithmetic screen](../../benchmarks/results/20261207-ie-025/shared-down-tp2-shard-model.json)
tested K256 rank-local slices of four checkpoint weights with the
sealed full-width activation split along the same dimension. The AMD
model's shared down projection defers reduction until after its
replicated scalar gate. Both R9700s matched independent FP64 rounding
for every local shard before and after repacking, including the 16
local graph controls. A BF16 sum of the gated shard outputs preserved
the candidate reference while the modeled stock composition changed
16–21 words by site. This composition differs from the full-width TP1
reference in 253,174–270,510 words out of 524,288 per site. TP1 is
therefore an invalid substitute for the rank-local BF16 oracle.
The live runner can reduce the shared branch separately or combine it
with routed output first. This screen did not invoke either collective
path. A TP2 serving check needs the actual sharded activations, live
gated output, routing and observed reduction branch.

The [live RCCL shared-branch replay](../../benchmarks/results/20261207-ie-025/shared-down-tp2-live-collective.json)
evaluated both rank shards concurrently on the two R9700s. The live
reduction matched the independent rank-local BF16 composition and
the prior single-card modeled hashes at all four layers on both ranks.
Repacking reproduced the stock differences. The exact route passed
initial, changed and restored graph replays with the collective inside
the graph. This test uses standalone RCCL with P2P disabled. Live vLLM
serving still needs to demonstrate its actual fused routed/shared
reduction branch and full raw output behavior.

The initial diagnostic required a forced stop after producing both
receipts. A matched rerun released all four captured graphs on both
ranks, destroyed both process groups, and reproduced every numerical
fingerprint. The receipt retains the initial failure and the retry.

The [live vLLM TP2 trace](../../benchmarks/results/20261207-ie-025/shared-down-tp2-serving-trace.json)
used stock QSA and stock MoE in both observer-off and observer-on lanes.
Every emitted raw and wire control matched within each admission order.
At layer 18, vLLM added the local shared and routed contributions before
the final all-reduce. Both ranks' final outputs matched the independent
BF16 sum of the captured local combined operands. Against independently
rounded rank-local references, stock down differed in 42–48 words per
rank/order. The scalar gate matched all measured words. The paired
activation inputs already differed across orders at layer 18, so this
is live reduction and rounding evidence. A same-input placement claim
requires a repack replay and localization to an earlier matched producer.

The [live-input shard replay](../../benchmarks/results/20261207-ie-025/shared-down-tp2-serving-repacked.json)
reproduced each rank's frozen down and scalar-gate stock outputs with
its checkpoint shard. Swapping owners within each sealed rank input
changed 52–60 down words and zero scalar-gate words after restoring
order. Both exact implementations matched the independent reference
and all changed/restored graph controls on both R9700s. This removes
upstream activation drift from the local placement comparison. The
remaining serving question is the effect of substituting those
rank-local values before the observed routed/shared reduction.

The [sealed live TP2 intervention](../../benchmarks/results/20261207-ie-025/shared-down-tp2-serving-causal.json)
replaced only layer-18 shared-down on both ranks. Each replacement
matched the independent BF16 output hash. The same-order rank inputs,
stock projections, scalar gate and routed contributions stayed exact.
Both live final results matched the independent BF16 sum of the new
local combinations. The substitution changed raw output in both
orders, and the SQL response changed in one same-order comparison.
Cross-order raw parity remained absent for both requests. Layer 18
already receives unequal cross-order inputs, so resolving the remaining
drift requires identifying an earlier producer in the TP2 serving path.

The [rank-aware TP2 producer census](../../benchmarks/results/20261207-ie-025/shared-down-tp2-earliest-producer.json)
matched all raw and wire controls and traced 160 prefill boundaries
per rank. Both owners first differed at layer-0 MLP output on both
ranks. Within that layer, both owner spans had exact down inputs,
scalar gates and routed outputs. Stock shared-down differed on the
identical BF16 operands by 84 words on rank 0 and 70 on rank 1.
The independent checkpoint-shard references are sealed for a
layer-zero counterfactual through the existing live reduction.

The [sealed layer-zero TP2 counterfactual](../../benchmarks/results/20261207-ie-025/shared-down-tp2-layer0-causal.json)
matched all four independent shard/order references and held the
same-order routed and scalar terms fixed. Both final layer-zero
results matched the independent BF16 sum. The first observed mismatch
moved to layer 1 for both owners and both ranks. At layer 1, inputs,
scalar gates and routed outputs again matched, while stock shared-down
changed 64 words on rank 0 and 55 on rank 1. Those independent
rank-local references are now sealed. Raw serving rows still differ.
This supports an operation-family test across checkpoint shards before
widening the live intervention.

The [TP2 checkpoint-wide replay](../../benchmarks/results/20261207-ie-025/shared-down-tp2-checkpoint-family.json)
transferred each rank's sealed layer-1 inputs to its K256 shard at
each of the 40 layers. The layer-1 stock outputs and independent
reference hashes reproduced. Every shard showed repacking drift on
both R9700s, with 52–79 changed words for rank-0 weights and 40–85
for rank-1 weights. Direct FP64 matched all 160 independent cells and
all 16 sampled graph checks. This supports a bounded checkpoint-scoped
live intervention, with a fresh reference check for each actual
rank-local input and verification of the existing reduction.

The [full-family live TP2 replay](../../benchmarks/results/20261207-ie-025/shared-down-tp2-family-causal.json)
used the complete pinned shard allowlist, sealed layer-0 and layer-1
contracts, and independent rounding on the other live inputs. All 160
rank/layer/order receipts passed. Both owners matched across orders at
all 160 observed boundaries per rank and at all eight emitted raw head
and logit rows. Tokens, visible text, logprobs, finish reason and usage
also matched. QSA and scalar gates stayed stock. This result applies to
the tested eager TP2 pair. The exact reduction is a diagnostic and its
production cost and graph-serving behavior remain open.

### Qwen3.5 Quark portability screen

The [Qwen3.5 receipt](../../benchmarks/results/20261207-ie-025/shared-down-qwen35-portability.json)
extends the operation-level evidence to the pinned AMD Qwen3.5 checkpoint.
The diagnostic derives BF16 down-projection inputs with checkpoint gate/up
weights and a retained historical BF16 MoE input. It uses the full K512
matrix and both K256 slices at layers 0, 12 and 24 on each R9700. Stock
changed 46–88 BF16 words per cell when the same 256 rows exchanged
positions. The candidate matched the independently certified reference
across all 18 cells in both orders and passed changed-input and restored
graph replay. The scalar gate also matched its reference, with zero
stock placement differences in this panel.

Reproduce with `shared_cross_model_screen.py` under the sequential
single-device lease using the grouped layer-0 rank-0 capture and
`legacy-quark-layer0-reference.json` metadata retained in the receipt's
source revision. The projected inputs are derived and the rank slices
are executed independently. This is an isolated portability test.
The candidate was 9.3–18.9 times slower than stock for this operation.


### Captured TP2 serving

The [joint M256 captured replay](../../benchmarks/results/20261207-ie-025/shared-down-tp2-captured-prefill.json)
composes the Engram convolution boundary with the shared-down
correction on the pinned FP8 image. Both admission orders matched
every eager reference operand and output at all 40 layers per rank.
The raw head/logit and wire receipts matched across orders. This
qualification covers one shape and one pair. It uses the direct
FP64 route and keeps CPU reference checks outside captured replay.


The [Qwen3.5 decode-geometry extension](../../benchmarks/results/20261207-ie-025/shared-down-qwen35-decode-geometries.json)
also held four focal rows fixed while changing peer sets and moving
each focal row between first and last position. Stock matched the
independent reference for those rows at M1/M4 and differed at M8/M16.
Both exact routes matched all tested placements, and the M8/M16
graphs passed changed and restored replay. These are operation-level
controls on derived checkpoint-backed operands.

The [TP2 matched-history audit](../../benchmarks/results/20261207-ie-025/shared-down-tp2-family-target-fidelity.json)
replayed evidence from the intervention covering 40 certified
shared-down sites per rank. Both head streams and the emitted logits
differed at all 27 comparable positions. Five later rows were excluded
after their emitted histories diverged. The audit preserved the
previous operand, reduction and output assessments.

## Concurrent Qwen4 TP2 under exact joint HyperConnection input

The [joint-input branch trace](../../benchmarks/results/20261208-ie-026/a12-layer0-moe-branches.json)
preserved both matched M2292 responses and all matched decoder boundary
receipts. Compared with joint M2164 solo, both ranks saw router-logit
drift in 21 of 34 blocks, shared down-projection drift in 34, and
shared scalar-gate drift in two. The fused shared gate/up output was
exact throughout. Both shared and complete expert returns differed.
This shows a router discrepancy alongside the shared-path changes.
It does not establish the shared activation bytes, route choices,
routed-only result, or collective order. Verify those inputs and
checkpoint shards before interpreting a repair. The full geometry
gate still stops when M2168 does not schedule.

The [packed operand custody](../../benchmarks/results/20261208-ie-026/a12-layer0-moe-operands.json)
found exact full-span inputs to the router, shared down projection, and
shared scalar gate under the joint HC-up control. Router and scalar
weights are replicated, while the down projection carries distinct
TP input-column shards. The [isolated checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer0-moe-projection-replay.json)
authenticated the loaded weight bytes and reproduced every frozen
output block for all three sites, five matched samples, and both ranks.
Both installed high-level linear calls reproduced those bytes. This
localizes each observed discrepancy to an isolated BF16 projection.
It leaves actual device kernel identity, routing decisions, and
downstream collective parity open.

The [independent exact plans](../../benchmarks/results/20261208-ie-026/a12-layer0-moe-exact-plan.json)
cover 27 router words, two scalar-gate words, and 759/715 down-projection
words on ranks 0/1, respectively. Each plan unifies the disputed
outputs across both retained stock geometries under one exact BF16
rounding reference per rank and site. This independently demonstrates
which stock words disagree with the declared arithmetic. A subsequent
joint correction can test the effect on expert selection, routed
outputs and collective reduction. These are isolated plans and do
not authorize a runtime contract change.

The [live three-site intervention](../../benchmarks/results/20261208-ie-026/a12-layer0-moe-joint.json)
produced exact layer-zero MLP outputs across the complete focal prompt
on both ranks and M2292 repeats. It retained the prior joint HC-up
inputs and verified actual checkpoint weights, frozen outputs and
canonical readbacks at all three MoE sites. Greedy tokens and peer
responses matched. Focal logprobs still differed from joint solo on
31 of 32 selected scores, with a maximum absolute delta of 0.0006072.
M2168 stayed outside the canonical comparison. Layer-one residual
combination now matches in all blocks, but the first independently
different boundary is PLE output, in 33 of 34 blocks. The next
isolated probe distinguishes lookup, projection, gate and convolution
under the same frozen correction plan.

A separate eager TP2 verifier witness exposed a recurring shared gate/up
difference at layers 18, 21, and 26. At layer 26, the traced router, routed
expert branch, scalar shared gate, and shared expert input were exact.
Descriptor-scoped focal replay of the shared gate/up output cleared the
layer-26 exit difference and preserved peer rows. Raw verifier logits still
differed. This gate/up signature is distinct from the full-width TP1 down
projection witness above.
[TP2 causal replay](../../benchmarks/results/20261208-ie-026/qwen4-post-layer25-gdn26-shared-gate-up-replay.json)
