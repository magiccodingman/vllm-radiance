# GDN-PROJECTION-STOCK-001 — match the native projection contract by geometry

**Status** · Descriptor-scoped stock one-row research reference. The
experimental M8 serving graph passed its sealed forced-history controls.
This result does not qualify the GDN recurrent update or establish a
default runtime contract.

## Signature and supported evidence

A GDN output projection can change BF16 words with packed kernel geometry
even when its logical input row is identical. An isolated library M1 call
can also disagree with a frozen native serving M1 output. Preserve the
native dispatch and logical rank before choosing the reference.

The [GDN independent rounding adjudication](../../benchmarks/results/20261207-ie-025/gdn-exact-adjudication.json)
and [graph arithmetic replay](../../benchmarks/results/20261207-ie-025/gdn-static-graph.json)
preserve the distinct arithmetic and native observations. The
[held-out verifier panel](../../benchmarks/results/20261207-ie-025/gdn-verifier-heldout.json)
compares authenticated M4/M8 projection shapes with serial stock before and
after TP2 reduction on gfx1201. The [composed graph timing receipt](../../benchmarks/results/20261207-ie-025/gdn-verifier-reduced-timing.json)
captures projection plus live reduction, and requires exact output before
timing. Its M8 candidate took about 0.063 ms versus about 0.124 ms for stock.

## Diagnostics and applicability

Use the [verifier panel](../../benchmarks/conformance/native/stock_order/verifier_projection_panel.py)
to check serial stock, stock batched, candidate and reversed inputs.
Treat the live collective and captured graph as separate gates. The
[serving receipt](../../benchmarks/results/20261207-ie-025/gdn-verifier-serving-graph.json)
audits dispatch specifically at layers 12, 16 and 20 on both ranks and
compares all recorded rows from both request owners to their corresponding
frozen controls. It preserves the existing canonical-QSA research baseline.

A [fresh natural replay](../../benchmarks/results/20261207-ie-025/gdn-natural-raw-verifier.json)
matched all six requests across three paired runs against the same canonical-QSA
control. All 678 recorded full-logit and rank-local head comparisons were
exact, including causal predecessors for all 144 emitted tokens in every
required stream. Both lanes recorded 26 M8 and four M4 eligible graphs in the
same order. The instrumented wall times are diagnostic only.

The [disjoint-peer control](../../benchmarks/results/20261207-ie-025/gdn-verifier-disjoint-peers.json)
replaced every peer from the same authenticated packed input and moved the
unchanged focal row from first to last. All 12 layer/rank/width cells matched
serial stock locally and after TP2 reduction. The local captured graph
matched again after replacing and restoring inputs. The original row panel
also retained its composed collective graph parity.

The evidence is for three sealed BF16 GDN out-projection descriptors and
observed M4/M8 serving graphs. It does not cover arbitrary layers, quantized
projection weights, standalone TP1 serving, or all cached request mixes.
Check prefill operands before blaming the projection when the recurrent
state already differs. The [layer-20 provenance receipt](../../benchmarks/results/20261207-ie-025/layer20-prefill-state.json)
shows such a case.


## Full-width TP1 portability boundary

The full-width BF16 descriptor is N2048/K4096. The observed eager M1
hipBLASLt solution on gfx1201 was 107373. Its zero-workspace M4/M8 replay
matched serial stock for held-out checkpoint weights and real activations.
The [live projection trial](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-pinned.json)
verified the same arithmetic on each of the six measured prefill calls.
The M8 candidate still changed visible logprobs relative to batched stock.

The [repeat](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-repeat.json),
[site combinations](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-factorial.json)
and [two held-out prefixes](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-holdout.json)
show repeatable raw output divergence from the first emitted position.
Both modes repeat exactly within themselves. The stock-return control is
exact. Applying any isolated site changes head inputs and logits, and
layer 16 alone changes emitted tokens on the original witness. Token
agreement in the combined or held-out cases does not establish exact
downstream behavior.

Keep the full-width plan available for exact operation replay. The existing
numerical registry requires both geometry invariance and target-preserving
evidence. Feed a negative target-preservation disposition for this eager TP1
descriptor under the observed deployment contract. Treat stock-reference
selection, local arithmetic, reproducibility and downstream qualification as
separate checks when porting the operator.

The [cross-family target-fidelity audit](../../benchmarks/results/20261207-ie-025/gdn-full-width-m8-target-fidelity.json)
applied the same matched-history contract used by HC-up. For the
retained TP1 M8 witness, both serial-stock and direct-BF16 substitution
changed all eight full-logit rows relative to packed stock. The scored
top tokens matched. The replay reproduced the published numerical
metrics, with all prompt and generated histories matched.

## Qwen4 BF16 input projection on packaged TP2

A separate packed input projection witness on gfx1201 appears before
convolution or recurrence. On the frozen Timestamp pair at M2718/M2725,
all 1,424 focal input rows and both loaded checkpoint shards agree.
Raw QKV differs at 46 rows on rank 0 and 44 on rank 1. The unchanged
initial convolution and recurrent state cannot account for those input
differences. [Live QKVZ receipt](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz.json)
· [Convolution boundary](../../benchmarks/results/20261208-ie-026/packaged-layer2-convolution-boundary.json)

Native packed replay reproduces the live output. Native one-row results
are invariant on the eight probed rows, while one word on rank 1 differs
from independently rounded BF16. Preserve both references. The causal
test substitutes only the certified discrepancy union, after the earlier
PLE substitution. It removes all measured layer-2 differences and aligns
one focal continuation across placements. The later-peer continuation
changes relative to stock, and raw QSA differences remain. No verifier,
new history, or production policy follows from this witness.
[Replay](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-native-replay.json)
· [Disabled, stock-value and canonical arms](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-causal.json)

For repeats with a prefix reset, verify that each native slot is
request-owned, valid, and initialized before reading it. Compare the
logical span and exact state bytes across runs. A valid physical slot
number can change without changing its contents. The [no-op recheck](../../benchmarks/results/20261208-ie-026/layer2-qkvz-causal-control-recheck.json)
documents the false rejection and retained byte comparison.

## Qwen4 layer-0 mixed-prefill discriminator

The [R52 follow-up receipt](../../benchmarks/results/20261208-ie-026/a11-qsa-mixed-gdn-pause.json)
compares a fresh 2,164-token focal request alone and in a mixed step.
Position 2,048 is the earliest sampled row with matching layer-0
attention input and a different attention output on both ranks. At
position 2,064 the input already differs. Equality at a single row
does not establish equality of its causal history.

Before replaying the recurrent core, bind the full focal owner span
using the runner's request IDs and query starts. Record the actual GDN
route and bind its post-gather sequence offsets back to that owner.
Compare Q, K, V, g and beta for all positions through 2,048, together
with the initial-state flag and the effective state the kernel consumes.
A fresh row must be proven fresh through metadata and the effective
initial state. Physical slot IDs may differ between otherwise matched
runs. The existing layer-2 probe expects cached initial state, so reuse
its operand comparison while retaining a separate fresh-state admission
check. Preserve the response and admit mixed shapes separately.

If the complete operands and initial state are exact, replay the same
inputs under both observed routes and compare against the independent
recurrence reference. If an operand changes earlier, trace that producer
before changing the recurrent kernel. Require the wrong-owner and
stale-state negative controls before treating a replay as causal.

The [A12 layer-two matched replay](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-matched-replay.json)
recovered full frozen stock outputs with authenticated checkpoint shards
and identical logical focal inputs under M2164 and M2292. There were
2,198 different QKVZ words on rank zero and 2,090 on rank one. On the
123 disputed words independently adjudicated per rank, exact rounding
favored solo/mixed/neither by 65/56/2 on rank zero and 55/60/8 on rank
one. Neither stock geometry is an independent reference. Both exceed
the existing sparse intervention coordinate limit. The next diagnostic
uses the installed exact staged certificate in bounded 512-row tiles;
the full correction must also pass exchange-of-peers, state and serving
checks before any admission change.

The [certified tiled result](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-certified-tiled.json)
matched the complete focal output across the two authentic packed
geometries and matched all 187 independent sampled words per arm.
The [layer-two live readback](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-joint.json)
then applied the sealed result to only the 2,164 focal rows. The
convolution, recurrent core, gate, normalization, and final attention
output matched bit-for-bit on both ranks in both M2292 repeats.
This establishes a local producer cause for the prior GDN drift.
It leaves cache restore, natural grouped verification and serving
performance as separate gates. The first sampled downstream mismatch
moved to the layer-two MLP input. The focal logprobs still differ, even
though greedy tokens and peer responses match.
