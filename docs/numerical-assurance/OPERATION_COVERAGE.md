# Operation and descriptor coverage

Use this table when planning a new qualification. Operation evidence,
startup evidence and serving evidence answer different questions. See
the [model matrix](MODEL_QUALIFICATION.md) for the installed-profile
gates and the [IE-025 ledger](../../benchmarks/results/20261207-ie-025/README.md)
for exact geometries and rank coverage.

| Operation | Reusable evidence | Transfer boundary |
| --- | --- | --- |
| Replicated BF16 QSA index Q/K | [Independent packed rounding](../../benchmarks/results/20261207-ie-025/qsa-packed-rounding-certificate.json), [held-out matched toggle](../../benchmarks/results/20261207-ie-025/qsa-peer-geometry-matched-toggle.json) | Canonical exact at the sealed geometry. TP1, packaged admission, unsupported geometry and broader workloads have separate gates. |
| QSA selector and Engram short-convolution callbacks | [Live metadata repairs](../known-issues/QSA-PIECEWISE-WIDTH-001.md), [Engram eager boundary](../known-issues/ENGRAM-PIECEWISE-001.md) | Validate installed graph boundaries before comparing arithmetic. Short smoke does not cover cached state or a competitive long-prefix selector. |
| Packed BF16 QSA main QKV | [Layer-seven serving capture](../../benchmarks/results/20261208-ie-026/a12-layer7-qsa-qkv-capture.json), [checkpoint-backed replay](../../benchmarks/results/20261208-ie-026/a12-layer7-qsa-qkv-native.json) | Authenticate the full focal input and raw projection history before changing selector or attention math. In the matched TP2 witness the divergence starts before selectors. Preserve raw stock history, certify the full effective projection after substitution, and independently check peer and downstream parity. |
| PLE merged BF16 key/value projection | [Timestamp three-row intervention](../../benchmarks/results/20261208-ie-026/packaged-ple-three-row-causal.json), [full mixed-prefill operation trace](../../benchmarks/results/20261208-ie-026/a12-layer1-ple-operations.json) | The complete Engram lookup and dequantized inputs match in the Qwen4 TP2 M2164/M2292 pair after the joint layer-zero intervention. Projection output differs before gate and short convolution. Keep lookup integrity, projection arithmetic, and stateful convolution as separate checks. |
| Packed BF16 GDN QKVZ input projection | [Loaded shards and live operands](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz.json), [native packed replay](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-native-replay.json), [placement diagnosis](../known-issues/GDN-QKVZ-PLACEMENT-001.md) | Compare the earliest projection output before convolution or state restoration. Keep the independently rounded BF16 and native M1 references separate. State verification compares request-owned bytes, allowing allocator slot reassignment. |
| Certified packed BF16 QKVZ with fixed row tiles | [A12 authenticated QKVZ replay](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-matched-replay.json), [staged certificate](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-certified-tiled.json) | Logical focal output matched across M2164/M2292 using tiles of at most 512 rows. All 187 independent sampled words per arm matched. A bounded replay cannot establish graph, restoration, peer or downstream serving behavior. Natural grouped DFlash2 admission remains separate. |
| GDN output projection and recurrent state | [TP2 disjoint peers](../../benchmarks/results/20261207-ie-025/gdn-verifier-disjoint-peers.json), [TP1 full-width factorial](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-factorial.json) | Keep BF16 projection, gate/normalization, recurrent restore and conv restore as distinct operations. TP1 emitted token parity coexisted with raw verifier differences. |
| HyperConnection down/up | [Flash-Next historical work](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/37), [HC-up placement](../known-issues/HC-UP-PLACEMENT-001.md) | Freeze rank and exact normalized operands. Canonical exactness may change stock outputs. |
| Shared and routed experts | [Shared placement](../known-issues/MOE-SHARED-PLACEMENT-001.md), [captured router and collective](../../benchmarks/results/20261207-ie-025/quark-dynamic-router-captured-collective.json) | Separate expert math from routing and collective ordering. Assess native BF16-activation and quantized activation dispatch under their own contracts. |
| BF16 MoE router, shared-down and scalar gate | [Layer-one operands](../../benchmarks/results/20261208-ie-026/a12-layer1-moe-operands.json), [independent replay](../../benchmarks/results/20261208-ie-026/a12-layer1-moe-projection-replay.json) | Compare each descriptor under identical focal operands and verify replicated or TP-sharded checkpoint weight identity. The router and shared-down can diverge independently while the scalar gate stays invariant. A router-score difference alone does not establish changed top-k selection, mixing weights, or TP placement. Compare those at native routing boundaries before attributing routed expert output drift. |
| BF16 vocabulary head and TP gather | [Operation diagnosis](../known-issues/VOCAB-HEAD-PLACEMENT-001.md), [independent rank-local reference](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-reference.json), [prepared graph screen](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-prepared.json) | Check head input, local projection and gathered scores separately. The prepared graph result covers two sealed checkpoint operands at M1/M2/M4. Verify actual committed histories, cache and peers before any serving claim. |
| Ordinary and rejection sampling | [Native equal-logit sampler gate](../../benchmarks/results/20261208-ie-026/a12-native-sampler-marginals.json), [forced score window](../../benchmarks/results/20261208-ie-026/a12-first-decode-score-window.json) | Keep seeded within-mode repeatability, proposal/residual distribution and strict pre-sampling logit parity separate. The native gate uses synthetic one-hot proposals and exercises committed outputs only. |
| Device/host/NVMe KV and verifier | [Phase II backlog](../maintenance/QWEN4_PHASE_II_BACKLOG.md), [committed verifier history](../diagnostics/QWEN4_FORCED_HISTORY.md) | Validate state producer, state restore and downstream history separately. Broader memory placement qualification is paused. |

## Choosing checkpoint-53 verifier screens

| Family | What the focal evidence distinguishes | Held-out requirement |
| --- | --- | --- |
| Packed GDN input QKVZ | The [layer-32 factorial](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-joint-matrix.json) separates projection correction from state substitution. The [layers 32–34 census](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-34-family-frontier.json) provides same-packet operands at several sites. | Screen a new request and placement with the same checkpoint descriptor. Keep state substitutions separate so the effect of a projection change is identifiable. |
| GDN convolution and recurrence | [Layer 32](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-state-only-pair.json) authenticates and replaces the captured history and recurrence differences without changing the measured focal native output. | Repeat state injection on an independently selected packet before generalizing. Retain written-slot checks and compare state producers, native outputs and consumers in order. |
| QSA QKV and output projections | The [layer-35 paired receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa35-prefix-pair.json) establishes equal effective QKV and selector results with independent local output-projection differences. [Layer 39](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa35-39-projection-frontier.json) receives unequal operands on the measured path. | Use a held-out site only after establishing identical inputs. Certify the two projection descriptors independently before checking their joint downstream effect. |
| Shared expert gate/up and down | [Layer 31](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared31-causal-pair.json) separates gate/up rounding from the downstream down-projection changes driven by its activation. | Repeat with authenticated routing and a new descriptor or packet before attributing a shared/expert-family cause. Preserve the rank-private and reduced observations. |

A focal pass establishes causality at that packet. Full verifier
qualification independently requires held-out peers and positions,
raw scores, a complete bracket and serving-path checks. A later
projection with unequal operands should first be recorded as a
downstream boundary.

### Layer-four MoE reference on equal focal inputs

The [native replay](../../benchmarks/results/20261208-ie-026/a12-layer4-moe-exact-reference.json)
reproduced the stock router, scalar gate and rank-local shared-down
projection at M2164 and M2292. It found 15 router coordinates where
stock disagreed across placements on each rank, and 543 and 495
shared-down coordinates on ranks 0 and 1. The scalar gate was invariant.

The [independent CPU certificate](../../benchmarks/results/20261208-ie-026/a12-layer4-moe-dense-cpu.json)
checks every word of these three projections for the same focal inputs
and checkpoint shards. All 2,164 scalar gate words were correctly
rounded across the five measured waves on each rank. The router
differed from exact in 29 solo or 28 mixed blocks of the 34 history
blocks per rank. Shared down differed in all 34 blocks for both
placements and both ranks. A block count establishes at least one
difference in each counted block. It does not give an erroneous-word
rate. The separately stored sparse and dense reference digests preserve
both contracts. Router output differences require a separate selection
and mixing-weight check before attributing changed expert assignments.

## Layer-2 MoE after the dense HyperConnection correction

The [serving intervention](../../benchmarks/results/20261208-ie-026/a12-dense-layer2-mlp-live.json)
changed the input to both MoE branches. Replaying earlier layer-2 inputs
would qualify a different trajectory. The [joint capture](../../benchmarks/results/20261208-ie-026/a12-dense-layer2-moe-capture.json)
retains the input and output of both projections at their native call sites
on both ranks. Across the six waves, the capture preserved the preceding
intervention's six responses, 24 consumer receipts and 54 observation streams.

| Projection | TP2 weight layout | Focal words per rank | Solo vs. mixed differences | Both stock results agreed but differed from the independent reference |
| --- | --- | ---: | ---: | ---: |
| Layer-2 router | Replicated | 553,984 | 25 on each rank | 86 on each rank |
| Layer-2 shared-expert down | Input columns sharded | 4,431,872 | 543 on rank 0, 572 on rank 1 | 138 on rank 0, 185 on rank 1 |

Use the [rank-specific arithmetic certificate](../../benchmarks/results/20261208-ie-026/a12-dense-layer2-moe-certificate.json)
to check the projected values. To establish a routing change, also compare
the consumed expert sets, their order and the normalized weight associated
with each expert. Evaluate the shared branch separately before attributing
a change in mixed output to the router.

For the retained layer-2 workload, the [native selector readback](../../benchmarks/results/20261208-ie-026/a12-dense-layer2-native-routes.json)
confirmed that all 2,164 focal rows consumed identical expert membership,
slot order and normalized BF16 weights in solo and grouped execution on
both ranks. Thus the 25 differing stock router score words did not change
routing on this workload. Keep router arithmetic fixed in the one-factor
shared-down experiment. Recheck the consumed routes on a new workload or
after an upstream intervention changes router inputs.

In this pinned W4A16 path the observer named `experts-output` sees the
fused runner's return. The runner unpacks the shared and routed outputs,
adds the shared result and performs the final TP reduction before returning
to the model wrapper. This observer can therefore change in a shared-only
experiment even when the routed computation is identical. To compare the
routed contribution itself, retain its output before addition at the runner
tuple-unpack or native weighted scatter return. Subtracting the shared branch
from an already rounded sum cannot recover the original BF16 words.

## Layer-seven MoE after exact attention and MLP inputs

The [QKV substitution](../../benchmarks/results/20261208-ie-026/a12-layer7-qkv-candidate.json)
closed the full layer-seven QSA output. The
[MLP HyperConnection substitution](../../benchmarks/results/20261208-ie-026/a12-layer7-mlp-hcup-candidate.json)
then closed the full MLP input. The
[MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-capture.json)
and [checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-replay.json)
identified independent router, shared-down, and scalar-gate differences
on equal operands. The scalar gate differs here even though it was
invariant at layer four. Carry the scalar gate as a separate descriptor
when extending model coverage.

The [joint serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-joint-noop.json)
validated both rank plans and all six frozen responses. Its grouped
scalar-gate plan has zero writes because stock already matches the
independent rounding for those coordinates. Validate packed input and
stock and canonical output digests even when there are no updates.
The no-op covers only this pinned M2164/M2292 witness and its M2168
control.

## Qwen3.8 convolution across GDN layers

At the marked position-15 row, [layer 1](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer1-probe.json)
repeated the layer-0 convolution signature on both ranks. Layer-2 target
and verifier inputs differed in the live capture after layer 1 diverged.
The [family replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-family-conv-native.json)
first reproduced each captured native output, then used each operand set
for both kernels. Single-row R4D matched the four-row kernel on all eight
rank, layer and operand-source combinations. The stock serial result
differed by 2,667–2,745 words per combination.

This supports reusing the convolution implementation under a checked
descriptor. Each live site still needs an authenticated input, output and
state transition. The layer-2 replay tests arithmetic on two separate
operand sets. Its result cannot establish equality of the live layer-2
trajectories or qualify a recurrent correction at that layer.

The [live layer-1 correction](../../benchmarks/results/20261208-ie-026/qwen38-pos15-family-conv-live.json)
passed the verifier convolution and cache-update checks on both ranks.
The first remaining difference moved to the recurrent core while BA and
the effective entry state still matched. Layer 2 remained passive because
the changed upstream result produced a new operand set. Any recurrence
extension must qualify native output and next state independently before
changing the serving slot.

The [two-site joint live trial](../../benchmarks/results/20261208-ie-026/qwen38-pos15-family-joint-live.json)
also recovered the complete layer-1 decoder boundary. After both sites
aligned, the passive layer-2 convolution inputs matched the previously
sealed verifier inputs on both ranks. This supplies the live input gate
that the earlier replay lacked. A layer-2 trial can reference the existing
verifier convolution output and independently check the actual serial
cache update. Its recurrent path still needs the effective state and
output verified after convolution alignment.

## Layer-eight MoE on the GDN path

The [layer-eight MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer8-moe-capture.json)
and [checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer8-moe-replay.json)
reproduced the router and shared-expert down-projection mismatch on
identical operands. The scalar gate matched across shapes here.
Use the captured site differences to select plans for each descriptor.

The [joint serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer8-moe-noop.json)
preserved six frozen responses, the preceding GDN and QKVZ
traces, and all ten projection readbacks per rank. This admits the
two-projection substitution for the pinned witness. It establishes no
generalized serving result.

### Cross-layer controls for recurring BF16 projection differences

The layer-eleven evidence extends three existing operation families to
held-out checkpoint weights on the same TP2 workload. All comparisons
use M2164 solo and M2292 with the focal rows relocated by 128, on both
ranks. Keep the M2168 short-peer control separate from the matched pair.

| Family | New evidence | Boundary for reuse |
| --- | --- | --- |
| Packed QSA QKV | [Stock replay and full focal exactness](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-native.json) and [serving readback](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-candidate.json) | Equalized effective QKV and complete QSA attention output on this witness. Later logprobs still differed. |
| MLP HC-up | [Checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hcup-native.json) and [serving readback](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hcup-candidate.json) | Reusable comparator for the same descriptor, with exact weight and operand custody. Equalizing the MLP input exposed independent differences in the MoE. |
| Router, shared-down and scalar gate | [Capture](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-capture.json), [stock replay](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-replay.json) and [joint serving readback](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-candidate.json) | Scalar gate diverged here despite passing at layer ten. Screen it independently on each authenticated cohort. Preserve the grouped identity plan and peer outputs. |

Repeated evidence supports reusing the same comparator by descriptor.
Broader serving admission still requires held-out model inputs,
independent peer geometry, request-owned cache state, and whole-model
score checks.
