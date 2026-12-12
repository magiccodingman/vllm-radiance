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
| PLE merged BF16 key/value projection | [Timestamp three-row intervention](../../benchmarks/results/20261208-ie-026/packaged-ple-three-row-causal.json), [full mixed-prefill operation trace](../../benchmarks/results/20261208-ie-026/a12-layer1-ple-operations.json) | The complete Engram lookup and dequantized inputs match in the Qwen4 TP2 M2164/M2292 pair after the joint layer-zero intervention. Projection output differs before gate and short convolution. Keep lookup integrity, projection arithmetic, and stateful convolution as separate checks. |
| Packed BF16 GDN QKVZ input projection | [Loaded shards and live operands](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz.json), [native packed replay](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-native-replay.json) | Compare the earliest projection output before convolution or state restoration. Keep the independently rounded BF16 and native M1 references separate. State verification compares request-owned bytes, allowing allocator slot reassignment. |
| Certified packed BF16 QKVZ with fixed row tiles | [A12 authenticated QKVZ replay](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-matched-replay.json), [staged certificate](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-certified-tiled.json) | Logical focal output matched across M2164/M2292 using tiles of at most 512 rows. All 187 independent sampled words per arm matched. A bounded replay cannot establish graph, restoration, peer or downstream serving behavior. Natural grouped DFlash2 admission remains separate. |
| GDN output projection and recurrent state | [TP2 disjoint peers](../../benchmarks/results/20261207-ie-025/gdn-verifier-disjoint-peers.json), [TP1 full-width factorial](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-factorial.json) | Keep BF16 projection, gate/normalization, recurrent restore and conv restore as distinct operations. TP1 emitted token parity coexisted with raw verifier differences. |
| HyperConnection down/up | [Flash-Next historical work](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/37), [HC-up placement](../known-issues/HC-UP-PLACEMENT-001.md) | Freeze rank and exact normalized operands. Canonical exactness may change stock outputs. |
| Shared and routed experts | [Shared placement](../known-issues/MOE-SHARED-PLACEMENT-001.md), [captured router and collective](../../benchmarks/results/20261207-ie-025/quark-dynamic-router-captured-collective.json) | Separate expert math from routing and collective ordering. Assess native BF16-activation and quantized activation dispatch under their own contracts. |
| BF16 MoE router, shared-down and scalar gate | [Layer-one operands](../../benchmarks/results/20261208-ie-026/a12-layer1-moe-operands.json), [independent replay](../../benchmarks/results/20261208-ie-026/a12-layer1-moe-projection-replay.json) | Compare each descriptor under identical focal operands and verify replicated or TP-sharded checkpoint weight identity. The router and shared-down can diverge independently while the scalar gate stays invariant. A router-score difference alone does not establish changed top-k selection, mixing weights, or TP placement. Compare those at native routing boundaries before attributing routed expert output drift. |
| Device/host/NVMe KV and verifier | [Phase II backlog](../maintenance/QWEN4_PHASE_II_BACKLOG.md), [committed verifier history](../diagnostics/QWEN4_FORCED_HISTORY.md) | Validate state producer, state restore and downstream history separately. Broader memory placement qualification is paused. |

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
