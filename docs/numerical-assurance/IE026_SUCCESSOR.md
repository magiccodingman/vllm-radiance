# Generalized numerical assurance continuation

[IE-026-A11](https://docs.google.com/document/d/1is2cs1kCfRejqum9Z9mqqIggKJPkKliZx40TsD_7N1U/edit)
continues from the checkpoint merged by [!109](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/109).
This draft restores the exact opt-in Docker recipes, implementation and
installer checks from [!106 at R48](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/01f9a5af3852516a1112d3fda46dd74002d95a00)
for research. Production Dockerfiles, registered overlays and default
flags retain the checkpoint settings.

1. Observe the runtime width-three DFlash2 verifier with stock arithmetic.
   Correlate scheduler request identities, logical token positions,
   physical row/slot mappings, graph and rank, and state producers.
   Compare frozen observer-off/observer-on wires and test rejection of
   wrong-owner and stale producer evidence before changing admission.
2. Reproduce the historical and current AMD stock timings on the exact
   pinned profiles. Use A/B/B/A, equal warmup and disjoint receipts,
   and isolate target verification, draft acceptance and host waits
   before selecting any optimization.
3. Apply independently validated operation-family controls, including
   the retained Qwen3.8 all-layer checkpoint when appropriate. Leave
   Flash-Next and broader Phase II scoped to their existing review gates.

The [A08 inventory](IE026_A08_INTEGRATION.md) gives the current admission
limits. The experimental packaged image admits a contiguous eager
verifier packet of up to three drafts for one marked owner under the
explicit stock-verifier bypass. Its verifier arithmetic is stock, and
that bypass still rejects multi-owner packets. The fixed-admission
bracket exercised stock multi-owner packets and verified diagnostic wire
fidelity. It did not expand marked admission. Archive compatibility,
independent arithmetic, speculative parity and task quality have separate
acceptance gates.

## First observation boundary

In AMD stock image
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`,
the installed `vllm/v1/worker/gpu/model_runner.py` has SHA-256
`b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57`.
Its `prepare_inputs` emits worker-order request IDs and CPU query
offsets. The logits gather takes a suffix of each query span, using
draft counts plus the model's bonus-token count. Record proposed
and admitted drafts separately. The padded tail sits outside those
spans. Use the [row validator](../../benchmarks/conformance/src/qwen_r9700_lab/verifier_row_ownership.py)
to reject a foreign owner, padded row or prompt-only row before
interpreting a capture.

`prepare_attn` derives per-group slot mappings from request indices,
query offsets and positions. It does not identify the arithmetic that
produced the selected states. Trace the cache-manager allocation and
reuse plus the Mamba block copy path independently. The installed
`vllm/v1/worker/mamba_utils.py` has SHA-256
`5817fa9505704a781dc487b1cf13626898519c1abc4ff4c1737932a939ff17c2`.
Capture producer identity and a block generation or equivalent
lifetime proof before interpreting a matching physical slot as matching
state. The CPU row checks do not admit grouped execution or establish
state lineage.

## Prefix and recurrent-state evidence

The pinned AMD image's `mamba_hybrid.py` carries both its current
Mamba state index and accepted-token count on the GPU. The fixed-width
host row observer deliberately leaves those values unobserved. Its
computed token count is the worker's CPU metadata and does not attest
which state bytes the kernel consumed. The source SHA-256 is
`babc5c8932d5579811c9e48b6dbfeff698ea4ea2a1e006c9d8da3d81ac413393`.

Use a separate bounded state observation after the wire toggle passes.
On each rank, capture the grouped request's resolved recurrent and
convolution source block, accepted-token offset and copy destination
before the first dependent forward. Match the producer's block
generation and arithmetic policy from the allocation/cache side and
check the consumer's actual indices using a private observation
buffer. Prefix reuse across different requests is legitimate only if
the observed prefix identity and producer policy match. Reusing a
physical block after its generation changes is a stale-state negative.
Keep rank, cache group and model/image binding in the evidence key.

The pinned allocator `block_pool.py` has SHA-256
`fd651362e8fb255b977970c403b211127fac89bddf06ddf86de7a4f92cc05b10`.
Its lookup uses a prefix hash with a cache-group suffix. This lookup
does not itself certify the producer arithmetic. Compare misses,
hits across equivalent histories, and a reused physical block with a
different generation. A live GPU observation must be tested for wire
fidelity again if it introduces synchronization. Keep grouped
certification closed until both producer and consumer are proven.

Allocation lifetime changes when `get_new_blocks` takes a block from
the free queue. A cache hit can call `touch` and increase references
without changing that lifetime. Reaching reference count zero can
leave a hash valid until eviction or reuse. Observe allocation and
lookup as distinct events, and account for `move_block_hashes` when a
private state copy inherits a prefix. Existing reuse watchers are
registered by unpinning blocks and have cache-management semantics.
Passive diagnostics should avoid using that API to manufacture a
generation marker.

The [mixed-peer fixture](../../benchmarks/results/20261208-ie-026/capture_grouped_mixed.py)
and [receipt](../../benchmarks/results/20261208-ie-026/a11-grouped-mixed-peer-observer.json)
retain the two-request wire check. Copy the fixture next to
`benchmarks/bin/run_kv_offload_restore_gate.py` in a scratch directory
and run it against the pinned loopback endpoint with a fresh output
path for each observer mode. Run it only inside the guarded diagnostic
window. The file has synthetic inputs and carries no captured prompts
or responses from production.

The [tail factorial](../../benchmarks/results/20261208-ie-026/a11-stock-prefill-tail-factorial.json)
separates the MoE routing tile from sequence length. The unaligned
2,015-token control remained score-exact, while the aligned
2,080-token arm failed exact scores on all pairs. Both retained output
IDs. The AITER `sort_tokens` wrapper derives `EVEN_M` from whether the
token count divides `HIST_BLOCK_M`, and the profiler observed both
specializations. This distinction alone does not explain the failure.

The pinned checkpoint has an indexer budget of 2,048 and compression
ratio four. The AMD selector passes a compressed top-k width of 512
to the ROCm per-row top-k. The observed QSA score grid adds a ninth
column tile between 2,016 and 2,056 while the top-k kernel symbol
remains the same. The selection becomes competitive once the visible
compressed columns exceed the budget. Use a repeated same-operand
score/selection capture at a sealed focus row to determine whether
that is where differences originate. These thresholds and dispatch
observations are test leads. They do not establish a QSA cause.

## A12 concurrent DFlash2 causal checkpoint

[IE-026-A12](https://docs.google.com/document/d/1qAxa5jAPGFs_roaV_8vkcqmVVdXpdMc1fw_yqytyI4o/edit)
restores the concurrent Qwen4 investigation as the first hardware
priority. [R54](https://docs.google.com/document/d/1W1osey7li-6a_xp-qG-nhvp0c452AWT1ljNavgEoNlo/edit)
records the guarded run, restoration and limiting results. The
[HC-up issue history](../known-issues/HC-UP-PLACEMENT-001.md) ties the
live first differing operation to the existing operation family and
independent integer BF16 oracle.

The [prior causal comparison](../../benchmarks/results/20261208-ie-026/a12-attention-hcup-full-causal.json)
isolates the layer-zero drift through logical position 2048 for two
M2292 mixed repetitions on both devices. The mixed M2168 cohort was
absent, and the strict geometry gate stopped. Returned logprobs and
later states still differed even where generated IDs agreed. The next
comparison seals the entire 2,164-token focal prompt rather than
extrapolating the truncated result across its final 115 positions.
The targeted observer and arithmetic are diagnostic mounts, so the
receipt cannot qualify installed package dispatch or the concurrent
production configuration.

## Targeted upstream refresh for the residual layer-one drift

The [vLLM batch-invariance guide at 46d586a](https://github.com/vllm-project/vllm/blob/46d586a3fd4a1cfbde1e340c85cb19b230c2d7de/docs/features/batch_invariance.md)
lists AMD Instinct gfx90a, gfx942 and gfx950. The mode also changes
collective dispatch and reduction order. Treat it as a separate
numerical policy and performance control. Its documented support does
not cover this gfx1201 profile.

The [Qwen4 Transformers implementation at 228fb45](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modular_qwen4_moe.py)
and [Qwen's model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
describe the layer-2 PLE in one-based numbering. Use that reference to
check recurrence and token ownership semantics. Its arithmetic and
execution policy differ from the isolated stock gfx1201 path.
[vLLM #54764](https://github.com/vllm-project/vllm/issues/54764) discusses
mixed-length PLE temporary allocations and flat query spans for the
related Flash-Next path. It supplies an ownership and layout lead, with
no demonstrated numerical fix for this Qwen4 witness.

The [AITER BF16 route at 3c05286](https://github.com/ROCm/aiter/blob/3c05286b9f44b323b9deda159fa6aa75b04b290a/aiter/tuned_gemm.py)
shows shape-dependent selection and gfx1250-specific fallbacks. The
[ROCm libraries tree at 63ee35e](https://github.com/ROCm/rocm-libraries/tree/63ee35e28de9dcaac38404f64392e738855dd24e/projects/hipblaslt)
and [Triton at 04c0c16](https://github.com/triton-lang/triton/tree/04c0c16f55253485b3f3575e642e73387a9f6d73)
were pinned for the refresh. The
[ROCm RDNA GEMM work](https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html)
includes gfx1201 performance results for FP16 tiles. It is useful for
a future isolated dispatch comparison, with no correctness result for
the BF16 PLE, HC-up or recurrent descriptors here. No dependency change
is supported by this focused refresh. Identify the actual differing
layer-one operation before widening any candidate screen.

## A12 upstream check for the layer-four MLP projection

On December 11, 2026, the question was whether a merged change could
restore the same BF16 HC-up result for the same focal post-SiLU rows on
gfx1201 at M2164 and M2292, K256 and N8192. Both tested ranks reproduced
the original stock output independently at each execution geometry.

| Public repository | Change since the previous check |
| --- | --- |
| vLLM | [12 commits through 9514440](https://github.com/vllm-project/vllm/compare/46d586a3fd4a1cfbde1e340c85cb19b230c2d7de...9514440d4bf4d21cc298be91c129a650a9f0bb80) |
| AITER | [2 commits through 4c2ce9d](https://github.com/ROCm/aiter/compare/3c05286b9f44b323b9deda159fa6aa75b04b290a...4c2ce9de7a8d8f47bc600e9649a19dc81dab865d) |
| ROCm libraries | [12 commits through c249dea](https://github.com/ROCm/rocm-libraries/compare/63ee35e28de9dcaac38404f64392e738855dd24e...c249dea17f06dc142ef3cb54271631f245018471) |
| Triton and Transformers | Heads remained at [04c0c16](https://github.com/triton-lang/triton/commit/04c0c16f55253485b3f3575e642e73387a9f6d73) and [228fb45](https://github.com/huggingface/transformers/commit/228fb4590c2bb124b01671631881fe1e2b120884). |

The closest merged ROCm change removes Qwen4's torch.compile registration.
Its large-M HyperConnection path still calls
`rocm_unquantized_gemm_impl(lowrank, w_up)`. The fused HC-up kernel
enabled above 32 rows by a separate change applies to NVIDIA SM12x.
The processed-logprob fix changes sampler arithmetic after model execution.
None of these changes establishes parity for the captured projection.
[ROCm implementation at e3fd93c](https://github.com/vllm-project/vllm/commit/e3fd93ca17312c655fc8cdea560f22f44037385b)
· [NVIDIA HC-up change](https://github.com/vllm-project/vllm/pull/73348)
· [Processed-logprob fix](https://github.com/vllm-project/vllm/pull/68569)

The open RDNA4 HC proposal admits at most four rows and depends on an
open AITER kernel. The RDNA4 skinny-GEMM default proposal also concerns
decode. The current batch-invariance guide lists AMD gfx90a, gfx942 and
gfx950. Keep the experimental stack pinned and use the matched causal
readback to measure the downstream effect on gfx1201. This source review
made no hardware qualification claim.
[vLLM HC proposal](https://github.com/vllm-project/vllm/pull/72088/commits/8ca823dd4a320bac665ef612741fe88e5e783668)
· [AITER dependency](https://github.com/ROCm/aiter/pull/9307/commits/bd2b1b565c7d8936765142eae9fdd5d708fe7558)
· [Skinny-GEMM proposal](https://github.com/vllm-project/vllm/pull/72063)
· [vLLM batch-invariance support](https://github.com/vllm-project/vllm/blob/9514440d4bf4d21cc298be91c129a650a9f0bb80/docs/features/batch_invariance.md)

## Independent dense HC-up reference for layer two

On the archived 2,164-row attention post-SiLU operand (K256, N8192), the
CPU reference produced the same SHA-256 as the live dense candidate for
all 17,727,488 output words. The historical sparse repair yielded a
different digest. The capture had identical focal inputs and replicated
weights on both TP ranks. The CPU pass used the authenticated rank-zero
bytes. This result supports the candidate's arithmetic on this focal
matrix. Peer rows, other descriptors, graph behavior, serving fidelity,
and execution cost require separate evidence.
[CPU receipt and source hashes](../../benchmarks/results/20261208-ie-026/a12-layer2-attention-dense-cpu.json)
· [Live shadow receipt](../../benchmarks/results/20261208-ie-026/a12-layer2-attention-hc-shadow.json)

For each tile of 16 rows, the independent CPU path evaluates a standard
FP64 matrix product. Two finite BF16 factors multiply exactly in FP64.
For reduction width K, let P be the next power of two at least K. The
absolute error radius used for row i, column j is their maximum absolute
factor product times P² × 2⁻⁵². This dominates the classical FP64
dot-product bound γK × sum of absolute products. Endpoints are rounded
outward in FP64 and then directly to BF16 with round-to-nearest-even.
Two entries needed exact integer fallback. All other entries had identical
rounded endpoints. Three independently selected integer dots per tile
(408 total) and the 16 previously identified stock-consensus witnesses
agreed. Tests cover overflow, subnormals, signed zero, midpoint neighbors
and cancellation. The full pass used one CPU thread, 139,108 KiB peak
RSS, and 2.32 seconds in the verifier with a 1 GiB address-space limit.
These times describe offline verification.
[Certificate implementation](../../benchmarks/conformance/src/qwen_r9700_lab/dense_bf16_certificate.py)
· [Regression tests](../../benchmarks/conformance/tests/test_dense_bf16_certificate.py)

Reproduce on ai-deploy from the retained CPU scratch run named in the
receipt. Verify its sources with `sha256sum -c inputs.sha256`, then use
the command below with the private authenticated rank-zero M2164
post-SiLU raw file, the stock checkpoint and the historical rank-zero
plan. Run with `--rows 16` first, then `--rows 2164`.
The verifier streams output into SHA-256 and writes only a summary.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
  taskset -c "$CPU" prlimit --as=1073741824 --cpu=240 \
  python3 certify_layer2_hc_dense.py "$OPERAND" "$MODEL" "$PLAN" --rows 2164
```

The same CPU procedure also produced two independent dense MLP
references. The archived GPU screen preserved exact permutation checks
for each TP rank at M2164 and M2292. The archived GPU outputs can be
compared to the CPU references on the original adjudicated coordinates.
That screen did not retain a full MLP output digest. Future screens
record digests for the whole packed output, its restored row permutation
and the focal subset, so a full comparison can be made without rerunning
the CPU reference.

| HC-up site | Full focal CPU digest (prefix) | Prior GPU coordinates checked against CPU | Exact reference differences among equal-stock words in the first 128 rows |
| --- | --- | ---: | ---: |
| Layer 1 MLP | `b8aa35382361` | 1,563 | 32 |
| Layer 2 attention | `366e338e44f4` | 1,333 | 27 |
| Layer 2 MLP | `77560fbac162` | 1,033 | 26 |

Each digest covers 2,164 × 8,192 little-endian BF16 words. The CPU
assessor authenticated each retained matched input at both ranks and
checked all listed GPU coordinates against the prior plans and held-out
tests. In each of the three sites it also checked eight equal-stock
failure coordinates with direct integer dots. The counts in the last
column cover the complete first 128 rows of archived stock output.
They are separate from the full focal reference and carry no implication
about the error rate outside those rows. See the
[family receipt](../../benchmarks/results/20261208-ie-026/a12-hcup-dense-family-cpu.json)
and [bounded verifier](../../benchmarks/results/20261208-ie-026/certify_hc_family_archive.py).

## Native expert routing at layer four

The installed gfx1201 package logged `RadianceQuarkW4A16Experts` across
all 40 layers. This monolithic backend selects experts inside its AITER
path and bypasses the modular router. At TP2 without EP, the plain
renormalized path calls AITER `routing(gating_output, 8, sm_first=False)`.
Its original slot IDs are int16. The kernel consumes BF16 gate weights
sorted into expert order. To recover the weight paired with each token
and selected expert, index `routing_data.gate_scal` by `scatter_idx`.
Verify that gather and scatter are inverses and that the gathered IDs
follow the actual per-expert histogram. This preserves backend tie
handling and weight rounding.

The [sparse native projection replay](../../benchmarks/results/20261208-ie-026/a12-layer4-moe-exact-reference.json)
located 15 stock-disputed router coordinates per TP rank. The archived
operands and gate block fingerprints identify the logits. They provide
no measurement of the selected expert IDs or consumed weights.
The [passive observer](../../benchmarks/results/20261208-ie-026/native_layer4_routes.py)
and [pinned staging helper](../../benchmarks/results/20261208-ie-026/stage_native_layer4_routes.py)
attach inside the scoped layer-four MoE call and at the consumed gamma
boundary. The marker is `qsa-layer4-native-routes-enabled`.
[Assess both TP ranks and repeated placements](../../benchmarks/results/20261208-ie-026/assess_layer4_native_routes.py)
and check the original full wire and boundary controls separately.

The [offline native replay](../../benchmarks/results/20261208-ie-026/replay_layer4_native_routes.py)
compares matched M2164/M2292 gate outputs with every frozen focal block
before invoking the installed selector. A second offline arm leaves peer
logits in place and replaces only the focal inputs to the selector with
the independently certified BF16 router output. Report ordered slot
changes separately from changes in selected expert sets or their
associated weights. Pass `--live` to require agreement with the actual
consumed-route observations. This implementation was CPU-tested;
hardware selection and downstream effects require separate receipts.

Across the 15 disputed logits, the [independent CPU rank bounds](../../benchmarks/results/20261208-ie-026/a12-layer4-router-rank-bounds.json)
place two experts unambiguously inside the mathematical top eight.
Expert 165 at row 842 occupies ranks 5–6 and expert 228 at row 1594
occupies ranks 3–4, counting all equal BF16 logits. Each of the other
13 disputed experts has at least 26 strictly higher logits. Compare
the actual expert weights at these two rows during native validation.

## A12 layer-seven completion and layer-eight checkpoint

The pinned TP2 M2164 solo and M2292 mixed witnesses now agree through
the full layer-seven MoE output after separate checked interventions
at attention HC-up, packed QKV, MLP HC-up, and three MoE projections.
The short-peer M2168 control and the matched peer responses remained
exact. The layer-seven result left 30 of 32 selected focal scores
different. The emitted focal tokens, text, and finish reasons matched.
[Layer-seven joint evidence](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-joint-candidate.json)

At layer eight, the native replay and isolated exact comparator verified
the same HC-up arithmetic mechanism on the GDN handoff. A serving no-op
preserved all six response bodies. The subsequent focal substitution
made the complete GDN input exact, but all 34 output history blocks and
all 32 selected focal scores differed. The next test traces packed QKVZ,
BA, convolution, recurrence and normalization under identical GDN inputs.
The checkpoint-backed, descriptor-scoped interventions support causal
localization. They leave a reusable packaged policy, end-to-end
score parity, and supported serving geometries as separate review gates.
[Layer-eight causal evidence](../../benchmarks/results/20261208-ie-026/a12-layer8-attention-hcup-candidate.json)

## Authenticated Qwen4 verifier successor at device positions 53–56

The earlier layer-seven M2164/M2292 result above applies to the long
prefill witness. The DFlash2 verifier successor uses eager M4 solo and
M8 mixed with focal starts 0 and 4, respectively. The authenticated
focal history and proposal agree and the stock peers are frozen
per arm. Runtime request ownership is validated within each capture.
Stable input, proposal and seed digests bind replay arms to their
frozen geometry.

The [block-five and exit-sweep receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-block5-frontier.json)
records exact exits through block 6 on both TP ranks after cumulative
causal corrections. Block 7 is the first differing exit at positions
54 and 56. Rank-local GDN5 QKV and output-projection differences did
not propagate to the block-five exit on this witness. Emitted token
IDs agree, with full raw target logits still different. The preserved
[checkpoint-53 block-seven QSA projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa7-projection-reference.json)
supports reuse of its reference method. Its operand digests belong to
the previous verifier packet and require fresh verification for this
successor.

For a matched block-seven replay, reuse the existing QSA, decoder and
rank-local output taps. Stage the
[carry observation overlay](../../benchmarks/results/20261208-ie-026/successor-layer-seven-qsa-overlay.patch)
against the already pinned decoder. Set the resident panel's
`target-verifier-successor-layer7` marker and exit-sweep limit to 8.
With the frozen block-five pair as controls, grade the captures using
`assess_verifier_successor_gdn_frontier.py SOLO MIXED FROZEN_SOLO FROZEN_MIXED --layer 7 --attention qsa`.
The assessor requires both ranks, exact same-arm logits and emitted
IDs, equal prior exits, unchanged observer-off wires, and restored
stream evidence. Operational restoration and lease release must also
be checked on ai-deploy.

Block 7 first differs at raw packed QKV with equal inputs and weight
fingerprints. The observed selector indices agree. The resulting
attention difference reaches the decoder exit at positions 54 and 56.
See the [operation-boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-block7-qsa-frontier.json).

The [independent CPU reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa7-independent-reference.json)
certified 18,432 QKV output words per rank and found eight stock
solo-versus-mixed differences across both ranks. The reference agrees
with different stock arms on different rows. It also found five
rank-one output-projection differences on rows with equal operands.
Position 54 on rank 0 and position 56 on rank 1 have differing output
projection inputs in this capture. Their output deltas cannot isolate
the projection until the upstream QKV discrepancy is controlled.
The [capture fidelity receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa7-capture-fidelity.json)
preserves same-arm logits, frozen observers and restored streams.

The [QKV causal overlay](../../benchmarks/results/20261208-ie-026/successor-layer-seven-qkv-causal-overlay.patch)
uses the same sealed independent reference in both arms. It binds each
of the seven rank-local rows to the original stock operand and output,
and authenticates the loaded checkpoint and replacement bytes.
The [causal grader](../../benchmarks/results/20261208-ie-026/assess_verifier_successor_qsa3_qkv_causal.py)
separates raw from effective QKV, checks untouched rows, and keeps
the upstream-exit, peer-geometry and observer-off gates. Its result
must be read before using any post-QKV output projection references.

When composing the block-seven intervention with the existing block-three
one, place its sealed row files under `observer/panel-3/successor-qsa7-payloads/`.
The block-three plans retain their root-level row files. Preflight both
plans by comparing each required row with its receipt's digest and
checking that the block-three row bytes match the frozen input manifest.
The first block-seven causal attempt reused unqualified row filenames
and overwrote overlapping block-three rows in its disposable stage.
The block-three digest guard stopped the diagnostic wave, and the
original experimental endpoint recovered. The corrected stage preserves
and authenticates both sets independently.

### Packed QKV family comparison on the successor verifier

Both sites use pinned BF16 K2048/N4608 rank-local weights at eager M4
with focal start 0 and M8 with focal start 4. The table counts words
across the four certified device rows on each rank. All QKV input bytes
match between the two placements in every cell.

| Layer and rank | Certified words | Stock solo vs mixed | Exact vs solo | Exact vs mixed |
| --- | ---: | ---: | ---: | ---: |
| 3, rank 0 | 18,432 | 2 | 1 | 1 |
| 3, rank 1 | 18,432 | 3 | 3 | 0 |
| 7, rank 0 | 18,432 | 4 | 2 | 2 |
| 7, rank 1 | 18,432 | 4 | 1 | 4 |

The [layer-three certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa3-independent-reference.json)
and [layer-seven certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa7-independent-reference.json)
cover distinct loaded shards and activating rows. Together they show
why selecting an existing stock placement as the family reference can
preserve an arithmetic error. Both arms receive the same independently
certified values in the causal replay.

At block seven, the [common QKV intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa7-qkv-causal.json)
restored effective QKV and the attention and decoder exits on both
ranks. The [post-intervention certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa7-post-qkv-out.json)
found five rank-one output-projection word differences at positions
53, 54 and 55 with matching projection inputs. They cancel in the
measured TP reduction. These two sites are evidence of a recurring
descriptor-level mechanism. A live batch-compatible candidate still
requires held-out placements, independent fidelity checks, measured
cost and end-to-end score qualification. Full raw logits remain
unequal on the captured successor packet.

The [sixteen-exit replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa7-exits16.json)
preserved all earlier observations, the sealed QKV causal receipts and
the frozen raw logits in each arm. The first differing decoder exit is
block 9 at position 53 on both ranks, with differences at every row by
block 10. Block 9 uses GDN in the pinned checkpoint.

In the first block-nine stage, the new GDN and decoder taps were
eligible during the predecessor panel. The existing 16 MiB shared
capture guard stopped that wave, and endpoint restoration passed.
The corrected observer confines these taps to the authenticated
successor mode. The resident CPU test verifies that neither the new
GDN nor Decoder/MoE sites consume predecessor capture budget.

The [block-nine boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-layer9-boundary.json)
matched the carried block and injection, attention input, and observed
recurrent state. Rank zero's incoming convolution state also matched.
Rank one's incoming convolution digest differed, while its local output
projection agreed. Rank zero's local output differed at positions 53
and 55, and the reduced output differed at 53 before the MoE input.
These observations localize the first measured output difference to GDN.
They leave the internal-operation order and the effect of the rank-one
state discrepancy open.

The [packed stage overlay](../../benchmarks/results/20261208-ie-026/successor-layer-nine-gdn-packed-overlay.patch)
adds GDN9 to the internal taps and authenticates retained QKVZ and output
operands. Use `assess_verifier_successor_gdn_frontier.py` with
`--layer 9 --last-exit 15` to require internal coverage and the existing
frozen numerical gates. Run the [projection certificate](../../benchmarks/results/20261208-ie-026/assess_verifier_successor_qsa3_reference.py)
with `SOLO MIXED MODEL PLAN --layer 9` on ai-deploy after restoration.
It certifies only matched-input rows and reports excluded positions.
This keeps projection rounding separate from upstream GDN state effects.

### Packed GDN QKVZ family on the successor verifier

The [block-two](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn2-z-reference.json),
[block-nine](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn9-independent.json),
[block-ten](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn10-independent.json),
and [block-twelve](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn12-independent.json)
checkpoint references certify the same BF16 K2048/N6144 descriptor
at distinct GDN sites, with identical focal operands at M4 and M8 in
each cell. Each cell covers 24,576 words across four device positions.

| Layer and rank | Stock disagreements in QKV | Stock disagreements in Z |
| --- | ---: | ---: |
| 2, rank 0 | 0 | 1 |
| 2, rank 1 | 1 | 1 |
| 9, rank 0 | 3 | 2 |
| 9, rank 1 | 4 | 0 |
| 10, rank 0 | 4 | 1 |
| 10, rank 1 | 4 | 1 |
| 12, rank 0 | 1 | 1 |
| 12, rank 1 | 0 | 1 |

The [block-nine internal trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn9-fidelity.json)
found exact convolution and recurrent outputs. Rank zero first
differs at packed QKVZ and differs at normalized output on position
53. Rank zero's position 55 output-projection difference instead
occurs with equal inputs and is absent after reduction. Rank one's
observed incoming convolution-state difference did not surface in the
captured convolution or recurrent outputs. The two-arm
[QKVZ overlay](../../benchmarks/results/20261208-ie-026/successor-layer-nine-qkvz-causal-overlay.patch)
tests five disputed rank-local rows, retaining the prior GDN input state
and the raw projection fingerprints. Its staged payloads live under
`successor-gdn9-payloads/` with their own reference seal.

The [guarded QKVZ substitution](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn9-qkvz-causal.json)
restored exact block-nine outputs on both ranks. Incoming GDN state
remained exact relative to each arm's own frozen replay. After the
intervention, the independent
[output reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn9-post-qkvz-out.json)
certified every position on both ranks and found one remaining stock
word difference on rank 0 at position 55. It did not survive reduction.
Block 10 at position 55 is the first remaining differing exit.
Full raw logits are still unequal.

The [block-ten overlay](../../benchmarks/results/20261208-ie-026/successor-layer-ten-gdn-packed-overlay.patch)
retains the previous causal intervention and adds block-ten input
and carry taps alongside the parked GDN and packed projection taps.
The reference reader accepts `--layer 10` and retains its block-nine
output byte for byte on the archived regression witness.


At block ten, normalized inputs and output-projection results entirely
agreed after the [common QKVZ intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn10-qkvz-causal.json).
This restored block-ten and block-eleven exits. The
[post-intervention checkpoint calculation](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn10-post-qkvz-out.json)
also matched all eight rank-local output rows.

Block twelve illustrates why the output projection needs its own
matched-input control. Its [QKVZ intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn12-qkvz-causal.json)
made the normalized inputs equal and removed the exit mismatch at
position 54, while position 53 still differed. After QKVZ alignment the
[independent output certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn12-post-qkvz-out.json)
identified stock output differences on rank 0 at 56 and rank 1 at 53.
Applying both sealed output rows in the
[composed replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn12-out-causal.json)
restored exact exits through block 12 with earlier certificates intact.
Block 13 is the next differing exit, at position 56. Full raw target
logits remain unequal. These results preserve a scoped causal chain
without establishing performance or coverage for a live family policy.

The [block-thirteen QKVZ replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn13-qkvz-causal.json)
restored that block's exit. Residual rank-local output differences
canceled in the reduction on this witness.

At block fourteen, the [four-row QKVZ intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn14-qkvz-causal.json)
made every focal row of the normalized output-projection input equal
across placements. The [independent output certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn14-post-qkvz-out.json)
then isolated six rank-local stock word differences: rank 0 positions
53, 55, and 56, and rank 1 positions 53, 54, and 55. A stock reduced
output difference remained at position 55. The first unequal decoder
exit was block 15, and raw target logits still differed.

The same capture made all block-15 focal QKV operands comparable.
The [checkpoint-backed QSA certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa15-post-gdn14-qkvz.json)
covered all 36,864 QKV output words across both ranks. The QSA output
projection still had one unmatched input on rank 1 at position 56.
The [block-14 output overlay](../../benchmarks/results/20261208-ie-026/successor-layer-fourteen-out-causal-overlay.patch)
keeps the QKVZ substitutions and replaces only the six disputed output
rows under their separate certificate. The observer checks the original
input and stock output fingerprints before substituting a row and checks
that all neighboring rows are unchanged.

The [composed block-14 output replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn14-out-causal.json)
cleared the block-14 divergence. The independent checkpoint comparison
still found four block-15 QKV word differences across three matched rows.
The [block-15 sealed QKV replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-qsa15-qkv-causal.json)
restored exact decoder exits through block 15. Local output differences
at block 15 were absent after tensor-parallel reduction on this witness.

The [sparse exit sweep](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-sparse-tail.json)
put the first subsequent unequal exit at block 16, positions 54 and 55.
The [boundary capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn16-boundary.json)
and [checkpoint reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn16-independent.json)
certified fourteen QKVZ stock word differences across seven rank-local
rows with byte-identical inputs. The
[sealed QKVZ intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn16-qkvz-causal.json)
cleared the exit difference at position 55 and aligned all eight focal
inputs to the output projection. The
[independent output certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn16-post-qkvz-out.json)
then found four output word differences across three rank-local rows.
The scoped projection replay did not capture incoming GDN state.

The mixed arm of the subsequent output replay hit the 16 MiB capture
guard at the block-17 exit. The guard reported 16,768,040 bytes used
with 16,384 requested. Endpoint restoration and streaming smoke passed.
The retry omits block-16 decoder-input and attention-input snapshots
while retaining the carried inputs, the sealed QKVZ and output
operands, and the earlier exit checks.

The [live staged GDN holdout](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn-staged-holdout.json)
used held-out block-17 and block-18 checkpoint shards for QKVZ and
output. Each solo and mixed rank-local projection matched independently
rounded BF16 over all focal words, 262,144 total. The corresponding
operands and effective outputs also matched across placements. The
earlier substitutions, focal and peer geometry, and observer-off
responses passed their frozen controls. The measured decoder exits
through block 18 and emitted IDs agree. Full raw logits remain unequal.

The event timings in this receipt include first-use effects. In particular,
the first solo output projection measured about 642 ms per rank. The
block-18 warm observations were about 66–84 µs. Neither figure includes
full request cost, and this replay does not establish production readiness.
The [isolated prepared panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn-family-device.json)
provides matched warm comparisons against eager dense BF16.

## Sealed successor vocabulary parity

The block-21, block-27 and block-31 HyperConnection corrections address
distinct low-rank rows after identical normalized inputs. The
[block-31 causal receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-staged-hc31-causal.json)
shows exit parity through block 36 and another exact match at blocks 38
and 39. Block 37 still differs at position 56. The
[final-boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-staged-block37-final-boundaries.json)
found exact final-mixer inputs, final sample states and LM-head inputs
despite unequal rank-local vocabulary logits on all four positions.

The [checkpoint calculation](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-vocabulary-independent.json)
certifies all 993,280 rank-local BF16 words on the matched M4/M8
successor inputs. Stock solo and mixed differ at 321 words. The
[sealed intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-vocabulary-causal.json)
replaces the same four focal vocabulary rows on each rank in both arms.
Full gathered raw target logits and emitted IDs match. The replay kept
the frozen upstream activations, prior substitutions and observer-off
responses. The mixed run left the peer vocabulary rows byte-identical.
Both arms restored experimental streaming and relinquished the lease.

This result covers the authenticated forced-history witness. The
fixture-derived rows establish causality and supply an arithmetic
reference. The next qualification gates are a live-computable candidate
with measured cost, a held-out history with genuine peer placement, and
an independent diagnosis of the transient block-37 exit. Broader
production qualification remains outside this continuation.

### Block 37 shared-expert boundary

The paired observer replay reproduced exact final gathered raw logits and
the transient block-37 output difference at position 56. Identical
shared gate/up inputs diverged at the packed gate/up projection on rank 1.
The difference reached that rank's shared down input, shared down output,
and shared contribution. Router output and routed output before combination
matched on both ranks. The combined expert result differed on both ranks.
Carried residual and injection matched at block 37 and the block output
matched again by block 38. Both guarded arms restored health and completed
a streamed inference check.
[Boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-block37-mlp-boundaries.json)

The [independent checkpoint reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-shared37-independent.json)
checked 4,096 BF16 outputs across the four positions and both ranks.
The stock mixed arm matched every exact output. The stock solo arm
differed by one word, at rank 1 position 56. The operand-capture run
reproduced the prior full boundary receipt byte for byte and passed
the frozen control, health, stream restoration and lease checks.
This supplies an independent reference for the observed drift.
Its correction has yet to be replayed against the downstream block
exit or tested on a different history.

A [guarded one-row causal replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-shared37-causal.json)
replaced the solo rank-1 position-56 projection output after the stock
tap. The shared down path, combined expert result and block-37 exit
became byte-identical on both ranks. The stock tap retained its one-word
difference, the already exact raw target and draft logits stayed exact,
and the restored endpoint passed its stream probe. Together with the
other exit receipts, all measured decoder exits now match on this forced
history. The sealed substitutions establish causality on that history.
A live shared-projection candidate and an independent request history
remain qualification work.

### Independent history with real peers

The [first stock holdout](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-stock.json)
used separate C# and event-processing prompts under TP2 DFlash2.
Both peer orders produced three genuine two-owner M8 verifier packets
per rank. Stock solo and paired returned different tokens, text and
logprobs for both prompts. The observer reproduced every returned
position across its off/on/off bracket. The first event-processing
packet at positions 45–48 has identical token-input, seed and proposal
fingerprints in solo and in both mixed placements. It is the matched
verifier witness. The dictionary packet's input fingerprint already
differs at its corresponding first verifier call, so that case requires
earlier localization and cannot serve as an identical-input comparison.

The [focused event trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-event-trace.json)
reproduced stock positional wires and the authenticated positions 45–48
in both placements. On both ranks, decoder blocks 0 through 6 matched
and block 7 was the first unequal exit. All 33 exits from block 7
through block 39 differed, as did the final raw target logits. The
boundary narrows the next check to block 7. The stock trace alone does
not distinguish a main QKV projection mismatch from a state, attention,
or MLP mismatch inside that block.

The [independent QSA7 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-independent.json)
authenticates the loaded checkpoint shards and identical BF16
projection operands across all four focal rows. In each mixed placement
the packed main QKV differs from solo by three words on each rank.
The independent rounded reference differs from solo by one word and
from mixed by five words across ranks. This reproduces the same
projection family on an independent request. Prior carried state
and QSA inputs matched. Main-query and attention differences
reach the block exit at position 47. The local output projection
also differs at positions with matching projection inputs, so QKV
correction alone cannot establish output-projection invariance.
The captured full verifier comparison matched the earlier stock trace.

The [live prepared QKV replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-candidate.json)
computed all four focal rows against their independent certificate in
both solo runs and both genuine mixed placements. It retained every
peer row. Matching by authenticated history and positions allowed
the second mixed packet to move from stock step 10 to candidate step 12.
The correction cleared all measured reduced block-7 boundaries and
made block 7 exact across placements. The local output projection still
differed, while its reduced result matched. Block 8 became the first
unequal exit at positions 45 and 46, and mixed raw logits still differed.
The sampled tensor hashes varied even between the two exact solo logit
runs. The meaningful accepted-token fingerprints and counts matched
on all four selected packets. Warm prepared-device timing was
0.108–0.116 ms per rank, with cold first calls about 16.7 ms.
This timing excludes plan construction and is not serving throughput.
Both observer-off wires and the restored endpoint stream passed.

With live QSA7 correction retained, the [block-8 GDN capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn8-independent.json)
reproduced the guarded decoder and raw-logit comparison. Block-7
residual, injection and carried block matched. On identical input
rows, the packed GDN8 QKVZ differed at eight BF16 words across both
ranks per mixed placement. The independent reference differed by
five words from both stock solo and stock mixed. These projection
differences precede the visible rank-0 convolution and recurrent
differences. Local GDN output projection also differed by five
words on the rows whose projection inputs matched. The three
unequal-input rank-0 rows cannot attribute their larger output
differences to that projection. This supports testing a combined
input and output projection policy alongside downstream state
checks while holding the existing live QSA7 correction exact.

The [combined live GDN8 candidate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn8-candidate.json)
matches 262,144 independently certified output words across both
projections, ranks and all four placements. Peer rows stayed exact.
It restored the observed convolution and recurrent boundaries as well
as the reduced attention result. The previous unequal block exit at
positions 45–46 narrowed to position 45, where the MLP input is the
first remaining measured unequal boundary after attention. Mixed raw
logits still differ. The solo repeat, selected accepted-token records,
observer-off wire and endpoint stream passed. The remaining position
requires tracing the attention-to-MLP transition, including its
HyperConnection inputs and outputs.

The [block-8 MLP HyperConnection trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-hc8-independent.json)
first differs at the packed down projection on position 45 in both
peer placements and both ranks. The residual, attention result,
injection input and normalized operands matched. The independent
checkpoint reference matched solo exactly and differed from mixed by
one packed BF16 word per rank. The injection output remained exact.
SiLU and HC-up then received different inputs at position 45. HC-up
matched across all other positions with identical inputs, though some
of those stock results differ from independently rounded BF16. The
trace reproduced the prior GDN8 candidate results, so a causal test
can correct the scoped HC-down output with the other paths fixed.

The first live HC-down intervention failed closed at descriptor
admission before it changed the focal HC output. The installed
staged certificate admits K2048 and N divisible by 64. This packed
HC projection is K8192/N272. The guarded failure restored the
experimental stream and released the lease. The follow-up uses the
existing exact-fused K8192/N256 descriptor on the low-rank block.
It retains the stock 4 injection and 12 padding columns and checks
the resulting full packed output against the independent certificate.

The [exact-fused HC8 replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-hc8-candidate.json)
reconstructed the certified packed output while leaving injection,
padding and all other rows exact. The upstream GDN8 operands
and corrected outputs matched the prior run. Blocks 0–8 now match on
the independent history in both genuine peer placements, and the
first unequal exit moved to block 9 at position 45. Mixed raw logits
still differ. The selected accepted-token records, solo repeat,
observer-off wire and endpoint stream passed. The next experiment
should group the already authenticated GDN and QSA operation families
over a bounded block range, using intermediate certificates to distinguish
repeated projection drift from a distinct failure.

### Grouped held-out projection family

The [blocks 9–16 family panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-family-9-16.json)
applied 16 checkpoint-bound projection sites with identical prepared
arithmetic across the two solo controls and both genuine peer
placements. All 1,998,848 recorded BF16 outputs passed the independent
certificate. The complete decoder now matches through block 16, and
the first unequal mixed exit moved to block 17 at positions 45, 46
and 48. Raw target logits remain different, while selected accepted
tokens and repeat-solo raw target logits matched. Rank 1 block-9
output-projection operands differed in both mixed placements and the
independently computed results differed accordingly. Their difference
did not propagate to a block exit. All other measured family operands
and outputs matched. The observer-off wire and restored endpoint
stream passed. The tail remains open, and the bounded family approach
is supported for the next panel with the existing state and output
guards.

The [extended tail panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-family-tail.json)
passed 7,733,248 independent BF16 word checks over the 62 projection
sites in blocks 9–39. It preserved both real mixed placements,
peers, frozen off wires, and restoration. Exact decoder equality now
extends through block 19. The first unequal exit is block 20 at
position 45. Both captured GDN20 projections have exact inputs and
computed outputs across placements, so the next trace must examine
the remaining state and attention-to-MLP transition inside block 20.
Mixed raw logits still differ. The solo raw-logit repeat and selected
accepted-token records match.

The [block-20 transition trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-hc20-independent.json)
reproduced all 496 dense-family receipts and the preceding raw-logit
comparison. The GDN convolution, recurrent and reduced output
boundaries matched after the existing projection corrections.
Both MLP HyperConnection projections and the resulting MLP input
also matched. The first measured unequal effective boundary was the
MLP output at position 45 on both ranks and in both mixed placements.
A rank-local stock output-projection tap differed before the already
qualified correction. The next check must separate shared and routed
expert contributions under the frozen input and placement conditions.
The original experimental stream and lease were restored.

The [held-out block-20 expert capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-moe20-independent.json)
preserved the dense family and localized the first effective difference
to rank 1's shared gate/up output at position 45. The mixed stock
projection matched independently rounded BF16. Solo differed by one
word on the identical operands. The shared down input and shared result
then differed, while the router, selected experts and routed contribution
before combination matched. This is the same operation family as the
frozen block-37 shared gate/up witness. The CPU reference also identified
a same-on-both-arms rounding difference at rank 0 position 48. That word
is outside the position-45 causal correction scope. The original endpoint
stream passed and the research lease was released.

The [live shared gate/up correction](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-moe20-candidate.json)
substituted only rank 1 position 45 using the independently certified
prepared result and preserved rank 0, other focal rows, peer rows,
routing, and the dense family through block 20. The block-20 exit is
now exact across both genuine mixed placements. The first unequal exit
moved to block 21 position 47. The selected accepted-token records and
repeat solo raw logits still match, while mixed full raw logits differ.
Warm device-event measurements for the prepared shared projection
were 0.093–0.098 ms on rank 1. The first invocation took 7.94 ms.
These timings exclude plan setup and do not measure serving speed.
The stock observer-off control, endpoint stream and lease checks passed.

The [grouped HC tail trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-hc-tail.json)
held the block-20 candidate and dense family fixed. The first observed
effective block-21 change is rank 0's shared gate/up output at position
47. Routing, the routed contribution and the measured block-21 HC
transition matched. The HC27 and HC31 captures include different
normalized inputs on positions 47–48, so their larger output differences
cannot establish independent HC drift there. Their exact-input rows
remain available as controls. The next decisive test authenticates and
replays the block-21 shared operands. Both the endpoint stream and
lease checks passed.

The [block-21 shared projection candidate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-moe21-candidate.json)
reproduced the independent full gate/up result from its live inputs
in all four placements. Solo stock differed by one output word at
rank 0 position 47. Both mixed placements matched the exact row.
The scoped live correction preserved other rows, stock routing and
the routed contribution, and cleared block 21. The first remaining
unequal exit is block 22 at position 47. The full mixed logits still
differ. Warm prepared execution measured approximately 0.098–0.102 ms
per rank-0 projection, excluding setup. The observer-off wire,
experimental stream and release checks passed.

The [block-22 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block22-independent.json)
reproduced the fixed family receipts and located another shared gate/up
mismatch. Rank 0 stock solo differs from the independent reference by
one word at position 47. Both mixed placements match that reference.
The difference reaches the shared contribution and the block exit.
Rank 1 also has a separate one-word mixed error at position 48.
It changes the shared down input without producing a measured block
exit difference at that position. The reduced attention and MLP
HyperConnection boundaries matched. The repeated descriptor across
blocks 20–22 and the frozen block-37 witness support testing a grouped
shared gate/up candidate with per-site independent evidence and a
strict raw-logit gate. Endpoint restoration and lease checks passed.

The [grouped shared gate/up sweep](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-shared-tail-candidate.json)
extended exact staged execution across blocks 22–39. Independent
checkpoint-backed certificates covered 8,028,160 BF16 output words across
the combined 80-site projection sweep, both ranks, and four placements.
Stock drifted on identical inputs at six tested shared gate/up sites
(blocks 22, 25, 26, 31, 32, and 38). The two natural eight-row mixed
placements now match solo at every recorded decoder block exit. Both
still differ in full raw target logits. The repeat solo logits and all
accepted wire records match. The observer-off control, restored
experimental stream, and released lease were verified. The next
discriminator compares final normalization and vocabulary-head operands
before applying the existing staged vocabulary reference to this witness.

The [passive final-mixer and vocabulary trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-head-arithmetic.json)
reproduced the prior decoder, observer-off, and accepted-wire receipts.
The final mixer inputs, multistream output, sampled state, and the
vocabulary input matched at every focal row on both ranks. The first
recorded mismatch was the rank-local vocabulary projection. Each
eight-row placement differed from four-row solo by 155 BF16 words on
rank 0 and 153 on rank 1. An FP64 interval-certified reference using
the authenticated checkpoint shards covered all 993,280 output words.
Stock solo differed from that reference at 287 words across the two
ranks. Each mixed placement differed at 163. Solo repeat preserved its
original differences. The original experimental endpoint returned
health 200, passed its streaming smoke, and released the lease.

The [head staging driver](../../benchmarks/results/20261208-ie-026/stage_heldout_head.py)
clones the sealed shared-tail scratch run into an empty directory
and adds passive head receipts. With the passive run and its
[arithmetic receipt](../../benchmarks/results/20261208-ie-026/assess_heldout_head_arithmetic.py)
as inputs, the driver can stage one optional focal substitution using
the existing tiled vocabulary implementation. The candidate authenticates
loaded weights, focal input, and the stock output at each previously
observed placement before replacing output. The
[live grader](../../benchmarks/results/20261208-ie-026/assess_heldout_head_candidate.py)
checks the final mixer, stock head, peer rows, and the original raw-logit
gate independently of the live kernel's self-reported result.

The [live vocabulary intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-head-candidate.json)
matched the independently certified output on both ranks in all four
placements while preserving every peer row. All four gathered raw-logit
rows are now byte-identical between solo, both natural mixed placements,
and repeat solo. Accepted tokens and counts, the original observer-off
wire, and all recorded decoder exits passed. The experimental endpoint
passed health and streaming after restoration. The research lease
was reacquired and released.

Full sampler backing-tensor hashes still differ, including between
the two solo repetitions. Each observation has three consumed tokens,
one reject, and an identical accepted-prefix HMAC. The verified serving
image contains `rejection_sampler_utils.py` SHA-256
`bf1f3bdc9c9b9d6ff76b9fd5dd8127d54ad6a82e4ecfb10ba963b5dddb9f7b78`.
That implementation allocates a four-column buffer with `new_empty`;
the consumed length is tracked separately. The receipt proves exact
consumed slices. It retains the full backing-tensor mismatch as evidence.
This is one natural held-out request and one authenticated verifier
packet. Sampling-distribution, general serving performance, and
production qualification remain open.

## Second natural verifier witness

The [stock C# dictionary trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-stock.json)
uses positions 46–49. At positions 44–47 the first solo and mixed
packets have different input-token HMACs despite matching proposal,
position and seed HMACs. Positions 46–49 preserve the focal tokens,
proposal and seed across two genuine eight-row placements and two
solo observations. Both ranks mix exactly the same peers as in the
frozen stock bracket. The observer preserved that bracket's output
and the experimental endpoint passed restoration.

Both mixed placements first differ at block 0 on positions 46 and 49.
All 40 recorded exits and the gathered raw logits then differ.
The accepted wire agrees, and the solo repeat is exact at all exits
and full raw logits. This second natural request has its own upstream
frontier. The earlier event-processing intervention was admitted only
on its original witness and supplies no qualification for these rows.

A December 16 topical review identified an open Qwen3.6 DFlash2 report
that distinguishes state routing and recomputation from geometry-dependent
arithmetic on its CUDA configuration. Its matched probe design is
relevant to the pending state-history comparison. The ROCm MI350X
batched-GEMM report is a geometry control lead on a different GPU and
operator. AITER's deterministic unified-attention decode option targets
its own attention kernel. None has demonstrated coverage of the current
gfx1201 block-zero witness or the BF16 vocabulary projection.
[vLLM #62851](https://github.com/vllm-project/vllm/issues/62851)
· [PyTorch #192420](https://github.com/pytorch/pytorch/issues/192420)
· [AITER #6876](https://github.com/ROCm/aiter/pull/6876)

The [block-zero frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-frontier.json)
reproduced the stock trace with 144 additional boundary receipts.
The attention HyperConnection normalization, down projection, SiLU,
up projection, and GDN inputs all match. The GDN return first differs
at positions 46 and 49 on both ranks in both mixed placements.
The subsequent MLP boundaries carry the difference. All measured
block-zero boundaries match the second solo execution. A negative
control that changed the focal input identity on both ranks was
rejected by the matched-history gate. The original endpoint passed
health and streaming, and the lease was independently reacquired
and released after the frontier run.

Use the existing GDN projection and recurrent-state tracing path
on the sealed C# packet. Establish equivalence of the packed QKVZ and
BA projections, the convolution and recurrent entry state, and the
pre-output-projection operand before selecting an arithmetic repair.
The equal GDN input here does not establish equality of its state.

The [GDN internal trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-gdn.json)
reproduces the complete stock block-zero frontier and pins the native
Triton state reads for all four focal placements. Each rank read the
same convolution history window and the same recurrent state in solo
and mixed execution. The read indices were checked against physical
bounds and the authenticated per-request query offsets. QKVZ, BA,
split QKV and gates, post-convolution values, recurrent outputs, the
Z input, and gated normalization all match for every focal row.
Only the GDN output projection differs at positions 46 and 49.
The repeat solo remains exact. This excludes carried-state drift as
the source of this particular projection mismatch. The stock head,
peers, and endpoint restoration checks remain part of the evidence.

The [independent output-projection replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-gdn-out.json)
authenticated the rank-local BF16 input and the K2048/N2048 checkpoint
weight shard. All four focal input rows match across both mixed
placements and both solo observations. CPU interval certification
covered 8,192 BF16 output words per rank for these shared operands.
Before reduction, rank 0 differs from solo by two words at position
46 and one at position 49 in each mixed placement. Rank 1 is
bit-identical across placement. The reduced output fingerprints
match the original GDN return evidence. This places the observed
mismatch in the rank-local projection, before the collective.

On rank 0, solo differs from exact by two words and each mixed
placement by three. Rank 1 differs from exact by one identical word
in every placement. Preserve these distinctions when testing a live
intervention. Exact stock equivalence to either arm would leave the
other arm's placement-dependent result unexplained. The next
descriptor-scoped intervention can substitute only rank 0 positions
46 and 49, preserve rank 1 and all other rows, and test whether the
block-zero exit clears under the original raw-logit gate. The
experimental endpoint and exclusive lease were restored and verified.

### Block-zero causal reproduction

Generate the private projection plan with the output replay grader's
`--plan` option from the restored, captured GDN output run. Stage the
guarded intervention from that same run using `stage_heldout_head.py
OLD NEW --stock-dictionary-gdn-apply PLAN`. Keep the plan in private
scratch. Before acquiring the research lease, verify the staged
`target/inputs.sha256` and call the existing resident runner's
`preflight(NEW, 1)`. The worker reserves pre-existing observer JSON
for captured evidence, so the staged reference uses a manifest
filename. An altered reference byte is rejected at staging.

The intervention verifies live token and seed HMACs from the captured
device packet, proposal identity, weights, focal input and the original
stock projection. It writes only positions 46 and 49 on rank 0 before
the existing tensor-parallel reduction. The candidate grader compares
every other local row and native state read against the sealed
predecessor and evaluates the full raw-logit gate independently.

The [live rank-0 causal run](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-gdn-candidate.json)
made the reduced GDN output exact across both mixed placements and the
repeat solo. Block zero is now exact at position 46. At position 49,
the first remaining difference is the MLP HyperConnection down
projection on both ranks, with matching combine, residual, and
normalization inputs. The difference then reaches SiLU, up projection,
MLP input, and the block-zero exit. The mixed full-logit gate remains
unequal. Accepted tokens and counts, the observer-off wire, and the
repeat solo full logits matched. The original experimental endpoint
passed health and streaming after restoration, and the lease was
reacquired and released.

The first launch failed before its measured panel because the runner
classified a staged JSON filename as stale evidence. After endpoint
restoration, the manifest filename and explicit pre-lease preflight
cleared that gate. The failed attempt changed no measured evidence.

The [packed MLP HyperConnection capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-hc.json)
reproduced the causal GDN result with its original verifier history and
observer-off wire. The normalized input and checkpoint-packed K8192/N272
weight matched in both solo and both mixed placements. The independent
reference certified 1,088 BF16 result words per rank. Stock solo and
repeat solo were exact. Each mixed placement differed by one low-rank
word at position 49 on each rank. The four injection columns and twelve
padding columns were byte-identical to the reference. The capture
therefore supports a position-49 causal substitution of the 256
low-rank columns before SiLU, while preserving every native injection,
padding, and other row. The original experimental endpoint passed
health and streaming, and its lease was released.

The [live position-49 HC substitution](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-hc-candidate.json)
reconstructed the packed result independently from the stock capture
and the reference. Every block-zero boundary and exit now matches
across the four placements, including the two genuine mixed batches.
The GDN and native state evidence remains exact. The first unequal exit
moves to block 1 at positions 47–49 on both ranks. Full mixed raw logits
still differ. The repeated solo logits, consumed wire, and observer-off
positions match. The original experimental service passed health and
streaming after restoration, and the lease was reacquired and released.

The [block-one trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block1.json)
holds both causal block-zero interventions fixed. The carried
residual, block, and injection match, as do the pre-PLE state and
looked-up embeddings. The first differing observed operation on
both ranks is the packed PLE K/V projection at positions 46–49.
Key values differ at all four positions, and the value branch
differs at position 47. The gate, convolution input, and PLE return
then differ at position 47. Later attention and MLP differences
require new observation after an authenticated PLE correction.
The repeat solo, accepted wire, and observer-off controls remain
exact. The experimental endpoint passed restoration and its
research lease was released.

The [independent PLE replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-ple.json)
reconstructed the merged K2048/N10240 checkpoint weight and
authenticated each stock frame against the live projection boundary.
It certified 40,960 BF16 words per rank for the same four input rows.
On each rank, both mixed placements differ from solo at seven key
words and one value word. Relative to the independent reference,
each solo has two unequal key words and each mixed placement has
six unequal key words and one unequal value word. The stock solo
repeat matches exactly. This extends the earlier
[large-prefill PLE-family evidence](../../benchmarks/results/20261208-ie-026/a12-layer1-ple-projection-plan.json)
to natural small-batch DFlash2 verification on this checkpoint.
The prepared private reference covers all four focal rows and can
be applied before the gate with peer rows unchanged. Causal closure
of the PLE return and block-one exit remains to be measured. Endpoint
health, streaming, and lease release passed after the operand capture.

The [partial causal PLE panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-ple-partial.json)
applied independently certified packed rows on both ranks in solo
and the first eight-row mixed placement. The reference, peer rows,
block-zero exit, effective K/V, gate, convolution input, and PLE
return are exact across those two placements. Block 1 attention
input still differs at position 48 and attention output differs at
positions 48 and 49. The replay clears position 47 at the block-one
exit for the measured pair. A negative test flipped one byte in
the rank-1 arithmetic archive and was rejected at staging.

The panel aborted at the reversed wave when the exact stock
packet-step and geometry guard disagreed with live admission. The
run retained its partial receipts. The reversed placement, repeat
solo, observer-off after wave, and full raw-logit gate are ungraded.
The original experimental endpoint passed health and streaming
after restoration, and the lease was released. The next diagnostic
records hashed owner inputs and query layout on the rejection while
keeping the existing stop rule.

The [rejection trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-ple-geometry-rejection.json)
reproduced the stop with both ranks reporting the same eight-row
packet. It has the expected physical split `[0, 4, 8]`, but its
second slot covers positions 44–47, whereas the target verifier
fixture covers 46–49. Its ordered focal and peer token/proposal
HMACs, positions and layout match predecessor packet 10 exactly.
It arrived at packet 11 in the intervention. This proves the
ordinal shift for the preceding packet and leaves the later
target packet's arrival and identity unverified. The next
admission change must distinguish packet ordinal from placement
identity, skip the known non-target packet, preserve the sealed
focal and peer identities, and require both mixed placements plus
the solo repeat before grading. The restored endpoint passed
health and streaming, and the lease was released.

### Dictionary verifier admission by sealed placement

The placement manifest records the original order of the two solo
observations and the two mix orientations. Each entry binds the
full ordered token, seed and proposal HMACs for all owners, the
positions and query offsets, the row count, and the eager graph
mode. The scheduler's execution ordinal is kept in all live
receipts, while the stock and exact references are looked up by the
authenticated placement. An unrelated packet cannot consume a
placement. The drain requires all four placements and the CPU
grader checks each complete packet on both ranks against the sealed
manifest. A CPU negative control rejected a changed peer seed
while admitting the exact same oriented placement at a shifted
ordinal. The independent replay still checks the original operands
and stock projection before any substitution.

The [complete sealed-placement replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-ple-sealed.json)
admitted actual steps 1, 7, 12, and 17 against control steps 1, 7,
11, and 15 on both ranks. The earlier non-target packet did not
consume the reversed placement. The two eight-row placements retain
their original opposite orientations and matched peers. All four
PLE substitutions matched the independent reference and preserved the
native peer rows. Both block-zero interventions and consumed GDN
states reproduced. Effective PLE K/V, gate, convolution input,
and PLE return match across all placements. In both mixed placements
the next divergence is block 1 attention input at position 48,
followed by an unequal block-one exit at positions 48 and 49.
The mixed full logits remain unequal. The accepted wire, solo repeat
full logits, and observer-off controls match. Endpoint health and
streaming passed after restoration, and the lease was released.

The [block-one attention HC capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-attn-hc1.json)
reproduced the sealed PLE and block-zero interventions. The attention
mixer input and normalized input match. With identical operands, the
packed down projection differs by one low-rank BF16 word at
position 48 on each rank. The four injection and twelve padding
columns match. The independent reference certifies 1,088 packed
output words per rank. Both stock geometries differ from that
reference at one word on position 48. The up projection's input
at that position differs after SiLU. The up projection also differs
from its corresponding independent reference by three words in
solo and two in mixed. The comparison at position 48 uses distinct
up-projection inputs and therefore cannot establish an independent
placement-dependent failure in the up projection. The guarded
down-only substitution holds native injection, padding, and other
rows fixed to isolate the downstream effect.

The [live block-one attention HC intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-attn-hc1-candidate.json)
restored the attention input for both mixed placements and both
solo observations. The captured HC up-projection inputs and outputs
then matched byte-for-byte across all placements. The rank-1 GDN
local output projection still differs at position 48, while the
projection after tensor-parallel reduction and the attention return
match. The block-one MLP input also matches. The subsequent block
exit remains unequal at positions 48 and 49 on both ranks, leaving
the MLP path as the next independent discriminator. The mixed full
logits still differ. The accepted wire, repeated solo logits, sealed
peer identities, and observer-off controls pass. The original
endpoint passed health and streaming after restoration, and the
lease was reacquired and released.

The [block-one MLP trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-mlp1.json)
held the exact attention correction and all predecessor controls.
Router inputs, logits, and the routed output before combination
match in both mixed placements. The shared expert's gate/up
projection is the first unequal output with identical inputs.
Solo has one unequal BF16 word at each of positions 48 and 49 on
rank 0 and positions 46 and 49 on rank 1. Both mixed placements
match the checkpoint-backed gate/up reference for all four rows.
The shared down input, output, and shared expert result carry those
differences. The combined output differs at positions 48 and 49.
The shared gate remains exact. Top-k selections were outside the
observed modular tap for this installed route. The routed aggregate
itself was directly compared. The raw shared captures and checkpoint
weights also certified the down and gate paths under their actual
operands.

The [live shared gate/up correction](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-mlp1-candidate.json)
substituted only positions 48 and 49 on rank 0 and positions 46 and 49
on rank 1. It preserved all other local and peer rows. In the two
mixed placements, the shared down input and output, the shared
expert result, the routed result, and the combined block-one exit
all match solo. The first difference moves to block 2 at positions
46, 48, and 49 on both ranks. The accepted wire, observer-off controls
and solo repeat full logits remain exact. Mixed full raw logits
remain unequal. The original experimental endpoint passed health
and streaming after restoration, and the research lease was
reacquired and released.

The [sealed block-two frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2.json)
reproduced the full predecessor receipt. Both four-row solo
observations match across all observed block-two sites. Both
eight-row mixed placements keep the block entry, carried injection,
attention HyperConnection, and GDN attention input exact. The first
unequal output is the GDN QKV tensor at positions 47–49 on rank 0
and position 48 on rank 1. Each mixed placement reproduces the
same signature. The GDN return and block exit differ at positions
46, 48, and 49 after output reduction. The accepted wire and
observer-off controls pass. Mixed raw logits remain unequal.
The experimental endpoint was restored, passed health and streaming,
and released the lease. This trace localizes the first difference.
The next discriminator is a checkpoint-backed comparison of the
packed projection operands and outputs in the same sealed placements.

The [checkpoint-backed QKVZ comparison](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2-qkvz.json)
confirmed that the authentic packed projection receives identical
BF16 focal inputs across all four placements. Loaded weights matched
both reconstructed checkpoint shards, and the raw slices reproduced
the separately observed attention-input, QKV and Z hashes. The CPU
certificate resolved all 49,152 rounded output words. Stock mixed QKV
differs from solo in five words on rank 0 and one on rank 1. Both
geometries differ from the independently rounded reference by at
most one BF16 word distance per element. On each mixed placement,
stock has four QKV words off reference on rank 0 and three on rank 1.
Each solo placement has two off reference per rank. All Z words match
the reference. The sealed predecessor and verifier receipts reproduced
exactly. Health and streaming passed after endpoint restoration, and
the lease was released. Use a guarded QKV-only intervention next to
separate the projection contribution from convolution or recurrent
history effects and local GDN output projection drift.

The [QKV-only intervention receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2-qkv-partial.json)
records a failed full-control gate and the independently checked
partial result. The live substitution reproduced the CPU QKV on
both ranks and preserved stock Z and peer rows. The first solo and
first mixed placement retained the exact frozen block-zero state
coordinates and contents. In that pair, rank 0 first diverges at
convolution at position 46. Rank 1 matches through gated normalization
and first diverges at its local output projection at positions 46,
48 and 49. The block-two exit and mixed raw logits still differ.
The later mixed and repeat-solo placements retained their sealed
roles and identical state bytes and history windows, but changed
physical block indices. Their numerical results remain diagnostic.
The full grader still rejects those changed indices. The first
pair is enough to prioritize a passive rank-0 history read and
a checkpoint-backed rank-1 output projection capture. Endpoint
health and streaming passed after restoration, and the lease
was independently reacquired and released.

The [split GDN capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2-split.json)
reproduced the first solo/mixed pair with its frozen block-zero
state coordinates. Rank 0 read the same layer-two physical slot
and accepted-relative window in that pair. The consumed history
differed by exactly two BF16 words, both in the middle of the three
history columns. The full slot differed by 4,097 words, so copying
the whole slot would overwrite unrelated state. The two consumed
words are a candidate cause for the surviving convolution drift.
The passive trace does not establish their producer or causal effect.

On rank 1, the captured output GEMM inputs matched the normalized
output and each other across all placements. The loaded weight
matched the exact checkpoint shard. The independent CPU reference
certified all 8,192 rounded words. Mixed stock differed from solo
in four words and from the reference in six, at up to two BF16
representable steps. Solo stock differed from the reference in four
words. The second mixed placement and repeat solo reproduced the
corresponding arithmetic signatures under the already recorded
physical-index limitation. Both findings support separate causal
interventions, with a masked history substitution and native shadow
check on rank 0 and a rank-local output substitution on rank 1.
The full four-placement gate is still open. The original experimental
endpoint passed health and streaming and the research lease was released.

The [split causal replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2-split-apply.json)
restored all four frozen predecessor controls, including the exact
native block-zero cache indices. The rank-zero compact unmodified
shadow matched the native convolution output and written cache.
Patching only the two authenticated consumed history words in the
shadow made the convolution result exact across placements. The
native cache write and peer output were preserved. The independent
rank-one output substitution made its effective local output exact
across placements and preserved peer rows. Rank zero still differs
at the recurrent output at positions 48 and 49, despite exact
convolution. The reduced GDN result and block-two exit now differ
only at position 49. Accepted output and solo repeat logits match.
Both mixed full raw logits remain unequal. Endpoint health and
streaming passed after restoration, and the exclusive lease was
released. The next discriminator is the actual rank-zero recurrent
read and core operands under this repaired convolution geometry.

The [native recurrent-entry receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2-recurrent.json)
reproduced the repaired boundaries and raw-logit results in all
four placements. The first solo and mixed placements read the same
physical recurrent cache slot, 29, with the same accepted count.
Both mixed placements received byte-identical Q, K, V, A, B, decay
and bias operands compared with solo. Their saved FP32 state differed
in the same 32,548 words, concentrated in two value heads. Head 8
differed in 16,164 words and head 9 in 16,384 words. The largest
absolute state delta was 0.00036153197288513184. The solo repeat
reproduced the original state exactly after physical slot relocation.

The installed `fused_sigmoid_gating.py` source has SHA-256
`430abe3e578b7c849f89b73835737ba6faf8d7ae6dacffaaaa306b6fc12883a5`.
It selects the accepted-token column minus one and maps value heads
8 and 9 to query/key head 4. One of the two previously measured
consumed convolution-history words belongs to key head 4. This
makes the producer of that head's saved state worth tracing. The
head correspondence does not establish producer causality.
Raw state and operands remain private on ai-deploy. Mixed full
logits remain unequal. Endpoint restoration passed health and
streaming, and the lease was released.

The [two-head recurrent intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block2-recurrent-apply.json)
reproduced all four predecessor controls and exact focal and peer
placement. The unmodified compact shadow matched native output and
all eight native state writes. Substituting just the two certified
rank-zero state heads in the shadow reproduced the full solo
initial-state digest and made the effective recurrence and gated
normalization exact in both mixed placements. Peer output and live
cache writes matched stock. Rank zero still has local output GEMM
drift at positions 47 and 49, but the reduced output and block-two
exit are byte-identical. Block 3 is now the first unequal exit in
both mixed placements. The accepted wire and repeat solo raw logits
agree. Both mixed raw-logit comparisons remain unequal. The original
experimental endpoint passed restored health and streaming, and
the exclusive GPU lease was released. This intervention establishes
causality for the observed consumer without identifying the producer
responsible for the earlier saved-state difference.

The [block-three QSA and MLP trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block3.json)
reproduced the native state read, recurrent intervention, exact
block-two exit, and all original verifier controls. Block-three
attention HyperConnection inputs and outputs agree in all placements.
Its packed down projections match the checkpoint-backed reference.

Rank 0's packed QKV matches the CPU certificate in all placements.
Its first unequal recorded boundary is the ungated sparse attention
result at positions 46–49. Recorded selected indices and normalized
main queries match. The values read from the paged KV cache were
outside this capture. Rank 1's first difference is one packed V
word at position 48 with identical projection inputs. Both solo
observations match the independent reference. Each mixed placement
differs from it at that V word. The changed output projection and
MLP inputs are downstream and do not isolate another projection
defect. The next causal bracket can pair a one-word rank-one V
intervention with a rank-zero capture of resolved selected K/V
bytes and attention metadata using the existing QSA replay tools.
Mixed raw logits remain unequal. Original endpoint health and
streaming passed, and the research lease was released.

The [V-only substitution and cache read](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block3-cache.json)
made current packed QKV exact across all four placements. In both
mixed placements and on both ranks, the consumed FP8 key and value
bytes differ from solo at **only logical token 45**. The selected
tokens, their order, and the main queries agree. The repeated solo
placement reproduces the original cache bytes and attention output.
The first capture's scheduler offset was two greater than the
sealed verifier position. The grader binds each captured row to
the independently authenticated positions 46–49, verifies causal
selection bounds there, and preserves both position concepts in the
stager for later runs.

An independent FP64 attention calculation using the captured FP8
bytes also differs after BF16 rounding at all four positions, with
25–115 changed words on rank 0 and 35–641 on rank 1. The native
results differ by 23–113 and 30–632 respectively. FP64 and native
have different rounding, so the FP64 calculation establishes
sensitivity to the cache operand rather than native parity. The
loaded `amd/ops/qsa.py` SHA-256 is
`9c446db0ffaca7e4cace86c53f8cf2e21469ad5dc429ddeeef105345bc760343`.
The next narrow discriminator is the actual token-45 cache writer
and a private one-token shadow replay with the selected addresses
and nonfocal writes preserved. Mixed raw logits remain unequal.
The original experimental endpoint passed health and streaming,
and the lease was released.

The [token-45 causal cache replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block3-cache-apply.json)
matched native stock attention in an unmodified compact shadow.
It replaced one owner-local token in that private shadow. Ungated
attention then matched solo at every focal position on both ranks.
The live cache and peer outputs were preserved. The reader's
physical page, request owner, and exact K/V bytes identify the
preceding token-45 write in each placement. The writer's packed QKV
already differs between solo and mixed before cache encoding.
The repeat solo and opposite mixed placement reproduced their
respective writer signatures. This locates divergence upstream of
the observed write, while the precise producer operation remains open.

The rank-one output GEMM receives byte-identical operands after the
cache intervention. Both mixed placements differ from solo and the
independent CPU reference by one word at each of positions 46, 47,
and 48. Rank zero matches the certificate. The reduced result and
block-three exit still differ at position 46, and mixed raw logits
remain unequal. The first solo/mixed pair preserved exact frozen
native state coordinates. Later placements moved physical cache
indices, so the strict predecessor grader rejected full four-arm
qualification. The partial grader preserves that rejection and
reports those later results as diagnostic. The original endpoint
passed health and streaming after restoration and the lease was released.

The [block-three output intervention and token-45 writer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block3-output-apply.json)
passed all four frozen predecessor controls, including the original
native state indices. The rank-one intervention replaced only the
three discrepant focal output rows using the checkpoint-backed
certificate. Stock rank zero and peer rows were preserved. The
reduced attention result, MLP input and result, and block-three exit
are now byte-identical in all four placements. Block 4 is the first
unequal exit in both mixed placements. Accepted wire and repeated
solo raw logits match, while both mixed raw logits still differ.

The producer records bind token 45 to steps 0, 6, 10, and 14 in
the same run by owner, resolved cache page, and exact written bytes.
For both mixed placements and both ranks, that producer already
has unequal block-three entry and carried block output before
attention HyperConnection. The solo producer repeat is exact.
The first visible difference is therefore upstream of the
block-three QKV projection for the token-45 writer. The exact
producer operation still requires an earlier row trace. The
original endpoint passed restored health and streaming, and the
lease was independently reacquired and released.

The [block-four and token-45 producer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block4.json)
reproduced exact block-three exits and passed all four frozen
predecessor controls. For verifier positions 46–49, carried
block-four inputs, attention HyperConnection, and GDN projection
inputs match. The first unequal site is packed GDN QKVZ at focal
positions 46, 47 and 49 on rank 0 and 48 and 49 on rank 1. Both
mixed placements reproduce those differences. Later convolution,
recurrence and output traces have unequal upstream data and
require separate attribution after packed projection correction.

The corrected token-45 producer regrade binds each read to both
the writer packet and the writer row. The earlier report selected
the last token-45 writer in a packet, which could be the peer.
The focal producer's block-zero and block-one exits agree in both
mixed placements, and both first differ at the block-two exit.
Both solo producers run four rows starting at position 44.
Both mixed producers run that same focal span alongside a peer
starting at position 45.

The [checkpoint-backed block-four and producer capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block4-projections.json)
retained all four predecessor controls. For the focal token-45
producer, the block-zero packed QKVZ and BA operands and outputs
agree. At block two, packed projection inputs still agree and
rank 1 changes one QKVZ word in both mixed placements. The BA
outputs agree. For the verifier positions 46–49 at block four,
the packed projection inputs match the frozen boundary and the
live weight digests match the reconstructed checkpoint shards.
Both mixed placements differ from solo by three rank-zero QKV
words and five rank-one QKV words. Z is invariant. The later
output GEMM receives unequal inputs and does not independently
isolate an arithmetic defect. The QKV word corrections and a
separate incoming-state check are the next causal discriminators.
The first capture attempt failed at startup because a local
observer import was missing on one branch. After correcting it,
the retry passed the frozen controls. The original endpoint
passed health and streaming on restoration, and the lease was released.
Mixed raw logits remain unequal.

The [block-four QKV and native state replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-dictionary-block4-qkv-state.json)
made packed QKV byte-identical across all four frozen placements
while preserving stock Z and peer rows. Both mixed placements
still differ at convolution, recurrent output and block-four
exit. The accepted state column agrees. Compared to solo, the
three consumed BF16 history columns differ by `[0, 1, 2721]`
words on rank 0 and `[0, 2, 2653]` words on rank 1. The FP32
recurrent read differs in 262,118 and 262,107 of 262,144 words,
respectively, across all 16 heads. Both mixed placements
reproduce those counts and the solo repeat is byte-identical.

This is a broad carried-state difference after a clean current
projection. It makes the earlier token-45 producer the higher
priority for a causal check before substituting entire state
slots downstream. The retained upstream evidence isolates one
rank-one block-two QKV word on exact token-45 operands. It does
not yet establish that correcting that word closes the producer
or restores block-four state. The observer-off and exact
predecessor controls, accepted wire, and repeat-solo raw logits
passed. Mixed raw logits remain unequal. Endpoint health and
streaming passed after restoration and the lease was released.

The [token-45 producer-only replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-token45-producer-apply.json)
authenticated the full focal and peer producer packet before
substituting the independently rounded rank-one block-two QKV
word. The substitution reached the native QKV operand and
preserved Z and the other seven rows. Neither mixed placement
changed its token-45 writer output or cached FP8 K/V. Incoming
block-four convolution and recurrent state bytes were also
identical to the prior mixed capture on both ranks. The known
one-word producer discrepancy is therefore insufficient to
explain this carried-state failure.

Rank-zero producer convolution is already unequal to solo
with invariant packed QKV on the matched token-45 row. Capture
the actual convolution input over the preceding rows and the
accepted-relative convolution and recurrent reads at that
producer packet, then isolate history from current arithmetic
using the compact native replay. The producer-only run withheld
old dependent references for the affected mixed owners. It
preserved accepted output and repeat solo raw logits. The first
mixed placement preserved its frozen block-zero coordinates.
Later physical indices shifted and those arms remain diagnostic.
Mixed full-logit parity and block-four exit parity remain open.
The original experimental endpoint passed health and streaming
after restoration, and the lease was released.

The [token-45 producer native-state capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-token45-native-state.json)
shows exact consumed convolution history and exact incoming
recurrent heads on both ranks. The matched token-44 seed and
proposal HMACs agree. The whole four-row input HMAC differs in
mixed execution, so arithmetic findings are confined to matched
positions and causal history. The focal rank-zero convolution
input at token 44 differs by two BF16 words. Token 45's own
input matches and its native output differs by one word. On
rank 1, both inputs and convolution outputs at tokens 44 and
45 agree. Later rows have additional differences.

With the actual checkpoint-authenticated convolution weights,
both the FP64 and rounded-product references reproduce a
one-word solo/mixed difference at rank-zero token 45. Replacing
only token 44's input with its solo value removes that
difference in both references. Neither arithmetic reference
reproduces the entire native output, so this establishes
sensitivity and motivates a guarded native token-44 operand
test. It does not qualify either reference as a native oracle.
The earlier one-word token-45 patch remains ineffective.
Accepted output and repeat-solo logits agree, while mixed raw
logits remain unequal. The original endpoint passed health and
streaming after restoration, and the lease was released.

The [native token-44 intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-token44-convolution.json)
establishes causality for the token-45 producer. A compact stock
replay matched the native convolution and writeback. Substitution
of rank-zero token 44's two differing BF16 inputs, at columns
308 and 1653, made the shadow output exact at tokens 44 and 45
in both mixed placements. Only the focal token-45 convolution
output was injected. Peer output and the live convolution cache
write were preserved. The prior rank-one patch was held constant.
Token-45 K and V then matched solo on both ranks.

At block four, solo-relative convolution-history differences
were 1 and 3 words and recurrent differences were 32,458 and 128
words for ranks zero and one respectively. Both mixed arms still
failed raw-logit parity despite exact accepted output. The first
solo/mixed pair preserved frozen block-zero coordinates. The
second pair remains placement evidence because its physical
coordinates shifted. Repeat-solo logits and the restored endpoint's
health and streaming passed, and the lease was released.
The remaining discriminator is a matched block-four recurrent
read with the now-exact token-45 K/V held fixed.

Offline grading of the authenticated block-four read narrows the
recurrent differences to rank-zero local heads 8 and 9 (16,254
and 16,204 FP32 words) and rank-one local head 5 (128 words).
Both mixed placements give the same head counts and BF16 history
coordinates. Both solo placements have zero differences. The
read selected the second accepted speculative slot on every arm.
This supports a compact three-head discriminator with the other
heads and peers as controls. The captured read alone does not
identify its writer or establish that the remaining history and
recurrent differences have a common cause.

The scheduler ledger binds the block-four read at logical
position 46 to the preceding same-owner speculative span
44–47, with position 45 last accepted on all four arms.
The read selects native slot 21 in solo and in mixed owner
slot zero, and native slot 37 in mixed owner slot one. Both
mixed placements have the same three-head state mismatch,
including the placement that shares the solo native index.
This localizes the producer span and rules out a difference
in the consumer's numeric slot as a necessary trigger.
The producer's actual recurrent write still needs to be
captured at that accepted token to separate input-state
drift, update arithmetic, and write/read behavior.

The [block-four writer capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-writer.json) brackets the native recurrent
update without modifying its operands or cache writes. Incoming
state and the token-44 writes agree on both ranks. At token 45,
rank 0 differs only in K at the update input and writes different
state to heads 8 and 9. Rank 1 differs only in V and writes
different state to head 5. In all four arms on both ranks the
position-45 write hash and native index match the position-46
read. This separates the divergence from the subsequent cache
read and places it upstream of or within the writer's update.
The captured operand hashes establish which inputs differ.
An exact matched-operand replay is still needed to establish
causality and distinguish projection output from convolution
history at block four.

The [block-four operand replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-replay.json)
held the original mixed inputs and all eight native cache slots
fixed in a compact shadow with the same inner strides. The
unmodified shadow matched the live recurrent output and every
native state write. Substituting only the solo token-45 K row on
rank 0 and V row on rank 1 recovered the entire solo accepted
state exactly in both mixed placements. Peer outputs and writes
and the focal token-44 output and write stayed exact. The
intervention was confined to the shadow, so the live mixed
raw-logit mismatch remains the frozen control. This establishes
local causality for the three recurrent heads. The source of
the block-four post-convolution K/V differences remains open.

The [block-four convolution capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-origin.json)
matches all incoming consumed history words and the convolution
weight fingerprint to solo. Both mixed placements diverge at
rank-zero packed K column 1612 and rank-one packed V column
2710 after convolution at token 45. At each affected column the
token-44 projection word differs and the token-45 projection
word agrees. The entire token-44 convolution output agrees on
both ranks. Rank one has additional projection differences in
other columns, but no additional convolution output differences
through token 45. The packed outputs match the actual Q/K/V
fingerprints at the recurrent writer. A same-kernel token-44
operand replay and a projection operand comparison remain
necessary to prove the upstream causal path.

The [block-four native convolution replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-conv-replay.json)
independently reproduces the live convolution output and cache
writes in bounded remapped slots. A single solo token-44 word
at column 1612 on rank 0 and 2710 on rank 1, applied separately
to each rank's shadow input, recovers the entire solo token-45
convolution row in both mixed placements. Peer output and cache
writes and the focal token-44 output remain exact. The live
path uses its original result. Together with the recurrent
operand replay this establishes the two token-44 projection
words as causes of the isolated three-head drift. The upstream
projection input and weight equality, and the effect of a
combined intervention on mixed logits, remain open.

The [block-four projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-projection.json)
shows bit-identical focal activation inputs at tokens 44 and 45
across both solo and mixed placements. Inner strides and each
rank's resident weight storage agree. The QKV output fingerprints
bind directly to the convolution inputs. The independent BF16
rounding reference used the layer-four checkpoint shards and
verified their weight fingerprints against the frozen manifest.
At token 44, rank-zero column 1612 is 48915 in the certified
reference and solo, and 48916 in mixed. Rank-one column 2710
is 48398 in the certified reference and mixed, and 48399 in
solo. These values are unsigned BF16 bit patterns. Thus stock
geometry dependence is established with matched operands, and
the solo-based causal replay is insufficient as a mathematical
reference for both ranks. Preserve both stock arms and test a
descriptor-scoped canonical reference independently before
propagating any replacement into combined serving validation.
Actual GEMM dispatch and behavior beyond this witness remain
unqualified.

Full-width CPU certification covers all 4,096 QKV columns at
each of tokens 44 and 45. Independently evaluating each of the
four placement captures yields identical canonical bytes per
rank. Rank-zero stock differs from that reference by [0, 0]
words in solo and [1, 0] in mixed. Rank-one stock differs by
[1, 1] in solo and [1, 0] in mixed. The second rank therefore
has a remaining mixed discrepancy outside the causal V word.
Swapping the two positions changes the certified digest. The
[full-width receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-canonical.json)
records Q, K and V counts individually and retains the earlier
single-column controls. The private plan is bound to the two
positions, both ranks, the four placement geometries, the
activation hashes, and the original stock QKV hashes. It can
drive a bounded combined intervention. This is reference
certification for one authentic witness, with no candidate
kernel, performance or serving-parity claim.

The [combined canonical intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-canonical-serving.json)
applied the two certified QKV rows in all four placements on
both ranks. It authenticates the focal input, checkpoint weight,
and original stock rows. Physical step numbers can shift, so
the writer matches each unconsumed sealed role, geometry and
operand digest, while the consumer retains its frozen placement
admission. All other projection rows and Z stay exact. The probe
was inert for the observer-off controls. The initial preflight
rejected a JSON filename reserved for captures and the subsequent
trial stopped on a shifted producer ordinal. Both stops used
normal restoration. The successful trial retained fresh-evidence
preflight and bound the application to the measured placement
and operands.

Both mixed arms recover exact block-four convolution history and
recurrent reads on both ranks. Accepted wire output agrees, but
full raw logits still differ from solo. This closes the carried
state mechanism for this witness and leaves the downstream
verifier parity gate open. The bounded substitution is evidence
for localization only.

An offline audit of the [combined run's saved boundaries](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block4-canonical-serving.json)
moves the remaining frontier upstream of the block-four exit.
After the existing effective block-two QKV substitution, rank 0
first differs at the convolution output for position 46. The
consumed history differs at columns 308 and 1653, offset 1,
with exact hashes and mask agreement against the earlier
two-word split plan. Rank 1 matches through GDN normalization
and first differs at the local output projection. Its captured
focal inputs match the existing checkpoint-backed reference
in all four placements. Independent recertification reproduces
that same reference, while both stock geometries differ from
it. The mixed output reductions differ at positions 46 and 49.
The block-two exit carries position 46 into block three, whose
attention output differs across all four focal rows. Thus the
block-four exit mismatch alone does not locate the residual
cause. The next combined discriminator can reuse the surviving
block-two history mask and output reference under current
descendant guards. No additional GPU run was used for this audit.

The [combined block-two split and block-four canonical run](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block2-split-block4-canonical.json)
re-enabled only the previously authenticated two-word convolution
history replay on rank 0 and certified output projection on
rank 1. Both mixed placements now match solo in effective
block-two convolution, recurrence, reduced attention output,
and block exit. Local stock projection traces still differ.
At block three, the input, HyperConnection outputs leading
into attention, selected indices, attention result, and local
output projection inputs agree in the captured rows. Rank-one
raw and effective QKV differ at position 48 without a detected
attention-result difference. Rank-one local output projection
differs at positions 46–48, and the reduced QSA output first
differs at position 46 on both ranks. Raw verifier logits still
differ. The earlier certified QSA output reference should be
checked against this actual post-split input before applying it.

The [combined QSA output run](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa-output-block5-frontier.json)
revalidated the saved rank-one QSA projection plan against the
post-split checkpoint weight, inputs, stock outputs and independent
reference. Rank-zero output projection agrees with its checkpoint
reference in every arm. On rank 1, each mixed placement has one
stock BF16 mismatch at each of positions 46–48 and no mismatch at
49. The guarded substitution uses the already certified three-row
mask and retains solo controls. The effective QSA output and
block-three and block-four exits are bit-identical. The first
remaining differing block exit is block five on every focal row.
The block-three raw QKV stock difference remains outside the
causal output frontier in this witness. Frozen observer-off wire,
endpoint restoration and the strict raw-logit failure are preserved.

The [block-five family trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block5-frontier.json)
preserves the combined repairs and the observer-off controls.
The first differing activation on both ranks is effective QKV.
The complete focal QKVZ inputs are bit-identical across all four
placements and capture hashes bind the weight shards to the
checkpoint. Both mixed placements repeat the same projection
error counts. The independent FP64 BF16-rounding reference
confirms stock geometry-dependent drift. Separately, native
consumed convolution history differs on both ranks and the
incoming recurrent read differs on rank 0 only, at matching
accepted counts. The local output projection sees different
inputs, so its stock outputs cannot diagnose another independent
geometry effect. These observations require separate projection
and carried-state interventions with the current operands. The
older large-prefill block-five reference does not establish
applicability to this verifier geometry. Earlier exact block exits
and restored endpoint health and streaming are preserved.

The [block-five projection-only intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block5-canonical.json)
applied certified full-width QKVZ to the four matched logical
rows on both ranks. It verifies the exact checkpoint weight,
activation, packed stock result, geometry, positions and peer
rows. All incoming block-five state hashes and accepted counts
remain identical to the projection-off control. The mixed arms
now match in effective QKV and Z, convolution, recurrence, and
the block-five exit. The observed state-read differences are
therefore insufficient to cause an output mismatch in this
panel once the projection is canonical. Their effect outside
these positions remains unqualified; the result does not
justify a generic state equivalence claim. The first differing
exit advances to block six, where the attention input matches
and the effective QKV already differs. Strict logits remain
unequal. Observer-off outputs and restoration checks pass.

The [block-six family trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-frontier.json)
reuses the block-five checkpoint grader on the same four
placements and preserves the combined block-five projection
repair. Both ranks have identical focal QKVZ projection inputs
and independently certify one canonical result across all
placements. The observed geometry-dependent QKVZ drift repeats
on both mixed arms. Both ranks also read different convolution
history and recurrent state at the same accepted count. The
output-projection inputs differ, so the output projection
comparison is downstream evidence. A bounded, independently
rounded block-six projection plan was retained on ai-deploy for
a projection-only test against unchanged incoming state. The
block-five observation that different state was silent under
canonical projection has not yet been established for block six.
Strict logits remain unequal. Observer-off controls, restoration,
and lease release passed.

The targeted upstream check found a reusable control in
[vLLM ROCm batch invariance](https://github.com/vllm-project/vllm/pull/52231),
merged at `e0317b28ce3ba4c9bd2ff69d885e3f34688a6d71`. The
upstream suite documents Instinct qualification; it does not
establish gfx1201 GDN QKVZ or MXFP4 serving parity. The
[ROCm linear dispatch](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/utils.py)
routes opted-in BF16 linear operations to an invariant implementation.
That route is a candidate for isolated authenticated descriptor
comparisons with both the independent arithmetic reference and
the frozen stock arms. A global mode change would also alter
unrelated dispatch and would confound this experiment.
[AITER deterministic unified-attention decode](https://github.com/ROCm/aiter/pull/6876),
merged at `8d9dd98e97f5e0ceaf0b122c279ca2fcf5db4ead`, addresses a
different operation than the current GDN packed projection.
This source check did not change any installed component or
production setting.

The [block-six projection-only intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-canonical.json)
uses the same authenticated descriptor-scoped application as
block five, with independent weight identity for each layer
and rank. It restores all effective QKV and Z words. Unlike
block five, the residual block-six mismatch persists with
canonical inputs and unchanged incoming state. Convolution
differs on both ranks at 46–48 and recurrence at 46–49 in
both mixed placements. This falsifies a projection-only
explanation for this block. A native shadow replay must
separate the consumed convolution history from the incoming
recurrent state and compare both interventions independently
before attributing the residual to a specific state producer.
The block-five exit remains exact; block-six exit and full
raw-logit parity are still open.

The [block-six native state factorial](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-factorial.json)
separates consumed convolution history from initial recurrent
state with canonical QKVZ held fixed. The convolution and
recurrent stock shadows reproduce the corresponding native
outputs and writes on both ranks, with independent remapped
slots, frozen peers, and compact allocations bounded at 144 KiB
and 9 MiB respectively. History alone and recurrent state
alone both leave differences in all four recurrent outputs and
writes. Substituting both restores all four output rows and state
writes on both ranks in both mixed placements. This establishes
both runtime contributions on this witness. No corrected shadow
output or write was injected into the live path. The first
attempt stopped on convolution shadow fidelity; the successful
retry used a dedicated stride-preserving shadow input and retained
all fidelity checks. Identifying the producers of both divergent
state inputs and validating any combined serving intervention
remain open. Original live raw logits and observer-off outputs
remain frozen.

The [guarded block-six combined run](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-combined.json)
uses the jointly corrected native shadow only for the focal
recurrent output. Peer output and the actual native cache writes
remain intact. The effective recurrence and gated normalization
now match solo at all four focal positions on both ranks in
both mixed placements. The stock output projection now has
matched operands and exposes a separate rank-local mismatch:
rank 0 differs at positions 47 and 48, rank 1 at position 46,
and the reduced output differs at 46 and 48.

The position-45 recurrent write and the producer convolution
window both match the subsequent native read fingerprints
on every arm. At producer entry, convolution and recurrent
state agree with solo, while the packed convolution inputs
already differ on both ranks. This locates the carried-state
mismatch at or after the producer projection, before the later
read. It does not establish identical producer activation
operands. Raw-logit parity, a producer-side correction, and
qualification of the current output projection remain open.

The [block-six output intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-output.json)
certifies matching full-width output projections directly from
the corrected normalized inputs, authenticates weight, input,
stock and role, and preserves peer rows. Both mixed arms now
match the reduced GDN attention output. Block six is still the
first differing exit. Its MLP inputs match at all four focal
positions and the first recorded MLP result difference is at
position 49. The next trace needs to separate routed experts,
shared experts, and residual mixing at that position.

The producer probe binds raw packed QKV to the convolution
input using exact hashes. On both ranks the token-45 QKVZ
projection input already differs from solo. Rank 1 additionally
has a token-44 packed output difference on identical token-44
operands and shared resident weight storage. A single
producer-projection explanation would omit the earlier token-45
activation difference. The guarded output intervention leaves
native cache writes and observer-off output unchanged. Strict
mixed raw-logit parity remains open.

The [block-six MLP family trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-mlp.json)
holds the entire prior live raw-logit waveform fixed. The given
MLP input, router logits, routed output, and rank-zero shared
branch agree. The first differing shared operation is the
rank-one gate/up projection at position 49. Both mixed arms
match the checkpoint-certified BF16 result exactly at every
captured row. Both solo arms differ by one BF16 word at
position 49. The difference also appears at the down-projection
input, down output and shared output. Top-k IDs and weights are
not observed on this path; the routed output comparison alone
does not certify their internal equality. This is another case
where canonical arithmetic favors mixed over solo stock. A
combined experiment should establish a certified gate/up
reference across all four roles and recheck downstream
projection inputs before replacing any additional operation.

The first capture attempt was rejected by the existing shared
writer budget. The retry writes at most twelve authenticated
focal projection frames per rank directly to private scratch
with a 32 KiB payload guard per frame and does not retain new
GPU tensors across events. The existing global guard was
preserved. The endpoint and lease were restored after the run.

The [block-six shared gate/up intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block6-mlp-applied.json)
uses the independently certified rank-one rows and rejects
any change to peers or the three preceding focal rows.
Both mixed placements and the solo repeat now match at the
block-six MLP result and exit. The observer-off requests
and the native restoration checks pass.

Block seven now has exact layer input, attention input, and
QSA projection input. Its earliest observed difference is
raw QKV at positions 47 and 49 on rank 0 and positions 46 and
47 on rank 1. The subsequent attention result differs at
all four positions. The run observed boundary fingerprints
only. It does not establish which projection partitions or
cache inputs cause those attention differences. The prior
block-seven reference remains a candidate subject to
authentication of the new operands and cache coordinates.
Mixed raw logits still fail the strict gate.

The [block-seven projection and cache trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block7-qsa.json)
covers the C# token-46–49 verifier panel. The older held-out
QSA7 capture uses a different verifier span, token 45–48.
The new captures authenticate the exact QKV projection inputs
and checkpoint shards across all four roles and quantify the
separate Q, K and V rounding differences. Native selected-token
membership and order agree, but token 45 contributes different
FP8 K and V on both ranks to all four focal queries. The
independent FP64 attention comparison reproduces differences
at every focal position. Replacing just the query leaves all
four positions different. Replacing just token-45 K/V restores
three positions per rank, and position 47 still differs.
Combining both gives exact solo reference outputs at all four
positions in both mixed placements and on both ranks. These are
independent arithmetic contrasts; they do not qualify native
substitution or link the block-seven token-45 bytes to their
producer yet. Frozen live raw logits, observer-off controls,
endpoint restoration and lease release are verified.

The [native block-seven QSA factorial](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block7-factorial.json)
matches the stock kernel with one compact page per owner before
substitution. It authenticates each query, selected-token order,
FP8 cache input, stock attention output and replacement tensor
against the frozen placement. The cache allocation is bounded
before creating the remapped pages. Native query-only leaves
all four rows different. Native token-45 K/V-only leaves
position 47 different. Both substitutions recover the full solo
output in both mixed orientations on both ranks. No live cache
or attention output is changed. Peer outputs and frozen raw
logits match.

Token 45's most recent matching owner write is bound to the
physical page and bytes actually read by all four focal queries.
Producer projection inputs already differ at token 45 on both
ranks. Rank 0 also has a token-44 packed outcome difference
with identical token-44 activation input. The combined native
shadow therefore localizes the downstream mechanisms without
attributing both to the same producer arithmetic. A guarded
combined serving intervention and certification of its next
frontier remain open.

The [guarded block-seven attention application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block7-applied.json)
writes only the focal attention outputs after the compact
shadow matches the frozen solo rows. Native selected inputs,
cache writes, and peers are preserved. The effective attention
result and output-projection inputs match bit for bit. The
output projection still shows batch-geometry drift against
the independent checkpoint reference, and the reduced
projection differs at position 49. Despite that internal
difference, the recorded MLP input and block-seven exit match
in both mixed placements on both ranks. The first differing
block exit is block eight. This comparison covers the block
output and does not establish parity of every carried tensor.
Strict raw logits remain unequal, and observer-off controls,
original endpoint health/streaming and lease release passed.

The [passive block-eight trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block8-frontier.json)
holds the guarded block-seven run's raw logits, accepted wire and
block exits through block eight fixed. Block eight's hidden
input, carried block, carried injection and attention input
all match. In both mixed placements the first observed
difference is GDN QKV, at token 49 on rank 0 and tokens 46–48
on rank 1. A, B and Z match. Convolution already differs at
tokens 46–48 on both ranks, including rank-zero rows with
matching current QKV. The recurrent result differs at all
four positions on both ranks. The QKV and native state inputs
need separate causal controls. This run captures boundary
fingerprints without authenticating packed projection operands
or cache history. Observer-off and restored endpoint streaming
passed and the experimental lease was independently released.

The [block-eight operand and state panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block8-operands.json)
authenticates both checkpoint QKVZ shards and identical focal
activation operands at M4 and M8. Both mixed placements change
one packed word on rank 0 and four on rank 1 relative to solo.
The independent CPU certificate rounds 49,152 distinct BF16
outputs across the two ranks. Canonical projection arithmetic
differs from stock in both geometries. Native incoming
convolution history and recurrent-state fingerprints also differ
on both ranks, while accepted counts and repeat-solo controls
match. These observations establish independent discrepancies.
A compact native replay must still determine their causal effects.

The first operand run hit the shared writer budget. A second
run rejected the packed QKVZ geometry at the inherited per-frame
size check. The passing run reused bounded synchronous capture,
with exactly four 64 KiB tensor payloads per rank. It preserved
the shared retained-capture budget. One resident panel captured
projection operands and both incoming state families together.
The panel took 32.98 s versus 33.60 s for the earlier passive
boundary-only panel. Those single observations establish no
timing advantage. Frozen raw logits, accepted wire, block-eight
boundaries, observer-off output, endpoint restoration and
lease release passed. Mixed strict raw-logit parity remains open.

The [block-eight native factorial](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block8-factorial.json)
tests stock versus matched solo QKV, convolution history and
recurrent state independently in eight compact replay arms.
Substituting the two state inputs together restores all four
recurrent outputs and predicted writes on both ranks and in
both mixed placements, with stock QKV retained. No individual
substitution restores the recurrent output. The projection
comparison here uses matched solo stock QKV and is separate
from the independently rounded projection certificate. Compact
uninjected execution reproduces native output and writes, and
all shadow alternatives preserve peer output and writes.
No shadow state or output was committed. Literal serving logits,
accepted wire, observer-off responses, experimental endpoint
restoration, streaming and lease release passed their controls.
The first attempt was rejected by a duplicate Layer 6 writer
receipt. The retry restricted that writer hook to its original
layer before the new replay ran.

The [guarded block-eight state application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block8-applied.json)
returns the four recurrent outputs from the state-only compact
shadow after authenticating them against solo and preserving
native writes and peer rows. Both mixed orientations and the
repeat solo now match at the block-eight exit on both ranks.
A rank-one output-projection difference at tokens 46 and 48
disappears after TP reduction. Block nine is the first differing
exit and mixed full raw logits still differ. The accepted wire,
observer-off, experimental endpoint health and streaming, and
lease release passed. This result applies to the frozen C#
witness. The previous blocks 9–16 family run used a different
verifier span and needs reauthentication on this input.

The [batched Blocks 9–12 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-blocks9-to12.json)
preserves the previous applied run's raw logits, accepted wire
and block exits. It collects 51 boundary receipts per rank and
placement plus incoming GDN state at Blocks 9, 10 and 12 in one
33.55-second resident panel. Block 9 has matched attention
input, QKV, A, B and Z on both ranks. Convolution first differs
at positions 46–48, and recurrence differs at all four focal
positions. Incoming history and recurrent state both differ
despite the same accepted count. Block 10 onward already
receive differing inputs, so those observations do not
establish separate projection defects. The repeat solo,
observer-off, restored endpoint and lease controls passed.

The [Block 9 native state shadow](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block9-state-shadow.json)
reproduces native stock recurrence and preserves peer outputs
and writes on each rank. Neither incoming state substitution
alone matches solo. Together the two recover every focal
recurrent output and predicted state write under both
mixed placements while retaining stock QKV. The panel does
not apply the shadow values. It preserves frozen raw logits,
native state input fingerprints, accepted wire and observer-off
responses. Experimental endpoint restoration and lease release
passed. The next producer check ties both input states to the
accepted token-45 writes across Blocks 9, 10 and 12.

The [batched native state lineage](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-blocks9-to12-lineage.json)
binds the token-45 writes to the next focal read by owner,
position, native cache indices and exact bytes. All 24
layer/rank/placement pairs pass at Blocks 9, 10 and 12. Incoming
state at the writer matches solo at all three sites. The
writer's packed QKV differs at both positions 44 and 45 in
each mixed placement on both ranks. This moves the common
investigation upstream to the writer's projection inputs.
It does not yet distinguish differing activations from
projection rounding for those two writer positions. The
frozen consumer logits and exits, accepted wire, observer-off
outputs, restored endpoint and lease checks passed.

The [producer projection trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-blocks9-to12-producer.json)
binds the packed QKV to its native convolution writer. Both
mixed placements have different activation inputs at positions
44 and 45 on both ranks at every captured site, Blocks 9, 10
and 12. The repeated solo controls match, and each projection
uses the same rank-local weight storage and strides across
placements. The packed QKV difference cannot be explained
solely by projection rounding with identical operands. The
33.66-second resident panel preserves frozen consumer logits,
accepted wire and observer-off outputs. Streaming and lease
restoration passed. The next trace follows positions 44 and 45
through earlier decoder exits without retaining more GPU tensors.

The [writer upstream frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-writer-frontier.json)
traces positions 44 and 45 on their actual producer iteration.
Among the observed exits, position 45 first differs at Block 5
and position 44 at Block 7, across both ranks and both mixed
placements. Block 5 attention input matches at position 45,
and Block 7 attention input matches at position 44. Each
difference first appears at that block's attention result
within the recorded stage set. Raw Block 3 QSA differs at
position 45 but the measured Block 3 exit matches. Block 0
and 1 exit receipts are absent in this producer pass. The
34.0-second panel preserves frozen consumer raw logits and
accepted wire, observer-off responses, and restored streaming
and lease checks. This identifies two producer paths to
inspect rather than treating downstream GDN state differences
as separate projection defects.

The [Block 5 and QSA7 producer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-writer-block5-qsa7.json)
preserves every previously captured writer boundary. At Block
5, token 45 has an exact attention input, and its first
observed rank-local difference is rank-0 QKV. The rank-0
recurrent output and reduced attention projection also
differ. At QSA7, token 44 has exact attention input and
unchanged selected-token lists on both ranks. Raw QKV, main
query and the attention result differ on rank 0. Rank 1
matches at these local boundaries, and the reduced output
differs. These fingerprints locate the next matched-operand
certification targets. They do not establish how much of the
QSA attention difference is due to the query versus cache
contents. Both mixed placements agree on the changed
positions. The consumer raw logits, accepted wire,
observer-off checks, restored streaming and lease release
passed.

The [writer projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-writer-projection-certificate.json)
independently rounds 52,224 BF16 output words against both
checkpoint shards. At GDN5 the two writer input rows are
byte-identical across all four placements. Stock M4 and
both M8 placements disagree by one and two words on rank 0
at positions 44 and 45, respectively, and by two words on
rank 1 at position 44. At QSA7, the matched position-44
input changes one rank-0 output word. Both mixed arms equal
the independently rounded result there. QSA7 position 45
already receives a different input on both ranks and is kept
out of the matched-input intervention. The private plan
contains only the eligible canonical rows and authenticated
per-arm operands. A repeated CPU grade reproduced the
complete receipt. Frozen writer and consumer controls,
restored streaming and lease release passed.

The [stopped GDN5 writer application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-writer-gdn5-stopped.json)
applied only certified packed writer rows at Block 5 in the
first solo and first mixed placement. It recovered exact
writer QKV, convolution and recurrent boundaries there, and
the writer exits of Blocks 5 and 6 matched solo. Position 45
also recovered at the Block 7 writer exit while position 44
still differed. At the subsequent consumer, Block 5 history
and recurrence matched the live solo input on both ranks.
Block 6 history and recurrence matched solo on rank 0 and
differed on rank 1. The prior Block 6 history guard stopped
on the newly exact mixed history, and rank 1 also hit the
prior projection admission guard. The guards remained active.
The run stopped before the second mixed placement, post-probe
control and full-logit grade. The preserved prefix passed
the pre-probe control, and the original experimental endpoint
passed health and streaming after the verified lease release.
The new producer trajectory needs a separate set of authenticated
consumer controls before applying downstream interventions.

The corrected-writer observation lane retains the upstream
interventions and GDN5 writer certificate, and runs the
affected downstream consumers on their native paths. It is a
separate diagnostic configuration. The previous consumer
validation lane and its sealed admissions remain available.
The first observation run stopped when the second mixed
writer moved from ordinal 9 to 12 despite matching the
certified slot, geometry, weights, input bytes and stock
projection bytes on both ranks. A full-packet comparison then
exposed that the sealed solo-before and solo-after packets
and operands are identical. The ordered packet gate uses
the next declared role to distinguish identical solo arms.
It still requires the full focal and peer token/proposal
identity and certified operands, rejects duplicate or extra
arms, and records only the differing field names on rejection.

The [corrected writer observation](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn5-native-consumers.json)
and [matched native-writer comparison](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn5-native-consumer-comparison.json)
complete both mixed orientations and the repeat solo with
native downstream consumers in both arms. The ordered seal
authenticates the same focal and peer packets even though
the second mixed writer moves from step 9 to 12 and repeat
solo from step 12 to 18. The correction recovers the position-45
writer path through Block 7 and leaves position 44 different
there. Block 5 incoming history and recurrent state now
match solo on both ranks. Both incoming Block 6 state fields
recover on rank 0 and remain different on rank 1. Both arms
have their first differing consumer exit at Block 5, and
strict mixed raw logits still differ. Accepted outputs,
observer-off controls, restoration and lease release passed.

The [fresh Block 5 consumer certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn5-corrected-writer-consumer-certificate.json)
finds identical focal QKVZ inputs across all four placements
on both ranks. The stock packed outputs still differ by seven
rank-zero words and five rank-one words between solo and
either mixed placement. The independently rounded outputs
agree across the placements. The new sealed plan authenticates
the corrected writer trajectory's consumer operands while
the remaining downstream consumers stay native in the
diagnostic configuration.

The [corrected writer and Block 5 consumer bracket](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-corrected-writer-gdn5-consumer-applied.json)
applies the fresh consumer certificate in all four placements
on both ranks. It preserves the newly authenticated native
state inputs. Block 5 recurrence and reduced attention output
match solo. The residual local output-projection differences
cancel at TP reduction in this witness. The first differing
consumer exit moves from Block 5 to Block 6, where incoming
attention activations match and native packed QKV differs.
Accepted wire, observer-off and restored endpoint checks
passed. Full mixed raw logits still differ.

The [QSA7 writer intervention and Block 6 consumer certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-writer-and-block6-certificate.json)
applies the certified rank-zero QSA7 row at writer token 44
while keeping all other projection rows unchanged. Both
writer block-seven exits now match solo across both mixed
orientations. The batched observations also find exact writer
block-eight exits and block-nine attention input at positions
44 and 45. At the consumer, Block 8 and 9 recurrent reads
match solo on both ranks, while their convolution history
still differs. The first differing consumer exit stays at
Block 6. Its QKVZ projection receives identical focal inputs
and independently rounded output across all placements,
with stock disagreements persisting. The fresh Block 6 plan
is bound to that trajectory. Accepted wire, observer-off,
restored endpoint streaming and lease release passed. Strict
mixed raw logits remain unequal.

The [Block 6 consumer application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-corrected-writer-gdn6-consumer-applied.json)
keeps the frozen incoming state for the corrected writer
trajectory. Both mixed arms now match solo at packed QKV and
native convolution on both ranks. Recurrence and normalized
output match on rank 0. Both still differ at position 49 on
rank 1. The reduced output projection differs at positions
46, 48 and 49, so Block 6 remains the first differing exit.
Accepted wire, observer-off output, restored streaming and
lease release passed. Strict mixed raw logits remain unequal.

The [batched state writer certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-corrected-state-writer-projections.json)
checks Blocks 6, 8 and 9 in one bracket. All captured writer
activation inputs at positions 44 and 45 and their checkpoint
shards match across placements. Stock differences identify
one eligible Block 6 rank-one row at position 44, position
44 on both Block 8 ranks, both positions on Block 9 rank 0,
and position 45 on Block 9 rank 1. Rank zero at Block 6 shows
no stock disagreement. Blocks 6 and 9 have exact
native convolution writer bindings. Block 8 has a
checkpoint-bound direct projection capture but no separate
native writer binding in this bracket. Private plan payloads
preserve the canonical rows for the next causal tests.

The [Block 6 writer intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn6-writer-applied.json)
substitutes only the certified rank-one row at writer token
44. Both incoming consumer state fields, recurrence and
normalized output now match solo on both ranks in both mixed
placements. The reduced GDN6 output still differs at 46
and 48, and the block exit differs at 49. The next independent
[output projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn6-corrected-writer-output-certificate.json)
uses identical normalized operands and both checkpoint shards
in all placements. It seals the independently rounded
output projection for the next causal bracket. Captured
writer inputs, stock outputs and weight digests at Blocks 8
and 9 also remain identical to their previous certified
capture in every placement, permitting a bounded combined
test subject to reauthentication at each live site. Full
mixed raw logits still differ. Accepted output, observer-off,
restored endpoint streaming and lease release passed.

The [Block 6 output and Block 8–9 writer application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn6-output-state-writers-applied.json)
authenticates all certified rows and retains the frozen
Block 6 state inputs. Block 6 reduced attention output and MLP
input match in both mixed placements. The Block 8 and 9
convolution and recurrent reads now match solo on both ranks.
Block 10 and 12 reads still differ. Block 6 remains the first
different exit at position 49. The fresh
[Block 6 MLP reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn6-corrected-mlp-certificate.json)
localizes that difference to the rank-one shared gate/up
projection with matching inputs. Its mixed outputs agree with
the CPU certificate, and its solo result differs at position
49. Router logits and recorded routed output match. The
accepted wire, observer-off, restored streaming and lease
controls passed. Full mixed raw logits still differ.

The [fresh Block 6 MLP application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-corrected-gdn6-mlp-applied.json)
restores the MLP result and block exit in all placements by
correcting the authenticated shared gate/up output on rank 1.
The first remaining mixed exit moves to Block 7 at position
47. The [fresh QSA7 certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-query-certificate.json)
finds identical QKV operands and exact selected FP8 key/value
bytes across the placements. The native attention difference
is confined to position 47. Replacing the query alone in the
independent FP64 attention comparison restores the solo
result on both ranks. The next native bracket uses only the
sealed query projection, preserving packed stock K and V.
Full mixed raw logits remain unequal. Accepted output,
observer-off, restored streaming and lease controls passed.

The [native QSA7 query application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-query-applied.json)
restores every focal attention result in both mixed placements
with stock packed K/V preserved. Block 7 exits match, moving
the first unequal exit to Block 8. The QSA7 output projection
still has a local geometry-dependent discrepancy and a
reduced difference at position 49. Its identical attention
operands permit an independent output certificate. Block 8
also has a position-49 MLP-input difference despite an exact
reduced GDN attention result. The next bracket tests the
certified QSA7 output and records the Block 8 HyperConnection
inputs and intermediates to separate those effects.
Accepted wire, observer-off, endpoint restoration, streaming
and lease controls passed. Strict mixed raw logits remain
unequal.

The [QSA7 output application and Block 8 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-output-applied.json)
authenticates unchanged output-projection inputs and the
checkpoint-backed correction. In both mixed placements, Block 8
enters with matching carried operands, and the reduced GDN
attention result matches. Local GDN QKV differences remain, but
the observed convolution, recurrent, normalized and reduced
outputs agree. The first observed difference on the Block 8
MLP path is position 49 at the HyperConnection packed down
projection on both ranks, after matching normalized inputs.
The discrepancy propagates through SiLU, the up projection,
the MLP input and result, and the block exit. This separates the
HyperConnection discrepancy from the QSA7 output and supports
an independent packed projection replay on the exact captured
operands. The observer-off controls and restored stream passed.

The [independent Block 8 packed projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block8-hc-certificate.json)
binds the captured frames to the checkpoint weight, passive
boundary fingerprints and all four sealed placements. The
first capture attempt tripped the shared tracing budget. The
retry streamed four private frames per rank using the existing
bounded capture path and completed the off/on/off panel and
control restoration. On both ranks and both mixed placements,
the position-49 stock result differs from each solo placement
by one low-rank BF16 word. At that position the mixed result
matches the independently rounded dot-product reference,
while each solo result differs by one word. Stock injection
and padding agree across all placements. This is an
identical-operand inconsistency with a canonical reference,
so a causal test must apply that reference to the affected
solo baseline too. A mixed-only replacement at this position
would leave the mismatch intact.

The [native Block 8 causal application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block8-hc-causal.json)
restores exact Block 8 MLP inputs, outputs and exits in all
sealed placements on both ranks. The original packed
projection and upstream GDN output reproduce, and all eight
application receipts authenticate the canonical replacement
and preserve peers. The first unequal exit is now Block 9 at
positions 47 and 48. Its QKVZ operands match, but the stock
projection differs at positions 46 and 47 on rank 0 and
position 47 on rank 1. Rank 1 also shows an output-projection
difference despite an exact normalized GDN result. These are
separate projection checks from the rank-zero recurrent
difference. Strict mixed raw logits still differ. Observer-off
and endpoint restoration passed, including streaming.

The [Block 9 checkpoint-backed projection comparison](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn9-projections.json)
repeats the Block 8 application and authenticates both GDN
projections on each rank. At rank-zero QKVZ position 46, mixed
matches the exact reference and solo differs by one BF16 word.
At position 47, solo matches and mixed differs by two words.
At rank-one position 47, both stock QKVZ arms differ from the
reference. These results require a canonical test across both
solo and mixed placements. The rank-one output projection also
has independent mismatches at positions 46 and 49 on identical
inputs. Rank-zero output differences at positions 47–49 have
different inputs, so they must be reassessed after the upstream
QKVZ intervention. Observer-off, control restoration and
streaming checks passed.

The [canonical Block 9 QKVZ application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn9-qkvz-causal.json)
preserves the frozen incoming state and reproduces the stock
inputs and projection bytes before applying the independently
certified payload. Across all placements on both ranks,
effective QKVZ, convolution, recurrence, the output-projection
input, reduced attention output and the Block 9 exit match.
The rank-local output projections still differ, on positions
47–48 for rank zero and 46 and 49 for rank one. The reduction
is exact for this witness without an output intervention.
The first unequal exit advances to Block 10, and strict mixed
raw logits remain unequal. The control endpoint and streaming
passed after lease release.

The [native writer-lineage check](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn10-writer-lineage.json)
traces the Block 10 and 12 reader states to the exact accepted
position-45 cache writes on both ranks. The writer starts with
matching convolution history and recurrent state but receives
different position-45 QKVZ inputs on both ranks. This establishes
an upstream writer-activation difference rather than a wrong-slot
read for the measured case. The existing writer fingerprints show
the first position-45 attention-result difference at Block 9
after matching Block 9 attention input, so the next bracket
expands the passive writer trace through Blocks 9–12 and records
the Block 9 GDN output boundaries on the accepted writer packet.

The [expanded writer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn10-writer-frontier.json)
reproduces the prior accepted wire, raw-logit hashes, native
states and observer-off controls. For accepted writer position
45, the first different block exit is Block 9 in both mixed
placements. Its normalized GDN output and projection input
match on both ranks. Rank zero differs at the local output
projection, and the difference survives reduction. This
contrasts with the measured position-46–49 reader packet,
where the local differences cancel after reduction. The next
checkpoint-backed replay should therefore target the distinct
position-44–45 writer output operands. The control endpoint
and streaming checks passed after the run.

The [Block 9 writer output certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn9-writer-out-certificate.json)
binds both ranks' position-44–45 operands to their checkpoint
shards and passive fingerprints. At rank-zero position 45,
both solo repeats match the independent reference and both
mixed orders differ by exactly one BF16 word. Position 44
and both observed rows on rank one match everywhere. The
causal bracket therefore substitutes only rank-zero position
45 of the accepted writer packet. The earlier reader-packet
QKVZ correction and all peer rows remain under their existing
guards.

The [native Block 9 writer output intervention](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn9-writer-out-causal.json)
restores the reduced Block 9 attention output at accepted
writer position 45 in both mixed placements. A separate
position-45 difference remains at the Block 9 MLP exit.
Block 10 still consumes the differing state written by its
native producer, and full mixed raw logits are unequal.
The next discriminator is the Block 9 writer MLP path from
the corrected attention result to the exit. Observer-off,
restored streaming and lease checks passed.

The [Block 9 writer MLP trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block9-writer-mlp.json)
preserves the frozen accepted wire and raw-logit hashes.
The HyperConnection stages, MLP input, router and shared
expert gate match. Rank zero first differs at the shared
expert gate/up output for writer position 45, with exact
operands. The difference reaches its shared down output and
the MLP result. Rank one's local shared branch is exact.
The next bounded capture isolates those gate/up operands for
independent checkpoint replay.

The [shared-expert writer certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block9-writer-shared-certificate.json)
authenticates the checkpoint weight, writer packet and passive
boundaries on both ranks. At rank-zero position 45 both mixed
placements match the independent BF16 reference, whereas the
two solo repeats differ by one word. The remaining measured
rows and rank-one branch match the reference. The guarded
causal bracket applies that one rank-zero row in solo and
mixed runs, preserving the prior attention correction and
testing whether the MLP exit and downstream native state agree.

The [native Block 9 writer gate/up application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block9-writer-shared-causal.json)
restores bitwise parity at the shared expert, the Block 9
MLP result and the writer exit across both ranks and both
mixed orders. The Block 10 writer attention input now
matches. Its packed QKV projection still differs at position
45 on both ranks. Native lineage links those projected
differences to the carried state instead of a cache slot
selection error. The next checkpoint-backed comparison can
test the Block 10 producer projection without inheriting the
Block 9 operand discrepancy. The control endpoint and
streaming checks passed. Strict mixed raw logits still differ.

The [Block 10 joint projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block10-projections.json)
reproduces the frozen raw-logit hashes and compares the accepted
writer and subsequent reader independently. At writer position
45, both stock QKVZ geometries differ from the exact reference
on both ranks. Reader QKVZ also differs on identical operands.
The writer rank-one output projection has separate exact-input
differences at positions 44 and 45. Several reader output
differences also remain on identical inputs. The next guarded
bracket first aligns writer and reader QKVZ together, allowing
the existing output captures to measure independent projection
differences again on the corrected trajectory. Observer-off
and restored endpoint controls passed on the capture.

The [native Block 10 writer and reader QKVZ application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block10-qkvz-causal.json)
authenticates both interventions and restores exact Block 10
convolution history, recurrent reads and reader output-projection
inputs in all measured placements. Block 12 recurrent reads
match but its convolution history still differs. In Block 10,
the reduced reader attention output still differs at positions
47–48 and the block exit at position 47. The remaining
projection comparisons now have matched inputs, so the next
bracket can target output arithmetic without conflating it
with the earlier state differences. Strict mixed raw logits
remain unequal. Observer-off, restoration and streaming
checks passed.

The [native Block 10 output application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block10-output-causal.json)
restores exact reduced attention, MLP results and Block 10
and 11 exits in the reader. The Block 10 and 11 writer exits
also agree. Block 12 writer attention operands match, but
its packed QKV rows differ at position 44 on rank zero and
45 on rank one. The first unequal reader exit moves to
Block 12 at positions 46 and 48. The next comparison can
isolate Block 12's writer projection with matched inputs and
track the reader's convolution-history difference through
its native write. Strict mixed raw logits still differ.
Observer-off and restored endpoint controls passed.

The [Block 12 joint projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block12-projections.json)
reproduces the frozen output hashes and identifies identical-input
QKVZ differences on both packets. The eligible writer row is
position 44 on rank zero and position 45 on rank one. Both
writer output projections match the reference. The reader output
has independent identical-input discrepancies, alongside a
rank-one position-46 discrepancy on different normalized operands.
The joint QKVZ bracket therefore corrects only the certified
writer rows and the reader QKVZ while continuing to observe
native state and stock output arithmetic. The control endpoint
and streaming checks passed for the capture.

The [joint Block 12 QKVZ application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block12-qkvz-causal.json)
restores both native convolution history and recurrent state
on each rank in every sealed placement. Reader output
projection inputs now match at all four focal positions.
The remaining reduced attention mismatch is at position 47,
while the Block 12 exit still differs at position 48.
This separates the output arithmetic from the resolved
state mismatch and gives the next causal bracket a matched
reader input. Observer-off, endpoint and streaming restoration
passed, and exact mixed raw logits remain open.

The [Block 12 reader output application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block12-output-causal.json)
restores exact reduced attention in both mixed placements.
The position-48 exit difference persists, and the MLP trace
locates its first observed difference at the packed
HyperConnection down projection on both ranks. Its normalized
operands match. Later router and expert differences receive
different MLP inputs. The next bounded capture isolates the
packed projection and preserves its injection and padding
fields for independent comparison. Observer-off, endpoint
restoration and streaming passed.

The [Block 12 HyperConnection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block12-hc-certificate.json)
reproduces the frozen output hashes. With identical normalized
operands, each mixed placement differs by one low-rank BF16 word
at position 48 on each rank. Both solo repeats match the exact
checkpoint-backed reference. Injection and padding agree.
The guarded causal bracket limits replacement to the position-48
low-rank slice, maintaining the existing attention correction
and authenticating the untouched rows. The capture endpoint
restoration and streaming checks passed.

The [native Block 12 HyperConnection application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block12-hc-causal.json)
restores bitwise parity at the Block 12 MLP input, MLP result
and exit in both mixed orders on both ranks. The frozen
normalized operand, stock packed result and reduced attention
reproduce, and the certified replacement preserves peers.
The next unequal exit is Block 13 at position 48. Block 14
exits differ at all four focal positions. Strict raw-logit
parity remains open. Observer-off, endpoint restoration,
streaming and lease checks passed.

The [Block 13 projection evidence](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block13-projections.json)
shows QKVZ differences on identical inputs in both packets.
The writer reference covers positions 44–45 on rank zero and
45 on rank one. The reader also has independent output-projection
differences, which will be reassessed after QKVZ correction.
The native recurrent read matches the accepted write. This
capture lacked a convolution-writer receipt, so the next
bracket adds that observation. The passive capture preserved
raw-logit hashes, accepted wire and observer-off output.
The sampled-ID hash differed on rank zero in both mixed
placements, and this remains a separate unresolved control
difference. The current comparison establishes projection
arithmetic on authenticated operands.

The [Block 13 joint QKVZ application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block13-qkvz-causal.json)
authenticates both interventions and links each convolution
and recurrent read to its accepted native write. Both state
reads match solo across placements on both ranks. Reader
output-projection inputs also match, while the reduced
attention output differs at positions 48 and 49 and the
Block 13 exit at 48. The measured Block 14 exit differences
now begin at position 47. The next output experiment can use
matched operands and keep the prior state correction in place.
The control endpoint and streaming recovered after the run.

The [Block 13 native output application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block13-output-causal.json)
restores exact reduced attention, the MLP path and the reader
exit in both mixed orders. The writer exit also matches.
The first remaining reader exit difference is Block 14 at
position 47. Block 14 starts with matching attention inputs.
Rank one first shows a position-47 Z difference in the GDN
projection, while the observed convolution and recurrence
match. Both projection families need checkpoint-backed
comparison at the updated trajectory. Strict mixed raw
logits remain unequal. Control endpoint, streaming and lease
checks passed.

The [Block 14 projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block14-projections.json)
reproduces all recorded verifier hashes and accepted wire for
the preceding Block 13 output run. Both native state reads bind
to the accepted writer. Rank zero has an eligible QKVZ writer
difference at position 44, and rank one has no eligible QKVZ
writer difference. Both ranks' reader projections show
identical-input QKVZ differences. The reader's rank-one
position-47 output currently receives different inputs while
positions 46 and 48 show independent output arithmetic.
Both writer output shards also have identical-input differences.
The next guarded test aligns QKVZ first and observes the output
on the resulting trajectory before sealing any output correction.

The [Block 14 native QKVZ application](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block14-qkvz-causal.json)
restores both state reads and gives bitwise-equal reader exits
through Block 15. Its reader's reduced Block 14 output agrees
without an output intervention. The first unequal reader exit
is Block 16 at all four focal positions. The accepted writer
packet still differs at Block 15 position 44 after matching
attention inputs. Its Block 14 reduced attention has a local
position-45 effect, but the Block 14 writer exit agrees.
The next discriminator can observe the Block 15 QSA writer and
Block 16 reader state together. Strict mixed raw-logit parity
remains open. The control endpoint, streaming and lease checks
passed.

The combined Block 15/16 observer ran on ai-deploy under
`ie026-a12-heldout-block15-16-lineage.kmtjYaxL`. The target exited
and the original experimental model, chat, reasoning, and tool
smokes passed after restoration. Direct comparison of the four
observer arms localized the Block 15 writer mismatch to rank 1
raw QKV at position 44. The projection input and selected indices
matched on both ranks. Rank 1 also differed at position 45 in the
local output projection with matching projection input at that
position. The reduced output differs only at 44. The repeat-solo
arm matched the initial solo at these boundaries.

At Block 16 on the writer packet, the incoming convolution history
and incoming recurrent state matched on both ranks. QKVZ input
already differs at 44 and is exact at 45. At 45 the packed QKV
differs on rank 0 in both mixed arms, then the convolution outputs
and written recurrent state differ on both ranks. The repeat-solo
arm matches those payloads despite a different physical slot.
This preserves the distinction between a changed predecessor at 44
and an identical-input projection witness at 45. The automated
grade stopped because it looked for a generic Block 16 convolution
tap while the run emitted the native dictionary writer schemas.
Checkpoint-backed grading, wire and raw-logit adjudication, and a
guarded causal replay remain pending. The private captures were
retained so the grading issue can be corrected without another
capture run.

The checkpoint-backed writer grade now certifies three exact-input
causal replay witnesses across the four placements. Block 15 rank 1
has QKV position 44 and local output projection position 45.
Block 16 rank 0 has QKVZ position 45. The passive capture preserved
the preceding run's raw logit hashes, accepted wire, placements,
and observer-off output. Block 16 reader lineage remains ungraded:
the reader hook was within the pure-spec observer guard, whose
layer list omitted Block 16. The stager now includes it with a
distinct Block 16 site prefix for the next bounded run.

The follow-up reader capture (`ie026-a12-block16-reader.nyzHiM1N`)
preserved the predecessor's raw logit hashes, accepted wire, and
observer-off controls. All eight rank/placement cells authenticated
the reader's consumed convolution window and recurrent state
against the actual writer's position-45 transition, including the
relocated mixed arm. Incoming writer state matched solo. Packed
writer QKV differed at positions 44 and 45 on rank 0 and at 44 on
rank 1 in both mixed arms. Repeat solo reproduced the original
state lineage on both ranks. The original experimental endpoint
passed restoration and its streaming smoke, and the lease was
independently reacquired and released. This establishes state
provenance for the subsequent causal replay. Mixed-versus-solo
raw-logit parity remains open.

The packet-guarded Block 15 causal run
(`ie026-a12-block15-writer-qkv.vvqO8w03`) applied only the certified
rank-1 QKV row at writer position 44 in four sealed placements.
Every application preserved peer rows. Both mixed arms then matched
solo at the main query, attention result, reduced output, and
Block 15 writer exit. Rank 1's isolated local output projection
difference at position 45 persists but disappears after reduction.
Block 16's writer projection inputs now match at both positions,
and neither rank shows a Z difference. Both groups still differ at
the Block 16 reader exit and in raw logits. The consumed states
remain linked to the actual writer on both ranks. This isolates
another projection witness at Block 16 with the earlier upstream
effect removed. Re-certify against this run before substituting
Block 16 rows because the earlier plan was tied to different
position-44 inputs. Restoration, stream smoke, and independent
lease release verification passed.

The joint writer run (`ie026-a12-block16-writer-qkvz.DPGumfu1`)
kept the Block 15 correction and applied newly certified Block 16
QKVZ at positions 44–45 on rank 0 and 44 on rank 1. The native
convolution consumed the certified packed QKV in all eight
rank/placement cells. The producer tap runs before substitution,
so the post-intervention check compared the sealed payload
directly with the actual convolution operand. Both the reader's
consumed convolution window and recurrent state now match solo
in all four placements on both ranks. With matched state and
reader projection inputs, stock reader QKVZ still differs at
position 49 on rank 0 and at 46, 47, and 49 on rank 1. Reduced
output differs at 47–48 and raw logits still differ in both mixed
arms. This isolates the reader projection from state carryover.
The endpoint restoration and independently reacquired lease passed.

The checkpoint-backed Block 16 reader reference authenticated identical
projection inputs at every position in both mixed placements. Relative
to solo, stock differed by two BF16 words at position 49 on rank 0 and
by one, one, and two words at positions 46, 47, and 49 on rank 1.
In the guarded reader replay
(`ie026-a12-block16-reader-qkvz.zzvJrFCh`), all eight
rank/placement applications preserved incoming native state and peer
rows. Effective QKVZ, convolution, gated normalization, and
TP-reduced attention output matched solo at all four positions.
Rank-local output differences remained but canceled after reduction.
The first unequal block exit remains Block 16, now only at position
49 on both ranks. Both mixed raw-logit comparisons remain unequal.
The next discriminator is the first unequal post-attention boundary
at position 49. The experimental endpoint and stream passed restoration
and the lease was independently reacquired and released.

The passive follow-up (`ie026-a12-block16-post-attention.DGf0Pk7a`)
preserved the causal run's raw logits, accepted wire, observer-off
controls, reduced attention and Block 16 exit. The incoming
residual at the MLP HyperConnection differs at position 49 in both
mixed placements on both ranks, before its normalization and packed
down projection. Its block input and injection match solo. The
captured Block 16 carried block and injection also match. The
router, experts, shared projection and MLP output differences are
downstream of an already unequal operand. Localize the production
of that residual before testing another projection substitution.
The experimental endpoint and stream were restored and the lease
was independently reacquired and released.

The residual trace (`ie026-a12-block16-residual.fR2UM55x`) moved
the remaining position-49 mismatch upstream. At the Block 15
reader's QSA output projection, the input is byte-identical on
both ranks. The local projection differs at position 49 on rank 1
in both mixed placements, and the difference survives reduction.
The Block 15 MLP HyperConnection receives the unequal reduced
output with matching carried residual and injection, then emits
the residual that reaches Block 16. The separately observed
Block 15 reader QKV differences do not change the selected
indices or attention result in these placements. A checkpoint
comparison of the rank-1 QSA output projection is the next
discriminator. Passive fidelity, endpoint and streaming restoration,
and independent lease release passed. Raw-logit parity remains open.

The Block 15 QSA output operand capture
(`ie026-a12-qsa15-reader-o.jJZEtiiy`) passed frozen raw-logit and
accepted-wire checks. On rank 1, position 49 has identical verified
input and a one-word BF16 stock difference in both mixed placements.
The independent checkpoint arithmetic matches solo exactly at all
2048 output words for that row. Rank 0 and repeat solo show no
stock placement differences. An isolated rank-1 replay payload
preserves verified stock words at positions 46–48 and carries the
exact reference at 49. The replay itself is pending. Endpoint and
stream restoration and independent lease release passed.

The rank-1 position-49 QSA output replay
(`ie026-a12-qsa15-reader-o-causal.EudpG2TU`) passed all four
applications with other focal and peer rows preserved. The
effective local and reduced QSA outputs, Block 15 MLP
HyperConnection residual, Block 16 residual entry, and Block 16
block exit match solo at all four positions on both ranks.
The first unequal reader block exit advanced to Block 17 in
both mixed placements. Raw logits still differ and accepted
wire remains frozen. The experimental endpoint and stream passed
restoration and the lease was independently reacquired and released.

The Block 17 reader capture (`ie026-a12-block17-frontier.uTcMu3Wo`)
preserved the preceding run's frozen raw logits, accepted wire,
observer-off output, and Block 16 and 17 exits. Both ranks match
through the attention HyperConnection and at the packed GDN
projection input. The stocked QKVZ projection is the first
observed difference. Against solo, rank 0 differs by 1, 1, 2,
and 1 BF16 words at positions 46–49 and rank 1 differs by
1, 1, and 2 at positions 47–49 in both mixed arms. Repeat solo
matches. Exact checkpoint-backed reader references are sealed
for both ranks. Their downstream causal replay remains open.
The experimental endpoint and stream passed restoration and the
lease was independently reacquired and released.

The Block 17 reader replay
(`ie026-a12-block17-reader-causal.fSIaEh7C`) preserved the
Block 16 exit, raw Block 17 packed projection operands and
peer rows. Effective QKVZ and convolution output now match
solo at all four positions on both ranks. The rank-1 recurrent
return still differs at 46–48 in both mixed placements, while
rank 0 agrees. The same three positions differ at the reduced
attention output and Block 17 exit. Position 49 is restored.
The next discriminator is the native recurrent state read and
its accepted writer lineage, compared before interpreting the
rank-1 recurrence mismatch as an arithmetic defect. Raw-logit
parity remains open. Endpoint and streaming restoration and
independent lease release passed.

Block 17 native lineage (`ie026-a12-block17-lineage.3fR6urKL`)
preserved the causal run's raw logits, accepted wire, observer-off
output, recurrent return, and block exit. Every reader cache read
matched the actual accepted writer. In both mixed placements rank 1
reads a different convolution window and recurrent state. Rank 0
reads a different window with matching recurrent state. The writer
QKV inputs match solo, while its actual packed QKV differs at
position 45 on rank 0 and 44 on rank 1. Repeat solo matches all
state reads. This places the rank-1 recurrent discrepancy downstream
of an already different state and identifies two new exact-input
writer projection witnesses. Checkpoint-backed writer operands and
a causal repair of those state transitions remain pending. Endpoint,
streaming and independent lease release checks passed.

The Block 17 writer operand run (`ie026-a12-block17-writer.CS7Mi9eK`)
preserved observer-off behavior, the accepted wire, frozen raw
logits, and native writer-to-reader lineage. Independent checkpoint
arithmetic certified the rank-0 position-45 and rank-1 position-44
writer QKVZ references against identical inputs across all four
sealed placements. Both ranks' packed captures authenticated
against the actual convolution operands. The private sealed plan
is available for a guarded joint writer replay. Restoration,
streaming, and independent lease release passed.

Block 17 joint writer replay reached the initial solo application on
both ranks in `ie026-a12-block17-writer-causal.RkdLGEFp`. During
the resident panel ROCm reported a GPU hang, the engine worker
died, and the request socket closed. The mixed replay and
numerical grade did not complete. The failed target container and
private receipts were retained. The existing lease initiated
restoration of the prior experimental container. Its API remained
unhealthy at the last check and the bounded restore process was
still active. No reset or additional GPU run was initiated. Check
the existing lease terminal receipt and baseline health before
admitting further physical work.

During follow-up, ai-deploy first answered SSH and showed the
experimental container running with the API resetting connections
and the lease still held. A fresh bounded SSH probe subsequently
returned `No route to host`. The last observed restore phase was
`restore_begin`. Terminal restoration and lease disposition
remain unverified. No new run or hardware reset was initiated.

After the owner reported the host back up, SSH confirmed a reboot.
The failed target and prior experimental container were stopped and
the lease was available. The exact prior experimental image was
started under that lease. Post-reboot restoration
(`ie026-a12-post-reboot-restore.tgUWbaOk`) passed health, chat,
reasoning, tool use, and streaming. The lease was independently
reacquired and released. No Block 17 mixed replay was launched.

The recovered previous-boot kernel journal records the first
AMD MES unrecoverable-state report and driver-initiated reset at
2026-12-17 03:40:20 UTC on PCI 0000:06:00.0. The application
reported its worker death at 03:40:54 UTC. The observer-off panel
had completed and the enabled panel did not complete. These
timestamps establish failure ordering without attributing the
hang to a specific operation. After HTTP 200 and independent lease
verification, one guarded post-reboot replay was started at
`ie026-a12-block17-post-reboot.Tl6WZC9r` with the prior pinned
plans, placement guards, restoration script, and resource limits.

The post-reboot Block 17 writer replay completed. All eight
rank/placement applications preserved peer rows and the native
convolution consumed the certified packed QKV. Both the reader's
convolution window and recurrent state matched solo in all four
placements on both ranks. The first unequal reader block exit
advanced to Block 18 in both mixed placements. Full raw logits
still differ and the accepted wire remains frozen. The experimental
endpoint and stream were restored and the lease was independently
reacquired and released.

A single passive Block 18 lease
(`ie026-a12-block18-frontier.XFZagQKx`) captured both packet roles
and native state lineage. The predecessor's raw logits, accepted
wire, and observer-off results held. In both mixed placements
the reader's attention HyperConnection and packed projection input
match solo. Stock packed QKVZ differs at positions 46–48 on rank 0
and 49 on rank 1. Independently graded writer projections differ
at 45 on both ranks with identical inputs, and the captured packed
outputs authenticate against the actual convolution operands.
The reader state read authenticates against the relevant accepted
writer. Both writer and reader checkpoint-backed plans are sealed
for the joint replay. Endpoint and stream restoration and
independent lease release passed. Strict raw-logit parity remains open.

The joint Block 18 replay (`ie026-a12-block18-causal.17x5sNF0`)
applied both certified reader and writer references across all
placements with peer rows preserved. Native convolution consumed
the corrected writer row at position 45, and effective reader
QKVZ matched solo at all four positions. The earlier writer
position 44 still differs on both ranks, where the projection
input already differs. Both mixed readers consequently still
ingest unequal convolution history and recurrent state. The
first unequal reader exit stays at Block 18 and raw logits
remain unequal. The next discriminator is the upstream writer
path feeding position 44, beginning with the preceding writer
exit and the Block 18 attention HyperConnection input. Restoration,
streaming, and independent lease release passed.

The writer frontier (`ie026-a12-block18-writer-frontier.9ECQaxPx`)
preserved frozen logits, accepted wire, observer-off output, and
the Block 18 writer's projection operands. The writer's Block 16
exit and Block 17 attention HyperConnection boundaries match solo,
despite earlier rank-local differences. The Block 17 GDN reduced
output differs at writer position 44 in both mixed placements.
The difference continues through its MLP HyperConnection and
Block 17 carried residual and block output into the Block 18
attention HyperConnection. Rank 1 has local GDN output differences
at 44–45 and rank 0 at 45. The next check compares the actual
writer projection inputs and reduced output so that downstream
Block 18 differences are not misclassified as independent defects.
Endpoint and stream restoration and independent lease release passed.

The Block 17 writer output projection grade
(`ie026-a12-block17-writer-o.fwV1aty2`) verified identical
operands across both rows, both ranks, and all four placements.
The frozen raw-logit, accepted-wire, and observer-off checks
passed. At the causal position 44 on rank 1, both mixed arms
match the exact checkpoint result while both solo arms differ
by one BF16 word. At position 45, rank 0 matches exact in mixed
and rank 1 matches exact in solo. The position-44 canonical
intervention would therefore change the solo arm. Its downstream
Block 18 plans were sealed under the previous solo trajectory
and must be reverified before reuse. A separate stock-solo causal
control would answer a different question and should be labeled
as such. Endpoint restoration, streaming, and independent lease
release passed.

The position-44 canonical output replay
(`ie026-a12-block17-canonical-o.hcK9JnYi`) made the writer's
Block 17 reduced output and Block 18 writer projection input
byte-identical to canonical solo at both focal positions on
both ranks. All four rank-1 applications preserved peer rows
and the other focal position. As expected, raw logits changed
from the legacy trajectory on both solo and mixed arms. Accepted
wire and observer-off controls remained exact, canonical solo
repeated exactly, and mixed full logits still differed.
The fresh Block 18 captures certify writer positions 44 and 45
on both ranks and reader QKVZ on both ranks against matched
inputs. The updated plans are sealed for joint replay. Endpoint
and streaming restoration and independent lease release passed.

The joint recertified Block 18 replay
(`ie026-a12-block18-recertified-causal.NuP2sTCv`) retained the
canonical Block 17 writer output and applied the new Block 18
references. The native convolution consumed both certified writer
rows, and the reader's convolution history and recurrent state
matched canonical solo in all rank/placement cells. Peer rows,
the accepted wire, observer-off output, and preceding reader exits
passed their frozen checks. Both mixed placements now match through
Block 18. The first unequal reader exit is Block 19, and full raw
logits remain unequal. Repeat solo is exact. The original
experimental endpoint and stream were restored and the lease was
independently reacquired and released.

The first Block 19 frontier attempt
(`ie026-a12-block19-frontier.J2eW1JdA`) stopped in the earlier
Block 4 canonical QKV guard. The live placement and projection
fingerprints did not identify an unconsumed sealed arm. This run
provides no valid Block 19 comparison. Restoration, streaming,
HTTP health, and independent lease reacquisition passed. The
stager now emits a bounded rejection receipt containing candidate
placement and digest-match booleans before raising the same error.
No guard was relaxed.

The QSA receipt cleanup exposed a second overlap in
`ie026-a12-block19-native-observer.8mS857o5`: the native
Block 19 HyperConnection trace already emits its residual
boundary, so the generic observer duplicated it. The fixture
failed closed. The stager now leaves the existing HyperConnection
probes in sole ownership of those sites. The endpoint stream and
lease restored successfully. The QSA19 comparison is reproducible
with `assess_heldout_qsa19_frontier.py` once a complete run is
available.

The corrected Block 19 run
(`ie026-a12-block19-native-only.OXf0ZoRQ`) passed the frozen raw
logit, accepted-wire, observer-off, and Block 18/19 exit checks.
Packed QKV first differs with identical input on the reader
(rank 0 position 48 and rank 1 positions 46, 47 and 49) and
writer (rank 1 position 44). Reader selector indices match
solo, but rank 1 main query and output-projection input differ
at 46. Reduced reader attention differs only at 46. Writer
reduced attention differs at 44 and 45, with the position-45
local output differences occurring on matched projection inputs.
These support separate QKV and output projection references
before a joint intervention. Endpoint and stream restoration and
independent lease release passed.

The Block 19 operand run (`ie026-a12-block19-operands.0CAPmLAd`)
passed frozen raw-logit, accepted-wire, and observer-off checks.
Checkpoint-backed arithmetic certified writer rank-1 QKV at
position 44 and output projection at 45 on both ranks. For the
reader, the exact QKV result agrees with solo at rank 0 position
48 and rank 1 position 46. At rank 1 positions 47 and 49 it
agrees with mixed. Reader rank-1 output at 46 has different
inputs and 417 differing stock words in both mixed placements.
It is downstream of the QKV difference and cannot establish
output-projection inconsistency at that row. Independent
equal-input output differences at other rows are retained in the
receipt. The next replay can resolve QKV before regrading its
downstream output operands. Endpoint, stream, and lease restoration
passed.

The Block 19 joint QKV replay
(`ie026-a12-block19-qkv-causal.Z0NTvDtJ`) authenticated four writer
and eight reader applications, with exact peer rows. The reader
and writer output-projection inputs now match solo. Reader reduced
attention and the Block 19 reader exit match at every focal
position on both ranks. Both mixed placements first differ at
Block 20 and still have unequal full raw logits. Accepted wire,
observer-off controls, and preceding reader exits passed. The
rank-local output projection witnesses remain separately recorded.
Endpoint and stream restoration and independent lease release passed.

Block 20 passive capture (`ie026-a12-block20-frontier.afZqDVfk`)
preserved the frozen logits, accepted wire, and Block 19/20 exits.
The Block 20 GDN projection input already differs at position 48
on both ranks, despite the matching Block 19 reader block output.
Rank 1 has a separate equal-input QKVZ difference at position 47.
Convolution and recurrent output differences are also present.
Block 19's writer reduced output still differs at position 45.
The retained post-QKV Block 19 operands now certify the writer
output projection at rank 0 position 45 and rank 1 positions
44–45. The reader's distinct local rounding differences have no
observed reduced-output effect in the captured placements.
The next replay uses the recertified writer plans and checks
Block 20 native lineage and the carried reader residual. The
Block 20 capture restored the experimental endpoint, stream,
and independent lease availability.

The Block 19 writer output replay
(`ie026-a12-block19-o-causal.4Zoqmg3c`) authenticated all eight
rank/placement applications with peer rows preserved. The writer
reduced output matches solo. Both ranks' Block 20 recurrent
state reads and recurrent return now match solo. Rank 1 still
has an unequal convolution window and one convolution-output
position. Block 20 exit matches on both ranks despite the local
differences. The Block 19 reader block, residual, and injection
exits all match, while the Block 20 attention projection input
still differs at position 48. Hashes across all decoder exits
place the next reader block difference at Block 21 for both
mixed placements. The full logits still differ. Accepted wire,
observer-off, endpoint, stream, and independent lease checks passed.

Block 21 capture (`ie026-a12-block21-frontier.rpE22hsj`) preserved
the frozen raw logits, accepted wire, observer-off output, and
Block 20/21 exits. Identical reader projection inputs produce
stock QKVZ differences at position 49 on rank 0 and 47–49 on
rank 1. Both reader references were sealed. On the writer, the
projection input already differs at 44 on both ranks. At 45
the inputs match and the rank-1 projection independently differs,
so that row was sealed for replay. Native lineage ties the reader
state to the accepted writer and authenticates the captured stock
writer output as the actual convolution operand. Correcting the
independent discrepancies and tracing the input at writer position
44 remain open. Endpoint, stream, and independent lease checks passed.

The Block 21 causal run (`ie026-a12-block21-causal.9YpS6FPM`)
applied the rank-1 writer position-45 reference and both reader
references with authenticated peer fidelity. The native convolution
consumed the certified writer row, and effective reader QKVZ
matches solo on both ranks across all placements. Both mixed
arms still consume different native convolution windows and
recurrent state on both ranks. The convolution output differs
at reader positions 46–47 and recurrent output at 46–49.
The Block 21 exit and raw-logit comparisons remain unequal.
The remaining writer position-44 input is the upstream
discriminator. The accepted wire, observer-off controls, prior
reader exits, endpoint, stream, and independent lease check passed.

The Block 21 upstream writer trace
(`ie026-a12-block21-writer-frontier.Y9kDnaLo`) preserved
the frozen raw logits, accepted wire, observer-off output, and
reader block exits. The Block 19 writer exit triple matches solo.
At Block 20 the writer's QKVZ projection inputs match on both
ranks. Its stock QKVZ first differs on rank 1 at positions 44
and 45. Rank-1 convolution and recurrent output differ at 44,
and the reduced attention preserves that difference through
the Block 20 writer exit into Block 21. This identifies the
Block 20 writer projection as the next independent checkpoint
comparison before retesting Block 21 native state. Endpoint
and stream restoration and independent lease release passed.

The Block 20 writer operand capture
(`ie026-a12-block20-writer-operands.AAqLrAJz`) reproduced the
frozen logits, accepted wire, placement, and writer boundary
hashes. On rank 1 the exact checkpoint reference agrees with
both mixed arms at positions 44 and 45. Both solo arms differ
by one BF16 word per position despite identical inputs. Rank 0
matches exact in all placements. The writer plan is sealed.
Applying it changes the canonical solo trajectory, so the
dependent Block 21 writer plan needs verification against the
new boundary before reuse. Endpoint, stream, and independent
lease release checks passed.

The canonical Block 20 writer replay
(`ie026-a12-block20-writer-causal.bLFkmv9r`) made the writer's
convolution, recurrent return, and normalized projection input
match solo on both ranks. A separate rank-0 output projection
difference at positions 44–45 persists despite matching inputs.
The reduced result still differs at 44 and propagates into
Block 21's writer input. Therefore the existing Block 21 plans
remain fenced on the old trajectory. Block 21 is still the first
unequal reader exit, and full raw logits remain unequal. Accepted
wire, peer rows, observer-off, endpoint and stream restoration,
and independent lease release passed. Capture the packed writer
output operands before attributing any remaining mismatch to
Block 21 arithmetic.

Block 20 writer output operands (`ie026-a12-block20-writer-o.9OAmtWje`)
preserved the previous raw logits, accepted wire, and observer-off
controls. The exact checkpoint reference matches both solo arms
at positions 44–45 on both ranks. Both mixed arms differ by
one BF16 word at positions 44–45 on rank 0 and one at 45 on
rank 1, with byte-exact inputs. Rank 1 position 44 matches
the reference throughout. Both writer ranks have sealed plans
for the witnessed differences. The next replay can check
the Block 21 inputs and lineage after this output correction.
Endpoint, streaming, and independent lease release passed.

The Block 20 writer output replay
(`ie026-a12-block20-writer-o-causal.vVopXPxw`) authenticated
eight applications with peers unchanged. Block 20 reduced
writer output and Block 21 writer QKVZ input now match solo
on both ranks. Block 21's reader recurrent state now matches,
but its convolution history still differs in both mixed
placements. The first unequal reader exit remains Block 21,
and full raw logits remain unequal. Fresh checkpoint grading
sealed independent Block 21 writer mismatches at rank 0 position
44 and rank 1 position 45 plus both reader projections. Accepted
wire, prior exits, observer-off, endpoint, stream and lease checks
passed.

The rebased Block 21 writer and reader replay
(`ie026-a12-block21-rebased-causal.PRAdB7x9`) authenticated the
rank-local application digests and peer-preservation receipts.
The observed convolution history and recurrent state match the
solo anchor in all four placements on both ranks. Exits through
Block 20 retain their previous fingerprints. Both mixed placements
now first differ at Block 22, and their raw target logits still
differ. The solo repeat remains exact. Observer-off position files
match the predecessor byte for byte. The original experimental
endpoint returned HTTP 200, its streaming smoke passed, and the
lease was independently reacquired after exit 0.

The Block 22 boundary trace (`ie026-a12-block22-boundary.tJeMbxRp`)
preserved all 40 predecessor exit fingerprints, accepted-wire
receipts, raw logits, and both observer-off position files. The
attention inputs match exactly. The first unequal boundary is GDN
QKV on rank 0 at position 49 and rank 1 at position 48, in both
mixed placements. The traced convolution output is exact on both
ranks, while the recurrent and normalized output first differ on
rank 1 at position 48. Both ranks see the difference in the reduced
attention output and block exit at position 48. The rank-0 QKV delta
is a separate witness from the observed position-48 exit difference.

The Block 22 operand capture (`ie026-a12-block22-operands.9bqii4rO`)
preserved all exit fingerprints, raw logits, accepted-wire receipts,
and the observer-off files. The packed projection inputs and
checkpoint shard hashes authenticate across both placements and
their controls. With identical inputs the rank-0 stock projection
differs by two BF16 words at position 49, where the certified
reference matches solo. The rank-1 stock projection differs by one
word at position 48, where the certified reference matches mixed.
The same result holds for both mixed placements. Both independent
reader plans are sealed in `block22-reader-plan.12HVl2I0`. The
writer operands were collected and await separate native-lineage
qualification.

The Block 22 reader replay (`ie026-a12-block22-reader-causal.7NAIpA49`)
applied both independently certified packed outputs with matching
stock-arm hashes and unchanged peers. Raw logits match their own
predecessor arm byte for byte, and Block 22 remains the first
unequal exit. The new native-state taps distinguish the ranks.
Rank 0 has exact incoming convolution and recurrent state. Rank 1
differs on both state components in both mixed placements. The
next discriminator is the rank-1 native writer's packed operands
and state commits, authenticated against its focal owner and both
accepted positions.

The Block 22 writer grading authenticated all eight captured packed
QKV operands against the corresponding native convolution receipts,
then independently evaluated the pinned checkpoint shards. Rank 1
has a one-word stock split at position 44 under exact input in both
mixed placements. The certified result agrees with the solo pair.
Rank 0's stock writer is geometry-invariant across this panel and
has no intervention plan. The guarded writer replay applies only
rank 1 position 44 in addition to the existing reader plans.

The guarded Block 22 writer replay
(`ie026-a12-block22-writer-causal.JwBfeQaM`) authenticated the
rank-1 position-44 correction in every placement, including the
native packed convolution operand. Other captured writer rows and
peer rows retain their certified digests. Convolution history and
recurrent state now match the solo anchor on both ranks. Block 22
exits match, and both mixed placements first differ at Block 23.
Their full raw logits still differ. The solo raw logits, accepted
wire, observer-off files, and predecessor exits through Block 21
remain exact.

The passive Block 23 trace (`ie026-a12-block23-boundary.TdfIjVQm`)
preserved all predecessor exits, raw logits, accepted wire, and
observer-off output. With exact QSA input, packed QKV first differs
on rank 0 at 47–49 and rank 1 at 48. Selector indices are exact.
Rank 0's projection input differs at 49 only, while local
projection outputs differ on rank 0 at 46–49 and rank 1 at 46–47.
The output projection therefore supplies an independent
same-input witness at 46–48 on rank 0 and 46–47 on rank 1.
Reduced output and the block exit differ at 46, 47 and 49 on both
ranks. The two projection families require distinct certificates.

The Block 23 capture (`ie026-a12-block23-operands.XuQixQVi`) passed
frozen exit, accepted-wire, raw-logit and observer-off comparisons.
The independent checkpoint reference certified packed QKV across
all four placements. At equal input, rank 0 stock differs by 2, 1,
and 2 BF16 words at positions 47, 48, and 49. Rank 1 stock differs
by one word at 48. The separate output projection also has
equal-input differences. Rank 0 differs by 2, 2, and 1 words at
46, 47, and 48. Rank 1 differs by 3 and 1 at 46 and 47. Rank-0
position 49 has different output-projection inputs, so its 356-word
stock delta cannot be attributed to that projection. The packed
plans in `block23-packed-plan.UBSlg6El` can be applied first while
recapturing output operands for a certificate at the new boundary.

After applying both independently certified Block 23 packed QKV
references (`ie026-a12-block23-reader-causal.uD6ijhfS`), effective
QKV, selector indices, attention output, and output-projection
input match exactly across all four placements on both ranks.
The remaining local output differences are at 46–48 on rank 0
and 46–47 on rank 1. Position 49 clears in both the reduction and
block exit. Positions 46 and 47 still differ at the exit. The
output operands now have a common input and were independently
certified against both checkpoint shards. The resulting plans are
in `block23-output-plan.nyhvDeQi`. Pre-Block-23 exits, accepted
wire, and observer-off output retain their predecessor digests.

The guarded Block 23 output replay
(`ie026-a12-block23-output-causal.E5uAlRA7`) authenticated both
projection applications and preserved all peer rows. The first
unequal exit moves to Block 26 in both mixed placements on both
ranks. Block 23 through Block 25 now match solo. The accepted wire,
observer-off position files, solo logits and predecessor exits
through Block 22 remain exact. Mixed raw logits still differ.

The passive Block 26 trace (`ie026-a12-block26-boundary.InvjHuAG`)
preserved accepted wire, observer-off output, raw logits and all
predecessor exits. The attention HyperConnection normalized input
matches on both ranks. Its low-rank down output first differs at
position 49 while injection remains exact. The GDN also shows
packed QKV differences at exact attention inputs, covering
positions 46–48 on rank 0 and 46–47 on rank 1. Position 49's GDN
input already differs, so its GDN output requires regrading after
the HyperConnection correction. The reduced attention and Block
26 exit differ at positions 46 and 49 on both ranks.

The captured Block 26 operands
(`ie026-a12-block26-operands.NJ3mWCfh`) authenticate against the
live boundary and pinned weights. Both HC ranks differ by one BF16
word at position 49 under identical input, and the checkpoint-backed
reference matches solo. The sealed plan in
`block26-hc-plan.YMBmwJhS` changes only the low-rank values of that
row. All other focal rows, injection and padding remain exact.
Packed GDN QKV also exhibits equal-input stock splits, and the
rank-1 local output projection has a one-word split at position 47
with identical input. The newly traced incoming convolution history
and recurrent state differ on rank 0 in both mixed placements and
match on rank 1. The writer operands are available for separate
certification after the HC intervention establishes its downstream
boundary.

The guarded Block 26 HC replay
(`ie026-a12-block26-hc-causal.iE5Dgm9v`) removes the position-49
attention-input difference on both ranks. Injection, peer rows,
accepted wire and observer-off responses are unchanged. Once
the inputs match, both GDN packed reader projections still
exhibit geometry-dependent stock differences, and both now have
independent checkpoint-backed plans. Rank 0 also has a two-word
packed writer split at position 44 with exact captured input and
matching native packed-output receipts. Its writer correction is
sealed alongside the reader plans. Rank 1 has no qualifying writer
difference. Block 26 still differs at the exit, and raw-logit
parity remains open.

The Block 26 GDN replay (`ie026-a12-block26-gdn-causal.fxF6JzvI`)
authenticates both readers and the rank-0 position-44 writer
projection, including the native packed convolution row. Incoming
history, recurrent state, packed QKV, convolution, recurrent
output, and normalized output match the solo anchor on both
ranks. Block 26 exits also match. The local output projection
still differs at identical inputs and reduces to a position-47
difference on both ranks. The first unequal block exit is now
Block 27, with mixed raw logits still unequal. Both Block 26
output plans were independently sealed in
`block26-output-plan.T9GQ9sQj`; the output replay also observes
Block 27 to check for remaining downstream differences.

The Block 26 output replay (`ie026-a12-block26-out-causal.o9ldyv1J`)
authenticated both reference applications and clears the remaining
position-47 reduced output difference. The first unequal exit
remains Block 27 and the mixed raw logits still differ. Block 27
QSA inputs and selector indices are exact; packed QKV differs
at 46 and 49 on rank 0 and at 46 and 47 on rank 1. The local
output projection also differs at equal inputs on both ranks.
The rank-0 position-49 projection input already differs, so its
output must be regraded after the packed projection correction.
The reduced attention result differs at 47 and 49 on both ranks.

The Block 27 capture (`ie026-a12-block27-operands.AAcuOaQD`) retains
all predecessor exits, accepted wire, observer-off files, and full
raw logits. Each affected packed QKV row differs by one BF16 word
under identical input: 46 and 49 on rank 0, 46 and 47 on rank 1.
The independent checkpoint certificate sealed both packed plans in
`block27-packed-plan.HrEKIvNb`. The output projection also has
same-input differences at 46–48 on rank 0 and 47–49 on rank 1.
Rank-0 position 49 differs by 383 stock words with a different
input and must be regraded after the packed replay.

The Block 27 packed replay (`ie026-a12-block27-reader-causal.cbQpwEJn`)
makes effective QKV, selector indices, attention result and
output-projection input exact on both ranks. The recaptured output
projection confirms same-input differences at 46–48 on rank 0
and 47–49 on rank 1. Reduction differs at 47 and 49, and position
49 still differs at the block exit. Both output reference plans
were independently sealed in `block27-output-plan.wfUnDpBC`.
The staged output replay also traces Blocks 28 and 29, preserving
the accepted-wire and observer-off gates.

The Block 27 output replay
(`ie026-a12-block27-output-causal.blNhmXTK`) authenticated both
output applications and preserves peers, observer-off responses,
and accepted wire. The first unequal exit moves to Block 28 in
both mixed placements and raw logits remain unequal. Block 28's
attention input matches exactly. Packed QKV differs on rank 0
at 48–49 and on rank 1 at 47–49, while rank-0 Z also differs at 46.
Both ranks show convolution differences at 46–47, preceding some
of the QKV differences in token order. The next capture therefore
includes the native writer, consumed state and packed projections
rather than attributing all convolution differences to the reader.

Block 28 operand capture
(`ie026-a12-block28-operands.l0nJ1ibG`) preserved frozen raw logits,
all exit fingerprints, accepted wire and observer-off output.
Checkpoint grading sealed packed reader plans on both ranks.
Both ranks' native incoming history and recurrent state differ in
mixed placements. The writer grader authenticated the native packed
convolution operands and found a same-input stock split at
position 45 on rank 1 only. Its writer plan addresses that
witness. The rank-0 state discrepancy still requires localization
if it survives the combined replay. The three sealed plans are
in `block28-reader-plan.0vYJ991V` and
`block28-writer-plan.7LjWi4nC`.

The Block 28 combined reader/writer replay
(`ie026-a12-block28-gdn-causal.UyUsVqaV`) verifies both packed
reader applications and the rank-1 position-45 writer application
against the native convolution operand. Reader QKV is now exact,
while incoming history and recurrent state remain unequal on
both ranks. The output projection inputs differ at all four
positions and cannot qualify for a same-input correction. The
earlier writer capture shows a changed position-44 input on both
ranks, with 1,831 and 1,916 different packed output words,
respectively. The next run extends the existing writer-specific
exit fingerprints through Block 27 to find where the position-44
input diverges. Accepted wire, observer-off output and all exits
through Block 27 remain exact on the reader path.

The passive writer sweep
(`ie026-a12-block28-writer-lineage.ex2rmreD`) preserved all exit
fingerprints, raw verifier logits, accepted wire, and observer-off
responses. Its writer-specific residual, block and injection taps
were populated from Block 2 through Block 27. Exits through Block
26 match both solo placements. The first unequal writer exit is
Block 27 at position 44, where residual and block output differ
on both ranks and injection stays exact. Position 45 remains
exact at these exits. The next guarded capture traces Block 27's
writer-specific QSA and HyperConnection boundaries and collects
the packed QKV and output projection operands in the same lease.

The Block 27 writer frontier
(`ie026-a12-block27-writer-frontier.UIjwOFHS`) confirms equal
writer QSA inputs and a one-word stock packed QKV split at rank 0
position 45 and rank 1 position 44. Rank 1 position 44 is also
the first differing main query, attention result, and local
output-projection input on the path to the shared exit. Rank 1
position 45 has a separate same-input local output split, which
does not appear in the captured reduced result. Both packed
writer plans are sealed in `block27-writer-plan.gv6eIlLN`.
The next replay applies those plans before regrading the output
projection. The downstream Block 28 position-45 intervention
continues to require an exact packet, weight and selected row.
Position 44 is left as computed after the intentional upstream
intervention, with peer preservation checked on the live result.

Applying both certified Block 27 writer QKV rows
(`ie026-a12-block27-writer-causal.m5OPd425`) clears the preceding
writer exit and makes the captured Block 28 writer inputs exact
on both ranks. Rank 0's consumed history and recurrent state now
match. Rank 1 still differs on both, despite preserving its
authenticated position-45 correction. Regrading confirms a
three-word stock split at rank 1 position 44 and the prior
two-word split at 45, with the two-row writer capture linked to
the native operand, accounting for the already applied position-45
reference. The rebased writer plan in
`block28-rebased-writer.Rg4JR8hD` covers both positions. This
restores full two-row operand authentication before applying the
combined correction. Frozen accepted wire and observer-off
responses held, while Block 28 still has the first unequal exit.

The rebased Block 28 replay
(`ie026-a12-block28-rebased-causal.5IVF8Cwa`) authenticates both
rank-1 writer rows against the actual native convolution operand.
History, recurrent state, normalized GDN output, reduced attention
output and block exit now match solo on both ranks. Isolated local
output-projection differences remain at identical inputs, but
cancel or round away in the observed TP reduction. The first
unequal exit moves to Block 29 on both mixed placements, and full
raw logits are still unequal. Accepted wire and observer-off
responses were preserved. The next resident capture exposes
Block 29 reader and writer projections and state lineage without
changing Block 28's already exact reduced result.

Block 29 capture (`ie026-a12-block29-operands.AsnYQEeD`) preserves
all predecessor exits, raw logits, accepted wire and observer-off
responses. Attention inputs are exact, but packed reader QKV has
same-input differences at 46 and 48 on rank 0 and at 46 and 47
on rank 1. The native writer also has same-input differences
at position 45 on rank 0 and at 44–45 on rank 1, each one BF16
word. Mixed history differs on both ranks, and recurrent state
differs on rank 1. Both reader and writer references were sealed
against the checkpoint in `block29-reader-plan.JWVgsDCC` and
`block29-writer-plan.8nF8Om9P`. The combined replay will establish
the aligned input boundary for any remaining output correction.

The combined Block 29 replay (`ie026-a12-block29-gdn-causal.3bh01mvW`)
authenticated both reader and writer applications, including the
consumed packed convolution rows. Both ranks match solo on incoming
history, recurrent state, packed QKV, convolution, recurrent
and normalized outputs, reduced attention, and the block exit.
Both local output projections still show one BF16-word difference
at position 47 under identical inputs, while the observed TP
reduction is exact. The first unequal exit is now Block 30 on
both mixed placements, and full raw logits still differ.
Accepted wire and observer-off output remain exact.

The Block 30 operand capture (`ie026-a12-block30-operands.pFf4JLhK`)
leaves all predecessor exits, raw logits, accepted wire and
observer-off responses unchanged. Both reader projections have
identical inputs and split at position 47 (three BF16 words on
rank 0 and one on rank 1). Native writer stock differs under
identical input at rank 0 positions 44–45 (two and three words)
and at rank 1 position 44 (one word). Mixed convolution history
differs on both ranks; recurrent state differs on rank 0 only.
Both reader and writer plans are independently sealed in
`block30-reader-plan.Jv7Fy4Kz` and
`block30-writer-plan.SjAGRqEk` for a combined replay.

The Block 30 GDN replay (`ie026-a12-block30-gdn-causal.tlg2JyDp`)
authenticates both packed readers and corrected native writer
rows. History, recurrent state, QKV, convolution and normalized
GDN output match solo on both ranks. With identical projection
inputs the local outputs still differ at 46 on rank 0 and at
47–48 on rank 1. The reduced output differs at 46, while the
Block 30 exit differs at 48. This leaves open an independent MLP
or HyperConnection difference after attention. Both checkpoint
output plans are sealed in `block30-output-plan.2NTr1cPe` and
the causal replay observes these downstream boundaries as well
as Block 31. Accepted wire and observer-off controls remain exact.

The Block 30 output replay (`ie026-a12-block30-out-causal.5zPVdMsz`)
clears the reduced attention difference and makes the captured
post-attention HyperConnection boundaries and MLP input exact.
Block 30 remains the first unequal exit at position 48, which
is also the sole mismatch at its MLP result on both ranks.
The Block 31 differences are downstream of that unequal block
output. Both output applications preserve peers, accepted wire,
and observer-off responses. The next capture splits shared
projections, router and routed-expert output using the existing
MLP observer and matched checkpoint operands.

The Block 30 MLP capture (`ie026-a12-block30-mlp.Q9tQEe3r`)
preserved raw logits, all earlier exit fingerprints, accepted wire
and observer-off output. Router output and the shared gate match.
The first unequal shared-expert operation is rank 1's gate/up
projection at position 48, where stock differs by one BF16 word
under identical input. The checkpoint certificate matches the
mixed word. Its downstream activation and shared down-projection
input already differ, so the latter is not a same-input witness.
Expert output and the MLP exit differ on both ranks at position 48.
The sealed plan `block30-shared-plan.gTup4SuU` changes only
rank 1 at position 48, with all other focal and peer rows preserved.

The guarded shared-expert replay
(`ie026-a12-block30-shared-causal.nWgrve4Q`) authenticates rank 1's
position-48 gate/up intervention and preserves its peer rows.
The effective projection, shared down input and output, expert
output, and MLP result all match solo. The unmodified stock
projection still exhibits its original one-word difference.
Blocks 30 and 31 now match at their exits. Both mixed placements
first diverge at Block 32, and their raw verifier logits remain
unequal. Observer-off output and accepted wire remain exact.

The Block 32 operand capture (`ie026-a12-block32-operands.bDHPe6TB`)
preserves all frozen exits, raw logits, accepted wire and
observer-off responses. The reader's normalized attention input
is exact but its packed projection splits at 47–49 on rank 0 and
46–48 on rank 1. Both checkpoint-backed reader plans are sealed
in `block32-reader-plan.eAQQUm2x`. Incoming convolution history
and recurrent state differ on both ranks. Both position-44 and
position-45 writer inputs already differ, with corresponding packed
outputs authenticated to native convolution. Neither writer rank
therefore qualifies for a same-input substitution. The combined
reader replay also extends writer exit fingerprints through Block 31
to localize the predecessor mismatch without importing any
uncertified writer result.

The Block 32 reader replay (`ie026-a12-block32-reader-causal.upZPfQ2Y`)
applies both certified packed references and preserves peers, accepted
wire, observer-off responses, and prior reader exits. The incoming
native state still differs on both ranks, and full raw logits remain
unequal. The writer exit sweep matches at positions 44–45 from Block
2 through Block 30. Block 31 is the first observed writer exit
difference: residual and block output differ at both positions on
both ranks, while injection stays exact. The next capture splits its
PLE, QSA and HyperConnection boundaries and records the writer QSA
operands in the same lease.

The Block 31 writer capture
(`ie026-a12-block31-writer-frontier.SpghqSCb`) preserved all
predecessor exits, raw logits, accepted wire and observer-off
responses. The PLE and attention HyperConnection boundaries match.
Rank 0's packed QSA projection first differs at positions 44 and
45 (two and one BF16 words) with identical inputs. Rank 0 output
projection inputs already differ at both positions. Rank 1's
packed projection and output input match, but its output projection
itself differs by two words at position 45. The two eligible
checkpoint-backed writer plans are in
`block31-writer-plan.MGGuEa08`. The combined replay authenticates
both and captures the updated writer outputs and Block 32 native
state before any additional intervention.

The Block 31 writer replay
(`ie026-a12-block31-writer-causal.UD0Cblw0`) aligns its writer
exit and the input to Block 32's writer on both ranks. The first
unequal reader exit moves to Block 33, although Block 32 incoming
history still differs on both ranks and recurrent state differs on
rank 0. Regrading the now-equal rank-0 Block 31 writer output
inputs found one stock BF16-word split at each of positions 44
and 45. The remaining Block 32 writer packed differences are
one and three words on rank 0 at 44 and 45, respectively, and
two words on rank 1 at 44. All three plans are independently
sealed in `block31-writer-output-plan.N11DWSYh` and
`block32-rebased-writer-plan.7tfOhdta`. The combined replay
retains full packet, input, stock output and peer checks. If
the upstream output intervention changes a sealed downstream
operand, the harness rejects the stale plan for recertification.

The combined writer replay (`ie026-a12-block32-writer-causal.t5BfFyvB`)
authenticates the Block 31 writer output and Block 32 packed writer
applications, including the native packed convolution operands.
Both ranks match at Block 32's incoming history, recurrent state,
QKV, convolution, normalized output, reduced attention and exit.
The same-input local projection differences at 46 and 48 do not
survive TP reduction, so those stock local outputs are preserved.
The first unequal exit remains Block 33 and raw logits still differ.
Accepted wire and observer-off output remain exact.

The Block 33 capture (`ie026-a12-block33-operands.Iq1PXdxb`)
preserved all frozen exits, full raw logits, accepted wire and
observer-off responses. Its exact reader inputs show packed
stock differences at 47–49 on rank 0 and 46 on rank 1. Native
writer inputs also match, while stock differs at 44–45 on both
ranks. The writer certificate authenticates the exact packed
native convolution inputs for these arms. Mixed incoming history
and recurrent state differ on both ranks. Both reader plans and
both two-row writer plans were independently sealed in
`block33-reader-plan.2YCj5wOO` and
`block33-writer-plan.3AX8wjPa` for the combined replay.

The combined Block 33 reader/writer replay
(`ie026-a12-block33-gdn-causal.UYJKQ1R4`) authenticates all
applications and the actual native convolution operands. History,
recurrent state, QKV, convolution, normalized output and reduced
attention match solo on both ranks. The remaining one-word local
projection differences at position 46 do not survive reduction.
Blocks 33 and 34 now match at their exits, and Block 35 is the
first unequal exit in both mixed placements. Full raw logits
remain unequal. Accepted wire and observer-off responses match.
The next capture traces Block 35 and collects its QSA reader
and writer inputs without substituting any newly observed results.

The Block 35 capture (`ie026-a12-block35-operands.gJwe6ckK`)
found identical QSA inputs and selector indices across placements.
Raw and effective QKV differed at two focal positions per rank in
each mixed arm. The same-geometry repeat matched solo. The
checkpoint-backed reader comparison found four differing BF16 words
on rank 0 and three on rank 1 in each mixed arm. The independent
reference differs from stock solo by one word on rank 0 and no
words on rank 1. Both rank plans are sealed in
`block35-reader-plan.uBdTQksP`. The reader projection, native history
writer and output projection require separate causal checks before
attributing the downstream attention mismatch. Observer-off controls
were byte-identical, and the prior endpoint passed restored health
and streaming checks after the lease was released.

[Block 35 reader reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block35-reader-reference.json)

The authenticated writer capture (`ie026-a12-block35-writer.x1PdsWNK`)
finds different QKV inputs at position 44 on both ranks. At position
45, the inputs match and rank 1 has three stock mixed differences,
making that position eligible for causal replay. Both writer output
projection inputs differ from solo at both positions, so the
observed differences cannot isolate output projection arithmetic.
The reader-only intervention uses the independently sealed QKV
references and preserves the writer path for the causal comparison.

[Block 35 writer reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block35-writer-reference.json)

The reader-only replay equalized effective QKV and selector indices
on both ranks and placements. Reduced attention and Block 35 exit
remained different. The resulting cache trace
(`ie026-a12-block35-cache.lNQ21gra`) authenticated the retained
tensor bytes against their producer receipts. Queries and selection
order matched. Logical position 44 was the only unequal FP8 key or
value byte source across all four focal rows, both arms and ranks.
Position 45 was byte-identical in the actual cache read. Its isolated
rank-1 writer projection discrepancy therefore does not explain
this attention mismatch. The same-geometry repeat matched queries,
K/V and attention bytes. The experimental endpoint passed
restoration and streaming smoke, with bytewise observer-off
controls and a released lease.

[Block 35 selected-token cache receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block35-cache-token-diff.json)

The position-44 writer trace matches the residual, block output and
injection through Block 33. Within Block 34, incoming attention
operands, the convolution, recurrent state and normalized state
match. The first measured divergence is rank 1's local GDN output
projection. It survives TP reduction and enters the outgoing
residual on both ranks while the block output and injection match.
The same-geometry repeat matches throughout. A subsequent capture
authenticates the projection operands directly for independent
checkpoint-backed grading.

[Block 34 position-44 writer lineage](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block34-writer-lineage.json)

The rank-1 Block 34 output projection had one BF16 difference at
writer position 44 with identical operands in both mixed placements.
The independently graded reference matched solo. Substituting that
one row (`ie026-a12-block34-writer-causal.NNR9XHEj`) authenticated all
four placements and preserved peer rows. Block 35 attention input
and selected FP8 K/V matched solo on both ranks, and block exits
were exact through Block 36. Block 37 remains the first unequal
exit in both mixed placements. Observer-off responses matched
byte for byte, and health, streaming and lease release passed.
This establishes causality for the position-44 history witness
under the frozen panel. Integrated raw-logit parity is still open.

[Block 34 checkpoint-backed projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block34-writer-reference.json)

With Block 36 exit and Block 37 attention input exact, the
authenticated Block 37 QKVZ projection differs across placement on
identical inputs. At position 46, the independent reference matches
mixed and differs from solo by one BF16 word on each rank. At
position 47, it matches solo and differs from mixed by one word on
rank 1. The same-geometry repeat matches stock solo. The two-rank
reference sealed in `block37-reader-plan.erEtZgtT` tests this
projection separately from possible writer history differences.
The first capture attempt correctly rejected a 64 KiB frame under
the smaller default limit. The rerun uses the existing 64 KiB GDN
descriptor limit with the same row and placement guards.

[Block 37 reader reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block37-reader-reference.json)

Block 37's guarded reader-only replay produced exact QKV and Z across
both ranks and mixed placements. Convolution still differed at
positions 46–48 and recurrent state, normalized output, reduced
attention and block exit differed at 46–49. The same-geometry repeat
matched. The next capture inspects incoming native state and writer
operands against the same sealed reader references.

[Block 37 reader causal receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block37-reader-causal.json)

Block 37's writer began with matching incoming state, but its
position-45 QKVZ input differed on both ranks, followed by different
incoming convolution and recurrent state at the corrected reader.
The expanded writer trace found exact Block 36 attention input,
then different position-45 QKV and convolution on rank 0. The
difference propagated through TP reduction and the outgoing Block 36
residual into the Block 37 writer. Same-geometry repeat matched.
The next capture authenticates Block 36's projection operands and
checkpoint shard before qualifying any substitution.

[Block 37 writer lineage receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block37-writer-lineage.json)

Block 36 rank 0 has two stock QKVZ words that change at position 45
with identical authenticated operands in both mixed placements.
The independent rounded reference differs by one word from each
stock path. Rank 1 matches the reference throughout. The sealed
one-row writer plan `block36-writer-plan.R9DHmAfO` preserves the
original stock receipts and tests the effect of the same canonical
writer outcome across placements on Block 37's incoming state.

[Block 36 writer reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block36-writer-reference.json)

The Block 36 writer correction restored Block 37's incoming history,
recurrent state and local outputs on rank 1. On rank 0, one focal
position still differed in convolution and recurrence, and the
difference survived TP reduction. In that corrected run, the Block 37
rank-0 writer had identical position-45 inputs and one different
stock BF16 word. The independent reference matched the mixed word.
Rank 1 matched throughout. The second writer reference was sealed in
`block37-writer-plan.bDNEe1F0` for a separate causal check.

[Block 37 writer reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block37-writer-reference.json)

The combined Block 36 and Block 37 writer corrections, with the
Block 37 reader reference active, restore incoming history,
convolution, recurrence, reduced attention and the Block 37 exit in
both mixed placements. Rank-local output differences remain at 46
and 49 on rank 0 and 48 and 49 on rank 1, but disappear in the TP
reduction. The first unequal block exit is now Block 38 at 48 and 49.
The known experimental endpoint passed restoration, streaming and
lease release checks after the causal run.

The Block 38 reader has identical attention inputs but six
differing stock BF16 QKVZ words on rank 0 and eight on rank 1 in
each mixed placement. The reference authenticates the checkpoint
shard, native input and split QKV/Z independently on both ranks.
It is sealed in `block38-reader-plan.OkrrkSoR`. Rank 0 also shows
local output differences at 48–49 with the normalized state exact.
The reader replay keeps the output projection in stock mode and
captures it again at the resulting inputs.

[Block 38 reader reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block38-reader-reference.json)

After the Block 38 reader correction, QKV, Z, convolution,
recurrence and normalized output matched on both ranks. The
authenticated local output projection still differed on rank 0
by one BF16 value each at positions 48 and 49 with identical
inputs. The independent reference matched solo exactly. The
position-48 difference survived reduction. Rank 1 had no output
projection difference. The rank-0 plan `block38-output-plan.PELygnGb`
is used in the next causal replay, which also traces Block 39's
incoming residual and attention boundaries.

[Block 38 output reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block38-output-reference.json)

The rank-0 Block 38 output correction restored byte-exact reduced
attention, carried residual, block output and injection across both
mixed placements. Block 39 receives exact attention inputs, while
its raw QKV differs at 46, 47 and 49 on rank 0 and at 46 and 49 on
rank 1. Selector indices match. The next run captures the Block 39
projections and selected cache payloads under the same geometry.

The Block 39 reader has three different packed BF16 QKV words on
each rank under identical inputs. The selected cache capture found
different queries at 46 and 47 on rank 0 with identical FP8 K/V,
and identical queries with a different FP8 key at history position
44 on rank 1. Selected logical positions, their order, and the
same-geometry repeat match. The QKV plans are sealed in
`block39-reader-plan.XITBsiTL` to separate the reader projection
from the persistent history difference.

[Block 39 reader reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block39-reader-reference.json)

The Block 39 reader correction restored rank 0 attention, while the
rank-1 position-44 key discrepancy remained. Rank 0 had three
additional local output projection differences at identical inputs.
Its output plan applies the authenticated independent reference.
Both ranks have matching position-44 writer inputs through Block 38.
Rank 1 then differs by one BF16 QKV word at position 44, where the
independent reference matches solo. The next guarded replay applies
only that writer reference with the earlier reader and output plans
retained. Rank 0's distinct position-45 projection difference has no
observed counterpart in its selected cache bytes.

[Block 39 writer reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-block39-writer-reference.json)

The Block 39 position-44 writer correction restores selected FP8 K/V
and attention across both ranks. Reduced attention and final decoder
block output match. The verifier hidden state matches, but stock
target logits differ in both mixed placements. The vocabulary
capture ties the difference to the rank-local projection before
gather, with identical hidden rows and exact checkpoint-shard
fingerprints. Stock differs from solo by 172 and 212 BF16 values on
ranks 0 and 1 respectively. The independent reference certifies
993,280 values across the two ranks. The guarded final replay
tests raw-logit parity against that reference.

[Final vocabulary arithmetic receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-head-arithmetic.json)

The guarded vocabulary replay restored exact target logits and
hidden-state fingerprints in solo, both mixed placements and the
same-geometry repeat across both ranks. All eight applications
authenticated the reference and preserved peer rows. Sampled and
rejected counts and accepted token HMACs match. The whole sampled-ID
buffer fingerprint differs even between same-geometry solos. The
observer hashes that entire tensor but computes the accepted HMAC
only over the first `sampled_count` IDs, so the full-buffer mismatch
is distinct from emitted-token parity. Its tail contents were not
inspected. Observer-off results, endpoint health, streaming and
lease release passed. This closes the frozen placement witness.
Operation-family qualification and held-outs remain open.

[Final causal parity receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-head-causal.json)

### Operation-family qualification after frozen parity

The earliest full-logit pass uses placement-bound causal references.
A family candidate must compute from live operands on an unseen
descriptor instance and preserve the same raw-logit and emitted-wire
checks where an integrated held-out request is admitted.

| Family | Existing independent evidence | Next discrimination |
| --- | --- | --- |
| GDN packed QKVZ and output | Prepared GPU execution over Blocks 12, 14 and 16 at M4/M8, plus live Blocks 17–18 | Reuse that prepared route with fixed selection on Blocks 37–38 and subsequent independent held-out operands. Compare exact BF16 values on both ranks with same-shape repeat, relocated rows and wrong-weight rejection. |
| GDN writer, convolution and recurrence | Native producer/consumer links and causal repairs across the frozen panel | Hold current rows and history fixed while varying peer placement. Perturb only history position in a negative control. Grade local, reduced and subsequent state separately. |
| Main QSA QKV and output | Checkpoint-backed Block 35 and 39 projection certificates | Grade prepared arithmetic on both descriptor shapes. Add isolated query-only and selected-key-only controls before measuring integrated cache parity. |
| Final vocabulary | Two independently authenticated checkpoint shards and exact frozen raw-logit replay | Qualify a computed candidate on independent hidden rows, exercise both ranks and hold gather and sampler controls fixed. Report its cost with matched stock without counting fixture installation as execution. |

The existing isolated GDN result is a numerical reference and a
performance control. Prepared execution was approximately 3× slower
for QKVZ and 4.5× slower for the output projection than paired eager
dense execution. It excluded plan construction and used synthetic
peers, so it supplies no integrated serving estimate. Retain the
frozen pass as an independent control when comparing faster
candidates. Exact canonical arithmetic and historical stock byte
equivalence are separate outcomes.

[Prepared GDN device receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn-family-device.json)
· [GDN family screen](../../benchmarks/results/20261208-ie-026/screen_successor_gdn_family.py)
· [Performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md)

### Bounded upstream reconciliation after the frozen witness

- vLLM's batch-invariance implementation constrains collective
  reduction and disables AITER and QuickReduce collective paths in
  that mode. Its published coverage does not establish Qwen4 GDN,
  native state and QSA invariance on dual gfx1201. The upstream GDN
  support issue remains relevant context. Treat this as a comparison
  contract, with actual dispatch and full-logit checks required.
  [vLLM batch invariance](https://github.com/vllm-project/vllm/blob/main/docs/features/batch_invariance.md)
  · [GDN coverage issue](https://github.com/vllm-project/vllm/issues/48613)
- The RDNA4 skinny-GEMM proposal is a dispatch-default lead. The
  late GDN and vocabulary witnesses require both stock dispatch
  identity and independently rounded words before attributing a
  change to that switch. Separately, upstream speculative row routing
  addresses recurrent-state execution ownership. Its applicability
  does not establish canonical BF16 projection arithmetic.
  [Skinny-GEMM proposal](https://github.com/vllm-project/vllm/pull/72063)
  · [Speculative row routing](https://github.com/vllm-project/vllm/pull/56531)
- AITER documents gfx1201 support as experimental, with coverage
  dependent on the kernel family. Its tuned BF16 dispatcher provides
  candidate entry points. Triton's AMD release notes include RDNA4
  code-generation changes. Neither source provides a descriptor-level
  exactness receipt for the measured M4/M8 K2048/N6144 witnesses.
  [AITER hardware coverage](https://github.com/ROCm/aiter)
  · [AITER GEMM dispatcher](https://github.com/ROCm/aiter/blob/main/aiter/tuned_gemm.py)
  · [Triton releases](https://github.com/triton-lang/triton/releases)
- hipBLASLt revalidates recorded solution indices against kernel
  names and may fall back to heuristics. A reproducible comparison
  needs the installed library identity, solution and observable
  dispatch for each geometry. A tuning-table identifier alone is
  insufficient evidence of a fixed numerical reduction.
  [hipBLASLt offline tuning](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/how-to/how-to-use-hipblaslt-offline-tuning.html)
- The Qwen4 architecture material describes sparse attention over
  selected history tokens. The position-44 case still requires
  following the actual cached bytes under the frozen owner and
  coordinates before crediting arithmetic or KV changes.
  [Qwen4 architecture overview](https://huggingface.co/blog/qwen4)

Keep the pinned stack for the next matched test. Screen alternative
dispatch on the already authenticated late operands, then advance
only candidates that preserve exact outputs and reduce observed cost.
This research pass did not establish an upstream replacement for
the causal chain or a reason to change the dependency baseline.

The prepared GDN QKVZ held-out challenge covered Blocks 37 and 38,
two ranks, and five placements per rank/block, including M6 with
focal offsets zero and two. It matched 491,520 BF16 output words.
All 20 changed-focal controls zeroed only the selected row output,
kept the other focal rows byte-identical and recovered the exact
original result when the original operand was restored. The peer
rows were synthetic. This qualifies the isolated descriptor
comparator against a stale-output failure mode and a new geometry.
It does not measure live request isolation or persistent state.

[Held-out geometry and changed-input receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-late-gdn-challenge.json)

### Live late-family computation in the frozen panel

The resident panel computed QSA QKV at Blocks 35 and 39 and GDN QKVZ at
Blocks 37 and 38 from authenticated live inputs and checkpoint weights.
All 32 applications matched the independent BF16 reference and preserved
peer rows across two ranks and four placements. Full target logits,
verifier hidden values, accepted-token HMACs and counts matched the
previous exact panel. Observer-off wire output and restoration streaming
also passed, and the experimental lease was released.

The observer still selects the focal rows using the frozen packet and
uses previously certified payloads at other sites. This result qualifies
the four computed sites within that panel. A separate request and a serving
implementation still require qualification.

[Live computation receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-live-late-family.json)

The follow-up additionally computed GDN QKVZ at Blocks 28, 29 and 30
from live inputs, replacing the sealed reader payload at the original
Block 29 frontier. All 56 applications across seven operators, both
ranks and four placements passed the same exact reference, peer,
raw-logit and accepted-wire checks. Observer-off responses and the
restored endpoint stream passed, and the lease was released.

The earlier natural family-tail run provides an independent history
for all 14 operator/rank pairs. Each pair has two distinct certified
inputs, both different from the new live input. Repeat solo and the
two mixed placements respectively agree within identical inputs.
Solo-to-mixed incoming activations differ in that earlier run, and its
full raw logits still differ. These receipts support the projection
arithmetic across histories and show where an upstream correction is
needed before it can yield end-to-end parity. The new run still uses
sealed writer interventions and does not qualify a general serving path.

[Block 29 live computation and cross-history receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-live-block29-family.json)

The Block 29 writer follow-up computes the packed QKVZ from the native
writer's live activations and authenticated checkpoint weight. It shares
the prepared four-row projection with the reader and substitutes only
position 45 on rank 0 and positions 44–45 on rank 1. All eight writer
applications and all 56 reader/projection applications match the prior
sealed results and preserve peer rows. The grader separately verifies
the packed operands consumed by native convolution, native recurrent
writes, history and recurrent state read by the next verifier step,
and the Block 29 reduced output and exit. Full raw logits and the
accepted wire remain exact inside the frozen panel.

[Block 29 live writer and native state receipts](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-live-block29-writer.json)

The Block 37/38 workspace discriminator bounds scratch by descriptor
even while switching checkpoint layers. It restored exact output after
repeated weight changes on both ranks and detected stale weights. The
measured repack cost supports reuse for eager cross-layer qualification.
Graph capture and serving performance require a different lifetime
strategy for packed weights.

[Workspace correctness and matched timing receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-gdn-repacked-workspace.json)

The shared-workspace variant passed the same resident panel with Block
32 and 33 readers added. Across seven GDN QKVZ sites and two QSA QKV
sites, all 72 live projection applications matched the authenticated
reference without changing peer rows. The eight live Block 29 writer
applications and native consumer receipts also matched. The grader
confirmed exact hidden values, full target logits and accepted wire,
identical observer-off positions, and successful restoration streaming
and lease release. All 18 operator/rank pairs also have independently
certified, distinct inputs from the earlier natural history.

The eager candidate retains one exact plan per descriptor per rank,
with 63.6 MiB of declared projection scratch across both widths versus
309.1 MiB for nine independent plans. These figures exclude output
buffers and other serving allocations. Weight-specific packed data is
regenerated as execution moves between layers. The guarded panel
still relies on sealed admission and other frozen corrections. It
supplies integration correctness evidence and leaves graph behavior
and matched serving performance open.

[Shared-workspace resident receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-live-repacked-family.json)

The isolated Block 37/38 graph test verified a second workspace
strategy that packs explicit weights inside capture. Both ranks
matched their independent certificates during eager execution, after
graph replay, and after restoring a changed input row. The shared
variant costs approximately 75–78 µs more per two-projection graph
replay than two dedicated prepared plans. This verifies a graph-safe
workspace lifetime for this operator pair. Full verifier graph,
concurrent serving and long-context qualification remain open.

[Graph replay evidence](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-gdn-repacked-graph.json)

### Independent C# null-coalescing trace

The stock peer bracket matched the coalescing request's positions, seed,
proposal, and verifier input on both ranks at positions 32–35. Both mixed
placements diverged at Block 0 on positions 33 and 35, and both had unequal
raw target logits. The repeated solo matched across all 40 decoder exits
and raw logits. The emitted token prefix and sample/reject counts matched
in every placement. The paired checked-overflow request changed seed and
input and was excluded from the focused comparison.

The focused bracket reproduced all stock positional responses and retained
observer-off parity. The original experimental endpoint passed streaming
smoke after restoration and the research lease was reacquired and released.
Block 0 is the first unequal observed boundary, so this request requires a
Block 0 internal trace before it can validate the Block 29 repair
end to end. [Stock pair receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-fresh-stock-peer-pair.json)
and [focused trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-stock-trace.json).

The [coalescing Block 0 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-frontier.json)
preserved the prior stock logits, decoder exits, and positional responses.
In both mixed placements and on both ranks, the first unequal observed
tensor is the attention GDN return at positions 33 and 35. The attention
HyperConnection stages and the GDN input match, as does the repeated
solo through every measured boundary. This reproduces the earlier C#
dictionary failure signature on an independent history. A matched
native-state and pre-projection capture is required to distinguish
GDN state or intermediate drift from output-projection rounding here.

The [native GDN and checkpoint-backed projection replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-gdn-out.json)
reproduced that frontier. Native convolution and recurrent reads, packed
projections, and normalized output-projection operands matched across
all four placements. The independent CPU reference certified 8,192 BF16
output words per rank. For each mixed placement, the rank-local stock
projection differs from solo in four words on rank 0 and one on rank 1
before the reduction. The reduced GDN return differs at positions 33
and 35. The earlier dictionary repair only intervened on rank 0, so its
scope cannot be assumed sufficient for this history. Both ranks require
the independent reference when testing the causal effect here. The
original endpoint passed streaming smoke and the lease was released.

The [two-rank causal replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-gdn-causal.json)
substituted independently certified GDN projection values for the four
matched focal rows in all placements, including solo. It verified the
stock projection, native state reads, peer rows, and observer-off
responses. The reduced projection and Block 0 exit now match exactly
in both mixed placements. The first remaining unequal exit is Block 1
at positions 32–35 on both ranks. Raw target logits remain unequal, while
the accepted token prefix and sample/reject counts still match. The repeat
solo is exact. The original endpoint passed streaming smoke and the lease
was reacquired and released.

The [coalescing Block 1 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block1.json)
reproduced the two-rank causal result and located the first unequal
boundary at PLE's packed K/V projection on both ranks and both mixed
placements. All four positions differ at this boundary. The carried
Block 0 outputs, PLE input, and PLE embeddings match, and the repeated
solo stays exact. This reproduces the earlier dictionary PLE signature.
Checkpoint-backed operand replay is still required on the independent
coalescing rows. The original endpoint passed streaming smoke and the
research lease was released.

The [independent packed PLE replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-ple.json)
authenticated identical input rows and the same checkpoint K/V weights
across all four placements. The CPU reference certified 40,960 BF16
words per rank. Each mixed placement differed from solo at seven key
words and five value words, identically on both ranks. Solo differs
from the reference at five key words, while mixed differs at five key
and five value words. The repeated solo was exact against the original
solo. This establishes placement-dependent arithmetic on identical
operands and qualifies the reference values for a causal substitution
on this witness. The run reproduced the prior Block 1 trace, restored
the original streaming endpoint, and released the lease.

The [causal packed PLE check](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-ple-causal.json)
verified every effective K/V row against the CPU reference and retained
the original stock operands and outputs as controls. The consumed PLE
key, value, gate, convolution input, and PLE return now match in both
mixed placements. The first subsequent unequal measured tensor is the
Block 1 attention input. The Block 1 exit and raw target logits remain
unequal, while the accepted wire and speculative counts still match.
The repeated solo remains exact. This directs the next trace between the
PLE return and the GDN input. The original endpoint passed streaming
smoke and the research lease was released.

The [attention HyperConnection replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-attn-hc1.json)
reproduced the PLE causal result and authenticated identical packed-down
inputs and checkpoint weights in all placements. At position 35, one
low-rank BF16 word differs in each mixed placement on both ranks.
Stock solo matches the independent down-projection reference for all
1,088 measured words per rank. The injection and padding words remain
exact, and the up-projection already receives a different operand at
position 35. This supports testing the existing low-rank-only repair
on the independent isolated word. The up-projection requires a new
matched-input comparison after the down projection is corrected.
The endpoint passed streaming smoke and the lease was released.

The [causal attention HyperConnection check](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-attn-hc1-causal.json)
applied the certified low-rank row at position 35 while preserving the
injection, padding, and all other rows. The up-projection operands and
stock outputs, Block 1 attention input, and observed convolution output
now match in both mixed placements. The first remaining unequal consumed
tensor is the Block 1 recurrent output. Raw target logits and the Block 1
exit still differ with exact accepted wire and repeat solo controls.
This narrows the next question to the actual recurrent state and native
operands consumed at entry. The original endpoint passed streaming smoke
and the lease was released.

The [Block 1 native-entry capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-gdn1-entry.json)
reproduced the full causal receipt and validated the Triton read
coordinates against the selected owner and accepted-token offset.
On both ranks and in both mixed placements, the convolution history,
accepted-token offset, and history span match the solo control. The
recurrent state bytes already differ at entry. The repeat solo matches
all inspected state fields. This moves the first demonstrated GDN
difference to carried state. A native state substitution can test its
causal effect while an earlier writer trace can locate its producer.
The original endpoint passed streaming smoke and the lease was released.

The [native prefill writer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-gdn1-prefill-writer.json)
links each of the eight focal reads to the preceding 32-row prefill
writer by physical state slot and chronology. On both ranks, the
prefill-produced state matches the scattered cache bytes, which
match the state later read by the verifier. The mixed/solo difference
therefore exists in the produced prefill state before cache storage.
The trace preserves the previous causal and native-entry receipts.
Prefill activation and kernel operand comparisons are still required
to distinguish upstream input differences from the recurrent kernel's
own arithmetic. The original endpoint passed streaming smoke and
the lease was released.

The [native prefill operand capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-gdn1-prefill-operands.json)
reproduces the causal and writer receipts. The Block 1 Triton prefill
kernel receives identical initial recurrent state across all four
placements. Its query, key, value, gate, and beta operands already
differ in both mixed placements on both ranks. The repeated solo
matches every observed operand. This shows an upstream input difference
before the native prefill kernel. It does not qualify arithmetic
invariance for the kernel on matched operands. The original endpoint
passed streaming smoke and the lease was released.

The [prefill projection trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-gdn1-prefill-projections.json)
matches each 32-row projection capture to the native writer by
physical slot and verifier chronology. Hidden activations, packed
QKVZ, and BA all differ before the prefill state write in both mixed
placements and on both ranks. The repeated solo matches. These frames
cannot adjudicate projection arithmetic on matched inputs because the
hidden activations already differ. The kernel operand hashes, state
links, and causal verifier receipts reproduce the prior runs. The
original endpoint passed streaming smoke and the lease was released.

The [Block 0 prefill frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-frontier.json)
links the 32-row focal sequence by prefill call and unique query length.
The peer has 31 rows, and state slots are local to each layer. Block 0
input and attention input match across placements. The first unequal
measured boundary is the Block 0 attention result, followed by its MLP
input, on both ranks in both mixed placements. The repeated solo and
all prior Block 1 projection and writer controls remain exact. The
first, wider probe stopped at its allocation guard. The successful
retry retained the guard and captured only the four Block 0 boundaries.
The original endpoint passed streaming smoke and the lease was released.

The [Block 0 prefill operand trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn0.json)
preserved the attention input and output fingerprints and the prior
Block 1 controls. The 32-row focal hidden input, packed QKVZ and BA,
Triton query/key/value/gate/beta, and initial recurrent state all
matched on both ranks and in all four placements. The first unequal
measured tensor remains the attention return. A recurrent output,
gated normalization, and rank-local output projection comparison
is now warranted on these authenticated operands. The original
endpoint passed streaming smoke and the research lease was released.

The [Block 0 prefill output trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn0-output.json)
finds matching recurrent output rows and matching gated-normalized
projection operands on both ranks. The rank-local output projection
already differs before tensor-parallel reduction in both mixed placements,
with an exact repeat solo. This is the same operator family as the earlier
verifier repair, now observed on the natural 32-row prefill. The next
reference must certify these prefill operands independently. Two wider
probes hit the allocation guard. The passing probe captured outputs in
a separate run and reproduced the frozen Block 0 input and output and
Block 1 controls. The endpoint passed streaming smoke and the lease
was released.

The [32-row prefill projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn0-certificate.json)
authenticates the normalized input, rank-local stock output, and live
weight digest against the matched trace and pinned checkpoint shards.
The independent CPU reference certified 65,536 BF16 words per rank.
Each mixed placement differs from solo in 19 words on rank 0 and 20
on rank 1. Solo differs from the reference in 41 and 22 words, while
each mixed placement differs in 34 and 21 words. The exact values
were retained in a private two-rank reference archive on ai-deploy.
The frozen projection and causal traces reproduced, the original
endpoint passed streaming smoke, and the lease was released.

The [guarded 32-row causal replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn0-causal.json)
verified the original operands, stock local projections, cache slot,
and certified reference on both ranks before substituting the focal
rows. Peers and observer-off responses stayed exact. Block 0 prefill
attention outputs, Block 1 prefill projection and kernel operands,
and the later native convolution and recurrent reads now match across
placements. Both mixed verifier paths moved their first unequal exit
from Block 1 to Block 2. Raw logits still differ, whereas the accepted
wire and repeat solo remain exact. The original endpoint passed
streaming smoke and the research lease was released.

The [independent Block 2 frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block2.json)
reproduces the complete prefill causal receipt. The carried Block 1
activations and Block 2 attention input match. The first unequal
measured tensor is split GDN QKV at position 35 on rank 0 and positions
32, 34, and 35 on rank 1. Convolution differs at 32–34, including
positions where the current QKV rows match. This warrants checking
carried convolution state independently of the current packed projection.
The repeat solo, observer-off, and accepted-wire controls pass. The
original endpoint passed streaming smoke and the lease was released.

The [Block 2 projection and native-state receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block2-qkvz-state.json)
reproduced the frozen frontier and certified 24,576 packed BF16 words
per rank on matched inputs and checkpoint weights. In each mixed
placement, rank 0 QKV differs by two words and Z by one. Rank 1 QKV
differs by four words and Z matches. The native entry convolution
history and recurrent state already differ on both ranks, while the
accepted offset and history span match. The second solo matches both
arithmetic and native state controls. The measured packed arithmetic
and carried input differences therefore require separate causal arms.
The original endpoint passed streaming smoke and the lease was released.

The [projection-only causal arm](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block2-qkvz-causal.json)
substituted certified QKVZ at the four focal rows on both ranks and
verified effective QKV and Z against the independent reference.
Stock operand fingerprints, both native entry states, and peer rows
were preserved. Convolution remains unequal at positions 32–34,
and recurrence remains unequal across all four focal rows in both
mixed placements. Block 2 remains the first unequal exit and raw
logits differ, with exact repeat solo, accepted wire, and observer-off
controls. This separates the packed projection correction from the
remaining carried-state problem. The original endpoint passed
streaming smoke and the research lease was released.

The [Block 2 prefill writer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block2-writer.json)
preserves the packed projection-only intervention and its verifier
receipt. For all eight native reads, the recurrent kernel output matches
the stored state and the later read, and the stored convolution window
matches its later read. The mixed prefill hidden activations already
differ before Block 2's packed projections. The packed QKVZ and BA,
then Triton query/key/value/gate/beta, differ on both ranks. Initial
recurrent state and the repeated solo match. This locates the remaining
state drift upstream of Block 2 prefill projection while excluding a
store/read discrepancy for this witness. The original endpoint passed
streaming smoke and the research lease was released.

The [upstream prefill frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block2-writer-frontier.json)
reproduces the frozen Block 2 writer. Across both ranks and all four
placements, Block 0 MLP input and output and Block 1 pre/post-PLE
hidden activations match. The first unequal captured boundary is
the Block 1 MLP result in both mixed placements, with an exact
repeat solo. Three intermediate taps were gated by the existing
verifier observer and yielded no prefill records. The measured
interval is therefore post-PLE through the MLP result, and does not
yet distinguish attention, HyperConnection, or MLP arithmetic.
The endpoint passed streaming smoke and the lease was released.

The [expanded Block 1 prefill frontier](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block2-writer-mid.json)
captured all three previously verifier-gated boundaries. Block 1
attention input is exact, and its attention result is the first
unequal measured output in both mixed placements on both ranks.
Its MLP input and result inherit the difference. The earlier causal
receipt separately verifies matched Block 1 packed projection and
native prefill kernel operands. The next discriminator can reuse the
Block 0 recurrent/output-projection observer on Block 1, with the
same authenticated slot and checkpoint controls. This tests whether
the same operator family accounts for the next carried-state producer
without independently reworking the intervening PLE or MLP. The
original endpoint passed streaming smoke and the lease was released.

The [Block 1 prefill output certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-block1-prefill-output.json)
reproduced the complete frozen writer and preceding decoder boundaries.
The recurrent output and normalized projection input match across
placements. The rank-local output already differs before reduction,
reproducing Block 0's operator-family signature at a second layer.
Independent CPU certification covered 65,536 BF16 words per rank.
Each mixed placement differs from solo by 16 words on rank 0 and 24
on rank 1. Solo differs from the reference by 20 on each rank, while
mixed differs by 16 and 21 respectively. The exact reference remains
private on ai-deploy for a guarded causal test. The original endpoint
passed streaming smoke and the lease was released.

The [Block 1 prefill causal rejection](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn1-rejected.json)
applied the certified 32-row output on both ranks for the initial solo
and verified peer preservation. The downstream Block 0 verifier
guard rejected both ranks at step 3. The seed and full input HMACs
changed, along with the live projection input and stock output.
Positions, proposal HMAC, descriptor, and checkpoint weight still
matched. This new prefill trajectory cannot reuse the old verifier
reference plan. The unchanged observer-off wave reproduced the stock
control. A producer-only comparison or the existing forced-history
methodology can establish causal state effects independently of the
new natural seed. The rejected run supplies no mixed or raw-logit
parity claim. The original endpoint passed streaming smoke and
the lease was released.

The [prefill-only producer experiment](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-producer.json)
uses the same 32-row focal prompt and 31-row peer with one generated
token and zero speculative drafts. Both ranks agree on prompt HMAC,
positions and solo/mixed geometry. Both certified prefill interventions
preserve peer rows and pass their stock operand and weight guards.
Block 0 and Block 1 attention outputs, Block 1 MLP output, Block 2
projection and kernel operands, and both Block 2 state writes match
across both mixed placements and the repeat solo. This causally accounts
for the earlier Block 2 writer drift in the prefill scope. Natural first
tokens still differ in both mixed placements, so it supplies no full
model score or verifier parity claim. The original verifier control
remains intact. The endpoint passed streaming smoke and the lease was
released.

The [40-layer prefill census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-census.json)
preserves the frozen producer inputs, state writes, both interventions,
and first-token responses. It compares all 32 focal rows at every
decoder block output on both ranks in four placements. Both mixed
placements first differ at Block 2 on prompt position 8 only, then
differ at every later measured block. All 40 repeat-solo outputs match
on both ranks. These are propagated downstream differences, and the
census does not independently attribute a fault to each later block.
Position 8 at Block 2 is the smallest next internal comparison. The
original endpoint passed streaming smoke and the lease was released.

The [Block 2 prefill checkpoint certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn2-output.json)
reproduces the complete frozen census and producer controls. Attention
input, recurrent output, and normalized projection operands all match.
The first differing step is the rank-local GDN output projection before
reduction, reproducing the same operator class on Blocks 0–2. Each mixed
placement differs from solo by 10 BF16 words on rank 0 and 12 on rank 1.
The independent CPU reference certified 65,536 words per rank. The
reference is staged privately for the next causal arm. A broader probe
hit the allocation guard. A focused retry kept the same guard, preserved
the earlier evidence, and restored the streaming endpoint and lease.

The [three-layer prefill causal census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn2-causal.json)
extends the same sealed reference gate to Block 2. The position-8
difference clears, all measured outputs through Block 3 match, and the
first unequal output moves to Block 4 at prompt positions 11, 13, 19,
and 31 on both ranks and both mixed placements. The focal coalescing
first token and text now match across placements while logprobs still
differ. The checked-overflow peer remains unequal. The matched prompt,
prior substitutions, Block 2 writer evidence, and solo repeats remain
exact. This is a producer-only result with no speculative decoding and
no matched raw-logit claim. The original endpoint passed streaming
smoke and the lease was released.

The [Block 4 prefill output certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn4-output.json)
reproduces the frozen three-intervention census. Attention input,
recurrent output, and gated-normalized projection input match across
all placements. The rank-local projection is the first unequal
measured tensor before reduction. Each mixed placement differs from
solo by 19 words on rank 0 and 14 on rank 1. The checkpoint-backed CPU
reference certifies 65,536 words per rank and is staged privately.
This is the fourth layer with the same measured prefill projection
mechanism. Subsequent candidate work can test a shared descriptor
route across these proven layers instead of adding another independent
layer implementation. The endpoint passed streaming smoke and the
lease was released.

The [shared live prefill candidate rejection](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-shared-family-rejected.json)
tested one prepared staged BF16 workspace per rank for the four proven
layers. The pinned backend uses explicit eager repacking. An initial
API mismatch was corrected before the numerical retry. The rank-zero
Block 0 solo candidate produced thirteen 0x7fc0 rejection words
at row 28, with all other words matching the CPU certificate. The
output guard stopped before substitution on that rank and before a
later-block family result. The workspace was 13,386,500 bytes.
This is a coverage limit of the selected numerical route on these
operands. No default or serving adoption follows. The narrowly relevant
next comparison is the existing extended exact fallback against the
same CPU certificate and a deliberate rejection control. The original
endpoint passed streaming smoke and the lease was released.

The [extended fallback rejection](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-shared-family-extended-rejected.json)
reproduced the same 13 sentinels and both original hashes with extended
fallback enabled. On authenticated checkpoint and captured input words,
the independent integer oracle reproduced all 13 expected finite results.
Their nonzero product exponent spans were 126–131, above the extended
route's 100-bit limit. A further increase in fallback queue capacity
would leave this arithmetic limit in place. The remaining candidate is
a full-range exact repair restricted to unresolved cells, with the same
CPU equality and failure controls. The guarded run exited at the
rejection, restored the endpoint, completed its stream smoke, and
released the lease.

The [guarded full-range replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-full-range.json)
recovered all 13 rejected cells on each of four rank-zero Block 0
placements. All 32 live projection receipts across Blocks 0, 1, 2, and 4
matched their CPU certificates and preserved exact peer words. The
first mixed-placement discrepancy advanced to Block 5 on both ranks,
and the repeated solo census stayed exact. The first Block 0 measurement
included setup and compilation (299.64 ms). Subsequent rank-zero Block 0
observations were 0.55–0.56 ms for the guarded projection path. These
single-panel operation timings do not establish serving throughput.
The original endpoint passed health and streaming smoke and the lease
was reacquired after exit. The next discriminator is the first Block 5
boundary under the existing frozen placements.

The [Block 5 boundary replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn5-frontier.json)
reproduced the full frozen decoder census and all 32 previous
projection receipts, ignoring elapsed timing. Both mixed placements
already differ at the attention input on both ranks. The subsequent
recurrence and normalized projection operand both differ, so these
samples do not establish a fresh output-projection defect. The next
trace observes the incoming residual, carried block, and injection at
entry and immediately before attention HyperConnection. The earlier
endpoint passed health and streaming checks and the lease was released.

The [Block 5 entry replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn5-entry.json)
preserved the same census and projection receipts. In both mixed
placements and on both ranks, the residual already differed at
Block 5 entry while the carried MLP block and carried injection
matched. The same split persisted immediately before attention
HyperConnection. The decoder census tracks the MLP block output,
so its matching Block 4 entry did not cover the residual returned
beside it. The narrow next check is the outgoing Block 4 residual
and its attention-to-MLP HyperConnection operands. Endpoint health,
stream completion, and lease release were verified.

The [Block 4 residual replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-gdn4-residual.json)
reproduced the frozen census, both solo controls, and all 32 projection
receipts. The residual already differs before Block 4 attention
HyperConnection, while its incoming block and injection match.
Block 4 attention result and MLP input match, and the residual
difference persists through Block 5 entry. This narrows the search to
the early decoder carry stream. The reusable residual grader verifies
all four placements and the prior projection receipts before comparing
boundary operands. The original endpoint passed health and streaming
checks and the lease was released.

The first early decoder sweep exceeded the unchanged 32 MiB per-rank
operand capture budget before it produced a complete census. Both workers
rejected the capture. The compact retry stages only the residual at
three boundaries per early block and preserves the original byte guard,
four placements, and independent projection checks.

The residual-only retry still exceeded the byte guard with three sites
per early block. Its endpoint restoration, completed stream, and released
lease were checked before staging a single return probe per block. This
reduces new retained tensors from 12 to four per placement and keeps
the unchanged 32 MiB limit. The two rejected runs contribute capture
budget evidence and no numerical verdict.

The [single-return replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-early-residual-returns.json)
completed under the original capture limit. Residual returns matched
through Block 2. Block 3 first differed in both mixed placements on
both ranks, with the repeated solo control exact. The decoder census
and the 32 frozen projection receipts reproduced. This brackets the
first measured residual divergence to the QSA block without establishing
which operation causes it. The next staged trace compares its attention
and MLP HyperConnection boundaries. Endpoint health, stream completion,
and lease release were verified.

The [Block 3 residual trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-qsa3-residual.json)
reproduced the full census and prior projection receipts. Both ranks and
mixed placements matched at attention HyperConnection input and output.
At MLP HyperConnection entry only the attention result differed. The
carried residual and injection still matched, and the return residual
then differed. This narrows the causal search to the QSA attention path
between those two boundaries. The original endpoint passed health and
streaming checks and the lease was released before the QSA operation
trace began.

The [Block 3 QSA operation trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-qsa3-operations.json)
found exact raw QKV, effective QKV, and output-projection input across
the frozen placements. The projection return differed in both mixed
arms on both ranks. This confines the observed discrepancy to the
output linear path, including its rank reduction. A subsequent
rank-local capture authenticates the live projection weight against the
checkpoint and can distinguish local arithmetic from reduction drift.
The operation trace completed and the original endpoint passed health
and streaming checks before the new lease.

The [QSA rank-local certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-qsa3-out-certificate.json)
authenticated the loaded BF16 checkpoint shards and exact focal
inputs across all four placements. The stock projection differed
from solo before TP reduction by 19 words on rank 0 and 15 on rank 1
in each mixed placement. The independent checkpoint-backed integer
reference certified all 65,536 words per rank. The sealed intervention
reuses the prepared projection family on the QSA descriptor with the
existing CPU equality and peer guards. The capture exited successfully,
restored the original health and streaming endpoints, and released
the lease.

The sealed QSA intervention run
`ie026-a12-coalescing-prefill-qsa3-out-apply.fJ0EXTa9` stopped during
startup smoke before `resident_panels_begin`. At 14:45:57 UTC on
December 17, AMD MES queue removal failed on PCI `0000:03:00.0` and
the kernel began a driver-initiated reset. The target exited without
an OOM kill. The original endpoint container started with its pinned
image, but its health probe reset the connection and the restoration
script still held the lease at the last check. This run supplies no
candidate numerical result. Preserve the staged certificate and
require verified device and endpoint recovery before another hardware
run.

Read-only recovery checks found AMD KFD workers in uninterruptible
sleep in `kfd_process_wait_gpu_reset_complete` for more than 123 seconds.
A vLLM worker was also blocked in SVM migration. SSH stayed reachable,
but the original endpoint health request continued to reset. The boot
ID was `83bd41c1-a194-489f-b8c4-ec031033b8fc`. The staged manifest
`1b1e04ea2ed239c43099541f73e39e1a85d68864702bb3778be0c7ac221bb7b3`
and resident preflight still verified. The observer activation marker
was absent and there were zero QSA causal receipts, confirming that
the candidate arithmetic was never enabled during the failed smoke.

After the owner recovered ai-deploy, both R9700s enumerated and the
original endpoint passed functional and streaming smoke. Fresh
QSA run `ie026-a12-coalescing-prefill-qsa3-recovered.WvibSCYa`
passed its CPU comparison on both ranks at solo step 003 with exact
peer rows. Isolated operation timings were 0.237 and 0.232 ms, with
zero full-range repairs. The following Block 4 invocation rejected
its old certificate after the upstream QSA result changed. Both ranks
reached the same guard. The run supplies two QSA solo receipts and no
mixed-placement closure. Original endpoint health, streaming, and
lease release passed. The next bracket retains the upstream sealed
interventions and captures the new Block 4 stock operands before
using another independently certified correction.

The [refreshed Block 4 bracket](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-qsa3-block4-refresh.json)
passed all eight live QSA projection checks and preserved all 24 earlier
GDN projection receipts. QSA return and Block 3 residual matched across
all placements. The earliest unequal decoder block is now Block 4 on
both ranks in both mixed arms. Its refreshed normalized inputs match,
while the stock rank-local projection differs by 24 and 18 words
respectively. The independent CPU reference certifies 65,536 words per
rank. The original endpoint passed health and streaming checks and the
lease was reacquired before staging the combined QSA and refreshed Block
4 replay with the same operand, stock, and peer guards.

The [combined QSA and refreshed Block 4 replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-qsa3-block4-combined.json)
passed all 40 live projection checks with exact peer rows, exact
observer-off controls, and repeat-solo equality. Mixed decoder output
matches through Block 4. Block 5 entry now matches across all placements
for residual, carried block, and injection. Block 5 is the first
remaining unequal decoder output on both ranks. Its earlier trace
started with a different incoming residual, so the refreshed Block 5
trace uses the now-matched entry and preserves all five sealed
projections. The original endpoint passed health and streaming checks
and the lease was reacquired.

The [matched-entry Block 5 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-block5-certificate.json)
reproduced all 40 upstream receipts, the full census, and observer-off
controls. Entry carry, attention HyperConnection operands, attention
input, GDN recurrence, and normalized projection input matched in both
mixed placements. The rank-local stock projection was the first
unequal boundary, by 12 BF16 words on rank 0 and 18 on rank 1. Both
checkpoint shards and all 65,536 output words per rank were independently
certified. The sealed follow-up extends the same projection route to
Block 5 with unchanged equality and peer guards. Endpoint restoration
and lease release were verified before the next run.

The [six-projection replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-block5-apply.json)
passed 48 live CPU equality and peer checks across both ranks and four
placements. Earlier decoder output matches through Block 5, including
the measured Block 5 attention and MLP returns. Observer-off evidence
stayed exact and the repeated solo census matched. Block 6 now has the
first unequal decoder output in both mixed placements. The remaining
divergences still preclude an end-to-end numerical verdict for this
witness. Endpoint, stream, and lease checks passed before starting the
Block 6 boundary trace.

The [Block 6 family trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-block6-certificate.json)
reproduced the full census, all 48 upstream receipts, and observer-off
controls. Entry, attention input, GDN recurrence, and normalized
projection input matched. Stock rank-local output differed by 14 and 23
words on ranks 0 and 1 respectively, in each mixed placement.
Independent checkpoint arithmetic certified all 65,536 words per rank.
The original endpoint and stream recovered and the lease was verified
free before the guarded combined trial began.

The [seven-projection replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-block6-apply.json)
passed 56 live rank-and-placement projection checks and exact peer
guards. Both mixed arms match solo through Block 6, including its
attention and MLP returns. The observer-off wire and repeat-solo
controls also match. QSA Block 7 is the first unequal decoder output.
The focused next panel distinguishes QSA input, packed QKV, and
rank-local output projection while retaining the same seven certified
interventions. Endpoint health, streaming, and lease release passed
before the new panel began.

The [QSA Block 7 certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa7-certificate.json)
verified the frozen census, observer-off evidence, and all 56 upstream
projection receipts. QSA input, packed QKV, and output-projection input
matched. Mixed stock rank-local output differed by 22 and 33 words
before reduction on ranks 0 and 1 respectively. The independent CPU
reference certified 65,536 output words per rank. This is a second
measured QSA member of the same output linear family. The next trial
reuses the parametrized QSA gate with the new sealed operands. Endpoint
health, streaming, and lease release passed before it began.

The [eight-projection replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa7-apply.json)
passed 64 live rank-and-placement projection checks and exact peer
guards. Both mixed arms match solo through Block 7, including the QSA
projection result. Observer-off and repeat-solo controls stayed exact.
Block 8 is the first unequal decoder output. The next bounded panel
captures Blocks 8–10 together with the same byte budget, allowing
matched-input sites to be independently certified and incoming-drift
sites to be excluded from local arithmetic attribution. Endpoint
health, streaming, and lease release passed before it began.

The [Blocks 8–10 family census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn-family.json)
reproduced the full frozen census, 64 prior projection receipts, and
observer-off evidence. Block 8 attention input, recurrence, and
normalized projection operands match. Its rank-local stock output
differs by 19 and 17 words on ranks 0 and 1 in both mixed placements.
The checkpoint reference certified 65,536 outputs per rank. Blocks 9
and 10 already receive unequal normalized inputs, so their local
projection differences remain unresolved. The next guarded replay
applies only the Block 8 certificate and keeps both downstream
captures. The original endpoint passed health and streaming checks
and the lease was released before launch.

The [Block 8 correction and downstream census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn8-apply.json)
passed 72 guarded projection checks, preserved observer-off and repeat
solo controls, and moved the first mixed decoder discrepancy to Block 9.
Under the corrected upstream path, Block 9 normalized operands match
across all four placements. Its stock rank-local outputs differ by 22 and
17 words on ranks 0 and 1 respectively, and the checkpoint reference
certified 65,536 words per rank. Block 10 still receives unequal operands.
The next run reuses the same family gate at Block 9 and retains the Block
10 witness. The original endpoint passed health and streaming checks and
the lease was reacquired before launch.

The [Block 9 correction and downstream census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn9-apply.json)
passed 80 guarded projection checks, preserved observer-off and repeat
solo controls, and moved the first mixed decoder discrepancy to Block 10.
Block 10 now receives identical normalized operands. Its stock rank-local
outputs differ by 23 and 20 words on ranks 0 and 1 in each mixed arm.
The independent checkpoint reference certified 65,536 words per rank.
The next trial applies that certificate and captures QSA Block 11 input,
packed QKV, and output projection in the same guarded panel. Endpoint
health, streaming, and lease release passed before launch.

The [Block 10 correction and QSA 11 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn10-apply.json)
passed 88 guarded projection checks and moved the first unequal decoder
output to Block 11 on both ranks and mixed placements. QSA input, packed
QKV, and normalized output-projection operands matched. The pre-reduction
stock output differed by 22 and 27 words on ranks 0 and 1, respectively.
The independent reference certified 65,536 output words per rank. The
next panel applies the sealed QSA certificate and traces GDN Block 12,
retaining the existing paired controls. Original endpoint health,
streaming, and lease release were verified before launch.

The [QSA Block 11 correction and GDN Block 12 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa11-apply.json)
passed 96 guarded projection checks. The QSA output and decoder census
match through Block 11. Block 12 receives equal attention and normalized
projection inputs. Its stock rank-local output differs by 25 and 23
words on ranks 0 and 1 in both mixed placements. The checkpoint reference
certified all 65,536 outputs per rank. The next panel applies this
certificate and captures Blocks 13 and 14 under the same guard.
Original endpoint health, streaming, and lease release were verified
before launch.

The [Block 12 correction and carry census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn12-apply.json)
passed 104 guarded projection checks. The first unequal MLP decoder
output moved to Block 14, but the Block 13 stock rank-local projection
already differs on identical normalized operands, by 12 and 24 words
per rank in both mixed placements. Its checkpoint reference certified
65,536 words per rank. Block 14 receives unequal projection inputs.
The follow-up applies the Block 13 certificate and observes the
incoming carry tuples at both blocks. The endpoint passed health and
streaming checks and released the lease before launch.

The [Block 13 correction and Block 14 live capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn13-apply.json)
passed 112 guarded projection checks. All observed incoming residual,
carried block, and injection tensors match at Blocks 13 and 14. The
first unequal decoder output remains Block 14, where normalized
projection input now matches and the stock rank-local output differs
by 22 and 14 words on ranks 0 and 1 in both mixed placements. Independent
checkpoint arithmetic certified 65,536 outputs per rank. The next
panel applies Block 14 and captures QSA Block 15 with the same controls.
Endpoint health, streaming, and lease release passed before launch.

The [Block 14 correction and QSA 15 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn14-apply.json)
passed 120 guarded projection checks and matched the decoder census
through Block 14. Block 15 input, packed QKV, normalized output-projection
input, and reduced projection output all match. Its stock rank-local
output differs by 25 and 45 BF16 words in both mixed placements before
reduction, and the independent reference certified 65,536 words per
rank. Because the measured reduced output is already exact, the local
difference alone does not establish the cause of the Block 15 decoder
mismatch. The next sealed run applies the local correction and captures
the downstream attention and MLP boundaries to distinguish those
mechanisms. Endpoint and lease checks passed before launch.

The [Block 15 causal replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa15-apply.json)
passed 128 guarded projection checks. With the local correction, QSA
output, attention return, and MLP input and output are exact across all
placements. The first unequal decoder block moves to 16. This proves
causal closure for the measured Block 15 placement disparity with the
canonical intervention, while the previously exact reduced projection
hash alone did not identify its downstream cause. Block 16 has identical
projection operands and unequal stock rank-local results, by 16 and 26
words across the two ranks. The independent checkpoint oracle certified
65,536 words per rank. The next replay applies Block 16 and checks
Blocks 17 and 18. Original endpoint and lease checks passed before launch.

The [Block 16 correction and downstream family trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn16-apply.json)
passed 136 guarded projection checks and moved the first unequal
decoder output to Block 17. Its normalized projection inputs match,
while stock rank-local output differs by 19 and 27 words on ranks 0
and 1 in each mixed placement. The independent checkpoint reference
certified 65,536 words per rank. Block 18 still receives unequal
operands. The next sealed run applies Block 17 and recaptures Block 18.
Original endpoint health, streaming, and lease release passed before
launch.

The [Block 17 correction and Block 18 capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn17-apply.json)
passed 144 guarded projection checks and localized the first unequal
decoder output to Block 18. Its normalized projection inputs now match
across all placements. Stock rank-local output differs by 20 and 22
words on ranks 0 and 1 in each mixed arm, and the independent checkpoint
reference certified all 65,536 outputs per rank. The next panel applies
the sealed correction and observes the QSA Block 19 path, including
before/after Engram PLE boundaries. Original endpoint and lease checks
passed before launch.

The [Block 18 correction and QSA 19 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn18-apply.json)
passed 152 guarded projection checks and moved the first unequal
decoder output to Block 19. The active checkpoint lists PLE layer IDs
`[2]`; the Block 19 conditional PLE hook never ran. Its QSA input,
packed QKV, projection input, and reduced output match. The rank-local
stock output differs by 33 and 40 words on ranks 0 and 1 in both mixed
placements, and the independent reference certified 65,536 outputs
per rank. The next panel tests whether the sealed local intervention
clears the decoder mismatch and captures Blocks 20 and 21. Endpoint
health, streaming, and lease release passed before launch.

The [Block 19 causal replay and downstream family census](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa19-apply.json)
passed 160 guarded projection checks. The QSA return and MLP output
match across placements, and the first unequal decoder block advances
to 20. Block 20 normalized inputs match, but stock rank-local outputs
differ by 31 and 14 words on ranks 0 and 1 in each mixed placement.
Independent checkpoint arithmetic certified 65,536 words per rank.
Block 21 still receives unequal inputs. The staged intervention applies
Block 20 and retains the Block 21 capture boundaries. Endpoint health,
streaming, and lease release were verified before launch.

The [Block 20 causal replay and Block 21 capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn20-apply.json)
passed 168 guarded projection checks and moved the first mixed decoder
mismatch to Block 21. Its normalized projection inputs now match across
all placements, and stock outputs differ by 20 BF16 words on each rank
in both mixed placements. The independent checkpoint reference certified
all 65,536 words per rank. The next replay applies Block 21 while
capturing GDN Block 22 and QSA Block 23 rank-local operands to distinguish
local effects from inherited drift. Original endpoint, streaming, and
lease checks passed before launch.

The [Block 21 correction and Block 22/23 capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn21-apply.json)
passed 176 guarded projection checks and moved the first unequal
decoder output to Block 22. Its normalized operands match. Stock
rank-local results differ by 20 and 26 BF16 words on ranks 0 and 1,
and the independent checkpoint reference certified 65,536 outputs per
rank. QSA Block 23 still has unequal output-projection operands, so
the next panel applies Block 22 and also traces the QSA sub-boundaries.
Original endpoint health, streaming, and lease release passed before
launch.

The [Block 22 correction and QSA 23 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn22-apply.json)
passed 184 guarded projection checks and matched the decoder census
through Block 22. At Block 23, QSA input, packed QKV, and normalized
projection inputs match. Stock local projection differs by 25 and
38 words on ranks 0 and 1 before reduction, and the reduced output
also differs. The independent checkpoint reference certified 65,536
outputs per rank. The next panel applies the sealed correction and
captures Blocks 24 and 25. Original endpoint health, streaming, and
lease release passed before launch.

The [QSA Block 23 correction and GDN family capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa23-apply.json)
passed 192 guarded projection checks. QSA output matches and the
decoder census is exact through Block 23 in both mixed placements.
Block 24 sees identical projection inputs but differs before reduction
by 24 and 19 stock words on ranks 0 and 1, respectively. The independent
checkpoint reference certified 65,536 outputs per rank. Block 25
receives unequal projection inputs. The next panel applies the sealed
Block 24 certificate and captures Blocks 25 and 26 under the same
budget. The original endpoint passed health and streaming checks
and the lease was verified free before launch.

The [Block 24 correction and downstream family trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn24-apply.json)
passed 200 guarded projection checks and moved the first unequal
decoder output to Block 25. Its normalized projection inputs match,
while the stock rank-local output differs by 29 and 28 words on ranks
0 and 1 in each mixed placement. The independent checkpoint reference
certified 65,536 outputs per rank. Block 26 retains unequal inputs.
The next guarded panel applies Block 25 and repeats the Block 26
capture. Original endpoint, streaming, and lease checks passed
before launch.

The [Block 25 correction and Block 26 capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn25-apply.json)
passed 208 guarded projection checks and matched the decoder census
through Block 25. Block 26 now receives identical projection operands.
Its stock output differs before TP reduction by 22 and 29 BF16 words
on ranks 0 and 1 in each mixed arm. The independent checkpoint reference
certified all 65,536 words per rank. The next panel applies the sealed
Block 26 correction and traces the QSA Block 27 projection path.
Original endpoint health, streaming, and lease release passed
before launch.

The [Block 26 correction and QSA 27 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn26-apply.json)
passed 216 guarded projection checks and reproduced paired
observer-off and repeat-solo controls. The first unequal decoder
output moves to Block 27. QSA input, packed QKV, projection input,
and reduced output all match across placements, while the stock
rank-local projection has 31 and 21 unequal BF16 words on ranks
0 and 1. Independent checkpoint arithmetic certified 65,536
words per rank. The next guarded run tests the sealed correction
and captures Blocks 28 and 29. Endpoint health, streaming, and
lease release passed before launch.

The [QSA Block 27 correction and downstream capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa27-apply.json)
passed 224 guarded projection checks. The decoder census is exact
through Block 27 in both mixed placements. Block 28 now sees identical
normalized projection operands. Stock rank-local output differs by
25 and 24 BF16 words on ranks 0 and 1, respectively. The independent
checkpoint oracle certified 65,536 words per rank. Block 29 still
receives unequal inputs. The next guarded panel applies Block 28 and
captures Blocks 29 and 30. Endpoint health, streaming, and lease
release passed before launch.

The [Block 28 correction and Block 29/30 capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn28-apply.json)
passed 232 guarded projection checks and matched the mixed decoder
census through Block 28. In this prefill witness, Block 29 receives
identical projection inputs but has 25 and 16 unequal rank-local
stock BF16 words, respectively. The independent checkpoint reference
certified 65,536 words per rank. Block 30 still receives different
operands. This prefill result is distinct from the original frozen
Block 29 GDN verifier case, whose separate downstream raw-logit
closure is preserved. The next panel applies the Block 29 prefill
certificate and retains the Block 30 capture. Endpoint and lease
checks passed before launch.

The [Block 29 correction and Block 30 capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn29-apply.json)
passed 240 guarded projection checks and moved the first prefill decoder
mismatch to Block 30. Block 30 receives identical projection inputs,
with 20 and 26 unequal stock words on ranks 0 and 1. The independent
reference certified 65,536 outputs per rank. The next panel applies
Block 30 and observes QSA Block 31. Endpoint restoration and lease
release passed before launch.

A staged-source audit found that the historical helper routed four
QSA diagnostic phases labeled 15, 19, and 27 through Block 11's
`observe_qsa` branch. Earlier statements of exact QSA input, packed QKV,
and reduced output at those three layers are withdrawn. The raw
rank-local linear captures were correctly scoped to their stated
layers and retain their independent certificates. The applied
intervention receipts, separately captured decoder attention/MLP
boundaries, and decoder census retain their original scope. The
six affected receipts identify the invalid phase labels. The revised
probe checks the exact layer name at the common observation entry point.
The staged Block 31 source was checked for that binding.

The [Block 30 correction and layer-bound QSA 31 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn30-apply.json)
passed 248 guarded projection checks. The decoder census matches
through Block 30. The QSA 31 source binds the trace to layer 31 before
its per-stage capture. It records identical input, packed QKV, and
projection inputs, then unequal pre-reduction output by 23 and 42 BF16
words on ranks 0 and 1 in both mixed placements. The projection return
also differs. The checkpoint reference certified 65,536 outputs per
rank. The next panel applies Block 31 and observes Blocks 32 and 33.
Original endpoint recovery and lease release passed before launch.

The [QSA Block 31 correction and tail GDN capture](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa31-apply.json)
passed 256 guarded projection checks. The layer-bound QSA return
matches and the decoder census is exact through Block 31. Block 32
receives identical normalized operands but differs before reduction by
9 and 18 BF16 words on ranks 0 and 1. The independent checkpoint
reference certified 65,536 outputs per rank. Block 33 still receives
unequal inputs. The next guarded panel applies Block 32 and captures
Blocks 33 and 34. Original endpoint health, streaming, and lease release
passed before launch.

The [Block 32 correction and Block 33 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn32-apply.json)
passed 264 guarded projection checks with the observer-off controls
intact. Block 33 receives identical normalized operands. Its stock
rank-local output differs from solo by 24 and 23 BF16 words on ranks
0 and 1 in both mixed placements. The independent checkpoint reference
certified all 65,536 words per rank. Block 34 receives unequal operands.
The original endpoint passed health and inference smoke, and the lease
was reacquirable before starting the guarded Block 33 replay.

The [Block 33 correction and Block 34 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn33-apply.json)
passed 272 guarded projection checks. Under identical normalized
operands, the Block 34 rank-local stock outputs differ from solo by 25
and 24 BF16 words on ranks 0 and 1 in both mixed placements. The
independent checkpoint reference certified 65,536 words on each rank.
The Block 34 replay stages a projection trace bound to QSA Block 35
and keeps the prior receipts and observer-off controls frozen.

The [Block 34 correction and QSA Block 35 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn34-apply.json)
passed 280 guarded projection checks. The exact-layer QSA trace places
the first difference after the output projection. Its input, packed QKV,
and projection input match. Stock pre-reduction output differs by 24 and
23 BF16 words on ranks 0 and 1 in both mixed placements. The independent
checkpoint reference certified the full rank-local output. The staged
Block 35 replay carries forward the frozen controls and observes the
next two GDN projection boundaries.

The [QSA Block 35 correction and Block 36 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa35-apply.json)
passed 288 guarded projection checks. Block 36 now receives identical
normalized inputs. Stock rank-local output differs by 17 and 27 BF16
words in both mixed placements. The independent checkpoint reference
certified all 65,536 words per rank. Block 37 still receives unequal
inputs. The staged Block 36 replay will test whether the same projection
mechanism explains the next mismatch.

The [Block 36 correction and Block 37 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn36-apply.json)
passed 296 guarded projection checks with exact observer-off controls.
The first mixed decoder mismatch is Block 37, which receives identical
normalized operands. Stock rank-local outputs differ by 23 and 22 BF16
words in both mixed placements. The independent checkpoint reference
certified 65,536 words per rank. The staged Block 37 replay observes
Block 38 with the same bounded capture and authenticated inputs.

The [Block 37 correction and Block 38 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn37-apply.json)
passed 304 guarded projection checks. Block 38 receives identical
normalized focal operands, yet stock output differs by 21 and 16 BF16
words before reduction in both mixed placements. The independent reference
certified 65,536 words per rank. The staged Block 38 replay captures the
final QSA block using its exact module label.

The [Block 38 correction and QSA Block 39 reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-gdn38-apply.json)
passed 312 guarded projection checks. The first divergence is now the
final decoder block. On identical operands, stock QSA output before
reduction differs by 36 and 24 BF16 words across the two ranks in both
mixed placements. The checkpoint reference certified the complete
rank-local outputs. The staged Block 39 replay also captures the
authenticated focal final hidden row and full vocabulary logits before
masking or sampling, limited to one row at each of the four frozen
placements. The raw score captures stay in private ai-deploy scratch.

The [QSA Block 39 correction and prefill vocabulary receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-combined-qsa39-apply.json)
passed all 320 guarded projection checks. All 40 decoder exits and the
final focal hidden row are byte-identical across the four frozen
placements on both ranks. Raw pre-mask scores still differ in exactly
53 of 248,320 BF16 words in each mixed placement, with maximum absolute
difference 0.03125 and exact argmax agreement. Both ranks observe the
same gathered scores. The independent checkpoint reference certified
all 248,320 words. It differs from stock in 18 solo words and 49 mixed
words. Live head weight and rank-local score authentication for this
prefill witness is the next discriminator. The endpoint passed health
and streaming recovery and the lease was reacquirable.

The [rank-local vocabulary report](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-vocabulary-local.json)
authenticated the live loaded BF16 shards against the independent
checkpoint hashes. The mixed placements differ from solo by 30 and
23 rank-local words, respectively. Both raw local vectors match their
sections of the gathered scores byte for byte. The decoder census
and observer-off controls remain exact. The divergence originates
in the local vocabulary projection before gathering.

The [live vocabulary replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-vocabulary-live.json)
computed the canonical BF16 output from the authenticated live row and
weight shard on both GPUs before gathering. All 248,320 pre-mask logits
match the independent reference exactly in all four placements, with
320 earlier projection receipts and the decoder census intact. Both
mixed placements match solo for focal token IDs, text, finish reason
and returned logprobs. The peer wire and observer-off controls match
their frozen returns. The projection-and-copy interval was 3.17–3.21 ms
per rank when warm and 1.31–1.32 s on first invocation, with a declared
37,954,588-byte maximum tiled workspace. Those timings exclude the
weight authentication step and do not represent serving throughput.
This closes the exact prefill score and wire gates on the frozen witness.
Qualification across independent schedules and model families remains open.

### December 17 upstream check and independent qualification order

The restored control image `d08e2271326f` reports
`0.34.1rc1.dev0+g937ab3837` and `rocm101`. Its vLLM label matches
the Qwen4 merge. The repository distribution's stack manifest has a
different vLLM pin. Public vLLM main was
`3a01b2953960a2860ce4d746db27506aa3677c38` at review.
[Qwen4 vLLM merge](https://github.com/vllm-project/vllm/pull/71659)
· [Transformers merge at e5f7ee364564d7ab48ae13507bbbb7bd4326fbda](https://github.com/huggingface/transformers/pull/51678)
· [Qwen reference at a2d8b7b6ebc9500b13725877f2cefacae5e72e25](https://github.com/QwenLM/Qwen4/tree/a2d8b7b6ebc9500b13725877f2cefacae5e72e25)

| Upstream evidence | Applicability to IE-026-A12 |
|---|---|
| [vLLM #73680](https://github.com/vllm-project/vllm/pull/73680), open at `3495d75be9d44c3c799646e9cccf82dfd7aaea5e` | Sparse MLA and top-k determinism work. The new prefill result exposes rank-local BF16 projection differences with identical inputs, independently of gather. Revisit stable top-k separately if the next QSA witness diverges at selection. |
| [vLLM #48613](https://github.com/vllm-project/vllm/issues/48613) and [GLM-5.3 DFlash2 #70168](https://github.com/vllm-project/vllm/issues/70168), both open | GDN batch-invariance and batch-dependent KDA input projection on another architecture are related investigation leads. The latter is an NVIDIA witness with its own geometry. |
| [vLLM #74243](https://github.com/vllm-project/vllm/issues/74243), open | The staged `qwen3_dflash2.py` (SHA-256 `7bc0e8a8081b8434c15300b29132cd7cebc0aab4c98ae03ab62db32cba37f03f`) has the reported Python branches. Both dispatch predicates use tensor `is_cuda`, which is also true of ROCm GPU tensors under PyTorch's CUDA-compatible HIP API. The selected GPU branches call registered Triton custom ops. Preserve actual dispatch evidence on the next DFlash2 control before attributing a GPU discrepancy to fallback math. |
| [vLLM #72063](https://github.com/vllm-project/vllm/pull/72063), open at `95684d0e03b4586d8f8ed7c617bf50bc27006e34` | The author's single-R9700 throughput evidence motivates a scoped dispatch A/B if timing shows the same path. The setting change does not establish a numerical contract across the geometries used here. |
| [AITER #4188](https://github.com/ROCm/aiter/pull/4188), merged as `3febddf6a1017549d3eef1ef02846a089fbe1c9c` | gfx1201 FlyDSL attention optimization. The distribution AITER pin `84077b3c0461dac1f0f3f8b9590a9282e2035a2f` precedes it in public ancestry. This is a future matched attention benchmark lead, separate from the BF16 dense projection contract. |
| [Triton #8444](https://github.com/triton-lang/triton/pull/8444), merged as `2e205939563748597ae70eb95fdb16058fd3b4bf` | gfx11/gfx12 BF16 dot lowering predates the distribution Triton pin. Observed kernel dispatch and independent output certificates remain necessary when changing tile or compilation policy. |
| [TheRock #7881](https://github.com/ROCm/TheRock/issues/7881) and [#9228](https://github.com/ROCm/TheRock/issues/9228), both open | The former concerns batched GEMM performance, the latter spawn-dependent R9700 throughput. Retain paired session and operation evidence before attributing Radiance's session variability to hipBLASLt. |

Use an independent prompt history with preserved solo/paired order first.
Separate a same-geometry held-out history from a genuinely different
schedule. Record the first differing tensor or raw score before any
intervention. The frozen intervention manifests bind exact histories,
operands and placements, so none transfers to a new witness as a
runtime policy. Qualify the operation family under the new operands
before the first new combined replay. Keep a matched no-draft target
control beside DFlash2, and add MTP where the same workload geometry
can be authenticated. No stack updates were applied in this review.

### Independent history under matched prefill geometry

The [stock independent Python arithmetic witness](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-independent-stock-prefill-census.json)
replaced the focal prompt with a distinct authenticated 32-token
history and retained the 31-token checked-C# peer. All historical
intervention payloads were removed. The admitted layouts matched the
earlier panel, including the focal slot 1 in both mixed placements.
The two solo runs agree bit for bit. Both mixed placements first
diverge at decoder Block 0 on both ranks. The final focal hidden row
differs in 2,030 of 2,048 BF16 words and the raw logits in 246,020 of
248,320 words. The focal argmax and emitted token agree while returned
logprobs differ from solo. The stock observer preserves the off-wave
wire fields and positional wire. A reverse submission order preserved
the physical focal slot, so this panel establishes a genuinely
independent history under the same geometry. A separate physical
placement test and Block 0 operand localization remain open.

The independent Block 0 trace reuses the existing bounded GDN operand
capture. The first attempt,
`ie026-a12-independent-stock-prefill-block0.Y5TmwcPo`, stopped when
the raw projection capture parsed `layer0.out_projection` as though
it had the `frontier.layerN.out_projection` prefix. It supplies no
numerical result. The corrected parser takes the layer from the
component immediately preceding the operation, retaining the 32 MiB
per-rank limit. The retry begins only after the original endpoint
passes health and streaming and the experimental lease is released.

The [independent Block 0 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-independent-prefill-block0-trace.json)
preserved stock decoder outputs, raw scores and request admission.
Attention input, packed projection, kernel operands and recurrent
output agree across all placements. The normalized output projection
operands also agree, but the rank-local output differs by 30 and 23
BF16 words in both mixed placements. This reproduces the same first
differing operation as the original prompt. The independent checkpoint
reference certified all 65,536 output words per rank. Endpoint health,
streaming and lease release were verified before launching the guarded
live Block 0 replay with the new prompt's reference.

The [independent Block 0 live replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-independent-prefill-block0-apply.json)
matched the checkpoint certificate in all eight rank/placement checks,
with inputs, stock projection and peer rows preserved. The first
mixed-versus-solo decoder difference moved to Block 1 on both ranks.
The focal token and text still match, while returned logprobs differ.
The original endpoint passed health and streaming, and the lease was
released before launching the targeted Block 1 operand capture.

The [independent Block 1 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-independent-prefill-block1-trace.json)
preserved the earlier Block 0 replay, raw scores, decoder census and
wire. Before and after PLE, the attention input and observed GDN kernel
operands match. The normalized output projection input also matches.
The rank-local stock output changes by 22 and 20 BF16 words on ranks 0
and 1 in each mixed placement. The independent checkpoint reference
certified all 65,536 words per rank. The staged replay adds only this
new authenticated reference and shifts the operand capture to Block 2.

The [independent combined Block 0–1 replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-independent-prefill-block1-apply.json)
passed 16 live rank/placement checks with exact observer-off controls
and the original Block 0 receipts intact. Block 2 is now the first
mixed mismatch. The normalized inputs match and stock output differs
by 19 and 13 BF16 words on the two ranks in both mixed placements.
The checkpoint reference certified all 65,536 words on each rank.
Before applying further per-layer interventions, the queued stock
schedule keeps the 32-token Python focal history and changes the
C# peer from 31 to 34 tokens. It verifies that solo scores remain
unchanged and records the actual slot and scheduled token boundaries.
This tests a new mixed geometry with a reworded peer, so it does not
isolate geometry from peer content.

The [alternate stock mixed schedule](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-stock-prefill-census.json)
keeps the Python focal history and moves it from slot 1 in a 63-token
batch to slot 0 in a 66-token batch, with a reworded C# peer. The first
unequal decoder block remains Block 0. The two mixed schedules match
each other byte for byte at all 40 decoder exits, the final hidden row
and all raw scores across both ranks. Solo also matches across runs.
Mixed scores still differ from solo in 246,020 words. This narrows the
difference to what the two tested mixed cases share. It does not
identify a kernel dispatch threshold or establish invariance for
untested peer layouts. The queued Block 0 trace will verify whether
the shared operation has the same exact operands across both
geometries before reusing any certificate.

The first alternate Block 0 trace captured mixed kernel and recurrent
boundaries, but skipped the mixed attention and projection probes
because the old observer limited those probes to 64 total tokens.
That run supplies no cross-layout projection certificate. The revised
observer admits exactly the frozen panel's 32-token solo and 66-token
mixed geometries. Its focal slice and existing 32 MiB per-rank budget
still apply. The staged rerun requires endpoint recovery and lease
release, and the transfer grader checks the original stock wire and
raw scores before authenticating the projection.

The [alternate Block 0 transfer trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-block0-trace.json)
preserved the stock census, raw scores and wire. Between the 63-token
and 66-token mixed layouts, the exact focal projection inputs and
stock local outputs match on both ranks in all four placements. The
independent checkpoint computation certified all 65,536 words per
rank, with the same input, weight and reference output hashes as the
first layout. The alternate manifest records its own live placements.
It is queued for a guarded live replay after endpoint restoration.

The [alternate live Block 0 replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-block0-apply.json)
matched all eight CPU-certified rank/placement checks with unchanged
stock operands, peer rows and observer-off controls. Block 1 is the
first mismatch in both mixed placements. Compared with the corrected
63-token panel, all 40 decoder outputs and the raw focal hidden and
vocabulary score frames match byte for byte for each corresponding
placement on both ranks. The alternation therefore validates live
Block 0 certificate transfer between the two tested packed
geometries. Mixed-versus-solo focal logprobs still differ.

Pipeline [21275](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/21275)
passed at `a292b9b4` after restoring immutable MHM copies to the
archive and keeping the active adapted workspace code. The checks
cover the 146 archived artifacts and the registered CPU controls.
Hardware results retain their own narrower qualification receipts.

The [combined GDN transfer](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-gdn012-transfer.json)
checked the independent Block 1 and 2 certificates directly against
the live authenticated operands and stock outputs of the alternate
66-token layout. The four frozen placements and both ranks passed all
24 live checks across Blocks 0–2, with all peer rows and observer-off
controls preserved. Block 3 is now the first unequal decoder exit.
Focal token IDs and text still agree, and focal returned logprobs still
differ from solo. The queued Block 3 trace uses its exact QSA layer
binding to check whether the same output projection mechanism or a
distinct upstream operation explains the next mismatch.

The [alternate QSA Block 3 trace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-qsa3-trace.json)
preserved the 24 GDN receipts, decoder census, raw scores and wire.
The exact-layer attention input, packed QKV and output projection input
match across placements. The first captured mismatch is the local
output projection, with 17 and 23 differing BF16 words in each mixed
placement on ranks 0 and 1. The independently calculated reference
certified all 65,536 words per rank. The queued replay uses the existing
guarded QSA projection route and authenticates the alternate physical
placement before calculating the reference from live operands.

The [alternate QSA Block 3 live replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-qsa3-apply.json)
passed all eight new QSA and 24 earlier GDN rank/placement checks,
with exact earlier decoder rows, stock projection outputs,
observer-off controls and peer rows. The first mixed-versus-solo
decoder mismatch moved to Block 4 on both ranks. Focal token IDs and
text still agree; returned focal logprobs differ. This validates the
shared projection arithmetic across the first GDN-to-QSA boundary
of the alternate layout. The independent prompt still needs a
combined full-score test to make a serving-level claim.

The [geometry screen admission](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-prefill-projection-geometry-admission.json)
authenticated the focal rows, live weight digests, stock solo outputs
and independent references for GDN Block 0 and QSA Block 3 on both
ranks. The [screen](../../benchmarks/results/20261208-ie-026/screen_prefill_projection_geometry.py)
targets batch sizes on both sides of the observed 63- and 66-row
geometries. It compares native dispatch, dense at actual M and dense
at fixed padded M72. The altered packs use synthetic peer rows and
are compared to the frozen stock output at the applicable geometries.
The current control server leaves about 7.40 GiB per discrete GPU,
below the existing 8 GiB sidecar floor. Only the CPU authentication
ran. The GPU comparison requires an isolated guarded window or a
qualified profile that meets the headroom check.

In the [guarded geometry screen](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-prefill-projection-geometry-screen.json),
synthetic peers reproduced the authenticated live focal stock result
at M32 and M66 on GDN Block 0 and QSA Block 3 across both ranks.
Changing the focal position at M64 or M66 did not alter the tested
mixed result. Actual-M dense and the native dispatch returned the same
focal results throughout the panel. A fixed M72 dense control made
all tested geometries agree with the mixed stock output while still
missing 17–36 independent exact BF16 words per rank/layer case. This
separates the observed geometry-dependent stock behavior from peer
content under the tested shapes. Fixed-M padding is ruled out as an
exact repair for these cases. The arithmetic route remains the
certified reference.

The [isolated projection reuse screen](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-prefill-projection-reuse-screen.json)
reused a single live exact workspace per rank across the independent
prefill Block 0 GDN and Block 3 QSA weight descriptors. All 74 projections
matched their authenticated references, including the alternating
weight sequence on both GPUs. This validates weight replacement
and exact output under the measured eager isolated conditions.
Warm median projection intervals were 159–196 µs across the
same-weight and repacked cases. The tested path uses approximately
12.77 MiB of declared workspace per GPU. It does not establish
production cost or full-score parity on the independent prompt.

The [three-layer GDN window](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-gdn456-trace.json)
preserved all 32 prefix projection checks, the raw scores and the
wire. Block 4 has identical normalized projection inputs and stock
output differences of 19 and 18 BF16 words on ranks 0 and 1 in
each mixed placement. An independent checkpoint calculation
certified all 65,536 words per rank. Blocks 5 and 6 currently receive
unequal normalized inputs, so their local projection outputs cannot
yet be attributed independently. The next live run applies only the
certified Block 4 reference while retaining the window captures.

The [live Block 4 replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-gdn4-apply.json)
passed eight new checks and preserved the 32 prior receipts and
observer-off wire. The first unequal decoder block moved to Block 5
on both ranks. With identical normalized inputs, Block 5 stock output
differs by 21 and 15 BF16 words in each mixed placement. Independent
checkpoint arithmetic certified all 65,536 words per rank. Block 6
still receives unequal operands and is not assigned a new certificate.
The next guarded run applies the independently certified Block 5
projection.

The [live Block 5 replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-gdn5-apply.json)
passed eight new checks and preserved all 40 earlier checks. Block 6
is the first mismatch on both ranks. Its normalized operands match,
while rank-local stock output differs by 22 BF16 words on each rank.
The independent checkpoint reference certified 65,536 words per rank.

The next diagnostic admits the sealed Block 6 reference and a window
of Blocks 7–11 on the exact frozen 32/66-token panel. The window pins
the independently verified weight hashes for each rank and operation.
It retains one raw 32-row focal input per layer and rank, rejects new
placements or unequal focal input hashes, computes in the existing
bounded workspace and checks every untouched peer row. The resulting
decoder and score outputs are experimental evidence pending independent
CPU verification of every admitted window projection. The window
does not replace that verification or change any serving default.
This tests whether the sequential capture/restart cycle can be avoided
while preserving the same exact mathematical and wire contracts.

The [five-block exact projection pilot](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-projection-window-pilot.json)
preserved the 56 sealed prefix checks and passed 40 new live
checks across two ranks, four placements and Blocks 7–11.
For each rank and block, an independent CPU calculation certified
all 65,536 BF16 output words from the retained normalized inputs
and checkpoint weights. All four live outputs matched the
independent reference. The first decoder mismatch moved to Block 12
on both GPUs. Focal token and text still agree and returned logprobs
still differ. The run verifies the diagnostic batching method, with
the peer and observer-off controls intact. The next run extends only
this frozen alternate prompt to the remaining decoder blocks.
The capture budget is one 32-row BF16 input per block and rank, at most
4.125 MiB per rank for the entire new window. Every operation still
requires independent post-run certification before claiming parity.

### Full decoder projection replay and remaining mixed-prefill difference

The guarded dual-R9700 replay passed 56 prefix and 264 decoder-window
projection receipts across both ranks and all four placements. The recorded
MLP return census matched at all 40 blocks. Its tap precedes the final
residual and injection combine, so the census does not establish equality
of those carried states.

For the held-out Python arithmetic request, both mixed placements differed
from the repeated solo control in 4 of 2,048 focal hidden BF16 words at the
head input and 15,181 of 248,320 raw score words. Greedy selection, emitted
tokens, text and finish reason agreed, while the wire logprobs differed.
The C# control and observer-off comparison remained exact. The next
observer-only discriminator records the final mixer's entry tuple,
combine and normalization, low-rank down, SiLU, up and resulting sampled
hidden state. A head-only correction would obscure the pre-head difference.

[Machine-readable receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-orthogonal-prefill-decoder-replay.json)

The matched final-mixer trace preserved all 320 guard receipts, the
decoder census, raw scores and wire evidence from the untraced replay.
Both ranks and both mixed placements first differed at the final
HyperConnection low-rank down-projection. Its normalized input and
materialized multistream residual matched, and repeat solo was exact.
The difference propagated through SiLU and the up-projection to the
sampled hidden state. This localizes the operation. Checkpoint-backed
arithmetic and actual kernel dispatch for this descriptor remain separate
questions.

[Final-mixer trace receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-mixer-trace.json)

A separate bounded capture reproduced the trace with the same 320 receipts
and exact observer-on scores and wire fields. On each rank the live
replicated down-projection weight matched the pinned AMD checkpoint.
Across 8,192 focal BF16 words, both solo calls matched the independent
CPU reference exactly and both mixed calls differed in the same five
words. The normalized operands were byte-identical across the four calls.
This establishes stock geometry dependence and a reference for this
descriptor. A guarded causal replay still needs to verify downstream
scores and cost before the candidate can be considered for integration.

[Checkpoint-backed arithmetic receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-down-reference.json)

The live exact-tiled down-projection matched the independent reference
in eight checks and preserved the 320 previous projection checks.
Mixed-prefill hidden inputs to the vocabulary head became byte-identical
to solo. All paired versus solo wire fields matched. The raw head still
differed in 83 of 248,320 words in each mixed placement. The down candidate
declared 10 MiB of workspace. Its warmed setup plus projection GPU event
was 0.53–0.56 ms after an approximately 232 ms first observation. These
measurements include instrumentation and do not establish serving throughput.

With the head input fixed, the independent CPU checkpoint calculation
split the mixed/solo difference into 39 words on rank 0 and 44 on rank 1.
Against the CPU reference, stock solo differed by 11 and 19 words
respectively, and stock mixed differed by 43 and 45. The follow-up tests
a canonical head reference for both geometries, preserving the original
stock scores as controls. Comparing the canonical result to the stock
solo score as an equality gate would reject the independently verified
reference in this case.

- [Live down-projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-down-apply.json)
- [Independent head reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-head-reference.json)

The live canonical head replay closed the raw mixed-prefill difference on
this alternate Python panel. Both ranks returned all 248,320 score words
exactly equal to the concatenated independent CPU reference in four
placements. The grader verified 328 preceding projection receipts,
eight rank-local head receipts, exact observer-off wires, and unchanged
C# peer positional evidence. Paired versus solo tokens, text, finish
reason and wire logprobs all agreed. The canonical head changes some raw
stock solo values, as predicted by the independent reference. This is
eager one-row focal prefill evidence at 32/66 tokens. The experimental
prompt, schedule and arithmetic guards remain in force. This does not
qualify unrestricted concurrency, target-only/MTP parity, or the
performance and stability of the intended production configuration.

[Integrated prefill and vocabulary replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-head-apply.json)

For this witness, comparing canonical with the corresponding stock
scores changes 30 BF16 words in solo and 88 in mixed. The largest
absolute changes are 0.00390625 and 0.015625 respectively. The top-20
ordering and 2.25-logit top-one margin are unchanged in all four
placements. The largest observed KL divergence from canonical to stock
is about 5.74e-12 and total variation about 7.46e-10, calculated from
the retained raw vectors with FP64 log-softmax. These are local
distribution measurements on one focal prediction. They do not
establish sampled parity or semantic quality on other prompts.

[Downstream score effects](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-head-effects.json)

### First unsupported wire position after the certified successor packet

The stricter verifier-emission grader now requires every emitted token
fingerprint and absolute position to match the accepted query prefix in
order. Matching tokens later in the same verifier packet, a skipped wire
position, or a repeated occurrence cannot establish ownership. The CPU
gate covers those negative cases. Regrading the retained sealed and
live vocabulary interventions independently produced the same boundary.

The transaction-retry wire matches at positions 48–55. On both ranks the
corrected successor executes query rows 53–56 but emits only positions
53–55. Its raw scores and emitted prefix agree across the diagnostic
arms. The first wire difference is at position 56 and includes the token
ID as well as both score fields. The saved captures contain no verified
producer for that emission. Position 56 is in the previous packet's
query span, which does not make that packet its output producer.

The analogous Qwen3.8 sampler comparison already found exact native/API
scores on equal raw inputs, with later checked rows differing before
sampling. That evidence supports extending the Qwen4 producer trace
before changing sampling. It does not establish the mechanism for Qwen4
position 56. The next trace must preserve the existing corrected
53–55 emission and capture the subsequent packet using the accepted seed
at 55, actual device query position, native raw scores and emitted score
rows. Keep the existing separate ordinary-stock and diagnostic controls.

- [Sealed and live wire attribution](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-next-wire-frontier.json)
- [Qwen3.8 sampler comparison](../../benchmarks/results/20261208-ie-026/qwen38-holdout-sampler-boundary.json)

### Position-56 capture stopped on ai-deploy driver failure

The staged trace admits one additional verifier packet after the
authenticated successor and keeps it separate from the existing
arithmetic intervention gates. At drain it checks that the new focal
packet uses the position-55 sampled token as its seed and starts at
device position 56. The offline comparison requires both ranks, exact
frozen wires and prefix packets, and unique ownership of the next
emission. The CPU gate rejects an attribution to the previous packet's
evaluated but unaccepted tail.

On December 17 at 19:18:32 UTC, the solo replay
`ie026-a12-next-wire-solo.nfQlQTo3` hit an AMD MES queue failure on
PCI `0000:06:00.0`. This happened during panel 2's observer-off wave,
before the new panel-3 marker could activate. Panel 1 had drained.
The kernel attempted a reset at 19:18:35 UTC and reported failed queue
removal/restoration and failed KFD resume. The experimental engine
failed and the guarded runner entered restoration. The mixed replay
was gated on a successful solo drain and remained unstarted.
There is no live position-56 result. Preserve both staged captures and
resume GPU work only after owner-directed recovery. No agent-initiated
reset or retry was performed.

The runner exited with status 1 after Docker reported that it could
not stop the wedged solo container because it did not receive an exit
event. The lease was independently reacquirable, but the container was
still listed as running and the control health probe returned no HTTP
response. The control endpoint was not restored. An unlocked lease
does not establish that this GPU or endpoint is available. Owner-directed
recovery is required before another experimental admission.

While GPU recovery is pending, both capture stages were regenerated
and their input manifests verified without starting Docker. The
position-56 observer now records separate first-row hidden and raw
target score digests. Whole-packet hashes remain available, since
draft proposals or query widths may differ after the shared seed.
The CPU fixture confirms that a mixed request can move slots without
losing ownership, identifies a mismatch isolated to the first target
row, and rejects a stale seed or a missing first-row fingerprint.
Regrading the retained live prefix still reproduces the previous
wire-attribution receipt byte for byte. The first-row capture still
requires verification on recovered hardware.

### Post-reboot cross-incident driver triage

Read-only inspection after the December 17 19:53:23 UTC reboot found
four MES/compute-queue reset incidents in the retained journals, all
on Ubuntu `7.0.0-48-generic` (upstream base 7.0.14).

| UTC | PCI | First matching kernel message | Workload evidence |
|---|---|---|---|
| Dec 15 08:54:10 | 0000:03:00.0 | INVALIDATE_TLBS and REMOVE_QUEUE in the same second | Workload not matched |
| Dec 17 03:40:20 | 0000:06:00.0 | INVALIDATE_TLBS and REMOVE_QUEUE in the same second | Block 17 run, after observer-off |
| Dec 17 14:45:57 | 0000:03:00.0 | REMOVE_QUEUE | Startup smoke, before resident panels |
| Dec 17 19:18:32 | 0000:06:00.0 | INVALIDATE_TLBS, then REMOVE_QUEUE three seconds later | Panel 2 observer-off, before position-56 instrumentation |

The December 17 19:18, December 17 03:40 and December 15 incidents
record errors from KFD user-pointer queue restoration, including the
same warning in `restore_process_queues_cpsch`. The latest prior
journal continued until 19:22:25 UTC after inference failed. The later
SSH outage has no directly observed cause. Targeted searches in these
four boots found no logged OOM kill, NVMe timeout/reset, PCIe AER,
machine check or preceding SMU timeout. The evidence does not isolate
the first operation that wedged MES.

Current hardware is Ryzen 5 9600X, X870E Taichi BIOS 4.43, dual
gfx1201 with MES 0x89 and SMC 104.76.0, in-tree amdgpu, CWSR enabled,
THP madvise, and GPU PCIe AtomicOps requests enabled. The checks
found no retained GPU devcoredump or pstore crash record. Both GPUs
enumerated after reboot. Root and designated storage had free space,
RAID1 reported both members up, and host swap was idle. Production,
the experimental control and the failed target were all stopped.
No driver settings or service state changed during this audit.

The alternating PCI addresses and failure in startup and observer-off
controls favor investigating a common AMDGPU/KFD/MES path before
attributing this to the position-56 code or a single card. Upstream
reports describe multiple superficially similar failures. Their
Atomics, memory invalidation and hipBLASLt observations are candidate
discriminators, not established fixes for this host. Capture an exact
driver/firmware and workload baseline before selecting a narrowly scoped
stability test. Keep numerical replay on hold pending stability review.

- [ROCm R9700 host freeze and related failure classes](https://github.com/ROCm/TheRock/issues/9299)
- [ROCm AtomicOps and queue-eviction investigation](https://github.com/ROCm/TheRock/issues/9279)
- [ROCm KFD host-memory invalidation investigation](https://github.com/ROCm/legacy-rocm-build/issues/6386)

### Owner-approved ROCm BLAS launch control

The fresh experimental launch sets `TORCH_BLAS_PREFER_HIPBLASLT=0`
and `ROCBLAS_USE_HIPBLASLT=0` in the candidate container. The runner
verifies both variables and the pinned image before stock smoke.
The software stack, model, speculative settings and arithmetic
certificates are otherwise the same. This setting does not attest
which implementation every extension or AITER call dispatches.
The flags are an experimental mitigation, without a production
default change or a claim of lower incident rates.

Use `stage_heldout_head.py PREPARED_ARM NEW_ARM --next-wire-rocblas-control`
from the sealed row-hash arm. The staged runner accepts the pinned
control container in its post-reboot stopped state only with the test
port unbound. The usual lease, watchdog, and frozen panel controls
remain. Capture kernel messages through a separate SSH connection
to the workstation. The launch and rollback check for fresh GPU
faults, MES timeouts, reset, KFD failures and OOM. Require a completed
solo drain, restored streaming and a released lease before the
mixed arm. Abort on a new driver failure before attempting another
GPU launch. Keep the position-56 score diagnosis separate from the
mitigation's long-term stability assessment.

The owner-approved ROCm BLAS launch `ie026-a12-next-wire-rocblas-solo.DqzQtF6h`
passed startup smoke and reported both requested environment variables.
The first observer-off panel then failed its frozen wire comparison.
Token IDs, text and logprobs changed for both prompts in all four
placements, while finish reasons agreed. Draft acceptance counts also
changed. The diagnostic-on wave and mixed arm were never launched.
The saved off-host kernel stream did not show another GPU fault
during the candidate run. This startup sample cannot establish a
lower crash rate. It does show that using both switches together
requires a new numerical baseline and cannot continue the existing
position-56 replay as-is.

[Stock smoke and frozen wire comparison](../../benchmarks/results/20261208-ie-026/a12-rocblas-stability-smoke.json)

The rollback to experimental image
`sha256:d08e2271326f6870d62d304e7eedd63b50bad004494b4473135ef1e1c6f4db1f`
passed HTTP health and streaming with one finish event. The lease
was reacquired and released. A read-only follow-up found no fresh MES
failure, reset or KFD recovery failure in the current boot journal.

The next candidate is AMD's `amdgpu.cg_mask=0xFFFFFFFFFFFFFFFB`
clock-gating workaround. The currently loaded parameter is read-only
and still has all bits set. `/boot/grub/grubenv` resides on the host
MD RAID1. The installed `grub-reboot(8)` explicitly warns that a
selected entry may persist when GRUB cannot clear its environment
block on MDRAID. A console edit of the current kernel entry for a
single authorized boot keeps the saved boot choice untouched.
Verify the live kernel mask, PCI identities, endpoint health and
streaming, and frozen stock wire before admitting the next verifier
capture. Keep the ROCm BLAS switches absent for that experiment.
No boot settings were changed during this check.

[AMD ROCM-33088 discussion](https://github.com/ROCm/TheRock/issues/9299)

The owner then elected to resume on the original runtime and defer
driver mitigation. The resumed solo and mixed stages use
`--next-wire-kernel-guard` from the sealed row-hash runs. This reuses
the kernel-error latch and existing lease/rollback checks without
setting either BLAS override. The runner requires a clean kernel log,
completed solo diagnostic drain, verified streaming restoration and
released lease before it admits mixed. A fresh driver failure or
connection loss calls for operator notification and recovery.

The original-runtime solo arm drained. Both TP ranks verified the
new packet's scheduled query positions 56–59 and its sole emitted
position 56. The first hidden and raw target score hashes agreed
across ranks. All three API wire waves in panel 3 matched the original
solo capture. The original endpoint passed streaming restoration.
The first immediate lease probe deferred the automatic mixed launch.
A bounded independent acquisition verified the lease was free before
starting mixed under the same kernel-error guard.

[Original-runtime solo packet receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-stock-solo.json)

The original-runtime mixed arm also drained and reproduced all three
frozen wire waves. The paired grade assigns position 56 to solo step 6
and mixed step 9 on both ranks. Both packets have the same accepted
seed, draft proposals, scheduled input and device query positions
56–59. First-row hidden hashes and raw target score hashes differ
before sampling, so the position-56 difference is already present at
the model output. This localizes the next search upstream of the
sampler without identifying the first differing decoder operation or
separating arithmetic from inherited cache state.

[Paired position-56 packet receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-stock-paired.json)

The paired run restored HTTP health and one streaming finish event,
and the lease was independently released. No SSH interruption or
new GPU error was observed. Both next decoder stages were prepared
with `--trace-next-wire-decoder`. The observer retains at most
1,966,080 bytes per rank for the first focal row's residual, block
and injection at all 40 exits. It leaves prior verifier packets
outside that extra capture. The offline grader requires the paired
wire, ownership and raw-score receipt to remain exact before
reporting the first unequal exit. The staged manifests verified.

The paired 40-block census preserved the frozen position-56 wire,
ownership and raw scores. Exits 0 and 1 agree on both GPUs. Block 2
is the first unequal exit on both ranks. Its carried residual and
block result differ, and its injection agrees. Block 3 differs in
all three fields. The census localizes the discrepancy to Block 2
without distinguishing its attention input transform, recurrent
history, or later mixing.

Both prepared follow-up stages retain the same census and add eight
focal boundaries from post-PLE through attention and the MLP mix
at Block 2. Their input manifests passed. The grader rechecks the
paired stock receipt and the Block 2 frontier before reporting
boundary differences.

[Paired position-56 decoder census](../../benchmarks/results/20261208-ie-026/a12-next-wire-decoder-paired.json)

The paired Block 2 trace reproduced the frozen position-56 wire and
raw-score evidence. Its post-PLE residual, attention input and
attention injection agree on both ranks. The attention result is the
first unequal boundary, before the changed MLP residual and input.
The layer's attention route is GDN. No paired inference correction
was applied.

The next staged passive trace retains the frozen Block 2 boundaries.
It records the packed QKVZ and BA projections, split-core operands,
consumed convolution history, initial recurrent state, post-convolution
output, and recurrent output. The state capture follows the native
accepted-relative convolution window and recurrent slot, with bounded
and clamped diagnostic gathers and validation of the unclamped indices
at drain. Both staging manifests verified. Hardware execution is still
required to distinguish an operand difference from inherited state or
downstream arithmetic on this witness.

[Paired Block 2 boundary receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-block2-paired.json)

The first native-state solo attempt completed all wire waves but the
drain rejected an incomplete operation set. The packed projection
tap had been in the generic forward path, while this image enters
the AITER HIP projection path. The corrected stage observes QKVZ and
BA there as well, keeping the same full operation contract at drain.
The previous attempt's rejection remains a capture failure and
does not supply evidence of projection or state parity.

The corrected native HIP trace first differs at rank 0 QKVZ.
The BA projection, rank-1 QKVZ, consumed convolution history and
initial recurrent state agree. The QKV difference persists through
rank 0 convolution and recurrence. Both arms consume three accepted
tokens. This is a producer/operand localization, without evidence that
the stock write or slot restoration is wrong for this witness.

The next candidate retains both staged predecessor histories and tests
canonical QKV on rank 0's first query row only. Authenticated input,
loaded checkpoint weight and original packed output are preconditions.
Z and every other row stay stock. The isolated live result must also
match independent CPU arithmetic before assigning a causal result.
The stage manifests verified, and the original endpoint restored with
health, streaming and a free GPU lease after the passive pair.

[Paired native GDN2 receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn2-paired.json)

The first causal attempt stopped at panel activation. The sealed input
descriptor had a `.json` suffix, so the resident harness correctly
rejected it under the rule that prevents reusing stale JSON receipts.
The descriptor now uses `.config` and keeps the same sealed contents.
The retry uses fresh panel directories and revalidates the input
manifests. The stale-evidence rule still applies to output receipts.

The paired retry certified all 6,144 live packed output words against
the checkpoint-backed CPU reference. Stock solo matched all words.
Stock mixed differed at two QKV words. Z matched in both arms and the
intervention preserved it. The effective projection agreed across arms.
Rank 0 core input, convolution, and recurrent output became exact,
with unchanged consumed state and unchanged local arithmetic on rank 1.
The first unequal decoder exit moved from Block 2 to Block 14 on both
ranks. The focal raw logits and token still differ at position 56.
Earlier wire rows, observer-off waves and the C# peer stayed exact.
This establishes a causal contribution on the frozen witness. The
result supports tracing Block 14 with the intervention preserved and
does not qualify a serving change. Both runs returned the guarded lease
and restored the original experimental endpoint with a passing stream.

[Paired certified QKV intervention receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn2-causal.json)

The paired Block 14 trace reproduced the certified Block 2 causal
receipt, including the raw score and wire fingerprints. Both ranks
agree at Block 14 through the attention input and injection. The GDN
attention result is the first unequal boundary. This trace leaves the
specific GDN operation unresolved. The experimental endpoint passed
streaming restoration and the guarded lease was released.

[Paired Block 14 receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-block14-paired.json)

The native Block 14 trace reproduced the paired boundary and Block 2
causal receipts. Packed QKVZ differs on both ranks. The QKV inputs to
the core differ on rank 0, where the discrepancy persists through
convolution and recurrence. Rank 1's captured core path matches.
The BA projection and both accepted convolution windows and recurrent
inputs match. Each arm consumed three accepted tokens. The rank 1
packed discrepancy still requires a section-level comparison before
assigning it to Z or to packed QKV values outside the observed core input.

[Native Block 14 paired receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn14-paired.json)

The existing checkpoint reader reconstructed both Block 14 BF16 packed
weight shards as 6144 × 2048 tensors from AMD revision
`3a6923b99623cdad0d42ad68935a7fbc7d85cce5`. The SHA-256 digests below
are independent references for authenticating the live weights in a
subsequent replay.

| TP rank | Packed checkpoint weight SHA-256 |
| --- | --- |
| 0 | `5ee568229aba7d293c3c9517cf2ae5c8c217ff2871f0297d037ba147db9e5730` |
| 1 | `8c52a9e1a3e233a49c0cd8821d108eb73ac0dd613c69f300c8e38aa773c7d97f` |

The paired section trace reproduced the earlier Block 14 boundary and
native state receipts. Only packed QKV differs on rank 0. Only packed Z
differs on rank 1. Both arms passed endpoint streaming restoration and
released the guarded lease. The next causal replay can independently
certify and substitute rank 0 QKV and rank 1 Z on the verified focal row.

[Paired Block 14 section receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn14-sections.json)

The rank-scoped Block 14 intervention matched the independent CPU
reference. Stock solo matched all packed outputs. Stock mixed differed
by one QKV word on rank 0 and one Z word on rank 1. The substitutions
made the effective rows exact on both ranks and moved the first
unequal exit to Block 18. Position-56 raw logits still differ.
Both runs restored the experimental endpoint and released the lease.

[Certified Block 14 replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn14-causal.json)

With both certified corrections in place, the paired Block 18 trace
reproduced the combined causal witness and raw-logit fingerprints.
The attention inputs and injection match on both ranks. The attention
result is the first unequal boundary. Both runs restored streaming on
the experimental endpoint and released the guarded lease.

[Paired Block 18 boundary receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-block18-paired.json)

The native Block 18 trace reproduced the combined causal and boundary
receipts. Packed QKV differs on both ranks, with exact packed Z, BA,
consumed convolution history, and recurrent input. The QKV difference
reaches the core input on both ranks. Only rank 1 retains a difference
through convolution and recurrence. Both arms restored streaming and
released the lease.

[Native Block 18 paired receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn18-paired.json)

The Block 18 checkpoint-backed QKV replay certified the effective row
on both ranks. The consumed state, core inputs, and post-convolution
and recurrent outputs now match. The first unequal decoder exit is
still Block 18, and the focal raw logits still differ. The remaining
Block 18 discrepancy is downstream of the captured recurrent output
or enters through an operand outside that capture. Both arms restored
streaming and released the lease.

[Certified Block 18 replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn18-causal.json)

The paired output trace reproduced the three certified replays and
the position-56 raw-logit fingerprints. Block 18's gated normalization
inputs and output agree on both ranks. The first unequal downstream
value is the returned output projection on both ranks. This identifies
the boundary encompassing rank-local GEMM and TP reduction. Further
localization requires a comparison before the reduction. Both runs
restored streaming and released the lease.

[Paired Block 18 output trace](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn18-output.json)

The pre-reduction trace reproduced the prior output-stage evidence.
Both rank-local input rows agree across the paired runs. Rank 0's
local output agrees and rank 1's differs before the tensor-parallel
reduction. The rank 1 projection is therefore a direct candidate for
an independent checkpoint-backed replay on the focal row. Both arms
restored streaming and released the lease.

[Paired rank-local Block 18 projection receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn18-local.json)

The independent CPU certificate matched the live rank 1 output
projection replay. In this case the mixed stock value already matched
the reference, and the solo stock row differed by one BF16 word.
The certified local row and reduced output now match across both
runs. The first unequal decoder exit moved to Block 19. Position-56
first-query hidden and raw-logit fingerprints in each arm remained
identical to that arm's previous trace, so the wire divergence persists.
Both runs restored streaming and released the lease.

[Certified Block 18 output replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn18-out-causal.json)

The Block 19 full-attention trace first differs at the attention result
on both ranks. The wire, verifier raw-score digests, decoder census,
and native replay receipts match the preceding certified combined run.
The queued verifier could not reread the older passive Block 2 control
directory, so verification used the retained combined run as its
control. Both arms restored streaming and released the lease.

[Paired Block 19 boundary receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-block19-paired.json)

The Block 19 QSA trace reproduced the retained wire, raw-score,
decoder, and native replay receipts. Raw and effective packed QKV
differ on rank 0. The selected positions, main query, attention
result, and gated input to the output projection match across the
pair on both ranks. The returned output projection differs on
both ranks. A pre-reduction tap is needed to distinguish the local
projection from the collective. Both arms restored streaming and
released the lease.

[Paired Block 19 QSA trace](../../benchmarks/results/20261208-ie-026/a12-next-wire-qsa19-paired.json)

The Block 19 pre-reduction trace reproduced all recorded QSA stages.
Both projection inputs match across the pair. Rank 0's local output
differs before reduction, and rank 1's local output matches. Both
runs restored streaming and released the lease.

[Paired Block 19 rank-local QSA receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-qsa19-local.json)

The Block 19 rank 0 output replay matched the independent checkpoint
reference. The solo stock row differed by one BF16 word, and the mixed
row matched. The certified local row and reduced output agree across
both runs. The first unequal decoder exit moved to Block 20. The
position-56 token now agrees, while raw logits and returned
log-probabilities still differ. The preceding wire and independent
C# peer remained exact. Both runs restored streaming and released
the lease.

[Certified Block 19 output replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-qsa19-out-causal.json)

The corrected Block 20 trace isolated a rank 0 Z difference that
propagated through gated normalization, and a rank 1 QKV difference
that did not survive convolution. The checkpoint-backed replay
certified both effective packed rows. Stock solo rank 0 differed by
one Z word, and stock mixed rank 1 differed by one QKV word. After
substitution the normalization inputs and outputs matched. Rank 0
still had a local output-projection difference and the reduced
attention fingerprints still differed. The decoder-exit fingerprints
agree through Block 21, with the first unequal exit at Block 22.
The sampled position-56 token agrees, and raw logits still differ.
Both arms restored streaming and released the lease.

[Certified Block 20 replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn20-causal.json)

The rank 0 Block 20 output replay matched the independent CPU
checkpoint reference. Stock solo already matched and stock mixed
differed by two BF16 words. The corrected rank-local row and reduced
attention output are bit-exact across the pair. The first unequal
decoder exit remains Block 22, so the Block 20 output difference
does not explain that remaining frontier on this witness.
Both arms restored streaming and released the lease.

[Certified Block 20 output replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn20-out-causal.json)

The Block 22 replay independently certified both effective QKV
rows against the pinned checkpoint and preserved the rank-local
Z sections. The first unequal decoder exit moved to Block 25 on
both ranks. Earlier replay and request controls reproduced, and both
runs restored streaming and released the lease.

[Certified Block 22 replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn22-causal.json)

The Block 25 rank 1 output replay matched the independent checkpoint
reference. Stock solo differed by one BF16 word and stock mixed by
two. Both substituted local rows and reduced attention results match.
The first unequal decoder exit moved to Block 29. The position-56
token agrees, with raw logits still different. Both arms restored
streaming and released the lease.

[Certified Block 25 output replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn25-out-causal.json)

The paired Block 29 trace reproduced the frozen wire and verifier
controls. Rank 1 first differs in packed QKV, with BA and packed Z
equal. The core input differs, while the core output and normalized
rows agree. Both rank-local output projections differ with equal
input digests. The reduced attention output also differs. These
observations select QKV and output projection rows for independent
checkpoint replay. Both arms restored streaming and the grader
reacquired and released the exclusive lease.

[Paired Block 29 trace receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn29-paired.json)

Independent CPU arithmetic certified the Block 29 output substitutions
on both ranks. The first unequal decoder exit moved from Block 29 to
Block 37 on both ranks. Frozen geometry, peer responses, earlier
decoder exits, and observer-off controls reproduced. Position 56
still emits the same token with unequal raw logits. Both arms
restored streaming and released the lease.

[Certified Block 29 output replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn29-out-causal.json)

The matched Block 37 trace reproduced the certified Block 29 verifier
and wire controls. Packed QKV differs on both ranks, while packed Z
and BA agree. Rank 1 also differs after convolution and at the core
output. The reduced attention result and observed MLP input, residual,
and injection all agree on the focal row. The next trace should bisect
the MLP and final decoder exit while retaining the packed QKV difference
as a separate operation-family witness. Both arms restored streaming
and released the lease.

[Paired Block 37 trace receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn37-paired.json)

The position-56 MLP trace preserved the frozen Block 37 evidence.
MoE inputs, router logits, and routed-expert outputs match on both
ranks. The rank 0 shared-expert output differs, and the final MLP
output differs on both ranks. This identifies the rank 0 shared
path for the next checkpoint-backed replay. Both arms restored
streaming and released the lease.

[Paired Block 37 MLP trace receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-mlp37-paired.json)

The first differing shared-expert boundary at position 56 is the
rank 0 gate-up output. Its input matches, as do the expert-gate
input and output. The difference propagates through the down
projection and the MLP output. The frozen wire, verifier, rank,
and geometry controls reproduced. Both arms restored streaming
and released the lease.

[Paired Block 37 shared-projection receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-shared37-paired.json)

The rank 0 shared gate-up replay matched the independent rounded BF16
checkpoint reference. Stock solo differed by one word and stock mixed
was exact. The substitution moved the first unequal decoder exit from
Block 37 to Block 38 on both ranks. Position 56 still emits the same
token with unequal raw logits. The frozen geometry, peer wire and
earlier exits reproduced. Both arms restored streaming and released
the lease.

[Certified Block 37 shared gate-up replay](../../benchmarks/results/20261208-ie-026/a12-next-wire-shared37-causal.json)

The Block 38 trace reproduced all frozen Block 37 controls.
Both ranks differ in packed QKV, yet both recurrent outputs agree.
Only rank 0 differs in packed Z, the gated-normalization input, the
normalized row, and the pre-reduction output. The attention return
differs on both ranks and propagates into the MLP. This selects
the rank 0 Z section for a checkpoint-backed causal replay before
touching the QKV or MLP paths. Both runs restored streaming and
released the lease.

[Paired Block 38 trace receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn38-paired.json)

Independent CPU checkpoint arithmetic certified the rank 0 Block 38
Z-only replay. Stock solo differed by one Z word and stock mixed was
exact. With the certified substitution, all 40 decoder exits agree on
both ranks and the focal verifier hidden vector is bit-exact. The raw
vocabulary logits still differ with the same emitted token. The next
test is a vocabulary projection replay on the matched hidden vector.
Both arms restored streaming and released the lease.

[Certified Block 38 Z-only replay](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn38-z-causal.json)

With the same matched hidden operand, stock vocabulary projection
differs across solo and mixed geometry by 45 BF16 words on rank 0 and
82 on rank 1. Independent checkpoint arithmetic certified all 248,320
rank-local vocabulary words and authenticated both loaded weight shards.
The capture reproduced the frozen wire, verifier scores, and prior
substitutions. Both runs restored streaming and released the lease.
The live replay still needs to demonstrate exact gathered logits and
unchanged peer rows.

[Independent vocabulary reference](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-reference.json)

The live paired vocabulary replay matched the independent CPU
reference for both shards and preserved every non-focal local logit
row. The focal raw logits and wire record now agree exactly across
solo and mixed execution. Frozen geometry, earlier exits and
substitutions, the peer wire, and observer-off controls reproduced.
Both trials restored streaming and released the lease. This closes
the cumulative causal chain for the position-56 witness. Held-out
and broader integrated qualification remain open.

[Live vocabulary replay receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-causal.json)

The isolated GDN follow-up replayed the authenticated Block 29 output
rows on both ranks and the rank 0 Block 38 packed projection row at
M1, M4, M6 and M8, including alternate offsets. All 61,440 BF16 words
matched the independent reference across 18 placements. Each changed-row
control produced a zero output, and restoring the original row
recovered the exact result. The checkpoint guard rejected the opposite
rank weights for all three descriptors. Peers were synthetic.
Streaming restoration and lease release passed.

[Isolated GDN geometry and negative controls](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn-geometry-screen.json)

### Transfer to an independent zero-draft prefill

A fresh Python arithmetic history with a frozen C# peer tested the
projection method outside speculative verification. At the measured
M32 solo and M66 mixed prefill geometry, both paired placements first
differed at Block 0 even though the target used no drafts. This fixes
the scope of the diagnosis: speculative verification is unnecessary
to trigger this geometry-dependent discrepancy.

The final guarded projection window and vocabulary replay made all
four placements exact against the independent vocabulary reference
on both ranks. All 320 upstream projection receipts reproduced. The
observer-off control and the peer's wire response stayed exact.
Tokens, text, finish reason and logprobs matched between solo and
each paired placement. Endpoint streaming and lease release passed.

- [Unmodified zero-draft witness](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2.json)
- [Live full-logit and wire receipt](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-head-causal.json)
- [Measured replay cost and narrower optimizations](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md)

This transfers the method to a second history and another execution
mode under the declared descriptors. The isolated Block 29/38
matrix covers additional geometries and negative controls with
synthetic peers. Together these results establish causal and numerical
evidence for the tested cells. They leave open an efficient correction
that applies to unrelated requests, sustained concurrent serving,
long-context cache restoration, and sampled distribution parity.
The matched-history stock mode comparison separately tests whether
raw target scores differ before sampling when its input tokens are held
fixed.

### Matched native target scores across decoding modes

On one authenticated C# completion, target-only, DFlash2 and native
MTP consumed the same forced token history for 16 output positions.
The worker hashed the full post-reduction logits before applying the
sampler mask. All three agreed at position 57, when each scheduled one
row. DFlash2 and MTP remained bit-identical through positions 58–72.
Each used four-row verification at those positions and differed from
one-row target-only on all 15.

The divergence survives fixed token history and a change of drafter
at matched verification width. The experiment does not distinguish
geometry-dependent target arithmetic from state or cache differences
shared by both verification paths. It also does not measure the
magnitude of score changes or qualify the sampled distribution.
The next isolating comparison is within a single speculative mode
with changed verification width, followed by a first-boundary trace
with identical token, rank, and state lineage.

[Forced-history mode receipt](../../benchmarks/results/20261208-ie-026/a12-forced-stock-mode-capture.json)

Width-one MTP, which schedules two rows, reproduced all 16 raw-logit
rows from width-three MTP and DFlash2. The same 15 positions differed
from serial target-only. A four-row-specific mechanism therefore
cannot explain this witness. Use the upstream dynamic schedule to
test zero drafts with MTP still configured and its cache layout
reserved. This separates the effect of enabling the speculative
configuration from the effect of actually scheduling verification.

[Within-MTP width receipt](../../benchmarks/results/20261208-ie-026/a12-forced-stock-width-capture.json)

Keeping MTP configured with its three-token maximum and setting the
stock dynamic schedule to zero produced one row at every measured
position. All 16 full raw-logit rows matched target-only. The two-
and four-row verification arms still differed at 15 positions.
Thus enabling MTP and reserving its configured lookahead are
insufficient to reproduce the difference on this history. Compare
the first actual verification row with zero-draft MTP at the same
configured maximum to locate the first unequal target boundary.

[Zero-draft MTP receipt](../../benchmarks/results/20261208-ie-026/a12-forced-stock-mtp0-capture.json)

At position 58, both observed arms reproduced their frozen 16
post-reduction logit rows. The embedding and all 40 decoder block
outputs matched exactly on both ranks even though the full raw logits
differed at that position. These are block-output hashes. The
trace has not yet checked the carried residual or injection at each
layer. Compare the final mixer streams, sampled head operand, and
rank-local vocabulary logits before the TP gather to find where the
difference first becomes observable.

[First-decode boundary receipt](../../benchmarks/results/20261208-ie-026/a12-first-decode-boundaries.json)

The final-mixer trace reproduced all frozen decoder boundaries and
raw-logit rows. At position 58 the final multi-stream and sampled
hidden rows agree, as does the exact operand passed to the vocabulary
head. On both ranks the first differing observed boundary is the
local vocabulary output before gather. This transfers the
geometry-dependent vocabulary finding to the first native verification
step without a mixed peer request. It does not qualify a repair or
measure the distribution effect. The next independent reference
needs the authenticated focal activation and stock local logits on
both geometries, with the runtime weight fingerprints bound to the
checkpoint shards.

[Final mixer and local vocabulary head receipt](../../benchmarks/results/20261208-ie-026/a12-first-decode-head.json)

### Exact scores and seeded sampling are separate gates

The pinned GPU worker's ordinary sampled path uses Gumbel noise keyed
by request seed, logical position and token index. Standard
speculative verification instead tests an acceptance draw against the
proposal's target probability and resamples a residual distribution
after rejection. With a one-hot draft, the rejected token is removed
from that residual. The equal seed is reproducible within each path.
It does not specify a shared draw across the ordinary and speculative
algorithms, even if their target logits are equal.

The installed sources read from the ai-deploy image for this probe were:

| Pinned worker file under `vllm/v1/worker/gpu/` | SHA-256 |
| --- | --- |
| `sample/sampler.py` | `c50478df49c67ce4fd761ed9fa2b5285757daa1c4696991d8d12ba2073a7858a` |
| `sample/gumbel.py` | `820184641a0e4ea48bd837d66724a85f1f6fc2edc3bc1354577e2d635c0a68f1` |
| `spec_decode/rejection_sampler.py` | `65a0596c5f4d84730e01f7218f67fdcf0618ff1fcd380be66ab5653123d61cb4` |
| `spec_decode/rejection_sampler_utils.py` | `bf1f3bdc9c9b9d6ff76b9fd5dd8127d54ad6a82e4ecfb10ba963b5dddb9f7b78` |

This source check explains why a cross-mode seeded token hash alone
cannot distinguish changed logits from changed sampling coupling.
It does not attribute the observed natural token differences to a
specific acceptance or rejection draw. Preserve native greedy and
within-mode exactness requirements and the strict matched-history
pre-sampling logit gate. Demonstrate sampled correctness by comparing
conditional distributions and verifying proposal, acceptance and
resampling behavior independently.

[Exact-head probability measurement](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-reference.json)

The native equal-logit diagnostic tested 32,768 deterministic seeds
with a synthetic four-token target at temperature 0.6 and two
distinct one-hot proposals. Ordinary and speculative sampling repeated
exactly within their respective paths, including committed counts and
tokens. The accepted and rejected cases respected the one-hot
proposal/residual partition. All empirical first-token frequencies
met the predeclared 1.8 percentage-point bound. The largest measured
absolute frequency error across the three paths was 0.271 percentage
points. Equal seeds still selected different first tokens on
15,186/32,768 cases for proposal 0 and 4,703/32,768 for proposal 2.
This is direct evidence against using cross-mode same-seed token
identity as a distribution test. The synthetic fixture does not
qualify actual drafter outputs, multi-step serving, or replay across
cache and graph modes.

[Native equal-logit sampler receipt](../../benchmarks/results/20261208-ie-026/a12-native-sampler-marginals.json)

### A12 review checkpoint after the prepared vocabulary trials

The continuation retains `a456f69c` and
`d145621ee495c266dd2ac668b989d4f776e8cec2` in its ancestry.
The remote generalized-assurance branch still points at the A15
checkpoint. The experiment remains in its continuation draft against
that research branch. The prepared vocabulary code and its captures
are part of that research evidence. Production adoption and a
release review need separate qualification.

| A12 item | Verified boundary and outstanding work |
| --- | --- |
| Resume at the saved layer-29 frontier | Rank-local GDN output arithmetic differed despite equal normalized inputs. The certified replay on both ranks moved the first unequal exit to layer 37. Subsequent replay restored full logits on the original position-56 witness with frozen peer and slot controls. [Layer 29 receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-gdn29-out-causal.json) · [Position-56 closure](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-causal.json) |
| Independent operation-family and held-out evidence | The target-only prefill transfer passed all four placements at M32/M66. Native serial, MTP and DFlash2 then matched all 16 prepared score rows on the first forced continuation. The distinct transaction-retry prompt reproduced the 16-row zero-draft/DFlash2 result with its own CPU-certified reference and warmed stock brackets. Coverage is scoped to the captured descriptors and one owner in those verifier trials. [Prefill transfer](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-head-causal.json) · [Three-mode receipt](../../benchmarks/results/20261208-ie-026/a12-live-prepared-head-three-mode.json) · [Held-out receipt](../../benchmarks/results/20261208-ie-026/a12-heldout-transaction-head-live.json) |
| Natural concurrent serving and restoration | The live grouped DFlash2 bracket preserved all 16 stock peer logit rows across five overlapping waves on both ranks. The focal trajectory still differs from standalone. A matched passive replay first diverged at the Block 3 exit on both ranks at position 49, with the certified grouped logits and solo logits reproduced. General natural output, long-context prefix and recurrent-cache restoration, and concurrent capacity still require production-representative evidence. [Peer gate and exact vocabulary scope](../known-issues/VOCAB-HEAD-PLACEMENT-001.md) |
| Sampling | Identical synthetic target logits produced repeatable within-mode draws and comparable first-token frequencies. Equal seeds produced different tokens across the ordinary and rejection paths. Forced history, greedy parity and actual draft distributions remain distinct. [Native equal-logit sampler](../../benchmarks/results/20261208-ie-026/a12-native-sampler-marginals.json) |
| Performance attribution | The measured head plan costs about 2.6 ms per warm rank-local live wave and 737 MiB per GPU. This is scoped instrumentation with no integrated TPS claim. The stock 114.02 versus 157.03 TPS discrepancy remains a performance attribution task. [Catalog and crossover](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#r-p60--stock-amd-qwen4-2k-crossover-and-session-variability) |
| Cross-generation and upstream boundaries | Keep the prior Qwen3.8 convolution/recurrence findings available. The current Qwen4 head result does not replace those controls or qualify another architecture. The targeted refresh records relevant upstream source pins and cautions. [Qwen3.8 recurrence case](../known-issues/GDN-RECURRENCE-BETA-001.md) · [Targeted upstream refresh](IE026_A12_UPSTREAM_REFRESH.md) |
