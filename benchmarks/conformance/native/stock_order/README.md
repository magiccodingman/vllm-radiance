# gfx1201 batch-stable BF16 HyperConnection down projection

IE-017 is a research implementation for the regular Qwen4 AMD
HyperConnection low-rank projection. Stock one-row execution remains
the numerical oracle. The shared HIP kernel assigns a wave to two
output columns and one input row. Each lane walks the same 8-element K
segments as the observed stock skinny kernel, uses BF16 dot2 with FP32
accumulators, then applies DPP shifts 8/4/2/1, cross-half add and BF16
round-to-nearest. A larger batch changes the number of independent
workgroups. It does not change a row's reduction.

The experimental descriptor is aligned contiguous gfx1201 BF16 input,
8192 K, 256 low-rank outputs, and up to 4352 rows. The model hook gates
the regular bias-free packed 272×8192 HC layout. It keeps the stock
merged call and substitutes only the low-rank slice, preserving
injection, residual and unrelated dispatch. The research overlay
requires both its explicit environment gate and a scratch marker.
Normal shipping build and production behavior retain the stock path.
The one-row serving path remains stock. Graph replay has not been
qualified for the environment/marker overlay.

Known stock provenance is captured in !91. The dot2 and DPP sequence
adapts the Apache-2.0 vLLM skinny implementation. The pinned research
image is sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5
with vLLM version 0.34.1rc1.dev0+g937ab3837 and image source revision
0763a39b875dc427ac16cd122369eec31b2a45a8. Existing HIP compiler
7.16.26385/AMD clang d6f6cb691863e9258034ab48c1dfce21689d5606 built the
shared object using build.sh. The resulting binary SHA-256 was
ed867787b576e081cb9048d8937628b2062c5029709276819a152bcb5ea9f495.
The extracted gfx1201 ISA confirmed BF16 dot2, DPP shifts and the
cross-half permute.

## Isolated qualification

Both sites, both shapes and both ranks passed full exact stock output,
including the previously failing 213/236 indices. Layer 4's first Key
row and layer 3's last peer row also matched direct stock one-row calls.
Each mixed cell passed a full reverse-row permutation, prefix geometry
M=1/2/31/32/33, zero-input and exact input preservation. All eight
frozen live arms and the entire HCRAW assessment reproduced. The
orthogonal FP64 comparison remains diagnostic and does not replace
the stock one-row oracle.

| Geometry | Stock slice, ms | Stock merged, ms | Batched skinny-order, ms |
| --- | --- | --- | --- |
| M=1 | 0.023–0.040 | 0.022–0.042 | 0.030–0.037 |
| M=1418 | 0.116–0.117 | 0.130–0.134 | 0.761–0.776 |

Ranges are medians of seven warm GPU-event samples across sites and
ranks. The stock-slice comparator uses F.linear on the same low-rank
weights, while stock merged includes injection. The prototype needs
one launch and a BF16 output of 512 bytes per row (726,016 bytes at
M=1418), with no conversion or auxiliary workspace. Prior FP64
mixed timings were 9.16–11.86 ms. The new kernel is roughly 12–15×
faster than that diagnostic and still around 6.5× the stock slice.
These tests characterize an operation, not serving throughput or
the incremental cost of stock merged plus candidate.

On ai-deploy, build the shared library in the pinned image using
build.sh /path/to/stock-order.so. Mount projection.py, screen.py and
the library into the existing HCRAW authenticated eager replay and
run install_screen.py against the scratch runtime. Assess with
assess_screen.py RUN_DIR, and compare the full HCRAW assessment.
The exact scripts and manifests are in scratch
qwen4-phase2-9hTy70hW/ie-017-stock-order-JoUDl68m.

## Integrated qualification

See the immutable JSON receipts in `benchmarks/results/20261207-ie-017/`.
The regular-HC research hook dispatched at all 78 matched M=1418 calls per
rank. The frozen stock controls, repeatability and observer fidelity passed.
Timestamp matched only 2/6 full-logit positions when candidate solo and mixed
were compared, and candidate mixed matched frozen stock solo at 0/6.
Key candidate mixed matched frozen stock mixed at 0/6. The broad hook
already changed earlier state, and the first observed differing boundary was
layer-2 attention output.

A second matched test kept earlier execution stock and enabled the same
candidate only in the forward containing Timestamp position 12298. Positions
12296 and 12297 remained exact. Positions 12298 through 12301 still differed
against frozen solo and between candidate solo/mixed. Frozen stock and
candidate repeatability passed. In the tagged forward, the covered layer-2
GDN projections, convolution and recurrent state, recurrence, gate and gated
norm matched byte-for-byte on both ranks. The first remaining observed model
boundary was layer-5 attention output on both ranks. This boundary identifies
where to refine the observation. The available capture does not establish
whether its cause is an independent operation or an earlier unobserved input.

Use `install_integration.py` and `assess_integration.py` for the guarded
regular-HC experiment, and `install_focal.py` and `assess_focal.py` for the
guarded single-forward comparison. The run uses the frozen !93 controls and
the same pinned image and model on both physical gfx1201 ranks. Retain the
absolute-position and layout guards, stock repeat arms, and marker-scoped
experimental installs. Raw tensors, local launch scripts and native binaries
remain in ai-deploy scratch. Only hash and numerical comparison receipts are
committed.

The primitive passed the isolated exact screen. The integrated gate failed,
so the wider verification, natural-generation, graph, performance and
production gates were not run. Keep the default path stock.
