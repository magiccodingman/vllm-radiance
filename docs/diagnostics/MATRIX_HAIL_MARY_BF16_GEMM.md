# Matrix Hail Mary BF16 GEMM research

MHM-001 is an offline gfx1201 study. The two operands are contiguous
row-major BF16, with weights stored as N×K. The screen covers two pinned
synthetic projection descriptors and a negative cancellation fixture. Each
candidate fixes the K traversal independently of M. Split-K uses a fixed
number of partitions and a separate ordered reduction without atomics.
FP32 accumulation and BF16 output are distinct from the independent exact
integer dot product with one ties-to-even BF16 rounding.

The finite exact oracle supports BF16 subnormals and signed underflow and
overflow. It rejects nonfinite operands. GPU NaN, infinity, denormal, signed
zero and overflow behavior remain outside the qualified descriptor.

An installed ROCm PyTorch/Triton environment is required for the GPU screen.
Verify physical GPU ownership and set both `RADIANCE_RESEARCH_GPU_UUID`
and `ROCR_VISIBLE_DEVICES` to its UUID before running. Keep cache and logs
in an isolated workspace. From the checkout root:

```sh
PYTHONPATH=benchmarks/conformance/src python -m pytest -q benchmarks/conformance/tests/test_bf16_dot_reference.py
PYTHONPATH=benchmarks/conformance/src python benchmarks/conformance/native/invariant_bf16_screen.py > synthetic-screen.json
```

The screen records raw mismatch counts against the exact oracle and an
unchanged stock PyTorch control. It holds a focal row constant at several
placements, replays a graph with changed inputs, and restores the original
row to check eager parity. Matched candidate and stock timings are batches
of 30 calls between device events, with eight warmups and five samples.
Allocation and capture are outside the timed range. Timings include the
launch path and any separate split merge; they do not measure serving TPS.
The cancellation case deliberately places the small term and two opposing
large terms in different K tiles. A zero result demonstrates numerical error
even when a candidate is batch-invariant.

The maintained conformance frame and frozen replay tools should retain
custody of any checkpoint-backed operands. The synthetic screen cannot
establish serving equivalence, stock kernel identity or applicability to
uncaptured projections. No production dispatch hook is part of this draft.

References

- [vLLM fixed-order batch invariant kernels](https://docs.vllm.ai/en/latest/api/vllm/model_executor/determinism/batch_invariant/)
- [AMD gfx1201 WMMA builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html)
- [Conformance diagnostics](README.md)

## Checkpoint-weight control

Add `--checkpoint-root PATH` to use the first 256 output channels of five
named BF16 matrices in the stock AMD Qwen4 checkpoint. The panel uses seeded
synthetic activations at four positions in M=1418. It reuses the exact
reference and compares the same activation bytes against the same weight
slice in both stock geometries. The receipt records the index and
individual weight digests, along with the changed stock output words and
their independent reference words. Keep the complete local receipt in
authorized scratch. These results cannot be attributed to live activations,
rank-local captures or device kernel symbols without additional evidence.

Neumaier-style compensation operates on WMMA tile outputs. It can recover
terms lost between tiles but cannot recover information rounded away within
a tile. The ordered split tree targets occupancy and finite-set invariance.
An order-independent binned accumulator or exact superaccumulator would
provide a stronger arithmetic guarantee at the cost of larger per-output
state and a different kernel. Use the independent exact oracle to test both
strategies. An adaptive candidate would also need a reproducible,
descriptor-scoped trigger that remains invariant to row placement.

- [Berkeley ReproBLAS design and tradeoffs](https://bebop.cs.berkeley.edu/reproblas/)

## Fixed library geometry

Run `benchmarks/conformance/native/fixed_library_bf16_screen.py CHECKPOINT_ROOT`
under the same verified UUID mask and environment. The screen measures
independent fixed-size `mm` calls and one `bmm` with a broadcast weight
view against stock unpadded `mm`. Timings cover the calls on already
allocated, padded input. End-to-end padding, packing and later unpadding
are outside this comparison. No backend kernel symbol or algorithm ID is
asserted from the API call.

The optional `--holdout` panel compares BMM tile width 256 across varying
batch counts, tile positions, peer values and a partial final tile. A fixed
matrix descriptor alone does not prove invariance, because the library may
still vary its algorithm, address-dependent behavior or arithmetic. Compare
each result with both the one-tile canonical route and the independent
exact oracle before admitting any new descriptor.

## Wider fixed WMMA tiles

Run `benchmarks/conformance/native/wmma_layout_screen.py CHECKPOINT_ROOT` to
compare fixed M/N/K tilings on full layer-4 attention HC and layer-3 shared
expert gate matrices. The timing screen picks two finalists per descriptor
by the median at M=1418, then checks each at actual M=256, 512 and 1418
with five distinct focal rows, multiple positions, peer changes and
changed-input graph replays. Hold-outs are independent of the timing inputs.
The layout is fixed for each candidate and may not vary with M.

The cancellation control tests positions within and between K tiles.
Neumaier compensation recovered the unit term between tiles and lost it
inside a tile. The result limits the candidate to a bounded-fidelity
experimental reference. An exact or certified mode would need to retain
additional information before WMMA rounds each partial.

## Conditional rounding-cell feasibility

Run `benchmarks/conformance/native/bf16_fallback_density.py CHECKPOINT_ROOT`
under the same UUID guard. The screen reads FP32 output before BF16
conversion and checks whether a conditional absolute error interval lies
strictly inside that output's BF16 rounding cell. It compares a dense
absolute-product sum with a cheaper Cauchy bound, and measures alternative
accumulation-depth assumptions against all exact results. The depth
associated with the 64-wide K tiles is hypothetical. Instruction names and
matching samples alone do not establish a numerical error bound for WMMA.

The conservative bound models FP32 round-to-nearest arithmetic of at most
2K steps. The screen treats nonfinite intermediates, possible overflow,
subnormal/zero output and boundary-touching intervals as ambiguous. CPU
FP64 approximations and conservatively padded BF16 cells are sufficient for
a research screening measurement, with no production certificate or GPU
fallback timing implied.

The integer histogram estimates the bits needed for exact accumulation
using only the per-row exponent ranges. It charges 16 bits per significand
product, ceil(log2(K)) bits for accumulation and the combined input
exponent span. Signed int64 would additionally require a sign bit. This is
an admission bound, so failure to fit is inconclusive for an individual dot.

## Exact integer tiles

Run `benchmarks/conformance/native/bf16_integer_tiles.py CHECKPOINT_ROOT`
under the same device guard. The GPU decodes finite BF16 inputs into signed
significands and exponent pairs, computes the actual nonzero product
exponent span per output and K tile, and admits the tile only when every
partial reduction fits signed int64. The host combines the integer
partials exactly and rounds directly to BF16. A tile that exceeds the
range or contains nonfinite input is explicitly rejected. The controls
cover within-tile cancellation, too-wide rejection, cross-tile
cancellation, NaN rejection, subnormal output, a tie and overflow output.

The timing includes GPU partial generation only. Readback, exact host
merge and output rounding are excluded, so these figures are a lower
bound for the route as implemented. Peak explicit partial workspace is
capped at 512 MiB. The route is suitable for independent diagnostic
evidence, but a serving candidate would at least require a tightly
bounded device merge and separate matched performance verification.

## Device-resident exact decode

Run `benchmarks/conformance/native/bf16_integer_decode.py CHECKPOINT_ROOT`
under the same device guard. This combines the exact integer partials
with a signed 128-bit merge and rounds directly to BF16 on the device.
The merge checks exponent span plus signed reduction headroom before
combining partials. A BF16 NaN word marks a rejected cell in the diagnostic
output. Production integration would need a separate rejection signal
and a defined fallback before any consumer sees these results.

The diagnostic compares both eager calls and graph replay in matched
stock and candidate measurements. It exercises M=1/2/4/8/32, direct
ties-to-even rounding, signed underflow, subnormal output, overflow,
128-bit carry and cancellation, range rejection and randomized signed
partial combinations. Checkpoint inputs are synthetic focal rows with
real read-only weight slices. The timings cover both candidate launches
and exclude allocations, host readback and capture.

Run the decode screen with `--holdout` to cover both HC families, the
shared gate, the full GDN output weight slice and two K slices, plus Q,
K and the QSA selector Q/K packed-weight regions. These are
checkpoint-derived slices with synthetic rows, so the GDN column
slices are not evidence of actual TP2 rank-local execution. The screen
changes placement, tensor storage offsets and peer values while retaining
the exact focal row. Stock output differences and candidate rejection
details are recorded in the local receipt. Try `--holdout-chunk 64`
and `--exact-tile-bound` to reproduce the rejected mitigations.

See the [MHM-001 findings](MATRIX_HAIL_MARY_FINDINGS.md) for the research disposition and qualification receipt.

See the [Performance Optimization Catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)
for pinned implementations, benchmarks, known limitations and reuse paths.

Add `--wide-tiles` to test the two-limb tile handoff. The tile sums
unsigned low 32-bit limbs and signed upper limbs separately, then
propagates the low carry. A K tile whose nonzero product exponents
span at most 63 bits fits this representation for the admitted chunks.
The device merge checks actual subtotal bit widths plus reduction
headroom before rounding. Wider exponents and nonfinite operands
still fail closed. The unchanged fast integer mode remains selectable
for differential measurement. The two-limb variant doubles explicit
partial storage and is tested as a separate candidate, with no
automatic switch or model default.

## Repeatability and controlled propagation

Run `benchmarks/conformance/native/bf16_invariance_propagation.py CHECKPOINT_ROOT`
with the same UUID guard. It checks full small-M output matrices
against independently computed exact CPU words, then reverses, shuffles
and rotates the same rows under graph replay. Each permutation is inverted
before comparison. Eight restored-input graph runs check repeatability.
The prefill panel places the independently verified focal rows amongst
fixed seeded peers at M128 and M1418, retaining the same arithmetic path.
Memory records count the explicit partial buffers and exclude runtime
allocator and graph workspace. Timing uses three warmups and five
three-call device-event samples, with synchronization at each end event.

A separate experiment feeds stock solo, stock mixed and exact low-rank
projection results into the same BF16 SiLU and fixed-shape up projection
using actual HC weights. This isolates propagation of projection rounding
disagreements. The controlled subgraph omits live normalization inputs,
the block injection path, residuals, model scheduling and generation.
It cannot establish an effect on token choices or output quality.

## Research positioning

- Upstream vLLM fixes the reduction order of selected kernels to preserve
  output across batch layouts. This motivates testing a fixed K traversal,
  but a deterministic float reduction and a correctly rounded BF16 dot
  answer different numerical questions. The public documentation does
  not establish coverage for these specific Qwen4 gfx1201 projections.
  [vLLM deterministic kernels](https://docs.vllm.ai/en/latest/api/vllm/model_executor/determinism/batch_invariant/)
- Berkeley ReproBLAS uses binned accumulation for reproducible reductions.
  ExBLAS provides reproducible dot and GEMM implementations targeting a
  different dependency and hardware stack. Both inform the distinction
  between controlling reduction order and retaining all product bits.
  The bounded tile implementation here uses BF16-specific integer
  decomposition. It reuses neither external implementation nor its
  runtime dependencies.
  [ReproBLAS](https://bebop.cs.berkeley.edu/reproblas/) ·
  [ExBLAS](https://github.com/riakymch/exblas)
- AMD documents wave32 dense BF16 WMMA with FP32 accumulators on gfx1201.
  The candidate compilation produced the BF16 WMMA instruction. That
  confirms the path used by the candidate and does not establish a
  stock-library kernel symbol or an exact accumulation-depth bound.
  [AMD RDNA4 WMMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html)
- Radiance's authenticated conformance frames and frozen projection replay
  remain the right inputs for a live-capture comparison. This campaign's
  receipts preserve synthetic focal digests, checkpoint slice hashes and
  stock conflict words. Those do not reconstruct private live activations
  or qualify the runtime's TP reductions.
  [Radiance diagnostics index](README.md)
