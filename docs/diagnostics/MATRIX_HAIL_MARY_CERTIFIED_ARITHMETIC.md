# MHM-004 certified BF16 arithmetic research

## Integer residual interval

Represent both BF16 operands on their common exact binary lattice and
truncate each vector toward zero at a declared binary quantum. Write the
operands as x = x0 + rx and w = w0 + rw. The difference from the exact
coarse dot x0·w0 is rx·w + x0·rw. Bound each term by the minimum of its
two L1/L∞ norm products and an integer ceiling of the Cauchy–Schwarz
bound. All terms share the exact product lattice. A result is certified
only when both closed-interval endpoints round to the same raw BF16
word. An ambiguous result needs the independent exact path. Nonfinite
operands fail admission.

In the CPU census the coarse dot and norm calculations use Python
integers, so this proof does not depend on GPU arithmetic. The proposed
matrix-core implementation would represent each coarse operand in signed
radix-128 digits. For K ≤ 8192, each plane dot is bounded in magnitude
by 8192 × 127², within signed int32. Native integer dot dispatch, scale
handling, exact combination, outward interval construction and masking
still need device verification. These counts measure candidate fallback
density and a decomposition's arithmetic cost, with no latency claim.

Run `bf16_truncated_census.py CHECKPOINT_ROOT` with
`PYTHONPATH=benchmarks/conformance/src` in the established environment.
The five checkpoint components are evaluated with seeded synthetic
activations. The exact-oracle comparisons and receipt are independent
of the existing approximate WMMA contract.

## Integer center device screen

Run `bf16_digit_center.py CHECKPOINT_ROOT` under the guarded workstation
gfx1201 environment. The fixture concatenates checkpoint component halves
to match the two packed shapes without assuming the deployed rank mapping.
The center loops over K with signed int8 operands and five int32 diagonal
sums for the nine radix products. Each diagonal has at most three terms
per K lane, so for K2048 the absolute sum is bounded by 3 × 2048 × 127².
The final int64 center is bounded by 2048 × (2²¹ − 1)². The compiler
emitted `v_wmma_i32_16x16x16_iu8`; sampled mixed-sign centers are compared
against Python integer products. The fixture also checks a changed digit
and full restored-input graph output. The initial compiler attempt lacked
an explicit int32 output type and was rejected.

The timing measures prepacked digits to int64 centers only. Input checks,
digit packing, scale transfer, interval evaluation, BF16 conversion and
exact fallback are outside the timed region. A stock comparison includes
the complete BF16 projection. Use this screen as an optimistic lower
bound for the complete digit route.

## Six-product balanced center

Balanced radix-128 digits in [−64, 63] permit signed int8 pair sums.
For each i < j, the two cross-products are recovered from the paired
dot of digit sums minus the two self-products. Three diagonal and
three pair-sum products replace nine products. Row truncation uses 20
magnitude bits and adds a scale bit when the maximum exceeds the
symmetric bound of three positive 63 digits. At K2048, each
pair-sum product accumulator is bounded by 2048 × 128². The
reconstruction and its shifts fit int64 for the admitted scales.

Run `bf16_balanced_digit_center.py CHECKPOINT_ROOT` under the same
physical UUID guard. It independently checks selected packed rows
and centers, compares full output matrices when replacing loaded
pair sums with on-chip sums, and checks changed/restored graph replay
for the prepacked variant. The direct nine-product center and stock
share the same seeded checkpoint fixture. As before, the matched
center timing excludes packing, intervals, fallback and BF16 rounding.

## Complete graph-capable digit pipeline

Run `bf16_certified_digit_pipeline.py CHECKPOINT_ROOT --family gdn`
and repeat with `--family main` under the guarded GPU UUID. Weight
packing is once per prepared fixture. The measured complete operation
includes activation packing, nine-product integer center, interval
evaluation, exact fallback and BF16 output. The fixture uses checkpoint
component half packs as surrogates for the authenticated shapes.

### Device bound

Raw BF16 fields give a signed integer significand and binary exponent.
Each row's quantum is the power of two implied by its largest exponent
and the 21-bit digit budget. For each operand, packing retains an exact
truncation toward zero and obtains an outward integer ceiling on the
discarded absolute fraction in units of 1/256 of the row quantum.
Suppressing terms below that grid still contributes one residual unit
when any bit was discarded. A nonfinite operand marks a rejected row
or weight column.

The integer center is exact in the product of the two row quanta. The
bound uses the sum and maximum absolute coarse and residual units.
For x=x0+rx, w=w0+rw, enclose rx·w0 and x0·rw by the smaller L1/L∞
product in either direction. Enclose rx·rw in the same way and round
its fixed-point bound upward to the interval lattice. Shift the center
by eight bits before adding the unsigned radius. For K2048, center
magnitude is less than 2⁵³ before the shift. The radius is below
2⁴² in fine units, so both signed endpoints fit int64. The integer BF16
rounder checks both closed endpoints. Equal raw words certify the
output, including signed-zero boundaries without FP32 double rounding.

Ambiguous cells are compacted into a fixed-capacity list during
certification. A bounded device fallback covers the listed cells using
the independent exact integer dot with a 63-bit product exponent span.
Exceeding list capacity suppresses all fallback writes, and ambiguous
outputs stay marked with the reserved BF16 NaN word. A rejected
fallback cell retains the same marker. Callers must treat a nonfinite
marker or capacity overflow as a rejected operation. The prototype
does not substitute stock values. No CPU coordination enters the
graph-replayed operation.

## Fused epilogue and held-out layouts

The optional `--fused` route calls the same exact interval evaluator
from the matrix kernel and writes BF16 words directly. It removes the
global int64 center buffer. The row/column metadata, compact fallback
list, cap and exact integer fallback remain identical to the staged
route. Compare raw BF16 words, not floating-point equality, so signed
zero remains observable.

The qualification runner now also includes M2, M4 and M256, checks a
nonzero contiguous storage offset on both operands, and replaces peers
while preserving a fixed focal row under graph replay. Use `--holdout`
with the GDN family for separate layer-5 checkpoint components and
second-half weights, and with main QKV for the other component halves.
Both hold-outs use a different synthetic seed. These fixtures still
do not authenticate the installed rank layout or the live activations.

The held-out M1 GDN case exceeded the default 6.25% list capacity. Use
`--fallback-divisor 8` for the explicitly larger held-out qualification
budget. This changes only admission resources. It does not select a
different arithmetic contract. The default overflow remains a measured
negative control and must be handled by any experimental caller.

## Independent width audit

For K2048 the signed int8 center has at most three digit products
per diagonal per lane. Each diagonal's absolute sum is below
3 × 2048 × 127², which fits signed int32. The coarse center is
strictly below 2⁵³ in absolute value. Coarse L1 uses uint32; each
coarse maximum is below 2²¹. The residual maximum is at most 256
fine units and its L1 at most 2¹⁹. With unsigned coarse L1 loads,
the two first-order radius terms are each below 2⁴⁰ fine units.
The second-order term and an optional omitted-product radius fit
within the remaining int64 headroom. The center shift by eight
and both signed endpoints fit int64. K2048 × 127² also fits int32
when the sparse repair reconstructs the lowest product.

Run `benchmarks/conformance/native/bf16_certificate_width_screen.py`
under the existing explicit GPU mask and load guard. The audit
compares raw signed digits and scale, coarse and residual metadata
against independently reconstructed integers for 880,640 finite
BF16 operands. It compares staged, sparse and fused results directly
to a Python integer oracle. Each route admits exactly 2,928 words,
rejects 71 invalid inputs, and fails closed on 73 ambiguous outputs
whose exact fallback exceeds its 63-bit product exponent span.
The six fixtures include finite overflow, signed subnormals,
shifts across the sticky-bit boundary, arbitrary finite exponents,
nonfinite isolation and near-cancellation. Resolved finite operands
can legitimately round to BF16 infinity.

Wide operand ranges are not rejected categorically. The interval
can sometimes certify a final word directly, and only the
unresolved outputs require a range-admitted exact fallback.
[GPU width audit receipt](../../benchmarks/results/20261208-mhm-005/certificate-width.jsonl).

### Opt-in extended sparse fallback

An experimental K≤2048 fallback admits product exponent spans
64–100 using signed 128-bit alignment. Each BF16 significand
product is below 2¹⁶. With at most 100 extra alignment bits and
11 bits for reduction, the absolute sum is strictly below 2¹²⁷.
The shared two-word alignment and 32-bit-limb sums propagate
carries exactly. A span above 100 still leaves a rejection.
For spans through 63, the existing fallback is used. The default
path remains unchanged.

The fixed cancellation panel verified signed unit outputs at spans
36, 37, 63, 64, 80 and 100, and rejected spans 101 and 120 where
the interval was ambiguous. Graph mutation and restoration passed.
Extended staged and sparse replays recovered the same previously
rejected 64 cells in the audit. Nine unresolved cells in the broad
random-exponent fixture were still outside the bound. An ordinary
held-out M1424 main QKV panel retained identical final words and
4,142 fallback cells; full timings overlapped the ordinary control.
The shared merge regressions passed for scaled FP8 and packed W4A4.

Reproduce with `bf16_certificate_width_screen.py --extended` and
`bf16_sparse_center_screen.py CHECKPOINT_ROOT --family main --holdout --wide-fallback-screen`.
[Arithmetic and graph](../../benchmarks/results/20261208-mhm-005/certificate-extended.jsonl) ·
[Matched ordinary timing](../../benchmarks/results/20261208-mhm-005/certificate-extended-timing.jsonl) ·
[FP8 merge regression](../../benchmarks/results/20261208-mhm-005/extended-merge-fp8-regression.jsonl) ·
[W4A4 merge regression](../../benchmarks/results/20261208-mhm-005/extended-merge-mxfp4-regression.jsonl).

### Full-range diagnostic oracle

A separate two-launch diagnostic has no exponent-span restriction
for finite BF16 words. It uses a fixed 2⁻²⁶⁶ quantum and 17
radix-2³² limbs. A product requires fewer than 16 significand
bits and at most 506 alignment bits. At K2048 the absolute sum
is below 2⁵³³, which fits the signed 544-bit accumulator.
Each product contributes to at most two adjacent limbs. The
per-limb reduction and signed carry fit int64. After taking the
exact magnitude, retain the top three limbs and fold any discarded
bits into sticky. Whenever bits are discarded, BF16 rounding
shifts by more than one, so this sticky summary is sufficient.
The existing 128-bit rounder can then round once. Nonfinite inputs
produce the established rejection marker.

The independent Python oracle matched all 3,584 words across seven
GPU cases, including invalid operand isolation and a constructed
product exponent span of 506. In that last case the largest terms
cancelled, and the lowest product resolved a rounding midpoint
to 0x3f81 instead of 0x3f80; the symmetric negative case and exact
tie also passed. Changed/restored graph replay passed. This is a
bounded M≤8/N≤64 diagnostic with 35,328 scratch bytes at the
tested 8×64 shape. Its timings are not comparable to the full
projection benchmark or serving.

Run `bf16_full_range_oracle.py` under the existing GPU resource guard.
[Full-range receipt](../../benchmarks/results/20261208-mhm-005/full-range-oracle.jsonl).
