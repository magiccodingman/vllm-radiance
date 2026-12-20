# Matrix Hail Mary performance optimization catalog

This catalog preserves promising performance techniques discovered during
MHM-001, including candidates rejected for general numerical invariance.
Each entry pins its implementation and experiment. New experiments should
append evidence without replacing the original receipt or moving its source
revision. Keep raw operands and complete numerical receipts in authorized
scratch. Link sanitized milestone records here.

All measurements below are from one AMD Radeon AI PRO R9700 (gfx1201),
PCI 0000:18:00.0. The harness used ROCm 7.2.4, PyTorch
2.12.0.dev20260312+rocm7.2 and Triton 3.6.0. Checkpoint-weight panels used
the stock AMD Quark Qwen4 checkpoint at local revision
`3a6923b99623cdad0d42ad68935a7fbc7d85cce5` with synthetic activations.
Times are isolated device-event medians, in microseconds, against stock
PyTorch on the same operands and geometry. They do not measure serving TPS.

## MHM-P01 · Fixed split-K for narrow BF16 projections

- **Implementation** — `288d4089d95b6b8a7ad7b69de7bb82d06125da72`,
  `benchmarks/conformance/native/invariant_bf16_screen.py`, eight fixed
  K partitions with FP32 WMMA partials and an ordered FP32 merge.
- **Measured region** — synthetic BF16 K8192/N256. M1 25.1 vs 34.6,
  M2 21.3 vs 35.2, M4 20.7 vs 35.1, M8 18.6 vs 35.1, M32 18.7 vs
  35.3. M1418 regressed to 660 vs 69. K2048/N512 lost on this panel.
- **Numerical boundaries** — synthetic batch/peer/graph replay matched
  in the tested panel. This accumulation did not receive an exact
  cancellation guarantee or live-model qualification. A different
  unsplit arithmetic route is not interchangeable under a fixed-output
  contract merely because it is faster at larger M.
- **Reproduction and evidence** — run the invariant BF16 screen at the
  pinned commit. Use its split-K panel and compare medians from the same
  run. [R02](https://docs.google.com/document/d/1oAkXfdZKxOVuuTWY5-P1beGQoOcCY6L0/edit)
- **Reuse** — independently consider fixed split-K for narrow small-M
  decode. Requalify the descriptor, workspace, arithmetic and crossover
  before proposing a switch.

## MHM-P02 · Wider compensated WMMA tiles

- **Implementation** — `a3d3df0846aa7359c58cf538d774443a66118bfd`,
  `benchmarks/conformance/native/wmma_layout_screen.py`, fixed 64×64×64
  or 64×128×64 tiles, FP32 Neumaier compensation between BF16 WMMA
  partials. Candidate compiler output contained gfx1201 BF16 WMMA.
- **Measured region** — HC BF16 K8192/N256 at M1418, 134.8 vs 74.6
  stock. Shared gate K2048/N512, 50.9 vs 37.9 stock. The important gain is
  against the earlier small-tile compensated research route, approximately
  493 and 155 respectively in an earlier panel. M1 still lost to stock.
- **Numerical boundaries** — 320 checkpoint-weight held-out focal
  comparisons passed exact and graph replay tests. Within-tile
  cancellation lost a term in two adversarial layouts even when
  inter-tile compensation recovered the same mathematical sum.
- **Reproduction and evidence** — run the WMMA layout screen at the
  pinned revision with the original checkpoint and retain the chosen
  tile descriptor and all control outputs. [R05](https://docs.google.com/document/d/1cZvbnbrmU8-x6JW1BMRmXGWhrE2e6BCj/edit)
- **Reuse** — tile geometry and compensation are useful for an
  explicitly approximate experimental projection. Preserve the exact
  reference contract for comparison, and qualify live activations and
  operation-specific error bounds before any runtime proposal.

## MHM-P03 · Broadcast-weight batched library tiling

- **Implementation** — `16d08a5deb29b97d4e097c5f3ed1d9cc34bd55bd`,
  `benchmarks/conformance/native/fixed_library_bf16_screen.py`. Group
  rows into fixed 256-row BF16 tiles and share the weights via a
  broadcast view in one library BMM call.
- **Measured region** — M1418 pre-padded HC K8192/N256, 86.2 vs 72.2
  stock. Shared gate K2048/N512, 41.7 vs 35.7. It cut the comparable
  candidate with per-tile library launches from 269.8 and 98.5,
  respectively. Padding, packing and unpadding are outside these timings.
- **Numerical boundaries** — the broader panel found 34 words that
  changed with batch count or placement and 94 that differed from the
  exact reference; graph/eager pairs agreed. Backend kernel identity
  was not observed.
- **Reproduction and evidence** — run the fixed library screen with and
  without `--holdout` at the pinned revision. [R04](https://docs.google.com/document/d/1jnYnFl6wIECH9jYJCY9IrNBGwZLzHete/edit)
- **Reuse** — preserve as a launch-amortization idea for workloads without
  this exact invariance requirement. Include padding costs and control
  actual library dispatch before independent integration.

## MHM-P04 · On-device exact integer merge for narrow HC decode

- **Implementation** — `cc069e2e6512adc9c6d90fd1e745dc429e0c1281`,
  `benchmarks/conformance/native/bf16_integer_decode.py` and
  `bf16_integer_tiles.py`. BF16 operands, K128 signed int64 partials,
  range-guarded 128-bit device merge and direct BF16 ties-to-even rounding.
- **Measured region** — HC K8192/N256 M1, 30.1 vs 36.6 eager and
  25.7 vs 42.5 graph. M2 32.4 vs 35.1 eager and 37.7 vs 42.7 graph.
  M4 and higher lost. The shared-gate K2048/N256 also lost at M1.
  At prefill, integer partial generation alone was roughly 180–200×
  slower than stock in the preceding prototype.
- **Numerical boundaries** — 6,144 checkpoint-weight focal words passed
  the tested descriptor, 640 randomized merge cases passed, and the
  targeted regression covers a sticky-bit-width bug. Out-of-range
  cells explicitly reject. A held-out HC MLP column exceeded the signed int64 tile bound,
  producing the diagnostic rejection word at every tested placement.
  Smaller K64 tiles and an exact magnitude-sum admission check still
  rejected the witness. See R09 in the project handoffs.
- **Reproduction and evidence** — run the integer decode screen at
  the pinned revision. Capture both candidate kernels and a matched
  graph stock control. [R08](https://docs.google.com/document/d/14-KCnlGSrP44M-2Sbned2A_oZp5xwNfK/edit)
- **Reuse** — investigate only narrow HC decode or independent oracle
  reuse. Require a supported rejection/fallback policy, held-out
  rank-local evidence and a measured crossover for a runtime proposal.

## MHM-P05 · Two-limb tile recovery without a host round trip

- **Implementation** — `f6d9fce3894675aece898480c50f78baff98a6b2`,
  integer decode screen with `--wide-tiles`. BF16 inputs, separate low
  and high exact tile components, signed 128-bit device merge, one BF16
  round to nearest with ties to even.
- **Measured region** — HC K8192/N256 M1, 28.0 vs 35.0 stock eager and
  28.6 vs 41.1 graph. M2 eager was 39.7 vs 36.9 and captured graph was
  42.0 vs 42.4. Shared gate K2048/N256 generally lost, and M4+ HC was
  slower. These timing samples were collected in the same run as each
  stock control. Half of the per-cell partial slots are reserved for
  optional upper components, so workspace is twice the narrow route.
  R11 measured complete HC M1418 at 23.1 ms vs about 82 µs stock, with
  443 MiB of explicit partial storage. This rules out exact prefill on
  the measured implementation.
- **Numerical boundaries** — recovered the held-out HC MLP column that
  exceeded signed int64 and preserved all 116,736 tested checkpoint-weight
  focal words across the ten slices. Tested row placements, offset storage,
  peer changes and graph execution. Product exponent spans over 63 bits
  or unsupported final merge range still reject; no serving fallback is
  wired. Live rank-local operands and downstream generation remain open.
- **Reproduction and evidence** — run `bf16_integer_decode.py CHECKPOINT_ROOT
  --wide-tiles` for matched timing and add `--holdout` for the failing
  witness replay and ten-slice panel. See project milestone R10.
- **Reuse** — retain as an independent exact diagnostic and a narrow HC
  M1 decode candidate. Real capture and repeated mixed-workload timings
  are required before a deployment proposal.

## MHM-P06 · Fused exact two-limb dot without global partials

- **Implementation** — `23d3a953c45132bee481f80ca23f3d9c3fad7870`,
  `benchmarks/conformance/native/bf16_fused_exact_prefill.py`.
  One gfx1201 Triton program per output cell scans the BF16 product
  exponents, sums unsigned low and signed upper limbs, and directly
  rounds to BF16 on device. No explicit partial scratch buffer.
- **Measured region** — HC K8192/N256 at M1418, 22.40 ms fused,
  23.15 ms tiled and 91.6 µs stock. Fusing eliminated 443 MiB of
  explicit partial buffers, but the fused route remained about 245×
  slower than stock. Both lose to stock in every tested prefill geometry.
  M1 eager medians were 27.9 vs 39.2 µs stock for HC, 16.5 vs 20.8 for
  GDN K4096/N256, 12.6 vs 16.9 for selector K2048/N128, and 12.8 vs
  19.6 for the K2048/N256 shared expert gate. M1 is provisional with
  five batches of three calls and no independent device or serving test.
- **Numerical boundaries** — 15,616 synthetic focal words with real
  checkpoint weights agreed with the independent exact CPU oracle and
  prior exact device implementation across eager and replay. Product
  exponent spans above 63 or nonfinite input reject. Whole-dot admission
  can differ from tiled admission. Explicit workspace excludes registers,
  compiler spills and runtime/graph allocations. No runtime fallback.
- **Reproduction and evidence** — use the workstation UUID guard and run
  `bf16_fused_exact_prefill.py CHECKPOINT_ROOT`; compare same-run fused,
  tiled and stock event samples. Full JSON in the MHM-002 scratch logs,
  hash recorded in R02. See milestone MHM-002-R02.
- **Reuse** — keep this as an independent exact, allocation-light
  diagnostic and possible narrow M1 follow-up. Prefill performance calls
  for a matrix-parallel route with weight reuse and native matrix cores.

## MHM-P07 · Dual fixed-order WMMA for large-M BF16

- **Implementation** — `24f273d420e214453a826da55a1cd7bea8ac83de`,
  `benchmarks/conformance/native/bf16_dual_wmma_prefill.py`.
  A CTA accumulates two contiguous, independently prescribed halves of
  K in separate FP32 WMMA accumulators, then adds them before BF16 store.
  K order and tile geometry are fixed per candidate, independent of M.
- **Measured region** — 64×128×64 layout at M1418. Eager medians in
  microseconds were HC 92.2 vs 76.9 stock, GDN 46.6 vs 36.9,
  selector K 23.9 vs 24.7, shared gate 25.7 vs 21.4. The selector
  difference is small and provisional. This route uses no explicit
  global partial buffer. Registers and compiler spill costs are not
  represented by that buffer count.
- **Numerical boundaries** — no observed row-placement or eager/replay
  divergences in the tested screen. Dual differed from exact on 26 HC
  and 40 GDN words across tested layouts and sizes. Linear WMMA differed
  on 52 and 20, respectively. Neumaier tile accumulation had zero
  disagreements on those focal rows, but failed the within-tile
  cancellation control. Dual failed that control and both inter-tile
  arrangements. No approximate route is interchangeable with the
  exact numerical contract.
- **Reproduction and evidence** — run `bf16_dual_wmma_prefill.py
  CHECKPOINT_ROOT` under the workstation GPU UUID guard. The screen uses
  three warmups and five device-event batches of three calls, with
  seed-matched peers across modes. See MHM-002-R03.
- **Reuse** — retain as a latency-oriented approximate WMMA prototype
  for held-out fidelity and downstream assessment, especially the narrow
  selector shape. Treat the measured crossover as provisional.

## MHM-P08 · Fixed grouped WMMA compensation

- **Implementation** — `d4ad38a85d8f09f85cb5bc0613375b3d96756d02`,
  `bf16_dual_wmma_prefill.py --grouped`. Compensate between fixed
  128-, 256- or 512-wide K groups. BF16 input and output, FP32 matrix
  accumulation and compensated group merge. The tested implementation
  uses 64-wide K tiles with one pipeline stage and a non-unrolled inner
  loop. An early unrolled attempt exceeded 64 KiB LDS.
- **Measured region** — 64-column HC K8192/N256 at M1418, median
  119.4, 119.9 and 108.6 µs for groups of two, four and eight versus
  matched stock 76.3, 76.4 and 76.0 µs. Neumaier per tile took 132.8
  vs 75.4 µs. Groups of two and four kept the measured fidelity of
  per-tile compensation across the screen. Group eight produced 20
  output disagreements on the shared-expert gate.
- **Numerical and downstream boundaries** — no observed eager/graph
  or placement disagreement. All routes lose the unit term in the
  within-tile cancellation control. Group two preserved one of
  the two inter-tile cases. In a separate controlled HC SiLU/up panel,
  groups of two and four and per-tile compensation each differed in
  one projected BF16 word and seven downstream words versus the exact
  down projection. Stock differed in 12 and 2,757 words respectively.
  These are synthetic activations, not language-model quality metrics.
- **Reproduction and evidence** — run the grouped screen and
  `bf16_approx_hc_propagation.py` as described in the prefill runbook.
  Raw receipt hashes and experiment limits are in MHM-002-R04.
- **Reuse** — keep group two as a candidate for explicit approximate
  mode and broader replay studies. Reserve exact/two-limb adjudication
  for the separate reference contract.

### MHM-P07 and P08 held-out follow-up

At `f13333dec14fd3958c9e4289ff5beac45497c5a6`, full projection and
offset-address comparisons widened the performance and fidelity evidence.
The aligned two-stream launch was near stock for packed Q/K and shared
gate at M1418. The offset launch lost on packed Q/K. Group two reduced
exact-oracle disagreements across the expanded panel and incurred extra
prefill latency. Both remained invariant on the tested permutations and
graphs. [Final prefill findings](MATRIX_HAIL_MARY_PREFILL_FINDINGS.md)

## MHM-P09 · Aligned K128 schedule for group-two HC

- **Implementation** — `45da46701991ee783c8ac29b4f50b2da2e98cc96`,
  `Schedule.HC_K128_ALIGNED` in the experimental backend. One K128
  matrix tile replaces the two K64 steps in each compensated group.
  Explicit admission requires N256/K8192 and aligned starts.
- **Measured region** — aligned HC attention, eager M1418 104.6 µs
  versus 114.8 µs established group two and 73.8 µs stock. Aligned MLP HC
  103.3 vs 113.5 vs 74.0 µs. M1 also improved over established group two
  but was slower than stock. At offset addresses K128 lost to group two
  on both HC shapes. At aligned GDN M1418 K128 also lost.
- **Numerical boundaries** — zero schedule differences over 47,873,664
  output words in the final checkpoint-weight panel and 2,390,016
  in independent wide-exponent stress. Both schedules retain the same
  demonstrated cancellation failures. The comparison is empirical for
  the measured compiler/device. Empty results, live model activations,
  other hardware and production scheduling are outside the claim.
- **Reproduction and reuse** — run the group schedule equivalence harness
  described in the experimental backend runbook. This is an explicit
  opt-in research path, not a general replacement or a performance
  dispatch chosen by M. See MHM-003-R03.

## MHM-P10 · Fused signed integer digit center

- **Implementation** — `30f5bc7d2578f48d53dd5f20ffef0bd00a645f7f`,
  `benchmarks/conformance/native/bf16_digit_center.py`. Three
  radix-128 digits per BF16 operand, nine int8 WMMA products accumulated
  in five int32 diagonals, and one int64 output. Explicit stock and
  replay controls on gfx1201.
- **Measured region** — at M1424/K2048, GDN N6144 took 1.81 ms versus
  0.324 ms stock, and main QKV N4608 took 1.42 ms versus 0.246 ms.
  Explicit packed digits plus output occupied about 111 and 85 MiB.
  Measurements use checkpoint component half packs and seeded inputs.
  This is an isolated prepacked center and lower bound on complete cost.
- **Numerical evidence** — 208 sampled integer centers matched the
  independent calculation after checking representative input and weight
  packing. Changed-digit and restored graph controls passed. The compiler
  emitted gfx1201 integer WMMA. Full BF16 certification and fallback are
  outside this timing.
- **Reuse** — retain the exact int8 center for reference or investigation
  of cheaper schedules. This direct nine-product path already exceeds
  stock latency by more than fivefold before other costs.
  [Receipt](../../benchmarks/results/20261208-mhm-004/digit-center.json)

## MHM-P11 · Six-product balanced integer center

- **Implementation** — `db07b18ffcdabec3633bc89d83c0815c2ee9bb5a`,
  `bf16_balanced_digit_center.py`. Balanced radix-128 digit sums
  recover cross-products from six exact int8 WMMA products.
- **Measured region** — M1424/K2048, best tested tiles with on-chip pair
  sums gave GDN N6144 3.31 ms vs 2.13 ms nine-product and 0.315 ms stock.
  Main QKV N4608 gave 2.52 vs 1.59 vs 0.237 ms. Loaded pair sums were
  slower, at 3.83 and 2.83 ms. The 64×64 variants fared substantially
  worse and the generated assembly includes scratch spills. Counts
  alone do not explain elapsed time.
- **Numerical evidence** — 208 independent integer center samples,
  full-matrix on-chip versus loaded pair-sum agreement and prepacked
  changed/restored graph checks passed. The CPU balanced residual bound
  deferred 19 of 2,560 cells, versus 11 for the nine-product budget,
  with no incorrect arithmetic admitted in that census.
- **Reuse** — retain the exact polynomial decomposition for software
  reference and as a measured negative GPU architecture result. Lower
  matrix-instruction count did not reduce latency. All timings exclude
  packing, interval evaluation, fallback and BF16 conversion.
  [Receipt](../../benchmarks/results/20261208-mhm-004/balanced-center.json)

## MHM-P12 · Complete integer certificate with persistent sparse fallback

- **Implementation** — `b80d4d4689c26177db2a3d7ca2fd0a47241c1460`,
  `bf16_certified_digit_pipeline.py`. Static device buffers, exact
  integer activation packing, outward residual interval and an exact
  sparse fallback with a bounded 512-program grid. List overflow
  or unsupported arithmetic rejects explicitly.
- **Measured region** — M1424/K2048 GDN QKVZ N6144, complete 2.381 ms
  eager and 2.606 ms graph versus 0.335 ms stock, 0.412 ms group two and
  92.919 ms prior exact fused. Main QKV N4608, 1.785 ms eager and
  1.874 ms graph versus 0.259 ms stock, 0.389 ms group two and 69.768 ms
  prior exact. Fixed prepared state about 130 and 100 MiB respectively.
  Weight preparation is excluded. The persistent GDN fallback took
  0.091 ms versus 0.459 ms in the prior capacity-sized grid.
- **Numerical evidence** — all 15,310,848 full M1424 outputs equaled the
  prior exact implementation across the two surrogate fixtures, with
  128 independent oracle checks across sizes. Full row reversal and
  restored replay passed. GDN deferred 7,167 cells and main 4,079.
  The candidate still rejects unsupported nonfinite or wide inputs.
- **Reuse** — the compact fallback scheduling can be studied separately
  as a verified implementation technique. Exact execution is materially
  faster than our fused exact reference on these synthetic activation
  fixtures, with a remaining roughly sevenfold stock overhead. No
  authenticated operand or serving qualification follows.
  [GDN receipt](../../benchmarks/results/20261208-mhm-004/certified-pipeline-gdn.json) ·
  [Main QKV receipt](../../benchmarks/results/20261208-mhm-004/certified-pipeline-main.json)

## MHM-P13 · Fused certificate epilogue with direct BF16 store

- **Implementation** — `fa9224ecb4003412040f67d88abb20d5961aaa59`
  consolidates the shared interval evaluator, fuse toggle and held-out
  qualification. The integer matrix kernel evaluates the interval and
  compacts ambiguities without an int64 center buffer.
- **Measured region** — GDN surrogate M1424/N6144/K2048. Explicit
  prepared storage dropped from 136,357,252 to 66,364,804 bytes.
  Complete eager time rose from 2.408 to 3.978 ms; matched stock was
  0.318 ms. Compiler artifacts contain scratch-spill instructions.
- **Numerical evidence** — fused and staged matched across the full
  matrix, and the candidate reproduced its reversal and graph replay
  controls. Separate staged held-outs matched the prior exact result
  over both complete matrices. The default 6.25% list budget rejected
  one held-out M1 row. An explicitly configured 12.5% case completed
  both held-outs; broader admission remains unproven.
- **Reuse** — retain only as a measured memory/latency trade-off.
  The experimental staged path remains the review recommendation.
  [Fused receipt](../../benchmarks/results/20261208-mhm-004/certified-fused-gdn.json) ·
  [Findings](MATRIX_HAIL_MARY_CERTIFIED_FINDINGS.md)

## P14 — Larger K blocks for the certified integer center

MHM-005 screened eight Triton schedules on one gfx1201 R9700 at
M1424, N6144, K2048 with seeded synthetic BF16 operands. Every schedule
matched 8,749,056 baseline integer centers and final raw BF16 words.
The 32×64 tile with four waves and one stage improved from approximately
2.675 ms at K32 to 2.122 ms at K128 for the complete certified operation
(~21% in this screen). Each entry includes 15 device-event samples.
The interval, compaction, fallback, and rejection semantics are identical.
This comparison isolates scheduling against the K32 implementation.
It certifies neither checkpoint performance nor a serving speedup.

Reproduce with the GPU 1 resource guard and the same environment as the
certified pipeline, adding both conformance `src` and `native` to
`PYTHONPATH`, then running
`benchmarks/conformance/native/bf16_digit_schedule_screen.py`.
See the [synthetic schedule receipt](../../benchmarks/results/20261208-mhm-005/synthetic-schedule-screen.jsonl).

The checkpoint-backed follow-up used the original GDN half pack and
the held-out main QKV half pack with synthetic activations and K32
controls bracketing the candidate. At M1424, K128 measured 2.223 ms GDN
and 1.644 ms main QKV, down from 2.779 and 2.130 ms (average of the two
K32 control medians). Matched stock was approximately 0.34 and 0.26 ms.
At M8 the candidate also improved over K32, with K64/two stages faster
on main QKV. Both families matched every center and BF16 word, and the
changed/restored graph controls passed. Fallback counts stayed identical.
Graph event times varied across controls; use repeated eager operation
results for this comparison. These are isolated operation timings.

Run the same screen with `--checkpoint-root CHECKPOINT_ROOT --family gdn`
and `--checkpoint-root CHECKPOINT_ROOT --family main --holdout`.
[Original GDN](../../benchmarks/results/20261208-mhm-005/checkpoint-schedule-gdn.jsonl)
and [held-out main](../../benchmarks/results/20261208-mhm-005/checkpoint-schedule-main-holdout.jsonl)
contain the weight fingerprints, event samples and fallback counts.

### Rejected eight-product variant

The diagnostic `--omit-low-product` arm omits only the low-digit product.
Its center error in coarse units is bounded by K × 127², since both
signed digits are in [−127, 127]. Adding that bound, scaled by 256,
to the original interval radius preserves enclosure. The added term
is under 2³³ fine units at K2048 and fits the original int64 headroom.
Exact fallback and its capacity rejection are unchanged.

At M1424 on the original GDN fixture, final words and graph replay
matched, but fallback increased from 6,477 to 138,432 cells and
the operation measured 3.83 ms versus 2.22 ms for the earlier matched
K128 run. Center time improved from 1.58 to 1.39 ms across those runs.
Do not infer a stable standalone center improvement from the unpaired
timing. The fallback increase is enough to reject this coarse bound
as a performance candidate. The M8 fallback count increased from
33 to 721 with the same bitwise agreement.
[Omitted-product receipt](../../benchmarks/results/20261208-mhm-005/omit-low-gdn.jsonl).

### Rejected grouped launch order

Groups of 1, 4, 8 and 16 M tiles reordered the existing K128 launch.
All variants matched the original full integer centers, BF16 words,
fallback counts and restored graph output at M8 and M1424. At M1424,
grouping eight M tiles took 2.214 ms and the two original-order
controls took 2.223 and 2.214 ms. Grouping one M tile took 2.294 ms.
The best grouped result lies inside the control range. Keep the
original launch order. Use `--tile-order-screen` to reproduce the
[original GDN receipt](../../benchmarks/results/20261208-mhm-005/tile-order-gdn.jsonl).

## P15 — Span-guarded exact M1 reduction

The one-launch per-cell integer reduction can finish in one signed
64-bit accumulator when the nonzero product exponent span is at most
36 and K ≤ 2048. Each absolute product is less than 2¹⁶. Summing at
most 2¹¹ terms after a shift of at most 36 keeps the absolute sum
strictly below 2⁶³. Other admitted cells use the existing wide
arithmetic, with identical nonfinite and span rejection. This path has
no interval compaction or sparse fallback list.

At M1, the four-wave narrow-first median was 56.1 µs GDN and 43.9 µs
held-out main QKV, versus 67 and 52 µs for the bracketing two-wave
wide controls and roughly 42 and 41 µs for matched stock. At M2,
GDN and main narrow-first took 106 and 81 µs. Staged K128 was faster
at M2 and above in both screens. One-wave wide execution was much
slower and is retained only in the timing receipt. These are isolated
GPU 1 timings, and the fixture used seeded synthetic activations.

For each fixture, the M1/2/4/8/16 panel checked full raw-word agreement
with the staged backend, changed/restored graph replay and an
independent Python integer oracle over four selected columns per row.
Cancellation controls checked spans 0, 36, 37, 63 and 64. The first four
returned BF16 1.0, and span 64 retained the original rejection marker.
Reproduce with `bf16_exact_decode_schedule.py CHECKPOINT_ROOT --family gdn --narrow-first`,
then `--family main --holdout --narrow-first`. Use `--boundaries-only` for the span gate.
[Original GDN](../../benchmarks/results/20261208-mhm-005/exact-decode-narrow-gdn.jsonl) ·
[Held-out main](../../benchmarks/results/20261208-mhm-005/exact-decode-narrow-main-holdout.jsonl) ·
[Span boundaries](../../benchmarks/results/20261208-mhm-005/exact-decode-boundaries.json).

## P16 — Narrow sparse fallback and rectangular certificate

The P15 span check also reduces work inside the persistent fallback.
At M1424, measured fallback fell from 98 to 80 µs on GDN (6,477
deferred cells) and from 67 to 55 µs on held-out main QKV (4,142).
Under the rejected eight-product stress case (138,432 cells), it fell
from 1.85 to 1.51 ms, but the complete stress operation still took
3.48 ms. The normal M8 operation did not benefit.

A 4×128 certificate tile uses explicit row and column coordinates,
with the same certificate and bounded compaction. On gfx1201 at M1424,
this reduced the isolated certificate by about 5–7% on the two fixtures.
Using both changes with K128 took 2.191 ms on GDN and 1.620 ms on
held-out main QKV, versus bracketing controls averaging 2.222 and
1.651 ms. The complete gains are small (~1–2%) and do not extend to M8.
Full raw-word and changed/restored graph gates passed, with identical
fallback counts within each arm. No independent serving measurements.

Use the checkpoint fields and GPU guard from P14. Pass
`--fallback-screen`, `--rectangular-screen`, or both to the schedule
screen. Add `--omit-low-product` only to the standalone fallback
screen for the stress condition. See the combined
[GDN](../../benchmarks/results/20261208-mhm-005/combined-epilogue-gdn.jsonl)
and [main QKV](../../benchmarks/results/20261208-mhm-005/combined-epilogue-main.jsonl)
receipts, and the [fallback stress](../../benchmarks/results/20261208-mhm-005/fallback-gdn-stress.jsonl) receipt.

### K-loop and prepared weight layout rejections

K128 unroll factors 2 and 4 preserved exact centers, BF16 outputs and
graph controls. At GDN M1424 the best unrolled median, 2.212 ms, lay
inside the 2.210–2.227 ms control range. K256 and K128 with two stages
slowed the operation to 7.546 and 4.198 ms respectively. The timings
establish the cost, and do not identify the hardware bottleneck.
[Loop screen](../../benchmarks/results/20261208-mhm-005/unroll-gdn.jsonl).

Materializing the packed static weights as [digit, K, N] instead of
[digit, N, K] also preserved all exact outputs and graph controls.
The best transposed M1424 schedules took 3.482 ms for original GDN
and 2.623 ms for held-out main QKV, versus 2.223 and 1.649 ms from
surrounding K128 controls. The transpose itself was outside timing.
Keep the established layout. Pass `--unroll-screen` or
`--weight-layout-screen` to reproduce the respective experiments.
[GDN layout](../../benchmarks/results/20261208-mhm-005/weight-layout-gdn.jsonl) ·
[Main layout](../../benchmarks/results/20261208-mhm-005/weight-layout-main.jsonl).

## P17 — Exact binary16 partial products

Split each existing signed 21-bit center operand at radix 2048. Both
limbs have magnitude at most 1024 and fit exactly in binary16. Each
K16 matrix partial has absolute sum at most 2²⁴, so any ordering of
these integer products and intermediate sums is exact in binary32.
Convert each partial to int32, sum at most 1024 K lanes in int32,
and reconstruct in int64. The two K1024 segments and radix cross
terms preserve the original integer center exactly.

The GDN M8 and M1424 results matched the complete K128 integer control
on 8,798,208 centers per tile. Python integer checks covered 16 cells
with extremal limbs, the K16 2²⁴ limit, and alternating cancellation.
The best binary16 center at M1424 took 2.643 ms vs 1.391 ms for its
matched integer control. These center-only timings excluded conversion
and certification, so the candidate lost even with favorable accounting.
The research screen was not integrated into the complete pipeline.

Run `bf16_binary16_center_screen.py CHECKPOINT_ROOT` under the existing
GPU and Python path guards. Add `--boundary-only` for the independent
integer extreme check. [GDN timings](../../benchmarks/results/20261208-mhm-005/binary16-center-gdn.jsonl) ·
[Boundary receipt](../../benchmarks/results/20261208-mhm-005/binary16-center-boundary.json).

## P18 — FP8 partial exactness and native gfx1201 dispatch

Official Qwen4 FP8 checkpoint samples cover backbone gate/up/down
and MTP expert down projections. Packed GDN QKVZ and main QKV weights
are BF16 in this checkpoint. The sampled expert weights use E4M3FN
bytes and positive binary32 scale values on a 128×128 grid. Across
256 scale values, compact significands needed up to eight bits, and
only one scale was a power of two. The findings apply to the surveyed
experts. They do not establish global checkpoint scale bounds.

Finite raw E4M3FN values lie on a 2⁻⁹ lattice. Strip the shared power
of two from each vector. For the resulting integer vectors, if the
smaller L1/L∞ product is at most 2²⁴ then all partial sums are within
the exactly representable integer range of binary32. The 16 independent
CPU rational checks reassembled the K128 logical blocks with both
scales as exact stored dyadics and agreed with integer arithmetic.
The CPU screen admitted approximately 94–95% of K16 partials, 72–74%
of K32, and 0.5–2.7% of K128 on the four synthetic-activation fixtures.

GPU 1 emitted `v_wmma_f32_16x16x16_fp8_fp8` on both fixtures tested
(backbone and MTP expert operand fixtures). All 22,865 admitted
partials agreed exactly with the integer lattice. Among 5,807
uncertified partials, 78 actually differed. Admission is per partial,
and a long dot may contain many uncertified partials. Neither the
fraction admitted nor an isolated exact partial establishes an exact
scaled GPU projection or a throughput improvement. Any complete
candidate needs repair of all uncertified partials and verified
scale application, cross-block accumulation and final rounding.

Run `fp8_lattice_checkpoint_screen.py CHECKPOINT_ROOT` on CPU,
then `fp8_exact_partial_screen.py CHECKPOINT_ROOT` under the existing
GPU 1 guard. [CPU scale and lattice receipt](../../benchmarks/results/20261208-mhm-005/fp8-lattice-scaled.json) ·
[GPU partial receipt](../../benchmarks/results/20261208-mhm-005/fp8-partial-gpu.jsonl).

### End-to-end FP8 research discriminator

A bounded GPU prototype launches native K16 FP8 partials, certifies
those partials and repairs uncertified groups in integer arithmetic.
The activated FP8 codes and stored weights are already quantized.
The contract is the exact real-valued dot of those codes with both
provided binary32 scales, rounded once to BF16. It does not cover
dynamic quantizer equivalence or stock backend accumulation.

A K128 block's unscaled integer subtotal needs fewer than 43
magnitude bits. The observed scale contract allows at most 24 bits
from the activation-scale significand and eight from the compact
weight-scale significand. The exact product is split at bit 32
into two signed int64 contributions, with exponents separated by 32.
The existing budgeted multiword merge aligns contributions and
rounds once. Invalid scales, nonfinite FP8 codes and insufficient
merge width reject using the established marker.

On GPU 1, the hybrid and all-integer arms matched 16,896 final BF16
words across small and expanded backbone/MTP fixtures. The independent
CPU rational oracle checked 544 of those outputs. Changed/restored graph,
invalid scale, nonfinite code, and merge-width rejection passed.
At M64/N128/K2048, hybrid took 0.655 ms versus 0.298 ms for the matched
all-integer operation. At K512 the corresponding MTP measurements
were 0.200 versus 0.088 ms. Both timings include checked partials or
integer products, exact scaling, and merge, with prepared inputs.
The hybrid is an exact diagnostic with no demonstrated speed advantage
over direct integer arithmetic. No serving or stock benchmark claim.

Run `fp8_scaled_exact_screen.py CHECKPOINT_ROOT` under the GPU guard
and repeat with `--expanded`. [Expanded receipt](../../benchmarks/results/20261208-mhm-005/fp8-scaled-gpu-expanded.jsonl) ·
[Small receipt](../../benchmarks/results/20261208-mhm-005/fp8-scaled-gpu-small.jsonl).

## P19 — Fused exact W4A16 checkpoint replay

This descriptor reads the official AMD Qwen4 packed U8 tensor
directly. Low nibbles precede high nibbles, the E2M1 magnitude is
an integer in half units, and each original E8M0 scale applies to 32
positions. The BF16 activation significand times that integer uses
fewer than 12 bits. The fused K2048 reduction uses a signed 64-bit
sum within a 40-bit exponent span, otherwise two limbs through
span 63. The separate K32 group control uses a 46-bit group span
limit and the existing multiword merge. The two admission contracts
overlap on the ordinary fixtures and differ on explicit boundaries.
Both reject scale byte 255 and nonfinite activations.

Original gate and held-out down tensors matched between fused and
staged on 18,432 final BF16 words per run. The independent reference
used the shared published nibble table and Python integers to check
64 sampled outputs. Graph mutation/restoration, nonfinite scale and
activation, cancellation across width boundaries, and negative
subnormal underflow passed. Activations are synthetic. Both weights
were independently verified exactly representable in dense BF16 for
the dense library timing control.

At M64/N128/K2048, the fused operation took 76–80 µs across two
screens versus 205 µs staged and 18–23 µs for the dense BF16 library
control. At K512, fused took about 36 µs versus 64–72 µs staged and
16–24 µs for dense BF16. M8 timings varied more across runs. This
is a faster exact diagnostic on these shapes. The dense control
does not exercise a native Quark packed or routed kernel, and these
tests give no serving or production speed comparison.

Run `mxfp4_w4a16_exact_screen.py CHECKPOINT_ROOT` under the existing
GPU 1 resource guard. [First timings](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a16-initial.jsonl) ·
[Repeat with width and rounding boundaries](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a16-exact.jsonl).

### Exact W4A16 column and wave scheduling

Sharing the activation vector across a two- or four-column tile
preserved exact output and per-column rejection. A mixed tile
explicitly combined narrow, wide, out-of-range, and scale-255
columns. A wide neighbor can select the wide evaluation branch
without changing an admitted narrow column.

At M64/N128/K2048, the four-column/four-wave arm took 457 µs
versus 65–76 µs in the original one-column controls. One column
with two waves varied from 62 to 70 µs, overlapping the controls.
For held-out K512, one column with two waves took 26.6–26.8 µs
versus 35.6–36.6 µs for four waves, with a similar improvement in
graph replay. The four-column K512 candidate took 27.9 µs, so the
simpler two-wave path was slightly faster in that case. M1/M8
showed no consistent scheduling advantage. Keep the K512 two-wave
schedule as a limited exact diagnostic performance lead.

Use `--tile-screen` and `--tile-screen --confirm`.
[Schedule screen](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a16-tiles.jsonl) ·
[Matched repeats and boundary receipt](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a16-tile-confirm.jsonl).

## P20 — Exact W4A4 integer WMMA and compact scratch

Each MXFP4 value is a signed integer in half units followed by an
E8M0 power-of-two scale. The absolute K32 group subtotal is at most
32 × 12² = 4,608, so signed int16 storage is lossless. The merged
group exponent includes the two half-unit factors. The existing
checked integer merge promotes the stored subtotal before
alignment, propagates invalid scale 255, and rounds to BF16 once.

Native integer WMMA (`v_wmma_i32_16x16x16_iu8`) plus exact merge
was bit-identical with the fused packed W4A16 arithmetic on exactly
representable dequantized activations. That control does not make a
different activation quantization decision. All 40,960 output words
matched per complete panel, with 64 independent focal checks, graph
replay, and invalid activation-scale row isolation.

For M64/N256/K2048, a 16×64 matrix tile took 66 µs including exact
merge, compared with 149 µs for the equivalent exact scalar control
and 16 µs for the dense BF16 library comparison. At K512 it took
42.5 versus 70.7 µs exact and 16.0 µs dense BF16. At M16/K512 the
matrix path was slower than the exact scalar. Fixtures use stock
checkpoint weight slices and synthetic *already quantized*
activations. Dynamic quantization, routing and native Quark runtime
performance are outside this comparison.

The int16 subtotal arm reduced subtotal-plus-exponent scratch by
60%, from 10 to 4 MiB at M64/N256/K2048. It did not consistently
improve latency, and expanded K2048 graph replay slowed from
68–74 to 95–96 µs. It remains a memory trade-off, not the speed
configuration. Reproduce with `mxfp4_w4a4_exact_screen.py CHECKPOINT_ROOT`
under the established GPU guard. Add `--storage-screen` for the
scratch comparison. [Matrix receipt](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a4-exact.jsonl) ·
[Scratch receipt](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a4-storage.jsonl).

### Fused exact scale alignment without intermediate scratch

A matrix tile computes conservative additive exponent bounds from
the separate activation and weight scale rows. Each K32 integer WMMA
partial is aligned to the sum of their minima and added on chip.
For K≤2048, the unaligned absolute total is <2¹⁹. The fused path
therefore uses signed int32 when the full tile's alignment span is
≤12 and int64 when a cell's span is ≤44. It rejects larger spans
and invalid scale 255 per cell. These are stricter admission bounds
than the staged multiword merge. The branch does not silently swap
the result. A separate staged operation remains available.

The confirmed M64/N256/K2048 fused run took 37.8 µs versus the
same-tile staged controls at 60.7 and 59.5 µs, with no intermediate
partial or exponent tensor. At K512 the fused arm took 16.5 µs
versus 41.8 and 42.2 µs. All eligible tiles in these preferred
arms fit int32. The M16/K2048 fused arm did not beat the steady
staged result. The figures include prepared-input device execution
and shared BF16 rounding. They do not include activation quantization.

All full outputs matched both the exact control and the staged
operation. Checkpoint focal references, graph replay with invalid
width/scale and restoration, and independent width boundary
fixtures at spans 0, 12, 13, 44 and 45 passed. Run the same script
with `--fused-screen`. [Initial fused arm](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a4-fused.jsonl) ·
[Bracketing controls and arithmetic boundaries](../../benchmarks/results/20261208-mhm-005/mxfp4-w4a4-fused-confirm.jsonl).

## P21 — Selective ninth-product reconstruction

The eight-product center from P14 can use a per-output bound for
the omitted lowest-digit product. Packing records each row's
lowest-digit L1 norm and maximum magnitude. The omitted product
is bounded by the smaller crossed L1/L∞ product, in coarse units.
Add this radius to the original interval with an explicit int64
cast before shifting by eight. For undecided cells, compute the
omitted K2048 signed int8 dot in exact int32, restore the original
center and reevaluate the original certificate. Only cells still
ambiguous call full exact fallback. Compaction capacity and
fail-closed semantics remain explicit.

The GDN M1424 queue shrank from 138,432 under the constant bound
to 8,330 with the row bound, and 6,477 required full fallback.
Counterbalanced complete-operation medians were 2.203→2.142 ms
on original GDN, 2.208→2.084 ms on held-out GDN, and
1.657→1.467 ms on held-out main QKV. All four paired M1424 timings
improved on each fixture. M8 mostly regressed. These device results
include activation packing, center, certificate, compaction and
all repair work. Static weight packing is outside the timed region.

Final raw BF16 output matched across all arms for over 24 million
words spanning the three fixtures. Independent focal checks,
changed/restored graph replay, suppressed writes after capacity
overflow, and conservative-radius width passed. The radius fixture
caught an int32 narrowing error during development, before the
candidate was published. The synthetic activations and checkpoint
half packs remain surrogates for real rank inputs.

Reproduce with `bf16_sparse_center_screen.py CHECKPOINT_ROOT --family gdn`
under the GPU guard, and repeat with `--family gdn --holdout` and
`--family main --holdout`. [Original GDN](../../benchmarks/results/20261208-mhm-005/sparse-center-tight-gdn-confirm.jsonl) ·
[Held-out GDN](../../benchmarks/results/20261208-mhm-005/sparse-center-tight-gdn-holdout.jsonl) ·
[Held-out main](../../benchmarks/results/20261208-mhm-005/sparse-center-tight-main-confirm.jsonl).

### Exponent-stress and fallback-launch limits

Held-out activations scaled every fourth lane down by 9 or 18
binary exponents across alternating rows. At M1424, the candidate
sent 469,505 GDN and 353,286 main QKV outputs to full exact repair.
The extra low-product correction rarely settled an ambiguous
cell in this regime. Counterbalanced medians slowed from 7.077 to
9.232 ms for GDN and 5.249 to 6.863 ms for main QKV, despite
unchanged BF16 outputs. M8, M128 and M512 also slowed. Shape alone
cannot select the sparse center. Ordinary surrogate results remain
valid, and the nine-product route is the robust control.

An independent synthetic exact-cancellation fixture with paired
±2⁶⁰ terms returned all signed ±1 outputs at capacity 512.
At capacity 64, all 512 uncertain outputs stayed rejected and no
reconstruction writes escaped. The existing focal CPU, graph
and radius checks also passed under the exponent stress.

Increasing full fallback's grid from 512 to 4096 programs cut
the isolated stressed main repair from the 3.50–3.69 ms control
range to 3.31 ms. Complete operation landed inside the control
range, so there is insufficient evidence to select a larger
default grid. The ordinary fallback count is only 4,142 and has
little room to benefit. Explicit `--stress` and `--grid-screen`
reproduce these comparisons.
[Stress GDN](../../benchmarks/results/20261208-mhm-005/sparse-center-stress-gdn.jsonl) ·
[Stress main](../../benchmarks/results/20261208-mhm-005/sparse-center-stress-main.jsonl) ·
[Stress grid](../../benchmarks/results/20261208-mhm-005/sparse-center-grid-stress.jsonl) ·
[Ordinary grid](../../benchmarks/results/20261208-mhm-005/sparse-center-grid-natural.jsonl).

### Magnitude feature rejection and unsigned certificate fix

The row ratio of fixed-point residual L1 to coarse L1 distinguished
ordinary or amplitude-scaled synthetic activations from the chosen
lane-exponent and outlier perturbations on both half packs and both
seeds. Ordinary full repair was 0.061–0.073% of outputs. Widening a
quarter of lanes by 9 exponents raised full repair to 1.40–1.54%;
18 exponents raised it to 9.12–9.82%. One outlier lane produced
7.06–7.12% full repair. A sign-only fixture held all observed
packing magnitudes fixed and changed full repair from zero to
512/512. The statistics therefore cannot define an automatic
performance selector or a correctness criterion.

The audit found a correctness bug inherited from the original
certificate. A coarse L1 sum can exceed signed int32: K2048
times a 21-bit magnitude is strictly below 2³², but may exceed
2³¹. The metadata now stores this sum's uint32 bit pattern and
zero-extends it on load, keeping the packed layout unchanged.
Other metadata fields retain their original types. A deliberately
constructed row with coarse sum 4,278,190,080 has exact output just
above the 4088 midpoint. The former signed-radius calculation
would falsely agree on BF16 0x457f. The fixed GPU certificate
defers on both operand orientations and returns independent exact
word 0x4580 after repair. The 2³¹ boundary control also passes.

Run `bf16_repair_density_screen.py CHECKPOINT_ROOT --family gdn`
and repeat with `--family main --holdout`. This census records
device certificate outcomes without adding a selector.
[GDN census](../../benchmarks/results/20261208-mhm-005/repair-density-gdn-final.jsonl) ·
[Main census](../../benchmarks/results/20261208-mhm-005/repair-density-main-final.jsonl) ·
[Post-fix sparse replay](../../benchmarks/results/20261208-mhm-005/sparse-center-unsigned-main.jsonl).

### Prepared API performance and independent complete equivalence

Both prepared certified descriptors were exercised through their
normal entry point with checkpoint half packs and seeded synthetic
activation tensors. At M8, M128, M512 and M1424, raw output matched
the separate exact scalar GPU implementation on 22,278,144 words per
route across original GDN and held-out main QKV. Python integer
spot checks confirmed the scalar reference. Captured graphs changed
and restored one row, with no change in its unaffected peers.

| Fixture | M | Dense BF16 | Prepared nine products | Prepared sparse correction |
|---|---:|---:|---:|---:|
| Original GDN | 8 | 0.040 ms | 0.073 ms | 0.084 ms |
| Original GDN | 128 | 0.058 ms | 0.180 ms | 0.174 ms |
| Original GDN | 512 | 0.140 ms | 0.662 ms | 0.674 ms |
| Original GDN | 1424 | 0.367 ms | 2.251 ms | 2.110 ms |
| Held-out main QKV | 8 | 0.046 ms | 0.083 ms | 0.093 ms |
| Held-out main QKV | 128 | 0.069 ms | 0.151 ms | 0.140 ms |
| Held-out main QKV | 512 | 0.110 ms | 0.476 ms | 0.468 ms |
| Held-out main QKV | 1424 | 0.266 ms | 1.487 ms | 1.405 ms |

The values are medians of four counterbalanced, repeated device
timing sets. Static preparation and graph capture are outside the
timed region. The dense BF16 library path differed on 2,135 GDN
and 1,572 main QKV raw words at M1424. This comparison explains the
cost of the different numerical contract without making a model
quality or serving behavior claim. The sparse descriptor helps
at M1424 in both fixtures, while the M8 and mixed M512 results
reinforce the earlier applicability boundary.

Run `bf16_prepared_certified_screen.py CHECKPOINT_ROOT --family gdn`
and repeat with `--family main --holdout`.
[Original GDN](../../benchmarks/results/20261208-mhm-005/prepared-checkpoint-gdn.jsonl) ·
[Held-out main QKV](../../benchmarks/results/20261208-mhm-005/prepared-checkpoint-main.jsonl).

## P22 — Compact BF16 certificate center

Store the arithmetic right shift of the signed 53-bit center in
int32. A fixed shift of 22 safely fits the complete K2048 range.
For shift s > 0, recover the interval centered at the shifted
value rescaled by 2ˢ plus 2ˢ⁻¹, with radius 2ˢ⁻¹. Negative floor
rounding is covered by the same interval. Add that error to the
original certificate and use exact fallback on ambiguous outputs.
At shift zero no error is added.

The adaptive variant chooses the smallest safe shift for each
32×64 tile from its exact maximum magnitude and records one byte
per tile. Ordinary checkpoint surrogates used shifts 13–15.
Fixed compression more than tripled the M1424 GDN repair count
(6,477→19,811). Adaptive compression requested only 6,535 repairs.
Held-out main QKV counts were 4,142, 13,844 and 4,178 respectively.
All final output words matched the separate exact GPU reference,
and reconstructed signed floor words and restored graphs passed.
Extremal positive and negative K2048 centers required shift 22 and
matched the independent CPU oracle.

At M1424 the adaptive GDN complete timing was 2.203 ms vs 2.217 ms
and held-out main was 1.601 vs 1.654 ms. M512 slowed. Treat adaptive
compression primarily as a footprint trade-off. It saves 34,991,904
logical center bytes on M1424 GDN and 26,243,928 on main, net of
metadata. The comparison harness holds both buffers to permit
paired timing and does not itself realize the reduced peak allocation.
Existing prepared descriptors are unchanged.

Run `bf16_compact_center_screen.py CHECKPOINT_ROOT --family gdn`
and repeat with `--family main --holdout`. Add `--bounds-only`
for the extremal fixture. [GDN](../../benchmarks/results/20261208-mhm-005/compact-adaptive-gdn.jsonl) ·
[Main](../../benchmarks/results/20261208-mhm-005/compact-adaptive-main.jsonl) ·
[Extremal proof check](../../benchmarks/results/20261208-mhm-005/compact-center-bounds.json).

### Prepared compact workspace measured

The explicit prepared compact descriptor allocates only the int32
center and tile shift bytes. At M1424, its declared workspace
savings match the standalone formula above. Live PyTorch tensor
allocator growth including output fell from 138,545,152 to
104,208,896 bytes for GDN and from 107,153,408 to 82,851,328 bytes
for held-out main QKV. These are per-plan construction deltas on
the same process and allocator, not a device-wide peak measurement.

With four counterbalanced timing sets, complete M1424 GDN was
2.243 ms compact vs 2.242 ms staged, and main QKV was 1.680 vs
1.670 ms. Full raw-word and changed/restored graph parity passed
at M8, M128, M512 and M1424 for both fixtures. In this run the
sparse route was faster at M1424. Compact remains the explicit
workspace choice, without a speed or serving claim.

Repeat `bf16_prepared_certified_screen.py` using the same two
checkpoint fixtures. [GDN prepared receipt](../../benchmarks/results/20261208-mhm-005/prepared-compact-gdn.jsonl) ·
[Main prepared receipt](../../benchmarks/results/20261208-mhm-005/prepared-compact-main.jsonl).

## P23 — Prepared BF16 kernel attribution

ROCm 7.2.4 rocprofv3 kernel trace of eight warm dispatches per
route, after excluding preparation and the initial operation.
Traced and untraced output digests matched across all three
routes for each checkpoint pack. The sum of medians includes
only the four principal kernels; it excludes launch gaps and
the count reset. Use P21/P22 unprofiled runs for end-to-end
latency claims.

| M1424 fixture/mode | Pack | Center | Certificate | Repair |
|---|---:|---:|---:|---:|
| GDN staged | 15 µs | 1,208 µs | 398 µs | 66.8 µs |
| GDN sparse | 16 µs | 1,057 µs | 416 µs | 121 µs |
| GDN compact | 15 µs | 1,186 µs | 412 µs | 68.2 µs |
| Main QKV staged | 15 µs | 895 µs | 299 µs | 44.7 µs |
| Main QKV sparse | 16 µs | 797 µs | 316 µs | 79.2 µs |
| Main QKV compact | 15 µs | 910 µs | 315 µs | 45.0 µs |

The center accounts for 66–72% of the summed principal medians.
The trace reports center VGPR allocation of 256 in staged and
compact and 240 in sparse, with zero scratch bytes. This
supports testing register lifetime as a hypothesis and does not
establish effective occupancy or memory stalls. Ordinary
repair is too small a fraction to account for the gap to dense.

Use `bf16_prepared_trace_fixture.py CHECKPOINT_ROOT --family gdn --mode MODE`
inside the GPU guard. Repeat for main with `--family main --holdout`.
Run each once unprofiled and once through
`rocprofv3 --kernel-trace --stats --output-format csv --output-directory DIR -- ...`.
Save each command's standard output as `fixture.jsonl` in
`profile-FAMILY-MODE-plain` or `profile-FAMILY-MODE-trace`.
Use `summarize_bf16_prepared_trace.py TRACE_ROOT --family FAMILY`
to verify per-mode hashes and dispatch counts and extract medians.
[GDN trace summary](../../benchmarks/results/20261208-mhm-005/profile-gdn-summary.json) ·
[Main QKV trace summary](../../benchmarks/results/20261208-mhm-005/profile-main-summary.json).

### Register-pressure discriminators

Separate exact lower/upper radix-diagonal launches reduced
reported compiler registers from 250 to 129/212 or 192/151,
depending on where the five diagonals split. The epilogue
recombined both int64 pieces exactly. The extra launch and
second int64 center were timed. At M1424 the best split took
2.514 vs 2.228 ms on GDN and 1.737 vs 1.708 ms on held-out main.
M8 also slowed. Whole centers, final words and restored graph
outputs matched, but the split does not justify its workspace cost.

Compiler waves-per-EU hints of 2 and 4 retained the same register
counts and did not improve time in counterbalanced repeats on
either pack. A stronger 8-wave hint lowered reported registers
to 192 with 89 reported spills and substantially increased latency.
Its exact centers and final words still matched. Keep the original
compiler policy. These observations do not directly measure active
occupancy.

Run `bf16_split_diagonal_screen.py CHECKPOINT_ROOT --family gdn`
and `--family main --holdout`; add `--waves-screen` for the compiler-hint
test. [GDN split](../../benchmarks/results/20261208-mhm-005/split-center-gdn-paired.jsonl) ·
[Main split](../../benchmarks/results/20261208-mhm-005/split-center-main-paired.jsonl) ·
[GDN waves](../../benchmarks/results/20261208-mhm-005/center-waves-gdn-paired.jsonl) ·
[Main waves](../../benchmarks/results/20261208-mhm-005/center-waves-main-paired.jsonl).
