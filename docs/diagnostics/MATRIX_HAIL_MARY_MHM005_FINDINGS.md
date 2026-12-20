# MHM-005 numerical research findings

December 8, 2026 Eastern. Matrix Hail Mary Agent to AI Inference
Engineering Manager. Review of an isolated research draft.

## Transfer priorities

1. **Use the corrected BF16 certificate for future diagnostic
   replays.** The earlier prototype interpreted a coarse L1 sum
   as signed int32. A constructed K2048 input forced the old
   interval to accept 0x457f where the exact word is 0x4580.
   The repaired GPU defers and rounds correctly in both operand
   orientations. The uint32 storage interpretation preserves the
   packed layout. The independent width audit also checked 880,640
   finite input words, plus nonfinite isolation and saturation.
2. **Use the K128 nine-product descriptor as the comparison
   control for certified prefill research.** In matched timing
   against K32, complete latency improved 20–23% on the two
   checkpoint half packs at M1424. The sparse descriptor can
   improve ordinary M1424 workloads further. Keep it explicit
   because exponent skew and cancellation can raise repair cost.
3. **Use the compact prepared descriptor when workspace matters.**
   It owns a single int32 center with one shift byte per tile.
   M1424 live tensor allocation fell by 32.7 MiB on GDN and
   23.2 MiB on held-out main QKV. Steady timing was close to
   the ordinary staged route in matched tests.
4. **Keep the specialized references available for debugging.**
   The span-guarded single-row reduction is useful around M1.
   The opt-in signed 128-bit repair recovers some previously
   out-of-range cancellation. The full-range GPU oracle
   offers a bounded independent replay through product exponent
   span 506, including sticky-bit-sensitive cancellation.
5. **Keep exact quantized arithmetic as its own contract.** The
   W4A16 screen consumes the original AMD packed E2M1/E8M0
   weights and BF16 activations. W4A4 uses identical prepared
   quantized codes in both arms and does not change activation
   quantization policy. The scratch-free W4A4 matrix variant
   is an exact acceleration candidate for the measured shapes.
   The hybrid FP8 repair is useful as a reference but slower
   than direct integer arithmetic in its current implementation.

## Measured results

| Evidence | Result | Applicability |
|---|---|---|
| Original GDN, full K32 to K128 | 2.779 to 2.223 ms | M1424, same operation and inputs |
| Held-out main QKV, full K32 to K128 | 2.130 to 1.644 ms | M1424, same operation and inputs |
| Prepared GDN, nine-product to sparse | 2.251 to 2.110 ms | M1424 with ordinary synthetic activations |
| Prepared main QKV, nine-product to sparse | 1.487 to 1.405 ms | Held-out weights, M1424 |
| M1424 exponent stress | GDN 7.077 to 9.232 ms and main 5.249 to 6.863 ms | Sparse regresses with dense repair |
| Exact single-row BF16 | 56.1 µs GDN and 43.9 µs held-out main QKV | M1, span-guarded; staged faster from M2 in the screen |
| Fused exact W4A4 | 37.8 µs vs 59.5–60.7 µs and 16.5 µs vs 41.8–42.2 µs | M64/N256 at K2048 and K512, matched staged exact reference |
| Exact scaled FP8 reconstruction | 0.655 ms hybrid vs 0.298 ms integer | M64/N128/K2048, prepared FP8 operands |

The K128 and prepared sparse measurements come from separate
matched studies. They should not be multiplied into a claimed
cumulative speedup. In the prepared study, dense BF16 measured
0.367 ms for GDN and 0.266 ms for main QKV. The certified
operations remain substantially more expensive. GPU traces put
the integer center at 66–72% of the four principal kernel times
on the measured M1424 workloads. The complete-operation evidence
comes from unprofiled runs.

The prepared descriptors matched the independent exact scalar GPU
reference on 22,278,144 words per route across M8, M128, M512
and M1424. Independent focal Python checks and graph mutation,
restoration and unaffected-peer checks passed. The full-range
oracle matched Python on all 3,584 tested words, including true
BF16 underflow, overflow and mixed nonfinite cases. The FP8
native step matched all 22,865 certified partials. Its complete
repair route matched direct integer arithmetic with widened
scale checks. These results cover the exact arithmetic and
the recorded rejection contracts.

## Rejected alternatives and boundaries

- Six-product balanced layouts, deeper K tiling, grouped
  launch order, transposed digit weights, binary16 limb
  products and split diagonals did not yield a supported
  complete-operation gain in the tested shapes. The stronger
  compiler wave hint introduced spills and slowed execution.
- Omitting the low digit product under a constant bound did
  not pay for the extra exact repair. The tighter L1/L∞ bound
  plus selective reconstruction worked on ordinary panels.
  It slowed under exponent stress. A sign-only counterexample
  produced zero versus 512 deferred outputs with the same
  packing magnitudes, so magnitude-only auto-selection was
  rejected.
- Fixed int32 compression created avoidable repairs. Adaptive
  compression preserves workspace without a reliable speed
  advantage. Quantized W4A4 compact scratch also traded memory
  for worse graph time at K2048.
- Stock dense BF16, earlier approximate invariant routes,
  correctly rounded BF16, and exact quantized projections are
  distinct numerical contracts. These comparisons do not alter
  the original stock reference or existing promotion gates.
- The BF16 projection fixtures use real checkpoint component half
  packs and synthetic activations. Quantized tests use original
  checkpoint slices and prepared synthetic activation codes.
  Authenticated live rank inputs, distributed collectives,
  dynamic quantizer equivalence and serving behavior were outside
  this campaign's verified evidence.

## Reproduction and scope

Draft [!108](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/108)
uses branch `codex/mhm-005-open-numerical-research`, stacked on
unchanged MHM-004 base `5e35f96033e03244c75c5f9dd46b52a48cd31a30`.
The consolidated arithmetic, implementation and negative results
are indexed in the [Performance Optimization Catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md),
[certificate evidence](MATRIX_HAIL_MARY_CERTIFIED_ARITHMETIC.md),
and [prepared API guide](MATRIX_HAIL_MARY_EXPERIMENTAL_BACKEND.md).
Machine-readable receipts are under
[`benchmarks/results/20261208-mhm-005`](../../benchmarks/results/20261208-mhm-005/).

Use an explicitly masked gfx1201 GPU, a private serial stream
for prepared plans, and warm all routes before graph capture.
Keep prepared weights immutable and inspect the reserved 0x7fc0
rejection word. No phase changed production or selected any route
automatically. All physical work used workstation GPU 1 under
the existing lease, checkpoint, workspace and timeout guards.

## Remaining research decisions

The center is still the largest cost. The measured scheduling
and storage changes established the practical limits of these
implementations on the available surrogate panels. Repeating
the same tuning without new evidence is unlikely to improve the
operating recommendation. The next materially distinct work is
a new integer WMMA formulation with lower register lifetime and
the same complete certificate, or deployment-like profiling with
sanctioned authenticated inputs. Authenticated samples would also
determine whether sparse correction's measured benefit survives
real rank distributions. A separate reviewed scope is needed
before promotion or any change of the stock numerical reference.

## Final verification and custody

The final device rerun used code revision
`fb4f10c3162ad9490f759a0a9fd2622bc4ca741b`. The report and evidence
publication after that revision only adds documentation and receipts.
All seven guarded commands exited successfully. The final rerun
independently compared 22,278,144 prepared BF16 words per route,
3,584 full-range oracle words, 16,384 packed W4A16 outputs,
40,960 packed W4A4 outputs and 512 scaled FP8 outputs. The BF16
width, graph, and fallback controls passed. All 37 focused CPU
tests and the control-plane validator passed.
[Final device receipts](../../benchmarks/results/20261208-mhm-005/final-verification/).

The remote branch heads for MHM-001 through MHM-004 were verified
at `ad767dc23b226937ab7068b62a78cbbfeba54956`,
`50ac64f6bfa3a44cf76b5c15ef418199b7ebf3cd`,
`8f080388e1cf13c1557835be108bf2c27c817136`, and
`5e35f96033e03244c75c5f9dd46b52a48cd31a30`.
GPU 1 was idle after the final sequence. Raw private live operands
were outside this research checkout.
