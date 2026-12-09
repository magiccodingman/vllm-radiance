# MHM-004 certified BF16 findings

## Review disposition

Keep the staged integer certificate as an exact experimental backend
for guarded diagnostics. It substantially reduces the isolated cost
relative to the local scalar exact implementation. Stock remains much
faster. Preserve the original stock histories and strict direct-rounding
reference. The faster group-two path remains an approximate speed and
invariance control with known live-reference disagreements.

The implementation uses a full integer certificate from raw BF16 bits,
bounded sparse exact fallback and one BF16 round to nearest, ties to even.
The staged path and fused variant use the same output and rejection
semantics. Out-of-capacity and unsupported fallback ranges leave an
explicit rejection word. This policy applies independently of batch size.
No stock values are substituted.

## Matched cost at M1424

Eager device-event medians for the checkpoint-component surrogates.
Weight preparation is outside these repeated operation times.

| Surrogate pack | Staged certified | Matched stock | Group two | Local scalar exact |
|---|---:|---:|---:|---:|
| GDN QKVZ N6144 | 2.381 ms | 0.335 ms | 0.412 ms | 92.919 ms |
| Main QKV N4608 | 1.785 ms | 0.259 ms | 0.389 ms | 69.768 ms |

The complete operation includes activation packing, center formation,
certification, compaction, exact fallback and final BF16 rounding.
Explicit prepared allocations were about 130 MiB for GDN and 100 MiB for
main QKV. Captured graph device-event times were 2.606 and 1.874 ms.
GDN deferred 7,167 cells and main QKV 4,079, with zero unresolved
outputs in these runs. These are isolated timings on workstation GPU 1.
The independently measured ai-deploy packed operations used different
inputs and an exact implementation with different costs.

Persistent sparse fallback reduced GDN fallback cost from 0.459 to
0.091 ms by launching a bounded 512-program grid. The integer center
is now the largest measured cost. Reducing nominal integer dot count
from nine to six made runtime worse. Fusing interval evaluation into
the center removed 69,992,448 bytes of explicit GDN scratch, but raised
complete M1424 latency from 2.408 to 3.978 ms in the same run.
The fused output was bit-identical to staged on all 8,749,056 words.
Keep fused epilogue as a memory/latency trade-off in the catalog.

## Numerical qualification

- The two initial staged M1424 runs matched the prior exact scalar
  implementation on 15,310,848 output words. Independent Python
  integer checks covered 128 sampled words over the six initial
  batch sizes. Native full row reversal and changed/restored
  graph replay passed.
- Held-out layer-5 GDN and alternate main-QKV component halves used M1,
  2, 4, 8, 32, 128, 256, 512 and 1424. Both M1424 matrices again matched
  the prior exact implementation, adding 15,310,848 raw-word comparisons.
  The independent oracle added 200 focal checks. At M128 the offset
  check compared 1,376,256 raw words across both families. Changing the
  peers kept each tested focal row identical.
- With a 6.25% fallback capacity, the held-out M1 GDN row requested
  441 out of 6,144 slots, exceeding its 384-slot budget. The rejected
  output was preserved. A separate explicit 12.5% capacity run completed
  the held-outs without unresolved outputs. This demonstrates concentrated
  fallback in small batches. The higher capacity is a research setting,
  with no assumption of universal admission.
- Adversarial controls check midpoint ties, signed subnormal/underflow,
  cancellation, nonfinite input, unsupported wide fallback, and
  capacity overflow. Nonfinite and unresolved cells reject. The
  independently checked CPU intervals also exercise overflow rounding.
- The fixtures use real checkpoint components assembled into surrogate
  packed shapes and seeded synthetic activations. Only sanitized
  authenticated IE-026 evidence was available to this workstation.
  No genuine deployed rank operand, actual collective, whole-model
  graph or serving outcome was qualified here.

## Next review boundary

The staged result is a useful faster exact adjudicator at the tested
shapes, at roughly seven times matched stock cost. Replacing production
or the frozen promotion gates would require independent approval and
fresh live evidence against the declared input, output and rejection
contract. Authenticated operator replay can independently compare exact
digest, bounded fallback counts and downstream behavior if authorized.
A near-stock runtime would need a materially cheaper certified center
or a separate, explicitly accepted numerical contract.

[Reproduction and proof](MATRIX_HAIL_MARY_CERTIFIED_ARITHMETIC.md) ·
[Performance catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md) ·
[Draft !107](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/107)
