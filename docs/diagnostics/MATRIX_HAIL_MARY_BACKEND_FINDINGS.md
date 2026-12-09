# MHM-003 backend qualification findings

## Recommendation

Retain the prepared experimental BF16 API for independent validation.
Keep both exact policies as adjudicators within their explicit admitted
ranges. For any later runtime proposal, review an explicit approximate
contract and authenticated live operands before adoption. The aligned
HC K128 schedule is the first performance option for the same group-two
contract. The draft does not select a different contract by batch size.

## Verified behavior

- The prepared backend validates descriptor, shape, dtype, device,
  contiguity and workspace. Its HC K128 schedule rejects misaligned
  weights or inputs and requires N256/K8192. No hidden fallback.
- Checkpoint HC, full GDN output, packed QSA selector Q/K and shared
  expert gate were tested at M1, 2, 4, 8, 32, 128, 256, 512 and 1418,
  with additional offset cases. The two exact implementations matched
  149,504 admitted focal words. The approximate implementations
  differed from the exact reference in 306 of 170,496 focal words.
  Whole-matrix graph replay and permutation compared 208,514,048 words
  without observed differences. These counts include repeated samples.
- The exact tiled and fused contracts have different admission domains.
  Tiled recovered an exact cross-tile cancellation that fused rejected.
  Both marked nonfinite input. Tiled explicitly rejected four large-M
  full GDN allocations at the workspace cap. Approximate paths require
  finite operands and preserve their known cancellation misses.
- The candidate K128 schedule matched established grouped compensation
  across 47,873,664 checkpoint-weight words and 2,390,016 wide-exponent
  stress words. It is exposed explicitly only on aligned HC operands.
  This evidence is scoped to the tested compiler and hardware.
- The prepared API's controlled HC replay confirmed that established and
  K128 group two both differed from exact on one down-projection word
  and seven downstream words. Stock differed on 12 and 2,757, and dual
  on 13 and 3,369. The two exact plans had no differences. The downstream
  fixture uses the same BF16 SiLU and fixed M1 up projection for every
  variant. No solo/mixed or eager/graph changes were observed.

## Performance boundaries

Matched aligned M1418 API results use eager device-event medians.

| Projection | Candidate | Candidate time | Matched stock |
|---|---|---:|---:|
| HC attention | Group-two aligned K128 | 106.1 µs | 82.4 µs |
| HC attention | Established group-two | 120.1 µs | 81.3 µs |
| Full GDN | Dual WMMA | 247.3 µs | 222.2 µs |
| Packed selector Q/K | Dual WMMA | 47.3 µs | 50.3 µs |
| Full shared gate | Dual WMMA | 40.4 µs | 43.4 µs |
| HC attention | Exact fused | 21.7 ms | 80.1 µs |

The packed Q/K and shared-gate comparisons are isolated single-device
results and do not establish a serving speedup. K128 loses its benefit
on offset HC addresses and loses on the full aligned GDN descriptor.
Packing is absent from this API. The timing excludes preparation
and records explicit workspace independently from graph/runtime memory.

The MHM-003 runs used physical workstation GPU 1 only, real read-only
checkpoint weights and seeded synthetic activations. It establishes no
live generation, TP2 or production behavior. It does not implement FP8
or MXFP4. The runbook documents a design for distinguishing their encoding
and scale semantics before any future qualification.


## Independent authenticated operands

AI Deploy Builder evaluated the pinned MHM-002 primitives (!104 at
`50ac64f6bfa3a44cf76b5c15ef418199b7ebf3cd`) in an independent,
authorized experiment. This is external evidence for those arithmetic
primitives, with no execution of the MHM-003 prepared API or the new
K128 schedule. It does not qualify a live substitution.

- On the authenticated layer-11 QSA span of 1,424 rows, the two rank-local
  outputs per mode reproduced one hash across three peer arms.
  Two-stream had 139 Q and 47 K direct-reference differences per cell.
  Group two had 48 Q and 12 K. Isolated span medians were 75–78 µs and
  81–84 µs, respectively. The frozen verifier was preserved during
  observation. [QSA receipt](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/174fd2bdaf8fffd9c7fa3784f1756355275515c6/benchmarks/results/20261207-ie-025/a02-mhm-live-qsa.json)
- On one authentic GDN focal per rank, both contracts matched all
  independently integer-adjudicated words, including two known stock
  discrepancies. The collective comparison was a reconstruction.
  On paired HC-up, both contracts preserved tested placement behavior
  but changed 21 words from the stable existing experimental gate.
  On the authenticated shared-expert 32-row panel, group two differed
  at one word per rank. [GDN, HC-up and shared-expert receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/174fd2bdaf8fffd9c7fa3784f1756355275515c6/benchmarks/results/20261207-ie-025/README.md#ie-025-a02-live-mhm-qualification)

These findings strengthen the case for separately reviewing group two
on the QSA witness. The reference differences and the HC-up evidence
argue against treating either approximate contract as a drop-in change.

[Reproduction and extension design](MATRIX_HAIL_MARY_EXPERIMENTAL_BACKEND.md) ·
[Performance catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md) ·
[Sanitized qualification evidence](../../benchmarks/results/20261207-mhm-003/backend-qualification.json) ·
[Draft MR !105](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/105)
