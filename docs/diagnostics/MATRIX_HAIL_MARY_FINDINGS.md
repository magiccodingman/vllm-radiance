# MHM-001 research findings

## Recommendation

Retain the two-limb BF16 path as a bounded gfx1201 numerical reference.
The narrow HyperConnection M1 result is worth an explicitly scoped
integration study once authenticated live rank-local operands are available.
For prefill, retain the wider compensated WMMA experiments under their
separate approximate arithmetic contract. The integer route preserves
exactness at tested prefill geometries but has prohibitive overhead. The complete
exact HC M1418 path took about 23.1 ms versus 82 µs stock and used
443 MiB of explicit partial storage.
Do not switch between those arithmetic contracts based on batch size.

The exact contract starts from finite contiguous BF16 operands, forms the
mathematical dot product from signed significands and product exponents,
and rounds once to BF16 nearest with ties to even. Exact zero is positive,
and underflow and overflow preserve sign. Subnormal operands are decoded
as integers. NaN, infinity, a product exponent span beyond the admitted
tile limit, or a final range outside signed 128-bit headroom rejects.
No stock, CPU, or approximate fallback is wired into serving.

## Verified scope

- Physical GPU at PCI 0000:18:00.0 only, Radeon AI PRO R9700 gfx1201.
  Checkout and experiment outputs lived in the independent Matrix Hail
  Mary workspace. The AMD Quark weights were read-only. No release,
  production deployment, or shared-agent environment change occurred.
- Exact device decode matched 116,736 independently checked checkpoint
  weight/focal activation output words across ten slices at M1/2/4/8/32.
  Weight regions included both HC families, GDN, attention Q/K, selector
  Q/K and the shared expert gate. The fixture varied row placement,
  storage offset, peer values and execution mode.
- The complete two-limb route recovered the HC MLP witness rejected by
  both K128 and K64 signed-int64 tile admission. Integer partials beyond
  the older range are explicitly represented, rather than silently
  coerced into float. Wide cancellation, rejected ranges, nonfinite
  inputs, BF16 ties, subnormal outputs, signed underflow and overflow have
  targeted controls. The randomized device-merge verification spans
  1–256 partials in wide mode.
- A separate HC repeatability run compared 288,768 full small-M and
  131,072 focal prefill output words. Whole-row reversal, shuffle and
  rotation were inverted before comparison. The graph also replayed the
  restored original inputs eight times. All comparisons matched the exact
  oracle, including the M128 and M1418 focal controls.
- A fixed BF16 SiLU/up-projection subgraph amplified 23 stock-versus-exact
  low-rank word differences into 1,703 downstream word differences.
  Maximum absolute downstream delta was 0.25, with maximum per-row RMS
  near 0.0114. Stock solo and mixed agreed on this particular fixture.
  The earlier held-out panel preserves their geometry-dependent conflicts.
  No live continuation or token-choice conclusion follows.
- The focal activations were synthetic. No authenticated live rank-local
  payload was available to this workstation experiment. The authenticated
  frame format and preflight workflow documented by Radiance are the
  follow-up path. This study does not qualify TP2, live generation,
  compiled model dispatch, or a production fallback.

## Performance and negative results

| Strategy | Measured result | Disposition |
|---|---|---|
| Fixed split-K BF16/FP32 | K8192/N256 M1 25.1 vs 34.6 µs stock | Keep narrow decode research; large-M regression |
| Broadcast-weight BMM | 86.2 vs 72.2 µs stock at HC M1418 | Reject as general invariant; 34 held-out word differences across geometry |
| Wide compensated WMMA | 134.8 vs 74.6 µs stock at HC M1418 | Keep as approximate research; within-tile cancellation loses the unit term |
| Conditional rounding fallback | 10,202 of 10,240 cells ambiguous under the conservative absolute-dot bound | Reject as sparse selector |
| Two-limb exact device decode | HC M1 28.0 vs 35.0 µs eager, 28.6 vs 41.1 µs graph | Keep as bounded diagnostic and narrow M1 candidate |

Each performance pair compares matched work within a run. Stored samples,
source hashes, and model slice fingerprints support reruns. The catalog
records other dimensions and row counts, workspace costs, negative
controls and caveats. These measurements are not serving TPS.

## Review handoff

- Preserve the existing runtime contract and tests for normal Radiance.
  Treat this draft as independently reviewable research.
- For any HC M1 integration proposal, first authenticate live operands
  and exact runtime projection identity, declare a rejection/fallback
  behavior, and test paired stock and experimental dispatch with model
  graph replay and full downstream verification. A faster isolated
  operation is insufficient to predict complete-model latency.
- Fixed split-K, compensated WMMA and batched library experiments remain
  reproducible without replacing this exact reference contract.

[Sanitized qualification receipt](../../benchmarks/results/20261207-mhm-001/qualification.json) ·
[Runbook](MATRIX_HAIL_MARY_BF16_GEMM.md) ·
[Performance catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md) ·
[Draft MR !103](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/103)
