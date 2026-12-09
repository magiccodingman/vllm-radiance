# MHM-002 research findings

## Decision

Keep the two-stream and group-two WMMA kernels as distinct approximate
research candidates. Their sampled outputs were invariant across batch
geometries. Both have known disagreements with the exact BF16 contract.
Neither is ready for runtime dispatch. Preserve the exact BF16 path as
an adjudicator and retain the fused exact kernel as a separate narrow
decode lead. Exact prefill remains far from stock throughput.

## Prefill measurements

Aligned M1418, same-run stock comparison, eager device-event medians in
microseconds. See the machine-readable receipt for graph, offset-address,
and all batch-size results.

| Checkpoint projection | K × N | Two streams | Matched stock | Group two | Matched stock |
|---|---:|---:|---:|---:|---:|
| HC attention down | 8192 × 256 | 89.5 | 73.0 | 115.0 | 74.2 |
| HC MLP down | 8192 × 256 | 91.3 | 72.4 | 115.4 | 75.9 |
| GDN full output | 4096 × 2048 | 251.7 | 226.2 | 298.1 | 226.3 |
| QSA selector packed Q/K | 2048 × 640 | 45.1 | 46.2 | 55.9 | 43.6 |
| QSA selector K slice | 2048 × 128 | 18.1 | 16.8 | 24.4 | 16.5 |
| Shared expert full gate | 2048 × 512 | 38.5 | 36.6 | 46.3 | 36.7 |

The packed Q/K result is near stock on this aligned run. With offset
addresses, the same two-stream path took 71.8 vs 60.2 µs. Workload shape
and storage alignment affect performance. Close timings are provisional
and isolated from serving. No explicit global partial buffers are used
by either WMMA candidate.

## Correctness evidence and limits

The final checkpoint-weight panel compared 253,440 focal words with
the independent exact CPU dot across both candidates, the nine requested
M geometries and aligned large-M repeats. There were no observed changes
under batch placement, full-matrix permutation or four restored-input
graph replays. The full-matrix permutation and replay checks compared
494,323,200 words, including repeated output words.

Two streams differed from the exact reference in 132 focal comparisons,
group two in 33, and each candidate's matched stock path in 133. These
are counts over repeated focal comparisons, not distinct underlying
defects. Both approximate kernels have reproducible cancellation misses.
Group two was materially more faithful in the controlled HC subgraph,
with 7 downstream words differing from exact vs 2,757 for stock and
3,369 for two streams. Those counts describe synthetic inputs and a fixed
SiLU/up projection, without live token-quality implications.

## Exact routes

The fused exact route kept the independent oracle results while removing
443 MiB of explicit partial storage at HC M1418. It took 22.40 ms versus
23.15 ms for the tiled exact reference and 91.6 µs stock. Its directly
tested whole-dot exponent span is at most 63. Wide cancellation within
that bound is recovered, with explicit rejection above it or for nonfinite
inputs. Zero explicit partial buffers does not imply zero register or
runtime workspace. The signed radix-128 census found approximately
9.5–12.6 plane products per uniform output cohort before packing and
merging, so a direct Cartesian radix expansion has a substantial cost.
The census does not rule out all possible exact matrix-core algorithms.

## Review boundary

The work used real read-only checkpoint weights and synthetic activations
under the workstation GPU 1 lease. It did not obtain authenticated
live rank-local inputs or measure generation, TP2, or serving throughput.
A runtime proposal needs an explicit numerical contract, authenticated
operands, downstream qualification under that contract and separate
authorization. Use one declared contract across shapes. Retain the measured
decode, layout and compensation leads in the performance catalog.

[Reproduction](MATRIX_HAIL_MARY_PREFILL_RESEARCH.md) ·
[Performance catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md) ·
[Sanitized qualification](../../benchmarks/results/20261207-mhm-002/qualification.json) ·
[Draft MR !104](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/104)
