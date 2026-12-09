# MHM-002 invariant BF16 prefill research

This work continues the pinned MHM-001 exact reference under a separate
research branch. The production inference path is outside this draft.

## Arithmetic contracts

The exact prototype accumulates decoded BF16 products into signed integer
limbs and rounds once to nearest-even BF16. Inputs beyond its admitted
exponent span or nonfinite inputs reject. The approximate WMMA candidates
use FP32 accumulation with a fixed K traversal independent of M. Linear
goes in increasing K order, dual sums two contiguous K halves, Neumaier
compensates between 64-wide K tiles, and grouped variants compensate
between fixed runs of two, four or eight tiles. Grouped compensation cannot
recover terms lost inside one group. Each descriptor and accumulation rule
is a separate contract.

## Reproduction

Use the same isolated gfx1201 environment and explicit physical UUID mask
described in the BF16 GEMM runbook. For every script, prepend the repository
path in `PYTHONPATH=benchmarks/conformance/src` and use the read-only
checkpoint directory as the final argument.

- `python benchmarks/conformance/native/bf16_fused_exact_prefill.py CHECKPOINT_ROOT`
  screens exact single-launch accumulation and reports explicit scratch
  bytes against the wide two-stage baseline.
- `python benchmarks/conformance/native/bf16_integer_plane_census.py CHECKPOINT_ROOT`
  is a CPU-only census of radix-128 product-plane counts, with no claim
  that those counts predict actual kernel time.
- `python benchmarks/conformance/native/bf16_dual_wmma_prefill.py CHECKPOINT_ROOT --grouped`
  tests fixed residual compensation on a new synthetic focal seed.
- `python benchmarks/conformance/native/bf16_approx_hc_propagation.py CHECKPOINT_ROOT`
  compares selected HC down projections against the exact oracle, then
  propagates them through the same BF16 SiLU and M1 up projection. Using
  one common downstream shape isolates effects from the down projection.

The stock oracle comparison uses exact focal dot products, so a
stock difference is evidence of rounding behavior and is not by itself a
serving defect. Device-event timing excludes allocations and graph capture.
The checkpoints supply real weights and the measurements use synthetic
rows. They do not reproduce live normalization or token generation.

Full unrolling of the grouped inner loop exceeded the compiler's
64 KiB shared-memory limit on the measured device. The maintained
launch uses one pipeline stage and suppresses inner unrolling. Changing
either setting calls for a new fidelity and timings receipt.

## Held-out descriptor and address checks

Run `python benchmarks/conformance/native/bf16_wmma_prefill_qualification.py
CHECKPOINT_ROOT --scope small` for both HC down projections, selector K
and the full shared expert gate. Run `--scope wide` for full GDN output
and packed QSA selector Q/K. The offset run checks M1, 2, 4, 8, 32, 128,
256, 512 and 1418. It compares candidate placement against the same
candidate at M1, compares focal words to the exact adjudicator, and
compares full matrices after reversing a seeded permutation and four
restored-input graph replays. Add `--aligned` to repeat M512 and M1418
with aligned inputs and weights.

The timing records five sorted device-event samples, each averaging
30 calls after eight warmups. Each mode gets the same seeded peers and
matched stock shape, storage layout and replay mode. Workspace reports
the candidate's explicit kernel buffers. Device timestamps capture
neither end-to-end serving throughput nor independent workstation runs.
