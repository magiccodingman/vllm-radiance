# Two-site checkpoint-backed HyperConnection projection replay

RAD-DOT-HCFAMILY-010 used one sequential guarded ai-deploy lease from
!86 at 8d02a1a8b0b6398dcda9696319f71ea8a2b0c132. The predefined matrix
contained layer 3 MLP and layer 4 attention, both already demonstrated
on the exact Timestamp witness. No additional sites or shapes were run.
The original layer-3 oracle, probe-off arms, no-op and full prior causal
assessment remained exact. The layer-4 replay was passive.

The checkpoint inventory found 40 attention and 40 MLP sites with BF16
down and injection weights of 256×8192 and 4×8192. Both measured sites
loaded a merged padded BF16 weight of 272×8192, stride (8192, 1), with
the two populated slices matching their checkpoint bytes. Both sites
used the regular HyperConnection route and UnquantizedLinearMethod;
the exact ROCm kernels remain unobserved.

The replay reproduced the native outputs, preserving the actual mixed
peer rows and strides. The isolated normalized row matched the frozen
digest, and the focal row from mixed reproduced the exact solo result
when replayed at M=1. Numbers below held on both ranks.

| Site | Changed BF16 values at M=1418 versus M=1 | Stock solo versus rounded FP64 | Stock mixed versus rounded FP64 |
| --- | --- | --- | --- |
| Layer 3 MLP | 2/256 | 256/256 | 254/256 |
| Layer 4 attention | 1/256 | 256/256 | 255/256 |

The previous causal assessment retained both injection and residual
digests. This replay additionally checked layer-4 merged projection
injection directly at both shapes against the live native output.
The strict full-logit result remains 2/6 against solo.

Select a shared descriptor-scoped research design that computes only
the low-rank output with batch-stable accumulation matching the stock
single-row result, preserving the stock residual and injection. Use the
rounded FP64 output as an independently checked reference for these sites,
then require exact per-site stock solo parity across additional inputs
before assuming the reference generalizes. The existing batch-invariant
linear was already rejected at layer 3 because it reproduced mixed
rounding. A serving loop over one-row projections has no demonstrated
cost case and is not selected. A descriptor match alone does not
qualify the remaining 78 sites. No repair or broader tests ran here.

The exact run leaf is qwen4-phase2-9hTy70hW/rad-dot-hcfamily-010-YhVI0VP8.
The committed receipt carries operands and output fingerprints, strides,
dispatch, and rounded-reference comparison. Reanalysis uses
assess_family.py with the conformance source on PYTHONPATH and the run,
Timestamp factorial, ORACLE-008 and HC4-009 full assessments.
CPU suite passed 262/262 and control-plane validation passed.

The lease exited 0, lock released and memory watchdog clear. The original
experimental endpoint returned HTTP 200 and passed chat, reasoning, and
tool checks. Smoke receipt SHA-256
16d7de51feadfa212722a0419c210c9b2a9b96d5d05acc009d948cf36931ce27.
