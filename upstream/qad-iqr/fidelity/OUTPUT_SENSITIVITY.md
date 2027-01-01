# Output-sensitive V4 research and fallback

This experiment starts from the deployed recipe family’s pinned text files
and the opt-in tooling from !153. The original file remains untouched.
No runtime or format change is needed.

## Estimate direction, then measure

Use one 512-token prefix from each of 16 equal index strata of the
128-record calibration corpus (offset 3, stride 8). This doubles the
document count at the previous token budget. These are index strata,
not guaranteed task classes. Run the original decoded INT4 teacher and
the incumbent with separate activation histories. Store each incumbent
layer input on the host. At every eighth position compute full vocabulary
forward KL with the shared output head. Backpropagate through the final
normalization and the 52 incumbent blocks one at a time with frozen
weights. For each encoded alternative, score the inner product of the
output gradient and the reduction in residual activations at that site.
This is a first-order estimate. It omits curvature and simultaneous-swap
interactions. It does not estimate the trained model's Hessian.

The gradient variant averages the 16 sequence sums. Robust subtracts
one sample standard error. Solve the exact aligned-byte problem for
each independently. Compare both in one process against the incumbent
per development panel. Maximize the smaller relative reduction across
screen and confirm and retain the incumbent when it is nonpositive.
Freeze this selection before opening final data.

## Replay

Use the isolated mounts and pinned runtime from ALLOCATION.md. Copy
this directory to gen3. Run one tier per guarded GPU, serializing
assembly where the CPU container name is shared. Use empty output paths.
The inputs include the corresponding historical layer prices and donors.

~~~sh
export PYTHONPATH=gen3:source
t=IQ2R
python gen3/sensitivity.py "$t"
for p in gradient robust; do python -m pricing.tiers "$t" "$p"; done
for panel in screen confirm; do
  python gen3/scan.py "$panel" control gradient robust --tier "$t" --policy group --fast
done
p=$(python -m pricing.fallback "$t")
if test "$p" != original; then
  for panel in fresh heldout; do
    python gen3/scan.py "$panel" control trial --tier "$t" --policy "$p" --fast
  done
  python gen3/distribution.py fresh "evaluation/transfer-$p/$t/fresh" trial
fi
~~~

## Research selection policy

The recommendation helper returns the incumbent digest on missing or
adverse evidence. Require paired, independent, compatible, equal-budget
comparisons, mean improvements on every panel and positive lower bounds
on both final document intervals. Allow at most 2% p99 drift, no extra
high-margin flips, and at most 0.2% perplexity drift on final panels.
Require no lost tasks in at least 35 tests per mode and at least three
pairs per workload with median speed ratio at least 0.97 in both target
and adaptive modes. These are research thresholds, not production policy.
No candidate is uploaded or promoted by the helper.
