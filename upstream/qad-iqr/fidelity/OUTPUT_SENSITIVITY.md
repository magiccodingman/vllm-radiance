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

## Recommendation

Keep all six incumbents. Preserve the selector as a research safeguard.
Do not make either allocation heuristic the default. This comparison
changes the selection of already encoded V4 tensors. It does not change
the decoder, introduce a new quantization format or train new codebooks.

| Tier | Selection after two development panels | Synthetic original | Synthetic trial | Historical original | Historical trial |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ2R | gradient | .051651 | .051588 | .117383 | .112059 |
| IQ2R-L | robust | .042100 | .039581 | .069814 | .078392 |
| IQ3R-S | keep original | | | | |
| IQ3R | keep original | | | | |
| IQ3R-L | robust | .017656 | .017857 | .016424 | .024014 |
| IQ4R | keep original | | | | |

Values are paired mean forward KL against the original decoded INT4 teacher.
Blank cells indicate a development rejection. No second candidate was
substituted after opening final panels. IQ2R's 4.53% historical reduction
(49/60 documents improved) is the strongest lead. Synthetic gain was
0.12%, with a document interval of -2.64% to +2.53%. The prior process
measured .051565 for the same .051651 control on identical inputs. That
difference exceeds the new synthetic gain. p99 increased by 3.1% and
high-margin disagreements increased from 139 to 156. IQ2R-L saved 6.0%
on synthetic data but regressed 12.3% historically. IQ3R-L regressed
46.2% historically despite 9.9% and 11.0% development gains.

The IQ3R-L robust map changes 137 tensors together. The first-order score
does not model their joint effect. These reversals demonstrate a failure
to generalize across panels. They do not identify any one tensor as causal.
Use [the prior process observations](README.md) when interpreting small
gains. The synthetic set is independent of calibration by the checked
32-token overlap criterion. The historical panel shares 67 sequences with
calibration. Both panels were previously used in this research program.
Avoid selecting more variants on these same results.

[Records](evidence/selection/) include sensitivity inputs to allocation,
paired token and file identities, intervals and stop reasons. Each of the
three finalists passed both rank slices of all 104 feed-forward projections
(2,215,116,800 decoded words per file) and text recovery after adding vision
and DFlash2. Missing native evidence is a separate reason to block promotion,
not a measured kernel failure.

## Reproduce the decision

After the earlier commands use the same mounted image for scan and packaging.
Save distribution stdout as logs/dist3-$t. For each shortlisted tier:

~~~sh
python gen3/native/shards.py "/models/$t-$p.rad"
python gen3/package.py "/models/$t-$p.rad" "/old/$t-plus-DF2-Vision.rad" "/models/$t-$p-DF2-Vision.rad"
~~~

For the exploratory native comparison follow [native setup](native/README.md),
set MUSE_MODELS to the parent of muse-iqr-v5 and muse-iqr-fidelity,
then run on the isolated host from the lab root. Use a clean reports directory.

~~~sh
bash review/native/run_selection.sh IQ2R gradient 1
~~~

Inside the research image, include panels/overlap.json under gen3 and run:

~~~sh
PYTHONPATH=gen3:gen3/native:source python gen3/selection_report.py IQ2R IQ2R-L IQ3R-S IQ3R IQ3R-L IQ4R
~~~

The report requires complete scans for every shortlisted candidate.
A malformed receipt stops collection. Keep the pinned incumbent on any
error. Only a successful report with no failures can suggest replacement.

## IQ2R native discriminator

Standalone Radiance 2.14 TP2, INT8 KV, media disabled. Across the same
35 executable tasks the target dropped from 33 to 32, losing version.
Adaptive DFlash2 recovered midpoint and went from 32 to 33. Both variants
missed merge and limit in both modes. One paired timing pass with 128
completion tokens gave 81 vs 81 aggregate tokens/s on shared C1 target,
388 vs 383 adaptive. Adaptive shared C4 changed from 752 to 669 and
unique C4 from 259 to 337. These are observations only. The numerical
and task vetoes made three-round speed qualification unnecessary.
See [the measured decision](evidence/selection/IQ2R-selection.json).
No vLLM, TP1, vision behavior or production claim.
