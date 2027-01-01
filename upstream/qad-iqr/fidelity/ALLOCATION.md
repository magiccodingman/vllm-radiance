# Muse allocation follow-up

This research builds on !152. Keep the original weights if a proposed
map loses, fails to generalize or lacks application and timing evidence.
No serving defaults change. Preserve earlier results in separate paths.

Use the same lab mounts and eight calibration rows as the original
[block pricing experiment](README.md). Copy the research directory to
gen2 and set PYTHONPATH=gen2:source inside the lab. Keep the IQ2R and
IQ4R baseline and block manifests from !152 available. For each tier:

~~~sh
t=IQ2R
python gen2/layer_prices.py --tier "$t" --fast --downstream
for p in protectq tail delayed joint relative guarded; do
  python -m pricing.tiers "$t" "$p"
done
for group in 'block protectq delayed joint' 'tail relative guarded'; do
  python gen2/scan.py screen control $group --tier "$t" --policy group --fast
done
python -m pricing.tiers "$t" refined
~~~

Protectq prevents query downgrades. Tail averages the mean gain with
the mean of the two worst calibration gains. Measure the original map's
joint gain and sum of individual gains at the changed layer, then after
up to two subsequent teacher layers. Delayed uses that last observation.
Joint distributes a negative interaction equally among participating
matrices. Relative divides each row's delayed gain by its original
block error. Guarded also prevents downgrades in layers 0 through 5.

Refined fits a regularized linear estimate to paired relative KL gains
from the two named screen groups, once per distinct file hash. It
penalizes each swap by half the median absolute coefficient and applies
the same exact aligned-byte solver. This underdetermined fit generates
proposals only. It cannot establish individual causal effects.
Keep confirm and final data out of this fit. If the solver keeps the
original, omit the corresponding challenger from subsequent runs.

## Restricted exchanges

Cap demotions at the two least costly eligible sites in one projection
family, using the saved local error estimates. For IQ2R, microq,
microgate and microother exchange query, attention gate and FFN down
precision within their respective families. Each changed four matrices.
For IQ4R, the first two use query or gate savings for 32 K/V upgrades.
The third exchanges gate for output precision. No model exceeded
its original aligned byte budget.

~~~sh
# After building the first two groups above
set -- relative refined
if test "$t" = IQ4R; then set -- guarded; fi
python gen2/scan.py confirm control "$@" --tier "$t" --policy group --fast
for p in microq microgate microother; do
  python -m pricing.tiers "$t" "$p"
done
set -- microq microgate microother
if test "$t" = IQ2R; then set -- "$@" refined; fi
for panel in screen confirm; do
  python gen2/scan.py "$panel" control "$@" --tier "$t" --policy group --fast
done
for panel in fresh heldout; do
  python gen2/scan.py "$panel" control trial --tier "$t" --policy microq --fast
done
python gen2/native/shards.py "/models/$t-microq.rad"
python gen2/package.py "/models/$t-microq.rad" "/old/$t-plus-DF2-Vision.rad" "/models/$t-microq-DF2-Vision.rad"
~~~

All KL numbers use full-vocabulary forward divergence from decoded INT4
QAD. Distinct launches can yield different absolute KL for the same
control. Compare ratios within a paired process. Screen and confirm each
score 8,192 positions. The restricted family comparisons used both panels
for selection. The refined fit uses only screen scores from the two
predeclared groups, with identical maps counted once. The 24,576-position
fresh panel was held apart from allocation but has been used in the
previous campaign. Its confidence interval measures document resampling
uncertainty within this run. It cannot measure launch variability.

## Diagnostic findings

The original IQ2R allocation improved 7 of 26 changed blocks locally.
Layer 50 contributed 0.007143 out of 0.010178 summed net predicted gain
using joint block outputs. This concentration suggested normalizing each
gain by the block's starting error. Relative scoring improved IQ2R
screen KL by 4.80% but lost 3.15% on confirm. Learned swap scores gained
4.43% then lost 3.47%. The original IQ4R allocation improved 46 of 52
local blocks but increased screen KL by 6.75% in the grouped replay.
The screen fit retained IQ4R unchanged.

Advancing substitutions through up to two more teacher layers left the
same counts of improved blocks. Both tiers produced byte-identical maps
with and without the negative joint-interaction adjustment. Neither
the joint adjustment nor a blanket query floor explains the regression.
Teacher-input block errors omit accumulated upstream error, and an
unweighted residual norm need not track the effect on logits. Those
remain plausible limits of the objective, not proven root causes.

IQ4R microq improved both development panels and reduced total high-margin
disagreements across them. IQ2R microq improved both p99 values and
reduced those disagreements from 87 to 80 but lost 1.04% confirm mean.
We carried this one family forward for both tiers, without retuning.

## Final decision

Retain both published artifacts. No repeatable cross-panel improvement
justifies another transfer. The middle tiers from !152 remain unchanged.

| Tier | Panel | Original KL | Restricted query KL | Original high-margin flips | Trial flips |
|---|---|---:|---:|---:|---:|
| IQ2R | Fresh | .051565 | .052202 | 145 | 138 |
| IQ2R | Historical | .117443 | .117453 | 1570 | 1562 |
| IQ4R | Fresh | .013956 | .014443 | 47 | 56 |
| IQ4R | Historical | .010856 | .010777 | 60 | 65 |

The 95% intervals for relative KL reduction all include zero. Fresh IQ2R
ranged from -2.62% to +0.18%, historical -0.26% to +0.25%. Fresh IQ4R
ranged from -7.73% to +1.07%, historical -0.55% to +2.06%.

Use the [native protocol](native/README.md) with prefixes g2four and
g2two, base and trial, TP2 width 15 adaptive, timing then apps, round 1.
Each model received 35 tasks. In the lab, write the fresh distribution
report from distribution.py to logs/gen2dist-$t and run
`python gen2/native/gen2_report.py /path/to/model/directory`.
[IQ2R](evidence/gen2/IQ2R-summary.json) recovered midpoint (32 to 33),
[IQ4R](evidence/gen2/IQ4R-summary.json) lost limit (33 to 32).
One paired screen gives no repeatability or production guarantee.
Independent C4 aggregate TPS moved from 322 to 260 for IQ2R and from
296 to 315 for IQ4R. IQ2R's closing C1 was 379 versus 380 despite a
large opening gap. No consistent speed advantage or broader parity claim.

The offline shard checker initially rejected the five-bit down descriptor.
The exact descriptor digest now selects its five-bit, 256-row layout only
in native readback. [Partition receipts](evidence/gen2/gen2-shards.jsonl)
cover 104 projections per trial. Both original vision and DFlash2 bundles
were repacked with exact recovery of the graded text file. The trials are
research artifacts. Roll back by choosing the unchanged plus carrier.
