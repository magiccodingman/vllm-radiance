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
