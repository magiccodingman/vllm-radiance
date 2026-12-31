# Muse G32 validation and deployment decision

31 December 2026 • Standalone 2.14.0 • 2 × R9700 • exact TP2 • IQ4R V4 DFlash2 Vision

For capacity on the verified pair, choose **G32 global + INT8 sliding**. The original
INT8 bundle is the fallback. Selecting the dedicated asset directory opts into
the new behavior. No fleet or service is changed by this experiment.
See the [bundle guide](README.md), [profile instructions](../../../performance/README.md),
[original controls](MEASUREMENTS.md) and [hardware receipts](validation.json).

## What changed our interpretation

The previous KL comparison sampled 192 positions per history. The 48,795-token
MRCR case had only 58 answer tokens. Its 134 earlier positions contributed
90.53% of the hybrid KL sum. We kept those results and rescored the saved
probabilities. On 634 answer positions mean KL from BF16 cache was 0.000203
for INT8, 0.000494 for G32/I8 and 0.000573 for G32/BF16. INT8 and the hybrid
disagreed once on top choice. This [diagnostic](quality_mrcr.json) does not
validate a new setting. Neither does the historical AA-LCR tie. Item 44
remains a reproducible overcount for the hybrid and 94 a win.

[Protocol](PROTOCOL.md) and [split receipts](quality_manifest.json) were
frozen before final scoring. On 450 calibration positions, narrowing just keys
or just values by 3% improved mean KL by about 15%. On the 1,001 development
positions the respective KL penalties were about 80% and 25%. Joint clipping
and local minimum-error fitting did not pass calibration. We rejected every
writer change before opening the [independent panel](panel.json).

With unchanged weights, INT8 and G32/I8 agreed on 4,780 of 4,820 held-out
next-token choices. They matched the reference 3,828 and 3,826 times.
The hybrid lost 0.00131 nats of pooled reference likelihood per position.
42 of 85 examples improved and 43 worsened. These are synthetic forced
histories with recurring templates. Do not treat correlated tokens as trials.
BF16 denotes the reference cache on the same IQ4R model.

## Runtime decisions

- Holding local INT8 gave 38.46% less global payload than all INT8, saving
  650 MiB per 262,144-token history. In the separate dual-model check the
  primary and trial 535 ran with 27 + 1 GiB host prefixes. BF16 sliding hit
  the host pin guard and ran at 21 + 1 instead. Each working setting passed
  five disk vision cases. Do not advertise the lower setting as a hard limit.
- The packed reader prototype failed all six output comparisons. Independent
  review caught a high-bit leak. Separate masks passed 16,384 CPU probes and
  all six GPU digests, but median decode went from 51.38 to 50.99 tok/s.
  Keep the shipped reader. No prototype is installed.
- A private NVMe snapshot reused 16,384 of 16,448 tokens after restart.
  Request time fell from 4.256 s cold to 0.119 s after readiness. INT8
  rejected the G32 snapshot. Same-layout writer changes require separate
  directories. Dense Muse still lacks the sparse active streaming path.
- Do not extrapolate to different weights, unattended multi-model routing,
  other cards or all 32 sessions at full length. The cache switch affects
  every eligible Muse instance in a process. Keep the normal bundle and a
  fresh environment for rollback. Never reuse a mixed-policy snapshot.
