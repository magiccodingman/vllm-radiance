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

## Independent AA-LCR sample

The previous 41 items remain diagnostic. On 12 fresh questions from four
disjoint sets (79,577 to 112,639 input tokens), BF16 scored 9, INT8 scored
8, G32/BF16 scored 8 and G32/I8 scored 8. All generated answers stopped
normally and all four arms saw equal prompt hashes and input lengths.
We sorted responses by digest without route labels for the manual review.
Accept equivalent names, rankings and abbreviations. Reject extra entities.

- 2 asks for three cases but lists two. BF16 gave both, the rest added the
  reversed parties. All four scored 8/11 without the ambiguous item.
- 40 and 81 missed the keyed dates in every mode. This evaluates dataset
  agreement only.
- 98 requested both title and responsible organization. G32/BF16 found
  the title but added BCAP alongside CAP, so it failed the exact set rule.
  Relaxing that rule adds one to G32/BF16 only.
- INT8 and G32/I8 agreed on all 12 grades. This is a small correlated
  sample, not a formal equivalence test or official benchmark result.

## DFlash2 generation and serving checks

Use the established exact TP2 returning config, 262,144 limit, 1,024 prefill,
32 slots, 12 GiB of host prefixes, width 15 and no active streaming.
Use clean single-model processes between modes. For the paired synthetic
workload run the following from the [returning harness](../WARM.md).

```bash
# INT8 process
python warm_agents.py extra/liveint8 32 6 2
# G32/I8 process after restarting
python warm_agents.py extra/livegi2 32 6 2 extra/liveint8
```

Use warm_scores.validate_pair to verify identical input hashes, counts and
raw captures. Retain first_forks from the cross-precision comparison. The CLI
requires identical outputs for same-precision regressions and correctly exits
nonzero on cross-precision differences. Do not disable the parity gate.
Use warm_scores.summarize on each arm for cold and returning metrics.

At C32 the 148,656 cold input tokens yielded 21.91 vs 21.79 aggregate
wall tok/s (INT8 vs G32/I8, 32 outputs each). In two returning waves of
156 outputs per request the pair reused 75.40% of 382,976 prompt tokens
and delivered 241.00 vs 240.62 tok/s. Median TTFT was 6.63 vs 6.69 s.
The p95 of the worst per-request token gap rose from 351 to 521 ms in
this one comparison. Monitor this separately from average throughput.
Four of 32 cold and 58 of 64 returning sequences changed at some token.
The follow-ups use the control's preceding answers, so input hashes still
match. This test checks throughput, not semantic correctness.

The live follow-up reused 40 validation prompts rather than claiming 40 more
independent trials. All three settings passed the final dollar amount on
20/20. Exact JSON matched on 0/20 INT8, 7/20 G32/I8 and 10/20 G32/BF16.
Every remaining object used tool in place of name, preserving the exact
function, SKU, integer minimum and ordered locations. The original prompt
did not specify the wrapper key. No actual API was invoked.

With explicit name and arguments keys, INT8 and G32/I8 each returned 20/20
exact objects. This post-hoc diagnostic changed the batch size to 20 as well.
It is not a clean estimate of prompt effects.
