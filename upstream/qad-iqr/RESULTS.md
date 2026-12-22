# Muse Glimmer 1.5 on gfx1201, 21–22 December 2026

**Recommendation.** Preserve INT4 Efficient for throughput. Use NVFP4
Efficient as the compact alternative when fidelity to that teacher is
the objective. Keep speculation experimental. This is a standalone
Radiance overlay. The downstream vLLM runtime has no corresponding
dense RAD2 path in the evaluated main revision. No deployment change.

## Conversion evidence

[Reproduction](README.md) · [candidate freeze](evidence/freeze.json) ·
[development](evidence/development.json) · [donor replay](evidence/donors.json) ·
[held-out by category](evidence/heldout.json) · [file hashes and all planes](evidence/ledger.json)

Mean full-vocabulary teacher-to-candidate KL in nats against the original
decoded NVFP4 QAD source. 65,536 scored positions. The teacher PPL was
3.4861. TP1 and TP2 use the same Efficient weight bytes.

| Candidate | GiB | Upgrades | Mean | p99 | Peak | Flips at margin >1 | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base TP1 | 13.358 | 0 | .01773 | .24664 | 8.02 | 154 | 3.5136 |
| Midpoint TP1 | 14.000 | 138 | .01307 | .17554 | 7.51 | 102 | 3.5055 |
| Efficient TP1 | 14.593 | 213 | .01114 | .13721 | 7.71 | 85 | 3.5015 |
| Efficient TP2 | 14.593 | 213 | .01101 | .13995 | 7.16 | 80 | 3.5020 |
| Sensitive TP1 | 14.594 | 109 | .01134 | .13610 | 11.98 | 76 | 3.4967 |
| Five TP1 | 16.122 | 312 | .00719 | .08292 | 12.47 | 33 | 3.4936 |

Efficient uses 15,668,699,136 bytes, 1,827,632 under the source text
budget. Use the default alpha of 1 and limit 15670526768. Sensitive
uses alpha 0 with the same limit. Midpoint uses 0.5 and 15032385536.
Five uses 0, 18000000000 and --include-negative. Both vocabulary
matrices retain the trained codes, scales and global multiplier, each
756,467,716 bytes. Vision is excluded. The draft adds 4,154,351,616 bytes.

Screen4 development replay produced .00806 from weights alone, .00816
with grouped activation arithmetic, .00202 for attention alone and .00692
for MLP alone. Across 91 sampled projections, median L2 was .08227.
An oracle local scale removed a median 6.53% of squared error per 16
versus 1.05% per 128 before storage costs. That limited benefit and the
rotation contract discourage a separate per-block correction or arbitrary
unrotated body islands. Use the existing calibrated V4 path and preserve
the trained vocabulary. Never serve a deferred trunk, a draft carrier or
an incomplete journal. An early full write hit I/O pressure. Deferring
vision and vocabulary avoided doing that work twice.

Efficient TP2 reached .03889 mean on agent data, which accounted for
68 of 69 positions above one nat. Every maximum was in the agent slice.
Five gives the best average yet the worst single event. This is evidence
to add independent agent tests, not a reason to tune to this panel.
The INT4 .012995 control uses its own teacher. It cannot establish
relative intelligence across sources.

## Matched serving

[Wave counters, timings and first divergences](evidence/matched.json) ·
[device peaks and pinned memory](evidence/memory.json) ·
[application results](evidence/application.json)

Aggregate wall output tokens/s, including prefill. Two warm requests,
then 171 input IDs and 128 forced output IDs, with a 2048/64 panel last.
These correlated single-call waves measure submitted batch size. They
do not establish sustained active capacity. Exact counts are whole greedy
sequences against the same target, TP and KV, excluding warmups, reverse
and repeat. Peaks are sampled global GiB on the busier card.

| Arm | C1 | C4 | C8 | C16 | C4 2K | Peak | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| NV TP1 |30.0|104.0|146.8|267.4|37.8|17.06|ref|
| NV TP1 switch |110.1|203.4|319.9|431.2|45.1|21.96|25/33|
| NV TP2 |49.4|174.3|249.8|442.6|64.2|9.01|ref|
| NV TP2 fixed 3 |121.1|330.7|537.4|697.0|75.3|11.80|30/33|
| NV TP2 switch |150.6|329.3|536.3|694.8|76.0|11.91|30/33|
| INT4 TP2 |53.7|186.9|322.7|553.8|64.7|8.42|ref|
| INT4 TP2 switch |221.9|421.4|630.4|765.4|80.0|11.32|30/33|
| IQ8R TP2 |37.0|141.3|268.7|474.4|59.2|18.36|ref|
| IQ8R TP2 switch |196.3|357.7|603.0|834.7|83.4|20.98|26/33|
| NV TP2 BF16 KV |50.2|177.1|252.9|447.6|65.1|10.04|ref|
| NV TP2 BF16 KV fixed 3 |117.2|326.3|537.9|709.8|76.7|13.15|29/33|
| NV TP2 BF16 KV adaptive |163.0|372.0|548.5|603.5|76.0|13.26|27/33|

NV and INT4 denote Efficient. KV is i8 unless marked. Switch proposes
15 and shortens from three active decodes. Adaptive varies verification
depth up to 15 and emits a nondeterminism warning. NV TP2 switch accepted
35.9% solo and 85.4% at C4. Fixed three accepted 83.8% and 85.0%.
Both first differed from target at C16 index 5 offset 108 and 2K indices
1 and 3 offsets 47 and 40. BF16 KV fixed three moved failures to C8
and C16. BF16 adaptive diverged even solo at offset 89. All arms passed
solo repeat and reversed C4 order. Changing peer count changed focal
tokens in TP1, IQ8R and BF16 arms. The NV and INT4 TP2 i8 focal rows
held across the tested sizes. Wider KV alone did not repair parity.

Two BF16 startups crossed the host full-memory PSI guard at 2.70 and
3.07. Slower file preparation alone did not help. Reducing automatic
96 checkpoint slots to 16 cut target-only pinned snapshots from 7.37 to
1.23 GiB. All three BF16 controls completed with the same guard. Compare
within each panel. KV and snapshot counts differ between panels.

For [original NVFP4 vLLM receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/39ebecc51a4f702e7800ab220eec2942491ecb19/docs/diagnostics/MUSE_META_PERFORMANCE.md)
on the corresponding workload, eager W4A16 gave 12.3 solo and 109.5 C16.
Graph plus width three gave 33.4 and 265.3. Different schedulers, KV,
draft and engine prevent attribution to a format alone.

## Behavioral limits and next step

Efficient target passed all six C# tasks but returned Project Delta
instead of Delta. Switch fixed that value but merged adjacent intervals
with no shared endpoint. Both passed 10/11, Five passed 9/11. Both tool
calls, reasoning and 24,987-token retrieval passed in all three arms.
Only six extracted answers matched between Efficient arms. The cached
follow-up reused 4096 tokens in both and differed in output. This tests
cache use, not a cold equality guarantee.

Review the planner and tests first. For the next integration trial,
keep target-only and replay the failing generation prefixes before any
draft promotion. Require independent graph, prefix restoration and
concurrent parity tests in the intended vLLM loader. No verified FP8
fast path, sustained capacity limit or multimodal claim. Roll back by
selecting the original unmodified profile without the two plugin mounts.
