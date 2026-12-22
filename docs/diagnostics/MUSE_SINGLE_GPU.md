# Muse Glimmer 1.5 30B Efficient on one R9700

**Use shared for ordinary traffic, auto for mixed loads reaching 32 clients,
and long for a single 32K prompt.** The mixed-bit DFlash2 file remains the
first choice. The FP8 assistant is a separate experiment. These profiles
are standalone Radiance 2.11.0, text only. No production change.

[Setup](../../performance/README.md#single-card-efficient) ·
[TP1 receipts](../../benchmarks/results/20261222-muse-solo/receipts.json) ·
[BetterBench](../../benchmarks/results/20261222-muse-solo/betterbench/report.md) ·
[TP2 comparison](MUSE_SCHEDULER.md)

## Evidence on AI Deploy, 22 December 2026

Physical GPU 0000:03:00.0, four CPU cores, one process, 768 MiB configured
headroom, INT8 KV, 32 slots, 131072 max context, 2048 MiB prefix cache,
16 checkpoints. The short screens exposed only device 0 to ROCr. The
long-context and BetterBench sessions also restricted the render node.
The other card stayed at about 0.056 GiB used. All completed sessions
restored the previous experimental endpoint. Sampled TP1 peak was 31.016
GiB. Reserve the card. Shared-head weights were 14.06 GiB with 14.96 GiB
device KV versus 16.57 and 12.63 GiB with the original plugin. Allocation
limits alone cannot establish real concurrency.

The initial N5mrc0Dv launch rejected an unsharded vocabulary at declaration.
The TP2 sharing callback explicitly checks for two ranks. The separate
[TP1 build](../../upstream/muse-meta/spec/build-solo.sh) requires a single
rank, a complete unsharded 202048-row head and 6656 hidden elements.
It reuses the trained packed target projection in the draft path. TP2
checks and assets remain unchanged. No model file changes at startup.

### Short synchronized waves

171 input tokens, 256 forced outputs per client after a 32-token warmup.
Aggregate wall output TPS includes first-token wait. One pass per cell.
Sessions omit the muse-solo- prefix. Settings otherwise match the first row.

| Session / lane | Route | C1 | C2 | C4 | C8 | C16 | C32 |
|---|---|---:|---:|---:|---:|---:|---:|
| VaFrdsK3 a0 | shared, 15 then 3 | 157 | 249 | 306 | 461 | 613 | 505 |
| VaFrdsK3 a1 | auto, live depth | 155 | 245 | 340 | 447 | 594 | 616 |
| VaFrdsK3 a2 | original head | 150 | 233 | 290 | 422 | 540 | 513 |
| uuF8KOGR a0 | fixed 7 | 118 | 227 | 341 | 463 | 399 | 576 |
| uuF8KOGR a1 | auto, budget 2048 | 154 | 245 | 331 | 447 | 575 | 583 |
| uuF8KOGR a2 | auto, draft gated above 20 | — | — | — | — | 589 | 590 |
| uuF8KOGR a3 | FP8 combined, 15 then 3 | 149 | 239 | 294 | 449 | 605 | 527 |

The 4096 budget stayed. Gating left 175 proposed tokens in C32 during
transitions. Only compare FP8 directly with the same shared schedule.
All seven passed 8/8 natural content checks. Of ten fixed greedy histories,
auto matched shared on nine, FP8 on ten. This is a limited behavior check.
There is no claim of numerical invariance. The later fixed-seven server
gave only 469 TPS at C32 after long prompts. Avoid relying on peak results.

### Capacity

qzlYJ5qC a0 used auto. Each output is 256 tokens. The two multi-client waves
had distinct early tokens and no prefix hits. Active includes prefill. Overlap
estimates how many client first-to-last output intervals intersect assuming
synchronized starts. Streaming chunks provide approximate decode timing.

| Requests × input | Active / output overlap | p95 TTFT seconds | Wall TPS | Median decode TPS |
|---|---|---:|---:|---:|
| 1 × 7936 | 1 / 1 | 3.24 | 38.2 | 73.8 |
| 1 × 32512 | 1 / 1 | 14.61 | 13.1 | 52.1 |
| 1 × 65024 | 1 / 1 | 32.39 | 7.1 | 73.5 |
| Same, 63488 cached | 1 / 1 | 0.89 | 58.7 | 73.5 |
| 1 × 130816 | 1 / 1 | 77.27 | 3.2 | 96.2 |
| 4 × 32512 | 4 / 2 | 70.68 | 13.7 | 54.5 |
| 32 × 7936 | 32 / 8 | 147.50 | 53.5 | 26.1 |

KBdUVsqB a1 ran seven proposals on the same 7936 and 32512 inputs. Solo
decode was 70.8 and 81.8 TPS. At 32512 the cold total improved to 14.2 TPS,
the repeat hit 30720 cached and delivered 63.0 wall TPS. Keep the explicit
long profile. A global cutover at an exact length needs more evidence.

### Reproduce

Use the lane config, engine and recorded plugin digests. Follow
[the scheduler workflow](MUSE_SCHEDULER.md#reproduction) with the TP1
plugin, one card and each lane's wave_inputs. The qzlYJ5qC client timeout
was extended from 180 to 540 seconds. Run spec_workload.py then natural.py
only for VaFrdsK3 and uuF8KOGR. KBdUVsqB a0 ran BetterBench standard after
one [1,171,128] wave, following [these steps](MUSE_FLAGSHIP.md#betterbench)
with --config solo. No transitions.py in TP1. Compare offline with

```sh
python3 upstream/muse-meta/spec/solo.py benchmarks/results/20261222-muse-solo/receipts.json
```

BetterBench weighted decode was 124.3 TPS and weighted TTFT 201 ms versus
204.6 TPS and 123 ms with TP2 shared. Same corpus hash, benchmark config and
greedy settings. The schedule differs, so this compares profiles rather than
isolating tensor parallel scaling. All 80 single streams and 96 concurrent
requests succeeded. No 32 × 128K claim or sustained capacity certification.
