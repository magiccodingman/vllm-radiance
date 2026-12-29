# Radiance performance optimization catalog

[Tune a different GPU](../performance/OPTIMIZATION_PLAYBOOK.md) · [Latest standalone comparisons](#standalone-scheduling-and-precision)

[Performance profiles and tuning](../../performance/README.md) · Resolve measured settings, inspect limits and register a new model.

[Muse follow-up](MUSE_SCHEDULING.md) updates the mixed agent profile with a measured draft switch and prefill policy.

[Muse Glimmer IQ4R and IQ8R](MUSE_GLIMMER_PERFORMANCE.md) covers the standalone engine on ai-deploy.

[Dual-R9700 IQ5R and MXFP4 measurements](IQ5R_TP2_PERFORMANCE.md) cover the ai-deploy integration.

[IQ5R single-R9700 workstation experiments](IQ5R_TP1_PERFORMANCE.md) cover the separate vLLM 0.35 helper branch.

This catalog preserves measured improvements, rejected routes and reusable implementations from Radiance research. The pinned [Matrix Hail Mary catalog](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/50ac64f6bfa3a44cf76b5c15ef418199b7ebf3cd/docs/diagnostics/MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md) covers MHM primitives. Radiance's independent replays belong here only when they add evidence on different operands, hardware, or execution paths.

Add an entry at the next research milestone when a change yields a useful measurement or rules out a promising route. Pin the implementation, image, checkpoint or input custody, geometry, comparator, metric and matched receipt. Record numerical checks, resource use, applicability, reproduction and the next integration decision. Keep earlier receipts and negative controls immutable. Store raw operands in authorized scratch. Update the summary in the AI Inference Engineering workspace alongside the milestone.

## R-P01 · Sliced stock K for the QSA Q-only candidate

Implementation and receipt revision `af9ea9c2665e08e7b5f4ae3715555f276154d183`. On two gfx1201 ranks at packed M2846/M2853, replacing the redundant packed Q/K multiplication with the stock K slice cut the isolated canonical-Q candidate from 0.192–0.201 ms to 0.127–0.134 ms. Packed stock was 0.091–0.095 ms. Sliced K matched packed stock K on every measured value. Both routes retain the earlier K placement-sensitive result, so this is a cost reduction within an experimental route. Reproduce with the authenticated IE-025 packed panel and its two stock controls. Preserve the sliced implementation for diagnostics pending end-to-end qualification. [Matched receipt](../../benchmarks/results/20261207-ie-025/canonical-q-held.json)

## R-P02 · Selective direct rounding with static device fallback

Implementation and receipt revision `0c5603bbc1059dad41a5c9de27c9b5cd80114eaa`. The static masked direct-rounding route removed dynamic sparse compaction from the diagnostic callback. Authenticated rank-local shared-expert M32 inputs passed initial, reversed and restored graph replay on both R9700s. Isolated eager time was 0.188–0.220 ms versus 0.249–0.276 ms for the dynamic fused experimental route and 0.027–0.029 ms for stock. No serving-throughput gain was measured. Use `shared_gate_screen.py --arithmetic-device CAPTURES` under the existing single-device diagnostic lease with the sealed shared-gate captures. Retain as a portable exact-output diagnostic for the measured panel. [Graph and timing receipt](../../benchmarks/results/20261207-ie-025/shared-gate-static-graph.json)

## R-P03 · Fused FP64 partition sum and BF16-input partials

Implementation and receipt revisions `160e741f77c88899fb43cff2f7d6b38f33c054c3` and `0e91be5be2d98b920c48fa80e8137d2d27d86579`. At Flash-Next rank-local K3072/N2560/M16, the fused conversion and sum cut the FP64 reduction from 0.238–0.242 ms to 0.077–0.081 ms. The kernel loads the 30 MiB FP32 partial buffer and converts in registers before writing the FP64 center. A subsequent matched rotating comparison held the sum, interval and mask fixed. FP32-input Torch took 0.707–0.714 ms, Torch BF16-input with FP32 output 0.438–0.442 ms, and the explicit Triton BF16-input variant 0.360–0.365 ms. Graph correctness and direct-reference equality held on both R9700s for the bounded checkpoint-weight, synthetic-input panel. Reproduce with `gdn_static_arithmetic.py --flash-next MODEL`, the corresponding diagnostic flags and the original image under the sequential lease. These are improvements over experimental operators. Use the authenticated witness follow-up before considering any runtime integration. [Sum A/B](../../benchmarks/results/20261207-ie-025/flash-next-fused-partition-sum.json) · [Partial-product A/B](../../benchmarks/results/20261207-ie-025/flash-next-bf16-partial-products.json) · [Authenticated QSA](../../benchmarks/results/20261207-ie-025/qsa-bf16-products-authenticated.json)

The separate [MHM candidate](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/50ac64f6bfa3a44cf76b5c15ef418199b7ebf3cd/docs/diagnostics/MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md) was tested on authenticated Radiance operands as an independent route. Its [QSA causal result](../../benchmarks/results/20261207-ie-025/a02-group2-causal.json) changed the direct-reference prefill state and verifier fingerprints despite matching the measured selector indices. Preserve that negative qualification with the performance lead. See the MHM catalog for the original implementation and optimization measurements.

## R-P04 · Engram disk prefill overlap

Historical receipt revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7`, source and prototype image identity in the receipt. On TP2 with FP8 device KV, graphs, one MTP draft token, io_uring Engram and host KV disabled, at C2 and 8,192 input tokens overlap saved approximately 27–47 ms TTFT while physical read bytes increased 34.78%. At 32,512 tokens the two request times redistributed in opposite directions and storage read bytes rose 49.67%. Both compared token sequences matched within each geometry. This is integrated prototype serving evidence against io_uring without overlap. Reproduce the two pinned warm-cache profiles in the receipt, preserving request mapping and NVMe counters. Keep the prototype for load-dependent evaluation. The measured tradeoff provides no basis for default promotion. [Matched serving receipt](../../benchmarks/results/20261204-qwen4-candidate/engram-prefill-overlap-comparison.json)

## R-P05 · DFlash2 graph execution recovery

Historical report revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7`, tested baseline `46f484032c25fafd776afc6fe8aa16f58aa6307b` and full stack/image pins in the report. The dual-R9700 FP8/KV serving screen measured 34.65 versus 17.37 TPS at C1 and 222.44 versus 117.41 TPS at C8 for V2 PIECEWISE versus V2 eager. Ordinary Radiance achieved 35.32 and 222.94 TPS in that matched screen. Greedy target equivalence still failed. Reproduce with the report's pinned quick diagnostic matrix and strict correctness gate. Preserve graph recovery and separate drafter/verification settings for future qualification. [Integrated serving report and commands](../DFLASH2_OPTIMIZATION.md)

## R-P06 · Disk Engram host-memory tradeoff with graph execution

Historical receipt revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7`. In the paired unpacked-Triton graph schedule, moving Engram from RAM to disk lowered observed peak cgroup memory from 44.00 to 14.01 GiB and raised minimum available host memory from 19.93 to 40.14 GiB. The disk arm had zero timed memory-limit events, versus 42 in the RAM arm. The two 130,048-token C2 waves held two active requests with matching sampled outputs. Disk median TTFT was 40.71/41.08 s versus 40.20/40.39 s for RAM and observed storage reads were approximately 2.02 GB per wave. Reproduce the paired schedule, context/concurrency waves and memory counters from the receipt. Keep disk Engram as a capacity lead for the measured profile and retest exact host-KV restoration before claiming combined capacity. [Matched placement receipt](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-engram-placement.json)

## R-P07 · Selective FP8 drafter memory and depth tradeoff

Historical report revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7`, tested baseline `46f484032c25fafd776afc6fe8aa16f58aa6307b`. The selective FP8 drafter used 2.34 GiB versus 3.58 GiB for BF16 and matched the verified BF16 draft-mode tokens in the paired configuration. At K5 the dual-R9700 serving sweep measured 93.79 versus 86.24 TPS at C1 and 432.28 versus 429.35 TPS at C8, with estimated FP8 K5 capacity of 9.63 full 8K requests. At C4 FP8 K5 was slower (232.81 versus 285.98 TPS). The overall strict greedy target gate still failed. The report pins the quantization map, exact image and workload. Use its depth sweep, matched target and repeatability checks. Preserve the selective quantization and capacity data as experimental inputs to any later drafter study. [Serving sweep and reproducibility](../DFLASH2_OPTIMIZATION.md)

## R-P08 · Larger gathers for exact selector fallback

Implementation and receipt revision `99b21fb3263a3587e2df40b1f3cca5cd7430f48c`. For the 32 authenticated selector rows drawn from each M2846/M2853 packed arm on both gfx1201 ranks, increasing the gather batch from 32 to 512 reduced isolated selective recomputation time from 1.480–1.519 ms to 0.469–0.486 ms. The 128-row gather took 0.751–0.792 ms. Stock measured 0.028–0.043 ms at M32. The interval, 932 selected outputs per full panel, and exact forward, reversed and half-panel bits were held fixed. Frozen verifier output also matched with the diagnostic enabled. This improves the eager diagnostic; dynamic compaction, temporary bounds and the measured cost still limit serving applicability. Reproduce with the pinned layer-11 held-history projection panel and `RADIANCE_QSA_SELECTIVE_GATHER_AB=1`; keep the larger gather for bounded offline investigation. [Matched receipt](../../benchmarks/results/20261207-ie-025/selective-selector-gather.json)

## R-P09 · Packed exact QSA partition-width tradeoff

Exact packed comparator `f37bd0e039e546386a262cd1ae307491c8ee7c74` and wider implementation `525736eb2b24b512480a5ab67470fec303f4de33`. Across both physical gfx1201 GPUs, both retained ranks and authentic M2846/M2853 placements, width 16 used 31.88 MiB of per-tile partial storage and took 7.26–7.35 ms. Width 64 used 7.97 MiB and took 9.95–10.05 ms. Width 128 used 3.98 MiB and took 13.83–13.94 ms. All 24 isolated cells matched the direct reference, including reversal and M8 graph replay. These are scratch savings against the exact experimental route. Stock took about 0.12 ms in the original matched setup. Retain the wide paths as bounded research controls and profile fallback before pursuing them for serving. Reproduce with `qsa_exact_operation_panel.py MODEL CAPTURES MANIFEST --partition-width WIDTH`, the sealed private operands and the pinned image. [Matched width receipt](../../benchmarks/results/20261207-ie-025/qsa-wide-partitions.json)

## R-P10 · On-chip exact QSA center and compact fallback controls

The on-chip center implementation `e2847b5fa4246400bf23bc627dd9488b6e26a71e` removed the 31.88 MiB per-tile global partial buffer on authentic M2846/M2853 inputs. Process peak device allocation fell from 154.92 to 125.37 MiB. Both R9700s retained exact packed and reversed outputs, M8 graph replay, and the same selected-word profile fingerprints. The fused experimental route took 9.92–10.10 ms against 6.68–7.33 ms staged. The independent compact-fallback implementation `6a1deeba0ede96c8fdbd63909418ef452d50f32b` retained exact bits including empty, mixed, dense and tail mask graph controls, but increased median isolated fallback time from 0.097–0.098 to about 0.107 ms. Keep both as matched diagnostic controls. Neither result establishes a serving speedup. Reproduce using `qsa_exact_operation_panel.py MODEL CAPTURES MANIFEST --partition-width 16 --profile-stages`, varying `--center staged|fused` or `--fallback masked|compact` on the pinned image. [Center A/B](../../benchmarks/results/20261207-ie-025/qsa-fused-center.json) · [Fallback A/B](../../benchmarks/results/20261207-ie-025/qsa-compact-fallback.json)

## R-P11 · Tighter error certificate reduces fallback and increases total cost

Implementation revision `ffee5402b5baa5f0bb2483a0d18fbc4a53106461`. On the sealed BF16 QSA 102-row tile, the conservatively inflated absolute-product bound selected 1,952 of 65,280 words for recomputation, down from 2,989. Median fallback fell from 0.096–0.098 to 0.073–0.075 ms, but calculating the tighter bound took 0.152–0.163 ms versus about 0.033 ms for the norm bound. At authentic M2846/M2853 the paired whole-operation time increased from 7.25–7.35 to 9.18–9.44 ms. Exact full outputs, reversal, M8 graph replay, and independent magnitude checks passed. The comparison is against the exact diagnostic route. Reproduce with the pinned image and capture seal using `qsa_exact_operation_panel.py --partition-width 16 --profile-stages --certificate norm|absolute`. Preserve the independent magnitude checks and keep the norm certificate for the measured operating shape. [CPU feasibility](../../benchmarks/results/20261207-ie-025/qsa-certificate-cpu.json) · [GPU A/B](../../benchmarks/results/20261207-ie-025/qsa-absolute-certificate.json)

## R-P12 · Faster verifier-sized GDN projection on held-out layers

The held-out extension `afc2ff8` replays authenticated Qwen4 AMD BF16 GDN out-projection inputs and weights at layers 12, 16, and 20 on both gfx1201 ranks. At M4 the stock-order candidate took 0.0585–0.0602 ms versus stock at 0.0766–0.0848 ms. At M8 it took 0.0580–0.0612 ms versus 0.1242–0.1304 ms. Each of the 12 cells matched the serial stock M1 value locally, after the TP2 collective, after reversal, and in local graph replay. The frozen serving receipt held. These are isolated projection timings against stock and exclude the collective. Reproduce with the GDN verifier sealed panel, pinned runtime and guarded TP2 session. The [composed graph A/B](../../benchmarks/results/20261207-ie-025/gdn-verifier-reduced-timing.json), revision `c7434b6`, interleaved candidate and stock with the live collective captured in both graphs. It measured M4 at 0.06150–0.06228 versus 0.08216–0.08250 ms and M8 at 0.06252–0.06370 versus 0.12336–0.12456 ms, with exact graph outputs in all cells. Keep the candidate in guarded research until serving parity and workload-specific cost are established. [Matched held-out receipt](../../benchmarks/results/20261207-ie-025/gdn-verifier-heldout.json)

The [natural serving correctness follow-up](../../benchmarks/results/20261207-ie-025/gdn-natural-raw-verifier.json), revision `e5fdb2275b754730bc9e8122a1e8c3c05a29af32`, exercised 26 M8 and four M4 graphs on the same three layers against the canonical-QSA control. All six fresh responses and 678 recorded logit/head comparisons matched. The observer was enabled in both arms, so the follow-up contributes correctness evidence only. The graph microbenchmark above remains the matched performance result.

## R-P13 · Full-width GDN exactness costs about 4–6 µs per isolated graph replay

Implementation revision `09c02eb` pins the traced M1 hipBLASLt 1.4.1 solution
107373 for BF16 GDN `N=2048, K=4096`, at M4/M8. It prepares a bounded
zero-workspace plan before capture. Layers 12, 16 and 20 across both
R9700s reproduced serial M1 exactly, including changed and restored
peers in every captured graph. Matched isolated graph medians were
24.98–26.58 µs candidate versus 19.92–22.20 µs stock. Timed stock
graphs reproduced stock batched eager outputs, which differed from the
serial reference. Run the pinned image with
`tp1_projection_screen.py MODEL --probe-gdn-algorithm LIBRARY TRACE --stock-algorithm-log LOG --gdn-heldout-graph`.
Retain the candidate as a bounded correctness option. The [authentic TP1 follow-up](../../benchmarks/results/20261207-ie-025/gdn-full-width-authentic-replay.json) reproduced parity with live-captured projection operands on both GPUs. Matched isolated medians were 25.74–26.46 µs candidate versus 21.14–22.16 µs stock. Integrated serving latency and a full-model TP1 profile remain open.
[Held-out graph A/B](../../benchmarks/results/20261207-ie-025/gdn-full-width-heldout-graph.json)

## R-P14 · Blockwise norm certificate reduces fallback count but increases projection cost

Revision `a4753ea` bounds the absolute product sum using sixteen 128-wide
Cauchy terms and inflates the narrow FP32 product. It selected 2,681
instead of 2,714 of 65,280 QSA words per profiled tile. Both physical
gfx1201s passed the independent magnitude control, exact packed and
reversed outputs, and the M8 graph control. Bound time rose from
0.031–0.034 to 0.068–0.092 ms. Full isolated time rose from 6.96–7.24
to 7.97–8.26 ms in matched comparisons at M2846/M2853. These measurements
compare two exact experimental routes. Retain the implementation as an
evidence control and use the original norm certificate for this geometry.
Repeat the sealed layer-19 `qsa_exact_operation_panel.py` on the pinned
image with `--partition-width 16 --profile-stages --certificate norm|block-norm`.
[Matched A/B receipt](../../benchmarks/results/20261207-ie-025/qsa-block-norm-certificate.json)

## R-P15 · Fusing QSA partition reduction and interval selection saves a buffer and costs latency

Revision `8b6f21d` combines the existing FP64 partition reduction and BF16
interval classification in one Triton launch. At M2846/M2853 on both gfx1201
GPUs it removed one 510 KiB FP64 center buffer per 102-row tile. It preserved
exact packed, reversed and graph outputs and the profiled selection-mask
hashes. The fused stage cost 0.206–0.236 ms, compared with 0.075–0.087 ms
for reduction plus 0.012–0.014 ms for classification. Whole isolated
time increased from 7.19–7.28 ms staged to 10.00–10.09 ms fused.
The FP32 partial buffer remained allocated. Keep the separate stages for
the measured geometry and retain fusion as a memory experiment. Repeat on
the sealed layer-19 panel with `--partition-width 16 --profile-stages`,
toggling `--fuse-interval`. No serving throughput is inferred.
[Matched A/B receipt](../../benchmarks/results/20261207-ie-025/qsa-fused-partition-interval.json)

## R-P16 · Canonical QSA cost transfers to independent live activations

Revision `10ff068` reused the exact staged width-16 candidate on the
fresh layer-19 eager TP1 operand fixture. Both GPUs reproduced the frozen
stock and canonical references at packed M2846/M2853, including reverse
placement and M8 graph controls. Isolated candidate time was 6.27–6.76 ms
versus 0.112–0.117 ms for stock. The stock result differed from the
canonical reference as recorded separately. This is an implementation
cost comparison and excludes serving work. Reproduce with the pinned
image and the sealed live fixture using `qsa_fresh_witness.py MODEL CAPTURES`.
Keep the exact path as a diagnostic and preserve the fresh fixture for
future comparisons.
[Fresh exact replay](../../benchmarks/results/20261207-ie-025/qsa-fresh-request-canonical.json)

## R-P17 · Engram prefill overlap increased physical reads without a clear latency gain

Historical evidence revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7`.
The recorded upstream #66941 prototype used TP2, FP8 device KV, graphs,
one native MTP draft token, io_uring Engram and no host KV. A single C2
pair at 8,192 input tokens per request saved 27–47 ms in TTFT and increased
physical reads 34.8%. At 32,512 tokens, compare the sorted completion
waves because the request arrival order changed. TTFT moved from
approximately 7.959/11.101 s to 7.883/11.008 s and physical reads rose
49.7%. Both token sequences matched at each length. Keep the prototype
as a research comparison and leave overlap disabled for that profile.
Repeat the recorded warm-kernel C2 A/B with exact image and source hashes
from the receipt. Broader cold-cache and memory-pressure conclusions
remain open.
[Integrated overlap A/B](../../benchmarks/results/20261204-qwen4-candidate/engram-prefill-overlap-comparison.json)

## R-P18 · Directly rounded shared scalar gate improves isolated cost

Revision `13f5a38` dispatches one parallel FP64 reduction per input row
and rounds directly to BF16 for the unquantized 2048-input, one-output
shared gate. Both R9700s replayed authenticated M256 inputs in each owner
order. The candidate matched all independent reference words and passed
changed/restored graph inputs. Stock differed in one peer word. Candidate
median time was 0.018–0.022 ms versus 0.040–0.043 ms stock and
1.841–1.865 ms for the diagnostic full FP64 GEMM and rounding sequence.
The figures compare isolated operations, not serving. Reproduce using
`shared_down_replay.py MODEL CAPTURES RECEIPT` with the sealed TP1 shared
expert operands and pinned image. Keep the separate BF16 down projection
on its own qualification path.
[Matched scalar screen](../../benchmarks/results/20261207-ie-025/shared-expert-exact-route-screen.json)

Revision `4c7daca` transferred the same scalar kernel to all 40 checkpoint
weights with the sealed fresh layer-18 M256/K2048 activations. It matched
the independent BF16 reference on both cards, including eight graph
checks across layers 0, 18, 24 and 39. Isolated warm medians for those
sites were 0.020–0.036 ms candidate versus 0.042–0.047 ms stock.
Two stock weights showed one placement-dependent word each. Reproduce
with `shared_down_replay.py MODEL CAPTURES RECEIPT --scalar-family`.
The result supports the scoped arithmetic kernel. Integrated throughput
and TP2 remain unmeasured. [Checkpoint scalar screen](../../benchmarks/results/20261207-ie-025/shared-scalar-checkpoint-family.json)

## R-P19 · Selective exact down projection costs more than direct FP64 at K512

Revision `f955d8c` transfers the bounded interval policy to the
authenticated M256/N2048/K512 shared down descriptor. Both R9700s and both
orders retained exact output and graph replay at widths 16, 64 and 128.
The three isolated latency ranges were 1.24–1.26, 1.58–1.59 and
2.19–2.20 ms. Matched directly rounded FP64 took 0.85–0.91 ms while
ordinary stock took 0.032–0.041 ms and retained 166 placement-dependent
words. Retain the direct FP64 route for the bounded causal experiment.
Repeat with `shared_down_replay.py MODEL CAPTURES RECEIPT` and the sealed
TP1 operands. These are isolated operations.
[Matched down screen](../../benchmarks/results/20261207-ie-025/shared-down-selective-screen.json)

## R-P20 · MHM contracts remove shared-down placement drift at stock-like cost

Revision `5dca044` screened the pinned MHM dual and group-two contracts at
M256/N2048/K512 on both R9700s with sealed layer-1 and layer-5 TP1 inputs.
They took 0.021–0.033 ms and 0.021–0.037 ms respectively, versus
0.031–0.047 ms stock and 0.795–0.885 ms direct FP64 in the same run.
Both retained exact permutation and graph replay. Dual missed 64–105
independently rounded words per cell and group-two missed 46–76.
These isolated latencies preserve a research lead. Keep the exact
reference as the acceptance criterion. Reproduce using the pinned MHM
source manifest and `shared_down_replay.py MODEL CAPTURES RECEIPT --heldout --mhm`.
[Authentic held-out comparison](../../benchmarks/results/20261207-ie-025/shared-family-mhm-repacked.json)

## R-P21 · Staged exact QSA beats direct FP64 on certified packed panels

Revision `1c69519` replayed layers 15 and 19 at M2846/M2853, N640 and K2048
on both R9700s. Staged exact took 7.12–7.36 ms, direct FP64 took
9.23–10.86 ms and stock took 0.117–0.126 ms. Both exact diagnostics
matched every certified packed hash after reversal and passed M8
changed/restored graph replay. The gain applies to an isolated operation
against the direct FP64 comparator. Keep direct FP64 for independent
diagnostics. Reproduce with the sealed fixtures and
`qsa_exact_operation_panel.py MODEL CAPTURES MANIFEST --compare-certified-paths CERTIFICATE`.
[Matched receipt](../../benchmarks/results/20261207-ie-025/qsa-packed-direct-vs-staged.json)

Revision `6467fee` screened the conventional FP32 GEMM center with a
conservative full-K norm bound. It preserved the same exact outputs and
graph checks but sent 91.45–94.77% of outputs through FP64 fallback, at
51.61–53.45 ms against 7.19–7.35 ms staged in the same isolated run.
Preserve the rejection as evidence that reducing the center's arithmetic
alone can increase total cost. The same reproduction command selects
this route in the newer source.
[FP32 center comparison](../../benchmarks/results/20261207-ie-025/qsa-packed-fp32-center.json)

## R-P22 · Direct BF16 epilogue reduces certified shared-down overhead

Revision `00701a5` reused the existing direct BF16 conversion and
removed redundant interval calculations, mask writes and zero-radius
allocation when FP64 results already have an independent certificate.
On live TP2 layer-18 rank-local M256/N2048/K256 operands, the direct
epilogue took 0.401–0.453 ms versus 0.463–0.493 ms for the matched
zero-radius interval path. All eight devices/rank/order cases matched
the certified BF16 words after repacking and passed changed/restored
graphs. The speedup is over the previous experimental route. Keep
interval classification where the bound determines fallback.
Reproduce from the sealed serving trace with
`shared_down_replay.py MODEL CAPTURES RECEIPT --tp2-serving`.
[Isolated comparison](../../benchmarks/results/20261207-ie-025/shared-down-tp2-direct-round.json)

## R-P23 · Full-panel partial-product tiles improve the experimental route

Revision `1f8f142` tested BF16 matrix partials with independently checked
BF16 interval and fallback outputs on the sealed TP2 shared-down panel.
At K256 and N2048, expanding width-16 tiles from 32 to 256 rows kept
the exact output, selected-word counts and all graph controls, within
the 32 MiB partial-buffer limit. Isolated latency fell from
0.717–0.810 ms to 0.506–0.597 ms. Width 32 took 0.481–0.602 ms with
more fallback words. Direct FP64 with the certified rounding epilogue
remained faster at 0.395–0.451 ms in the same runs. Retain full-panel
tiling for future certified partial-product work. Reproduce with
`shared_down_replay.py MODEL CAPTURES RECEIPT --tp2-serving`.
[Matched three-way screen](../../benchmarks/results/20261207-ie-025/shared-down-tp2-partial-products.json)

## R-P24 · Compaction helps K256 fallback while fused intervals regress

Revision `9c51b36` varied interval scheduling and fallback dispatch on
the same sealed TP2 shared-down inputs. The four routes retained the
same ambiguous words and exact graph/repacked outputs. With staged
intervals, compaction reduced isolated time to 0.448–0.541 ms from
0.505–0.607 ms. Fused intervals cost 0.926–1.155 ms with either fallback.
Direct FP64 with certified rounding was still faster at 0.394–0.398 ms
in the same run. Keep staged compaction as a K256 diagnostic option.
The timing is relative to the experimental routes and measures one
operation. Reproduce with
`shared_down_replay.py MODEL CAPTURES RECEIPT --tp2-schedule`.
[Matched schedule screen](../../benchmarks/results/20261207-ie-025/shared-down-tp2-partial-schedule.json)

## R-P25 · MHM integer kernels transfer to K256 as exact diagnostics

Revisions `c33098f` and `1787bc5` tested the pinned MHM raw integer
kernels outside the prepared API's allowlist on the authentic TP2
shared-down shards. Both matched every independently certified BF16
output with no rejections and passed full-panel changed/restored
graphs. The first run's graph oracle used the fixed-size output
with a one-row callback. Its graph result is inconclusive, and the
retained rerun compares against the certified M256 reference directly.
Isolated tiled time was 1.097–1.233 ms and fused time was
2.120–2.388 ms, both slower than direct FP64 in the same runs.
Keep these kernels as independent diagnostics. The prepared API and
serving policy retain their original scope.
[Transfer receipt](../../benchmarks/results/20261207-ie-025/mhm003-shared-k256-exact.json)
· [MHM source revision](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/8f080388e1cf65b3f629849aa41a97d6a24475b7)

## R-P26 · A single GEMM center increases exact fallback cost

Revision `8307e5c` uses BF16-input GEMM with FP32 output, a norm-based
rounding interval, and compact exact recomputation. On authenticated
TP2 shared-down M256/N2048/K256 operands, all eight isolated cells
matched the independent BF16 reference across repacking and graph
controls. The interval selected 142,251–174,344 of 524,288 outputs for
recomputation per cell. Isolated time was 1.141–1.637 ms versus
0.393–0.398 ms for certified direct FP64 and 0.032–0.044 ms for stock in
the same run. Keep this as a negative control for wider intervals.
The measured fallback density rules out this implementation as a
speed improvement on these operands. Reproduce with
`shared_down_replay.py MODEL CAPTURES RECEIPT --tp2-gemm-center`.
[Matched receipt](../../benchmarks/results/20261207-ie-025/shared-down-tp2-single-gemm-center.json)

## R-P27 · Captured shared-down forward and graph memory cost

Revisions `5050c93` and `2f7cf49` bracketed the worker forward with
GPU events before CPU certification. On the same Qwen4 FP8 TP2 M256
joint PIECEWISE pair, the exact shared-down diagnostic took 93.52–93.81
ms versus 73.51–74.14 ms for the Engram-only control. Runtime-reported
graph memory was 0.80/0.87 GiB on the candidate ranks versus 0.64 GiB
on each control rank. Each arm matched its frozen raw and wire control.
The observations are from one process per arm and one wave per order.
They quantify the diagnostic's forward cost relative to the Engram
control. They do not measure HTTP TTFT or establish any FULL decode
speedup. Reproduce with the two guarded M256 paired profiles and the
`--owned-forward-timing` diagnostic. Preserve the direct FP64 route
as the exact baseline when screening lower-cost operators.
[Matched receipt](../../benchmarks/results/20261207-ie-025/shared-down-tp2-captured-forward-cost.json)

## R-P28 · Partitioned exact arithmetic at Qwen3.5 decode widths

Revisions `23df2a7` and `237c0c9` used retained Qwen3.5 grouped hidden
rows and derived BF16 activations from the pinned checkpoint's gate
and up projections. Across M1/4/8/16, three layers, three full/shard
descriptors and both R9700s, both exact candidates matched every
sampled focal output. M8/M16 graph replay passed changed and restored
input checks. Within the same isolated cells, compact partitioned
time was 0.116–0.154 ms versus 0.221–0.442 ms for certified direct FP64
and 0.011–0.037 ms for stock. This is a speedup over the experimental
exact implementation at decode widths. It does not establish an
end-to-end speedup or cover Qwen4 M256. Reproduce through
`shared_cross_model_screen.py MODEL CAPTURE METADATA --geometry` using
the sealed Qwen3.5 fixture and image. Compare fused launch overhead
before proposing runtime integration.
[Matched receipt](../../benchmarks/results/20261207-ie-025/shared-down-qwen35-decode-geometries.json)

## R-P29 · Wider output tiles for exact QSA normalization

Revision `25e6a9ccb038ef9fc4677821c58e031f6b31ffca` held the K partition
at 16 and varied the BF16 partial-product output tile on the sealed Qwen4
layer-19 fixture, at packed M2846/M2853 on both physical R9700s.
Median isolated time was 7.190 ms for 16×32, 7.005 ms for 32×32 and
6.826 ms for 32×64. The wider tile was approximately 5% faster than
the experimental exact baseline. Matched stock remained about 0.11–0.12 ms.
All 24 cells matched the independent reference, reversed-row results and
changed/restored M8 graph checks. The profiled fallback selection was
identical and peak device allocation was unchanged across tiles.
The fixed tile order and profiling instrumentation limit timing inference.
Serving performance was outside this measurement.

Reproduce with `qsa_exact_operation_panel.py MODEL CAPTURES MANIFEST
--partition-width 16 --profile-stages --certificate norm --partial-tile TILE`.
Preserve the alternate tile as an offline option. Both packed geometries
used 28 chunks under the 32 MiB partial-buffer limit. For the 32×64 tile,
the instrumented 102-row sample spent median 0.091 ms in masked fallback,
0.076 ms in the FP64 partial reduction and 0.051 ms in the partial product.
The fallback selected 2,714 of 65,280 words in that sample. The two
largest measured stages together took over three times the partial-product
time. These are single-chunk profiling observations. Selection density
and per-stage timings for the full packed requests remain unmeasured.
The follow-up at `91b19d7bc3cd51dbfca1cef12e484fe7714a0208` profiled
all 28 chunks in each of eight packed cases with `--profile-packed`.
Full-case fallback density was 4.59–4.60%. Sums of instrumented per-chunk
medians were 2.73–2.87 ms for masked fallback, 2.11–2.21 ms for FP64
reduction and 1.39–1.48 ms for the partial product. Event markers and
sampling make these stage sums unsuitable as end-to-end latency.
All packed, reversed and M8 graph checks passed. Use the measured mask
distribution when screening any sparser exact fallback.
[Packed profile receipt](../../benchmarks/results/20261207-ie-025/qsa-exact-packed-profile.json)
[Matched receipt](../../benchmarks/results/20261207-ie-025/qsa-exact-partial-tiles.json)

## R-P30 · Masked QSA dispatch size has limited impact

Revision `dd7121ae9464dff9b9a4cfb212db48e109efe495` held the exact
arithmetic, 32×64 partial tile and sealed M2846/M2853 operands fixed.
At 1, 2, 4 and 8 output positions per program, isolated medians
were 6.967, 6.886, 6.805 and 6.759 ms. All 32 replay cells passed the
independent reference, reversed packing and graph controls. Fallback
masks matched across variants for each device, rank and geometry.
The eight-position variant improved the median by about 0.7% over
four, within the overlapping per-case ranges. Retain four as the
diagnostic default. This fixed-order screen does not establish a
repeatable serving benefit. Reproduce with `--partial-tile 32x64
--profile-stages --profile-packed --masked-items N`.
[Matched receipt](../../benchmarks/results/20261207-ie-025/qsa-exact-masked-items.json)

## R-P31 · Fused exact integer QSA transfer

Radiance revision `4ed56ccb80bd7f337576d8a1269dbc5429c52dc4` screened
the pinned Matrix Hail Mary fused integer kernel from
`8f080388e1cf65b3f629849aa41a97d6a24475b7` on sealed QSA M2846/M2853,
N640/K2048. All eight cases on both R9700s matched the independent
arithmetic, frozen stock controls, reversal and changed/restored M8
graph checks. The raw kernel eliminated the staged experimental
31.88 MiB partial buffer. Peak reported device allocation was
124.00 MiB against 154.92 MiB in the earlier same-fixture tile run.

Isolated fused time was 19.47–20.15 ms against 0.114–0.124 ms for stock
in this run. The earlier exact staged tile took 6.80–6.84 ms.
Keep the fused path as a lower-workspace diagnostic. Its measured
cost rules it out as a serving speedup on this descriptor. Reproduce
with `qsa_exact_operation_panel.py MODEL CAPTURES MANIFEST --mhm-fused`
and the read-only pinned native modules, with the pinned pure Python
reference module staged under the diagnostic package.
[QSA receipt](../../benchmarks/results/20261207-ie-025/qsa-exact-mhm-fused.json)
· [MHM implementation](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/8f080388e1cf65b3f629849aa41a97d6a24475b7)

## Historical backfill queue

- **Host KV capacity and restoration.** The 12 GiB original [unpacked Triton GDN host-resume receipt](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-hostkv-resume.json), revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7`, preserved zero cgroup swap while only 1 of 8 exact comparisons passed. Keep this failure alongside the later scoped restoration receipts. Capacity improvements require exact restoration under the intended workload.
- **Disk-backed Engram and native Quark.** Backfill authenticated reader placement, footprint, operating-profile results and optimization comparisons from the pinned [Qwen4 candidate receipts](../../benchmarks/results/20261204-qwen4-candidate/), including failures and changes in checkpoint, reader and host-memory configuration.
- **Speculation, scheduling and measurement tooling.** Backfill matched draft-width, admission, benchmark and memory reductions from [DFlash2 research](../DFLASH2_OPTIMIZATION.md) and [IE-025 evidence](../../benchmarks/results/20261207-ie-025/). Keep harness cost distinct from service latency and decode throughput.

## R-P32 · Fused exact integer HC-up transfer

Radiance replay revision `71371a2b82abe9e1e6e2749e6c310e38e9ea35d7` and MHM source revision `8f080388e1cf65b3f629849aa41a97d6a24475b7`. On both physical R9700s at authentic layer-1 K256/N8192 and M1737/M1738, all 113,868,800 output words matched the independently certified direct-rounding reference across two retained ranks. Full row reversal preserved the outputs, and aligned stock reproduced the frozen evidence. The isolated eager primitive took 58.22–58.95 ms with a preallocated output versus 0.115–0.134 ms for stock, about 433–514× the stock cost. No graph, serving, or resource-saving claim follows from this replay. Keep the pinned implementation as an offline reference for future lower-cost candidates. Reproduce with `mhm_exact_hc_up.py CAPTURES MANIFEST`, the checksum-verified MHM overlay, and the pinned image and sequential lease in the receipt. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-fused-exact.json)

## R-P33 · Compacted selective HC-up rounding

Implementation and receipt revision `807160d0782a1e75f9d8eea740dfd83ab5ccc4c2`. On the same K256/N8192 M1737/M1738 fixtures and pinned image as R-P32, a BF16-input FP32 GEMM plus FP64 interval and compacted recomputation took 30.29–30.37 ms versus 58.22–58.95 ms in the earlier fused exact run. Matched stock took 0.114–0.124 ms. Both devices and both retained ranks matched every independent word and the packed reversal. Standalone M8 graphs passed original, changed and restored operand/output checks. About 15% of packed outputs went through exact recomputation. The existing cap allows M8 scratch tiles at this width; M128 was rejected before replay. Reproduce with `hc_up_selective_screen.py CAPTURES MANIFEST` under the pinned isolated lease. Preserve this faster offline route and investigate a tighter certified center and bounded wider tiles independently before any serving proposal. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-selective-compacted.json)

## R-P34 · Partitioned HC-up center reduces exact fallback

Implementation and receipt revision `005ee219af442b288fadfe478809d66e475dd89d`. On the same sealed HC-up layer-1 K256/N8192 M1737/M1738 fixtures and image as R-P33, replacing the single FP32 center with K16 BF16-input FP32 partials and an FP64 reduction lowered fallback from 15.0% to about 1.63% of words. Isolated time fell from 30.29–30.37 ms to 20.53–20.94 ms. Matched stock took 0.120–0.125 ms. Both devices and retained ranks matched every independently rounded word, full reversal, and standalone M8 original/changed/restored graph controls. Reproduce with `hc_up_selective_screen.py CAPTURES MANIFEST --partitioned` under the same guarded lease. Preserve the narrower certificate for offline research. The packed timings still include many M8 tile calls and do not qualify integrated serving. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-selective-partitioned.json)

## R-P35 · Bounded M64 tiles reduce exact HC-up packing cost

Implementation and receipt revision `ec7138873fc1d664b76c444b0218a39fa756a0b6`. On the same pinned K256/N8192 M1737/M1738 fixtures as R-P34, increasing K16 partition tiles from M8 to M64 reduced isolated time from 20.53–20.94 ms to 9.64–9.68 ms. Matched stock took 0.120–0.124 ms. Exact fallback counts, all certified output words, packed reversal and standalone M8 graph controls held on both GPUs and ranks. The per-tile FP32 partial bound increased from 4 to 32 MiB, within the existing 32 MiB ceiling. Total peak memory was not measured. Reproduce with `hc_up_selective_screen.py CAPTURES MANIFEST --partitioned --wide-tiles` under the pinned diagnostic lease. Preserve for offline qualification. The remaining stock-relative cost warrants testing whether partial materialization can be eliminated before any live candidate work. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-selective-wide.json)

## R-P36 · Fused wide HC-up center removes materialized partials

Implementation and receipt revision `168e3083012b4f18679392696332f8122665e3b5`. For the authentic K256/N8192 M1737/M1738 HC-up fixtures, the fused K16 center removed the 32 MiB FP32 partial tensor per M64 tile and retained a 4 MiB FP64 center. This describes explicit buffers, with total peak memory unmeasured. Isolated time was 9.33–9.54 ms versus 9.64–9.68 ms for the earlier staged M64 run and 0.118–0.137 ms for matched stock. Fallback counts, all certified outputs, packed reversal and standalone M8 graph replay held. Reproduce with `hc_up_selective_screen.py CAPTURES MANIFEST --partitioned --wide-tiles --fused-center` under the guarded lease. Retain the memory-saving diagnostic. The observed timing gain is small and calls for stage profiling before further arithmetic changes. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-selective-fused-center.json)

## R-P37 · Wider fused HC-up output tiles

Implementation and receipt revision `30c6bf5859a48eb04da57fa9ff81a15ca15477c2`. At M64/K16, changing the fused center output tile from N32 to N64 lowered isolated packed time from 9.33–9.54 ms to 6.36–6.42 ms for the captured weight, and from 10.56–10.71 ms to 8.00–8.06 ms for the layer-4 weight paired with the same operands. Both devices and retained ranks matched the prior exact outputs, fallback counts, reversal and standalone M8 graph checks. The prior N32 timings are separate warmed runs on the same hardware, image and inputs. Explicit partial and center tensor sizes are unchanged. Reproduce with `hc_up_selective_screen.py CAPTURES MANIFEST --partitioned --wide-tiles --fused-center --output-tile 64` and the optional sealed checkpoint sidecar. The isolated path still carries substantial cost relative to stock. [Benchmark receipt](../../benchmarks/results/20261207-ie-025/hc-up-fused-output-tile64.json)

## R-P38 · N128 HC-up output tiling reaches diminishing returns

Implementation and receipt revision `7e45648356815459fd8f80eca90e71fc90b0daa5`. N128 preserved output bits, fallback counts, reversal, and standalone M8 graph checks across the two R9700s and both weight panels. Compared with separate warmed N64 runs, median paired-cell time improved 2.0–2.4% on renderD128 and about 0.1% on renderD129 for both weights. The timing does not establish a repeatable cross-device gain. Keep N64 as the established comparison point and retain N128 for research. Reproduce the R-P37 command with `--output-tile 128`. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-fused-output-tile128.json)

## R-P39 · Matched packed HC-up graph latency

Implementation and receipt revision `b1a883624380c889c4663804807eb42d2976d89c`. Six rotated cycles compared operator-only eager and graph execution for stock and exact N64 on the same K256/N8192 M1737/M1738 original inputs across both GPUs and ranks. Median exact graph was 5.48 ms versus 5.71 ms eager on the captured weight and 6.92 ms versus 7.14 ms on the layer-4 cross-pair. Stock graph was about 0.091 ms for both. Each timed graph matched its own qualified output before and after timing. The graph reduces exact-path latency by about 3–4%, leaving a 61–76× isolated stock-graph gap. Reproduce with the R-P37 options plus `--packed-graph --graph-timing`. Keep the existing path for offline and bounded causal diagnostics. Serving capture, scheduling, collectives and sampling were outside the timing. [Matched receipt](../../benchmarks/results/20261207-ie-025/hc-up-packed-graph-timing.json)

## R-P40 · Historical decode profile with io_uring versus RAM Engram

Receipt revision `40f2015ed9826eeeac9ac7a53f6907d36e6741d7` retains the exact image, token fingerprint, placement flags, and scratch trace locations for three runs per arm. Median profiled wall time was 1.374 s for disk and 1.397 s for RAM. The token-ID digest matched across placements. The small observed difference comes from separate startup sessions and profiler runs. The receipt does not establish a repeatable throughput gain, cold-disk behavior, or a memory saving for this pair. For a rerun, hold the image, checkpoint, token sequence, serving flags and profiler window fixed, toggle only the two Engram configurations in the receipt, and alternate warmed arms. Record unprofiled TPS, NVMe reads and memory separately before making a deployment recommendation. [Paired decode receipt](../../benchmarks/results/20261204-qwen4-candidate/engram-decode-profile-placement.json)

## R-P41 · Exact K-only QSA projection cuts packed research cost

Implementation revision `856e11a04121c17fc1507481f9698d469784c5a9`. On authenticated layer-19 BF16 inputs at M2846/M2853 and K2048, computing the 128 K channels took 1.963–1.976 ms versus 9.764–9.887 ms for the same certified fused-center algorithm over all 640 Q/K channels. Matched stock packed Q/K took 0.109–0.117 ms. The K-only reduction is approximately 5× against the prior algorithm's full-width alternative. A serving route would still need stock Q and ownership handling. Both physical R9700s and both retained rank shards matched the independently certified BF16 K result, including original, changed and restored input in isolated graphs. Reproduce using `qsa_key_projection_graph.py MODEL CAPTURES MANIFEST` with the sealed layer-19 fixture and pinned image. Timing is isolated eager projection only. Preserve this path for testing a capture-compatible ownership mask and layer-11 transfer. [Matched receipt](../../benchmarks/results/20261207-ie-025/qsa-key-projection-graph.json)

## R-P42 · Corrected PIECEWISE prefill reduces matched forward time

On the paired TP2 long-prefix panel at M2846/M2853 with cached input
anchors of 10,880 tokens, retaining the live-QSA metadata boundary and
using PIECEWISE for the surrounding forward reduced the maximum
rank-local CUDA-event time from 681–697 ms to 577–581 ms. Median matched
ratios were 0.837–0.848 across the three placements. Paired request wall
ratios were 0.914–0.983. The wall interval begins after cache priming and
includes decode and request overhead. Both arms use the same QSA seam,
so these are serving-panel measurements for the corrected graph versus
eager prefill and do not isolate the seam's cost. Two measured repeats
per placement followed a warmup, all wire outcomes were exact, and
canonical K was disabled. The comparator, timing patch, image and
normalized configuration identities are in the [receipt](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-live-metadata-latency.json).
Reproduce on the pinned panel with
`--natural --held-qsa-prompt --qsa-owner-audit --timing-repeats 3`.
Retain the repaired graph as a comparison point for live K integration.

## R-P43 · Live canonical K projection and owner assembly cost

The exact layer-11 K projection in the repaired QSA callback takes
1.073–1.188 ms for 1,424 owned rows at K2048/N128. Cloning stock K and
copying the owned rows takes 0.0128–0.0142 ms. The combined CUDA-event
interval is 1.086–1.202 ms per rank, at packed M2846/M2853. Two measured
repeats per placement follow warmup. Wire outcomes, competitive selector
fingerprints, and the exact K seal reproduce the prior control. The
events exclude operand hashes and output certification. This is live
operator cost, with no matched end-to-end speedup or overhead claim.
Reproduce with the pinned PIECEWISE owned-K fixture and
`RADIANCE_QSA_OWNED_KEY_TIMING=1` using
`--natural --held-qsa-prompt --qsa-owner-audit --timing-repeats 3`.
The [timing receipt](../../benchmarks/results/20261207-ie-025/qsa-long-piecewise-owned-key-cost.json)
pins the source, image and matched cutoff reference.

## R-P44 · Cost of the nine-site sealed QSA route

Matched device-only, dual-R9700 PIECEWISE long-prefill runs at packed
M2846/M2853 compared stock with the sealed research bundle. Each
placement ran once for warmup and twice for measurement. Summed owned
projection intervals on the slower rank were 43.87–54.95 ms. Stock
Q/K projections over the packed input took 1.01–1.02 ms in total and
continue to run in the sealed arm. The owned interval measures the
extra projector and excludes reference checks, peer copies and stock
Q/K. Server-forward medians were 576.59–577.42 ms for stock and
770.81–799.64 ms for the bundle, an increase of approximately 34–39%.
Paired request wall increased about 29%. Each arm passed its own
frozen wire control, and tokens differ between arms. The wall
interval also includes generation and request overhead after priming.
These measurements characterize the guarded research implementation.
Retain exactness and isolate admission, copying, and GPU work before
choosing an optimization. Reproduce the two pinned receipts with
`--timing-repeats 3` and the event hooks.
[Measured bundle cost](../../benchmarks/results/20261207-ie-025/qsa-bundle-stock-cost.json)

### R-P45. Grouped exact QSA snapshots improve some forward timings but regress request wall

The TP2 width-three held-history screen grouped input and weight snapshots
and combined the exact Q/K output snapshot. It retained the per-row and
whole-tensor SHA-256 checks and capped each grouped transfer at 16 MiB.
All captured owned K and Q receipts matched the previous sealed run
(excluding generated request IDs), and both runs passed their frozen wire
controls. The two timed repeats per placement do not measure throughput.

| Placement | Sealed forward, ms | Grouped forward, ms | Sealed wall, s | Grouped wall, s |
|---|---:|---:|---:|---:|
| Baseline | 786.1 | 758.0 | 1.062 | 1.151 |
| Swap | 799.6 | 740.9 | 1.064 | 1.103 |
| Later peer | 770.8 | 778.7 | 1.059 | 1.151 |

This measures a change to the sealed experiment. R-P44 is the stock
comparison. A separate instrumented arm spent about 538–544 ms in the
input snapshot interval, which includes waiting for outstanding GPU work.
It cannot be read as memcpy duration or added to forward or GPU timings.
Host input hashing took about 41–73 ms, lookup about 0.04 ms, and peer
copy and check about 1.4–1.6 ms. Keep the original sealed route. The next
timing discriminator should correlate host waits with prior device work
before changing snapshot placement or attempting to optimize copying.

Reproduce from the R-P44 setup with the preserved profiling or grouping
diff, `--timing-repeats 3`, and the corresponding formatter in
`benchmarks/conformance/native/stock_order/`. The grouped fingerprint
utility remains separately testable. This experiment did not repeat
heavy verification observers, qualify a serving path, or change defaults.
[Evidence and manifests](../../benchmarks/results/20261207-ie-025/qsa-bundle-breakdown-and-grouped.json)
· [Profiling diff](../../benchmarks/results/20261207-ie-025/qsa-bundle-breakdown-hooks.patch)
· [Grouping diff](../../benchmarks/results/20261207-ie-025/qsa-bundle-grouped-snapshots-hooks.patch)

### R-P46. Shared diagnostic scratch for sequential prefill placements

The [shared scratch implementation](../../benchmarks/results/20261208-ie-026/layer2-recurrence-shared-scratch.patch)
at `805e15e79c3b50e0ac2e7d8a1c587e907657604d` reuses compatible
observer buffers within the existing 128 MiB per-process cap.
The [request-scoped capture](../../benchmarks/results/20261208-ie-026/packaged-layer2-native-recurrence-inputs.json)
at `240f7922f036d49ab93265d6282e3abe33a9ecdf` verified both
1,424-row spans on both R9700s at packed M2718/M2725. Each write
stamps the placement and each read rejects a stale buffer. Restrict
recurrence capture to the authenticated live request to avoid retaining
a warmup descriptor.

For the verified descriptor, sharing only the five focal Q/K/V/G/beta
destination buffers avoids 11,847,680 bytes of duplicate tensor payload
per rank. This calculation uses BF16 channel widths 1024/1024/2048 and
two FP32 16-channel gates. It excludes state, metadata, allocator
overhead and small tags. The separate-buffer diagnostic previously
hit the cap. The shared live capture preserved existing wire and
fingerprints. Neither peak VRAM nor serving latency was measured.

Reproduce by applying the shared scratch and live-scope patches to
the layer-2 diagnostic and running the pinned two-placement panel
under the guarded lease. The [CPU controls](../../benchmarks/results/20261208-ie-026/check_layer2_recurrence_scratch_cpu.py)
exercise buffer reuse, invalid position, cross-placement overwrite and
preallocation rejection. Retain this for sequential diagnostics. A
concurrent observer needs independently scoped buffers or verified
lifetime management.

### R-P47. MHM group-two removes packed projection drift at higher isolated cost

On both R9700s at packed M2718/M2725 and K2048, the pinned MHM
group-two primitive produced exact placement agreement on all measured
1,424 owned rows of GDN QKVZ (N6144) and all 28 observed main QKV rows
(N4608). The installed stock GEMM reproduced its original outputs and
differed across placements on 102 and 64 GDN words, and 18 and 24 main
QKV words across the two ranks.

| Operation | Installed stock, ms | Group-two, ms | Dual, ms |
| --- | ---: | ---: | ---: |
| GDN QKVZ | 0.539–0.565 | 0.773–0.795 | 0.788–0.804 |
| Main QKV | 0.409–0.443 | 0.588–0.612 | 0.577–0.609 |

Intervals are median GPU event timings across nine repetitions after two
warmups. Stock allocates its result and MHM reuses the result buffer.
These are measured isolated costs. Group-two differs from independent
rounding on 41/393,216 and 22/307,200 screened GDN words, and 8/96,768
and 2/92,160 screened main QKV words. Dual differs more on these same
rows. Retain group-two as a performance and invariance reference.
The strict independently rounded result remains the numerical oracle.
The [screen](../../benchmarks/results/20261208-ie-026/packed-projection-mhm-screen.json)
pins the operands, MHM manifest and image. Reproduce with
`screen_mhm_projection_family.py MODEL GDN_CAPTURE QKV_CAPTURE`
and the pinned overlay from R-P20 under the guarded offline lease.

### R-P48. Sequential channel tiles keep wide exact diagnostics inside the guard

The unsliced K2048/N6144 candidate hit the existing 32 MiB weight buffer
admission limit before execution. Sequential tiles of at most 2,048
output channels pass the original guard using the same fused interval
and exact correction projector. Both ranks match all independently
screened outputs on the authentic GDN QKVZ and main QKV panels.
Both placements and reversed owned row order match for all 1,424 rows.

| Operation | Native stock on the same owned rows, ms | Exact sum of tile medians, ms |
| --- | ---: | ---: |
| GDN QKVZ | 0.314–0.319 | 40.10–42.16 |
| Main QKV | 0.253–0.264 | 28.48–29.30 |

The exact result is about 108–135 times slower for the isolated owned
projection. Each exact tile median uses three GPU event trials after
two warmups. The sum excludes result assembly, graph capture and serving
overhead. Keep this as an offline reference. The
[paired receipt](../../benchmarks/results/20261208-ie-026/packed-projection-wide-exact-screen.json)
preserves the over-cap negative and the bounded alternative. Reproduce
with `screen_exact_projection_family.py MODEL GDN_CAPTURE QKV_CAPTURE`
and the pinned stock operation modules on the guarded diagnostic image.

### R-P49. Certified MHM-004 arithmetic on authenticated IE-026 operands

The staged integer certificate and bounded exact fallback at MHM revision
`5e35f96033e03244c75c5f9dd46b52a48cd31a30` reproduce both authenticated
K2048 descriptors on dual R9700s. The 1,424 owned rows produce 30,621,696
exact words across both ranks and descriptors against the prior exact
implementation, with 150,528 separate CPU direct-rounding checks.
Owned-row reversal, changed peers, offset storage and graph restoration
pass. The default M1 capacity passes the sampled genuine rows. A separate
overflow control explicitly rejects and the earlier MHM held-out
capacity failure remains applicable.

| Operation | Stock owned rows, ms | Staged, ms | Graph, ms |
| --- | ---: | ---: | ---: |
| GDN QKVZ | 0.317–0.321 | 2.428–2.524 | 2.195–2.304 |
| Main QKV | 0.248–0.252 | 1.778–1.799 | 1.575–1.598 |

These are isolated GPU times. The staged GDN and main projections are
roughly 16–17× faster than the exact tile timings in R-P48, and still
about 7–8× as slow as stock. The integer center dominates at 1.61–1.62 ms
and 1.22–1.23 ms respectively. The
[authenticated replay](../../benchmarks/results/20261208-ie-026/mhm004-authenticated-projection.json)
retains source checksums, capacity and rejection controls. Run
`qualify_mhm004_authentic.py MODEL GDN_CAPTURE QKV_CAPTURE` with the pinned
MHM native modules and the authenticated receipt loaders on the same
guarded diagnostic image. Model behavior and serving cost require a
separate integrated experiment.

### R-P50. Eager certified prefill timing on fresh prompts

An exclusive TP2 lane compared stock with staged MHM-004 at only the
marked first prefill for main QKV and layer-4 GDN QKVZ. Decode stayed
stock. Three interleaved repetitions per case followed warmup. Each
response returned 32 generated tokens. There was no prefix-cache reuse.
TTFT includes HTTP and server preparation.

| Input tokens | Stock TTFT, ms | Certified TTFT, ms | Stock output TPS | Certified output TPS |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 102.13 | 104.82 | 15.77 | 15.91 |
| 21 | 104.89 | 105.34 | 15.68 | 16.03 |
| 240 | 112.90 | 113.48 | 15.70 | 15.93 |

The sample is too small to infer a throughput gain. The certified
operation event timings at 240 input tokens are 0.451–0.465 ms for GDN
and 0.360–0.364 ms for main QKV. Explicit prepared storage peaks at
54,859,396 and 41,514,628 bytes respectively. Those byte counts are
per-plan allocations, without a process VRAM claim. The short held-outs
match independent exact tensors. One of three text responses differs
from stock, with deterministic replay in each mode. Reproduce with
`run_mhm004_heldout.py RUN_ROOT` in the explicit diagnostic profile and
validate the [matched receipts](../../benchmarks/results/20261208-ie-026/mhm004-heldout-serving.json)
with `assess_mhm004_heldout.py RUN_ROOT`.

The [unsigned-width rerun](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-heldout-complete-eager.json)
uses the same workload and an independently checked 240-token prefill.
It applies the [width correction](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-coarse.patch)
from MHM-005 `f6dccba03485ac2b3e6cfdbb65fc743b0056bee2` to the older
staged snapshot. The corrected arithmetic has separate
[GPU boundary controls](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-coarse.json).

| Input tokens | Stock TTFT, ms | Corrected TTFT, ms | Stock output TPS | Corrected output TPS |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 102.94 | 104.32 | 15.79 | 15.83 |
| 21 | 104.93 | 104.83 | 15.76 | 15.56 |
| 240 | 113.98 | 117.06 | 15.61 | 15.49 |

At 240 rows, corrected operation timings were 0.451–0.456 ms for GDN
and 0.352–0.369 ms for main QKV. Prepared bytes were unchanged.
The exact oracle uses separately bounded 128-row chunks and 2,048-column
tiles. The stock-versus-corrected text difference on the 20-token case
reproduced. The measurements cover fresh eager TP2 prefill only, with
stock decode. The runs do not isolate a cost for the unsigned change.

For independent follow-up candidates, see the
[MHM-005 catalog at its final research head](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/bd12372c60945a5b024e1fe5c3e6370f41e19552/docs/diagnostics/MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md).
Its K128 exact center, sparse and compact variants, and exact packed
W4A16/W4A4 references were screened separately on the workstation.
Only the unsigned coarse L1 correction was transferred into this
serving comparison. Other variants require matched authentic-operand
qualification before making a serving claim.

The corrected [PIECEWISE follow-up](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-heldout-complete-piecewise.json)
passed the same three independent projection checks. Median matched
graph TTFT differences were +1.94, +28.86 and +0.12 ms at 20, 21 and
240 tokens. Stock and certified output rates were 19.79–20.24 and
19.80–20.18 TPS. Graph callbacks may reauthenticate wrapper weights,
and the request-level TTFT includes that work. These measurements
neither isolate callback overhead nor establish graph/eager parity.

### R-P51. Prepared MHM-005 exact projections on authentic rank inputs

The [matched ai-deploy receipt](../../benchmarks/results/20261208-ie-026/mhm005-authenticated-prepared.json)
uses the corrected nine-product, sparse and compact K128 plans at M8
and M1424. Every plan matched the independent exact route through
eager and device-local graph checks. The two R9700 ranks ran
sequentially. At M1424 GDN, sparse eager took 1.77–1.87 ms versus
1.98–2.01 ms for nine-product, while graph timings were 1.79–1.95
versus 1.79–1.85 ms. Main QKV was near-neutral and varied by rank.
Compact reduced per-plan workspace by 34,991,904 bytes for GDN and
26,243,928 bytes for main QKV, with measurable overhead in some
cells. It remains an explicit memory choice. Do not combine these
isolated results with earlier surrogate timings into a serving gain.

In [packaged PIECEWISE TP2 serving](../../benchmarks/results/20261208-ie-026/mhm005-packaged-prefill-tp2.json),
the installed K128 paths repeated their own wire and matched the earlier
mounted graph controls for all three prompts. Median matched TTFT
differences were +22.34, +1.09 and −0.01 ms. Decode stayed stock at
19.77–20.18 TPS in the certified arm. The isolated workspace comparison
and the request-level timing use different scopes. Profile graph
weight authentication and prefill separately before attributing the
20-token increase.

### R-P52. Span-guarded exact M1 projection on authentic rank inputs

The [ai-deploy M1 receipt](../../benchmarks/results/20261208-ie-026/mhm005-authenticated-exact-m1.json)
compares the span-guarded candidate to prepared K128 on identical
authenticated rows. Median isolated eager latency improved from
76–81 to 55–58 µs for GDN and 72–74 to 44–45 µs for main QKV.
Graph medians improved from 60–63 to 57–59 µs and from 54–56
to 46–47 µs respectively. All 150,528 tested words agreed with the
independent arithmetic, and the separate span rejection control
passed. Sustained live M1 and speculative verifier use still require
a common numerical contract and explicit admission qualification.

### R-P53. Exact owned-row replacement in padded HC decode

The [isolated rank-device screen](../../benchmarks/results/20261208-ie-026/qwen4-hc-owned-row-screen.json)
runs the stock packed M20 projection and replaces the low-rank K8192/N256
slice for the sole owned row with the existing exact tiled M1 output.
Both ranks matched the rounded reference at row indices 0 and 19.
Nonowned rows, injection and alignment padding were bitwise unchanged.
Changed and restored input controls passed under graph replay.

Complete eager operation took 0.066–0.076 ms versus 0.042–0.048 ms for
stock. Complete graph replay took 0.045–0.046 ms versus 0.023 ms stock.
The full exact M20 tiled path measured 0.287–0.290 ms in a separate
screen. The owned-row approach reduces exact work while adding latency
to stock. These isolated results support experimenting with a guarded
single-owner decode route. They do not establish end-to-end serving
parity, scheduler compatibility, or a throughput improvement.

### R-P54. Warm installed Qwen4 certified-prefill cost

The [paired eager TP2 run](../../benchmarks/results/20261208-ie-026/qwen4-packaged-warm-cost.json)
used image `sha256:78ce0628f83efc2708978d64b37a9f29367f7238259d5342507573558c97c9be`
with four excluded warmup calls and four measured calls per arm.
Each request used the same 58-token prompt and 48 output tokens.
Median TTFT was 104.57 ms stock and 113.66 ms certified. Output rates
were 15.88 and 15.97 TPS. Median wall times were 3.064 and 3.054 s.
These are measured request-level differences for a single prompt.
They establish neither a decode speedup nor a general serving cost.

The certified projection events measured roughly 0.140–0.141 ms for
main QKV and 0.116–0.121 ms for GDN QKVZ across the two ranks. The
reported per-site temporary sizes were 31,586,164 and 41,995,636
bytes. These sizes cover the prepared workspace plus result, rather
than peak GPU memory. The GPU event times cover the recorded
projection scope, which is distinct from TTFT. These measurements
do not attribute the remaining request overhead.

Reproduce with the [guarded runner and assessor](../../benchmarks/results/20261208-ie-026/check_qwen4_packaged_warm_cost.py)
against the same image and TP2 manifest. Compare per-site receipts
before using the data, and retain the opt-in descriptor boundary.
See R-P51 and the linked MHM-005 catalog for the exact projected
arithmetic and isolated scheduling comparisons.

### R-P55. Stock one-row FULL decode on the repaired Qwen4 package

The [matched graph-cost receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-graph-cost.json)
uses the same packaged image, TP2 placement, FP8 cache, prompt of 58
tokens and output length of 48 for both arms. Stock eager ran before
stock FULL_DECODE_ONLY under a single guarded lease. Both arms had
two excluded warmups and four measured requests. Native telemetry
accounted for all 188 FULL decode iterations and four eager prefills
in the measured FULL arm.

Median output throughput moved from 15.85 to 47.50 TPS, and median
request wall time from 3.067 to 1.087 s. Median TTFT moved from
107.78 to 101.45 ms. The device-wide VRAM snapshots before and after
each arm were stable at 16,218 MB per GPU for eager and 15,791 MB
and 15,727 MB for FULL. These snapshots do not measure peak or
graph allocation directly. The observed speedup is integrated
serving for this short, non-speculative stock configuration.
It does not attribute a speedup to exact arithmetic or establish
concurrent, speculative, long-context, or production capacity.

The [stock graph parity receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-full-telemetry.json)
separately verifies returned IDs and scores against eager on four
task-and-temperature cases with runtime dispatch observed.
Reproduce the timing with the [stock graph cost harness](../../benchmarks/results/20261208-ie-026/check_qwen4_packaged_stock_graph_cost.py)
on the pinned image. Use the recorded one-row FULL decode capture
and eager prefill, and review startup and memory gates on the same
hardware before expanding capture sizes.

### R-P56. Certified prefill cost with stock FULL decode

The [paired TP2 receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-cost.json)
compares stock and certified eager prefill on the same installed
derivative, with stock one-row FULL decode in both arms. The test
alternated arms, excluded four warmups, and measured four requests per
arm at 58 input and 48 output tokens. Native telemetry accounted for
all 12 eager prefills and 564 unpadded FULL iterations across warm and
measured requests. Both ranks attested the installed projection paths.

Median TTFT was 107.79 ms stock and 106.46 ms certified. Median output
throughput was 45.02 and 46.10 TPS, and wall time was 1.150 and
1.125 s. This is a bounded request-level cost measurement. Four
measured calls per arm on one prompt provide insufficient evidence of
a throughput improvement. R-P55 separately isolates the stock graph
speedup. No peak memory or concurrency comparison was taken here.

Reproduce with the [derivative build manifest](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-build.json)
and the [warm cost checker](../../benchmarks/results/20261208-ie-026/check_qwen4_packaged_warm_cost.py)
using the same TP2 manifest, exclusive scheduler geometry and
`--assess --full-decode` to require native replay telemetry. The
[separate answer panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-holdouts.json)
contains the eager-to-FULL wire comparisons. This timing task did
not compare output logits.

### R-P57. Output-tiled certified prefill with TP1 FULL decode

The [matched TP1 cost panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-warm-full.json)
alternated stock and certified prefill on the same installed image.
Both arms used one R9700, the same 58-token prompt, and 48 output
tokens. After four warmups, four requests per arm were measured.
Runtime telemetry verified 12 eager prefills and 564 unpadded single-row
FULL decode iterations including warmups. Certified projection receipts
verified both output tiles at each of the two sites.

Stock versus certified medians were 83.19 versus 84.01 ms TTFT,
47.87 versus 50.10 output TPS, and 1.064 versus 1.024 s wall time.
The short matched panel found similar cost within the measured run.
A single prompt and four measurements per arm cannot establish a
speedup. Timing and correctness use separate gates. The
[TP1 parity panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-full.json)
verified the independent arithmetic and eager response match.

Use the [pinned build and manifest](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-build-and-weights.json)
and the [same warm-cost harness](../../benchmarks/results/20261208-ie-026/check_qwen4_packaged_warm_cost.py)
with `--assess --full-decode --tp-size 1`. The device-wide post-panel
VRAM snapshot is distinct from peak or per-arm allocation.

### R-P58. Isolated TP1 one-row FULL decode on natural prompts

Evidence revisions `e3406c5175a8904c0174537cc4a8662e532a6f0c` and
`e61182803970625a41ca20f7ae3646a901320437`. This integrated screen
used the same installed Qwen4 image
`sha256:48d45ed6b5343263e68b0109d1f62c2119398c5e764614283f696c6cc9606155`
on one R9700 with 49- and 58-token prompts, 48 streamed output tokens,
one active sequence, and no speculation or prefix caching. The FULL
profile kept prefill eager and used captured stock one-row decode.

| Prompt | Stock eager / FULL output TPS | Certified eager / FULL output TPS | Stock eager / FULL TTFT (ms) | Certified eager / FULL TTFT (ms) |
| --- | ---: | ---: | ---: | ---: |
| C# duplicate | 26.96 / 62.73 | 26.87 / 62.48 | 107.95 / 83.38 | 112.71 / 85.16 |
| Transaction retry | 26.98 / 62.57 | 27.02 / 62.54 | 104.32 / 82.38 | 111.68 / 84.31 |

The comparison is graph execution versus eager within each
arithmetic mode. It provides no measurable improvement attributable
to enabling certification. Each latency/throughput cell is the median
of two streaming requests, and the graph and eager runs occurred in
separate sessions with different startup/warmup schedules. Treat the
magnitude as a serving screen. Same-arithmetic token IDs and returned
logprobs matched on the separate greedy and fixed-seed parity calls.
Native telemetry counted 24 eager prefills and 872 one-row FULL steps.
No peak-memory savings or concurrent/speculative gain was measured.
Repeat matched warmups and alternate graph mode across sessions before
using these timings as a production estimate.

Use the [same package manifest](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-build-and-weights.json)
and the [natural qualification commands](../numerical-assurance/MODEL_QUALIFICATION.md).
The [eager receipt](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-natural-paired.json)
and [FULL receipt](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-natural-full.json)
contain per-call timings. Preserve the one-row FULL path as an
isolated candidate subject to the existing review gates.

## R-P59 — Current AMD Qwen4 TP2 stock width-three serving comparison

The repaired AMD Quark MXFP4 package at source
`1be1a03efc75c52f53691730d32c1d0f0b8fc30f` was compared with the
retained stock width-three DFlash2 profile on two R9700s. Both used FP8
KV, an FP8 drafter and BF16 disk Engram. Request and output token
fingerprints matched. Each shape had one warmup and two measured waves.

| Prompt / concurrency | Current / historical decode TPS | Current / historical aggregate TPS | Current / historical TTFT |
| --- | ---: | ---: | ---: |
| 2048 / 1 | 114.02 / 157.03 | 89.96 / 113.06 | 0.309 / 0.323 s |
| 7168 / 2 | 96.66 / 115.96 | 70.80 / 75.06 | 2.169 / 2.173 s |

This is an integrated serving regression screen across two package
revisions. The 2K decode rate was 27.4% lower. The retained counters
show stable warmed draft acceptance and zero preemptions in both
current shapes. The comparison does not isolate a kernel or imply a
causal source change. Numerical archive agreement remains unresolved.

Use the [matched performance receipt](../../benchmarks/results/20261208-ie-026/qwen4-amd-dflash3-a08-stock-performance.json)
for exact inputs, runtime options and per-wave measurements. Use the
[A08 correction inventory](../numerical-assurance/IE026_A08_INTEGRATION.md)
for admission and numerical applicability before another serving run.

## R-P60 — Stock AMD Qwen4 2K crossover and session variability

A sequential A/B/B/A crossover held the TP2 AMD MXFP4 configuration
fixed at 2,048 input tokens, 128 output tokens, concurrency one, FP8
KV, FP8 DFlash2 width three, and BF16 disk Engram. Each session had
a fresh compile-cache volume, one warmup and two measured requests.

| Arm | Image | Warm decode TPS |
| --- | --- | ---: |
| A1 | Historical | 115.48, 112.70 |
| B1 | Current | 112.75, 108.56 |
| B2 | Current | 114.30, 114.68 |
| A2 | Historical | 154.09, 154.01 |

All prompt and output fingerprints matched their archives. One A2
request made 99 instead of 96 verifier proposals with 96 accepted in
both cases. A2's second request matched the archived counters and
remained fast. Both prior and current images can be slow. The earlier
high baseline reappeared in one historical session. The crossover
cannot separate an image interaction from session-dependent behavior.

The [receipt](../../benchmarks/results/20261208-ie-026/a11-stock-abba.json)
retains exact image and wave identity. Next capture matched slow and
fast runs on the historical image with correlated target/draft graph
launches, chosen collective route and clocks aligned to the measured
decode interval. Counter and snapshot evidence alone do not establish
a device-kernel cause.

Archived server histograms localize the historical-image gap to repeated
decode intervals. In A1 and A2 repeat two, each engine reported 33 draft
rounds, 99 proposed tokens and 96 accepted. Server decode totaled 1.12734 s
in A1 and 0.82511 s in A2. Of the 33 inter-output intervals, zero in A1
and 24 in A2 were at most 25 ms. Queue time was 35 and 45 µs respectively.
Prefill took 302 and 305 ms. The server and client both saw the speed
difference. The archive has post-wave GPU snapshots, host memory samples
and startup logs, but lacks decode-aligned clocks, physical I/O counters
and attributed target, draft or collective timings.
[Per-wave histogram deltas and source hashes](../../benchmarks/results/20261208-ie-026/a11-stock-abba-server-decode.json)

For the next matched historical-image windows, apply the
[opt-in clock patch](../../benchmarks/results/20261208-ie-026/serving-capacity-decode-clocks.patch)
to a private copy of the archived capacity runner with SHA-256
`8d7e47d0f63448cc0c269fdd1ad1e3487cf78c806a131132936295e6969cc3d9`.
Make [telemetry.py](../../benchmarks/bin/telemetry.py) available on the
runner's Python import path. On ai-deploy the two discrete cards in
these archives use `--clock-pci 0000:03:00.0 --clock-pci 0000:06:00.0`.
Verify BDF ownership for each run. The existing scheduler sampler reads
sysfs graphics and memory frequencies in Hz at its nominal 200 ms cadence.
Each retained read begins and ends between the first and last streamed
output chunks on the same host monotonic clock. A request without such a
sample fails the clock check. Use identical sampling in both comparison
arms. Sparse driver-reported clocks can identify a correlation. Attributing
the residual to target, draft, collective or Engram execution requires
separate timing evidence.

## R-P61 · Authenticated merged PLE K/V stock baseline

The [matched isolated replay](../../benchmarks/results/20261208-ie-026/a12-layer1-ple-projection-replay.json)
at driver revision `c09b1708` measures the unquantized BF16 K2048/N10240
projection on both gfx1201 devices. It uses the unchanged merged
checkpoint weights and the exact packed synthetic-request inputs.
The native projection reproduced all frozen output fingerprints across
the full 2,164-token focal prompt. At M2164 the per-rank median was
0.701–0.717 ms. At M2292 it was 0.749–0.753 ms. Each cell used three
warmup launches and nine measured GPU-event pairs. Input transfer,
fingerprinting, gate, convolution and model serving are outside the
timed interval.

These are stock timings for a future candidate comparison. The mixed
geometry had 3,036 differing K words and 1,063 differing V words
despite identical focal inputs. Future exact candidates need paired
timing in these geometries, held-out descriptors, and separate
end-to-end evidence. Reproduce with
`replay_layer1_ple_projection.py FROZEN CAPTURE --rank N --device N --model CHECKPOINT --time-stock`
inside the guarded diagnostic lease using the pinned model and image.

## R-P62 · Certified HC-up transfer to three current checkpoint sites

The [matched operator receipt](../../benchmarks/results/20261208-ie-026/a12-hcup-certified-family-screen.json)
at driver revision `0730637a` transfers the R-P37 K16/N64 interval
backend to authentic K256/N8192 layer-one MLP, layer-two attention
combine, and layer-two MLP operands. Both ranks matched the complete
focal output across M2164/M2292 and full packed row reversal. All
independently checked disputed and held-out values matched. Frozen
stock outputs were reproduced before timing.

Median warm eager GPU-event time was 6.54–7.56 ms for the certified
operator and 0.149–0.163 ms for stock across the measured cells.
Each cell used three warmups and eight alternating paired launches.
This extends applicability of the earlier isolated exact kernel.
The different input geometries preclude a speedup claim against
R-P39. The measured overhead is operator-only. Use a guarded paired
prefill measurement before inferring a TTFT or serving cost. Reproduce
with `replay_qwen4_attention_hc_up.py CAPTURE --model CHECKPOINT --site SITE
--rank RANK --device DEVICE --verify-full-history --full-intervention-plan
--matched-pair --screen-partitioned-exact` in the pinned image.

## R-P63 · Certified main QKV at full packed prefill geometry

The [paired operator screen](../../benchmarks/results/20261208-ie-026/a12-layer3-qkv-full-certified.json)
at driver revision `d3cbaf4a` uses the installed STAGED backend on the
authentic rank-local K2048/N4608 projection inputs. The two gfx1201
ranks independently matched every focal output word against the
independent exact route over 2,164 rows in both M2164 and M2292.
Native stock replay reproduced all live stock output hashes.

| Operator | Warm GPU-event range across cells |
| --- | ---: |
| Stock packed projection | 0.371–0.405 ms |
| Certified 128-row tiles | 2.45–2.71 ms |

Each cell recorded three samples per implementation. The ranges use
the final two samples. The certified path padded the packed input to a
128-row multiple and allocated 32.64 MiB of prepared workspace per
rank. Timing included tile launches and copying the result. It excluded
the initial input padding and plan construction. The receipt retains
first-use measurements separately. The test used image
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`;
the measured cost is for one isolated operation.

Reproduce with `replay_layer3_packed_qkv.py CAPTURE CHECKPOINT --rank RANK
--native --screen-certified` inside the guarded diagnostic lease. This
extends the Matrix Hail Mary backend to the live captured packed inputs
and is separate from its synthetic timing panel. The later
[live intervention](../../benchmarks/results/20261208-ie-026/a12-layer3-qkv-live.json)
verified attention parity on the matched witness. Integrated serving
score parity and timing remain separate gates.

## R-P64 · Whole-projection CPU oracle for BF16 diagnostics

The [complete CPU reference](../../benchmarks/results/20261208-ie-026/a12-layer2-attention-dense-cpu.json)
at revision `9c402da4` checked the 2,164 × 8,192 focal output of one
Qwen4 layer-two attention HC-up projection at K256. The single-thread
pass used 16-row tiles and a 1 GiB address-space limit. It took 2.32 s
and peaked at 139,108 KiB RSS on ai-deploy. Outward-rounded binary64
bounds certified 17,727,486 BF16 words. The independent integer dot
resolved the remaining two. The dense hash matched the prior read-only
live GPU shadow across both ranks and admitted geometries.

This is a diagnostic efficiency result. It avoided another GPU capture
for this question using existing authenticated operands and a retained
candidate digest. No matched elapsed-time comparison was made against
another CPU oracle, and serving speed was outside the measurement.
Use the [reference driver](../../benchmarks/results/20261208-ie-026/certify_layer2_hc_dense.py)
with the pinned model, original private operand and sealed plan. Start
with 16 focal rows, then use the full 2,164. Record the BLAS build, thread
count, memory limit, exact fallbacks and candidate operand custody for
each new descriptor. The [contract](../numerical-assurance/NUMERICAL_CONTRACTS.md)
explains the difference between full certification and sparse repair.

## R-P65 · Staged integer center for checkpoint-backed HC-up diagnostics

On workstation R9700 GPU 0, the staged nine-product integer center shortened the
complete certified BF16 projection on deterministic synthetic activations and
two authentic AMD checkpoint weights. Both experimental routes matched every
word of the independent dense CPU reference. Six alternating warm GPU-event
measurements included input packing, certificate evaluation and exact fallback.
Weight preparation and persistent workspace allocation were outside timing.

| Layer 2 site | Rows | Earlier partitioned K16/N64 | Staged K128 center | Stock linear (speed control) |
|---|---:|---:|---:|---:|
| Attention | 2,164 | 15.564 ms | 2.963 ms | ~0.4 ms |
| Attention | 2,292 | 16.684 ms | 2.946 ms | ~0.4 ms |
| MLP (held-out weight) | 2,164 | 15.911 ms | 2.966 ms | ~0.4 ms |

The staged path adds 135.25–143.25 MiB of int64 output-shaped workspace at
these geometries. All use K256/N8192 and synthetic BF16 inputs, seed 265701.
The speedup is over an earlier experimental exact implementation. Stock was
faster. Live activations, model throughput and other descriptors require their
own measurements. See [raw timing samples, hashes, controls and provenance](../../benchmarks/results/20261208-ie-026/a12-workstation-hcup-candidate-screen.json)
and the [screen driver](../../benchmarks/results/20261208-ie-026/screen_hcup_bounded_center.py)
at Radiance revision `1f405ff0`. For reproduction, use the pinned checkpoint and
workstation stack in the receipt, run the screen with `--backend mhm-staged`
on the specified physical GPU, and preserve the preflight and dense oracle.
The K256 application reuses [Matrix Hail Mary !108](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/108)
at `bd12372c60945a5b024e1fe5c3e6370f41e19552`; consult its catalog for the
underlying algorithms. Evaluate restored graphs, bounded workspace and authentic
serving operands before proposing integration.

The opt-in [prepared adapter](../../benchmarks/conformance/src/qwen_r9700_lab/hc_up_staged.py)
accepts an explicit workspace budget (tensor payload bytes, excluding caller
buffers, allocator and graph overhead). Each plan assumes immutable weights
and serialized calls on one stream. Research kernels must be separately
available on the Python path. The adapter reserves room for every repair ID.
A [restored-graph test](../../benchmarks/results/20261208-ie-026/check_hcup_staged_graph.py)
captured once and replayed two synthetic inputs in A/B/A order, poisoning
the destination on every replay. The 64-row attention plan and 129-row MLP
plan (52-row tiles, including a partial last tile) matched all CPU-certified
words on every replay. The 12 MiB MLP budget consumed 12,519,652 payload
bytes. [Hardware receipts](../../benchmarks/results/20261208-ie-026/a12-workstation-staged-restored-graph.jsonl).
The earlier timing table measures the original screening driver; the reusable
adapter also moves tile buffers and has a different allocation policy.

Production-scale synthetic shapes subsequently passed the same A/B/A restored
graph gate on both full and 48 MiB tiled plans. The latter uses 377 rows per tile
and 50,217,052 payload bytes at all three shapes. Full plans use 257,494,756
bytes at M2164 and 272,341,732 bytes at M2292. These medians are from six warm
measurements per arm. The transfer column includes pinned host input upload,
projection, full output download and synchronization. KFD counters verified
that the process held VRAM on GPU 0 alone at every reported timing boundary.

| Site / rows | Full graph (ms) | Tiled graph (ms) | Original exact beside tiled (ms) | Tiled graph with transfers (ms) | Original exact with transfers (ms) |
|---|---:|---:|---:|---:|---:|
| Attention / 2164 | 2.718 | 2.472 | 15.339 | 4.093 | 17.773 |
| Attention / 2292 | 2.871 | 2.912 | 16.227 | 4.559 | 18.229 |
| Held-out MLP / 2164 | 2.774 | 2.484 | 16.492 | 4.042 | 17.523 |

Full and tiled plans were measured sequentially, each alongside the original
exact route. Small differences between them should be treated cautiously.
The smaller plan recovered 198–212 MiB of scratch while retaining exact output
on these inputs. An earlier workstation pressure guard stopped the confirming
run after both attention cases. The held-out row was measured after pressure
subsided. [Geometry driver](../../benchmarks/results/20261208-ie-026/qualify_hcup_staged_geometry.py)
and [complete observations](../../benchmarks/results/20261208-ie-026/a12-workstation-staged-geometry.json).

### Matrix cross-reference — layer-2 GDN sparse K64

On workstation R9700 GPU 1, both the sparse candidate and the existing K64
comparator matched 54,755,328 independently certified BF16 words per route
across the two checkpoint rank shards, synthetic activations at M2164 and
M2292, and graph relocation and restoration. Sparse improved graph timing by
2–4% against the experimental comparator. Eager results were mixed and the
control drifted. Full operation ranges were 2.865–3.445 ms for sparse,
2.918–3.626 ms for the comparator and 0.453–0.515 ms for stock. Sparse added
about 65–66 KiB of metadata and increased repair work. Keep K64 as the
comparator for authentic operand replay. End-to-end throughput remains
unmeasured. [Matrix implementation and receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/141ddc32c1c84902441ca1d4568f93a8b9609c0e/benchmarks/results/20261211-ie026-layer2-gdn-sparse)

## R-P66 · Fused GemmaRMSNorm for the retained Qwen3.8 rows

On ai-deploy's dual R9700s, the 5,120-wide fused FP64 operation matched
the serial focal row and every independently rounded FP64 panel word
at M1, M4 and M8, including relocated rows. The returned BF16 residual
matched throughout. Fixed FP32 was invariant on the focal row and
disagreed with the serial reference by one word.

| Eager operation | Median range across both ranks and all three shapes |
|---|---:|
| Stock native IR | 41.74–43.89 µs |
| Explicit FP64 reference | 56.08–64.13 µs |
| Fused fixed-row FP64 | 11.94–12.05 µs |

The comparison uses retained Qwen3.8 operands, nine alternating warm
samples and 96 operations per sample. It includes dispatch and output
allocation and excludes fixture row selection. The kernel writes the
normalized and residual outputs in one launch. Peak allocator savings,
graph cost and serving throughput remain unmeasured. Use the same
pinned image and guarded GPU assignment. Run the
[replay driver](../../benchmarks/results/20261208-ie-026/replay_qwen38_norm17.py)
with the sealed operand capture and `--timing`. See the
[matched timings](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-timing.json)
and [numerical control](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-fixed-row.json)
at revision `d543d999`. Evaluate graph and full-model parity before
promoting the operation beyond the experimental descriptor.

## Historical Qwen4 stock image with decode-aligned clocks

Two fresh sessions repeated the historical AMD Quark MXFP4 TP2 image
with FP8 KV, FP8 DFlash2 width three, BF16 disk Engram, and the same
2048-input / 128-output single-request corpus. After one warmup per
session, measured decode rates were **115.75 and 115.46 TPS** in A1
and **118.51 and 117.67 TPS** in A2. All measured prompt and output
fingerprints matched the corresponding archived crossover requests.
All current waves accepted 96 of 96 draft tokens. Three of four waves
differed from their archive's proposal or verification counters.

Each measured wave had five complete samples during decode. Median
graphics clocks were 3.102–3.111 GHz at PCI 0000:03:00.0 and
3.081–3.102 GHz at PCI 0000:06:00.0. Both memory clocks read 1.258 GHz.
These observations characterize the slower mode with sustained high
reported clocks. The historical 154 TPS mode did not recur, so the
comparison cannot rank clocks against device work, collectives, or
storage as the explanation for the speed difference. Preserve both
the exact clock observations and the frozen fast archive for a
future trace with phase attribution.

[Clock results](../../benchmarks/results/20261208-ie-026/a12-stock-decode-clocks.json)
and [receipt grader](../../benchmarks/results/20261208-ie-026/assess_stock_decode_clocks.py).

The server metrics confirm the new slow samples were slow within
decode. All four waves completed 32 speculative rounds in
1.072–1.100 seconds of server decode. Zero of 128 inter-output
intervals were at most 25 ms. The two archived fast waves completed
33 rounds per wave in 0.825 seconds, with 24 of 33 intervals at most
25 ms in each. Queue time stayed below 46 µs and prefill was
0.305–0.332 seconds across these six waves. Startup logs reported
PYNCCL for the TP and EP groups, the same io_uring Engram configuration,
and the same rounded graph capture time and memory. The startup
messages describe configured routes. Request-level graph and collective
timings are still needed to explain the recurring per-round difference.

### Phase-attribution preflight

The historical image `sha256:cf476bed24357598ee2396811dfe8029053cab49c12b074b07eae082b073f0e8`
contains `/usr/local/bin/rocprofv3` and the ROCm SDK profiler
libraries under Python site-packages. A CPU-only container using
that image ran `rocprofv3 --help`, which exposes kernel dispatch,
HIP graph launch, HIP event and ROCTx tracing, including bounded
collection periods. The root filesystem was read-only, the
network was disabled, and no GPU device was passed through.

The same image reports PyTorch `2.14.0+rocm10.1.0`, HIP
`7.16.26385`, and Kineto available. A bounded CPU profiler smoke
recorded `aten::add`. The device-less container exposed CPU
activity only. GPU activity and graph-to-kernel attribution
remain unverified. The packaged vLLM profiler router supports
`/start_profile` and `/stop_profile` when profiling is configured,
including per-session iteration limits and delayed collection.

For a guarded trace, first use the existing 2K/C1 request with
profiling disabled and an unchanged graph, target and drafter
configuration. With the same image and loopback-only binding,
use bounded CPU and GPU profiling around the decode rounds.
Verify the profiled request's exact prompt/output IDs and counters
against the unprofiled arm. Check per-rank graph correlations and
whether collective kernels can be identified before assigning
time to any stage. If Kineto does not retain graph correlation,
the already packaged ROCm profiler is the fallback. Preserve
profiling overhead separately from the unprofiled TPS. A slow-only
trace can characterize the slow path. Attributing the historical
gap requires a fast trace or a matched intervention that changes
the observed decode regime.

### Historical fast mode recurred during bounded profiler qualification

The same historical image produced 157.14 TPS on warmup and 158.10
TPS on the measured unprofiled request. Decode-aligned graphics
clocks had per-card medians near 2.73 GHz with 1.258 GHz memory
clocks. Both the previous slow session and this fast session had a
2K request with the same corpus, 32 speculative rounds and 96/96
accepted tokens. The faster session ran at lower sampled graphics
clocks, which rules out a simple low graphics clock explanation
for the measured slow session.

Bounded Kineto capture covered four decode rounds on both ranks.
Each trace retained 7,872 GPU kernel events, 380 identified NCCL
kernels and eight HIP graph launches. Four launches were inside
the target execution annotations. The other four need independent
draft attribution. The NCCL kernel duration sum was 9.33 and
9.61 ms per rank across the four rounds. These durations can
overlap other GPU work and do not measure exposed collective
time. The traced request retained exact prompt and output IDs,
but dropped to 122.07 TPS and recorded 33 rounds, with 99
verified and 96 accepted. Treat its timings as perturbed. An
instrumented fast-versus-slow comparison still needs a lighter
observer and matched counters.

The experimental endpoint was restored, passed health and
streaming checks, and released the guarded lease. The
[trace receipt](../../benchmarks/results/20261208-ie-026/a12-stock-kineto.json)
preserves raw trace fingerprints and clock observations. Raw traces
remain in the private ai-deploy run directory named in the receipt.

### Native iteration timing reproduced both decode modes

Two fresh sessions on the historical image used the packaged
`--enable-logging-iteration-details` option. There was no Kineto
session. Two measured requests per session matched the corresponding
request in the other session in prompt IDs, output IDs, draft
counters, and zero preemptions and cached prompt tokens.

| Session | Decode TPS | Median four-token GPU iteration | Server decode |
| --- | ---: | ---: | ---: |
| A1 slow | 113.84–117.25 | 31.31–31.33 ms | 1.083–1.116 s |
| A2 fast | 153.28–157.86 | 19.91–19.96 ms | 0.805–0.829 s |

The worker places nonblocking stream events immediately before
target execution and after sampling and draft submission. The
11.35–11.41 ms median difference therefore appears inside that
span, which can include gaps while the host submits work. It does
not apportion time among target, draft, and communication. The
grader groups records by the isolated request's 2048-token
prefill, since completed GPU timing records may be delivered by
the following engine step. Logged four-token iteration counts
and speculative round counters are retained separately.

A first split can reuse this timer with an additional stream
event between target execution and sampling. That distinguishes
the target region from the combined sampling/draft region with
less instrumentation than the perturbed Kineto capture. Compare
both paired modes with the exact counters and validate the
extra event against the original two-event span.

[Iteration receipt](../../benchmarks/results/20261208-ie-026/a12-stock-iteration-timing.json)
and [grader](../../benchmarks/results/20261208-ie-026/assess_stock_iteration_timing.py).

### One additional stream event localized the decode gap to target execution

The historical image reproduced both modes with a source-fingerprinted,
read-only diagnostic overlay adding one event when target execution
returns. The grader joins records by worker iteration index and
checks each split against the original full event interval.

| Session | Decode TPS | Median target span | Median sampling/draft span |
| --- | ---: | ---: | ---: |
| A1 slow | 115.47–117.03 | 27.53–27.60 ms | 3.314 ms |
| A2 fast | 155.14–158.82 | 16.23–16.37 ms | 3.326–3.327 ms |

The target span accounts for the approximately 11.3 ms gap for
the first matched measured pair. Prompt and output IDs matched
for both pairs. The second pair differed in speculative counters.
The target interval includes host submission and can include
collective time. The observation still needs a target-internal
split to distinguish graph replay and device work from host
Engram retrieval and submission delay.

[Phase receipt](../../benchmarks/results/20261208-ie-026/a12-stock-phase-split.json)
and [diagnostic overlay](../../benchmarks/results/20261208-ie-026/iteration-timing-phase-split.patch).

### Target graph timing characterized the slower mode

With read-only diagnostic overlays on the historical image, two
fresh sessions yielded 113.06–116.79 TPS. The per-wave median
target span was 27.32–27.38 ms. Within that span, 0.84–0.90 ms
preceded the FULL graph replay call, 26.43–26.53 ms was inside
the graph replay span, and 0.005 ms followed it. The grader
verified reconciliation with the existing target timing for
each retained four-token iteration. All four prompt and output
fingerprints matched the preceding experiment, with speculative
counters matching in two waves.

This split covers the entire graph call, including its existing
pre-replay offloader synchronization, graph enqueue, kernels and
collectives. It measures where the slow request spent its time.
The fast mode did not recur in this window, so the slow-versus-fast
difference cannot yet be attributed to that graph span. The prior
two-phase timer remains the validated source for the paired gap.

[Graph split receipt](../../benchmarks/results/20261208-ie-026/a12-stock-graph-split.json)
and [source overlay](../../benchmarks/results/20261208-ie-026/iteration-timing-graph-split.patch).

### Cached code audit of matched fast and slow sessions

The two sessions with the matched target-phase split retained 248
compiled binaries each, including 243 GPU code objects. All GPU code
objects and four of the five shared objects were byte-identical by
basename and SHA-256, including occurrence counts. The remaining
Triton `hip_utils` shared object had identical executable text and
initialized data. Its read-only data matched after normalizing one
embedded temporary source directory name.

The startup audit covered 11 historical-image sessions. Every rank
reported three seconds for graph capture at log precision. The
same rounded 0.61/0.67 GiB capture footprint, ignoring rank ordering,
appeared in both fast and slow sessions. Even the rank-specific
0.67/0.61 GiB footprint included both outcomes. Neither the
cached device binary inventory for the matched pair nor the
rounded capture footprint discriminates the speed regimes.
The actual launch sequence, graph edges, chosen collective
algorithms and kernel durations remain unobserved in a matched
fast/slow trace. Prioritize those over another compilation sweep.

[Capture and artifact audit](../../benchmarks/results/20261208-ie-026/a12-stock-capture-artifact-audit.json).

### Host-side graph submission in slow sessions

Two additional historical-image sessions ran at 111.01–118.58 TPS.
The median FULL graph stream span was 26.48–26.84 ms. Inside the
host call, the median prior-offloader synchronization took 0.001 ms
and graph enqueue returned in 0.146–0.150 ms. These measurements
show that the slow-mode stream span was spent predominantly after
host submission. They do not distinguish device compute, collective
wait, graph scheduling, or GPU-side dependencies.

All four prompt and output fingerprints matched the earlier phase
split. Two waves matched its speculative counters. One terminal
worker timing was logged after the last iteration reported by the
frontend. All three raw records for that index are retained in the
receipt and omitted from the frontend-joined aggregates. There
was no fast-session comparison in this run. Further repeated host
splits have low diagnostic value relative to a bounded device trace.

[Host timing receipt](../../benchmarks/results/20261208-ie-026/a12-stock-graph-host.json)
and [incremental observer patch](../../benchmarks/results/20261208-ie-026/iteration-timing-graph-host.patch).

### Graph-associated kernel and NCCL accounting

The retained Kineto window supports exact per-rank joins from
`hipGraphLaunch` correlation IDs to GPU kernel dispatches. Each
of the four target-scope graph launches per rank contributed 1,608
kernels across two streams, including 81 NCCL kernels. Each of
the four launches outside the target scope contributed 281
kernels on one stream, including 13 NCCL kernels. Another 316
kernel events per rank did not join to a graph launch and are
kept outside these totals.

Within those target graph launches, first-to-last kernel
spans were 17.41–18.44 ms, union-of-kernel intervals was
11.62–12.55 ms, and union of NCCL kernel intervals was
1.87–2.25 ms. Kernel unions merge overlap across the included
streams. Neither the difference between the span and union
nor the NCCL union proves critical-path latency. These are
four rounds from the previously perturbed trace. The result
establishes usable graph attribution for a matched comparison
without attributing the historical fast-versus-slow difference.

[Graph-attributed receipt](../../benchmarks/results/20261208-ie-026/a12-stock-kineto-graph-attribution.json)
and [grader](../../benchmarks/results/20261208-ie-026/assess_stock_kineto_graphs.py).

### GPU-only capture did not meet matched timing admission

Disabling CPU activity and limiting Kineto to two decode rounds
retained four HIP graph launches and 3,778 graph-correlated kernel
events on each rank. Target host scopes were absent, so the
correlation records alone do not independently label target and
drafter graphs. The unprofiled and traced waves used identical
input/output IDs. Throughput shifted from 149.96 to 141.21 TPS
(5.84%), outside the 5% observer-admission tolerance. The speculative
round counter also changed from 33 to 32, while 96 tokens were
accepted in each. Independent unprofiled runs have shown round
count variability, so the mismatch does not establish that the
observer caused it. This pair cannot support matched phase timing.

[GPU-only receipt](../../benchmarks/results/20261208-ie-026/a12-stock-device-profile.json)
and [observer admission grader](../../benchmarks/results/20261208-ie-026/assess_stock_device_profile.py).

### Certified packed QKV on the current dense serving operands

The [current QKV replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-qkv-full-certified.json)
matched independent exact outputs across all 2,164 focal rows,
both packed geometries and both ranks. Excluding the first timing
sample per cell, paired runs took 2.44–2.84 ms for certified
projection and 0.372–0.418 ms for stock. Prepared workspace
was 34,225,156 bytes per rank. A first-use outlier reached
651 ms and is retained in the receipt. These are isolated
device-event timings. The exact route remains useful for
correctness attribution while serving overhead is unmeasured.

### Held-out layer-five attention HC-up

The authentic [layer-five packed fixture](../../benchmarks/results/20261208-ie-026/a12-dense-layer5-hcup-screen.json)
extended the K16/N64 exact candidate to a held-out checkpoint
site. The existing candidate passed 1,993 independently rounded
word checks in each rank and geometry, and matched full focal
and reversal outputs. Alternating warm GPU-event medians were
7.30–7.73 ms for certified projection and 0.140–0.168 ms for
stock. These measurements exclude model serving and prepared
weight allocation. Preserve the operator as an exact reference.
The staged integer center remains the lower-cost lead and
needs authentic-operand and serving checks for this site.

### Held-out layer-5 attention HC-up, staged exact replay

On ai-deploy, the existing K128 staged certificate and exact repair reproduced
the sealed K16/N64 full-output hashes on both captured ranks at M2164 and
M2292. The BF16 K256/N8192 test used the captured operands and verified
checkpoint tensor. Graph replay checked natural order, full row reversal
(with output order restored before hashing), then natural order again.
Destination buffers were poisoned before each replay. See
[raw timing and hashes](../../benchmarks/results/20261208-ie-026/a12-layer5-hcup-staged-live.json)
and [replay command](../../benchmarks/results/20261208-ie-026/check_hcup_staged_live.py).

Across the four rank/geometry cells, median isolated GPU event time was
3.046–3.347 ms staged eager and 2.975–3.320 ms staged graph. Paired stock
eager was 0.152–0.155 ms. The preceding separate K16/N64 exact screen took
about 7.30–7.73 ms. Staged eager roughly halved that experimental cost across
runs, while remaining about 20–22× slower than the paired stock operation.
The 48 MiB prepared workspace budget admitted 377 rows per tile. Inputs,
outputs and graph allocations are outside that budget. The timing excludes
weight preparation and host transfers. Keep staged as an exact offline
comparator. Serving correctness, integrated cost and throughput remain open.

A [matched follow-up](../../benchmarks/results/20261208-ie-026/a12-layer5-hcup-staged-cross.json)
ran both exact implementations on the same checkpoint operands and added
the short-peer M2168 capture. The staged and partitioned outputs agreed
byte for byte, including staged graph permutation and restoration.
Median staged eager was 2.81–3.18 ms versus 7.28–7.80 ms partitioned
eager and 0.158–0.171 ms stock eager. Staged graph was 2.76–3.07 ms.
Across matched cells, staged eager used 38–41% of partitioned eager time
and was 17–19× slower than stock. M2168 used a freshly computed partitioned
reference for its own inputs. The paired M2164/M2292 reference still
defines the cross-geometry equality check for the shared focal operands.

### Held-out layer-five MLP HyperConnection up projection

On authentic M2164 and M2292 captures, the existing partitioned exact
operator matched across focal placement and passed the independent
rounding panel on both ai-deploy R9700s. Median isolated eager GPU
time was 6.91–7.37 ms for partitioned exact versus 0.155–0.166 ms
for paired stock. The new MLP descriptor extends the reference
evidence to a separate checkpoint weight. These timings exclude
end-to-end serving and do not establish the cost of the lower-cost
staged MLP route.
[Receipt](../../benchmarks/results/20261208-ie-026/a12-layer5-mlp-hcup-certified.json)

### Layer-six Qwen4 attention HC-up exact comparator

At M2164 and M2292 on ai-deploy R9700s, isolated eager GPU events measured
approximately 7.1–7.6 ms for the partitioned exact comparator and
0.12–0.21 ms for the matched stock operation. The exact route preserved
the complete focal output across geometries and row permutation and
passed the independent word checks. Treat it as a correctness comparator
for this descriptor. The receipt contains the exact checkpoint weight
fingerprint, geometry, paired repetitions, and reproduction inputs.
[Native replay receipt](../../benchmarks/results/20261208-ie-026/a12-layer6-hc-up-native.json).

The [layer-six MLP HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer6-mlp-hc-up-native.json)
measured isolated exact-comparator medians of 7.31–7.79 ms and stock
medians of 0.15–0.17 ms across M2164 and M2292 on both ai-deploy R9700s.
The exact comparator passed the independent word checks and complete
focal invariance checks for this MLP descriptor. These timings cover
isolated projections. The live no-op separately checks serving fidelity.

The [layer-seven attention HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer7-hc-up-native.json)
measured isolated medians of 7.08–7.57 ms for the partitioned exact
comparator versus 0.15–0.18 ms for stock, across M2164 and M2292 on both
ai-deploy R9700s. It reproduced full focal exactness across geometries
and permutation and passed the independent word panel. Serving cost
and downstream parity remain separate measurements.

### Layer-seven QSA packed QKV certified comparator

On the two ai-deploy R9700s, the installed staged comparator used
128-row tiles at M2164 and M2292 with N4608 and K2048. It matched the
independent exact checker across all 2,164 focal rows per rank and
placement. The final paired isolated GPU-event samples were
2.47–2.65 ms for certified execution and 0.37–0.39 ms for stock.
Reported prepared workspace was 34,225,156 bytes per rank. The first
sample on one rank included a 654 ms startup outlier. These measurements
exclude preparation and do not establish integrated serving latency.
Retain this route as the arithmetic comparator for the descriptor.
See the [replay source](../../benchmarks/results/20261208-ie-026/replay_layer3_packed_qkv.py)
at `77bcc4e5` and the [native receipt](../../benchmarks/results/20261208-ie-026/a12-layer7-qsa-qkv-native.json)
for paired samples and checkpoint fingerprints.

### Layer-seven MLP HC-up held-out descriptor

The partitioned exact comparator took 7.42–7.87 ms median across the
two ranks and matched M2164 and M2292 shapes, compared with
0.15–0.16 ms for stock. These are isolated eager GPU-event timings.
The weight is a separate MLP checkpoint tensor from the attention
descriptor above. The complete focal output matched across
placements and permutations, and 1,737 disputed plus 64 held-out
words passed independent exact rounding checks in every cell.
Use this result as a numerical comparator. A serving estimate needs
integrated profiling.
[Replay source](../../benchmarks/results/20261208-ie-026/replay_qwen4_attention_hc_up.py)
at `5a5879bb` and
[native receipt](../../benchmarks/results/20261208-ie-026/a12-layer7-mlp-hcup-native.json).

### Layer-eight attention HC-up before GDN

Paired isolated eager GPU-event medians on dual ai-deploy R9700s
were 7.147–7.603 ms for the partitioned exact comparator and
0.155–0.163 ms for stock across M2164 and M2292. The comparator
matched the full focal output across placements and row permutations
and passed 1,888 disputed plus 64 held-out exact checks per rank
and geometry. This extends the same HC-up comparator from the
layer-seven QSA site to a GDN input. The measurements cover the
projection alone.
[Native receipt and reproducibility metadata](../../benchmarks/results/20261208-ie-026/a12-layer8-hcup-native.json)
at `364a108f`.

### Layer-eight MLP HC-up held-out descriptor

On both ai-deploy R9700s, matched medians at M2164 and M2292 were
7.537–8.030 ms for the partitioned exact comparator and
0.156–0.163 ms for stock. The comparator preserved the full focal
output across placements and row permutation. Each rank and geometry
passed 1,613 disputed plus 64 held-out exact word checks. The isolated
timing includes the projection and its certificate path. Serving
latency requires a separate matched measurement.
[Native replay and checkpoint fingerprints](../../benchmarks/results/20261208-ie-026/a12-layer8-mlp-hcup-native.json)
at `b4d8113e`.

### Layer-eleven QSA packed QKV certified comparator

The same installed 128-row staged comparator used for layer seven
matched the independent exact checker for all 2,164 focal rows on
each rank and placement at M2164 and M2292, N4608, K2048. The warmed
isolated GPU-event samples were 2.44–2.72 ms for the certified
comparator and 0.37–0.41 ms for stock. Prepared workspace was
34,225,156 bytes per rank. First-use samples are retained in the
receipt and excluded from these ranges.

The native replay reproduced 34 and 31 stock differences in the
first 64 focal rows on ranks 0 and 1. Exact rounding agreed with
different stock placements at different words, and with neither at
two rank-0 words. Retain the staged route as the independent
arithmetic comparator and use its cost as a baseline when screening
faster exact candidates. The timings cover this isolated projection.
[Replay implementation](../../benchmarks/results/20261208-ie-026/replay_layer3_packed_qkv.py)
at `20a1024a` and
[matched rank receipts](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-native.json)
at `db303ab3`.

### Layer-eleven MLP HyperConnection up projection

On dual ai-deploy R9700s, paired isolated medians were 7.56–7.97 ms
for the partitioned exact comparator and 0.15–0.17 ms for stock
at M2164 and M2292. The comparator matched the focal output across
placements and row permutations. The independent reference checked
2,519 disputed words and 64 held-out words per rank and shape, with
zero mismatches. This is a correctness baseline for this descriptor.
Integrated latency and faster exact implementations require separate
measurements.
[Replay implementation](../../benchmarks/results/20261208-ie-026/replay_qwen4_attention_hc_up.py)
at `e0c5edbb` and
[matched replay receipt](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hcup-native.json)
at `a09c8c44`.

### Layer-twelve attention HyperConnection up projection

The partitioned exact comparator on dual ai-deploy R9700s took
6.893–7.303 ms median across M2164 and M2292. Matched stock
medians were 0.151–0.162 ms. The exact route reproduced the focal
output across both layouts and row permutations and passed the
independent check for 1,580 disputed plus 64 held-out words per
rank and layout. These are isolated GPU-event timings. Retain the
route as a numerical comparator for the authenticated descriptor.
[Checkpoint-backed replay and timing receipt](../../benchmarks/results/20261208-ie-026/a12-layer12-hcup-native.json)
at `6bf25ec5`.

### Layer-twelve MLP HyperConnection up projection

The checkpoint-backed partitioned exact comparator took 6.929–7.349 ms
median versus 0.149–0.160 ms for paired stock on the two ai-deploy
R9700s at M2164 and M2292. It passed 1,456 disputed and 64 held-out
word checks per rank and layout and matched the focal output across
both layouts and row permutations. This is an isolated arithmetic
baseline for evaluating faster exact routes. The repeated cost across
attention and MLP descriptors makes serving overhead a separate
qualification gate.
[Replay and raw timing receipts](../../benchmarks/results/20261208-ie-026/a12-layer12-mlp-hcup-native.json)
at `85deb48e`.

### Packaged QKV and GDN with a grouped peer

Source `ca41f8f7`, result `c5b86773`. The packaged TP2 callback
computed only the 15 marked rows in a 30-row eager prefill. The
certificate-mode GPU-event samples were 0.090–0.109 ms for QKV and
0.068–0.074 ms for GDN, with reported temporary storage of 29,240,428
and 38,956,396 bytes per rank respectively. The check arm independently
verified the exact results on both ranks and at both row offsets. The
peer response matched across modes. The stock arm has no corresponding
projection event, so these timings cannot establish a speedup over stock
or quantify the effect on request latency. Keep this geometry as a
regression panel for row placement. Reproduce with the exact image and
paired-admission driver linked from the review ledger.
[Relocation receipt](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-both-slots.json)

### Exact packed-backend screen on authenticated held-out projection inputs

The screen at `89b8fdf3` used image
`sha256:33dfb4acd3ce9e12da90042d1a7b91b90b95f79df1807ddd0db70bd96e693f6f`
and the sealed layer-0 M128 operands on both physical R9700s.
For K8192/N256 HC-down, exact tiled took 2.037–2.041 ms and
exact fused 8.637–8.820 ms. Stock took 0.045–0.047 ms with
N272, including the injection and padding columns. For K2048/N512
shared gate/up, the staged certificate took 0.087–0.101 ms,
exact fused 0.810–0.818 ms and stock 0.029–0.041 ms. Each exact
output matched the independent checkpoint-backed BF16 reference
on each rank. The receipts retain individual GPU-event samples and
workspace estimates. The container recorded the ROCm queue fallback
under profiling. These isolated timings exclude serving,
communication and one-time plan creation. The screened HC-down
implementations are too expensive to nominate as default serving
kernels on this evidence. Retain exact tiled and staged as reference
backends for their respective descriptors. Reproduce via
`screen_grouped_exact_backends.py HC_CAPTURE SHARED_CAPTURE CHECKPOINT`
in the pinned image under the sequential experiment lease.
[Hardware receipt](../../benchmarks/results/20261208-ie-026/grouped-exact-backend-screen.json)

### Qwen3.8 isolated fused add and RMSNorm reference

On the authenticated Qwen3.8 layer-1 operands, the row-fixed FP64 Triton comparator took 12.0–12.1 µs over the paired M=1/4/8 timings across two R9700s. Explicit FP64 took 56.2–64.5 µs and the isolated installed native IR control took 42.0–43.8 µs. The isolated process used the native fallback IR priority. These timings establish a cheaper experimental comparator in that environment. Serving dispatch, graphs, wider geometry and end-to-end throughput remain unmeasured. The receipt includes the exact image, source, controls, repeats and [replay evidence](../../benchmarks/results/20261208-ie-026/qwen38-holdout-norm12-replay.json).

### Qwen4 certified packed QKV row tiling on device

The opt-in row planner at `3feeff3f` split a 257-row, N4608, K2048 projection
into 128+128+1. Tiled and untiled outputs were bit-identical on both ranks
and matched the independent word checks. Planned workspace fell from
42,442,012 to 37,773,316 bytes, including the assembled output, about 11%.
The isolated GPU timing had a large first-rank warmup asymmetry. Treat
this as workspace and numerical evidence. Physical peak and serving
latency require separate measurements. Reproduce with the paired-row
check in `replay_layer3_packed_qkv.py` and the sealed layer-3 witness under
the isolated device lease. [Receipts](../../benchmarks/results/20261208-ie-026/qwen4-certified-row-tiles-device.json)

### Qwen4 layer-13 gated normalization reference cost

The packaged FP32 reference preserved the CPU FP64-rounded result
on authentic BF16 M4/M8 sigmoid operands and held-out peer rows.
Its isolated ROCm graph cost was 34.42–34.49 µs versus 8.73–8.89 µs
for the stock fused operator. Eager cost was 39.56–39.68 µs versus
30.04–30.25 µs. The stock M8 result differs from the reference by one
BF16 element. This is a cost regression against stock, measured on one
R9700 with matched operands, not a throughput comparison. The
[reproduction script](../../benchmarks/results/20261208-ie-026/check_gdn_norm_graph_live_fixture.py)
requires the private synthetic fixture, the pinned image, and the
[candidate module](../../benchmarks/results/20261208-ie-026/radiance_gdn_norm_candidate.py)
beside the benchmark script. The
[receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-native-graph.json)
retains the fixture digest, shape, strides and individual repetitions.

The [fused FP32 follow-up](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-fused-graph.json)
reused the same fixture and one R9700. It cut isolated graph median
time to 4.92–4.95 µs from paired stock 8.89–9.63 µs and packaged
FP32 34.43–34.51 µs. It preserved graph parity and the held-out peer
rows, but disagreed with the rounded FP64 focal reference at one
element in each measured geometry. Keep the implementation and
receipts as a scheduling lead and numerical negative control.
This is an isolated kernel result with a failed correctness gate.

The [fused precise-sigmoid follow-up](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-precision-graph.json)
resolved the original focal BF16 midpoint miss on the same M4/M8
fixture. The graph median was 5.37–5.39 µs against paired stock
8.71–8.81 µs and packaged FP32 31.66–34.41 µs. It matched the
rounded FP64 reference including held-out peers, row relocation and
graph replay. The fused FP64 comparator also matched and took
7.01–8.56 µs. This is an isolated result. The BF16, width-128,
sigmoid case is the qualified fixture boundary and live throughput
remains unmeasured.

The [live precise-sigmoid equivalence receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-fused-apply.json)
also reproduced the packaged FP32 apply's outputs and wire on the
admitted eager verifier rows. The isolated graph timings above
remain the performance evidence. No live timing or serving-graph
promotion is established.

The [broader rounding panel](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-rounding-panel.json)
found eight FP32 discrepancies across 1,015,808 comparisons despite
exact graph parity. The fused FP64 variant matched every comparison.
The precise-sigmoid FP32 timing lead therefore remains restricted
to its earlier authentic fixture. Fused FP64 is the passing wider
reference for this sigmoid layout and still needs live evaluation
and matched cost at the broader geometries.

The same fused FP64 comparator was installed as an explicit experimental
callable in `cab70855`. On one ai-deploy R9700 it matched all 1,015,808
reference words across the isolated M4/8/16/32/64 verification panel,
including eager versus graph, relocation and restoration. A derivative
serving image also exercised the installed callable at the admitted
layer-13 site and reproduced the prior apply bracket there. The verifier
still diverged downstream. The earlier M4/M8 timing remains the cost
evidence. The install and live receipts establish implementation identity
and correctness scope without a new throughput measurement. Reproduce the
installed panel with the registered `qwen4-gdn-fp64-norm-experimental` gate
and the authenticated fixture digest in the
[installed receipt](../../benchmarks/results/20261208-ie-026/qwen4-gdn-norm-fp64-installed.json).
The [live receipt](../../benchmarks/results/20261208-ie-026/qwen4-gdn-norm-fp64-installed-live.json)
records the exact integration image and complete verifier scope.

### Qwen4 eager TP2 resident verifier lifecycle

In the first guarded two-panel A14 session the authenticated width-three
DFlash2 bracket ran twice on one load. Cost was 97.41 seconds per bracket
including final restoration and 73.1 seconds excluding request and drain
waves. Each panel reproduced the archived wire and captured arithmetic
fingerprints. The archived separate run was about 174.57 seconds from
target launch through restored smoke. Cache temperature was uncontrolled,
and both resident panels used the same fixture and policy. This result
measures research lifecycle time. It does not establish serving TPS or
raw solo/peer verifier parity.
[Lifecycle report](../numerical-assurance/IE026_A14_LIFECYCLE.md)

### Qwen3.5 small-model startup with retained artifacts

The local Qwen3.5 0.8B eager TP2 surrogate reached HTTP startup in
84.56 seconds from a fresh session artifact cache and zero observed
shard residency, then in 29.10 seconds with retained artifacts and 87.1%
shard residency. The bundled engine timer fell from 41.01 to 2.83
seconds, and the selected 16-token smoke output and logprobs matched.
The two caches warmed together. This is an observed startup scenario,
with no independent attribution to storage, compilation or Qwen4.
[Surrogate lifecycle receipt](../numerical-assurance/IE026_A14_LIFECYCLE.md#small-model-startup-pair)

A warm-weight follow-up isolated the artifact seed. With about 87%
weight-file residency in each arm, copying the verified AITER and Triton
namespaces reduced observed HTTP startup from 83.33 to 36.74 seconds.
The bundled engine phase fell from 40.93 to 2.84 seconds, the shard
timer stayed 0.13 seconds, and the smoke wire remained exact. Evidence
covers the surrogate's same image and host boot, with a single arm
order. [Artifact A/B receipt](../numerical-assurance/IE026_A14_LIFECYCLE.md#warm-weight-artifact-comparison)

### Qwen4 eager TP2 retained compiler artifacts

The authentic Qwen4 DFlash2 startup pair reached HTTP health in 110.47 s
with fresh artifacts and 42.73 s with the verified retained cache.
Weight-file residency was 7.76% and 7.61%, with similar model NVMe
reads. The bundled engine initialization fell from 51.27 to 4.40 s.
The archived wire and arithmetic controls matched in both arms.
This was one order under separate leases after a manifest permissions
failure. The result applies to the pinned image and artifact set.
[Lifecycle ledger](../numerical-assurance/IE026_A14_LIFECYCLE.md#qwen4-fresh-and-retained-compiler-artifacts)

### A14 four resident Qwen4 panels

The guarded eager TP2 MXFP4/FP8 KV/DFlash2 session alternated two
archived policies and matched all four complete evidence brackets.
Wall time including verified restoration was 250.25 s, or 62.56 s
per valid bracket and 37.86 s excluding request and drain work.
The A13 reference was about 181 s wall per separate lifecycle.
The A14 two-policy run was 102.86 s wall per bracket. These are
observed research lifecycle measurements, with only one physical
four-panel session and no production throughput implication.
Use sealed, drained eager panels and private same-identity compiler
artifacts. Graph, code, model and topology changes remain restart
boundaries. No extrapolated resource savings over stock are claimed.
[Machine-readable result](../../benchmarks/results/20261214-ie026-a14/resident-eager-four-panels.json)
· [Reproduction and residual costs](../numerical-assurance/IE026_A14_LIFECYCLE.md#integrated-four-panel-result-and-a14-closeout)

### A15 interactive eight-panel Qwen4 session

Eight authentic guarded eager TP2 MXFP4/FP8 KV/DFlash2 brackets
matched the frozen archived responses, packets, decoder, verifier,
and projections. Wall time including initialization and verified
restoration was 437.57 seconds, 54.70 seconds per valid bracket and
65.82 brackets/hour. The A14 four-panel retained session measured
62.56 seconds per bracket and the A13 separate-lifecycle reference
was 181 seconds. The A15 eight used fresh artifacts after reboot,
so the comparison is between complete workflows, with cache state
and panel count differing. Device memory was sampled by phase. Peak
sampled research usage was 18.02 GB per R9700 and original profile
restoration reached 26.26 GB per R9700. These are research evidence
production rates and sampled allocations, not serving TPS or
allocator commitments. The earlier A15 device hang and incomplete
pilot remain documented.
[Eight-panel result](../../benchmarks/results/20261214-ie026-a15/a15-eight-fresh.json)
· [Interactive and recovery ledger](../numerical-assurance/IE026_A15_RESIDENT.md)

### A15 retained sixteen-panel Qwen4 research session

Sixteen validated archived brackets completed in 565.83 seconds
including restoration. That is 35.36 seconds per valid bracket,
101.8 per hour and approximately 5.12x the 181-second separate
workflow reference. The retained compiler artifact seed also
reduced same-identity HTTP startup from 109.86 to 41.04 seconds.
Panel count and cache state differ from the fresh eight-panel
workflow. Results cover guarded research evidence on the pinned
TP2 eager profile and do not establish single-stream serving TPS.
[Measured result](../../benchmarks/results/20261214-ie026-a15/a15-sixteen-retained.json)

### A15 compact Qwen4 research profile

Reducing the profile to 16K context and 1 GiB device KV preserved
all four short archived TP2 MXFP4/FP8 KV/DFlash2 brackets, with
the same sequence count, block shape and speculative width. The
fresh comparison reduced sampled steady VRAM by about 1.50 GiB
per R9700. A single isolated GDN probe overlapped the compact
Qwen4 run and returned byte-identical output to its warm isolated
comparison. These measurements cover short research controls and
limited coexistence. They do not qualify long-context capacity,
a second model service, or production serving.
[Compact profile and coexistence receipt](../../benchmarks/results/20261214-ie026-a15/a15-compact-coexistence.json)

### Direct BF16 linear on the layer-29 packed GDN witness

On the pinned gfx1201 image, direct PyTorch linear measured
18.97–19.01 µs at M4 and 18.82–20.04 µs at M8. The corresponding
installed stock route measured 44.63–44.73 µs and 53.59–53.79 µs.
Both routes used the same resident inputs and weights for each
timing shape. Figures are isolated device-event medians of 11
batches of 32 operations. The two routes were timed sequentially.
These numbers measure the packed K2048/N6144 projection only.

Direct linear preserved every focal output word across the archived
M4/M8 placements, transformed peers in both M8 placements and M6.
Zeroing a focal input row changed all 6,144 output words for that row
on both ranks. The direct result differs from historical stock M4
on both ranks. It differs from the correctly rounded reference by
four words per rank, each within one BF16 step. No serving throughput,
graph execution, additional checkpoint, or arbitrary-geometry claim
follows from this screen. Keep the route opt-in for research until
those cases and the integrated correctness gates are measured.

[Held-out and timing receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer29-packed-route-heldout.json)
· [Screen source](../../benchmarks/results/20261208-ie-026/screen_packed_gdn_routes.py)
· [Matrix Hail Mary catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

## R-P67 · Prepared exact GDN projections at verifier geometry

The [screen implementation](../../benchmarks/results/20261208-ie-026/screen_successor_gdn_family.py)
at `45eb2238` ran on both gfx1201 devices in image
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`.
The [device receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn-family-device.json)
at `1c58ef8d` covers checkpoint-backed blocks 12, 14 and 16. The
candidate matched 589,824 independently rounded BF16 words at M4 and
M8, including synthetic peer relocation. Packed QKVZ with K2048/N6144
took 54.8–61.7 µs versus 18.4–23.7 µs for paired eager Torch dense
execution. The output projection with K2048/N2048 took 49.1–51.0 µs
versus 10.7–11.7 µs. Peak declared workspace was 36.6 MiB and 12.2 MiB,
respectively. The timings exclude plan construction and count isolated
prepared operations. The candidate costs approximately 3× and 4.5×
the respective dense control.

Reproduce with `screen_successor_gdn_family.py CHECKPOINT REFERENCE` and
the [sealed full-word panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-gdn-family-reference.json)
from `bcae92cd`, resolving the recorded capture directories in ai-deploy
scratch. The [live staged tail](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-staged-projection-tail.json)
at `5c5f3901` separately certified GDN and main QSA projection words
through block 39 on the authenticated packet and left full-logit drift.
Keep the prepared route as an exact comparator and research candidate.
A serving decision requires warm integrated cost, held-out concurrency
and full-logit parity. [Original primitive catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

## R-P68 · Tiled exact vocabulary projection at verifier geometry

On the two gfx1201 ranks, the staged K2048/N6144 vocabulary tiles
computed all 993,280 independently certified BF16 words for four
focal rows. Summed warm device time was 1.24–1.33 ms per rank with
36.4 MiB maximum declared workspace per tile. Paired native projection
took 0.85–0.90 ms per rank and differed by 321 words across M4 and M8
with identical focal inputs. The batch-invariant comparator took
1.40–1.63 ms per rank and still differed from the independent
reference by 235 words across ranks. M8 peers in this isolated screen
were synthetic. [Device receipt at cf174be8](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-vocabulary-device.json)

The warm tile sums exclude plan construction, copies, and scheduling.
Under the live verifier, the same staged arithmetic reproduced the
sealed gathered raw-logit hash on the frozen solo and genuine-peer
mixed arms. Diagnostic wall time including preparation and copies was
784–791 ms on the cold solo arm and 10.5–28.8 ms on the subsequent
mixed arm. Use the [isolated screen](../../benchmarks/results/20261208-ie-026/screen_successor_lm_head.py)
with the recorded ai-deploy scratch capture and the
[independent certificate](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-vocabulary-independent.json).
Reuse the [prepared primitive catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)
for implementation provenance. Retain the staged route as an exact
comparator and measure warm integrated overhead and held-out histories
before considering serving integration.
[Live receipt at 19e97ea2](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-vocabulary-live.json)

## R-P69 · Prepared exact shared gate/up projection

The [isolated two-rank receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-successor-shared37-device.json)
replayed checkpoint-backed K2048/N512 block-37 weights and captured
focal inputs. All 12,288 output words across M4 and both M8 row
placements matched the CPU certificate. M8 used synthetic peer
relocation controls. The prepared operation took 48.5–50.5 µs versus
9.8–10.6 µs for paired eager Torch linear, with 3.05–3.10 MiB declared
workspace per rank. The timing excludes plan construction and serving
overhead. Reproduce with `screen_successor_gdn_family.py CHECKPOINT REFERENCE --shared37`
using the full-cell reference generated by
`assess_verifier_successor_shared3_reference.py --layer 37`. Retain it
as an exact research comparator. Serving integration requires independent
histories and a warm integrated cost measurement.
[Prepared primitive provenance](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

## R-P70 · Live prepared QSA7 and GDN8 held-out projections

On ai-deploy TP2 gfx1201, the prepared QSA7 K2048/N4608 route
computed the four authenticated event-processing rows in two solo M4
runs and both genuine-peer M8 placements. Warm device execution
took 0.108–0.116 ms per rank after the first ~16.7 ms call. Peer
writes remained stock. The live GDN8 K2048/N6144 input and K2048/N2048
local output projections independently matched 262,144 BF16 words
across the same placements. Warm device execution ranged from
0.079–0.120 ms for QKVZ and 0.048–0.085 ms for the local output
projection. These are diagnostic device-event timings excluding plan
construction and hashing. No paired stock latency or integrated
serving throughput was measured in this panel.

The QSA7 candidate made the held-out block-7 exit exact. Applying
both GDN8 projections matched the convolution, recurrent and
reduced attention boundaries. The block-8 MLP HyperConnection
still differed and final mixed raw logits remained unequal.
Reproduce through the resident held-out peer bracket with the guarded
candidate overlays and grade using
[QSA7 candidate assessment](../../benchmarks/results/20261208-ie-026/assess_heldout_qsa7_candidate.py)
and [GDN8 candidate assessment](../../benchmarks/results/20261208-ie-026/assess_heldout_gdn8.py).
The [QSA7 receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa7-candidate.json)
at `81e84331` and [GDN8 receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-gdn8-candidate.json)
at `2afe582d` retain exact packet placement and per-rank timings.
Keep the routes as live exact comparators while investigating reduced
dispatch overhead and broader correctness.
[Prepared primitive provenance](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

## R-P71 · Live exact-fused HC low-rank down projection

The [held-out block-8 receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-hc8-candidate.json)
uses the existing K8192/N256 exact-fused kernel for the low-rank
portion of the K8192/N272 checkpoint descriptor. Native injection
and padding complete the certified packed result. The guarded
integration computes four focal rows and replaces only position 45's
low-rank outputs while preserving peers. Warm device execution was
0.357–0.367 ms per rank. The first cold invocation took 3.26–3.27 s
per rank. These device-event observations include first-use overhead
on the cold path and exclude plan construction. No matched stock
timing or serving throughput was measured in this bracket.

This candidate clears the block-8 exit on the held-out history.
It remains a causal reference while the mixed raw-logit gate is open.
The K2048 staged mode rejected this K8192/N272 descriptor as designed.
[Original exact kernel provenance](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

## R-P72 · Batched exact projection panel on an independent request

The [16-site panel](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-family-9-16.json)
qualified 1,998,848 BF16 words across two ranks and four observed
placements. Summed prepared event times were 1.02–1.15 ms per rank
on the mixed placements; the first solo rank-0 sum was 24.0 ms.
The [62-site extension](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-family-tail.json)
qualified 7,733,248 words. Mixed sums were 4.18–4.61 ms per rank.
Solo sums ranged from 24.7 to 45.7 ms even on the final solo
repeat. The mixed measurements therefore cannot establish a reliable
warm serial cost. Event sums exclude plan construction, receipt
hashing, and serving overhead. They also do not provide a matched
stock speedup.

The grouped route cleared decoder exits through block 19 on the
held-out request with genuine peers. The residual block-20 difference
persisted with equal GDN20 projection inputs and outputs. Reuse the
[family candidate](../../benchmarks/results/20261208-ie-026/heldout_projection_family.py)
and [independent grader](../../benchmarks/results/20261208-ie-026/assess_heldout_projection_family.py)
to screen the declared checkpoint descriptors. Keep isolated sums
separate from integrated generation performance.

## R-P73 · Tiled exact vocabulary projection on an independent held-out request

The [held-out operation receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-head-candidate.json)
uses the previously staged arithmetic for BF16 inputs and weights at
four focal rows, K2048, N124160 per rank, with N tiles of at most 6144.
Each tile declared at most 38,129,764 bytes of workspace. This is the
largest single tile's bound. It excludes the full result tensor and
the rest of the worker. Warm device-event time across ranks and mixed
or repeated-solo placements was 3.20–3.25 ms. First-use device-event
times were 9.33 and 11.15 ms. The targeted bracket includes tiled
projection and copies. It excludes the stock projection, host
fingerprints, gather, and serving latency.

The [independent reference](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-head-arithmetic.json)
certifies every word on both shards and exposes the stock M4/M8
difference on identical inputs. Retain the bounded tiled implementation
as an arithmetic and causal comparator. The operation evidence
establishes no speedup over stock and provides no end-to-end TPS result.

### Diagnostic wall-time cross-check

The ai-deploy resident brackets recorded the following wall times in
`panel-timing.jsonl`. These are full synthetic probe waves. Each
observation uses its own resident session and includes request
orchestration and observer work. The observer-on wave cannot isolate
kernel cost from observation, host transfers, or intervened histories.

| Scratch run | Observer off before | Observer on | Observer off after |
| --- | ---: | ---: | ---: |
| `ie026-a12-heldout-stock.cdOIx4jD` | 9.929 s | 9.928 s | 9.898 s |
| `ie026-a12-heldout-shared-tail.blzMGeZo` | 10.430 s | 14.035 s | 10.481 s |
| `ie026-a12-heldout-vocab-passive.0hCJVU3n` | 10.381 s | 14.435 s | 10.331 s |
| `ie026-a12-heldout-vocab-live.bXFwslSN` | 10.380 s | 14.487 s | 10.286 s |

The passive and live head waves differ by 52 ms. Their observer-off
controls also move between sessions, and the live intervention can
change downstream packet timing. This bracket gives no reliable
estimate of serving overhead. A matched resident comparison needs
the same prepared paths in both arms, separate stock and candidate
events, matched generated tokens, and tracing outside timed waves.

## A12 late GDN QKVZ held-out panel

The prepared exact BF16 path matched 294,912 reference words on
authenticated Block 37 and 38 QKVZ operands, both ranks, at M4 and
both M8 focal offsets. Warm isolated arithmetic took 55.5–62.3 µs
versus 18.4–21.4 µs for paired eager Torch dense execution on gfx1201.
These are synthetic peer relocation controls using authentic focal
rows and checkpoint shards. Timing excludes plan construction and
whole-request execution. Keep this path as a numerical comparator
for a faster candidate.

Reproduce with `screen_successor_gdn_family.py CHECKPOINT REFERENCE
--late-qkvz` using the guarded ai-deploy family runner and the
sealed Block 37 and 38 reference manifests. The run and its endpoint
restoration are recorded in the device receipt.

[Device receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-late-gdn-family-device.json)
· [Screen source](../../benchmarks/results/20261208-ie-026/screen_successor_gdn_family.py)

## A12 late GDN dispatch comparison

The same four Block 37/38 QKVZ descriptor-and-rank cells ran at M4
and both synthetic M8 focal placements. The installed vLLM native
route was repeatable at each placement, but none of the four cells
was invariant across all three placements. Two of 12 placement
outputs matched the canonical reference. Its warm operation time
was 49.0–67.0 µs. Torch dense was invariant in all four cells both
at actual M and fixed M8, at 18.2–19.8 µs, but neither route matched
the canonical reference in any of its 12 placements. Fixed M8
timing excludes the padding copy, and fixed M8 showed no benefit
over actual M on this panel. These figures do not identify device
kernel symbols or include serving overhead. Torch dense is useful
as an invariant comparison on these geometries, while the exact
prepared implementation remains the arithmetic reference.

[Dispatch result and restoration receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-late-gdn-dispatch.json)

## A12 late main QSA dispatch comparison

The same M4/M8 factorial screen extended to Block 35 and 39 packed
QKV on both ranks, using authenticated focal operands and synthetic
peers. Native vLLM was repeatable within each placement and changed
across placement in all four cells. Two of 12 outputs matched the
independent exact reference. Warm native latency was 34.3–68.5 µs.
Torch dense was placement invariant in all four cells at actual M
and fixed M8. Neither dense route matched the canonical reference
in any of its 12 placements. Warm dense latency was 16.9–17.4 µs
with fixed-M padding excluded from timing. This corroborates the
late GDN result across a different output width. It leaves live
QSA cache, speculative parity, exact arithmetic and serving
performance as additional gates.

[QSA dispatch and restoration receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-late-qsa-dispatch.json)

## A12 late main QSA prepared exact panel

Prepared exact BF16 QKV matched 221,184 independently certified
words on the Block 35 and 39 checkpoint shards across both ranks,
M4 and both M8 focal offsets. The inputs are authenticated focal
rows with synthetic peers. Warm isolated operation latency was
51.3–65.1 µs versus 16.9–19.4 µs for paired dense execution in the
same run. Plan construction is outside the timed interval.
The prepared path provides a cross-family exact comparator.
The preceding dispatch screen found that fast dense execution
was placement-invariant here but disagreed with the canonical
reference. Integrated cache and serving remain separate gates.

Reproduce with the guarded family runner and
`screen_successor_gdn_family.py CHECKPOINT REFERENCE --late-qsa`,
using the sealed Block 35 and 39 manifests.

[Device and endpoint-restoration receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-late-qsa-family-device.json)

## A12 exact GDN arithmetic variants at verifier geometry

Staged nine-product, sparse corrected eight-product and compact
adaptive-int32 paths each matched all 294,912 reference words on
the same authenticated Block 37/38 QKVZ operands and synthetic
peer placements. Their respective medians across 12 cells were
58.88, 59.73 and 57.82 µs. Ranges were 56.06–62.89, 55.79–63.05 and
56.47–62.33 µs. Paired dense execution took 18.48–20.72 µs.
Each cell alternated exact-path timing order, and plan construction
is outside the measured interval. Compact used 38.03–38.17 MB of
declared workspace versus 38.13–38.36 MB for staged. The small
median difference does not establish a consistent verifier-speed
advantage. Keep staged as the exact comparator and preserve both
variants for separately qualified geometries. See the Matrix Hail
Mary catalog for their independent wide-geometry results.

Reproduce on the pinned ai-deploy image with the same Block 37/38
manifest and `screen_successor_gdn_family.py CHECKPOINT REFERENCE
--late-qkvz --compare-certified`.

[Comparison and restoration receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-late-gdn-certified-comparison.json)
· [Matrix Hail Mary catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

### A12 projection workspace reuse across checkpoint layers

A shared prepared workspace retained exact certified BF16 output across
five binds and rebinds of GDN Block 37 and 38 weights on each R9700.
These are M4/K2048/N6144 focal rows from the existing independent
checkpoint-backed panel. The same workspace occupied 38,129,764 bytes
per rank, versus 76,259,528 for two independently prepared plans.
The paired two-projection GPU median was 172.0–172.2 µs with dedicated
plans and 283.3–283.5 µs with repacking. This is approximately 56 µs per
projection of additional cost in this panel. The stale-weight control
differed from the reference on both ranks.

Timing includes GPU weight repacking and projection execution. It
excludes plan construction and is relative to the dedicated experimental
exact implementation. Repacking is useful as an eager, memory-bounded
qualification path. Its recurring cost makes preserving immutable packed
weights or using a bounded hot cache more promising for serving.
Reproduce with the authenticated Block 37/38 reference manifest and
`screen_successor_gdn_family.py CHECKPOINT REFERENCE --late-qkvz --compare-repacked`,
using the branch's native backend modules on the pinned image.
The initial screen's timings were discarded because the dedicated
control did not rebind its first weight between timed brackets.

[Paired workspace receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-gdn-repacked-workspace.json)

The graph follow-up packs each explicit weight inside capture. Both
R9700s replayed the two checkpoint layers exactly, including a
changed-row control and restoration, while retaining one 36.4 MiB
workspace per rank. Dedicated prepared graph median was 206.8–207.4 µs
per pair. Shared workspace with per-call repacking measured
282.6–284.6 µs per pair. These are device-synchronized elapsed times
for 64 queued replays per bracket, with output buffers reset before
each bracket and independently checked after it. They are isolated
graph costs and include replay submission and device execution.
The first attempt exposed a capture-stream device mismatch in the
dedicated control, corrected by supplying explicit per-device streams.
A subsequent rank-1 event timer undercounted replay and was discarded.

Reproduce with the same Block 37/38 manifest and
`screen_successor_gdn_family.py CHECKPOINT REFERENCE --late-qkvz --compare-repacked-graph`.

[Graph scratch and timing receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-gdn-repacked-graph.json)

### Selected-region ROCm graph tracing on the historical image

The historical serving image's installed `rocprofv3` recorded only
the regions explicitly enabled by ROCTx in a two-device graph
preflight. Each R9700 produced three graph launch records and six
kernel records for its marked region, with no warmup or restoration
launches in the trace. Traced and untraced arithmetic matched.
Graph execution identity, device, and kernel accounting closed in
both regions.

The three launches within each marker share one internal correlation
ID under this configuration. A serving comparison must therefore use
one relevant graph launch per uniquely marked region when it requires
per-launch attribution. Joining kernel records to the internal ID
alone attributes them to the region. The profiler also logged a switch
from device-memory queues to system-memory intercept queues. The
preflight establishes trace mechanics. A serving run still needs
matched observer-off request, acceptance, and timing controls before
its profile can explain the stock speed regimes.

Reproduce using the pinned historical image with
`rocprofv3 --selected-regions --marker-trace --hip-graph-trace --kernel-trace -f json -d TRACE -- python3 -B PREFLIGHT`.

[ROCTx graph preflight evidence](../../benchmarks/results/20261208-ie-026/a12-stock-roctx-graph-preflight.json)

### Matched serving sessions isolate the speed gap inside graph replay

Two fresh TP2 sessions on the same historical image ran the fixed
2K/C1, 128-output-token DFlash2 request. The first collection-off pair
matched prompt IDs, output IDs, speculative counters and draft rounds.
It reproduced 157.85 and 109.05 decode TPS respectively.

| Median four-token iteration phase | Fast | Slow |
| --- | ---: | ---: |
| Target | 16.706 ms | 27.691 ms |
| Target graph replay | 15.761 ms | 26.717 ms |
| Target preparation | 0.866 ms | 0.848 ms |
| Host graph enqueue | 0.155 ms | 0.151 ms |
| Sampling and drafting | 3.313 ms | 3.613 ms |

A second collection-off pair matched its own across-session workload
and repeated a 10.84 ms graph replay gap. The low-overhead stream
events establish where the slow session spends additional time.
They do not apportion it among GPU kernels, collectives, and device
dependencies. ROCm tool loading and stream intercepts were present
in both sessions even when collection was off.

The bounded device trace was rejected. Both traced prompts and wire
outputs matched, but the two surrounding requests within each session
differed in draft rounds. Relative to those brackets, the traced request
shifted by +0.85% in the fast session and +5.19% in the slow session.
Both targets then exited 137 with OOMKilled=false. The ROCm finalizer
on PID 1 reported waiting for two children and neither rank wrote
a result file. Endpoint restoration, streaming and lease release passed.
A follow-up profiler lifecycle test needs to preserve the worker results
before service teardown and reapply the same matched request gates.

[Matched graph split and rejected trace receipt](../../benchmarks/results/20261208-ie-026/a12-stock-roctx-serving-split.json)

### Worker traces flushed, but the marked slow-session step sped up

With ROCm signal handlers disabled and ordinary application shutdown
allowed to proceed, both TP ranks wrote their selected-region records
in both sessions. The prior run's verified compiler volumes were
reused per lane. Both containers still reached the shutdown timeout
after trace files had been finalized. Neither exit was an OOM.
The original endpoint passed streaming and the lease was released.

The original request fidelity checks passed for both traced requests,
including tokens, speculative counters, and draft-round counts.
The fast session ran 158.77/158.83/158.76 decode TPS in off/on/off
order, and the slower session ran 116.58/121.75/120.89. Both
shifts from the untraced bracket were within 5%. The collection-off
paired graph replay difference was 5.95–5.98 ms in this run.

| Captured target measure | Fast session | Slower session |
| --- | ---: | ---: |
| Kernel launches per rank | 1,608 | 1,608 |
| RCCL launches per rank | 81 | 81 |
| Device kernel span across ranks | 15.51 ms | 15.09–15.16 ms |
| Kernel interval union across ranks | 11.14–11.21 ms | 10.87–10.93 ms |
| Rank-0 engine replay for first eligible round | 16.48 ms | 16.15 ms |

Both ranks had identical kernel symbol counts across sessions. The
slower session's untraced first eligible rounds took 21.35 and 22.24 ms
and subsequent untraced rounds within the traced request returned to
about 22 ms. The traced step therefore does not represent the slow
regime despite request-level admission. Queue draining, the active
intercept path, or timing relative to preceding work remain plausible
explanations. The next discriminator is a synchronization-only
control and a trace window over a known slow steady-state round.
Kernel interval unions are descriptive and do not identify a critical
path.

[Finalized worker captures and per-wave timing receipt](../../benchmarks/results/20261208-ie-026/a12-stock-roctx-serving-worker-closure.json)

### Steady-state synchronization control

Both speed regimes reproduced with the same historical image and
verified compiler volumes. The eighth eligible target round was measured
with ordinary execution, current-stream synchronization immediately before
and after target replay, and the same synchronization with selected-region
tracing. Each treatment had an untraced request immediately before and after
it. Both workers left rank-specific completion receipts for the selected
round. The graph-launch event span includes the intervention.

| Session | Ordinary selected replay | Synchronization only | Synchronization and tracing |
| --- | ---: | ---: | ---: |
| Slow | 26.22–26.38 ms | 37.78 ms | 66.93 ms |
| Fast | 15.57–15.64 ms | 35.00 ms | 38.27 ms |

The slow synchronization-only request differed in speculative counters
from its brackets and moved just beyond the predeclared 5% request
tolerance. The other three treatments met request-level admission. The
fast synchronization-only result alone demonstrates that the barrier
can add substantially to the observed target span even when full-request
TPS and counters match. The slow traced graph had 59.34 and 29.46 ms
device spans on the two ranks, with 31.35 and 15.51 ms of RCCL kernel
interval union. The fast traced graph had about 14.93 ms device span
on both ranks. These are observations of the intervention. They leave
the cause of the ordinary slow regime open.

A faithful follow-up must avoid synchronous waits around target launch.
The next method to evaluate is an asynchronous selected-region window
with worker initialization outside the measured request and graph
correlation validated against the native per-round timer. Passive
collection still requires checking both local replay fidelity and
request-level counters. Reproduction uses the matched serving grader
with `--factorial-round 8`.

[Selected-round factorial receipt](../../benchmarks/results/20261208-ie-026/a12-stock-roctx-serving-sync-factorial.json)

### Nonblocking target graph profiling and the per-round gate

The observer armed ROCm collection one round ahead, marked only the
eighth target graph launch, and paused after a nonblocking GPU event
query reported completion. It made no stream synchronization calls.
All four workers closed their selected windows before the next
target launch. Each marked graph joined to all 1,608 expected kernels,
including 81 RCCL kernels. Roughly 1,500 dispatches per graph finished
after their CPU launch marker closed. The correlation ID and graph
execution ID account for these asynchronous completions.

| Session | Untraced eighth-round controls | Traced eighth round | Local shift |
| --- | ---: | ---: | ---: |
| A1 | 26.112 / 26.275 ms | 29.263 ms | +11.72% |
| A2 | 20.773 / 21.242 ms | 23.152 ms | +10.21% |

Prompt and output IDs, speculative counters and draft rounds matched
throughout each bracket. Whole-request shifts were inside 5%.
Both target rounds exceeded the independently applied 5% local
timing gate, so neither device trace qualifies for attributing the
ordinary slowdown. The trace shows a rank-asymmetric redistribution
of recorded RCCL time, which may include peer wait and profiling
effects. It supplies no causal collective-performance claim.

Use the same serving grader with `--asynchronous-round 8`. The
tested stager uses `--async`. The next performance discriminator
should avoid assuming representative kernel times from this observer.
A controlled transport or collective comparison with native graph
timers can test whether the serving slowdown changes under a single
dispatch-policy intervention. Any future trace must pass the local
and request-level gates.

[Asynchronous graph receipt](../../benchmarks/results/20261208-ie-026/a12-stock-roctx-serving-async.json)

### Native-timed RCCL transport crossover

The historical TP2 image ran shared memory, peer IPC, peer IPC, then
shared memory under one guarded lease. Only the P2P selection changed
between lanes. RCCL channel initialization confirmed SHM/direct/direct
and P2P/IPC respectively. The fixed 2K/C1 prompt IDs and output IDs
agreed across all paired requests. Two of four paired requests also
matched all speculative counters and draft rounds.

| Lane | RCCL channel route | Median decode TPS | Median target graph replay |
| --- | --- | ---: | ---: |
| A1 | Shared memory | 117.16 | 26.47 ms |
| B1 | Peer IPC | 115.90 | 22.50 ms |
| B2 | Peer IPC | 113.42 | 22.42 ms |
| A2 | Shared memory | 118.47 | 21.60 ms |

For the first fully matched pair, peer IPC shortened replay by 3.97 ms
while total observed preparation rose from 105.36 to 227.84 ms and
decode fell by 1.21 TPS. In the return pair, peer IPC took 0.79 ms
longer in replay and delivered 3.99 fewer TPS. Both shared-memory
sessions selected the same channel route yet had different replay
timing. Graphics clocks were higher in A1 than in the other sessions,
while sampled memory clocks were unchanged. The experiment therefore
does not establish a stable transport advantage or explain the
historical fast mode. It identifies pre-replay preparation tails as
a separate limiter in the middle replay regime.

The phase sums cover logged four-token iterations and retain each
coverage count. They exclude nonmatching or unreported worker
iterations, so use request and server metrics for end-to-end timing.
The next targeted discriminator can split preparation at existing
engine boundaries under the same native timer, with no extra device
waits. This crossover supplies no deployment setting change.

[Native transport crossover receipt](../../benchmarks/results/20261208-ie-026/a12-stock-transport-crossover.json)

### Pre-replay preparation split in shared-memory and peer-IPC sessions

Three additional nonblocking stream events partition the historical
preparation timer. They bracket request dispatch, input and state
preparation, attention metadata and model inputs, and the final
pre-graph tail. CPU timestamps share the same boundaries. The
grader verifies that the four measured stream intervals reconcile
to the preparation timer on each logged four-token round.

The first SHM and peer-IPC waves matched prompt and output IDs,
speculative counters, and draft rounds. In that pair the median replay
fell from 26.50 to 22.35 ms. The stream interval from slot/state
preparation through attention metadata and model inputs increased
from 125.68 to 243.08 ms in total and from 9.31 to 20.56 ms at p95.
The other preparation intervals account for about -8.87 ms combined.
Decode measured 115.47 and 117.00 TPS. Both SHM waves matched the
prior SHM archive's counters. The peer waves had different speculative
counters from the prior peer archive, so they do not form exact
across-run observer A/B comparisons.

Elapsed host time in the larger interval was 1,189.97 and
1,227.11 ms across logged rounds of the matched pair. The host
and GPU intervals overlap; these measurements cannot be added.
The stream timer may include idle time waiting on host submission.
The interval includes attention metadata construction, input embedding
preparation where enabled, and model input assembly. It does not
identify which call or synchronization caused its tail.

Reproduce from a staged historical transport crossover with
`stage_a12_preparation_split.py`, then grade with
`assess_a12_preparation_split.py RUN MATCHED_PRIOR_RUN`.

[Preparation split receipt](../../benchmarks/results/20261208-ie-026/a12-stock-preparation-split.json)

### Model-input assembly contains the preparation tail

The follow-up split attention metadata, embedding preparation, and
model-input assembly with two additional nonblocking stream events.
Both request pairs matched prompt and output IDs, speculative counters
and draft rounds. SHM reproduced the fast regime at 157.4–157.7 TPS
with 15.72–15.74 ms median graph replay. Peer IPC ran at 116.7–120.6
TPS with 22.73–22.75 ms replay. The crossover already showed that
different replay regimes can occur within an unchanged transport, so
this pair does not establish a transport effect.

Attention metadata p95 was about 0.09 ms on the native stream timer,
and embedding preparation p95 was about 0.005 ms. Model-input
assembly accounted for essentially all of the observed preparation
difference. In the two matched pairs its total GPU-stream interval
was 186.8–187.9 ms in the fast session and 231.6–232.6 ms in the
slower session. Host elapsed time in the same interval was
912.5–928.4 ms and 1,197.5–1,219.9 ms respectively. These totals are
for the logged four-token rounds and overlap GPU execution.

The pinned AMD model state calls the shared `stage_host_rows` helper
for disk-backed Engram. That helper queues per-module n-gram ID work
and device-to-host copies, synchronizes the current stream, and then
stages the rows. This gives a concrete boundary for the next
discriminator. Time the existing copy, wait and row-staging portions
separately before attributing the result to NVMe or changing Engram
placement. The source identity and exact wave comparisons are
preserved in the receipt.

[Inner preparation split receipt](../../benchmarks/results/20261208-ie-026/a12-stock-preparation-inner-split.json)

### Engram host timing separates stream wait from row staging

The historical disk-backed io_uring profile was measured with CPU
timestamps only around the existing n-gram hash/copy enqueue, current
stream synchronization, and row staging. The lookup and synchronization
were unchanged. Both SHM/peer-IPC request pairs matched prompt IDs,
output IDs, speculative counters and draft rounds. All four requests
also matched the corresponding prior preparation-split receipt.

| Median time per logged decode round | SHM | Peer IPC |
| --- | ---: | ---: |
| Hash and copy enqueue | 0.044–0.045 ms | 0.044 ms |
| Stream wait | 27.67–28.22 ms | 25.09–25.17 ms |
| Stage rows | 0.55–0.59 ms | 0.58–0.59 ms |
| Target graph replay | 26.26–26.33 ms | 22.68–22.73 ms |

Stream wait accounts for 97.4–97.9% of the measured host helper
total. The peer-IPC arm's second matched wave spent 151.4 ms more
in aggregate stream wait than SHM, while aggregate row staging
was about 1.2 ms lower. Row staging includes the reader and other
staging work; this probe does not measure isolated NVMe media
latency. The current-stream wait can include previously submitted
target, sampling and draft work and overlaps device execution,
so it is not an additive per-token storage penalty. A subsequent
boundary check can test how much work is already queued when the
CPU enters assembly.

Reproduce from the inner preparation split using
`stage_a12_engram_timing.py`, then grade with
`assess_a12_preparation_split.py RUN MATCHED_PRIOR_RUN --engram`.

[Engram host timing receipt](../../benchmarks/results/20261208-ie-026/a12-stock-engram-host-timing.json)

### Previous iteration still pending at the Engram wait

Nonblocking queries sampled three existing current-stream events just
before the Engram synchronization: the previous iteration's end, the
current iteration's start, and entry to model-input assembly. The
previous end was pending on all 65 measured SHM rounds and 59 of 65
peer-IPC rounds. Within this sample the three readiness checks always
agreed. The six peer rounds with completed preceding work waited about
0.03 ms. Pending rounds had per-wave median waits of 17.07–17.18 ms
on SHM and 29.32–30.07 ms on peer IPC. This establishes that the
ordinary wait includes preceding GPU work in both timing regimes.
It does not apportion that pending work by kernel or by target/draft.

Both request pairs matched prompt and output IDs, speculative counters
and draft rounds, including the corresponding previous archive.
SHM ran 158.76–158.82 TPS and peer IPC ran 93.17–93.18 TPS.
The speed regimes varied across earlier sessions using the same
routes, so these paired timings do not establish a causal
transport regression.

Timed row staging still had a 0.54–0.59 ms median across both routes.
The slower peer sessions also exposed 32.57–34.21 ms p95 staging,
with about 71–91 ms extra staging per wave across the logged rounds.
These longest staging samples occurred after a pending stream wait,
so they are distinct elapsed segments in the host helper. The timed
routine includes reader submission and completion, CPU scheduling,
and staging copies. It does not by itself identify a physical NVMe
cause. Separate reader timing is warranted for reproducing this tail.
For this run, the prior GPU queue wait was the larger cross-session
host-time difference.

Reproduce using the same staged Engram host timing setup with
`stage_a12_engram_timing.py ... --queue` and assess with
`assess_a12_preparation_split.py RUN MATCHED_PRIOR_RUN --queue`.

[Engram queue readiness and tail receipt](../../benchmarks/results/20261208-ie-026/a12-stock-engram-queue-readiness.json)

### Direct reader accounts for the reproduced staging outliers

The pinned runtime reported active O_DIRECT io_uring on both
transports. A CPU timer around `batch_read_spans` isolates the
extension call inside Engram row staging. Both request pairs matched
prompt IDs, output IDs and speculative counters, and each wave
matched the preceding queue-readiness archive's correctness fields.

All measured decode rounds used one batch of 64 distinct rows
with 16 KiB of logical payload. The batch median was 0.41–0.43 ms.
The SHM arm's largest staging outlier was 32.63 ms with 32.42 ms
inside the reader. The peer arm's four largest staging outliers
were 34.87–36.20 ms, with 34.71–36.04 ms inside the reader.
The p95 reader times were 0.53 ms for SHM and 34.71–35.37 ms
for peer IPC in this run. The outliers had the same logical payload
as the ordinary rounds. Neither transport changes the reader
configuration, so a transport-to-storage causal claim would
require independent repetitions.

This localizes the sampled outliers to the direct reader call.
The wall interval includes submission, completion and host
scheduling while the call is active. Logical bytes do not measure
physical read volume, and the interval does not identify media
service time. CPU throttling and block-layer service evidence are
the next discriminators. Median storage cost remains distinct from
the dominant queued-work wait measured in the preceding experiment.

Reproduce the staged timings with `stage_a12_engram_timing.py ... --reader`
and assess with `assess_a12_preparation_split.py RUN MATCHED_PRIOR_RUN --reader`.

[Direct reader timing receipt](../../benchmarks/results/20261208-ie-026/a12-stock-engram-direct-reader-timing.json)

### Reader tails separate into quota and block-read observations

The same io_uring helper was bracketed with cgroup-v2 CPU statistics,
checkpoint NVMe block statistics, and caller CPU/scheduling counters.
The container kept its four-CPU quota and 100 ms period. The mounted
checkpoint is on the partition of `nvme2n1`; the instrument records
the whole-device counters, including concurrent reads by both ranks.

Across the two measured SHM waves, all 66 reader windows were
unthrottled. Their longest batches were 6.33 and 6.34 ms. During
those windows the cumulative block read time rose by 775 and 784 ms
across 127 and 128 completed device requests. Cumulative block
time sums overlapping requests and does not represent application
wall time. The caller's runnable wait did not increase in either
of those windows.

The peer arm had seven throttled windows across 65 observed rounds.
Its longest throttled batches were 36.88 and 34.79 ms, versus a
maximum of 6.36 ms across the unthrottled peer windows. The largest
individual throttled bursts completed 64–128 device reads and added
11–64 ms of cumulative block read time, materially less than the
block-read accumulation seen in the unthrottled 6.3 ms outliers.
Scope-wide throttled CPU time is aggregated across tasks and is
not the latency of any single io_uring operation. The observations
support targeting the quota/reader interaction for the large tail
and retaining the smaller block-service tail as a distinct case.

All four waves preserved prompt and output tokens relative to the
prior reader experiment. One of two transport pairs also preserved
all speculative counters. The within-batch correlation leaves the relationship between peer IPC
and throttling unresolved. A matched reader
thread-count control at the same CPU quota and queue depth can test
whether the large tail is avoidable without allocating more CPU.

[Direct reader counters and matched receipts](../../benchmarks/results/20261208-ie-026/a12-stock-engram-reader-counters.json)

### Two reader threads under the same four-CPU quota

The historical peer-IPC profile varied only
`disk_offload_threads`, with the same retained compiler cache,
O_DIRECT io_uring backend, four-CPU quota, queue depth 16 per ring,
checkpoint and fixed 2K/C1 prompts. The reader partitions extents
across at most the configured thread count and limits active
workers by extent count and ring queue depth. A cap of two was
chosen to exercise fewer workers on this 64-row workload.

| Measure | 16 threads | Two threads |
| --- | ---: | ---: |
| Observed decode rounds | 65 | 66 |
| Reader calls over 10 ms | 5 | 0 |
| Calls overlapping CPU quota throttling | 5 | 0 |
| Median reader call across waves | 0.42–0.45 ms | 0.38–0.39 ms |
| Reader p95 across waves | 29.28–34.79 ms | 0.47–1.10 ms |
| Longest reader call | 35.68 ms | 6.29 ms |
| Median target graph replay | 27.72–27.78 ms | 15.81–15.83 ms |
| Decode TPS across waves | 97.67–105.66 | 155.27–158.79 |

Both prompt and output ID comparisons passed. One of the two
pairs also matched all speculative counters and draft rounds.
The direct reader tail and its CPU-quota correlation improved in
this sequence, while the two-thread experiment also entered the
historical fast graph regime. Session variability leaves the
causal contribution of reader thread count to graph replay and
whole-request throughput unresolved. Capture memory was 0.39 GiB
on both 16-thread ranks and 0.32–0.36 GiB on the two-thread ranks
at reported precision. The next comparison should reverse order
and retain the same correctness and resource boundaries. Longer
contexts and concurrency require separate qualification because
they can use a different number of concurrent read extents.

[Reader thread comparison and exact wave receipts](../../benchmarks/results/20261208-ie-026/a12-stock-engram-reader-thread-pair.json)

The reverse order reproduced stable reader timing at two threads.
Both settings were free of quota-throttled reader rounds in this
repeat. Active transport, queue depth and four-CPU quota were
verified again on the same retained compiler cache.

| Reverse-order lane | Reader rounds over 10 ms | Reader p95 | Median graph replay | Decode TPS |
| --- | ---: | ---: | ---: | ---: |
| Two threads, first | 0/66 | 0.490–0.494 ms | 22.53–22.57 ms | 114.32–118.78 |
| 16 threads, second | 0/65 | 0.580–1.305 ms | 15.79–15.85 ms | 155.41–155.47 |

Across the two execution orders, two threads yielded 0/132
throttled or over-10-ms calls, and 16 threads yielded 5/130,
all from the first order. In each order one of the two wave
pairs matched prompt and output IDs, speculative counters and draft
rounds. The other pair matched prompt and output IDs. The graph
speed regimes flipped when the order reversed. Thread count
therefore does not predict the historical graph speed regime here.
The two-thread setting is an experimental low-concurrency candidate
for the same quota. Order-sensitive graph behavior and larger
concurrent reads need their own controls before choosing any default.

[Reverse-order reader receipt](../../benchmarks/results/20261208-ie-026/a12-stock-engram-reader-thread-reverse.json)

### Bounded exact prefill vocabulary tiling

Radiance !111 at `e0748c59` computed a full BF16 vocabulary row
from the authenticated live prefill hidden state on dual R9700s.
The per-rank descriptor was M=1, N=124,160 and K=2,048. Tiles use
at most 6,144 output columns and declare a maximum workspace of
37,954,588 bytes per rank. Across the four frozen placements, all
248,320 gathered words matched the independent checkpoint result,
the original peer scored byte-identically, and focal wire parity
held. See the separate Matrix Hail Mary catalog for the staged
arithmetic research that this integration reuses.

The recorded warm project-and-copy interval was 3.17–3.21 ms per
rank. First invocation was 1.31–1.32 s. The interval excludes live
weight authentication, so it cannot establish a stock-relative
speedup or a serving throughput estimate. A fair integration
comparison should hold the live descriptor, exact reference,
peer layout and output contract fixed, separately measuring
preparation reuse and the steady projection cost. Treat the
one-row route as a bounded research implementation pending
independent schedules and matched stock timing.

[Live vocabulary timing, exact receipts and workspace](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-coalescing-prefill-vocabulary-live.json)
· [Matrix Hail Mary catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

### Fixed geometry for independent prefill projection

In a guarded isolated screen, GDN Block 0 and QSA Block 3 used
authenticated 32-row focal inputs and the pinned checkpoint weights on
each R9700. The runtime-native and actual-M dense outputs matched in
all 32 case/layout combinations. At M32 and M66 the relevant
synthetic-peer packs reproduced all eight corresponding focal stock
outputs captured in the live engine. Fixed M72 dense produced the
same focal words across the tested starts and geometries, equal to
the mixed stock output in all four rank/layer cases. It missed
17–36 words of the independently rounded reference per case.
It is a useful dispatch control and does not pass the exact
mathematical contract.

Native M32 took about 16.1–16.5 µs. Fixed M72 took roughly 54–70 µs
across the panel, adding material cost at solo geometry. This is
isolated operation time with prebuilt packs. It excludes padding,
request scheduling and all-reduce. The ROCm trace reported a
profiling queue fallback, so kernel provenance and representative
untouched serving performance remain unverified. Reproduction uses
`screen_prefill_projection_geometry.py` with authenticated prefill
captures, matching per-rank reference manifests and the pinned
experimental image, on one admitted discrete GPU at a time.

[Geometry screen source](../../benchmarks/results/20261208-ie-026/screen_prefill_projection_geometry.py)
· [Exact output hashes and matched operation timings](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-prefill-projection-geometry-screen.json)

### Live exact GDN and QSA workspace reuse

The isolated paired-block screen used the live certified projector
on the independent 32-row focal operands. It held one workspace
per GPU while alternating the Block 0 GDN and Block 3 QSA weights.
All 74 projections matched the independent checkpoint references.
Both operations fit in 13,386,500 declared bytes per GPU. No extra
full-range repairs were needed in these cases.

Warm median GPU intervals were 169–173 µs for repeated GDN weights,
177–196 µs for GDN with a weight repack and 159–165 µs for QSA with
a repack, across the two GPUs. First use took about 1.53–1.61 s and
includes initialization and compilation. The screen measures the
focal projection and repack, without the serving observer's
authentication, peer output copy or tensor-parallel reduction.
The stock geometry screen used different process launches and
smaller operation envelopes, so the timings do not establish a
matched whole-serving slowdown or a fresh-versus-reused allocation
speedup. The exact path remains a bounded research route.

[Workspace reuse source](../../benchmarks/results/20261208-ie-026/screen_prefill_projection_reuse.py)
· [Numerical and timing receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-prefill-projection-reuse-screen.json)

### Canonical final-mixer and vocabulary replay for a second prefill witness

On dual gfx1201, the existing exact-tiled arithmetic ran the replicated
final-mixer down-projection for the focal (M=32, K=8192, N=256)
rows in native solo and mixed prefill. The 10 MiB declared temporary
workspace per rank produced the independent BF16 words in all eight
checks. Warm setup-plus-projection GPU events were 0.53–0.56 ms per rank.
The first observations were about 232 ms. The projection changed five
stock mixed words per rank and restored exact head input. The scope and
provenance are in the recorded live receipts.

The staged vocabulary backend then ran (M=1, K=2048, N=124160)
per rank, with at most 37,954,588 bytes declared per tile. Five of eight
project-and-copy GPU observations were 4.37–4.58 ms. The others were
27.78–49.62 ms in the same session. There is no matched stock speedup
claim. The operation interval excludes checkpoint-weight authentication,
the peer substitution copy and TP vocabulary gathering. Its return
matched the independent BF16 reference at every tested position,
including the stock solo rounding differences. The next performance
comparison should reuse prepared exact workspace, measure warmed stock
and canonical variants under the same launch and capture conditions, and
attribute the timing outliers before selecting any serving integration.
The arithmetic lineage is in the Matrix Hail Mary catalog.

- [Down-projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-down-apply.json)
- [Vocabulary replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-head-apply.json)
- [Matrix Hail Mary catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

The follow-up isolated screen reuses the exact live focal operands and
published CPU hash on each rank. It evaluates six layouts per GPU at
M32, M64, M66 and M72 with controlled synthetic peers and relocated focal
rows, including both reproducible live stock shapes. Stock produced
0, 1 or 5 different BF16 words relative to the mathematical reference,
depending on geometry. Both the prepared tiled and fused exact paths
matched across all twelve rank/layout cells. The candidate projects only
the contiguous 32 focal rows. This tests relocation and arithmetic
against the live operand, with a fixed-size exact computation.

Paired warmed medians were 18.5–22.0 µs for stock, 444–480 µs for
tiled and 2,459–2,509 µs for fused. The exact tiled path was 22–25×
stock in matching cells and was the faster exact comparator. Retain this
route as a causal diagnostic. The fused path does not offer a speed
advantage for this descriptor. Interleaved operator-only A/B/B/A blocks
exclude relocation, checksums, setup, TP communication and scoring.
Reproduce with the recorded image and `screen_final_mixer_geometry.py`
using the private final-down capture, pinned AMD checkpoint and committed
`qwen4-verifier-a12-final-down-reference.json`, once per isolated GPU/rank.

- [Geometry screen source](../../benchmarks/results/20261208-ie-026/screen_final_mixer_geometry.py)
- [Matched geometry and timing receipt](../../benchmarks/results/20261208-ie-026/qwen4-verifier-a12-final-mixer-geometry-screen.json)

### Position-56 vocabulary projection on dual gfx1201

The operator screen at `e20d45c4` used the authenticated position-56
hidden row and pinned AMD Qwen4 vocabulary shards. Each rank projected
124,160 BF16 values from width 2,048. Native ROCm took 0.84–0.94 ms over
M1, M4 and M8 with synthetic peers and relocated focal rows. Its output
changed by up to 56 words on rank 0 and 83 on rank 1 relative to M1.
vLLM's batch-invariant route was stable over all four placements and
took 1.40–1.80 ms, with 43 and 60 words differing from the exact CPU
reference on the respective ranks.

The exact staged route processed the same focal row in 1.23–1.28 ms
across warmed tiles. It matched all reference words and declared
about 36.2 MiB of tile workspace. The separate live guarded replay
took 15–18 ms per rank including plan construction and tile copies.
The warmed tile sum excludes those costs and scheduling. This gap
makes verified plan reuse a candidate for evaluation, with persistent
VRAM cost and eviction behavior measured alongside latency. Retain
the current exact route as the arithmetic control. The batch-invariant
route has a different numerical contract.

Reproduce with `screen_successor_lm_head.py --next-wire` on the
recorded ai-deploy image, using the two private live capture directories
and independently generated vocabulary plan. The same pinned image
and checkpoint were used for the isolated routes. No inference TPS
or general serving claim follows from the isolated timings.

- [Geometry screen receipt](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-geometry-screen.json)
- [Live causal replay and timings](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-causal.json)
- [Independent CPU vocabulary reference](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-reference.json)
- [Matrix Hail Mary catalog](MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md)

### Fresh target-only prefill with the full guarded correction

The 32-token Python history and 34-token C# peer ran in four placements
with zero drafts. The same eight-request observer-on wave took
0.918 s with stock arithmetic, 2.120 s with the decoder projection
panel, and 3.573 s with decoder and vocabulary projections. There was
one session per arm. The corresponding observer-off waves took
0.871–0.968 s. These measurements include request handling, observer
work, checksum and capture overhead, and the concurrent admission
bracket. They measure neither decode TPS nor a production optimization.

The 39 decoder projections total 8.43–29.38 ms of recorded GPU event
time per rank and focal placement. The vocabulary event measured
4.33–4.58 ms after its first recorded placement at 22.96–27.37 ms.
These are rank-local sums, with possible overlap across ranks. The
large gap between operator events and bracket wall time makes
instrumentation and projection setup material investigation targets.
The head code hashes the full loaded BF16 shard before each focal
application, transferring 508,559,360 bytes per rank per application
into the digest path. The current evidence establishes the byte count,
while the elapsed contribution of this operation still needs a
dedicated span measurement.

Reproduce using the resident zero-draft harness and the sealed
32/66-token held-out plan from the corresponding receipts. Keep the
matched observer-off waves and the same peer and admission order.

- [Wall and GPU event timings](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-timing.json)
- [Decoder certification](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-decoder.json)
- [Vocabulary and wire parity](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-head-causal.json)

The instrumented replay reproduced exact raw logits and the matched wire.
Each full shard hash took 320–369 ms per rank per invocation. Projection
took 4.5–27.7 ms, each remaining guard span was below 0.6 ms, and the
observer-on bracket took 3.522 s. The two ranks can overlap, so their
hash times must not be summed to estimate elapsed overhead. These
measurements establish the per-invocation host/device weight digest as
the largest measured vocabulary span on this diagnostic. Evaluate a
bounded bracket-scoped weight identity check while retaining independent
exact output verification and the authenticated opening and closing
weight hashes.

- [Timed replay and exactness receipt](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-head-attribution.json)

The bracket-scoped guard hashed each rank's shard at the opening and
closing placements and checked the same tensor identity at the two
intervening placements. Every projected row still matched its CPU
reference, and all 320 preceding projection receipts and peer and
observer-off outputs reproduced. The observer-on wave took 2.872 s
versus 3.522 s with a full weight hash per application, a measured
18.4% reduction in this one paired diagnostic comparison. Full hashes
took 328–336 ms and intermediate identity checks 14–27 µs per rank.
Retain this for the sealed immutable-weight diagnostic. It uses closing
authentication and detects some changes only at bracket completion.

- [Bracket-scoped hash comparison](../../benchmarks/results/20261208-ie-026/a12-independent-prefill-v2-head-bracket.json)

### First verification vocabulary projection with fixed four-row geometry

On the authenticated position-58 BF16 head operand and stock checkpoint
shards, padding or splitting into groups of four produced one bitwise
result across six isolated layouts spanning M1, M2, M4, M8 and M16.
The stock route reproduced both captured live M1 and M4 outputs. The
fixed-four-row route matched the historical M4 output, including its
23 and 40 disagreements with the independent canonical reference on
ranks 0 and 1, respectively. The batch-invariant library route also
held across the layouts but had 29 and 33 disagreements with the
canonical reference. Both alternatives need a declared numerical
contract before applying them to serving.

Isolated warmed GPU event averages for fixed-four-row were
0.83–0.84 ms through M4, 1.66 ms at M8 and 3.31–3.32 ms at M16.
Native stock was 0.82–0.91 ms across these layouts. The library
batch-invariant route took 1.74–1.86 ms. The independent exact GPU
route matched every word in the focal row and summed to
1.19–1.27 ms across warmed tiles. These averages use synthetic
peers, exclude collectives and scheduling, and do not include
prepare or copy costs for the exact route. The repeated full weight
projection makes fixed-four-row a poor candidate at higher concurrency.

- [Operator screen and exact implementation revision](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-geometry.json)
- [Checkpoint arithmetic and distribution measurements](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-reference.json)

Warming all exact vocabulary tiles together reproduced the independent
position-58 and held-out position-56 vectors in eager execution and
in graph replay after replacing and restoring the focal inputs. The
screen held one shape at a time on each rank. For M1, M2 and M4,
declared scratch and output took approximately 732–737 MiB per GPU.
Observed warmed eager intervals including all tile output copies were
2.41–2.72 ms and graph intervals were 2.30–2.36 ms. Setup took
2.4–6.1 ms. Unlike the previous tile-sum result, the warmed intervals
cover the full rank-local vocabulary output. They exclude startup
weight authentication, TP gather and the rest of target inference.
Retaining all three shape-specific plans would require about 2.15 GiB
per GPU before graph or model overhead. Test one fixed M4 plan for
smaller admitted shapes to share that residency. Treat this as an
isolated exact candidate, with no throughput, capacity or serving
qualification inferred from the operator measurements.

[Prepared exact head and graph relocation receipt](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-prepared.json)

## R-P74 · CPU placement under a fixed TP2 serving quota

[Resident crossover](../../benchmarks/results/20261218-ie027/placement.json)
at `d5a899b50adabbc6d86ee0d6211aefe999512417`, image ad72d5ba9606,
Qwen4 AMD MXFP4, disk BF16 Engram, FP8 KV, FP8 DFlash2 width three.
At 2048+128 on dual R9700, allowing four distinct physical cores on
the Ryzen 9600X under the same four-CPU quota improved C1 median decode
from 110.90 to 117.22 and 119.50 TPS, returning to 105.89 after restoring
all logical CPUs. C2 aggregate moved from 110.12 to 133.07 and 136.08,
then 113.15 TPS. C1 throttled periods fell from 16 to 2–3 and acceptance
held at 96/99. This compares placements within one experimental launch.
It did not establish correctness under restricted placement or memory
savings. Reproduce the [four phases](../numerical-assurance/IE027_SERVING.md#cpu-placement-crossover)
after checking sibling topology. Retain as a scheduling option for
independent evaluation on an otherwise qualified profile.

## R-P75 · FP8 versus BF16 draft on the experimental four-row profile

[Order and timing comparison](../../benchmarks/results/20261218-ie027/order.json)
at `45eaf5febfc60cb43d68265ddba405ecef1a6d0a`, [four-row dispatch](../numerical-assurance/IE027_SERVING.md#four-row-rdna4-dispatch-experiment)
at `25496d07be51ea40dfb09b5bd1a25004439b63ca`, image 16c00b7ded72.
On dual R9700 at 2048+128, C2 median aggregate was 133.41 TPS with
FP8 versus 100.83 with the same draft in BF16. Separate launches
confound timing. Both preserved the focal C# continuation and failed
scheduler peer parity. No stock speedup or memory reduction established.
For reproduction remove only the draft quantization key from the
32K experimental profile and follow the [ordered panel](../numerical-assurance/IE027_SERVING.md#peer-and-draft-isolation).
Keep FP8 as the research candidate. Neither route is release qualified.

## R-P76 · Smaller prefill budget did not reduce paired stalls

[6144 control](../../benchmarks/results/20261218-ie027/boundary.json)
at a3ad7f4500039ddd4c42696792e1809cef8ccbad and
[4608 experiment](../../benchmarks/results/20261218-ie027/budget.json)
at 1ef9fcdefde6adbe173305abd4d9773ab9a7c078 used experimental
16c00b7ded72, dual R9700, Quark MXFP4, FP8 KV and FP8 DFlash2 width
three. Follow the [budget protocol](../numerical-assurance/IE027_SERVING.md#prefill-budget-comparison-and-gdn-evidence-correction)
at 32512+256, one solo and three pairs per launch. Warm C2 aggregate
fell from 30.24/29.88 to 28.60/28.61 TPS. First-pair worst gaps were
5.446 and 5.482 seconds respectively. The faster single 4608 solo run
cannot establish a gain across launches. No preemptions, resource
savings or stock advantage established. Retain 6144 for comparison.

## R-P77 · Long cold-prefill interference on the grammar derivative

[Capacity receipts](../../benchmarks/results/20261218-ie027/long-context)
at a1ce18777e32c11a4aa33cc4dbd1a35474cce0b9 and
[short waves](../../benchmarks/results/20261218-ie027/acceptance.json)
at 4a5574a7356f3c877584cf24a80f37ff59d6854f used image ff59bd7576ae,
same hardware and precisions as R-P76, 131072 context, disk Engram,
2.5 GiB KV per rank. Follow [R13](../numerical-assurance/IE027_SERVING.md#r13-retrieval-and-concurrent-cold-prompts)
and [R14](../numerical-assurance/IE027_SERVING.md#r14-combined-128k-image-screen).
Warmed 2048+128 C2 aggregate reached 132.24 TPS. Fresh pairs at
65280+256 and 130816+256 reached 13.11 and 6.22 TPS including prefill.
Zero preemptions. At the latter length first-token times were 34.67
and 79.43 seconds. Decode overlap was approximately 1.75 seconds.
Avoid recommending cold long pairs for interactive latency. This is
a workload boundary, with no matched stock comparison or resource
savings claim. Peer and sampled action gates remain failed.

## R-P78 · Per-owner head split rejected, fast C1 launch retained

[Implementation and paired receipts](../numerical-assurance/IE027_SERVING.md#a02-owner-split-rejected)
at 7f653b91297595d5b23c1073e71d978a1cb24446, owner image 6e3eaf04d6e9
against R14 ff59bd7576ae. Same dual R9700 128K precision profile as R-P77.
Reproduce the ordered panel followed by one warm and three measured
2048+128 waves each at C1 and C2. The two-request change preserved native
owner widths at the cost of another head projection and gather. C2 aggregate
fell from 132.24 to 103.16 TPS across launches. First reported peer-second
score change shifted from index 2 to 4, first token change stayed at 16.
Reject. C1 bypassed the intervention and reached 151.41–155.25 decode TPS,
median 155.15. Preserve the fast launch as a reference for future matched
performance work. No causal speedup, stock comparison or memory saving
established. Timing comparison is confounded by startup and warm history.

## R-P79 · Same-image direct and DFlash2 after mixed-batch repairs

[Matched receipts](../../benchmarks/results/20261218-ie027/matched/) at
35fe036 (packaging aed7216), image 04d072795901, same R-P77 hardware
and precision. See [R25](../numerical-assurance/IE027_SERVING.md#r25--matched-serving-gate)
for the profile. After ordered parity, one warmup and three measured
2048+128 waves, median C1 request decode rose from 30.1 to 100.6 TPS
and C2 aggregate from 69.5 to 129.0 TPS. C1 median TTFT increased from
398 to 439 ms. DFlash2 accepted 288/297 C1 and 576/594 C2 draft tokens.
These synthetic prompts are exceptionally draft-friendly. The comparison
is against corrected target-only execution, not old speculative serving.
Block geometry differs. No resource savings claim. Tool action 29/30.
Retain scoped normalization and mixed projections for further qualification.

## R-P80 · IE027 R29 reader crossover and fast launch

[Wave receipts](../../benchmarks/results/20261218-ie027/draw/crossover.json)
from ai-deploy ie027-cross-XhGRSNRP. Use the [R28 profile](../numerical-assurance/IE027_SERVING.md)
at 02751a41a0c00d3d6f1734350d90809a31e76a6f, image
69627fa234b68370ecbcd345c2c13cf822a12191bdeb134f94561e8cc423d1fe.
This compares two experimental settings of the same candidate.
Keep the four-CPU quota, queue depth 16, PyNCCL and graph settings.
Change only disk_offload_threads in QWEN4_ENGRAM_CONFIG across fresh
launches in table order. Confirm io_uring thread count in startup logs.
After smoke, alternate C1 and C2 using the R13 capacity runner, 2048
input and 128 generated tokens, fresh salt per wave. Discard one warm
pair then measure four pairs per launch. Report medians across waves.

| Reader threads | C1 decode TPS | C1 TTFT s | C2 aggregate TPS | C2 TTFT s |
|---|---|---|---|---|
| 16 A1 | 92.51 | .396 | 128.67 | .639 |
| 2 B1 | 111.73 | .396 | 102.07 | .629 |
| 2 B2 | 107.01 | .395 | 101.32 | .645 |
| 16 A2 | 151.91 | .400 | 130.25 | .643 |

All 32 measured waves matched output IDs by prompt within concurrency,
with no preemptions or prefix hits. C1 accepted 96/99 each. C2 accepted
192/198 except B2 fourth and A2 first, both 192/195. Peak sampled VRAM
17.01 GiB or less per card (100 ms host sampling during the waves).
Every observed CPU quota period showed throttling. The two 16-thread
launches each read 192,380,928 bytes across measured C1 waves according
to container I/O accounting. Their median sampled GPU clocks were
2976/3035 and 2760/2748 MHz. Neither higher clocks nor greater acceptance
explains A2's faster decode. C1 ranged from 150.26 to 155.2 on A2 alone.
Keep 16 for now. Fewer readers did not reliably recover C1 or improve
paired throughput here. No sustained speed, resource savings or general
causal claim. Separate target and draft time before further tuning.

## R-P81 · IE027 R31 shared-expert stream selection

[Raw wave summaries](../../benchmarks/results/20261218-ie027/draw/shared-stream.json)
from ie027-streams-LNmAfgLN. Repeat R-P80 A1 twice, with only
VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 added to the service. Apply
[the opt-in override](../../upstream/vllm-qwen4-engram/compose.ie027-shared-stream.yml)
after compose.ie027-target-draw.yml. Omit it to roll back. The pinned
TP2 MoE runner's shared_experts.py (SHA-256
f217b9bbd99db5f69c8fb460b5656435ceee564830b070dab7f959859fd66bce)
consults this setting when creating an auxiliary stream. Internal modular
kernel overlap is independent. No device trace establishes individual
kernel scheduling here.

| Fresh launch | C1 decode TPS | C1 TTFT s | C2 aggregate TPS | C2 TTFT s |
|---|---|---|---|---|
| 1 | 154.81 | .375 | 132.71 | .607 |
| 2 | 153.99 | .380 | 132.35 | .619 |

Both medians reached the target. The preceding unchanged 16-thread
controls ranged from 92.51 to 151.91 C1 and 128.67 to 130.25 C2.
Same R26 experimental image throughout. These are independent launches,
not a causal speedup estimate over stock. Each warmup and measured wave
matched the A1 prompt/output hashes and finish reasons. C1 accepted 96/99
per measured wave. No prefix hits or preemptions. Peak sampled VRAM
was 17.19 GiB or less per card. No demonstrated memory saving.
The first measured C2 wave after the restart had 3.11 s TTFT for both
requests and 60.27 aggregate TPS. Queue time summed to under 0.1 ms,
prefill to 6.21 s. Keep that outlier. Warmup did not cover every prefill
shape. Continue functional and long-context checks before selection.

## R-P82 · IE027 R34 task-shaped throughput and queueing

[R34 workload, revision and commands](../numerical-assurance/IE027_SERVING.md#r34--betterbench-standard-workload-on-the-speculative-profile)
and [receipts](../../benchmarks/results/20261218-ie027/draw/standard.json).
Same R-P81 experimental dual-R9700 profile, 128K configured, two active
sequences. The standard category-weighted median decode score was 112.81
TPS. Two versus one submitted requests increased aggregate throughput
from 106.33 to 147.99 TPS. Eight submissions reached 156.09 with six
waiting and median TTFT 12.835 s. Favor two for interactive use. No
stock speedup, correctness grade or resource saving inferred. Preserve
the workload separately from synthetic 2K decode and long-context tests.

## R-P83 · IE027 R41 stock early GDN input projection

[R41 controls and replay](../numerical-assurance/IE027_SERVING.md#r41-paired-early-gdn-qkvz-decision)
and [acceptance deltas](../../benchmarks/results/20261218-ie027/draw/qkvz-acceptance.json).
Use cfb6b6574d59cb4dc8ca6143fad5f27b04c00ad4 R40 one-line ablation on
69627fa234b6 with R31 stream override. Integrated TP2 graph serving,
2048 input plus 128 output. Three measured C1 draft waves were
157.69–158.81 TPS versus 115.45–115.48 invariant. Median C2 wall
output 132.19 versus 100.78 TPS. C1 accepted 288/288 versus 288/297
draft tokens, C2 576/585 versus 576/591. Direct rates were nearly
unchanged. Single launch per arm, fixed order. Earlier invariant
launches reached 154 TPS. Launch variability and arithmetic effects
are confounded. No repeatable speedup or resource saving claimed.
Reject for serving because both stock arms missed two tool actions.
Preserve as a diagnostic control for graph timing and historical parity.

## R-P84 · IE027 R42 shorter CPU replenishment period

[R42 commands, profile and evidence](../numerical-assurance/IE027_SERVING.md#r42-cpu-quota-period-crossover).
On 859a7d6d5892cfcc34852372378ab6df06d80925 R31 invariant configuration,
switching from 400000/100000 to 100000/25000 microseconds on the same
experimental container kept four CPUs. C2 wall output at 2048+128 improved
from 132.81 to 140.83 and 132.92 to 141.56 TPS, returning to 133.46 and
131.65 after rollback. C1 p95 chunk gaps fell from 47 to 26 ms while
median gaps increased. C1 decode throughput remained near 155 TPS.
No CPU budget saving or upstream stock comparison. Preserve for evaluation
on the task-shaped suite, including slower launches. Synthetic hash maps
matched and one sampled tool gate passed at 25 ms.

## R-P85 · IE027 R43 25 ms BetterBench follow-up

[R43 measurements and limitations](../numerical-assurance/IE027_SERVING.md#r43-fresh-25-ms-betterbench-launch).
At 80ac35c11190ec21b2dd1e7eda303811678d693b the R-P84 period override
started successfully. Aggregate output TPS improved 147.99 → 163.08 at
two submitted and 156.09 → 177.29 at eight submitted with two active.
Weighted single-stream remained near 113 TPS. No additional CPU budget.
Four concurrent lengths differed across launches. Keep experimental and
investigate request scheduling before selection. No stock comparison.

### R-P86 · IE027 four-core placement with 25 ms quota period

[R64 evidence and reproduction](../numerical-assurance/IE027_SERVING.md#r64-cpu-placement-crossover).
At e7a3411 on dual R9700, experimental image 5f00c2afaadc, restricting
the running candidate to CPUs 1–4 raised C1 synthetic decode from
154.45 to 199.31 TPS and full-request throughput from 106.95 to 125.54.
Restored decode 153.98. No extra CPU quota, no C2 gain, slight TTFT cost.
Identical output hashes on these waves. Compare against experimental
wide placement only. Check cold starts and mixed workloads before adoption.

[R65 cold container follow-up](../numerical-assurance/IE027_SERVING.md#r65-four-core-cold-container)
on 75594624dfbc7b7c8a3bba6799fa3b64ee925303 reproduced the synthetic
C1 gain with reversed phase order (199.64 → 161.95 → 200.18 TPS).
Eight solo replay rates had median 127.04, with exact direct parity on
the 24-request replay. Use the experimental four-core override only
after checking topology. No evidence of universal 200 TPS serving.

### R-P87 · IE027 integrated standard workload

[R66 full panel](../numerical-assurance/IE027_SERVING.md#r66-standard-workload-on-four-cores)
at b869b77241ebcf44381d2e487fbd8ee42c721d2c measured 152.37 weighted
single-stream decode TPS vs 112.55 on experimental R43. Two submitted
aggregate fell 163.08 to 157.88. Keep the four-core option experimental.
Reasoning counts in the benchmark, 41/80 measured solo responses lacked
answer text at length. Multiple changes and cold-launch variation limit
attribution. No stock or completed-task speed claim.

### R-P88 · IE027 C# exact task timing

[R70](../numerical-assurance/IE027_SERVING.md#r70-matched-c-depth-tasks)
on a96f47accecc09bc4d5fdf2f58c34c1f5bc218fe, same four-core R61 image,
target-only versus FP8 DFlash2 width three. Client time for 16 responses
fell from 67.30 to 43.26 s with 5004 tokens and identical final answers.
Both missed the same task. Separate launches, one trial, no stock speed
claim. Retain the direct control for future task comparisons.

### R-P89 · IE027 framework task timing and reasoning cost

[R79 EF and R80 Razor](../numerical-assurance/IE027_SERVING.md#r79-entity-framework-quality)
at 0439d684fbf2ce61df0784df37b6add940ae1586 and
577b17fa1c0aa9fb5fc042f35e961d3651a6988e on the R61 image. DFlash2
FP8 width three versus experimental target-only reduced summed client
times from 128.56 to 83.96 s for three EF requests and 15.09 to 9.01 s
for three Razor requests. Exact final responses, 4/6 grades on both.
One EF cutoff, separate launches, no grading time or stock comparison.
Use R70 configuration and original framework fixtures as documented.

[R85](../numerical-assurance/IE027_SERVING.md#r85-thinking-off-quality-cost)
at 9aac95ef5bfc3599e608da70be8bb73e13127d79 reduced generated tokens
16006 to 1364 by requesting thinking off. Reject as a coding default.
Grades fell from 19/22 to 14/22. This changes the model request and
does not accelerate individual kernels. Preserve high reasoning and
separate transport success from task correctness.

### R-P90 · IE027 owner benchmark client time

[R121](../numerical-assurance/IE027_SERVING.md#r121--time-to-complete-the-owner-workload)
uses R61 image 5f00c2afaadc on dual R9700, two-slot four-core configuration,
serial requests. Application receipts c7987ccd48f1494659ba7285c7efffda461403db,
combined grades 82871cfa1f7f71a63b3bd8e2fcdfaccbe6187b53. FP8 DFlash2 width
three reduced summed client time 37.82% against experimental target-only.
Same final text and grades across 42 tasks. Three failed cutoffs accounted
for 211.87 of 418.24 speculative seconds. See R121 for reproduction.
Keep the fast-start limitation and failed tasks in subsequent comparisons.
No stock, kernel-only or sustained-rate claim.

### R-P91 · Decode-only capture memory lead

[R128 trial](../numerical-assurance/IE027_SERVING.md#r128--decode-only-graph-capture)
on experimental R61, TP2 MXFP4 with FP8 width-three DFlash2, capture
sizes 1/2/4/8. Against the experimental R118 profile the two ranks
reported 0.28/0.28 GiB of capture memory instead of 0.61/0.67 GiB.
This is a rounded capture measurement, not verified spare KV capacity
or a stock comparison. Four-request smoke reached the slow timing range
and the raw formatting failure persisted. Retain only for future
memory-limited experiments with fresh mixed prefill and concurrency gates.

### R-P92 · HSA registration on R61

[R130 setup, override and receipts](../numerical-assurance/IE027_SERVING.md#r129-and-r130--hsa-registration).
TP2 2048/128, width three, four physical CPU cores, 25 ms quota period.
Against experimental R65, C1 median decode rose 199.64 to 211.58 TPS
and C2 aggregate including prefill rose 142.28 to 147.89. Identical
acceptance and request hashes. No additional GPU, memory savings unknown.
This is one integrated synthetic launch per arm with high draft acceptance,
not a stock comparison or a guarantee across starts. Test on ordinary
mixed prompts before adoption. Leave profiling sessions unchanged.

[R131 fresh start and mixed replay](../numerical-assurance/IE027_SERVING.md#r131--hsa-repeat-and-mixed-requests)
at bc64cc043a10e31cef0bf169f4871856770f4df6 reproduced 211.09 C1 decode
and 147.87 C2 aggregate. The 24-request mixed replay reached 134.20
aggregate versus R65 122.19 TPS, identical recorded outputs and lengths.
Session warmup history differed. Retain for integrated standard evaluation.

[R132 standard panel](../numerical-assurance/IE027_SERVING.md#r132--standard-hsa-panel-and-request-166)
at 6f8c0374a05a5c4194524f9e5f30e7b84e6ba6f1 rules out relying on this
override for stable speed. Weighted C1 decode 94.85 vs 152.37 TPS.
Aggregate at eight submitted and two active rose to 187.40 from 167.29,
with six queued. One capped reasoning hash differed. Do not promote.

### R-P93 · Stable queue choice across standard starts

See [R163 setup](../numerical-assurance/IE027_SERVING.md#r163-fresh-start-and-paired-long-prompts)
at 8a42102ccab7ec3a541b1aa4c4089256df1d2888. Dual R9700 TP2, AMD
Quark MXFP4, disk BF16 Engram, FP8 KV and FP8 width-three DFlash2.
Setting DEBUG_HIP_DYNAMIC_QUEUES=0 in the isolated process maintained
152.94 and 153.10 weighted decode TPS with 207/207 exact matches to
R151 on each start. R164 took 424.94 seconds of C# request time vs
680.98 in R154 with the same image and dynamic queues. One answer
changed, no grade change. Integrated experimental comparison, no stock
speedup claim. Prior launches could already be fast. Prefer this option
over the HSA override for further qualification. Scope the HIP setting
to the service. No measured memory savings.

### R-P94 · Throughput with deterministic cutoff membership

Helper and fixture at 86900cf8051ecb91f1d71c5c217ac61e515fa6b5.
[Packaged measurements](../numerical-assurance/IE027_SERVING.md#r170171-packaged-standard-comparison)
at 42042c825b501e83219ff62e3dddb0e6b3603574. Same R-P93 geometry.
Tied sparse blocks use the prefill ordering rule on decode. Extra
temporary output 2 KiB per row. The first packaged start measured
152.45 weighted decode TPS, within 0.65 TPS of both R-P93 starts.
The 1.96× ratio is DFlash2 vs matched target-only (77.92 TPS).
It is not a gain from the tie kernel. At eight submitted, only two
were active and p95 TTFT reached 18.65 s. Preserve that distinction.

[Owner workload](../../benchmarks/results/20261218-ie027/draw/owner-r173.json)
at eb057aadb9e06a8023778c191f7cc0513b2ce576. Integrated request time
668.53 to 422.71 seconds (1.58×). All 42 paired answers and finishes
agree, 37 graded correct, three historical text differences on failed
length-capped tasks. Keep opt-in pending qualification. No cross-model
or isolated kernel speed claim.

## Standalone scheduling and precision

These R9700 results use standalone Radiance. For reproduction start with the linked model guide, recorded plugins and exact session arms. See the [transfer matrix](../performance/TRANSFER_MATRIX.md) before changing hardware. TPS here is aggregate wall output including first-token wait.

### R-P95 · Muse Efficient shared head and adaptive depth

Evidence tree `696990ad52af6f255d0272a5186d2483d9795473`. Compare shared a0 and auto a1 with the mixed-bit DFlash2 bundle, INT8 KV, 171 input and 256 forced output after a 32-token warmup. Each cell is one wave. These compare two experimental schedules.

* [TP1 setup](MUSE_SINGLE_GPU.md) and [VaFrdsK3](../../benchmarks/results/20261222-muse-solo/receipts.json) — C32 improved from 505 to 616 TPS. C1 moved from 157 to 155. The separate head change reduced weights from 16.57 to 14.06 GiB compared with original a2. Sharing requires an unsharded descriptor here.
* [TP2 setup](MUSE_SCHEDULER.md) and [MCAo5hC1](../../benchmarks/results/20261222-muse-auto/receipts.json) — C32 improved from 903.8 to 982.7 TPS while C1 fell from 241.8 to 175.2. Keep shared for general use. Test auto on sustained mixed workloads. The [TP2 head](MUSE_FLAGSHIP.md) has its own rank checks. Preserve the [assistant comparison](MUSE_DFLASH2.md) separately. Neither schedule establishes universal greedy parity.

### R-P96 · Nanbeige IQ8R throughput profile

Evidence tree `4f1a9d5517913d7d4f59e644e275932d301f83c5`. Reproduce with the [TP1 guide](../../upstream/nanbeige43/PERFORMANCE.md) and [4gujhVXm arms 0 and 1](../../upstream/nanbeige43/evidence/tuning.csv). Both use INT8 KV and seven proposals reduced to three from two active decodes. Raising budget from 2048 to 8192 and admission from 32 to 64 together improved C32 median wall TPS from 795.9 to 889.4 over three cold 512+128 waves. First-token median fell from 2.324 to 1.384 s while stream speed fell from 57.2 to 50.7 TPS. Prefer this opt-in for concurrent text and retain the draft control for solo. TP2 and adapter combinations need separate evidence.

### R-P97 · Nanbeige E4M3 KV and IQ8R kernel limits

Same tree and [run matrix](../../upstream/nanbeige43/PERFORMANCE.md#alternatives) as R-P96. Keep both alternatives experimental.

* l0Ex511j at budget 8192 — E4M3 reduced C1 wall TPS from 194.6 to 148.4 despite one favorable 32K stream observation. The [separate replay](../../upstream/nanbeige43/evidence/tuning-kl.json) measured mean KL(BF16 || IQ8R) of 0.002390 with INT8 KV versus 0.008286 nats with E4M3 on 211 positions. Replay budgets differed.
* NLywXynD — only explicit plugin ordering proved selection in the [dispatch log](../../upstream/nanbeige43/evidence/tuning-dispatch.txt). The two-wave narrow path at K3072 N21504 reached 196.1 versus 183.7 TPS at C1 512+256, but all three output digests changed. Reject an equivalent-work speed claim. Confirm dispatch and reproduce the original output before reconsidering.

### R-P98 · Nanbeige adapter cost control

Evidence tree `e77c92206acde9a3d4bad6ca7d7e3f128e80c7f7`. Follow the [step-51 replay and serving checks](../../upstream/nanbeige43/LORA.md) for the TP1 IQ8R target-only control. Off to on moved C1 from 70.18 to 67.63 TPS and C32 from 713.25 to 673.08. Use the paired route to isolate adapter overhead. Do not combine this cost estimate with the separate DFlash2 schedule above.

## 2026-12-29 • standalone 2.14 • Muse Efficient

[ABI 54 candidate and matched controls](../../upstream/standalone-214/GPU.md)
on R9700. TP2 short C32 averaged 1,048 → 1,081 TPS. Mixed C32 moved 522 → 526.
Two independent candidate workers reached 592 on that mixed panel. TP2 immediate
261,120-token replay TTFT fell 112.66 → 1.81 s, while cold TTFT rose 112.70 → 114.75 s.
Keep adaptive shared-head scheduling. The isolated gate bypass did not recover old
scores. Retain the ABI 53 rollback and review changed greedy trajectories before promotion.

## R-P86 · Refreshed Muse IQ4R V4 concurrent prefill and TP2 fusion

Use [the Muse-only numerical build](../../upstream/standalone-214/CONCURRENCY.md)
for the refreshed flagship on R9700. Keep the original 2.14 speed build as
a negative control. The combined build reached 589–592 aggregate output
TPS at C32 on distinct 512-in/128-out requests, versus 499–500 for the
corrected reference. The 171-in shared-prompt result is a different workload.
An unrestricted prefill batch changed scores even where every emitted token
matched. Keep the short-prompt test. The new TP2 fusion has no TP1 equivalent.
[Matched results and rejected candidates](../../benchmarks/results/20261229-iq4r-concurrency/README.md).
