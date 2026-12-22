# Muse Glimmer 1.5 INT4 Efficient DFlash2 experiments

Standalone research on AI Deploy, 22 December 2026. Keep the grouped !117 target
kernel and !118 trained vocabulary. No change to production, vLLM, or Qwen4.
See the [original tuning](MUSE_INT4_TUNING.md), [reproduction guide](../../upstream/muse-meta/spec/README.md),
[per-wave receipts](../../benchmarks/results/20261222-muse-spec/receipts.json),
[retained payload audit](../../benchmarks/results/20261222-muse-spec/retained.txt)
and [instrumented timings](../../benchmarks/results/20261222-muse-spec/profile.json).

## Setup

Two gfx1201 cards, exact TP2 transport, i8 KV, 131072 configured context,
32 slots, budget 4096, 2048 MiB prefix storage, 16 snapshots. DFlash2 proposes
15 tokens, switching to three from three active decoding sequences. All lanes
retain the grouped target kernel. The streaming panel uses a 171-token prefix,
32 generated tokens for warmup, then 128 each. The initial exploratory run
P9ex36A2 uses 256 for the measured solo rows. Read row.count for exact length.
Concurrency labels denote synchronized submissions. See peak for sampled
running requests. The workload panel uses 192 forced tokens for each of five
prompts, then the same five together. Serial TPS is 960 divided by the sum
of the five wall times. Acceptance counts all accepted/proposed drafts.

The experimental endpoint was borrowed under a sequential lease. A session
may contain completed lanes before a later model fails admission. Keep these
receipts separate from successful sessions. P9ex36A2 ended on draft-min-accept
0.35, an invalid token count. q2dVw3KS reran it at 1.5. YIIW4C0i ended on
missing gemm_nt_q_gated FP8 coverage at M64, N19968, K6656 on both ranks in
five draft layers. GjTZSKlP ran with separate operations. None of these failures
warranted a fallback to a different target. The 576 retained weight payloads
matched by name across all three files. The original is 18516574208 bytes,
FP8 20040729600 and IQ8R 20050981888.

## What transfers

The existing DFlash2 block has an on_wire hook, a vocab-sharded target-head
path and a separate physical draft copy. The shared plugin requests the same
packed projection as the target with a new FP32 logit buffer. In GjTZSKlP/a2
the runtime selected muse_qad_head for both #1281 and #1458. Per-card static
weights fell from 8.67 to 7.41 GiB, while the configured KV allocation stayed
14.21 GiB. This saves runtime residency without changing the file or proving
more concurrent requests fit. The original BF16 draft projection cost about
3.02 ms per profiled call per rank in GjTZSKlP/a5. Rank times overlap. The
profiler restores synchronization, so do not extrapolate that number to TPS.

The baseline mixed-bit draft, FP8, shared head and IQ8R all matched the first
control on the ten 192-token greedy sequences in GjTZSKlP. The five-prompt
serial rates were 129 and 167 for the controls, 183 for FP8, 135 for the
shared head and 134 for IQ8R. In YIIW4C0i IQ8R gave 131 between controls at
184 and 182. Neither test justifies IQ8R as a speed default. q2dVw3KS shows
replication raised device usage and failed to improve the first measured
C1/C4/C16/C32 panel. Hybrid lookup changed two mixed greedy outputs even
though verification remained enabled. Neither lookup nor suffix reuse gave a
consistent gain. Keep the existing numerical limitations in the tuning note.

## Coupling, reuse and calibration

wE1Yj97j uses target temperature 0.7 and seed 9821 for the five cases alone
and together. The preceding short streaming warmup is greedy. Block and
traversal verification are supported alternatives to the ordinary coupled
walk. Token hashes across different sampling paths are not a quality oracle.
The temp patch only altered the fallback. core/engine_draft.cpp passes
RAD_DRAFT_BLOCK to core/sched/mtp_couple_plan.h to pack request temperature,
which abi/rad_spechub.h prefers over q_temp. The observed coupled and modified
fallback runs gave the same tokens. This is a negative control, not effective
independent calibration. Keep future calibration target-aware by changing
the actual proposal law consistently on both sides of verification.

A rejected token changes the conditioning prefix. Later proposals are useful
only if checked under the corrected history. Prompt lookup and suffix reuse
are bounded ways to exploit repetition. The sampled traversal operates on a
chain. Muse lacks the complete tree path that Qwen's architecture wires for
its trunk. See arch/qwen35_fp8/qwen35_fp8.cpp versus the Builder muse.cpp.
Do not turn on a selector tree alone. Tree masks, position/KV ownership,
commit of exactly the accepted path and matched latency would all need tests.
No tree, rejection-conditioned training or unverified suffix acceptance was
introduced. Prioritize a fast, verified linear path first.

| Sampled policy | Serial TPS | Five together TPS | Solo accepted / proposed |
|---|---:|---:|---:|
| Uncoupled | 161.5 | 388 | 22.5% |
| Coupled | 140.1 | 394 | 18.3% |
| Fallback 0.8 | 139.8 | 393 | 18.3% |
| Block | 121.2 | 335 | 25.4% |
| Traversal | 139.7 | 384 | 18.4% |
| Adaptive depth with load | 120.4 | 326 | 75.1% |

Adaptive depth removed many unsuccessful proposals but reduced both serial and
mixed throughput. The experiment does not separate the cost of depth decisions
from changes in the generated workload. The uncoupled profile is the reference.

## Final repeat and decision

KCck7N69 ran the original, shared, shared, original, combined, profiled
combined in that order. The first four yielded the following aggregate TPS.
The second C1 column follows C32. Each 8K case used 8064 in and 128 out.
The second saw 6144 cached tokens. The last wave doubles the output budget.

| Lane | C1 | C4 | C16 | C32 | C1 again | 8K fresh | 8K repeat | C32 x 256 | Serial mix | Mixed C5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original A | 238 | 430 | 768 | 786 | 238 | 49 | 121 | 902 | 182 | 420 |
| Shared A | 247 | 440 | 799 | 784 | 248 | 50 | 123 | 894 | 190 | 437 |
| Shared B | 246 | 440 | 799 | 783 | 248 | 50 | 123 | 896 | 190 | 436 |
| Original B | 178 | 337 | 752 | 772 | 179 | 46 | 106 | 892 | 128 | 368 |

Compared with the faster control the solo and C16 changes are around 4%.
C32 is effectively flat to slightly worse. Do not use the slow control to
inflate the improvement. Baseline variability remains unexplained, and no
statistical confidence interval is implied. The repeat 8K TTFT was about
0.50 seconds versus 2.04 fresh across these lanes. Sharing the head changes
neither the prefix policy nor prefill capacity. All 10 workload hashes matched
across these four greedy lanes. This is scoped output evidence, not a general
claim about target-only equivalence or numerical certification.

The combined path in lane 4 reached 180/330/788/787 at C1/4/16/32 and
930 at C32 with 256 outputs. The five serial and mixed rates were 135 and
371 with ten matching hashes. The static weight report was 8.07 GiB per GPU.
Lane 5 confirmed device gemm_nt_q dtype=fp8a8 on the input projection and
first gated projection, with #1438 using the same packed vocabulary kernel
as #1281. This verifies the runtime operation and dtype, not ISA inspection.
The draft logits kernel averaged 1.67 and 1.65 ms per rank in that profile.
This is directional relative to the earlier 3.02 ms BF16 observation since
the two profiles included different traffic and changed more than the head.
Do not infer equivalent speedup for the full model.

The profile JSON retains final periodic snapshots. From left to right the
numeric columns include calls, cumulative milliseconds, mean microseconds,
timing domain, join and wait microseconds. Receipt IDs contain the probe,
plugin and image identities. The FP8 admission-only adapter native2 failed
before serving. The successful native3 binary includes the separate gate path.
For rollback, discard the derived container mount and replace the experimental
architecture plugin with the original Builder plugin. Keep the baseline
grouped vocabulary kernel. No automatic model selection rule was changed.

### Follow-up at 256 generated tokens

G9tnLsy6 used one C16 then two C32 waves per process. All ten C32 waves
observed 32 active requests. The first token p95 ranged from 1.96 to 2.14 s.

| Configuration | C16 | C32 first | C32 second | C32 mean |
|---|---:|---:|---:|---:|
| Original A | 886 | 912 | 909 | 910.1 |
| Shared + FP8 A | 909 | 923 | 935 | 928.8 |
| FP8 only | 874 | 931 | 944 | 937.1 |
| Shared + FP8 B | 925 | 921 | 940 | 930.4 |
| Original B | 873 | 896 | 905 | 900.7 |

Combined averaged 929.6 vs 905.4 TPS across four waves each (+2.7%).
FP8 alone had the highest single rate but only two observations in one
process, and used more VRAM. These are short, fixed-output bursts.
For the next experiment prefer the shared head and mixed-bit body for
interactive use. Consider combined for a busy queue. Keep the baseline
available. No result warrants a global default change or a quality claim.
