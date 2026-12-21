# Muse scheduling and tool reliability · 21 December 2026

[Draft !115](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/115)
extends the [first Muse campaign](MUSE_GLIMMER_PERFORMANCE.md).
Tests used ai-deploy's two R9700s, unchanged Danielkgr IQ8R and IQ4R
files, and standalone StillDeadcode Radiance 2.11.0. All changes are
in the research profile and client. No production switch or vLLM port.

## One profile can cover quiet and busy periods

Use IQ8R TP2 exact, INT8 KV, 32 slots, **num-speculative-tokens 15
and draft-short-from 3**. The built-in switch counts decoding sequences.
It starts shortening at three and stays short until one remains.
An isolated pair can start long. This differs from adaptive draft-window,
which learns from acceptance and timing. Keep the draft window fixed.
The original fixed three remains the comparison for maximum busy throughput
and the profile with the full 128K and 262K capacity panel.

| IQ8R configuration | Solo before | C2 | C4 | C8 | C16 | C32 | Solo after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 3 | 107 | 153 | 242 | 472 | 668 | 1,102 | 104 |
| 15 to 3 | 192 | 182 | 236 | 469 | 666 | 1,075 | 183 |
| 7 to 3 | 167 | 174 | 242 | 468 | 626 | 1,043 | 162 |

Wall output tokens/s. In [switch.json](../../benchmarks/results/20261220-helper-muse/switch.json)
each row is one server lifetime. Same coding prompt before and after
the bursts, 192-token agent cap except 512 at C32. The server confirmed
the four-row short block. Draft proposals in the 15-to-3 arm were 870
before and 855 after for solo, versus 363 each under fixed three. At
C32 the respective counts were 17,448 and 17,235. The measured solo
gain was 75–80% and C32 wall throughput fell 2.5%. C32 p95 first token
was 2.34 vs 2.28 seconds. The short solo outputs had consistent hashes
within each arm. Width 15 produced 377 tokens vs 399 with fixed three,
with different hashes. No claim of numerical equivalence.

IQ4R TP2 with the same switch reached 216 solo, 525 at C8 and 807 at
C32 with a 512-token cap. This is a transfer screen without a fresh
paired IQ4R speed control. Do not apply this threshold to a TP1 deployment
based on the TP2 results.

The implementation already exists in StillDeadcode source
127f164786e107d2c93c7021d9711db1c06a4a43, specifically
arch/museglimmer/museglimmer.cpp (short block opt-in),
arch/common/rad_block_dflash2.h (four rows), core/engine_bringup.cpp
and core/sched/scheduler.h (short_block_on). No new scheduler required.

## Tool calls

For one expected function, try parallel_tool_calls=false and
reasoning_effort=low. Validate the complete response before any
side effect. Reject unexpected names, arguments, text or call counts.
Never take just the first of repeated calls. Do not apply this rule
to workloads intentionally requesting parallel calls.

In [tools.json](../../benchmarks/results/20261220-helper-muse/tools.json)
the panel used six city prompts with parallel calls disabled. IQ4R
TP2, IQ4R TP1 and text-only IQ8R TP1 at fixed width three passed
6/6, 5/6 and 6/6 with the original per-case reasoning settings.
Adding a system message insisting on exactly one call reduced that to
2/6, 4/6 and 1/6. Low effort without that extra message passed 18/18.
The 15-to-3 IQ4R TP2 screen also passed the original four and six
single-call cases. It does not erase earlier duplicate failures.

A second fixture sent four concurrent mocks for build, file, ticket
and symbol lookup with string, integer and boolean arguments. All
32 cases passed across both formats on TP1 fixed three and TP2
15-to-3, with both none and low effort. The contract fixture checks
the finish reason, call ID, type, unique keys, exact names and typed
values, and no accompanying content. No generated tool was executed.
The original weather probe checks the expected function, city,
count and leaked markers. Neither probe covers arbitrary tools.

The Muse ATEM parser in arch/museglimmer/rad_museglimmer_chat.h
deliberately omits grammar triggers following a reported loop at the
draft verification boundary. The engine can still emit multiple calls
despite a single-call request. The earlier target-only TP1 failures
rule out speculation as a necessary condition. The evidence supports a
request mitigation and client checks. The precise cause of generation
differences remains open. Keep single-card tool use supervised.

## Shared prefixes and fresh prompts

[Prefill](../../benchmarks/results/20261220-helper-muse/prefill.json)
and [mixed](../../benchmarks/results/20261220-helper-muse/mixed.json)
hold IQ8R TP2 15-to-3 constant. Each row is one observation. Interleave
is decode time allowed between prefill chunks as a share of the measured
chunk time. Auto defaults to 1. The shared history is primed once,
then eight requests each have a distinct suffix and generate 256 tokens.
The independent 8K requests generate 256 each.

| Batch, interleave | Four fresh 8K TPS | Eight shared 32K TPS | Shared p95 first s | Reused per prompt |
| --- | ---: | ---: | ---: | ---: |
| 2048, default | 76 | 201 | 7.45 | 30720 |
| 2048, off | 87 | 281 | 4.34 | 30720 |
| 2048, 0.25 | 84 | 226 | 4.99 | 30720 |
| 1024, default | 75 | 280 | 3.71 | 31616 |
| 1024, 0.25 | 80 | 331 | 2.59 | 31616 |
| 4096, default with tip-only snapshots | 75 | 110 | 14.62 | 28672 |

Reused per prompt is the mean derived from server counters. Exact
resume stays enabled. The 1,024-token cap allows closer alignment with
the last reusable chunk. It cuts repeated work for this prefix length.
The 4,096-token trial changed two settings, so it cannot isolate either
one. Turning interleave off cost the four active 8K requests median
decode speed (123 down to 59). The combined 1,024 and 0.25 setting
also cost decode speed there (71). A lone fresh 16K prompt still took
3.94–4.17 s to first token across the prefill screen. None of the
settings demonstrated a material reduction in raw solo prefill time.

### How an ongoing chat behaves

One existing 1,024-token chat, a new 32,768-token prompt arriving
400 ms later, and four 192-token agent jobs arriving one second
after the start. The long prompt generates 256 tokens. The first
two columns of latency are relative to each request's submission.
Gaps are between visible stream events. A draft block can emit
multiple tokens in one event.

| Batch, interleave | Long first s | New agents p95 first s | Existing p95 gap ms | Existing max gap ms | Workload s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048, default | 17.46 | 1.05 | 65 | 572 | 21.33 |
| 2048, off | 10.10 | 0.67 | 80 | 604 | 22.14 |
| 2048, 0.25 | 11.67 | 0.72 | 181 | 595 | 21.12 |
| 1024, default | 19.54 | 0.32 | 283 | 409 | 21.29 |
| 1024, 0.25 | 12.10 | 0.85 | 290 | 320 | 20.55 |

The combination shortens the longest interruption while making
smaller interruptions more frequent. All five waves generated
2,048 tokens. A single mixed wave cannot establish a throughput
win from a few percent difference in total wall time.

## Final recommendation for mixed agent work

[Measured YAML](../../benchmarks/results/20261220-helper-muse/iq8-balanced.yaml)
and [matched baseline and candidate](../../benchmarks/results/20261220-helper-muse/combined.json).
In addition to the draft switch, set max-num-batched-tokens to
1,024 and prefill-interleave to auto:0.25 for this workload.
Keep exact prefix resume, INT8 cache, exact transport and vision.
Use the same pinned image and checkpoint as the first campaign.
This recommendation supersedes the earlier fixed width for mixed
traffic. The earlier long-context limits still describe that earlier profile.

| IQ8R TP2 | Fixed 3, 2048, default | Balanced |
| --- | ---: | ---: |
| Solo wall TPS | 106.5 | 191.8 |
| 32 agents up to 512 tokens, wall TPS | 1138 | 1111 |
| 32 agents, p95 first token s | 2.02 | 1.74 |
| 32 agents, median decode TPS | 43.7 | 44.8 |
| Mixed 32K first token s | 18.34 | 12.18 |
| Existing stream p95 gap ms | 61 | 290 |
| Existing stream maximum gap ms | 619 | 309 |
| Cold 109,172-token retrieval s | 34.24 | 37.11 |
| Repeated retrieval s | 0.34 | 0.51 |
| 128K common history prime s | 41.2 | 45.0 |
| 16 × 128K primed wave TPS | 333 | 464 |
| 16 × 128K primed wave p95 first s | 29.82 | 10.16 |
| Peak overlapping output streams at 128K | 15 | 16 |

Both lookup attempts returned RX-4709 in each arm and the second
read reused 108,544 tokens. All 16 primed jobs generated 1,024 tokens
each. Minimum cache hits rose from 124,928 to 125,952 per job.
The new arm had all 16 streams open for 20.56 s. Including one prime,
total duration fell from 90.39 to 80.32 s. Both arms peaked near
31.04 GiB per GPU. No preemption was recorded. The balanced arm
passed the tool, C#, structured JSON, arithmetic, vision and retrieval
probes and returned to 187 TPS solo. The service was restored after
each lease. No changes to production.

The 39% shared-history throughput gain is specific to one prefix
geometry and excludes priming. Fresh long inputs and frequent
visible pauses are the tradeoffs. There is no evidence of a universal
prefill speedup. Further blind tuning is low priority. Revisit if
real traces show different sharing patterns or the engine adds faster
prefill kernels. A full soak, independent long-context saturation,
tool safety qualification and a vLLM implementation remain separate.

### Replay

Use the [campaign instructions](../../benchmarks/results/20261220-helper-muse/README.md)
with each receipt's tasks in order, on a fresh engine. Run the final
two arms with the following respective workload lists after panel.py single.

```text
solo c32-512 mixed needle-10000 needle-10000 reuse-128000-16-1024
solo c32-512 mixed needle-10000 needle-10000 reuse-128000-16-1024 agent contracts-low smoke solo
```
