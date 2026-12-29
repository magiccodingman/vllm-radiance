# Muse IQ4R V4 on one and two Radeon AI PRO R9700 cards

Decision for the refreshed IQ4R DFlash2 Vision release on gfx1201 only.
Keep wide prefill admission and, on TP2, the exact group-128 fusion.
Keep the narrow GEMM and grouped head. Anchor full attention to absolute positions.
Keep the 16/8/4/2 adaptive draft block policy. It supplies at most 15 proposals.
The engine lowers verification width at high concurrency.

## Reproduce

Start from c8a320df, StillDeadcode 9de96b5f, ABI 54 and the
[concurrency kit](../../../upstream/standalone-214/CONCURRENCY.md).
Use the [file pins](../../../upstream/standalone-214/concurrency.json)
over the [image, compiler assets and text YAML](../../../upstream/standalone-214/profile.json).
The sole target is [Muse Glimmer 1.5 INT4 QAD IQ4R V4](https://huggingface.co/magiccodingman/Muse-Glimmer-1.5-30B-INT4-QAD-IQR-V4).
Use the same INT4 tokenizer a40eef96, muse-false template, temperature 0,
TP wire exact and INT8 KV. The text throughput configuration has 32 slots,
4096 batched tokens, 131072 maximum context and media off. Use a fresh
server per arm, four host cores, local loopback and no other GPU tenants.
Sampled VRAM includes process reservations and any card overhead.
The two-second sampling interval can miss transient peaks.

## Throughput

Aggregate output tokens per wall second including input processing. Each
C32 mixed row has two distinct waves. All C32 short rows use the same
171-token prompt and force 256 output tokens. Short C1 follows a warm-up.
All paired 512-in/128-out requests have matching input hashes across changes.
Median request TPS includes queueing. This synthetic load does not predict
a particular chat or network path.

| Arm | Mixed C32 | Short C32 |
|---|---:|---:|
| TP2 speed control | 538–539 | 1,064–1,067 historically |
| TP2 numerical control | 499–500 | 887–893 |
| TP2 guarded admission only | 575–577 | unmeasured |
| TP2 fusion only | 513–514 | 931 |
| TP2 combined, one fold | 589–592 | 1,161–1,162 |
| TP1 numerical control | 302–304 | unmeasured here |
| TP1 guarded admission, one fold | 342–345 | 663 |
| TP1 final | 343–344 | 662 |
| TP2 final | 592–594 | 1,169 |

At TP2 mixed C32 the final p95 time to first token was 3.88–3.89 s
versus 4.80 s corrected. Median request throughput was about 18.7 TPS.
Short C32 p95 was 1.36 s. The TP2 short C1 result of 309 TPS trails the
earlier speed build at 318–321. Do not promise a single-request improvement.
At C32 target-only measured 580–582 mixed TPS vs 592–594 with draft in
the full gate. At C1 target-only reached 52 vs 120–132 with draft.
The 32-slot text run sampled 23.27/23.25 GiB on TP2 and 31.01 GiB on TP1.

Two independent one-card servers with alternating assignment reached
585–598 mixed TPS at total C32 and 680 at C64. C64 used 32 slots per card.
This does not establish C64 on a single instance. Retain TP2 for the
combined service and its larger shared KV budget.

## Practical work and correctness

The [natural-stop tests](../../../upstream/standalone-214/tasks/README.md)
use one wave per concurrency and include completion reasoning tokens.
At C32, lookup throughput was 275 TPS and C# throughput was 993 on TP2
versus 224 and 734 on the corrected control. The first speed run reached
249 and 891, the second 259 and 913. The candidate passed all 57 two-turn
tool tasks and 57 offline method checks at each GPU count. These simple
checks do not measure general coding quality.

Speed controls changed 48/94 output digests with verification mode and
44/94 when the batch token budget changed to 6144. This was sufficient
reason to reject those defaults. Both final topologies matched all 151
paired continuation traces, 96 streaming digests and 64 boundary traces
within each topology. No cross-TP identity is claimed. TP1 and TP2
partition and round differently. Keep TP count fixed. This is finite
greedy evidence. It does not establish equality under sampling.

Unrestricted batching gave 578–579 mixed TPS, yet changed scores in
19/48 mixed boundary rows without a single changed ID. All affected
prompts were at or below 64 tokens. Reject it. A paired shuffle variant
regressed isolated vocabulary timings. A second layout reduced isolated
head time but reached just 503–504 mixed TPS. Two trunk variants, shared
tile storage and distributed finalization, measured 499–502. They did
not justify a new packed format or further kernels. The TP2 fusion passed
13 byte comparisons on two cards. A prior one-device skip was excluded.
Separate instrumented runs confirmed group-128 dispatch.

## Evidence map

- [waves.json](waves.json) records the run digests, observed counts, timing,
  proposal/acceptance totals, peak samples and output comparisons. Each
  comparison is [matched rows, different output digests]. Assets are
  grouped head, executable, config, architecture and optional overridden
  kernel SHA-256 in order. TP1 defaults to the numerical library for
  corrected runs. See [historical measurements](../20261229-muse-iqr-v4/README.md).
- ma/mo/mx are the old speed control, target-only and 6144 budget.
  na/no and n1/nf are numerical draft/target on two and one cards.
  adm/ap are the rejected scheduler, fix/fix1 the guarded one, jm the
  fusion, hm the repacked head, rm/sm the two trunk trials. fxj and f2b
  are combined repeats. nw/nw2, jw, hw, rw, sw, fxjw and f2w are short
  waves. one/two prefixes designate one-fold checks, ao/an the final TP1/TP2 checks. pair/npair are replicas.
- [qualification.json](qualification.json) records physical verification
  gates and image responses. [natural.json](natural.json) records per-wave
  scores. nbase/control are speed runs, nctrl the numerical reference,
  oneagents/ns1 and twoagents the one-fold runs, aoagents and anagents the final runs.
- [fleet.json](fleet.json) checks the two preloaded visible identities on
  local NVMe. Primary has 16 slots, Trial 535 has four. These are distinct
  packed models. Each retained its own output across switches, mixed order
  and return to base. Both read the synthetic image codes. Fleet performance
  is separate from the text-only tests.

## 256K single-fold control on two cards

[Long captures](long.json) use the text-only TP2 settings in the kit, with
24 slots, KV streaming, 40 tip checkpoints and 6144 MiB prefix budget.
Sixteen independent 261120-token histories took 2130.95 s to ingest and
finish 384 outputs each. First-token minimum, median and nearest-rank p95
were 112.8, 1108.6 and 2103.1 s. At most three overlapped in the cold
wave. Each new turn reused 258048 tokens. The 261632+512 continuation
wave finished in 88.7 s at 92.4 wall TPS. Its common decode rate was 174.1.

Branches from 258048+256 through 262144, 3840 forced outputs per stream.
The shared interval starts after the last first token and ends at the first
last token inclusive. Wall rate covers the entire wave. Per-agent is the
median during the shared interval. All rates count output tokens per second.

| C | Wall | Shared | Per agent | p95 first token (s) |
|---:|---:|---:|---:|---:|
| 1 | 15.59 | 15.61 | 15.61 | 0.34 |
| 2 | 28.23 | 29.67 | 14.83 | 0.65 |
| 4 | 49.74 | 53.55 | 13.39 | 1.28 |
| 8 | 85.03 | 91.21 | 11.33 | 2.55 |
| 16 | 150.70 | 163.26 | 10.08 | 5.17 |

Sampled card peaks were 29.62/29.61 GiB with zero preemptions. The
15 repeated inputs matched their C16 outputs across all 57600 positions.
The former Efficient run at 346.8 shared C16 used different weights and
arithmetic. Keep the newer result separate. This does not establish the
capacity of a two-model fleet with media enabled.

## Anchored attention on two cards

The final branch uses the same 256K client, two GPUs, cache configuration
and 16 independent input hashes as the single-fold run. All 15 replays
across concurrency matched the new C16 outputs exactly. Peak sampled
VRAM was 29.62/29.61 GiB. No preemptions. Wall and shared rates in TPS.

| C | Wall | Shared | Median agent | p95 first token (s) |
|---:|---:|---:|---:|---:|
| 1 | 91.87 | 92.60 | 92.60 | 0.34 |
| 2 | 159.45 | 162.05 | 81.02 | 0.65 |
| 4 | 233.45 | 247.37 | 59.67 | 1.28 |
| 8 | 303.32 | 318.28 | 39.69 | 2.56 |
| 16 | 363.59 | 384.84 | 23.56 | 5.18 |

C16 sustained shared decode grew 2.36x. Cold ingest plus 384 tokens
per request took 1862.2 seconds. First tokens arrived after 112.5 s
minimum, 983.6 s median and 1858.0 s p95. The next 512-token turn took
56.4 s with the same 258048 cache hits per agent. That turn depends on
previous replies and its inputs differ between builds. Exclude it from
matched performance claims. The sustained branches have identical inputs.

A fixed count of 32 partitions improved solo 32K decode but failed 12/96
paired streaming outputs. The first fixed-position candidate passed those
96 yet failed the new segment gate. Private template symbols resolved the
failure. The final control and candidate each passed the segment check.
The numerical contract compares identical inputs within a build. Across
builds 15/16 cold responses and all 16 long branches eventually changed
after the arithmetic order changed. Do not use this for exact continuation
of a previous binary's transcript.

## Growing one thread

The [long evidence](long.json) labels one-fold waves oclong and ocladder,
anchored waves ocanlong and ocanladder. Each ladder used one slot,
KV streaming off, a 1048576-token cap, identical prompts ending 512 tokens
below each rung and 128 forced tokens. All seven pairs replayed exactly
in each build. Warm decode TPS on the new build at 8/32/64/128/256/512/1024K
was 148.1/120.0/85.7/67.6/80.3/67.7/86.5. The 1M extension reused
520192 tokens and took 690.1 s to first token. Its repeat reused 1044480
and took 5.87 s to first token. The draft acceptance rate varies with
content. These are short capacity probes, outside the deployment contract.

The [first flip](long-scores.json) on sustained input 7 occurs at output
index 6. The old target favored 12017 over 10021 by 0.00388 in log
probability. The anchored target favored 10021 by 0.01234. Fresh
target-only and DFlash2 executions on the anchored binary matched all
16 IDs and top-five scores, and both reproduced the C16 branch. The
old target also reproduced its C16 branch. This is evidence of a close
cross-build ranking change. It is not evidence that every changed
response has the same margin or that either answer is more accurate.
The two final binaries also retained every prior single-fold short mixed
output digest in the 96-request panel at the corresponding GPU count.
