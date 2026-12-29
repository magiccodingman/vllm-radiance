# Muse IQ4R V4 on one and two Radeon AI PRO R9700 cards

Decision for the refreshed IQ4R DFlash2 Vision release on gfx1201 only.
Keep wide prefill admission and, on TP2, the exact group-128 fusion.
Preserve the numerical build’s attention split, narrow GEMM and grouped head.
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
| TP2 combined | 589–592 | 1,161–1,162 |
| TP1 numerical control | 302–304 | unmeasured here |
| TP1 guarded admission | 342–345 | 663 |

At TP2 mixed C32 the final p95 time to first token was 3.88–3.90 s
versus 4.80 s corrected. Median request throughput was about 18.7 TPS.
Short C32 p95 was 1.36 s. The TP2 short C1 result of 307 TPS trails the
earlier speed build at 318–321. Do not promise a single-request improvement.
At C32 target-only measured 579–580 mixed TPS vs 591–592 with draft in
the full gate. At C1 target-only reached 52 vs 120–132 with draft.
The 32-slot text run sampled 23.27/23.25 GiB on TP2 and 31.01 GiB on TP1.

Two independent one-card servers with alternating assignment reached
585–598 mixed TPS at total C32 and 680 at C64. C64 used 32 slots per card.
This does not establish C64 on a single instance. Retain TP2 for the
combined service and its larger shared KV budget.

## Practical work and correctness

The [natural-stop tests](../../../upstream/standalone-214/tasks/README.md)
use one wave per concurrency and include completion reasoning tokens.
At C32, lookup throughput was 274 TPS and C# throughput was 988 on TP2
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
  waves. one/two prefixes designate final checks. pair/npair are replicas.
- [qualification.json](qualification.json) records physical verification
  gates and image responses. [natural.json](natural.json) records per-wave
  scores. nbase/control are speed runs, nctrl the numerical reference,
  oneagents/ns1 the single-card candidate and twoagents the TP2 candidate.
- [fleet.json](fleet.json) checks the two preloaded visible identities on
  local NVMe. Primary has 16 slots, Trial 535 has four. These are distinct
  packed models. Each retained its own output across switches, mixed order
  and return to base. Both read the synthetic image codes. Fleet performance
  is separate from the text-only tests.
