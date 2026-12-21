# Stage 2D · IQ5R TP1 recovery

Workstation GPU 1 (R9700, 0000:18:00.0) only. Same [image, model,
draft and memory settings](../20261220-helper-stage2c/global.json).
See [setup](../../../upstream/iqr-preview/README.md). Run from the
worktree root without IQR overrides. Performance screens only.

## Configured ceiling

At ef2b78ad run `bash upstream/iqr-preview/run-tp1.sh short-ceiling`
then substitute `long-ceiling`. Only max_model_len changes. Both use
4.5 GiB FP8 KV, 2,176 block, 34,816 retention, eight slots, HC and
BF16 DFlash2 width three. [Short](short-ceiling.rows) · [Long](long-ceiling.rows).
One fresh engine per arm. Warm at each concurrency then generate 256
tokens each. TPS includes prefill and queueing.

| Ceiling | C1 | C2 | C4 | C8 bursts | Solo C# 768 | Target mean | Draft replay mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 132.9 | 222.4 | 321.7 | 434 / 436 / 435 | 145.9 | 17.41 ms | 2.26 ms |
| 262,144 | 64.7 | 115.9 | 187.9 | 264 / 265 / 267 | 70.3 | 41.79 ms | 2.29 ms |

All 53 text hashes agreed including warmups and repetitions. A
separate repeat used HIP events around 230 target and 231 draft
replays. The difference is concentrated in target replay. Kernel
totals on a separately traced fifth target step were 13.78 and
13.05 ms ([short](short-ceiling.json), [long](long-ceiling.json)).
Profiler timestamps overlap and can exclude launch costs. Clock
files list completed work rows, VRAM and GTT bytes, core Hz, power
in µW and reported memory clock about once per second.

## Expert gather

At 852df6cd use `gather`. [Graph comparisons](gather.rows) use random
activations and changed, repeated, zero and restored routing inputs.
Labels -1 and 0 mean torch and StillDeadcode scatter/inverse gather.
Positive labels give FP32 accumulation lanes using native order
and local inverse gather. Disable contraction for separate product
rounding. Four lanes matched PyTorch in every tested cell. Other
non-reference arms had mismatches. At M4 order and gather took
8.77 vs 65.75 µs averaged over two 200-replay brackets.

At b4f89d38 use `lane4-ceiling` at 262,144. Scope is TP1, 256 experts,
top eight, 1–32 rows and 2,048 output columns. Larger rows use torch.
[Model receipts](lane4.rows) matched all 53 baseline text hashes.
C8 reached 325.5 / 328.0 / 329.9 TPS vs 264.1 / 265.3 / 267.4. Solo
coding rose to 86.9 TPS and mean target replay fell to 32.80 ms.
[Trace](lane4.json) had 1,620 events vs 2,340. Preserve torch as a fallback.

## Graph ceiling and time variation

At 02e37861 `window-ceiling` captures both full and 16,384 target
graphs. The initial attempt to assign a read-only limit failed before
inference. Copying the underlying model config preserves the original.
[Run](window.rows) · [profile](window.json). Observed 16,384 → 262,144
during a 16,128-input plus 512-output turn, then 16,384 after return.
This costs 0.54 vs 0.34 GiB capture and still gave 41.21 ms target
replay on short requests. Reject the extra graph.

At 164410e3 `fast-ceiling` runs the new gather with a 16K cap.
[Run](fast.rows) · [profile](fast.json). C1 started at 79.9 TPS and
C8 progressed from 384.5 to 476.7 and 476.4 TPS. The solo 768-token
turn reached 163.7 TPS. Same engine, substantial change in speed.
The initial short/long comparison alone cannot establish causality.

Use `mark-ceiling` at 164410e3 for [markers](marks.rows) and 57a85f98
for [boundary timings](mark-boundaries.rows). The latter samples
synchronized host time and device ticks around target replays 5,
10, 15 and 20. Both use the same short coding prompt with automatic
short graph and then forced full graph. Five markers per layer denote
layer start, attention start/end and MLP start/end. Convert adjacent
deltas via hipDeviceAttributeWallClockRate. The eight synchronized
replays took 17.76–18.68 ms wall while the respective complete waves
averaged 40.30 and 40.71 ms of target replay. Clock instrumentation
can change the schedule. This motivates isolating stream waits.

## HTTP screen

At 57a85f98 run `lane4-http`. [Loopback requests](http.rows), 262K
ceiling, native scatter plus four-lane gather. Solo coding in order
was 88.2 unstreamed, 87.9 twice streamed, 151.9 unstreamed on matching
text. C8 streamed 496.7 and 474.8 TPS, enclosing 493.3 and 504.5 TPS
non-streamed. Responses varied across concurrent rounds. There is
no evidence for a large consistent streaming penalty here. HTTP
submissions do not measure simultaneous engine decode.

## Stream wait investigation

Use `sync-ceiling` at ac0199f8. [Matched wall and event times](sync.rows)
show the baseline first at 91.2 TPS and then 145.9 TPS without
a configuration change. Subsequent waits before, after and on both
sides were inconclusive. At 3ba8f908 the `reader16-ceiling` run also
[interleaved waits](interleaved.json) during a single coding request.
Rows contain wait mode, target elapsed ms and host submission ms.
The repeating sequence 0/1/2/3/3/2/1/0 means none, before, after,
both, and the reverse. Median target times were 15.25, 15.24, 15.30
and 15.47 ms, respectively. Waiting after replay occupied the host
for about 15 ms instead of 0.09 ms. Keep asynchronous submission.
These observations sample the faster regime and cannot explain every
slow interval. Do not use a fixed warm-up time to promise a peak.

## Concurrent prefill

Commands at 3ba8f908 use `reader16-ceiling`, `reader8-ceiling` and
`causal-ceiling`. All use the four-lane route for up to 32 rows and
otherwise the original torch transport. The reference includes the
interleaved solo probe before the synthetic waves. Each fresh engine
runs identical seeds with 128 generated tokens included per request.
Times include all requests in the wave. Direct io_uring selection
and worker count were verified in startup logs. Depth stayed at 16.

| Reader and QSA | 4 × 8K wall s | 2 × 32K wall s | C8 burst TPS | Solo C# TPS |
| --- | ---: | ---: | ---: | ---: |
| [16 sparse](reader16.rows) | 13.60 / 12.21 | 23.79 / 23.50 | 416 / 477 / 477 | 164.2 |
| [8 sparse](reader8.rows) | 13.45 / 13.14 | 24.52 / 26.43 | 329 / 423 / 473 | 165.9 |
| [16 causal](causal.rows) | 12.71 / 11.87 | 23.19 / 23.14 | 508 / 509 / 509 | 169.0 |

No preemptions. Both sparse arms matched 53/53 short-panel hashes,
including warmups and repeated requests. The causal arm changed
50/53. This is a behavioral difference without a task-quality judgment.
The [live counter](dense.txt) found ten dense calls per long wave.
Retain sparse attention with 16 workers. Device speed changed during
multiple trials, including fixed-ceiling runs. C8 differences across
engines are not isolated reader or attention speedups.

## Short admission boundary

At 4ea65c0f run `slots-ceiling`. Reduce batched tokens to 1,024,
reserve 5,248 MiB FP8 KV and use 12 scheduler slots with graph sizes
4/8/16/32/48. At 48 rows the existing torch transport handles the
whole group. [Receipts](slots.rows). No preemptions, 0.36 GiB graph
capture. 30.94 GiB sampled peak whole-device VRAM. The 12-agent
bursts overlap all decoders for 6.91, 6.52 and 4.45 s respectively.

| Submitted | Peak decoding | Aggregate wall TPS | p95 first token s | Peak KV |
| --- | ---: | ---: | ---: | ---: |
| 8 | 8 | 319.2 | 0.195 | 65.8% |
| 12 | 12 | 362.4 / 402.0 / 555.7 | 0.265 / 0.264 / 0.227 | 98.7% |
| 16 | 12 | 485.4 | 5.367 | 98.7% |

This is an admission experiment. The short 256-token bursts leave
little KV headroom for longer histories. Keep eight as the global
setting and use the 12-agent result only as a short task boundary.

## Integrated candidate

Run `bash upstream/iqr-preview/run-tp1.sh global` at e3d43705.
[Manifest](global.json) · [Ordered engine records](global.rows).
The original Stage 2C panel remains available as `global-control`.
The new run adds a cold independent pair and repeats the short panel
after the stretch request. It uses one engine throughout. Startup
reported O_DIRECT io_uring with 16 threads and 0.34 GiB graph capture.

Long requests use seeded synthetic token IDs and ignore EOS. Each
128,000-token turn includes 512 output tokens. The four branches share
112,000 input tokens with the prime. Follow-ups change the last 512
input tokens. The stretch reserves 128 output tokens. Aggregate TPS
includes prefill and queueing. Overlap sums engine step times with all
requests already producing output. This does not establish steady
state capacity. The rows array per long request gives first delivery
s, finish s, first chunk count, subsequent decode TPS and cached tokens.

| Workload | Peak decoding | Full overlap s | Wall s | Aggregate TPS | Peak KV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent pair | 2 | 1.70 | 94.44 | 10.84 | 79.3% |
| Prime | 1 | 2.53 | 48.85 | 10.48 | 40.9% |
| Four branches | 4 | 3.14 | 34.93 | 58.63 | 86.7% |
| Four follow-ups | 4 | 4.35 | 7.37 | 277.78 | 86.2% |
| Single 262,144 | 1 | 0.69 | 97.93 | 1.31 | 71.4% |

Both independent requests decoded, but the first tokens arrived at
67.0 and 91.7 seconds. The second request spent much of the first
request's decode in prefill. Follow-ups reused 126,208 tokens per
request. Their 277.78 TPS trailed the prior 302.18 TPS observation.
Do not project the short result onto long workloads.

| Short workload | Before long TPS | After long TPS |
| --- | ---: | ---: |
| 1 × 256 | 81.0 | 151.7 |
| 2 × 256 | 143.0 | 245.0 |
| 4 × 256 | 228.7 | 356.0 |
| 8 × 256, three bursts | 332.9 / 477.6 / 476.3 | 474.5 / 474.1 / 475.0 |
| Review, 512 | 140.5 | 140.2 |
| Solo coding, 768 | 164.9 | 165.7 |

No preemptions across all 33 records. Each short panel matched
51/51 text hashes by request key from long-ceiling.rows including
warmups. All six C8 bursts reported zero cached tokens, 730 drafts,
1,318 accepted tokens and at least 3.19 s of eight-way decode.
After the long prompts, C8 p95 first delivery took 169–170 ms.
The initial eight-way burst averaged 31.4% device memory busy and
the next two 47.0% and 46.8% at the same 30.33 GiB observed VRAM.
The change happened before long prompts and persists after them.
The gather comparison above isolates the smaller reproducible gain.
The remaining variation has no established cause. These are short
performance runs without a quality or sustained serving claim.

## Early target replay

At 01e3004d run `early-ceiling` for three repetitions of the
768-token coding task immediately after engine initialization.
[Requests](early.rows) · [Alternating waits](early-waits.rows).
Same eight-step pattern and units as interleaved.json. Each row
below summarizes 230 target launches. Medians in ms include the
effects of event placement and stream waits.

| Repeat | None | Before | After | Both | Wall TPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 32.30 | 32.35 | 15.20 | 15.31 | 113.5 |
| 2 | 32.50 | 32.57 | 15.06 | 15.24 | 114.2 |
| 3 | 32.36 | 32.43 | 15.10 | 15.24 | 114.3 |

All three texts matched each other. Waiting after replay reduced
the measured target interval in the slow regime. The earlier fast
run showed almost no effect. Timing events alone cannot prove an
end-to-end benefit or identify which runtime mechanism changed.

At b668ab34 run `bracket-ceiling` for [wall time controls](bracket.rows).
Warm each group, then alternate plain target submission and a wait
on the current stream immediately after target replay. No HIP timing
events in these requests. Same engine, 256 generated tokens per agent.

| Order | Plain | Wait | Wait | Plain |
| --- | ---: | ---: | ---: | ---: |
| Solo early TPS | 81.6 | 150.4 | 149.2 | 81.9 |
| Eight aggregate TPS | 332.7 | 468.0 | 462.7 | 478.7 |
| Solo later TPS | 152.0 | 151.4 | 151.0 | 154.2 |

40/40 measured hashes matched the corresponding long-ceiling coding
rows. Zero preemptions. Both early waits helped and the slowdown
returned on removal. Eight-way controls straddle a speed transition
so the gain cannot be isolated there. Later plain runs were already
fast. A wait ties up the host and did not improve the fast regime.
Keep plain submission for sustained use. Test a stream wait first
if investigating slow initial decode on this image. Neither a fixed
number of warm-up requests nor a permanent barrier is justified.
