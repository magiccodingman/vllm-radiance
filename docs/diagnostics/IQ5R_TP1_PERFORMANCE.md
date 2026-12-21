# IQ5R TP1 performance catalog

[Parent catalog and Matrix Hail Mary cross-reference](RADIANCE_PERFORMANCE_CATALOG.md)
· [Prior controls](../../benchmarks/results/20261219-helper-tp1/README.md)
· [Stage 2B evidence](../../benchmarks/results/20261220-helper-iq5r/README.md)
· [Experimental profiles](../../benchmarks/results/20261220-helper-iq5r/profiles.json)
· [Reproduction](../../upstream/iqr-preview/README.md)

This branch runs StillDeadcode IQ5R V4 on one workstation R9700.
All measurements below compare preview implementations, without
production adoption. The worktree is independent of AI Deploy Builder.
Full checkpoint and image identities are in profiles.json. Pass the
listed environment and arguments to the pinned launcher from a clean
shell after preparing its mounts. A model length of -1 requests
automatic sizing. The observed active count is specific to the workload.

## TP1-01 · Speculation and graphs

At 24e8df75, width five required an explicit 2304 block. Width seven
used the whole eight-token proposal block and led the earlier C# screen
at 145.7 wall TPS against 124.8 for five and 91.2 for three. Width
three used different cache geometry. At 0ae97134 native online FP8
drafting saved about 0.23 GiB of model memory but did not reduce
mean proposal latency in the timed coding repeat. Keep BF16 as the
control and do not widen draft graphs or enable adaptive verification
on the current uniform-only QSA path. See width5, fp8draft7, work-fp7
and service-bf7 receipts.

## TP1-02 · GDN, HC and short causal prefill

Use Stage 2 scan-control and scan-211 for the neutral scan result.
Keep #74287 opt-in for interactive trials. No token-parity claim.
At 3 GiB BF16 KV, #74920 reduced mean first delivery on three 8K
prompts from 5.47 to 2.91 s. At 32K the difference was only 0.04 s.
Keep FP8 for capacity and preserve the BF16 guard. Do not treat the
standalone INT8 format as a drop-in cache. See bfkv0, bfkv1 and hc7.

## TP1-03 · Expert order and reduction

At 6b9d55d2 the bridge to StillDeadcode 127f1647 uses a stable
top-eight permutation with optional gather over 256 experts. See
transport.rows at f525d864. Scatter alone matched sampled outputs.
Gather reduced isolated M2048 time by 30.4% while changing 212 BF16
elements. The service-native7 trial at ff2bf026 reduced target replay
by 13.9% but changed generated text and did not improve every task.
Treat the combined path as an experimental speed option.

## TP1-04 · Workload-specific concurrency

At ff2bf026, service-native3 delivered eight simultaneous coding
decoders at 216.4 aggregate wall TPS with 4.5 GiB FP8 KV. Width seven
with 4 GiB admitted four at a time and gave better single-request speed.
Use separate pools or settings for those patterns. No universal width
or long-run scheduler limit was established.

## TP1-05 · Stateful prefix reuse

At f525d864, periodic 3 2048 with IQR_MORE_KV=1 cut the elapsed
time for two four-agent waves from 173.99 s to 46.14 s compared with
4 GiB at identical retention. Each agent used 128,000 total tokens.
For unrelated histories start at two based on agents128.rows.
Scheduler state and the location of the common prefix matter as
much as the nominal token budget. No host KV restore is assumed.

## TP1-06 · Direct reads

At 0ae97134, check_reader.py verified actual direct io_uring selection
and matching digests across four sizes. At 8,192 rows the two median
times for 8 workers at depth 16 were 126 and 132 ms. The single
pread pass took 1,032 ms. No serving gain has been attributed to
this isolated result. Keep the 16-worker engine baseline.

## TP1-07 · Prime to the common prefix

At ff2bf026, five 3 2048 with IQR_MORE_KV=1 primed only the 112,000-token
common input. All five branches reused 110,976 tokens. Both waves
decoded five simultaneously without preemption at 94.6% peak cache use.
The follow-up reached 117.07 aggregate TPS. Two branches lost some
cache hits. Prefer four with periodic retention for headroom. See
five.rows. No single-variable speedup is claimed.

## TP1-08 · Stable ordering in the full engine

At ff2bf026 scatter alone reproduced 20/20 sampled text hashes but
the timed coding wall result was 96.3 versus 139.5 TPS. Preserve it
as a diagnostic ordering control only. See work-scatter7.rows and
service-bf7.rows for the unbracketed comparison.

## Stage 2C · One shared configuration

[Measurements, tradeoffs and commands](../../benchmarks/results/20261220-helper-stage2c/README.md)
on the Stage 2B platform. All operations below are experimental.
No result compares IQ5R to native Quark serving or to Matrix Hail
Mary's exact arithmetic candidates.

### TP1-09 · Width and actual admission

At 1a799361 through 65aff6f2, sweep 3/4/5/7 with HC and 4 GiB FP8
KV. W3 led all four warmed counter bursts and delivered 403.7 TPS
with eight active. W7 led solo C# generation at 192.9 vs 147.7 TPS
but decoded only four together on the eight-request burst. Local API
at e2cd026a reached 406.8 streamed TPS for eight submitted. The
solo stream yielded 106.1 vs 139.7 non-streamed on matching text.
Avoid choosing a width from a single coding example.

### TP1-10 · Slots versus cache

At e2cd026a with 4.5 GiB and 16 slots, 16 submitted short jobs peaked
at ten decoding with TTFT p95 7.18 s. At 6f34116a three unrelated
128K histories preempted once and six shared histories peaked at
five decoding despite 110,976 cached tokens each. Do not raise
concurrency just by increasing scheduler slots.

### TP1-11 · Shared gate and graph storage

At a84680d1 the isolated fused INT8 activation reduced layer-zero M4
projection time from 28.86 to 18.46 µs with a persistent 32 KiB
scratch tensor for graph stability. Changed 6,340 of 8,192 BF16
values in that case. Keep this StillDeadcode 127f1647 implementation
for arithmetic and performance work only. No serving gain established.

### TP1-12 · FP8 causal prefill and direct reads

At 20bc695a and a84680d1 unit-scale FP8 causal prefill cut isolated
2,048-row attention at page 2,176 from 21.33 to 3.16 ms. Only ten
model calls qualified per prompt in this panel. Both the causal route
and separately halving reader workers to eight improved the later
8K TTFT samples, with mixed 32K results. Preserve for follow-up
against longer concurrent agent turns. See c3d4788b for matched rows.

### TP1-13 · Global IQ5R candidate

At f0cde5fb run `bash upstream/iqr-preview/run-tp1.sh global`
without overrides. [One candidate](../../benchmarks/results/20261220-helper-stage2c/global.json)
retains BF16 W3 and 4.5 GiB FP8 KV with 34,816-token prefix retention.
Eight short C# jobs overlapped across three bursts at 265–268 TPS.
Four shared 128K branches reached 57.24 TPS after priming and
302.18 TPS for tail edits. A single 262,144-token request took
99.37 s including prefill. No preemptions in this run. Retain the
separate short-screen result of 403.7 TPS as a comparison only.
At 98bd6f0c a fresh engine repeated 263–266 aggregate TPS across
six eight-request bursts bracketing a 32K turn. Use roughly 265 TPS
for this short burst when planning around the global candidate.
Isolate context ceiling next before attributing the gap to a kernel.

## Stage 2D · Recover short performance at full context

[Matched controls and limitations](../../benchmarks/results/20261220-helper-stage2d/README.md)
· [Launcher and setup](../../upstream/iqr-preview/README.md). All gains
in this section compare experiments on the same IQ5R distribution.

### TP1-14 · Four-lane expert combine

At 852df6cd run `gather`. Stable expert order plus a four-lane FP32
weighted inverse gather took 8.77 vs 65.75 µs at M4. This combination
matched 1,249,280 BF16 words across the graph trials. At b4f89d38
run `lane4-ceiling` against `long-ceiling` at ef2b78ad. Eight short
agents rose from 264–267 to 325–330 aggregate TPS. All 53 short text
hashes matched. Restrict to the tested top-eight TP1 layout through
32 rows. Keep torch outside that path and rerun the operation test
when changing compiler or runtime.

### TP1-15 · Graph timing and prefill

At 02e37861 a second short target graph cost 0.20 GiB extra capture
and failed to recover speed. At 3ba8f908 use `reader16-ceiling`.
The same 262,144 ceiling with a single graph family reached 164 TPS
solo and 477 aggregate across eight. Speed varied even within a run.
Timing only synchronized steps overstated sustained performance.
Eight reader threads lost ground in concurrent 32K prefill. The
causal prefill extension reached 509 TPS but changed 50/53 short
text hashes. Retain sparse attention and 16 direct reader threads.

### TP1-16 · Short concurrency

At 4ea65c0f use `slots-ceiling`. Three 12-way bursts gave 362–556
aggregate TPS with 5,248 MiB KV and a 1,024-token prefill budget.
Peak KV reached 98.7%. Submitting 16 still only observed 12 decoding
and increased p95 time to first token to 5.37 s. Reserve this option
for bounded short workloads. Use eight slots globally.

### TP1-17 · Combined engine

At e3d437055fc37d7c7ea28c2487a01590b755987c run `global`.
[One experimental configuration](../../benchmarks/results/20261220-helper-stage2d/global.json)
· [Integrated measurements](../../benchmarks/results/20261220-helper-stage2d/global.rows).
Preserve DFlash2 BF16 width three and Stage 2C memory settings.
Only the small-row expert transport changes. Eight short coding jobs
started at 333 TPS, then reached 476–478 TPS. After the long panel
they repeated 474–475 TPS three times. Solo 768-token coding reached
165–166 TPS. All 102 short text hashes matched the prior control.
Two independent 128,000-token requests overlapped decode for only
1.70 s. Four primed branches reached 58.6 TPS and their follow-ups
277.8 TPS, down from 302.2 on the earlier follow-up. A single 262,144
turn took 97.93 s. Zero preemptions. Budget for slower starts.

### TP1-18 · Slow startup mitigation

At 01e3004d run `early-ceiling`. Waiting immediately after the target
graph reduced median measured target time from 32 to 15 ms across
three short solo requests. At b668ab34345ac612f3dee510309e5607dc70a83b
run `bracket-ceiling`. [Wall rates](../../benchmarks/results/20261220-helper-stage2d/bracket.rows)
were 81.6 / 150.4 / 149.2 / 81.9 TPS with waits only in the middle.
Later solo controls ran 152–154 TPS without waits. All 40 measured
texts matched. Preserve as a diagnostic workaround for slow replay.
Keep asynchronous submission globally for sustained performance.

### TP1-19 · Expert migration on the target stream

[Stage 2E procedure and results](../../benchmarks/results/20261220-helper-stage2e/README.md).
Run `tier-ceiling 0`, `tier-ceiling 2048` and `migrate-ceiling 2048`
at e60a9ad80e6026ca06d54facc51f6c849753a877. At unchanged KV,
the device peak fell from 30.33 to 26.41 GiB with dynamic placement.
Pinned tensor storage was 6.10 GiB including backup copies. The
held-out four-agent mix recovered from 206.6 TPS fixed to 258.0
dynamic, below the resident 285.5 TPS. Each matched 55/55 control
texts. [Layer controls](../../benchmarks/results/20261220-helper-stage2e/move2.rows)
also matched through eviction and restoration. Retain bounded swaps
for capacity. The GPU executes both hot and cold experts.

### TP1-20 · Workload mix determines useful concurrency

Run `agents-ceiling` at 3139f4ef7a06c42aef9c2cdddf3f983b29ff4ade
with 0, 1024, 2304 and 3328 hosted pairs. At 16 submitted distinct
short jobs the [eight-slot resident run](../../benchmarks/results/20261220-helper-stage2e/agent0.rows)
delivered 401–410 TPS. [Sixteen active](../../benchmarks/results/20261220-helper-stage2e/agent1024.rows)
gave 517–527 TPS with p95 first output near 0.31 s vs 5.50–5.71 s,
but reached 96.2% KV. [Twenty active](../../benchmarks/results/20261220-helper-stage2e/agent2304.rows)
gave 464 mixed vs up to 694 homogeneous. [Twenty-four](../../benchmarks/results/20261220-helper-stage2e/agent3328.rows)
gave 368 mixed vs up to 671 homogeneous. The RAM arms matched on
44 common short texts. All 32 C16 responses differed from the
queued control. Keep the schedule difference visible in comparisons.

### TP1-21 · Avoid expensive staging for this placement

At 92d8b56ed1a48824450f10cdff10b3d3a7d6b9e4 use `stage-ceiling 2048`.
[Prefill staging](../../benchmarks/results/20261220-helper-stage2e/stage2048.rows)
increased single fresh 8K wall time to 4.61 s from 4.13 s with
fixed mapped reads. At 6eb14cd51b23716aab31c8a4e8fa0dd8e2323380 the
[direct disk screen](../../benchmarks/results/20261220-helper-stage2e/disk.rows)
needed 114–207 ms for selected cold code planes per mixed step before
inference. Retain disk only as a potential overflow tier. This is
separate from disk Engram. At 15e33692920fa14d8d588e4a506abbf059968571
`ram-prefill` doubled the scheduler batch and left only ~222 MiB
device headroom without improving matched 8K or 32K wall times.
Keep 2,048 tokens.

### TP1-22 · Balanced 16-slot candidate and long prompts

Run `ram-global` and `ram-http` at 24ef9e777a766066722b9b8edc0a00a41141292f.
[Manifest](../../benchmarks/results/20261220-helper-stage2e/ram.json).
At 1,536 hosted pairs, 5.16 GiB pinned including backups and 7,808
MiB FP8 KV, [16 distinct short jobs](../../benchmarks/results/20261220-helper-stage2e/final.rows)
reached 447–514 TPS with 88.4% peak KV. P95 first output stayed
below 0.46 s. [Loopback](../../benchmarks/results/20261220-helper-stage2e/http.rows)
reached 489 streamed and 500 unstreamed TPS at 16 submitted. For eight
128,000-token jobs with 112,000 shared tokens and a primed prefix,
wall TPS increased from 63.72 on initial branches to 361.57 when
only the final 512 prompt tokens changed. This benefit requires reuse.

Run `ram-history` at a15962f2517402bfc674875675501e82ebac4364.
[Long-output evidence](../../benchmarks/results/20261220-helper-stage2e/history.rows).
Reserving 2,048 output tokens allowed four independent 128,000-token
jobs to decode together for 11.48 s. Peak KV was 95.3% and latest
first output took 189 s. Use three as a conservative planning
estimate pending sustained tests. The same run showed a 16-way
penalty with target replay waits. Preserve asynchronous execution.
