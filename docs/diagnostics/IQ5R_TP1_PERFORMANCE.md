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
