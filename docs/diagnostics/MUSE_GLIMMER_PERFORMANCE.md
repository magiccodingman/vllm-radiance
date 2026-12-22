# Muse Glimmer 1.5 30B on dual Radeon AI PRO R9700

**Update, 21 December.** See [the scheduling follow-up](MUSE_SCHEDULING.md) for the newer mixed-traffic recommendation. The data below describe the original profiles.

20 December 2026 · [Radiance draft !115](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/115) · experimental

For a single general-purpose Muse profile on ai-deploy, start with
**IQ8R, TP2 exact, INT8 KV, DFlash2 width three, 32 slots, 2,048
batched tokens, 262,144 context and 768 MiB reserved per card**.
Leave vision available. Use a 128,000 total token policy for ordinary
requests and reserve larger allocations for known long jobs.
The 32 slots are a short-job concurrency setting. Do not promise
32 independent long contexts or production readiness.

**Runtime boundary.** These are measurements of the standalone
StillDeadcode Radiance 2.11.0 container. Our vLLM 0.35 build has Muse
architecture registrations but lacks a loader for these RAD2 files.
The existing Qwen4 IQ5R routed expert adapter does not cover a dense
Muse transformer. No production configuration or vLLM code changed.

[Receipts and reproduction](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/codex/muse-glimmer-performance/benchmarks/results/20261220-helper-muse)
include image and model pins, exact YAML, input generator, per-request
hashes, timings, usage, resource counters and replay instructions. The
selected arm is in iq8-long.json. The matching IQ4R arm is in iq4-long.json.
The base is 9fa202f6. Physical devices are 03:00.0 and 06:00.0.
Single-card runs use 06:00.0. The engine puts token embeddings in
host RAM. Its startup log warns that the 8 MiB memlock limit prevents
locking every range against swap. No host swap or request preemptions
were observed in the two long panels. Minimum available RAM was 45.5 GiB.
Peak VRAM was 31.07 GiB per card for IQ4R and 31.05 GiB for IQ8R.
Unused weight memory goes into cache, so smaller files need not reduce
the observed device allocation.

## Which profile earns its place?

- **Interactive coding.** With eight slots and one short C# request,
  width 15 reached 218/205 wall TPS on IQ4R/IQ8R. Target alone
  reached 54/37. Width three gave 137/107 and was the better mixed
  setting at eight jobs (502/450 vs 272/373). Width 15 is an option
  for a dedicated solo service. Adaptive 15 did not win both workloads.
- **Agent traffic.** At 32 concurrent jobs up to 512 output tokens,
  IQ8R reached 1,069 TPS with 44.5 median decode TPS and 2.50 s p95
  first token. IQ4R achieved 790, 31.3 and 3.11 s. All 32 output
  streams overlapped. IQ8R sustained 1,068 and 1,072 in two other
  short waves with 64 slots. At 64 submitted jobs p95 first token
  rose to 5.8 s at width three. Depth one reached 1,085 at C64
  but lost at lower concurrency.
- **Single GPU or replicas.** IQ4R on one GPU completed 262,144 tokens.
  Twin IQ4R instances reached 911 and 923 TPS at C32 (up to 512),
  ahead of IQ4R TP2 but below the IQ8R TP2 result. Keep requests
  with shared histories on the same instance. Neither replica mode
  nor single IQ4R is recommended for autonomous tool execution.
- **Large shared histories.** IQ4R is competitive and faster in the
  cached waves below. For a new long prompt the two formats had
  similar wall cost. Reuse was the largest operational opportunity.

## What fits, and how fast?

Counts are total tokens per request including the generated allocation.
Each row shows one wave per format. Both reached the submitted count
in sampled server running metrics. Streams counts the peak with visible
output in progress. Each pair of values is **IQ4R / IQ8R**.

| History | Tokens | Output | Submitted | Streams | Wall TPS | p95 first token s | Median decode TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 8,192 | 256 | 24 | 9 | 93.5 / 95.7 | 60.6 / 58.7 | 59 / 53 |
| Fresh | 32,768 | 512 | 8 | 7 | 48.8 / 48.9 | 79.1 / 76.7 | 97 / 85 |
| Fresh | 65,536 | 512 | 4 | 2 | 21.9 / 22.1 | 88.7 / 87.0 | 69 / 60 |
| Fresh | 128,000 | 1,024 | 4 | 2 | 19.8 / 19.7 | 196.5 / 195.8 | 75 / 61 |
| Fresh | 262,144 | 1,024 | 1 | 1 | 8.3 / 8.4 | 113.6 / 110.2 | 108 / 89 |
| Primed | 128,000 | 1,024 | 16 | 15 | 359 / 329 | 29.5 / 28.4 | 46 / 41 |
| Primed | 262,144 | 1,024 | 8 | 8 | 335 / 267 | 9.1 / 8.7 | 63 / 57 |

For 128K the prime cost 43/41 s and each request reused 124,928
tokens. At 262,144 it cost 113/110 s and reused 260,096 tokens.
All eight streams overlapped for 11.3/13.4 s in the latter case.
The first-token difference between cached rows includes different
concurrency and uncached lengths. Priming is excluded from wall TPS.
Counters reconcile to client usage. These are measured points using
synthetic disjoint IDs or shared prefixes, without a sustained soak
or exhaustive search for maximum capacity.

## Quality and Qwen4 comparison

Both retrieved RX-4709 from a 109,172-token build log and passed a
short retrieval, C# division and remainder, arithmetic with reasoning,
structured JSON and red/blue image check. IQ8R TP2 returned all four
expected agent calls. IQ4R TP2 emitted the Dublin call twice and leaked
template markers. Its target-only control passed. IQ4R TP1 also invented
an example function. Keep unexpected tools and repeats blocked. No
generated tool was executed. These checks cannot establish general
coding quality, statistical parity, video support or deployment safety.

The [IQ4R publisher](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance/tree/b2cc2604d3030ede81749d50f21e8d001f5c7340)
and [IQ8R publisher](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance/tree/dc1fe61cf34d65a9d997602ff489d0d9d219d5a1)
report 91.36% / 97.67% top-token agreement with BF16 and mean grouped
KL 0.10807 / 0.01616 nats over 21,646 positions. Files are 22.44 /
34.04 GiB. This external evidence favors IQ8R for general use.

[Qwen4 IQ5R prior ai-deploy campaign](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/9fa202f6/benchmarks/results/20261220-helper-stage3)
recorded 603 TPS across eight waves of 24 coding jobs capped at 256.
Muse on the same job list and cap achieved 585/607 for IQ4R and
813/809 for IQ8R. Qwen4 had a substantial prefill advantage in its
own 24 × 8K test (250 TPS) and supported eight independent 128K
requests. The engines, architectures, tokenizers, templates, cache
layouts and number of repetitions differ. Keep Qwen4 available for
large independent prompts. Do not interpret a TPS ratio as a ratio
of tasks correctly completed per second.

## KV and transfer decisions

In kv.json the BF16 and INT8 cache trials reached 935 and 931 wall
TPS at C32. BF16 reached 76 vs 70 on four fresh 8K requests. The
reported token capacities were 1,555,760 and 3,370,416 respectively.
Use INT8 for headroom. These engine budgets do not establish capacity
under a particular mix of full and sliding attention. Rotated INT6
passed configuration parsing but both ranks refused it on declaration.
The lease exited with status 1 and restored the original endpoint.
IQ4R's lossy WHT6 transfer improved one short C16 result by 8% but
lost the four-request 8K test. Keep exact transfers.

## One-card IQ8R fallback

The 34.04 GiB file fits on one R9700 with **text only**, by setting
mm-max-patches to zero and retaining the normal RAM embedding
placement. In iq8-tp1.json, four slots and a 512-token batch gave
61 solo and 154 C4 wall TPS at width three. The target-only control
gave 21 and 81. In tp1-control.json, the 1,024-token batch with
128,000 context left 2.21 GiB KV after 28.05 GiB static GPU weights.
Four fresh 32K requests completed, then one fresh 128,000 request
with 512 generated tokens (59.7 s first token, 67.7 decode TPS).
Four independent 128K requests were not tested. The Paris tool
request was duplicated with and without speculation. IQ4R TP1
also failed the Paris and Tokyo controls without speculation.
Changing draft width alone cannot be relied on to fix this behavior.

For the separate [QAD conversion study and parity limitations](../../upstream/qad-iqr/RESULTS.md), see the experimental standalone overlay.
