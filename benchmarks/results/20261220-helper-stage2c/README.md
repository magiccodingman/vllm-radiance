# Stage 2C · Choosing one IQ5R default

Same [TP1 identities](../20261220-helper-iq5r/profiles.json) and
[preview setup](../../../upstream/iqr-preview/README.md). Workstation
GPU 1 only, PCI 0000:18:00.0. In-process observations, one run each.
Use `IQR_HC=1 bash upstream/iqr-preview/run-tp1.sh sweep 3 2048`
from 1a799361 and substitute the requested width. Width-independent
probe additions in 78a5c1f5 leave this path unchanged. Each rows file
is the IQWORK JSON payload including warm-ups and timed repeats.

FP8 KV 4 GiB, 16,384 max length, eight slots, BF16 DFlash2, full
decode graphs, HC #74287, PyTorch routing and direct io_uring.
Counter waves use a 48-token warm-up at each concurrency then 256
output tokens per request. Review and coding use 512 and 768 output
limits. Compare uninstrumented wall TPS. No prefix reuse in measured
C8 waves. TTFT includes waiting. Peaks count actual decoding. The
shared workstation and different generated text can affect timings.

| Width | Block | Counter C1 | C2 | C4 | C8 | Peak C8 decode | C8 p95 TTFT s | Review | Coding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [3](w3.rows) | 2304 | 119.5 | 206.1 | 311.0 | 403.7 | 8 | 0.18 | 125.2 | 147.7 |
| [4](w4.rows) | 2240 | 113.2 | 158.4 | 242.8 | 231.3 | 7 | 6.05 | 84.4 | 122.2 |
| [5](w5.rows) | 2304 | 101.5 | 146.2 | 243.7 | 180.0 | 6 | 8.76 | 113.3 | 105.4 |
| [7](w7.rows) | 2304 | 79.7 | 167.6 | 266.6 | 261.8 | 4 | 4.60 | 137.0 | 192.9 |

Width four requires a multiple of ten for the QSA ring. Width three
had 3.83 seconds of simultaneous eight-way decode and width four
never reached eight. No preemptions in either C8 wave. First-use
compilation may still affect newly encountered paths. Do not interpret
the difference from Stage 2B as a kernel speedup.

Width seven led the separate 768-token coding task with 146 proposals
versus 229 for width three. Its event-instrumented repeat gave 134.4
TPS on identical text. Width three repeated at 148.4 TPS. Device-wide
read traffic and GPU busy fraction varied substantially. Neither
instrumentation nor storage alone can be identified as the cause.
The four widths produced different continuations. Prefer width three
as the single candidate for further testing because it led all four
counter bursts and admitted all eight requests together. This does
not establish peak speeds, a quality ranking or sustained performance.

## Slot and verification screen

At e2cd026a set IQR_HC=1 and IQR_MORE_KV=1 for
`bash upstream/iqr-preview/run-tp1.sh density 3 2048`.
[Receipts](density.rows). Automatic block size, 262,144 model length,
4.5 GiB FP8 KV, 16 sequence slots, 0.42 GiB graph capture.
Increasing slots alone did not create 16 simultaneous decoders.

| Submitted | Peak decode | All overlapping (s) | Peak cache | Wall TPS | TTFT p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 4.95 | 75% | 316.2 | 0.23 |
| 12 | 10 | 0 | 94% | 299.2 | 6.71 |
| 16 | 10 | 0 | 94% | 354.9 | 7.18 |

No preemptions. Prefer eight as a starting admission cap for short
tasks. The 16-request wave traded a modest throughput increase for
substantial queueing. Compare only within this panel for scheduling.
Do not infer a 262K request ran from the configured limit.

[Isolated fifth target replay](target.json), one request and four
query tokens. Torch profiler captured 2,340 device events, 54 names
and 13.40 ms summed time. Top two routed IQ5R kernel groups accounted
for 3.54 ms. The top two dense INT8 groups accounted for 2.63 ms and
HC down/up for 1.79 ms. These are device totals, not additive wall
time or proof of binding to one layer. The pinned checkpoint contains
40 rotated INT8 shared gate/up pairs (1024 by 2048) and down matrices
(2048 by 512). This motivates testing the existing 127f1647 gated
epilogue under the actual shape contract.

## Loopback OpenAI API

At e2cd026a run `IQR_HC=1 bash upstream/iqr-preview/run-tp1.sh api 3 2048`.
[Client receipts](api.rows). Same W3 configuration, local isolated
HTTP server. A GPU-free parser check first required a CPU device hint
for default generation. The actual run used the real GPU without a hint.

| Call | Submitted | Output each | Wall TPS | Last first content |
| --- | ---: | ---: | ---: | ---: |
| C# non-streamed | 1 | 768 | 139.74 | unavailable |
| C# streamed | 1 | 768 | 106.13 | 106 ms |
| Counter streamed | 4 | 256 | 262.30 | 306 ms |
| Counter streamed | 8 | 256 | 406.78 | 208 ms |

Both solo responses matched the in-process W3 text digest. Solo
streaming was slower in this pair. Varying storage load, asynchronous
scheduling and no repeated bracket prevent isolating serialization
overhead. Concurrent text differed from the in-process panel. Submitted
counts alone do not prove scheduler overlap. No host port was published.

## Shared INT8 gate experiment

Use the [build/run recipe](../../../upstream/iqr-preview/README.md).
The initial 6f34116a implementation failed HIP graph capture with
host bridge code -6. StillDeadcode 127f1647 r4d_gemm_i8a8.hip
split_ctr keys counters by stream and output. A persistent 64 × 512
INT8 intermediate (32 KiB per instance) on the same stream fixed the
capture failure. The diagnostic has one owner and stream per fixture.
Do not share the buffer concurrently or assume arbitrary graph streams.

[All 14 cells](shared.rows) covered real layers 0 and 22, M=1/4/8/16/32/40/64,
and replay after changing and restoring synthetic activations. At M4
layer 0, complete shared projection time fell from 28.86 to 18.46 µs.
Two 100-replay brackets per implementation. The output differs at
6,340 of 8,192 elements in that cell. Maximum relative L2 over all
panels was 0.00747. Fused activation and quantization change rounding.
Retain as an isolated candidate. At this scale even 10 µs saved at
all 40 layers would be about 0.4 ms per step before integration costs.
No runtime activation or model quality conclusion.

## Causal FP8 and Engram investigation

At a84680d1 use `bash upstream/iqr-preview/run-tp1.sh causal-check`
with the local extension to #74920 in 20bc695a. Initial fixture errors
in import order and the synthetic head-size descriptor were corrected
before measuring. [Six cases](causal.rows) include permuted pages and
non-unit scale rejection. Maximum dense relative L2 against the
independent focal FP32 rows was 0.00226. The largest dense versus
sparse full-tensor relative L2 was 0.00247 or less. For 2,048 queries
starting at zero, sparse versus dense took 21.33 vs 3.16 ms at page
2,176 and 27.76 vs 3.16 ms at page 2,304. These are isolated attention
operations on synthetic values. They cover only steps selecting all
causally visible keys, with BF16 queries and unit FP8 cache scales.

## Long history limits

At 6f34116a (boundary path unchanged since e2cd026a) run
`IQR_HC=1 IQR_MORE_KV=1 bash upstream/iqr-preview/run-tp1.sh boundary 3 2048`.
[Four sequential waves](boundary.rows), 16 slots, 4.5 GiB KV as in
density. Each full history has 127,488 input and 512 generated tokens.
TPS includes prefill, queueing and any replay within each wave.

| Wave | Submitted | Peak decoding | Peak KV | Preemptions | Latest TTFT s | Wall s | Aggregate TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 3 | 2 | 100% | 1 | 239.0 | 244.29 | 6.29 |
| Common prefix prime | 1 | 1 | 37.4% | 0 | 56.8 | 61.61 | 8.31 |
| Shared branches | 6 | 5 | 94.6% | 0 | 60.9 | 64.42 | 47.69 |
| Edited tails | 6 | 5 | 94.6% | 0 | 54.2 | 57.76 | 53.18 |

Three unrelated requests briefly ran together including prefill.
Only two decoded together. Despite 110,976 cached tokens on every
branch of the 112,000-token prime, neither shared wave reached six
simultaneous decoders. The sixth request waited even with 16 slots.
Prefer two independent long requests or four shared requests, with a
fifth shared request only when the common prefix is already resident
and queueing is acceptable. Synthetic tokens exercise capacity only.

## Full-model prefill screen

Use the a84680d1 prefill path, W3 2048, no HC overlay, 3 GiB FP8 KV,
one request with 128 output tokens included in each total. Execute
`bash upstream/iqr-preview/run-tp1.sh prefill 3 2048` in fresh engines.
Rows below are in execution order. Each cell is TTFT in seconds.
The first request includes first-use effects.

| Override | 8K | 32K | 8K | 32K | 8K |
| --- | ---: | ---: | ---: | ---: | ---: |
| [IQR_QSA=fp8](causal-pf.rows) | 5.729 | 14.641 | 3.373 | 17.985 | 3.754 |
| [IQR_READER_THREADS=16](control-pf.rows) | 5.041 | 16.167 | 5.013 | 16.960 | 4.251 |
| [IQR_READER_THREADS=8](eight-pf.rows) | 5.141 | 16.550 | 3.629 | 13.732 | 2.957 |

Startup confirmed O_DIRECT io_uring with 16, 16 and 8 workers at
queue depth 16 respectively. [Dense calls](dispatch.txt) on the
candidate were limited to ten per request, all at query length 2048.
Both changes improved both later 8K observations. Both had mixed
32K results. Eight workers improved the final 32K observation by
19% with an identical process read count of 267,602,432 bytes.
Sequential engine order and shared-machine load can affect results.
Proposal counts differed even between reader runs. These timings
establish neither token parity nor a causal reader effect. Keep the
16-worker sparse control, with eight workers the next inexpensive
candidate under multi-request pressure.
