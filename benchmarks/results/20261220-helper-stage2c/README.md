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
