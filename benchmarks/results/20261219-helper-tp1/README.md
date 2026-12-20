# Single R9700 screening, December 19

Workstation PCI 0000:18:00.0 only. TP1 synthetic timing observations, one wave
per cell. No quality, saturation or production claims. Keep original controls.

## StillDeadcode standalone

Use [the pinned preview](../../../upstream/iqr-preview/README.md) at
127f164786e107d2c93c7021d9711db1c06a4a43 with the IQ5R-V4 DF2 1215 file,
width 3 and I8 KV. Mount only the assigned render node and /dev/kfd,
pin ROCR_VISIBLE_DEVICES by UUID and use loopback port 18085. Use the
updated iq5r.yaml. The original implicit 256 sequence limit failed planning
(30.86 GiB cache minimum). Eight allowed 22.12 GiB static VRAM,
970 MiB pinned embedding, all routed experts on device.

Run python3 screen.py 1024x1 1024x4 8192x1 for each arm. Append
8192x2 8192x4 8192x8 for c. Each .rows file is JSON Lines. The
deterministic random token prompts have 128 output tokens reserved.
Check actual counts and cached tokens. Concurrency is submitted.
Wall TPS includes prefill. Decode uses server predicted_per_second.
Different speculative acceptance across inputs makes isolated peak
rates poor predictors of coding performance.

| Run | Table | 896 input C1 TTFT | 8064 input C1 TTFT | 8064 decode TPS | 8064 wall TPS |
|---|---|---:|---:|---:|---:|
| b | Disk, synchronous pread | 1.72 s | 10.84 s | 197 | 11.1 |
| c | Pinned RAM, 19.07 GiB | 0.18 s | 0.76 s | 220 | 95.2 |
| d | Disk, io_uring | 0.34 s | 0.88 s | 218 | 87.1 |

b logged Docker permission denial and synchronous fallback. c changes
ngram-placement to ram. d keeps b's config and extends Docker 29.1.3's
[moby profile](https://github.com/moby/profiles/blob/seccomp/v0.1.0/seccomp/default.json)
using upstream/vllm-qwen4-engram/make-io-uring-seccomp.py. Pass the result
via Docker --security-opt seccomp=PATH. Two io_uring descriptors observed
after requests. Process read_bytes rose by 106752000 bytes across d.
The runs were sequential without cache eviction. Repeat with controlled
cache state before attributing the entire difference to the reader.

c at 8K C1/2/4/8 delivered 95/123/94/92 aggregate wall TPS. C8 last
first-token arrival was about 9.9 s. C2 leads this small screen.
The Seattle tool call and arithmetic response passed spot checks.
The C# chat exhausted 256 tokens during reasoning, so that check is open.

## vLLM 0.35.0 controls

Image radiance-helper:pr52-9648aa9d (45227477f526), gfx1201,
AMD 3a6923b99623cdad0d42ad68935a7fbc7d85cce5 from the local
checkpoint metadata. RadixArk/Qwen4-35B-A3B-Dflash2 revision
cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 verified against LFS SHA256.

The first digit after v is RADIANCE_QUARK_MXFP4_MOE (0 stock emulated
W4A4, 1 native W4A16). Second digit is DFlash2 width (0 omits speculative
config). Use vLLM serve with the model and draft mounted read-only at
/model and /draft, scoped Docker profile as in d and the image entrypoint.
Set VLLM_ROCM_USE_AITER=1, VLLM_GDN_DECODE_KERNEL=cuda,
VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1. Arguments follow.

```sh
/model --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port 18085 \
 --trust-remote-code --tokenizer-mode qwen4 --language-model-only \
 --tensor-parallel-size=1 --cpu-offload-gb=0 \
 '--engram-config={"cpu_offload":true,"disk_offload":true,"disk_offload_reader":"io_uring"}' \
 --kv-cache-dtype=fp8 --kv-cache-memory-bytes=2684354560 \
 --max-model-len=8192 --max-num-seqs=4 --max-num-batched-tokens=2048 \
 '--compilation-config={"cudagraph_capture_sizes":[1,2,4]}' \
 --attention-backend=TRITON_ATTN --reasoning-parser=qwen4 \
 --enable-auto-tool-choice --tool-call-parser=qwen4
# Add only for width 3
'--speculative-config={"method":"dflash","model":"/draft","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"attention_backend":"TRITON_ATTN"}'
```

Run screen.py 1024x1 1024x4 8192x1 (.rows), chat.py, then
screen.py --warm 1024x1 1024x4 8192x1 (.warm, different seed).
Warm means prior shape exposure, not a guarantee of no compilation.
C1 client decode estimate = 127 / (last - first) using nonempty text
chunks. Bundled tokens can bias this estimate. Aggregate wall TPS =
128 × submitted requests / wall. Each observation is a quick screen.
The C# prompt ran with default thinking and 256 tokens for v00 and c,
1024 for v10, then with thinking disabled at 1024 for the speculative runs.
Do not compare these chat timings as matched trials.

| Warm control | 1K C1 decode TPS | 1K C4 aggregate wall TPS | 8K C1 TTFT s | 8K C1 decode TPS | 8K C1 wall TPS |
|---|---:|---:|---:|---:|---:|
| v00 | 41.6 | 59.0 | 4.69 | 32.3 | 14.8 |
| v10 | 44.7 | 87.8 | 3.86 | 44.8 | 19.1 |
| v03 | 42.2 | 76.1 | 4.37 | 53.2 | 18.9 |
| v13 | 69.2 | 55.8 | 3.74 | 109.2 | 26.1 |

Stock loaded OCP_MXQuantizationEmulationTritonExperts, native loaded
RadianceQuarkW4A16Experts on all 40 layers. This changes activation
precision. Native width 3 led at C1, but trailed native target-only
in the four-request wave. Recheck on real tasks before selecting a default.
Server counters through initial waves and chat (before warm comparison)
showed 1278/1926 accepted draft tokens on v13 and 1281/1863 on v03.
All four returned the Seattle tool call and arithmetic result. Thinking
disabled produced code on the speculative runs but both exhausted their
output allowance. No compiled code or numerical equivalence claim.

## Longer IQ5R runs and draft control

Keep the d disk configuration and scoped profile. Set max-model-len
131072 and max-num-seqs 4 for e and g, 262144 and 1 for f.
Use width 3 except g (zero). The e cache was 5.86 GiB, f 2.81 GiB.
Run the vLLM test sequence above on e and g, omitting chat on g.
Use screen.py 32768x1 32768x2 32768x4 65536x1 65536x2 131072x1
on e, then screen.py 262144x1 on f. The .long files record the waves.

| IQ5R warm | 1K C1 decode TPS | 1K C4 aggregate wall TPS | 8K C1 TTFT s | 8K C1 decode TPS | 8K C1 wall TPS |
|---|---:|---:|---:|---:|---:|
| g target-only | 111.7 | 224.7 | 0.88 | 109.3 | 62.7 |
| e DF2 width 3 | 167.9 | 278.2 | 0.94 | 158.2 | 73.3 |

| Total | Submitted and completed waves | C1 first token s | C1 wall TPS |
|---|---|---:|---:|
| 32K | 1, 2, 4 | 3.43 | 32.8 |
| 64K | 1, 2 | 6.91 | 17.4 |
| 128K | 1 | 14.04 | 8.8 |
| 256K | 1 | 28.91 | 4.3 |

No forced preemptions recorded on e. No sustained concurrency claim.
128K C1 accepted 93 of 96 proposed tokens. Synthetic continuations can
be highly predictable, so avoid projecting those decode rates onto code.
The long C# task reached the limit on e too. Asking only for the depth
counter function without tests completed in 82 tokens (not compiled).

Prioritize the width-three IQ5R engine for follow-up. It differs from
vLLM in runtime, draft, KV precision, table precision and cache sizing.
These timings cannot isolate the weight format. No native vLLM .rad
support is implied. Keep the native Quark path as a separate control.

## IQ5R vLLM layer-22 experiment

Run [check_routed.py](../../../upstream/iqr-preview/check_routed.py)
using the preview README. Full TP1 table, checkpoint weights, synthetic
BF16 inputs and synthetic top-8 routes. The four original BF16 experts
are 91, 107, 140 and 183. Pinned libr4d SHA256
5c14e0881b64d4f09ae2b94b0814b9a8a612270fcc9a284d4e7d223833645c7d.
Baseline e8a01cdd unconditionally computed all four. The paired test
uses the same inputs, capture mode and weights with and without
route-selective BF16 projection. One row always selects all exceptions.
GPU events bracket 20 graph replays per observation in ABBA order.
Times include sorting, activation quantization and weighted reduction.
They exclude the router, shared expert and everything outside this layer.

| Input rows | Dense µs | Selective µs | Max relative L2 per row vs dense |
|---:|---:|---:|---:|
| 1 | 273, 260 | 151, 148 | 0.0294% |
| 4 | 330, 326 | 253, 250 | 0 |
| 128 | 1379, 3856 | 1184, 1193 | 0.0045% |
| 2048 | 5245, 5265 | 3258, 3260 | 0.0671% |

Discard the 128-row speed ratio due to control drift. Within each
implementation replay matched eager. Against the separately decoded
FP32 expert computation, which omits activation quantization, relative
L2 was 0.97–1.11% across 1, 8, 128 rows. Retain as a performance lead
only. No stock vLLM IQ5R or end-to-end speedup measured. Before serving,
resolve other projection encodings and shared expert ownership, register
the complete model loader and test real router integration and graph
lifetime. Keep the adapter unregistered until that work is complete.

## Integrated IQ5R TP1 engine preview

Use the [preview loader](../../../upstream/iqr-preview/README.md) smoke
mounts, no IQR_TRACE, VLLM_GDN_DECODE_KERNEL=cuda and
VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=1. Run python /preview/screen_model.py
with IQR_GRAPH=0 then 1. Use the same writable TRITON_CACHE_DIR across
runs. First pass uses seed base 360000, second 350000, reversing the HTTP
screen order. Compare each seed across the two in-process arms only.
The first pass includes JIT effects. The second pass is below.

| Target only | 1K C1 decode TPS | 1K C4 wall TPS | 8K C1 TTFT s | 8K C1 decode TPS |
|---|---:|---:|---:|---:|
| [Eager](iqr-eager.rows) | 14.57 | 51.57 | 2.96 | 11.21 |
| [Decode graph](iqr-graph.rows) | 24.91 | 70.44 | 2.98 | 25.07 |

Each request row contains first and final engine output times in seconds
from batch submission, initial token count, remaining decode tokens per
second and cached tokens. Peak is process peak PyTorch allocation in bytes.
Each wave reserves 128 output tokens and reports wall TPS including prefill.
No transport or client text chunking is involved. Timing excludes model
load. One sample per warmed cell. In-process step timestamps include host
scheduling. Graph capture reported 0.15 GiB and completed both short
[continuation checks](iqr-graph.txt). These establish neither parity nor
production readiness. The original eager run omitted the graph field and
the two post-measurement text prompts.

### External BF16 DFlash2 width three

Set IQR_GRAPH=1 and IQR_DFLASH=1, mount the same RadixArk directory
as v13 at /draft:ro. Use explicit safetensors draft loading alongside
the target RAD loader. Verification graph sizes 4,8,16 correspond to
1,2,4 sequences. [Raw measurements](iqr-dflash.rows) and
[model and text checks](iqr-dflash.txt) used the same engine interface.

| Seed base | 1K C1 decode TPS | 1K C4 wall TPS | 8K C1 TTFT s | 8K C1 decode TPS |
|---|---:|---:|---:|---:|
| 360000 first | 88.87 | 38.03 | 8.10 | 33.3 |
| 350000 warmed | 49.72 | 122.13 | 3.67 | 142.54 |

The warmed 8K wave completed in 4.56 seconds (28.06 wall TPS). The
large spread across different token prompts and first-use compilation
makes peak decode a poor planning figure. The ratio to target-only
exceeds the four-token verification width. Acceptance alone cannot
explain it. Measure actual verification steps and compare graph costs
on identical realistic inputs before selecting a width. No prefix hits
were reported in these synthetic waves. The C# continuation matched
the graph-only text. The geography continuation changed from Lyon to
London after the same initial Paris response. Greedy parity is open.
No release or default change.

### DFlash2 width and workload screen

Also set IQR_PANEL=1 and IQR_WIDTH=3 or 7 in the graph + draft run above.
The width-seven default failed because 2240 is not divisible by the QSA
ring capacity of 12. The [startup receipts](iqr-width.txt) show width
three at 2176 and width seven at an explicit 2304. These are two usable
preview configurations with different cache layouts. No global override.

| Single request | [Width 3](iqr-panel3.rows) | [Width 7](iqr-panel7.rows) |
|---|---:|---:|
| C# implementation wall TPS | 91.2 | 145.7 |
| C# review wall TPS | 91.8 | 108.2 |
| Implementation drafts / accepted / proposed | 235 / 533 / 705 | 150 / 621 / 1050 |
| Review drafts / accepted / proposed | 174 / 339 / 522 | 132 / 385 / 924 |
| Fresh 8K decode TPS, seeds 360000 / 350000 | 57.6 / 113.8 | 51.2 / 66.7 |
| Repeat 8K decode TPS, same order | 37.1 / 115.9 | 35.9 / 196.2 |

Both coding samples hit output limits (768 and 512). Wall TPS includes
chat rendering and prefill. The generated programs were not compiled.
Both runs answered 46 and emitted a Seattle get_weather call in raw text.
No API parsing or function execution tested. Log stats enabled. First
shape compilation, variable host I/O and changed continuations can affect
these single observations. The repeats had 6528 and 6912 cached tokens
respectively. At width seven, 35/637 proposals were accepted on the slow
repeat and 106/140 on the fast one. Acceptance tracks much of this spread
but does not establish a cause for all of it. Prefer testing seven for
coding, keep three for low-acceptance controls. Neither is a new default.

### Integrated capacity screen on one R9700

From the graph + DFlash2 panel above set IQR_WIDTH=3 and IQR_CAPACITY=1.
Run once with IQR_LONG unset ([32K ceiling](cap3.rows)), then with
IQR_LONG=1 ([automatic ceiling](long3.rows)). Both use 4 GiB FP8 KV,
8 sequences, 2048 batched tokens and verification graph sizes 4/8/16/32.
[Engine allocations](capacity3.txt) show 24.05 GiB for the loaded model
and draft. Peak PyTorch allocation was 28.88 GiB. The auto-selected
328576-token ceiling was not tested to its limit.

| Context | Submitted | Peak running | Peak decoding | Peak KV % | Last first token s | Aggregate wall TPS |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 1 | 1 | 1 | 15.6 | 15.14 | 7.37 |
| 8K | 2 | 2 | 2 | 30.0 | 18.15 | 12.86 |
| 8K | 4 | 4 | 4 | 55.6 | 14.89 | 30.82 |
| 8K | 8 | 7 | 7 | 92.8 | 39.09 | 24.27 |
| 32K | 1 | 1 | 1 | 22.2 | 15.65 | 7.55 |
| 32K | 2 | 2 | 2 | 41.7 | 30.90 | 7.68 |
| 32K | 4 | 4 | 3 | 79.4 | 64.80 | 7.79 |
| 64K | 1 | 1 | 1 | 30.6 | 28.39 | 4.39 |
| 64K | 2 | 2 | 2 | 58.3 | 76.32 | 3.31 |
| 128K | 1 | 1 | 1 | 47.2 | 68.60 | 1.83 |
| 256K | 1 | 1 | 1 | 80.6 | 139.25 | 0.91 |

Each K is 1024 total tokens including 128 forced output tokens. All 27
requests completed without measured preemptions or prefix hits. Sample
the scheduler after each engine step. Running includes prefill, decoding
counts running requests with output, and queue_seconds is the last sample
with any waiting request. The last first token is the slowest TTFT in
the wave. Each peak is independent. Request rows use the timing layout
above. Wall TPS includes prompt processing. For example 256K generated
137.5 tokens/s after the first token but spent 139.25 seconds getting
there. Random prompts, first-use compilation, short generation, host I/O
and different drafts limit comparisons. These are one-wave observations,
not sustainable maxima or retrieval tests. Start with four at 8K, one
or two at 32K and one at longer lengths for fresh prompt latency.

### Prefill budget comparison

On the assigned workstation after checking available memory, run
`bash upstream/iqr-preview/run-tp1.sh prefill 3 2048` followed by
`bash upstream/iqr-preview/run-tp1.sh prefill 3 4096`. Use the Stage 2
artifacts described in the preview runbook. Width 3, 32K ceiling,
3 GiB FP8 KV, one request per wave, same five seeds, no prefix hits
or preemptions. TTFT measured at the first in-process token output.

| Total context | [2048 TTFT seconds](pf2048.rows) | [4096 TTFT seconds](pf4096.rows) |
|---|---|---|
| 8K | 4.834, 5.013, 4.923 | 5.453, 4.634, 3.144 |
| 32K | 18.303, 17.149 | 15.085, 14.713 |

Both 32K pairs improved. Mean TTFT fell 16% at a cost of 0.63 GiB
additional peak PyTorch allocation (27.87 to 28.50 GiB). The 32K
process read_bytes deltas stayed within 255.1–255.6 MiB per request.
This is Linux process I/O accounting across prefill and generation,
not a device-wide NVMe measurement. First-shape JIT and changing host
load affect timing. Retain 4096 for further long-prompt tests. No
concurrency, sustained or universal improvement established.

### RDNA4 HyperConnection screen, PR 74287

[Two-site graph timings](hc74287.rows) use real layer 3 MLP and layer 4
attention weights, seeded synthetic activations, and 100 replays per
observation in fallback/fused/fused/fallback order. For M8 the mean
microseconds fell from 44.95 to 18.93 and 39.98 to 18.93 respectively.
Each path matched its own eager result on changed inputs. Residual output
was exact across implementations. The maximum measured relative L2
difference was 0.273% for the mixed input and 0.615% for injection.
The fused down projection rounds before the RMS scale. Retain the
batch-invariant exclusion and do not assume greedy equivalence.

[Integrated trial](hc7.rows) versus [original panel](iqr-panel7.rows)
uses IQ5R width seven with only the two HC files replaced. The
[worker log](hc7.txt) confirms the fused eligibility and kernel JIT.
C# generation rose from 145.7 to 182.4 wall TPS (150 to 146 drafts)
and review from 108.2 to 130.5 (132 to 138 drafts). Both continuations
changed and both hit length limits. Arithmetic and raw tool text matched.
Fresh 8K decode moved from 51.2 to 19.3 and 66.7 to 267.3 TPS on the
two seeds. Acceptance and first-shape JIT varied. Do not use the peak
as a deployment estimate. Keep as an opt-in lead pending quality review.

### StillDeadcode 2.11 GDN scan

On physical GPU 1 the [control](scan-control.rows) and
[2.11 experiment](scan-211.rows) matched input, output and final
state hashes for all three synthetic lengths. Median latency in µs
was 52.80 → 52.69 at 512, 161.26 → 161.93 at 2048 and 350.61 → 350.36
at 4096. No material isolated gain. Keep the existing scan.
From upstream/iqr-preview run the two run-tp1.sh modes scan-control
and scan-211, then pass both stdout logs in that order to
`python3 check_scan_pair.py`. This screen covers the BF16 scan only.

### Matched vLLM TP1 width-seven panel

Compare [native AMD](mx7.rows) ([dispatch](mx7.txt)) and
[IQ5R](iqr-panel7.rows) using the same screen_model.py timing boundary,
FP8 KV (2.5 GiB), DFlash2 width seven, 2304 block, full decode graphs,
2048 prefill budget, disk Engram and identical request order. Run
`IQR_QUARK=1 bash run-tp1.sh panel 7` then omit IQR_QUARK for IQ5R.
These observations used separate sessions with IQ5R measured earlier.

| Request | Native W4A16 | IQ5R |
|---|---:|---:|
| C# 768 generated, wall TPS | 106.3 | 145.7 |
| Review 512 generated, wall TPS | 80.8 | 108.2 |
| Fresh 8K decode TPS by seed order | 31.5 / 61.5 | 51.2 / 66.7 |
| Repeated 8K decode TPS | 57.6 / 42.5 | 35.9 / 196.2 |
| Model loading GiB | 22.50 | 24.05 |

IQ5R leads both coding samples at a cost of 1.55 GiB more loaded memory.
The two models needed 156 vs 150 drafts for implementation and 126 vs 132
for review (AMD first). Both reached the output limits. Both returned 46
and emitted get_weather text. Different quantization, table precision,
continuations, JIT and system load limit attribution. Keep IQ5R first
for further performance testing and retain AMD for memory headroom.
No quality, parsed tool, or sustained throughput claim.

### KV precision and short causal QSA

IQ5R width three, C1, 2048 prefill budget, 3 GiB KV. Mean seconds
to first token across three fresh 8K and two fresh 32K requests per
configuration. All finished with zero preemptions.

| Configuration | 8K | 32K | Planned tokens |
|---|---:|---:|---:|
| [FP8](pf2048.rows) | 4.92 | 17.73 | 99,032 |
| [BF16](bfkv0.rows) | 5.47 | 13.42 | 72,817 |
| [BF16 with #74920](bfkv1.rows) | 2.91 | 13.38 | 72,817 |

[Planner and warmup](kv.txt) confirm causal prefill compilation, without
per-request dispatch counts. See the [launcher instructions](../../../upstream/iqr-preview/README.md).
The patch merits further short-prompt testing. The 32K difference
between BF16 runs is smaller than run variation. These sequential runs
were not randomized or bracketed. Keep FP8 as the capacity control.
Planned tokens do not establish simultaneous service capacity.
