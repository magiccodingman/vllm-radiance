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
