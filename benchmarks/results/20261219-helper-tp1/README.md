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
