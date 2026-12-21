# Muse Glimmer 1.5 30B on ai-deploy

[Latest measured IQ8R profile](iq8-balanced.yaml) and [scheduling results](../../../docs/diagnostics/MUSE_SCHEDULING.md) cover the follow-up on the same server.

Research on the two Radeon AI PRO R9700 cards. Base 9fa202f6.
The comparison uses Danielkgr's [IQ4R](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance/tree/b2cc2604d3030ede81749d50f21e8d001f5c7340)
and [IQ8R](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance/tree/dc1fe61cf34d65a9d997602ff489d0d9d219d5a1).
See profile.py for the exact SHA256 values and container. Keep the
license, usage policy, model card and checksums beside each model.

The reference engine is standalone StillDeadcode Radiance 2.11.0 with
media decoding. No production changes. The first comparison uses
the published 15-token DFlash2 limit, exact TP, INT8 KV and 2048 batch
with additional GPU headroom. Screen smaller draft depths and target
alone before selecting the longer context trials. Use independent
token histories for capacity and a separate primed history for reuse.
Record concurrent peak, stream overlap and completion rate separately.

## Integration boundary

The ai-deploy vLLM 0.35 image at 22e85a20864a registers MuseGlimmerForCausalLM,
MuseGlimmerForConditionalGeneration and the MuseGlimmerAssistantModel alias
for DFlash in model_executor/models/registry.py. This does not establish
Glimmer 1.5 checkpoint compatibility. Its model loader has no RAD2/IQR
reader. Our [IQ5R loader](../../../upstream/iqr-preview/iqr_loader.py)
replaces Qwen4 AMD routed MLPs. Muse uses dense projections including
mixed-bit output weights, its own sliding attention, rotated tensors,
vision and a separate draft head. A direct port would require lossless
plane loading and sharding, dense projection kernels, heads, tokenizer
and assistant integration. No model conversion or registration in vLLM
is implied by these standalone runs.

Run from the repository root with Python and httpx. Use the image digest
in profile.py, read-only bindings for the verified file as /models/muse.rad
and the generated YAML as /settings/config.yaml. Use --config
/settings/config.yaml --check without devices, then serve with the same
config in a fresh container. The server binds container port 8000.
Publish it to host loopback only at 18746, plus 18747 for a paired run.
Select renderD129 for TP1 (06:00.0, 300 W) and both renderD128 (03:00.0,
210 W) and renderD129 for TP2. No integrated GPU. Do not change card caps.
Use the experimental lease, idle checks, original service restoration and
watchdog on this host. Four CPUs and 36 GiB cgroup memory with no swap.
No public listener or production image changes.

Example after the endpoint is ready, from the repository root

```bash
B=benchmarks/results/20261220-helper-muse
python3 "$B/profile.py" '{"width":3,"tp":2}' > /path/to/research/config.yaml
# Mount the generated file before starting the engine.
python3 "$B/panel.py" single solo c4 c8 fresh-8192-1-128 smoke
```

Each arm starts with a 48-token warmup. Solo asks for up to 512 tokens
on the same short C# task. Agent bursts use distinct prompts and up to
192 tokens per job. All TPS in the tables include first-token latency.
The decode estimate excludes time to the first visible stream event.
One event can contain several tokens. The gap metric is between events.
Metrics are sampled every 200 ms, board counters every second. Busy and
peak memory refer to the entire arm. A zero sampled peak for a very short
request does not mean it was queued. Raw records contain exact usage,
finish status, hashes, draft deltas and overlap. The published developer
sessions were much longer and used different sampling and GPU links.
Do not compare them directly to these short prompt rates.

## Draft depth

| Format and GPUs | Depth | Solo coding | Four agents | Eight agents | Accepted at eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| [IQ4R TP1](iq4-tp1-width.json) | 0 | 25 | 122 | 238 | – |
| IQ4R TP1 | 3 | 84 | 238 | 380 | 59% |
| IQ4R TP1 | 7 | 112 | 207 | 337 | 35% |
| IQ4R TP1 | 15 | 132 | 195 | 166 | 18% |
| [IQ4R TP2](iq4-tp2-width.json) | 0 | 54 | 194 | 358 | – |
| IQ4R TP2 | 3 | 137 | 320 | 502 | 57% |
| IQ4R TP2 | 7 | 193 | 311 | 442 | 32% |
| IQ4R TP2 | 15 | 218 | 244 | 272 | 17% |
| [IQ8R TP2](iq8-tp2-width.json) | 0 | 37 | 142 | 267 | – |
| IQ8R TP2 | 3 | 107 | 272 | 450 | 55% |
| IQ8R TP2 | 7 | 160 | 276 | 394 | 34% |
| IQ8R TP2 | 15 | 205 | 223 | 373 | 18% |
| IQ8R TP2 | adaptive 15 | 194 | 249 | 388 | 37% |

Wall output tokens per second. One wave each. Generated lengths can
differ. The C8 IQ4R TP2 width-three panel is 85% above width 15.
The block includes one target token. Width eleven was rejected at
startup because the convolution masks a power-of-two block. The first
TP2 receipt retains this failure, after four completed arms. Adaptive
verification changes execution shapes and can change greedy results.

The C# coding prompt is a speed fixture. The short arithmetic answer,
JSON city, image colors and keyed retrieval were correct on the three
width-15 profiles. TP1 IQ4R returned spurious and repeated tool calls
including example text on that profile. Neither TP2 arm did so on the
same request. This is a functional failure even though HTTP succeeded.
The initial Docker network allocation failed before serving. Reusing
the isolated experiment network solved that issue. No unrelated networks
were deleted.

## Concurrency and transport

[Scale](scale.json) uses 32 slots. Mixed prompt wall output TPS at
depth three with exact communication and a 2,048-token batch are below.
Each request is capped at 192 generated tokens. C1 here is one agent
job, so its prompt differs from the coding test above.

| Format | C1 | C2 | C4 | C8 | C16 | C24 | C32 | C32 p95 first token | C32 median decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ4R | 91 | 173 | 320 | 476 | 691 | 586 | 688 | 2.90 s | 30.5 |
| IQ8R | 83 | 143 | 272 | 443 | 636 | 800 | 920 | 2.40 s | 43.5 |

IQ4R with a 4,096-token batch shortened C32 p95 first token to 2.08 s
but gave 69.2 vs 74.9 TPS for four disjoint 8K requests. Lossy WHT6
gave 746 vs 691 TPS at C16 and 72 vs 75 at 4 × 8K. Neither change
justifies replacing the exact 2,048-token control across workloads.

[Higher concurrency](higher.json) uses 64 slots for speculative
arms. IQ8R at C32/48/64 reached 927/944/985 TPS at depth three, with
p95 first token growing from 2.2 to 5.8 s. Depth one reached 1,085
at C64 but lost at C8 and C32. IQ4R depth three reached 852 at C64.
At C32 with a 512-token limit, the two waves reached 1,068 and 1,072
on IQ8R vs 795 twice on IQ4R. Each run includes prefill, generation
and client streaming. The results do not measure sustained service.

With speculation disabled and 32 slots the IQ4R control reached
890 TPS at C32, above its speculative result of 688. IQ8R went the
other way, 774 vs 920. The IQ4R Dublin auto tool request returned
duplicate calls at depths 1, 3 and 7. It passed on the target-only
TP2 control. This single prompt does not establish the cause. Reject
unexpected function names, extra calls and template markers before
executing tools. The test clients never execute generated functions.

## One card versus two instances

[Replica receipt](replicas.json) compares one 300 W card with
round-robin across independent servers on 210 W and 300 W cards.
Each replica gets two CPUs, a 19 GiB host memory ceiling and one
render device. The single server gets four CPUs. All have 32 slots
per process. The pair has two independent prefix caches. The
functional probe in paired mode exercises the first process only.

| IQ4R width three | C8 | C16 | C24 | C32 | C32 up to 512 | 8 × 8K fresh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One GPU | 385 | 513 | 354 | 420 | 474 | 68 |
| Two replicas | 426 | 609 | 714 | 834 | 911 / 923 | 88 |

Two replicas delivered 43–44 median decode TPS per request on the
longer C32 agent waves vs 18.5 for one GPU. Pushing to C48 and C64
with the shorter jobs reduced throughput to 626 and 751. Both
one-card paths failed two tool checks. All requests completed,
with no swap or preemption in these arms.

A fresh TP1 request with 127,488 input tokens and 512 output
needed 61.3 seconds to start and decoded at 99.7 TPS. With 261,632
input and 512 output those were 168.6 seconds and 96.2 TPS. Overall
rates fell to 7.7 and 2.9. Four disjoint 32K requests had no interval
of simultaneous four-way generation. Two 64K streams overlapped by
1.1 seconds. These are successful fits, with substantial prefill costs.

## Reading the receipts

Run the following from the repository root after selecting the receipt.

```bash
B=benchmarks/results/20261220-helper-muse
python3 "$B/summary.py" "$B/iq8-long.json"
(cd "$B" && python3 -B -m unittest test_profile)
```

Use an environment with httpx for the tests and client. For a hardware
replay use the pinned image and model, the literal config from the arm,
then panel.py single followed by the task names in order. Use pair for
two independent endpoints. The JSON key completed denotes completion
of the workload, independent of functional check outcomes.

The summary counts open intervals from first visible content to
client completion, with exact end times excluded. This differs from
server running counts during prefill. Cache verification reconciles
reported cached tokens with the server counter. Fresh workloads are
disjoint random token IDs with forced output length. Reuse workloads
first prime an independent common prefix leaving 768 input tokens
unique per request. These workloads measure capacity, with no claim
about response quality. The build log probe checks an actual answer.

See the [Muse performance catalog](../../../docs/diagnostics/MUSE_GLIMMER_PERFORMANCE.md)
for the paired long-context results, the Qwen4 comparison, the single-card
IQ8R text-only fallback and the negative rotated-cache result.
