# Muse Efficient on standalone Radiance 2.14.0

2026-12-29 UTC • AI Deploy • two Radeon AI PRO R9700 cards • [evidence](../../benchmarks/results/20261229-standalone214/README.md) • [reproduction](README.md) • [opt-in profile](../../performance/README.md#standalone-214-on-one-or-two-r9700s).

Use the new upstream partitioner and retain the downstream shared packed vocabulary,
grouped kernel and 16/8/4/2 policy. Keep the 2.13 service until a separate promotion
decision. The gains depend on traffic. Both versions exceeded 1,000 TPS on short waves.
This does not change the vLLM image, Kubernetes, Qwen4 numerical overlays or model files.

## Controls and limits

Compared fdf733d9 (ABI 53) and 9de96b5f (ABI 54) with separate binaries, homes,
kernel databases and private plugins. Downstream base 1ec935d0. The original
Efficient INT4 QAD IQR DF text file, built-in DFlash2, exact TP wire, INT8 KV,
chat template, loopback client and configuration hashes matched for each version
comparison. Each server used four CPU cores, 36 GiB container memory and zero
additional swap. The second independent worker had four separate cores and 20 GiB.
Both GPUs were isolated from service traffic. Offline build used image ID
439edaa8f0c4, ROCm clang++, gfx1201, FFmpeg enabled, libref and libavx.
[Runtime inputs](profile.json) pin the image shell, replacement engine and plugins.
The resolver rendered a seven-mount TP2 bundle on the actual file without launching it.

| Aggregate output TPS | C1 | C4 | C8 | C16 | C32 |
|---|---:|---:|---:|---:|---:|
| Short TP2 2.13 | 256 | 557 | 764 | 956 | 1,048 |
| Short TP2 2.14 | 270 | 584 | 792 | 990 | 1,081 |
| Short TP1 2.14 | 156 | 348 | 453 | 599 | 655 |
| Mixed TP2 2.13 | 117 | 266 | 403 | 494 | 522 |
| Mixed TP2 2.14 | 195 | 280 | 422 | 502 | 526 |
| Mixed TP1 2.14 | 66 | 152 | 230 | 280 | 300 |
| Mixed two TP1 workers 2.14 | — | — | 338 | 503 | 592 |

Short is a reused 171-token prefix, 256 generated, opening measured C1 after warmup.
Two TP2 runs each. Mixed uses 512 input tokens and 128 forced outputs, including
prefill and queuing. Two trials at C1 and C32, otherwise one. C1 TP2 changed from
115.8/118.3 to 121.1/269.5 with a different greedy trajectory in the second pair.
Do not promise a general C1 doubling. A 64-slot, 16K-cap TP2 variant reached 529
at C64 against 615 on two independent workers. Replicas require per-request fit
and independent caches. Initial second-worker launch failed with an ordinal mask.
Pin hardware UUIDs when isolating render nodes.

Mixed C32 with upstream adaptive, hybrid, target-only and draft-max-lanes 23
scored 490, 453, 568 and 497 respectively. Target-only fell to 63 at C1.
Lane limiting also cut short C32 to 1,002. Fixed shared got 961 on short C32.
Keep the private policy. The server selected attn_decode_h128_gqa16w_i8.
Dispatch selection cannot apportion the speedup.

## BetterBench and answers

Standard 575cc392, greedy, 10 passes per category, cold nonces. TP2 weighted
decode moved 220.4 to 226.1 TPS. File editing rose 279 to 306 and chat fell
292 to 273. At C8 the 24-request sweep rose 552 to 595 aggregate. TP1 candidate
scored 125.5 weighted and 327 at C8. These are observations with variation between
prompts. Count generated tokens, including reasoning. Stream chunks do not map
one-to-one to tokens. No ITL claim.

The template defaults to xhigh when effort is omitted. On 2.14 TP2, 203 of
207 logged requests including warmups spent their whole generation on reasoning.
The initial 96-token default-effort smoke also truncated answers. With explicit
low effort and 512 tokens the tool call, follow-up, JSON, image checks and separate
low/high/xhigh canaries passed. With 1,024 tokens, answers.py returned 16/16
exact visible answers in each setup (eight solo and eight concurrent). No
end-to-end Hermes client or general answer-quality certification.

## Context and model switching

Solo inputs 8,192 to 261,120 with 256 forced outputs, 262,144 total limit,
four slots, tip-only, eight checkpoints, 1,024 MiB prefix cache, KV streaming off.
Cold first token at the longest input took 112.70 s on TP2 control vs 114.75 s
on candidate. Decode moved from 100 to 119 TPS. Immediate replay took 112.66 s
vs 1.81 s with 0 vs 258,048 reported cached tokens. TP1 candidate took 203.19 s
cold and 3.37 s warm at 62 TPS. The cold and warm output hashes matched within
each arm. The cache budget warns of capacity below one full conversation. A
single immediate repeat gives no guarantee of reuse after eviction or across clients.

TP1 vision loaded at 26.30 GiB VRAM vs 22.72 GiB for both host RAM and disk.
Cold image response took 1.22/1.64/2.33 s respectively. Disk took 1.60 s warm
and 2.32 s after 33 seconds idle. Auto plus image-tokens 256 took 0.72 s on
clear synthetic lettering. Keep the lower image budget optional pending dense OCR.
Use RAM for frequent images under VRAM pressure. Disk is a host-memory option,
with no measured VRAM advantage over RAM. Host savings were not measured.

Both aliases passed image switching on TP1 and TP2. In a separate C4 text test
on the vision-enabled RAM fleet, two clients per alias, TP2 rose from 166.8/166.4
to 184.6/184.3 aggregate in forward/reverse orders. TP1 gave 57.2/64.1. Use TP2
when simultaneous availability matters. Trial 535 remains a distinct replacement
model. A synthetic control vector changed the score list and restored it on toggle.
The first vector fixture included invalid direction.52 and correctly failed to load.

## Numerical risk and rollback

At 192 and 2,304 tokens, all 28 matched TP2 probes selected the same first token,
but no complete top-five score lists matched across versions. Two of eight repeated
histories in each release showed score drift and none changed winners. Across full
128-token generations only 24/96 TP1 and 33/96 TP2 hashes matched. Review real
tasks before promotion. No equivalence or correctness improvement inferred.

To ablate the fused gate, compile a scratch copy of shared.cpp with only the
rad_op_declared check for gate_had_quant_i8g replaced by false, using the auto.so
flags. All 28 winners stayed the same, 24/28 score lists matched stock 2.14 and
0/28 matched 2.13. C32 short measured 1,071.6 off and 1,071.3 on. No reason to
ship that bypass. Residual differences in grouped submissions could involve scheduling.

Signed Muse and step-51 Nanbeige LoRA reloaded exactly on three prompts and matched
12 and 8 interleaved score probes respectively. Tested TP2 Muse and TP1 Nanbeige.
No general FP8, dual-drafter, fault injection or IQ6R claim. CPU checks covered nine
upstream suites, 232 adapter assertions, 1,230 layout assertions and 56 config parses.

After testing, all candidate containers exited. Twelve rollback hashes matched.
Restored the original 2.13 GPU 1 fleet and API. Both aliases passed text and red/blue
image checks. Health can return 503 while the default model is parked despite the
other alias serving. End the smoke on the default alias and confirm HTTP 200.

## Follow-up • tracing the first different decision

[Continuation probes](CONTINUATIONS.md) distinguish cross-version changes from
instability within a version. For isolated TP1 regression work, use the serial
plan described there. Leave the concurrent profile unchanged for serving.
