# Historical v0.28 and prior Radiance results

BetterBench v0.2.2 used its v1 corpus, ten measured passes per category, greedy decoding, cold nonce-prefixed
prompts, and c1/c2/c4/c8 on two R9700s. The historical safe RX5 MXFP4 kernel
profile adds `RADIANCE_MXFP4_WPERM=1` and `RADIANCE_MXFP4_DECODE_NT=1` while
keeping full RX5 (`A_TILED`, `GDN_NORM_QUANT`, `NORMQUANT_FUSION`, and
`FP8_STREAM`) disabled. The measured serving lane used the matched DFlash K7
drafter, TP2, FP8 KV, and PIECEWISE graphs:

| Weighted single-stream | ITL 1%-low | TTFT p50 | c1 | c2 | c4 | c8 |
|---:|---:|---:|---:|---:|---:|---:|
| **183.1 TPS** | **137.6 TPS** | **64 ms** | **163.0** | **286.1** | **462.0** | **523.5** |

Single-stream category medians:

| Category | Decode TPS | ITL 1%-low TPS | TTFT p50 |
|---|---:|---:|---:|
| Chat | 140.4 | 118.6 | 66.0 ms |
| Code | 188.8 | 116.5 | 63.1 ms |
| File edit | 218.8 | 152.6 | 67.5 ms |
| JSON | 249.4 | 183.4 | 63.5 ms |
| Math | 243.7 | 196.4 | 62.8 ms |
| Prose | 117.9 | 108.2 | 63.1 ms |
| Reasoning | 134.8 | 108.6 | 63.1 ms |
| Summarization | 210.1 | 186.5 | 68.3 ms |

Cold prefill measured **4,031.8 / 4,444.7 / 4,268.6 TPS** at the 2K/4K/7K target depths. Every concurrency
arm completed 24/24 requests. These are the standard 8K/C8 laboratory results at 85% GPU allocation with
prefix caching and CPU offload disabled; the 128K/C4 production profile described in the [project README](../README.md#measured-capacity-on-two-32-gib-r9700s) intentionally has a different
capacity/latency contract. Exact category TTFT, ITL, prefill, run metadata, and immutable raw results are in
the [historical safe-subset BetterBench report](../benchmarks/results/20260908T1905Z_safe-rx5-final/safe-wperm-nt-betterbench-standard/betterbench/report.md)
and [RX5 continuation report](research/rdna4-mxfp4/MXFP4_RX5_FP8KV_CONTINUATION.md).

DFlash remains experimental and opt-in because strict speculative/non-spec greedy equivalence has not passed,
even though the stable-default lane passed its meaningful-output and sampled tool-call qualification. The
full RX4/RX5 traced-quant, tiled-prefill, GDN norm-quant, and FP8
residual-stream profile is not represented by the table above and remains off.
The full RX5+DFlash interaction passed only 93/100 tool calls; constraining it
to one tool call improved that to 98/100 but did not qualify it.

For historical mode-to-mode context, the earlier Radiance 0.9.3/libr4d 0.5.0 matched publication measured:

| Mode | Weighted single-stream TPS | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|---:|
| Non-spec | 43.6 | 43.2 | 83.1 | 145.7 | 241.3 |
| Fast MTP K4 | 102.3 | 97.8 | 173.1 | 284.5 | 372.1 |
| Fast DFlash K5 | 136.2 | 123.0 | 216.4 | 343.0 | **435.7** |
| Fast DFlash K7 | **145.4** | **132.4** | **234.6** | **343.3** | 416.9 |

This older table predates the [v0.30 publication](research/vllm-0.30/V030_PUBLICATION_20260922.md) and uses a different source/profile.
Do not treat it as the current K7 performance ceiling. Its per-category TPS, acceptance, TTFT/TPOT,
prefill, telemetry, confidence intervals, negative results, and immutable run IDs are in the
[Radiance 0.9.3 qualification report](RADIANCE_093_R4D050_MXFP4.md).
