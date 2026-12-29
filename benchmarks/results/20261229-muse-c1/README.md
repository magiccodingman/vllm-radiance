# Muse Glimmer IQ4R V4 · TP2 single-stream recovery

This investigation keeps the numerical scheduler, narrow IQR matrix kernels,
grouped INT4 head, TP2 group-128 junction and full-attention reduction grid.
Only the Muse TP2 sliding-window attention leg changes. The previous
[production pins](https://github.com/magiccodingman/vllm-radiance/blob/7e9bc206d5719401a3de5de7173255e636913419/upstream/standalone-214/concurrency.json)
remain the rollback control. Drain the old engine and discard KV on switch.
TP1, Qwen4 and general vLLM paths are outside this change.

## What explained the drop?

The 226.1 TPS historical run used the older Efficient weights and the
earlier speed build. The 210.5 TPS result used the refreshed IQ4R V4 file
on the two-alias service at 262144 maximum context with vision enabled.
The isolated corrected control reached 212.9, a small difference that
doesn't separate the individual effects of service configuration and noise.

On **the same refreshed file** the speed build reached 233.1. It used
22.24 ms of decode per 15 proposals versus 23.70 for the corrected build.
It also emitted 4.84 tokens per proposal block versus 4.64. Greedy output
fingerprints differed on 76/96 requests including warmups. This comparison
measures the combined build difference. It cannot attribute every change
to a single numerical fix. Keeping the earlier build would bring back
[known batch-dependent output](../20261229-iq4r-concurrency/README.md).

## Experiment

Use two Radeon AI PRO R9700 cards with exclusive access, peer access and
the [2.14 kit](../../../upstream/standalone-214/CONCURRENCY.md).
Use the refreshed IQ4R DFlash2 Vision file (SHA-256
`0a5bdb87b6f94a9201601771944881784944a1f34eb1fbec763eb66fad3a4e45`).
Pin TP2, exact wire, INT8 KV, 4096 batched tokens, 131072 context,
32 slots, mm-max-patches 0, 2048 MiB prefix cache, 16 checkpoints,
adaptive DFlash2 (15 proposals solo), the same template and four host
cores. Launch a fresh server per arm. Keep profiling off.

Run BetterBench 575cc3925bac922d6ad4a39e62502673799979d9, corpus v1.0,
standard greedy, unique nonces, seed 20260823, no explicit effort override.
Use [the receipt wrapper](../../bin/run_betterbench_receipted.py) with
RADIANCE_BETTERBENCH_TEXT_HASHES=1 and the single-stream run only
(`--no-concurrency --no-prefill --max-model-len 8192`).
Score ten requests after two warmups per category. Use the configured
weighted sum of category median decode rates. This includes reasoning.
Most answers hit their output budgets. Scores do not measure correctness,
natural stopping or smoothness of speculative token delivery.

For [summarize.py](summarize.py), each arm directory contains results.json,
receipts/request-*.json and a counters file. Outside the timed call take
the difference of the sums over metric labels for
`radiance:draft_tokens_total` and `radiance:draft_accepted_total`
before and after each serial request. Append one JSON array of those
two deltas per line including warmups. Pass the arm directories in order,
corrected first. Require identical input hashes and benchmark settings.
Divide total elapsed time less first-token time by proposed tokens / 15.
This is an end-to-end cost proxy including the last partial output,
not a GPU timer. Pooled decode time weights requests differently from
BetterBench. Keep both measures visible.

## Rejected and retained approaches

Two early prototypes partitioned relative to block-table index zero
(128 or 256 tokens per segment). A rolling cache can change the absolute
position of that origin. Both changed top-five scores at 2170 and 2303
tokens even with identical greedy IDs. Neither advanced to timing. The
previous corrected control passed this new gate. The replacement starts
from each row's first visible page and lets only its owning grid write.

The row-relative 128-token variant scored 216.0. Combining it with eight
short initial full-attention segments scored 227.1 and took 162.0 seconds
of pooled decode. The 64-token window alone scored 230.8 with 166.6 seconds
of pooled decode, against 174.4 for the corrected control. Keep the
narrower change for weighted C1 and preserve the original long-context
full-attention implementation. There is no claim of a win on every prompt.

## Final TP2 release candidate

The [paired summary](betterbench.json) lists the corrected control,
historical speed executable on refreshed weights, 128-token window, 64-token
window prototype, combined prefix and 128-token experiment, and production
candidate in that order. The final kernel scored **230.452** vs **212.902**
weighted TPS (+8.2%). Its output digest matched the 64-token prototype.
The kernel required 22.49 ms per proposal block versus 23.70. Tokens emitted
per block edged down from 4.64 to 4.61. Pooled decode time dropped 4.4%.
The 74 changed transcripts in 96 requests against the previous build reflect
a different reduction order. Never reuse old sessions as numerical controls
without forcing identical history. The earlier 124.9 TP1 result used the
same IQ4R file, text configuration and prompt IDs with its unchanged TP1 kit.

[Qualification](qualification.json) checks 151 continuation comparisons,
96 streams, 64 short, 32 long and 32 window boundary comparisons. The
[task results](natural.jsonl) cover 57 two-turn synthetic lookups and 57
C# methods checked against the existing offline oracle. All passed.
The [profile receipt](../../../upstream/standalone-214/concurrency.json)
records the exact kernel and forced short waves. The shared short prompt
lost six accepted drafts at C1 (230 to 224) and fell from 309 to 278 TPS.
Mixed C1 averaged 134 vs 126. Mixed C32 averaged 589 vs 593 and short C32
1158 vs 1169. Keep these small decreases visible. The larger historical
256K concurrency and 1M capacity tests belong to the prior corrected binary.

The [258304-token replay](long-scores.json) used long_scores.py on fresh
262144-cap servers. Target and draft emitted byte-identical results
including all 16 top-five traces (file SHA-256
`1f43c60e8db0134f6445a1cf33e280f1063fb3ab9c6e3521f23101ae029f85f7`).
At position six, both favored 12017 over 10021 by 0.03591 log probability.
The previous corrected binary chose 10021 there. This is a cross-build
change, with no disagreement between execution modes on the new build.
Both fleet aliases read synthetic shipment references and retained the
same per-alias, per-input output hashes across mixed and reversed order.
