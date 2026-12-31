# Muse global INT4 cache on dual R9700


> Historical baseline. See [the final TP2 selection](LOCKIN.md) for current defaults.
See the [subsequent validation](FOLLOWUP.md) for the corrected answer-only metric and the separate opt-in TP2 bundle.

31 December 2026. Radiance 2.14.0, downstream 8657e840. Use the [launch guide](README.md) and [per-case measurements](results.json). Model file SHA-256 `0a5bdb87b6f94a9201601771944881784944a1f34eb1fbec763eb66fad3a4e45` throughout.

**Keep INT8 as the default.** G32/I8 is a credible opt-in when limited by global KV capacity. Full-attention payload drops 38.46% (52.81 to 32.50 GiB calculated for 32 independent 262,144-token histories). This arithmetic excludes every other allocation. At startup with 8 slots of 262,144, 4096 prefill, 12 GiB host prefix, no speculative or image processing, total per-rank allocation was 20.64 GiB BF16, 14.05 INT8, 11.70 G32/BF16 and 11.51 G32/I8. No active streaming or multi-model fleet qualification.

## Functional evidence

Each column pair is global / window precision. BF16 refers only to the cache. KL measures the change from BF16 cache on four disjoint MRCR inputs at 24,791 to 163,865 tokens, final 192 positions each, full vocabulary. One 48,795-token sample contributed about 92% of the G32/I8 KL. These results do not measure drift at 1M.

| Cache | AA-LCR | RULER items | MRCR mean, 10 | Agent values | KL nats | Same top 1 |
|---|---:|---:|---:|---:|---:|---:|
| BF16 / BF16 | 28/41 | 12/12 | 99.964% | 80/80 | 0.000000 | 768/768 |
| I8 / I8 | 30/41 | 12/12 | 99.978% | 80/80 | 0.001185 | 765/768 |
| G32 / BF16 | 29/41 | 12/12 | 99.964% | 79/80 | 0.003318 | 760/768 |
| G32 / I8 | 30/41 | 12/12 | 99.964% | 80/80 | 0.004305 | 760/768 |

These are greedy selected cases, not official scores. AA-LCR used nine document sets. Grading accepted equivalent quantities and names, required complete sets and rejected extraneous entries. INT8 and G32/I8 moved from 16 vs 15 correct on the initial 18 to 14 vs 15 on the additional 23. They agreed on 29 successes and 10 misses.

- Q44, 83,168 tokens. G32/I8 counted the same anonymous label across calls as a seventh identity. Other modes gave six. Initial answers reproduced on all three exact replays, with identical within-mode trace hashes across the three. Listing names, requiring named identities or distinguishing anonymous labels by call yielded six everywhere. Temperature zero. A repeatable wording-sensitive failure, insufficient to attribute a general reasoning decline.
- Q94, 109,629 tokens. G32/I8 alone got 14% right. INT8 returned 40%.
- All modes got the 72 agent values through 512K. At about 1,046,562 tokens G32/BF16 confused an assignment with a distractor. Two identical repeats missed, three alternative prompts succeeded. All modes added one unwanted identifier prefix. Only one history ran beyond 256K. A separate 503,028-token MRCR extension scored 99.905% on INT8 and G32/I8.

## Throughput and compatibility

Exact TP2, 32 slots of 32,768, 4096 prefill and 2048 MiB host prefix. DFlash2 width 15 with short blocks from three sequences. Fixed tests average total tokens over total wall time across ascending and descending waves of 192 tokens per request. BetterBench 0.2.2 C1 uses weighted category median decode TPS with 10 measured greedy passes after two warm-ups. Output content may vary. Treat small changes as directional.

| Route | C1 | C4 | C8 | C16 | C32 | BetterBench |
|---|---:|---:|---:|---:|---:|---:|
| I8 / I8 target | 59.0 | 227.5 | 429.5 | 764.9 | 1136.4 | — |
| G32 / BF16 target | 58.9 | 228.1 | 430.9 | 768.2 | 1141.0 | — |
| G32 / I8 target | 59.0 | 227.7 | 430.2 | 765.9 | 1138.3 | — |
| I8 / I8 df | 141.7 | 316.8 | 568.0 | 791.1 | 1082.9 | 223.0 |
| G32 / BF16 df | 142.2 | 333.9 | 589.3 | 807.5 | 1089.0 | 227.3 |
| G32 / I8 df | 144.3 | 336.9 | 573.9 | 792.5 | 1086.3 | 231.1 |

Installed versus merged INT8 matched 244/244 sequences (46,848 tokens) with and without DFlash2. Returning replay uses eight 256K slots, 1024 prefill, 12 GiB host prefix. Image checks used disk vision, 4096 patches, one synthetic shipment label per condition including a concurrent text peer.

| Cache | Exact target vs draft | Replay values | Median 256K warm TTFT | Image code and color |
|---|---:|---:|---:|---:|
| I8 / I8 | 122/122 | 32/32 | 1019 ms | 3/3 |
| G32 / BF16 | 122/122 | 32/32 | 1009 ms | 3/3 |
| G32 / I8 | 122/122 | 32/32 | 1020 ms | 3/3 |
