# Muse Glimmer 1.5 30B • INT4 Efficient DFlash2

AI Deploy, 22 December 2026. Experimental standalone Radiance, two Radeon AI PRO
R9700s. This is the packed conversion with !118 vocabulary and TP partitioning,
the !117 grouped vocabulary kernel and the original mixed-bit drafter unless
specified. It is distinct from the official INT4 container, NVFP4, IQ8R and
the vLLM service. [Profile selection](../../performance/README.md#muse-int4-efficient-on-dual-r9700)
and [build instructions](../../upstream/muse-meta/spec/README.md).

## Evidence and timing

[Lane receipts](../../benchmarks/results/20261222-muse-peak/receipts.json) include
the image, plugin digests, settings, actual waves and outcomes. Session suffixes
below omit muse-peak-. A lane includes cold startup, sanity and chat probes before
the listed waves. Rates include TTFT unless marked decode. C means submitted
requests. Peak is sampled every 150 ms. Fixed-length streams force output after
EOS. Decode is (tokens minus one) over the first-to-last visible chunk interval,
an estimate with DFlash2 bursts. Device peaks are sampled total card usage.

### BetterBench

RY7KMVSm/a0 used the shared-head profile. See the [report](../../benchmarks/results/20261222-muse-peak/betterbench/report.md)
and [measurements](../../benchmarks/results/20261222-muse-peak/betterbench/results.json).
Pinned 575cc3925bac922d6ad4a39e62502673799979d9, version 0.2.2, corpus v1,
standard 8192 benchmark budget on a 131072 server. Two warmups and ten measured
requests per category, greedy unique nonces. All 80 single streams hit length.
Every one reported a chunk/token mismatch. The weighted estimate of 204.6
decode TPS and 123 ms TTFT describes generation speed. ITL cannot reconstruct
individual token times. Small samples limit tail estimates. 96/96 concurrency
requests and 12/12 measured prefill requests succeeded. Reproduce from the repo
with the pinned checkout and isolated endpoint after one [1,171,128] traffic wave.

```sh
BETTERBENCH_ROOT="$CHECKOUT" BASE_URL=http://127.0.0.1:18746/v1 MODEL_NAME=muse15 \
  BETTERBENCH_PROFILE=standard bash benchmarks/bin/run_betterbench.sh --run-dir "$OUT" --config shared
```

### Single-request variability

mQ3hUIzA/a3 held the same server, model, 171-token input and 256-token cap.
The middle repeats moved from 177 to 241 TPS with **216/585 drafts accepted
in both states**. Original-head TP2 a1 also switched from 169 to 231. TP1 a2
stayed at 152. In the slow state both GPUs were busy with higher core clocks,
similar power near 210 W and unchanged reported memory frequency. Both
directions occurred, including a slowdown after a C8 wave in a0. This makes
an acceptance-only explanation untenable and a simple warmup explanation
unlikely. [Clock summaries](../../benchmarks/results/20261222-muse-peak/clocks.jsonl)
are sampled, with approximate boundaries for the first two drift panels.

Nc5zOrjt held the shared head fixed. Direct peer controls a0/a4 did 239–242
on the six C1 repeats. Disabling prefetch gave 240–241. Requesting two
all-reduce blocks gave 227–233 and eight gave 175–176. These were environment
requests, without an independent per-kernel trace. Host-staged collectives
confirmed in a5 gave 232–233 and 622 at C8 versus 657–659 direct. No sampled
link-state switch explained the two plateaus. The PCIe link file reports x16,
the GPU power table reports x8. These observations cannot establish bandwidth
or attribute a stall to a particular kernel. Keep direct peer access by default.

### Draft cost and output checks

0ctsng3w ran the same eight streaming waves per process. Each measured
request had 171 input and 256 output tokens after a 32-token warmup.
The final C1 column exposes transitions. All rates below are aggregate
wall TPS. Serial and mixed agent rates use five prompts with forced 192
outputs each. Each lane matched all ten original token hashes in that panel.

| Architecture | C1 | C2 | C4 | C8 | C16 | C32 | C1 again | Serial agents | C5 agents |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 166 | 348 | 334 | 692 | 851 | 907 | 164 | 129 | 369 |
| Shared | 238 | 376 | 473 | 742 | 932 | 896 | 238 | 194 | 427 |
| Shared + FP8 body | 227 | 367 | 464 | 724 | 935 | 923 | 228 | 189 | 424 |
| Shared + seven proposals under load | 239 | 376 | 544 | 701 | 705 | 965 | 170 | 135 | 363 |
| Shared + one proposal under load | 176 | 375 | 219 | 473 | 830 | 1003 | 239 | 194 | 335 |
| Shared + chained launches | 228 | 362 | 455 | 714 | 916 | 894 | 228 | 185 | 411 |

The AQL dependency path was confirmed on in a5. Keep it off. Sharing
the output projection saves 1.26 GiB static per card according to the
[prior matched profiles](MUSE_DFLASH2.md). The first two rows above
occupied different speed states, so their difference cannot measure the
benefit of that change. The FP8 draft stays an alternative for a busy queue.

A separate four-case low-effort chat panel allows natural stops. Every
lane passed 8/8 lightweight checks including get_ticket arguments, JSON,
a function shape and multi-turn context. Each lane returned the same token
counts (93/102/84/30 alone and together). On shared, the serial and concurrent
rates were 229 and 320 generated TPS. On combined FP8, 225 and 307. The
seven-proposal variant did 372 together and the one-proposal variant 200.
Short jobs make timing noisy. These checks do not grade the code or prove
target-only equivalence. A separate 64-token 'none' probe returned empty
visible content at the cap. Use low with an adequate output budget for
these checks. The pinned template lists low, medium, high and xhigh.

### Branch verification decision

The source paired with !118 exposes commit machinery in core/engine_draft.cpp
(tree_compact) and ancestor masking in arch/gemma4_bf16/gemma4_bf16.cpp.
Muse declares causal attn_paged with full and sliding layers. Its observed
decode rows use head dimension 128. The libr4d/r4d_rows.cpp tree rows in
this source require dimension 256 and GQA 6. A selector alone cannot isolate
siblings or guarantee correct sliding positions. Defer a tree plugin until
there is compatible attention, a branch-position oracle, accepted-path KV
compaction and rollback tests including mixed prefill, and a measured benefit
after verification. No tree experiment or skipped-token approximation ran.

### Context and overlap

gMU0Ikth/a0, shared head. Repeated tokenized coding prefix with a new
early token per fresh depth and a later peer marker. The tag, history and
acceptance vary across depths. All measured requests generated 512 tokens.
The last two rows are simultaneous submissions. The client sampled 4 and 2
running requests respectively. Decode shows the per-request range, including
interleaved scheduling. TTFT is the maximum across peers.

| Input each | Total each | C | TTFT s | Decode TPS | Aggregate wall TPS |
|---:|---:|---:|---:|---:|---:|
| 7680 | 8192 | 1 | 1.91 | 124.3 | 84.97 |
| 32256 | 32768 | 1 | 8.59 | 80.8 | 34.34 |
| 65024 | 65536 | 1 | 19.00 | 45.9 | 16.98 |
| 127488 | 128000 | 1 | 42.78 | 28.3 | 8.42 |
| 127488 repeated | 128000 | 1 | 0.29 | 28.8 | 28.43 |
| 32256 | 32768 | 4 | 49.92 | 34.8–64.0 | 35.36 |
| 127488 | 128000 | 2 | 84.85 | 29.6–30.4 | 10.03 |

The repeat reused 126976 tokens. The server reported 96 entries (1536 tokens)
without a host copy as the 2 GiB prefix tier filled during C4. The wave finished.
Do not assume persistent hits across many conversations. These are observed
operating points, not concurrency ceilings or retrieval-quality tests.

### Busy batches and the rejected geometry

The first five lanes in gMU0Ikth completed before a5 failed, and the endpoint
was restored. The session exited 1. Treat these as supporting observations
only. Profile eligibility comes from the clean 0ctsng3w session. The C4
waves had 256 outputs each and C32 had 512. Per-request input was 171.
All 32 were observed running on the C32 waves.

| Plugin | C4 A / B | C8 | C16 | C32 A / B | C32 mean | ms / output across batch |
|---|---:|---:|---:|---:|---:|---:|
| shared | 343 / 343 | 733 | 925 | 812 / 819 | 815.2 | 1.227 |
| short2 | 218 / 218 | 394 | 832 | 964 / 961 | 962.6 | 1.039 |
| combined | 462 / 465 | 722 | 925 | 841 / 838 | 839.7 | 1.191 |
| short8 | 544 / 546 | 701 | 705 | 806 / 807 | 806.5 | 1.240 |

At C32 short2 took 17.00 and 17.05 seconds versus shared at 20.18 and
20.02. It accepted fewer draft tokens but spent less wall time per output
(+18.1% in aggregate TPS). The 1003 TPS burst in the clean session is a
separate shorter observation. Do not use short2 for routine C4–8 work.
The repeated 544–546 C4 result for short8 compares best with the first
screen's fast shared 473, because shared was in the slow state in this
follow-up. Hysteresis can retain the short setting at two active decodes.

The [rejected lane](../../benchmarks/results/20261222-muse-peak/rejected.txt)
requested dc.short_rows = 6 after applying shared.patch. At first issue,
both ranks refused dflash_conv_t2_g16_bf16 at T=48. The pinned
libgeneric/gen_dflash_conv_t2_g16_bf16.hip:60 requires power-of-two block
sizes. No valid score. The build helper offers no six-row mode.

### Long-context specialization

9TBh4IYK/a0 and a1 changed draft-short-from to 1 on shared and short8,
respectively. Same tagged inputs, 512 outputs each, cache policy and TP.
The baseline is the completed gMU0Ikth/a0 above. The fresh and repeated
128000-token tests mean 127488 inputs plus 512 outputs.

| Total | Baseline 15 decode TPS | 3 decode TPS | 7 decode TPS | 7 TTFT s | 7 wall TPS |
|---:|---:|---:|---:|---:|---:|
|8192|124.3|113.9|89.3|1.97|66.60|
|32768|80.8|77.4|87.3|8.72|35.12|
|65536|45.9|75.6|84.0|19.05|20.37|
|128000|28.3|73.8|82.1|42.89|10.42|
|128000 repeat|28.8|74.0|82.1|0.30|78.43|

Choose --route long for a dedicated long solo session. The 128K fresh
wall time improved from 60.8 to 49.1 seconds and the repeat from 18.0 to
6.5. The seven-proposal arm proposed 1190 drafts versus 2340 on the fresh
baseline and 576 on the three-proposal arm. Fewer proposals alone do not
predict throughput. The matched libr4d/r4d_rows.cpp cAttnDecodeH128G16I8
limits full attention to q_len <= 8. Seven proposals plus the anchor fit,
fifteen plus the anchor do not. This is a plausible mechanism alongside
less verification work. There was no per-step kernel trace. No adaptive
per-request switch, parity claim, or long multi-client extrapolation.

### Queue with natural stops

9TBh4IYK/a2–a4 replayed two tagged sets of 32 submissions per route. Eight
variations of each task from natural.py were sent together, with no forced
length. All 192 lightweight checks matched. No active concurrency claim
is derived from this client-only panel. Pooling output tokens over wall time:

| Route | Matched | Generated | Seconds (two waves) | Wall TPS |
|---|---:|---:|---:|---:|
| shared | 64/64 | 5263 | 11.158 | 471.7 |
| short2 | 64/64 | 5250 | 10.905 | 481.4 |
| combined | 64/64 | 5249 | 10.824 | 484.9 |

The short2 improvement shrank to about 2%. FP8 was slightly faster on this
sample, but answer lengths differ, the ranges overlap and the separate file
costs more memory. Keep shared as the automatic mixed-bit choice. For the
opt-in long and high-load routes, read the exact measured limits above.
Both cards reported 210 W caps. No machine power policy was changed.
