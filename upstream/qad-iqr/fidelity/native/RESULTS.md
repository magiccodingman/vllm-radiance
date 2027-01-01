# IQ3R block allocation on standalone Radiance

Keep the original IQ3R as the default. The challenger lowered historical
KL, but the fresh gain is uncertain and changing the request batch can
change its generated text. All measurements below use the patched 2.14
standalone engine on R9700, ABI 54, i8 KV, exact TP wire and shared head.
These measurements do not qualify vLLM.

## Three timed pairs

[Paired measurements](../evidence/native/timing.json) use 128 generated
tokens per request including the first. Each cell shows median control
and challenger aggregate tokens/s over three rounds, including prefill.
Timing alternates the order of the two files. Both were warmed. Round
three followed a work pause. Prompts within each pair have matching
hashes and token counts. Independent prompts vary by round. Long C1
uses a 2,741-token prompt in round one. A shared prompt prefix need not
give a cache hit. The engine checkpoints every 2,048 tokens.

| Workload | TP1 target | TP1 adaptive | TP2 target | TP2 adaptive |
|---|---:|---:|---:|---:|
| Shared C1 | 41.1 / 41.2 | 223.1 / 223.6 | 71.8 / 71.9 | 365.6 / 364.8 |
| Shared C4 | 124.2 / 124.3 | 451.6 / 472.5 | 216.6 / 217.2 | 697.5 / 702.5 |
| Shared C16 | 411.1 / 411.8 | 428.3 / 464.0 | 681.4 / 683.2 | 702.5 / 751.7 |
| Shared C32 | 538.9 / 542.4 | 496.6 / 499.0 | 901.6 / 901.2 | 792.2 / 849.5 |
| Independent C4 | 111.8 / 112.4 | 208.1 / 183.9 | 193.2 / 193.5 | 322.7 / 299.8 |
| Independent C32 | 351.7 / 354.7 | 325.1 / 325.9 | 564.7 / 574.4 | 517.1 / 526.2 |
| Long C1 | 30.8 / 31.0 | 67.8 / 65.5 | 52.2 / 52.2 | 106.1 / 106.1 |

All target-only median paired changes fall within 2.3%. For independent
C4 the TP1 adaptive change was −12.8% by median paired ratio. TP2 had
a positive 4.4% median paired change despite lower marginal median TPS.
These summaries differ when the fastest prompt sets differ by model.
For TP1 the accepted/proposed ratios on these three waves were 408/895,
407/1197, 427/919 for control and 416/1060, 413/1054, 411/1036 for trial.
Both TP1 and TP2 target-only outperformed adaptive at C32.

Across all timed waves with adaptive enabled, including closing C1 but
excluding warm-up, TP1 accepted 26,577/35,535 versus 27,274/35,968.
TP2 accepted 26,371/35,457 versus 27,336/35,385. Hybrid lookup was active.
The raw counters cannot attribute every acceptance to a specific route.
The largest observed device peak increase across matched profiles was
under 13 MiB comparing maxima over rounds. Device totals were sampled
once per second. Process high-water marks exclude other host processes.
See the receipts for TTFT, time per subsequent token, individual decode
rates, KV budgets and engine counters. Prompt tokens per non-decode
second includes mixed steps and is only a proxy for prefill throughput.

## History and batching

[History measurements](../evidence/native/history.json) use 512 MiB
prefix cache, four slots, one long request, a repeat, a follow-up and
64-token generation waves. Each repeat and follow-up restored 2,048
attention tokens. Repeated long answers matched within every profile.
All 16 single-token probes per model and TP matched across target
and adaptive for visible output and returned logprob objects. Such
probes cannot establish multi-token verification parity.

TP2 control matched on all seven target versus adaptive waves. TP2
challenger differed in solo, mixed, reversed and repeated mixed waves.
Only one of four TP2 challenger adaptive answers repeated exactly in the
second mixed wave. TP1 control also showed variability. No general
greedy parity claim is warranted. The summary compares hashes of emitted
text for waves, so distinct tokenizations of the same text are invisible.

## Application checks

[Application receipts](../evidence/native/apps.json) include both the
original 11 tasks and 24 additional checks. Each model received identical
token IDs with temperature zero. Code was compiled and tested in isolated
.NET containers. Counts are repeated measurements on the same 35 tasks.

| Profile | Published | Block allocation | Challenger failures |
|---|---:|---:|---|
| TP1 target | 34 | 34 | merge |
| TP1 adaptive | 33 | 33 | merge, limit (CS0103) |
| TP2 target | 35 | 32 | merge, limit, json |
| TP2 adaptive | 35 | 33 | merge, limit |

The published TP1 outputs missed merge and the adaptive run also missed
json. The merge contract keeps disjoint integer intervals separate even
when consecutive. Some answers instead joined them. On TP2 the trial
failed the bounded-length maximum-sum task in both modes. For example
the target answer inserted the current prefix before computing the
candidate, allowing an empty subarray on all-negative inputs. Keep the
original grading rules. The two coding failures persist across TP2
serving modes, so disabling speculation alone does not address them.

All additional 24 tasks passed on all eight runs. The [color probes](../evidence/native/vision.json)
also passed on both challenger layouts (six responses). They cover simple
image input only. The evidence supports keeping the published model until
a candidate shows more reliable gains on independent tasks.

## Independent C4 follow-up

Six further matched sets of four independent prompts on TP1 used one
warmed server per file, 128 tokens per request and adaptive width 15
with short drafting from 3. The challenger was slower on five of six
sets. Accepted proposals totaled 2,503 of 5,732 for the control and
2,497 of 6,147 for the challenger. Different generated continuations
can change acceptance. This does not isolate the draft model as a cause.

Fixed widths 7 and 3 both failed during declaration on the published
file at rad_block_dflash2.h:1947 on the pinned build. No challenger
run or timing followed either failure. The adaptive short setting does
not imply support for an arbitrary fixed width. See the
[paired inputs and counters](../evidence/transfer.json) under waves.

[Engine declarations](../evidence/native/dispatch.json) show the packed
muse_qad_head in all 24 IQ3R timing starts. TP1 reserved 2.16 GiB of KV
for target-only and 2.84 GiB for adaptive. TP2 reserved 1.08 and 1.42 GiB
per rank respectively. These logs describe selected operation bands,
not instruction-level GPU traces.

## IQ3R-L transfer check

[Two TP2 pairs](../evidence/native/l3timing.json) reverse model order in
the second round. Apply the same timing protocol with prefix l3 and
summarize with `summarize(Path("reports"), "l3", 2, (2,))` from
native/summarize.py. These are exploratory median aggregate tokens/s.

| Workload | Target published / trial | Adaptive published / trial |
|---|---:|---:|
| Shared C1 | 67.1 / 67.4 | 187.8 / 188.9 |
| Shared C4 | 210.7 / 211.0 | 486.6 / 494.9 |
| Shared C16 | 666.0 / 669.7 | 609.6 / 678.5 |
| Shared C32 | 889.1 / 911.9 | 762.1 / 778.4 |
| Independent C4 | 190.3 / 189.2 | 294.9 / 256.9 |
| Independent C32 | 575.4 / 574.2 | 505.7 / 473.7 |
| Long C1 | 49.8 / 49.9 | 105.6 / 105.4 |

Independent adaptive C4 lost 12.8% by median paired ratio, while shared
C16 gained 11.3%. Keep the published bundle. No TP1 or general parity
qualification is implied for IQ3R-L.
