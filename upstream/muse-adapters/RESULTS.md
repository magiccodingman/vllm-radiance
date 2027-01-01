# Trial 535 engineering record

## Scope

The reference is the decoded native INT4 Trial 535 edit, SHA-256
`5a96309239365ba5189cc3a3032e94d6e5e796599368dabe01204f0a38fc8e54`.
The previously merged Efficient model is the historical IQR control. The
new primary backbone is priced-block IQ3R from Radiance main
`f7878b316ef3d5169d8889b9e9be9834170f8723`.
All model names below refer to Muse Glimmer 1.5 30B, INT4 QAD lineage.
See the [reconstruction notes](research/README.md) and the
[binding instructions](README.md). These are standalone Radiance results.
No vLLM plugin, deployment, release image or model hub repository changed.

## Method

The reference replay applies all 108 edited packed code, scale and offset
arrays to the native reader. Decoded replay uses the same token IDs and
packed vocabulary matrices on both sides, fixed context boundaries and
full-vocabulary forward KL in nats. For every scored position the reference
provides the probability weights. The 202,048-way normalization uses
double precision. A high-margin flip means the teacher's top-two gap
exceeds one logit and the candidate picks a different token.

The development panel has 768 positions. The separate held-out panel
has 65,536. Never compare KL between panels as a precision effect.
The unedited priced-block model is a negative control for whether the
adapter moves outputs closer to the intended teacher. The older Efficient
artifact has a different backbone. Only rows with the same backbone
isolate the precision allocation of the edits. Numerical replay excludes
draft acceptance, serving arithmetic, image handling and application
behavior. None of these metrics alone certifies a personality.

## Negative findings

The earlier absolute-offset patch remains specific to its exact historical
artifacts. Two new bases have the same length and different weights. The
registry therefore checks complete file digests in addition to the native
loader's shape and container checks.

For the earlier matched IQR file, 1,546,620,528 edited bytes gave
1,538,588,283 bytes after compressing (zstd -3) their XOR differences. That small
saving also ties the download to one base. On priced-block only 34 entries
even had matching lengths. Retain the named complete replacements.
The native packed representation behaved very differently. The optional
[lossless native codec](compact/README.md) restored all 1,486,592,152
bytes from the exact native base plus a 52,172,490-byte transfer.
It cannot recreate the edits from an IQR file alone.

The first full native reference attempt ran out of VRAM. Staging the
reference on CPU between decoder steps kept the original inputs and
token count. Only successful complete replays are reported.

## Storage and residency

The proposed payload (`552c1137e898189f497d2629187ad290023192b065aaff63f5ceff72bad58176`)
occupies 1,814,626,304 bytes with its header. Each local binding has the
same length. All seven bindings preserve the encoded matrix contents.
Offsets are local to the sidecar. When the base changes, a new header and
file digest are required. This avoids shipping seven separate adapters.
Each binding is an ordinary file. Budget for its storage separately unless
the filesystem deduplicates or the original download is archived.

| Family | Original 36 entries (MiB) | Replaced by (MiB) | Change (MiB) |
|---|---:|---:|---:|
| priced_block | 1443.28 | 1728.47 | +285.19 |
| IQ2R-L-plus | 1158.10 | 1728.47 | +570.38 |
| IQ2R-plus | 1158.10 | 1728.47 | +570.38 |
| IQ3R-L-plus | 1443.28 | 1728.47 | +285.19 |
| IQ3R-S-plus | 1348.22 | 1728.47 | +380.25 |
| IQ3R-plus | 1443.28 | 1728.47 | +285.19 |
| IQ4R-plus | 1728.47 | 1728.47 | +0.00 |

These counts exclude alignment and per-file headers. For priced-block,
the complete offline export including DF2 and vision is 18,403,999,744
bytes, versus 18,104,958,976 bytes originally. The exporter verified all
destinations. The merged file hash is
`bfc36890c3a776629a24cf1284f9aa08248ff111f318b4934d1f6940cf798967`.
The initial lower-precision offline control was 18,138,185,728 bytes
(`8c45882b448d66157d5ac36236560387d68ea6cfe2dec48ebcb7d644a7611e57`).

The release CLI accepted the correct priced-block pair and rejected the same
binding paired with the equally long IQ3R-plus file. The six refreshed
digests match the [standalone registry](../standalone-214/iqr-v4.json).
Each of the six loaded all 36 replacements in TP1 and returned three
64-token completions with draft enabled. Each repeated 557-token prompt
gave the same response as its prior run. These are smoke tests. They
do not imply equal quality across the six backbones.

## Live setup

Isolated standalone Radiance 2.14 on R9700, one GPU or exact-wire TP2,
I8 KV, media disabled except for the vision probes. The test profile used
no thinking, 4 slots, 4,096 context and 4,096 maximum batch tokens. The
application panel used one slot and 32,768 context. Width 15 uses
adaptive short drafting from 3 and token verification. Target-only uses
width zero. Disk-tier weights were off. Binary fingerprints:

| Component | SHA-256 |
|---|---|
| Radiance | `a42c2bea47259869a5838135677f9553ef21ea87b6cb810d237e53771892b785` |
| Muse architecture | `3aa8cc50cd878d9ea3dc234b98c7f13fba9ce12d926a753e2f3170f44f33bf89` |
| Packed head | `fd6ef1abf162456b177bdf1039d76ec5ab3bc7c30d8af046893a4cc97a28c20c` |

On TP1, with target-only decoding, the historical overlay and the
equivalent offline merged model agreed on the complete returned text for
two prompts and a repeat. The unedited base differed on both. The high
precision download and its regenerated binding also agreed. This test
compares returned text, not raw logits or every internal token ID.

Device-wide, one-second VRAM samples on the serving GPU reached 13,022 MiB
standard, 13,054 MiB with the historical sidecar, 13,055 MiB with its
offline merge and 13,311 MiB with the proposed sidecar. This is consistent
with replacing existing weights. Peaks can miss short-lived allocations.
In exclusive mode with 256 MiB prefix budget the observed peak was
13,351 MiB. Across standard → edited → standard → edited, all 12 responses
matched the correct independent alias. The first 64-token response after
each transition took 4.05, 4.03 and 4.95 seconds, including generation.
These short prompts did not reach the 2,048-token checkpoint boundary.

## Fidelity results

Read the [underlying summaries](evidence/) and use
`python3 research/check_results.py` to check panel identity. Development
means were 0.017532 for four-bit FFN down, 0.017277 for the historical
allocation and 0.016379 for five-bit FFN down. The all-four down version
saves only 31.7 MiB versus the historical mix and scored worse, so it
did not proceed to held-out replay.

| Backbone and edits | Mean KL | P99 | Max | Top-1 agreement | High-margin flips | PPL |
|---|---:|---:|---:|---:|---:|---:|
| IQ3R priced-block, unedited | 0.031594 | 0.4190 | 7.623 | 94.42% | 331 | 3.4912 |
| Same, historical allocation | 0.023296 | 0.3152 | 7.272 | 95.29% | 234 | 3.5119 |
| Same, five-bit replacements | 0.021902 | 0.3009 | 7.447 | 95.45% | 221 | 3.5103 |
| Original Efficient Trial 535 | 0.013115 | 0.1870 | 2.381 | 96.64% | 95 | 3.4996 |
| IQ4R-plus, five-bit replacements | 0.011120 | 0.1594 | 2.323 | 96.87% | 82 | 3.4969 |

The native teacher PPL was 3.4787. PPL measures likelihood of the corpus
tokens and can favor the unedited model even when it is farther from the
teacher. The matched IQ3R edit comparison improves mean KL by 5.99% and
reduces high-margin flips by 13 while increasing the worst position.
IQ4R-plus lowers mean KL by 15.21% versus the older complete Efficient
model. That comparison includes the new backbone. Prefer IQ4R-plus for
fidelity and priced-block for a smaller resident model.

## Simultaneous aliases

With two independent TP2 engines, target-only and 256 MiB prefix budgets,
device peaks reached 13,779 and 13,735 MiB versus 7,221 and 7,199 MiB
for the edited engine alone without the prefix budget. The tested 2,461-token
prompt was cold on each model's first use. Ten subsequent long-prompt
requests each reused 2,048 tokens. All retained their own alias's cold
32-token output, including two simultaneous pairs with reversed submission
order. The two long-prompt outputs were different. This establishes
isolation for the tested in-memory case only. No persistent prefix file
was used. KV, graph state and device allocations remain engine-local.

## Draft-enabled measurements

Two timed waves per concurrency follow warm-up on four short coding
prompts. Each stream is forced to 128 output tokens. The table uses wall
clock aggregate tokens/s including prefill. A parallel grade used the other
GPU during some TP1 runs. The observed rates describe this setup only.
In particular the unedited primary model need not generate the same text.

| Priced-block | TP | C1 | C4 |
|---|---:|---:|---:|
| Standard | 1 | 130.5 / 130.3 | 249.9 / 254.1 |
| Bound sidecar | 1 | 138.2 / 137.5 | 263.6 / 262.2 |
| Standard | 2 | 214.9 / 215.2 | 348.6 / 403.2 |
| Bound sidecar | 2 | 214.6 / 214.7 | 418.6 / 417.5 |
| Offline edited file | 2 | 214.5 / 213.4 | 421.0 / 411.5 |

Draft tokens accepted divided by proposed for the edited sidecar ranged
from 27.5–28.0% at C1 and 43.3–43.4% at C4 on TP1. TP2 yielded 24.2–26.9%
and 39.2–40.1% respectively. Short tests show comparable TP2 rates with
the sidecar and the full edited model. They do not establish a speedup.
The TP1 and TP2 edited sidecar each returned the expected dominant color
on three synthetic images with speculative decoding enabled.

**Repeatability limit.** At each TP setting the proposed binding and its
offline counterpart matched all three target-only probe responses.
Cross-TP text differed on the repeated long prompt. TP2 draft C1 matched
between formats on both timed waves. At C4 the two implementations agreed
on 2/4 and 4/4 texts. The offline file itself varied between waves, as did
the unedited base. The sidecar repeated on this sample. This does not
establish general greedy parity or exclude scheduling effects.

## Application probes

Eleven fixed prompts include six C# compile-and-test tasks, reasoning,
two tool cases, structured JSON and retrieval at 24,987 input tokens.
Panel SHA-256 `896251667460de08e81ee9384616b5b847864888bd2608715bece68496059e71`.
The .NET grader uses isolated networkless containers. All results below
are single observations, with no best-of retries.

| TP1 DFlash2 | Passed | Misses |
|---|---:|---|
| Historical Efficient Trial | 7/11 | merge and JSON, compiler errors for version and limit |
| IQ4R-plus with five-bit edits | 8/11 | merge, limit and JSON |
| Priced-block with five-bit edits | 9/11 | merge and limit |

All three passed both tool calls and retrieval. These are capability
screens. The one-task spread between the new candidates does not establish
a general ranking. No independent personality-specific evaluation ran.

On the same priced-block TP1 model, target-only passed 10/11 (merge
failed). The max-sum task passed target-only and failed with drafting.
Only 4 of 11 raw responses were identical between modes. Both IQ4R-plus
and the historical model emitted “Project Delta” rather than the expected
“Delta” value on the structured task. Do not infer equivalence from the
aggregate score or describe speculative output as guaranteed identical.

## Returning build smoke test

A separate isolated run used the [pinned G32 TP2 assets](../standalone-214/g32/assets.json)
with the matched grouped head
`5b9604decea0d3940a575c9159e77887ab795c98e2c23863c2844bba1342cf1e`.
It selected `RAD_MUSE_GLOBAL_KV=g32` with the required i8 YAML setting,
using the refreshed **IQ4R-plus** standard and edited profiles with
DFlash2. It used a copy of the executable and runtime resources and a
separate loopback profile. No service or service configuration was changed.

The 16-request dual-alias test again returned distinct long-prompt answers
by alias with all ten warm hits of 2,048 tokens, including reversed concurrent
submission. The process used two weight copies. Device-wide peak samples
were 18,198 and 18,158 MiB. With vision enabled on the edited alias, all
three colors passed. This small test does not qualify the production
context ceiling, high concurrency, persistent cache reuse, or general
multimodal quality. See [live observations](evidence/live.json) for hashes,
per-wave counters and outcomes. No raw model answers are needed for these
checks.

## Recommendation

Keep the native packed source, the five-bit download and the exact registry.
Retain the historical offset companion as a historical control until a
separate publishing decision. Ship the tooling independently of any rollout.
Use one bound sidecar per edited model and leave the standard profile
unchanged. A hot concurrent shared-weight allocator needs an independent
design and qualification. A sidecar alone does not implement that feature.
