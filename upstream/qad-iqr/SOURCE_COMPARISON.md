# Muse Glimmer 1.5 30B • mixed IQR V4 source comparison

Keep the INT4 QAD lineup for source continuity and fast speculative serving.
Use BF16-derived candidates when matching the original BF16 distribution matters
most. NVFP4 retained its source well but did not displace either option at IQ3R
or IQ4R. The four other NVFP4 tiers remain untested. No serving default changed.

## Matched comparisons

Each cell gives mean forward KL in nats against the immediate source, then
against the common BF16 reference. For BF16 these coincide. The budget is the
existing INT4 text size in GiB, with at most 0.004 GiB unspent. No assistant
or vision data enters KL. Exact sizes and full source and artifact identities
are in [quality.json](evidence/comparison/quality.json).

| Tier | Budget | BF16 | INT4 QAD | NVFP4 QAD |
|---|---:|---:|---:|---:|
| IQ4R | 13.685 | .030564 | .010917 / .097690 | .014555 / .078934 |
| IQ3R-L | 12.653 | .039781 | .016425 / .102241 | — |
| IQ3R | 11.575 | .057555 | .026670 / .110806 | .035535 / .097577 |
| IQ3R-S | 10.557 | .073736 | .040735 / .123441 | — |
| IQ2R-L | 9.389 | .123741 | .069978 / .151844 | — |
| IQ2R | 8.327 | .182698 | .117438 / .197745 | — |

The decoded INT4 and NVFP4 teachers themselves have KL .090354 and .069601
from BF16. KL does not add across stages. The smaller source-relative losses
do not imply superior absolute accuracy. BF16 yields the lowest perplexity from
IQ3R-S up. INT4 wins at both lower sizes. IQ4R own-source p99 KL is .15436
for INT4, .19399 for NVFP4 and .46590 for BF16. Maximums are 2.10, 11.99
and 17.95. Inspect the agent slice separately before relying on the average.

The frozen panel has 60 documents across nine categories. The same input IDs,
score offsets and 65,536 labels feed all comparisons. Decoded weights use BF16
replay with SDPA in 1,024-token chunks. Cached normalized states are projected
using their corresponding heads. Double-precision log-softmax covers all
202,048 tokens. In quality.json, 0 is BF16, 1 is the first alternative
(candidate for BF16, otherwise decoded QAD), and 2 is the QAD-derived candidate.
Slice tuples give count, mean, p99 and top-1 disagreement count with teacher
margin above 1. Prior INT4 controls were rescored. The panel is held apart from
development but has been used in prior research.

## Conversion and reuse

Reuse a source's completed calibration only with matching model, tensor
ordering and transforms. Both fresh source families used distinct activation
statistics on the same 128 × 1,024 calibration input. See the [converter and
calibration pins](evidence/comparison/protocol.json). BF16 uses recovered fitted affine group-256 vocabulary
planes. INT4 retains trained fractional offsets. NVFP4 retains E2M1 codes,
per-16 E4M3 scale and FP32 tensor scale for both vocabulary matrices. This
leaves 120.24 MiB less room for NVFP4 body weights. Decode the trained grids
before body encoding. These are weight-only teachers, without the vendor's
native activation quantization. This experiment does not isolate training,
vocabulary preservation or the IQR encoder as the cause of the difference.

The [recipe set](evidence/comparison/recipes.json) expands to exact rad-convert
rules with FWHT128, trellis, damping and calibration placeholders. The
[NVFP4 gain screen](evidence/comparison/nv-gains.json) kept baseline gain after
testing perturbations on four development records. For each of 364 projections,
record output L2 error normalized by teacher output norm on teacher inputs.
Within the recipe menu, start with the cheapest donor for each projection and
buy the largest squared-error decrease per additional aligned byte until no
improving upgrade fits. IQ4R uses four- and five-series donors, with K/V/O
protection encoded in the donor recipes themselves. The lower tiers fix K/V/O
to the three-series donor. Donor index is not tensor precision. For example,
NVFP4 IQ4R uses 183 four-bit, 87 five-bit and 94 six-bit projections.

Run from this directory with regular Python 3.11+ and NumPy. The first two
commands need no checkpoint or GPU. The last command needs the exact donor
RAD files and vocabulary directory containing manifest.json and its packed
blobs. Use a fresh destination. No checkpoint data is committed here.

```bash
python3 -m unittest test_qad
python3 comparison.py verify
python3 comparison.py recipes /tmp/muse-recipes
python3 comparison.py build NVFP4-IQ4R "$DONORS" "$VOCAB" "$OUT/iq4.rad"
```

The verifier recomputes eight allocations and seven recipe hashes from the
[development evidence](evidence/comparison/development.json), with no held-out
loss input to selection. For an original conversion, the pinned converter used
the decoded source root with tokenizer and chat template, matching CALIB,
both devices, --large-f32-bytes 1048576, deferred v.*, output.weight and
token_embd.weight. See the retained encode, launch and grade scripts for exact
mounts and commands. Frozen assembly checks donor identity, journals, shapes,
tokenizer, vocabulary, plane readback and file hash. A first assembly failed
because the extra donor passed validation but lacked an open file handle.
Composition now uses one donor set for both. The partial was excluded.

## Standalone timing and practical limits

Serving image `sha256:b56da29bb34220667a785a6f0c576ab4ba8d5a371dfea884c1f62b3f79502c51`
with mounted standalone 2.14 ABI54 at 9de96b5faed138c869a36611e8f269d229454c4c plus the
experimental [shared head](../standalone-214/shared.inc) and grouped vocabulary
plugin. These results do not qualify vLLM, the public performance build or
production. The shared path was designed for INT4. Its U4 code check also
admits the experimental fitted BF16 and NVFP4 layouts in this lab setup.

[Timing](evidence/comparison/speed.json) uses two repeats after warm-up per
concurrency, streamed greedy completion, ignore EOS, 128 outputs, one 21-token
prompt or four distinct prompts totaling 79 tokens. Wall TPS includes prefill.
TP1 uses one R9700 and TP2 uses two with exact wire. Four slots, 4,096 context,
INT8 KV, media off, prefix budget 0 MiB. Compare width zero to depth 15 with
shortening from three active requests and hybrid lookup enabled. Counters
include hybrid proposals. Match counts compare returned text to the corresponding
target-only repeat. Repeat counts compare the two waves within each mode.
C4 can vary even target-only. Peak is sampled total device use, per device,
not an allocator high-water mark. Host embedding placement requested pinning,
but lock warnings preclude a guarantee of full host pinning.

At TP2 IQ4R, single-request TPS goes from 67 to 243 for INT4, 67 to 242 for
BF16 and 65 to 127 for NVFP4. C4 aggregate with drafting reaches 404, 403 and
254 respectively. Full and compact NVFP4 IQ4R files differ by 2,321,932,288
bytes but the active head is shared. The full control cannot validate separate
draft-head execution. Above four rows the grouped kernel is restricted to
the affine layout. NVFP4 falls back to `matrix<nv>`. Profiling the packed
projection is the first useful follow-up. Avoid attributing the whole gap to
it without a controlled substitution. A new engine is unnecessary to prototype
the kernel, but loader descriptors and architecture wiring still matter.

[Application receipts](evidence/comparison/applications.json) include binary
hashes, raw and answer hashes, task grades, counters and device samples. TP2,
one slot and 32,768 context. The 11 tasks include six C# answers graded by
[appgrade.py](appgrade.py), arithmetic, typed JSON, two tool calls and retrieval
with a 24,987-token prompt. Use the recorded pass/fail results alongside raw
comparisons. Vision is a separate TP1 IQ4R test with solid-color images only.

The 1,024-patch media cap stopped startup. Auto sizing selected 16,384 and
loaded the vision tower in VRAM. At the original default reasoning effort and
128-token limit, INT4 returned two correct colors, while the other seven
requests reached the limit with empty final content. The second panel used low
effort and 512 tokens together, so these effects cannot be separated. The
default128 and low512 records preserve finish reasons. No credit for internal
reasoning in the absence of an answer. The second panel passed all nine.

The IQ4R target-only scores for BF16, INT4 and NVFP4 were 9, 8 and 9 out of
11, versus 8, 9 and 9 with drafting. NVFP4 lost the merge task and gained a
pass on the maximum-sum task with the same total score. IQ3R target-only scores
were 10, 11 and 10. These are small screens. They do not show general greedy
equivalence or superior reasoning at lower precision.
