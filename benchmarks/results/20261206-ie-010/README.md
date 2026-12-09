# IE-010 controlled numerical repair

This draft is stacked on IE-009 at `d45739e468cd1ee4eab1921082b24665b6a155bd`.
The TP2 target uses the original AMD MXFP4 image and reference. The bounded
intervention uses one width-three worker pool, the same sealed four
natural waves for each cell, and reverse order for the second block.
The primer and both generated prompt token vectors are verified against
the sealed fixture, with seed 17, temperature zero and a 12-token limit.
Each wave starts from a reset prefix cache and accesses the same
10,880 cached tokens for each peer; freshly generated cache salts prevent
cross-cell reuse. A is original dispatch, B is the layer-7 QKV pin, C is
layer-3 QSA M1 plus the vocabulary M1 route, and D combines B and C.
Both target repeats are independent from all verifier switches.

An initial lease completed both target blocks, then was stopped before
scoring verifier results because the inherited QSA wrapper lacked a
toggle. The corrected lease applies one explicit QSA/vocabulary switch
and an independent QKV switch. The raw telemetry and dispatch markers
are authoritative for the intervention and paired scheduler geometry.
The strict denominator remains all eight outputs per cell. Prefill
matching is a comparison qualifier. It does not cancel a failed output
or establish complete decoder schedule fidelity.

## Historical and ownership limits

The [Dense D7 report](https://github.com/Terrydaktal/d7-rdna4-report/blob/main/reports/d7-rdna4-2026-09-17/REPORT.md)
and the public before/final aggregate were authenticated with the
existing canonical digest utility. Radiance 1.0.16 is cached, and the
report binds vLLM 0.28.0, PyTorch 2.12.0+rocm7.14, Triton
3.7.1+gitf0b55c07, and historical kernel release 7.1.8-1-cachyos. This host reports
7.0.0-44-generic.
The exact checkpoint and private forced-history corpus were not located
on ai-deploy. The published positive and negative receipts can be
reconciled without the private histories. A fresh off/on/shared-only
model comparison still needs the admitted checkpoint and corpus, and a
source-bound shared policy for its historical ABI. No old-model serving
claim is made.

The unchanged public packaging witness is
[the model-free gfx1201 smoke](../20261206-ie-009/public-gfx1201-probe.py).
It uses only generated all-ones BF16 matrices. The extension/code
object issue belongs with vLLM's ROCm image packaging and custom dispatch;
the pinned candidate arithmetic issue is a separate scope for
hipBLASLt/Tensile or the call-site descriptor provider after isolation.
The generated seed-20 and seed-17 cases stay pinned to Radiance. The
model-free smoke requires no checkpoint or private prompt/operand export.
Source attribution follows [vLLM's Apache 2.0 license](https://github.com/vllm-project/vllm/blob/main/LICENSE)
and [AMD's hipBLASLt license](https://github.com/ROCm/hipBLASLt/blob/develop/LICENSE.md).

## Counterbalanced serving result

| Verifier arm | Exact versus original, each block | Within-block repeatability |
| --- | ---: | ---: |
| A stock | 4/8 | 3/4 |
| B QKV only | 7/8 | 3/4 |
| C QSA plus vocabulary | 4/8 | 3/4 |
| D all three | 1/8 | 2/4 |

Targets T0 and T1 both passed 8/8 original-wire preservation and 4/4
within-block repeatability. All four waves per arm reproduced the
original native prefill geometry in their corresponding execution mode.
Across the two blocks, every arm reproduced its own eight outputs and
all four native schedules. That between-block result is distinct from
within-block arrival-order repeatability. Full decode schedules can
differ across different arms after they emit different tokens.

The strongest supported intervention is B. It improved three outputs
in each block under matched verifier prefill geometry. The sole
remaining B discrepancy was the same device-b repeat-1 Timestamp
request in both blocks at committed offset 2. The bound scorer's native
position was 12298 with equal committed history. Its target margin was
0.75 while the B verifier had a top-two margin of zero. The native target
and verifier used different ordinary versus speculative decode geometry.
No independent layer-8 causal claim follows from these results.

## Horizontal operation screen

The isolated replay reproduced all eight frozen native fingerprints for
QKV and rank-local output across both ranks and M1418/M2834. The actual
output projection used Tensile MT256x256x32 at both large geometries.
With one identical owner input and actual peer groups, output had zero
changed values on both ranks, including after swapping peer groups. This
corroborates the earlier reduction reconstruction. The rank-1 observation
in the IE-009 capture is compatible with propagation of a differing
rank-0 product through TP. There is no independent large-prefill layer-7
output repair justified for this witness. Rank-0 output at M1/M2/M5/M8
did change stock rounding, and rank-0 large QKV still differed by two
values or one after moving across peers. Rank 1 also shows small-geometry
QKV rounding at M1/M2. Generic single-row or invariant arithmetic cannot
be assumed to preserve the stock target.

Warmed GPU timings for the two rank-local output geometries were about
0.159–0.160 ms and 0.222–0.227 ms. QKV timings were 0.246–0.252 ms and
0.438–0.456 ms. These are single-operator event medians on the one R9700, with the two actual TP shards replayed separately.
Serving results used both R9700s. No matched infrastructure measurement
supports a serving TPS claim.

The retained [IE-006 screening evidence](../20261206-ie-006/README.md)
shows native HC-down invariant arithmetic preserving its stock reference,
while GDN invariant arithmetic and R7 strided controls change their stock
references on some rows. Historical Flash-Next HC-up is role and
descriptor limited. The older Qwen4 router/shared-expert controls were
measured against a different image and restored context. They cannot
justify extending the current policy to those MoE roles. The layer-3 QSA
and vocabulary controls have independent saved-operand evidence but their
possible combination is evaluated in live serving. No state injection was
necessary to test the current layer-7 projection hypothesis.

## Split controls and review decision

The follow-up held QKV pinning active and switched QSA and vocabulary
independently. QSA alone with the pin reproduced the 1/8 combination
regression. Vocabulary alone with the pin stayed at 7/8. The separation
isolates the detrimental interaction to the scoped QSA intervention in
these waves. It does not establish that layer-3 QSA is universally bad or
identify a specific instruction as responsible.

Retain B as an opt-in experimental reference and retain the original
strict target. B still misses one case under native speculation.
There is no admissible complete repair to promote. Avoid a global GEMM
override or further blind layer additions. The specific next discriminator
is an equal-history, fixed-peer native replay at position 12298 using the
B Timestamp witness, with the actual target and verifier decode rows
bound to the native scheduler and the first pre-reduction divergence.
If a per-role control cannot preserve stock behavior under matched inputs,
the architectural choice is a separately qualified target-verified fallback
for the unsupported path or a new invariant numerical reference approved
and validated independently. No reference change was tested here.

The split order was B, E, F then F, E, B. Both fresh blocks reproduced
B at 7/8 and 3/4 within-block repeatability. E was 1/8 and 2/4. F was
7/8 and 3/4. E, F, and B each reproduced all eight own-cell outputs and
all four native schedules across blocks. Logs show eight pinned
dispatches per cell, 62 QSA markers per E block, and 72 vocabulary
markers per F block. Other control markers were absent.
