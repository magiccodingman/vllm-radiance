# IE-026 review ledger

This ledger tracks evidence and open qualification gates from draft
[!106](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/106)
and its successor [!110](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/110).
The original assignment and its amendments govern acceptance. The
[model qualification matrix](MODEL_QUALIFICATION.md) describes the
full measured scope and exact pinned images.
The [A12 targeted upstream refresh](IE026_A12_UPSTREAM_REFRESH.md)
records the reviewed revisions and which tests or performance questions
they inform. Flash-Next remains deferred under A12 pending management
review of a new discriminator.

| Workstream | Verified evidence | Open review gates |
| --- | --- | --- |
| A. Numerical assurance | [Indexed guide](README.md), [known issues](../known-issues/README.md) and [CPU/GPU regression tiers](REGRESSION_SUITE.md). The clean system-Python PR plan passed all 30 registered CPU entries at `9c8e69314484f509d7f9dcf0b6dc88ed4511956d`, also verified by [CI 17718](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/17718). | A clean source archive of `1ab6dc7550754c022def2d60a46f40e2803dcb0a` reproduced all 44 CPU PR entries and control-plane validation. [CI 19546](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/19546) passed at that exact source revision. Refresh these checks after the final change. Hardware gates remain separate. |
| B. Packaged backend | [Certified isolated TP2 FULL holdouts](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-holdouts.json), [matched request cost](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-cost.json), and [marker bypass after a stock device-cache hit](../../benchmarks/results/20261208-ie-026/qwen4-packaged-cached-marker.json). The qualified diagnostic profile uses eager, exclusive certified prefill and stock single-row FULL decode. | [TP1 exact tile and FULL-decode parity](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-full.json) now passes the short greedy panel. The [TP1 natural FULL panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-natural-full.json) adds isolated greedy and fixed-seed parity against eager. Active peer ownership, marked speculative verification and certified cache producers still require additional evidence. Stock TP1 portability, stock MTP dispatch and stock cache restoration are separate cells. No broad model-quality or production adoption decision. |
| C. Cross-generation | [Qwen3.8 prefix resume](../../benchmarks/results/20261208-ie-026/qwen38-gdn-prefix-resume.json) and [exact committed decoder and full-logit parity through position 23](../../benchmarks/results/20261208-ie-026/qwen38-committed24-live-rejection.json) on the pinned TP2 fixture. [Flash-Next archived V2 replay](../../benchmarks/results/20261208-ie-026/flash-next-v2-archived-roctx.json) matched all retained wires and observed both workers enter and return from the selected prefill. | The [conditioned serial position-24 repeat panel](../../benchmarks/results/20261208-ie-026/qwen38-committed24-serial-repeat.json) matched every decoder layer and raw full logits on both ranks. Held-out witnesses remain open. The [four-offset verifier trace](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer38-boundary.json) placed the first observed decoder difference at layer 38 on both ranks. [Authenticated substage traces](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer38-substages.json) matched GDN core and gate inputs on both ranks. Gated normalization was the first observed mismatch on rank 1. Rank 0 matched through normalization and first differed at projection output. The [single-token norm replay](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer38-gated-norm.json) reproduced the serial output on both ranks from byte-identical verifier core, gate and weights. Stock verifier rank 1 diverged at the 96-row head geometry. The rank-1 normalization mismatch prevents attributing the rank-0 projection output to an independent projection defect without rank-local evidence before reduction. Flash-Next archived tracing still lacks worker kernel records. The [fresh held-out request](../../benchmarks/results/20261208-ie-026/flash-next-fresh-holdout-stop.json) hit hardware exceptions and remains unqualified. |
| D. Performance and backlog | [Performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md) and [workspace summary](https://docs.google.com/document/d/1sj9ZhGzlPpHPDoR_vdJz0XL-K89SsAY4gQk3fBEhYCY/edit) contain R-P53–R-P56, including isolated owned-row cost and integrated stock and certified FULL-decode comparisons. [Phase II dependencies and resume order](../maintenance/QWEN4_PHASE_II_BACKLOG.md) remain available. | Reconcile the final measured results with the catalog. Broader capacity and host/NVMe KV qualification remain paused. |
| A04. Preservation | [Manifest and audit](MHM_RESEARCH_PRESERVATION.md) map 146 artifacts to the pinned MHM-001–005 corpus. The local verifier and the registered PR check pass. The source-side audit at `49a2eaf7` verified all 146 artifacts and 65 first-parent commits across the pinned history. | Refresh the manifest and ancestry audit at review head. Preservation remains independent of runtime adoption. |

The local evidence-link audit resolved 213 relative links across the
numerical assurance folder and documentation index. The CPU PR
profile ran all 32 registered entries at
`fde9598936e55c3baf3d3b298bcad27abe731281`, including the new
attention evidence and certified admission cases.

### Current qualification checkpoint

All 45 registered CPU PR entries passed from a clean archive of
`c96591b1f87af70e5e5b4e713af99b2d0a73d450`, including the new recurrence
state rejection check and the artifact-preservation verifier. The GitLab
branch ref matched that exact revision. The hosted draft still reported
cached head `dbda86ed3d6926158fb001fc00725c8b6a5d1126` and no head pipeline. The
exact source SHA also returned no pipeline.

The full-decoder Qwen3.8 forced replay qualified the two focal rows with
explicit interventions. The natural arms did not establish parity against
the stock serial target. Matching the convolution output still leaves a
recurrence difference, and removing the beta cast still leaves an exact
state failure. The stock contract therefore remains the comparator. Any
future candidate must qualify retained state and successor logits on
matched live history. The Qwen4 packaged active-peer, speculative and
certified cache-producer gates remain open. Flash-Next remains deferred
under A12.

### Draft source and target reconciliation

Git confirms that main at `eb98eb0f02221d053b969c428f8540f0c086746e`
is an ancestor of the reviewed source at
`a981ce616518d25e7ef8af506adb3f1635ee8349`. A virtual merge of those
two exact revisions produces the source tree unchanged. GitLab still
reports a conflict against the older cached MR head
`dbda86ed3d6926158fb001fc00725c8b6a5d1126`, with no head pipeline.
Draft status has been restored. Review must use the verified source
revision until the MR head and its associated checks agree.

The later exact source `b599a2a0f95bf3af8e5a41f7be94b9ed346335f8`
passed all 45 registered local PR checks and control-plane validation.
Its virtual merge with the same current main revision reproduces tree
`31c069baf7c327d2ea768cf874dac1fe30895fb5` unchanged. GitLab's
`refs/merge-requests/110/head` still points to `dbda86ed`, while its
source branch points to `b599a2a0`. The [green pipeline 20123](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/20123)
covers the older MR revision. The existing CI workflow admits MR events
and release pushes. A manual API pipeline on the draft branch cannot
supply MR CI under that workflow. Exact-head hosted CI remains open.

The current cross-generation checkpoint is
[IE-026-R63](https://docs.google.com/document/d/1h-aZiOo5E3tLJ2nVwowb2m7lbW6BZcLy/edit).
The prior [IE-026-R62 checkpoint](https://docs.google.com/document/d/1HvrbDoF_HIVhlDLeleETstlYsvhJknEU/edit)
recorded parity through layer 8.
The Qwen3.8 held-out position-12 [joint live trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer8-joint-live.json)
matches through layer 8 and still differs at layer 9 and full logits.
The [layer-nine native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-native-conv.json)
qualifies the isolated convolution correction. [Paired capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-10-operands.json)
shows that layer 10 initially received a different current operand.
The subsequent [joint layer-nine receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-joint-live.json)
extends decoder equality through layer 9. [Layer-ten capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer10-operands.json)
then verifies equal current operands and a separate split-convolution
mismatch.

The packaged backend has a [15-token grouped ownership and solo parity pass](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-solo-parity.json).
Its [128-token held-out comparison](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-heldout128.json)
preserved the relocated peer and exact projection checks while focal
solo-to-grouped scores differed. Broader peer parity, marked speculation,
and cache producer qualification remain open.

A verified cell covers only the named image, descriptors, geometry,
and reference. Record failures, admission limitations, and untested
cells explicitly in the management handoff.

## A12 concurrent Qwen4 witness

The image, prompts and guards remain pinned for the matched M2164/M2292
panel. The [layer-two GDN live result](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-joint.json)
restored every observed GDN stage through the attention output.
The [layer-two MLP intervention](../../benchmarks/results/20261208-ie-026/a12-layer2-mlp-hc-joint.json)
then restored the MoE inputs. Router and shared-down still differ on
identical focal inputs. This panel leaves focal logprob parity and
broader scheduler geometry qualification open, even though greedy
tokens and the peer wire agree.

The [exact HC-up family screen](../../benchmarks/results/20261208-ie-026/a12-hcup-certified-family-screen.json)
qualifies the operator evidence on three current checkpoint sites
through stock replay, independent sampled rounding, batch geometry
and row reversal. The matched isolated timing is in R-P62. The
installed batch-invariant alternative failed the direct-rounding
check. Neither receipt qualifies grouped serving admission.
The cross-generation gates above remain independent of the A12
observations.

The [joint layer-two MoE readback](../../benchmarks/results/20261208-ie-026/a12-layer2-moe-joint.json)
restored the focal MLP output in both observed mixed repeats. The first
remaining difference in the local layer-three attention trace was the
HyperConnection up projection. Its [full-history exact reference](../../benchmarks/results/20261208-ie-026/a12-layer3-hc-full-reference.json)
canonicalized 1,085 disputed words per rank across M2164 and M2292.
[Live substitution](../../benchmarks/results/20261208-ie-026/a12-layer3-hc-joint.json)
then made the layer-three attention input exact. Attention output still
differed, and the [QSA trace](../../benchmarks/results/20261208-ie-026/a12-layer3-qsa-boundary.json)
localized the first internal difference to raw QKV under matching
probe-on and probe-off model boundaries.

[Rank-local native replay](../../benchmarks/results/20261208-ie-026/a12-layer3-qkv-native-replay.json)
reproduced both packed QKV outputs in the first 64 focal rows. The
independent integer reference found 43 disputed words on rank 0 and 41
on rank 1. Seven disputed words matched neither stock placement. The
reference applies to the measured coordinates and geometries. Grouped
serving admission and downstream score parity remain open. The
[installed certified tile screen](../../benchmarks/results/20261208-ie-026/a12-layer3-qkv-certified-screen.json)
matched the first 64 rows byte-for-byte across placements and against
the independent exact route on both ranks. Full packed execution was
timed in isolation, with warmed samples of 2.42–2.81 ms and 32.64 MiB of
prepared workspace per rank. The screen did not include matched stock
timing or full-span exact comparison.

The [full-span packed screen](../../benchmarks/results/20261208-ie-026/a12-layer3-qkv-full-certified.json)
later reproduced all stock history hashes and checked all 2,164 focal
rows in both placements and on both ranks against the independent exact
route. Every focal output word agreed across placements. Warm isolated
certified projection took 2.45–2.71 ms versus 0.371–0.405 ms for matched
stock. This comparison includes tile launches and output copies and
excludes the one-time packed-input preparation. The certified operator
is a viable numerical reference for this witness, with a substantial
isolated cost. Downstream parity and serving performance require live
qualification.

The [live QKV intervention](../../benchmarks/results/20261208-ie-026/a12-layer3-qkv-live.json)
made every measured layer-three attention stage exact downstream of
the projection. The sampled decoder comparison initially pointed to
layer-four attention output. The [full GDN history](../../benchmarks/results/20261208-ie-026/a12-layer4-gdn-boundary.json)
showed that layer four already received different inputs across all 34
history blocks. The [inter-layer trace](../../benchmarks/results/20261208-ie-026/a12-layer3-4-handoff.json)
placed the earliest full-history difference at the layer-three MLP
HyperConnection up projection with exact upstream operands. Sparse
row parity is insufficient for assigning an independent operation
failure when downstream operators consume the complete history.

The [MLP HyperConnection replay](../../benchmarks/results/20261208-ie-026/a12-layer3-mlp-full-reference.json)
verified 1,096 disputed words on each rank and sealed one reference
for both packed layouts. The [live MLP substitution](../../benchmarks/results/20261208-ie-026/a12-layer3-mlp-joint.json)
restored the MoE input. Router, shared-down and scalar shared-gate
differences remained. These operations must be replayed independently
against their own authenticated operands before combining any repairs.
Across the two matched mixed runs, peer outputs and focal greedy tokens,
text and finish reason matched. All 32 selected focal logprobs still
differed. The third submitted pair did not form a matched mixed batch.

The [three layer-three MoE projection replays](../../benchmarks/results/20261208-ie-026/a12-layer3-moe-exact-reference.json)
reproduced the stock traces. They established canonical output for 28
router words on each rank, 484 and 521 rank-local shared-down words,
and one scalar shared-gate word per rank. The grouped scalar result
already matched the oracle and passed a digest-bound no-op.
The [joint live readback](../../benchmarks/results/20261208-ie-026/a12-layer3-moe-joint.json)
aligned the shared-expert, routed-expert and final MoE outputs. This
made the layer-four combine input and post-SiLU activation exact. The
next operation to differ is layer-four attention HC up, with all 34
history blocks affected. This is another witness for the same HC-up
operation family. The live test still had 30 differing focal selected
scores and two accepted mixed repeats out of three submissions.

A shared HC-up diagnostic can test further sites without deriving a
per-site word substitution in advance. Reuse the screened K16/N64
partitioned exact operator behind one opt-in hook at the shared combine
projection. Bind the manifest to the checkpoint weight, site, rank and
observed focal packing. Require byte-identical focal-only and full-pack
outputs, including padded tails, before using the focal-only route.
Keep frozen peer, no-op and wrong-history controls. A passing isolated
operator screen establishes numerical evidence and cost for the named
descriptor. Graph execution, grouped admission and model-wide scores
require their own evidence. The current packaged certified-prefill
callback has separate admission and operator contracts.

The [layer-four HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer4-hc-full-reference.json)
resolved 1,258 disputed words per rank. Its [live readback](../../benchmarks/results/20261208-ie-026/a12-layer4-hc-joint.json)
made the full GDN input exact over three observed mixed repeats. QKVZ
differed in all 34 history blocks with exact input and B/A projections.
The [native and certified screen](../../benchmarks/results/20261208-ie-026/a12-layer4-qkvz-certified.json)
reproduced 2,777 and 2,318 rank-local stock discrepancies and matched
the canonical focal output across both layouts. All 377 independently
checked words agreed with the reference. The packed operator screen
used 512-row tiles and precomputed 164,606,412 bytes of workspace per
rank. The live focal plan uses its own stricter workspace bound.

The [sealed live QKVZ readback](../../benchmarks/results/20261208-ie-026/a12-layer4-qkvz-joint.json)
made the measured convolution, recurrent core, gate, normalization and
attention output exact on both ranks. The next full-history difference
is layer-four MLP input across 28 blocks. The two matched mixed
responses preserved exact peers and focal generation, with all 32
selected focal scores differing. The third pair ran separately.

The [layer-four MLP HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer4-mlp-hc-full-reference.json)
reproduced the stock output on all six captures per rank. With identical
focal post-SiLU input and checkpoint weights, both M2292 repeats differed
from M2164 at 1,255 BF16 coordinates across 34 history blocks per rank.
67 differences were in the first 128 focal rows. The full-span reference
plan gives the same expected focal output digest for both geometries and
ranks. One submitted pair scheduled separately, so this result covers two
matched mixed waves.

The [live layer-four MLP readback](../../benchmarks/results/20261208-ie-026/a12-layer4-mlp-hc-joint.json)
verified the sealed word substitutions on both ranks. In two matched
M2292 waves all focal blocks agreed through the combine output and the
model's MLP input. The MLP output differed in 33 of 34 history blocks
in each wave on each rank. All 32 selected focal logprobs still differed
(maximum absolute delta 0.0015423343), with exact greedy tokens, text,
finish and frozen peer results. One other submission executed at M2168
and falls outside the admitted correction. The next independent check is
the routed and shared MoE split on the same MLP input. The readback
measures correctness only.

## Qwen3.8 full-attention discriminator

The marked position-14 family replay authenticated the focal token, two
observed history rows, recurrent entry, and the GDN operand checks on
both ranks. After the intervention, decoder layers 0–2 matched MTP,
and layer 3 was the first unequal decoder output. Full logits still
differed. This locates the next boundary for the same witness.

Reuse the existing native decoder observer for layer-3 attention.
Require exact attention entry and authenticated KV positions and
history before comparing projections or attention outputs. Compare
Q/K/V, then attention core and output projection in execution order.
Retain the unchanged stock and exact unmarked-wire controls. A KV
history mismatch calls for tracing cache construction before testing
a projection candidate. A same-input local mismatch warrants isolated
operation replay across measured geometries before another serving
intervention. Confirm any resulting hypothesis with an independent
held-out witness before promoting a shared numerical policy.

The [logical FP8 K/V receipt](../../benchmarks/results/20261208-ie-026/qwen38-mtp-layer3-logical-kv.json)
checks all 15 consumed cache positions and both scales per rank. They
are exact in the two arms, as are the focal Q/K/V input and frozen
response controls. The core mismatch persists. The measured worker
geometry is one query row for target-only and four for MTP. The pinned
source routes query lengths above one through prefix attention and
filters them out of paged decode. Prefix attention with explicit K/V
reads the current chunk directly, while paged decode uses cache bytes.
Matching stored bytes therefore leaves both current-chunk precision
and kernel arithmetic as candidates. Isolate the cache-backed prefix
variant with the same query, cache and masking before assigning cause.
The [prefix shadow receipt](../../benchmarks/results/20261208-ie-026/qwen38-mtp-layer3-prefix-shadow.json)
reproduced stock explicit-K/V MTP exactly. Cache-backed prefix changed
1,838 and 2,226 output words on ranks 0 and 1 but still differed
from target-only. The [single-row paged replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-layer3-paged-shadow.json)
used the same MTP focal query and logical FP8 cache and exactly
reproduced target-only on both ranks. Against independent FP64
attention over the decoded FP8 cache, paged and cache-backed prefix
both had relative L2 error around 0.17–0.18%, while explicit-K/V MTP
had 1.08–2.13%. The FP64 reference represents the cache-backed
contract, so these values quantify deviation from that contract.
They do not compare two independent high-precision references for
the explicit and cached inputs. Both runs restored the original
endpoint. Device kernel tracing, performance cost, held-outs, and
downstream substitution effects remain open.

## Packaged Qwen4 review boundaries

| Profile or comparison | Evidence and review interpretation |
| --- | --- |
| TP2 PIECEWISE, certified prefill | The installed first-prefill hooks reproduced their previously mounted responses on three controlled shapes, with exact output checks and receipts from both ranks. This supports descriptor-scoped research use. |
| TP2 eager, certified prefill and canonical QSA | The short paired natural panel repeated within each arm. Cross-arm greedy and sampled differences remain measured. The panel supports neither behavioral equivalence nor a speed claim. |
| TP1 eager and stock one-row FULL decode with checked certified prefill | The [matched TP1 panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-full.json) authenticated both unsharded projections and verified both output tiles per site against the independent exact route. All four responses matched the same arithmetic arm under eager. Native telemetry verified 28 one-row FULL iterations. This is short isolated greedy parity, with no raw-logit or sampling claim. |
| TP1 eager, stock | Short natural and sampled repeats passed. The TP2 manifest was inactive, so this is stock portability only. |
| TP2 eager, stock device prefix | Three 8,715-token prompts reproduced continuation IDs, text and stop behavior after a 4,352-token hit. Certified and canonical routes were inactive. |
| Stock FULL decode and peer placement | [One-row telemetry](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-full-telemetry.json) attests eager parity. [Fixed two-row scheduling](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-fixed-peers.json) passes repeated and cross-mode wire checks but does not restore isolated scores. [Variable admission](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-peers.json) fails greedy repeatability in both modes. Review stock graph deployment separately from the opt-in numerical backend. |
| TP2 FULL decode following certified prefill | [Installed derivative holdouts](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-holdouts.json) matched all 16 corresponding eager responses, including recorded score fields. Both ranks recorded 32 certification events. Runtime telemetry observed 16 eager prefill iterations and 58 unpadded single-row FULL decode iterations. Fixed answer checks scored 3/4 certified and 2/4 stock in both graph modes. The requests were isolated and target-only. |
| Marked speculative verification | The installed certified scope rejects grouped nonzero-position batches. The natural and objective answer panels used target-only execution. Native MTP or DFlash verification with the certified markers requires a new explicit ownership/geometry contract and separate paired verifier evidence. |
| TP2 cross-mode logits | Controlled first logits matched within each arithmetic arm. Decode-side inputs and some logits drifted. Token agreement on individual prompts is insufficient for graph parity. |
| Active peers, grouped FULL verification, and certified cache hits | Certified prefill is exclusive and limited to contiguous, unpadded positions starting at zero. The separate opt-in FULL bypass covers only a single unpadded nonzero-position decode row using stock arithmetic. Active peers, grouped FULL verification and cached suffixes still require separate contract evidence. Host and NVMe restoration remain in paused Phase II. |

For the next live packaged comparison, keep the installed image and
arithmetic flags pinned. Prefer a paired stock/certified test that
demonstrates actual descriptor admission in the chosen scheduling
geometry. Report admission failure or fallback as a separate result.
Compare against the same-arithmetic uninstrumented receipt before
attributing output or latency differences to the candidate.

## Qwen3.8 focal attention causality

The [paged-row substitution](../../benchmarks/results/20261208-ie-026/qwen38-mtp-layer3-paged-substitution.json)
verified the original attention operands, cache history and paged
output on both ranks before replacing the single focal row in stock
MTP. The unmarked MTP wire remained exact. Original stock MTP had
47 of 48 token IDs in agreement with the archived original target-only
response. The intervention had 48 of 48. The 38-of-48 count in the
earlier family receipt compares that distinct GDN-only intervention
against the original MTP arm and cannot be used as this baseline.

Before the attention intervention the first unmatched decoder layer
against the GDN-adjusted target-only trace was 3. With the substituted
row it moved to 7 on both ranks. Full logits, hidden state and reported
scores remain different, so this measures causality for one request
and leaves the family and serving gates open. Use the full-attention
layer inventory to check whether the residual repeats the same
geometry dependence before pursuing another layer-specific repair.

## Marked single-row device-cache continuation

The [installed derivative probe](../../benchmarks/results/20261208-ie-026/qwen4-packaged-cached-marker.json)
observed 4,352 device-cached prompt tokens and one remaining prompt
token in each of six eager TP2 continuation requests. For all three
fixtures the marked and unmarked cache-hit responses matched token IDs,
text, finish reason and returned logprobs, with no certified projection
events. Cold and cache-hit responses matched token IDs, text and finish
reason, while logprobs differed in every fixture. This qualifies the
marker bypass at this geometry and preserves the stock cold-versus-hit
discrepancy. The primer took stock arithmetic throughout. Certified
cache population and grouped marked suffix execution remain unqualified.


## Qwen3.8 attention family review stop

The [guarded two-arm replay](../../benchmarks/results/20261208-ie-026/qwen38-attention-family-fidelity-stop.json)
stopped before MTP because the unmarked target-only response failed the
frozen wire comparison. Both ranks retained exact layer-3 focal
records. The new observations at layers 7 and 11 exist only on the
target-only arm. Its decoder history matched the earlier run through
layer 54 and differed at layers 55–63 on both ranks. The seven
supporting mounted runtime files and installed image matched the
previous target-only arm. These facts establish drift across runs and
leave its cause open. They provide no evidence for changing attention
arithmetic at layers 7 or 11.

The guarded runner restored the original experimental service. The
next control uses the original observer, keeps the archived wire
unchanged as the acceptance reference, and captures unmarked response
comparisons before and after the marked request. Report token and
score disagreements independently. Do not interpret a changed
cross-run reference as a successful intervention.

The [original-observer control](../../benchmarks/results/20261208-ie-026/qwen38-original-observer-fidelity.json)
reproduced the original marked wire exactly. Unmarked requests before
and after it both matched the archived stock tokens and score fields.
The marked diagnostic wire retains its historical difference from
stock. This restores the archived comparator for the original observer
under this request order. It does not attribute the failed family
replay to the extra hooks because setup order and cross-process state
also differed. A within-process toggle should distinguish the added
observer from those confounders before another two-arm replay.

The [same-process probe toggle](../../benchmarks/results/20261208-ie-026/qwen38-observer-toggle-fidelity.json)
passed all four marked requests in off/on/on/off order, with actual
admission verified on both ranks. Both unmarked stock controls were
exact. Within each rank, focal state and decoder hashes were invariant
across the four marked requests. The enabled target-only capture also
matched the archived target-only focal state and all decoder
fingerprints, after accounting for distinct observer step indices.
These results qualify the passive observer for this target-only
comparison. The original cross-process drift remains unexplained.

The next experiment loads only the MTP arm. It requires exact frozen
stock before and after the marked request, preserves the prior
focal layer-3 intervention, and compares the passive layers 7 and 11
against the verified target-only capture. Use the original archived
target-only capture for the downstream logits gate and the toggle run
only for the separately authenticated attention observations.

The [MTP-only replay](../../benchmarks/results/20261208-ie-026/qwen38-attention-family-mtp-state-stop.json)
matched both frozen response arms and the complete focal decoder
fingerprints. The stricter attention-family gate rejected the replay
because both ranks differed in the raw pre-update convolution slot and
recurrent slot payloads in columns 1–3. The observer hashes contents
of these slots, so the difference cannot be explained by slot IDs
alone.

The pinned Python binding observes the whole convolution slot before
the update. Its separate logical operand observer computes the
consumed window using the accepted-token offset, and those operand
fingerprints stayed exact. The captured accepted-token count was one.
The historical GDN state locator selects recurrent entry at
`accepted - 1`, and recurrent column zero also stayed exact. Before
using this distinction to interpret the operation-family witness,
verify the native R4D state-read and state-write schedule, including
read-before-write ordering and slot ownership. Keep raw-state drift as
a separate observed result. Equal decoder outputs do not certify
unconsumed state or its later reuse.

The source audit fetched libr4d revision
`e8de4bc1f3dbd608dcb8d3ffceb6b48acdf83bb7` by exact Git object.
In `r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`
(blob `2a2abacb37b7e4de43d44cc5188eb4b816b0ef30`), the kernel loads
only the recurrent input at `sidx[accepted - 1]` before writing each
computed step to its scheduled output slot. The convolution kernel in
`r4d_gdn_conv_w4_h128_bf16.hip`
(blob `a624b43b291de3dcf10de15cb805e7e931fc079a`) loads three history
columns beginning at `accepted - 1` before rewriting the slot.
At accepted count one this selects recurrent row zero and convolution
columns zero through two. The archived and fresh operand witnesses
match for the observed consumed state.

The stopped diagnostic container retained the `r4d.so` binary with
SHA-256 `b83307c803fb628c715d0031ec512efb5e638a798c7a669f87cf657e9e44696d`.
The retained image does not expose the checked-out R4D source or a
source revision label. The binary digest identifies the captured
runtime artifact and does not prove its build lineage. The live
full-state gate and the separate later-reuse question remain open.

The [v0.28 clean-source handoff](../V028_UPGRADE.md#reproducibility)
records the retained diagnostic image digest and the same libr4d
revision. It also records a byte-identical R4D library in the preceding
v0.28 benchmark image. This supplies archived build provenance
alongside the stopped-container binary digest. No independent
bit-for-bit rebuild was performed.

The [post-reboot recovery](../../benchmarks/results/20261208-ie-026/ai-deploy-post-reboot-recovery.json)
restored the original experimental Qwen4 image and passed health,
inference and streaming on both physical R9700s. The previous boot's
logs put the AMDGPU reset after the diagnostic container exited and
after the original Qwen4 engine began initialization. This orders the
events without identifying a faulting kernel. The lease was released.

The [two-step state audit](../../benchmarks/results/20261208-ie-026/qwen38-mtp-state-progression.json)
reports the exact recurrent entry, logical convolution operands, and
whole physical slots separately. At position 14 the whole-slot
discrepancy remains. At position 26, the next retained verifier
observation, the entire captured convolution slot and all four
recurrent slots were exact on both ranks. This demonstrates later
agreement at one sampled step. The intermediate reuse history was
not captured, and the strict position-14 gate was not changed.

## Flash-Next prefill observer budget

The [legacy CPU prefill control](../../benchmarks/results/20261208-ie-026/flash-next-archived-legacy-prefill-stop.json)
matched all three untagged archived wires. At tagged step zero, rank
zero returned 298,273 CPU operator events, exceeding the 16,384-event
bound and failing the tagged request before a paired trace was sealed.
This identifies an instrumentation limit on the known archived input.
It supplies no evidence about a device kernel or the fresh fault.

The pinned V2 worker already branches explicitly between
`run_fullgraph`, `run_pw_graph`, and direct `model(**model_inputs)`.
A fixed-size phase receipt at this boundary can report which path the
tagged request entered, with the exact unpadded shape and graph mode.
It should preserve the paired wire gate and leave device-kernel
attribution separate. Whole-prefill operator collection is unsuitable
at the existing event bound. Preserve the validated legacy CPU
first-decode trace for that narrower use.

The [bounded prefill path receipt](../../benchmarks/results/20261208-ie-026/flash-next-archived-prefill-path.json)
passed. Both ranks recorded V2 host forward entry and return in eager
mode at 65 unpadded rows with no microbatching. The three unmarked
wires and tagged wire remained exact. The original Qwen4 experimental
image passed recovery and streaming, and the lease was free. This
establishes selective host instrumentation on one archived prefill
geometry. It does not identify the device kernel or authorize a blind
repeat of the fresh fault. Keep those review gates separate.

## Exact eager-to-FULL raw-score parity at isolated TP2

The [pre-sampler panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-logits.json)
compared 20- and 21-token prompts with eight output positions per
arithmetic arm. All 32 within-contract eager/FULL positions matched
the full rank-zero pre-sampler vocab vector, both TP ranks' head
inputs and emitted token IDs. Probe-off and probe-on response bytes
were exact. Native telemetry observed four eager prefills and 28
unpadded one-row FULL decode iterations. The serving smoke and answer
holdouts remain separate measurements.

Stock and certified FULL agreed on all 16 emitted tokens in the
matched-history panel. Their raw logits differed at all 16 positions.
That preserves the distinction between graph-mode equivalence within
one arithmetic contract and the numerical change introduced by
certification. Earlier PIECEWISE comparisons used another prefill
execution geometry and retain their reported differences.

The FULL lane used the installed derivative with a pinned private
diagnostic overlay for the pre-sampler capture. The eager lane used
its recorded archived image. Reproduce the overlay with the
[staging utility](../../benchmarks/results/20261208-ie-026/stage_qwen4_full_logit_probe.py)
and require the [guarded assessor](../../benchmarks/results/20261208-ie-026/assess_qwen4_prefill_logit_probe.py)
with `--full-decode`. Private tensor bytes remain in the original
ai-deploy evidence directory.

### TP1 candidate geometry

The [checkpoint-header audit](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-checkpoint-geometry.json)
found unsplit BF16 output widths of 9,216 for main QKV and 12,288 for
GDN QKVZ, both with K=2,048. Both exceed the prepared certificate's
6,144-column limit. The CPU descriptor accepts two output-axis tiles
of 4,608 or 6,144 columns, respectively. Output-axis tiling can retain
the complete reduction for each output, provided the loaded TP1
layout and weights are authenticated and the output is reassembled
in the exact runtime order. This is a candidate geometry, with no
TP1 runtime, graph, exact-oracle, sparse-capacity or memory result yet.

The [TP1 packed manifest and build receipt](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-build-and-weights.json)
recovers all four known TP2 weight hashes before deriving the two
unsplit TP1 hashes. The [TP1 eager receipt](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-live-exact.json)
then verifies both loaded TP1 projection weights and the independent
exact oracle over both tiles at 49 and 58 rows. One of two greedy
responses differed across stock and certified arithmetic. The
device-wide post-panel snapshot was 23,689 MB, with no peak
measurement. The original endpoint passed recovery and the lease
was released. Keep graph replay, quality, and sustained serving cost
separate from this operation-level exactness result.

The [TP1 objective-answer panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-answer-holdouts.json)
returned exact repeat wires in every arm. Stock scored three of four
distinct cases and certified scored two of four. The C# null-coalescing
case changed from exact to non-exact under certification. In the
qualified TP2 holdout panel the same case changed in the reverse
direction. Both modes missed the same checked-conversion case on both
TP sizes. The TP1 runtime receipts verify 32 installed projection
events, 16 eager prefills and 58 one-row FULL decode iterations.
This identifies a task-level difference under the two arithmetic
contracts and measured TP profiles. It does not isolate a TP-specific
operation or establish a population-level quality difference.

The paired first-score investigation reproduced all 16 frozen FULL
responses per profile and returned exact repeated pre-sampler vectors
within each arithmetic arm. At position 36, the [TP1 capture](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-coalesce-first-score.json)
moved the leading token from 220 to 198, while the [TP2 capture](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp2-coalesce-first-score.json)
moved it from 198 to 220. On both profiles the 220 lead was 0.125 and
the 198 lead was 1.125. The within-profile maximum absolute differences
across 248,320 finite TP2 scores and the corresponding TP1 scores
were 2.9501953125 and 2.1875 respectively. Both captures independently
show differences at the language-model head input. The checkpoint was
shared, but the packaged profiles and execution geometry differed, so
these observations cannot identify TP count as the cause. Neither
the fixed case nor its first-token ordering establishes overall quality.

The [Qwen3.8 verifier window audit](../../benchmarks/results/20261208-ie-026/qwen38-mtp-state-window.json)
compares the entire retained scheduled verifier trace against the
same frozen MTP intervention. All 18 records per rank match exactly,
including the hidden and full-logit fingerprints at intermediate
steps 2 and 3 between state observations at steps 1 and 4. The
observed slot differences did not change verifier outputs between
these two MTP captures. This comparison still leaves the exact
target-only versus MTP logit discrepancy and the unobserved
intermediate state payloads open. The strict full-state check remains
in force.

The [expanded Qwen3.8 MTP capture](../../benchmarks/results/20261208-ie-026/qwen38-mtp-intermediate-state.json)
preserved the frozen marked and unmarked responses, both original
state checkpoints, and all 18 verifier records per rank. Both ranks
observed three accepted tokens at step 2 (position 18) and four at
step 3 (position 22). The pinned source maps these counts to recurrent
slot offsets and convolution history start columns two and three.
The extra state payloads belong to the original intervention arm.
Direct comparison to the separate attention-family observer requires
that arm's own expanded capture and the same frozen controls.

The [matched intermediate comparison](../../benchmarks/results/20261208-ie-026/qwen38-mtp-intermediate-paired.json)
authenticated each expanded arm against its own frozen responses,
state checkpoints, and all 18 verifier records per rank. Both arms
then agreed at the two previously unobserved steps. The consumed
recurrent entries, logical convolution inputs, all four backing
recurrent slots, and whole convolution backing slot matched on both
ranks at positions 18 and 22. The whole-slot mismatch at position 14
is still present in the frozen references, but it was absent by the
next observed verifier step in this case. The sequence leaves no
observed verifier-output effect attributable to that slot discrepancy.
It neither relaxes the strict state gate nor clears target-only
versus MTP parity. For that separate failure, the next discriminator
is a read-only layer-7 cache and kernel comparison with matched
inputs, using the established layer-3 shadow replay as the template.

The [layer-7 logical-cache comparison](../../benchmarks/results/20261208-ie-026/qwen38-layer7-logical-kv.json)
preserved the frozen target-only and MTP responses and their decoder
and state evidence. Both ranks have identical QKV and attention-core
input fingerprints for position 14 and identical FP8 key/value bytes
and scales across all 15 causal cache entries. Target-only dispatched
one query row over sequence length 15, while MTP dispatched four
rows over sequence length 18, with the focal row at index zero.
The core outputs differ before the output projection. This reproduces
the layer-3 signature at a second full-attention layer and rules out
different stored causal K/V bytes as the source of the measured
layer-7 difference. Actual device dispatch and the precision of
the effective attention operands were not directly observed here.
Test an unmodified-output shadow replay at layer 7 before proposing a
shared intervention. Keep the existing layer-3 substitution and verify
that all prior witnesses still match.

The [layer-7 read-only replay](../../benchmarks/results/20261208-ie-026/qwen38-layer7-prefix-shadow.json)
reproduced the full stock MTP attention output using explicit K/V.
Replaying the prefix with cache-backed K/V changed 2,436 and 1,742
words in the focal row on ranks 0 and 1, but remained different from
target-only. The one-row paged replay matched target-only exactly
on both ranks. Against independent FP64 attention over the decoded
cache, relative L2 error was 1.7173% / 1.4098% for stock MTP,
0.1711% / 0.1662% for cache-backed prefix, and 0.1746% / 0.1680%
for paged replay. The FP64 comparison is to the cache-backed
contract, so the larger explicit-path error does not establish
its accuracy against a separate explicit-input reference.
The read-only probe preserved both frozen wire arms and all prior
captures. This is evidence of the same family at two layers.
A guarded combined intervention should verify downstream logits and
locate any remaining family sites before a shared dispatch change.

The [guarded two-layer intervention](../../benchmarks/results/20261208-ie-026/qwen38-mtp-combined-attention-layer3-layer7.json)
replaced only the sealed focal row at layers 3 and 7. Both ranks
exactly matched the target-only decoder through layer 10. The first
unequal layer advanced from 7 to 11. Focal top-token IDs matched
target-only, while the hidden state, full logits and top scores still
differed. The 48-token response matched 38 target-only tokens
(47 in the prior one-layer intervention), with the first differing
token at output index 13. The unmarked MTP control remained exact.
This is causal evidence for the local layer-7 result and a negative
full-serving result. Do not add another isolated serving fix.
A shared descriptor-scoped attention investigation should compare
multiple full-attention layers and held-out histories in one pass,
preserving distinct reference and efficiency gates.

The pinned v0.28 diagnostic image's installed ROCm path supplies a
shared explanation to test. The attn backend passes the live K/V
operands and cache to `chunked_prefill_paged_decode`. At
`max_query_len > 1`, the wrapper calls `context_attention_fwd`
with the explicit operands and skips decode for these grouped rows.
One-row decode uses the paged cache path. The installed source for
the Triton fallback assigns one program group per logical sequence
and reads its query bounds, cache block table and causal length.
The matching source hashes are
`1b6ee62a95c94542c345cdc676bec6e8a653bf703f2fbce96af7bf2319d08ce7`
for `backends/rocm_attn.py` and
`973db848a790b2e8d99e728b2fc4f44b501bbe58c62747244ddff04cfcf11a85`
for `ops/chunked_prefill_paged_decode.py`, extracted read-only
from the retained container of image
`sha256:d948325639106aeee3d6b56860d1a4b3c89ae921e27877aa64caba53748df2cf`.

The experimental read-only shadow groups the four verifier queries
as four logical one-row sequences with lengths 15–18, using the
same physical FP8 pages. It compares a batched paged call against four
independent one-row calls at both already observed layers. This
tests whether a shared operation can preserve the one-row numerical
contract without per-token serving launches. No candidate output
replaces the original in this comparison. Device timing, higher
concurrency, other descriptors and held-out histories need separate
qualification.

The [batched paged shadow receipt](../../benchmarks/results/20261208-ie-026/qwen38-batched-paged-shadow.json)
matched all 16 rank/layer/query comparisons byte-for-byte. The single
paged call per layer matched four isolated paged calls on both ranks
at layers 3 and 7. Each query attended only its causal prefix of the
same cache, using lengths 15 through 18. Focal rows also matched the
previous target-only-equivalent paged replay, and the frozen wire,
decoder, state and shadow evidence all passed. This supports testing
one shared verifier descriptor instead of further layer-specific
substitutions. It measures neither kernel latency nor serving speed,
and it leaves varied histories, cache layouts, concurrency and
end-to-end verifier correctness open.

### Qwen3.8 all-layer checkpoint disposition

The retained all-layer TP2 run `ie026-qwen38-batched-verifier-BHAIN6dp`
ended at the recorded operator pause with exit 143. Its MTP capture
directory contains no events. The original endpoint passed streaming
restoration (four chunks and one finish). No result for the all-layer
intervention can be inferred from that run. Its image was
`sha256:d948325639106aeee3d6b56860d1a4b3c89ae921e27877aa64caba53748df2cf`;
the generated probe SHA-256 was
`0e2f1a51bf86ccd604c59a7b8a0b80331d6efa913bb60b0d505c93b6d6b91a8d`.
The earlier read-only two-layer shadow remains the hardware reference.
When scheduling the next cross-generation window, preserve these
frozen controls and verify fresh marked-step admission before drawing
conclusions about later layers.

### Separate workstation operator screens

The owner authorized both workstation R9700s during the A12 research
window. GPU 0 (PCI `0000:03:00.0`) shares VRAM with the desktop and
is assigned to the isolated K256/N8192 HC-up screen. Matrix Hail Mary
owns GPU 1 (PCI `0000:18:00.0`) for the complementary K256/N2048
TP-shard shared-down screen. Both use checkpoint weights and synthetic
activations. Record the physical device, candidate revision, independent
dense CPU reference, held-out inputs and warmed stock timings for each.
These independent TP1 operator runs can overlap the ai-deploy TP2
serving test. Qualification of a rank-local operation does not establish
collective, scheduler or serving parity. Check current ownership and
desktop memory pressure before reusing these assignments.

### First live use of the independently certified dense HC-up output

The [paired run](../../benchmarks/results/20261208-ie-026/a12-layer2-attention-dense-live.json)
used the same seven preceding corrections in both arms. In the two
M2292 repeats, all 34 focal history blocks at layer-two attention input
matched the corresponding candidate solo run on both ranks. The no-op
had 32 differing input blocks. All 34 attention output blocks still
differed in both arms. The candidate preserved the peer and the focal
greedy tokens, text and finish reason. The observed M2168 bypass
preserved the full stock response and downstream history.

Both arms had 31 of 32 unequal selected focal log probabilities versus
their own solo runs. The maximum absolute difference grew from
0.000460 to 0.001076. The dense operator therefore resolves the
authenticated projection discrepancy while leaving the end-to-end
score gate open. Further experiments must authenticate downstream
operands on this changed trajectory.

The independent [Matrix Hail Mary shared-down screen](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/f23e687b5f20b5f4fd46c0452148e3e938a76eb0/benchmarks/results/20261211-ie026-shared-down)
qualified five exact implementations on synthetic activations and the
two actual K256 checkpoint shards. The fastest exact K64 candidate
took 0.364–0.384 ms versus 0.037–0.044 ms for stock. Exact focal
relocation and graph replay passed. Authentic layer-four operands
and integrated serving cost remain separate gates.

### Layer-four router arithmetic on workstation GPU 1

Across rank-local checkpoint slices and synthetic activations at M2164 and held-out M2292, five implementations each matched all 1,140,736 CPU-certified BF16 words, including focal-row relocation and graph replay. Stock differed from the reference in 120 and 150 words respectively. The shared synthetic prefix stayed invariant across shapes. Staged K128 took 0.159–0.172 ms versus paired stock at 0.031–0.045 ms. Sparse repair took 0.180 ms on the held-out shape versus 0.163–0.172 ms for its control. These isolated timings cover dense router scores. Native top-eight selection, normalized weights, and end-to-end serving require separate evidence. [Matrix Hail Mary implementation and receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/2346f646612ff4124f2506852736597dd201730d/benchmarks/results/20261211-ie026-router)

### Layer-four routing weights consumed by the native MoE

Capture `ie026-a12-layer4-routing-live-8DMnvNWO` matched all 280 recorded decoder boundaries and response bytes on both TP ranks for waves 0, 1, 2, 4 and 5. Wave 3 used different packing and was excluded from the historical comparison. The ordered eight expert IDs matched across the 2,164 focal rows. Of fifteen disputed router-logit coordinates, only (row 842, expert 165) and (row 1594, expert 228) referred to selected experts. Both were selected in both geometries, and those two rows had differences in the BF16 weights indexed by expert. This establishes a difference in the native MoE inputs on the frozen workload. Testing selector invariance itself requires identical router logits. The capture exited zero and saved a restored streaming response before the separate selector replay.

The independent native selector replay (scratch suffix `IpehpaGQ`) reproduced the live consumed stock routes on both TP ranks. Identical certified focal scores produced identical ordered IDs and BF16 weights between M2164 and M2292. Each stock arm disagreed with its canonical arm on both ordered IDs and weights somewhere in the complete focal span. Peer scores, IDs and weights stayed exact within each arm. A changed ordered-ID digest alone cannot distinguish reordering from changed expert membership. Downstream effects require serving evidence. Raw result SHA-256 `7814e39d208f1ced7e1ef9c7ae6ee07a1812b08a71c66c6084db9ca66f421966`; route custody SHA-256 `61cf68bef7534321dead60fb87315b7ea7c93fa3db0e1b0b3dda2d07c00c8ecf`.

### Admission evidence for the next Qwen3.8 all-layer window

The staged [all-layer verifier](../../benchmarks/results/20261208-ie-026/stage_qwen38_attention_trace.py) intervenes at position 14. Its outer gate requires positions exactly `[14]`, index `[0]`, 64 decoder modules and TP2. At attention entry the existing hook requires query starts `[0,4]`, sequence length 18, four BF16 query and output rows, causal ROCm attention, and a single block-table row. Verify these on both ranks with the frozen fixture before interpreting layer outputs. Preserve the separate unmarked stock control. The [earlier layer-3/layer-7 result](../../benchmarks/results/20261208-ie-026/qwen38-mtp-combined-attention-layer3-layer7.json) provides the image and fixture digests and records the first later target difference at layer 11. The interrupted all-layer run supplies no evidence of marked-step admission.

### Layer-two GDN packed projection on workstation GPU 1

On both authenticated checkpoint shards, staged K64 and K128 each matched 54,755,328 CPU-certified BF16 words across M2164 and M2292 using synthetic activations. The held-out peer and restored graph checks passed. K64 took 2.919–3.176 ms, K128 3.207–3.440 ms, and stock 0.448–0.481 ms with weight packing excluded. Use K64 as the experimental exact comparator for this geometry. The synthetic prefix remained invariant under stock while stock differed from the exact reference on 3,050–3,180 words per panel. Live operand replay remains necessary. [Implementation, timings and reproduction](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/e68e80912aef62a24e427a43bf7499af72875ad7/benchmarks/results/20261211-ie026-layer2-gdn)

In a follow-up on the same two checkpoint shards, sparse ninth-product K64 reduced graph replay time by 2–4% against both bracketing exact controls in all four rank/shape combinations. Complete eager timings were mixed, control timings drifted, and sparse increased repair work in every cell. Both routes matched 54,755,328 independent BF16 words each. Sparse added 66,464–67,488 bytes of logical metadata. Retain the original certified K64 comparator for the native replay. Revisit sparse for graph execution if an integrated profile identifies this projection as a bottleneck. [Paired controls and reproduction](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/141ddc32/benchmarks/results/20261211-ie026-layer2-gdn-sparse)

A CPU regression now executes the [staged verifier](../../benchmarks/results/20261208-ie-026/stage_qwen38_attention_trace.py)
through its marker, hook registration, attention geometry and cleanup. It
exposed a duplicate-call false pass: the observer stored layer keys as strings
but checked integer membership. The historical code admitted 17 calls (twice
at layer 3, once at each other expected layer) and emitted a 16-key receipt.
The corrected hook rejects the second call. The [PR test](../../tests/test_qwen38_attention_trace_gate.py)
also rejects position/index, model count, TP, sequence, cache-table, dtype,
row count and causal mismatches, and missing layers. It exercises an
unmarked bypass and a valid 16-call marked path. CPU stand-ins exercise
admission and hook cleanup; they supply no ROCm numerical evidence.

For the next hardware window retain the same image, fixture and unmarked stock
control above. Rebuild the probe from the same base: changing only the
duplicate check in the archived generated file gives SHA-256
`cb78abe41165bb2442d598f9d89d726526d26a6569e092f7ffa277a3dcf3689b`.
At position 14 require fresh one-time observations at layers 3, 7, …, 63 on
both TP ranks. Require the exact query/cache gates (including FP8 byte
storage, block size 2048 and causal lengths 15–18). Preserve separate
unmarked wire, per-layer stock/paged words and final hidden/logit/token
evidence, stop on any missing or changed gate, and restore the original
endpoint. The earlier two-layer intervention first diverged at layer 11 and
lost 10/48 target tokens. It does not predict an all-layer serving pass.

### Qwen4 layer-two QKVZ live discriminator preparation

The [temporary hook](../../benchmarks/results/20261208-ie-026/dense_qkvz_substitution.py)
is gated on the authenticated dense-HC trajectory from `MV5BUXLd`. It checks
the complete packed BF16 input and stock output, rank-local weight bytes,
TP2, geometry, focal placement and wave order before computing. The 512-row
staged kernel and tail use the same descriptor and repair capacity as the
offline replay. Candidate focal hashes must match the [full-word CPU
reference](../../benchmarks/results/20261208-ie-026/a12-layer2-qkvz-dense-cpu.json)
before copying. The four-peer M2168 bypass executes neither the candidate nor
a copy. Matched mixed waves retain the 128 stock peer rows. The no-op arm
computes the same candidate and leaves every stock output word intact.

For separate fresh no-op and intervention windows, use the [stager](../../benchmarks/results/20261208-ie-026/stage_dense_qkvz_substitution.py)
with the original `MV5BUXLd/hooks/gdn.py` and mount the helper next to the
existing observer. The staged GDN SHA-256 is
`05bf56ec94902d69b2625f5a2dd8945b3b85cdfbea28fd74c1453ff056e529be`.
Preserve the original observer, replay-verified package pins, same seven
upstream interventions, native first-pair admission and endpoint guards.
Enable the diagnostic after readiness with an expiring
`observations/dense-qkvz-substitution.json` containing `mode` (`noop` or
`apply`), both independent references in rank order under `reference`, and
an integer `expires_unix` within the next 1,500 seconds. Each worker
holds its original arm constant. Require all twelve rank/wave receipts.
Existing raw top-level QKVZ observation is taken **before** substitution.
Use post-copy and peer hashes and downstream recurrence, decoder and wire
evidence for causality. Require frozen six-wire, boundary and schedule
equivalence in the no-op arm before considering an intervention.

The [fresh-window preparer](../../benchmarks/results/20261208-ie-026/prepare_qwen38_all_layer_window.py)
authenticates every archived input and both private wire references, compiles the
corrected source and verifies a fresh manifest. The archived launcher monitored
positions 18 and 22 in addition to the positions in its intermediate generated
file. The actual fixed **container mount** is `target/ie026_native_layers.py`,
SHA-256 `8fbe302d987174eb50190da4b6d2f944f8cd27fec64b4e5c27cf0eca421f0dff`.
The `cb78abe4…` hash above is the intermediate before adding the two observed
positions. CPU dry-run `ie026-qwen38-batched-verifier-uGUkx274` passed both
shell syntax and full-manifest verification. Hardware admission requires
an available ai-deploy lease, idle original endpoint with a healthy probe,
both free R9700 render nodes after original experimental service shutdown,
44 GiB available RAM, the existing watchdog/CPU/memory limits, and automatic
original endpoint health plus streaming restoration. The frozen workload uses
TP2, eager MTP width three, zero general CPU offload, FP8 KV and block size
2048. Collect unmarked before/after and matched 48-token wire plus both ranks'
16-site evidence. The CPU preparation itself did not open a hardware window.

### Qwen3.8 all-layer serving result

The corrected all-layer observer completed the frozen 48-token synthetic
request on both R9700s. At marked position 14 all 16 full-attention sites
ran once per rank. All 64 decoder layer outputs, final hidden state, complete
logits, top IDs and top scores matched the archived target-only execution at
that position. Greedy target-token agreement across the response improved
from 38/48 in the historical two-layer intervention to 48/48. The complete
scored wire still failed exact comparison: sampled-token logprobs and top-five
maps differed at output indices 1–47, including ten changed top-five
token sets. Stock MTP controls before and after the marked request were exact.
This single-fixture observation does not qualify general execution, numerical
parity across output positions, or any production change.

The experiment exited zero, restored original image `d08e2271326f…` with
HTTP 200 and a four-chunk stream with one finish, then released the existing
lease. [Full evidence](../../benchmarks/results/20261208-ie-026/qwen38-mtp-all-layer-paged.json)
and [reproducible assessor](../../benchmarks/results/20261208-ie-026/assess_qwen38_all_layer_window.py).
The next numerical discriminator is the first subsequent scored token on the
identical forced history, including native logits and postprocessing. A
later score difference does not identify its originating operation.

**Marked versus unmarked comparator.** The historical marked target-only wire
`6f28eb7f…` already differed from its unmarked stock wire at scored output
index 1. Against this authenticated **marked** target wire, the new candidate
matches scores exactly at indices 0 and 1, then differs at indices 2–47.
Its 48 IDs match the unmarked target; against the marked target they agree up
to index 38. No sampler change follows from the index-1 discrepancy.

After excluding speculative slots superseded by the next verification step,
the recorded input tokens match across the common native history (positions
13–44). Hidden and logit digests match at positions 13 and 14 and disagree
at every retained position from 15 to 44, beginning with the second row in
the original marked verification step. Neither arm retained layer taps at
position 15. At the next common layer-level witness, position 26, both ranks
have identical embeddings, layer-0 GDN inputs, QKVZ, BA, Z and logical
convolution operands. The split convolution outputs already differ, followed
by GDN core, normalization, output and the first decoder boundary. This
locates a later divergence but does not identify the first differing
operation at position 15.

The smallest follow-up is to extend **read-only** taps and the existing
same-process fidelity control to the second row (position 15). Retain serial
and verified decoder layer 0, GDN operands and split outputs alongside raw
logits and the emitted row on identical forced history. Reuse existing
convolution replay if the same operand boundary is implicated; only extend
to later rows after recovering parity at this first failing one. Preserve
the unmarked wire separately, including exact scores and top membership.
[Retained-row assessor](../../benchmarks/results/20261208-ie-026/assess_qwen38_all_layer_tail.py)
and [per-rank comparison](../../benchmarks/results/20261208-ie-026/qwen38-mtp-all-layer-tail.json).

### Read-only Qwen3.8 second-row discriminator

The [position-15 stager](../../benchmarks/results/20261208-ie-026/stage_qwen38_position15.py)
uses the exact historical control observer from `cxJpOVyR` and the qualified
position-14 candidate from `uGUkx274`. It observes position 15 only for one
marked target row (local index 0) or the second verified row in the exact
four-row packet 14–17 (index 1). Forward interventions still use the
historical position-14 target and layer inventory. On every marked request
the passive record counter resets at its original 14-token prefill; this
retains all four independent request traces under the existing 32-call cap.

The [window preparer](../../benchmarks/results/20261208-ie-026/prepare_qwen38_position15_window.py)
produced two fresh, unstarted ai-deploy bundles, both suffix
`final-XowVlqlt`: `ie026-qwen38-pos15-control-final-XowVlqlt` and
`ie026-qwen38-pos15-mtp-final-XowVlqlt`. Corresponding manifest SHA-256
values are `6d8515617e0dee1f46c451eb341b4dbea76e04c0df11fca7d1a65d7d4550046a` and
`4760405be6c854cdf684f2d1316a2e2518a7fae96feb1cb9dd1e8bb50e6f4668`.
Use only these final bundles after direct lease coordination and fresh
endpoint/queue, render-node, GPU-ownership, image and host-pressure checks.
The original 44 GiB no-additional-swap memory limit, timeouts, watchdog and
restoration remain mandatory for each role. Run target first; reject source,
wire or passive-history drift before the candidate receives a slot.

The [wire gate](../../benchmarks/results/20261208-ie-026/check_qwen38_position15_wire.py)
requires the unmarked stock wire before and after each role and its own
distinct historical marked wire on all four off/on/on/off requests.
The [assessor](../../benchmarks/results/20261208-ie-026/assess_qwen38_position15.py)
requires both ranks' complete native records to match the previous execution
in all four trials. It checks the original covered decoder layers, GDN
operands and position-14 intervention records; repeated enabled probes
must match, and the new row must appear at the expected rank-local step.
The output separates layer-0 GDN differences from later decoder changes.
Neither staging nor CPU tests establish a hardware result.

#### Qwen3.8 position-15 physical custody result

Both `final-XowVlqlt` windows completed and restored the original experimental
endpoint, with a valid streamed completion after each. All six scored wires per
role matched their respective marked and unmarked historical digests. The target
observer passed on both ranks. The MTP gate **rejected** the pair. On both ranks
at native step one, the first marked OFF matched its historical GDN state, but
both ON requests and the final OFF shared a second fingerprint for the six-column
convolution slot and recurrent slots 1–3. The accepted count remained one and
recurrent slot zero matched. All complete native score traces and both off-arm
decoder histories matched. The other eighteen inspected MTP state captures had
only one marked request per process. These data do not distinguish a repeat-order
effect from any observer effect. Position-15 cross-role numerical conclusions
remain inadmissible. The independent follow-up repeats the same request order
with all four marked probes disabled, retaining complete state comparisons.

## Qwen3.8 repeat-only discriminator

In fresh MTP process `1duokZXm`, all four marked requests ran with the
position-15 probe disabled. The two unmarked brackets and all four marked
score wires matched their original references. On both ranks the native
verifier-logit and decoder-layer records matched their archived values on
every request. At step 1 the complete pre-update GDN state matched history
on marked request 1. Requests 2–4 all reproduced the same alternate full
convolution-slot digest and recurrent-slot digests at indices 1–3. The
complete verifier-state dictionary at each request ordinal matched the
same ordinal from the previous off/on/on/off experiment on its rank.
[Strict all-off comparison and ordinal state fingerprints](../../benchmarks/results/20261208-ie-026/qwen38-pos15-all-off-repeat.json).

The recorded accepted count was one. At entry, the recurrent input at
index zero and the marked position-14 logical convolution input matched.
For the pinned width-four convolution the window covers columns 0–2 of
the six stored columns. The storage evidence confines the convolution
difference to columns 3–5 but does not resolve which of them changed.
It does not establish the lifetime or reader set of those columns or the
three other recurrent slots. The first-OFF observation is a usable
historical-state control; the original four-call position-15 comparison
still failed its complete-state gate.

For an independent first-ordinal test, use the exact MTP source, fixture
and settings from the all-off control. In each fresh worker run the same
unmarked prelude, replace only the first marked request with a position-15
probe-on request, then run the same unmarked postlude. Repeat the
first-ON worker independently. Compare the ordinal-1 inherited fields
against both available first-OFF controls and the frozen single-request
archive. Require exact complete pre-update state including physical
scratch, native logits and covered decoder layers, identical score wires,
and agreement of the new position-15 observations across the two fresh
ON workers. Only then compare the new focal row with the previously
validated target-only trace. A difference on either worker rejects the
test. The candidate launch remains separately coordinated.

## Owner pause after native layer-2 routing readback

The last qualified Qwen4 experiment was the [consumed route comparison](../../benchmarks/results/20261208-ie-026/a12-dense-layer2-native-routes.json).
The shared-down no-op and apply bundles (`okppxlix`, `08bo6cww`) were staged
only. Paired outcome grading is unfinished. Neither arm was launched.

The Qwen3.8 first-ON worker A (`first-on-a-KtslkZwK`) stopped during its
unmarked prelude with exit 143 and an empty wire receipt. It supplies no
numerical result. Worker B was never started. The original Qwen4 experimental
endpoint returned HTTP 200 and completed its restoration stream with four
chunks, two content chunks and one finish event. The GPU lease was released.
All follow-up launches were cancelled. Await explicit owner instructions.

## Layer-2 shared-expert projection after resumption

The no-op (`okppxlix`) reproduced six archived responses, 54 observation
streams, 12 consumer receipts and both ranks' native routes. In the apply
arm (`08bo6cww`), the separately certified rank-local down projection made
all focal post-sigmoid-gate bytes equal between solo and mixed execution on
both ranks. The paired grader confirmed peer and held-out custody. All 36
native route receipts and raw matrices were byte-identical between the two
arms, including expert IDs and normalized BF16 weights on both ranks.

For solo wave 0 versus the first 2,292-row mixed wave, the selected log
probabilities still differed at 30 of 32 output positions. Their maximum
absolute difference increased from 0.000769630 to 0.001070239. Generated
token IDs matched. The experiment establishes a causal effect on the local
shared branch. Serving scores still differ, and the combined expert tap
cannot distinguish a routed contribution from subsequent addition or
reduction. Both arms exited cleanly and restored the original endpoint
with a successful streaming response.

## Qwen3.8 first-ordinal position-15 result

[Two fresh MTP workers](../../benchmarks/results/20261208-ie-026/qwen38-pos15-fresh-workers.json)
matched the historical complete pre-update state and response and agreed
with one another. Against the validated marked target, both ranks matched
the position-15 embedding, layer-0 input, QKVZ, BA, Z and logical convolution
operands. The split convolution output was the first observed difference.
The recurrent core and all 64 decoder boundaries differed downstream.

Earlier [one-row arithmetic replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-single-row-r4d.json)
matched the verifier at positions 14 and 26 while preserving serial state
progression. Position 15 needs its own raw, authenticated replay with
M1 and the original M4 packet before extending that arithmetic change.
Preserve the full backing-state gate and the separate unmarked wire.

The [native replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-native-r4d.json)
matched all 10,240 verifier convolution words and preserved the target's
logical cache update. The [live intervention](../../benchmarks/results/20261208-ie-026/qwen38-pos15-target-live.json)
also matched the verifier convolution on both ranks. The next unequal
observation is the recurrent core. The target trace records the slot at
position 15, while the verifier observes the backing slots before the
four-row packet begins at position 14. To compare the position-15 recurrent
operands, establish the verifier state produced by its actual first row
and compare it to the serial state consumed at position 15. Preserve the
packet and slot lineage in any replay. A comparison of packet-entry
digests alone cannot distinguish state divergence from arithmetic.

The [native recurrent packet replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-recurrent-packet-native.json)
reproduced the genuine four-row packet, the first-row prefix, the isolated
second row and the serial output and state. Both ranks had equal effective
entry states. Substituting the verifier entry into serial execution still
left its output and next state unequal. Keep the native serial and verifier
results as separate references when testing the joint convolution and
recurrent arithmetic intervention. The replay exited cleanly and the
original endpoint passed health and streaming checks.

The [joint live test](../../benchmarks/results/20261208-ie-026/qwen38-pos15-joint-live.json)
matched every observed layer-0 GDN stage and the complete decoder layer-0
boundary at position 15 on both ranks. The first unequal decoder output
was layer 1. Qualify the layer-1 inputs and internal boundaries before
reusing the layer-0 intervention there. Preserve the historical stock and
convolution-only controls. This result covers one row on one fixture.

The clean PR profile passed all 43 registered checks at `eea1868e`.
Subsequent GDN changes retain the dedicated conformance mapping and
require another clean run at review head. The cross-generation results
documented above cover Qwen3.8. Flash-Next fresh-run fault attribution
and packaged marked-speculation and cache-producer qualification remain
distinct open review gates.

The position-15 [layer-2 recurrent replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-recurrent-replay.json)
verified the packet, its prefixes and serial behavior on both ranks. Equal
entry states still produced different serial and verifier outputs and next
states. In the [live layer-2 joint test](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-joint-live.json),
the shared compact update matched the verifier output and next state and
retained the earlier wire controls. Both ranks matched through decoder
layer 3. The first unequal layer was 4 and the end-to-end wire differed.
The experimental endpoint passed health and streaming checks and the
lease was released.

All 43 registered source PR checks passed at `7fbe4205` in a clean
CPU-only archive on ai-deploy using the system Python. The environment
with an unrelated installed vLLM cannot substitute for that source-only
check or for qualification in the packaged candidate image.

The [passive layer-4 comparison](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer4-passive.json)
preserved the frozen target and verifier controls. On both ranks, the
normalized input, QKVZ, BA, logical convolution operands and effective
recurrence entry matched. Split convolution was the first unequal stage,
followed by the recurrent core and downstream outputs. This repeats the
layer-0 failure signature at a held-out GDN site, after an intervening
full-attention layer. The next test should exercise the existing guarded
GDN contract across the compatible family with separate controls for
convolution and recurrence. The trace alone cannot authorize that route
on other descriptors or establish serving parity. Both workers exited,
the experimental endpoint passed health and streaming, and the lease
was released. All 43 source PR checks also passed at `6f2c31e8`.

The [layer-4/5 raw companion attempt](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer4-raw-control-stop.json)
stopped on the first unmarked wire control. The capture directory was
empty, and neither the verifier nor offline replay launched. The new
observer reaches a Python layer check and inactive context lookup for
these sites before returning on an unmarked request. Source inspection
found no tensor access or state mutation on that path, so the source of
the wire drift is unresolved. Recheck the exact first request on a fresh
worker with the previously passing source before admitting capture or
interpreting arithmetic. Preserve the original hash throughout. The
experimental endpoint passed health and streaming after the stop and
the lease was released. All 43 source checks and
[CI 19300](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/19300)
passed at `955279d0`.

One-request controls on fresh workers matched the original unmarked hash
`b8e5b0202e2c0e05037885f25a02af4ed76f3b4734dddecb09a8877a8ee4b4e4`
with both the predecessor and the raw-capture source. Both exited zero,
restored the experimental endpoint with a streaming completion, and
released their leases. The initial mismatch remains a failure and its
cause is unresolved. The matched controls permit one fresh attempt at the
full raw capture under the original wire and replay gates.

The [authenticated native replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer4-native-conv-replay.json)
reproduced both captured stock routes before comparing arithmetic.
At layer 4, identical operands differed in 2,637 of 5,120 BF16
words on rank 0 and 2,568 on rank 1. Compact single-row R4D matched
the verifier on every word. At layer 5 the roles already had
different live inputs. Replaying either role's operands independently
through both routes again gave exact compact-to-verifier agreement on
both ranks. This is a second arithmetic witness and gives no live
layer-5 parity claim. The replay manifest hash is
`ca30748e04ddbdf319712cfe85af1af37de62efb6004a03f38faf30518024b5c`.
Both capture workers and offline replay exited zero. The original
experimental endpoint passed health and streaming, and the lease
was released.

The live layer-4 convolution-only arm matched the frozen verifier
convolution split and preserved its request-owned serial cache shift on
both ranks. The two candidate wires repeated exactly and all historical
wires held. The [native recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer4-recurrent-replay.json)
reproduced the verifier packet, its first-row prefix and ordinary serial
recurrence. With convolution aligned, both ranks had equal recurrence
inputs and effective entry state. Substituting the verifier entry into
serial execution still differed in both output and next state. The
result supports a bounded live test of the shared compact verifier
recurrence at layer 4. Whole-model parity remains open. All 43 source
PR checks and [CI 19306](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/19306)
passed at `825cee11`.

The [layer-4 joint live test](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer4-joint-live.json)
matched the frozen verifier output and next state on both ranks and
both repeats. All historical wire controls held. The complete decoder
boundaries matched through layer 4 and first differed at layer 5.
Its live current row, logical convolution history, and weight matched
on both ranks, while the split output differed. That independently
repeats the layer-4 convolution signature under aligned live inputs.
The earlier isolated layer-5 comparison establishes arithmetic parity
for its captured operands. The joint test still leaves full-wire parity
open. The run exited zero, restored health and streaming, and released
its lease. All 43 source PR checks and
[CI 19311](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/19311)
passed at `47b518cf`.

The [adjacent-layer native replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn56-segment-native.json)
used four authenticated packets from a single verifier run covering
layers 5 and 6 on both ranks. Each matched the frozen four-row output,
effective carry and next state, including isolated prefix and focal-row
replay. Compact convolution matched the native verifier at every
site. Both isolated convolution routes preserved the serial shift,
and the layer-5 stock replay matched its prior live witness. The first
offline launcher omitted the retained layer-4 recurrence contract from
its read-only audit mount. A fresh sealed bundle with the required file
passed and restored the endpoint. Run the two sites in one live worker
with independently checked operands and a two-rank admission vote.
Layer 6 returns to stock if either rank differs before intervention.
No live parity claim follows from the offline replay.

The [two-site live segment](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn56-segment-live.json)
admitted layers 5 and 6 on both ranks. Both sites matched the native
verifier output and committed next state under the original repeat and
ownership controls. The entire layer-7 boundary, a full-attention
layer, matched. Both ranks first differed at layer 8, and the complete
wire still differed. The run exited zero, restored health and streaming,
and released the lease. This is one marked prompt-position witness.
Before any broader claim, use one verifier capture for the next
compatible GDN cohort and independently check each site's live operands.

The [six-site native replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-cohort-native.json)
qualified 12 rank/site cells across layers 8–10 and 12–14 from one
frozen verifier run. The compact convolution matched native verifier
output in every cell, while the stock serial output differed in all
12 on those operands. Both compact and serial scratch updates matched
the expected convolution shift. The recurrence packet, prefix, focal
row and state checks passed in every cell. The offline replay exited
zero and restored the original experimental endpoint. The first live
staging attempt stopped before launch because its system Python
lacked the required audit dependency. The guarded retry used the
existing benchmark virtual environment. Live admission and decoder
parity are separate gates.

The [six-site live trial](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-cohort-live.json)
admitted layers 8–10 and 12–14 on both ranks and retained the qualified
layers 5–6. The six new sites matched the verifier output and committed
next state on both repeats. Decoder outputs matched through layer 15,
including full-attention layers 11 and 15. The first unequal layer was
16 on both ranks, and the end-to-end wire still differed. The run
exited zero, restored health and streaming, and released its lease.
The new CPU conformance case rejects a changed pinned config, attention
layers, duplicate or unordered sites, historical sites and an oversized
cohort. All 19 related tests and
[CI 19322](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/19322)
passed at `51965b34`.

The [middle-cohort native replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-middle-native.json)
authenticated 24 rank/site packets across layers 16–18, 20–22, 24–26
and 28–30 from one verifier worker. All 24 matched in compact
convolution, expected cache shift, and the recurrent four-row, prefix
and focal-row controls. Stock serial convolution differed from the
verifier on the same operands in all 24 cells. The replay exited zero
and restored health and streaming. The named twelve-site scope
requires the exact ordered layer list and the pinned model config,
with a 120 MiB aggregate capture bound. The CPU scope regression and
[CI 19326](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/19326)
passed at `fad0a9e5`. Live admission remains a separate gate.

The [middle-cohort live trial](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-middle-live.json)
admitted all 12 new GDN sites on both ranks, with every predecessor
site and stock wire control intact. Both repeats matched verifier
output and committed state at every admitted site. Decoder outputs
matched through layer 31, including full-attention layers 19, 23,
27 and 31. Both ranks first differed at layer 32. The run exited
zero and restored health and streaming before releasing the lease.
The remaining cohort covers only the 24 config-verified GDN sites
between layers 32 and 62. It retains the 240 MiB incremental raw cap
and the first-rejection fence. Full-wire parity remains open.

The committed-row check independently compared the repeated middle
target against the verifier packet at positions 14 and 15. At position
14, token, hidden state, full logits, top IDs and top scores matched
on both ranks. At position 15, token and top IDs matched while hidden
state, full logits and top scores differed. The comparison requires a
following observed scheduler boundary to exclude tentative rows. Use
the same check after the final cohort before interpreting any movement
in the decoder boundary as a change in returned probabilities.

The [final-cohort native replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-final-native.json)
authenticated 48 rank/site packets at the 24 later GDN sites in the
named layers 32–62 scope. The compact convolution matched the
verifier in every cell, and stock serial convolution differed on the
same operands in every cell. Both isolated routes preserved the cache
shift. Native recurrence reproduced the full packet, committed
prefix, focal output and next state for each rank/site. Replay
restored the experimental endpoint and released its GPU lease.
The first live staging invocation stopped before launch when the
unprivileged process could not read private predecessor traces.
The retry uses elevated access for that source preparation and
transfers ownership only of the fresh staged bundle. Live and wire
parity are separate gates.

The [final-cohort live trial](../../benchmarks/results/20261208-ie-026/qwen38-pos15-gdn-final-live.json)
admitted every remaining GDN site on both ranks, preserving the earlier
layers 0, 1, 2 and 4 and all frozen controls. All 64 decoder-layer
outputs matched at position 15. The independently observed commit
boundaries showed exact hidden-state, full-logit and returned top-score
fingerprints at positions 14 and 15. Position 16 became the first
unequal hidden-state, full-logit and top-score boundary on both ranks.
Token histories matched across positions 13–43, the inspected common
committed span. The full request wire still differed. The run exited
zero, restored the original endpoint with health and streaming checks,
and released the GPU lease. This is complete layer parity at one
marked position. Extend observation to position 16 with the existing
correction restricted to positions 14 and 15, and compare logical
predecessor state before selecting another arithmetic intervention.

The [R59 engineering handoff](https://docs.google.com/document/d/1k8svXCV2xjnhKrHseDvBAGAxtsH4ozz3480Sn1L2zAo/edit)
records the final focal result and the remaining position-16 and
cross-generation gates in the shared AI Inference Engineering
workspace.

The [position-16 passive comparison](../../benchmarks/results/20261208-ie-026/qwen38-pos16-layer0-passive.json)
preserved all original wires and transcripts on both ranks. Layer 0
had equal embedding, QKVZ and BA, convolution weight and logical
history/current row, and the actual effective recurrent entry.
The first unequal operation was split convolution. Recurrence output,
following state and the layer-0 boundary differed downstream. The
comparison binds the target's actual read to the preceding committed
position-15 state and binds verifier row 2 to the previously retained
four-row packet. Both workers exited zero, restored the original
endpoint with health and streaming, and released the lease. The next
discriminator is a single compatible-layer capture of position-16
convolution operands with reuse of authentic retained recurrent packets.
All 43 registered source PR checks passed at `2cda2976`.

The [position-16 native family replay](../../benchmarks/results/20261208-ie-026/qwen38-pos16-gdn-family-native.json)
covered all 48 GDN layers on both ranks. Compact convolution matched
the native verifier in all 96 cells and both isolated routes matched
the expected logical cache shift. Stock serial convolution differed
in 2,374–2,804 of 5,120 BF16 words per cell on identical operands.
The layer-zero stock shadow matched the previously observed live
serial output. Replaying packet row 2 and its actual prefix reproduced
the verifier's effective entry, core output, and following recurrent
state in all 96 cells. The packet grade bound older retained native
tensors to the new live convolution operands and owned state
fingerprints. The replay exited zero with the original experimental
endpoint restored. Live correction and full-wire parity remain
separate gates.

The [position-16 live family trial](../../benchmarks/results/20261208-ie-026/qwen38-pos16-gdn-family-live.json)
admitted all 48 GDN sites on both ranks and matched all 64 decoder
boundaries at that position. Committed hidden state, full logits, and
top scores first differed at position 17. Top token IDs first differed
at position 18. The compared input-token history matched through
position 26 and the complete marked wire still differed.
The original grader rejected the repeated physical scratch slot IDs.
Each slot is now verified against its own private rank/layer
record and recorded state hashes before comparison. Forged slot and
state values fail that check. The unchanged trace passed the corrected
grader and required no GPU rerun. The original endpoint recovered
health and streaming and the lease was released.

Position 17 appears as a tentative row in the first verifier packet
and as the first row of the next packet. Compare the committed
occurrence with a following scheduler boundary to bind acceptance.
At rollover, observe the actual read and written slots and accepted
offsets before attributing any new difference to recurrence arithmetic.

The [graded rollover comparison](../../benchmarks/results/20261208-ie-026/qwen38-packet1720-rollover.json)
preserved both frozen wires and bound committed position 17 to the first
row of the second verifier packet. The previous occurrence was tentative.
At both ranks the verifier read the actual state written at position 16
with accepted count three. Serial and verifier entry states and logical
convolution operands matched exactly at committed position 17. Layer-zero
split convolution differed first, followed by recurrent output and next
state. The later serial state mismatches begin downstream of that event.
The next native comparison covers the entire accepted position-17–20
packet under its observed offset and slot layout. Both observer workers
exited zero and restored the experimental endpoint and lease.

The [accepted-three native replay](../../benchmarks/results/20261208-ie-026/qwen38-packet1720-native.json)
passed all 384 position/rank/layer comparisons over committed positions
17–20. Every compact convolution matched the native verifier and
preserved the logical cache shift. On the same operands, stock serial
convolution differed by 2,279–2,804 of 5,120 BF16 words per cell.
Full-packet recurrence used the observed accepted column and matched
all four committed states. Each isolated row and prefix reproduced
those outputs and states. The first grader assumed the layer-zero
slot map was shared across every layer. The corrected grader binds
each layer's own physical slots and retains the independent layer-zero
check. All 96 captured packets passed without a recapture. The replay
exited zero, restored health and streaming, and released its lease.
The marked live four-row candidate remains a separate gate.

The first marked live four-row attempt
(`ie026-q38-band1720-campaign-83QYtCGb-target` on ai-deploy,
manifest `1625aab7ea662f9079c9c4f30abb313f5de9bd10cb647e38ecfad8069a408873`)
passed seven frozen wire controls. The apply request stopped at position
18, layer zero, on both ranks with mismatched current projection and
recurrence A/B operands. Each rank retained position 16 as its last
completed rollover receipt and neither wrote a position-17 apply
receipt. This run cannot establish why position 17 is absent or
qualify live parity. The endpoint returned HTTP 200 after restoration,
a streaming probe completed, and the exclusive lease was reacquirable.
The next stager rejects any skipped, duplicate, or out-of-order band
position before entering the numerical intervention.

The ordered rerun (`ie026-q38-band-order-VkVA66Ue-target`, manifest
`4e049feeafea5cbb5e05a8a1c06f1c97f9e9917ca2d69470f9c619705d99da63`)
again passed all seven leading controls. The retained worker trace
identified the first rejection at position 17, layer 4, rank 0, in the
current projection and recurrence A/B operands. Subsequent position-18
work was refused on both ranks because position 17 had not completed.
The earlier position-18 report was downstream of the failed step.
Health, streaming inference and lease release passed after restoration.
The smallest follow-up retains the already-computed decoder output
fingerprints on rejection, before any additional state intervention.

The rejection capture (`ie026-q38-band-failure-PhiYM2ZR-target`,
manifest `af9f67f88541e3f4db5f0f6717f0bf72869c9b9b66667decc98a7684172f0f67`)
reproduced all seven leading wire controls and localized the first
decoder deviation at position 17. Both ranks matched both retained
decoder streams through layers 0–2. Both streams differed at layer 3,
the first full-attention layer. The first following GDN layer rejected
its changed operands as designed. The reference was verified packet
`[17,18,19,20]`, row zero, from the frozen rollover run, excluding the
tentative position-17 row in the previous packet. No operation inside
layer 3 has yet been isolated at this position. Adapt the existing
Qwen3.8 QKV/core/output and logical-KV observers to the committed row
before selecting a repair. The run restored endpoint health and released
the experimental lease.

The [committed-row attention comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed17-attention.json)
used the sealed `ie026-q38-attention17-WDE7DI4q` campaign.
On both ranks, QKV inputs and outputs and attention-core inputs matched.
The attention-core outputs first differed, before the output projection.
The verifier passed its frozen wires and rollover evidence. The serial
controls and guarded layer-4 rejection matched their frozen evidence,
and both lanes restored streaming inference before lease release.
This reproduces the position-14 stage signature at the next committed
packet. Compare the causal FP8 cache bytes and a read-only paged replay
at position 17 before testing any intervention there.

The verifier half of the cache shadow kept all three frozen wire receipts.
The read-only batched paged result at position 17 matched the archived
serial attention output on both ranks, and all passive verifier
fingerprints remained exact. The serial half is required to establish
same-run causal cache-byte and serial replay equality. If these checks
pass, use the established batched paged policy for the next causal
comparison. Refresh the native packet evidence from that candidate
before comparing later GDN sites, because changing layer 3 invalidates
stock verifier operands downstream. Retain the stock packet as a
separate negative control and preserve the marked and unmarked wires.

The [paired cache shadow](../../benchmarks/results/20261208-ie-026/qwen38-committed17-cache-shadow.json)
confirmed all 18 causal FP8 key/value entries and both scales were
byte-identical at position 17 on both ranks. The serial paged replay
reproduced serial stock exactly. One batched paged replay of the four
verifier queries also reproduced the serial focal row on both ranks,
while stock verifier attention differed. Both lanes preserved the full
passive attention fingerprints, frozen wire controls and boundary
receipts. The original experimental endpoint passed health and
streaming after both runs and the lease was released. This identifies
the numerical attention path as a viable intervention for the focal
row. Later verifier rows, downstream state, scored-wire parity and
general serving remain separate qualification checks.

The [focal causal replay](../../benchmarks/results/20261208-ie-026/qwen38-committed17-attention-causal.json)
made the complete layer-3 boundary byte-identical to serial at
committed position 17 on both ranks and preserved layers 0–2. Both
fresh workers reproduced the candidate wire and retained the original
unmarked before/after wires. The packet boundary remained
`[17,18,19,20]` with the subsequent packet at `[21,22,23,24]`;
the other three core rows were untouched at the intervention site.
The candidate scored wire differs from the frozen marked stock
verifier, and serial scored-wire equivalence is still open.
The same-worker trial stopped before applying the intervention when a
second marked request failed the position-16 geometry guard. The two
fresh-worker trials passed their endpoint restoration checks and the
lease is free. The repaired verifier now supplies a validated layer-3
boundary for a fresh downstream operand capture. Its downstream stock
GDN receipts cannot be inherited from the original verifier.

The [post-attention packet investigation](../../benchmarks/results/20261208-ie-026/qwen38-committed17-post-attention.json)
authenticated 96 native GDN captures and replayed all 384 position/rank/site
cells using the corrected verifier. Compact convolution and native
recurrence matched the retained outputs and state. The new lineage
changed 90 of the 96 position-17 projection operands relative to the
uncorrected packet. In the live serial intervention, both ranks agreed
through decoder layer 6. Layer 7, the next full-attention layer, is the
first unequal boundary. Layer 8 rejected changed current and A/B
operands, and the position order guard denied subsequent mutation.
All seven leading wire controls passed. The original endpoint
recovered with streaming inference and the lease was released.
The next comparison should test the existing common paged-attention
policy across the full-attention family at this committed packet,
with layer 7 as a held-out boundary. The layer-7 internals at this
position have not yet been localized.

The [full-attention family run](../../benchmarks/results/20261208-ie-026/qwen38-committed17-attention-family.json)
applied the same four-row paged policy at all 16 full-attention sites.
All 64 observed attention rows per rank changed relative to the stock
output at that site within the candidate run. Retained serial
fingerprints matched through the held-out layer 7 on both ranks.
The predecessor packet and unmarked wire controls were exact and
the endpoint recovered before lease release. The family candidate
scored wire differs from the stock verifier wire. Full decoder and
scored-output parity against serial are still open. The next guarded
sequence recaptures all GDN sites on this family-corrected packet,
replays the native recurrence, and permits the live serial comparison
only after both prerequisites pass.

The [composed family live rejection](../../benchmarks/results/20261208-ie-026/qwen38-committed17-family-live-rejection.json)
followed a fresh, authenticated 96-site capture and all 384 exact native
GDN replay comparisons from the all-layer paged verifier. The serial
candidate reproduced all seven leading wire controls. At committed
position 17, both decoder streams matched through layer 13 on both
ranks. At layer 14, the first operand rejection was only recurrence B
on rank 0 and recurrence A on rank 1. The checked convolution current,
history and weight, recurrence entry, and the other gate fields
remained exact. The guard prevented the mismatched update. Position 18
was refused because position 17 did not complete. Endpoint health and
streaming passed and the lease was reacquired. The next discriminator
is a matched layer-14 gate projection trace and independent replay.
The observed mismatch alone does not identify GEMM dispatch or justify
changing the recurrent arithmetic.

The [layer-14 gate operand comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-gate.json)
used the sealed `ie026-q38-gate17-Qrfg7HRi` pair. Both runs preserved
the respective frozen wires, rollover evidence and serial rejection.
Weights matched exactly. The 5,120-element projection input differed
by one BF16 word on each rank, with maximum absolute difference
0.001953125. Each stock result matched all 48 separately rounded FP64
outputs on its own operands, and FP64 reproduced the observed differing
columns. This locates the first measured difference before the gate
projection. The next comparison must inspect the layer-14 input
normalization and residual addition against the retained exact layer-13
outputs. Both lanes completed restoration and released the lease.

The [layer-14 normalization comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm.json)
used sealed pair `ie026-q38-norm17-wVeYVGG2`. Both ranks bound the
captured normalization operands to the exact layer-13 decoder
fingerprints. Hidden state, residual, weight and the returned residual
sum matched bitwise. Only normalized BF16 index 1962 differed, on both
ranks. The installed Qwen3-Next decoder uses GemmaRMSNorm, whose
weight is multiplied as `1 + weight` before the output cast. With
that convention, the independent FP64 reference using an unrounded
sum matched all 5,120 serial words and 5,119 verifier words per rank.
Normalizing the BF16-rounded residual sum differed in 1,958 serial
words, excluding that arithmetic as an equivalent reference. Both
lanes retained their frozen evidence, recovered the endpoint and
released the lease. The next isolated candidate should preserve the
unrounded accumulation and returned residual independently and screen
an existing row-invariant implementation against both stock shapes.

The [isolated normalization replay](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-replay.json)
reproduced both archived stock outputs on the retained operands through
the installed GemmaRMSNorm native IR function. The first sandbox attempt
had no vLLM config for CustomOp construction and did not execute a
candidate. The corrected sandbox called the installed residual IR
function directly. Stock and explicit FP32 each differed from the serial
focal row by one word at both M4 placements and M8 on both ranks.
Explicit FP64 matched the serial focal word and every independently
computed CPU FP64 panel word across all four placements. Returned BF16
residuals remained exact. The rounded-residual negative control differed
by 1,958 focal words. These are isolated correctness results.
The FP64 route is a diagnostic reference pending a lower-cost screen
and integrated evidence. The original experimental endpoint recovered
and the exclusive lease was released.

The [fused fixed-row screen](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-fixed-row.json)
ran at `ie026-q38-fixed-norm17-b96uyYxq`. The single fused FP64
kernel matched every CPU FP64 panel word, the stock serial focal
output and every returned residual word on both ranks at M1, M4
and M8, including relocated focal rows. The fixed FP32 kernel
returned one focal word different from stock serial at every
geometry, including M1, so invariance alone is insufficient.
The initial launcher left the current device on rank 0 and Triton
rejected a pointer; explicit per-rank device selection resolved it.
The experiment recovered the original endpoint and released the
lease. No performance was measured. The fused FP64 route now has
a compact candidate to time and to test in a guarded causal run.

The [matched eager operation timings](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-timing.json)
reused the retained operands at M1, M4 and M8. Nine alternating samples
per configuration used synchronized device events around 96 calls after
warmup. Across both ranks, fused FP64 medians were 11.94–12.05 µs,
stock native IR 41.74–43.89 µs, and explicit FP64 56.08–64.13 µs.
The measurements include dispatch and output allocation for each eager
operation and exclude fixture row selection. They do not measure
graph or serving cost. The standalone experiment restored health and
streaming and released the lease. The following focal intervention checks
the archived stock norm operands, the expected serial BF16 row, and
the unchanged returned residual before returning only the focal row.

The [live layer-14 normalization intervention](../../benchmarks/results/20261208-ie-026/qwen38-committed17-layer14-norm-causal.json)
restored the serial gate projection output in all 48 columns on each
rank at committed position 17. It preserved the other three norm
rows, residuals, gate weights, prior packet, decoder layers 0–13 and
the unmarked wires. The verifier layer-14 decoder boundary and
complete marked scored wire were unchanged by the intervention.
The numerical operand difference was real, but this run did not
establish a user-visible effect from that one word. Both health and
streaming passed after restoration and the lease was clear. Refresh
the GDN packet evidence from this lineage and retest the live serial
guard before interpreting later differences.

The [post-normalization native replay](../../benchmarks/results/20261208-ie-026/qwen38-committed17-post-norm-replay.json)
authenticated 96 captures and reproduced all 384 cells. Relative to
the all-layer attention verifier, only layer 14 changed. Its
recurrent next state changed at positions 17–20 on both ranks, and
the rank-0 recurrent output changed at positions 17, 19 and 20.
The convolution fingerprints stayed exact. The one-word norm
difference therefore affected carried state despite leaving the
intervention's measured scored response and decoder boundary exact.
Capture and replay completed guarded restoration. The live serial
test uses the new state reference and remains a separate gate.

The [live serial checkpoint](../../benchmarks/results/20261208-ie-026/qwen38-committed17-full-parity.json)
from `ie026-q38-post-norm-joint-maHBoRI0-target` passed the seven
frozen leading wires. Position 17 admitted all GDN sites and matched
all 64 decoder outputs, the hidden state, full raw logits, token,
top IDs and top scores on both ranks. The following live position
18 proves position 17 was completed. At position 18, decoder
layers 0–9 matched and layer 10 rejected a gate A mismatch on rank
1. Rank 0 had no local operand mismatch and stopped with its peer.
The guard refused subsequent mutation. Health and streaming passed
after restoration and the lease was released. Position-18 gate
projection and normalization need matched operand evidence before
extending a shared correction. End-to-end scored parity remains open.

The [position-18 layer-10 comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed18-layer10-norm.json)
verified the same mechanism at a second committed position and layer.
Both ranks had exact normalization hidden inputs, residuals, weights
and returned sums. Only index 3973 of the normalized output differed.
The unrounded FP64 reference matched serial in all 5,120 words on both
ranks. Only rank 1's downstream gate projection differed at this row.
The passive capture preserved the previous position-17 intervention
and both reference wires, then restored the endpoint and released its
lease. A first observer run stopped because its lexical state collided
with the older probe. The namespaced stager and registered CPU test
cover that instrumentation defect. The next causal run retains the
position-17 correction and applies the fused FP64 operation only to
the independently authenticated position-18 row at layer 10.

The [position-18 live normalization intervention](../../benchmarks/results/20261208-ie-026/qwen38-committed18-layer10-norm-causal.json)
restored the serial layer-10 gate output on both ranks. The prior
position-17 substitution receipt, every decoder layer and raw scored
row remained byte-identical at position 17. At position 18 the
intervention preserved peer inputs and the returned residual.
The measured verifier layer-10 decoder boundary and scored response
were unchanged. The worker recovered the original endpoint and
released its lease. A fresh packet capture, native replay and live
serial comparison are sequenced behind the corrected verifier.
The current CPU PR profile passed all 44 entries, including the
new hook-state regression.

A bounded [workstation GPU-0 synthetic screen](../../benchmarks/results/20261208-ie-026/qwen38-norm-workstation-synthetic.json)
ran the same fixed-row kernel using ROCm 7.2, Torch 2.14.1 and
Triton 3.8.0. It used a 3 GiB host-memory cap, no swap and only
PCI `0000:03:00.0`. All returned residual words matched.
At M128 two GPU outputs differed from the CPU tensor-cast reference.
Both reproduced exactly at M1 and a 100-digit direct-distance
comparison found the GPU word closer in each case. The discrepancy
is between independently evaluated references near a BF16 rounding
boundary. The result establishes neither a runtime defect nor
correctness across all boundary inputs. The older workstation Python
stack could not initialize ROCm and contributed no evidence.
[Reproduction driver](../../benchmarks/results/20261208-ie-026/screen_qwen38_norm_synthetic.py)
takes the pinned `replay_qwen38_norm17.py` source as its argument.

The [post-position-18 native replay](../../benchmarks/results/20261208-ie-026/qwen38-committed18-post-norm-replay.json)
authenticated 96 captures and matched all 384 isolated GDN cells.
Compared with the position-17-only correction, only rank 1 layer 10
changed. Its recurrence output and next state changed at position 18,
and the changed state propagated into positions 19 and 20. All
convolution fingerprints stayed exact. The native run recovered the
experimental endpoint before the queued live serial comparison.

The first post-position-18 live serial run
(`ie026-q38-post-norm18-joint-5ICLzQsK-target`) stopped on the
unmarked before arm. Its digest was
`8d03dd69b91395189b82cb54266b4ea31cd49d2b366e71ea6684447bbc85fdc3`
instead of the frozen
`b8e5b0202e2c0e05037885f25a02af4ed76f3b4734dddecb09a8877a8ee4b4e4`.
The pinned launch script, image identity and wire checker matched the
previous serial run. No marked correction executed. Health, streaming
and lease release passed. The fresh retry retains the exact frozen
control and logs the affected token and score indices if it drifts
again. A preliminary retry was stopped before GPU admission by the
manifest check. The active fresh retry
`ie026-q38-post-norm18-retry-VmsbvOg9` seals the instrumented checker.

The [fresh live serial comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed17-20-live-parity.json)
passed all 16 wire arms and both application repeats. Every committed
position from 17 through 20 matched all 64 decoder layers, final hidden
state, full logits, token and recorded top scores on both ranks.
All 48 registered GDN sites admitted the exact operands, convolution
update and recurrent state per position and rank. The instrumented
unmarked before arm matched the frozen stock wire. Inspection of the
earlier drift run found identical container commands, environment
values, image and device limits. The only changed mounted source was
the sealed reference payload within the GDN observer. The cause of
the isolated stock-control drift remains unverified.

At the next packet, committed position 21 was outside the applied
serial band. Both ranks matched the layer-zero entry state, projected
operands and logical convolution inputs. The split convolution then
differed, followed by recurrence, decoder output and raw logits.
This is the same first differing operation observed at position 17,
with a later packet placement. Extend the guarded scheduling and
native replay across that packet boundary before changing arithmetic
again. Endpoint health and streaming passed and the lease was released.

The [position-21–24 native replay](../../benchmarks/results/20261208-ie-026/qwen38-packet21-24-native.json)
authenticated all 96 captures at the accepted-four read column and
verified commitment from the following scheduler packet. All 384
compact convolution and native recurrence checks passed. The
generalized grader reproduced the previous live result byte-for-byte
from its archived inputs. Capture and native replay restored the
experimental endpoint. The composed live serial test is running with
both exact packet references under the same ordered admission guard.

The [first composed successor live run](../../benchmarks/results/20261208-ie-026/qwen38-committed21-live-rejection.json)
retained every committed position 17–20 and all seven leading
control wires. At position 21 both ranks matched decoder layers 0–2
after the shared GDN admission. The first unequal decoder boundary
was layer 3. Layer 4 then rejected changed projection and gate
operands. This reproduces the earlier layer-3 attention boundary
after clearing the first GDN discrepancy on the new packet.
Layer-3 internals at position 21 still need direct comparison.
The worker stopped under the guard, restored health and streaming,
and released the lease.

The [position-21 paired attention and cache shadow](../../benchmarks/results/20261208-ie-026/qwen38-committed21-cache-shadow.json)
confirmed exact QKV and attention-core input fingerprints, all 22
causal FP8 key and value entries, and their scales on both ranks.
The core output differed. Batched paged replay matched serial
stock exactly on both ranks, and the serial replay reproduced its
own stock output. Both frozen lanes, rollover captures and the
expected serial rejection were retained. The guarded all-layer
successor trial was admitted by this evidence.

The [position-21 attention-family application](../../benchmarks/results/20261208-ie-026/qwen38-committed21-attention-family.json)
passed the three matched wire arms. All 16 attention layers applied the
four-row paged reference on both ranks. The prior packet at positions
17–20 retained exact raw wire fingerprints and both committed norm
receipts. At position 21, decoder layers 0–3 now match the independent
serial trace on both ranks. The run did not establish later decoder or
full-logit equality for this packet. A fresh operand capture must bind
the corrected attention outputs to the downstream convolution and
recurrent-state replay before composing the next live serial trial.
Endpoint restoration and lease release passed.

The [corrected successor capture](../../benchmarks/results/20261208-ie-026/qwen38-committed21-post-attention-capture.json)
authenticated all 96 records against the three frozen wire arms.
The [native replay comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed21-post-attention-native-delta.json)
matched the compact convolution output to native in all 384 cells.
Compared with the prior replay, GDN current operands changed at 360
cells, beginning at layer 4 for every rank and position in this
packet. The next serial trial therefore admits the new replay
evidence and preserves the earlier packet's original reference.

The successor trace contains a full packet operand capture but observes
decoder and carried-state fingerprints only through position 21.
The serial grader uses the separate corrected verifier for the full
committed wire, and independently checks that positions 16–20 agree
byte-for-byte between reference captures. Its decoder comparisons are
limited to the intersection of observed positions. A clean committed
wire through position 24 cannot establish all-layer or carried-state
parity at positions 22–24 without a longer paired observer window.

The [serial position-22 rejection](../../benchmarks/results/20261208-ie-026/qwen38-committed22-live-rejection.json)
passed all seven frozen leading controls and admitted all GDN sites
through position 21. Position 21 then matched all 64 decoder layers,
final hidden state, full logits, token and top scores on both ranks.
Position 22 completed decoder layer 0 before both ranks rejected the
layer-1 GDN gate inputs `a` and `b`. This is an admission boundary,
and the first differing operation still needs direct evidence.
Endpoint health and streaming passed after the guard released the lease.
The queued verifier extends the observed layer and state window to
position 22. The existing gate and RMSNorm probes now also support the
successor packet. The earlier normalization findings motivate this
capture, with application still limited to the authenticated older cases.

The [expanded verifier grade](../../benchmarks/results/20261208-ie-026/qwen38-committed22-layer0-boundary.json)
preserved all three serving wires, the raw scored outputs and the
previously observed rows through position 21. At position 22 both
outputs of decoder layer 0 matched the serial rejection on both
ranks. The position was authenticated as offset one of the accepted-four
packet. The queued paired layer-1 run will compare the input RMSNorm
and gate projection using this reference. The existing guard remains
the numerical acceptance criterion.

The paired probe's serial half reproduced the frozen rejection and
bound the captured normalization operands to the exact layer-0
outputs. The serial gate projection agreed with the independently
computed FP64 matmul on both ranks. At normalization index 4196,
the CPU BF16 tensor cast disagreed with stock. A 100-digit
direct-distance check placed the exact result on the stock side of the
BF16 midpoint. The FP32 intermediate rounded to the midpoint. A CPU
tensor-cast mismatch alone therefore cannot reject the stock word.
The verifier half is needed to identify how this boundary affects the
paired run.

The [paired layer-1 probe](../../benchmarks/results/20261208-ie-026/qwen38-committed22-layer1-norm-gate.json)
found identical hidden inputs, residuals, weights and returned sums.
The sole normalized difference was index 4196 on each rank. It
propagated to four gate columns on rank 0 and five on rank 1.
Both gate projections matched the FP64 calculation for their own
inputs. The [fixed-row GPU replay](../../benchmarks/results/20261208-ie-026/qwen38-committed22-layer1-fixed-row.json)
reconstructed both stock paths, matched the serial focal word with
the FP64 candidate in all four layouts and preserved every residual
word. The FP32 candidate missed the serial word in all four layouts.
The guarded live intervention authenticates the old norm output,
substitutes only offset one, and checks the unchanged peer rows and
returned residual. Its grader also reproduced the archived
position-18 result byte for byte.

The [live position-22 intervention](../../benchmarks/results/20261208-ie-026/qwen38-committed22-layer1-norm-causal.json)
restored every measured gate column on both ranks. The layer-1
boundary and scored response changed. Positions 16–20 remained exact
against the earlier packet reference and position 21 remained exact
against its attention-corrected reference. The two earlier norm
receipts, unmarked responses, peer rows and residuals matched.
Health and streaming passed after lease release. The expanded
successor capture retains the corrected state for native replay and
an independent serial comparison. The intervention result alone does
not establish position-22 serial parity.

The [post-position-22 native replay](../../benchmarks/results/20261208-ie-026/qwen38-committed22-post-norm-native-delta.json)
authenticated all 96 retained captures and matched all 384 compact
convolution and recurrence comparisons. The position-21 evidence
remained exact. Across positions 22–24, 278 per-rank layer records
changed relative to the pre-intervention replay, beginning with
layer-1 recurrence. The next guarded serial run composes those
updated operands with the frozen earlier-packet reference.

The [post-intervention serial comparison](../../benchmarks/results/20261208-ie-026/qwen38-committed24-live-rejection.json)
passed the frozen controls, admitted all registered GDN sites at
committed positions 17–23 and matched the decoder and complete scored
wire at those positions on both ranks. Position 24 rejected the
layer-40 current convolution input and gate operands on both ranks.
The prior verifier trace ended before the position-24 decoder row,
so the rejection does not identify the first changed operation.
Endpoint health and streaming recovered and the lease was released.
The admitted verifier extends the retained decoder window through
the last row of the accepted-four packet.

### Flash-Next observer path reconciliation

The retained [fresh selective trace](../../benchmarks/results/20261208-ie-026/flash-next-selective-trace-stop.json)
had zero admission lines. The stopped container logs say
`Using V2 Model Runner`, while its sealed launch script mounted
the ROCTx observer on `vllm/v1/worker/gpu_model_runner.py`.
That is the V1 runner file. The successful
[archived path control](../../benchmarks/results/20261208-ie-026/flash-next-archived-prefill-path.json)
also booted V2 and mounted its observer on
`vllm/v1/worker/gpu/model_runner.py`. The checked launch scripts
and logs explain why zero admissions cannot locate the fresh fault
before the worker. They provide no device-kernel attribution.

Before replaying the faulting fresh request, verify the selected
runner and observer path with the archived-only workload. Require
exact frozen wires and a tagged host admission receipt on both ranks.
Reuse the fixed-size V2 path observer for entry and return. Add the
request-scoped ROCTx range only after that control proves the hooks
reach the selected runner. A later fresh discriminator requires
verified device health and the existing guarded exclusive lease.
Preserve the failed trace and avoid interpreting an empty range as a
pre-forward device fault.

The first V2 profiler attempt, `ie026-flash-next-v2-roctx-dMQZHRHN`,
loaded the checkpoint, completed warmup and reached the archived replay
driver. That driver failed before its first HTTP request because
the scratch staging omitted the `witness/` directory. This is a
fixture-staging failure. It provides no evidence about device dispatch
or the fresh request failure. The clean retry scratch directory,
`ie026-flash-next-v2-roctx-retry-Hy1VY3u3`, includes all three archived
fixtures and seals their hashes with the launch inputs. Its preflight
authenticates the fixtures before changing endpoint state.

The [clean archived V2 trace attempt](../../benchmarks/results/20261208-ie-026/flash-next-v2-archived-roctx.json)
matched all three response fixtures and the separately marked N9
replay, including its logprobs. Both ranks entered and returned from
the exact 65-token, unpadded, non-graph range. No ROCm CSVs were written.
ROCprof received SIGTERM and waited on children until Docker's
10-second shutdown expired. Docker recorded exit 137 and no OOM.
This outcome verifies the host observer and selected request fidelity.
Device attribution remains open. The experimental endpoint passed
health and streaming after restoration.

The follow-up archived replay uses the installed profiler's
`--disable-signal-handlers=true` flag to let vLLM handle shutdown and
gives ordinary teardown up to 60 seconds. The emergency watchdog
retains its existing stop timeout, memory and pressure thresholds.
The queued run remains conditional on endpoint restoration and
exclusive lease release after the position-22 verifier.

The shutdown follow-up, `ie026-flash-next-v2-roctx-flush-7jay46al`,
again passed every archived response and the selected N9 replay.
Both worker ranks entered and returned from the selected range.
This time Docker recorded exit 0 and no OOM. The API and engine
processes logged profiler finalization, but neither GPU worker
logged a finalization receipt and no kernel CSV was produced.
The longer shutdown and application signal handling cleared the
container teardown failure. Device dispatch still needs worker-level
collection with independent evidence of output finalization.

### Qwen3.8 position 24 gated normalization

The matched replay verifies a shape-dependent outcome on rank 1 at the
loaded gated norm with unchanged focal operands and weight. The live rows
are `24 × 128` in serial and `96 × 128` in verification. The Qwen3.8
checkpoint sets `output_gate_type: swish`, which the pinned implementation
normalizes to `silu`. The existing
[fixed-tile reference](../../benchmarks/conformance/native/stock_order/fixed_gdn_norm.py)
admits a `16 × 128` per-token sigmoid descriptor. Its underlying FLA
launch is a candidate mechanism to evaluate, while the current
descriptor and qualification apply to Qwen4. Any Qwen3.8 extension needs
a matched SiLU reference and geometry checks before a serving comparison.
The causal run uses the already measured single-token operation and
substitutes only the verified rank-1 row.

The [causal substitution receipt](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer38-norm-causal.json)
verifies that restoring the rank-1 norm row restored the projection
and decoder layers 0–39 on both ranks, with prior committed positions
16–23 unchanged. The intervention changed the verifier logits. The
serial path still lacks a position-24 logit reference because its
existing layer-40 guard rejected the operand set. A conditioned native
serial reference and the reusable fixed-tile SiLU candidate are separate
remaining checks.

The [first fixed-tile screen](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer38-norm-tile-control-stop.json)
stopped during the frozen `before` response comparison, before the
marked layer-38 tile path. The observer and fixed-tile helper were the
only changed sealed inputs. The run establishes neither tile accuracy
nor the cause of the initial response drift. The experimental endpoint
passed restoration and streaming inference before the independent
serial layer-40 operand capture began.

The [serial layer-40 rejection capture](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer40-serial-operands.json)
authenticated all eight operand fingerprints on both ranks while
preserving the frozen wire, rollover trace and expected rejection.
The three changed inputs are the current convolution row and recurrent
`a` and `b`. The convolution history and recurrent entry state match
the existing reference. The old shadow output and next-state digests
remain conditioned on the old inputs. A new reference must derive
them from the observed operands before any diagnostic slot write.

The isolated-helper retry, `ie026-q38-position24-norm-tiles-retry-PFPndUJd`,
matched the frozen initial response but stopped at the focal tile probe
with a duplicate `BLOCK_N` argument. Direct source inspection of the
pinned runtime found that its ungrouped FLA kernel takes `M, N, eps`
where the historical Qwen4 helper also passed a group size. The launcher
now selects the pinned ungrouped signature for the Qwen3.8 diagnostic
only, with a CPU argument-binding regression. The guarded retry restored
streaming inference and released its lease. It yielded no tile result.

The [corrected fixed-tile screen](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer38-norm-fixed-tiles.json)
preserved the frozen API response and rank traces exactly. One row per
block reproduced the single-token gated norm result on both ranks.
Two and four rows per block reproduced the rank-0 result and differed
on rank 1. This qualifies one focal diagnostic geometry with the
pinned FLA launch. Held-out geometries, graph execution, and performance
remain untested for the Qwen3.8 candidate.

The [independent CPU comparators](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer40-cpu-reference.json)
were derived from byte-verified captures on both ranks. The
[native replay](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer40-native.json)
reproduced the logical convolution shift exactly and matched four CPU
convolution models. The [native repeats](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer40-native-repeat.json)
matched the first run and each other byte-for-byte. The BF16 recurrence
output matched the wide-beta CPU reference exactly on both ranks.
FP32 next-state relative L2 error against that reference ranged from
`5.59e-8` to `5.96e-8`. The native state remains the exact replay
reference for the pinned stack. The CPU result independently checks
arithmetic on the observed operands. A new serial diagnostic binds the
native reference only at position 24, layer 40, with the existing
admission and state checks in force.

The [conditioned serial continuation](../../benchmarks/results/20261208-ie-026/qwen38-committed24-layer41-serial-boundary.json)
matched the corrected verifier through decoder layers 0–40 on both
ranks. The next historical operand reference rejected layer 41 on
`current`, `a`, and `b`. The serial logit reference is still open.
The remaining family can be captured from the corrected verifier in
one bounded run, using the preceding logical row's post-state as the
focal recurrence entry and the verified convolution history. The
serial lane must still independently match those operands before
admitting any conditioned reference.

The [GDN tail replay](../../benchmarks/results/20261208-ie-026/qwen38-committed24-tail-native.json)
authenticated 34 captures from 17 GDN layers on both ranks for committed
packet `[21, 22, 23, 24]`. The before, intervention, and after wire
digests matched the frozen panel. The compact native replay matched
convolution and recurrence exactly in two repeats for every capture.
The independent wide-beta CPU comparison matched 21 of 34 output rows
exactly, with worst output relative L2 of `2.48e-5` and worst FP32 next
state relative L2 of `2.59e-7`. Both guarded runs restored the Qwen4
experimental endpoint and passed streaming smoke. The subsequent serial
diagnostic requires each focal operand and predecessor state to pass its
existing bindings before comparing completed layers and raw logits.

The first conditioned serial apply on `ie026-q38-position24-serial-tail-WAFRFfCO`
matched all 64 decoder layer fingerprints and the committed raw full-logit
digest on both ranks. The second apply stopped at a diagnostic file-name
collision before a second focal receipt was emitted. The original Qwen4
experimental endpoint passed streaming smoke after the stop. The retry
retains the first seam file and requires byte-identical content from the
repeated focal capture. A changed capture still fails closed.

The [clean repeat](../../benchmarks/results/20261208-ie-026/qwen38-committed24-serial-repeat.json)
completed all 16 wire arms. Both conditioned serial applies independently
matched the corrected verifier across all 64 decoder layers and raw full
logits on both ranks. The original experimental endpoint returned to
HTTP 200, passed streaming inference, and the GPU lease was free after
the run. This closes the exact reference check for one committed history
at position 24 under guarded eager TP2. Held-out histories, unrestricted
serving, graph dispatch and performance still require separate evidence.

The [held-out stock prefix comparison](../../benchmarks/results/20261208-ie-026/qwen38-holdout-prefix.json)
used the transaction-isolation history on the pinned eager TP2 image.
Both natural requests reproduced their respective archived 48-token
wires. Native MTP accepted 32 of 48 proposals. Both modes received the
same token-ID prefixes and repeated exactly within mode. Their returned
token IDs matched in all three comparisons. The returned top-five
scores matched for one output token after offset one but differed for
four outputs after offsets one and 24. This establishes a repeatable
score difference on a second history under matched input. The output
width and decoding mode do not alone identify the first affected
kernel or prove per-step speculative dispatch. The diagnostic did not
enable the earlier witness-specific corrections. The experimental
endpoint passed health and streaming inference after restoration.

The [position-level replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-score-rows.json)
reproduced all frozen responses and both repeats. The first output
score row matched for every forced prefix. In four-output requests the
remaining rows differed, at zero-based output positions 2–4 after
offset one and 25–27 after offset 24. Each four-output MTP request
recorded one draft of three tokens. Both repeats accepted three
proposals after offset one and two after offset 24. The one-output
requests made no proposals and matched exactly. All returned token IDs
matched. This associates the score drift with the speculative
continuation on the held-out history. Per-request counters cannot
identify the responsible operation or prove that the earlier repair
transfers. The original experiment passed health and streaming smoke
after restoration and the GPU lease was released.

The [held-out decoder trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-decoder.json)
preserved the frozen before, marked, and after wires in both arms. For
the 12-token forced prefix the first output row at context position
11 matched through all 64 layers and raw logits. The next three rows,
at positions 12–14, had matching token history and embeddings, and
the first unequal decoder output was layer 0 on both ranks. Raw full
logits differed on all three rows. This is earlier than the
layer-38 boundary of the separate conditioned position-24 witness.
The original scorer rejected an extra computed verifier packet after
the four requested outputs. The revised comparison explicitly bounds
the first packet and records the later one outside the output window.
It regraded the original captures without additional inference. The
experimental endpoint passed health and streaming restoration and
the ai-deploy lease was released.

The [layer-zero GDN substage trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-gdn0.json)
reproduced the frozen wire, decoder comparisons, and raw verifier
traces. Both ranks matched at every measured site for the initial row.
For context positions 12–14, the input, QKVZ and BA projections, and
Z gate matched on both ranks. The GDN core return was the first
unequal observed output, followed by gated norm and output projection.
The serial arm captured the packed convolution output while the
verifier captured split Q/K/V. Those distinct layouts leave the
convolution boundary and recurrence inputs unresolved. The existing
split and consumed-history observers can distinguish them on the same
held-out packet before any arithmetic change. The run restored health
and streaming inference and released the lease.

The [held-out convolution trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-convolution.json)
reproduced the frozen responses and prior GDN results without changing
the raw verifier traces. At context positions 12–14, the QKVZ and
BA projections and the consumed convolution history, weights and
bias fingerprints matched on both ranks. All three split convolution
outputs differed at each position on both ranks. The initial row
remained exact at every common observed site. This reproduces the
earlier stock-serial versus R4D convolution signature on an
independent history. It leaves packet-specific operand replay and
the causal transfer of the earlier correction open. The experimental
endpoint passed health and streaming restoration and the lease was free.

The [held-out native convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-native-conv.json)
reproduced both stock routes on every captured row at positions 12–14
on both ranks. The native outputs differed by 2,610–2,755 of 5,120 BF16
words per row on byte-matched consumed operands. The existing one-row
R4D intervention matched the grouped verifier exactly across all
30,720 words. It preserved the stock serial cache update and the
logical history shift at all six rank-position pairs. The private
captures stayed on ai-deploy. Both guarded runs restored the
experimental service and released the lease. This establishes
transfer of the convolution repair in isolated native replay.
A guarded live substitution is still needed to measure its effect
on recurrence, later layers, and raw logits.

The [guarded live convolution intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-conv-live.json)
executed exactly once at layer zero, context position 12, on each
rank. The live Q/K/V matched the grouped verifier and the live
convolution cache matched the expected serial shift. Unmarked
requests before and after matched stock exactly. The intervention
changed the marked result and raw logits, while the recurrent core,
gated normalization, output projection and raw final logits still
differed from the verifier. The next discriminator is the effective
recurrent entry and the native serial versus grouped update with the
convolution output held equal. Endpoint health and streaming
restoration passed, and the GPU lease was released.

The [held-out recurrence capture and native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-recurrent-native.json)
reproduced both frozen wires and all rank traces. After the live
convolution substitution, recurrent Q/K/V, gates, parameters, and
effective entry state matched. The serial `dt_bias` uses BF16 storage
and the grouped path consumes the exact FP32 widening. The grader
records both dtypes and verifies the values after widening. Neither
rank showed an entry-state difference. On the identical inputs,
375/3,072 and 233/3,072 BF16 core words differed for ranks 0 and 1,
respectively. Both native routes reproduced their observed output
and next state. The first R4D row reproduced the native four-row
packet when isolated, including when initialized from the serial
entry. This isolates the remaining layer-zero difference to recurrent
execution at this geometry. It supports a live joint convolution
and recurrence test on the same witness. Both runs restored the
experimental endpoint and released the lease.

The [held-out live joint intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-joint-live.json)
verified the convolution output and logical cache update, then
verified the recurrent core and next state in compact scratch before
committing them to the owned live row. All observed layer-zero GDN
substages and the complete decoder layer-zero output matched the
grouped verifier on both ranks. Layer one was the next differing
decoder output and the final logits still differed. The stock wire
brackets and initial trace matched. This reproduces the earlier
joint-repair transfer on one independent history at layer zero.
The existing layer-family tooling can evaluate layer-one and
later sites without changing the frozen verifier reference.
The guarded run restored the original experimental endpoint,
passed streaming smoke and released the lease.

The [multi-layer held-out trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-family.json)
preserved both reference wires, layer-zero traces and raw verifier
fingerprints. With layer zero repaired, layer 1 received identical
input and projection rows, matching convolution history, weights and
bias, and the same effective recurrent entry state on both ranks.
Its first unequal measured boundary was split convolution. Layers
2, 4 and 5 already received different current inputs even though
their consumed convolution histories and effective entry states
matched. These later observations cannot distinguish a fresh
arithmetic mismatch from the propagated upstream difference.
The selected family sites were observed together in one lease.
The experimental endpoint passed health and streaming checks after
restoration and the GPU lease was free.

The [held-out layer-one native convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer1-native-conv.json)
reproduced both stock routes on the authenticated position-12
operands. The outputs differed by 2,729 and 2,717 of 5,120 BF16
words on ranks 0 and 1, respectively. Single-row R4D matched all
10,240 grouped-verifier words and preserved both serial cache updates.
The initial replay queue used the older convolution receipt field
name and stopped before acquiring a GPU lease. The corrected predicate
admitted the same authenticated captures without another serving run.
Both guarded runs restored the original experimental endpoint and
released the lease. This establishes the layer-one convolution
transfer in isolated replay. Live layer-one recurrence and the
end-to-end wire remain unqualified.

The [held-out layer-one live and native recurrence receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer1-recurrent.json)
preserved the matched layer-zero output and frozen verifier. The live
layer-one convolution matched grouped Q/K/V and preserved the serial
history update. Both ranks had identical effective recurrent
operands and entry state after exact widening of `dt_bias`. The
stock live recurrent output still differed by 566 and 640 of 3,072
BF16 words on ranks 0 and 1, respectively. Native replay reproduced
both outcomes. The isolated first R4D row matched the full packet
and retained exact output and next state when given the serial
entry. This supports testing the combined repair at layer one.
The live convolution-only run still diverged at layer one and in
raw logits. Both leases restored the experimental endpoint.

The [held-out layer-one joint intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer1-joint.json)
preserved exact layer zero, the initial output, and both unmarked
stock wires. Both live layer-one convolution and recurrent writes
passed their independently replayed output and state guards.
Every measured layer-one GDN substage matched the frozen verifier
on both ranks, including its output projection. The full decoder
layer-one output and final logits still differed. The earliest
observed discrepancy is now between the layer-one GDN return and
the decoder output. A boundary trace across the residual,
post-attention normalization and MLP can discriminate those sites.
Widening the GDN repair by itself cannot explain this residual.
The guarded run restored the experimental endpoint, passed health
and streaming checks, and released the lease.

## Reconciliation of the latest dense shared-expert replay

The [paired custody receipt](../../benchmarks/results/20261208-ie-026/a12-layer2-shared-down-custody.json)
rechecked the raw native route IDs and weights plus their descriptors
from both shared-down arms. All 36 file hashes matched. The correction
equalized the focal shared result after sigmoid gating on both ranks.
For the primary comparison of wave 0 (M2164) against wave 4 (M2292),
the first unequal registered decoder boundary was layer-3 attention
output, on all six retained focal positions and both ranks, even in
the no-op. The short-peer M2168 wave has a separate earlier layer-0
difference. Keep that wave as a held-out control and distinguish the
two schedules in analysis.

The pinned AMD checkpoint labels layer 3 `full_attention`, and the
mounted decoder calls QSA there. The older certified lane already
isolated raw QKV as the first local difference under an exact attention
input and independently qualified the packed projection in isolation.
For the primary dense-live witness, first reuse that QSA observer to
authenticate the retained exact input, then compare raw QKV, effective
QKV, attention core output, and output projection with the existing
probe-off wire gate. Historical packed references remain conditional
on matching the actual operands, weight and descriptor in this lane.

The packaged MoE runner has separate boundaries for routed and shared
operands, optional early reduction, their combine and final reduction.
Those boundaries can distinguish a layer-2 discrepancy if one survives
in a different witness. The primary dense-live comparison gives
priority to layer 3, since the current registered checkpoints do not
show a layer-2 MLP output difference at its six sampled positions.

### Full-history observation refines the six-position dense boundary

The [read-only layer-3 QSA replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-qsa-boundary.json)
matched all six frozen serving wires and all 1,680 registered
decoder records per rank from the shared-down apply arm. A full
2,164-row comparison revealed the limit of the six sampled positions.
Across both M2292 repeats and both ranks, the attention HyperConnection
matched through the SiLU output. Its up projection differed in all 34
history blocks. The resulting QSA input differed in 31 blocks, and
raw QKV differed in all 34. This run rejects same-input QKV
attribution for the current dense witness.

The first actionable operation is the layer-3 attention
HyperConnection up projection. The older certified lane already
qualified an exact reference for this site. Before reusing it, bind
the complete current SiLU operands, checkpoint weight and descriptor
to the archived reference. Preserve the short-peer wave and exact
wire controls. Revisit QSA once the full attention input passes.

A readback against the older QSA panel confirmed matching SiLU dtype
and row shape. None of its 34 focal history blocks matched the current
dense lane at either geometry on either rank. Reuse the reference
generator and admission method with fresh operands. The archived
correction payload fails operand admission for this witness.

### Dense layer-3 HC-up operand capture and exact adjudication

The [fresh operands receipt](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-hcup-capture.json)
matched six frozen serving wires, 66 layer-3 attention records and
36 QSA records per rank. The grader verified every one of the 34
focal SiLU blocks against the retained bytes in each packed wave
and authenticated the first 128 focal HC-up output rows. The whole
M2164 and M2292 focal inputs are exact on both ranks. The M2168
negative control has a different input and remains outside
same-input adjudication.

Within the first 128 focal rows, each M2292 repeat differs from
M2164 at the same count of 63 BF16 output words on each rank.
Independent integer-product rounding agreed with mixed stock on
32 disputed words, with solo stock on 29 and with neither on two.
This rules out treating either geometry's stock output as the exact
reference for the admitted slice. The result covers the captured
output slice. A full-span stock replay must authenticate the other
rows and supply all disputed coordinates before generating a
live correction. The experimental endpoint was restored and the
GPU lease was released before CPU adjudication.

The [full-span native replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-hcup-full-replay.json)
reproduced all 34 stock output blocks for each of the six waves
on each R9700. Across matched M2164 and M2292, independent integer
rounding adjudicated 1,099 disputed coordinates per rank. Applying
those words produced the same full focal digest at both geometries
and on both ranks. The two stock arms required 567 and 566 changes,
respectively. M2168 replayed its own stock output and supplies the
wrong-input control. Its output is outside the correction plan.

The source-fingerprinted live bundle is staged with the existing
sealed projection guard at layer-3 attention and the held-out
geometry bypass. It must still demonstrate readback and exact QSA
entry, preserve the short-peer wire and controls, and report the
next downstream mismatch or full serving parity. No serving or
performance claim follows from the isolated projection result.

The first live apply stopped before serving its first wave. The
layer-2 guard correctly rejected the new layer-3 marker because
it was outside the frozen marker set. The scoped successor
guard requires either the original marker set or that same set
plus the one layer-3 marker and both exact plan fingerprints.
A CPU negative control verified rejection of a changed plan.

The [guarded live retry](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-hcup-live.json)
verified all ten sealed projection readbacks, exact upstream
decoder prefixes, an unchanged short-peer wire, and unchanged
peer tokens and scores in both primary grouped repeats. All 34
focal QSA input blocks now match per rank and placement. Raw QKV
is the first remaining difference and changes all 34 blocks.
Both primary focal responses still match in tokens, text, and
finish reason, while 31 of 32 selected log probabilities differ
with maximum absolute difference 0.0009801074. The live gate
does not pass strict score parity.

The corrected QSA input matches the archived panel in dtype
and row shape, but zero of its 34 focal blocks on either rank
and geometry. Reuse the packed QKV capture and proof method
with this live input and checkpoint, while preserving the exact
pre-QKV history, primary repeats and wrong-input control.

The [current packed QKV capture](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-qkv-capture.json)
retained the exact six serving wires and eight frozen observation
streams across decoder, attention family, QSA and correction
readback. The strengthened replay admitted all 2,164 focal
input rows per rank using all 34 frozen blocks, and authenticated
the first 64 raw output rows with the rank-local checkpoint weights.
CPU exact rounding adjudicated 51 disputed words on rank 0 and
44 on rank 1. It agreed with solo on 22 words per rank, with mixed
on 26 and 20, and with neither on three and two. This bounds the
same-input QKV defect to the captured slice. Native full-history
replay and the existing certified packed backend are the next
gates before live substitution.

The [current full packed QKV replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-qkv-full-certified.json)
reproduced all 34 raw-stock output blocks at M2164 and M2292 on
both ranks. The certified backend matched the independent exact
route on every focal row and produced the same focal output
bytes across placements for each rank. Four sealed live plans
bind the result to packed operands, weights and the full
stock history. The staged witness applies only to the admitted
geometries. The M2168 control remains stock. Live readback and
downstream score parity still require validation.

The [dense live QKV substitution](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-qkv-live.json)
passed ten sealed readbacks, held the short-peer control exact,
and preserved the primary peers' tokens and scores. The full
effective QKV, attention result and output projection histories
were byte-identical across the primary placements on both ranks.
Focal tokens, text and finish reason matched. Selected scores
still differed at all 32 positions, with maximum absolute
difference 0.0005462922 versus 0.0009801074 after the preceding
HC-up correction alone.

The next unequal sampled decoder boundary is layer-four
attention output. Earlier certified-lane evidence showed the
same sampled result while the full history first diverged at
the layer-three MLP HyperConnection up projection. Reuse the
existing inter-layer observer to compare full histories before
assigning the dense discrepancy to an independent layer-four
GDN operation.

The [dense inter-layer handoff](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-4-handoff.json)
preserved all six wires and 1,680 original decoder records per
rank. Both primary waves first differ at layer-three MLP input
when full histories are compared. The MLP HyperConnection
matches through SiLU and differs in all 34 blocks at its up
projection. Layer four already receives unequal history.
The current SiLU blocks differ from every corresponding block
in the archived certified-lane witness, so only the method and
checkpoint weight apply. Exact integer rounding of the first
128 focal output rows found 58 disputed words per rank, with 35
matching solo, 20 matching mixed and three matching neither.

The [full native replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-mlp-full-reference.json)
reproduced all 34 stock blocks in all six waves per rank and
adjudicated 1,066 disputed coordinates across the matched
placements. The exact correction required 549 updates at M2164
and 555 at M2292 and gave the same full digest on both ranks.
M2168 reproduced its own stock history and remains held out.
Live readback at the MoE input and downstream score parity
remain separate gates.

The [dense live MLP HC-up correction](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-mlp-live.json)
passed ten sealed readbacks and made full MoE input exact in
both primary repeats on both ranks. The short-peer control
and primary peer outputs remained exact. The router and shared
down projection received exact focal inputs and differed in 20
and 34 blocks, respectively. The scalar shared gate stayed
exact. The next unequal registered decoder boundary is layer-3
MLP output. Focal tokens, text and finish reason matched while
all 32 selected log probabilities still differed, up to
0.0008389698.

The [packed MoE replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-moe-replay.json)
verified packed operand hashes and block custody, reloaded the
checkpoint weights, and reproduced full native outputs across
all matched waves. Exact integer rounding adjudicated 28 router
words on each rank and 505 and 507 shared-down words. Shared
gate was stock-invariant, so keep it stock. The two projection
plans are ready for a sealed live introduction with peer
custody and native routing readback. Neither isolated replay
nor the MLP correction establishes strict serving-score parity.
Both runs restored the experimental endpoint and released the
GPU lease.

The [dense live router/shared-down correction](../../benchmarks/results/20261208-ie-026/a12-dense-layer3-moe-live.json)
passed twenty sealed projection readbacks across both ranks.
The incoming stock projection histories and unchanged scalar
gate matched the prior capture. Shared-expert, experts and
final MoE outputs are now exact across both primary repeats.
The short-peer wire and both primary peer outputs and scores
also matched. The full layer-three decoder history is exact
through MLP output. Layer four matches through the attention
HyperConnection SiLU input. Its up projection is the first
remaining difference and changes all 34 history blocks on
each rank. Focal tokens still match, but 31 of 32 selected
scores differ, up to 0.0014119435. The live trace checked
consumed expert outputs. Native top-eight IDs and weights
at layer three were outside this observer's scope.

The [dense layer-four attention HC-up capture and replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-hcup-full-reference.json)
preserved all six wires and the frozen layer-four combine
stages. It authenticated all 34 focal input blocks per wave,
including the separately held-out M2168 packed wave. Its
inputs differ from the older certified-lane reference.
The new first-128-row CPU slice found 91 disputed words per
rank and repeat, including six where neither stock placement
matched exact rounding.

The full native replay reproduced all six stock histories on
both ranks. Exact rounding adjudicated 1,331 disputed words
per rank. The sealed plan needs 681 updates at M2164 and 719
at M2292, and gives the same full focal result in both layouts.
M2168 reproduced its own stock result and remains held out.
Live GDN input readback and the downstream wire are pending.

The [dense live layer-four HC-up correction](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-hcup-live.json)
passed ten sealed readbacks. Both ranks matched the full GDN
input and B/A projection. Raw QKVZ was the first unequal GDN
stage in all 34 blocks. The short-peer control and primary
peer outputs stayed exact. Focal tokens matched with 29 of
32 selected scores still different, up to 0.0008899516.

The [current native QKVZ replay and certified screen](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-qkvz-certified.json)
reproduced each admitted stock history at M2164 and M2292.
Ranks zero and one differed at 2,710 and 2,375 stock
coordinates. The tiled exact candidate was byte-identical
across placements per rank and passed all 377 independent
word checks. The isolated 512-row tile workspace was
164,606,412 bytes. The live path has a 128 MiB bound and
must use the smaller verified focal plan before substitution.
The short-peer case was outside this native QKVZ replay.

The [dense live layer-four QKVZ substitution](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-qkvz-live.json)
passed ten sealed readbacks using 256-row focal tiles. The
measured plan used 97,514,216 workspace bytes per rank, within
the 128 MiB live bound. Raw QKVZ histories and B/A remained
identical to their same-wave stock references before the
correction. The live correction made convolution, recurrent
core, gate, normalization and attention output exact across
both primary placements and ranks. The short-peer wire and
primary peer tokens and scores stayed exact.

Layer-four MLP input is the next recorded difference, spanning
28 blocks. Focal tokens, text and finish reason matched.
All 32 focal selected scores still differed, up to 0.0007042964.
The preceding variant differed at 29 positions and had a larger
maximum difference of 0.0008899516. Preserve the full-history
MLP operands and gates before qualifying another repair.

The [dense layer-four MLP capture and replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-mlp-full-reference.json)
preserved all six frozen wires and authenticated 34 focal input
blocks per wave. Both ranks match through the full SiLU output.
The MLP HC-up projection differs in all 34 blocks, leaving
28 differing blocks at the MLP input. The historical certified
lane had zero matching operand blocks against the current lane.
The independent first-128-row check found 77 disputed values
on each rank and repeat, with two matching neither stock output.

The full native replay reproduced all six stock histories on
each GPU. Exact rounding adjudicated 1,236 disputed coordinates
per rank across the matched geometries. The sealed plans make
655 and 626 updates in M2164 and M2292 and yield the same output
digest. M2168 reproduces stock and remains outside intervention.
The next live run must authenticate the repaired MoE input and
downstream scores while preserving the known gate and peer controls.

The [dense live layer-four MLP correction](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-mlp-live.json)
passed ten sealed HC-up readbacks and made full MoE input
exact. The short-peer wire and both mixed peer outputs and
scores stayed exact. Router and shared-down outputs still
differed at 24 and 34 blocks with exact inputs. The scalar
gate was invariant. Focal tokens, text and finish reason
matched. All 32 selected scores differed, up to 0.0011818772.

The [native exact replay](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-moe-replay.json)
authenticated these packed operands and reproduced the stock
history in all matched waves. Exact integer rounding resolved
32 router coordinates per GPU and 551 and 533 shared-down
coordinates on ranks zero and one. The scalar gate reproduced
stock at both geometries with zero disputed words. A guarded
live trial must retain this stock path and verify the actual
expert outputs and peer controls. Serving parity remains open.

The [dense live layer-four MoE correction](../../benchmarks/results/20261208-ie-026/a12-dense-layer4-moe-live.json)
verified twenty sealed router and shared-down readbacks. The
stock projection histories and scalar gate matched the frozen
run before correction. All full layer-four decoder boundaries
now agree across primary placements on both ranks, including
shared, expert and final MoE outputs. The short-peer control
and both primary peer outputs and scores were exact. Focal
tokens matched. All 32 selected scores still differed, up to
0.0007819138.

Layer-five attention HyperConnection matches through SiLU and
differs at its up projection in all 34 blocks. This repeats the
same family observed at layer-three attention/MLP and layer-four
attention/MLP. Use layer five as a held-out descriptor for the
shared exact projection route. Measure eligible geometry, exact
output and startup/serving cost on the unchanged scope before
considering broader activation. Existing sealed word patches
are causal controls tied to one request corpus.

The [held-out dense layer-five HC-up screen](../../benchmarks/results/20261208-ie-026/a12-dense-layer5-hcup-screen.json)
preserved all six serving wires, authenticated the entire focal
input, and replayed all six stock histories on both ranks.
The M2168 short-peer input differed and remains outside the
candidate. The native replay found 1,929 disputed words per
rank. The existing K16/N64 partitioned operator matched all
those words and 64 additional exact reference checks per
geometry. The full focal output agreed across M2164 and M2292.
Full packed row reversal and within-geometry repeats also
matched. This exercises the shared operator on an independent
live checkpoint site without per-row replacement. Its cost
supports use as a reference. Integrated qualification of a
lower-cost candidate remains open.

### A12 layer-5 HC-up staged replay

The existing bounded staged diagnostic passed exact full-output hashes
against the previously screened K16/N64 reference on both ranks and both
matched geometries. Eager, reversed graph replay and restored graph replay
agreed. This reuses the archived exact reference and its independent
selected-word checks. No new full CPU oracle was computed. The distinct
M2168 capture lies outside the matched reference. See the
[run receipt](../../benchmarks/results/20261208-ie-026/a12-layer5-hcup-staged-live.json)
and the [performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md).
This preserves an exact comparator with lower isolated cost while leaving
serving behavior and the current full-logit gate unchanged.

The [matched three-geometry follow-up](../../benchmarks/results/20261208-ie-026/a12-layer5-hcup-staged-cross.json)
validated the certificate exponent envelope before dispatch and reproduced
both sealed reference hashes with a fresh partitioned projection. The
short-peer M2168 input passed eager and graph comparison to its own
partitioned result on each rank. Its focal input differs, so it provides
independent coverage of partial-tile execution and remains outside the
cross-placement serving equality contract. The 17–19× isolated cost
relative to stock supports keeping staged as a comparator. A serving
trial needs to exercise the descriptor scope and preserve the frozen
peer controls and full-logit gate.

For an integrated trial, prove stream and graph ownership of the prepared
workspace before admission. The diagnostic reuses its staging buffers
within one invocation stream and one captured graph. Interleaved requests
or independently replayed graphs need exclusive workspace ownership or
separate storage. Treat that lifetime check and the live certificate
range contract as prerequisites to any serving timing.

The [layer-five serving adapter](../../benchmarks/results/20261208-ie-026/layer5_staged_live.py)
and [source staging command](../../benchmarks/results/20261208-ie-026/stage_layer5_staged_live.py)
prepare the live no-op/candidate comparison. Staging was checked against
the frozen ai-deploy HyperConnection source. The adapter validates the
entire staged packed result before writing only the focal slice. It uses
invocation-local workspace, rejects graph capture, and requires the
archived stock operand, weight and focal output hashes. M2168 continues
through stock during this serving trial. Three CPU admission tests pass.
The live no-op and candidate waves, peer-wire fidelity and downstream
numerical effect still require a guarded serving run.

The [serving assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_staged_live.py)
compares each of the six waves with its frozen counterpart. It requires
both ranks' staged receipts, compares the four upstream stage histories
and stock up-projection history, and checks full peer response equality.
For candidate waves it reports the change in the post-projection combine
output and selected logprobs. The archived response format does not
contain raw full-vocabulary logits, so this assessor cannot establish the
full-logit gate.

The [live no-op](../../benchmarks/results/20261208-ie-026/a12-layer5-hcup-staged-noop.json) replayed six serving waves from the frozen
layer-five capture. All three solo responses and all three grouped
responses matched exactly, including selected logprobs, top-logprobs
and peer outputs. Both ranks recorded five validated staged executions
without substitution and one M2168 stock bypass. Frozen decoder and
HyperConnection histories matched. This establishes observer fidelity
for this workload. The candidate arm clones only checksum-sealed inputs
using the [candidate staging helper](../../benchmarks/results/20261208-ie-026/stage_layer5_staged_candidate.py).

The [private first-logit observer](../../benchmarks/results/20261208-ie-026/ie026_layer5_first_logits.py)
and [assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_first_logits.py)
extend the installed-runner probe to the paired request panel. The observer
uses per-request logit offsets and exact prompt-end positions. It records
the pre-sampler vocabulary row on rank zero and the head on both ranks.
The assessor verifies private file custody, prompt identity, and exact
probe-off responses before comparing first-completion hashes. The source
stager compiled against the actual pinned candidate GPU runner. The
observer is still unexercised on hardware. Its scope is the first score
row for each request. Decode-wide and speculative verification parity
remain distinct gates.

The [live staged candidate](../../benchmarks/results/20261208-ie-026/a12-layer5-hcup-staged-candidate.json)
sealed ten focal substitutions across both ranks and preserved the
short-peer bypass. Both primary mixed repeats now match solo through
layer-five attention input and the HyperConnection combine output.
The next captured cross-placement difference is layer-five linear
attention output, with all 34 focal blocks differing on both ranks.
The primary grouped peers, focal tokens, text and finish reasons match
their frozen controls. Within the candidate arm, both primary mixed
repeats still differ from solo at 31 of 32 selected scores, from the
first generated token, with a maximum absolute delta of 0.0010658144.
The corresponding no-op maximum was about 0.0007819138. This localizes
the next boundary and leaves end-to-end numerical qualification open.
Reuse the GDN operand/state capture to localize the layer-five linear
attention mismatch inside that boundary.

The [passive GDN run staging helper](../../benchmarks/results/20261208-ie-026/stage_layer5_gdn_run.py)
copies the checksum-sealed, completed probe-off candidate into fresh
scratch. It adds layer five to the existing GDN observation scope and
enables only its history marker. The [GDN assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_gdn_history.py)
requires exact probe-off response and decoder traces, then compares
authenticated focal blocks through QKVZ, BA, convolution, recurrent core,
gate and normalization. It verifies GDN input against the upstream decoder
boundary and leaves the M2168 short-peer geometry in the report as its own
stock-path observation.

The [layer-five passive trace](../../benchmarks/results/20261208-ie-026/a12-layer5-gdn-history.json)
reproduced all six probe-off responses and both decoder traces exactly.
On both ranks and in both M2292 repeats, the GDN input matched solo
through all 34 focal blocks. QKVZ was the first differing operation and
differed in all 34 blocks. BA stayed exact. Post-convolution, recurrent
core, gate and normalized outputs also differed. M2168 reproduced its
own probe-off response and omitted the full-packed post-convolution tap.
The assessor now reports that gap explicitly and requires complete
post-convolution evidence for the primary matched geometries.

The pinned checkpoint gives layer-five QKV and Z the same BF16 weight
geometry as layer four, respectively 8192 × 2048 and 4096 × 2048 before
TP sharding. The staging helper can enable bounded operand retention for
a checkpoint-backed replay. Loaded TP shard identity and exact rounding
remain to be verified for layer five.

The [layer-five QKVZ capture verifier](../../benchmarks/results/20261208-ie-026/verify_layer5_qkvz_capture.py)
compares the raw-capture run against both the passive GDN trace and the
probe-off candidate. It authenticates all twelve packed inputs and the two
native weight descriptors before replay. The
[shared QKVZ replay](../../benchmarks/results/20261208-ie-026/replay_qkvz_family.py)
reconstructs checkpoint rank shards, replays all six stock packed waves
and checks focal history hashes. M2168 is kept as a stock replay control.
Exact comparison and the independent integer-rounding panel use only the
authenticated equal-input placements at M2164 and M2292.

For layer five, the replay also reports disputed words by rank-local Q,
K, V and Z section and counts the affected focal rows. The independent
sample checks up to 32 disputed coordinates per section before evaluating
the tiled comparator. The captured operands and native weight manifests
remain private; the durable receipt records their verified digests.

Reproduce the CPU admission with
`sudo -n python3 -B verify_layer5_qkvz_capture.py <capture> <passive> <candidate>`
on ai-deploy. The root-owned retention files stay mode 0600. For the
guarded, offline GPU pass, the pinned container runs
`python3 -B replay_qkvz_family.py /checkpoint /witness --layer 5 --native --matched-focal --certified-tiled`
after CPU admission and experimental endpoint restoration.

The [admitted layer-five QKVZ capture](../../benchmarks/results/20261208-ie-026/a12-layer5-gdn-qkvz-capture.json)
verified all twelve retained packed operands against their GDN history
and matched every serving response with the probe-off candidate. Both
native weight descriptors were contiguous BF16 [6144, 2048]. The capture
runner restored the experimental endpoint and passed streaming smoke
before the replay acquired its own lease.

The [layer-five checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer5-qkvz-certified.json)
matched all six stock histories and authenticated both loaded rank weights.
Stock packing changed 2,342 BF16 words on rank zero and 2,126 on rank one
across 1,437 and 1,366 focal rows, respectively. Every Q/K/V/Z section had
disagreements, with V the largest on both ranks. Of 128 disputed words
independently adjudicated per rank, seven on rank zero and eight on rank
one matched neither stock result. The installed tiled comparator produced
byte-identical full focal outputs across matched shapes on each rank
and matched all 192 and 190 independently checked words, respectively.
The experimental endpoint passed health and streaming after restoration.

The [plan sealer](../../benchmarks/results/20261208-ie-026/seal_gdn_qkvz_reference.py)
retains M2168 as an exact stock replay while excluding it from live
substitution. The [live stager](../../benchmarks/results/20261208-ie-026/stage_layer5_qkvz_live.py)
reuses the installed focal tiled implementation and its 128 MiB
workspace guard for a layer-five no-op and candidate trial. Its no-op
checks the canonical result then requires the full frozen stock focal
history and unchanged peers. The live candidate remains gated on the
complete no-op run and downstream serving checks.

The [live QKVZ assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_qkvz_live.py)
requires ten sealed readbacks, six exact no-op responses and frozen
decoder and GDN histories. The candidate arm must preserve peer
responses, the short-peer bypass, and stock input, QKVZ and BA traces.
It records downstream differences through GDN and layer five. The
[candidate stager](../../benchmarks/results/20261208-ie-026/stage_layer5_qkvz_candidate.py)
opens a fresh guarded run only from completed and restored no-op
evidence. The CPU tests cover the sealed-mode transition, missing
rank evidence and failed restoration.

The [first QKVZ no-op](../../benchmarks/results/20261208-ie-026/a12-layer5-qkvz-noop-prefix-stop.json)
stopped before the first readback. The earlier HyperConnection guard
correctly rejected an unfamiliar downstream marker. The retry stages
one explicit extension to the complete predecessor-marker set and
checks both sealed layer-five plan hashes and the mode. The prior
layer-four and earlier checks still run. Dry checks against the actual
staged guard accepted the unchanged predecessor, no-op and candidate
marker sets, and rejected an invalid mode and a modified rank plan.
The failed arm restored and the retry uses fresh scratch and its own
guarded lease.

The [corrected serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer5-qkvz-live-noop.json)
passed all six frozen responses and both rank decoder and GDN traces.
Each rank computed and authenticated the canonical candidate in five
waves without changing stock. The M2168 wave remained a stock bypass.
The prepared focal route used 97,514,216 bytes per rank under the
128 MiB workspace guard. Health and streaming smoke passed on the
restored experimental endpoint before the candidate acquired its lease.

The [first-logit run stager](../../benchmarks/results/20261208-ie-026/stage_layer5_first_logits_run.py)
now clones the checksum-sealed probe-off arm into a fresh guarded
experiment, installs the observer on the exact GPU runner, and binds
each capture to its solo or grouped wave. The staged no-op inputs and
Compose render passed on ai-deploy. The probe requires all 248,320
vocabulary entries on rank zero and both 2,048-wide head rows, with
mode-0600 raw artifacts. Live score capture and observer fidelity
remain separate hardware checks.

The [live QKVZ candidate](../../benchmarks/results/20261208-ie-026/a12-layer5-qkvz-live-candidate.json)
authenticated ten focal substitutions across both ranks. In both primary
grouped repeats, post-convolution, recurrent core, gate, normalization and
the full layer-five attention output matched solo. The recorded stock
QKVZ taps still differ because they run before substitution. Peer
responses and the short-peer bypass stayed exact. Focal tokens, text and
finish reasons agreed. Selected scores still differed at 31 of 32
positions from the first generated token, with a maximum absolute
difference of 0.00119464 versus 0.00106581 in the previous no-op.
Layer-five MLP residual and injection are exact, while its input differs
in 28 of 34 blocks. The
[MLP capture stager](../../benchmarks/results/20261208-ie-026/stage_layer5_mlp_capture.py)
extends the existing combine observer to that next boundary.

The shared [HC-up capture assessor](../../benchmarks/results/20261208-ie-026/assess_dense_layer3_hcup_capture.py)
now accepts layer-five MLP capture and reports its first differing
combine operation. It authenticates all six responses, both complete
decoder traces, earlier layer-three QSA, and every retained SiLU
history block. An offline checkpoint replay is admitted only when both
ranks and both primary repeats first differ at HC-up and the capture
runner has restored the experimental endpoint.

The [layer-five MLP capture](../../benchmarks/results/20261208-ie-026/a12-layer5-mlp-hcup-capture.json)
matched all six QKVZ-candidate responses, both decoder traces, and the
earlier layer-three QSA evidence. The MLP combine, normalization, down
projection and SiLU agreed on all focal blocks in both primary mixed
repeats on both ranks. HC-up differed in all 34 blocks and the resulting
combine output differed in 28. This is the same operation family as the
layer-five attention HC-up witness, with a distinct checkpoint weight
and authenticated packed operands. The next replay uses this new
descriptor as a held-out case for the existing exact operator.

The [layer-five MLP checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer5-mlp-hcup-certified.json)
reproduced all six stock packed histories on both ranks. The partitioned
exact operator matched the full focal outputs across the two primary
geometries and the full packed outputs under row reversal. Each rank
matched all 1,110 disputed coordinates and 64 additional independent
checks, with zero mismatches at either geometry. The replay restored
the experimental endpoint and released its lease. The
[live MLP stager](../../benchmarks/results/20261208-ie-026/stage_layer5_mlp_live_run.py)
reuses the staged HC-up implementation for a distinct MLP reference
and preserves the existing layer-five attention hook. Its serving
no-op must reproduce the full packed exact reference and preserve the
frozen wire before substitution.

The shared [staged HC-up assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_staged_live.py)
now admits the MLP witness separately from attention. It requires the
sealed MLP reference, unchanged upstream GDN evidence, complete MLP
combine history, exact peer responses, and the short-peer bypass. The
[candidate stager](../../benchmarks/results/20261208-ie-026/stage_layer5_staged_candidate.py)
requires complete no-op readbacks and restored streaming evidence and
changes only the MLP mode after the prior attention mode is sealed.
The CPU PR plan passed all 44 entries.

The [MLP serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer5-mlp-hcup-live-noop.json)
passed all six frozen responses, both full decoder traces and the
upstream layer-five GDN traces. Both ranks matched the complete sealed
staged projection in each of the five active waves while preserving
stock. The short-peer wave passed its stock bypass. After successful
health and streaming restoration, the separately guarded MLP
substitution arm started from the sealed no-op inputs.

The [layer-five MoE capture stager](../../benchmarks/results/20261208-ie-026/stage_layer5_moe_capture.py)
extends the existing read-only router and shared-expert observer only
after the MLP candidate proves that layer-five MoE output is the first
remaining mismatch on both ranks and both primary repeats. The
[assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_moe_capture.py)
checks exact probe-off wire and decoder histories, rank-specific
weight descriptors, packed operand custody and the actual router
operand against the model boundary. No MoE projection substitution
is enabled by this capture.

The [live MLP HC-up candidate](../../benchmarks/results/20261208-ie-026/a12-layer5-mlp-hcup-live-candidate.json)
authenticated its focal substitutions and preserved the upstream GDN
traces, grouped peers, and short-peer bypass. In both primary repeats
and on both ranks, the full layer-five MLP input is now byte-identical
to solo. The first remaining decoder mismatch is layer-five MLP output,
across all 34 focal blocks. Greedy focal tokens, text and finish reasons
still match. Returned selected scores differ at 30 of 32 positions,
with maximum absolute difference 0.00104424 versus 0.00119464 in the
previous no-op. This leaves numerical serving qualification open and
admits the matching-input MoE diagnostic after endpoint restoration.

The MLP candidate restored the endpoint and passed health and streaming
smoke before the gated MoE capture acquired its lease. The checkpoint
headers confirm that layer five shares layer four's BF16 projection
geometries, with replicated router and scalar gate and the same
column-sharded shared down projection. The
[shared replay inventory](../../benchmarks/results/20261208-ie-026/replay_layer0_moe_projections.py)
extends that descriptor to layer five and independently checks each
loaded rank shard against the checkpoint. It preserves native replay
results for all three projections and withholds intervention plans
for any projection whose matched focal inputs differ.

The [independent CPU MoE certificate](../../benchmarks/results/20261208-ie-026/certify_moe_projection_history.py)
now accepts the matching layer-five layout. It reconstructs each rank's
BF16 checkpoint shard and compares complete correctly rounded focal
blocks against the captured native histories. It reports projections
with unequal focal operands separately. This adjudicates stock
arithmetic independently of the GPU replay and sparse repair plan.
The bounded CPU run is sequenced after native replay and endpoint
restoration.

The [layer-five native MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer5-moe-capture.json)
preserved all six probe-off responses and both full decoder traces.
Both primary grouped repeats have exact router and shared-down inputs on
both ranks. Router outputs differ in 23 focal blocks and shared-down
outputs differ in 34. Shared gate and gate/up outputs remain exact.
Both shared and routed expert outputs differ in all 34 blocks.
The router drift alone cannot establish changed expert membership,
slot order or normalized mixing weights. Compare native selection
readbacks and expert dispatch before attributing the routed difference.

The [native and independent CPU MoE replay](../../benchmarks/results/20261208-ie-026/a12-layer5-moe-replay.json)
reconstructed all three projections from loaded checkpoint shards on
both ranks. With equal focal inputs, stock differed at 27 router
coordinates per rank and at 567 and 592 shared-down coordinates.
The CPU certificate matched the scalar gate at all 2,164 focal rows in
every primary wave. Relative to independent rounding, stock router
outputs differed in 32 solo or 26 mixed blocks, and shared down differed
in all 34 blocks on both ranks. Replaying stock therefore does not by
itself establish exactness. Health and streaming passed after the
native replay restored the endpoint, and the CPU certificate ran
without GPU devices.

The [layer-five route stager](../../benchmarks/results/20261208-ie-026/stage_layer5_native_routes.py)
reuses the existing AITER consume-site observer and binds it to the
whole focal router logit history for every rank and wave. It captures
the actual expert IDs and BF16 weights after inversion of expert-major
ordering. The [route assessor](../../benchmarks/results/20261208-ie-026/assess_layer5_native_routes.py)
requires unchanged probe-off responses and histories before comparing
membership, slot order and weights. That read-only trial is separate
from any live projection substitution.

The [native layer-five route receipt](../../benchmarks/results/20261208-ie-026/a12-layer5-native-routes.json)
preserved all six response wires and both ranks' decoder and MoE traces.
All 2,164 focal rows retained identical eight-expert membership and slot
order. The native kernel consumed differing BF16 mixing weights at only
three rows (470, 1157, 1610), all within the 26 focal rows containing the
27 disputed router projection words in the checkpoint replay. These are
observed route differences. Their downstream contribution and the
independent shared-down contribution still require causal isolation.

The first router-only launch, `ie026-a12-layer5-moe-intervention-hN3NyqoY`,
stopped before reaching layer five. Its cloned Compose file still mounted
the source observation directory and source observer. The existing
exclusive-write guard rejected a layer-two receipt collision. The failed
run appended a partial decoder wave to the source directory. Use the
independent native-route capture, whose six complete decoder waves were
already verified against stock, for subsequent comparisons. The stager
now rebases source mounts into each new arm and verifies the observer and
writable mount anchors. Both replacement arms rendered with existing bind
paths and passed their sealed-input checks.

The first isolated router arm restored the endpoint after the existing
causal-prefix guard rejected the additional marker at layer two. The
updated stager admits exactly the original marker set plus the selected
layer-five arm, checks both replay-derived plan digests, and still passes
the preceding recipe through the original guard. A CPU check against the
actual marker cohort admitted the sealed router recipe and rejected a
changed arm. No layer-five readback was produced by the rejected run.

The [router-only intervention](../../benchmarks/results/20261208-ie-026/a12-layer5-moe-router-intervention.json)
passed five ordered readbacks per rank. It substituted the 27 disputed
router coordinates across the solo and mixed plans. At both mixed
repeats and on both ranks, the expert-wrapper and final MoE histories
remained byte-identical to the untreated mixed control. The grouped
focal still differed from its live solo reference on all 32 selected
scores. The grouped peer selected scores were unchanged. This bounds
the effect of this specific sparse router substitution, while leaving
the separate shared-down and routed-expert execution hypotheses open.
The expert-wrapper tap can already include the shared expert when it is
owned by the fused MoE wrapper. Isolating the routed contribution requires
a tap before that combination.

The pinned AITER path has a pre-combination boundary at the output of
the second `moe_gemm_a16w4` in
`aiter_mxfp4_w4a16_moe.py:aiter_triton_kernel_w4a16_moe_forward`.
The existing per-layer route scope also covers this return. A matched
tap there can bind focal inputs and rank-local routed outputs before
shared addition and downstream TP reduction. The wrapper-level
`experts-output` digest alone cannot distinguish them.

The [shared-down-only intervention](../../benchmarks/results/20261208-ie-026/a12-layer5-moe-shared-down-intervention.json)
passed five ordered readbacks per rank and eliminated all 34 differing
blocks in the shared-expert output. Final MoE differences fell from 34
blocks to three on both ranks and both grouped repeats. Their starts
(448, 1152, 1600) exactly match the blocks containing the three rows
whose native mixing weights differ. All 32 grouped focal selected
scores still differ from solo, and grouped peer selected scores agree
with stock. Block coincidence identifies a sharper causal test, while
the exact row-level source of the remaining final differences is open.

The [native mix-weight plan builder](../../benchmarks/results/20261208-ie-026/plan_layer5_native_weights.py)
authenticated both ranks and mixed repeats, verified unchanged expert
IDs and order, and reduced the next test to 23 BF16 weight words in
those three rows. The private plan SHA-256 is
`f19430b58386ce9f7a22b3a3f9660e23ef7c4ebd1d4b6bf939bddcc8e46e14e2`.
This plan uses the frozen solo weights as a causal intervention in the
mixed path. It is neither a production correction nor a replacement
for an independently qualified canonical router.

The [native consumed-weight intervention](../../benchmarks/results/20261208-ie-026/a12-layer5-native-weights-intervention.json)
cleared the three remaining layer-five MoE blocks on both ranks and both
mixed repeats. All four native readbacks reproduced the complete solo
focal weight vector and preserved peer weights. The pre-substitution
routes and the four untreated responses matched the frozen controls.
This establishes that the 23 consumed BF16 words explain the remaining
layer-five MoE divergence for this witness after the shared-down
correction. It does not qualify a canonical routing implementation.

The first differing sampled decoder row now appears at layer-six
attention output. Layer six uses the sampled-row observer, so the run
does not establish where its full history first diverges. All 32 selected
focal scores still differ from solo. The next discriminator is a
full-history comparison spanning layer-six entry and attention, with
the existing layer-five controls retained.

The [layer-six full-history comparison](../../benchmarks/results/20261208-ie-026/a12-layer6-attention-history.json)
preserved all six frozen wires, all sampled decoder records, and the
layer-five readbacks. In both matched grouped repeats, all 34 layer-six
entry blocks matched solo, while 33 of 34 attention-input blocks and
all 34 attention-output blocks differed on both ranks. The unequal
attention input precedes the GDN call. The pinned checkpoint enables
PLE only at layer two. The next discriminator is the layer-six
attention HyperConnection, including its pending combine operands and
native fused or decomposed dispatch, before attributing defects to GDN.
The short-peer control has a different history at entry and stays
outside that matched-input conclusion.

The [layer-six attention HC receipt](../../benchmarks/results/20261208-ie-026/a12-layer6-attention-hc.json)
preserved all six frozen wires and prior layer-five readbacks. Both
geometries used the decomposed combine path. The pending output and
injection, combined state, normalization, down projection and SiLU
operands matched across all 34 blocks on both ranks. The first
difference was the HC up projection (34 blocks), and 33 blocks remained
different in the attention input. This is another matched-input HC-up
witness. Reuse the staged HC-up arithmetic checks with the authenticated
layer-six checkpoint weight and native operands before any substitution.

The [layer-six HC-up CPU adjudication](../../benchmarks/results/20261208-ie-026/a12-layer6-hc-up-cpu.json)
used captured native operands, the exact pinned checkpoint weight, and
the independent integer BF16 dot reference. All six wires and the
previous HC and decoder traces matched while retaining the operands.
In each rank and repeat, 129 words differed within the first 128 focal
rows. Exact rounding agreed with solo on 69, grouped on 52, and
neither on eight. The short-peer wave stayed outside the matched
reference because it has different upstream operands. This evidence
supports an independent exact comparator for the descriptor. Native
full-span stock replay and device qualification are still required.

The [layer-six native arithmetic replay](../../benchmarks/results/20261208-ie-026/a12-layer6-hc-up-native.json)
reproduced all six stock executions on both ranks, including their
full focal histories. The partitioned exact comparator produced
identical complete focal outputs at M2164 and M2292, preserved its
output under row permutation, and passed 1,908 disputed plus 64
held-out independent integer checks per geometry and rank. It took
about 7.1–7.6 ms per isolated eager projection compared with about
0.12–0.21 ms for stock. This cost and evidence justify a staged
diagnostic comparison. Serving overhead and downstream parity remain
unmeasured for this site.

The [layer-six staged serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer6-hc-up-noop.json)
recomputed the sealed exact comparator at the live projection on both
ranks. All 12 wave receipts passed, including the untouched short-peer
bypass on each rank. Packed comparator digests, stock readbacks, peer
rows, traced histories and the six frozen wires passed. A separate
focal-only candidate can now test downstream causality within the same
witness and resource envelope.

The [layer-six focal-only HC-up candidate](../../benchmarks/results/20261208-ie-026/a12-layer6-hc-up-candidate.json)
restored all 34 attention-input blocks on both ranks in both matched
mixed waves. All 34 attention-output blocks still differed. The
control peer responses remained exact and the short-peer wave retained
its frozen stock result. The primary matched repeats still differed on
31 of 32 selected focal scores. The remaining attention difference
therefore warrants the existing GDN stage and packed-QKVZ observer
under matched full inputs.

The [layer-six GDN observer](../../benchmarks/results/20261208-ie-026/a12-layer6-gdn-history.json)
reproduced all six probe-off wires and both full decoder traces. GDN
inputs and BA agreed at both ranks. QKVZ was the first differing
operation in both matched mixed repeats, with differences in all 34
focal blocks that persisted through the later GDN taps. The observer
authenticated the packed inputs and both loaded BF16 weight
descriptors. Native stock replay and exact QKVZ screening are the next
checks for this previously observed operation family.

The [layer-six QKVZ replay](../../benchmarks/results/20261208-ie-026/a12-layer6-qkvz-certified.json)
reproduced all six stock geometries on each rank. It found 2,416
disputed coordinates on rank 0 and 2,340 on rank 1. The tiled exact
comparator produced identical complete focal outputs across M2164 and
M2292 on each rank and agreed with all 191 and 189 independent sampled
words, respectively, at both geometries. This qualifies the isolated
arithmetic witness and supplies checksums for a serving no-op.

The [layer-six live QKVZ no-op](../../benchmarks/results/20261208-ie-026/a12-layer6-qkvz-noop.json)
passed ten ordered projection readbacks against both sealed rank
plans. All six stock responses, both decoder traces and the GDN
histories were preserved. The short-peer wave remained on stock. The
candidate uses the same sealed inputs with only the layer-six
projection mode changed.

The [layer-six live QKVZ candidate](../../benchmarks/results/20261208-ie-026/a12-layer6-qkvz-candidate.json)
matched the sealed canonical projection readbacks and cleared every
observed downstream GDN block through decoder attention output in both
matched repeats and on both ranks. The QKVZ digest is taken before
substitution and therefore still records the stock difference. The
frozen peer responses and the short-peer wire remained exact. All 32
selected grouped focal scores still differed from solo. The first
sampled decoder difference moved to layer-seven attention output.
Full histories across layer-six MLP and layer-seven attention are
needed before attributing that difference to the attention kernel.

The [layer-six to layer-seven complete-history trace](../../benchmarks/results/20261208-ie-026/a12-layer6-7-boundary-history.json)
preserved all six frozen wires and the preceding GDN evidence. Its
first matched difference is layer-six MLP input, with 31 of 34 blocks
changed on both ranks and repeats. Layer-six attention output, the
MLP residual and the MLP injection all match. The layer-seven
attention input already differs in all 34 blocks. The next capture
uses the existing MLP HyperConnection hooks and bounded operand
retention before investigating layer-seven QSA.

The [layer-six MLP HyperConnection capture](../../benchmarks/results/20261208-ie-026/a12-layer6-mlp-hc-capture.json)
preserved all six frozen responses and the preceding traces. The
combined state, normalization, down projection and SiLU operands
matched on both ranks in both grouped repeats. The up projection
differed in all 34 blocks. Independent checkpoint-backed CPU replay
found 97 disputed words in the first 128 focal rows per rank and
repeat. Exact rounding agreed with solo on 63, grouped on 26, and
neither on eight. This confirms another instance of the HC-up
arithmetic inconsistency under matched inputs.

The [layer-six MLP HC-up native replay](../../benchmarks/results/20261208-ie-026/a12-layer6-mlp-hc-up-native.json)
reproduced all six stock executions on each rank. The exact comparator
produced identical complete focal outputs at both matched geometries
and after row permutation. It passed 1,728 disputed and 64 held-out
integer checks per rank and geometry. The existing staged helper now
accepts the independently sealed MLP site alongside the already tested
layer-six attention site.

The [layer-six MLP HC-up serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer6-mlp-hc-up-noop.json)
passed the sealed candidate and stock readbacks for both matched
geometries, with stock preserved for the short-peer wave. All six
responses, the decoder evidence, the upstream GDN history, and the
prior QKVZ readbacks remained exact. The focal-only MLP intervention
is now admissible under the same frozen controls.

The [layer-six MLP HC-up candidate](../../benchmarks/results/20261208-ie-026/a12-layer6-mlp-hc-up-candidate.json)
cleared all 31 differing MLP-input blocks on both ranks and both
matched mixed repeats. Layer-six MLP output still differed in 33
blocks, and 31 of 32 selected focal scores differed. The upstream
GDN traces, QKVZ readbacks, frozen peer output, and short-peer response
passed. The next passive capture examines the native MoE branches on
those now-matched inputs.

The [layer-six MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer6-moe-capture.json)
preserved all six responses and both complete decoder traces.
Router inputs and shared-down inputs match solo in both grouped
repeats. Router output differs in 16 blocks and shared-down output
in all 34. Shared gate/up and the scalar gate remain exact. The
final MoE output differs in 33 blocks. Native checkpoint replay
now tests the two projection differences and the unchanged scalar
as separate controls within one bounded lease.

The [layer-six MoE checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer6-moe-replay.json)
reproduced every matched native stock output from authenticated
checkpoint weights. Both ranks had 24 differing router coordinates.
Shared-down had 513 and 534 on ranks 0 and 1 respectively. The scalar
gate had zero. This gives bounded independent integer substitution
plans for the differences, while consumed expert IDs and mixing
weights remain a separate native observation.

The [layer-six consumed-route capture](../../benchmarks/results/20261208-ie-026/a12-layer6-native-routes.json)
preserved all six responses and the frozen decoder and MoE traces.
Expert membership and slot order match for all 2,164 focal rows.
Consumed BF16 mixing weights differ only at focal row 2046. The next
intervention corrects the shared-down projection alone under an
explicit site and per-rank sealed plan, while repeating the unmodified
native routing observer. This separates shared-expert effects from
that single routed row.

The [layer-six shared-down candidate](../../benchmarks/results/20261208-ie-026/a12-layer6-shared-down.json)
passed all ten ordered projection readbacks and preserved all twelve
native route receipts. Shared-expert output matched solo across the
full 2,164 rows. The final MoE difference shrank to the single
1984–2048 block containing focal row 2046 on both ranks and repeats.
The independently authenticated native plan contains two BF16
weight changes on that row, under SHA-256
`d96493e688b9b58ae6dc3f4424bdeb5ffffd12cbb7b49aac133e5334ee9d0e7e`.
The next causal check substitutes those two words only.

The [two-weight layer-six intervention](../../benchmarks/results/20261208-ie-026/a12-layer6-native-weight-intervention.json)
cleared the final MoE block and restored complete layer-six decoder
history on both ranks in both matched grouped waves. The four
native readbacks preserved the full peer weight vector and reproduced
the solo focal weights. Both grouped repeats still differ in 30 of
32 selected scores. Full history establishes the next difference at
layer-seven attention input (30 blocks), while layer-seven entry
matches. The next capture targets the attention HyperConnection and
retains its packed replay operands in the same pass.

The [layer-seven attention HC capture](../../benchmarks/results/20261208-ie-026/a12-layer7-hc-up-capture.json)
preserved all six responses and the sealed layer-six GDN readbacks.
Both geometries took the decomposed path. Pending inputs, combine,
normalization, down projection and SiLU matched. Up projection was
first to differ on both ranks and repeats. Integer CPU replay found
74 disputed words in the first 128 focal rows per rank and repeat.
Solo matched exact rounding on 38, mixed on 33, and neither on three.
The same operand capture supplies the full-span native replay.

The [layer-seven native HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer7-hc-up-native.json)
reproduced every stock execution on both ranks. The exact partitioned
comparator preserved the full focal result across the two geometries
and row permutation. Each rank and geometry passed 1,664 disputed and
64 held-out independent integer checks. The staged no-op reuses the
existing HC-up helper with a separate layer-seven plan and verifies
the preceding layer-six GDN and MoE readbacks.

The [layer-seven HC-up serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer7-hc-up-noop.json)
passed both ranks' sealed comparator and stock readbacks across all
six waves, including the short-peer stock bypass. The responses,
decoder histories, preceding GDN captures and two-word MoE readbacks
were preserved. The matched focal-only candidate may now reuse the
same inputs and change only the explicit layer-seven mode.

The [layer-seven HC-up candidate](../../benchmarks/results/20261208-ie-026/a12-layer7-hc-up-candidate.json)
restored complete attention-input parity in both matched mixed
repeats and both ranks. All 34 attention-output blocks and all
32 selected focal scores still differ from solo. Peer responses and
the short-peer stock wire remained exact. The new QSA capture uses
the existing internal observation points and retains the bounded
packed QKV witness in the same pass.

The [layer-seven QSA capture](../../benchmarks/results/20261208-ie-026/a12-layer7-qsa-qkv-capture.json)
preserved all six frozen wires. The packed QKV projection was the
first unequal stage in both matched mixed waves on both ranks, despite
equal focal inputs and the same fused path. All 34 raw-QKV blocks
differed. Independent exact arithmetic over the first 64 focal rows
found 43 disputed words on rank zero and 31 on rank one. Solo and
mixed each matched 33 disputed words across both ranks. Neither matched
the remaining eight. Full-span stock reproduction and certified
candidate screening are separate gates.

The [layer-seven native QKV replay](../../benchmarks/results/20261208-ie-026/a12-layer7-qsa-qkv-native.json)
reproduced the full frozen stock history on both ranks. The certified
comparator matched independent exact checking on all 2,164 focal
rows per rank and geometry, with identical bytes across the two
packed placements. The final isolated GPU-event samples were
2.47–2.65 ms certified and 0.37–0.39 ms stock. These samples exclude
preparation and do not measure serving overhead. The next live
discriminator is a sealed no-op to validate the placement and
readback before any focal substitution.

The first live QKV no-op attempt (`ie026-a12-layer7-qkv-noop-GCqtFXGt`)
stopped at the layer-two HC causal-prefix guard before returning any
witness outputs. The new activation marker matched the guard's
`*intervene-enabled` glob. The revised staging uses a separate
diagnostic marker and leaves the frozen marker set and guard intact.

The corrected [layer-seven QKV live no-op](../../benchmarks/results/20261208-ie-026/a12-layer7-qkv-noop.json)
preserved all six response bodies and the full frozen decoder and QSA
traces. Each rank matched five sealed full packed readbacks after the
stock-value writeback, with the held-out 2168-row wave taking the
stock bypass. Candidate launch remains gated on restoration and a
fresh isolated preflight.

The [layer-seven focal QKV serving substitution](../../benchmarks/results/20261208-ie-026/a12-layer7-qkv-candidate.json)
equalized effective QKV, the attention result, and the complete
attention output across matched solo and grouped placements on both
ranks. The original raw QKV retained all 34 differences. The first
remaining sampled divergence moved to layer-seven MLP input. Both
grouped peers, the held-out short-peer response, and within-geometry
repeats passed. Focal tokens, text and finish reason matched, but all
32 selected scores still differed. Maximum absolute focal score
difference increased from 0.0003211 to 0.0010499 on this panel.
The result isolates the QKV cause for this attention site and leaves
end-to-end score parity open.

The [layer-seven MLP HyperConnection capture](../../benchmarks/results/20261208-ie-026/a12-layer7-mlp-hc-capture.json)
preserved all six wires and the frozen decoder and QSA records.
Combine, normalization, down projection and SiLU matched across
M2164 and M2292 on both ranks. Up projection was first to differ in
all 34 focal blocks, with 32 blocks still differing at MLP input.
This adds a distinct MLP checkpoint descriptor to the existing
HC-up failure family. The retained operands support independent
checkpoint-backed replay before any live substitution.

The [layer-seven MLP native HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer7-mlp-hcup-native.json)
reproduced each stock result and full captured history. The existing
partitioned comparator passed full focal invariance, row permutation,
and independent dot-product checks on both ranks. Serving qualification
uses the same staged HC-up helper with a site-specific immutable plan.

The [layer-seven MLP HC-up serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer7-mlp-hcup-noop.json)
passed all six waves on both ranks. The sealed candidate and stock
readbacks, held-out bypass, six responses, and preceding QSA
and decoder traces stayed exact. The matched substitution can
proceed after endpoint restoration and a fresh preflight.

The [layer-seven MLP HC-up focal substitution](../../benchmarks/results/20261208-ie-026/a12-layer7-mlp-hcup-candidate.json)
restored the complete MLP input on both ranks and matched waves.
The first remaining full-history difference is the MLP output
(31 of 34 blocks). The sparse sampled decoder trace first differs
at layer-eight attention input, so the full-history evidence
controls localization. Both grouped peers and the short-peer
control stayed exact. All 32 selected focal scores still differ
from the candidate's solo arm, with a 0.001004 maximum absolute
difference. Focal tokens, text, and finish reason matched.

The [layer-seven MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-capture.json)
preserved all six frozen wires and both QSA and decoder histories.
Across both matched repeats and ranks, equal operands reached the
router, shared-down and shared scalar gate. Their outputs differed
in 23, 34 and one block respectively. Shared gate/up remained exact.
The experts and final MoE output differed in 31 blocks. The
checkpoint-backed inventory will determine which stock projections
replay and which qualify for an independent exact arithmetic check.

The [layer-seven MoE checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-replay.json)
reconstructed the loaded BF16 weights, including the separate input
column shards, and replayed each frozen projection on both ranks.
It found 30 disputed router coordinates and one scalar-gate
coordinate per rank, plus 477 and 525 shared-down coordinates on
ranks zero and one. All comparisons use identical focal inputs.
The sealed exact plans retain the disputed coordinates for a
matched intervention. They do not by themselves establish routing,
expert, or serving parity.

The first joint MoE serving no-op stopped on the M2292 scalar-gate
plan. Stock in that geometry already matched the independently
rounded reference, so the plan had zero updates. The generic
mutation guard rejected that extent. The scoped layer-seven retry
accepts an identity plan only after validating the packed operand and
both stock and exact output digests. Other mutation guards stay intact.

The corrected [joint layer-seven MoE no-op](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-joint-noop.json)
validated 15 sealed readbacks per rank, including the zero-update
grouped scalar gate. All six wire responses, preceding QSA,
raw MoE projections and decoder histories matched the frozen run.
The same plans are ready for a joint causal serving comparison.

The [joint layer-seven MoE substitution](../../benchmarks/results/20261208-ie-026/a12-layer7-moe-joint-candidate.json)
equalized the three effective projections and the shared, expert
runner, and final MoE outputs across both matched grouped repeats
and ranks. The next sampled difference is layer-eight attention
input. Peer and short-peer response controls passed. Focal tokens,
text and finish reasons agree, with 30 of 32 selected scores still
differing and maximum absolute difference 0.0002545. This closes
the measured layer-seven MoE boundary only.

The [layer-eight attention HyperConnection capture](../../benchmarks/results/20261208-ie-026/a12-layer8-attention-hc-capture.json)
preserved all six frozen wires and the prior MoE and QSA traces.
The matched ranks and repeats agreed through pending operands,
combine, normalization, down projection and SiLU. The up projection
was the first difference, in 34 blocks, with 31 differing blocks
at the GDN input. The [independent CPU replay](../../benchmarks/results/20261208-ie-026/a12-layer8-hcup-cpu.json)
adjudicates the retained BF16 samples with the exact checkpoint
reference. Full native replay remains a separate gate.

The [layer-eight native HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer8-hcup-native.json)
reproduced all six stock histories per rank. The partitioned exact
comparator matched the full focal output across geometries and row
permutation and passed the independent disputed and held-out checks.
The staged layer-eight serving site reuses the same sealed helper and
preserves the preceding layer-seven MoE and attention evidence.

The [layer-eight attention HC-up serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer8-attention-hcup-noop.json)
passed six waves per rank. It preserved the frozen decoder and
wire records, the held-out bypass, and the preceding layer-seven
MoE and QSA traces. The focal-only comparator can be tested after
verified endpoint restoration.

The [layer-eight attention HC-up substitution](../../benchmarks/results/20261208-ie-026/a12-layer8-attention-hcup-candidate.json)
restored the complete GDN input in both matched mixed waves on both
ranks. The GDN output is the first full-history difference, in all
34 blocks. Peer and short-peer wire controls passed. Focal tokens,
text and finish reason agree, with all 32 selected scores still
different and maximum absolute difference 0.001656. This localizes
the next check inside GDN on authenticated equal inputs.

The [layer-eight GDN capture](../../benchmarks/results/20261208-ie-026/a12-layer8-gdn-capture.json)
preserved all six wires and the prior numerical traces. With exact
inputs and BA on both ranks, packed QKVZ was the first difference in
all 34 focal blocks, preceding convolution and recurrence. Those
downstream differences therefore cannot establish independent
state-update defects. Both captured inputs and the rank-local QKVZ
weight receipts are sealed for stock and certified replay.

The [layer-eight native QKVZ replay](../../benchmarks/results/20261208-ie-026/a12-layer8-qkvz-native.json)
reproduced all six frozen stock histories per rank, with 2,278 and
2,009 disputed focal coordinates on ranks zero and one. The installed
certified comparator produced identical full focal outputs at M2164
and M2292. All 189 independent checks per rank and geometry passed.
The serving comparator retains its separate workspace guard and
no-op fidelity gate.

The [layer-eight QKVZ serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer8-qkvz-noop.json)
passed five sealed readbacks and six downstream waves per rank,
including the held-out stock bypass. Frozen serving responses,
decoder and GDN histories, and preceding attention and MoE
evidence matched. The live tiling stayed within the 128 MiB
planned workspace guard. The exact focal substitution is gated
on endpoint restoration.

The first layer-eight QKVZ candidate stopped at Compose parsing.
The stage command replaced the layer-eight no-op key with the
already present layer-six key. No diagnostic container started.
The original endpoint passed health, inference, reasoning, tool,
and streaming restoration checks. The retry preserves both keys
and validates the rendered Compose configuration before launch.

The [layer-eight focal QKVZ substitution](../../benchmarks/results/20261208-ie-026/a12-layer8-qkvz-candidate.json)
restored all measured post-projection GDN stages and the entire
attention output on both ranks and matched waves. The retained raw
stock QKVZ still differs in all 34 blocks. The first remaining
full-history difference is the layer-eight MLP input in 32 blocks,
which the sparse decoder sample misses until layer nine. Peer and
short-peer responses stayed exact. All 32 selected focal scores
still differ even though tokens, text and finish reason match.

The [layer-eight MLP HC trace](../../benchmarks/results/20261208-ie-026/a12-layer8-mlp-hc-capture.json)
preserved the six frozen wires, decoder trace, and upstream GDN
and QKVZ readbacks. On equal operands, the MLP up projection was the
first difference on both ranks, in 34 blocks. The MLP input differed
in 32 blocks. The [exact CPU receipt](../../benchmarks/results/20261208-ie-026/a12-layer8-mlp-hcup-cpu.json)
adjudicates the retained disputed words using the native checkpoint
weight. Full-stock and certified native replay are staged.

The [layer-eight MLP native HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer8-mlp-hcup-native.json)
reproduced all six stock histories per rank and passed the
existing exact comparator's full focal, row-permutation,
disputed-word, and held-out checks. The staged serving gate
also verifies that the preceding GDN and sealed QKVZ output
remain intact.

The [layer-eight MLP HC-up serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer8-mlp-hcup-noop.json)
passed all six waves per rank. The frozen outputs, decoder and
GDN histories, QKVZ readbacks, and held-out bypass were exact.
The matched focal substitution is gated on restoration.

The [layer-eight MLP HC-up focal substitution](../../benchmarks/results/20261208-ie-026/a12-layer8-mlp-hcup-candidate.json)
made the MLP input byte-identical to solo in both selected waves
on both ranks. The first remaining full-history difference is
the layer-eight MLP output, in 31 blocks per wave per rank.
This identifies the next capture boundary. It does not qualify
integrated parity.

The [layer-eight MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer8-moe-capture.json)
preserved six frozen response wires and both ranks' decoder histories.
With identical operands, the router and shared-expert down projection
differed in 22 and 34 blocks respectively, in both matched repeats
on both ranks. Shared gate/up and the scalar gate matched exactly.
The final MLP output differed in 31 blocks. This independently
reproduces two projection failure mechanisms at a new site and
narrows the checkpoint-backed replay to the router and shared-down.

The [layer-eight checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer8-moe-replay.json)
reproduced all captured stock projection cases on both ranks. The
bounded exact plans cover the router and shared-expert down
projection at both matched geometries. The scalar gate was
stock-invariant, so it needs no substitution for this witness.

The first layer-eight joint candidate stopped on the final grouped
submission. The retained layer-two observer saw 2164 rows where
the frozen schedule requires 2292, before the corresponding
layer-eight intervention. Eight readbacks per rank were retained
from the three solo waves and the first matched grouped wave.
This is a scheduling-gate failure and yields no complete candidate
result. The original endpoint returned HTTP 200 and passed the
restoration stream check. A fresh run uses the same sealed no-op
source and strict schedule checks.

The one complete matched grouped wave from that interrupted run
has exact focal histories at both effective projections, the
shared result, and the layer-eight MLP output on both ranks.
The first remaining decoder trace difference is layer-nine
attention output on both ranks. The repeated-wave result and
the complete wire gate still require a successful run.

The [completed layer-eight joint candidate](../../benchmarks/results/20261208-ie-026/a12-layer8-moe-candidate.json)
repeated the causal result in both matched M2292 waves on both
ranks. Both effective projections, the shared and combined expert
outputs, and the final MLP output matched solo across the focal history.
The strict wire and preceding GDN/QKVZ checks passed. The first remaining
sampled decoder difference is layer-nine attention output.

The [layer-nine passive GDN trace](../../benchmarks/results/20261208-ie-026/a12-layer9-gdn-history.json)
preserved all six frozen wires, preceding layer-eight readbacks,
and the existing decoder fields. The full focal history exposes
33 unequal GDN input blocks on each rank in both matched repeats.
The sparse decoder sample missed those input differences. QKVZ
differs in 34 blocks, but the unequal input prevents attributing
the layer-nine failure to QKVZ. Localize the upstream difference
with full layer-nine entry and attention HyperConnection histories.

The first layer-nine attention capture preserved the frozen wires
and upstream traces. In both matched repeats on both ranks, its
full entry, pending output, and pending injection matched solo.
The decoder attention input still differed in 33 blocks. The
capture omitted internal combine stages because the model-side
observer did not forward layer-nine history into the combine hook.
The harness now forwards that history and retains the strict stage
inventory check. The first differing internal operation is still open.

The [full layer-nine attention trace](../../benchmarks/results/20261208-ie-026/a12-layer9-attention-hc-capture.json)
preserved the six frozen responses, the preceding MoE and GDN
traces, and the decoder comparisons. In both matched repeats on
both ranks, entry, pending operands, combine, normalization,
down projection, and SiLU matched exactly. The up projection
was the first unequal stage, in all 34 focal blocks. The combine
output and GDN input differed in 33 blocks. This reproduces the
attention HC-up failure family at layer nine with identical operands.

The [layer-nine native HC-up replay](../../benchmarks/results/20261208-ie-026/a12-layer9-hcup-native.json)
reproduced all six stock histories per rank. The partitioned exact
screen passed the matched focal output and invariance checks on both
ranks. Private intervention plans remain in guarded scratch. This
qualifies the isolated arithmetic witness and still requires a no-op
and a live substitution to establish causality at this site.

The [layer-nine HC-up serving candidate](../../benchmarks/results/20261208-ie-026/a12-layer9-hcup-candidate.json)
equalized the combine output and full GDN input on both ranks in both
matched repeats. The six response controls and upstream evidence passed.
The retained GDN traces show QKVZ differing in 34 blocks despite equal
inputs, with BA exact. All 32 focal selected-token scores still differ,
with maximum absolute difference 0.0008600742. This directly identifies
a second layer-nine operation for the existing QKVZ assurance path.

The [layer-nine native QKVZ replay](../../benchmarks/results/20261208-ie-026/a12-layer9-qkvz-native.json)
reproduced all six captured stock histories per rank from the pinned
checkpoint. The tiled certified candidate matched focal output digests
across M2164 and M2292 and matched all 190 independently checked words
per rank at both geometries. This qualifies the isolated witness.
Serving no-op and substitution evidence remain open.

The [layer-nine QKVZ serving substitution](../../benchmarks/results/20261208-ie-026/a12-layer9-qkvz-candidate.json)
passed the sealed readbacks and six-wave controls. Both matched repeats
on both ranks equalized post-convolution, recurrent core, gated Z,
normalization, and the full decoder attention output. The QKVZ trace
continues to record the raw stock projection before substitution.
The first remaining full-history mismatch is the layer-nine MLP input,
with 32 differing blocks. The sparse sample misses this boundary.

The [layer-nine MLP HC-up candidate](../../benchmarks/results/20261208-ie-026/a12-layer9-mlp-hcup-candidate.json)
closed the MLP input, leaving 31 unequal output blocks on both ranks.
The [MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer9-moe-capture.json)
preserved the frozen wires and localized independent router, shared-down,
and scalar-gate differences on identical inputs. The
[checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer9-moe-replay.json)
reproduced every retained stock case and built bounded plans for all three
projections. The scalar gate requires one solo update and a checked identity
plan at M2292 on both ranks. Live substitution remains unqualified.

The [layer-nine joint MoE candidate](../../benchmarks/results/20261208-ie-026/a12-layer9-moe-candidate.json)
equalized all three effective projections, the shared and combined
expert results, and the final MLP output in both matched waves on
both ranks. All six response controls and 15 readbacks per rank passed.
The first remaining sampled decoder difference is layer-ten attention
output. The full operand history at layer ten has yet to be checked.

The combined layer-ten [HyperConnection](../../benchmarks/results/20261208-ie-026/a12-layer10-attention-hc-capture.json)
and [GDN](../../benchmarks/results/20261208-ie-026/a12-layer10-gdn-history.json)
capture preserved all six frozen responses and preceding layer-nine traces.
On both ranks in both matched repeats, entry and all HyperConnection
stages through SiLU were exact. HC-up was the first difference in all
34 blocks, and all 34 GDN input blocks differed. QKVZ and BA cannot
be independently adjudicated on these unequal operands.

The [layer-ten QKVZ substitution](../../benchmarks/results/20261208-ie-026/a12-layer10-qkvz-candidate.json)
passed all six frozen response checks. The sealed focal QKVZ readbacks
agreed and downstream GDN stages through the full attention output were
exact in both matched repeats on both ranks. The observer records raw stock
QKVZ before substitution. The first remaining full-history difference is
at the layer-ten MLP input in 32 blocks.

The layer-ten [MLP HC-up intervention](../../benchmarks/results/20261208-ie-026/a12-layer10-mlp-hcup-candidate.json)
closed the MLP input on both ranks while 34 MLP output blocks still
differed. The [MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer10-moe-capture.json)
and [checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer10-moe-replay.json)
reproduced equal-input divergence in the router and shared-down
projection. The scalar gate was stock-invariant in this witness.
The bounded plans cover both affected projections at M2164 and M2292.

The [layer-ten joint MoE candidate](../../benchmarks/results/20261208-ie-026/a12-layer10-moe-candidate.json)
equalized both effective projections, the shared and combined expert
outputs, and the final MLP output in both matched repeats on both ranks.
The sealed readbacks and six frozen response controls passed. The first
remaining sampled decoder difference is layer-eleven attention output.

The combined layer-eleven [HyperConnection](../../benchmarks/results/20261208-ie-026/a12-layer11-attention-hc-capture.json)
and [QSA](../../benchmarks/results/20261208-ie-026/a12-layer11-qsa-capture.json)
trace preserved all six frozen responses and preceding layer-ten evidence.
Both matched repeats on both ranks first differed at HC-up in all 34
blocks. The HyperConnection output and the input to fused QSA disagreed
in 33 blocks. The QSA projections require an equal-input witness before
their independent contribution can be assessed.

The [layer-eleven HC-up substitution](../../benchmarks/results/20261208-ie-026/a12-layer11-hcup-candidate.json)
closed all 33 QSA input differences on both ranks in both repeats.
Raw packed QKV still differed in all 34 output blocks. The
[operand capture](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-retention.json)
preserved all six responses and the complete QSA and decoder traces.
The [checkpoint-backed replay](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-native.json)
reproduced stock and certified invariant output for all 2,164 focal
rows per rank. The [serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-noop.json)
preserved all six frozen responses and verified five eligible output
readbacks per rank.

The [live QKV substitution](../../benchmarks/results/20261208-ie-026/a12-layer11-qkv-candidate.json)
equalized effective QKV and every observed downstream QSA stage through
the attention output in both matched waves on both ranks. The grouped
peer and short-peer control were unchanged. The focal greedy text, token
IDs and finish reason agreed, while 31 selected-token logprobs differed
by up to 0.001718. The first remaining sampled decoder difference is
the layer-eleven MLP input. Endpoint restoration and experimental lease
release passed.

The [layer-eleven MLP trace](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hc-capture.json)
preserved all six frozen responses and the prior QSA readbacks.
On both ranks and both matched repeats, all stages through SiLU
agreed. HC-up first differed in 34 blocks, and the MLP input
differed in 33. The first native replay hit the 2,048-coordinate
diagnostic limit and restored the endpoint. The retry checks the
count before allocating indices and permits up to 4,096 coordinates
for this site alone (`e0c5edbb`). The original replay and restoration
logs remain in their own scratch directory.

The [bounded retry](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hcup-native.json)
reproduced the six stock observations per rank. The exact comparator
matched across both layouts and row permutation. Independent checks
covered 2,519 disputed and 64 held-out words per rank and layout.
The [live no-op](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hcup-noop.json)
preserved all six responses and the frozen QSA evidence. The
[serving substitution](../../benchmarks/results/20261208-ie-026/a12-layer11-mlp-hcup-candidate.json)
made the full MLP input exact in both grouped repeats on both ranks.
The first remaining full-history difference is at the MoE output.
This is a separate equal-input mismatch and leaves end-to-end
serving parity open.

The [layer-eleven MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-capture.json)
preserved all six wires and both decoder traces. With the three
projection inputs bitwise equal, 18 router, 34 shared down-projection,
and one scalar-gate block differed on each rank in both grouped
repeats. The upstream shared gate/up projection remained exact.
The [checkpoint replay](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-replay.json)
reproduced the stock outputs and generated bounded plans for all three
projections. The scalar-gate plan applies one solo update and checks an
identity plan at M2292 on each rank.

The [joint no-op](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-noop.json)
preserved all six frozen responses and passed 15 projection readbacks
per rank. The [joint candidate](../../benchmarks/results/20261208-ie-026/a12-layer11-moe-candidate.json)
equalized the effective router, shared down projection, scalar gate,
shared output, routed experts, and final MLP output in both matched
repeats and ranks. Layer-twelve attention input is now the first
sampled decoder mismatch. The two placements returned identical
greedy tokens, text, and finish reason, but all 32 selected-token
logprobs differed by up to 0.000621. The experimental endpoint was
restored, and all seven focused MoE CPU checks passed in the pinned
image with GPUs hidden.

The [layer-twelve passive attention trace](../../benchmarks/results/20261208-ie-026/a12-layer12-attention-hc-capture.json)
preserved all six responses and the preceding layer-eleven MoE and
QSA controls. Entry, pending output and injection, and the combine
stages through SiLU matched in both grouped repeats on both ranks.
HC-up independently differed in 34 blocks and its output differed
in 32 blocks at the attention input. This extends the recurring HC-up
signature to layer twelve. The capture establishes the first
difference for this witness. Checkpoint replay and held-out numerical
checks determine whether the existing exact comparator applies.

The [layer-twelve operand retention](../../benchmarks/results/20261208-ie-026/a12-layer12-hcup-retention.json)
passed the passive trace and all six response controls. The
[checkpoint-backed HC-up comparator](../../benchmarks/results/20261208-ie-026/a12-layer12-hcup-native.json)
matched both layouts and passed 1,580 disputed and 64 held-out exact word
checks in each rank and shape. The
[serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer12-hcup-noop.json)
preserved the frozen responses and upstream evidence. The
[serving candidate](../../benchmarks/results/20261208-ie-026/a12-layer12-hcup-candidate.json)
then equalized all 2,164 attention input rows on both ranks in both
grouped repeats, while the attention output still differed in all 34
blocks. The greedy output matched. All 32 selected-token logprobs
still differed by up to 0.000988 in the measured panel. An equal-input GDN
trace is required to separate projection effects from state or later
attention arithmetic.

The [equal-input layer-twelve GDN trace](../../benchmarks/results/20261208-ie-026/a12-layer12-gdn-history.json)
identified packed QKVZ as the first differing stage in all 34 blocks
in each grouped repeat and on both ranks. The input and separate BA
projection were exact. Convolution, recurrent output, Z gating and
normalization all subsequently differed. Those downstream differences
require another matched comparison after correcting QKVZ before they
can be attributed to independent defects. All six frozen responses
and upstream traces passed.

The [layer-twelve QKVZ operand capture](../../benchmarks/results/20261208-ie-026/a12-layer12-qkvz-capture.json)
matched all six responses and the complete passive trace. The
[checkpoint-backed replay](../../benchmarks/results/20261208-ie-026/a12-layer12-qkvz-native.json)
reproduced stock and found 2,199 and 2,207 disputed words on ranks
zero and one. The certified comparator used tiles of at most 512
rows and a planned workspace of 164,606,412 bytes per rank. It matched
across M2164 and M2292 and passed all 191 and 189 independently
checked words per layout on the respective ranks. This verifies the
projection reference on the sealed witness. Serving state and output
parity still require the live substitution.

### Verification refresh at the layer-twelve QKVZ no-op

At `f4e52f2f4e6dc5012ebe3c86268307d060cc2172`, control-plane
validation passed for all 52 overlays, 118 test entries, and eight
tracked upstreams. The documentation link audit resolved 783
relative file references in the numerical assurance guides and
performance catalog. The source-side MHM audit verified all 146
path/blob mappings and the 65 first-parent commits in the pinned
source history. Repeat these checks at the final review revision.

The [layer-twelve QKVZ serving no-op](../../benchmarks/results/20261208-ie-026/a12-layer12-qkvz-noop.json)
preserved the six frozen responses and passed five sealed readbacks per
rank. The [live substitution](../../benchmarks/results/20261208-ie-026/a12-layer12-qkvz-candidate.json)
made post-convolution, recurrent core, gating, normalization and the full
attention output exact across both matched repeats and ranks. The
observer retains the raw stock QKVZ history before substitution. The
first remaining full-history difference is the MLP input in 31 blocks.
A sparse decoder sample instead first detected layer-thirteen attention
input. This is a concrete false negative for sparse-only attribution.
The grouped peer and short-peer control passed. Focal greedy output
agreed, while 30 selected-token logprobs differed by up to 0.0003885.

The [layer-twelve MLP HC-up candidate](../../benchmarks/results/20261208-ie-026/a12-layer12-mlp-hcup-candidate.json)
closed the full MLP input mismatch while 33 MoE output blocks still
differed. The [equal-input MoE capture](../../benchmarks/results/20261208-ie-026/a12-layer12-moe-capture.json)
found 18 differing router blocks and 34 shared down-projection blocks
in each matched repeat on both ranks. The scalar gate and shared
gate/up projection matched. The [checkpoint-backed replay](../../benchmarks/results/20261208-ie-026/a12-layer12-moe-replay.json)
sealed the two affected sites and kept the scalar gate on stock.
Treat the layer-eleven scalar-gate difference and layer-twelve identity
as distinct checkpoints for the same operation family. The presence
of one affected projection does not admit substitutions at its peers.

The [layer-twelve joint MoE no-op](../../benchmarks/results/20261208-ie-026/a12-layer12-moe-noop.json)
passed all six frozen responses and ten readbacks per rank. The
[joint substitution](../../benchmarks/results/20261208-ie-026/a12-layer12-moe-candidate.json)
equalized both effective projections and the final MoE output.
The first remaining sampled difference is layer-thirteen attention
input. All 32 selected-token logprobs still differed, with a maximum
absolute difference of 0.00042325. The original experimental endpoint
passed restoration checks and the lease was released.

### Packaged concurrency admission

The layer-eleven and layer-twelve interventions use sealed focal row
placements and preserve peer controls. The installed certified prefill
module still admits an exclusive marked request. Its weight cache is
keyed by site name and the current manifest binds one loaded weight per
site and rank. Extending that route to multiple checkpoint layers needs
layer-specific weight identity. Extending it to concurrent requests
also needs scheduler-owned row mapping and a verified cache producer
contract. The focal placement and operand receipts in this ledger are
experimental controls for those requirements.

A useful first packaged discriminator would bind one verified
descriptor to scheduler-owned focal rows and compare solo and grouped
execution against the independent reference. Include a relocated
focal request, unchanged peer output, foreign-owner and stale-producer
negative controls, and a matched stock arm. This can test the packaged
admission mechanism before adding more projection sites. Whole-model
logprob, graph replay and performance gates remain open.

The existing [canonical QSA projection scope](../../upstream/vllm-qwen4-engram/radiance_qsa_backend.py)
already binds an allowlisted request to scheduler query starts and
logical positions. Its [reference bundle resolver](../../benchmarks/conformance/src/qwen_r9700_lab/qsa_reference_bundle.py)
also checks padding and graph mode. Reuse this admission boundary
for the first grouped certified projection experiment. The
[verifier lineage validator](../../benchmarks/conformance/src/qwen_r9700_lab/verifier_state_lineage.py)
checks ownership and producer/consumer evidence at verifier rows.
It is a separate control for cache-consumption experiments. The
first projection-only trial can use a fresh prefill and explicitly
require no cached-prefix consumption. The existing resolver and
lineage test modules passed nine CPU checks in total.

The grouped certified-prefill package built offline from `ca41f8f7`.
The first guarded TP2 run, `ie026-grouped-tp2.pZCzNv4E`, passed
startup smoke and manifest admission. Its test driver received zero in
the waiting gauge while the engine was paused and stopped before
admitting a pair. This run supplies no grouped projection evidence.
The staged follow-up, `ie026-grouped-admission.6Fonct3G`, uses the
existing sealed paired-admission helper against the same pinned image.
Its only runtime source mounts are the diagnostic admission helper and
the scheduler hook generated from the installed scheduler. Its
certified projection implementation comes from the packaged image.

The paired-admission follow-up recorded a real 31-row, two-request
eager prefill. The marked 15 rows began at offset zero. The independent
exact checks passed at QKV and GDN on both ranks. The check and
certified focal response matched including token scores, and the peer
response matched across stock, check and certified arms. The focal
stock and certified score wires differed. In the relocation arm the
worker sorted the 15-token focal prompt ahead of the 16-token peer
regardless of scheduler admission order, so the offset check correctly
stopped the run. The matching-length follow-up preserves distinct
token histories and uses admission order only to break the runner's
equal-length tie. See the [first-slot receipt](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-first-slot.json).

The [matched relocation receipt](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-both-slots.json)
verifies the same distinct pair of 15-token prompts with the marked
request at offsets 0 and 15. The independent arithmetic agreed at both
sites on both TP2 ranks at both offsets. Each mode reproduced both
request wires across offsets. The peer wire matched across modes.
Stock and certified emitted the same focal token, with different
scores. This is an eager, fresh-prefill, one-output-token result with
deterministic diagnostic admission. The matched solo comparison and
cached, graph, natural-admission and broader serving gates are open.
The [driver](../../benchmarks/results/20261208-ie-026/check_qwen4_packaged_grouped_prefill.py)
and maintained paired-admission helper preserve the relocation procedure.

The [matched solo comparison](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-solo-parity.json)
reproduced the marked request's token and reported scores in solo
and grouped execution, at both offsets, for each of stock, check and
certified modes. The peer wire matched across all grouped arms.
The result covers one deterministic greedy token, with the same prompt
in each arm and the same two-site opt-in image. Longer prefill
geometries, independent held-out requests and cached or speculative
continuations still need separate evidence.

The [128-token held-out receipt](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-heldout128.json)
preserves a larger negative control. The two admitted histories had
128 tokens each. Exact QKV/GDN checks held on both ranks and at both
offsets. The peer wire and each grouped focal wire were invariant to
relocation. Solo-to-grouped preserved the greedy token but changed its
log probability by 0.32802 in stock and 0.13409 in both certified
arms. Retain this counterexample when interpreting the 15-token pass.
A matched boundary capture must compare the focal operands entering
the certified sites and earlier layer outputs before attributing the
remaining difference to arithmetic after either projection.

Separately, the grouped gate now requires the installed worker's
computed-prefill counts, full prefill lengths and live prefill flags
to agree with the existing position and span checks. CPU controls
reject an initial chunk shorter than its request, prior computed
tokens and a non-prefill row. This source hardening postdates the
128-token image and therefore still needs a packaged run.

The [observer comparison](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-operands.json)
kept all solo, focal and peer response fields byte-equivalent to the
metadata-guard control. Across both ranks, both offsets and all three
modes, the full focal input and output fingerprints differed between
solo and grouped at both packed projection taps. The certified
arithmetic operates on different inputs in this witness. An exact
projection implementation alone cannot establish end-to-end equality
here. Locate the earliest differing producer with the maintained
decoder-boundary observer, using worker-owned rows for the 128-token
witness and checking the observer-off response again.

The [held-out decoder boundary trace](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-decoder-boundary.json)
matched the prior observer-off responses for all modes. The first
sampled difference on both ranks and at both offsets is layer 0
MLP input. Decoder entry, attention input and attention output match.
Both 64-row blocks of the focal history differ at MLP input. The
first differing operation is therefore bounded by the attention output
and MLP input taps. Inspect the residual and injection entering the
layer-0 MLP HyperConnection combine, then its normalized input,
projections and gate if those incoming operands match.

A [bridge trace](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-hc-bridge.json)
preserved the reference responses and matched the residual and injection
entering layer 0 MLP HyperConnection combine, as well as the combined
residual leaving it. Its MLP input still differed in both focal blocks
on both ranks and at both offsets. The next guarded trace observes
normalization, down projection, SiLU, up projection and gate mix
inside that specific combine call. The stager checks the pinned model
and HyperConnection source fingerprints before adding the taps.

The [internal HyperConnection trace](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-hc-internal.json)
preserved the frozen wires. The combined normalization matches between
solo and grouped. The low-rank down projection is the first changed
tensor, on both ranks and in both 64-row blocks at both offsets. This
measurement covers native eager M128 and M256 on gfx1201. Different
modern batch shapes require their own reference. The historical
M1/M1418 one-row accumulation result does not establish the order
used in this witness. Retain the original full packed projection
outputs and exact normalized operands before evaluating a repair.

The [checkpoint-backed exact HC-down comparison](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-hc-down-exact.json)
reconstructed the loaded packed weight and bound it to each capture.
All focal normalized BF16 inputs matched. Stock solo and grouped
differed in 8 low-rank words in each of four rank/placement comparisons.
The independent integer-certified 34,816-word reference differed
from solo in 27 low-rank words and from grouped in 25. Injection and
padding matched throughout. Exact round-to-BF16 is a distinct
canonical reference for this descriptor. A causal test can substitute
only the verified focal low-rank words and check peer and injection
integrity, then resample downstream boundaries before deciding on a
live arithmetic implementation.

The [sealed HC-down causal replay](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-hc-down-causal.json)
applied the independent low-rank values in 18 authenticated rank/arm
cells. Peer and injection words were unchanged, and all six peer
response wires reproduced. The instrumented check arm now matches
through layer-0 MLP input; the first remaining difference is its MLP
output on both ranks and at both offsets. With stock downstream
projections the same-token solo/grouped logprob gap decreased from
0.32802 to 0.00498. With certified downstream projections the greedy
token changed between solo and grouped, so the emitted logprob values
describe different tokens. This establishes layer-0 HC-down causality
and exposes a separate MLP difference. The sealed replacement is a
diagnostic, not a qualified live implementation. Reuse the existing
layer-0 MoE branch taps to separate the router, shared expert and
routed expert before choosing another intervention.

The [held-out MoE branch trace](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-moe-branches.json)
matched the causal run's responses. Layer-0 MoE input, router output and
shared-expert gate matched at both offsets on both ranks. The shared
gate/up projection is the first observed differing tensor on the
shared branch. Shared down projection and shared-expert output differ
downstream. Routed-expert arithmetic was not observed. This differs
from the earlier large-prefill witness and requires a separate
checkpoint-backed comparison of the shared gate/up operation before
testing a repair.

The [shared gate/up exact comparison](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-shared-exact.json)
reconstructed both TP2 weight shards from the pinned checkpoint and
matched the installed weight fingerprints. At both offsets, identical
focal inputs produced 21 different stock BF16 words on rank 0 and
19 on rank 1. The independent certificate checked all 65,536 words
per rank. Stock M128 disagreed with this reference at 29 and 20 words,
and M256 at 25 and 27 respectively. Both ranks' exact focal words and
packed controls are sealed separately for a guarded substitution.

The [combined HC-down and shared gate/up intervention](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-shared-causal.json)
matched the layer-0 shared down projection, shared-expert output and
combined MLP output on both ranks and at both offsets. All 18 shared
substitutions passed the packed control and peer-word checks. The six
peer response wires remained exact. The first observed difference
moved to layer 1 attention input. Stock downstream mode kept its greedy
token and a 0.00566 solo/grouped emitted logprob gap. The certified
downstream arms still disagreed on the greedy token. Whole-model
serving parity remains open. The two independently actionable
descriptors now have captured operand/weight references. Screen the
existing exact backends on both descriptors before extending the live
policy beyond the sealed diagnostic.

The [layer-one PLE bridge trace](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-ple-bridge.json)
preserved the joint-correction responses exactly. The tensor entering
PLE matched across solo and grouped arms. The PLE result was the first
changed boundary on both ranks and at both offsets, before the
attention HyperConnection. The subsequent guarded trace uses the same
verified PLE source as the earlier long-prefill investigation and adds
bounded fingerprints for token IDs, lookup, dequantization, KV
projection, gate and short convolution on the 128-token witness.

The [PLE operation trace](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-ple-ops.json)
preserved the joint-correction wires at both offsets. Token IDs,
embedding lookup and dequantized projection inputs matched. The first
unequal output was the layer-1 PLE KV projection on both ranks and
both offsets. This reproduces the same projection family observed in
the earlier large-prefill investigation. It supplies no evidence of
Engram lookup corruption in this witness. A bounded private capture
now binds the native packed projection inputs and outputs to their
loaded weight digest for checkpoint adjudication.

The first sealed PLE intervention attempt completed serving but emitted
zero PLE substitution receipts. Inspection found that the generated
source imported the helper without invoking it. This is an invalid
intervention attempt. The corrected stager inserts the call between
the packed capture and KV output observer. The retry preflight checked
the generated AST for the call and its position, and the result grader
requires all 18 substitution receipts.

The [linked PLE reference replay](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-ple-causal.json)
passed all 18 substitution guards and preserved all six peer responses.
With the layer-0 corrections retained, solo and grouped execution
matched through the PLE output. The first remaining difference was
layer-1 attention input on both ranks and at both offsets. All three
modes still chose different solo and grouped greedy tokens. The stock
downstream arm also lost the prior same-token result after exact PLE
substitution. The canonical arithmetic is validated at this isolated
site and still fails the integrated contract.

The Qwen3.8 held-out joint GDN evidence has a distinct open boundary
between the matching layer-one GDN return and the decoder layer output.
It provides a useful cross-generation comparison for separating
projection batch sensitivity from recurrent-state repair. Preserve
the verified joint GDN intervention and its frozen verifier wire.
Capture the residual, post-attention normalization and MLP boundaries
before choosing any new Qwen3.8 intervention.

The [Qwen3.8 held-out layer-one downstream trace](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer1-mlp-bridge.json)
preserved the corrected serial response, frozen MTP response and
both raw traces at the retained position-12 witness. Layer-one GDN
and the fused post-attention normalization's inputs matched on both
ranks. Its output was the first measured difference, ahead of the
MLP. Final logits still differ. The prior [fixed-row normalization
screen](../../benchmarks/results/20261208-ie-026/qwen38-committed22-layer1-fixed-row.json)
describes a related descriptor at a different position. The new
capture path preserves the normalized result and returned residual
separately so the existing replay can test the exact position-12
operands without inferring equality across witnesses.

### Qwen3.8 held-out layer-1 normalization replay at position 12

The corrected serial and frozen native MTP captures retained their archived wire behavior. The hidden operand, residual, and weight words match on both ranks. The added residual matches too. Exactly one normalized BF16 word per rank differs at M=4 versus M=1. The position-17 replay tool now accepts these paired private captures directly. Its installed native IR control reproduced the discrepancy, including when the focal row moved to the end of the original packet. Explicit and fixed-row FP32 repeated the difference. Explicit and fixed-row FP64 matched the CPU high-precision reference over the complete exercised panels on both ranks, including the eight-row extension. The rounded-residual negative changed 2,791 focal words.

The supported conclusion is an independent normalization defect on this held-out witness and a reusable isolated FP64 comparator. No scoped serving substitution or integrated parity has been established here. See [the raw numerical and timing receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-norm12-replay.json).

The [live held-out normalization intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-norm12-causal.json)
restored the serial MLP input and output on both ranks. The two unmarked
wires, scheduler counts, initial trace, peer normalization rows and
returned residual passed the frozen checks. Layer 2 is now the first
unequal decoder layer on both ranks. Its GDN input, QKVZ, B/A and
convolution history, weight and bias fingerprints match the serial
arm. The first measured unequal operation is the split convolution,
which points back to the previously qualified convolution replay
method. Full logits remain unequal. The original experimental
endpoint passed restoration and the lease was released.

The [held-out layer-two convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer2-native-conv.json)
preserved both frozen serving traces byte for byte. Identical consumed
operands produced 2,658 and 2,672 different BF16 words out of 5,120 on
ranks 0 and 1. The existing native replay reproduced all four stock
rank and mode outputs. The single-row R4D candidate matched every
verifier word and preserved the serial logical next convolution state
on both ranks. This isolates the same dispatch-dependent convolution
difference at a second held-out site. Its effect on live recurrence
and full logits is still open. The experimental endpoint passed
health, chat, reasoning, tool and streaming checks after restoration.

The [live layer-two convolution correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer2-conv-live.json)
matched the full observed split convolution and its logical cache
update on both ranks. Earlier corrected layers and the frozen outer
wire controls held. The first remaining difference is the layer-two
recurrent core on both ranks, and full logits remain unequal. The
serial effective-entry capture is bound to the new live trace. A
matching verifier-state capture is required before attributing the
new difference to recurrence arithmetic or proposing another joint
substitution. The experimental endpoint passed restoration checks and
the research lease was released.

The [paired layer-two recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer2-recurrent-native.json)
authenticated the effective entry state and matching convolution and
gate operands on both ranks. Serial and verifier outputs differed by
663 and 997 BF16 words out of 3,072. Both native traces replayed
exactly. The isolated verifier row entered with the serial state and
matched the full verifier output and next state exactly. Independent
FP64 evaluation reproduced the serial output with rounded beta and
the verifier output with unrounded beta, as in the earlier witnesses.
Neither FP64 model substitutes for native state bitwise. The existing
R4D recurrence is the next scoped live candidate. Full decoder and
logit parity remain unqualified. Both jobs restored the experimental
endpoint and released the research lease.

The [live joint layer-two recurrence correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer2-joint-live.json)
matched all eight observed GDN stages and the layer-two decoder output
against the normalized verifier on both ranks. The guarded R4D output
and next state passed their native oracles, and both unmarked controls
matched. Layer 3 is now the first unequal decoder boundary and raw
logits remain unequal. The historical layer-three attention observer
can distinguish this witness from the earlier position-21 cache and
attention result before any further repair. All 45 registered CPU PR
entries passed on this revision before receipt publication. The
experimental endpoint passed restoration and its research lease
was released.

The [held-out layer-three attention shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-attention-fidelity-stop.json)
was rejected at the strict frozen trace gate. The verifier wire and
raw trace, serial wire, and both decoder traces matched. The serial
raw full-logit hashes changed at each of the four observed positions
on both ranks, including the position before either intervention.
Other raw receipt fields matched. Within the rejected run, QKV and
attention-core inputs and the FP8 cache prefix matched on both ranks.
The single-row paged shadow matched the serial attention-core output
from either arm, while grouped core output differed. This is the
same diagnostic signature as the earlier attention case, but this
pair cannot qualify a repair until the serial logit fidelity issue is
resolved. The endpoint was restored and the lease was released.

The [sealed observer-off repeat](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-observer-off-fidelity.json)
reproduced the original serial raw logits at all four positions on
both ranks. The attention-observed run differed at all eight
rank-position checks against both observer-off runs, while the
captured hidden states, decoder traces and scored wire responses
agreed. This makes the attention observer configuration the next
discriminator. The pair does not isolate the effect of passive hooks
from the extra paged replay. Retain the strict full-logit gate and
check passive serial taps without the replay before changing the
serving path. The experimental endpoint was restored and its lease
was released.

The [passive-only serial attention run](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-passive-fidelity.json)
matched all eight frozen full-logit hashes, the decoder traces and
the wire. Its QKV, core and output stage fingerprints also matched
the earlier serial shadow run. Together with exact verifier fidelity
in that run, this supports a guarded verifier-only paged intervention
using the passive serial trace as its reference. The serial shadow
configuration remains rejected. This result does not establish the
mechanism that changed its logits. The experimental endpoint passed
restoration checks and the research lease was released.

The [verifier-only paged attention intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer3-paged-causal.json)
matched the serial attention-core and output-projection fingerprints
on both ranks. Peer attention rows, the preceding raw trace and both
unmarked wires passed. Decoder equality now holds through layer 3.
The layer-4 GDN split convolution remains the first measured mismatch
despite matching projection and consumed-operand fingerprints. This
is another occurrence of the previously isolated convolution family.
Full logits remain unequal. The experimental endpoint passed
restoration and its lease was released.

The [layer-four native convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer4-native-conv.json)
passed both frozen trace checks. Identical consumed operands yielded
2,699 and 2,583 differing BF16 words out of 5,120. All four native
rank and mode outputs replayed exactly. The single-row R4D candidate
matched every verifier word and preserved the logical convolution
state. Both verifier recurrence captures were authenticated during
the same paired run. A live serial candidate and matching serial
recurrence capture are still required to qualify the next boundary.
The experimental endpoint was restored and its lease released.

The [live layer-four convolution and native recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer4-recurrent-native.json)
matched the verifier convolution in serving and authenticated matching
effective entry states and gate operands. The live recurrent outputs
differed in 774 and 483 of 3,072 BF16 words. Isolated replay reproduced
both native paths, and the verifier row initialized with the serial
state matched the grouped output and next state on both ranks. Live
joint recurrence and full-logit parity remain open. The experimental
endpoint passed restoration and its research lease was released.

The [live joint layer-four recurrence correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer4-joint-live.json)
matched all eight measured GDN stages, the recurrent next-state oracle,
and the decoder output through layer 4 on both ranks. The unmarked
controls and endpoint restoration passed. Layer 5 is the first unequal
decoder boundary. Its GDN module input already differs even though
QKVZ, B/A, Z and the consumed convolution operands match. The split
convolution differs independently. The input boundary and convolution
should be diagnosed separately. Full logits remain unequal.

The [paired layer-five replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer5-native.json)
passed both frozen traces. Split-convolution stock outputs differed
by 2,723 and 2,606 BF16 words, while single-row R4D matched verifier
output and preserved serial logical state on both ranks. Input
normalization differed by one BF16 word per rank despite matching
operands and added residual. A 100-digit direct-distance reference
placed that word nearer the verifier value. The row-fixed FP64
candidate disagrees with the existing CPU tensor-cast reference for
that focal output and remains unqualified on this witness. Resolve the
candidate's actual word directly before proposing a canonical live
normalization route. Endpoint restoration and lease release passed.

The [live layer-five normalization and convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer5-recurrent-native.json)
matched the full verifier normalization row, the GDN input and the
split-convolution result on both ranks. With matching effective entry
states and gate operands, recurrence outputs differed by 756 and 559
BF16 words out of 3,072. Isolated replay reproduced both native arms.
The verifier row initialized with the serial state matched its grouped
output and next state exactly. The result supports the scoped R4D
recurrence candidate. Integrated decoder and full-logit parity remain
open. The experimental endpoint was restored and its lease released.

The [joint layer-five live run](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer5-joint-live.json)
matched all eight measured GDN stages and the recurrent next-state
oracle on both ranks. Decoder equality extends through layer 5 on
the held-out position-12 witness. Layer 6 and full logits still differ.
Both frozen outer controls and endpoint restoration passed. The
research lease was released. The registered CPU PR suite passed all
45 entries at `4dcda7bf`.

The [bounded successor cohort](../../benchmarks/results/20261208-ie-026/qwen38-holdout-successor-family.json)
preserved both frozen wires, full-logit traces and decoder traces.
The first measured difference in layer 6 is split convolution on both
ranks. At layers 8–10 the GDN module inputs already differ, but every
site retains identical consumed convolution histories, weights and bias.
A combined operand capture can test all eligible convolution sites in
one pass. Claims about recurrence and later decoder boundaries still
require their own matched operands. The experimental endpoint was
restored and the lease was released.

The [layer-six native split-convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer6-native-conv.json)
preserved both frozen traces and authenticated the verifier recurrence
capture. With identical consumed operands the stock outputs differed
by 2,573 and 2,719 BF16 words. Single-row R4D matched every verifier
word and preserved the serial logical state on both ranks. The next
check is the live serial recurrence after fixing only the convolution.
The experimental endpoint passed restoration and its lease was released.

The [live layer-six convolution and recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer6-recurrent-native.json)
matched the split-convolution outputs in serving. The effective entry
state, normalized bias and gate operands matched on both ranks, while
the recurrence output differed by 402 and 479 of 3,072 BF16 words.
The native verifier row replayed exactly from the serial entry state,
including its next-state update. Both guarded runs restored the
experimental endpoint. Joint live parity remains open.

The [live joint layer-six result](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer6-joint-live.json)
matched all eight measured GDN stages and the recurrent next-state
oracle on both ranks. The first unequal decoder boundary is now
layer 7, a full-attention layer in the pinned checkpoint inventory.
Full logits still differ. Both frozen controls passed, and the
experimental endpoint was restored with its research lease released.

The [live layer-seven paged intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer7-paged-causal.json)
matched the serial attention core and output projection on both ranks.
The earlier layer-three intervention receipt, three peer attention
rows, preceding raw trace, and unmarked wires passed. Decoder equality
extends through layer 7. Layer 8 remains the first unequal boundary,
and full logits still differ. The experimental endpoint was restored
and its research lease released.

The [layer-eight paired capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer8-capture.json)
preserved both frozen wires and raw full-logit and decoder traces.
The normalization operands, normalized output, and added residual
matched exactly. Current values, convolution history, weights and
bias also matched. Split-convolution outputs still differed by 2,630
and 2,712 BF16 words on ranks 0 and 1. Verifier recurrence inputs and
state were captured in the same pass. Endpoint restoration passed.

The [native layer-eight convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer8-native-conv.json)
reproduced all four stock rank and mode outputs. Single-row R4D matched
every verifier value and preserved the serial logical convolution state
on both GPUs. This qualifies the isolated candidate on the authenticated
row. Live recurrence and decoder parity remain open. The experimental
endpoint was restored and the lease was released.

The [live layer-eight convolution intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer8-live-conv.json)
matched the verifier convolution and preserved the preceding corrected
decoder layers. Both unmarked controls matched the stock wire. The
recurrence inputs and effective entry state matched on both ranks,
yet the native outputs differed by 509 and 685 of 3,072 BF16 words.
The normalized bias had the same values with different storage dtypes.
This isolates a recurrence mismatch after the convolution correction.
The original experimental endpoint passed its restoration checks.

The [isolated layer-eight recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer8-recurrent-native.json)
reproduced the native grouped and serial controls. The first grouped
row in isolation matched the grouped output and next state exactly
when supplied the authenticated serial entry state, on both ranks.
The experimental endpoint passed restoration. Joint live validation
and downstream decoder and full-logit parity remain open.

The [joint layer-eight live run](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer8-joint-live.json)
matched all eight measured GDN stages and the recurrent next-state
oracle on both ranks. The held-out position-12 decoder matches through
layer 8. Layer 9 and full logits still differ. The original experimental
endpoint passed its smoke checks and the lease was released. The GPU
run produced intact captures, and the CPU grader was rerun after adding
layer 8 to its command-line choices.

The [layer-nine and layer-ten observer](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-10-successor.json)
reused the verified joint layer-eight serial trace and reproduced the
frozen verifier wire, logits, and decoder traces. On both ranks, layer
9 first differs at split convolution despite matching consumed operands.
Layer 10 already receives a different module input, although its
consumed convolution operands still match. The experimental endpoint
passed restoration and the lease was released. The CPU grader needed
its existing stager import and was rerun against the saved captures.

The [paired private operand capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-10-operands.json)
distinguishes the consumed current value from the history, weight and
bias fingerprints. Layer 9 matched every operand and differed at 2,662
and 2,674 BF16 words. Layer 10 matched history, weight and bias, but its
current value differed on both ranks. The initial CPU grade correctly
rejected that comparison. The revised grader preserves both findings
and admits only layer 9 to the isolated same-operand replay.

The [native layer-nine convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-native-conv.json)
reproduced both stock modes on both ranks. Single-row R4D matched
the verifier exactly and preserved the serial logical convolution
state. The experimental endpoint passed restoration. A guarded live
convolution-only run then began with paired recurrence observers.

The [live layer-nine convolution correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-live-conv.json)
matched the verifier split output. Its recurrence inputs and effective
entry state matched on both ranks, but native recurrence still differed
by 522 and 627 of 3,072 BF16 words. The paired verifier preserved its
frozen response, raw logits, decoder and GDN traces. Endpoint
restoration passed, and the isolated recurrence replay was admitted.

The [isolated layer-nine recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-recurrent-native.json)
reproduced the native grouped and serial controls. The first grouped
row matched the verifier output and next state exactly from the serial
entry state on both ranks. The endpoint passed restoration, and guarded
joint validation began using the same frozen controls.

The [joint layer-nine live run](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer9-joint-live.json)
matched all eight measured GDN stages and the recurrent next-state
oracle on both ranks. Decoder equality extends through layer 9 on the
held-out position-12 witness. Layer 10 is the first unequal decoder
boundary and full logits still differ. The original endpoint passed
restoration. The layer-ten serial capture reuses the retained verifier.

The [layer-ten serial-only capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer10-operands.json)
preserved the corrected serial control and reused the existing verifier
bundle. With parity through layer 9, the current value now matches
along with the other convolution operands on both ranks. Stock split
convolution still differs by 2,726 and 2,683 words. The experimental
endpoint passed restoration, and native replay was admitted.

The [native layer-ten convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer10-native-conv.json)
reproduced both stock modes exactly on both GPUs from separate serial and
verifier captures. Single-row R4D matched the verifier and preserved the
serial logical state. Endpoint restoration passed. A new guarded live
run applies only the layer-ten convolution intervention and captures the
paired recurrence for comparison.

### Held-out family qualification

The position-16 family receipts above already provide the all-site
replay and live grading pattern. Their operand and state references
are specific to position 16. The position-12 witness has its own
matched-input convolution and recurrence evidence and separately
verified normalization and paged-attention interventions. For the
next set of GDN sites, reuse the family capture and replay in a bounded
cohort. Bind each site's consumed current value, history, and logical
entry state. Retain distinct classifications for a matched-input
arithmetic difference and a difference inherited from an earlier
site. The position-16 parity result applies within its recorded row
and boundaries, and the position-12 result has its own full-logit gate.


The held-out position-12 receipts distinguish the matched-input
recurrence defect from downstream divergence. Counts below are BF16
output words out of 3,072 per rank, after the convolution correction.
Both ranks match the effective recurrence operands and entry state
at each site.

| GDN layer | Rank 0 differing words | Rank 1 differing words | First unequal decoder layer after both corrections | Full logits |
| --- | ---: | ---: | ---: | --- |
| 8 | 509 | 685 | 9 | Differ |
| 9 | 522 | 627 | 10 | Differ |
| 10 | 421 | 647 | 11 | Differ |
| 12 | 399 | 815 | 13 | Differ |

These results support reusing the same convolution and recurrence
comparators across compatible GDN sites. The effective operands at
later layers can still change with upstream corrections. Keep
per-site operand and state checks, plus the independent attention
and full-logit controls, when widening the trial.

The [live layer-ten convolution correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer10-live-conv.json)
matched the verifier's convolution output. Recurrence inputs and entry
state matched on both ranks. Native recurrence still differed by 421
and 647 of 3,072 BF16 words. The verifier preserved its frozen wire,
logits, decoder and GDN traces. The endpoint passed restoration and
the isolated recurrence replay was admitted.

The [native layer-ten recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer10-recurrent-native.json)
reproduced the stock controls and matched the verifier output and
next state from the serial entry state on both ranks. The original
endpoint passed restoration. The first joint staging attempt stopped
before GPU admission because the grader path table lacked layer 10.
The corrected stager uses the authenticated paired grade.

The [joint layer-ten live run](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer10-joint-live.json)
matched all eight GDN stages and the recurrent next-state oracle on
both ranks. Decoder equality extends through layer 10 on the held-out
position-12 witness. Layer 11 is the first unequal decoder boundary
and full logits still differ. The original endpoint passed restoration,
admitting the passive full-attention capture at the next boundary.

The [layer-eleven attention capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer11-attention.json)
preserved both frozen response and decoder traces. QKV, attention core
inputs, and logical FP8 cache matched on both ranks. The grouped
attention core output differed, while verifier-side paged single-row
replay matched the serial core exactly. Endpoint restoration and lease
release passed. This supports testing the existing focal paged
intervention at layer 11 under the same ownership guards.

The [live layer-eleven paged intervention](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer11-paged-causal.json)
matched the serial attention core and output projection on both ranks.
The existing layer-three and layer-seven intervention receipts, peer
rows, preceding raw trace, and unmarked wires passed. Decoder equality
extends through layer 11 on the held-out position-12 witness. Layer 12
is the first unequal boundary and full logits still differ. The
original endpoint passed restoration, admitting the layers 12–14 cohort.

The held-out witness now repeats the same matched-input recurrence
mechanism at layers 8, 9 and 10. After convolution correction, their
stock serial recurrence outputs differ from the grouped verifier by
509/685, 522/627 and 421/647 BF16 words across the two ranks,
respectively. Each isolated verifier replay matches the focal next
state from the serial entry state, and each scoped joint substitution
passes live. Cohort observations report history, weight and bias
fingerprints first. A matched-input causal claim additionally requires
the consumed current value, gate operands and effective entry state.

### Held-out GDN cohort after layer 11

The [paired position-12 cohort](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer12-14-cohort.json)
reproduced the frozen wire, decoder and logit traces for serial and
speculative verification on both ranks. Layer 12 matches at GDN entry,
QKVZ and B/A. The first measured inequality is at split convolution
on both ranks. The retained convolution fingerprints cover history,
weights and bias. Byte-level fidelity of the current operand remains
to be verified before attributing the difference to arithmetic.
Layers 13 and 14 differ at GDN entry, so this cohort cannot establish
independent defects at those sites. The original experimental image
passed restoration smoke and the guarded lease was released.

The [authenticated operand receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer12-14-operands.json)
establishes identical current operands, history, weights and bias
at layer 12 in the serial and verifier arms. The layer differs in
2,669 and 2,676 of 5,120 BF16 output words on ranks 0 and 1. Layers
13 and 14 use different current operands in this matched request.
Their later mismatches do not establish an independent arithmetic
effect. Both capture arms reproduce their frozen traces, and the
original experimental endpoint passed restoration smoke.

The [native replay receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer12-native-conv.json)
reproduces the stock serial and verifier outputs on both ranks. A
single-row R4D convolution matches the verifier on all 5,120 words
per rank, and its next convolution state matches the logical stock
next state. This qualifies the isolated convolution substitution for
this witness. The paired live run applies it only to the authenticated
focal row and captures the subsequent recurrence. It must verify the
unchanged preceding decoder layers and the frozen verifier trace.

The [paired live convolution correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer12-live-conv.json)
preserves decoder parity through layer 11 and matches the verifier's
layer-12 convolution output. With the same packed QKV, gates, effective
bias and entry state, the recurrence differs in 399 and 815 of 3,072
BF16 output words across the two ranks. The next state also differs.
The [native recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer12-native-recurrent.json)
reproduces the verifier packet, isolates its first row, and reproduces
the verifier's output and next state starting from the serial entry.
This repeats the previously verified convolution and recurrence
mechanisms at a new layer. The combined live intervention and full
logit parity remain separate gates.

The [combined position-12 grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer12-joint-live.json)
verifies recurrence and decoder parity through layer 12 on both ranks.
Layer 13 is the first unequal decoder boundary and full logits still
differ. The already collected successor taps in the same run show that
layer 13 matches at GDN entry, QKVZ and B/A on both ranks and first
differs at split convolution. Its history, weight and bias fingerprints
match. Layer 14 still receives a different input. This narrows the
next investigation to the same convolution family without another
passive launch. A native arithmetic claim at layer 13 still requires
the consumed current operand. The joint run restored the original
experimental endpoint and released the lease.

The [serial-only operand capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer13-14-operands.json)
matched the frozen joint-run serial traces and reused the authenticated
verifier frames without a second model load. Layer 13 consumed identical
current values, history, weights and bias and differed in 2,670 and 2,646
of 5,120 BF16 output words on ranks 0 and 1. Layer 14 still consumed
different current values. The run restored the experimental endpoint.
This reuse strategy preserves arithmetic attribution for the first
mismatch while avoiding a redundant speculative arm.

The [layer-13 convolution replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer13-native-conv.json)
reproduces both captured paths and preserves the serial next convolution
state while matching the verifier's output. The subsequent
[live convolution correction](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer13-live-conv.json)
leaves 596 and 724 of 3,072 BF16 recurrence output words different on
the two ranks with identical effective operands and entry state.
The [native recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer13-native-recurrent.json)
reproduces the verifier packet and its focal output and next state
from the serial entry on both ranks. The joint live test is a separate
gate. No full-logit parity is established by these layer-13 receipts.

The [combined layer-13 live grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer13-joint-live.json)
confirms decoder parity through layer 13 on both ranks and moves the
first decoder mismatch to layer 14. Full logits still differ. The
retained layer-14 taps match at GDN entry, QKVZ and B/A, then differ
at split convolution. Current-input authentication remains a separate
gate. The original experimental endpoint passed restoration.

The [layer-14 operand grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-operands.json)
authenticated identical current inputs, convolution history, weights and
bias on both ranks at position 12. The stock serial outputs differed from
the retained verifier in 2,681 and 2,629 of 5,120 words. Independent FP64
arithmetic matched the verifier on every word. The [isolated native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-native-conv.json)
reproduced both stock paths and showed that the single-row comparator can
match the verifier and preserve the stock serial next state on both ranks.
Live combined behavior at layer 14 remains outside that isolated evidence.

The [fresh Qwen4 certified cache producer gate](../../benchmarks/results/20261208-ie-026/qwen4-certified-cache-producer.json)
observed a cold marked 2,177-token producer and an unmarked consumer
with exactly 2,176 cached tokens. Token IDs, text and finish reason
matched. Logprobs differed, so the strict gate failed. The wire comparison
alone cannot attribute this difference to stored state, the consumer's
execution geometry, or the arithmetic path taken by the unmarked arm.
Preserve the witness and compare raw logits with matched execution
geometry and authenticated per-rank cache state before drawing that
conclusion.

The [matched cache controls](../../benchmarks/results/20261208-ie-026/qwen4-certified-cache-matched-consumers.json)
show two repeatable effects on the fixed 2,177-token prompt. Stock
cold and stock resume already disagree on first-token logprobs.
The certified and stock producers also leave distinguishable effects
in their unmarked consumers at the same 2,176-token cache hit. Each
producer's repeated consumer matched all wire fields exactly. The cold
arms differ as well. Every comparison preserved token IDs, text and
finish reason. The strict logprob gate remains failed. The matched
cache-hit result warrants comparison of the producer blocks and their
first consuming operations on both ranks.

The [layer-2 Qwen4 page capture](../../benchmarks/results/20261208-ie-026/qwen4-cache-page-fidelity.json)
used the scheduler's 2,176-token recurrent checkpoint for the producer
and the live pre-copy source column for the consumer. The observer
preserved every measured wire digest and cache-hit count. On both ranks,
recurrent and convolution page bytes matched from write to restore-source
read within each arm, and matched across the stock and certified arms.
The strict first-token logprob difference persisted. This rules out a
difference in the observed layer-2 source pages on this fixture. Other
GDN layers, attention caches and post-copy or downstream execution remain
outside this measurement. The first observer attempt selected a null
table column and was superseded by the scheduler-bound capture.

The [four-layer prefix capture](../../benchmarks/results/20261208-ie-026/qwen4-cache-depth-fidelity.json)
preserved observer-off wire digests and reproduced the strict logprob
difference. Every sampled recurrent and convolution source page matched
its own producer write on both ranks. Stock and certified page contents
matched at layer 2 and differed for both tensor kinds at layers 4, 24
and 38. The difference is present when the producer writes the page.
On this fixture the sampled restore reads preserve it. The first
differing operation and the isolated effect of any one page on logits
remain open. The next targeted localization is the layer-3 attention
path and the input to layer 4.

The [layer-3 QSA trace](../../benchmarks/results/20261208-ie-026/qwen4-cache-qsa-fidelity.json)
preserved wire parity with the observer disabled. All eight sampled
input rows matched across the two producers on both ranks. The first
sampled difference was the packed QKV output at the certified projection
boundary. The sampled selector rows matched. Query and output projection
rows differed, and both ranks had differing attention outputs at the
2,175 checkpoint row and 2,176 continuation row. The stock and certified
recurrent page difference again appeared at layer 4 with exact write/read
parity in each arm. The projection is a concrete causal intervention
point. A projection-only arm and a GDN-only arm are needed to separate
their effects and determine whether a matched producer/consumer arithmetic
contract restores strict logits. This trace does not establish a universal
holdout guarantee or attribute every logit difference to QSA.

The [projection isolation run](../../benchmarks/results/20261208-ie-026/qwen4-cache-projection-isolation.json)
held stock wire outputs exact across all three arms and repeated each
cache consumer exactly. Certifying only main QKV or only GDN QKVZ
changed both cold and resumed wire hashes relative to stock. Neither
single-projection arm reproduced the combined arm. The strict logprob
gate failed in each arm. Both projection routes can independently
change the observed output on this witness. A correction aimed at
stock-wire equivalence therefore needs to address both effects or
retain the stock producer for prefix reuse. Any separate canonical
numerical contract still requires its own full qualification.

The [live layer-14 convolution arm](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-live-conv.json)
matched the verifier convolution and preserved the earlier corrected
decoder boundaries. At position 12 the recurrent core differed in
575 and 588 of 3,072 BF16 words on ranks 0 and 1. The paired verifier wire
and captured convolution, gates, recurrence parameters and effective
entry state all authenticated. The experimental endpoint passed its
restoration smoke.

The [combined layer-14 live grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-joint-live.json)
preserved the unmarked stock brackets and matched every measured GDN
stage on both ranks at held-out position 12. The serial and retained
verifier decoder traces agree through layer 14. Layer 15 is the first
different decoder boundary on both ranks, and raw full logits still
differ. This live result builds on the
[exact isolated recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer14-native-recurrent.json)
from the serial entry state. It preserves the earlier witness and does
not qualify the committed output or packet rollover at position 12.
The next passive attention capture uses the existing layer-11 hook
architecture, with both arms bound to the position-12 fixture.

The [layer-15 live paged substitution](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer15-paged-causal.json)
matched the serial attention core and output projection on both ranks,
preserved the peer attention rows and earlier decoder boundaries, and
moved the first decoder difference to layer 16 at held-out position 12.
Raw full logits still differ. The experimental endpoint passed restoration.
The passive layers 16–18 capture uses the corrected verifier as its
control so downstream differences can be distinguished from the first
unequal GDN operation.

The [passive layers 16–18 grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer16-18-cohort.json)
preserved both frozen wires and both ranks' raw traces. At layer 16,
GDN input, packed projections, and the recorded convolution history,
weight and bias match. The split convolution is the first unequal
stage on both ranks. Layers 17 and 18 receive different GDN inputs.
The original endpoint has passed restoration. Layer 16 still needs
the direct current-operand capture before isolated arithmetic replay.

The [paired layer-16 operands](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer16-operands.json)
authenticated equal current values, history, weight and bias on both
ranks. Serial and grouped convolution output differed at 2,666 and
2,758 of 5,120 BF16 words respectively. FP64 arithmetic rounded to the
grouped words exactly. The [native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer16-native-conv.json)
reproduced both paths and matched the grouped output with the single-row
candidate while preserving the serial next convolution state on each
rank. The original endpoint passed restoration. Live recurrence and
full-logit parity remain separate checks.

The [combined layer-16 live grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer16-joint.json)
matched every observed GDN stage and the decoder output through layer 16 on
both ranks at position 12. Both unmarked stock requests reproduced the frozen
wire. Full logits still differed, with layer 17 now the first unequal decoder
layer. The saved stage traces show identical layer-17 input, QKVZ, BA, and
convolution-operand fingerprints on both ranks, followed by unequal convolution
outputs. Layer 18 already receives unequal inputs. This is another occurrence
of the convolution failure signature. It motivates testing the family against
matched operands across layers before proposing a shared repair. The original
experimental endpoint passed restoration and the lease was released.

The [successor replay grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer17-successor.json) also verifies equal effective recurrence entry on both ranks at layer 17. It reuses the completed GPU traces through the live grader and preserves the original joint grade.

The [layer-17 private-operand grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer17-operands.json)
authenticated the wire, raw rank traces and GDN traces against the frozen
serial and verifier runs. Within each rank, the four consumed operands matched
exactly. The serial and verifier differed in 2,697 and 2,681 of 5,120 BF16
output words. Direct FP64 arithmetic followed by BF16 rounding reproduced
every verifier word on each rank. Native device replay and the logical
next-state check remain separate gates.

The [layer-17 native replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer17-native-conv.json)
reproduced the two stock arms and matched every grouped verifier word with
single-row R4D. The candidate preserved the serial logical next convolution
state on both ranks. The experimental endpoint passed its restoration checks.

The [layer-17 live convolution grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer17-live-conv.json)
preserved the stock wire controls and matched the verifier's convolution output.
The effective recurrence operands and entry state matched on each rank, but
the recurrence output differed in 470 and 852 of 3,072 words, and the next
state differed in 392,383 and 393,136 of 393,216 words. This confirms a
separate recurrence discrepancy at the same held-out site. Endpoint
restoration passed.

The [layer-17 joint and layer-18 successor grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer18-successor.json)
confirms that the combined intervention matches every measured layer-17
GDN stage and the decoder through layer 17 on both ranks. The first
remaining difference is the layer-18 split convolution. Its QKVZ, history,
weight, bias and effective recurrence entry match. Both unmarked controls
remain exact, and the original experimental endpoint passed restoration.
Full logits still differ. The repeated pattern at layers 16–18 supports
testing a common descriptor-scoped implementation against these held-out
witnesses, with separate state and full-model gates.

The [layer-19 live paged grade](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer19-paged-causal.json)
matched the serial decoder through layer 19 on both ranks and proved peer
attention rows unchanged. With that verifier frozen, the
[expanded serial cohort](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-expanded-live.json)
dispatched the shared GDN route at layers 16–18 and 20–22 on both ranks.
All measured GDN stages at those sites matched, and the fresh verifier wire
and both raw rank traces matched the frozen corrected verifier. Decoder
parity extends through layer 22. The first remaining mismatch is at layer
23, a full-attention layer. Full logits differ. Both runs passed experimental
endpoint restoration.

The [layer-23 shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer23-paged-shadow.json)
matched the serial attention-core output on both ranks using the same QKV
and logical FP8 cache. The [guarded live substitution](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer23-paged-causal.json)
preserved both unmarked wires, verifier counters, and peer attention rows.
The output projection and decoder matched through layer 23 on both ranks.
The first remaining difference is layer 24, a GDN layer. Full logits still
differ on this position-12 witness. The original experimental endpoint
passed its restoration checks.

The [layers 24–26 shared serial cohort](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-24-26-live.json)
matched every measured GDN stage and extended exact decoder parity through
layer 26 on both ranks. The verifier wire and both raw and decoder captures
were byte-identical to the frozen layer-23 causal run. The first remaining
decoder mismatch is full-attention layer 27. Full logits still differ, and
the original experimental endpoint passed restoration.

The [layer-27 causal replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer27-paged-causal.json)
preserved peer attention rows and the unmarked controls and restored exact
serial decoder parity through layer 27 on both ranks. The first mismatch
moved to layer 28 and full logits still differed. Endpoint restoration passed.

The [layers 28–30 shared serial cohort](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-28-30-live.json)
matched all measured GDN stages and restored exact decoder parity through
layer 30 on both ranks. The fresh verifier wire and traces preserved the
frozen layer-27 result. The first mismatch is full-attention layer 31,
and full logits still differ. Endpoint restoration passed.

### Upstream batch-invariance applicability check

Upstream currently lists its validated Qwen3.5 and Qwen3.6 GDN batch-invariance
configurations as CUDA-only. The Qwen4 launch report separately demonstrates
rollout-to-trainer parity on GB200 with native MTP-3, BF16 weights, NVFP4 KV,
and an FP8 QSA indexer. These results offer comparison designs. Neither measures
the Radiance dual-gfx1201 FP8 paged-attention witness.
[Batch-invariance docs](https://github.com/vllm-project/vllm/blob/main/docs/features/batch_invariance.md)
· [Qwen4 report](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)

The Qwen3.6 report in [vLLM #62851](https://github.com/vllm-project/vllm/issues/62851)
identifies ordinary gate-row selection separately from prefill-versus-decode
recurrence arithmetic. Its local opt-in runs prefill/recompute through tokenwise
recurrence and is relevant to the grouped-prefill producer investigation.
The position-12 full-attention discrepancy was measured with equal query and
cache fingerprints, so this GDN report supplies a separate discriminator.

#### Reuse the all-layer controls for the held-out continuation

The position-14 all-layer paged run achieved exact logits at its marked
position, yet the remaining 47 scored positions still differed. The
position-21 family run admitted all 16 attention sites and restored only
the first four decoder layers before the serial GDN trial. These are useful
implementation and grading controls for wider held-out experiments. They
also establish why a single held-out row with exact logits must keep a
separate multi-position scored-wire gate.

For a wider position-12 run, retain the marked focal row, rank and cache
descriptor, and apply candidate attention only after the existing
unmarked controls pass. Use the known layer-31 boundary as a discriminator
for the shared path. Enumerate the first remaining mismatch across all 64
decoder layers and retain per-site admission and peer-row evidence. Any
generalization needs its own observer-fidelity check because the earlier
family observer changed an unmarked reference before reaching verification.

The [layer-31 causal replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer31-paged-causal.json)
restored exact decoder parity through layer 31, including its output
projection, and preserved peer attention rows on both ranks. The first
remaining mismatch moved to layer 32. The complete logits still differ.
The original experimental endpoint passed restoration.

The [layers 32–34 shared serial cohort](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-32-34-live.json)
matched every measured GDN stage and the decoder through layer 34 on both
ranks. The verifier wire and traces remained byte-identical to the
layer-31 causal run. Full-attention layer 35 is the first remaining
difference, and full logits still differ. The original experimental
endpoint passed restoration.

The [shared focal attention replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-paged-family-35-39.json)
ran at layers 35 and 39 on both ranks within one marked verifier request.
It preserved all peer attention rows, both unmarked responses, and the
verifier counters. The decoder matched serial through layer 35 and first
differed at layer 36. Layer 39 dispatch was observed with upstream
divergence present, and its numerical parity remains open. Full logits
still differ. The original experimental endpoint passed restoration.

The [layers 36–38 shared serial cohort](../../benchmarks/results/20261208-ie-026/qwen38-shared-serial-36-38-live.json)
matched every measured GDN stage and the decoder through layer 39 on both
ranks. The fresh verifier preserved the frozen request wire, raw traces,
decoder traces and layers 35/39 attention receipts byte for byte. The
first mismatch moved to layer 40 and full logits still differ. The
experimental endpoint passed restoration before the combined tail run.

The combined decoder-tail replay matched all 64 decoder layers and
full logits at held-out position 12 on both ranks. All 18 new GDN
sites dispatched the shared serial route. The GDN stage comparison
retains one mismatch in layer-57 normalization on rank 0. The
layer's output and decoder fingerprints still matched. All eight
marked attention substitutions preserved peer rows. The unmarked
controls and verifier counters passed, and the original experimental
endpoint passed restoration. The evidence is scoped to this marked
position and pinned TP2 descriptor. The normalization mismatch,
multi-position scored-wire parity and packaged qualification remain open.
[Recurrent-stage receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-tail-gdn.json)
· [Attention and full-logit receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-tail-attention.json)

Both layer-57 traces fingerprint the flattened output of the same
`self.norm(core_attn_out, z)` call boundary before `out_proj`. The
captured focal core and gate inputs match. Rank 0 serial and verifier
normalization fingerprints are `86f1999eee5d09839ebb074b668af0b4246b76ab24564b6c484b197a761da46d`
and `16f8b911aa07281fcc4a9994ac5fff0fde19b6ad6c781ae015c23ff4e671e011`.
Rank 1 matches. The hashes establish a difference without measuring its
magnitude or identifying the dispatched kernel. A focused matched-row
normalization replay can distinguish shape-dependent arithmetic from
observer or layout differences before considering a runtime correction.

### Qwen3.8 held-out layer 57 gated-normalization replay

Run `ie026-q38-norm57.SLP74z8L` retained the tail replay's two frozen wire receipts and every rank trace byte for byte. The diagnostic captured position 12 without substituting its result into the model. A single-token call used the original gated norm and the focal 24 × 128 BF16 core and gate values. Their hashes and the weight hashes matched between serial and grouped modes on each rank. Rank 0 grouped stock differed from serial by one of 3,072 BF16 words (absolute difference 0.00006103515625). Applying the same single-token geometry to either operand capture reproduced the serial stock result exactly. Rank 1 matched in all comparisons. This isolates a geometry-sensitive intermediate. The earlier matched projections and full logits stayed exact on this witness. Device kernel and accumulation order were not identified, and no runtime repair was applied.

The guarded run exited zero, restored the original endpoint with chat, reasoning, tool and streaming smoke, and released its lease. Machine-readable receipt: `benchmarks/results/20261208-ie-026/qwen38-holdout-norm57.json`. See [IE-026-R68](https://docs.google.com/document/d/1KJ-wPcEfKG123lwBzy7R7-6lm71PrjcmvSIbdUNrLvs/edit) for the full-decoder milestone. Follow-up scope is independently held-out scored positions and combined packaged qualification; the one-word result alone does not justify changing the serving norm.

The reusable held-out scored-wire grader now requires the complete declared
prefix/width panel and reports token-ID and top-five score parity separately.
Regrading the existing stock archive passed the `1/1` window but failed score
parity at output offsets 2–4 in `1/4` and 25–27 in `24/4`, with exact returned
IDs in every window. This CPU control prevents a single-position success or
token agreement from being reported as full scored-wire parity. It does not
measure the intervened runtime across those windows. A separate bytewise
comparison verified both entire layer-57 control and verifier wire receipts
against the frozen tail run.

### Qwen3.8 live scored-wire discriminator

The [guarded score panel](../../benchmarks/results/20261208-ie-026/qwen38-holdout-marked-score-panel.json)
reproduced the complete archived stock verifier wire and all 116 frozen
rank traces and attention admission receipts in the marked request. This
binds the marked request to the combined diagnostic route with all 64
decoder layers and raw full logits exact at internal position 12 on both
ranks. In the same request, all four generated IDs matched serial but the
reported top-five scores differed at output offsets 2, 3 and 4. One draft
packet proposed and accepted all three tokens, matching the surrounding
unmarked controls. The unmarked later 24/4 window remains a stock control.

The score divergence includes the output immediately following the
matched raw-logit position. The next discriminator is to bind raw logits,
the exact sampler gather/rejection row, and post-log-softmax top-five
values to the same output token and history before attributing the gap
to either later model rows or scoring. This result does not establish a
sampler defect. The watchdog did not fire, the endpoint restored with
smoke, and the lease was independently reacquired.

### Qwen3.8 sampler boundary and reference reconciliation

The [paired sampler receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-sampler-boundary.json)
preserved both frozen request receipts and all retained rank traces. It
binds each emitted top-five score to the sampled token and actual native
sampler output. At context position 12 both diagnostic arms have exact
raw logits and exact scores. Both differ from the ordinary serial archive.
The previous score-panel comparison used that ordinary archive, whereas
the raw-logit comparison used the intervened serial arm. The apparent
same-input scoring mismatch came from comparing different references.

At context positions 13 and 14, the conditioning tokens still agree and
the raw logits already differ. The scores agree with each arm's sampler
and are within 0.0000011 of independent FP64 log-softmax across the measured
four outputs. Maximum common-token score differences at positions 13 and
14 are 0.124996 and 0.119698, respectively. These are upstream model
differences on this witness. No sampler change is indicated. The ordinary
stock contract, later positions, and full candidate panel remain open.
The experimental endpoint passed restoration and the lease was released.

The [later-row localization](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-row-layer-zero.json)
reused the sampler run and revalidated its frozen native and layer-zero
traces. Positions 13 and 14 first differ at decoder layer 0 on both ranks.
Embedding, GDN input, QKVZ, BA, convolution history, weights and bias match.
The split convolution result is the first observed mismatch in all four
rank-position comparisons. The position-12 diagnostic only altered its
focal row. For a later-row repair, the existing serial GDN route is the
next controlled candidate. Verify the full accepted prefix and convolution
state across successive rows before crediting the combined candidate.

The [live consecutive-row receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-serial-live.json)
ran the existing native serial R4D GDN route at layer 0 for positions 13
and 14. All measured layer-0 stages match the frozen verifier on both
ranks. Each serial row reads and writes the recurrent state observed in
the corresponding verifier slots. Its published convolution window
matches the history consumed by the next logical verifier row. The
passive verifier wire, raw traces and paged attention receipts stayed
exact. The first decoder difference moves to layer 1 in all four
rank-position comparisons, and raw full logits still differ. The
endpoint passed restoration smoke and the GPU lease was independently
reacquired. This is a consecutive-row state and output check for the
diagnostic route, without a change to the serving defaults or the
ordinary serial score contract.

The [three-layer consecutive-row cohort](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-serial-cohort.json)
reused the same native serial GDN route at layers 0, 1 and 2. All 12
rank/layer/position comparisons matched every measured GDN stage, logical
convolution history publication and recurrent state entry and exit.
The first unequal decoder output is layer 3, the first full-attention
layer, at both positions on both ranks. The verifier wire, native traces
and prior paged intervention receipts remained exact, and the experimental
endpoint passed restoration smoke with verified lease release. The next
diagnostic boundary is the layer-3 query, logical FP8 cache and attention
output on the same consecutive histories. Full raw-logit parity and the
ordinary stock score contract are still open.

The [later layer-three attention receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-attention.json)
binds the first full-attention difference at positions 13 and 14 to the
same accepted histories, with exact frozen rank traces and the preceding
GDN cohort. QKV projection, query and logical FP8 keys and values (including
scales and cache type) match across serial and verifier on both ranks.
The stock grouped attention output differs in all four rank-position
comparisons. The existing paged computation's unused rows match the serial
attention output exactly in all four. This is a read-only shadow result
for the later rows. Their native attention, downstream outputs and scores
were left intact. The original endpoint passed restoration and the lease
was released. A causal replay can now test emitting those two authenticated
paged rows while preserving the fourth packet row and the older focal gate.

A clean source archive at `43bb379db7dcc625ba65f70294b022dabcc6ac07` passed
all 45 local PR gates. The virtual merge with `eb98eb0f` preserved the
candidate source tree. GitLab's cached !110 head still resolves to
`dbda86ed`, so hosted exact-head validation remains open.

The [two-row causal paged replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-paged-live.json)
substituted the authenticated paged attention output at layer 3 for
positions 13 and 14. It kept the historical position-12 intervention and
verified that the fourth packet row remained byte-identical at the
attention core. Unmarked wires and accepted-packet counters remained
unchanged. Both later rows now match the serial attention output and its
output projection on both ranks. The first decoder difference moves to
layer 4, and full logits still differ. The original endpoint passed
restoration smoke and the lease was released. This supports testing the
same serial GDN family through the next GDN cohort, with all row histories
and state writes checked before testing the next attention boundary.

The [second consecutive GDN cohort](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-second-gdn.json)
retains the live layer-3 paged verifier while applying the serial GDN
route at layers 0–2 and 4–6. All 20 paired GDN captures at layers 0–2,
4 and 5 match every measured stage and recurrent entry, exit, and
logical history write. Layer 6 dispatched on serial but has no retained
paired verifier GDN trace, so the receipt leaves its internal state
unverified. The decoder at position 13 matches through layer 6 and
first differs at layer 7 on both ranks. At position 14, layer-5 GDN
output and residual match, but the decoder hidden output differs.
This separates the two next diagnostic sites. Observe layer-5
post-attention normalization and MLP at position 14 alongside
layer-7 attention at position 13. The frozen verifier and unmarked
controls passed. The endpoint restored and the lease was released.

For repeatable diagnostic startup, two Triton cache archives from
completed, pinned-image control and verifier containers are retained
in ai-deploy private scratch `ie026-q38-triton-seeds.JGtz460w`.
The 27,764,736-byte control archive is `813159ff2a101b07b4685ea1fd71268fbf65f96ef37e5e0548ecb4e014347656`.
The 28,745,216-byte verifier archive is `8dc551c080ec0e6ddff0623552fdcb537f6759e0d888c50cc18c9854cdcfd603`.
Both validate as ordinary files/directories at relative paths. Warm
reuse still requires a same-image guarded run and frozen wire and
trace checks. No startup speedup has been measured.

The [paired split-boundary capture](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-split-boundaries.json)
reproduced 228 frozen wire and trace files while localizing both remaining
differences in one guarded run. At position 14, layer-5 post-attention
normalization is the first unequal output on both ranks. The residual
output is exact, and the changed normalized row propagates through the
gate/up projection, activation and down projection. The forward-hook
argument digest agrees after execution. A pre-forward operand capture
is still required before qualifying a normalization repair. At position
13, layer-7 QKV, query and logical FP8 cache agree. Stock grouped attention
differs, and the existing unused paged row matches serial exactly on both
ranks. Both observations are passive. The endpoint restored and the
isolated lease was independently released.

The same run mounted the sealed per-arm Triton seeds on the exact image
and passed the frozen custody gates. First successful completion arrived
about 285 s after control start and 300 s after verifier start, versus
308 s and 325 s in the preceding run without the mounts. The two runs
differ in observer scope, and inference still reported JIT activity.
These are startup observations without a matched cache speedup claim.

The [later normalization and attention receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-norm-attention.json)
authenticates identical layer-5 pre-forward inputs, weight and epsilon
at position 14 on both ranks. The stock normalization differs by one
BF16 word per rank. The fixed-row outputs agree across the singleton and
grouped geometries and match independent CPU FP64 arithmetic rounded to
BF16. The grouped stock output already matches that exact reference.
Serial stock does not match it, and the residual is exact. This grounds
a future serial-side canonical candidate for this descriptor. The live
norm remained stock during this experiment.

In the same guarded run, the layer-7 causal replay replaced position 13
with its previously authenticated paged output while preserving the
other layer-7 attention rows. The layer-7 projection now matches serial
on both ranks. Position 13 first differs at layer 8, position 14 still
first differs at layer 5, and full logits still differ. The endpoint
passed restoration and its lease was released. All 45 local CPU PR gates
passed from a clean source archive of `7f5892e1ecee44b93a0b36aa9b2849c7000d555b`.

The [live canonical norm replay](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-norm-live.json)
emitted the verified FP64-rounded layer-5 normalization output on the
serial position-14 row. The guard checked both ranks' exact operands,
epsilon, original serial output, and unchanged residual. The normalization,
gate/up projection, activation, down projection, MLP and layer-5 decoder
outputs now match the frozen grouped verifier. Earlier serial traces and
unmarked wires remained exact. Position 14 first differs at layer 7 on both
ranks. Position 13 retains its separate layer-8 boundary, and full logits
still differ. The experiment changed one marked serial row and reused the
authenticated frozen verifier. The endpoint passed restoration and its lease
was released.

The [third GDN cohort and later layer-seven shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-third-gdn.json)
kept the canonical serial norm and prior paged interventions. At
position 13, the serial route matched all measured GDN stages, recurrent
entry and exit slots, and convolution carry at layers 8–10 on both ranks.
This advances its first decoder difference to layer 11. At position 14,
layer-7 query, QKV projection and logical FP8 cache match. The stock
grouped attention output differs, and the already-computed paged shadow
matches serial exactly. Position 14 remained on the stock attention
output in this run. The passive verifier wire and full decoder traces
reproduced the previous run. Full logits still differ at both later
positions. The experimental endpoint restored and its lease was released.

The [layer-seven and layer-eleven attention receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-attention-pair.json)
applied the authenticated layer-7 paged result on position 14 and
preserved the other attention rows. The output projection now matches
serial on both ranks, and position 14's first decoder difference moves
to layer 8. Earlier verifier rows remain exact. Position 13 first differs
at layer 11 with identical QKV, query, logical FP8 cache and scales.
Stock attention output differs, while the existing paged computation
matches serial on both ranks in shadow. No position-13 layer-11 output
was substituted. Both raw-logit comparisons remain open. The isolated
endpoint was restored and its lease released.

The [live layer-eleven and consecutive GDN receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-eleven.json)
matched the layer-11 attention output and projection at position 13 on
both ranks using its authenticated paged result. The other attention rows
were preserved at that boundary. Position 14 matched all measured GDN
stages at layers 8–10, including logical convolution history carry and
recurrent entry and exit state. Both later positions now agree through
layer 10. Position 13 first differs at layer 12, and position 14 first
differs at layer 11. The prefix, original focal row, unmarked wires and
accepted packet counters passed their controls. Full logits still differ.
The experimental endpoint restored and its lease was released.

The [fourth GDN cohort and second layer-eleven shadow](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-fourth-gdn.json)
matched every measured GDN stage and state transition at layers 12–14
for position 13 on both ranks. Its first decoder mismatch advances to
layer 15. At position 14, layer-11 QKV, query and logical FP8 cache
match. The grouped attention output differs, and the unused paged row
matches serial on both ranks. No substitution was made for that row.
The previous marked verifier output and the unmarked controls remained
exact. Full logits still differ. The endpoint passed restoration smoke
and its lease was released.

The [layer-eleven causal and layer-fifteen shadow receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-later-attention-fifteen.json)
matched position 14's layer-11 attention and output projection on both
ranks. Unowned rows and earlier verifier traces remained exact, and
position 14's first decoder difference moves to layer 12. Position 13
still first differs at layer 15. Its QKV, query and logical FP8 cache
match serial. The grouped output differs, and the existing paged result
matches serial exactly on both ranks in shadow. Full logits still differ.
The experimental endpoint passed restoration and its lease was released.

The repeated operation signatures now justify a bounded family sweep
across several subsequent blocks in a single diagnostic. Grade each
row's exact input, cache and state custody at the first differing
boundary. Treat observations after that boundary as propagated until the
preceding inputs are verified.

The [bounded attention and GDN sweep receipt](../../benchmarks/results/20261208-ie-026/qwen38-gdn-attention-sweep.json)
moves the first decoder mismatch for both focal positions (13 and 14)
to layer 32 on both ranks. The same paged recomputation cleared all
five tested attention sites (15, 19, 23, 27 and 31) for both positions.
Each substitution required exact serial QKV, query, logical FP8 cache
and recomputed attention output on both ranks. The output projections
then matched. All 60 preceding GDN row/rank/layer checks matched,
including convolution carry and recurrent entry and exit. Raw logits
still diverge. This receipt qualifies the scoped diagnostic only.

The initial verifier stopped on a Python closure binding error. The
retry reused the completed serial arm with its captures sealed by
SHA-256 and ran only the corrected verifier. The run exited cleanly,
the original experimental endpoint passed restoration smoke, and the
exclusive lease was independently reacquired and released. The next
discriminator is the first operation at layer 32, with the cleared
attention sites held fixed.

The [layer-32 frontier replay](../../benchmarks/results/20261208-ie-026/qwen38-gdn32-frontier.json)
extended the serial GDN comparison through layer 32. Both focal rows
matched at every captured stage on both ranks, including convolution
carry and recurrent state on entry and exit. The first unequal decoder
layer is now 33 against this extended serial reference. Adding layer 32
changes the serial execution path, so the shift does not by itself
establish a repair for ordinary serving. Raw logits still differ.
The guarded run exited successfully, the original experimental endpoint
passed restoration, and the lease was independently released.

The [replay through layer 34](../../benchmarks/results/20261208-ie-026/qwen38-gdn34-frontier.json)
matched every captured stage at layers 33 and 34 for both focal rows
and both ranks, including convolution history and recurrent state. The
first unequal decoder layer is now 35, the next full-attention block.
Raw logits remain unequal. The result supports extending the existing
paged-attention comparison to later blocks with the same operand and
rank guards. The run exited cleanly, the original experimental service
passed restoration checks, and the lease was released.

The [full decoder sweep](../../benchmarks/results/20261208-ie-026/qwen38-decoder-tail-sweep.json)
restored exact hidden states and full logits for both previously
divergent Qwen3.8 positions (13 and 14) on both ranks under the scoped
interventions. All 52 paged-attention row/rank checks admitted the
substitution and matched the output projection. Of 156 GDN checks,
154 matched at every observed stage. The other two differed only at
the internal norm output (rank 1, layer 40, position 13 and rank 0,
layer 62, position 14). Both had exact GDN output projection and exact
convolution and recurrent-state carry. These differences were checked
against the original trace files.

The run preserves the first packet's frozen controls and acceptance
metrics. It establishes exact results against the declared serial
reference for the forced fixture, with explicit per-site
interventions. Ordinary serving, sampled behavior, and performance
remain unqualified. The original experimental endpoint passed smoke
and streaming restoration, and the lease was independently released.

The [natural greedy paged-only A/B](../../benchmarks/results/20261208-ie-026/qwen38-paged-natural-ab.json)
used the same pinned image, MTP-3, TP2 and three prompts in both arms.
The candidate logged physical dispatch. Within-arm repeats matched for
each prompt. Two prompts preserved greedy IDs across arms, while the
third first differed at zero-based output offset 39. Top logprobs differed
from offset zero for all three prompts. The stock and candidate arms
each drafted 282 tokens and accepted 202 and 200, respectively.
This is a negative parity result for enabling paged continuation alone.
The comparison did not include a non-speculative oracle or the paired
GDN intervention, so it does not identify which arm is closer to the
serial target. Restoration, streaming smoke and lease release passed.

The [non-speculative greedy reference](../../benchmarks/results/20261208-ie-026/qwen38-paged-natural-oracle.json)
used the same pinned image, three prompts, seed, and 48-token limit.
The reference had zero drafts and repeated exactly. Stock MTP matched
48/48 IDs on two prompts, while paged MTP matched 48/48 on one. Both
first diverged at token 14 on the same prompt. Paged MTP introduced an
additional divergence from reference at token 40 on a prompt that stock
MTP matched. Paged MTP matched the first token's top logprobs, then differed
at token two on every prompt. Stock MTP differed at token one. On common
tokens, the largest chosen-logprob delta on the added failing prompt was
0.22073 for paged MTP and 0.08039 for stock MTP. These results reject
paged-only promotion. The shared token-14 witness is the clean next
comparison for the GDN route on identical history, separately from the
paged-only token-40 regression. Experimental endpoint restoration and
lease release passed.

The [token-14 custody check](../../benchmarks/results/20261208-ie-026/qwen38-natural-token14-custody.json)
links the natural failure to the existing C# forced-prefix investigation.
The current target trace matches the historical target across all 48
tokens and their returned scores. The historical and both current MTP
arms share the exact 13-token prefix and select the same alternate at
token 14. Stock MTP gives that alternate a 0.125 logprob advantage
in both captures. The paged arm reports equal top-five logprobs for
the two tokens at the API precision. The full MTP traces differ, so
this evidence identifies the same output witness while leaving the
underlying operation unproven for the current route.

The [existing forced-prefix control](../../benchmarks/results/20261208-ie-026/qwen38-mtp-forced-prefix.json)
already found that starting a fresh one-token request from the exact
13-token prefix returns the serial choice on both modes with exact
scores. A fresh four-token request also returns the serial choice at
its first row, while its later scores differ. Repeating the same prefix
request alone would discard the live verifier schedule needed to
explain the current failure. The next comparison must preserve
continuous generation and observe the actual accepted-packet row.

The [archived native token-14 row](../../benchmarks/results/20261208-ie-026/qwen38-token14-native-custody.json)
is context position 26, packet row 1 of positions [25, 26, 27, 28]
at verifier step 4. Both ranks have equal target input IDs and unequal
hidden states, raw logits, and top tokens. This places the historical
witness upstream of response scoring. A separate historical layer trace
at position 26 found equal layer-zero GDN input projections and logical
convolution operands, followed by unequal split convolution output.
Use the four-row position-26 packet as the first comparison for GDN
substitution, and require that the current run actually admits that
packet before transferring the archived attribution.

The [fresh marked native trace](../../benchmarks/results/20261208-ie-026/qwen38-natural-packet-wire-stop.json)
reproduced all 18 archived verifier frames byte for byte on both ranks,
including position 26 and all raw logits. It failed its exact wire check
against the current unmarked stock MTP capture. The mismatch was
detected before the gate wrote a wire receipt, so the failing response
does not establish which output field first changed. Treat the archived
internal packet as repeatable in the marked observer and keep the
current serving attribution open. The next useful control records the
unmarked and marked responses in the same process and retains their
diff even when the gate fails. The endpoint passed restoration and the
lease was released.

The [same-process native observer bracket](../../benchmarks/results/20261208-ie-026/qwen38-natural-observer-bracket.json)
found exact equality between the marked request and both unmarked
requests, including token IDs and returned logprobs. The difference
from the separately launched stock MTP run was already present in the
unmarked brackets. It starts at token 29 for IDs and at token one for
returned logprobs. The strict external-baseline gate still failed and
the original service passed restoration. This rules out an effect of
activating the request marker on this workload. The two launch
configurations have different source mounts, so it does not establish
equivalence between those containers. Use the same-process controls
for observer fidelity and pin the runtime mounts independently when
making externally comparable claims.

The bracketed trace retains the exact archived frame sequence as a
prefix on both ranks, including exact hidden state and logits at the
position-26 focal row. The whole-file hashes differ because the
bracketed observer captured additional frames. The external wire
difference begins after the token-14 witness.

The [natural serial GDN arm](../../benchmarks/results/20261208-ie-026/qwen38-natural-serial-gdn.json)
dispatched the existing R4D serial verification path on both ranks with
zero speculative proposals. Against the original target it kept all 48
IDs on the C# and numeric prompts but departed at token 40 on the
transaction-isolation prompt. It agreed on all 48 transaction-isolation
IDs with paged MTP. Both arms first depart from the stock target at the
same token on that prompt. This is an observed output correspondence,
not evidence that the candidate paths have the same causal mechanism.
The alternate serial route still picks the stock target token at the
C# token-14 witness. Returned top logprobs differ from stock target
starting at token two on all prompts. The independently measured
stock target remains the reference. The original service passed
restoration and the ai-deploy lease was released.

The [transaction-isolation serial GDN trace](../../benchmarks/results/20261208-ie-026/qwen38-serial-gdn-token40-trace.json)
matched each arm's archived wire and its two unmarked controls exactly.
On identical generated history, final hidden states and raw full logits
first differed at the second output token on both ranks. All 32 captured
raw top tokens agreed. The observer's 32-call cap stopped before the
wire split at token 40. The assessor reports that incomplete coverage
explicitly. The useful next tap is at the first changed decode row,
before downstream differences accumulate. Endpoint restoration and
lease release passed.

The [decoder-boundary replay](../../benchmarks/results/20261208-ie-026/qwen38-serial-gdn-decoder-boundary.json)
preserved the complete 32-row raw captures in both arms and both
ranks. At context position 11 (output token two), the embedding was
exact and decoder layer zero was the first unequal boundary on both
ranks. All following decoder boundaries on that row were unequal.
This localizes the first observed change in the serial GDN A/B to
layer zero. The layer tap alone cannot distinguish convolution,
recurrent entry and update, gated norm, or the output projection.
These are separable using the existing stage observers on that same
single-row decode. Restoration and lease release passed.

The [layer-zero GDN focal replay](../../benchmarks/results/20261208-ie-026/qwen38-serial-gdn-stage-boundary.json)
passed the frozen wire, raw trace and decoder trace checks. Both ranks
had exact projected input, gates, convolution entry state and recurrent
entry state at output token two. The first unequal captured stage was
the convolution output. The updated convolution state remained exact,
while the recurrent core output and recurrent exit state differed.
This distinguishes convolution output arithmetic from a mismatch in
the stored convolution history. Recurrence received different operands,
so the run cannot attribute an independent recurrence error. The
earlier receipt-writer failure was fixed before the successful run.
Endpoint restoration and lease release passed.

The [stock convolution plus R4D recurrence arm](../../benchmarks/results/20261208-ie-026/qwen38-stock-conv-r4d-recurrence.json)
dispatched on both ranks without speculation. Against the stock target,
IDs first differ at token 29 for the C# prompt and token 37 for
transaction isolation. All 48 numeric-prompt IDs match. Top logprobs
first differ at token two for all three prompts. The same first ID
differences occur against the all-R4D serial arm. Returning convolution
to stock did not restore stock natural-generation behavior. This
narrows the remaining difference to R4D recurrence and its serial
integration, while the existing natural arm does not independently
bind the recurrent operands or output buffers at the first step.
Use a matched-state replay for arithmetic attribution. Experimental
endpoint restoration and lease release passed.

The [hybrid focal replay](../../benchmarks/results/20261208-ie-026/qwen38-hybrid-recurrent-focal.json)
kept the stock convolution and used R4D recurrence. Both TP ranks
matched the stock projected inputs, gate tensors, convolution entry
and exit states, complete packed convolution output, and recurrent
entry state at token two. The recurrent core and recurrent exit state
still differed, followed by full logits. The candidate also passed
its own archived response and marked/unmarked controls. This isolates
a second difference at the recurrence boundary independently of the
earlier convolution output difference. The receipt does not independently
fingerprint the recurrence parameter transformations or establish which
arithmetic is closer to a high-precision reference. The existing
checkpoint-backed recurrence replay is the appropriate comparator for
that question. The experimental endpoint passed restoration and the
lease was released.

The [checkpoint-backed recurrence replay](../../benchmarks/results/20261208-ie-026/qwen38-focal-recurrence-native.json)
used the exact stock packed convolution output and recurrence entry
state from the transaction-isolation first changed row. Stock replay
reproduced its live output and next state bit for bit on both ranks.
R4D reproduced the hybrid live output and next state exactly at widths
one and four. The FP64 model with input-dtype rounding of sigmoid beta
matched stock output exactly on rank zero and to 1.62e-9 relative L2
on rank one. The unrounded FP64 model matched both R4D outputs exactly.
Each matching FP64 state comparator was within 6.1e-8 relative L2.
The alternate beta convention produced materially larger residuals.
Thus sigmoid-beta rounding explains the measured recurrence difference
for this captured row. It does not change the stock serving contract.
A verifier-side rounded-beta option or a separately qualified canonical
contract would need renewed held-out quality and serving gates.
Restoration and lease release passed.

The [historical beta-only ablation on the new focal row](../../benchmarks/results/20261208-ie-026/qwen38-focal-beta-ablation.json)
reused the existing D7 source transform against the exact pinned packed
decode source. Removing the sigmoid-beta cast alone made both packed
decode BF16 outputs bit-identical to live R4D. The FP32 next state still
differed from live R4D by relative L2 of 4.64e-8 and 5.09e-8, with
maximum absolute errors of 1.91e-6 and 3.81e-6. Both R4D replay widths
continued to match the live R4D next state exactly. This distinguishes the
output mismatch explained by beta rounding from the smaller remaining
state difference. A beta-only source change fails the exact-state gate.
Experimental endpoint restoration and lease release passed.

### A12 layer-29 normalization observer control

The supervised-autonomy clarification authorized the preallocated observer control
and related follow-up. The ai-deploy run
`ie026-a12-gdn29-norm-control.Diqx1uJa` used observer revision
`0db9033460fa9ad8bc5b5bfa836088d76f291b3c` and the two archived brackets from
`ie026-a12-gdn29-passive.JqCyu3Mz`. The first bracket was unchanged. The second
enabled the layer-29 preallocated normalization capture.

All six off/on/off responses matched the archived bytes. Both brackets drained.
For each bracket, 36 packet, eight verifier and eight layer receipts matched
the archived semantic fields, including raw verifier logit hashes. The
comparison excludes transient request owners, cache slots and sampled-ID
hashes as applicable. The observed normalization control wave took 8.43 seconds.
The guarded run exited 0, restored the original experimental endpoint, passed
streaming with two content chunks and one finish event, and released the lease.

This validates the capture method on the layer-29 witness. Layer-30 capture
and the cause of its GDN return divergence remain open. The cold start reflects
a changed observer identity. Both brackets reused the same resident session.

The stopped normalization trials retained their Docker worker logs. Both logs
contain `target layer capture exceeds its declared scope`. The preallocated
trial pinpoints rank 1 at `layer30.mlp_input`, downstream of normalization.
The request timeout alone was insufficient to identify the worker failure.
Read rank-local exception logs before diagnosing an observer timeout as a
synchronization problem.

The next panel retains the same capture budget and substitutes the normalization
measurement for the downstream MLP input measurement. The special marker requires
the pinned preallocated stock replay. The independent assessor reports the
omission explicitly and continues to require exact frozen wire hashes, matched
ownership and geometry, upstream captures, and the strict verifier comparisons.

The first budget-rebalanced trial `ie026-a12-gdn30-norm-focal.7SsMAqxa`
completed the control bracket and matched candidate off-before. Rank 1 then
reached the same guard in the exit-30 observer. Dropping the MLP input alone
did not free enough space. The next capture leaves the archived downstream
layer-30 MLP and exit snapshots in the baseline and measures normalization
and attention return within the original cap. Capture failures now distinguish
duplicate site registration from budget overflow and identify the rank,
step, site and byte accounting in the worker log.

The revised trial `ie026-a12-gdn30-norm-trim.joNCIYds` completed and drained both
brackets. The independent [frontier assessment](../../benchmarks/results/20261208-ie-026/qwen4-layer30-normalization-frontier.json)
matched the frozen probe-off bytes and the original rejected on-response hash.
Across both ranks, both peer placements and both solo controls, all eight
comparisons matched carried convolution history, recurrent state, QKV after
replay, and all four normalized row hashes. Attention return and raw target
logits differed in all eight comparisons. The next operation boundary is
rank-local output projection versus TP reduction. These data do not establish
which of those two operations introduces the first difference.

The on wave completed in 8.59 seconds. The wrapper preserved the deliberate
strict wire rejection with exit 1 after draining the capture. The target
container exited, the original endpoint restored and passed streaming, and
the lease was independently reacquired and released.

The matched rank-local trial `ie026-a12-gdn30-local.LPzbQsjC` retained the
same frozen wire and normalization results. The [rank-local assessment](../../benchmarks/results/20261208-ie-026/qwen4-layer30-local-projection-frontier.json)
found a difference at `gdn30.out_local` in all eight comparisons, before
the TP reduction. The attention return and raw target logits also differed
in all eight. This places the first observed difference after normalization
inside the rank-local projection path on these witnessed rows. The reduced
output may still contribute further differences. The strict wire remains
rejected, and no candidate repair was applied.

The operand run `ie026-a12-gdn30-out-raw.QyN1BX69` drained all six rank and
placement frames with the frozen rejection preserved. The CPU replay verified
the live row hashes against both normalized and rank-local taps and matched
the runtime weight digests to the independently sliced Qwen4 Quark checkpoint
at `3a6923b99623cdad0d42ad68935a7fbc7d85cce5`. The
[reference receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer30-live-projection-reference.json)
certifies 8,192 distinct output words per rank. Stock M8 differed from stock
M4 in 6 and 7 words on ranks 0 and 1 at either focal placement. Stock M4
differed from correctly rounded BF16 in 3 and 1 words, and stock M8 differed
from it in 5 and 6. A causal stock-solo intervention and a canonical-reference
intervention therefore test different numerical contracts. The run ended
with the expected strict rejection. The original endpoint passed health and
streaming, and the lease was released.

The [stock-solo causal intervention](../../benchmarks/results/20261208-ie-026/qwen4-layer30-output-solo-causal.json)
`ie026-a12-gdn30-out-solo.09khdHP4` applied the same-wave M4 projection to the
four matching focal rows before reduction. All four rank/placement receipts
proved exact replacement and preserved stock peer rows. Compared with the
prior QKV-only substitution, all four pairs changed attention-return and raw
verifier hashes. The return then matched the solo controls in all eight
comparisons, but raw verifier logits still differed in all eight. Accepted
IDs matched at the captured position. The complete on response remained
byte-identical to the earlier rejection. This establishes causality at the
attention return and leaves a separate downstream divergence. The diagnostic
runner exited 1 as designed after both brackets drained. The original
endpoint restored with passing health and streaming checks and the lease
was released.

The [post-attention boundary replay](../../benchmarks/results/20261208-ie-026/qwen4-layer30-post-attention-frontier.json)
`ie026-a12-gdn30-post-attn.FwHwBQLY` preserved the exact focal QKV and output
replacements and the frozen peer rows. Attention input, attention return, MLP
input and MLP block output matched the solo rows in all eight comparisons.
The layer-exit residual and injection were outside this bounded capture.
Raw verifier logits still differed in all eight comparisons and the full
response retained the same rejection hash. Continuing localization requires
the omitted layer-exit components and the later decoder or logit boundaries.
Both brackets drained, the experimental endpoint passed health and streaming
after restore, and the lease was released.

The [decoder-exit comparison](../../benchmarks/results/20261208-ie-026/qwen4-layer31-exit-frontier.json)
`ie026-a12-gdn30-exits.u4HKcZFt` preserved both focal projection replays,
stock peer rows and the original rejected response. Layer 30 residual and
injection together with the previous panel's block output matched all eight
solo comparisons across the two ranks and peer placements. Layer 31 residual
and block output differed in all eight comparisons. Layer 31 injection still
matched. The first differing operation within layer 31 remains open.
Both brackets drained. The original endpoint restored with passing health
and streaming and the lease was released.

The [layer-31 internal boundary panel](../../benchmarks/results/20261208-ie-026/qwen4-layer31-attention-boundary.json)
`ie026-a12-layer31-boundary.yBnT3t94` confirmed exact focal attention input
in all eight comparisons and different attention return and MLP input in
all eight. Checkpoint `3a6923b9` identifies layer 31 as full attention.
This narrows the first remaining difference to the layer-31 attention path.
The next diagnostic should distinguish projection, attention/selector, and
local output projection using the existing QSA instrumentation. The strict
raw verifier and full response rejection persisted. Both brackets drained,
the original endpoint passed restoration and streaming, and the lease was
released.

The [layer-31 QSA comparison](../../benchmarks/results/20261208-ie-026/qwen4-layer31-qsa-frontier.json)
`ie026-a12-qsa31-frontier.OPCq6LIV` found a different packed QKV output
with exact attention input on both ranks in all eight comparisons. Selected
indices matched. On rank 0, attention output and the gated projection input
differed. On rank 1 both matched, but rank-local output projection differed
in all four comparisons. This independently implicates both projection
families on the observed route. Layer-31 QKV and output replay should be
tested separately and in combination with identical peers and frozen raw
verifier checks. Both brackets drained with the exact prior rejected response.
The original endpoint passed health and streaming after restore and the
lease was released.

The [layer-31 QKV intervention](../../benchmarks/results/20261208-ie-026/qwen4-layer31-qkv-solo-causal.json)
`ie026-a12-qsa31-qkv-replay.eVZkHUc1` verified the same-wave solo
replacement and exact peer preservation. Selection, pre-projection attention
output and gated projection input now match in all eight comparisons.
Rank-local output still differs in all eight, independently of the input
difference. Raw verifier logits and the full wire remain rejected. The rank-0
unrepaired QKV path had different output-projection inputs, so an output-only
replay for both ranks cannot isolate projection arithmetic on that control.
The QKV replay establishes exact inputs on both ranks for the combined trial.
Both brackets drained, endpoint health and streaming passed after restore,
and the lease was released.

The [combined layer-31 replay](../../benchmarks/results/20261208-ie-026/qwen4-layer31-combined-solo-causal.json)
`ie026-a12-qsa31-combined.6BhMBe0X` verified exact QKV and output replacements
and stock peer preservation on both ranks and both placements. The full
attention return matched the solo controls in all eight comparisons.
Raw verifier logits still differed in all eight. Compared to the original
frozen on-response from the layer-29 operand panel, the only differing
fields were the transaction-retry logprobs at the two paired placements.
Token IDs, text and speculative counters matched that frozen response.
The wire remains rejected under strict acceptance. Both brackets drained,
the original endpoint passed health and streaming, and the lease was released.

The [single-pass decoder tail trace](../../benchmarks/results/20261208-ie-026/qwen4-decoder-tail-after-layer31-replay.json)
`ie026-a12-decoder-tail.Y9cnciSU` preserved the combined layer-31 replay,
both off responses, peer rows and the diagnostic on hash. The MLP block
outputs at layers 31 and 32 matched solo in all eight rank/placement/control
comparisons. Block output first differed at layer 33 and remained different
through layer 39 in all eight. The panel intentionally measured block
outputs only for the tail. Residual and injection at layers 31 and 32 remain
open, as does the first differing operation. Strict raw-logit equality still
fails. Both brackets drained, the original stream was restored, and the
lease was released.

The [layer-33 boundary panel](../../benchmarks/results/20261208-ie-026/qwen4-layer33-attention-boundary.json)
confirmed that all three exit components at layers 31 and 32 and the
layer-33 attention input matched solo in all eight comparisons. The
layer-33 linear-attention return, MLP input and block output differed in
all eight. Thus the next first observed difference is inside layer-33 GDN.
The raw verifier and transaction logprob differences continued under the
same diagnostic wire hash. The original endpoint passed health and streaming
after restoration, and the lease was released.

The [layer-33 GDN operation trace](../../benchmarks/results/20261208-ie-026/qwen4-layer33-gdn-frontier.json)
`ie026-a12-gdn33-frontier.w22n3rcA` found exact attention input and different
QKV on both ranks in all eight comparisons. On rank 0, convolution, recurrent
output, Z and normalized projection input matched the solo controls, but the
rank-local output projection differed. On rank 1, the QKV difference
persisted through convolution, recurrence and normalization. This recurs
across the same two projection families already implicated at layers 29–31.
A matched QKV intervention is needed before attributing the rank-1 output
difference independently. Strict raw logits and the same diagnostic wire
remained rejected. Endpoint health and streaming recovered and the lease
was released.

The [combined layer-33 replay](../../benchmarks/results/20261208-ie-026/qwen4-layer33-combined-solo-causal.json)
`ie026-a12-gdn33-combined.ccPrYo8q` verified both guarded replacements on
both ranks and both mixed placements with exact stock peer preservation.
The effective QKV, convolution, recurrence, normalization and full GDN return
matched solo in all eight comparisons. The stock rank-local output tap,
which runs before replay, still differed despite exact normalized input.
The raw verifier still differed in all eight comparisons and the diagnostic
on response changed. Both frozen off responses matched. The endpoint was
restored and its health, streaming and lease release were verified.

The [tail replay after layer 33](../../benchmarks/results/20261208-ie-026/qwen4-decoder-tail-after-layer33-replay.json)
`ie026-a12-tail-after33.hC4ePZx7` found the first remaining block output
difference at layer 34 in all eight comparisons. The block outputs at layers
31–33 were exact. Residual and injection at layer 33 were outside the trace.
The previous diagnostic on hash and both frozen off responses matched. Raw
verifier logits still differed. Endpoint health, streaming and lease release
were verified.

The [late projection family replay](../../benchmarks/results/20261208-ie-026/qwen4-late-projection-family-replay.json)
`ie026-a12-late-projection.lE2oEOLT` tested twelve layer-34–39 projection
sites on both ranks and both placements in one run. All 48 paired receipts
had exact focal inputs, exact solo replacements and preserved stock peer
rows. Stock differed in 46 of the 48 receipts. The two exact stock cases
were the rank-1 layer-37 output projection. Decoder block outputs matched
through layer 38 in all eight comparisons. Layer 39 block output and raw
verifier logits still differed in all eight. The probes preserve the frozen
off responses. Endpoint health and streaming restored and the lease released.

The [layer-39 boundary panel](../../benchmarks/results/20261208-ie-026/qwen4-layer39-attention-mlp-boundary.json)
`ie026-a12-layer39-boundary.WQIre0Xu` found all three layer-38 exit tensors,
layer-39 attention input and the replayed attention return exact in all
eight comparisons. Layer-39 MLP input and block output differed in all
eight. The next discriminator is the MLP HyperConnection combine-and-mix
path between the exact attention return and the first differing MLP input.
The panel preserved both frozen off responses and the preceding diagnostic
on hash. Raw logits remained divergent. Endpoint health and streaming
passed after restore and the lease was released.

The first layer-39 HyperConnection trace `ie026-a12-hc39-frontier.EmEKhEnu`
ended before the intervention panel. The new tap leaked into the frozen
control panel and worker logs confirmed that the 16 MiB capture cap stopped
it. The follow-up gates all new site captures on the intervention marker
and replaces redundant layer-38 exit measurements with the layer-39
HyperConnection inputs. The archived layer-38 comparisons remain available.
The original endpoint passed health, streaming and lease release. No
operation-level result was graded from the interrupted run.

The [scoped layer-39 HyperConnection trace](../../benchmarks/results/20261208-ie-026/qwen4-layer39-hc-frontier.json)
`ie026-a12-hc39-scoped.ydzS62wk` preserved both frozen off responses
and the prior diagnostic on hash. Both ranks and placements matched
the solo residual, attention output, incoming injection, combined
residual and normalized input in all eight comparisons. The low-rank
down projection was the first differing measured stage. Up projection
and MLP input also differed. The up projection had different incoming
arithmetic on this witness, so independent up-projection attribution
requires the matched down replay first. Raw logits still differed.
Endpoint health, streaming and lease release were verified.

The [layer-39 causal replay](../../benchmarks/results/20261208-ie-026/qwen4-layer39-hc-causal.json)
`ie026-a12-hc39-replay.1cCVXnUh` proved exact down-projection inputs,
with the stock discrepancy confined to the fourth focal row in all four
rank/placement receipts. Down substitution preserved peers. At the up
projection, all inputs and stock outputs already matched solo, so the
up replay made no numerical change. The MLP input and block output matched
solo in all eight comparisons. The frozen off responses and prior diagnostic
on hash remained exact. Raw verifier logits still differed. The final
layer's residual and outgoing injection, final combine and norm, and LM
head remain to be distinguished. Health, streaming and lease release passed.

The [final mixer trace](../../benchmarks/results/20261208-ie-026/qwen4-final-mixer-frontier.json)
`ie026-a12-final-mixer.23kuAZIu` preserved the full decoder replay and
all peer rows. The outgoing layer-39 residual, block and injection and both
final mixer outputs matched the solo controls in all eight comparisons.
Raw verifier logits still differed, narrowing the next trace to verifier
row selection, LM-head dispatch and logits processing. Both frozen off
responses and the preceding diagnostic on hash matched. Endpoint health,
streaming and lease release passed.

The [verifier hidden-state receipt](../../benchmarks/results/20261208-ie-026/qwen4-final-verifier-hidden-identity.json)
cross-checked packet ownership and positions 49–52 against the existing
verifier capture. The exact hidden tensor passed to logits computation
matched across all eight rank/placement frames. Output logits formed two
distinct hashes, one shared by all four M4 frames and one shared by all
four M8 frames. The verifier tap is after optional masking and precedes
rejection sampling. This rules out selecting different hidden values on
the measured witness. The next live discriminator should capture the
projection output before masking and separate rank-local vocabulary
projection from gather or logits processing. The assessor now reports
hidden equality explicitly.

The first LM-head panel `ie026-a12-head-frontier.29cxSPF5` reached the
fourth focal packet but exceeded the 16 MiB budget while cloning the
second full-vocabulary tensor. No comparison was graded. The follow-up
captures only the rank-local pre-gather output and uses the existing
verifier receipt for the post-mask comparison. Endpoint health, streaming
and lease release passed after the diagnostic exited.

The [bounded LM-head trace](../../benchmarks/results/20261208-ie-026/qwen4-lm-head-local-frontier.json)
`ie026-a12-head-local.0HwvlzQb` found rank-local vocabulary projection
outputs different in all eight comparisons, despite identical selected
hidden tensors. The tap is immediately after the head projection, before
vocabulary gather, scaling, masking or sampling. The strict verifier
still differed and the previous diagnostic wire hash and both frozen
off responses matched. Both brackets drained. Endpoint health, streaming
and lease release passed. The next test is a guarded causal head replay
with an independent arithmetic reference for the measured head descriptor.

The [causal LM-head replay](../../benchmarks/results/20261208-ie-026/qwen4-lm-head-solo-causal.json)
`ie026-a12-head-replay.PQmb2RDe` used matching BF16 hidden inputs at
the two M8 placements per rank and preserved the native peer rows.
The observed rank shard projects hidden width 2,048 to 124,160 vocabulary
columns. Replacing only the four focal output rows before gather restored
exact verifier logits in all eight comparisons at positions 49–52.
The full diagnostic response retained its prior rejected hash, so
request-wide parity is still open. This proves the causal operation on the
captured position range, without qualifying a numerical implementation.
An independent checkpoint-backed head reference and broader failing
position coverage are still needed. Both frozen off responses matched.
Endpoint health, streaming and lease release passed.

The [independent vocabulary projection reference](../../benchmarks/results/20261208-ie-026/qwen4-lm-head-independent-reference.json)
for `ie026-a12-head-operands.N73JnaQd` verified the captured inputs and
stock outputs against the witness hashes, matched both runtime weight
digests to the BF16 checkpoint shards at `3a6923b9`, and certified
496,640 BF16 output words per rank. Both M8 placements differed from
stock M4 by 170 and 188 words on ranks 0 and 1 respectively. Against
correct rounding, M4 differed by 132 and 178 words, and M8 by 99 and 125.
The successful causal stock replay and the certified invariant reference
therefore have different numerical contracts. Neither establishes
request-wide parity. Comparison with the frozen request still found
transaction-retry token IDs, text, logprobs and speculative counters
different at both paired placements after the focal head replay.
Endpoint health, streaming and lease release were verified.

The [positional response evidence](../../benchmarks/results/20261208-ie-026/qwen4-position-wire-after-head-replay.json)
from `ie026-a12-position-wire.3wCtLcKj` reproduced the preceding causal
replay, including exact focal verifier logits, the same diagnostic on
hash and both frozen off responses. In both paired placements the
transaction-retry first differing returned token moved from zero-based
query position 49 to 56. Its first reported chosen-token and top-logprob
differences moved from 49 to 52. These are API output positions derived
from the reported prompt token count. They do not establish that the
row at 52 in the captured verifier packet supplied that returned score.
The C# request kept identical tokens but differed in both logprob fields
at 58–88 in both arms. The next discriminator is to associate accepted
or replacement emissions with their precise verifier packet positions
and retain a matched forced-history control at the first later failure.
Both brackets drained, and endpoint health, streaming and lease release passed.

Archived transaction-retry packets after the focal LM-head replay share
scheduled input and proposal HMACs at host checkpoints 49, 53 and 56
across solo and both paired placements. Their device query windows are
49–52, 52–55 and 53–56, respectively. Thus API query position 52 overlaps
two windows. The first verifier receipt emitted three tokens with one
rejection, so seeing exact raw logits across all four scheduled rows does
not identify which packet supplied the returned score at position 52.

The expanded trace initially stopped during startup because a reused
processor passed the old observer signature. Staging the matching processor
restored startup and the frozen control. The intervention then exposed a
second observer bug: device coordinates were read before the packet drain
materialized them. The revised observer obtains the coordinates at drain
after verifying packet ownership. Both interrupted sessions restored
endpoint health and streaming and released the lease. No new live emission
comparison was graded.

The [packet emission join](../../benchmarks/results/20261208-ie-026/qwen4-verifier-packet-emissions.json)
`ie026-a12-emissions.MEwV65yD` mapped the first packet (host checkpoint 49)
to returned positions 49–51 and the following packet (host checkpoint 53)
to position 52 in every solo and paired arm. The match was unique within
each packet's recorded coordinates by emitted token digest. At checkpoint
53, the scheduled focal input HMAC remained exact across both ranks and
placements, but selected hidden states and raw logits differed. The
remaining logprob mismatch therefore carries a new target hidden-state
difference and needs a matched decoder and state trace at checkpoint 53.
The prior focal packet still passed strict raw equality. The complete
diagnostic response and both off responses retained their previous hashes.
Endpoint health, streaming and lease release passed.

The [checkpoint-53 block scan](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-decoder-blocks.json)
`ie026-a12-followup-decoder.SRObG7VT` found layer 0 block output exact
and layer 1 block output different in all eight comparisons. The scheduled
inputs remained exact and the earlier intervention was unchanged.
Layer 0 residual and injection were outside this scan, so the next trace
must separate those exit components from the operations within layer 1.
Both frozen off responses matched, and endpoint health, streaming and
lease release were verified.

The [checkpoint-53 early exit trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-early-exits.json)
`ie026-a12-followup-early.uJQgrBbl` verified exact block, residual and
injection at layer 0 in all eight comparisons. At layer 1, the residual
and block output differed in all eight while outgoing injection matched.
The next trace should bracket layer-1 attention inputs and returns and
compare recurrent and convolution entry state under the same history.
The prior on wire and frozen off responses matched. Endpoint health,
streaming and lease release passed.

The [checkpoint-53 layer-1 state trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer1-state.json)
`ie026-a12-gdn1-followup.1irkRAoz` found exact layer-1 attention input,
convolution and recurrent entry-state hashes, and accepted-token count
in all eight comparisons. The attention return, MLP input, block output
and residual differed in all eight. The prior rejected wire and both
frozen off responses matched. This narrows the first observed difference
to in-layer GDN arithmetic on equal observed input and carried state.
Endpoint health, streaming and lease release passed.

The [checkpoint-53 layer-1 operation trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer1-operations.json)
`ie026-a12-gdn1-operations.3cB7cIXQ` matched convolution and recurrent
entry state, QKV, A/B, convolution output, recurrence, Z and normalized
projection input in all eight comparisons. The first differing operation
was the rank-local GDN output projection on both ranks at both placements.
This repeats the descriptor-family failure on a later verifier packet,
with no measured state restoration difference at entry. Both brackets
drained and preserved the previous diagnostic response and frozen off
responses. Endpoint health, streaming and lease release passed.

The [checkpoint-53 layer-1 causal replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer1-replay.json)
`ie026-a12-gdn1-replay.VqNnYei6` proved exact normalized inputs and
replacements on both ranks and both placements, with native peer rows
preserved. The attention return matched solo in all eight comparisons
after replay. MLP input, residual and block output still differed,
leaving an independent post-attention discrepancy. The observed local
projection tap precedes the substitution and retains the stock mismatch.
Both frozen controls matched and endpoint health, streaming and lease
release passed.

The [checkpoint-53 layer-1 HyperConnection trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer1-hc-frontier.json)
`ie026-a12-hc1-followup.O3kvPhWu` found that the MLP HyperConnection
already receives a differing residual on the third focal row in both
peer placements and on both ranks. Its attention block input and
incoming injection matched after the GDN output replay. Normalization,
down and up inputs then differed on that row. Both guarded HyperConnection
replacements preserved stock because their operands were unequal.
This locates an earlier residual-only difference between layer-0 exit
and the layer-1 attention residual, despite exact layer-1 attention
input. The pending combine, the PLE contribution when present, and the
attention HyperConnection mix need separate taps. The endpoint passed
health and streaming after restoration and the lease was released.

The `ie026-a12-attn-hc1.ZZPGUgIk` trace drained but did not capture the
attention HyperConnection combine-and-mix branch. Source reconciliation
showed why: the published config names PLE layer `2` using one-based IDs,
and the constructor compares `self.layer_idx + 1`. Decoder layer 1 therefore
materializes the pending combine, applies PLE, then calls the standalone
attention mix. The revised probe fingerprints the residual immediately
after the pending combine and immediately after PLE on that actual path.
The first trace was not graded for that boundary. Endpoint health,
streaming and lease release were verified.

The checkpoint-53 PLE boundary trace `ie026-a12-ple1.t24murew` at
`6f60856bc229ce4c8e030e04dd4fb0b8dbc21588` drained both panels.
The second panel matched all three wires from the previous HC trace,
including the rejected diagnostic response. Its scheduled inputs and
guarded replay checks passed. Across both ranks and both peer placements
(eight paired-to-solo comparisons), the four focal residual rows matched
before PLE. Rows 2 and 3 (zero-based) differed after PLE in every
comparison. The GDN attention return still matched after substitution.
This isolates the first observed residual mismatch to the PLE branch at
this checkpoint. It does not distinguish retrieval, projection, gating,
convolution, or state entry. Reuse the existing PLE internal taps and
checkpoint-backed K/V reference at the verifier geometry before proposing
a repair.

The sealed input manifest SHA-256 is
`b957449ea35ce42fada15e07a05434e3b2abfe8552292e09c2cf4bb4762ee786`.
The independent decoder grade in `assessment/ple1.json` has SHA-256
`503f1b704df648bcb94b6e86bbb91d0a0e667b87bef9246202ef64b072220d77`.
The wrapper returned 1 at the deliberate diagnostic-only gate after
drain. The original experimental endpoint passed health and streaming
with two content chunks, a finish event and the terminal marker. The
research container exited and the exclusive lease was reacquired and
released independently.

The internal PLE trace `ie026-a12-ple1-ops.101mzkf8` reused the
historical embedding, K/V, gate and convolution-input boundaries with
the resident verifier's focal-row observer. Both panels drained, and
the three panel-two wires matched the preceding run byte-for-byte.
The assessor verified the packet and replay contracts in all eight
paired-to-solo comparisons. Dequantized embeddings and the incoming
residual matched across all four focal rows. The packed projection was
the first differing operation on both ranks and peer placements.
Key differed on all four rows. Value, gate output, convolution input
and final PLE output differed on zero-based rows 2 and 3. The trace
identifies the same operation family as the prior prefill witness at
this separate verifier geometry. It does not independently qualify the
projection or establish short-convolution parity on equal operands.

The sealed input manifest SHA-256 is
`de8fe5c9b47eb70135625d05c013f5f9f5d69c1671097df43100897a01956cbf`.
The grade `assessment/ple1-operations.json` has SHA-256
`3046d5b956a34bdd81023efe115d55941d55ec1d07deded3d5027e93b601a8cd`.
The wrapper reached the deliberate diagnostic-only stop after drain.
The next discriminator is checkpoint-backed replay of both packed halves
at the actual solo and mixed verifier geometries with the independent
K/V arithmetic reference.

Final readback verified original endpoint health, two streamed content
chunks, one finish event and the terminal marker. The research container
exited and the exclusive lease was independently reacquired and released.

The [checkpoint-backed PLE verifier reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-ple-kv-reference.json)
used six private raw frames from `ie026-a12-ple1-operands.36dq3mcs`.
It verified the previous wires and layer fingerprints, raw row hashes,
and the replicated live packed weight against the pinned checkpoint.
With identical focal embeddings, each M8 placement differed from M4
by five K words and two V words per rank. The independent rounded FP64
reference certified all 40,960 focal words per rank. Stock M4 differs
from that reference by two K words and zero V words. Stock M8 differs
by five K words and two V words. Neither stock geometry is therefore
the canonical arithmetic reference for packed K/V. The reference
resolved all rounding intervals without rational fallback. Isolated
native dispatch replay, held-out qualification and downstream causal
substitution remain open.

The input seal SHA-256 is
`a75c303d743831f13f2c86f67f5283d499d132cbe15eebeabce4946ff1931802`.
The diagnostic bracket drained and returned the expected rejection.
The original endpoint passed health and streaming after restoration, the
research container exited, and the exclusive lease was independently
reacquired and released. Raw frames remain mode 0600 in ai-deploy scratch.

The [isolated native PLE verifier replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-ple-kv-native.json)
`ie026-a12-ple1-native.22zNvDZs` reproduced every packed stock output
word, including peer rows, on both original R9700 ranks in all six
rank/placement cells. It used the pinned packaged ROCm implementation,
replicated checkpoint weight and complete captured inputs. The one-row
native call matched M4 for both halves but retained the same two K-word
differences from the independent reference in every cell. It is a
reproducible stock-order control and fails the canonical K contract.
The isolated stock GPU-event medians were 76.08–83.52 μs at M4 and
86.80–87.32 μs at M8. These measurements include the GPU launch gap
between events and do not measure serving latency. Device kernel symbols
were not collected.

The run seal SHA-256 is
`c4019fa5331d96e735b946f65ba19c3ae7c4ab79efa2c8159cdee8a94b3997d5`.
It exited 0, verified endpoint health and streaming after restoration,
and released the exclusive lease. Preserve the six exact stock results
as negative controls for a guarded causal substitution of the independent
reference at the PLE output boundary.

The guarded canonical PLE intervention `ie026-a12-ple1-canonical.00yem_pb`
substituted only the four checkpoint-53 rows, in both solo and both
paired placements on each rank. It required exact authenticated input
and stock bytes, verified the written canonical bytes, and compared
native and substituted peer rows directly. All eight receipts passed.
Both frozen off responses, the full diagnostic on response and all
positional response records reproduced byte-for-byte. PLE internal
boundaries, the residual after PLE, and the layer-1 exit residual,
injection and block output matched in every paired-to-solo comparison.
The only differing measured layer-1 site was the pre-substitution
rank-local GDN projection. The existing GDN replay still restored its
attention return. Hidden states and raw verifier logits differed in all
eight comparisons. This establishes the local contribution and leaves
later decoder stages and integrated correctness open.

The sealed inputs were
`69e7bb672e35e7f66006b2f1f94d980ec67a0b0b9ca1ac20dd270fed5a283cb7`;
the independent guard and decoder grade in `reference/canonical-grade.json`
was `566581f293304173241bbf9f79c9fc4c4eb23f6a3bf1b2d57b026f2bd8c9b221`.
The wrapper reached its deliberate diagnostic-only stop after drain.
The original endpoint passed health and terminal streaming after
restoration, the research container exited, and the exclusive lease was
independently reacquired and released. The next matched bracket should
trace subsequent checkpoints and decoder exits with the same guarded
intervention chain, retaining the raw-logit gate.

The checkpoint-53 decoder-tail panel `ie026-a12-ple1-tail.yscxbp28`
retained the guarded PLE and GDN interventions and expanded the resident
observer to all 40 block exits. It also captured residual and injection
on layers 0–4. All three wires and the on-wave positional records
matched the preceding canonical trial. The fixed 16 MiB capture guard
remained active, both panels drained, and the independent grader verified
the focal and peer replacement receipts.

Layer 1 still exits exactly. The earliest differing decoder exit is
zero-based layer 2, a GDN layer on this checkpoint. Its residual and
block output differ in all eight comparisons. Its outgoing injection
matches in all eight. Every subsequent measured block stays divergent,
and the raw verifier hidden and logit comparisons still fail. These
exit boundaries isolate the next layer to inspect. They do not establish
whether layer 2 first differs in HyperConnection mixing, native recurrent
state, GDN arithmetic, or another operation. Reuse the matched layer-2
operator observers at checkpoint 53 before proposing an intervention.

The input seal was
`f7e1248f9536d99c057988edd3fca31ad72008fd6b2fb32ad0c5c63230a9d355`;
the independent grade `reference/decoder-tail-grade.json` was
`bf43b2b632fc0575bc084209dce8c977d311be79cabe209dc1218bb200693eff`.

The wrapper reached its deliberate diagnostic-only exit after drain.
The experimental endpoint passed health and terminal streaming after
restoration. The research container exited and the exclusive lease was
independently reacquired and released.

The focused layer-2 trace `ie026-a12-gdn2-c53.j0bfvxu4` reused the native
Triton GDN taps and captured the layer-2 state read at checkpoint 53.
The three wires and on-wave positional records matched the frozen
decoder-tail run. The independent grade verified both ranks and both
mixed placements against the two solo captures. Current layer-2
attention input, A/B and Z matched in all eight comparisons. Packed QKV
and the convolution output differed in all eight. The incoming
convolution history digest also differed in all eight, while the
recurrent entry digest and accepted-token count matched. Recurrent
output and normalized projection input differed in four comparisons
each. The attention return and raw verifier logits differed in all eight.

This identifies two unequal inputs to the layer-2 convolution at the
same checkpoint, one from the current projection and one from prior
history. The data do not establish whether the historical difference is
an independent state-handling defect or inherited projection drift.
Isolate the packed projection with checkpoint operands and qualify
separate and joint substitutions of current QKV and convolution history,
using wrong-position and stale-state controls. Keep the full-logit gate.

The input seal was
`ab969d5df979ee1e61064feb784eecb176cf21be15e6cf5beaf30483dd231b17`;
the independent grade was
`27066a661423c005dbd40f9771be3b548c848c717148a985896f0d664406df1b`.
The initial offline grader expected layer 1 in the state receipt. The
corrected grader validated the existing layer-2 capture without rerunning
the model. The wrapper reached its deliberate diagnostic-only exit after
drain. The original experimental endpoint passed health and terminal
streaming, the research container exited, and the lease was verified free.

The [layer-2 QKVZ and history capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn2-operands.json)
`ie026-a12-gdn2-operands.l9dqg1ns` replayed all three frozen wires and
on-wave token positions exactly. The six complete packed operands were
authenticated against rank-local checkpoint weights and the live
attention/QKV/Z fingerprints. The independent FP64/BF16 reference
certified 24,576 focal words per rank. Both M8 placements differed from
M4 by four QKV words per rank, with exact Z. Rank 0 stock M4 and M8 each
differed from the reference by two QKV words at different coordinates.
Rank 1 M4 matched the reference and both M8 placements differed by four.

The eight state comparisons verified the actual contiguous read window
[2,5) selected by three accepted tokens against the live entry receipts.
Rank 0 had one different word at the newest retained history sample.
Rank 1 had two at the middle sample and one at the newest. All other
words in the six-sample slots matched. The raw frames remain private in
ai-deploy scratch. The next native control should substitute QKV and
the three history samples independently, then jointly, preserving
peer slots and holding the recurrence entry fixed.

The input seal was
`276d3bb56e3f55df685ae222538b303f80c7d03d47c1ce34cfc66ada44f6cf49`
and the independent report was
`cd8ae28b18804fb69e83c9531fb90241b44c23e61556056c5f537fde6f484e8e`.
The wrapper reached its deliberate diagnostic stop after drain. The
experimental endpoint passed health and terminal streaming, the research
container exited and the exclusive lease was independently released.

The [native layer-2 convolution counterfactual](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn2-convolution-native.json)
`ie026-a12-gdn2-conv-native.U3o6HKrP` replayed the captured checkpoint-53
focal convolution output byte-for-byte on both ranks in M4 and both M8
placements. The compact scratch used actual packed QKV and authenticated
focal history with a fixed synthetic peer history. The peer output and
next-state slot stayed exact across all mixed counterfactual arms.

On rank 0, the two differing convolution words cleared with current QKV
substitution alone, while history substitution alone preserved both
differences. On rank 1, the one differing word cleared with history
substitution alone, while current QKV alone preserved the difference.
Joint substitution cleared all four rank/placement cells. The same
held for the joint arm with independently rounded canonical QKV, whose
solo convolution output matched stock solo on both ranks. The history
controls changed at least 11,939 output words per rank/placement.
The wrong accepted-position and shifted stale-slot controls selected the
same effective three-sample history on this fixture. They validate the
sensitivity to that history shift, rather than two independent failure
mechanisms.

The input seal was
`580d1a11603c11ef728dd69db147254c119b0956598b09150ebc7cb3c331da85`.
The isolated run exited 0. Endpoint health and terminal streaming
passed after restoration and the GPU lease was verified free. This
qualifies the local native convolution counterfactual. A guarded
whole-model intervention must still verify live history placement,
unaltered peer state, recurrent output, decoder boundaries and raw
verifier logits.

The first live layer-2 joint trials
`ie026-a12-gdn2-joint.qq4lx2lb` and
`ie026-a12-gdn2-joint-retry.pqm37j8t` stopped at the descriptor guard
before applying the layer-2 correction. Both restored the original
experimental endpoint and completed terminal streaming. The second
receipt identified the actual state tensor as BF16 shape
`(214,4096,6)` with strides `(6266880,1,4096)`. The live cache
interleaves layers between slots, while the isolated reference used a
compact outer pitch. QKV was the expected `(6144,1)` packed row view.

The follow-up harness preserves the live inner strides and explicitly
calculates a compact 24,576-element slot. Three slots including the
reserved null slot occupy at most 144 KiB. The live stock shadow must
reproduce the frozen focal output before any substitution. The joint
path also authenticates the current request, QKV and history bytes,
reads back the replacement, and compares the actual peer output and
state to the stock shadow. The staged compact run
`ie026-a12-gdn2-compact.hkg30_7v` is a separate guarded trial.

The compact trial reached the packet identity guard, past the live
cache descriptor check. It stopped before mutation because the packet
HMAC field exists only after drain. The next staged observer computes
the identical digest from the four focal IDs in the bounded on-device
packet snapshot. It preserves authentication before state mutation.
The compact trial restored the experimental endpoint, verified terminal
streaming and released the lease. No whole-model numerical pass is
claimed from these stopped trials.

The authenticated live layer-2 joint run
`ie026-a12-gdn2-live-auth.dodcvf94` drained both panels and preserved
both frozen off responses. The eight live verifier receipts proved
stock-shadow focal fidelity, checked QKV and history readback, and
preserved actual peer convolution output and state. Paired focal
convolution, recurrence and normalized projection input matched their
solo counterparts in all eight comparisons. Layer-2 exit block,
residual and injection also matched. Its rank-local output projection
and TP-reduced attention return still differed on the same normalized
inputs. This supplies a direct next operation-family witness. The raw
verifier hidden state and logits still differed in all eight comparisons.

The diagnostic on response changed. Each paired focal stream had
24 differing emitted token IDs and 28 differing position-score records
out of 32 versus the preceding rejected response. The peer and both solo
position records remained byte-identical. The wire change must stay
visible in any subsequent assessment. This is a causal diagnostic result
with an open end-to-end gate.

The input seal was
`98c2e90370c33905a76a8334b94ef45c87d661202cc956a79df2b2d3e48e38a6`
and the independent grade was
`8225902465c559cb647b8693fc226d7461532fb9eac5a01408713cc6e42c5aec`.
The wrapper reached its deliberate diagnostic-only exit. The original
experimental endpoint passed health and terminal streaming, the research
container exited and the lease was verified free.

The [layer-2 GDN output projection reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn2-out-reference.json)
`ie026-a12-gdn2-out.t931ef6e` reproduced the three prior wires and
on-wave positional records under the joint convolution correction.
The checkpoint shards authenticated all six captured projection frames.
Focal normalized operands were exact across M4 and both M8 placements.
Each M8 differs from M4 by two rank-local BF16 words on rank 0 and four
on rank 1. Both stock shapes differ from the independent reference by
two words on rank 0 and three words on rank 1.

The BF16 sum of the captured stock rank outputs matched the observed
TP-reduced output on both ranks for all three geometries. The sum of
the canonical rank references matched both M8 reduced outputs and
differed from the stock M4 reduced output by one BF16 word. The
observed TP difference is explained by the rank-local projection
on this witness. The result supports canonical rank-local replay
through the native collective with unchanged peer rows and continued
raw-logit checks. It makes no general claim about collective arithmetic
or other decoder layers.

The input seal was
`bfb9b928dc76139ba74976dec961e195783bfba4b6fe29a8ca42f79b13565767`;
the offline collective grade was
`b380c3c68066a3ea7f7671c95f96d9aa243145cae7aa7b4644f4eec91477547c`.
The wrapper reached the deliberate diagnostic-only exit. Endpoint
health and terminal streaming passed on restoration, the research
container exited, and the exclusive lease was verified free.

The guarded layer-2 output-reference trial
`ie026-a12-gdn2-out-ref.7xfk1mty` applied the certified rank-local
projection before the stock TP collective. All eight focal/peer
receipts passed. Each reduced focal row matched the independent
canonical sum in the solo and mixed placements on both ranks.
Replayed rank-local output, reduced attention return and all three
layer-2 exit components matched in all eight comparisons. The stock
pre-substitution taps still showed the original QKV and output-projection
differences. The first remaining decoder exit divergence is zero-based
layer 3, a full-attention layer, whose block and residual differ while
its outgoing injection matches. All eight verifier hidden and raw-logit
comparisons still fail.

The full diagnostic wire and every peer, solo and paired token-position
record matched the preceding joint-convolution trial byte-for-byte.
The unchanged paired wire is still the rejected control. The input seal
was `403c7d5e6126feddbfd0fb383e01e79bbf60f9fc2e24fd66f087a434ddf02d80`
and the independent grade was
`334521bb64716eca3e564e2a5cc2dc731337008c43267494257599d515e10886`.
The next operation-family check should reuse the historical layer-3
QSA observers to separate query and selector behavior, carried KV,
attention arithmetic and the output projection before any intervention.

Both panels drained and the wrapper reached the deliberate diagnostic
stop. The original endpoint passed health and terminal streaming, the
research container exited, and the exclusive lease was verified free.

The layer-3 QSA follow-up `ie026-a12-qsa3-c53.19pd72i_` reused the
existing attention and row-parallel projection taps at checkpoint 53.
It retained the layer-1 PLE and layer-2 joint convolution and output
interventions. Both panels drained, guards passed, and the three prior
wires and on-wave token-position records matched byte-for-byte.

The carried residual and layer-3 attention input matched in all eight
comparisons. The raw and effective packed QKV and derived main query
differed in all eight. Selector indices, attention output and gated
output-projection inputs matched exactly. Rank-local output projection,
TP-reduced attention return, downstream MLP and layer-3 exit block and
residual differed in all eight. The exit injection matched. This shows
two projection differences with separate boundaries. The upstream QKV
difference did not change the measured current attention output. The
rank-local output projection introduced a new difference on matched
inputs. These observations do not qualify carried KV across later
packets. Raw verifier hidden state and logits remained unequal.

The input seal was
`0c6886bec6c03171c56d4f8bf285fbafa53b5347c14ca39c2372e727f7fc249b`
and the independent grade was
`33ddd9d294ed94acdebc8dfff83820324ef5360decb2df26be49f7daaf1d437b`.
The original experimental endpoint passed health and terminal streaming
after the intentional diagnostic exit. The research container exited and
the exclusive lease was verified free.

The [QSA projection reference panel](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa3-projection-reference.json)
`ie026-a12-qsa3-projections.jx2tw93j` captured packed QKV and rank-local
output operands for both ranks and all three verifier geometries in
one resident run. Both projections reproduced the prior observer
fingerprints. The checkpoint stack authenticated all twelve private
frames and the two independent reference calculations. The three
wires and on-wave token positions matched the prior diagnostic panel.

At the packed QKV boundary, each mixed placement differed from solo
by two Q/gate words on both ranks, plus one K and one V word on rank 1.
Rank 0 stock solo was exact to the reference. Rank 1 differed by one
Q/gate and one K word in solo and one Q/gate and one V word in mixed.
The K/V differences warrant a separate carried-state check even though
the current attention result matched.

At the output projection, each mixed placement differed from solo
by two local words on each rank. The sum of captured stock ranks
reproduced the live collective exactly. The independently certified
sum matched stock solo and differed by one BF16 word from both mixed
placements. This supports guarded rank-local output substitution
independently of a QKV producer experiment.

The run seal was
`f9b8fd47a43380b1a64bc654eb8403687d6eaadf7622916e7ce74bb2a9ec0e4f`
and the offline grade was
`95d82910f6d2212499bcd37e57051339327422cfd0e4cec7a8e0969ae00add4e`.
Both panels drained and the original experimental endpoint passed
health and terminal streaming after the deliberate diagnostic exit.
The research container exited and the lease was verified free.

The guarded QSA output-only trial `ie026-a12-qsa3-out-ref.7h9_bw0u`
used the same sealed focal-row replay as the GDN output and PLE K/V
checks. The live TP-reduced rows matched the independent canonical sum
in both solo and both mixed placements on both ranks. The replay
receipts verified unchanged rank-local peer rows. Layer-3 attention
return, MLP boundaries and decoder exit matched in all eight
comparisons. The layer-4 exit also matched. The earliest remaining
observed block divergence was zero-based layer 5, and all eight raw
verifier hidden and logit comparisons still failed.

The two frozen off responses, both solo position records and both
mixed peer position records remained byte-identical. Relative to the
prior rejected response, each mixed focal result changed 24 of 32
emitted token IDs and 28 position-score records. The packed QKV and
main-query differences remain observed at layer 3. The output-only
intervention leaves possible later carried-KV effects unqualified.
The next bounded test should keep the qualified focal output
intervention, preserve its new diagnostic wire and sample the next
GDN operation boundaries and carried state.

The input seal was
`32f76f42de490800ede2af04a2145e96451af28aeb6f1f17f60b3978a9bb813b`
and the independent grade was
`938a0f0b5c207a1b8b935663b7934609ceaf4f798303bad4a77a4bbb4dbe7495`.

Both panels drained before the deliberate diagnostic stop. The original
experimental endpoint passed health and terminal streaming after
restoration, the research container exited and the exclusive lease was
independently verified free.

The [layer-5 GDN verifier references](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn5-reference.json)
`ie026-a12-gdn5-retry.or1e_rln` reused the native packed-projection
and state taps while preserving all earlier checkpoint-53 interventions.
The first attempt `ie026-a12-gdn5-c53.5mddvvkr` stopped at the
16 MiB cap because the new taps leaked into the baseline panel. The
retry explicitly restricted them to the marked panel and left the cap
unchanged. A CPU regression verifies that an unmarked resident panel
does not charge the layer-5 taps.

Both panels drained on the retry. The three wires and on-wave token
positions matched the preceding rejected diagnostic. Layer-4 exit,
layer-5 attention input and the native convolution and recurrent entry
state matched in all eight comparisons. The packed QKV and Z
projections differ in both mixed placements on both ranks. The
checkpoint-backed split counted one QKV word on each rank, plus two
Z words on rank 0 and one on rank 1. The native convolution, recurrence
and normalized input differed only on rank 0. On that rank, using the
actual changed operand changes 40 independently rounded output words,
so the observed output cannot be attributed to shape alone. On rank 1,
the normalized input and its independent reference stayed exact
across geometries, while the rank-local stock output differed from
the reference by one word in solo and two in each mixed placement.
The BF16 sum of the captured native outputs reproduced the live TP
reduction. Raw verifier logits remained unequal.

This is a second checkpoint-53 GDN occurrence with the packed
projection and output-projection families separated. The incoming
history is already exact on this witness. Canonical packed QKV/Z
needs to precede a matched rank-0 output test. The rank-1 evidence is
already a same-operand output-projection witness.

The input seal was
`7bbb029894a779154b4e99b758225120edc391c2bd0a9ea5979f2b2a9d19d822`;
the boundary grade was
`386c8d021d077db250329a2e27f463e486d968a8cf915144f62287bae0200c41`.
The experimental endpoint passed health and terminal streaming after
restoration, the research container exited, and the lease was verified
free. Both runs reached a safe exit under their original safeguards.

The guarded layer-5 QKVZ trial `ie026-a12-gdn5-qkvz-ref.3_2nvncd`
substituted the independently rounded packed projection at checkpoint
53, leaving live GDN state handling unchanged. The guards verified all
eight focal input, stock output, canonical output and packed peer-row
receipts. QKV, Z, convolution output, recurrence and normalized output
projection input matched solo in all eight comparisons. The layer-5
block output and injection matched, but the attention return and exit
residual still differed. Both raw verifier comparisons remained unequal.

The [captured output projection after QKVZ replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn5-out-after-qkvz.json)
authenticated equal normalized operands across the three geometries on
both ranks. In each M8 placement the rank-local stock output differed
from stock M4 by two BF16 words on rank 0 and three on rank 1. The BF16
sum of captured contributions matched both live ranks. The certified
sum matched both mixed outputs exactly and differed from M4 by two
words. This establishes a matched rank-0 output witness after fixing
its upstream operand and a repeated rank-1 output witness.

The two off responses and all peer position records were byte-identical
to the previous panel. Versus that rejected diagnostic, each paired
focal response changed 24 token IDs and 28 position-score records.
Each solo focal response changed 22 IDs and 28 position-score records.
These new rejected wires must be carried forward as controls.

The sealed input hash was
`94c48671ce9e5b2edc9b3d53bdac064bdc3a6727b235cae0daaa988c64e4ba00`.
The boundary grade was
`dacf070f550706818f5caf34d3aa1b4e384236f7f9a5b2d990f7df6259ee8162`;
the output reference receipt was
`cef14dbc561803c0d3c299506f8600903b2063ce1ba011e9fa71a8539398b2e5`.
Both panels drained before the deliberate diagnostic stop. The original
endpoint passed health and terminal streaming, the research container
exited, and the exclusive lease was independently verified free.

The first layer-5 output trial `ie026-a12-gdn5-out-ref.otljd8u2`
stopped when the 40-layer capture exceeded the fixed 16 MiB cap.
It restored the original endpoint and produced no complete grade.
The bounded retry `ie026-a12-gdn5-out-narrow.y691o8iq` retained all
earlier numerical interventions and the same cap while limiting
additional block exit observations to layers 6–12. Both panels drained.

The rank-local output reference passed every focal and peer guard.
The live reduced rows matched the certified sum for both ranks and
all frozen placements. Layer-5 output projection, attention return,
residual, injection and block exit now match in all eight comparisons.
The next differing block exit is zero-based layer 6. The matched
emission grader confirmed raw target-logit equality in all eight
checkpoint-49 comparisons and inequality in all eight checkpoint-53
comparisons. Every captured solo, peer and paired focal token-position
record remained byte-identical to the preceding rejected panel. The
frozen off responses also matched. This leaves integrated correctness
open despite the exact local intervention.

The input seal was
`13c0af28c2027ab93467fc2ce890fd8742647cdbe601e7db499f26c54d528f41`;
the decoder grade was
`6a5a50eec87c93284c8dd56ca5b4b9bafabc8dc096d8856e6b299892010ffeb5`;
the matched cross-checkpoint emission grade was
`931af7cacf8d12d57988c442f513e2b0484a6dd271e69622ab7d826a53c9e8e5`.

The deliberate diagnostic exit restored the original experimental
endpoint with passing health and terminal streaming. The research
container exited and the exclusive lease was verified free.

The [layer-6 GDN verifier references](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn6-reference.json)
`ie026-a12-gdn6-c53.aike59s_` retained the earlier guarded corrections
and captured the layer-6 boundary, both projection operands, and
native entry state in one run. The three wires and on-wave positions
reproduced the prior diagnostic. Layer-5 exit, layer-6 current
attention input, accepted counts, and convolution and recurrent entry
state matched in all eight comparisons. Packed QKV differs on both
ranks, by one word on rank 0 and four on rank 1 in each mixed geometry.
Z differs by two words on rank 1 only. The independent checkpoint
reference certified all 24,576 focal packed outputs per rank.

This repeats the layer-5 projection family pattern with the rank roles
reversed. Rank 0 has exact normalized output-projection operands across
geometries, while each native output differs from the independent
reference by one word. Rank 1 receives different normalized operands
after the QKV/Z divergence, and its native output matches the
independent result for each actual operand. The independent rank-1
outputs differ from solo by 74 words. Both observed rank outputs
reconstruct the native TP reduction. The raw verifier logit gate
remains open in all eight checkpoint-53 comparisons. The evidence
supports applying the same staged QKV/Z and output-projection
methodology, with native GDN history preserved on this witness.

The input seal was
`190aec75ac6dd26913ccd7009995da184ae4a8b75bb5cbceb34234fbcce9c885`;
the boundary grade was
`a2e6ab6a8b955aff59b14cbfe82a2197dfdd5f20034a246b708eb375abf88679`.
The exact projection output grade digests are recorded with the
machine-readable receipt. The deliberate diagnostic stop restored the
original endpoint, passed health and terminal streaming, and released
the exclusive lease.

The guarded layer-6 packed QKVZ trial `ie026-a12-gdn6-qkvz-ref.008_pt3x`
reused the authenticated layer-5 reference application. Both frozen
off responses and all diagnostic token-position records stayed
byte-identical. The packed replay guards held on both ranks and
placements. QKV, Z, convolution, recurrence, normalized projection
input, reduced attention return and the layer-6 exit matched in all
eight checkpoint-53 comparisons. All eight checkpoint-49 raw logits
remained exact. All eight checkpoint-53 raw-logit comparisons still
differed.

The [output reference after packed replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn6-out-after-qkvz.json)
bound the now-identical output projection operands to the two
checkpoint weight shards. Rank 0 stock M8 still differs from stock
M4 by one local BF16 word in each placement. Both are one word away
from the independently rounded rank-local reference. Rank 1 is
already exact to its reference. The live TP reduction matches the
independent canonical sum in every tested geometry. An additional
layer-6 output substitution would therefore leave the reduced
focal result unchanged in this witness. Preserve that local
difference as family evidence and use a bounded later-exit sweep
to locate the remaining verifier difference.

The input seal was
`a153af8dbfb7e7dd8e60c845b50605d35063fa1841366478a9f7b1d2eebd2d53`.
The decoder grade was
`13455e0ae185a79a78685452dcfbfb50605c3710f7131cb821a8d7f3762f1b0c`;
the output reference was
`d316aab0aa354709b958f8e497f1dce62d6c9b410afe28552b1ed826e9551d3b`.
Both panels drained before the intentional diagnostic stop. The
original experimental endpoint passed health and streaming and the
exclusive lease was verified free.

The [layer-7 QSA and decoder sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa7-projection-reference.json)
`ie026-a12-qsa7-c53.4gokbkeh` retained the layer-6 packed replay and
checked block exits through layer 12 with the fixed capture cap. The
three wires and on-wave positions reproduced the preceding diagnostic.
Layer-7 attention input, derived main query, selector indices,
attention result, gated projection input, TP-reduced attention return,
MLP boundaries and exit matched in all eight comparisons. The first
remaining differing block exit is zero-based layer 8. Hidden states
and raw logits remain unequal in all eight checkpoint-53 comparisons.

The twelve authenticated QSA frames and checkpoint references explain
why layer 7 needs no additional correction on this witness. In each
mixed placement one rank-1 word in the packed Q/gate section differs
from solo. K and V match the independent reference on both ranks and
all geometries. The rank-0 output projection differs by four local
words between sole and paired execution, but the live TP-reduced
outputs match the independent canonical sum exactly in all placements.
The separate layer-3 carried-KV question remains open.

The input seal was
`f7374e09e1212a5309978e949b0c81dbd944420835b38c3192df869b749492db`;
the boundary and projection grades were
`f378e5028f524b956e705289f2b18dc2a3aecbeced52fb8000337229ad5ce949`
and `b2b10a1399895946f0012466248a8f3320e18d091bc55ad65166835cd69a2690`.
Both panels drained before the deliberate diagnostic exit. The
experimental endpoint passed health and terminal streaming and the
exclusive lease was verified free.

The [layer-8 checkpoint reference panel](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn8-reference.json)
`ie026-a12-gdn8-c53.ktgmz9nn` retained the layer-6 correction and used
one resident pass for boundary, packed projection, state and output
operands. All three response wires and diagnostic token positions
matched the preceding layer-7 sweep. At the measured checkpoint, layer-8
entry residual matched, but the attention input differed by 12 BF16
words per rank in both mixed placements. Native convolution and
recurrent entry state and accepted counts matched in all eight
comparisons. Layer 8 differs through attention, MLP and decoder exit.

Checkpoint-backed packed references were computed independently for
each actual operand. Mixed QKV changes versus solo were 374 words
on rank 0 and 319 on rank 1, with 89 and 68 Z changes respectively.
With each actual packed operand held fixed, stock differed from its
reference by only four mixed QKV words on rank 0 and one on rank 1,
with exact mixed Z. The differing normalized inputs account for
1,501 and 1,319 words of change in the certified output projections.
The captured stock rank contributions also reconstruct the live TP
reduction. This distinguishes inherited operand drift from the smaller
local arithmetic effects. Trace the attention HyperConnection's
pending combine and low-rank mix before considering a layer-8 GDN
projection substitution.

The run seal was
`2060aaf5ab77377fa05cc290e0a91aadc89b8666d93c3124b3324341db2c8bbe`.
The corrected boundary grade was
`4967a06667ffc04da267f192bf8eab6af6592230b272d4d3ebac94fb2e14a8ed`.
The initial offline grade expected uncaptured layer-4 and layer-5
exits. The corrected grade validated the existing capture without
rerunning the model. Raw verifier logits still differed in all
eight checkpoint-53 comparisons. The original endpoint passed
health and terminal streaming after the diagnostic stop, and the
exclusive lease was verified free.

The layer-8 attention HyperConnection trace
`ie026-a12-hc8-c53.3dm4hk64` retained all preceding corrections and
matched all three prior wires and on-wave position records. Both
ranks and both mixed placements had identical pending residual,
block, and injection inputs. Materialized residual and normalized
HyperConnection operands also matched in all eight comparisons.
The low-rank down result is the first unequal observed stage in all
eight. SiLU, stock and effective up coefficients, and the final
attention mix then differ. This routes the layer-8 input divergence
to the same down-projection family previously observed on other
witnesses. The unequal up coefficients with unequal low-rank inputs
do not establish an independent up-projection defect. Preserve the
packed injection rows and establish their native fingerprints when
qualifying a down-only correction.

The input seal was
`9682c12a33285235a93b8905d087f7a76f6d555ff4674febe950f8a976863eb3`
and the boundary grade was
`c4160798714af969bc89ccbe9bfd1a7e31a0e9aeb284b00490329b22775baee2`.
The raw target logits remain unequal at checkpoint 53. Both panels
drained before the deliberate diagnostic exit, the original endpoint
passed health and terminal streaming, and the exclusive lease was
verified free.

### Checkpoint 53 layer-8 attention HyperConnection packed reference

The [packed projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-hc8-packed-reference.json)
authenticates six private frames from guarded run `ie026-a12-hc8-packed.7hrwyvyc`.
Both ranks and all three placements used identical focal BF16 operands and
the same checkpoint-reconstructed 272 × 8192 packed weight. The independent
CPU rounding certificate with integer spot checks agreed with stock M4 on
every word. Each M8 placement differed by one low-rank word per rank.
Injection and padding had zero differences against both M4 and the
independent reference. The paired probe-off wires passed their frozen
comparisons. The final diagnostic-on wave was deliberately retained without
a serving acceptance claim. This establishes the packed low-rank numerical
discrepancy at the measured checkpoint. Causal substitution, held-out
qualification, and full-logit parity remain outstanding.

The [causal replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-hc8-causal-replay.json)
from `ie026-a12-hc8-replay.Hdg8ysjh` brackets the intervention with frozen
probe-off wires and a guarded stock no-op. The no-op preserved the on-wire
and positional evidence byte for byte. Substituting only the low-rank
slice restored the SiLU, up projection, mixing, and layer-8 attention
input in all eight comparisons. Injection and entry-state evidence stayed
exact. Layer-8 GDN QKV still differs in four comparisons even after its
attention input matches, while its output projection remains unequal
across all eight. The full target logits remain unequal. The next
discriminator is the layer-8 GDN packed projection on the restored
attention input, using the existing operand and checkpoint reference path.

The [packed QKVZ receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn8-after-hc-qkvz.json)
and [output projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn8-after-hc-out.json)
for `ie026-a12-gdn8-after-hc.r7TwnXNn` preserve all three wires and
positions byte for byte against the HC replay. Both ranks have exact
focal QKVZ inputs and matching convolution entry histories. Rank 0
stock M4 differs from the reference by two QKV words and each M8
placement differs by three. Stock M4 and M8 differ by three QKV words.
Rank 1 and the Z slice match the reference throughout. At the output
projection, rank 0 still has inherited operand drift accounting for
78 certified word differences, while rank 1 has identical operands
and a one-word stock M4/M8 discrepancy. Stock rank contributions
reproduce the live TP reduction. Test the packed QKVZ reference first
and regrade the output projection against the resulting operands.

In `ie026-a12-gdn8-qkvz-replay.fDVkXHHQ`, the sealed packed reference
restored the layer-8 recurrent path, attention result, MLP result, and
decoder exit across all eight comparisons. The [decoder receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn8-qkvz-replay-decoder.json)
retains the stock HC down tap as a control. Layer-10 exit and full target
logits still differ in all eight comparisons. The [fresh output projection receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn8-after-qkvz-out.json)
shows identical focal inputs on both ranks and both paired placements.
Each rank changes one local stock BF16 word between M4 and M8, but the live
reduced attention output already matches across placements. This local
difference should be preserved as family evidence. It does not explain the
measured layer-10 boundary under the current combined replay.

The [layer-10 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-boundaries.json)
from `ie026-a12-layer10-frontier.XJRy1d4Y` passed all three resident
wire brackets and matched the prior final panel's raw positional receipts.
Layer-10 input and attention input are exact in all eight comparisons.
The attention result is the first measured unequal layer-10 boundary,
followed by the MLP input, MLP result, and decoder exit. The checkpoint
uses GDN linear attention at layer 10. Reuse the GDN state and projection
observer at this boundary to separate native state, packed QKVZ, and
output projection. Full target logits remain unequal.

The first layer-10 GDN capture, `ie026-a12-layer10-gdn.znkb9wLy`,
stopped in panel 1 before the measured panel. The 16 MiB cap rejected the
unscoped layer-10 observer taps on the broad control panel. Both ranks
reported the cap violation and serving returned HTTP 500. No numerical
result is admissible from that attempt. The layer-10 taps now require
their respective panel markers before using any capture storage. The
capture cap and frozen controls remain in force.

The second capture, `ie026-a12-layer10-gdn-scoped.F1mnFizR`, passed and
drained both frozen control panels. The measured panel still exceeded
16 MiB at rank 1 step 22 at the layer-10 reduced output. Its staging
had inherited layer-8 raw and internal capture markers from the prior
diagnostic. Preserve those prior receipts and omit those duplicate
operands and internal hashes from the next layer-10 capture. Keep the
layer-8 replay and frozen output gates. The second capture has no
admissible numerical result.

The layer-10-only capture `ie026-a12-layer10-gdn-only.Rig6s27s` passed
all frozen wires and positions under the original 16 MiB limit. The
[GDN boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-gdn-boundaries.json)
shows exact entry convolution and recurrent states and accepted counts.
The [packed reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-qkvz.json)
confirms identical inputs on both ranks. Rank 1 stock M4/M8 differs by
two QKV words in each paired placement, while rank 0 stock is invariant
and all Z slices are exact. The [output reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-out.json)
confirms three rank-0 output word changes despite identical operands.
Rank 1 has inherited drift at the output input. Both stock rank
contributions reconstruct the live reduction. These results establish
two local effects. Regrade rank 1 output operands after packed QKVZ
replay before sealing a combined projection intervention.

The sealed rank-1 QKVZ replay `ie026-a12-layer10-qkvz-replay.M927NMIk`
passed both frozen panels and the third panel's probe-off controls.
The [boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-after-qkvz-boundaries.json)
shows exact packed QKV, convolution, recurrent, and normalized
boundaries across all eight comparisons. Layer-10 attention remains
unequal but its MLP and decoder exit now match. Full target logits and
final verifier hidden states remain unequal. The [fresh output certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-after-qkvz-out.json)
shows identical output inputs in all six rank/placement cells. Stock
solo agrees with the exact reference on both ranks, whereas M8 differs
by three words on rank 0 and two on rank 1. The stock TP sum reproduces
the live reduction. The six cells support a sealed output intervention
without changing inputs, weights, or peer rows.

The [combined layer-10 replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer10-combined.json)
from `ie026-a12-layer10-out-replay.1uS0JUim` authenticated the stock
operands, substituted the certified rank-local output before TP reduction,
and preserved peer rows. The reduced attention output, MLP and measured
decoder exits through layer 10 now match in all eight comparisons.
The stock local output tap still shows the original discrepancy. Both
frozen control panels and probe-off positions passed. Final verifier hidden
states and full target logits still differ. The trace ends at layer 10.
Use a bounded later-exit sweep before selecting the next operation.

The [late-exit sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-late-exits.json)
from `ie026-a12-late-exits.lCBNUHnX` passed all three frozen response
brackets and reproduced the prior combined panel's positions byte for
byte. Layer 11 is the first divergent recorded block exit in all eight
comparisons, with differences through layer 39 and unequal final
verifier hidden states and full logits. The sweep confirms the frontier
and does not identify layer 11's first differing operation. Carry the
verified layer-10 replay into a layer-11 boundary trace.

The [layer-11 QSA boundaries](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer11-boundaries.json)
and [checkpoint projection grades](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer11-projections.json)
from `ie026-a12-layer11-qsa.zkosZnER` passed all frozen wires and
position receipts. On exact focal input, packed Q-and-gate changes by
five words on rank 0 and one on rank 1. K, V, and selected indices
match in the measured comparisons. Main query differs after the packed
projection. Rank 0 carries that drift into its output-projection input,
whereas rank 1 exhibits two stock output word changes with identical
inputs. Preserve K and V during the packed causal replay and use the
resulting output inputs to distinguish inherited effects from local
output arithmetic. Full target logits remain unequal.

The [layer-11 Q-and-gate replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer11-after-q-gate-boundaries.json)
from `ie026-a12-layer11-q-gate-replay.0n0K15YO` passed both frozen
control panels and the final probe-off wires and positions. The sealed
replacement preserved the stock K/V slice, restored exact effective QKV
and main query, and left selected indices exact. Layer-11 MLP output
now matches, while reduced attention and full logits remain unequal.
The [fresh projection grades](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer11-after-q-gate-projections.json)
prove equal output-projection inputs in all six cells and reconstruct
the live TP reduction. Both ranks have two M4-to-M8 stock word changes
per paired placement. The exact reference also differs from rank 1
stock solo by two words. The sealed output fixture therefore uses the
checkpoint reference on both ranks under the authorized numerical
research contract.

The [combined layer-11 replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer11-combined.json)
from `ie026-a12-layer11-out-replay.xp3D6DzE` authenticated both QSA
fixtures and preserved peer rows. The reduced attention, projection
output, and MLP result now match in all eight comparisons. Stock
raw-QKV and local output taps retain the original mismatches. Both
frozen control panels and the final probe-off wires and positions
passed. Final hidden states and full target logits remain unequal.
This panel did not capture layer-11 or later decoder exits. Extend the
existing late-exit sweep under the combined layer-11 replay.

The [post-layer-11 exit sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-late-exits-after11.json)
from `ie026-a12-late-exits-after11.r3p2ZLJ7` passed all frozen
response brackets and reproduced the prior combined panel's positions.
Layer 11 now matches in all eight comparisons. Layer 12 is the first
divergent decoder exit on both ranks and both placements. Its checkpoint
dispatch is GDN linear attention. The remaining exits through layer 39,
final verifier hidden state, and full target logits still differ.

The [layer-12 boundaries](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-gdn-boundaries.json)
from `ie026-a12-layer12-gdn.Cw6AdBD5` passed all frozen response and
position checks. Layer-11 exit, layer-12 packed inputs, and the layer-12
entry convolution state, recurrent state, and accepted counts matched.
The [QKVZ certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-qkvz.json)
shows stock M4-to-M8 changes of three QKV and two Z words on rank 0,
and four QKV and one Z word on rank 1. Both ranks stock deviate from the
independent reference. The [output grades](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-out.json)
show inherited operand changes on both ranks and also reproduce the
live TP reduction. Seal the packed reference on both ranks before
adjudicating downstream output behavior on common operands.

The [sealed layer-12 QKVZ replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-after-qkvz-boundaries.json)
from `ie026-a12-layer12-qkvz-replay.dw9qX44n` passed both frozen
control panels and final probe-off wires and positions. The packed,
convolution, recurrent and Z taps now match on all eight comparisons.
Rank 0 still differs at gated normalization and carries 65 stock
words of difference into its output, with two stock words differing
from the reference for the actual paired operand. Rank 1 has identical
output operands but one shape-dependent output word. The [fresh
output grades](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-after-qkvz-out.json)
reconstruct the live TP reduction. Localize rank-0 gated norm on the
restored recurrent and Z inputs before sealing a common output fixture.
The reduced result, layer-12 exit and full target logits still differ.

The first layer-12 norm capture shared a four-frame guard with the
carried layer-13 intervention. It stopped before admitting evidence.
The scoped retry `ie026-a12-layer12-norm-scoped.9QN3PTk2` passed
all frozen wires and positions with separate capture records and the
same 16 MiB budget. The [checkpoint norm grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-norm-grade.json)
authenticates eight frames and identical focal recurrent and gate
inputs on each rank. Rank 0 stock HIP solo disagrees with the
checkpoint-weight FP64 rounded reference by one BF16 word in
both repeats. Rank 0 paired and all rank 1 results match the
reference. Seal a causal norm replay, then grade both output projections
on the resulting common inputs.

The [sealed normalization replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-after-norm-boundaries.json)
from `ie026-a12-layer12-norm-replay.GftM4cEU` restored the gated
normalization hash in all eight comparisons. Both control panels and
the final probe-off wires and positions passed. The [fresh output
certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-after-norm-out.json)
shows identical focal operands and exact stock M4 on both ranks.
Each M8 placement differs from the reference by two BF16 words on
rank 0 and one on rank 1. Stock rank contributions reproduce the live
reduction. A sealed output fixture now covers those six cells.
Layer-12 attention and decoder exit still differ before this output
intervention.

The [combined layer-12 replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer12-combined.json)
from `ie026-a12-layer12-out-replay.j3dhMg0u` passed the frozen control
panels and probe-off wires and positions. Its sealed rank-local output
replacement cleared the reduced attention, MLP, and layer-12 exit
differences in all eight comparisons. The stock local tap retains the
original arithmetic discrepancy. Final verifier hidden states and full
target logits remain unequal. Carry the three layer-12 interventions
together in the next later-exit sweep.

The first post-layer-12 exit sweep `ie026-a12-late-exits-after12.ahT3964q`
passed the two earlier panels but stopped at layer 31 on rank 1, step 22,
when the preserved internal tensors plus late exit blocks reached the
16 MiB cap. No result from the measured panel was admitted. The sweep
marker now limits target-layer tensor storage to exit block hashes'
operands. Canonical replay and state receipts remain independently
checked under the same cap. Previously captured diagnostic panels
preserve the internal evidence.

The scoped retry `ie026-a12-late-exits-after12-scoped.VHe2iuz7`
passed all three frozen response brackets and matched every final-panel
position receipt. The [exit-only grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-late-exits-after12.json)
verified layer 12 is exact and layer 13 is the first remaining
divergent block exit in all eight comparisons. The updated grader
computes its exit-only expectation after processing all legacy trace
markers, so the complete authentic capture did not require another
GPU run. Layer 13 uses GDN linear attention, and final hidden states
and full target logits remain unequal. Reuse the archived layer-13
norm controls at checkpoint 49 while distinguishing the new
checkpoint-53 witness.

The first layer-13 checkpoint-53 run
`ie026-a12-layer13-gdn.CYOizNPB` passed the two frozen control panels
but rejected duplicate `layer13.input` capture on both ranks in the
measured panel. The pinned decoder already includes all five layer-13
boundary hooks from the checkpoint-49 investigation. Reuse that
decoder source with the new checkpoint-53 marker and keep the
duplicate guard. No numerical evidence was admitted from this attempt.

The corrected [layer-13 checkpoint-53 capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer13-gdn-boundaries.json)
`ie026-a12-layer13-gdn-scoped.zG7e2GI2` passed all frozen response
and position checks. Layer-12 exit, layer-13 packed inputs, and all
measured entry states matched. The [packed QKVZ certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer13-qkvz.json)
shows five QKV and two Z stock cross-shape word differences on rank 0,
and three QKV words on rank 1. The [output projection grades](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer13-out.json)
show a further stock rank-0 difference of three words despite
identical operands, while rank 1 inherits operand drift. The live TP
reduction is reproduced from both stock contributions. Replay the
checkpoint-53 packed reference before adjudicating downstream
norm and output on common operands. Keep the separate checkpoint-49
normalization path and its frozen controls intact.

The [sealed layer-13 QKVZ replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer13-after-qkvz-boundaries.json)
from `ie026-a12-layer13-qkvz-replay.DMbDra2H` passed both frozen
control panels and the final probe-off wires and positions. At
checkpoint 53 it restored exact packed, recurrent, normalization,
reduced attention, MLP, and layer-13 block exit hashes in all eight
comparisons. The [output certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer13-after-qkvz-out.json)
still records local stock discrepancies on identical operands: three
cross-shape words on rank 0 and one on rank 1. Their live TP reduction
already matches across placements, so changing those stock results
is unnecessary to localize the next decoder divergence at this witness.
Preserve the local evidence for family qualification. Full target logits
and final verifier hidden states remain unequal. Sweep later exits under
the packed replay and retain the checkpoint-49 norm control.

The [post-layer-13 exit sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-late-exits-after13.json)
from `ie026-a12-late-exits-after13.uBtjMeDQ` passed all frozen
response and token-position checks under the exit-only budget. Layer
13 matches in all eight comparisons. Layer 14, another GDN layer,
is the first unequal block exit in all eight. Exits 14–39 and the
final verifier tensors still differ. The result preserves local
layer-13 discrepancies separately for operation-family qualification.

### Layer-14 hardware stop

`ie026-a12-layer14-gdn.xESWjoPn` passed target startup and panel 1
probe-off. Panel 1 probe-on disconnected before any measured layer-14
panel. ROCm logged a hardware GPU hang and worker exit. At 08:54:10 UTC
on December 15, the kernel recorded failed MES messages on
PCI `0000:03:00.0`, initiated driver recovery, and reported failed
queue restoration. The application failure occurred in the frozen
control panel, so the run provides no layer-14 numerical evidence
and does not establish a cause in the new observer. The run wrapper
stopped the candidate and entered restoration of the original
experimental endpoint. No manual GPU reset, host reboot, or new
experiment was launched. Preserve the layer-13 result at `e1704419`
and the staged layer-14 methodology at `8dd906ba`.

The owner rebooted ai-deploy. SSH and both R9700 PCI identities were
verified, and the original pinned experimental endpoint passed
inference and streaming before the retry. Post-reboot run
`ie026-a12-layer14-post-reboot.Q1wc3dO4` passed all frozen wires and
positions, with exact entry states in all eight comparisons. The
[layer-14 boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-gdn-boundaries.json)
and [packed reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-qkvz.json)
show identical focal inputs but stock M4/M8 changes of three QKV and
one Z word on rank 0 and two QKV words on rank 1. The [output reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-out.json)
shows inherited operand drift on rank 0 and two cross-shape stock
words on exact rank-1 operands. Both stock contributions reproduce the
live reduction. The packed replay is the next causal discriminator.
Full target logits remain unequal.

The [layer-14 QKVZ replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-after-qkvz-boundaries.json)
from `ie026-a12-layer14-qkvz-replay.rGi0gnQ6` passed the frozen controls.
It restored exact packed, convolution, recurrent, normalized, MLP and
layer-14 exit hashes in all eight comparisons. Reduced attention and
full verifier logits remain unequal. The [output reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-after-qkvz-out.json)
shows identical inputs in all six rank/placement cells. Stock M4/M8
differ by one word on rank 0 and two on rank 1. The isolated
checkpoint reference also differs from both stock solo ranks. The
sealed output fixture retains each stock comparison and uses the
checkpoint reference under the canonical research contract.

The first layer-14 output replay stopped in panel 3 at the shared
projection receipt count guard. The preceding accepted panel already
retained 256 receipts per rank, including 178 legacy sites and 78
checkpoint-53 sites. Adding the four layer-14 output receipts exhausted
that shared quota and the carried layer-12 output guard raised. The
observer now uses an independently bounded 128-record pool per rank for
checkpoint 53. It retains the legacy family's bounds, verifies every
receipt on drain, and preserves the 16 MiB tensor capture cap.

The post-reboot restage first failed before the panel-1 bracket because
the new admission directory was unwritable. The writable retry
passed panels 1 and 2 but stopped before layer 14 at the carried
HC8 operand guard. The manifest-only restage had omitted historical
observer markers. The final restage preserved the original marker
set and excluded prior generated receipts before the first panel.

In `ie026-a12-layer14-out-retry.il447226`, both frozen panels passed.
Panel 3 completed the diagnostic bracket and its off-before and
off-after responses and positions were byte-identical to the QKVZ
predecessor. The runner intentionally exits nonzero after a
diagnostic-only bracket. The
[layer-14 output receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-after-out-boundaries.json)
shows all eight focal substitutions and untouched peers passed.
Reduced attention, the attention result and the layer-14 exit were
exact across every rank/placement comparison. The stock pre-replay
local projection still differed. This restage omitted the dedicated
verifier-logit capture marker, so the integrated full-logit gate
remains open.

The [full verifier receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer14-after-out-full-logits.json)
from `ie026-a12-layer14-out-logits.bxkmlns7` reproduces the layer-14
result with the dedicated verifier capture enabled. Both frozen
panels and both panel-3 probe-off response and position records
matched the predecessor. The verifier emission grader accepted both
checkpoint matrices and identical scheduled histories. All eight
checkpoint-53 pairings still differ in verifier hidden state and
full target logits. Projection receipts match the prior replay aside
from run-local owner identities, which were checked against the
current packets. The generic boundary grader also required GDN
state receipts that this bracket did not capture. This result uses
the verifier emission grader and a comparison against the earlier
scoped boundary and replay receipts. The next discriminator is a
budgeted downstream block-exit trace from the layer-14 intervention.

The [post-layer-14 exit sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-late-exits-after14.json)
from `ie026-a12-late-exits-after14.ugjcac1h` passed both frozen panels
and both probe-off response and position checks. The verifier grader
validated the complete packet geometry and identical scheduled
histories. The layer-14 canonical projection retained exact inputs,
replay and unchanged peers at every placement. Exits 11 through 14
remain exact. Layer 15 is the first unequal downstream block exit
in all eight comparisons, with differences at exits 15–39 and the
final verifier tensors. This localizes the next trace to layer 15.

The [layer-15 QSA trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa15-boundary.json)
from `ie026-a12-qsa15-boundary.5_8v9ghc` passed the frozen response
and position checks and retained exact layer-14 replay inputs,
outputs and peers. Across all eight comparisons, layer-15 block
entry, attention input and the input to the packed QKV projection matched.
The first measured difference was the stock packed QKV projection.
Selected indices remained exact. The effective QKV, main query,
attention output, MLP input, block exit and final verifier logits
differed. This is a second full-attention-layer witness for the
descriptor-scoped QSA projection investigation. The checked trace
has not yet resolved which packed slices account for the difference.

The [layer-15 packed QKV grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa15-qkv-grade.json)
from `ie026-a12-qsa15-operands.s2hnayz4` binds both rank-local
checkpoint weights and six placement frames to live input and
output fingerprints. Against stock solo, both mixed placements
differ by four Q-and-gate words on rank 0 and two Q-and-gate words
plus one K word on rank 1. V is exact. The independently certified
reference also matches K and V at solo geometry and identifies
one Q-and-gate difference in rank-1 stock solo. This witness needs
a Q-and-gate plus K causal test under the approved canonical
contract. The layer-11 Q-and-gate-only recipe leaves a measured
rank-1 K discrepancy here.

The [layer-15 Q-and-gate plus K replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa15-after-qk-gate.json)
from `ie026-a12-qsa15-qk-gate.0do2kqpw` passed the frozen wires and
positions along with the live input, stock-output, replay and peer
checks. The privately staged fixture SHA-256 was
`db335b341da3ad6d7aed33fa495f74dec9b2f660f296b80666a7fd627b178693`.
The effective QKV, selected indices, main query, attention result
before the output projection, output-projection input and MLP input
were exact across all eight comparisons. Rank-local output projection
and its reduction still differed, as did the MLP result, block exit
and full target logits. The output projection is the next independently
observable mismatch on matched operands. The MLP result on matched
MLP input also merits independent tracing, before assuming that
repairing the attention output suffices.

The [combined layer-15 trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa15-out-mlp-boundary.json)
and [output projection grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa15-output-grade.json)
from `ie026-a12-qsa15-out-mlp.crdl6sqq` passed the frozen checks
and the existing projection substitutions. Both rank-local
output-projection inputs matched across placements. Mixed stock
outputs differed from solo by three words on rank 0 and six on
rank 1. The captured stock contributions reproduce the live TP
sum, and the checkpoint calculation sealed a six-placement replay
fixture (`9e0c4253ad9614005ec8690e9b11573fbbac5cfd5a7a840c45309c37a5be28b6`).
In the MLP, the router logits and routed pre-combine outputs were
exact in all eight comparisons. Shared gate/up, down input, down
output and shared output differed in four comparisons. The combined
expert output differed in all eight. This identifies shared gate/up
as a candidate for independent operand replay alongside the attention
output projection. The present captures do not establish that these
two substitutions are sufficient for exact MLP output or logits.

The [layer-15 attention output replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa15-after-output.json)
passed frozen response and position comparisons and all eight
live output substitution and peer checks. Reduced attention and
the attention result now match in every comparison. MLP input and
routed pre-combine output remain exact. Shared gate/up still differs
in four comparisons and final target logits differ in all eight.
The [shared gate/up grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared15-gate-up-grade.json)
binds all six frames to checkpoint weights and prior live fingerprints
in this bracket. Its matched inputs isolate one rank-0 word: stock
mixed matches the independent reference and stock solo differs.
Rank 1 matches throughout. The sealed six-placement fixture supports
a causal shared gate/up replay while retaining the stock evidence.

The [combined layer-15 causal replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared15-after-replay.json)
from `ie026-a12-shared15-replay.q8ltyr86` passed frozen response and
position receipts and all eight authenticated shared gate/up and
attention output substitutions. The shared gate/up substitution
made the shared path, combined expert output, MLP result and layer-15
exit exact in every comparison. The only unequal captured layer-15
sites are the two pre-substitution stock QSA projections, retained
as controls. The final verifier hidden state and full logits still
differ in every comparison. The next exit sweep should retain all
three layer-15 substitutions and locate the first divergent block
after layer 15.

The [post-layer-15 exit sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-late-exits-after15.json)
from `ie026-a12-late-exits-after15.z65xw_qw` passed frozen responses,
positions and the complete verifier packet geometry. The layer-14
output and all three layer-15 substitutions preserved exact focal
inputs, replay outputs and peers. Exits 11–15 matched across all
eight comparisons. The first unequal exit is layer 16 in every
comparison, and exits 16–39 and the final verifier tensors differ.
The pinned model config identifies layer 16 as linear attention.

The [layer-16 GDN trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn16-boundary.json)
from `ie026-a12-gdn16-boundary.7aj_gkf9` passed the frozen checks
and retained exact entry state hashes and accepted-token counts.
The first measured difference is the packed QKV projection across
all eight comparisons. Convolution, recurrence and normalized
output differ in four comparisons. The
[packed reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn16-qkvz.json)
certified 24,576 words per rank and sealed the causal fixture.
This run retained entry-state hashes rather than raw history
frames. The [output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn16-out.json)
shows seven stock words on rank 0 with inherited input drift and
one stock word on rank 1 with identical input. Repeat the output
comparison on the corrected packed path before sealing a combined
substitution.

The [layer-16 packed replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn16-after-packed.json)
from `ie026-a12-gdn16-packed.adwhpagu` passed the frozen controls
and all eight packed input, stock-output, replay and peer checks.
Convolution, recurrence, normalization, reduced attention and MLP
input now match in every comparison. The
[output grade on corrected inputs](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn16-after-packed-out.json)
isolates one stock BF16 word per rank at either mixed placement
with identical focal operands. The actual reduced output matches
across placements in this bracket despite the rank-local
differences. The MLP result and block exit still differ with exact
MLP input. A local output fixture is sealed, and the next live
discriminator should trace the MLP branches with exact inputs.

The [layer-16 MLP trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn16-mlp.json)
from `ie026-a12-gdn16-mlp.evg_aw0t` passed the frozen checks.
On exact MLP inputs, router logits and routed pre-combine output
remain exact. Shared gate/up is the first differing shared
operation, followed by the shared down path in four comparisons.
Combined expert output and the block exit differ in all eight.
The [checkpoint grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared16-grade.json)
authenticates all six placements and isolates a single rank-1
stock solo word. Both rank-1 mixed placements match the certified
reference and rank 0 matches throughout. The same shared gate/up
failure mechanism measured at layer 15 now has a held-out layer-16
witness with the affected rank reversed. The causal layer-16
fixture is sealed for the next bracket.

The [layer-16 shared replay and downstream sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared16-after-replay.json)
from `ie026-a12-shared16-replay.b0dkbdpt` passed frozen response,
position, verifier packet and replay peer checks. The shared and
combined MLP outputs and layer-16 exit match in all eight
comparisons. The measured rank-local GDN output difference still
cancels in the live reduction. Layer 17 is the first unequal block
exit in all eight comparisons. The final hidden state and full
target logits remain unequal throughout.

The [layer-17 GDN trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-boundary.json)
from `ie026-a12-gdn17-boundary.z467gus0` passed the frozen controls.
The decoder and attention inputs match, but GDN convolution entry
history differs on both ranks in all eight comparisons. Recurrent
entry state and accepted-token counts match. Current packed
projection also differs, in QKV on one rank and Z on the other.
The [packed grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-qkvz.json)
certifies the current projection replay independently. Both output
projection ranks have unequal operands, so the
[output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-out.json)
does not establish independent output drift. This is the first
observed entry-history mismatch since the layer-14 post-reboot
chain. The next discriminator must capture the authenticated history
window and distinguish the current projection from inherited history
before judging downstream parity.

The [layer-17 packed replay and raw history grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-after-packed.json)
from `ie026-a12-gdn17-packed-history.v7atkogj` passed frozen
responses, positions and all eight exact replay and peer checks.
The current packed QKV and Z now match throughout. The authenticated
entry window still differs by exactly one BF16 word in its newest
history column on each rank across all eight comparisons. The two
older columns, recurrent entry and accepted-token count match.
Convolution is now the first unequal live operation. Recurrence,
the layer exit and full verifier logits remain unequal. This
isolates the inherited history as a separate causal question;
a bounded native history substitution should preserve the stock
path and compare its isolated downstream effect.

The [layer-17 native history replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-history-replay.json)
passed six authenticated placement fixtures across eight comparisons,
including compact native stock-shadow parity and unchanged peer
output and state. Replacing only the history window made convolution,
recurrence, normalization, MLP output and the layer-17 block exit
exact. Current packed inputs were already exact. Rank-local and
reduced attention still differ, and the final verifier logits
remain unequal. The [corrected-input output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-after-history-out.json)
isolates two BF16 words on rank 0 and three on rank 1 with matched
operands at both mixed placements and authenticates the live
reduction. The checkpoint-derived output fixture is sealed.
The native history replay is a causal diagnostic against the
authenticated solo history; its result does not qualify a general
history producer correction.

The [layer-17 output replay and downstream sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn17-out-tail.json)
from `ie026-a12-gdn17-out-tail.jjtrdh40` passed frozen response,
position and verifier packet checks and retained the authenticated
current input, history and output-projection substitutions on
both ranks. Reduced attention and all measured layer-17 boundaries
after substitution agree. Layer 18 is the first unequal exit in
all eight comparisons. The full verifier logits remain unequal.
The captured entry history still records native pre-substitution
drift as intended.

The [layer-18 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn18-boundary.json)
passed after removing duplicate legacy observer taps and restoring
the carried layer-17 history fixture names. Both earlier attempts
ended at explicit guards and yielded no layer-18 grade. Successful
run `ie026-a12-gdn18-boundary.9aoodsg_` preserved the frozen controls,
layer-17 substitutions and exact layer-18 entry histories,
recurrent state and accepted-token counts. The layer-18 QKV
projection is the first unequal captured operation in all eight
comparisons, followed by convolution and recurrence. The
[packed reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn18-qkvz.json)
binds the checkpoint weights and authenticated histories and seals
the causal fixture. Both ranks had unequal output-projection inputs,
so the [output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn18-out.json)
cannot yet isolate local output arithmetic.

The [layer-18 packed replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn18-after-packed.json)
from `ie026-a12-gdn18-packed.keimnc18` passed frozen responses,
positions and all eight packed replay and peer checks. It corrected
convolution, recurrence, normalization and reduced attention across
all eight comparisons. The prior attempt had aborted after a copied
layer-18 observer inadvertently invoked a layer-16 replay fixture.
The [output reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn18-after-packed-out.json)
isolates two rank-0 and one rank-1 stock BF16 differences at both
mixed placements on exact operands, with equal observed reductions.
MLP input, router logits and routed pre-combine output match.
The [shared gate/up reference](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared18-grade.json)
isolates one stock BF16 difference on each rank at both mixed
placements. Shared down and combined expert output differ downstream.
Both output and shared fixtures are sealed. The MLP, block exit
and full target logits still differ.

The [combined layer-18 replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn18-combined.json)
from `ie026-a12-gdn18-combined.e4liswfw` passed frozen response,
position, verifier and focal replay checks. Packed, attention
output and shared gate/up substitutions restored exact shared
output, MLP result and layer-18 block exit in all eight comparisons.
Entry state and reduced attention are exact. The pre-substitution
stock local output still differs, as expected. The first remaining
unequal exit is layer 19 in all eight, and final logits remain
unequal. Layer-18 adds a held-out witness for both packed GDN
and shared gate/up arithmetic on the pinned model.

The [layer-19 QSA trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-boundary.json)
from `ie026-a12-qsa19-boundary.y6tufsrs` passed frozen control
responses and positions. The layer-18 exit and layer-19 block
input match in all eight comparisons, but the layer-19 attention
input differs in all eight. The
[checkpoint grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-qkv.json)
binds the packed QKV to three differing input words on each rank
in either mixed placement. That small input difference reaches
Q-and-gate, K and V. The selected indices still match. Both
[output projection inputs](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-out.json)
differ. These are inherited-input comparisons and do not
isolate QSA arithmetic. The grader explicitly rejects a sealed
fixture for unequal inputs. The next trace should distinguish
incoming carried injection and residual from the layer-19
attention HyperConnection and PLE path.

The [layer-19 HyperConnection trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-hc19-boundary.json)
from `ie026-a12-hc19-boundary.z161fvxj` passed the frozen
response, position and verifier packet checks. Carried block and
injection, block input, post-PLE state, normalized attention HC
input, residual output and packed injection output match across
all eight comparisons. The first measured unequal operation is
the low-rank attention HC down projection. SiLU, up, mixing and
QSA input inherit the divergence. This is a held-out witness for
the attention HC down-projection family on the pinned Qwen4
checkpoint. Next, authenticate the raw packed down projection
and qualify a low-rank-only substitution with preserved injection.

The [layer-19 packed HC grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-hc19-down.json)
authenticates six private frames against the loaded checkpoint
and the admitted live normalized input, low-rank output and
injection fingerprints. Stock solo matches the independently
certified reference throughout. Both mixed placements differ
by one low-rank BF16 word per rank. Injection and padding
match the reference in all six placements. The
[capture bracket](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-hc19-capture-boundary.json)
passed the frozen checks and matches the layer-19 HC diagnosis.
The sealed fixture covers only the low-rank output and retains
the original stock snapshots for the live causal test.

The [layer-19 low-rank HC replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-hc19-after-down.json)
passed frozen controls and all eight authenticated input, stock,
replay and peer checks. The corrected low-rank result restores
exact SiLU, up, mixing and QSA input. Packed injection and
residual remain exact. On the now-matched input, the
[packed QKV grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-after-hc-qkv.json)
finds one Q-and-gate word on rank 0 and two Q-and-gate words,
one K and one V word on rank 1 at both mixed placements relative
to stock solo. Selected indices match. The
[output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-after-hc-out.json)
also isolates one stock word on matched rank-0 inputs; rank 1
still has inherited input drift. The next packed replay must
account for the measured V discrepancy as well as Q-and-gate
and K. Full logits remain unequal.

The [layer-19 full packed QSA replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-after-packed.json)
passed frozen controls and all eight authenticated HC and QKV
replay and peer checks. Effective QKV, selected indices, query,
attention before and after reduction, and MLP input now match.
The [corrected-input output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-after-packed-out.json)
isolates one rank-0 and two rank-1 stock BF16 differences on
exact input at both mixed placements. The live reduction matches
across placements despite these local differences. The output
fixture is sealed. The MLP and block exit still differ on exact
MLP input and warrant branch-level capture.

The [layer-19 MLP trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-mlp.json)
from `ie026-a12-qsa19-mlp.bw0ih9b6` passed the frozen checks.
MLP input, router logits and routed output before combination
matched throughout. The shared path first differs at gate/up,
with the difference carried into down and shared output in four
comparisons and combined output in all eight. The
[checkpoint-backed grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared19-grade.json)
binds all six placements and isolates one rank-0 BF16 word at
each mixed placement on identical inputs. Rank 1 matches.
The fixture is sealed for the causal replay.

The [combined layer-19 replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa19-combined.json)
from `ie026-a12-qsa19-combined.wiei_829` passed the frozen
controls and authenticated HC, packed QKV, output projection,
and shared gate/up receipts on both ranks. The preceding attempt
hit the shared checkpoint-53 receipt guard before completion.
The retry raised its bounded cap from 128 to 144 while retaining
all individual geometry, operand and peer guards. Reduced
attention, MLP result and the layer-19 block exit now match in
all eight comparisons. The first unequal exit is layer 20 in
every comparison. Final target logits remain unequal.

The [layer-20 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-boundary.json)
passed frozen responses, positions and the carried replay checks.
Layer-20 entry and packed projection inputs match, but the current
QKV and carried convolution history differ in all eight comparisons.
Recurrent entry state, recurrent output and accepted-token counts
match. The [authenticated history and packed grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-qkvz.json)
finds old-to-new history column differences of 2/1/2 words on
rank 0 and 1/0/1 on rank 1, consistent across both placements and
solo repetitions. A checkpoint-backed current packed fixture is
sealed. The [output grade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-out.json)
finds four rank-0 stock differences on identical operands;
rank 1 has inherited operand drift. The next test should replay
the current packed projection while retaining the raw native
history, so the two effects can be measured independently.

The [packed-only replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-after-packed.json)
passed all eight ownership, operand, stock, replay, and peer checks.
With native history retained, the same carried convolution words
differ across both placements and solo repeats. Recurrent entry
state and accepted-token counts still match. Layer-20 block and
raw target logits remain unequal. This isolates the limit of the
current packed-only intervention. The next discriminator is a
guarded substitution of the authenticated carried history.

The [guarded history replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-after-history.json)
authenticated all eight substitutions, including the uninjected
compact shadow and live-peer checks. The entry trace is taken
before substitution. Every recorded layer-20 site matched the
packed-only run, so changing those history words did not change
this witness's current normalized or downstream outputs.
Rank 0 still first differs at the output projection with equal
normalized inputs. Rank 1 first differs at normalization despite
matching recorded recurrent and gate rows. Independent output
projection references agree across rank-0 placements. The
reference TP sum still has one differing row across geometries,
so projection arithmetic alone cannot establish block parity.

The [layer-20 gated-normalization trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-norm.json)
preserved all three frozen response and position receipts plus
layer and raw score hashes on the eight checkpoint-53 frames.
The stock HIP path disagrees with independently rounded FP64
on one rank-1 word only in mixed execution, at focal row 1 in
both placements. Both solo repeats match FP64 on rank 1.
Rank 0 has a separate one-word FP64 difference on focal row 3
in every geometry. A rank-1-only reference intervention can
test causality while preserving rank 0's stock normalization.

The [rank-1 FP64 normalization intervention](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn20-norm-apply.json)
matched the authenticated solo output for all four rank-1
positions and preserved peers. Both ranks now agree at the
normalization, MLP input and block-exit boundaries across all
eight comparisons. The local output projection, its TP
reduction and the raw attention result remain unequal, and
final target logits remain unequal. The first attempt stopped
before the intervention because its fixture used the extension
reserved for output evidence. The retry changed the fixture
suffix while preserving its seal and the resident guard.

The [block-exit sweep after the rank-1 intervention](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-after-gdn20-exits.json)
preserved the prior layer-20 digest set, frozen controls and
all carried replay checks on the eight checkpoint-53 frames.
Layer 21 is the first unequal block in all eight comparisons.
Raw target logits are still unequal. The next boundary trace
checks carried HC inputs as well as the layer-21 GDN and MLP
path, since exact layer-20 block output alone does not establish
that every tensor consumed by layer 21 is exact.

The [layer-21 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-boundary.json)
matched the decoder input, carried block, carried injection and
attention input on every checkpoint-53 comparison. The GDN gate
operand Z differed on both ranks with identical attention input.
The recurrent output also differed on rank 0. The trace did not
capture layer-21 QKV, A/B or convolution because the speculative
route has a separate observer allowlist. The first attempt stopped
at its capture byte cap in a control panel. The retry gated
layer-21 capture to its marked panel and preserved the cap.

The [layer-21 packed projection capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-packed.json)
preserved the previous boundary digests and frozen controls.
With byte-identical projection inputs, mixed execution differed
from solo by two QKV and two gate words on rank 0, and one QKV
and one gate word on rank 1. Both focal placements reproduced
the same differences. The independent checkpoint reference
certified 24,576 BF16 output words per rank, and the focal
replay fixture is sealed. The next live test holds the carried
state fixed to measure what the packed reference alone changes.

The [layer-21 packed replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-packed-apply.json)
passed all eight ownership, operand, stock, replay and peer receipts.
QKV, gate, convolution, recurrent and normalization rows now agree
in all eight comparisons with native layer-21 state. Its attention
result and block exit still differ, and raw logits remain unequal.
The next capture separates the rank-local output projection from
its TP reduction using the now-matched normalized operands.

The [layer-21 output projection capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-output.json)
reproduced all previous boundary digests. Both mixed placements
differed from solo by two local BF16 words on rank 0 and eight
on rank 1 with byte-identical normalized operands. The live TP
reduction matched an independent sum of stock rank outputs in
all three geometries. The checkpoint-derived reference agrees
across geometries on both ranks and after reduction. Its
sealed replay tests the effect on the full block and raw logits.

The [layer-21 output projection replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-output-apply.json)
passed all eight guarded receipts and matched the independent
rank-local and reduced output digests. The layer-21 attention
return is now exact. The MLP input and block exit still differ
in all comparisons, and raw logits still differ. The next
trace checks the tensors fed into the MLP HyperConnection,
then follows the combine, normalization and projection stages.

### Targeted upstream refresh

- vLLM's batch-invariance documentation at `ac23a4f7570151c18881f5bad743615771ce6ead` lists AMD Instinct targets and leaves gfx1201 outside its published coverage. The Qwen4 release report gives an upstream rollout/trainer comparison. Neither source establishes the pinned Radiance TP2 MXFP4 plus DFlash2 contract. [Batch-invariance documentation](https://github.com/vllm-project/vllm/blob/ac23a4f7570151c18881f5bad743615771ce6ead/docs/features/batch_invariance.md) · [Qwen4 release report](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)
- AITER merged deterministic unified-attention decode at `8d9dd98e97f5e0ceaf0b122c279ca2fcf5db4ead`. The adjacent Qwen4 MXFP4 dispatch work at `b334c1e1a71cf111b65636801bc29defea469456` targets gfx950 A4W4 decode. Both are useful dispatch references. The current divergence occurs in the layer-21 MLP HyperConnection after the GDN return has matched. [AITER deterministic decode](https://github.com/ROCm/aiter/pull/6876) · [AITER gfx950 tuning](https://github.com/ROCm/aiter/pull/9276)
- PyTorch's HIP notes at `84f39a7229c24f4c963575e4f83d3adf304f7686` document hipBLASLt heuristic inputs including matrix dimensions and strides. Triton's gfx11/gfx12 BF16 instruction-selection change merged at `2e205939563748597ae70eb95fdb16058fd3b4bf`. These motivate recording the actual kernel and layout in matched-operand tests. The current projection evidence establishes shape dependence without identifying a specific backend instruction. [HIP notes](https://github.com/pytorch/pytorch/blob/84f39a7229c24f4c963575e4f83d3adf304f7686/docs/source/notes/hip.rst) · [Triton BF16 lowering](https://github.com/triton-lang/triton/pull/8444)
- The Qwen4 MoE Transformers implementation at `9682135a77461179bc0e9e4cfeb9139578800f4f` provides an independent source for stage order and tensor semantics. Use the pinned checkpoint and actual Radiance operands for the numerical oracle. [Qwen4 MoE reference](https://github.com/huggingface/transformers/blob/9682135a77461179bc0e9e4cfeb9139578800f4f/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

The [layer-21 MLP HyperConnection trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-mlp-hc.json)
matched its residual, attention block and injection inputs, plus
the post-combine residual and normalization. The low-rank down
projection first differs on both ranks in all eight comparisons.
The injection logits remain exact. The downstream SiLU, up
projection, MLP input and block exit remain unequal.

The [layer-21 packed MLP HyperConnection certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-hc-down.json)
confirmed an exact checkpoint match for the normalized operands,
weight and packed fields. Each mixed placement differs from both
solo and the independent reference by one low-rank BF16 word on
each rank. Solo, injection and padding match the rounded reference.
The sealed live replay targets only the low-rank field before SiLU.

The [layer-21 low-rank replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer21-hc-down-apply.json)
passed all eight guarded receipts. The effective down result,
SiLU, up projection, MLP input, MLP result and layer-21 block
exit now match across placements. Layer 22 is the first unequal
block on both ranks. Final raw logits remain unequal.

The [layer-22 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer22-boundary.json)
preserved the prior layer-21 digests. Both ranks first differ
at the attention HyperConnection low-rank down projection
despite matching carried inputs and normalized operands. Its
injection logits match. The layer-22 GDN and MLP consume already
divergent inputs in this witness. A duplicate observer label
stopped the first attempt, and the retry repaired only the
label placement and retained the duplicate guard.

The [layer-22 packed attention HyperConnection certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer22-hc-down.json)
reproduced the low-rank-only mismatch on both ranks and in both
mixed placements. Each differs by one BF16 word from the rounded
checkpoint reference and from stock solo. The solo, injection
and padding fields match the reference. The guarded replay also
captures the following GDN packed projection for attribution.

The [layer-22 attention HyperConnection replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer22-hc-down-apply.json)
made the GDN attention input exact in all eight comparisons.
The simultaneous packed capture authenticated a new shape-dependent
difference on those identical inputs. Both mixed placements
differ by one QKV and one gate word on rank 0 and four QKV words
on rank 1. The checkpoint reference certified 24,576 BF16 words
per rank. The first attempt reached the existing target capture
cap at layer 38. The retry retained block exits through layer 24
and the final raw-logit checks.

The [layer-22 packed replay and output capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer22-packed-apply.json)
made the packed, convolution, recurrent and normalized rows
exact in all eight comparisons. On those identical normalized
inputs, each rank's stock output projection differs from solo
by two BF16 words in both mixed placements. The independent
rank-local reference matches across placements and the TP sum
matches the observed stock reduction. The attention return,
block exit and final logits still differ before output replay.

The [layer-22 output replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer22-output-apply.json)
passed all eight rank and placement receipts and matched the
independent rank-local and reduced-output digests. Its
attention return, MLP path, and block exit now match. Layer 23
is first unequal in all eight comparisons. Raw final logits
still differ. The next trace observes both HyperConnections
and the QSA boundaries in the same bracket.

The [layer-23 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer23-boundary.json)
reproduced the frozen controls, block exits and carried replay
receipts. The attention HyperConnection and its QSA input match
across placements. The first observed unequal output is the
raw QSA QKV projection on both ranks. The selector indices match.
The first attempt reached the capture byte cap, and the retry
retained the layer-23 details while limiting earlier captures
to block exits and the preceding reduced attention output.

The [layer-23 QSA packed certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer23-qkv.json)
matched the runtime weights and operands and certified 18,432
BF16 words per rank. Each mixed placement differs from solo by
one query-or-gate word and one key word per rank. All value
words match the mathematical reference. Rank 0's solo
query-or-gate slice already differs from the reference by one
word. The scoped canonical replay preserves the stock value
slice and all peers while testing the certified query, gate
and key result.

The [layer-23 query/key replay and output certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer23-qk-apply.json)
passed all eight guarded receipts. Effective QKV, selected
indices, main query, attention calculation and output-projection
input match across placements. Stock output projections differ
from solo by one BF16 word on rank 0 and two on rank 1 in both
mixed placements. The checkpoint reference is exact across
placements, and the observed stock reductions match independent
sums. The remaining difference reaches the block exit and raw logits.

The [layer-23 output replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer23-output-apply.json)
passed all eight guarded receipts and matched the independent
rank-local and reduced-output hashes. Layer 23's attention
return, MLP and block exit now match. The first unequal block
is layer 24 on both ranks in every comparison. Final target
logits still differ.

The [layer-24 boundary trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer24-boundary.json)
preserved the prior block-exit and replay checks. The carried
state and attention HyperConnection inputs match. The first
observed mismatch is the GDN packed projection on both ranks
with matching attention inputs. Rank 0 also differs in the
gate operand, while rank 1 differs at the convolution and
recurrent outputs. The next capture records the packed and
output projections plus native GDN entry state in one bracket.

The [layer-24 packed projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer24-packed.json)
authenticated identical projection inputs and native entry
convolution, recurring state and accepted counts in all eight
comparisons. The independently rounded projection confirms
two QKV words and one gate word differ from solo on rank 0,
and three QKV words on rank 1, in each mixed placement. The
guarded replay keeps the native history and records the
downstream projection in the same bracket.

The [layer-24 packed replay and output capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer24-packed-apply.json)
passed all eight replay receipts. Native entry state,
normalized rows, the attention return and the block exit
match. Each rank-local output projection retains a two-word
mixed-versus-solo difference. The live reduced result matches
the independent reference sum in every placement, and it is
exact across placements. The packed-only correction is
sufficient for layer-24 block parity on this witness. Final
raw logits still differ. A bounded block-exit sweep locates
the next divergent block.

The [block-exit sweep after layer 24](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-after-gdn24-exits.json)
reproduced the exact layer-24 reduced output and block exit
with the frozen controls and carried replay receipts. Layer 25
is the first unequal block on both ranks in all eight
comparisons. Final hidden states and raw logits remain unequal.

The [layer-25 boundary and packed certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer25-packed.json)
matched the carried tensors, attention input, entry convolution
history, recurrent state and accepted-token counts. The
independent reference authenticated 24,576 packed output words
per rank. Each rank's mixed QKV differed from solo by three
BF16 words, with one additional gate word on rank 1. Both
mixed placements reproduced the same result. The sealed replay
keeps native state and captures the output projection.

The [layer-25 packed replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer25-packed-apply.json)
passed all eight guarded receipts. The GDN attention return,
MLP and block exit now match. Rank-local stock projections
still differ by two BF16 words on rank 0 and three on rank 1
in both mixed placements. The live reduced output matches the
independent reference sum in every placement. Layer 26 is now
the first unequal block and raw verifier logits still differ.

The [layer-26 packed certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer26-packed.json)
found an attention HyperConnection down difference that
disappears by the attention input. Native entry state and
packed projection inputs match. Each mixed placement differs
by two QKV words on rank 0 and one QKV plus one gate word on
rank 1. The independent reference authenticated 24,576 packed
words per rank. The first capture hit its byte cap in an
unmarked control panel. The retry scoped the new captures to
the designated panel and preserved the frozen responses.

The [layer-26 packed replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer26-packed-apply.json)
passed all eight guarded receipts. The block exit matches,
and the independent reference sum matches the live reduced
output in every geometry despite rank-0 local drift. Layer 27
also matches in all comparisons. Layer 28 is first unequal
on both ranks, and final verifier logits still differ.

The [layer-28 boundary capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer28-boundary.json)
reproduced the previous block and raw-logit comparisons in all eight
cases. Both controls passed. At entry to layer 28, the carried block,
injection, and GDN state match. The incoming HyperConnection residual
already differs in every case. The layer-28 projection therefore
receives unequal inputs. The next discriminator is the earliest
unequal residual exit before layer 28, with the carried block and
injection checked at the same boundary. The diagnostic runner
reported its expected-rejection mismatch because the final on wave
completed. All waves drained and the retained data passed the
independent boundary grader.

The [upstream residual sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer27-residual.json)
localized the first residual mismatch among the sampled exits to layer 27
in all eight comparisons. Exits 0, 11, 16, 20, 24, and 26 match. The
layer-27 residual exit equals the recorded input to layer 28 in each case.
All nine response waves and the positional wire, scheduled inputs,
common boundary fingerprints, and raw verifier arithmetic matched the
frozen predecessor. Run-local owner identifiers were checked against
each run's packet. Seven sampled-buffer digests changed while the
emitted-token and accepted-wire digests matched. The historical A08
witness had an exact layer-27 residual. Resolve the current discrepancy
within layer 27 before attributing it to layer-28 GDN.

The [layer-27 internal trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer27-attention-boundary.json)
localized the first measured inequality to the full-attention return
in all eight comparisons. Layer entry residual, carried block and
injection, attention residual, attention injection, and attention input
match. The MLP input and block exit also match while the residual
does not. The pinned model has no PLE module at this layer. The next
discriminator is the existing QSA split trace for Q/K and selector
outputs, attention core, and local/reduced output projection. The
frozen wire, positional evidence, scheduled operands, common
boundaries, and raw verifier arithmetic matched the predecessor.
The uncommitted sampled-buffer digests differed in all eight frames.

The [layer-27 QSA split](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer27-qsa-split.json)
found two distinct effects. Packed QKV and main query differ in four
rank-local comparisons, but the selector outputs, attention core
output and output-projection inputs are exact in all eight.
The output projection differs locally and after TP reduction in
all eight. This identifies the projection as an independent
given-equal-input discriminator for the residual mismatch. Qualify
it with the established checkpoint-backed QSA output reference while
retaining the packed-QKV drift as a separate finding.

The [layer-27 projection certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer27-out-certificate.json)
authenticated both rank-local BF16 checkpoint shards, matched focal
operands, and bound the captured stock output to the observed QSA
projection boundary. The independent reference certified 8,192 output
words per rank. Stock M8 differs from M4 in five words on rank 0
and three on rank 1, identically at both focal placements. The
canonical result differs from stock M4 in two and one words,
respectively. The first operand capture exceeded its 16 MiB budget.
The successful run omitted five already verified upstream residual
samples, preserving the same budget and frozen response, input,
geometry and raw verifier evidence. The canonical fixture is sealed
for a separate causal replay.

The first sealed layer-27 output application drained both control
panels and reproduced the diagnostic probe-off wave. The probe-on
wave aborted before capture drain. Rank 1 rejected the layer-24
packed verifier geometry and rank 0 rejected the layer-25 stock or
operand guard. No layer-27 application receipt survived the failed
wave. The result establishes that this mounted replay failed its
frozen witness contract. It cannot determine whether the layer-27
application changed earlier guards on a subsequent verifier iteration.
The next replay needs request-local, authenticated forced history
or a one-step diagnostic with immediate receipt preservation.
Keep the exact stock and operand guards in either case.

The [one-step canonical application](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer27-out-one-step.json)
preserved authenticated input, proposal, placement, stock and peer
controls on both ranks. Earlier attempts failed in the immediate
receipt writer itself. The checked retry evaluated the corrected
writer on CPU before capturing both live receipts. At mixed verifier
step 7, the canonical replacement did not change any common measured
boundary or raw verifier logits relative to stock mixed. The result
still differed from both stock solo frames. This single intervention
does not establish that canonical solo would match canonical mixed.
Test that matched counterpart before inferring whether the local
projection discrepancy accounts for the residual divergence.

The [matched canonical pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer27-out-canonical-pair.json)
passed independent solo and mixed one-step receipts. The focal token
and draft histories, proposals and positions match. Both runs produced
the same canonical rank-local projection output and TP reduction.
The CPU sum independently authenticated the live solo and both mixed
stock reductions. The canonical reduction differs from stock solo
by one BF16 word on focal row 1 and equals stock mixed. Applying
the same canonical reference to each arm cleared layer 27's
residual mismatch and restored exact block exits through layer 28.
Layer 29 is the first divergent block on both ranks. Raw verifier
hidden states and full logits still differ. Rank-0 packed QKV/query
drift at layer 27 remains visible before the otherwise matched
attention core and output-projection inputs. This is one authenticated
solo/mixed witness. Broader live or serving qualification remains open.

### Owner direction on batched captures and family-level research

The [December 15 owner directive](https://docs.google.com/document/d/1_45a7BUbRPWX68BvQIneT8iNZ1_OQ7H5rXeA4PTmRvA/edit)
continues A12 in Supervised Autonomy Mode. At the next applicable
boundary, group compatible fixed-input captures and independent
reference checks under the existing authenticated resident harness.
Keep the corrected integrated witness distinct from fixed-input
screening. Shadow reusable arithmetic across matching descriptors,
then qualify held-outs, negative controls, peer isolation, and cost.
Retain the checkpoint-49 control and original finite convergence
gates. The next substantive milestone will report useful authenticated
sites per bracket, measured timing and CPU grading cost where
available, and separately label estimated capture cycles avoided.

The first measured mixed layer-29 bracket retained 11 layer-29
GDN/attention boundary fingerprints and authenticated convolution
and recurrent entry states per rank. The same pre-sampling receipt
preserved the exact frozen input, proposal, and prior projection
controls. The capture kept the 16 MiB target-layer guard and 32 MiB
GDN entry arena guard. Early residual samples and exits 31–39 were
omitted in this diagnostic because they were already retained in
the predecessor and are outside the first-divergence bracket.

Both rank receipts were present approximately 5.01 seconds after
the diagnostic on wave started, compared with approximately 4.92
seconds in the layer-27-only one-step predecessor. Those estimates
relate file timestamps to the recorded sweep start, and each mode
has one observed run. The receipt grader took 0.01 seconds on CPU.
Startup and smoke took 51.84 and 51.87 seconds, respectively.
Both on waves later timed out after approximately 111 seconds, so
those wall times do not represent completion or serving throughput.
The 11 boundaries were acquired together in one mixed bracket.
One bracket per boundary would require ten additional brackets
per geometry. That is a planning estimate, with no measured
individual-capture baseline and no claim of a measured speedup.

The [matched checkpoint-53 layer-29 trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer29-gdn-boundary.json)
reproduced exact layer-28 parity and authenticated both TP ranks.
Layer-29 attention inputs, A/B gates, convolution entry history,
recurrent entry state, and accepted lengths were exact. Packed
QKV and Z were the first measured differences on both ranks.
Convolution outputs differed on both ranks, while recurrent and
normalized outputs differed only on rank 0. Both rank-local and
reduced projections, the block exit, and raw logits were unequal.
The earlier A08 witness identified the same packed projection
family with a different rank-specific propagation pattern. The
next operand capture can grade the packed layer-29 geometry and
held-out compatible sites together. Any downstream output
projection specimens with different inputs must be graded as
independent fixed-input cases.

The [paired packed GDN family certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-packed-gdn-family-grade.json)
authenticated four sites across two geometries and both TP ranks.
Layers 26, 28, and 29 had byte-identical focal operands. The stock
M4/M8 output differed by 2/2, 4/4, and 4/6 words across ranks,
respectively. Layer-30 operands already differed during upstream
execution. Its outputs were certified separately against each
arm's own inputs. The independent checker certified 245,760 BF16
output words in 0.882 seconds, with no GPU grading. The batch
captured four sites per geometry in two brackets. A separate bracket
per site would have required up to six extra brackets across these
geometries. This is an estimate. The 256 KiB raw operand allowance
per rank, existing capture budget, and frozen precursor witness
remained in force.

The [prepared BF16 family screen](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-packed-family-prepared-screen.json)
matched the independent correctly rounded reference in all 24
site/rank/placement cases, including every controlled peer word.
The existing staged backend reused the authenticated mixed focal
operands. Reordered peers were synthetic and graded independently.
All calls were eager and isolated on ai-deploy gfx1201. With
preparation excluded, warm median operation times were 0.078–0.092 ms
for the candidate and 0.059–0.122 ms for isolated stock. Workspace
was 36.36–36.59 MiB per plan. The timings do not establish an
end-to-end speedup, and the runtime reported use of a system-memory
queue in this build. The first launch failed before GPU measurement
because of a loader argument error. The corrected screen passed.
Next test the prepared route on the authenticated causal witness
with real peer rows preserved. Graph, negative, and natural
serving coverage remain open for this packed descriptor.

The [live prepared layer-29 pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer29-prepared-causal-pair.json)
matched the independent packed BF16 reference on both ranks in
both geometries. The scoped application authenticated stock inputs
and outputs and preserved live peer output words. GDN entry state,
QKV, A/B, convolution, recurrence, Z and normalization match.
Rank 1 still differs before output TP reduction, which restores
exact attention output on both ranks. Block exits match through
layer 29. Layer 30 is the first differing measured block and raw
verifier logits remain unequal. The packed loader's eight positive
captures and 16 cross-rank or wrong-step negatives passed.
The first live launch stopped at panel activation because a sealed
input had a reserved receipt suffix. The corrected fixture layout
passed all control waves preceding the one-step receipts.
Layer-30 post-correction operands require fresh capture before
reusing any projection reference for the integrated witness.

### Checkpoint 53 layer-30 paired frontier

The [paired layer-30 receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer30-paired-frontier.json)
shows identical attention inputs, incoming convolution and recurrent state,
history windows, and acceptance metadata on both ranks. The packed QKVZ
projection is the first differing operation with identical focal operands
and weight fingerprints. Across its four sections, stock solo and mixed
differ at two BF16 words on rank 0 and five on rank 1. Both arms differ
from the independent CPU reference. Rank 1 differences propagate through
convolution, recurrence, and normalization before the output projection.
That projection has unequal operands on rank 1, so its output difference
does not establish a second independent projection defect. Block 30 and
the raw target logits remain unequal. Both trials restored the experimental
stream. The next causal test is the prepared packed reference on both
arms while preserving stock peer rows and checking downstream stages.

### Checkpoint 53 layer-30 prepared causal replay

The [paired prepared replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-layer30-prepared-causal-pair.json)
used the production checkpoint's rank-local weights and the prior CPU
certificate. The packed intervention matched the independent reference on
both ranks at M4 and M8 while preserving the mixed stock peer rows. The
earlier frozen panel wires, final probe-off wire and positions, incoming
state, and layer-29 block agreed with their controls. After intervention,
the QKV, convolution, recurrence, Z, normalized states, reduced
projection, and block-30 output matched across geometries. The rank-1
local output projection still differed before reduction. Its difference
does not survive the reduction on this draw.

The full target logits still differed. This panel observed exits through
layer 30. The remaining divergence requires a downstream exit sweep before
another operation is selected. Both diagnostic runners stopped after the
authenticated focal step and restored the experimental streaming
endpoint. The endpoint was healthy and the exclusive lease was released.

### Checkpoint 53 downstream block sweep

The [paired downstream sweep](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-decoder-tail-exits.json)
captured all nine remaining decoder blocks in one pass per geometry. The
frozen panels, focal packet, layer-30 entry and output, and same-arm
raw logits reproduced exactly. Block 31 was the first unequal exit on
both ranks. The mismatch affected one of four focal rows at block 31,
three at blocks 32–36, and all four at blocks 37–39. Later differences
could follow from the block-31 mismatch. Full target logits remained
unequal. Both runs restored the original experimental stream and
released the lease.

Earlier layer-31 QSA replays on the separate historical witness traced
both packed QKV and local output projection differences. Use that
observer and capture both operations with the current checkpoint-53
packet and prepared layer-30 control. Current block-level evidence
does not yet distinguish the earliest differing layer-31 operation.

### Checkpoint 53 layer-31 QSA projection comparison

The [layer-31 paired receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa31-projection-frontier.json)
reproduced the focal packet, the block-exit sweep and the raw logits in
each arm. Checkpoint weight fingerprints and the sealed activation and
stock-output words authenticated both projections on both ranks. The
independent CPU computation certified 53,248 BF16 words across the
distinct rank-local operand sets. On identical operands, the packed QKV
stock outputs differed by one word on rank 0 and two on rank 1. The
local output projection independently differed by one and three words.
The selector, pre-projection attention output, gated projection input,
reduced projection and attention projection return all matched across
geometries. Thus the measured local discrepancies remain QSA family
evidence, while the operative block-31 mismatch requires tracing the
carried residual and injection and the post-attention and MLP boundaries.
The historical QSA checkpoint-49 result exhibited different downstream
propagation. Both checkpoint-53 runners restored the experimental stream
and released the lease after focal capture.

### Checkpoint 53 layer-31 MLP boundary

The [paired boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-mlp31-boundary.json)
reproduced the frozen controls and raw logits while comparing 15 extra
stages. Carried residual, carried block, carried injection, attention
return, post-attention residual, MLP input and injection, router logits,
routed expert input and routed output before combination were exact on
both ranks. The shared expert return differed on rank 0 at focal row
offset 1. The fused expert return and complete block output differed
at the same offset on both ranks. This identifies the rank-0 shared
expert path as the first observed local application discrepancy in the
layer. It does not identify which shared operation produced the
difference or demonstrate causality through reduction. Capture shared
gate-up, activation, down projection, and scalar gate under this same
witness before choosing a replacement. Both runs restored the
experimental stream and released the lease.

### Checkpoint 53 shared expert projection comparison

The [paired checkpoint-backed receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared31-projections.json)
isolated a one-word difference at rank 0's packed gate-up projection
despite exact input and authenticated weights. On the affected focal
row, mixed stock matched the independent BF16 reference and solo stock
differed by one word. The down projection saw a one-word activation
change and produced 69 differing words. Each arm's down output matched
its own CPU reference exactly. The scalar gate matched in both arms.
Rank 1 was invariant across geometries, including a common gate-up
difference from the independent reference on a different focal row.

A causal test should apply the independently certified packed result on
rank 0 only at this checkpoint and keep rank 1 stock. The common rank-1
difference is separate mathematical-fidelity evidence and should remain
controlled during this intervention. The expected first test outcome is
exact shared expert return and block-31 parity with preserved peers.
Both runs restored the original experimental endpoint and released the lease.

### Checkpoint 53 rank-0 shared gate-up causal pair

The [paired replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-shared31-causal-pair.json)
matched the independently certified rank-0 shared gate-up output and
preserved the mixed stock peer rows. Rank 1 stayed on the stock path.
The mixed replay reproduced every traced site and full raw logits from
its prior control, including the original no-op reference result. In
the solo arm the corrected result restored exact down-projection input,
shared expert return, complete MLP return and block-31 output across
both ranks. The remaining rank-0 gate-up difference in the receipt is
the preserved stock shadow captured before substitution.

Block 32 is now first unequal, at focal row offsets 1–3 on both ranks.
The raw target logits remain unequal. Checkpoint layer types identify
32–34 as GDN layers. A bounded follow-up should compare layer-32
carried state, GDN entry and projections while collecting compatible
downstream GDN family witnesses under existing memory caps. Both
experimental streams restored and the lease was released.

### Checkpoint 53 layer-32 state and packed GDN family frontier

The [paired layers 32–34 capture](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-34-family-frontier.json)
reproduced the earlier verifier packet, block exits, and raw logits. At
layer 32 the carried residual, block, injection and attention input were
exact. Accepted-token count and history-window bounds agreed. Incoming
convolution history differed on both ranks, and incoming recurrence
differed independently on rank 1. Layer-32 QKVZ still differed by seven
and five BF16 words across geometries despite exact focal operands and
authenticated weights. The output projection saw changed inputs. The
two later GDN layers also had changed inputs, so these later live
captures provide authenticated arithmetic witnesses without isolating a
second batch-shape defect.

The next causal discriminator must account for both current packed QKVZ
and incoming state. Use native state readback and compact guarded
substitution to separate their effects. A QKVZ-only outcome cannot
qualify recurrent or convolution parity. Both runs restored the
experimental stream and released the lease before independent CPU grading.

### Checkpoint 53 layer-32 native state export

The [paired native state receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-native-state.json)
authenticated each export against the earlier state and verifier receipts.
Each rank's 24 KiB BF16 convolution window differs by two words across
solo and mixed execution. The 1 MiB FP32 recurrent state is identical on
rank 0 and differs by 128 words on rank 1. The window, accepted column
and checkpoint position were identical. Raw tensors remain in private
ai-deploy scratch. Both capture arms restored the original streaming
endpoint and released the lease. The projection-only arm is now
running with stock state preserved and a separately sealed packed
projection fixture.

### Checkpoint 53 layer-32 projection-only causal pair

The [paired prepared QKVZ replay](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-prepared-qkvz-pair.json)
matched the independent CPU certificate and preserved stock peer rows
on both ranks. Each arm retained its original incoming convolution and
recurrent state. After correcting QKVZ, the observed convolution,
recurrent and normalized outputs agreed despite the unequal state
words. Both local and reduced attention projection hashes still differed,
but the layer-32 block output agreed. Block 33 is now the first unequal
block, and strict raw target logits remain unequal. This does not
establish that the entry-state discrepancy is benign outside this
packet. The native compact shadow must reproduce both native operators
before a paired state-only intervention. The projection pair restored
the experimental endpoint and released its lease.

### Checkpoint 53 post-block-32 GDN family readback

The [checkpoint-backed regrade](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-post32-gdn33-34-projections.json)
used the previously batched projection operands from the layer-32
projection-only pair. Layer-33 packed QKVZ now has exact focal inputs on
both ranks. Stock solo versus mixed differs by two words on rank 0 and
five on rank 1. Rank 0 also has an independent local output projection
difference of two words on identical inputs. Rank 1's output projection
inputs differ by three words, so the corresponding 74 output differences
do not isolate output projection arithmetic. Layer 34 still receives
unequal packed and output operands. This supplies a held-out repetition
of the GDN projection failure mechanism at layer 33 under the repaired
layer-32 cut. Native layer-33 incoming state has yet to be authenticated.

### Checkpoint 53 layer-32 uninjected native shadow gate

The [paired native shadow receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-native-shadow.json)
preserved every traced site and raw verifier logit in each arm. Compact
convolution and recurrent replay reproduced native output and each
written state slot on both ranks. Convolution scratch was 96 KiB solo
and 144 KiB mixed per rank. Recurrent scratch was 5 MiB solo and 9 MiB
mixed per rank. These are backing spans, without a serving-performance
claim. Both runs restored and released before the next guarded
experiment. The state-only pair uses the identical-position mixed
state as the causal reference and keeps QKVZ on the measured stock
route. Production state behavior has yet to be qualified.

### Checkpoint 53 layer-32 state-only causal test

The [paired state-only receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-state-only-pair.json)
applied the authenticated mixed state at the same accepted position
while retaining stock packed QKVZ. The mixed no-op control preserved
all captured stages and raw logits. In the solo arm, replacing
convolution history on both ranks and recurrent state on rank 1 did
not change the corresponding native focal outputs or raw verifier
logits. The first unequal block remained 32. Peer outputs and written
scratch slots were exact. This is evidence about the captured state
differences under stock QKVZ at this packet. The combined experiment
checks whether the result holds with canonical packed projection. Both
state-only arms restored and released their lease.

### Checkpoint 53 layer-32 full causal matrix

The [combined replay and matrix](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn32-joint-matrix.json)
showed the same sites and raw logits as the projection-only replay
within each geometry. The state reference changed both solo
convolution windows and the rank-1 solo recurrent state, with exact
peer outputs and slots. Neither native focal operator output changed
after substitution. The first differing block is 32 with stock or
state-only execution, and 33 with certified QKVZ or the combined
intervention. This demonstrates that substituting the measured state
differences adds no effect on this focal packet, even after adjusting the
projection. It leaves general live-state invariance and held-outs open.
Both combined arms restored the experimental endpoint and released
their lease. Continue from the projection-only cut for layer 33.

### Checkpoint 53 layer-33 packed GDN causal pair

The [prepared QKVZ pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn33-prepared-qkvz-pair.json)
confirmed exact layer-33 incoming convolution and recurrent state,
history bounds and accepted tokens on both ranks. The prepared
projection matched the independent CPU reference while preserving the
mixed stock peer rows. The measured layer-33 convolution, recurrent and
normalized boundaries became exact. Local and reduced output
projections still differed, but the layer-33 block output agreed.
Block 34 was the first unequal exit, on focal row offset 1 on both
ranks. Raw target logits remained unequal. Both arms restored the
experimental endpoint and released the lease. Regrade the layer-34
operands from this pair before selecting any downstream intervention.

### Checkpoint 53 layer-34 packed GDN causal pair

The [prepared layer-34 pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn34-prepared-qkvz-pair.json)
confirmed exact incoming convolution and recurrent state on both ranks.
Stock QKVZ differed by seven and five words from the other geometry
despite identical operands. The prepared replacement matched the
independent CPU certificate and preserved the mixed stock peer rows.
Convolution, recurrence and normalized rows then agreed. Local and
reduced projection still differed, while the layer-34 block output
became exact on both ranks. Block 35 is the first remaining unequal
exit, and raw target logits still differ. Both arms restored the
experimental stream and released the lease. The next bounded trace
collects the QSA layer-35 frontier and layer-39 family witness together.

### Checkpoint 53 QSA layers 35 and 39 projection frontier

The [batched QSA tail receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa35-39-projection-frontier.json)
reproduced the prior fixed packet, block exits and raw logits. Layer 35
carried residual, block, injection and packed projection inputs were
exact. Packed QKV differed by four words on rank 0 and seven on rank 1
with matching weights. Selector outputs matched. Rank 0's output
projection input differed by six words, and its local stock output
differed by 131. Rank 1's input remained exact and its local stock
output differed independently by two words. Layer 39 has unequal
operands and remains a downstream witness. The next causal check should
first correct layer-35 QKV, then compare the local output with the same
current operands before applying any separate output correction. Both
runs restored the stream and released their lease before CPU grading.

### Layer-35 QKV replay interrupted during panel 3

The first two mixed panels completed, including their probe-off controls.
Panel 3 passed its first probe-off request but returned HTTP 500 on the
diagnostic request. Rank 1 rejected the geometry for `gdn22.qkvz.53`.
Rank 0 rejected the operands or stock output for `qsa23.qk_gate.53`.
The focal layer-35 capture was retained, but there is no passing mixed
receipt or paired solo result. The prior block-34 receipt remains the
last established causal boundary. The mixed container exited. The
wrapper entered restoration, but it did not record completion before
SSH became unavailable. The owner rebooted ai-deploy and SSH returned.

Before retrying, use the retained panel-3 receipts to identify the
specific checkpoint-53 descriptor mismatch. Keep the original geometry,
operand, stock-output and peer guards intact. A second GPU run requires
a verified experimental endpoint and a specific fix to the replay
contract. The run does not establish the cause of the host outage.

Post-reboot readback found the same panel-3 failure on the earlier
passive layer-35/39 run. Both runs captured identical stock QKV digests
at step 7, M=8, focal start 4, before failing later in the on bracket.
At failure, rank 0 reported the same QSA23 guard, while rank 1 reported
a geometry rejection at different layer-22 projection sites. The
layer-35 capture remains valid as a local witness. Neither on bracket
completed. The generic guard errors do not establish which geometry
predicate failed or which operand rows changed. The maintained observer
now reports those fields on rejection without changing acceptance.

The [partial mixed causal receipt](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa35-partial-mixed.json)
compares the immediate authenticated step with the prior mixed and
uncorrected solo witnesses. The same later panel-3 failure also
occurred in the layer-34 run. All three mixed runs have identical
probe-off-before wire and positional digests. At the authenticated
layer-35 step, the replacement changed block-35 rows 0, 1 and 3
relative to prior mixed on both ranks, with exact block-34 inputs,
unchanged selector outputs and an exact focal certificate and stock
peer check at the replacement site. Raw target logits changed. This
establishes downstream influence on the mixed witness. Paired
canonical parity remains untested because the corrected solo arm did
not execute and the mixed bracket did not drain.

The instrumented mixed rerun reproduced both rejections at verifier
step 22. The packet was eager, had four rows, and had one owner at focal
range [0, 4). Rank 1 had reached all 192 checkpoint-53 receipt slots
before GDN22 QKVZ. Rank 0 reached QSA23 Q/K-gate and all four input and
stock-output rows failed authentication. The authenticated layer-35
mixed intervention is at step 7, in a different packet. Raising the
receipt ceiling alone would leave the QSA23 mismatch unresolved.
For a paired focal diagnostic, bind the intervention to the sealed
packet identity and keep the full probe-off comparison. Treat the later
step-22 witness as a separate case that needs its own operand reference
before making any broader serving claim.

### Layer-35 focal prefix comparison

The prefix diagnostic retained the verifier history through the
declared step and preserved the full probe-off wire and position
checks. The solo arm drained successfully. Its focal packet matches
the retained scoped mixed packet in positions, input fingerprints and
draft proposal fingerprints. Both ranks authenticated the prepared
substitution and stock peers. Effective packed QKV, selected indices,
output-projection inputs and the layer-35 block output now agree.
The local output projection still differs on rows 1, 2 and 3 on rank
0 and rows 1 and 3 on rank 1. After reduction only row 3 differs. The
first unequal block exit is layer 36 on rows 2 and 3. Raw target
logits still differ.

The initial scoped mixed run completed its wire bracket and emitted
the immediate focal capture, then failed the legacy GDN operand drain
because that export requires all placements. The comparison above is
provisional until the fresh mixed arm drains with the same scoped
export policy as solo. The checkpoint-53 step-22 operand mismatch,
full-width serving parity and held-out geometry remain open.

The [completed pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa35-prefix-pair.json)
confirmed the provisional boundary. The grader verified the exact
sealed packet prefix, both frozen probe-off brackets, stock peers,
checkpoint tensors and independent CPU projection references.
Both arms drained and restored the original experimental stream
before the lease was released. The next causal discriminator is
the remaining layer-35 output-projection difference on identical
operands, followed by a check of the first unequal block at layer 36.

### Targeted upstream reconciliation

The reviewed upstream batch-invariance documentation lists Instinct
gfx90a, gfx942 and gfx950 for ROCm. It does not establish an RDNA4
qualification path. The Qwen GDN plus MTP overlay in vLLM #64907
was demonstrated on H100 TP1 and checked returned top-five logprobs.
The issue is closed as not planned. Its cache-boundary methodology is
reusable, while the overlay is not evidence for Qwen4 TP2 DFlash2 or
full verifier logits. [Support matrix](https://github.com/vllm-project/vllm/blob/main/docs/features/batch_invariance.md)
· [GDN and MTP issue](https://github.com/vllm-project/vllm/issues/64907)

RDNA4 vLLM #72063 provides a performance lead for changing the
`wvSplitK` default. Its compiled comparison is TP1 without speculation
and its quality check measures aggregate GSM8K accuracy. It has not
established exact BF16 projection or full-logit parity. Compare it
only as a matched dispatch control if the actual device trace
identifies that path. PyTorch's ROCm documentation identifies M,
layout, batch count and workspace as inputs to the hipBLASLt solution
selection and tuning cache. These fields belong in a rank-local
dispatch comparison. [RDNA4 proposal](https://github.com/vllm-project/vllm/pull/72063)
· [PyTorch HIP notes](https://github.com/pytorch/pytorch/blob/9e4354a5db22e5ffbacc08089989d47001ba2419/docs/source/notes/hip.rst)

Read-only upstream heads for this review were vLLM
`56fd4fe27ba2c5f14df354b9c731fc9978b4fc00`, AITER
`ff32d95ade8f9c1c87560ea6a750b7aa84201079`, ROCm libraries
`fd9535b9d1f1e691795d80020595acecf86bc6a6`, Triton
`957fe92afcfb25412ac09ffb2a7aed7ae1911f33` and Transformers
`1d95f4f02a6d2dbfbbe5373b8af2325449259d3a`. These are search
anchors. The experimental stack remains pinned. AITER shape-tuned
selection and Triton RDNA4 code-generation work warrant isolated
dispatch comparisons only after observing the current kernels.
Qwen's reference architecture informs the family inventory. The
rank-local checkpoint-backed oracle remains the numerical reference
for this projection.
[AITER selector](https://github.com/ROCm/aiter/blob/main/aiter/tuned_gemm.py)
· [Triton release notes](https://github.com/triton-lang/triton/releases)
· [Qwen4](https://github.com/QwenLM/Qwen4)

### Layer-35 output projection did not drive the block-36 divergence

The [QKV plus output causal pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa35-output-causal-pair.json)
authenticated the canonical output reference and stock peers on both
ranks in each arm. The reduced projection became exact across arms.
The correction changed mixed row 3 and preserved the solo reduced
output. In each arm, all measured block exits from 34 through 39
and the raw verifier logits are byte-identical to that arm's QKV-only
run. Block 36 still differs across arms. This excludes the measured
layer-35 output difference as a cause of that block-36 result on
this packet. The next batched trace should align native layer-36
entry, GDN input/QKVZ, convolution and recurrent state, and MLP
boundaries, before selecting a further intervention. Both arms
drained, restored the original experimental stream and released the
lease before independent CPU grading.

### Layers 36–38 passive family trace

The [paired family trace](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn36-38-passive-family.json)
reproduced each prior arm's full raw verifier hashes and block exits.
At layer 36, carried residual, injection, attention input, convolution
history, recurrent state and accepted-token metadata agree on both
ranks. The earliest unequal traced operation is the packed GDN
projection. Its QKV and Z slices differ before convolution while A
and B agree. Independent checkpoint-backed references grade both
rank-local projections at all three sites. Layer 37 already receives
unequal attention input on two focal rows, and layer 38 receives
unequal input on every focal row. These are downstream witnesses
until their inputs can be matched. The next one-factor intervention
is the certified layer-36 packed projection with the verified
incoming states held fixed. Both trace arms restored streaming and
released the lease before CPU grading.

### Layer-36 prepared QKVZ moved the first unequal exit to 37

The [drained causal pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn36-prepared-pair.json)
authenticated the same layer-36 input, incoming state, checkpoint
weights and unmodified stock peers. Certified focal QKVZ made
convolution, recurrence and normalized rows exact across the two
arms. Residual differences in the stock output projection did not
prevent exact layer-36 block output. The first unequal block exit
moved to layer 37. Raw verifier logits remain unequal.

Layer-37 carried residual differs, while its observed attention input
matches. The independently graded packed projection is another
same-operand stock divergence. Layer 38 still has unequal attention
inputs. The next layer-37 candidate must preserve the distinction
between the carried residual difference and this independent packed
projection discrepancy. Both arms restored the experimental stream
and released their leases before grading.

### Layer-37 prepared QKVZ moved the first unequal exit to 38

The [drained causal pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn37-prepared-pair.json)
authenticated the layer-37 prepared projection on both ranks and
preserved each arm's carried residual, input and stock peers. Block
37 now agrees even though the carried residual and local output
projection hashes still differ across arms. The reduced output and
MLP input agree. Block 38 is the first unequal exit, and raw verifier
logits remain unequal. Layer 38 now has identical packed-projection
inputs with independently graded stock differences. Compare its
native incoming state before attributing all of the divergence to
projection arithmetic. Both arms restored streaming and released
the lease before grading.

### Layer-38 prepared QKVZ moved the first unequal exit to 39

The [drained causal pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn38-prepared-pair.json)
verified identical incoming convolution and recurrent state on both
ranks, with matched history window and accepted tokens. The certified
packed projection preserved stock peers, aligned the internal GDN
stages and restored layer-38 block parity. Raw verifier logits still
differ and layer 39 is the first unequal block exit. The layer-38
stock output projection still differs on identical normalized inputs.
Layer 39 receives unequal QSA inputs, so the next experiment should
first test whether correcting the layer-38 output difference aligns
that input. The earlier position-49 final-mixer and vocabulary
projection witnesses provide separate downstream controls once the
matched checkpoint-53 trajectory reaches those sites. Both arms
restored streaming and released their leases.

### Layer-38 output correction aligned layer-39 attention inputs

The [completed causal pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-gdn38-output-causal-pair.json)
verified that the certified layer-38 output intervention made the
layer-39 attention inputs byte-identical on both ranks. With the
resulting equal operands, the independent checkpoint reference
isolated a stock packed QKV discrepancy at layer 39. Selector indices
remain exact. Block 39 and the raw verifier logits still differ.
This establishes QSA packed QKV as the next independent intervention
after the upstream output correction. Both arms drained and restored
streaming before lease release. A stale prior-state field name in
the offline grader was corrected and the grade reran from preserved
captures with its layer-38 state checks intact.

### Layer-39 packed correction closed the measured decoder block exits

The [drained QSA causal pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-qsa39-prepared-pair.json)
reproduced the upstream packet and block-34 through block-38 exits,
then corrected the layer-39 effective QKV on both ranks with stock
peer rows exact. The selector, attention result and output-projection
input matched. Block 39 also became exact, closing every measured
exit in the 34–39 scope. Raw target verifier logits remain unequal.
The checker still observed a same-operand layer-39 output-projection
difference. The next bounded trace should measure its effect on the
outgoing residual and injection, final combine and normalization, and
verifier hidden and head boundaries. The earlier position-49 head
result is a comparison case and must be authenticated separately on
this packet. Both arms drained, restored streaming and released
the lease before CPU grading.

### Checkpoint 53 final mixer and vocabulary projection frontier

The [drained passive pair](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-final-head-frontier.json)
reproduced each arm's verifier packet, raw logits and block exits.
Final residual, block, injection, both mixer outputs, and the hidden
rows handed to the vocabulary projection agree byte-for-byte across
arms. The rank-local vocabulary projection differs on every focal row
before gather or logit processing. This reproduces the operation
family implicated at position 49 on the separately authenticated
checkpoint-53 witness. Next certify the two checkpoint head shards
on these captured hidden operands and apply a focal-only intervention
before gather. The experimental endpoint was restored and streaming
and lease release were verified after both arms.

### Checkpoint-53 focal full-logit and emission parity

The [paired head intervention](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-head-causal-pair.json)
restored byte-identical full raw verifier logits on both ranks for
the authenticated query rows 52–55. Emitted token IDs, accepted
count, rejected count and ownership matched. Each rank used its
checkpoint-backed [CPU certificate](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-head-cpu-certificate.json)
for 496,640 focal output words, and the exact stock peer rows were
preserved. Decoder, final mixer and head input hashes matched the
prior passive capture within each arm. Both runs drained and
restored streaming and released the lease.

The result covers the declared packet, and the full request still
has score mismatches in the retained positional receipts. The
diagnostic arm changes only its predeclared prefix, so other waves
and later positions keep their own stock or partial correction
history. Match emitted scores to their producer packets before
choosing the next held-out scope. The separate step-22 QSA23
operand rejection and the 192-entry observer limit remain
unresolved for the broad bracket. Serving parity and generalization
remain open.

### Which API output did the corrected checkpoint-53 packet produce?

The [emission join](../../benchmarks/results/20261208-ie-026/qwen4-checkpoint53-head-emission-attribution.json)
validates owner, four-row geometry and sampled token fingerprints
against the retained position-indexed API response. In both corrected
arms and on both ranks, checkpoint 53 scheduled query rows 52–55,
rejected all three proposals and emitted a single token. Its only API
emission candidate is position 52. The paired receipt already shows
exact API score fields there. The earlier checkpoint-49 packet
contributes positions 49–51. Therefore the first returned logprob
difference at position 53 is outside the corrected packet's emitted
output. This join does not identify the next producer because the
diagnostic prefix ended at the corrected witness. Capture the next
native verifier packet through sampler/output score materialization
on identical history, with the verified prefix left intact. Do not
carry checkpoint-53 projection operands forward into that packet.

### Held-out grouped score window after the Block 17 output intervention

The [three-site passive capture](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-successor-outputs.json)
preserved every focal hash and all 16 peer rows. At position 51, Block 17
output projection inputs matched on both ranks. The [independent checkpoint
certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-successor-outputs-certificate.json)
found three grouped-only BF16 words on rank 0 and two solo-only words on
rank 1. The rank-local stock results reproduced the live rounded TP sum
for each arm. The [five-word causal replay](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-gdn17-out-pos51-causal.json)
restored the Block 17 return and shifted the first unequal return to
Block 19. Both endpoint streaming and experimental lease release were
verified after each session.

Earlier guarded replays restored the Block 20 return at position 50 and
the Block 5 shared-expert return at position 52. Their successor traces
show equal operands with unequal local projection at Block 23 on rank 0,
different packed QKV on rank 1 at that block, and different packed QKV on
both Block 6 ranks. The Block 23 rank-1 output projection receives unequal
inputs. Its output difference cannot establish its own arithmetic defect.
These independent sites can share an authenticated capture session.

Position 49 retains exact full logits in this window. Positions 50–52
still differ, as do the boundary score at 48 and later waves. The two-arm,
two-rank results identify numerical causes under the observed geometry.
Serving and operation-family qualification require broader held-outs and
matched performance evidence.

### Independent final-prefill score boundary

Position 48 has the same solo and grouped full-logit hashes in the
[later projection capture](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-qsa27-gdn21.json)
as in the
[original final-prefill operand capture](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-score-window-ple-head-operands.json).
In both ranks the sole reported unequal boundary at this position is
`head.local`. The [independent certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-score-window-prefill-head-certificate.json)
reconstructed the complete score and found 49 differing words across
placements despite identical head inputs. The stock solo outputs also
differ from the canonical reference, by eight words on each rank. An
integrated causal replay therefore needs to authenticate both arms and
apply the same reference to both at position 48, preserving the
first-decode position 49 and peer rows separately. The existing
decoder interventions continue to use position 48 as a frozen control.

### Distinguishing projected history from recurrent arithmetic

The [Block 6 replay](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-gdn6-native-recurrence.json)
reproduced the original convolution and recurrence outputs and state
writes on each rank. Substituting the independently certified QKV
rows made all four focal recurrent outputs and their written slots
byte-identical across the two placements. Unrelated peer outputs
and slots stayed byte-identical. The replay retained the native
inner tensor layout and compacted the physical stride between
request slots within the measured allocation cap.

The [Block 21 rank-1 replay](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-gdn21-native-recurrence.json)
then changed just coordinate 1910 at position 50. It eliminated the
convolution differences at positions 50–51 and the recurrent difference
at 51. Position 52 retains different upstream operands in this witness.
Its recurrent output and written state remain different. This separates
an earlier-row projection error from a recurrence backend failure on
the measured prefix. Both experiments verified endpoint restoration.

At position 50, the [Block 28 operator capture](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-moe28-operators.json)
found matching routed output, router logits, and MLP inputs. The rank-1
shared gate-up result first differs at [one certified word](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-moe28-operators-certificate.json).
The down projection received different operands and cannot yet be
evaluated for placement invariance on that row. The gate-up replay
retains the downstream capture to test it with matched operands.
