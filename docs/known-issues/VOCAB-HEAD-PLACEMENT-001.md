# VOCAB-HEAD-PLACEMENT-001 — geometry-dependent BF16 vocabulary scores

**Status** · Reproduced on Qwen4 AMD MXFP4 with a BF16 vocabulary head
and dual R9700 gfx1201. Research replays are limited to authenticated
operands and placements. Production qualification is open.

## Signature

The rank-local projection has a BF16 input width of 2,048 and produces
124,160 BF16 vocabulary values per rank. Equal hidden rows can produce
different scores before tensor-parallel gather. Greedy token agreement
can coexist with unequal full logits.

On an authenticated first-decode history, one-row target-only and
MTP configured for zero drafts agreed on all 16 raw-logit rows.
Two-row MTP, four-row MTP and four-row DFlash2 agreed with each other
and differed from the serial control at positions 58–72. At position
58 the embedding, all 40 decoder block outputs, final mixer outputs
and the exact head operand were equal across the measured one-row
and four-row MTP arms. The first measured difference was in the local
vocabulary output on both ranks. These observations do not identify
the exact library kernel or cover every later divergent token.

- [Forced decoding-mode controls](../../benchmarks/results/20261208-ie-026/a12-forced-stock-mode-capture.json)
- [One-, two-, and four-row discrimination](../../benchmarks/results/20261208-ie-026/a12-forced-stock-width-capture.json)
- [Zero-draft MTP control](../../benchmarks/results/20261208-ie-026/a12-forced-stock-mtp0-capture.json)
- [First-decode head localization](../../benchmarks/results/20261208-ie-026/a12-first-decode-head.json)

## Reproduction and prevention

Use the [forced-history driver](../../benchmarks/results/20261208-ie-026/check_qwen4_forced_stock_modes.py)
and [boundary assessor](../../benchmarks/results/20261208-ie-026/assess_first_decode_boundaries.py).
Keep the target token history fixed, record actual verification widths
and require each trace arm to reproduce its own frozen pre-sampling
logits. Authenticate the focal row in both physical ranks. Compare
the exact head operand and rank-local result before drawing conclusions
from the gathered logits.

For canonical evaluation, use the [independent checkpoint checker](../../benchmarks/results/20261208-ie-026/grade_first_decode_head_operands.py).
Bind loaded weight fingerprints to the corresponding checkpoint
shards and verify that reassembling the locally captured logits
reproduces the full pre-sampling fingerprints. A candidate must
pass its declared arithmetic contract, relocated and held-out rows,
actual serving histories, and applicable graph tests. Record numerical
distance and throughput separately. Matching within a candidate
cannot substitute for independent fidelity.

## Related evidence and cost

A separate paired serving witness with a mixed peer reproduced
the same operator family and passed an exact focal checkpoint
replay. The alternate invariant path had larger numerical differences
from the exact reference than the certified replay. Isolated operator
times exclude request handling and collective cost.

- [Position-56 causal replay](../../benchmarks/results/20261208-ie-026/a12-next-wire-vocabulary-causal.json)
- [Warm geometry and timing evidence](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#position-56-vocabulary-projection-on-dual-gfx1201)
- [Stock, canonical and approximate contracts](../numerical-assurance/NUMERICAL_CONTRACTS.md)

The independent position-58 reference checked all 248,320 words and
reassembled each arm's rank-local results into its frozen pre-sampling
vector. Stock one-row and four-row differ at 70 words, with a maximum
absolute logit change of 0.015625. Their top-20 ordering is identical.
Total variation is approximately 3.82e-11 and KL divergence is
approximately 2.74e-13 in the serial-to-four-row direction, for the
unwarped categorical distribution at this position. The exact
checkpoint reference differs from serial by 22 words and from four-row
by 63. Raw-logit exactness therefore fails on this witness even though
the measured distribution change is very small. Other positions,
temperature transforms and RNG consumption need separate evidence.

[Independent position-58 arithmetic and score effects](../../benchmarks/results/20261208-ie-026/a12-first-decode-head-reference.json)

The complete 16-position score window reproduced the previous raw
hashes and verified both streaming restorations. The top-1 token and
top-20 ordering agreed at every position. Maximum total variation was
1.44e-7 for the unwarped distribution and 9.87e-11 at temperature 0.6
with top-p 1. These are conditional distances along one committed
history. They set no bound on a different continuation or prompt.
Review the pinned ordinary and rejection sampling paths separately
when interpreting different top-level outputs under an equal seed.

[Full score window](../../benchmarks/results/20261208-ie-026/a12-first-decode-score-window.json)

## Prepared exact serving diagnostic

Stage with `stage_heldout_head.py OLD NEW --forced-stock-mode-bracket
{mtp0,mtp} DRIVER PACKAGE SHARED --prepared-exact-head REFERENCE`.
Use the pinned stock base, the committed forced-history driver and
package, the same owner-private token history for each arm, and the
independent position-58 reference. Stage on ai-deploy and use the
generated harness with its existing experimental lease and restoration
checks. Run the zero-draft and width-three arms serially.

The diagnostic pads one to four authenticated rows into one reusable
four-row plan per rank and returns only active rows. The same stream
must own preparation, replay and consumption. Weight hashes are
checked on opening and closing, and the focal independent result is
checked during the run. The recorded GPU interval includes plan setup
on first use and exact projection with rank-local output copies. It
excludes opening and closing checkpoint digests, gather and sampling.
The driver leaves unmarked requests on stock. Prepared memory is
released when the tagged score history ends.

After verified restoration, use
[`assess_live_prepared_head.py`](../../benchmarks/results/20261208-ie-026/assess_live_prepared_head.py)
on the two run roots as an authorized receipt reader. It requires
unchanged history and verification geometry, one plan per rank, complete
committed coverage, the focal CPU check on both ranks and exact
comparison of the full gathered logit rows. Record differences from
each arm's original stock outputs as well as cross-mode differences.

The first live prepared-head pair closed all 16 gathered raw-logit
differences between zero-draft and width-three MTP on the sealed
history. Both ranks matched the independently certified first-decode
result and both runs restored streaming. Each rank reused one
prepared plan over the committed positions. The runtime also
scheduled a wholly uncommitted four-row wave after the scored
window. The original diagnostic allocated another plan for that
wave. Revision `8bdb84cd` leaves such waves on stock. On the
corrected run, positions 74–77 still appeared in the native logit
trace without a prepared plan, and all 16 committed score records
exactly reproduced the first run. The result covers the forced
history and the eager widths examined.
It does not establish unrestricted serving or exact stock compatibility.

[Live prepared-head parity and lifecycle receipt](../../benchmarks/results/20261208-ie-026/a12-live-prepared-head-mtp.json)

On the corrected live trial, zero-draft MTP, width-three MTP and
width-three DFlash2 matched every full pre-sampling logit row across
16 committed positions. The two speculative arms reused one plan
per rank over the committed window. Both matched the independent
position-58 reference and restored streaming. This extends the
causal head correction to native DFlash2 on the original forced
history. Exactness on another prompt and unrestricted concurrent
serving remain open.

[Corrected three-mode live receipt](../../benchmarks/results/20261208-ie-026/a12-live-prepared-head-three-mode.json)

### Held-out live transfer

The transaction-retry prompt used its own checkpoint-backed
248,320-word reference at position 49. Stock MTP with zero drafts
and stock DFlash2 differed at positions 49–63. Each stock arm
repeated exactly before and after the prepared head, on the same
warmed endpoint. The prepared head made all 16 gathered logit rows
identical across both arms and passed the separate position-49
reference on both ranks. The prepared serial path differs from
stock at all 16 positions. This is a separately qualified canonical
history with changed arithmetic, and stock-compatible policy would
reject that change. Both trial endpoints restored streaming and
released the experimental lease. Peer concurrency and cache/state
transfer remain separate gates.

- [Independent held-out reference](../../benchmarks/results/20261208-ie-026/a12-heldout-transaction-head-reference.json)
- [Resident stock–prepared–stock receipt](../../benchmarks/results/20261208-ie-026/a12-heldout-transaction-head-live.json)

When the held-out prompt ran beside a separately sealed C# peer, the
prepared-head guard rejected the independently certified solo input
at position 49 on both TP ranks. The candidate did not substitute
that row, and streaming was restored. The result establishes that
the solo input reference cannot be carried into this two-request
execution. The rejection alone does not establish the exact wave
geometry or locate the upstream operation that changed the input.
A passive paired capture must establish the real mixed operand
before a separate mixed reference can be certified.

[Two-request solo-reference rejection](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-solo-reference-rejection.json)

A passive trial with separately submitted requests captured the focal rows in
an eight-row native wave starting at offset four on both ranks. The surrounding
unmodified stock arms produced different raw logits despite matching per-owner
verification widths. This invalidates the trial as an operand-reference
source. The next control submits the two prompts together and compares measured
physical row placement across all stock and passive arms.

[Passive threaded control receipt](../../benchmarks/results/20261208-ie-026/a12-threaded-peer-passive-rejection.json)

### Grouped live peer preservation

The grouped passive control repeated all 16 committed raw-logit rows for
each owner across all three phases. Independent checkpoint-backed grading
certified 248,320 BF16 words for the actual mixed position-49 operand and
reconstructed its frozen stock row from the rank-local captures. The live
candidate used that reference and preserved all 16 peer raw-logit rows and
both stock controls. Both ranks observed the same five overlapping waves.
The endpoint was restored, streaming passed, and the lease was free.

The focal candidate still differs from standalone at positions 49–63.
The earlier guarded rejection already established a position-49 vocabulary
input mismatch against standalone. The grouped live result establishes
peer isolation for this fixture and leaves the focal upstream divergence
open. Compare matched solo and grouped focal inputs and trace backward from
the final mixer at position 49 before changing projection arithmetic.

- [Independent mixed reference](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-reference.json)
- [Live grouped receipt](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-live.json)

The first upstream trace on the transaction-retry fixture captured a different
position-49 wave from the certified mixed reference. The stock control had
eight sampled rows. The trace had five sampled rows and a 62-token model
forward, with the focal decode overlapping the peer's prefill. Layer 0 was
already unequal on this different schedule, so the result cannot localize the
certified eight-row witness. A separate observer defect raised on a peer-only
tail after the focal request finished. The experimental endpoint restored
successfully. The observer now leaves peer-only waves untouched, and the
grader requires both stock brackets and the certified placement before
attributing a boundary difference.

The corrected observer reproduced the frozen solo and grouped logits with
the certified four-row solo and eight-row grouped placement. At position
49, the embedding and the first three block exits were byte-identical on
both ranks. The first unequal measured boundary was the Block 3 exit on
both ranks. This narrows the next trace to the Block 3 attention and MLP
boundaries. Earlier trials identified multiple Block 3 mechanisms under
other fixtures, so the exit mismatch alone does not select a repair.
The experimental endpoint passed the restored stream and the lease was free.

[Matched solo/grouped decoder trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-first-decode.json)

The operation trace reproduced every earlier decoder boundary and the frozen
solo and grouped logits. On rank 0, the Block 3 attention input matched,
and the raw QSA QKV projection was the first unequal measured operation.
On rank 1, raw and effective QKV, the ungated attention result, and the
output projection input matched. Rank 1 first differed at the projection
return, which includes tensor-parallel reduction and can reflect rank 0's
upstream discrepancy. The evidence supports checkpoint-backed QKV operand
replay first. It does not yet establish an independent rank-1 defect or
a repair. Streaming and lease release passed after restoration.

[Block 3 operation receipt](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block3.json)

The Block 3 QKV operand replay authenticated both rank-local packed shards
byte for byte against AMD checkpoint revision `3a6923b99623cdad0d42ad68935a7fbc7d85cce5`.
The focal input was identical in the four-row and eight-row placements.
The independent direct-rounding reference certified 4,608 BF16 outputs
per rank. Rank 0 stock differed across placements at two query words,
one off-reference word in each placement. Key and value words agreed.
Both rank 1 stock outputs matched the reference. Frozen stock and
all earlier measured Block 3 boundaries reproduced. Streaming and
lease release passed. These measurements justify a bounded application
of the same canonical query result to both rank 0 placements. Downstream
parity still requires a live intervention with the peer frozen.

[Grouped QKV certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-qkv-certificate.json)

The first canonical-query trial changed one certified word in each
placement and preserved the other local rows. The grouped intervention
and stock-after arm reproduced both frozen committed trajectories, while
stock-before arrived in a different placement and failed the frozen
bracket. The result is rejected as an end-to-end causal receipt. The
follow-up uses the existing diagnostic admission gate to submit the
two sealed prompt indices together in manifest order. The same frozen
score, geometry, and peer checks still apply.

[Rejected intervention bracket](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-qkv-rejected-bracket.json)

The repeat with matched admission passed both frozen stock brackets and
preserved all 16 peer full-logit rows. Canonical rank-0 Q at position 49
made the effective QKV, every measured downstream Block 3 boundary and
the Block 3 exit exact across placements on both ranks. The first
remaining measured divergence at that position moved to Block 4 on both
ranks. All 16 committed focal logit rows still differ across placements,
including position 48 outside the intervention. This establishes
causality for the measured Block 3 divergence and leaves integrated
focal parity open. The original experimental endpoint passed streaming
after restoration and the lease was free.

[Canonical query intervention](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-qkv-causal.json)

The Block 4 trace reproduced the prior intervention's focal scores, every
unchanged decoder equality verdict, and all frozen peer and stock scores.
The rank-local attention inputs matched. The first unequal output on both
ranks was the raw GDN QKVZ projection. Z differed on both ranks. Convolution
output differed on rank 0, while recurrent output matched on both ranks
and the normalized result differed on rank 1. Those downstream differences
do not independently attribute a second operation. This is a second
fixture for the packed GDN projection family, with a different signature
from the earlier dictionary fixture where Z matched. The next reference
capture can reuse the existing packed checkpoint reader. The restored
stream and lease release passed.

[Matched Block 4 operation trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block4.json)

Independent replay certified all 6,144 packed GDN projection words per
rank against the same pinned AMD checkpoint. Both ranks changed one V
word and one Z word between stock placements, with Q and K invariant.
Rank 0 also missed the reference at the same Q coordinate in both
placements. This placement-invariant error is distinct from the V/Z
difference. A causal placement test can preserve the common Q value
and substitute only independently certified values at the V/Z difference
coordinates. A full canonical reference remains available separately.
The probe retained the exact Block 3 intervention, matched the earlier
Block 4 operands and outputs, passed the restored stream, and released
the lease.

[Block 4 QKVZ checkpoint certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block4-qkvz-certificate.json)

The guarded causal replay applied only the certified V/Z placement
differences. It retained the common rank-0 Q word and preserved all other
local rows. The effective Block 4 QKVZ, convolution, recurrence,
normalization and Block 4 exit matched in solo and grouped execution on
both ranks at focal position 49. The first remaining measured decoder
difference moved to Block 10. All 16 peer full-logit rows and both stock
brackets reproduced. All 16 committed focal logits still differ, including
the position-48 row outside the substitution. Health and streaming passed
after restoration and the experimental lease was free.

[Grouped Block 4 V/Z intervention](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block4-causal.json)

The Block 10 trace retained both earlier interventions and all frozen raw
score controls. Rank 0's packed QKVZ changed one Q word and one V word
between placements using identical inputs and authenticated checkpoint
weights. Each placement differed from the independent reference by one
word. All 6,144 rank-1 words matched the reference. The rank-0 convolution
output differed, while measured recurrence, normalization and the
attention return matched on both ranks. Both ranks first differed on the
MLP side at its input. The QKVZ divergence is real, but the measured
attention return gives no evidence that it caused the MLP difference.
The preceding exit markers measure block output. Full residual and
injection carried to the next block still need tracing alongside the
MLP HyperConnection inputs.

- [Block 10 operation trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block10.json)
- [Block 10 packed checkpoint certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block10-qkvz-certificate.json)

The carry trace reproduced the previous Block 10 operation trace and its
exact solo and grouped focal logit hashes. Both ranks matched the residual
and injection at every measured block exit from Block 0 through Block 10.
The Block 10 MLP HyperConnection received identical residual, attention
output, and injection rows. Its returned residual and injection also
matched. The hidden row provided to the MLP still differed. This bounds
the MLP-side divergence to the HyperConnection input-mixing path.
The next trace should separate combined normalization, low-rank down
projection, SiLU, up projection and gate mixing, while checking whether
the installed route uses the fused two-stage implementation. The raw
GDN QKVZ discrepancy remains separately documented. Restoration and
streaming passed and the lease was free.

[Residual and injection carry trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-carry.json)

Both placements used the decomposed Block 10 MLP HyperConnection route.
The normalized input matched on both ranks. The first unequal measured
stage was the packed down projection. Its loaded replicated weight
matched the checkpoint, and all 272 output words per rank were independently
certified. The solo output matched the reference. The grouped output
differed only at low-rank coordinate 255, with injection and padding
preserved. The up projection saw different inputs and returned 678
different words per rank, so this comparison cannot attribute a separate
up-projection error. The observed down discrepancy is a separate case in
the packed HyperConnection family. A scoped next intervention can use
the certified value at coordinate 255 alone and test downstream parity.

- [HyperConnection operation and route trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-hc10.json)
- [HyperConnection packed down certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-hc10-certificate.json)

Changing only packed down coordinate 255 in the grouped run made the
effective down projection, SiLU, up projection, gate mix and Block 10
output agree on both ranks at position 49. With identical restored up
inputs, independent checkpoint replay certified all 8,192 up-projection
words per rank. Both placements matched the reference. The first
remaining unequal block output moved to Block 15. The separately
measured Block 10 GDN rounding discrepancy still exists upstream, while
all 16 peer full-logit rows reproduced and all 16 focal logit rows still
differed. The experimental endpoint passed restored streaming and the
lease was free.

- [Block 10 HyperConnection causal receipt](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-hc10-causal.json)
- [Independent matched up-projection certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-hc10-causal-certificate.json)

The Block 15 trace reproduced the three earlier interventions and the
frozen peer and focal score fingerprints. Residual and injection carried
through Block 14 matched. Rank 1 had four placement-dependent query
words in raw QKV with identical inputs. The independent checkpoint
reference covered 4,608 words per rank. Rank 1 had one off-reference solo
word and three different off-reference grouped words. Rank 0 matched
the reference. Despite the rank-1 query discrepancy, selected indices,
attention output and the input to the QSA output projection were exact
on both ranks. The reduced projection output differed on both ranks.
This supports tracing the local output projection before reduction as a
separate source, using the earlier reader test as a method. The current
wave's actual projection operands still need authentication. The
endpoint passed restored streaming and the lease was free.

- [Block 15 QSA and carry trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block15.json)
- [Block 15 raw QKV certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block15-qkv-certificate.json)
- [Earlier rank-local output replay](../../benchmarks/results/20261208-ie-026/qwen4-verifier-heldout-qsa15-reader-o-causal.json)

The rank-local Block 15 output trace reproduced the preceding QSA trace
and all frozen scores. Before reduction, stock grouped output differed
at coordinates 166 and 622 on rank 0 and coordinate 88 on rank 1.
The projection input matched within each rank. The reconstructed AMD
checkpoint shards matched the loaded weights, and the independent
reference certified all 2,048 words per rank. Stock solo was exact on
both ranks. The unequal local values precede the unequal reduced output,
which matches the output seen by the model. This is a separate projection
difference from the raw QKV discrepancy. A guarded next replay can
replace the three certified grouped values before reduction, while
preserving all other rows and verifying the unchanged solo result.

- [Block 15 rank-local output trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block15-out.json)
- [Block 15 local output checkpoint certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block15-out-certificate.json)

The live output replay changed only the three certified grouped values
before reduction. Both solo shards remained byte-identical. Effective
local outputs, reduced QSA outputs, and the Block 15 output and carried
state matched across placements. Block 16's measured output also
matched. Block 17 was the first remaining unequal block output at
position 49. The earlier rank-1 raw Q difference remained observable
with matching selected indices and local output-projection inputs.
All 16 peer logit rows and both stock brackets reproduced. The 16
focal raw-logit rows still differed. Restored streaming and lease release
passed.

[Block 15 local output intervention](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block15-causal.json)

The Block 17 trace reproduced all four interventions and the exact frozen
focal and peer score records. At position 49, the Block 16 measured
block output and injection agree, while the carried residual already
differs on both ranks. Block 17 therefore reaches its packed GDN
projection and its post-recurrent output projection with unequal inputs.
The capture authenticated both loaded checkpoint shards for each
operation. The arithmetic comparison was gated on identical operands
and did not attribute a new local projection error. This makes the
Block 16 residual producer the next discriminator. The earlier Block 17
same-input reader case remains useful as a method but does not explain
this placement. The endpoint passed restored streaming and the lease
was free.

- [Block 17 carry and operation trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block17-trace.json)
- [Packed QKVZ operand comparison](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block17-qkvz-certificate.json)
- [Post-recurrent output operand comparison](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block17-out-certificate.json)

Block 16's residual producer was traced under the original four
interventions and exact prior score and Block 17 controls. Packed QKVZ,
convolution, recurrence and normalized projection input matched across
placements. Before reduction, the rank-0 output projection differed at
coordinates 762 and 1291 with byte-identical inputs. Rank 1 matched.
Checkpoint replay certified all 2,048 output words per rank. Rank 0 also
shared an off-reference value at coordinate 1687 in both placements.
The two grouped-only errors survive reduction into the Block 16
residual, while the measured MLP input and output remain equal. A
bounded intervention should change only 762 and 1291 and preserve the
shared value. The first capture attempt missed Block 16 because the
observer site-name change lacked the associated layer guard. The
corrected guard and improved coverage error reporting admit the
successful repeat. Both attempts restored the experimental endpoint.
The accepted repeat passed streaming and released the lease.

- [Block 16 residual producer trace](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block16-trace.json)
- [Block 16 QKVZ checkpoint certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block16-qkvz-certificate.json)
- [Block 16 output projection checkpoint certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block16-out-certificate.json)

The Block 16 intervention replaced only grouped rank-0 coordinates 762
and 1291. It preserved the shared discrepancy at coordinate 1687, all
other local words, and both peer/stock brackets. Effective Block 16
projection, reduced attention output, and residual matched across
placements. That restored the previously unequal inputs to both Block 17
projections. With matched inputs, independent Block 17 replay isolated
one rank-1 grouped QKVZ word (2484) and one rank-1 grouped local output
word (743). Rank 0 was exact. The measured Block 17 recurrence,
normalized output and reduced attention result still matched. The first
unequal measured block output moved to Block 19. All 16 peer logits
remained exact and all 16 focal logits still differed. The experimental
endpoint passed restored streaming and the lease was free.

- [Block 16 output intervention](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block16-causal.json)
- [Block 17 packed projection with identical inputs](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block17-after-block16-qkvz-certificate.json)
- [Block 17 output projection with identical inputs](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block17-after-block16-out-certificate.json)

### A12 held-out peer replay, Block 19

With the five prior interventions and frozen controls reproduced, Block 19
is the first unequal block exit. Its selector, main query, attention output
before projection, and projection input agreed on both ranks. The independent
checkpoint certificate covers 4,608 QKV and 2,048 output words per rank.
The raw QKV differed at three K/V coordinates across the ranks. Rank 1's
local output projection differed only at coordinate 793, where solo matched
the reference. Coordinate 469 was off reference in both modes and must
remain unchanged in a one-word causal test. Rank 0's local output matched
the independent reference throughout. The experimental endpoint restarted
and passed a streaming smoke test. The offline certificate reused the
original captures with a 160 KiB byte cap for Block 19's larger multi-frame
bundle and retained the private-file and operand identity gates.

The live one-word intervention changed only grouped rank 1 coordinate 793
and preserved shared coordinate 469. Both rank-local effective outputs,
the reduced output, and the block exits through Block 21 matched. Block 22
is the first unequal exit on both ranks. Sixteen peer logits and the stock
bracket stayed exact. The focal raw logits still differed at positions
48–63. The experimental endpoint passed streaming after restoration and
the exclusive lease was reacquired and released. See
[a12-heldout-peer-grouped-block19-causal.json](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block19-causal.json).

Block 22 observer staging required two harness corrections. Run
`ie026-a12-head-peer-block22.yiHhBPHq` failed warmup because inserting a
new branch split the existing Block 19 after-PLE observer from its local
import. Run `ie026-a12-head-peer-block22.VwE2ztuY` reached replay, then
the row guard rejected the duplicate Block 22 attention-input tap.
Both failures are preserved in ai-deploy scratch. Commits `17b0e595`
and `707696ce` preserve the original branch and reuse the existing tap.
These failures provide no Block 22 numerical attribution.

The verified Block 22 trace shows the unequal residual **entering** Block 22
on both ranks. Block 19 outgoing carry and Block 20/21 returned block outputs
are exact, but the Block 21 outgoing residual is already unequal despite exact
carried injection. Block 22 GDN differences therefore do not establish an
independent local defect on this witness. The next discriminator observes
Block 20/21 carry and the existing Block 21 HyperConnection stages together.
The frozen peer and focal logit controls reproduced and the endpoint passed
restored streaming. See
[a12-heldout-peer-grouped-block22-trace.json](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block22-trace.json).

The paired Block 20/21 trace reproduced the Block 22 frontier. Rank 0 first
differs locally at Block 20 GDN QKV, but its reduced attention, residual and
returned block output agree. Block 21 begins with matching attention input.
Rank 0 differs in projected QKV and Z, and its reduced attention feeds
unequal MLP HyperConnection inputs and outgoing residual on both ranks.
The next replay captures both blocks' raw QKVZ and local output projections
in the same session so direct checkpoint references can separate upstream
propagation from independent output-rounding drift.

Independent checkpoint projection references classify these as two instances
of batch-dependent rank-0 QKVZ drift. Block 20 differs by one V word (4009),
with the shared off-reference coordinate 985 unchanged. Its normalized input
to the output projection and both stock outputs match across placements.
Block 21 differs at five grouped-only Q/K/V/Z words (18, 1048, 2252, 3617,
5952), with shared off-reference coordinate 1226 unchanged. Both Block 21
rank-0 output projections match the exact reference for their respective
normalized inputs, and the references differ by the same six words as
stock. This explains the output delta through operand propagation and makes
the five grouped-only QKVZ words the isolated causal test. Rank 1 is exact
for both checkpoint QKVZ projections. Frozen raw-logit controls, restored
streaming and lease release all passed.

The live Block 21 substitution changed exactly the five certified grouped-only
QKVZ words and retained the shared rank-0 coordinate 1226. Frozen solo,
stock bracket and all sixteen peer logit rows passed. Reduced Block 21
attention, its residual carry, and the input to Block 22 now match on both
ranks. Block 22 still has a local GDN difference before its attention
reduction. Its returned output agrees but its residual differs; the first
unequal returned output moved to Block 24. Focal raw-logit parity remains
open. Streaming was restored and the lease released. See
[a12-heldout-peer-grouped-gdn21-causal.json](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-gdn21-causal.json).

Block 22 matched capture separates two independent projection mechanisms.
With identical QKVZ inputs, rank 0 differs at two grouped-only Q words
(677 and 926) and one solo-only V word (4077). Rank 1 differs at one
grouped-only V word (3246). Direct checkpoint rounding and frozen solo
therefore disagree at 4077. An exact stock-solo causal substitution must
preserve that distinction and leave the solo arm intact. It carries no
canonical-accuracy claim for 4077. The output projection also has an
independent placement discrepancy. Rank 0's two distinct normalized
operands round to the same full exact output, but grouped stock differs
at 1945. Rank 1's normalized operands match and grouped stock differs
at 466. Preserve both reference contracts and distinguish a QKVZ
intervention from an output intervention. Frozen raw-logit controls,
endpoint streaming and lease release passed.

The authenticated stock-solo QKVZ-only intervention changed three grouped
rank-0 words and one grouped rank-1 word. It made the measured GDN
convolution, recurrence, and normalized projection operands exact across
placements. The newly matched output projection still differs at rank 0
coordinates 1263 and 1758 and rank 1 coordinate 466. Both solo projections
match their independently rounded checkpoint references. The previous
rank-0 coordinate 1945 belongs to the earlier, unequal-input comparison.
The QKVZ-only run showed divergence in the Block 22 returned output where
the earlier run showed matching returned output but unequal residual.
An equal downstream hash in the earlier run did not prove local correctness.
Frozen peer controls and restored streaming passed. See
[a12-heldout-peer-grouped-gdn22-causal.json](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-gdn22-causal.json)
and the [matched output certificate](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block22-post-qkvz-out-certificate.json).

With the Block 22 QKVZ-only intervention still active, changing only the
three independently certified grouped output words restored exact reduced
attention, returned output, and residual/injection carry. The stock, solo,
and sixteen peer logit controls reproduced. The first unequal returned
block output is again Block 24, but this time the Block 22 outgoing residual
also matches. Focal raw-logit parity is still open. Restored streaming and
lease release passed. See
[a12-heldout-peer-grouped-gdn22-out-causal.json](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-gdn22-out-causal.json).

The paired Blocks 23/24 trace shows both Block 23 local QSA output
projections differ, while its reduced attention, returned output, and
outgoing carry match. Block 24 receives matching attention input. Its
rank-0 GDN Z is the first measured local difference that can feed the
unequal normalized operand, and both rank-local output projections differ.
The next capture tests these three projection sites in one session against
the pinned checkpoint, preserving the distinction between a masked local
difference and one that propagates to the residual. Frozen peer and stock
controls, restored streaming and lease release passed. See
[a12-heldout-peer-grouped-block23-24-trace.json](../../benchmarks/results/20261208-ie-026/a12-heldout-peer-grouped-block23-24-trace.json).

Checkpoint certification found identical Block 23 output inputs and three
grouped-only local output words (rank 0 coordinate 908; rank 1 coordinates
948 and 1598). The reduced result and outgoing carry were exact. Block 24
rank 0 has one grouped-only Z coordinate (5456) with identical packed
projection input. At the output projection, rank 0 has 161 stock
differences while the two operand-matched exact references differ at 160
coordinates. Solo and grouped each deviate from their own references at
one coordinate. Rank 1 has identical normalized inputs but two
grouped-only output coordinates (236 and 1234). The next replay changes
only Z coordinate 5456, then re-certifies the local output projections
against the resulting operands. The capture preserved frozen peer and
stock controls and restored endpoint streaming and lease ownership.

Correcting only grouped rank-0 Z coordinate 5456 made Block 24 normalized
operands, reduced attention, returned output and carry exact. The post-Z
certificate shows the rank-0 outputs now agree and share the same
off-reference coordinate 692. Rank 1 still differs locally at 236 and 1234
with identical inputs, but the reduction masks both differences. The
first unequal returned output moved seven blocks to Block 31 on both
ranks. Earlier cases showed that matching returned outputs can conceal
unequal carry, so the next replay observes all residual and injection
boundaries from Block 25 through 31 in one run. Frozen stock and all
sixteen peer logit rows passed, and the endpoint streamed after
restoration. The lease was released.

The tail carry sweep found exact residual and injection at every exit
from Block 25 through Block 30. Block 31 is the first unequal returned
output and first unequal residual; its injection still matches. This
rules out inherited drift in the measured incoming carry on this replay.
Frozen stock, focal and peer logit controls reproduced, and endpoint
streaming and lease release passed. The next patched observer collects
Block 31 QSA QKV and local output in the same guarded run as the selector
and decoder boundaries. The former Block 31 research used a different
witness and does not supply live operands for this test.

Block 31 operand capture `ie026-a12-head-peer-qsa31-operands.xM3Huz01`
was rejected by the coverage guard because `layer31.before_ple` is only
emitted on the optional PLE path. No numerical attribution was accepted
from that run. Commit `88fc52c7` keeps the live attention-input and
projection requirements and leaves the frozen Block 30 carry as the
upstream control. The corrected capture uses a fresh guarded lease after
restoration.

The corrected Block 31 capture reproduced the frozen controls. The selected
indices agree while main query differs on both ranks. Identical projection
inputs yield one rank-0 grouped-only Q discrepancy at 3666 and one rank-1
solo-only Q discrepancy at 1627. The rank-0 attention result and output
operand differ, while rank 1 has an identical output operand and two local
output differences (solo-only 268, grouped-only 1119). The rank-0 output
references for its two operands differ by 755 words, while stock differs
by 754 and the grouped arm differs from its own exact reference at 1302.
The next causal replay reproduces frozen stock solo at the two Q
coordinates and re-certifies the resulting output inputs while retaining
the exact-rounding reference separately. This is a diagnosis, with no
change to canonical acceptance. Streaming restoration and lease release
passed.

The two-coordinate stock-solo Q substitution closed the Block 31 reduced
projection and carry. All 40 returned decoder block hashes, final
multistream output, final sampled hidden row, and both vocabulary inputs
now match at the traced position 49. The first observed propagating
difference is the rank-local vocabulary output on both ranks. The remaining
Block 31 stock output deviations cancel in the reduction on this witness.
The raw focal logit differences at positions 48–63 remain, so this
establishes decoder parity at the traced position only. The next replay
captures the frozen local vocabulary operands for independent exact
rounding and rank assembly. It does not extend the claim to untraced rows.
Restored streaming and lease release passed.

At position 49 both authenticated vocabulary shards reconstruct the exact
frozen raw-logit fingerprints for solo and grouped. Independent checkpoint
rounding certified 124,160 words per rank. The placements differ at 38
rank-0 and 48 rank-1 coordinates. In the full vocabulary, solo differs
from correctly rounded BF16 at 82 words and grouped at 62. The maximum
stock-placement logit delta is 0.03125, and the observed top-20 order is
unchanged on this row. These counts are per-witness evidence. The top score
is tied, and the measured ordering is not a general guarantee for ties
or other prompts. The subsequent stock-solo causality test is distinct
from canonical exact rounding and targets only the fitted position-49 row.

The sealed stock-solo vocabulary intervention changed 38 grouped words
on rank 0 and 48 on rank 1. The assembled pre-sampling logits became
bitwise equal at position 49. All other focal scores, all sixteen peer
scores, the solo arm, and the stock bracket retained their exact hashes.
Endpoint streaming and lease release passed. The result closes the fitted
position only. The next trace records both decoder and vocabulary
boundaries for every scored position in one replay, including final
prefill at 48 and the later native verification waves, to distinguish
upstream decoder drift from isolated head drift across the full window.

The full-window sweep authenticated all 16 focal score positions in both
native placements. Positions 48 and 49 have exact decoder and vocabulary
inputs. Position 48 still differs at the head, and the fitted head replay
closes 49. For the other rows the first measured unequal returned block
is Block 8 at position 50, Block 2 at 51–52, and Block 0 at 53–63 on both
ranks. Thus vocabulary-only replay is insufficient for the remaining
verification rows. The next panel reuses detailed GDN boundaries in
Blocks 0, 2 and 8 during the same guarded run to distinguish projection,
recurrent and output drift. The GPU run completed cleanly and restored
streaming. Offline grading had to read the native geometry from the
authenticated score JSONL, because the summarized solo result omits it.
No GPU retry was needed to grade the original sweep.

The detailed score-window pass preserved all frozen hashes. Positions
51–52 enter Block 2 attention with matching inputs but show unequal
convolution or reduced attention outputs. Position 50 enters Block 8
attention with unequal inputs despite earlier matching returned blocks,
so Block 8's local differences do not establish the source. Position 53
already enters Block 0 attention with an unequal input on both ranks.
Positions 54–56 have matching Block 0 QKVZ and B/A rows but unequal
post-convolution values. Positions 57–63 have matching measured Block 0
projection and convolution rows but unequal recurrent output. The next
guarded pass observes the authentic Triton entry state at each scored
verification wave for Blocks 0 and 2. It compares the actual consumed
convolution window and recurrent slot, not physical slot numbers across
independent placements.

The native-entry sweep authenticated the focal Triton reads in Blocks 0 and
2 at wave starts 49, 53, 57, and 61 on both ranks. Accepted widths and
convolution history offsets matched in every arm. Block 0's convolution
window matched in all four waves and its recurrent state matched at 49
and 53, then differed at 57 and 61. Block 2's convolution and recurrent
inputs matched at 49 and differed beginning at 53. Thus the Block 0
difference at 53 starts before GDN despite matching entry state, while
the later Block 0 waves already read different recurrent states. Block 2
differs inside the first wave despite matching entry state. This identifies
where history contributes to the measured failures without attributing a
state-write bug. Frozen scores and endpoint streaming were preserved.
The immediate next trace tests the Block 0 attention HyperConnection
normalization, packed down projection, activation, and up projection
around position 53 on the same scored window.

The Block 0 attention HyperConnection sweep kept the frozen per-position
decoder, vocabulary, and native state evidence. Positions 52 and 53 differ
first at the packed down projection on both ranks after identical mix and
normalized inputs. The difference propagates through low-rank activation
and up projection in both rows. The mixed attention input differs at 53;
it remains exact at 52. The same HyperConnection boundaries are exact
at neighboring row 54 and the remaining observed decode positions.
The next capture pairs fitted rows 52/53 with unchanged row 54 for an
independent checkpoint reference, recording both packed down and up
operands in one lease. Restored streaming and peer score guards passed.

The checkpoint reference reproduced the one-word packed down discrepancy
on both ranks: low-rank coordinate 151 at position 52, and 85 at 53.
Position 54 is exact in the packed down projection. At 53 the entire
up projection is exact for both of its respective inputs, and the 92
stock differences are the 92 exact-reference differences. At 52 there
are three placement differences and a local off-reference word per arm;
at 54 both placements agree but each differs from exact rounding at
two shared words. The screened FP32-exponent certificate rejected these
operands. The existing finite-BF16 interval certificate with exact integer
fallback certified them offline from the original capture with no GPU
rerun. The next intervention changes only coordinate 85 at position 53
and compares complete scores and GDN state on entry to later waves.

Replacing only packed low-rank coordinate 85 at grouped position 53 made
the measured Block 0 convolution and recurrent entry states exact on
both ranks at waves 57 and 61. Block 2's states still differ at 53, 57
and 61. Most later rows now first differ at Block 1's returned output;
53, 58 and 60 still differ at Block 0's return. No additional focal row
attained full raw-logit parity. This demonstrates propagation from the
fitted HyperConnection discrepancy into later Block 0 states on this
witness while leaving independent causes open. The offline grader
reconciled the certificate with its operand-capture run and retained
the preceding passive sweep as a distinct control. Stock, solo and all
16 peers passed, and the experimental endpoint streamed after restoration.
The next grouped panel traces early carry and Block 1 PLE jointly.

The early carry and PLE panel reproduced the verified post-HC0 score
window. Position 50 first differs in outgoing carry at Block 7, before
its first unequal returned output at Block 8. Positions 51 and 52 first
diverge in returned output and carry at Block 2. At Block 1, PLE embeddings
match across all scored decode rows. Packed K/V differs on multiple rows
despite matching incoming residual, including position 54 where gating
and convolution inputs also diverge. Position 53 already has unequal
pre-PLE input despite matching returned Block 0 residual/injection, and
positions 58/60 carry unequal Block 0 residual. Packed K/V drift is
therefore an additional local mechanism, with inherited drift still
present on other rows. The next replay captures native packed K/V
operands for all 15 decode rows and the independent final-prefill
vocabulary row in one lease. Restored streaming and frozen peer scores
passed.

Independent checkpoint comparisons certified 153,600 packed PLE words
per rank across the 15 decode positions. Each position had identical
Engram embeddings in both placements. Packed projection words differ
in 13 rows, with positions 50 and 53 exact. The same result reproduced
when exporting authenticated stock-solo rows for a causal replay. The
final-prefill vocabulary comparison separately reconstructed all 248,320
raw logits at position 48 and found 49 stock placement differences at
equal vocabulary inputs. Maximum absolute logit delta was 0.03125 and the
observed top-20 order agreed. The guarded replay targets only the PLE
K/V result, uses stock solo on grouped positions 50–63, and retains
position 49 and both placements at the final-prefill row as controls.
This preserves the distinction between fitted stock behavior and direct
checkpoint rounding.

The guarded PLE replay restored the measured effective K/V at all 12
affected intervention positions on both ranks. Six positions also
recovered the measured gated and convolution inputs. All focal logit
fingerprints and measured GDN entry states were identical to the prior
operand-capture run. Position 49 remained the only exact raw-logit
row, and every first unequal returned block stayed at the same position.
The stock bracket, all 16 peer rows and restored inference streaming
passed. This local PLE difference is insufficient to explain the
remaining score-window failure.

The follow-up score-window trace isolated position 50 independently of
the vocabulary projection and PLE. Both ranks matched at Block 7's
entry, QSA packed projection, attention result before output gating
and gated output-projection input. The first unequal observed result was
the QSA output projection. The inherited Block 8 attention-input
difference remained. The tap is after the tensor-parallel reduction, so
the trace leaves the rank-local GEMM and the reduction to be separated
with pre-reduction operands. The same trace observed inherited
differences already at Block 7 entry on the later rows. All focal
logit fingerprints and all 16 frozen peer rows passed. The experimental
endpoint streamed after restoration and the lease was reacquirable.

A second replay placed taps before and after the existing rank-local
hook, ahead of tensor-parallel reduction. Position 50 differed at the
stock local GEMM output on both ranks despite equal projection-input
fingerprints. The hook output was identical to its stock input on both
ranks in both placements. Frozen focal logits and all 16 peer rows
passed. The experimental endpoint streamed after restoration, and the
lease was reacquirable. A checkpoint reference is still needed to
measure the word differences and determine how each placement rounds.

The pinned checkpoint certified all 2,048 BF16 output words on each
rank for position 50's identical projection inputs. Solo matched on
both ranks. Grouped differed at coordinate 1485 on rank 0 and at 810
and 860 on rank 1. Adding the captured rank outputs in FP32 and
rounding back to BF16 exactly reproduced the live reduction for each
placement. This confirms a rank-local grouped rounding difference and
supplies a causal reference for three certified coordinates.

The three-word grouped substitution reproduced the exact solo QSA
projection and Block 8 attention input at position 50. All measured
block exits through Block 13 matched on both ranks. The next unequal
returned block was 14, and the full logits still differed. The solo
no-op, stock bracket and all 16 peer rows passed. The endpoint
streamed after restoration and the lease was reacquirable. This
isolates the local cause of the Block 7 carry difference. An independent
mechanism or a later geometry-sensitive operation still affects the
same position.

The passive GDN sweep preserved every raw-logit fingerprint and all
16 peer scores from the QSA7 causal panel. At Block 14, position 49
had different packed QKV on both ranks despite identical attention
inputs. Its observed convolution and recurrence outputs were exact.
At position 50, Block 14 convolution differed on both ranks despite
matching focal QKV on rank 0, and rank 1 already differed at focal
QKV. This makes an earlier within-wave convolution input a testable
hypothesis on rank 0. At Block 2, positions 51 and 52 entered attention
with identical inputs. Position 51 had unequal QKV on both ranks.
Position 52 had unequal convolution on both ranks despite matching
focal QKV on rank 1. The earlier QKV and state history must be separated
before attributing a convolution-kernel defect. Several GDN blocks also
showed rank-local differences at equal attention inputs that did not
propagate to the block exit. Streaming restoration and lease release passed.

Block 14 entered the first verification wave at position 49 with
byte-identical convolution history and recurrent state on both
ranks. Both states differed at the following wave starts (53, 57,
61), while accepted width and history offsets remained matched.
Block 2 showed the same wave-level pattern. This rules out carried
entry-state mismatch as an explanation for the first-wave difference
in either block. It leaves current or earlier within-wave projection
operands and geometry-sensitive convolution arithmetic as distinct
possibilities. Determine the contribution of each by replaying
the entire first-wave convolution packet with matched entry history.
The complete frozen family panel, endpoint streaming and lease release
passed.

The first-wave convolution packets matched the live QKV, output and
entry-history fingerprints and the checkpoint weight on both ranks of
Blocks 2 and 14. The shift-and-write reference reproduced the complete
written state for both placements. Retained CPU output models differed
from roughly half of native BF16 output words, including in the equal
input controls. The high-precision comparison predicted a one-word
difference from history alone at Block 2 position 52 rank 1 and from
the current row alone at Block 14 position 50 rank 1. These are
arithmetic leads. An authenticated native factorial is needed for
causal attribution, particularly on rank 0 where the CPU comparison
did not reproduce the observed one-word deltas. The frozen family
panel, streaming restoration and lease check passed.

The pinned native convolution replay reproduced each original output
and full state write using bounded scratch slots with the captured
strides. Holding operands fixed yielded zero output-word differences
between four-row and eight-row geometry in all tested cases. The
one-word focal delta followed the current QKV row at Block 2 rank 0
and Block 14 rank 1, and earlier QKV rows at Block 2 rank 1 and
Block 14 rank 0. These are matched native counts, with peer outputs
and peer writes preserved. They isolate upstream operand drift for
these witnesses and leave independent packed-projection certification
and integrated effects open. The original endpoint streamed after
restoration and the lease was free.

The checkpoint comparison certified 196,608 packed QKVZ words across
both placements, both ranks and both layers. All first-wave Block 2
inputs matched. Their differing stock QKV words had a single exact
reference, and either stock placement could be the one that missed
it. Block 14 positions 49 and 50 also had identical inputs and one
exact reference. At position 49 on rank 1, both stock placements
missed the reference at one or more QKV words. Positions 51 and 52 at
Block 14 already had different incoming operands and produced
different exact reference values. Do not substitute those outputs
across histories. The joint causal check should apply independently
certified QKV words in both arms at matched positions, then measure
what survives at the convolution, recurrent state and raw logits.
The frozen score panel, original endpoint streaming and lease release
passed.

The joint certified QKV replay closed the measured convolution
differences for Block 2 at position 52 and Block 14 at position 50.
At position 50 the first unequal returned block moved from 14 to
17, and at position 52 it moved from 2 to 3. At position 51 the
Block 2 normalized input matched, with a rank-1 local output
difference and a reduced difference on both ranks. Position 49
stayed exact and remained the only exact score in the full window.
The integrated experiment changed both focal arms after the frozen
prefix, as intended. The grader now applies the existing prefix
check to both arms only in this explicitly certified experiment.
Original position-49 controls, certified coordinates, unchanged Z,
stock brackets, all 16 peer scores, endpoint restoration and lease
release passed.

The combined frontier trace and checkpoint comparison separate three
remaining mechanisms. At position 51, Block 2 rank 1 rounded one
grouped output word differently despite matching normalized inputs.
At position 50, Block 17 rank 0 likewise had one grouped-only output
rounding difference. Block 17 rank 1 already differed at packed QKV
and inherited 113 output differences in the independent reference.
At position 52, Block 3 first differed inside QSA attention, before
the output projection. Both stock projections there matched the
checkpoint reference for their own inputs. All native reductions
matched the rounded sums of their captured rank outputs. The passive
trace reproduced every focal and peer score. Endpoint streaming and
lease release passed.

At Block 3, position 52, both ranks read the same ordered selector
and exact query. The only selected logical position with differing
FP8 K/V bytes was 51. Rank 0 differed in 14 key bytes and 20 value
bytes, and rank 1 differed in 12 key bytes and 14 value bytes. This
is the immediately preceding position with an independently
certified Block 2 rank-local output difference. A direct producer
intervention can now test whether restoring Block 2 at position 51
restores those cache bytes and the subsequent attention result.
The selected-cache evidence by itself does not prove writer causality.
The passive cache capture held all focal and peer scores. Endpoint
streaming and lease release were verified.

The producer-only correction of grouped rank 1 at Block 2, position
51 restored the selected FP8 K/V bytes and the native Block 3
attention output at position 52 on both ranks, without writing a
cache row from the diagnostic. Position 51 now first diverges at
Block 15. Position 52 still diverges at Block 3 after attention:
identical output-projection inputs exposed one grouped rank-0
rounding difference at coordinate 958. The independent checkpoint
and rank-sum comparison verified this new projection result. The
frozen solo arm, grouped prefix, all 16 peer scores, streaming
restoration and lease release passed.

The two-output causal replay preserved the recovered cache and QSA
attention at position 52. Correcting the certified Block 3 local output
word moved the first unequal returned block from 3 to 5. Block 5
rank 0 already has a rank-local output difference at equal measured
normalized input. At position 50, correcting the certified Block 17
rank-0 output word left the Block 17 exit unequal because rank 1's
QKV and convolution path remain divergent. Position 51 stayed exact
through Block 14 and first diverged at Block 15. Only position 49 has
exact full logits in the 16-score window. Both correction receipts,
the stock bracket, the full solo arm, the grouped prefix, all 16 peer
scores, original streaming and lease release passed.

The next batched checkpoint comparison identified three independent
first-wave targets. Block 5 rank 0 at position 52 has equal normalized
inputs. Both stock placements miss exact rounding at coordinate 1079,
and grouped also misses coordinate 729. A stock-solo substitution
would leave the shared 1079 error intact. Block 17 rank 1 has exact
inputs at positions 49 and 50. Its grouped QKV misses the exact
reference at coordinate 2484 on the earlier row and coordinates 1726
and 3007 on the focal row. These differences reach the observed
convolution input. At Block 15, position 51, rank 0 has two grouped
output-only errors at matched input. Rank 1 already differs at raw
QKV and the main query despite matching attention input; the selected
indices match. The 349 output differences on that rank are also
present in the independent references for their respective inputs.
The full passive score window and all 16 peer scores matched the
prior replay. Streaming restoration and lease release passed.

The joint residual replay aligned Block 17's QKV, convolution and
returned block at position 50. The first unequal returned block moved
to 18. At position 52 the Block 5 reduced attention matched after
both-arm exact output correction, while its MLP result and returned
block still differed. At position 51 Block 15 retained the rank-1
QKV/query difference after the rank-0 local output correction.
Position 49 remained exact. Its legacy Block 17 packed taps sit after
the new substitution, so the grader now requires the independently
certified effective QKV there and retains the original checks for
all other taps and position-49 logits. Frozen prefixes, stock
brackets, all 16 peer scores, endpoint streaming and lease release
passed.

The combined trace confirmed the Block 5 result at position 52:
the measured incoming carry, attention result, HyperConnection
residual and injection on both sides of MLP mixing, and the MLP
input all matched. The MLP output differed on both ranks.
At Block 15 position 51 the pinned checkpoint certifies a
grouped-only QKV word at coordinate 3250 on rank 1, with identical
input and exact solo. Rank 0's QKV is placement-invariant here but
both placements miss the reference at coordinate 4527. At Block 18
position 50 both output projections match their independent
references. The 17 differing rank-0 outputs already follow from
unequal normalized operands, and the trace first differs at GDN
QKV on that rank. All captured focal hashes and peer scores
matched the prior corrected panel. Streaming and lease checks passed.

The first Block 5 MoE trace stopped because the selected route did not
execute the modular top-k observation points. Both workers reported
missing ID and weight taps. The original endpoint was restored. The
repeat measures the router inputs and routed/shared outputs common to
both paths. It leaves internal expert selection unobserved until the
active kernel exposes it through a verified diagnostic.

The combined packed corrections closed the measured Blocks 18 and 15
exits on their respective witnesses. Position 50 first differed at
Block 20 and position 51 at Block 17. At position 52, shared expert
gate-up is the first unequal measured tensor on rank 1. Down input
and output differ downstream; the separate expert gate and the
rank-0 shared path match. The trace therefore identifies a
certifiable shared-expert projection boundary. It does not establish
a kernel-level explanation or generalize to all positions.
Position 49 remains the sole exact full-logit row. Both packed
receipts, 16 peer scores, frozen prefixes, streaming and lease
release passed.
