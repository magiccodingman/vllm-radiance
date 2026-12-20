# Qwen4 DFlash2 correction inventory

[IE-026-A08](https://docs.google.com/document/d/1jNb5fVtuH7TWfnObpo2Nfe1DY-pZ7kyV6FRyudceINE/edit)
tests whether existing corrections transfer to AMD Quark MXFP4 on two
R9700s with FP8 device KV, FP8 DFlash2 width three, and disk Engram.
The stock control uses image
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`
from `1be1a03efc75c52f53691730d32c1d0f0b8fc30f`.
See the [A07 receipt](../../benchmarks/results/20261208-ie-026/qwen4-amd-dflash3-a07-reassessment.json)
for the image, reference runs and exact launch identities.

| Mechanism | Status in the stock control | Transfer limit |
| --- | --- | --- |
| AMD GDN invariant QKVZ and trace-safe BF16 persistent matmul | Installed and enabled at AMD decoder layers 0 and 1. The startup fix retains the same fixed BF16 tiles. | The later GDN projection family and current DFlash2 verifier arithmetic are separate. See [GDN projection evidence](../known-issues/GDN-PROJECTION-STOCK-001.md). |
| MHM corrected unsigned L1 certificate, GDN QKVZ and main QKV prefill | Installed, inactive. The installed module digest is `15a07b9c11777381db5ed0a917202dfa91dde7d1896f8fc16c3d9963517bd7d8`. No request manifest is configured. | TP2 requires sealed weights on both ranks, a marked exclusive unpadded prefill beginning at position zero, at most 512 rows, and eager or qualified PIECEWISE metadata. The opt-in FULL bypass admits one unpadded stock decode row. Marked width-three grouped verification rejects four rows. [Unsigned sealed replay](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-sealed-serving.json). |
| Canonical QSA Q/K and live graph metadata | Installed, inactive. The QSA module digest is `7cb4107fcd4eaceaa316a0f2ccc1e829904394a7c7fe59e2762ccaa7cf7b802b`. The owner, bundle and live metadata flags are unset. | The existing canonical bundle binds an authenticated PIECEWISE prefill owner on its pinned base. New profiles require matching sealed operands and verified cache producers. The metadata boundary is independently opt-in. [Known QSA graph issue](../known-issues/QSA-PIECEWISE-WIDTH-001.md). |
| HyperConnection down/up and mix | Independent exact and causal witnesses retained. The scoped one-word diagnostic is not integrated into this serving profile. | The authenticated [owned-row replay](../../benchmarks/results/20261208-ie-026/qwen4-hc-owned-exact-serving-witness.json) covers one PIECEWISE decode witness at 20 physical rows. Contract and cost need validation on actual grouped DFlash2 descriptors. |
| Existing invariant router and shared-expert linears | Installed, inactive. `RADIANCE_QWEN4_INVARIANT_KV` is unset in the stock launch. It selects an invariant BF16/FP32 router matrix and invariant BF16 shared down projection and expert gate. | These dtype and layout checks do not authenticate a grouped verification owner or establish equivalence to the independently exact shared-down replay. No exact A08 width-three admission record supports enabling this flag for qualification. |
| Shared-down and routed experts | Stock native Quark W4A16 installed and selected. Exact shared-down diagnostic variants are retained outside the serving route. | [Shared-down causal evidence](../../benchmarks/results/20261207-ie-025/shared-down-tp2-serving-causal.json) is independent of grouped route IDs, peer placement and collective ownership. Packed W4A16/W4A4 references do not qualify automatic activation changes. |
| GDN convolution, recurrence and state restore | Stock Triton GDN configured. Proposed exact interventions remain diagnostic outside this profile. | [GDN family trace](../../benchmarks/results/20261208-ie-026/packaged-gdn-full-producer-span.json) follows producer drift into GDN. Test logical history and state separately before moving an older architecture's repair. |
| FP8 device cache, Engram and cache precision | Device FP8 and disk io_uring Engram configured. Host and NVMe KV offload are outside the profile. | DFlash2 and direct eager selected different hybrid block sizes in A07. Admission of a certified producer, a grouped consumer and same-arithmetic cache restoration each need evidence. [Cached stock marker receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-cached-marker.json). |
| MHM prepared arithmetic P01–P23 | Pinned and preserved. The packaged certificate uses the authenticated staged route for admitted projections. Other prepared routes are research, diagnostic or deferred according to their individually measured contracts. | See [technology transfer](MHM005_TRANSFER.md) and [preserved corpus](MHM_RESEARCH_PRESERVATION.md). Compact memory, sparse repair, span-specialized M1, wider exact fallback and quantized oracles do not constitute grouped verifier admission. |

The launch uses stock arithmetic even though the optional certificate
and QSA code are present. Keep the archive, the same-image direct
reference and any corrected arm as separate artifacts. The archive
documents historical behavior. The independent reference determines
exactness for a declared operation. Neither implies the other.

The current admission guard blocks a simple corrected-versus-stock
width-three serving toggle. Activating the prefill marker and dropping
it at the first grouped verifier iteration would change the supported
contract. The smallest integration to assess is explicit producer and
consumer ownership for the real grouped scheduler geometry, with
independent projection evidence and validation of prior state and cache
lineage. Keep unsupported groups fail-closed while that work is open.

## Target-only qualification of the installed prefill correction

The [paired stock and certified prefill receipt](../../benchmarks/results/20261208-ie-026/qwen4-amd-a08-corrected-prefill.json)
used the same repaired TP2 image and the historical short prompt panel.
The stock and independently checked arms each emitted 24 projection
receipts per rank. All 48 corrected projection checks passed. Stock
matched 6 of 12 historical responses, while corrected matched 3 of 12.
The corrected arm also matched the same-image stock arm on 3 of 12.
The changes first appeared at token indices 0 for short C#, 1 for
original C#, and 12 for compact JSON. Independent projection
exactness and agreement with the historical response are distinct.
This evidence excludes the two proven prefill corrections alone as
a way to recover historical output parity on this panel. Grouped
DFlash2 admission and overall task quality remain unqualified.

## Functional and bounded serving screen

The [functional and BetterBench receipt](../../benchmarks/results/20261208-ie-026/qwen4-amd-a08-bounded-quality.json)
records successful chat, reasoning and tool smoke, 40/40 streaming and
non-streaming open-object cases, and a sampled tool failure at 29/30.
Attempt 11 selected `assert` where the fixture required `click`.

The full BetterBench run was stopped because its single-stream stage
could not fit the guarded window. The reduced screen completed with
four repetitions per category and 12 requests per concurrency level.
Weighted decode was 85.3 TPS and weighted median TTFT was 130 ms.
At submitted concurrency 1/2/4/8, aggregate output throughput was
83.0/102.2/106.2/110.4 TPS, with 12/12 completions in each wave.
Median TTFT increased from 126 ms at C1 to 17.94 s at C8.
This is an unqualified performance screen without a semantic task score.

The original experimental endpoint was restored, passed health and
streaming inference, and released the lease.

### Marked requests with stock MTP verification

The [marked stock MTP bracket](../../benchmarks/results/20261208-ie-026/qwen4-marked-stock-mtp.json)
used the pinned packaged TP2 image with a source-mounted admission
candidate and `RADIANCE_CERTIFIED_PREFILL_ALLOW_STOCK_SPEC_VERIFY=1`.
One marked stock-prefill request matched both surrounding unmarked
requests across tokens, text, finish reason and logprobs. Each request
issued 14 drafts, proposed 42 tokens and accepted 18. The four marked
projection receipts covered the two stock prefill sites on both ranks.

The opt-in bypass applies to a single request's contiguous, unpadded
eager verifier packet with attributable scheduler drafts. Other shapes
still follow the existing admission rules. The result covers stock
verification and one greedy MTP-3 prompt. It leaves certified verifier
arithmetic, DFlash2, peer packets, cache-producer parity and packaged
build qualification open. The original experimental endpoint passed
restoration and the lease was released.

The [certified-prefill MTP bracket](../../benchmarks/results/20261208-ie-026/qwen4-marked-certified-mtp.json)
then certified both projection sites on both ranks for each marked
58-token prompt. The two marked responses matched each other exactly,
and both surrounding unmarked responses matched the earlier stock
baseline. All four requests retained 14 drafts, 42 proposals and 18
acceptances. The certified-prefill response digest differed from stock.
The receipt stores a combined wire digest and therefore does not identify
which response field changed. This establishes repeatable composition of
the two certified prefill projections and stock MTP verification for the
measured request. It does not establish stock-wire parity. The image used
the same source-mounted admission candidate, with the final packaged
rebuild still open. Restoration and lease release passed.

The [DFlash2 width-three bracket](../../benchmarks/results/20261208-ie-026/qwen4-marked-certified-dflash.json)
used the same single-request eager TP2 profile and the pinned FP8 drafter.
Both marked certified-prefill requests repeated exactly. Both unmarked
stock requests also repeated exactly. Across the marked and stock arms,
token IDs, text and finish reason matched while returned logprobs
differed. Both arms issued 13 drafts and proposed 39 tokens. The stock
arm accepted 20 and the certified-prefill arm accepted 19. This
demonstrates repeatable certified prefill with stock DFlash2 verification
on this fixture, with a measured score and acceptance difference.
The source-mounted test does not qualify certified verifier arithmetic
or a rebuilt package. Experimental endpoint restoration and lease
release passed.

The [offline package rebuild](../../benchmarks/results/20261208-ie-026/qwen4-packaged-verifier-build.json)
installed the exact admission source and confirmed default-off behavior
with a CPU-only import. The [packaged DFlash2 repeat](../../benchmarks/results/20261208-ie-026/qwen4-packaged-verifier-dflash.json)
reproduced every response hash, per-field comparison and speculation
counter from the source-mounted DFlash2 test. It ran without runtime source
mounts. This closes package reproduction for that single eager TP2
fixture. The stock and certified prefill arms still differ in logprobs
and by one accepted proposal. The original experimental endpoint returned
to service and the lease was released.

The [packaged two-task DFlash2 panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-verifier-dflash-panel.json)
ran greedy and fixed-seed temperature-0.6 cases without source mounts.
Every stock and certified repeat matched its own arm across response
fields and draft counters. The original C# greedy bracket reproduced
exactly. Across stock and certified prefill, logprobs differed in
all four cases. Greedy transaction retry also changed token IDs and
text. Its accepted proposals rose from 14 of 51 to 18 of 39. This
did not preserve stock tokens and is not an end-to-end speed measure.
Results support fixture-scoped repeatability while rejecting strict
stock parity across the expanded panel. Restoration and lease
release passed.

### Packaged target-only transaction-retry control

The guarded TP2 run `ie026-qwen4-packaged-target-split.y0Q1W36s` reused
the panel image `sha256:2fd0341485992afb4c6adfdde3f99f842da669a4490882863d73cc3d5564df0b`
and removed the speculative configuration. The 32-token greedy transaction-retry
case again split between stock and certified prefill. Both arms repeated
exactly, draft counters stayed zero throughout, and the marked requests
dispatched both certified projections on both ranks. Within each arm, token IDs,
text and finish reason matched the DFlash2 panel, while logprob hashes differed.
The greedy sequence split therefore does not require DFlash2 for this witness.
It does not identify which prefill projection is necessary or establish
quality equivalence. Preserve both contracts and keep the candidate opt-in.

[Target-only receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-only-transaction-retry.json)

### Packaged single-projection controls

Guarded run `ie026-qwen4-projection-probe.QXQNH8C2` used image
`sha256:fb6af2f468d038c2b3548d57e8cd8725e92a935c2dc4d4b2e8ceb95c7245aba9`
built offline at `1d02d54010` over the previous pinned QSA image.
Each arm preserved the frozen stock wire, repeated exactly, issued zero drafts,
and recorded one certified and one stock projection on both TP ranks. Main QKV
alone and GDN QKVZ alone each changed greedy token IDs, text and logprobs from
stock. Their token IDs differed from one another and from the both-certified
control. All arms reached the same length finish reason. For this fixture
either projection is sufficient to change the greedy continuation. The evidence
does not distinguish numerical fidelity or task quality among the four paths.

[Main QKV receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-probe-main-qkv.json) ·
[GDN QKVZ receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-probe-gdn-qkvz.json)

### Matched objective-answer panel

Run `ie026-qwen4-spec-answer.BFXTNodp` paired eager target-only and
FP8 DFlash2 width-three on the same experimental image
`sha256:fb6af2f468d038c2b3548d57e8cd8725e92a935c2dc4d4b2e8ceb95c7245aba9`.
All 16 responses matched their target-only counterpart across token IDs,
text, logprobs and finish reason. Both controls recorded 32 authenticated
projection receipts per rank. Stock had 4/8 exact answers and certified
prefill had 6/8 in either mode. The C# null-coalescing case accounts for
the difference. Both arms missed the checked-conversion case on both
repetitions. DFlash2 accepted 6/12 stock and 10/18 certified proposals.
These four short questions test narrowly scoped answer quality, alongside the
separate transaction-retry counterexample. They do not qualify general
coding quality, longer generations or concurrent execution.

[Target-only receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-answer-matched-target.json) ·
[DFlash2 receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-answer-matched-dflash.json)

### Unmarked stock verifier with an active peer

The [packaged peer bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-peer-wire.json)
reused the matched-answer image with two active sequences allowed. The
scheduler recorded 24 pure decode iterations with two requests and eight
generation rows, one mixed prefill/decode iteration and one two-request
prefill. Both solo brackets were exactly repeatable with the same draft
counters. Compared with solo, paired execution changed returned
logprobs in all four comparisons and token IDs/text in three. Both paired
waves proposed 78 tokens, with 39 and 38 accepted, versus 90 proposed and
34 accepted in each solo bracket. The two submission orderings do not
establish actual worker slot order.

This establishes concurrent stock divergence on the packaged DFlash2
profile. A matched target-only peer bracket with the same effective KV
and scheduler geometry is the next discriminator. Ownership and state
receipts are required before attributing the difference to verification
or expanding marked admission.

The [target-only peer bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-peer-wire.json)
removed the DFlash2 configuration and kept the image, workload and explicit
cache settings. It issued zero draft counters and recorded 60 pure two-request
decode iterations and two mixed prefill/decode iterations. Solo wires repeated
exactly. Paired logprobs differed in all four comparisons and greedy token IDs
differed once, for transaction retry. Both solo outputs retained their DFlash2
token IDs with different logprobs. Paired numerical drift therefore occurs even
without a verifier. The 1/4 versus 3/4 token split cannot be attributed solely to
the verifier: startup reported 424,991 versus 333,921 GPU KV tokens and
3.82% versus 1.49% Mamba page padding, despite equal configured block size and
reported cache LCM. Neither run identifies actual peer slot order.

### Effective cache geometry audit

The two startup logs and installed source from image `fb6af2f468d0`
resolve what the common LCM concealed.

| Profile | Actual cache-group token block sizes | Scheduler LCM | Reported GPU capacity |
| --- | --- | ---: | ---: |
| Target only | 131072, 131072, 131072, 131072, 4, 2176 | 2228224 | 424991 |
| DFlash2 width three | 131072, 131072, 131072, 131072, 8, 2176, 2176 | 2228224 | 333921 |

The installed `vllm/v1/core/kv_cache_utils.py`
(`ffac984988ac0d2d250d4536c01bf4344c193130ad702ff2c0f34fde4907a88d`)
takes the LCM of all group block sizes. Here 4 and 8 both divide 131072,
and the duplicate 2176 cannot change the LCM. The capacity report derives
from the actual pool configuration and maximum model length.
The hybrid sizing path in `vllm/platforms/interface.py`
(`779498ab318c33701625990b45d4a251cda223d366e0d135fb840d5ca58939fb`)
can include draft attention sizing and computes Mamba padding from the
largest declared recurrent spec. The logs do not identify which specific
layer or state tensor produced the padding difference. The configured
block size and an equal capacity obtained by adjusting the byte budget
cannot establish equal group geometry.

For causal replay, hold DFlash2 mode and the installed cache layout fixed.
Capture the same logical prefix and focal state on the two executions
before replaying one verifier row alone and under the observed peer
geometry. Compare host row ownership, actual cache/state indices and
carried bytes before comparing verifier logits. This separates the
numerical comparison from the cross-profile allocator difference. Keep
the target-only peer bracket as an independent negative control.

### Synchronous verifier capture fails fidelity

The [observer bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-peer-observer-stop.json)
on the same DFlash2 image captured 21 packets per rank, including six
two-owner width-three packets. Rank semantics and cache-slot vectors
matched. Four solo/paired logical position and input-packet fingerprints
overlapped. The two observer-off brackets matched exactly. Observer-on
changed logprobs in both requests and greedy tokens in one request of
the first paired wave. The other paired wave and both solo waves
retained the same response fields. Reject the synchronous capture as
a causal witness for the changed paired wave. The captured addresses
establish dispatch observability, with no proof of carried state byte
equality. Reuse deferred on-device snapshots and drain them after
the wave before attempting a state-byte causal replay.

The [deferred observer successor](../../benchmarks/results/20261208-ie-026/qwen4-packaged-deferred-peer-observer.json)
replaced synchronous row reads with a fixed 4,608-byte device arena per rank.
All responses and draft counters matched across observer-off, observer-on,
and observer-off again. Both ranks agreed on 22 packet records,
including six concurrent width-three/width-three packets for seven
cache groups. Four request-local position and input-packet fingerprints
matched between solo and paired execution. Packet output files were
written after the final measured wave, during the separate drain request.
This qualifies the deferred packet observer for this profile and supplies
matched input coordinates for a bounded state-byte capture. It leaves
recurrent and KV contents, ownership at the actual kernel read, and
state restoration unverified.

The deferred packets overlap at zero-based positions 49–52, 58–61,
61–64 and 65–68. The 49–52 packet appeared in worker slot zero solo and
slot one paired. Use that relocation and the 58–61 slot-zero control
first. The pinned runner logged Triton GDN speculative dispatch. Its
installed convolution kernel uses state index column zero and starts the
initial history at accepted-token count minus one. The two installed
Triton recurrent variants instead select the state index column at
accepted-token count minus one. The reusable `gdn_verifier_entry`
check encodes that distinction and rejects null slots, invalid offsets,
and an initial convolution window extending beyond the retained history.
A complete post-update convolution comparison must also include the
rolling history written by the kernel. State captured by allocator slot
alone cannot establish which history a request consumed.

The [focal GDN state bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-gdn-focal-entry.json)
kept the 32 MiB arena guard by gathering one owner at host-computed
position 49. The earlier all-owner attempt exceeded the guard before
allocation. Four layer-0 entries were captured per rank. For one mixed
packet and two solo controls, positions 49–52, input fingerprints and
accepted offset agreed. The focal owner moved from slot zero to slot
one. The consumed initial convolution window and recurrent slot bytes
matched on both ranks for all four comparisons.

The observer-on first paired wave changed both token sequences and draft
counts from the two identical observer-off waves. The on counts matched
the earlier packet-only run, so the available evidence does not distinguish
a capture-induced timing change from another admissible ordering. The
state comparison is valid within the observed wave only. It cannot
explain the frozen unobserved pair. Require a deterministic observed
admission/ordering bracket before using these layer-level bytes to
attribute a serving difference.

The [fixed-admission bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-fixed-peer-gdn-entry.json)
admitted both requests together in a declared order. All six paired
prefills appeared as two requests and 107 context tokens. Observer-off,
observer-on, and observer-off repeated exactly across wires and draft
counts. Both paired orderings accepted 38 of 78 drafts. The prior
positions 49–52 retained the same geometry but the full packet inputs
differed between solo and paired, so the assessor rejected them as a
matched-input state comparison. Positions 58–61 matched on both ranks
with the focal request in worker slot zero solo and in both slots across
the paired orders. That packet is the next focal state control.

The [positions 58–61 bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-fixed-gdn58-entry.json)
reproduced the fixed-admission wires and draft counters exactly with
capture off/on/off and six two-request prefills. Two solo controls
matched both paired slot placements. The initial convolution window
and recurrent bytes matched in every rank-local comparison, eight
in total. This clears the layer-0 GDN entry state for the first
C# packet under stock eager DFlash2. It does not establish matching
GDN inputs or outputs, later-layer state, or cache restoration.
The C# greedy tokens matched but its scores changed. Transaction
retry tokens changed in both paired orders, and its first verifier
input packet already differed. Compare that request's prompt-end
scores before issuing any drafts to distinguish a producer difference
from a divergence within speculative execution.

The [one-token prompt-end control](../../benchmarks/results/20261208-ie-026/qwen4-packaged-prompt-end-peers.json)
kept DFlash2 configured and removed the packet and GDN observer mounts.
Both paired schedules logged two requests and 107 prefill tokens in
the same iteration. The four solo/paired comparisons matched the emitted
token, text, returned top-five logprobs and finish reason. All four measured
wave counter deltas were zero. This bounds the observed difference to
after the returned prompt-end scores on the one-token route. It leaves
the full vocabulary distribution, draft features, and the first actual
proposal unobserved. Compare draft input features and proposal IDs on
the original 32-token route before attributing the transaction-retry
difference to verifier arithmetic. A source of divergence can precede
verification even when the first target token and its returned scores match.

The [first-proposal bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-first-proposals.json)
preserved exact off/on/off wires and counters under fixed admission.
Both ranks agreed on 20 packets. All 26 recorded owner entries had
scheduler draft lists made of `-1` placeholders. The installed
`combine_sampled_and_draft_tokens` reads actual draft IDs from the
worker's draft-token tensor and places them at the end of each query
span. The assessor therefore compares the device rows and validates the
placeholder representation separately. In all four comparisons at
position 49, transaction retry had the same initial target token and
different actual first drafts. At position 58, both matched in all
four controls. The difference is present before the first target
verification call. That does not establish whether draft feature
production, draft execution, or selection caused it, or whether the
proposal difference is sufficient to explain the final greedy split.

The [first-draft feature bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-draft-features.json)
preserved the fixed-admission response and draft counters with capture
off/on/off. Each rank recorded eight full-prompt feature snapshots.
Every emitted first proposal bound to the same request's first device
verifier packet. For transaction retry, all five auxiliary taps and
the combined context features were byte-exact between solo and the two
paired placements in all eight rank-local comparisons. Its first
drafts still differed. For the C# control, all five taps matched while
the combined feature bytes differed and the first drafts matched.
That control demonstrates why feature inequality alone is insufficient
to explain a proposal change. The transaction-retry divergence remains
downstream of the captured combined features, among draft context-KV
construction, query inputs and execution, and candidate scoring or
selection. Capture context K/V and the query anchor first while
preserving the same observed proposal and wire fidelity.

The [first-draft query bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-first-draft-query.json)
recorded eight query receipts per rank and bound each to the same
owner's first draft feature receipt and verifier packet. The corrected
observer treated the candidate scores as a per-step transition matrix.
Response and draft counters matched exactly with capture off/on/off.
For both prompts and both peer placements, query input IDs and positions
matched, while draft model outputs, candidate IDs and transition scores
differed in all eight rank-local comparisons per prompt. The selected
proposal changed for transaction retry only. This places its divergence
at or before the draft model output, with matching prompt features and
query coordinates. Context K/V projection, cache write/read and
within-model arithmetic remain distinct unobserved mechanisms.

The [pre-insert context K/V bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-draft-context-kv.json)
preserved all response fields and draft counters with capture off/on/off.
Each context receipt matched the first query's owner, slot and complete
logical prompt positions. For transaction retry, K and V matched on all
five draft layers in every solo/paired comparison across both ranks and
placements. First-query model outputs and the selected proposal still
differed. The C# control had different pre-insert K and V on all five
layers but retained its proposal. This clears context projection for the
transaction-retry witness. The device cache contents, cache read addressing,
and arithmetic inside the first query forward still require separate checks.

The [stored FP8 context bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-draft-cache-readback.json)
preserved exact off/on/off responses and draft counters. For all 16
owners across both ranks, the first Triton draft query's block table
resolved the same physical slots that its context writer supplied.
For transaction retry, the stored K/V bytes and visible lengths matched
on all five layers in all eight solo/paired comparisons, while model
output and selected drafts still differed. The C# control had the same
visible lengths and different stored bytes with unchanged selected
drafts. The transaction-retry cache contents and address mapping agree
for the observed prompt context. This leaves arithmetic in the first
draft query, including attention with otherwise matched prompt K/V,
and query-generated K/V to localize. These checks do not cover cache
restoration or arbitrary prefix reuse.

The [decoder layer-output bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-draft-layer-boundaries.json)
retained exact observer-off/on/off responses and counters. The earliest
measured difference for either prompt was the first draft decoder layer's
output, at absolute layer 40. The detailed stage filter expected layer
zero and did not activate. The assessor records this as a layer-output
comparison, and the staging filters now target layer 40 for this pinned
model. No operation within the layer is identified by this run.

The [detailed layer-40 bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-draft-layer40.json)
retained exact observer-off/on/off responses and draft counters. For
transaction retry at 49 prompt tokens, the first measured difference in
all eight rank-local controls was the output of attention-convolution
preparation. The embedding matched, while both the prepared hidden
states and returned post-convolution coefficients differed. That scope
contains input RMSNorm, the FP8 coefficient projection, and convolution
application. Compare the intermediate normalized input and full
coefficient projection before any routing change. The 58-token C#
control matched through the Q, K and V passed to Triton attention and
first differed in its attention output, with an unchanged proposal.
These are two distinct observed boundaries on the same model.

The [coefficient projection bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-draft-coefficients.json)
preserved exact capture-off/on/off responses and draft counts. For
transaction retry, input RMSNorm output matched byte-for-byte, and
the full FP8 coefficient projection output differed in all eight
rank-local comparisons. The C# control still first differed at the
Triton attention output. The installed ROCm per-tensor scaled-MM
wrapper (`9465a0af777a946f9a0a4897dfb076469b7a85ba5af6d1ff70618e9280629ad3`)
selects `wvSplitKQ` at up to four physical rows under its remaining
shape and bias guards, with `torch._scaled_mm` as the fallback.
The source branch is a test lead. Capture physical M, quantized
activations, activation/weight scales, and dispatch to distinguish
batch-dependent quantization from arithmetic or reduction ordering.

The [actual scaled-MM dispatch bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-coefficient-dispatch.json)
preserved observer-off/on/off responses and counters. The solo coefficient
call used four physical rows and `wvSplitKQ`. The paired call used eight
and `torch._scaled_mm`. Both ranks retained the same local weight and
weight-scale binding across their comparisons. The 49-token request
had equal normalized BF16 inputs but a changed dynamic per-tensor
activation scale (0.00844029058 solo, 0.01081194170 paired) and different
FP8 activation bytes in all eight comparisons. The 58-token control
kept scale 0.01081194170, identical quantized bytes and identical
coefficient output across those same dispatches before its separate
attention divergence. The transaction-retry difference starts before
scaled MM. Batch-wide scaling can legitimately change a row's FP8
representation when a peer has a larger magnitude. A matched operand
replay should independently vary the scale and the kernel while
preserving stock anchors. This bracket does not quantify each effect
on the generated proposal or choose a production quantization contract.

The [fixed four-row coefficient replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-coefficient-replay.json)
passed the exact observer-off/on/off wires and counters. Each stock
coefficient output matched the corresponding isolated replay. On both
solo and paired operands, `wvSplitKQ` and `torch._scaled_mm` matched
each other byte-for-byte at four rows. On transaction retry, the
solo/paired coefficient difference persisted under either fixed kernel
in all eight comparisons. The C# controls matched in all cells. This
isolates the coefficient difference to the FP8 representation and
scale for this witness. It does not establish that substituting that
one operation is sufficient to recover the first proposal or long
serving wire. A subsequent intervention should hold the stock
convolution and selector fixed and substitute only the authenticated
focal coefficient rows.

The [coefficient substitution bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-coefficient-substitution.json)
replaced exactly four transaction-retry coefficient rows with their
same-wave solo values at the first draft query. The normalized inputs
matched byte-for-byte, all four rank/placement substitution receipts
matched the sealed solo coefficient output, and the peer's coefficient
rows were unchanged. The transaction retry's first proposal recovered
the solo draft IDs in all eight comparisons, versus zero in the stock
control. The draft model output still differed. All 32-token response
fields and draft counters remained exactly equal to the stock
off/on/off brackets. The substitution is therefore sufficient for
first proposal token parity on this witness. It is insufficient for
draft score parity or serving parity with solo. Observe the matched
first verifier packet's target logits, rejection inputs and accepted
rows before considering any broader repair.

The [matched first target-verifier bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-matched-verifier-logits.json)
kept the coefficient substitution and passed exact off/on/off full
response and draft-counter comparisons. All eight rank-local focal
comparisons had identical four input IDs at positions 49–52. Target
hidden states and raw target logits differed in all eight. The stock
sampler returned three tokens with one rejected row solo and one
token with three rejected rows paired. The emitted IDs differed.
One rank-zero first-row top-two margin was 0.125 solo and 0.0 paired.
This greedy route exposed no cached draft logits to the rejection
sampler. The target-side numerical difference therefore exists
before sampling despite matched draft IDs. Existing layer-0 GDN state
equality was measured on the separate 58-token control or outside
the exact response fidelity bracket for this request. Bind the next
target-state comparison to these exact position-49 packets.

The [joined target GDN and verifier bracket](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-verifier-gdn.json)
linked each state receipt to the same position-49 device packet,
request slot and sampler event. All eight matched comparisons
retained exact layer-zero initial convolution history and recurrent
bytes, despite different raw target logits and the same three-versus-one
sampled-token split. The response and draft-counter fidelity bracket
passed. This rules out a difference in the measured initial state of
target layer zero for this failure. It leaves that layer's projection
and recurrent arithmetic, all other layer states, and cache
restoration open. Trace the earliest target-layer boundary on these
same fixed inputs before choosing any numerical intervention.

The [target layer-zero trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-zero.json)
matched all four focal rows at each of nine boundaries on both ranks
in all eight solo/paired comparisons. The boundaries span decoder input,
PLE, the attention HyperConnection mix, GDN output, the MLP
HyperConnection mix and residual, and MLP output. The full response and
draft counter bracket remained exact, and raw target logits still
differed across placements. Layer zero therefore passes this witness at
the measured boundaries. The next useful check is a compact sweep of
later decoder layer exits on the same verifier packet, followed by
detailed taps at the first differing exit.

The first staging attempt omitted the existing `packet-prepare` marker.
The packet observer refused to run without its preallocated arena, and
the request returned HTTP 500. The trace above comes from a fresh run
with that marker restored and all original packet and fidelity gates
retained.

The [40-layer target sweep](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-sweep.json)
traced the delayed HyperConnection tuple at every decoder exit, with 129
boundaries per comparison including the nine earlier layer-zero taps.
Layers zero and one were exact throughout. All eight comparisons first
differed at layer two in the third focal residual row, corresponding to
position 51. Full response and draft-counter controls remained exact.
The first differing exit identifies where to instrument next. It does
not identify the operation within layer two that introduced the delta
or establish that this delta alone caused the sampled token flip.

The [detailed layer-two trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-two.json)
found position 51 byte-identical at the input, prior delayed combine
tuple, and layer-two attention HyperConnection residual, block input
and injection. The layer-two GDN attention return was the first
difference at this resolution, on both ranks in all eight comparisons.
The ensuing MLP input, residual and result differed only on that row.
Full response and draft-counter controls remained exact. The earlier
matched entry-state result was measured at layer zero. Check layer
two's own carried convolution and recurrent state and trace its
projection, recurrence, gated norm and output projection before
selecting a repair.

The [layer-two GDN trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-two.json)
found exact initial convolution history and recurrent state across
all eight comparisons. Packed QKV differed at position 51 on rank 0
and at 50–51 on rank 1. Only rank 1 retained any difference after
convolution and recurrence, at position 52. Gating inputs and all
four final gated-normalization rows matched on both ranks. The output
projection then returned a different position-51 row on both ranks.
The full response and draft-counter bracket passed. This identifies
two distinct differences in the measured path. The QKV differences
disappeared at the measured normalized boundary, while the position-51
mismatch appeared after that exact boundary. Compare rank-local output
projection contributions and the tensor-parallel reduction before
attributing the second difference to either. Qualify both projection
families separately before attempting a combined repair.

The [pre/post collective trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-out-tp.json)
localized the output difference to the rank-1 local row-parallel
projection. On all four comparisons per rank, gated-normalization rows
matched and rank 0's four local contributions matched. Rank 1 differed
locally at positions 49, 51 and 52. Only position 51 differed after
the collective, on both ranks. The earliest output-projection mismatch
therefore already existed before reduction. This is related to the
[historical Flash-Next projection issue](../known-issues/GDN-PROJECTION-STOCK-001.md).
The trace does not identify the selected GEMM kernel or establish that
the historical single-row reference preserves the current solo M4
result. Keep the observed solo M4 result and canonical single-row
output separate when testing causality and independent numerical fidelity.

The [same-wave solo replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-out-substitution.json)
substituted only rank 1's four focal rows before the stock reduction,
guarded by byte-equal projection inputs. The archived stock local
projection and normalized operands repeated exactly. Peer rows and
the two observer-off controls were byte-identical. The intervention
equalized the reduced projection and every measured downstream
layer-two site on all eight comparisons. It changed raw target logits
in both paired packets on both ranks relative to the archived stock
trace. Solo versus paired logits still differed. The three-versus-one
acceptance split, accepted IDs relative to stock, and complete response
and counter bracket persisted. The layer-two projection is causal for
the layer-two mismatch and contributes to the final logits, but this
one intervention is insufficient for verifier parity. Sweep later
target exits with this guarded replay carried forward to expose the
next independent boundary. Keep the stock M4 replay as a diagnostic
oracle for this witness.

The [carry-forward 40-layer sweep](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-carry-sweep.json)
kept the guarded rank-1 solo projection replay and reproduced the
archived stock local projection before substitution. All three exit
tensors matched through layer two. The first remaining differences
appeared at layer three, in the residual and block output at positions
49 and 52, on both ranks in every comparison. The layer-three
injection remained exact. By layer four, all four residual and block
rows differed. Response and draft counters remained exact across
the bracket. Layer three is the checkpoint's first full-attention
layer. The next discriminator is its attention HyperConnection,
rank-local QSA projections, selector and output stages on the exact
post-replay operands.

The [carried layer-three QSA trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-carry-qsa.json)
reused the earlier QSA boundary probe with the matched verifier
observer. The layer-three attention HyperConnection and QSA inputs
matched on both ranks. The packed main QKV projection first differed
on rank 0, on all four rows. The rank-0 prepared main query and raw
attention output differed only at positions 49 and 52. The selector's
returned index sequence matched on every row, and rank 1's QKV, query,
attention output and output-projection input matched. The reduced
attention result differed on both ranks at positions 49 and 52. The
archived stock layer-two projection and the full wire controls were
reproduced. As in the earlier cache-producer witness, the QKV boundary
is actionable even with an exact selector. Test an exact-input
rank-0 focal QKV replay before concluding that this projection explains
the full attention-output difference or downstream verifier behavior.

The [combined GDN and QSA replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-qsa-substitution.json)
kept the layer-two intervention and substituted rank 0's same-wave
solo QSA QKV output before QSA prepare. The focal QKV input and
unmodified output matched the archived QSA-only observation, and
the peer rows matched before and after substitution. The two off
waves reproduced the original response and counters. One later solo
packet used different physical cache allocations on both ranks.
Its logical packet and fingerprinted projection operands and stock
results still matched their archived values.

Effective QKV, selector indices, prepared query, raw attention result
and output-projection input all matched across placements. The reduced
QSA output projection still differed at positions 49 and 52.
Nonetheless, all eight matched first-verifier comparisons now yielded
the same three sampled tokens in both placements. Paired raw logits
remained different from solo. The intervention changed the paired
transaction-retry response and draft counters relative to stock,
while both solo waves and the C# peer response fields matched.
This is a one-packet causal result. It does not qualify later
generation or a checkpoint-wide serving policy. The next discriminator
is QSA output projection before and after the native reduction, with
the two verified substitutions carried forward.

The [QSA output projection replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-qsa-out-substitution.json)
kept the two previous substitutions and captured the stock projection
before and after reduction. With matched inputs, the local output
differed at all four focal positions on rank 0 and only position 49
on rank 1. Replaying each rank's solo M4 result kept peer rows and
the original off controls exact. The reduced result and all measured
layer-three outputs then matched in all eight comparisons.

Despite that additional exact boundary, the first concurrent verifier
packet sampled one token again while solo sampled three. Raw logits
remained unequal. The previous matching first sampled tokens depended
on the downstream numerical interaction, so they cannot certify
end-to-end parity. The paired transaction-retry response and counters
still differed from stock, while the solo and C# peer response fields
matched. The changed continuation moved two observer ordinals.
The assessor preserved the remaps and required equal logical packets,
token fingerprints, focal projection operands and carried replay
outputs before making the cross-run comparison.

The [bounded exit sweep with all three projection replays](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-gdn-qsa-out-sweep.json)
covered layers 0–19. The complete delayed residual/block/injection
tuple matched through layer three. Layer four's residual was the first
remaining difference, at position 52 on both ranks in all eight
comparisons. Raw logits and the three-versus-one sampled-token split
persisted. The first attempt to retain every exit alongside the
detailed probes tripped the fixed capture-arena limit. The bounded
retry preserved that limit and reproduced the original off controls.
The result localizes the next difference within the measured span.
It does not characterize later layers independently. Layer four is a
GDN layer, and the earlier cache-producer witness first showed differing
recurrent pages there. That historical observation does not establish
whether this witness starts with carried state, QKVZ or another operation.

The [layer-four stage trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-four.json)
carried all three earlier replays. Initial GDN convolution and recurrent
state and the attention input matched on both ranks. QKV differed on
both ranks, while the measured post-convolution and recurrent outputs
matched. The Z gate and gated-normalization result differed only at
position 52 on rank 0. Rank 1 had exact normalized projection inputs
but different local output contributions at positions 49, 50 and 52.
The reduced GDN output differed only at position 52. Position 49
differed again at the MLP input and result despite the equal reduced
GDN output at that position. These observations motivate separate
checks of the packed QKVZ projection, local output projection, and
the MLP HyperConnection. The first two resemble previous projection
families. Equal entry state and recurrence make a restore repair
unjustified for this witness.

The [combined layer-four GDN projection replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-four-replay.json)
preserved the verified layer-three tuple and layer-four attention
inputs. Exact-input replay of each rank's solo packed QKVZ made its
effective projection, Z and gated normalization match. Local output
projection drift persisted after that normalization matched, and a
separate replay of the solo local contribution made the reduced
attention output exact. The layer-four residual and injection then
matched in all eight comparisons. Position 49 still differed at the
MLP input and block output on both ranks, isolating an independent
post-attention discrepancy. The paired verifier still sampled one
token versus three solo, with unequal raw logits. Both off controls
and all directly observed peer projection rows matched. For the next
comparison bind the layer-four MLP HyperConnection's combine, norm,
down projection, activation and up projection to this carried replay.

The [layer-four MLP HyperConnection trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-four-hc.json)
reproduced the carried layer-four GDN replay. The incoming
residual, attention block output and injection, the combined residual,
and the normalized HyperConnection input all matched. The low-rank
down projection first differed at position 49 on both ranks across
all eight comparisons. The sibling injection slice of the packed
projection matched. The difference propagated through SiLU, the up
projection and the MLP input. The attempted up replay was ineligible
for that packet because its SiLU operands differed. Up projection
causality remains open. Both off controls and directly observed peer
rows matched. Test the exact-input low-rank down output independently
and preserve the injection slice before reconsidering the up path.

The [low-rank-only HyperConnection replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-four-hc-down-replay.json)
preserved the packed injection slice, normalized input, unmodified
down-projection fingerprint and directly observed peer rows. The
single scoped down replay made SiLU and the stock up projection exact.
The earlier up replay had no differing focal outputs left to correct.
The complete exit tuple matched through layer four. In the bounded
layers 0–11 sweep, the first remaining difference appeared at the
layer-five residual, position 51, on both ranks in all eight
comparisons. The sampled first three tokens matched again, but raw
verifier logits still differed and the paired wave changed relative
to stock. Treat the exact layer boundary and first-verifier tokens
as separate results. The repeated GDN and HyperConnection projection
signatures justify a matched operation-family panel on subsequent
layers, under the same capture cap and exact-operand guards.

The [matched projection-family panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-projection-family-5-8.json)
tested layers 5–8 together. It admitted all 24 sites per rank and
paired placement with exact four-row operands. Seven stock sites
differed in each of the four rank/placement panels. Exact-input
replay corrected all 28 observations and preserved every peer row.
Differences recurred in GDN QKVZ and local output projections and
the QSA main QKV and local output projections. All examined
HyperConnection down and up projections matched without a
numerical change. The rank-local recurrence of the same families
provides a stronger basis for a descriptor-scoped arithmetic
candidate than individual layer repairs.

The full decoder exit tuple matched through layer eight. In the
layers 0–11 sweep the next difference appeared at the layer-nine
residual, at positions 49, 50 and 52 on both ranks. The first three
sampled tokens matched, while the raw target logits remained
different. Both stock off controls passed. The panel measures
one synthetic eager verifier witness at the admitted geometries.
It supplies no graph, held-out, cost, or serving-readiness claim.

The [guarded decoder-tail family panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-projection-family-tail.json)
covered the GDN and QSA projection pairs through layer 39 and
continued the earlier layer 5–8 HyperConnection controls. It sampled
decoder exits at layers 0–4, 8, 9, 11, 19, 27 and 39. Of 344 local
site observations, 42 reproduced a stock difference with exact
inputs and matched the solo result after replay. Seventy already
matched and 232 had unequal operands, so those ran stock. Every
directly observed peer projection row and the two off controls
matched. No equivalence is claimed at unsampled layer exits.

The exit at layer nine matched. The first differing sampled exit
was layer eleven at position 52 in all three tuple components.
Both QSA projections at layer eleven already received different
operands. The earliest independent difference is therefore still
open within layers 10–11. Later sampled exits differed across all
four rows, and raw verifier logits still failed parity despite an
exact first sampled-token packet. The initial tail attempt hit
the shared capture cap. The successful retry used fewer exit
snapshots and retained the entire projection panel and cap.

The [bounded HyperConnection tail panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-projection-family-hc-tail.json)
added the paired attention and MLP HyperConnection projections in
layers 9–11. The layer-ten MLP down projection repeated the layer-four
signature at positions 49 and 52 on both ranks. Adding its
exact-input replay made the full sampled tuples at layers 10 and 11
match. No other HyperConnection site in the added panel required a
change. The first later projection with unequal operands was the
rank-one layer-13 GDN output projection. The prior layer-12 exit and
layer-13 GDN state were outside these snapshots, so the next cause
remains open.

Of 392 local observations, 68 exact-input stock differences matched
after replay, 114 already matched and 210 had unequal operands and
ran stock. All observed peer projection rows and both off controls
matched. The first three sampled tokens matched, but raw verifier
logits still differed. The first attempt hit the unchanged capture cap.
The retry dropped the distant exit snapshots and retained the
layer-10/11 discriminator and the full operation panel.

The [layer-thirteen trace](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-thirteen.json)
confirmed exact layer-12 exit tensors. The carried family replay
preserved layer-13 attention input, carried convolution and recurrent
state, effective QKV, scalar gates, post-convolution, the recurrent
output and Z. The first remaining difference was rank 1's gated
normalization at position 50, reproduced in all four rank-1
comparisons. The reduced attention result and layer-13 residual and
block output then differed on both ranks at that row. Rank 1's output
projection replay was ineligible because its normalized operand
differed. This is a separate normalization boundary from the earlier
projection arithmetic and deserves a matched checkpoint-backed replay
of the actual normalization implementation.

The first staging attempt was stopped when a rebuilt GDN observer
was found to omit the carried QKVZ projection-family hook. It produced
no accepted evidence. The corrected run required the hook and repeated
the off controls before grading. All first sampled tokens matched,
while raw target logits remained different.

The [layer-thirteen normalization reference and replay](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-thirteen-norm-replay.json)
bound the BF16 recurrent input, strided Z gate, shared BF16 norm
weight, native HIP path, sigmoid epilogue and epsilon 1e-6 to the
same position-49 verifier packet. Both solo observations matched
the CPU FP64 reference rounded to BF16 at all 8,192 focal elements
per observation. Each paired placement differed at one element
on position 50. The raw normalization stage reproduced its
archived outputs before the substitution.

The exact-input solo replay on rank 1 corrected that element
and made the attention output and complete layer-13 exit tuple
match on both ranks in all eight comparisons. Directly measured
peer rows and both stock off controls remained exact. First sampled
tokens matched while raw logits still differed. This isolates a
native gated-normalization rounding difference for this descriptor.
It does not identify the producing device instruction or qualify
the solo kernel as an independently invariant replacement for
other geometries. A candidate needs its own precision, dispatch,
graph and held-out checks.

The [packaged FP32 normalization shadow](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-thirteen-norm-native-shadow.json)
ran the existing `RMSNormGated.forward_static` on the full live
M4 and M8 operands, preserving their input and gate strides before
the FP32 conversion. Its focal BF16 output matched the independently
rounded CPU FP64 reference at all 32,768 elements across two solo and
two concurrent observations. All four solo/concurrent comparisons
were exact. The stock HIP operation repeated the same one-element
difference in each concurrent observation. Both stock control waves
and the verified replay's response and counters remained exact. The
FP32 result was observed only and never fed to the serving projection.
A descriptor-scoped apply comparison, graph validation, held-out
inputs and measured cost remain required before qualification.

The [descriptor-scoped FP32 apply](../../benchmarks/results/20261208-ie-026/qwen4-packaged-target-layer-thirteen-norm-native-apply.json)
used the packaged FP32 result directly for the admitted layer-13
rank-1 focal rows. It did not read the saved solo result for that
normalization. It matched the rounded FP64 reference and the
previously verified solo-replay output, preserved peer rows, and
reproduced the complete layer-13 exit tensors, responses and draft
counters from the verified replay bracket. Both stock off controls
also matched. The first three sampled tokens matched across solo
and paired placement while raw verifier logits still differed.
This is an eager-path causal result on the declared BF16 sigmoid
descriptor. It is not a graph qualification, held-out quality
result, or runtime cost measurement.

The [isolated graph and cost panel](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-native-graph.json)
reused full M4 and M8 tensors from the synthetic layer-13 verifier.
The direct stock operator reproduced the complete captured native
outputs before measurement. The FP32 implementation matched the
rounded FP64 reference on all elements, including the M8 peer rows
held out from the focal comparison. Captured graph replay matched
eager execution and preserved the result under row reversal and
restoration. The M8 stock graph retained the same single FP64
rounding discrepancy seen in eager.

Isolated graph median time was 8.73–8.89 µs for stock and
34.42–34.49 µs for packaged FP32. Eager medians were
30.04–30.25 and 39.56–39.68 µs, respectively. These are repeated
operation timings on one ai-deploy R9700 with no model loaded in
the timing container. ROCm reported a profiling queue fallback.
The first standalone attempt exited on missing vLLM process config.
The successful retry reused the private fixture and directly called
the registered stock operator, with exact live-output reproduction
as its admission gate. Keep packaged FP32 as an arithmetic reference
and bounded experimental fallback. A cheaper fused implementation
needs its own independent precision and graph qualification.

The [single-kernel FP32 candidate](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-fused-graph.json)
used one fixed 128-element Triton program per head with FP32
reduction/epilogue and contraction disabled. It retained exact
eager/graph agreement and passed graph row reversal and restoration.
It matched every held-out M8 peer element. It still differed from
the rounded FP64 focal reference by one element in each M4 and M8
case. This run does not establish whether both misses came from the
same arithmetic step. Keep the candidate experimental and examine
the mismatching element's FP32 intermediates and BF16 rounding margin.

Matched graph medians were 4.92–4.95 µs for fused FP32,
8.89–9.63 µs for stock and 34.43–34.51 µs for packaged FP32.
Eager medians were 13.53–13.55, 29.69–30.37 and 39.48–39.52 µs,
respectively. The low cost does not offset a failed focal
correctness gate.

The [precision follow-up](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-precision-graph.json)
bound both fast-path misses to focal position 50, head 9 and element
78 after accounting for the paired row offset. The fused FP32
intermediate landed exactly on the BF16 midpoint. The independent
FP64 result lay about 3.37e-9 above it. A fused FP32 variant using
ROCm libdevice exponential and round-to-nearest division for the
sigmoid matched the FP64-rounded reference on all focal and held-out
peer values, including graph replay, row relocation and restoration.
This combined change does not identify which sigmoid primitive
contributed the original rounding error.

Matched graph medians were 5.37 µs at M4 and 5.39 µs at M8 for
that variant, 8.71/8.81 µs for stock and 34.41/31.66 µs for packaged
FP32. The fused FP64 comparison also passed and took 7.01/8.56 µs.
The precise sigmoid variant is the faster passing candidate on this
fixture. Its live apply, broader weight and input coverage and
serving impact remain unverified.

The [live fused precise-sigmoid apply](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-fused-apply.json)
used the same isolated-benchmark kernel as a diagnostic module on
the admitted layer-13 rank-1 focal rows. All four actual M4/M8
packets matched the CPU FP64-rounded reference and the verified
packaged FP32 apply. Their layer-13 exits, peer rows, full response
fields and draft counters matched the packaged FP32 apply bracket.
This establishes replacement equivalence for the matched eager
witness while keeping stock off controls. It does not qualify
a default, a packaged serving graph, or other model descriptors.

The [broader rounding panel](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-rounding-panel.json)
kept the authentic rank-1 normalization weight and peer rows and
added four independently seeded finite BF16 activation distributions
at M4, M8, M16, M32 and M64. An independent CPU FP64 routine rounded
directly to normal BF16 with ties to even. Across 1,015,808 comparisons
per variant, the precise-sigmoid FP32 kernel missed eight comparisons
(six distinct seeded elements because two also appear in the larger
geometry). The fused FP64 variant matched every reference element.
Both variants matched the authentic peer rows and passed eager/graph,
relocation and restoration comparisons. The first draft of the
harness left input rows reversed between variants. The retained
rerun restores and checks graph output before advancing each variant.

Retain FP32 as the narrow witness result only. Fused FP64 is the
passing candidate for this broader, width-128 sigmoid panel. The
earlier isolated timing on the authentic M4/M8 fixture was 7.01/8.56
µs for fused FP64 against paired stock 8.71/8.81 µs. No broader-panel
latency, alternative activation, BF16 subnormal, or live FP64
serving claim follows from this experiment.

The [live fused FP64 apply](../../benchmarks/results/20261208-ie-026/qwen4-layer-thirteen-norm-fp64-apply.json)
used the variant that passed the broader rounding panel. All four
admitted M4/M8 normalization frames matched the rounded FP64 reference,
the complete measured layer-13 exit tuple and the earlier packaged
FP32 apply bracket. Peer rows, both stock off controls, full response
fields and draft counters matched. The assessor required direct
evidence of the declared fused FP64 backend and matching checkpoint
weight. First sampled tokens still matched with unequal raw logits.
This validates the eager descriptor-scoped substitute for the known
normalization witness. Broader serving, serving graphs and final
verifier parity remain open.

The [installed FP64 normalization receipt](../../benchmarks/results/20261208-ie-026/qwen4-gdn-norm-fp64-installed.json)
exercises `vllm.radiance_gdn_norm_fp64` directly from the opt-in
numerical-backend Dockerfile. It was built from the pinned
`c5e8ef7c9626` base on ai-deploy. The installed source digest
matched the checkout, and the primitive rejected CPU inputs.
On physical R9700 `0000:06:00.0`, the installed function matched
all 1,015,808 direct CPU BF16 rounding comparisons and passed
eager/graph, peer, relocation and restoration checks. The manual
gate is `qwen4-gdn-fp64-norm-experimental`. Its input is the private
synthetic verifier fixture, verified by the receipt digest.

The image installs an explicit callable without enabling it in
serving dispatch. This keeps the measured BF16 sigmoid descriptor
available for experimental gates while preserving stock behavior
for the runtime. Ordinary graph serving and broader numerical
backend qualification still require separate evidence.

The [installed-module live verifier receipt](../../benchmarks/results/20261208-ie-026/qwen4-gdn-norm-fp64-installed-live.json)
used a local derivative of the previously verified serving image.
Its only added package file was copied from the tested opt-in
numerical image and checked against the recorded installed source
digest. The verifier observer invoked that installed callable at the
admitted layer-13 site. The layer-13 tensor, scoped FP64 comparison,
peer rows, responses and draft counters matched the earlier packaged
FP32 apply bracket. Both stock off controls matched. The extended
sweep matched measured decoder exits at layers 0–4 and 8–16 on both
ranks, including the newly observed 14–16 exits. Raw verifier logits
still differed downstream.

This validates installed-path arithmetic and eager integration for
the existing witness. It leaves all default dispatch stock and does
not constitute serving-graph or full-verifier qualification.

### Post-normalization capture boundary

The full tail capture exceeded the existing 16 MiB recording arena. A retry
with sampled decoder exits through layer 23 and GDN/QSA projection coverage
through layer 24 stayed within that bound and produced both ranks' packets.
The strict assessor rejected the retry at its wire fidelity check. The two
probe-off files matched each other and the installed FP64 baseline byte for
byte. Compared with the preceding installed FP64 run, the probe-on wire file
changed only two reported logprob hashes. The token IDs, text, finish reasons
and counters stayed exact. This run cannot establish where the unobserved
tail first diverges.

- Retry scratch directory `ie026-qwen4-verifier-post-norm-bounded.geojpmEF`
- Probe-off SHA-256 `96629ef619773acd273718ceac2e5623826b206251ff75d728d4b0f21bbdc1ba`
- Predecessor probe-on SHA-256 `1306361ed725ed875925248a576077339fcc3f01aafa29912353977f0b68bf57`
- Retry probe-on SHA-256 `cbe709542542011eee89b0df3f0cea4a987604943c11a10883cf152d5527f3be`

The next discriminator is an exit-only capture with the prior projection replay
range unchanged. Compare all three wire files against the installed FP64
baseline before interpreting tail snapshots.

The exit-only replay used the prior projection range and reproduced all three
installed-FP64 baseline wire files byte for byte. All eight paired comparisons
across the two ranks matched at sampled exit 17 and first differed at sampled
exit 19 (residual). Exit 18 was unsampled. This bounds the next trace to layers
18–19 and leaves the terminal verifier divergence unresolved. The original
experimental endpoint passed restoration smoke and the lease was reacquirable.
See [the compact receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-exit-tail.json).

The guarded layer 18–19 boundary capture reproduced all three wire files
byte for byte. In all eight comparisons across both ranks, exit 17 matched.
Layer 18 attention result already differed on focal rows 2 and 3, and the
same rows differed at its MLP input and residual exit. Layer 19 therefore
received a divergent upstream state. The capture did not include the layer 18
attention input, so it does not distinguish an input difference from one
introduced inside attention. The next trace should compare that input before
selecting a projection, recurrence or normalization replay.
See [the boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-layer18-boundary.json).

The passive layer-18 GDN trace reproduced the prior wire bracket byte for
byte. The four comparisons per rank matched at the layer-18 attention input
and at the GDN A and B inputs. The first measured internal mismatch was QKV
on both ranks. Rank 0 differed on all four QKV rows and on normalized rows
2 and 3. Rank 1 differed on QKV and Z row 2, while its local recurrent and
normalized rows stayed exact. Both ranks differed on rows 2 and 3 at the
attention result. This prioritizes an identical-operand packed QKVZ replay
at layer 18 before investigating recurrence. The trace did not establish
the projection's actual kernel dispatch or a repair. It also did not
measure the rank-local output projection and its TP reduction separately.
See [the GDN stage receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-layer18-gdn.json).

A descriptor-scoped layer-18 packed QKVZ replay used the same-wave stock
solo M4 reference. The focal input was byte-identical at mixed M8 for both
ranks in both observed mixed packets. The BF16 projection was K2048/N6144
per rank. Stock differed on four focal output rows on rank 0 and one on
rank 1. Substitution matched every focal output row and preserved all peer
outputs at the projection. All eight comparisons then matched through
layer-18 normalization, attention result, MLP input, and exit residual.
The earliest remaining decoder-exit mismatch was the layer-18 MLP block,
on focal row 1 on both ranks.

Both off-control wire results remained exact. Probe-on token IDs, text and
logprob hashes changed for the affected response in two cases, with the
accepted-token count moving from 38 to 37 in both cases. The captured
focal verifier sampled IDs agreed across matched packets, but raw target
logits still diverged in all eight comparisons. This is causal evidence
for the QKVZ mismatch on the frozen witness. Kernel dispatch, a scalable
repair, and integrated correctness remain unqualified.
See [the replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-layer18-qkvz-replay.json).

The layer-18 MLP trace retained the QKVZ intervention and reproduced all
three of its wire files byte for byte. Expert input and router logits
were exact on both ranks in all eight comparisons. The shared expert
module output differed on focal row 1 on rank 1 only. The fused expert
module output differed on row 1 on both ranks, as did the decoder block
output. This rules out a mismatch in the observed router logits for
this witness. The fused module output can include shared computation
and reduction; this trace cannot credit a separate routed kernel fault.
The next discriminator is to split the shared expert into gate/up, gated
activation, down and final gate, and observe the routed output before
shared addition or TP reduction where the installed runner exposes it.
Raw verifier logits remain unequal.
See [the MLP receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-layer18-mlp.json).

The split MLP trace preserved the prior wire bracket byte for byte. The
routed tensor at the MoE runner's unpack boundary, before its explicit
shared addition or further runner reductions, matched on both ranks in
all eight comparisons. The shared expert's separate scalar gate matched.
On rank 1, focal row 1 first differed at the shared gate/up projection
output, and that mismatch propagated through the activated down input,
down output and shared result. Rank 0 matched at all measured shared
stages. The combined expert result still differed on both ranks. The next
discriminator is a matched-input stock gate/up replay with the checkpoint
weights and exact rank-1 descriptor. The trace does not establish kernel
dispatch or a production repair.
See [the split receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-layer18-mlp-split.json).

A separate shared gate/up intervention used rank-local stock M4 outputs
from the same loaded projection on each rank. With identical focal BF16
inputs (K2048, N512 per rank) at mixed M8, stock rank 1 differed on row 1
in both mixed packets. Rank 0 stock was exact. Replay matched the solo
rows and left the peer rows unchanged. The shared and combined expert
outputs now matched through both ranks' layer-18 exits. Every sampled
exit through layer 19 matched. Layer-19 attention result still differed
transiently on row 1, but its MLP input and exit matched. Both off controls
were byte-identical, and the intentional intervention changed two probe-on
logprob hashes while preserving token IDs, text and counters. Raw verifier
logits still differed in all eight comparisons. A later exit sweep can
bound the next surviving divergence while retaining these interventions.
Kernel selection and scalable serving behavior remain unqualified.
See [the shared gate/up replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-norm-layer18-shared-gate-up-replay.json).

A passive exit sweep retained the layer-18 QKVZ and shared gate/up
interventions and reproduced their wire bracket byte for byte. Both ranks
matched at exit 19 across all eight comparisons. The first later sample,
exit 24, differed on residual and block rows 1–3 and injection rows 1–2.
All four residual and block rows differed at exits 31 and 39. Raw verifier
logits still differed in every comparison, while captured sampled IDs
matched. The first surviving exit mismatch is bounded to layers 20–24;
this trace sampled no intermediate exit within that interval.
See [the tail sweep receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer18-tail.json).

A combined exit and attention trace for layers 20–24 exceeded the existing
capture scope during the probe-on wave and produced HTTP 500. It was
stopped and the endpoint restored. An exit-only retry kept the same
capture limit and matched all three preceding wire files byte for byte.
Combined with exact exit 19 under those controls, all eight comparisons
showed the first surviving divergence at layer 20 residual, on focal row
1 on both ranks. Layer 20 block and injection were exact. The mismatch
spread to residual and block rows 1–3 at layer 21. The next trace should
split layer 20 attention from the HyperConnection residual combine.
The exit-only retry does not identify which operation introduced the
difference.
See [the exit 20–23 receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer18-exit20-23.json).

The layer-20 boundary trace reproduced the exit-only run's three wire files
byte for byte. All eight matched comparisons agreed on the layer-20
post-mix attention residual, attention input, and attention injection.
The attention result was the first measured mismatch inside layer 20,
on focal row 1 on both ranks. The exit residual differed on the same
row while the MLP input, block output and exit injection matched. This
places the first measured divergence before the MLP HyperConnection
combine. The next trace should split the layer-20 attention input
projections, convolution, recurrent output, normalization, local output
projection and TP reduction to discriminate among those stages.
See [the layer-20 boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer18-layer20-boundary.json).

The layer-20 GDN trace reproduced all three wire controls byte for byte.
QKV differed in all four focal rows on rank 0 and in rows 0, 2 and 3 on
rank 1. The measured convolution, recurrent, Z and normalized outputs
nevertheless matched on both ranks, as did A and B. After normalization,
the rank-0 local output projection differed on focal row 1 while the
rank-1 local projection matched. The reduced output differed on row 1
on both ranks. These are separate measured discrepancies. The QKV
difference is not needed to explain the reappearance of a difference at
the output projection in this witness. The next discriminator is a
same-input layer-20 output projection replay, preserving the QKV
difference as a separate regression lead. No kernel or scalable repair
was established.
See [the layer-20 GDN receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer18-gdn20.json).

Layer-20 output projection replay used the stock solo M4 result on the
same loaded projection at mixed M8 (BF16 K2048/N2048 per rank). Focal inputs
were byte-identical, and rank 0 reproduced the prior stock difference on
row 1 in both mixed packets. Rank 1 stock matched. Replacement matched
solo on all focal rows with peer outputs unchanged. The reduced output,
attention result and every sampled exit through layer 20 matched in all
eight comparisons. The passive taps still saw the independent QKV
difference and the original rank-0 local projection mismatch before
substitution.

The two stock controls matched byte for byte. Probe-on token IDs, text,
logprobs and acceptance counts changed in affected cases. Raw verifier
logits remained unequal, while sampled focal IDs matched. This isolates
the cause of the layer-20 residual mismatch on the frozen witness.
A later exit sweep is needed to bound the remaining divergence.
See [the output projection replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer18-gdn20-out-replay.json).

With the layer-20 output replay carried, a wide passive sweep exceeded the
original capture scope during the probe-on wave and returned HTTP 500.
The guard restored the endpoint. A three-exit panel at layers 13, 21 and
24 used the original capture limit and matched the layer-20 replay's
three wire files byte for byte. Across all eight comparisons, the first
new surviving mismatch was the layer-21 residual and block output on
focal rows 1–3, with injection exact. Exit 24 differed on the same rows.
The layer-20 exit was exact in the preceding replay under those controls.
Raw verifier logits still differ. The next trace should isolate the first
difference inside layer 21.
See [the bounded tail receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer20-tail.json).

The layer-21 GDN trace reused the layer-20 intervention and reproduced
all three prior wire files byte for byte. In all eight comparisons the
attention input and GDN A, B and Z matched. QKV was the earliest
measured mismatch on both ranks. Convolution, recurrence, normalization,
and the reduced output differed downstream. Separately, rank 0's row 0
normalization matched while its local output projection differed. A
packed QKVZ replay is the next causal test, with the local output
projection retained as an independent discriminator if the replay leaves
that mismatch intact. Raw verifier logits still differ.
See [the layer-21 GDN receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer20-gdn21.json).

Layer-21 packed QKVZ replay compared the same loaded BF16 K2048/N6144
projection at solo M4 and mixed M8. Focal inputs matched byte for byte
in all four mixed projection receipts. Stock outputs differed on rows
0–1 on rank 0 and rows 1 and 3 on rank 1. Replay aligned the focal
outputs and preserved peer outputs. QKV, convolution, recurrence and
normalization then matched on both ranks. The untouched output
projection still differed locally on rows 0–1 on rank 0 and row 2 on
rank 1. The reduced attention result and exit residual/block still
differed on row 1, down from three rows in the
passive trace.

Both stock controls matched byte for byte. The intentional intervention
changed probe-on logprob hashes and draft counters in two cases. Token
IDs and text in those wire responses matched the predecessor. Raw
verifier logits remained unequal. This establishes two separable
projection discrepancies on the frozen witness. The next check is a
same-input output projection replay with QKVZ replay carried.
See [the layer-21 QKVZ replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer20-gdn21-qkvz-replay.json).

The layer-21 output projection replay kept QKVZ aligned. With identical
focal BF16 K2048/N2048 inputs, the stock M8 result differed from the
same loaded M4 projection on rows 0–1 on rank 0 and row 2 on rank 1 in
both mixed packets. Replay matched solo at the projection and preserved
peer rows. All eight comparisons then matched at the reduced attention
output, MLP input, exit residual and injection. Exit block row 1 still
differed on both ranks. The next trace should separate the shared and
routed MLP stages under these two interventions.

Both stock controls were byte-identical. Probe-on tokens, text,
logprobs and draft/acceptance counts changed in two affected cases.
Raw verifier logits remained unequal despite agreement in the captured
focal sampled IDs. This establishes the independent output projection
discrepancy without establishing serving parity.
See [the layer-21 output replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer20-gdn21-out-replay.json).

The split layer-21 MLP trace carried both layer-21 attention interventions
and the layer-18 shared replay. It reproduced all three wire controls
byte for byte. Expert input, router logits, routed output before
combination, and scalar shared gate matched on both ranks in all eight
comparisons. On rank 0, focal row 1 first differed at the shared gate/up
output, then at the down input, down output and shared output. Rank 1
matched every measured shared stage. The combined expert output and
decoder block differed on row 1 on both ranks. This repeats the observed
layer-18 operation-family signature on the opposite rank. A combined
matched-input gate/up replay across layers 18 and 21 can test the shared
contract without changing router or routed expert behavior.
See [the layer-21 MLP split receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer20-mlp21-split.json).

A combined shared gate/up replay verified layers 18 and 21 in the same
run. Both used the same BF16 K2048/N512 geometry at stock M4 and M8.
All focal inputs matched byte for byte, stock differed on row 1 at
layer 18 rank 1 and layer 21 rank 0 in both mixed packets, and replay
matched the solo focal outputs while preserving peer rows. With the
earlier attention interventions carried, all eight comparisons matched
through the layer-21 shared stages, combined expert output and decoder
exit. Both stock wire controls matched. Probe-on responses changed in
two cases, including tokens, logprobs and draft counters. Raw verifier
logits still differed with matched captured sampled IDs. These two
sites establish a recurring descriptor and motivate later exit sampling
and an independent scalable arithmetic comparator, without qualifying
an optimized serving implementation.
See [the two-layer replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer20-mlp21-shared-replay.json).

The initial post-layer-21 sweep hit the capture limit on rank 1 while
another rank waited in a collective. The diagnostic exited through its
restore path. The bounded retry omitted the previously verified
layer-21 MLP stage snapshots and kept all causal replays and compact
projection receipts. It reproduced all three wire files from the
layer-21 shared replay byte for byte. Exit 21 had matched in that run.
At exit 22, residual and block rows 2–3 differed on both ranks while
injection matched. By exit 24, residual and block rows 1–3 and injection
row 3 differed. Raw verifier logits remain unequal. The next
discriminator is the attention-to-MLP boundary and the GDN stages
inside layer 22, using the same bounded capture strategy.
See [the post-layer-21 receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer21-tail.json).

The layer-22 GDN trace kept all admitted replays and reproduced the
preceding wire bracket byte for byte. The first measured difference
was already present in the attention input on focal row 2 on both
ranks. This checkpoint uses linear attention at layer 22 and PLE only
at layer 2. The next causal trace should target the layer-22 attention
HyperConnection before applying a GDN substitution. Row 3 attention
input matched while rank 0 QKV differed on that row. Rank 1 local output
projection also differed on rows 0–1 after matching normalized rows.
Those are additional projection leads, with identical-row evidence
only. The current whole-focal-packet substitution guard would reject
the unequal layer-22 QKVZ input. Raw verifier logits remain unequal.
See [the layer-22 GDN receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer21-gdn22.json).

The layer-22 attention HyperConnection trace reproduced the prior GDN
trace's three wire files byte for byte. In all eight comparisons both
ranks agreed at the incoming residual, block and injection, the combined
residual, and the normalized input. Focal row 2 first differed at the
low-rank down projection, then at the up projection and GDN input.
This repeats a previously observed HyperConnection operation family
with a new layer and witness. The next test is a descriptor-scoped
down-projection replay with same-input admission. Up projection and
GDN behavior remain separate until measured with the down output
aligned. Raw verifier logits remain unequal.
See [the layer-22 HyperConnection receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer21-hc22.json).

The layer-22 down replay compared the same loaded BF16 K8192/N256
projection at solo M4 and mixed M8. Both ranks reproduced the stock
row-2 difference with all focal inputs byte-identical. Replay restored
agreement on every focal row and preserved peer rows. Every measured
up-projection and GDN input row then matched. The attention output,
MLP input, and exit residual/block still differed on row 2 on both
ranks, narrowed from rows 2–3. This leaves a separate divergence inside
GDN under an aligned input. Raw verifier logits remained unequal and
the probe-on wire changed while both stock controls matched.

The first attempt exceeded the capture limit. The retry omitted
previously verified layer-18 passive GDN snapshots, kept the causal
replays and their compact receipts, and passed within the original
limit. The next check should compare QKVZ and local output projection
under the now-aligned GDN input before choosing another intervention.
See [the down replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer21-hc22-down-replay.json).

The GDN stage trace with the layer-22 HyperConnection down replay active
reproduced all three down-replay wire files byte for byte. The full
attention input and GDN A, B and Z matched in all eight comparisons.
QKV still differed on rows 2–3 on rank 0 and row 2 on rank 1. Convolution
differed on row 2 on both ranks, and rank 1 carried that difference
through recurrence and normalization. Rank 0 normalization matched
even though its local output projection differed on row 3. Rank 1 local
projection also differed on rows 0–1 with matching normalized rows.
The reduced output and exit residual/block differed on row 2. This
establishes that QKV differences persist under an aligned layer-22
input and prioritizes the existing whole-packet QKVZ replay before a
local output projection intervention. Raw verifier logits remain unequal.
See [the aligned GDN receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer21-gdn22-aligned.json).

Layer-22 QKVZ replay used stock solo M4 outputs at mixed M8 on the
same loaded BF16 K2048/N6144 projection. All focal inputs were
byte-identical. Stock differed on rows 2–3 on rank 0 and row 2 on
rank 1 in both mixed packets. Replay matched solo while preserving
peer outputs. Layer-22 QKV, convolution, recurrence, normalization,
reduced attention, and decoder exit then matched in all eight
comparisons. The local output projection still differed on row 3 on
rank 0 and rows 0–1 on rank 1. Those particular mismatches did not
survive the measured reduction, and the output projection remained
unmodified.

Both stock controls matched byte for byte. The intentional
intervention changed the probe-on wire. Raw verifier logits still
differed while captured focal sampled IDs matched. Exit 24 was the
next differing sample. The next trace can distinguish layers 23
and 24 while retaining the local layer-22 projection discrepancies
as separate numerical assurance evidence.
See [the layer-22 QKVZ replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer21-gdn22-qkvz-replay.json).

The layer-23 boundary trace retained the layer-22 interventions and
reproduced all three wire files from the preceding replay byte for byte.
Layer 22 had matched in that replay. Here the layer-23 attention input
matched on both ranks, but rows 1 and 2 differed at attention result,
MLP input, and the exit residual and block in all eight comparisons.
Exit 24 also differed on row 3. This places the first surviving
difference at full-attention (QSA) layer 23 and calls for the existing
QSA boundary sequence, including packed QKV, selection and local/reduced
output projection. This trace does not determine the failing substage.
Raw verifier logits still differ.
See [the layer-23 boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer22-layer23-boundary.json).

The layer-23 QSA stage trace matched the prior boundary wire bracket byte
for byte. Attention inputs and the measured selector outputs matched on
both ranks in all eight comparisons. Packed QKV differed on row 3 on
rank 0 and rows 0, 1 and 3 on rank 1. The rank-1 main query, attention
result before the output gate, and projection input differed on row 1
only. The rank-0 projection input matched in full but its local output
differed on rows 0–1. Rank 1 local projection also differed on rows
2–3 with matched input rows. Rows 1–2 survived the reduction and decoder
exit. The next discriminator is a guarded packed QKV replay followed
by another local/reduced comparison to isolate independent output
projection differences. The measured selector receipt is exact for this
witness. It does not independently qualify all selector shapes or state
restoration paths. Raw verifier logits remain unequal.
See [the layer-23 QSA receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer22-qsa23.json).

The layer-23 packed QKV replay used the same loaded BF16 K2048/N4608
projection at stock M4 and M8. Identical focal inputs reproduced the
stock row-3 difference on rank 0 and rows 0, 1 and 3 on rank 1 in both
mixed packets. Replay matched the solo focal rows and preserved peer
outputs. Main query, measured selection, attention before output
gating, and the output projection input then matched in all eight
comparisons. The unmodified local output projection still differed on
rank 0 rows 0–1 and rank 1 rows 1–3, with rows 1–2 differing after
reduction and through exit 23. Both stock controls matched byte for
byte. The intervention changed the probe-on wire and raw verifier
logits remained unequal. This isolates an independent output projection
discrepancy for a same-input replay with packed QKV carried.
See [the layer-23 QKV replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer22-qsa23-qkv-replay.json).

Layer-23 QSA output replay used stock solo M4 at mixed M8 on the same
loaded BF16 K2048/N2048 projection, with packed QKV alignment carried.
All focal inputs matched. Stock local outputs differed on rows 0–1
on rank 0 and rows 1–3 on rank 1 in both mixed packets. Replay matched
all focal rows and preserved peer outputs. The reduced result, MLP
input, and every sampled exit through layer 23 then matched in all
eight comparisons. The passive taps still saw the original stock QKV
and local output discrepancies before replacement. The two stock
controls matched byte for byte. The intervention changed the probe-on
wire, and raw verifier logits still differed while captured sampled
IDs matched. The next sweep should sample beyond exit 23 under the
combined controls.
See [the layer-23 output replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer22-qsa23-out-replay.json).

With both layer-23 QSA replays active, the layer-24 GDN trace reproduced
all three predecessor wire files byte for byte. Layer-24 attention input,
A/B, convolution, recurrence, and normalization matched on both ranks.
Rank 0 still differed on QKV row 3, Z row 1, and local output row 0.
Rank 1 differed on local output rows 1–3. None of these local differences
survived the measured reduction. The attention result, MLP input and
exit 24 residual, block and injection matched across all eight
comparisons. Raw verifier logits still differed. This preserves the
layer-24 discrepancies as separate numerical evidence while moving the
next exit sweep beyond layer 24.
See [the layer-24 GDN receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer23-gdn24.json).

The next exit sweep retained the layer-23 QKV and output replays and
matched the layer-24 run's three wire files byte for byte. The preceding
run matched at exit 24. In the new run, exit 25 was the first later
sample and differed on residual and block row 2 on both ranks in all
eight comparisons, with injection exact. At exit 28, residual, block
and injection all differed on rows 1–3. Raw verifier logits still
differed. The next trace should split the layer-25 attention input,
GDN computation and residual/MLP boundary under the same replays.
See [the post-layer-24 receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer24-tail.json).

The layer-25 GDN trace reproduced all three wire files from the exit
sweep. Attention inputs, A/B, and recurrence matched on both ranks in
all eight comparisons. QKV and convolution differed on several rows.
Z differed on row 2 on both ranks, and rank 1 normalization differed on
that row. Rank 0 local output also differed on rows 2–3 despite exact
normalized inputs, and rank 1 local output differed on row 0 with
matching normalized input. Row 2 survived reduction and the decoder
exit. A packed QKVZ replay is the next causal check. It can align
QKV and Z together before an independent local output comparison.
Raw verifier logits remain unequal.
See [the layer-25 GDN receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer24-gdn25.json).

Layer-25 packed QKVZ replay used stock solo M4 as the reference for
mixed M8 on the same loaded BF16 K2048/N6144 projection. Identical
focal inputs reproduced stock differences on rows 1–3 on rank 0 and
rows 0 and 2 on rank 1 in both mixed packets. Replay matched the solo
focal outputs and preserved peer rows. QKV, Z, convolution, recurrence,
normalization, reduced attention and the layer-25 exit then matched
in all eight comparisons. The untouched local output projection
still differed on rows 2–3 on rank 0 and row 0 on rank 1, with no
measured residual difference after reduction. Both stock controls
matched byte for byte. Raw verifier logits still differ, so the next
sweep should sample exits beyond layer 25. Keep the local discrepancies
as independent qualification evidence.
See [the layer-25 QKVZ replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer24-gdn25-qkvz-replay.json).

The post-layer-25 sweep and layer-26 GDN trace reused the layer-25 QKVZ
replay and reproduced its three wire files byte for byte. Exit 25
matched in the preceding run. In all eight comparisons at layer 26,
attention input, A/B and Z matched. QKV first differed on both ranks.
Convolution differed on both ranks, and recurrence and normalization
differed on rank 1. Local output projection differences also appeared
on rows with equal normalized inputs. Reduced attention differed on
rows 0 and 3. MLP input differed on row 3, while exit block differed on
rows 1 and 3. Row 1 is a separate MLP lead under identical measured input.
Exit 28 differed on rows 1–3. The next discriminator is a matched-input
layer-26 packed QKVZ replay, followed by assessment of local output and
MLP behavior. Raw verifier logits remain unequal.
See [the layer-26 receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer25-gdn26.json).

Layer-26 packed QKVZ replay compared stock solo M4 and mixed M8 on
the same loaded BF16 K2048/N6144 projection. Byte-identical focal
inputs reproduced stock differences on rows 0–2 on rank 0 and rows
0 and 3 on rank 1 in both mixed packets. Replay matched solo while
preserving peer rows. QKV, convolution, recurrence and normalization
then matched in all eight comparisons. The untouched local output
projection still differed. Only row 0 differed after reduction, and
the layer-26 MLP input and exit residual matched. The exit block
still differed on row 1 on both ranks, a separate MLP lead.
Both stock controls matched byte for byte. The probe-on wire changed
and raw verifier logits remained unequal. The next check should
pair local output replay with a passive split expert trace, while
retaining the exact layer-26 MLP input control.
See [the layer-26 QKVZ replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer25-gdn26-qkvz-replay.json).

With layer-26 packed QKVZ replay carried, the local BF16 K2048/N2048
output projection reproduced stock M4/M8 differences on rows 0, 1,
and 3 on rank 0 and rows 1 and 3 on rank 1, despite byte-identical
focal inputs. Replay matched solo and preserved peer outputs, clearing
the reduced attention difference. The simultaneous passive split
expert trace showed identical MLP input, router logits, routed
output before combination, and scalar shared gate. On rank 0, row 1
first differed at the shared gate/up output and remained different
through the shared down and combined expert outputs. The combined
block differed on both ranks. This repeats the layer-18/21
shared gate/up signature. All three wire files matched the QKVZ-only
predecessor byte for byte, and raw verifier logits still differed.
A guarded layer-26 shared gate/up replay can test the same family
alongside the established layer-18 and layer-21 interventions.
See [the output replay and MLP trace receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer25-gdn26-out-mlp-split.json).

Adding the descriptor-scoped layer-26 shared gate/up replay to the existing
layer-18 and layer-21 replays removed the rank-0 focal row-1 difference at
both paired steps. The focal inputs matched exactly, and the replay
preserved peer rows. All six selected decoder exits (0, 1, 2, 3, 13, 26)
matched on both ranks. Both probe-off wire digests matched the predecessor.
The probe-on wire digest changed and sampled IDs still agreed between
solo and peer execution. Raw target verifier logits still differed.
The next discriminator is a bounded decoder exit sweep after layer 26.
See [the shared gate/up replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer25-gdn26-shared-gate-up-replay.json).

A passive follow-up moved the six decoder exit samples to layers 26–31
with the same mounted replay, model image, and capture limit. All three
wire files, common boundary fingerprints, and verifier arithmetic
fingerprints matched the layer-26 shared gate/up run. The accepted-ID
digests also matched across runs. Seven of eight raw sampled-buffer
digests changed across runs, so the assessment records this separately.
Early exit samples were taken in the predecessor and were omitted from
this run to stay within the capture budget.

The layer-26 and layer-27 residual, block, and injection were exact.
Layer 28 was the first differing sampled exit in all eight comparisons
on both ranks, on focal row 3. By layer 30 all four focal residual rows
differed. Raw target logits still failed parity. Capture the input,
attention and MLP boundaries at layer 28 before selecting an operation
to replay.
[Decoder exit sweep receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer26-exits-26-31.json)

The next passive run instrumented layer 28 and retained exits 26–28.
The model identifies layer 28 as linear attention. Its attention input
matched on both ranks in all eight solo/peer comparisons. The first
measured difference was in the GDN attention return on focal row 3.
The same row differed at the MLP input, MLP result, and decoder exit.
The three wire files, common boundaries, and raw verifier arithmetic
fingerprints matched the preceding sweep. The separate sampled-buffer
digest drift recurred in seven of eight cross-run frames while accepted
IDs matched. Trace packed QKVZ, convolution/recurrent state, gated
normalization, and local/reduced GDN output before selecting a replay.
[Layer 28 boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer26-boundary-28.json)

The passive layer-28 GDN trace reproduced the preceding bracket and
common boundary fingerprints. Attention inputs and A/B gates were
exact. Packed QKV differed on rank 0 at focal row 0 and on rank 1 at
rows 2 and 3. Z differed on rank 0 at row 3 and on rank 1 at row 1.
Rank 1 had row-3 differences in convolution and recurrent output.
Both ranks differed after gated normalization at row 3 and after
the output reduction at row 3. These observations establish a packed
projection difference before recurrence. They leave independent defects
in subsequent stages untested. The next causal test is the existing
guarded packed QKVZ replay scoped to layer 28.
[Layer 28 GDN trace receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer26-gdn28.json)

The guarded layer-28 packed BF16 QKVZ replay used identical focal inputs
on both ranks at M4/M8 and preserved peer rows. The stock packed output
differed on rows 0 and 3 on rank 0 and rows 1–3 on rank 1. The replay
cleared all focal differences in QKV, Z, convolution, recurrence, gated
normalization, reduced attention, the MLP boundary and the layer-28 exit.
Rank 1 retained local output projection differences on rows 0 and 2,
which disappeared after reduction for this witness. The three wire files
matched the passive predecessor. Sampled IDs matched on the traced
packets, while full raw verifier logits still differed. Advance the
bounded exit sweep before intervening on the remaining local output.
[Layer 28 QKVZ replay receipt](../../benchmarks/results/20261208-ie-026/qwen4-post-layer26-gdn28-qkvz-replay.json)

The first new A12 check used the validated A14 resident engine. Panel 1
reproduced the separately archived layer-28 replay, with matching
request controls and arithmetic fingerprints. Panel 2 kept the same
replay and switched the three sampled exits from 26–28 to 28–30.
It matched all three wires, shared layer boundaries, verifier
arithmetic fingerprints and accepted IDs against the archived replay.
Layer 28 remained exact. In all eight comparisons on both ranks,
the first differing exit was layer 29. Its residual and block each
differed on focal row 2, while the injection matched. By layer 30
the residual differed on all four focal rows. Raw solo/peer target
logits still differed. The next probe should separate layer-29
attention and MLP boundaries before choosing any intervention there.
[Resident layer-exit receipt](../../benchmarks/results/20261208-ie-026/qwen4-resident-post-layer28-exits.json)

A second resident diagnostic separated layer 29 attention and MLP
boundaries. The first panel reproduced the preceding late-exit
archive. The second kept the same arithmetic policy, retained exits
28–29 and moved the remaining capture slots to layer 29 attention
input, attention result and MLP input. Both ranks had identical
layer 29 attention inputs. The GDN attention return differed on rows
2 and 3. Row 2 still differed at MLP input and the decoder exit.
All three frozen wires and the common predecessor boundaries matched.
Raw solo/peer verifier logits remained unequal. No internal layer 29
GDN arithmetic was changed. A deeper GDN trace would be needed to
identify the first differing operation within attention.
[Layer 29 boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-resident-layer29-boundary.json)

### Resumed A12: first measured layer-29 GDN divergence

A fresh guarded TP2 session first reproduced the archived layer-29
boundary. The second panel enabled nine passive GDN fingerprints with
the original layer-28 QKVZ replay and all frozen wires unchanged.
The trace matched the archived common layer boundaries, all 36
packet records, eight verifier records and 268 existing projection
records under their existing identity contracts.

In the eight solo/peer comparisons, the first measured differing
stage inside layer 29 was packed QKV. QKV differed at rows 2/3
on rank 0 and 0/1/2 on rank 1. Z differed at row 1 on both ranks.
The A/B gate fingerprints matched. Rank 0 convolution and recurrence
outputs matched on all focal rows. Rank 1 differed in convolution
at rows 0/2 and recurrence at rows 2/3. Both ranks still differed at
rows 2/3 after output reduction. Sampled IDs matched throughout
and all raw target verifier logit comparisons remained unequal.

This narrows the first measured difference to the packed projection
region on this witness. It does not isolate a device kernel, establish
mathematical error, or exclude an independent downstream mechanism.
Authenticate the actual packed operand and rank-local weights, then
compare the matched stock executions against an independent reference
and run a scoped causal replay only with exact focal input and unchanged
peer rows.

The research container stopped, and the original image passed health
and streaming. Restoration took 68.69 seconds and the lease released.
The implementation remains in stacked draft !111. A15 and the suspended
A12 checkpoint remain preserved in !110.

[Passive layer-29 evidence](../../benchmarks/results/20261208-ie-026/qwen4-resident-layer29-passive-gdn.json)

### Independent layer-29 packed projection reference

A guarded repeat matched the passive predecessor and captured exactly
three physically observed packed placements on each rank: M4 solo and
M8 with the focal owner first and second. The bounded raw capture was
bound back to scheduler ownership, attention-input and QKV/Z
fingerprints. Runtime weights matched the independently reconstructed
checkpoint shards on both ranks. Focal packed BF16 inputs were
byte-identical across all three placements on each rank.

The independent bounded FP64 interval certificate verified 24,576
correctly rounded BF16 outputs per rank. No coordinate required the
rational fallback. Relative to that reference, solo M4 differed in
four packed words on rank 0 and one on rank 1. Both M8 placements
differed in six words on rank 0 and five on rank 1. Relative to M4,
both M8 placements changed five words on rank 0 and six on rank 1.
In each rank's M8 output one of those changes belonged to Z. Both
peer placements had the same per-row mismatch counts. Rank 0 M8's
maximum absolute reference error was 0.0078125, with a maximum
distance of eight BF16 word steps, versus a maximum of one step
on M4. Rank 1 M4/M8 errors were at most one word step. The
independent reference therefore measures more than a universal
single-step tie flip on this witness. This confirms
a shape-sensitive packed projection result with identical inputs and
checkpoint weights. Neither stock shape is the correctly rounded
reference on every word. The serving kernel and accumulation path
are still unassigned.

The original endpoint passed health and streaming and the lease
released. The next scoped historical replay should substitute
only the matched focal stock-solo output, preserve peers, and
observe which downstream differences survive. Historical equivalence
and mathematical rounding remain separate contracts.

[Authenticated independent reference](../../benchmarks/results/20261208-ie-026/qwen4-layer29-qkvz-independent.json)

### Layer-29 causal packed projection replay

The scoped stock-solo packed QKVZ substitution required exact focal
input and preserved both peer placements on both ranks. It cleared
the measured QKV, Z, convolution, recurrence, normalization, reduced
output, MLP input and decoder exit differences in all eight comparisons.
Local output projection differences remained at rows 0/3 on rank 0
and row 1 on rank 1, but no measured difference survived that rank
reduction. No output-projection intervention was applied.

Raw verifier logits still differed in all eight comparisons.
The accepted token IDs and progression stayed fixed, but the paired
transaction-retry logprob hashes changed in both peer orders. The
original strict on-wire gate rejected the candidate. A second
diagnostic repeated exactly that rejected on digest, ran the frozen
off-after control, drained its captures, and returned nonzero again.
Prior boundaries and off wires graded exact, and restoring the
original experimental image, health, streaming and lease succeeded.
The experiment establishes scoped causality at layer 29. It does not
establish end-to-end stock parity, mathematical exactness of stock
replay, or a qualified production intervention.

For further localization use the accepted layer-29 diagnostic evidence
as a pinned research control, retain its rejection disposition, and
bound the first post-layer-29 differing exit. A native M4/M8 dispatch
trace and an independent correctly rounded candidate remain separate
from the historical solo replay.

[Rejected causal diagnostic receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer29-qkvz-causal-diagnostic.json)

### First differing decoder exit after layer 29

The two-rank diagnostic repeated the pinned rejected on-wire digest and
passed the frozen off-before/off-after control. After the layer-29
intervention, layer 30 was the first differing captured decoder exit in
all eight focal comparisons. The block differed at rows 0 and 3, and
the residual at rows 0, 1 and 3. The injection matched. This localizes
the exit but leaves the first operation within layer 30 open. The strict
wire result remained rejected. The restored experimental image streamed
successfully and the lease was independently reacquired.

[Layer-30 exit receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer30-exit-localization.json)

The authenticated layer-30 replay preserved 36 packet, 272 projection,
eight target-layer and eight target-verifier records after excluding
run-local owner IDs, physical cache slots, transient sampled-buffer
hashes and the three new taps. All eight comparisons matched the
attention inputs. The GDN return differed on rows 0, 1 and 3 and the
MLP input differed on rows 0 and 3, on each rank. The frozen off controls
matched and the pinned on result remained rejected. This places the
first measured layer-30 difference within GDN and leaves its internal
operation attribution open.

[Authenticated boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer30-authenticated-boundary.json)

### Targeted upstream check for the GDN projection family

The December 14 reconciliation did not identify an upstream replacement
for the measured gfx1201 packed-BF16 projection contract.

- The open RDNA4 skinny-GEMM change at
  `95684d0e03b4586d8f8ed7c617bf50bc27006e34` changes the unset
  `VLLM_ROCM_USE_SKINNY_GEMM` default. The diff leaves the preceding
  SWMMAC return intact, so it does not establish M4/M8 numerical
  equivalence. Its reported speedup is external and was not reproduced
  in this campaign. [vLLM #72063](https://github.com/vllm-project/vllm/pull/72063)
- The GDN backend and mixed decode/prefill proposals were closed without
  merging at `565da40e592a3dfa9daab20e8cca546ca18e3d7d` and
  `debb4ba43485a3efa41e6c81180e004b81be6a16`. Their execution and
  admission tests are useful comparison points for future work.
  [vLLM #45819](https://github.com/vllm-project/vllm/pull/45819) and
  [vLLM #49827](https://github.com/vllm-project/vllm/pull/49827)
- The open GDN prefix-cache proposal at
  `af19b194ebd60b25ebe4ff755bc864342a71231e` spans state scheduling,
  normalization and sampling. The layer-30 witness uses prefix caching
  disabled, so the proposal would require a separate matched test.
  [vLLM #55868](https://github.com/vllm-project/vllm/pull/55868)
- A separate Qwen3.6 report identified projection dependence on an
  NVIDIA FP8 path and showed that apparent repeat instability could come
  from requests landing in different scheduler steps. This supports
  retaining packet and row-ownership controls, with separate evidence
  needed for the Radiance BF16 route.
  [vLLM #59764](https://github.com/vllm-project/vllm/issues/59764)

The first internal trace exceeded the existing 16 MiB capture guard.
A QKV-only replay kept the guard and preserved all common archived
records and frozen wire hashes. The QKV output already differed before
convolution, on rows 0 and 1 on rank 0 and rows 0, 1 and 3 on rank 1.
Both peer placements gave the same per-rank row mask. This extends the
shape-sensitive projection witness to a second layer. The run did not
collect packed raw operands, identify the selected kernel, or test a
layer-30 intervention. The layer-29 independent oracle reproduced its
entire archived result with the now layer-selectable assessor.

[Authenticated QKV receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer30-authenticated-qkv.json)

### Layer-30 raw capture disposition and dispatch prediction

Run `ie026-a12-gdn30-operands.p29i5KQl` passed the complete first
panel and the frozen second-panel off-before wave. The instrumented
second-panel on wave timed out after 106.83 seconds. There was no
completed on/off-after bracket or authenticated operand drain. Host
memory pressure remained low, the target container exited 137 with
Docker reporting `OOMKilled=false`, and the inspected kernel log had
no matching AMDGPU fault, timeout or reset. These observations do not
identify the cause of the stall. Exclude that run from numerical
qualification.

The image's installed `layers/utils.py` SHA-256 is
`73de70b9397383a1ae16bf9dd89fae230acad5a0eeae56007232e04f4e7b73f2`.
It routes eligible contiguous RDNA4 BF16 projections with five to
eight rows to SWMMAC and eligible projections with four rows through
the wvSplitK branch. The installed `envs.py` defaults skinny GEMM to
enabled and the container did not override it. The AITER Triton
shape table does not match N6144/K2048 on gfx1201. These predicates
predict distinct paths for the packed M4/M8 descriptor, conditional
on the runtime selecting this unquantized wrapper and meeting its
layout and bias gates. Device dispatch still needs a trace tied to
verified operands. An isolated trace of the archived layer-29 packed
operands is a lower-risk first discriminator than repeating the
stalled layer-30 serving probe unchanged.

The isolated pinned-image trace reproduced all six archived layer-29
packed outputs byte for byte before, during and after profiling. At
M4 on rank 1 it positively observed `wvSplitK_hf_sml_`. At M8 it
observed `swmmacGemmRegular` on rank 0 with the focal owner first,
and on rank 1 at both placements. The profiler returned no device
kernel symbol on rank 0 for M4 or for M8 with the focal owner second.
Those two cells still passed the exact output check. Host range names
are excluded from the device-symbol count. This confirms different
device kernels for the reproduced rank-1 geometry, while leaving the
exact live-serving dispatch and accumulation order unmeasured.

[Isolated packed dispatch receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer29-packed-dispatch.json)

The isolated route screen matched the archived stock controls and
compared direct PyTorch linear with forcing the installed path to M8
by zero-padding the M4 case. Each route was invariant across the
three archived placements on both ranks. Direct linear differed from
the correctly rounded BF16 reference at four words per rank, with a
maximum distance of one BF16 word step. Forced M8 differed at six
words on rank 0 and five on rank 1. Rank 0 retained the eight-step
maximum observed for stock M8. Direct linear is the better candidate
to investigate on these operands. It differs from archived stock M4
on both ranks. This screen has no dispatch,
latency, live serving, held-out or correctness promotion result for
either candidate.

[Packed route screen](../../benchmarks/results/20261208-ie-026/qwen4-layer29-packed-route-screen.json)

### Direct BF16 layer-30 live diagnostic

The focal-only direct-linear diagnostic passed its complete baseline
panel and the frozen candidate off-before wave. The strict on-wire
gate rejected its candidate response. Relative to both the passive
archive and the layer-29 replay, the solo transaction-retry witness
changed token IDs, text and logprobs on both repetitions. Each paired
case preserved tokens and text but changed both tasks' logprobs.
Speculation counters changed in all four cases. The gate stopped
before off-after and observer drain. This is an end-to-end rejection
of the measured intervention under the current contract. It does not
attribute the changed token to a specific downstream operation.
Marker-off identity, both peer placements, and unsupported graph
rejection passed the separate CPU descriptor check.

[Direct-linear wire rejection](../../benchmarks/results/20261208-ie-026/qwen4-layer30-direct-wire-rejection.json)

### Layer-30 stock-solo replay and checkpoint family scope

The guarded stock-solo replacement preserved all solo response fields
and speculative counters relative to the layer-29-only replay.
The paired transaction-retry response changed tokens, text and
logprobs in both peer orders, and speculation counters changed.
The other paired task's response fields matched. The strict gate
rejected on-wire digest
`43bdfb0315e259f5d0f8855c5cde4684f752a8544b8f14d91f0d739421ea9b6d`
after the frozen passive bracket and candidate off-before passed.
The failure stopped before candidate off-after and observer drain.
This bounds the observed change to paired execution at the wire;
projected values, preserved peer rows and downstream attribution
remain unverified for this run.

The independent checkpoint header inventory found 30 GDN layers with
the same BF16 QKV and Z shapes, including layers 29 and 30. They form
one eligibility cohort for the TP2 packed K2048/N6144 test. Header
geometry alone establishes neither dispatch nor arithmetic across
all layers. A family test should sample early, middle and late weight
shards and preserve the two authenticated live witnesses.

[Stock-solo rejection](../../benchmarks/results/20261208-ie-026/qwen4-layer30-stock-solo-wire-rejection.json)
· [Checkpoint geometry inventory](../../benchmarks/results/20261208-ie-026/qwen4-packed-gdn-family-inventory.json)

A two-rank isolated family screen applied the authenticated layer-29
activation and peer values to the checkpoint weights of layers 0,
18, 30 and 38. All eight rank/layer combinations reproduced a stock
M4/M8 focal difference, with two to eight words changing when the
batch shape changed. Both M8 placements agreed. Direct linear was
byte-invariant across each tested geometry. Its error relative to
correctly rounded BF16 varied from two to seven words per rank/layer.
On the layer-38 rank-0 panel, the worst distance was nine BF16 word
steps for direct linear and 31 for stock M4. On both layer-30 panels,
stock M4 was exact against the reference for these borrowed
activations, whereas direct linear was not. The result separates
shape invariance from mathematical fidelity and establishes family
susceptibility under held-out weights. It cannot establish live
layer-30 arithmetic because the activations came from layer 29.

[Representative weight-family screen](../../benchmarks/results/20261208-ie-026/qwen4-packed-gdn-family-screen.json)

Repeating the exact pinned rejected response allowed the candidate
off-after wave and capture drain to complete while preserving the
strict rejection. Both frozen off responses and the archived
upstream stage fingerprints matched. On both ranks and both peer
placements the replacement matched the stock solo output, its
packed focal inputs matched, and the stock peer rows were preserved.
The observed layer-30 QKV then matched both solo controls in all
eight comparisons. The attention return, MLP input and two exit
sites still differed. Raw target logits remained different from
solo in all eight comparisons even though accepted IDs at the
captured verifier position matched. The final paired wire still
changed the transaction-retry response. This identifies an
additional difference after the substitution boundary. The next
internal comparison needs to separate A/B, convolution and carried
state from the gated normalization and output projection.

[Pinned rejected replay causal receipt](../../benchmarks/results/20261208-ie-026/qwen4-layer30-stock-solo-causal.json)

The bounded A/B and convolution observer run
`ie026-a12-gdn30-frontier.Iesibibb` matched its baseline bracket
and candidate off-before. The candidate on request timed out after
106.96 seconds and produced no authenticated frontier drain. This is
the second layer-30 observer variant to stall, after the earlier raw
operand capture variant. The pinned replay without these extra taps
drained successfully. Host memory pressure remained low and the
kernel journal showed no matching GPU fault or reset. There is
insufficient evidence to assign this to the driver, a collective
or a particular new capture. Exclude the attempt from numerical
qualification. Do not repeat identical live instrumentation. First
test the projection and capture mechanism in isolation, then isolate
A/B and convolution observation independently if live fidelity can
be established.

The isolated B/A projection control reconstructed the split BF16
weights in B-then-A order for layers 0, 18, 30 and 38 on both ranks.
With the archived layer-29 activations, stock matched the independent
reference in all 24 placements (3,072 output words), including
all six layer-30 placements. Direct linear differed by one BF16
word in the layer-30 rank-1 focal result at every placement.
This reduces the evidence for a width-only B/A projection failure
on the tested inputs. It does not test the live layer-30 hidden
rows or the convolution and carried state paths.

[Isolated B/A projection evidence](../../benchmarks/results/20261208-ie-026/qwen4-gdn-ba-family-screen.json)

The corrected isolated convolution screen used nonzero state slots
and the packed 6144-element row stride. The reserved null slot stayed
untouched. On both ranks, native convolution output and updated
state were byte-identical between solo and both peer placements for
each measured acceptance count (1, 2, 4) and both state layouts.
All 36 resulting state windows matched the independent history
rollover. The FP64 convolution-plus-SiLU reference rounded to BF16
differed on up to 8,153 of 16,384 output words in a focal result.
This comparison measures the difference from mathematical arithmetic,
and the exact stock arithmetic remained unassigned. The
fixture uses layer-29 packed output values and constructed histories
with layer-30 weights. It does not resolve live cache lineage or
the remaining live GDN divergence. The earlier fixture used state
slot zero, which the kernel reserves as null, and was excluded.

[Corrected isolated convolution evidence](../../benchmarks/results/20261208-ie-026/qwen4-layer30-isolated-convolution.json)

The raw isolated repeat reproduced all six archived solo output
digests. An independent CPU emulation with BF16-rounded products,
left-to-right FP32 accumulation and either FP32 exponential form
still differed on 7,882–7,971 of 16,384 BF16 words per panel.
Maximum absolute error was 0.015625–0.03125. Product rounding alone
therefore did not reconstruct stock. ULP-style word distance near
zero should not be interpreted as an absolute-error magnitude.
This follow-up did not use or obtain live layer-30 states.

[Convolution rounding falsifier](../../benchmarks/results/20261208-ie-026/qwen4-layer30-convolution-rounding-envelope.json)

The preallocated GDN entry observer completed on layer 30. Both frozen
off controls matched and the pinned on response remained rejected.
The physical convolution-history window and recurrent state consumed
by the measured kernel were byte-identical across all eight paired
versus solo comparisons. Both modes had one accepted token at the
captured position. This excludes a carried-entry-state difference
for the measured packet only. Together with exact replayed QKV, it
narrows the next check to the current operation path. The isolated
B/A and convolution screens provide useful controls, while their
borrowed activations do not close the live arithmetic question.
A single gated-normalization output tap can distinguish a difference
already present before the local output projection from one arising
inside or after it.

[Authenticated layer-30 entry state](../../benchmarks/results/20261208-ie-026/qwen4-layer30-gdn-entry-state.json)

The isolated gated-normalization tap in
`ie026-a12-gdn30-norm.HVokaag1` matched the baseline and candidate
off-before, then timed out in the on wave after 107.04 seconds.
No normalization result was drained. Host memory pressure was zero
in the final samples and the kernel log showed no matching GPU
fault or reset. The previously successful no-extra-tap state-entry
panel remains the last authenticated live frontier.

The raw packed capture, A/B plus convolution capture, and single
normalization capture all stalled only during the measured on wave.
The successful state-entry observer allocated its bounded arena
before that wave and gathered into it. This association supports an
allocation-free capture discriminator, while timing and allocation
effects are still hypotheses. Preserve the frozen bracket, strict
verifier disposition and existing caps. Avoid interpreting these
timeouts as evidence about convolution, normalization or device
dispatch arithmetic.

The preallocated normalization variant
`ie026-a12-gdn30-norm-prealloc.7kvOPuzi` passed the baseline
bracket and candidate off-before, then timed out in the on wave
after 107.04 seconds. It produced no authenticated normalization
capture. Moving the allocation into the panel preparation did not
remove the stall. It leaves capture scheduling, stream/collective
interaction and other effects unresolved. The installed guard and
wire contract were retained.

The last authenticated live frontier remains exact focal QKV and
carried entry state with a differing layer-30 attention return.
The shape-sensitive projection family is established separately.
Do not repeat the normalization tap unchanged. Any further live
capture proposal should first validate the no-effect observation
path on a known successful control under the pinned image, and
preserve the independent output-projection and normalization
hypotheses. No serving candidate is qualified.

An isolated output-projection factorial reused the authenticated
layer-13 normalization fixture with output-projection weights from
layers 0, 13, 30 and 38. The fixed-input arm preserved the same
normalized focal rows across M4 and both M8 placements. Stock
rank-local projection differed by one to four words in seven of
eight rank/layer panels. Direct linear held all fixed-input cases
bit-identical and still differed from the correctly rounded reference
by up to three words. With the actual one-word normalized input
difference restored, layer-30 stock output changed by 110 words on
rank 0 and 90 on rank 1 relative to its solo output. The matched
direct route changed by 109 and 87 words. This isolates two
different mechanisms on the borrowed activation: changing the
GEMM batch shape, and changing its normalized input. It neither
identifies the live layer-30 upstream site nor performs a TP
collective or serving verifier comparison.

[Output projection family screen](../../benchmarks/results/20261208-ie-026/qwen4-gdn-output-projection-family-screen.json)
