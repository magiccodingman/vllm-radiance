# Qualification matrix

The packaged numerical backend recipes described here are retained at
[IE-026 R48](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/01f9a5af3852516a1112d3fda46dd74002d95a00).
The main checkpoint contains diagnostics and qualification evidence.
Run the historical build commands from the pinned research checkout.


| Model | Initial evidence | IE-026 gates |
| --- | --- | --- |
| Qwen4 AMD Quark MXFP4 | IE-025 canonical QSA TP2 PIECEWISE research, including matched stock divergence and exact committed verifier results. | Installed opt-in route, negative admission, actual dispatch, TP1/TP2 and applicable eager/PIECEWISE/FULL, natural held-outs, sampled and greedy runs, long device-cache context, quality and matched service cost. |
| Official Qwen4 FP8 | Previously staged comparison checkpoint and original Phase II receipts. | Verify installed revision and use selected comparisons where the descriptor applies. |
| Qwen3.8 27B | Historical D7 and GDN qualification, with distinct runtime bindings. | Verify installed checkpoint and stack. Capture live matched operands and fresh held-outs, check relevant GDN and speculative verification, and record TP and graph boundaries. |
| Qwen3.8 Flash-Next | Historical !37 demonstrated HC and GDN divergences on dual R9700. | Verify installed checkpoint and stack. Recover the original negative witnesses, check live HC, GDN and expert dispatch where relevant, and retain both failures and working profiles. |

The sections below record the measured cells. Gates listed in the table
remain unverified until a receipt covers the declared model, runtime,
hardware, numerical contract and geometry. Verify installed checkpoints
before launch and record pass, fail, not applicable or not tested for each
applicable gate.

## IE-026 order of work

1. Verify the inherited research head, guard state and artifact custody.
   Register CPU and selectable GPU checks and reconcile historical tool paths.
2. Read the matched R77/R78 evidence and screen the smallest runtime seam.
   The sealed path added 34–39% to forward time in its tested panel, and the
   grouped transfer regressed request wall. Qualify descriptor admission and
   fallback on CPU before building and smoking the package.
3. Run observer-off and execution-path controls before expanding to the
   representative geometry and serving matrix. Retain the stable backend
   if the experimental route fails correctness checks or proves impractical.
4. Use available installed checkpoints for cross-generation repros. Record
   missing artifacts before pursuing dependent live checks.
5. Publish source, exact-head CI, qualified scope, cost, unclosed gates and
   the management review handoff. Capacity and storage-cache qualification
   remain in the paused Phase II campaign.

## Installed cross-generation baselines

The [installed baseline receipt](../../benchmarks/results/20261208-ie-026/installed-baseline.json)
pins config and index digests and the local download revisions. All
referenced shards were present and nonempty. Payload integrity and live
runtime compatibility remain to be established. Start with the FP8 27B
checkpoint for shared GDN and verifier checks. The named Flash-Next
checkpoint declares `Qwen4ExpForConditionalGeneration`. Its name alone
does not identify the installed historical runtime. Bind the !37
projection and routing fixtures to matching installed modules before the
first load. Keep the stock path's quantization and both ranks fixed.

### Qwen3.8 TP2 eager smoke

The [Qwen3.8 smoke receipt](../../benchmarks/results/20261208-ie-026/qwen38-eager-smoke.json)
records a live load of the installed official 27B FP8 checkpoint in the
retained vLLM 0.28.0 image. Both physical R9700s served it with eager
execution, FP8 KV, and no speculation or general weight offload. Each
of two short natural prompts repeated its 32 greedy output token IDs
and text exactly. The original experimental endpoint passed its
restoration checks. The launch and smoke scripts are retained beside
the receipt.

The [live hybrid prefix-resume receipt](../../benchmarks/results/20261208-ie-026/qwen38-gdn-prefix-resume.json)
adds three 8,203-token prompts with exact 4,096-token device prefix hits.
Each resumed request matched its cold token IDs, text, and finish reason,
with one observed multi-block suffix step and no oversized step. The
[telemetry-disabled control](../../benchmarks/results/20261208-ie-026/qwen38-gdn-telemetry-control.json)
failed the admission gate despite matching continuations. This is eager
TP2 device-cache evidence. Speculative verification, graph replay,
host-cache restore, and isolated GDN operand parity remain open.

The [native MTP comparison](../../benchmarks/results/20261208-ie-026/qwen38-mtp-matched.json)
tested three fresh prompts twice in eager target-only and width-three
MTP on the same v0.28 image. All prompts repeat exactly within each mode.
Only one of the three matches across modes. The MTP arm accepts 196 of
282 drafted tokens. The legacy n-gram matcher reports a compile failure
and falls back to native MTP. The aligned cache block sizes also differ,
1568 and 1600 tokens, with prompts shorter than either block. Keep this
as a repeatable cross-mode divergence witness. It does not isolate the
first differing operator or qualify cross-mode equivalence.

The [matched-cache follow-up](../../benchmarks/results/20261208-ie-026/qwen38-mtp-first-divergence.json)
pins FP8 KV and a 2048-token cache block in both arms and disables legacy
dynamic draft. All six within-mode repeats match token IDs and returned
scores. Two of three cases match cross-mode tokens, while score fingerprints
differ in all three. The remaining mismatch begins at generated position 13
(zero-based), with top-two margins of 0.25 target-only and 0.125 with MTP.
Five entries are shared and their maximum returned logprob delta is 0.2531.
Native MTP accepted 194 of 288 drafted tokens. This localizes the first wire
mismatch to an identical generated prefix. Identifying the affected verifier
operation requires an internal replay.

The [forced-prefix replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-forced-prefix.json)
reproduces the divergent natural response and score stream in each arm.
A fresh prefill using the identical prompt plus 13 committed output
tokens returns the target-only token and identical one-token top scores
in both arms. Four output tokens also match from that prefix, with
different score fingerprints. MTP accepted 30 of 51 drafts during the
natural replay. The forced prefixes at 14 tokens already contain
different histories and cannot support a same-input comparison. The
next discriminator compares the original natural verifier row against
serial target hidden state and raw scores at the same logical position.

The [native verifier observation](../../benchmarks/results/20261208-ie-026/qwen38-mtp-native-verifier.json)
preserves both archived wires exactly. The first raw hidden-state and
logit difference occurs at generated index 1, after an exact index 0.
The top token agrees through index 12. At index 13 it differs in the
raw score tensor before rejection sampling, with four verification rows
in the MTP call. Both ranks agree on these findings. This is a target
forward divergence already visible before the language head. Before
proposing a fix, compare embeddings and decoder layer boundaries in the
earliest matched verification cohort to distinguish state restoration
from geometry-dependent arithmetic.

The [64-layer trace](../../benchmarks/results/20261208-ie-026/qwen38-mtp-decoder-prefix.json)
reproduces the archived verifier fingerprints and wire exactly. At the
first generated row, embeddings and all decoder boundaries agree. At
generated indices 1 and 13, the same embeddings enter both arms but the
first decoder layer already differs on both ranks. Its checkpoint
descriptor is linear attention. Compare the layer-0 projection operands,
convolution and recurrent entry state under the exact winning-prefix
geometry before attributing the difference to a kernel or to restoration.

The [layer-zero GDN trace](../../benchmarks/results/20261208-ie-026/qwen38-mtp-layer0-core.json)
keeps the frozen decoder and verifier traces exact within each arm.
The matched input, QKVZ, B/A and Z rows agree at both investigated decode
positions on both ranks. GDN core output already differs before gated
normalization. Serial uses the installed packed non-spec path and
verification uses the fused R4D speculative path. At the first mismatch
one verifier state-slot fingerprint matches the serial state, but the
convolution storage schemas differ and the observer does not yet bind
the exact consumed history. Use the installed prefill-only R4D toggle
to isolate speculative core dispatch while retaining the prefill path.
If necessary, compare a normalized logical convolution history next.

### Flash-Next tiered runtime binding

The [retained Flash-Next binding](../../benchmarks/results/20261208-ie-026/flash-next-tiered-binding.json)
identifies the later vLLM 0.30 tiered image, expert-store manifest, graph
prewarm and routing profiles, and retained F0/N9 receipts. The old
container permitted swap and used a different memory cap. A fresh run
must use the current lease and memory guards with the tiered expert
store. Keep the recovered !37 numerical evidence separate from this
later runtime and record new witness results explicitly.

The [live Flash-Next replay](../../benchmarks/results/20261208-ie-026/flash-next-tiered-live-replay.json)
loaded the retained PIECEWISE TP2 profile with a 44 GiB container
memory cap and no container swap. The archived 512-token prompt,
structured chat and nine-token completion replay all matched the
selected wire fields. The nine-token case also reproduced the
returned logprobs exactly. These three retained requests verify
the existing tiered profile at those inputs. Fresh held-outs,
geometry comparisons, live operand taps, and speculative checks
remain separate work.

The [fresh Flash-Next holdout stop](../../benchmarks/results/20261208-ie-026/flash-next-fresh-holdout-stop.json)
reproduced all three archived wire controls in a new lease. Both
GPU queues reported HSA hardware exceptions during the first fresh
C# completion, before either held-out case completed. The candidate
was stopped. The exit was not an OOM. Treat the existing tiered
profile as archived-input evidence only. Identify the dispatch at
the failed request boundary before retrying broader Flash-Next
qualification.

## Optional Qwen4 image

`upstream/vllm-qwen4-engram/Dockerfile.numerical-backend` installs the
runner and indexer hooks against pinned source hashes. Build from the
repository root after verifying the local base tag resolves to image
`sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5`:

```sh
docker build --pull=false --network none \
  --build-arg QWEN4_DFLASH2_IMAGE=radiance-local:amd-restore-base-c5e8ef7c9626 \
  -f upstream/vllm-qwen4-engram/Dockerfile.numerical-backend \
  -t radiance-local:ie026-qsa-dev .
```

Set `RADIANCE_CANONICAL_QSA_OWNER` only for a qualified experimental
request and mount the authenticated bundle read-only. Supply its path
and SHA-256 through `RADIANCE_CANONICAL_QSA_BUNDLE` and
`RADIANCE_CANONICAL_QSA_SHA256`. The optional route uses the
scheduler's live request IDs and unpadded PIECEWISE positions before
the raw replicated Q/K projection. The admitted route checks each
rank's weights, raw inputs and independently certified outputs.
Requests outside the certified scope use the stock path. Package
installation and CPU admission checks passed. No live GPU serving
qualification is implied by the package result.

The [packaged startup receipt](../../benchmarks/results/20261208-ie-026/packaged-startup.json)
records a TP2 default-disabled launch without runtime source overlays.
Health, model discovery, chat and reasoning succeeded. Both GPUs
reported an aperture fault during the tool step and the stream check
was not reached. The candidate was stopped. Compare the identical
launch and workload on the pinned base before attributing the fault
to the package or attempting a canonical arm.

The [matched base control](../../benchmarks/results/20261208-ie-026/base-startup-control.json)
reproduced the two-GPU aperture fault at the same tool-call step on the
unpackaged pinned base. Health, model discovery, chat and reasoning had
passed. This establishes that the QSA package is unnecessary to reproduce
the failure. It leaves the culprit among the existing runtime and launch
conditions. The restored endpoint runs a different speculation and graph
configuration. Disable DFlash2 on the pinned base as the next one-factor
control and retain the original failing tool request.

The [non-speculative control](../../benchmarks/results/20261208-ie-026/no-dflash-startup.json)
removes only DFlash2 from the failing base launch. Both ranks still
report an aperture fault, this time before HTTP health and after FULL
graph capture progress. This shows that DFlash2 is unnecessary to
trigger the fault on this profile. An eager-only base control can
separate graph-dependent startup from other causes; its result must
not be treated as captured-prefill qualification.

The [eager-only control](../../benchmarks/results/20261208-ie-026/eager-startup-control.json)
adds only `--enforce-eager` to the failing non-speculative base. It
passes startup, chat, reasoning, tools and streaming. Test PIECEWISE
without FULL next. If it passes, it provides a path to investigate
packaged canonical prefill while keeping FULL decode as a distinct
unqualified lane.

The [PIECEWISE-only control](../../benchmarks/results/20261208-ie-026/piecewise-startup-control.json)
also faulted after graph capture and before HTTP readiness. FULL graph
execution is unnecessary for the fault. The next discriminator is the
[historical Engram eager boundary](../known-issues/ENGRAM-PIECEWISE-001.md)
on the same base profile, isolated from QSA metadata and arithmetic
changes. The historical case was a different symptom, so the patch
is a hypothesis to test.

The [Engram callback control](../../benchmarks/results/20261208-ie-026/engram-boundary-startup.json)
adds only the historical eager break for the AMD short convolution
callback. The PIECEWISE endpoint reached health and passed chat and
reasoning without an aperture error. The identical tool request returned
without a structured tool call, and candidate streaming was not reached.
The next controlled change is to carry the historical QSA live-metadata
callback wrappers, preserving stock arithmetic, to test whether the
remaining graph-specific functional difference moves.

The [combined callback smoke](../../benchmarks/results/20261208-ie-026/qsa-live-metadata-smoke.json)
adds the two QSA wrappers while retaining the Engram boundary. The stock
projection path passes tools and streaming on the same non-speculative
TP2 PIECEWISE launch. The experimental image now installs these callbacks
behind `RADIANCE_QWEN4_LIVE_GRAPH_METADATA=1`. Canonical substitution
requires that setting. The next gate repeats this smoke with the
installed image and no mounted source overlays, before testing a sealed
owner through the packaged projection.

The [installed metadata smoke](../../benchmarks/results/20261208-ie-026/packaged-metadata-smoke.json)
reproduces the repaired TP2 PIECEWISE smoke with canonical disabled and
no mounted source files. It preserves the previous non-speculative
profile and passes the five server checks plus a separate streamed chat.
The package still needs an observed canonical dispatch on a sealed
owner and numerical comparison against its matching stock control.

The packaged [stock wire](../../benchmarks/results/20261208-ie-026/packaged-canonical-stock-wire.json)
matches the retained IE-025 later-peer Key and Timestamp wire. The
marked [canonical request](../../benchmarks/results/20261208-ie-026/packaged-canonical-admission.json)
reached the installed per-operation seal check and failed closed. The
worker error propagated to HTTP 500 and engine shutdown. Both arms
mounted the same minimal request-pair scheduling fixture, with the
projection and runner imported from the image. Historical stock wire
agreement cannot establish transfer of historical operands. Before
attempting a later canonical comparison, distinguish the first seal
field and layer without logging raw inputs and determine whether a
separately authenticated package-specific seal is needed.

The [field-level retry](../../benchmarks/results/20261208-ie-026/packaged-canonical-first-mismatch.json)
locates the first admission failure at layer 7 on both ranks. Shape,
owner placement, span and weight match; incoming hidden rows and stock
raw Q and K differ from the IE-025 seal before the package substitutes
any projection. The next calibration must use installed producer
outputs and an independent oracle. Compare focal inputs across the
two declared geometries before extending the chain. Preserve the
historical and packaged stock controls.

The [installed operand placement comparison](../../benchmarks/results/20261208-ie-026/packaged-layer7-operand-placement.json)
uses a scratch observer in place of substitution. Both rank-local
layer-7 weight fingerprints match. Hidden inputs and raw Q/K differ
between M2718 and M2725 on both ranks. The later-peer wire matches its
retained stock control. The focal baseline wire differs from the older
overlay, so an installed baseline run with the observer off is still
needed. The observed operands do not support a same-input canonical
projector claim. Find the earlier producer before sealing layer 7.

The [observer-off baseline](../../benchmarks/results/20261208-ie-026/packaged-baseline-observer-fidelity.json)
reproduces the full visible response fields of the observed baseline
on the same installed image and paired scheduler. The baseline difference
from the historical overlay therefore persists with the observer off.
This checks wire fidelity. A full-logit comparison was not recorded.
The next capture adds layer 3 alongside the already measured layer 7.

The [layer-3 comparison](../../benchmarks/results/20261208-ie-026/packaged-early-qsa-operands.json)
repeats the visible wire and layer-7 digests with an earlier indexer
probe. Layer 3 already receives different hidden inputs in the two
placements, although its replicated weights match. The next comparison
should bisect the preceding layer entry and its Engram, GDN and MLP
boundaries. Neither the layer-3 nor the layer-7 QSA projector has been
identified as the first producer on this package.

The [early producer trace](../../benchmarks/results/20261208-ie-026/packaged-early-producer-boundaries.json)
preserves the wire and both prior QSA operand fingerprints. Across the
eight sampled focal positions the first measured mismatch is layer-1
GDN attention output, differing on three rows on each rank. The sampled
input to that attention operation is exact. This limits the next
investigation to full-span input, convolution/recurrent state, gated norm
and output projection at layer 1. Sampled equality does not establish an
identical operand across the complete span.

The [layer-1 internal trace](../../benchmarks/results/20261208-ie-026/packaged-layer1-gdn-boundaries.json)
preserves both placements' wire and the earlier sampled boundaries.
On both ranks the eight sampled rows match through the input projections
and convolution. The recurrent core first differs on three sampled rows.
The complete 1,424-row GDN input fingerprints differ. Therefore the trace
cannot attribute the difference to recurrence. Map the differing input
rows at preceding producers and compare the exact recurrent inputs and
initial state before changing any GDN operation.

The [full producer span](../../benchmarks/results/20261208-ie-026/packaged-gdn-full-producer-span.json)
preserves all previous tap digests and responses. All 1,424 rows match
at measured layer-0 attention and MLP inputs and outputs. The first
measured mismatch affects three rows after the layer-1 pending
HyperConnection combine and PLE. Two survive into GDN at logical
positions 11760 and 12017 on both ranks. Separate the residual combine,
its inputs and the PLE output at those rows before attributing the drift
to the Engram or GDN arithmetic.

The [three-row PLE boundary probe](../../benchmarks/results/20261208-ie-026/packaged-layer1-ple-boundary.json)
finds exact residual carry, preceding expert output, injection and
combined PLE input at all three affected offsets. All three PLE
outputs differ on both ranks, with all prior fingerprints and wire
preserved. Trace the dequantized n-gram rows, K/V projection, gate
and short-convolution output at those sites before selecting a repair.

The [PLE internal comparison](../../benchmarks/results/20261208-ie-026/packaged-layer1-ple-projection.json)
confirms exact dequantized n-gram embeddings at the three focal rows.
Both outputs of the merged K/V projection are the first measured
differences, on both ranks. Gate and convolution then receive different
inputs. The checkpoint carries separate BF16 key and value weights,
with a bias-free replicated runtime merge. Capture exact packed
operands and observed dispatch before comparing stock one-row and
independently rounded references. Do not change retrieval or convolution
on the strength of this witness.

The [independent PLE K/V reference](../../benchmarks/results/20261208-ie-026/packaged-ple-kv-independent-reference.json)
verifies the embedding bytes at all three affected rows. Across the
two authentic packed placements eight K words and three V words differ
per rank. Both packed results also differ from independently rounded
checkpoint output. The bounded CPU FP64 interval certifies every
compared word and reproduces on both ranks. Only sanitized digests are
published. Verify the runtime weight and actual native one-row and
packed dispatch before selecting a policy or substituting an output.

The [native PLE replay](../../benchmarks/results/20261208-ie-026/packaged-ple-native-replay.json)
reproduces every captured K/V word at M2718 and M2725 using the stock
ROCm entry point and checkpoint-derived merged weights. Both logical
rank frames replayed on one physical R9700. The one-row native result
differs from independently rounded BF16 by five words across the three
rows, so these references must remain separate. Runtime weight
fingerprinting and actual device kernel identity remain open.

The [native device trace](../../benchmarks/results/20261208-ie-026/ple-native-device-trace.json)
observes different kernels for one-row and M2718 packed replay.
The traced results retain the untraced bytes. The M2725 packed
profiling run emitted no device events, so its symbol remains
unverified. These are offline observations, with serving weights and
live dispatch still separate verification items.

The [loaded-weight receipt](../../benchmarks/results/20261208-ie-026/packaged-ple-live-weight.json)
confirms both serving ranks use the checkpoint-derived contiguous
BF16 K/V matrix through `UnquantizedLinearMethod`. The observer did
not change prior wire or producer fingerprints. This binds offline
projection replay to the loaded weights. Live kernel symbols remain
unverified. A narrowly scoped causal comparison can now use the
independent rounded values without changing the stock reference.

The [three-row PLE intervention](../../benchmarks/results/20261208-ie-026/packaged-ple-three-row-causal.json)
replaces only the authenticated K/V outputs with independently
rounded BF16. All measured layer-1 spans and sampled GDN outputs
then match across placements. The first sampled residual difference
moves to layer-2 attention output, where five rows differ on both
ranks. QSA input and focal wire remain unequal. This scoped
causal experiment preserves both stock controls. It does not
qualify general PLE substitution or a stock-compatible serving route.

The [layer-2 GDN boundary trace](../../benchmarks/results/20261208-ie-026/packaged-layer2-gdn-boundary.json)
preserves the treated runs' existing digests and wire. The full 1,424-row
layer-2 GDN input agrees on both ranks across placements. The sampled
QKVZ, B/A and post-convolution outputs also agree. The first sampled
difference is the recurrent core, at four offsets on rank 0 and five on
rank 1. The reduced attention output differs at five offsets on both
ranks. Full post-convolution operands and initial recurrent state are
still unverified. Bind them to the native request metadata before
attributing the difference to recurrence or trying a numerical repair.

The [recurrence capture stops](../../benchmarks/results/20261208-ie-026/layer2-recurrence-capture-stops.json)
preserve two failed diagnostic admissions. The retry
[shares observer buffers](../../benchmarks/results/20261208-ie-026/layer2-recurrence-shared-scratch.patch)
between the two sequential placements by site, shape and dtype under
the existing capacity. Each buffer records its last writer on-device.
The CPU controls exercise the full focal-state selection at both
placements, stale placement rejection, wrong-position rejection and
the preallocation capacity check. The native serving replay remains
necessary to prove observer fidelity and actual operand equality.

The [request-scoped native recurrence capture](../../benchmarks/results/20261208-ie-026/packaged-layer2-native-recurrence-inputs.json)
preserves both placements' prior wire and captured fingerprints. The
native chunk call uses the same initial recurrent state and exact G
and beta across all 1,424 owned rows on both ranks. Its Q/K/V inputs
already differ at 9/8/11 rows on rank 0 and 6/6/8 on rank 1. Thus the
first measured producer upstream of the chunk output is in its input
path. The earlier eight-point sample missed these input differences.
Capture full focal QKVZ immediately before the convolution, the actual
convolution state and post-convolution QKV, then Q/K normalization, to
separate the remaining candidate operations. The [live scope patch](../../benchmarks/results/20261208-ie-026/layer2-recurrence-live-scope.patch)
keeps graph warmup from registering the live recurrence descriptor.

The [native convolution trace](../../benchmarks/results/20261208-ie-026/packaged-layer2-convolution-boundary.json)
preserves the prior recurrence operands and wire. Initial convolution
state matches on both ranks. QKV already differs in 46 rows on rank 0
and 44 rows on rank 1 before convolution. Materialized convolution
output differs in 25 and 17 rows respectively. The observer tracked
100,411,528 bytes of shared destination buffers per rank. Bind the
loaded QKVZ projection implementation and weights to the affected
rows, then replay the exact native packed geometries before deciding
whether the discrepancy is projection arithmetic or pre-convolution
layout handling.

The [loaded QKVZ projection receipt](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz.json)
binds each live TP shard to the checkpoint Q, K, V and Z rows. The
bias-free BF16 projection receives identical focal inputs across
M2718/M2725. Its raw QKV differs on 46 and 44 rows for ranks 0 and 1,
and matches the input to convolution byte-for-byte. Z differs on
11 and 12 rows. The observer preserved both earlier wires and stages;
its raw operand captures remain in private scratch. Reproduce both
packed executions with the native library path before selecting a
canonical reference or attributing the drift to a device kernel.

The [native QKVZ replay](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-native-replay.json)
reproduces every focal stock word from M2718 and M2725 on one R9700
using the two authenticated logical-rank shards. On four affected rows
per rank, native M1 is identical across placements. It matches the
independent direct-rounding reference on rank 0 but differs by one
BF16 word on the rank-1 panel. Keep the independent reference and the
installed native one-row output separate. This is an isolated
projection result. It does not establish cross-placement serving
parity or identify a live device kernel.

The [affected-row QKVZ reference](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-affected-reference.json)
certifies all 626,688 BF16 output words across the observed QKV/Z
difference union. It authenticates the saved stock outputs and
common inputs before producing identical direct-rounded reference
rows for both placements. The union covers 53 rows on rank 0 and
49 on rank 1. Stock differs from the reference by 61–66 words per
rank and placement in this union. This CPU result prepares a
bounded causal intervention. It does not qualify any default or
extend the reference to unseen rows or request histories.

The [bounded QKVZ substitution](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-causal.json)
passes disabled and stock-value controls on both placements. With the
prior PLE substitution retained, copying independently rounded QKVZ
into the 53/49 authenticated rows removes all observed layer-2
convolution and recurrence-input differences. The focal Timestamp
tokens, text and finish now match across the pair. The later-peer
Timestamp changes from its stock output. Layer-3 QSA retains matching
captured input and weight digests, while raw Q and K still differ.
This supports one held-history causal chain. Broader serving,
verifier parity and a general numerical backend remain open.

The [layer-3 QSA certificate](../../benchmarks/results/20261208-ie-026/packaged-layer3-qsa-certificate.json)
binds the actual replicated checkpoint weight and both packed inputs
after the QKVZ intervention. The private capture preserves prior
digest and wire controls. Both placements and ranks have the same
1,424 focal input rows, but stock Q/K differs at eight Q words and one
K word across nine rows. The independently rounded reference certifies
911,360 projected words, including one exact rational adjudication.
The IE-025 sealed bundle starts at layer 7. It cannot cover this
layer-3 descriptor. The layer-3 reference is a separate diagnostic
candidate pending a controlled downstream comparison.

The [layer-3 substitution](../../benchmarks/results/20261208-ie-026/packaged-layer3-qsa-causal.json)
passes disabled and stock-value controls. Substituting the nine sealed
rows aligns the full focal layer-3 Q and K output across placements on
both ranks. All four response wires remain exact against the preceding
PLE/QKVZ-treated panel. The layer-7 input still differs on both ranks,
so the local layer-3 match leaves residual producer drift before layer 7.
Retain the narrow diagnostic as causal evidence. Identify an earlier
full-span boundary and use the existing verifier controls before
expanding the backend.

The [full producer span](../../benchmarks/results/20261208-ie-026/packaged-layer3-to7-producer-span.json)
checks all 1,424 focal rows at 17 boundaries and preserves the earlier
wire, graph admission and capture controls. Both ranks have identical
layer-3 attention inputs and differ on 24 layer-3 attention output rows.
The difference grows to 1,317 rows at the layer-4 attention exit and
persists through the verified QSA input at layer 7. This localizes the
residual divergence to the layer-3 attention path after its input
boundary despite the local canonical Q/K match. Compare indexed cache
and V, sparse attention output, and the output-projection operand and
result at the same offsets before proposing any repair.

The [selective Flash-Next trace](../../benchmarks/results/20261208-ie-026/flash-next-selective-trace-stop.json)
used the pinned tiered image and reproduced all three archived controls,
including the returned scores in the nine-token fixture. The same fresh
C# request again caused two HSA queue exceptions. No focal admission
marker or launch file was retained, so there is no kernel attribution.
The diagnostic was stopped at the repeated hardware fault. Keep fresh
Flash-Next qualification open. Verify a trace-enabled inert request on
both workers before any future attempt to trace the failing input.

The [internal layer-3 attention receipt](../../benchmarks/results/20261208-ie-026/packaged-layer3-attention-boundary.json)
reproduces the full span and samples the 24 differing rows plus four
unchanged controls. The main packed QKV projection already differs on 15
rows on rank 0 and 14 on rank 1. Logical selector rows remain equal at all
28 sampled offsets on both ranks. Sparse attention and its gated output
continue to differ, and the final projection differs on all 24 original
rows. The main QKV projection is distinct from the QSA indexer Q/K
reference. Authenticate its packed Q/gate/K/V shard and replay the
identical input on both native geometries before changing either
projection or the selector. The extra rows appearing at the final
projection remain a separate diagnostic lead.

The [checkpoint-bound layer-3 replay](../../benchmarks/results/20261208-ie-026/packaged-layer3-qkv-native-replay.json)
authenticates both loaded BF16 Q/gate/K/V shards. The installed native GEMM
reproduces all sampled stock words at both original packed geometries.
Stock differs across placements on 18 words on rank 0 and 24 on rank 1.
Single-row replay is invariant across placements and differs from the
independently rounded reference on nine and five words respectively.
Retain both numerical contracts. In this 28-row sample every differing
final attention output has a differing projection operand on at least one
rank, and both ranks agree on the reduced result within each placement.
There is therefore no isolated matching-input output-projection witness
in this panel. The next causal test should target the main QKV projection
with independently certified rows while preserving the selector and
prior causal controls.

The [main QKV causal panel](../../benchmarks/results/20261208-ie-026/packaged-layer3-main-qkv-causal.json)
checked disabled, stock-value no-op and independently rounded replacement
in the same packaged TP2 service. The controls reproduce all four frozen
response receipts and retain the 24 mismatching layer-3 output rows.
Replacing 24 certified rows makes all 1,424 layer-3 output rows match
between placements. The earlier projection and indexer receipts remain
exact. Both Timestamp response receipts change relative to their frozen
controls, and both Key receipts remain exact. This is a causal,
descriptor-scoped result. Layer-4 attention still differs on 1,165 rows
and layer-7 input differs on 1,316. The next localization should begin at
the first unequal full span after layer 3. No serving defaults changed.

The [layer-4–6 GDN family scan](../../benchmarks/results/20261208-ie-026/packaged-gdn-layer4-to6-family.json)
reproduces the canonical main-QKV wire and all prior capture receipts.
With exact full layer-4 attention input between placements, the installed
GDN HIP QKVZ projection differs on 58 of 1,424 rows on rank 0 and 44 on
rank 1. The 30 sampled B/A and gate-Z rows match, while recurrence outputs
already differ on 24 and three rows respectively. Layer 5 and layer 6
enter GDN with differing sampled operands. Their output differences
cannot establish independent faults. The earliest detected operation
shares the layer-2 QKVZ projection family. Reuse the layer-2 replay
with an independently authenticated layer-4 weight and inspect
propagation before considering a shared runtime implementation.

The [layer-4 native QKVZ replay](../../benchmarks/results/20261208-ie-026/packaged-layer4-qkvz-native-replay.json)
reconstructs the loaded checkpoint shards and reproduces all stock
output words for the 1,424 focal rows in both placements and ranks.
Single-row output differs from the independently rounded reference on
42 and 25 screened words on ranks 0 and 1. The separate reference
[certificate](../../benchmarks/results/20261208-ie-026/packaged-layer4-qkvz-certificate.json)
covers the 58 and 44 affected rows and includes one rational
adjudication. This establishes the repeated operation-family problem
at a second GDN site, while preserving the original stock results.

The [layer-4 QKVZ causal panel](../../benchmarks/results/20261208-ie-026/packaged-layer4-qkvz-causal.json)
preserves earlier canonical interventions and original stock QKVZ checks.
Disabled and no-op reproduce all four frozen responses and 1,165 unequal
layer-4 attention output rows. The certified substitution aligns all
1,424 layer-4 output rows and all sampled recurrence and normalized rows.
One Timestamp response differs from the frozen control. Layer 5 now
receives an exact full focal input and differs on 614 attention output
rows. Layer 6 begins with 578 unequal rows, so the evidence still cannot
assign it an independent failure. This is the second demonstrated GDN
QKVZ causal boundary. Extend the descriptor-scoped operation-family
controls before proposing a broader repair or qualification matrix.

The [layer-5 recurrence entry observation](../../benchmarks/results/20261208-ie-026/packaged-layer5-recurrence-entry.json)
preserves all four frozen canonical responses and the earlier authenticated
footprints. Both placements use the native chunk branch and restore
byte-identical focal initial state on both ranks. Packed QKVZ differs on
56 and 54 full focal rows on ranks 0 and 1. Differences reach Q, K and V
at the native recurrence call, while G and beta remain equal across all
1,424 owned rows. This adds a third GDN packed projection failure under
a matched input. These controls do not establish that the recurrent
operation is invariant under repaired Q/K/V inputs.

### Review of the shared wide projection policy

GDN QKVZ at layers 2, 4 and 5 repeatedly exposes the same class of packed
geometry dependence. Main QKV has a separate authenticated witness with
the same input width. The shared sealed row helper reproduces the tested
diagnostic interventions. It authenticates a particular request and
checkpoint and does not generalize to arbitrary production operands.

The [group-two screen](../../benchmarks/results/20261208-ie-026/packed-projection-mhm-screen.json)
removes the observed between-placement differences, but misses the
independent direct-rounding reference on both descriptors. The
[exact wide screen](../../benchmarks/results/20261208-ie-026/packed-projection-wide-exact-screen.json)
matches the independent panel and full owned reversal controls, at
roughly two orders of magnitude more isolated time than stock. Preserve
both under their respective experimental contracts. A practical next
arithmetic discriminator is a certified tighter interval around a fixed
accumulation schedule with bounded exact fallback. Gate the result on
complete independent panel equality, protected geometry and permutation
controls, adversarial cancellations, graph replay and measured cost.
Changing the accepted arithmetic contract requires separate review.

The exact packaged candidate has not passed integrated target-verifier,
sampled, TP1 or full serving qualification. Qwen3.8 native MTP retains a
repeatable greedy parity gap, and Flash-Next retains the fresh-input
queue fault. These are separately tracked limits. The default serving
policy and the paused Phase II qualification remain in place.

### MHM-004 live sealed dispatch

The [guarded PIECEWISE TP2 panel](../../benchmarks/results/20261208-ie-026/mhm004-sealed-serving.json)
runs the staged certificate inside the ordinary model forward at the
two sealed QKV and QKVZ sites. It admits the same pinned checkpoint,
request ownership, positions and exact stock operands first. All eight
invocations match the authenticated direct-rounding fixture and pass the
rejection check before mutating the owned rows. The four canonical wire
receipts and 22 rank/site receipts match the earlier reference-injection
panel exactly. The intervention covers the certified rows of one
synthetic owner, with no evidence of general held-out request admission,
end-to-end throughput, or deployment suitability.

The [fresh-prompt Eager TP2 experiment](../../benchmarks/results/20261208-ie-026/mhm004-heldout-serving.json)
binds independent held-out prompts to both loaded weight shards before
substituting either projection. Only the marked exclusive first prefill
uses certified arithmetic. The 20- and 21-token prompts match the prior
exact implementation at both sites for the full output tensors. The
240-token agent-style prompt passes staged admission and repeated
serving. Its independent exact comparison is still open. All modes
return the expected completion length and reproduce their own text.
The 20-token prompt changes wire text relative to stock, while the
other two match. The study checks determinism and timing. Task-quality,
speculative verification, graph serving and TP1 remain separate gates.

The [held-out PIECEWISE TP2 trial](../../benchmarks/results/20261208-ie-026/mhm004-heldout-piecewise.json)
passed the 20-token independent exact check for both projections on both
ranks, with four stock and four certified invocations per site and rank.
The panel stopped on the next marked request after weight identity and
prefill geometry guards raised. The remaining prompt sizes, broader
graph admission, and end-to-end serving qualification remain open.

The MHM certificate snapshot used by these trials sign-extends the
packed coarse L1 field in `bf16_digit_epilogue.py`. MHM-005 reproduced
a false admission when a K2048 norm exceeded signed 32-bit range.
Preserve the independently cross-checked cells as observations.
Uncross-checked outputs and the old snapshot's general certification
claims require requalification against the unsigned-width fix and its
constructed negative control before further adoption.
[Unsigned-width fix](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/commit/f6dccba03485ac2b3e6cfdbb65fc743b0056bee2)

The [Qwen3.8 prefill-only R4D control](../../benchmarks/results/20261208-ie-026/qwen38-mtp-prefill-only.json)
retains R4D prefill and exercises native MTP through its non-R4D decode
fallback. The four-row verifier still first differs at the layer-zero
GDN core at both matched positions on both ranks. Raw logits differ
there as well. The fallback matches 39 of 48 target-only output tokens
and 38 of 48 original MTP output tokens without exact wire agreement.
This rules out disabling R4D decode as a sufficient repair. Separate
convolution history and recurrence immediately before their first
divergence before choosing a kernel change.

The corrected unsigned certificate passed the isolated K2048 width
regression and repeated the independent eager TP2 checks at 20 and
21 tokens. The serving retry stopped on the 240-token exact arm because
the check retained its original 128-row diagnostic admission cap.
A staged change compares every candidate output word while keeping the
independent oracle batches at or below 128 rows.
[Partial serving evidence](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-heldout-partial.json)

The [bounded-oracle eager TP2 run](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-heldout-complete-eager.json)
matched the independent exact route for the entire 20-, 21- and 240-token
prefills at both sites on both ranks. All three modes repeated their
own wire text, and the 20-token case retained its stock-versus-certified
text difference. Median TTFT changes were +1.38, -0.10 and +3.08 ms.
All decode measurements used the unchanged stock decode path.

The [matched convolution split](../../benchmarks/results/20261208-ie-026/qwen38-mtp-convolution-split.json)
replays both frozen wires with bitwise-identical layer and verifier
evidence. At positions 14 and 26, Q, K and V all differ immediately
after causal convolution on both ranks despite matching QKVZ and gate
projections. The fresh comparison exactly reproduces the result from
the archived MTP trace. This localizes the observed mismatch ahead of
recurrence. The next passive control reconstructs the exact logical
window consumed by each row and authenticates convolution weights and
bias before comparing kernel arithmetic.

The first unsigned PIECEWISE attempt stopped before its first marked
projection because an auxiliary fixture package shadowed the installed
diagnostic package. The subsequent shutdown warning reported an
unadmitted one-row input padded to 20, after the primary import error.
That warning cannot establish the geometry of the original marked
prefill. The corrected retry keeps fixture-only modules outside the
service import path and checks the installed oracle imports before
submitting the panel. Graph weight reauthentication remains under test.

The [corrected PIECEWISE TP2 run](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-heldout-complete-piecewise.json)
passed independent exact comparisons at both projections, on both
ranks, for all three fresh prompts. Each mode repeated its own text
across three measured runs per prompt. Stock and certified graph wires
differed at 20 and 21 tokens and agreed at 240. Compared with eager,
the certified wire agreed only at 240. Stock also changed at 20.
Projection exactness has therefore been demonstrated for the scoped
graph callback. End-to-end graph/eager parity has not been established.
Whole-forward logits and state traces are required to attribute the
observed wire changes.

The [consumed-history replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-convolution-history.json)
reproduced both frozen wires and the previously captured verifier and
64-layer traces. At positions 14 and 26 both ranks read matching
three-token windows with matching convolution weights, bias and
current inputs. All three Q/K/V outputs still differ. This localizes
the measured mismatch to the causal-convolution computation between
the installed serial and R4D verifier routes under matched operands.
It does not identify the exact instruction responsible. Source shows
different SiLU expressions and there may also be accumulation or
compiler differences. An isolated exact-operand replay with the
installed Triton and R4D kernels should separate those effects before
testing a repair.

### Packaged experimental certified prefill

The [offline image receipt](../../benchmarks/results/20261208-ie-026/mhm005-packaged-prefill-build.json)
builds a self-contained numerical layer with
`upstream/vllm-qwen4-engram/Dockerfile.certified-prefill`. Use the
exact local `radiance-local:ie026-qsa-seal-fields` image recorded in
the receipt as `RADIANCE_NUMERICAL_BASE_IMAGE`. Build with
`--pull=false --network none`. The installer authenticates all three
vLLM hook sources and the preserved MHM arithmetic before installation.
No default image or Compose profile enables this route.

Set `RADIANCE_CERTIFIED_PREFILL_MANIFEST` and
`RADIANCE_CERTIFIED_PREFILL_SHA256` to the pinned rank/site weight
manifest and its digest only under the experimental profile. Marked
requests use the existing `ie026-mhm-stock`, `ie026-mhm-cert` and
`ie026-mhm-check` experiment identifiers. The package admits exclusive
first prefills at the established QKV and GDN sites on TP2. PIECEWISE
uses the existing live graph metadata seam. Rejected descriptors,
weights, or computed outputs fail before substitution. Unmarked
requests use stock. The package build and CPU admission controls
passed. The no-source-overlay GPU panel is staged and remains open.

The [CPU convolution comparison](../../benchmarks/results/20261208-ie-026/qwen38-mtp-cpu-convolution-models.json)
authenticated both private operand sets and reproduced all existing
wire and layer fingerprints. Ordinary FP64 and FP32 convolution-plus-SiLU
models matched all 20,480 observed R4D verifier words. The serial
kernel differed from these models in 10,767 words. Reversing or shifting
tap order, rounding each product to BF16, and bypassing SiLU did not
explain the serial output. This result narrows the discrepancy to the
installed serial path for the captured rows. It does not identify the
responsible instruction. A bounded native replay of both installed
kernels is staged with the captured layout and independent controls.

The first packaged GPU launch exited before model initialization. The
no-overlay launcher omitted the checkpoint bind when it removed the
source mounts, and vLLM treated `/model` as a repository identifier.
The corrected launcher restores the same read-only checkpoint, local
port and cache mounts as the control and checks the checkpoint config
before creating the container. The package image itself is unchanged.

The [packaged PIECEWISE TP2 evidence](../../benchmarks/results/20261208-ie-026/mhm005-packaged-prefill-tp2.json)
records independent exact checks at both sites on both ranks for all
three fresh prefills, without runtime source overlays. The stock arm
and the certified arm each reproduced their previously mounted graph
wire text at 20, 21 and 240 tokens. Each arm also repeated within the
installed image. Matched median certified-minus-stock TTFT was
+22.34, +1.09 and −0.01 ms. This covers the two installed prefill
hooks and their supported first-prefill geometry. TP1, active
concurrency, sampled parity, decode and verifier integration, and
downstream graph/eager state and logits remain open.

The [installed-kernel Qwen3.8 replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-native-convolution-replay.json)
exactly reproduced both observed convolution paths on both ranks at
positions 14 and 26, including the second row of the later verifier
partition. Each invocation matched all 5,120 output words. Compact
scratch kept original inner strides and consumed history. The split
therefore reproduces without the model or scheduler. A separate-output
and no-activation comparison can now distinguish the serial convolution
accumulator from the activation and in-place write behavior.

The [serial convolution controls](../../benchmarks/results/20261208-ie-026/qwen38-mtp-serial-convolution-controls.json)
reproduced the captured serial output with a separate output tensor.
Disabling SiLU still left 10,612 of 20,480 convolution-sum words
different from the rounded CPU FP64 model. The measured divergence
therefore precedes activation and survives removal of input/output
aliasing. This test does not identify which compiler operation or
kernel assumption causes the serial sum. Before trying a repair in
serving, compare a bounded R4D single-row call with the existing serial
state rewrite on these operands.

The archived Flash-Next admission control exposed a trace placement
defect during startup. The worker selected the V2 model runner, while
the first selective trace hook was mounted at the legacy runner path.
The unmodified V2 runner was captured and source-hashed from the exact
installed image. The staged retry moves only the narrow trace hook to
that selected runner and retains the archived N9 request, lease guards
and CUDA graph settings. The faulting fresh C# request remains excluded.

The [archived control on the legacy hook mount](../../benchmarks/results/20261208-ie-026/flash-next-archived-trace-legacy-control.json)
reproduced all three archived requests and the separately tagged N9
wire including logprobs. It recorded zero trace admissions and no queue
exception. This confirms a usable nonfaulting control and the need to
test the V2 hook before any fresh fault attribution.

The [V2 selected-region control](../../benchmarks/results/20261208-ie-026/flash-next-archived-trace-v2-control.json)
matched all three untagged archived wires. The tagged request reached both
workers for the 65-token prefill and first one-token decode step, but its
HTTP response timed out at 120 seconds and no trace file was recovered.
Admission alone does not establish a usable trace. Keep the fresh fault
replay gated on a nonfaulting archived request completing with its frozen
wire and attributable trace output. The observed timeout does not identify
a specific kernel or prove a device fault.

The [Qwen3.8 single-row R4D diagnostic](../../benchmarks/results/20261208-ie-026/qwen38-mtp-single-row-r4d.json)
used the existing checkpoint-backed operand replay on positions 14 and 26
on both ranks. Running the verifier convolution on one row matched all
20,480 stock verifier output words and preserved the stock serial
convolution's logical next state in all four cells. It changed 10,767 of
20,480 stock serial output words. This localizes a path to remove the
convolution geometry dependence. A serving candidate would change the
stock serial reference. Its downstream recurrent state, logits, held-out
prefills, and graph execution still require independent qualification.

The [packaged pre-sampler panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-prefill-score-comparison.json)
compared eager and PIECEWISE using the same image and two controlled
prompts. Within each arithmetic arm the initial logits and head inputs
were exact across execution modes. At the first decode row the head
inputs had already changed on both ranks. For the 20-token prompt,
stock emitted different second tokens across execution modes even though
the captured score argmax agreed. The certified arm emitted the same
eight tokens across modes on both prompts, with differing decode head
inputs and logits. Inside eager both arithmetic arms emitted the same
eight tokens per prompt despite different logits in all 16 rows. These
results distinguish raw score parity, selected token parity and head
input parity. They establish neither graph numerical equivalence nor a
sampler root cause. Inspect decode-side inputs and the steps between
pre-sampler capture and wire token selection before assigning causality.

Reanalysis of the retained score tensors resolved the apparent
argmax-to-wire discrepancy. For the 20-token stock witness, eager had
a unique maximum with a 0.375 lead, while PIECEWISE tied two tokens at
the top. Both modes emitted a maximal token in their own score row.
The eager winner was also maximal in PIECEWISE, whereas the PIECEWISE
winner was below the eager maximum. Stock versus certified PIECEWISE
showed the same tied stock row and a unique certified maximum with a
0.125 lead, selecting the other tied token. A single top-k index cannot
test equality of maximum sets. The evidence points to the decode score
change reaching a tie. Exceptional downstream token selection is
unsubstantiated. The first changed decode head input remains upstream
of score selection and still needs localization.

The [packaged decode boundary receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-decode-boundaries.json)
verified each observer arm against all four original response records and
96 original head/score rows. The first stock decode step scheduled one
real row in both modes, with physical extent M1 in eager and M20 in
PIECEWISE. The first observed difference on both ranks was layer 0's
MLP output. Layer entry, attention input and attention output were
exact there. This brackets the first observed difference between the
attention output and MLP output. The intervening HyperConnection mix,
routing and expert operations still need separate measurement. Graph
execution and physical batch extent vary together in this comparison.

The [layer-zero MLP interval receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-decode-mlp-interval.json)
narrows the difference to the MLP HyperConnection combine-and-mix. Its
focal residual, attention output and injection inputs are exact on both
ranks. Its focal output fed into the MLP differs on both ranks. The
observers preserve the original four response records and all 96
head/score rows in each mode. This result precedes routing and expert
execution. It does not identify a particular HyperConnection operation
or separate padding from graph execution. Match against the prior
HyperConnection witness and trace the internal stages before proposing
a candidate.

The [internal HyperConnection receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-decode-hc-internal.json)
preserved both frozen score/wire panels. At layer 0 the combined state
and normalized focal operand matched, while the down projection's
low-rank output already differed before SiLU on both ranks. This is
the same first differing operation family as the earlier Flash-Next
shape witness. It uses different layer and batch geometries. No kernel
identity or exact accumulation order was measured here. A replay with
the verified normalized row and the installed checkpoint weight needs
to cross physical M1/M20 with eager/graph execution before attributing
the difference to shape alone.

The [checkpoint-backed stock projection replay](../../benchmarks/results/20261208-ie-026/qwen4-stock-hc-projection-factorial.json)
recovered both frozen serving outputs on each rank. Within each of M1
and M20, eager and graph replay matched bit-for-bit. Increasing physical
extent from M1 to M20 changed one of 256 low-rank BF16 words on each rank
in both execution modes. Physical batch geometry suffices to reproduce
this isolated discrepancy with stock arithmetic. This result does not
quantify its downstream effect in isolation or prove a particular
device kernel or reduction order.

The [single-word causal intervention](../../benchmarks/results/20261208-ie-026/qwen4-stock-hc-word-causality.json)
replaced only BF16 word 66 at the authenticated layer-zero focal projection
on both ranks. Both no-op arms matched the original boundary and score
panels. The substitution preserved the observed upstream stages and the
three nonfocal controls. It broke the second-token stock PIECEWISE tie
in favor of the eager token and matched the first five eager tokens
before diverging on token six. Head inputs and scores already differed
from eager at the second token. This establishes causality for the
first token disagreement in this witness. Exact decode parity remains
open, and the intervention is a diagnostic with no serving adoption.

The [existing exact backend screen](../../benchmarks/results/20261208-ie-026/qwen4-hc-exact-screen.json)
covered K8192/N256 with authenticated M1/M20 and an independent-peer M20
control on both rank devices. Existing exact fused and tiled arithmetic
matched all 41,984 independent rounded-reference words in aggregate.
Both preserved the focal digest across geometry and peer changes, and
full outputs across row reversal and two graph replays. The independent
integer oracle also rounded the causal word to the stock M1 value.
At authentic M20 the faster exact tiled path took 0.287–0.290 ms versus
0.042 ms stock on this isolated screen. These measurements concern one
projection. All-layer decode cost and serving parity remain unverified.
The packaged certified prefill contract stays restricted to K2048.

The [computed exact owned-row serving witness](../../benchmarks/results/20261208-ie-026/qwen4-hc-owned-exact-serving-witness.json)
replaced the frozen one-word write with the existing exact tiled
projection using pinned checkpoint weights. The authenticated single
PIECEWISE decode row matched the original substitution in all four
wire receipts, 96 head or score rows, and 48 internal snapshots across
both ranks. This verifies the computed route reproduces the diagnostic
intervention. It does not widen the admission scope or establish
multi-request scheduling, sustained cost, or full eager parity.

The [live Qwen3.8 intervention](../../benchmarks/results/20261208-ie-026/qwen38-mtp-single-row-live.json)
changed layer-zero serial convolution at positions 14 and 26 only. At
position 14 the focal convolution inputs and recurrent-entry evidence
matched the retained MTP trace, and the candidate reproduced the
verifier's Q/K/V convolution words. The core, output and full logits
still differed on both ranks. The natural candidate matched the first
28 archived MTP tokens, versus 13 for original target-only, while the
full 48-token wire remained different. Position 26 had matching local
convolution operands but a different observed history or recurrent
entry against MTP, so it cannot independently establish recurrence
causality. The next discriminator is an isolated recurrence comparison
with validated identical initial state, Q/K/V, decay and beta, rather
than enabling the convolution change by default.

The [matched-state Qwen3.8 recurrent replay](../../benchmarks/results/20261208-ie-026/qwen38-mtp-recurrence-replay.json)
reproduced the live serial output and next state exactly on both ranks.
R4D at one and four rows reproduced the frozen verifier output and
matched its own next-state result across widths, using the same
authenticated entry and operands. The installed packed decoder
explicitly rounds sigmoid beta through the input dtype. Its output
matched the rounded-beta FP64 control exactly on both ranks. R4D's
next state instead tracked the unrounded control to relative L2 below
9e-8, and its output matched that control exactly on rank 0 and to
1.5e-6 on rank 1. This supports a beta precision contract difference
ahead of any remaining reduction-order effects. A same-kernel
single-expression discriminator can measure whether changing only
the packed beta rounding reproduces the verifier output and state.

The [same-kernel beta discriminator](../../benchmarks/results/20261208-ie-026/qwen38-mtp-unrounded-beta.json)
removed only the packed decoder's beta cast in the isolated overlay.
Its output then matched the independent unrounded control bit-for-bit
on both ranks. Against R4D the output was exact on rank 0 and differed
by relative L2 1.50e-6 on rank 1. Next-state disagreement with R4D fell
from 3.96e-4 and 2.18e-4 to 6.87e-8 and 3.71e-8, respectively.
Beta rounding explains the dominant difference at this witness.
Residual differences remain under the exact gate. The beta cast change
is diagnostic and does not change the installed contract.

The [packaged natural eager panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-natural-paired.json)
paired two fresh prompts, two temperatures, two repetitions and both
stock/certified arms. Separate streaming pairs measured request cost.
All 24 calls produced both installed projection receipts on each rank.
All temperature/arm combinations repeated exactly within their own arm.
Stock and certified returned the same greedy coding token sequence
with different scores. The sampled coding case diverged at output index
26, and both reasoning settings at index 8. The lexical checks matched
across arms, with one unmet coding keyword in both. These short checks
do not establish semantic or coding quality equivalence.
Median TTFT ranged 107–112 ms and output throughput 15.7–16.0 TPS,
at two streams per arm per prompt. This small eager single-request
panel does not support a serving speedup claim or a wider context gate.

The [packaged TP1 stock control](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-tp1.json)
used one verified gfx1201 device, a 2,048-token configured limit, FP8
KV and disk-backed Engram with no general CPU weight offload. Both
short prompts repeated token IDs, text and scores under greedy and
fixed-seed sampled requests. The streaming runs produced about 27.1
output TPS with 107–113 ms TTFT. The TP2-certified manifest and
canonical QSA owner were unset. This verifies TP1 stock portability
within the short profile. The result does not establish TP1 certified
dispatch or a matched tensor-parallel speed comparison.

The [packaged device-prefix gate](../../benchmarks/results/20261208-ie-026/qwen4-packaged-device-prefix.json)
passed all three TP2 eager stock prompts at 8,715 input tokens. Each
cold request and primer reported zero cached tokens, and each resumed
request reported exactly 4,352 cached tokens. The gate observed one
multi-block suffix iteration within budget and required exact output
IDs, text and finish reason. Certified prefill and canonical QSA were
inactive. This covers the packaged stock device-cache path and leaves
experimental cached dispatch and host/NVMe restoration separate.

The [Flash-Next host trace negative result](../../benchmarks/results/20261208-ie-026/flash-next-archived-host-trace-stop.json)
kept the three untagged archived wires exact while requesting only CPU
operator events from PyTorch. Both profilers entered and exited the tagged prefill,
but the worker rejected the resulting event count under the
16,384-event guard. The request returned HTTP 500 without a usable
trace. The guard error did not preserve the count or distinguish
zero events from overflow. A shorter, independently admitted trace
can retain that information. The fresh faulting request remains gated.

The [paired first-decode receipt](../../benchmarks/results/20261208-ie-026/flash-next-first-decode-trace-stop.json)
records 4,325 CPU events on each rank for the one-token step. The
tagged response timed out after ROCm asynchronous signal warnings,
so this attempt failed the exact wire fidelity gate. The installed
PyTorch source selects Kineto even without requesting device events.
A separate legacy profiler explicitly selects CPU state and captured
an unchanged CPU add in the pinned image. Its [archived serving fidelity](../../benchmarks/results/20261208-ie-026/flash-next-legacy-cpu-fidelity.json)
passed at one observed decode step, with 4,324 host events per rank
and exact output IDs, text, stop and finish reasons, and logprobs.
Device-kernel attribution remains open. The diagnostic endpoint was stopped,
and the original experimental profile passed health and streaming
inference after the timed-out attempt.

The [Qwen3.8 layer-three matched attention receipt](../../benchmarks/results/20261208-ie-026/qwen38-mtp-layer3-attention-live.json)
preserves both unmarked controls, the previous marked target-only
response, and the frozen MTP response. At position 14, layer outputs
0–2 are exact on both ranks and layer 3 differs. The packed QKV
projection, its input, and focal inputs to the attention core match.
The core output differs on both ranks before the output projection.
The diagnostic isolates the first unequal observed boundary, with
logical FP8 cache history and kernel arithmetic still to distinguish.
The previous serving image passed restoration and released the lease.

The [paired packaged objective-answer holdouts](../../benchmarks/results/20261208-ie-026/qwen4-packaged-answer-holdouts.json)
tested four fresh tasks twice per arm under eager TP2. Both installed
projection sites produced receipts on both ranks for each of the
sixteen calls. Both arms were repeatable within each task. Certified
answered three of four tasks exactly and stock answered two of four.
The two-answer numerical difference in the receipt comes from
repeating the same C# null-coalescing question. Both missed the
checked-conversion question. This panel supplies a bounded task
comparison, with too few independent prompts for model-quality
equivalence or superiority. Certified request wall-time medians
were higher on all four tasks, with two measurements per arm.
The run did not isolate kernel warmup or match completion lengths
for a performance claim.

The [packaged stock native MTP3 panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-mtp.json)
used the same eager TP2 package and two natural prompts from the
target-only panel. Eight unmarked requests across greedy and fixed-seed
sampling produced 122 draft rounds, 366 proposed tokens, and 132
accepted tokens (36.1%). The certified projection receipt directory
remained empty. Each task and temperature repeated within MTP.
Both greedy token sequences matched target-only, both fixed-seed
sampled sequences differed, and returned scores differed in all four
comparisons. This qualifies dispatch and within-mode repeatability at
the measured geometry. The strict target-only parity gate remains
open. A fixed seed across different decoding algorithms also does not
establish equality or inequality of their sampled distributions.

The [stock FULL-decode control with native runtime telemetry](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-full-telemetry.json)
passed health, model discovery, chat, reasoning, tool calling and
streaming on the repaired packaged image. In the separate measured
window it recorded 248 one-row FULL decode iterations and eight eager
prefills. Four task-and-temperature cases repeated their full
returned ID and score fields and matched the archived eager fields.
No speculative proposals or certified projections executed. The
[matched stock graph-cost panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-stock-graph-cost.json)
records a throughput increase for the same single-request geometry,
with the measured bounds and reproduction in the
[performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#r-p55-stock-one-row-full-decode-on-the-repaired-qwen4-package).
Both leases restored the original experimental image and released
the GPU lock. These results cover captured stock decode with one
active row and eager prefill. They leave peer scheduling,
speculative parity, and combined certified graph admission separate.

The [packaged certified-prefill FULL panel](../../benchmarks/results/20261208-ie-026/qwen4-packaged-certified-full-holdouts.json)
extended the isolated TP2 holdouts to the explicitly enabled one-row
stock decode bypass. All sixteen corresponding eager responses matched
their returned wire and score fields. Both projection sites produced
receipts on both ranks. Native telemetry recorded sixteen eager
prefills and 58 unpadded one-row FULL iterations. The fixed answer
checks remained at three of four certified and two of four stock.
The guarded run restored the prior endpoint and released its lease.
This panel used target-only execution throughout. Marked grouped
verification, active peers, and cached-suffix certification remain
outside the qualified contract.

The [TP1 paired natural panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-natural-paired.json)
tested 49- and 58-token prompts using eager isolated target-only
execution, two repeats per arithmetic arm and temperature, and fixed
seed 125. All eight task/temperature/arm combinations repeated their
token IDs, text, and returned logprobs exactly. Stock and certified
scores differed in all four comparisons. The first differing token,
indexed from zero, was absent for greedy C# and appeared at 26 in
the fixed-seed sampled C# case. For transaction retry it appeared at
index 1 at both temperatures. All 24 requests recorded both prefill
projections on rank 0. Keyword checks are screening evidence only.
A fixed seed and two prompts cannot establish distributional parity.

For the 48-token streaming comparisons, stock and certified median
TTFT were 108 and 113 ms on C#, and 104 and 112 ms on transaction
retry. Both arms were near 27 output TPS on either prompt. These
two timing repeats per arm do not establish a performance win.

After the isolated server is healthy, reproduce the request panel and
authenticate its receipts using the same scratch directory mounted
by the installed projection observer. The client requires an unused
output path and runs the two temperature arms in ABBA order.

```sh
python3 benchmarks/results/20261208-ie-026/check_qwen4_packaged_natural.py "$RUN_ROOT"
python3 benchmarks/results/20261208-ie-026/assess_qwen4_packaged_natural.py "$RUN_ROOT" --tp-size 1
```

Run the assessor with read access to the observer's rank file. A
TP1 receipt must contain exactly rank 0. The TP2 mode requires both
ranks and authenticates both sites on each rank.

The [matched TP1 FULL-decode panel](../../benchmarks/results/20261208-ie-026/qwen4-certified-tp1-natural-full.json)
used the same package, requests, seed, and arithmetic settings. The
native scheduler reported all 24 eager prefills at their expected
prompt lengths and all 872 unpadded single-row FULL decode steps.
Within each of the eight task/temperature/arithmetic combinations,
the returned IDs and logprobs matched the eager receipt. Text and
score repeatability was checked within each mode. This compares the
same arithmetic contract across graph modes and does not eliminate
the differences between stock and certified prefill. The original
runner's pinned assessor failed to normalize rank keys after reading
JSON. The corrected assessor verified the retained capture without
rerunning inference.

### Grouped Qwen4 prefill qualification boundary

The opt-in TP2 package now has stable scheduler-owned focal placement
for fresh, complete eager prefills. The 15-token solo and two-request
controls matched within each mode. At 128 input tokens, the two
certified projections independently matched their numerical reference
while the full response scores still varied with batch shape. The
peer response stayed exact. See the [short witness](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-solo-parity.json)
and [held-out counterexample](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-heldout128.json).

The held-out diagnostic isolated three distinct projection sites:
layer-zero HyperConnection down, layer-zero shared-expert gate/up,
and layer-one PLE KV. Each had identical operands and unequal stock
results between M128 and M256. Sealed exact substitutions preserved
unchanged peer responses and restored the corresponding local
boundaries. Greedy tokens still differed in the final integrated
diagnostic. These substitutions establish causal evidence at their
measured sites. Serving promotion still requires matched token and
score evidence under normal admission, graph replay, cache
restoration, speculative verification, and sustained workload gates.
[Joint PLE replay](../../benchmarks/results/20261208-ie-026/grouped-certified-prefill-ple-causal.json)

For the next packaged cache test, distinguish producer and consumer
identity. The installed grouped guard requires two complete uncomputed
prefills, and the existing cached-marker receipt starts with a stock
producer. Neither run establishes what a certified producer wrote or
which request consumed it. Start with one exact certified producer
and one consumer, using the maintained
[verifier state-lineage validator](../../benchmarks/conformance/src/qwen_r9700_lab/verifier_state_lineage.py).
Require the actual producer identity, focal logical span, state and
cache fingerprints, and an unchanged peer. Pair the read with a fresh
recompute and retain stale-producer and foreign-owner negative controls.
Keep speculation separate until this eager producer/consumer check is
graded. The 15-token geometry can validate fresh row ownership only.
The measured native cache profile uses 2,176-token hybrid blocks and
reuses two blocks (4,352 prefix tokens). The installed certified
prefill admits at most 512 rows and rejects a
second multi-row prefill. No certified request has been shown to produce
a reusable block under that profile. First inspect the live hybrid cache
geometry for a supported smaller block that fits the certified prefill
bound. If none exists, qualify explicit chunk continuation or a larger
bounded producer before attempting a certified cache hit. Preserve the
128-token counterexample for the broader numerical gate.

The installed platform sizing code for the archived cache test requires
each attention page to hold the largest recurrent-state page and
aligns the cache block to the attention kernels and prefill checkpoint
boundaries. The recorded 3.82% recurrent-page padding at 2,176 tokens
puts the unaligned capacity floor near 2,096 tokens for those page
formats. A smaller launch flag alone cannot fit that profile within
512 certified rows. Treat a different page format as a separate cache
qualification. The same-profile paths to investigate are certified
chunk continuation or a bounded producer spanning at least one
effective hybrid block.

The existing exact cross-check already partitions rows in groups
of 128. The serving callback currently prepares its staged workspace
for the entire focal row span. A one-block diagnostic can reuse the
same BF16 descriptors and cap temporary allocation by tiling focal
rows, keeping each output's full K reduction and the authenticated
weight view. Compare tiled and untiled outputs at the already admitted
geometries before using that route at a block boundary. Then verify
both projection receipts and the actual cache write for the larger
request. This isolates cache readiness from the separate problem of
carrying certified state across scheduler chunks.
