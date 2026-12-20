# IE-006 numerical execution audit

This audit uses the AMD Quark MXFP4 Qwen4 image, the original TP2 natural
failure, and the sealed captures from IE-003 through IE-005. Exact
token, text, and finish comparisons remain the acceptance criteria.

## Historical combined strategy

[Flash-Next !37](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/37)
still contains both [R6](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/10dc95c/docs/TIERED_F2_FIDELITY_R6_STATUS.md)
and [R7](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/a3fa60e/docs/TIERED_CANONICAL_PROJECTION_R7_STATUS.md).
Its current recovered head and historical qualification revisions are distinct.
R6 selected the processed BF16 weight and installed library epilogue at M1 as
its per-row contract. GDN output uses
`db37cd482dab89ee03019c1c7ef058fc2131f781`, extended coverage uses
`332d7a94de73fe6374d03c83ca5c9816942940f3`, HC-up uses
`167451f08b5729f71851dbb8d72563c160e49073`, and sparse router logits
before top-k use `318fc60ef8f1d47e43e3f46a75b8bcf218199050`.
The router test is `a581d0f7812d5fa3ecedd7aebd4adb9aaaf206d1`.
Library selection by itself had failed. The combined R6 source
`3f4ac3bc5cf0fede57c78868bac99f4b5942caca` passed F2 5/5 and 18/18,
F0 9/9 and 18/18, F1 5/5, and strict JSON. The alternative blended
profile regressed F1 by 10.96%, so R4 was retained.

R7 `ed891fb21a1003262da9b51537da2fb4be616e87` retained the R6
QKVZ, GDN output and 48 sparse router loops. Only HC-up passed the
strided-row candidate across M1–512 and both cards. At M512 the HC-up
microbenchmark dropped from 5.94–6.08 ms to 2.66–2.75 ms. These are
Flash-Next results. Qwen4 uses different projection geometry and needs
separate arithmetic and dispatch qualification.

[Dense DFlash-7](https://github.com/magiccodingman/vllm-radiance/pull/11)
uses the research implementation at
`cc789bdc8e22f26ee913b8940b1e3d658334e260` and merge
`b6a039949cddea30141ada16790baf427eea0556`. Its compiled forced
replay passed 10,000 positions and 23 prefills. The eager/compiled
boundary was tracked separately. The maintained worker replay, state
stages, and stock-M1 arithmetic profiles remain in
[benchmarks/d7-repair](../../d7-repair/README.md). Their operator ABI
is pinned to vLLM 0.28. Radiance's sealed boundary replay and natural
failure tools carry the transferable controls.

## Qwen4 defect and dispatch matrix

| Family | Evidence | Disposition |
| --- | --- | --- |
| GDN output | IE-004 isolated checkpoint row. Rank 0 first changed at M5, with zero differences under the canonical M1 operation. Peer rows were repeated, so this is isolated geometry evidence. | Aggregate with other BF16 projection cases. Layer-8 GDN's earliest live discrepancy remains a boundary to localize. |
| HC-down | IE-003 sealed AMD Qwen4 actual operands, M1418/M8, one difference per rank, 0.03125 maximum. Existing invariant kernel and M1 were exact between shapes. | Independent geometry effect. An isolated invariant result alone does not establish target preservation. |
| HC-up | Historical Flash-Next witness reproduced 11 differences, removed by M1 and the existing invariant control. R7 exact strided implementation applies to its measured shape. | Platform prior. Qwen4 HC-up needs its own independently aligned checkpoint witness. |
| QSA | IE-005 first live mismatch at layer 3. Same QKV, query, selector, sparse attention, and gated projection input at decision position. Two changed BF16 projection values on rank 1 with actual M2/M8 peers. CPU FP64 agrees with rank-1 M2 and M1. | Independent projection effect on this witness. Layer-3-only M1 was rejected after it changed 4/8 original target outputs and left cross-mode parity at 4/8. |
| Vocabulary | IE-004 actual rank-local M1/M4 and forced geometry. Stock differed by 45 and 39 elements. A generic invariant path removed cross-geometry differences and changed 42 and 36 values versus stock. The installed stock-M1 forced route instead preserved the original target in eight captured positions and removed seven divergences. | Keep baseline preservation separate from invariance and from natural serving parity. |
| Reduction | IE-005 sum of captured native local QSA products reconstructs both live reduced outputs exactly. | Reduction is excluded as the source for that witness only. |
| Router and MLP | Flash-Next exact-input result showed stable expert IDs with BF16 router logit/weight drift. Current Qwen4 native RDNA4 W4A16 route is distinct. | No independent Qwen4 router fault inferred from Flash-Next or from a changed upstream input. |
| Recurrent/cache | IE-005 matched six entry tensors at position 12297. The earlier layer-8 full output boundary still differed. Prior sealed receipt had no authoritative convolution or verifier post-acceptance recurrent state. | Real layer-8 convolution and recurrent consumer state must be resolved separately. |

The measured roles support a common geometry-sensitive BF16 arithmetic
class. They do not establish a single faulty kernel or authorize global
replacement. The stock-target-compatible policy is operation-dependent.
Use fixed processed operands and distinguish stored output baseline,
installed M1 and FP64 oracle, portable invariant arithmetic, and
shape-specific optimized invariant dispatch. vLLM's published
[batch-invariance support](https://docs.vllm.ai/en/stable/features/batch_invariance/)
does not list gfx1201. The RDNA4 [skinny control](https://github.com/vllm-project/vllm/pull/72063)
retains the separate SWMMAC branch in the reviewed diff. The proposed
[HC kernels](https://github.com/vllm-project/vllm/pull/72088),
[GDN batch invariance](https://github.com/vllm-project/vllm/pull/45819)
and [shared recurrence](https://github.com/vllm-project/vllm/pull/60033)
are relevant research leads. None was imported in this audit.

## Native convolution guard and stop

The selected layer-8 natural target preserved both wires and decision
telemetry with the probe on. The actual convolution reader's pre-kernel
window was captured at positions 12297 and 12298 on both ranks. The
verifier reached the real speculative Triton convolution call. Its compact
slot replay retained the production pool strides, so the scratch span
exceeded the 16 MiB per-tensor cap on both ranks. The worker terminated the
diagnostic request before reference state was written or the injected native
consumer ran. A small logical element count can still span a large storage
range with holes. No claim is made about convolution causality, recurrent
injection, TP post-reduction effects, or whether the negative control
changes output.

The next bounded experiment should preflight the scratch span before
allocation, compact the slot stride while preserving the inner convolution
layout, and first require uninjected replay to match the live native
consumer. Then inject the same-position captured window and the wrong-position
negative into separate scratch copies and require probe-off/on natural
fidelity. Extend the same method to the native recurrent consumer only once
the recurrent slot/offset and dtype are independently bound. Capture and
replay use of past and future-position controls must remain distinguishable.

No new combined serving repair was run after this guard. The previous
isolated QSA repair remains rejected and the original strict gate remains
open.

## Compact replay and operation-family evidence

The bounded retry qualified native layer-8 convolution and recurrence
injection on both ranks with the actual M8 verifier wave and its original
peer. The compact backing spans were 147,456 bytes for convolution and
9,437,184 bytes for recurrence. Uninjected output reproduced the live
native operators bit for bit in all four checks. Reference substitution
changed one owner row per rank for convolution and all four owner rows
per rank for recurrence. Both wrong-position and stale controls responded
and all peer rows remained exact. The convolution stale input came from the
previous prefill row's real projected history. The recurrent stale input
came from the request's prefill-entry physical state at position 10880.
Probe-off/on preserved original serving telemetry. These show real
state sensitivity under frozen native operands. They do not yet identify
the upstream producer that caused the state to differ or prove a
post-projection/post-TP serving repair.

The separate native projection sweep reused the AMD checkpoint and saved
GDN and HC-down operators. Both ranks reproduced the original stock
captures. For HC-down, the installed invariant control simultaneously
cleared the geometry mismatch and preserved the measured stock target.
The recovered R7 zero-stride BMM did neither for this HC-down shape. On
rank-0 GDN at M8, the generic invariant and R7 controls reached exact
between-shape local results but changed two and three values respectively
versus stock target. A single library row changed three. This separates
native stock-M1 dispatch from generic library M1 and from FP64.
Timings in the receipt are warmed single-op GPU events and do not
establish serving cost.

Previously archived Qwen4 device-resume runs independently showed
shared-expert divergence and router-logit divergence on the older pinned
image. Correcting shared-expert projections exposed router logits/weights
as the first remaining difference in eight observations, with expert IDs
intact. Combining both diagnostics yielded 16/16 matching component
observations and 8/8 paired device checks in that older workload.
The current DFlash2 gate still requires its own matched evidence.

## Combined target-preserving natural gate

The original strict four waves were repeated with layer-3 QSA M1 and
stock-M1 vocabulary on the verifier only. The target stayed on its
original implementation and matched 8/8 original outputs. Cross-mode
parity stayed at 4/8, with 4/4 target and 3/4 verifier repeatability.
The first disagreement remained at 12298 (13 versus 198), with a raw
top-two margin of 0.25 in each arm. No repaired profile was selected.
The state replay now supplies a more directed next discriminator than
expanding projection overrides: follow the first differing layer-8
state producer at the actual prior prefill/acceptance boundary.

The older saved Qwen4 HC-up M1737/M1738 witness replayed under its original
pinned image. R7 strided BMM matched between geometries and preserved the
measured stock target row, but it took 3.54 ms for the M1738 batch versus
0.121 ms stock and 0.156 ms installed invariant. This comparison uses
the stock and invariant paths as timing controls. It does not measure the
old Flash-Next per-row loop or imply that the old Flash-Next speedup
transfers to Qwen4.
