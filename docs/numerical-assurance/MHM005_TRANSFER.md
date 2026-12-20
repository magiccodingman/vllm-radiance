# MHM-005 transfer into IE-026

[A03](https://docs.google.com/document/d/18zkMS4tzhhC5O3BY39BeuagpJ9L-76I5icnzJYAD7IA/edit)
continues the existing IE-026 scope. Keep the original stock and
independent direct-rounding references. The research review head is
`bd12372c60945a5b024e1fe5c3e6370f41e19552` ([CI 17595](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/pipelines/17595)).
The measured code is `fb4f10c3162ad9490f759a0a9fd2622bc4ca741b`.
Use the pinned [catalog], [descriptor API], [certificate evidence], and
[device receipts] for the source, command and negative controls for each
row below. Their device measurements use prepared surrogate activations.

| Finding | Applicable scope and evidence | Disposition and next check |
| --- | --- | --- |
| P14 | K2048 GDN QKVZ and main QKV, M1424. K128 nine-product versus K32 improved 2.779 → 2.223 and 2.130 → 1.644 ms on matched surrogate operands. | Primary corrected prepared control for authenticated replay. Preserve the failed eight-product and grouped schedule as controls. |
| P15 | Exact M1, exponent-span guard, 56.1 and 43.9 µs on surrogate GDN and main QKV. The tested staged route wins from M2. | Separate diagnostic/decoding candidate. Check accepted and rejected authenticated rows, then verifier and live costs. Do not switch numerical contracts at M2. |
| P16 | Narrow sparse fallback, rectangular certificate, K-loop and prepared layout comparisons. | Retain exact rejection/capacity cases for the staged API. Keep unsuccessful K-loop and weight layouts as reproducible negatives. |
| P17 | Exact binary16 partial products pass the arithmetic screen and lose complete-operation timing. | Reference only. No serving import on the present evidence. |
| P18 | Native gfx1201 FP8 partials and exact externally scaled FP8 oracle. Hybrid 0.655 ms versus 0.298 ms direct integer in the prepared M64/N128/K2048 case. | Preserve both encoding/scale controls and direct integer reference. Hybrid remains a diagnostic. Live FP8 dispatch and quality unqualified. |
| P19 | Exact E2M1/E8M0 packed AMD weights with BF16 activations. Includes staged/fused, wave, column, malformed scale and graph controls. | Quantized oracle for Quark W4A16 qualification on admitted checkpoint slices. No implication for dynamic activation quantization or routed serving. |
| P20 | Exact W4A4 using identical prepared activation codes and E8M0 planes. Scratch-free fused M64/N256 improves matched staged exact timing at K512/K2048. Compact scratch regresses K2048 graph time. | Preserve staged and fused oracle, scale rejection and graph checks. Defer runtime adoption pending authentic encoding, route and live TP evidence. |
| P21 | Tight L1/L∞ omitted ninth-product bound and selective exact reconstruction. Ordinary M1424 improvements of 2.251 → 2.110 and 1.487 → 1.405 ms. Exponent stress increases latency. Identical magnitude summaries yield zero and 512 repairs. | Explicit workload-scoped candidate following robust K128. Compare actual rank repair distributions, graph and serving costs. Reject magnitude-only or shape-only selection. Apply unsigned L1 correction before using any certified route. |
| P22 | Adaptive compact int32 center plus tile shift. Saves 32.7 and 23.2 MiB of per-plan tensors at M1424 with near-neutral timing. Fixed compression increases repairs. | Explicit memory option. Qualify identical output and observe actual device/process memory under matched live admission. Keep fixed compression as a negative. |
| P23 | Integer center accounts for 66–72% of principal kernel time on ordinary M1424 surrogate workloads. Split diagonals and stronger wave hints regress, including spills. | Profile the authenticated robust control before proposing a different center formulation. Retain complete unprofiled timing separately from trace attribution. |
| R14/R15 | Unsigned coarse L1 width, adjacent packing widths, cancellation, overflow, underflow and nonfinite isolation. | Port applied and counterexample reproduced on ai-deploy in both operand orientations. Revalidate authenticated replay and preserve capacity/rejection controls. |
| Wide repair and full-range oracle | Signed 128-bit repair through span 100 and bounded 544-bit full-range K2048 oracle for M≤8/N≤64 through span 506. | Keep explicit offline choices with one final BF16 rounding. Preserve default span-63 rejection and test saturation, cancellation and nonfinite cases before use on live traces. |

## Certificate custody

The earlier MHM-004 source remains immutable. The unsigned correction
supersedes the old diagnostic certificate for future qualification.
Previously cross-checked words remain historical observations. Old
uncross-checked claims require fresh evidence. Corrected eager and
PIECEWISE TP2 runs completed the independent 20/21/240-token
projection tests. Graph and eager generated different text on some
cases. They remain separate serving contracts pending logits and state
localization. The current authenticated replay uses the same private
operands, frozen hashes, rank controls and exact references.

[catalog]: https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/bd12372c60945a5b024e1fe5c3e6370f41e19552/docs/diagnostics/MATRIX_HAIL_MARY_PERFORMANCE_CATALOG.md
[descriptor API]: https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/bd12372c60945a5b024e1fe5c3e6370f41e19552/docs/diagnostics/MATRIX_HAIL_MARY_EXPERIMENTAL_BACKEND.md
[certificate evidence]: https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/bd12372c60945a5b024e1fe5c3e6370f41e19552/docs/diagnostics/MATRIX_HAIL_MARY_CERTIFIED_ARITHMETIC.md
[device receipts]: https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/bd12372c60945a5b024e1fe5c3e6370f41e19552/benchmarks/results/20261208-mhm-005/final-verification

The [corrected authenticated replay](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-authenticated-projection.json)
completed both descriptors on both ranks. Its non-timing receipt exactly
matches the earlier replay, including independent arithmetic, changed
peers, graph restoration, offset geometry, M1 fallback and capacity
rejection. This revalidates the measured authenticated panel after the
width correction. It does not certify inputs outside the admitted
descriptors or erase the counterexample to the earlier implementation.

| Carried certificate copy or route | Disposition |
| --- | --- |
| Read-only !107 native source and initial authenticated replay | Preserve unchanged. The corrected replay used an explicit driver override with both pack and interval fixes and matched the independent authenticated reference. |
| Original sealed causal replay and held-out eager/PIECEWISE mounts | Preserve as signed-width historical receipts. Corrected held-outs passed their projection checks. Repeating the sealed forced/natural matrix requires separately replaying its frozen owner and peer geometries. |
| First corrected eager and graph attempts | Both loaded the corrected arithmetic. They stopped before completing qualification because an auxiliary package shadowed the installed reference. Keep those failures as packaging evidence. |
| Current corrected eager/PIECEWISE and sealed replay input sets | Bind only the corrected pack and epilogue. The prepared MHM-005 comparison uses the immutable measured source rather than the old copied modules. |
| Default image and optional packaged canonical QSA layer | Neither includes the MHM certificate. The mounted research overlays must not be treated as installed package qualification. |

Before opening a lease, check the launch manifest and import path.
Preserve old source and data mounts as read-only evidence. The next
sealed replay uses a separate run directory and the same protected
oracle inputs, wrapped by the existing restoration and memory guards.

The first authenticated prepared comparison completed rank 0, then
stopped during rank-1 graph capture. PyTorch reported an empty graph
and Triton rejected a pointer on the capture stream. The old staged
driver already bound its capture stream to the weight device. The
prepared comparison now applies the same explicit device-local
warmup, stream wait and capture sequence. The failed attempt retained
no complete aggregate and cannot qualify either rank. The reference,
workloads and audited source remained pinned for the retry.

The [rank-local prepared comparison](../../benchmarks/results/20261208-ie-026/mhm005-authenticated-prepared.json)
passed all three corrected contracts at M8 and M1424 on authenticated
GDN and main QKV for both ranks. Each contract reproduced the independent
exact outputs and passed graph reversal, changed peer and restoration.
Sparse improved M1424 GDN eager on both ranks but delivered no
consistent graph or main QKV advantage. Compact reduced prepared
workspace by about 33.37 MiB for GDN and 25.03 MiB for main QKV.
Nine-product stays the robust comparison control. These isolated
operation measurements establish no serving or TP collective effect.

The [unsigned sealed serving replay](../../benchmarks/results/20261208-ie-026/mhm004-unsigned-sealed-serving.json)
matches all eight independent certified projection invocations, four
frozen wire responses and 22 rank-local site receipts. The result
exactly reproduces the earlier sealed receipt. This revalidates its
explicit TP2 PIECEWISE owner, descriptor and two peer geometries.
The certificate was mounted intentionally for this test. Packaged
MHM dispatch and broader serving parity remain under qualification.

The [authenticated M1 screen](../../benchmarks/results/20261208-ie-026/mhm005-authenticated-exact-m1.json)
passed 150,528 exact output-word comparisons across 28 rank/site rows.
The measured rows had no rejection. Separate span boundary fixtures
preserved the reserved rejection word. Both devices passed changed
input and graph restore controls. Median narrow versus staged eager
latency was 55–58 versus 76–81 µs for GDN and 44–45 versus 72–74 µs
for main QKV. These data support a separate exact M1 candidate, without
automatic geometry-based admission or a serving throughput claim.
