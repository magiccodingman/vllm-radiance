# Experimental BF16 projection backend

The offline gfx1201 API prepares a validated descriptor and allocates
reusable output and scratch before graph capture. It is a research API.

Import `Arithmetic` and `Descriptor` from
`qwen_r9700_lab.bf16_backend_contract` and `PreparedProjection` from
`benchmarks/conformance/native/bf16_experimental_backend.py` via the native
script directory on the Python import path. Prepare a plan with fixed
weights, M, and the explicit arithmetic descriptor. Warm its `run` method
before capture. Use the same input storage for graph replays. Read or copy
the plan-owned output before reusing it, and use each plan serially on the
same stream.

| Policy | Admission and arithmetic |
|---|---|
| Exact tiled | Finite BF16 with admitted tile and signed merge range. Exact integer K128 partials and one BF16 ties-to-even conversion. |
| Exact fused | Finite BF16 with whole-dot product exponent span at most 63 bits. Exact integer dot and one BF16 ties-to-even conversion. |
| Dual WMMA | Finite BF16 domain. Fixed FP32 accumulation over two contiguous K halves, with 128-column tiles. |
| Group two | Finite BF16 domain. Fixed FP32 WMMA groups with compensated merge, using 64-column tiles. |

The two exact policies mark rejected cells with raw BF16 word `0x7fc0`.
Their admission rules differ, so a caller must not replace rejection with
a result from another policy. The approximate policies require finite inputs
from the caller and make no promise for other inputs. Each policy retains
its arithmetic across M. No packing, runtime conversion, hidden workspace
allocation during execution or automatic fallback is used by the plan.

Run `benchmarks/conformance/native/bf16_backend_smoke.py` with
`PYTHONPATH=benchmarks/conformance/src` in the guarded gfx1201 environment,
using the explicit physical GPU UUID mask. The smoke covers all supported
representative M values, changed/reverted graph inputs, exact-oracle
agreement for the synthetic fixture, and rejection handling.

## Explicit HC K128 schedule

`Schedule.HC_K128_ALIGNED` is an opt-in schedule for the group-two
policy at N256/K8192 with 256-byte-aligned input and weight starts.
The API rejects other descriptors and misaligned operands. Selection
does not depend on M. This replaces the two K64 steps within each
compensated group with a single K128 tile inside the same kernel.

Run `bf16_group_schedule_equivalence.py CHECKPOINT_ROOT` to compare the
full output matrices with the established schedule and rerun with
`--stress-only` for seeded wide-exponent, permutation and cancellation
controls. Offset-address results and other projection shapes are retained
as negative performance controls. This is empirical equivalence on the
tested gfx1201 compiler stack, not a guarantee across compiler upgrades.

## API qualification panel

Run `bf16_backend_qualification.py CHECKPOINT_ROOT --phase exact` and
repeat with `--phase approximate`. The panels cover HC attention down,
full GDN output, packed QSA Q/K and the full shared gate. Both phases
compare M1/2/4/8/32/128/256/512/1418 and repeat selected sizes on offset
addresses. The HC K128 schedule runs only on aligned addresses.
Explicit workspace rejection is recorded before allocation. The exact
routes also undergo a cross-tile cancellation and rejection control
that demonstrates why their admission domains cannot be silently
substituted. Timings include both eager and captured launches, with
three warmups and five synchronized batches of three event-timed calls.
The counts compare seeded rows against an independent integer oracle
and whole matrices under graph replay and permutation. Inputs are
synthetic activations paired with real read-only checkpoint weights.

## FP8 and MXFP4 design boundary

The prepared API currently admits only BF16. A future quantized descriptor
would identify each operand encoding, the accumulator and output format,
the layout and axis of scales, the K reduction order, and the rounding and
rejection policy. Treat OCP and FNUZ FP8 as separate encodings. Declaring
only E4M3 or E5M2 leaves the treatment of exceptional values and zero
ambiguous. Validate gfx1201 instruction and software support for the exact
encoding before considering a native path. [HIP low-precision types](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/low_fp_types.html)

For MXFP4, describe the E2M1 payload, the 32-element K block and its E8M0
scale before decoding either input. Scale-block axes and stored layout are
part of the descriptor. An independent reference can decode the payload
and scale into signed integers with binary exponents, combine the products
exactly, then perform the declared final rounding. The BF16 GPU accumulator
limits cannot be reused until product range and merge headroom have been
derived for that descriptor. FP8 paths with external tensor or block scales
also need the oracle to include those scales. [OCP MX format specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

A native candidate would fix the scope of activation quantization to each
row or declared K block. It would keep the same scale semantics, arithmetic
and output contract across decode, verifier and prefill. Compare the same
encoded operands and scales under permutations, broadcast or strided
layouts, and changed graph inputs. Report quantization error against the
unquantized BF16 operands separately from the kernel's error against the
encoded-value reference. Include clipping, rounding ties, underflow,
reserved scale encodings, packing cost and fallback rejection. No routed
quantization implementation or performance claim is made here.

## Controlled downstream replay

Run `bf16_approx_hc_propagation.py CHECKPOINT_ROOT --prepared` to use the
same backend plans as the API tests. Compare M1 and mixed M1418, eager
and replay, then apply the same BF16 SiLU and M1 up projection to each
down-projection result. This isolates the effect of changing the down
projection on the two checkpoint HC subgraphs without inferring live
model or token behavior.

## Prepared certified routes

The same `PreparedProjection` API accepts
`Descriptor(CertifiedArithmetic.STAGED, n, 2048)` and
`Descriptor(CertifiedArithmetic.SPARSE, n, 2048)`. The staged
descriptor couples the full K128 center and ordinary certificate.
The sparse descriptor couples the eight-product center, low-digit
bound and sparse correction. The caller cannot select these
stages independently through the prepared API. Both remain
explicit research choices with no runtime selection policy.

The geometry is M1–1424 and N64–6144 in multiples of 64.
`fallback_capacity` optionally sets the number of retained
ambiguous cells. `extend_fallback=True` explicitly selects exact
repair through exponent span 100. By default, capacity is
bounded to one sixteenth of the output count (with a 32-cell
floor capped by geometry) and fallback uses span 63. Capacity
overflow and unresolved outputs retain 0x7fc0. The descriptor
checks workspace before allocating, including prepared static
weight digits and metadata, and excludes the returned output.
Prepared weights must stay immutable. A graph retains the
captured input storage; separately submitted eager inputs do
not change its pointer.

Run `bf16_backend_smoke.py --certified` in the existing guarded
environment. GPU verification covered M1, M8 and M1424 for both
descriptors, checking exact focal words, graph replay, eager
input replacement, documented workspace and fallback policy.
The original prepared backend smoke passed as well.
[Certified receipt](../../benchmarks/results/20261208-mhm-005/prepared-certified.json) ·
[Existing descriptor regression](../../benchmarks/results/20261208-mhm-005/prepared-legacy.json).

`Descriptor(CertifiedArithmetic.COMPACT, n, 2048)` is the prepared
workspace variant. It binds the full nine-product center to
tile-adaptive int32 storage, the corresponding outward interval,
and exact sparse fallback. Unlike the memory-screen comparison,
the prepared plan owns only its own compact center plus tile
metadata. Prepared fallback options and rejection rules are shared
with the two other certified choices. The
[three-route smoke receipt](../../benchmarks/results/20261208-mhm-005/prepared-all-certified.json)
checks focal correctness, input storage, and fallback controls.
