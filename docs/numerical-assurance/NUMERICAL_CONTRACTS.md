# Numerical contracts

| Contract | Required evidence |
| --- | --- |
| Stock-compatible | Reproduce the exact frozen stock reference for the declared inputs and geometry. Verify observed dispatch and downstream target histories. |
| Canonical exact | Demonstrate contradictory stock outputs on identical operands. Freeze both stock controls and the historical one-row oracle. Certify reference bytes independently, require exact invariance, and report downstream effects and matched cost. |
| Approximate invariant | Declare the arithmetic and a numerical error budget up front. Measure invariant behavior and independently score error and model quality. Preserve exact gates on features that require them. |
| Diagnostic only | Record the bounded hypothesis, scope, observation fidelity and cost. Preserve the ordinary execution contract. |

Bind admission to the installed image and code, actual checkpoint weights,
architecture, operation and tensor layout, dtype and quantization, graph
mode, rank and TP, and observed geometry and dispatch. Validate allocation
and operand ranges before an alternate route. Unsupported descriptors may
remain on stock when the requested policy permits that behavior. An explicitly
required canonical contract must reject when its evidence requirements fail.
Record fallback or rejection so an operator can identify the executed path.

The [exact policy registry](../../benchmarks/conformance/src/qwen_r9700_lab/numerical_policy_registry.py)
requires observed dispatch and target preservation for stock-compatible replay.
The [QSA bundle loader](../../benchmarks/conformance/src/qwen_r9700_lab/qsa_reference_bundle.py)
provides scoped research admission for distinct canonical and stock histories.
A packaged experiment must preserve that distinction. Production adoption of
different arithmetic requires management review.

## Prefix-cache ownership across arithmetic contracts

A cache hit reuses previously computed state. The current request
marker describes dispatch intent and cannot authenticate the arithmetic
that produced that state. Treat the producer arithmetic, the consumer
arithmetic, and replay geometry as distinct parts of a cache contract.

In the measured Qwen4 TP2 package the hybrid block was 2,176 tokens and
the certified initial prefill was limited to 512 unpadded rows. The
marked single-row cache probe primed only stock blocks. It confirms
stock reuse at that boundary, including exact parity with an
unmarked cache-hit request, and does not exercise cached state produced
by a certified projection. Cold and resumed stock logprobs differed
even though generated tokens agreed. Keep both baselines when
qualifying future replay. See the
[cache probe receipt](../../benchmarks/results/20261208-ie-026/qwen4-packaged-cached-marker.json).

Before extending the certified profile to cacheable spans, identify
the cache hash and ownership seam for the pinned runtime. Verify that
requests cannot silently consume state from another arithmetic
contract, including when tokens match but the producer differs. A
candidate must exercise stock-to-stock, certified-to-certified and the
two cross-contract directions, with verified hit or miss telemetry.
Compare the restored FP8 cache, recurrent and convolution state, and
subsequent logits and wire fields. An explicit mixed contract requires
its own evidence. Admission markers or equal generated token IDs alone
cannot establish equivalence.
