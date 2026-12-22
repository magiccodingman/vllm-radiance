# Numerical diagnostics

Use the [validation workflow](../maintenance/VALIDATION_WORKFLOW.md) to select source checks, reproduce numerical differences and test a private deployment through rollback.

See the [numerical assurance guide](../numerical-assurance/README.md) for the investigation playbook and qualification matrix.
[Radiance Conformance](../../benchmarks/conformance/README.md) is the maintained
diagnostics package. Its distribution, Python namespace and path are stable
because sealed workers, the isolated uv environment, the test registry and
historical commands depend on them. The D7 bundle contains source-bound
research workers. Serving performance scripts and machine-readable performance
receipts have a separate home under [benchmarks](../../benchmarks/README.md). The [performance catalog](RADIANCE_PERFORMANCE_CATALOG.md) records measured improvements and applicability limits.

| Tool | Use and limits |
| --- | --- |
| [Diagnostic contract](../../benchmarks/conformance/src/qwen_r9700_lab/diagnostic_contract.py) | Source bindings, declared boundaries, exact trace comparison and forced-token adapter contract. Requires complete declared coverage for a forced-token comparison. |
| [State frames](../../benchmarks/conformance/src/qwen_r9700_lab/conformance_state.py) | Private bounded operand/state capture and offline comparison. Store public aggregate receipts separately. |
| [D7 workers](../../benchmarks/d7-repair/README.md) | Dense Qwen3.8 serial versus speculative tape, corpus, GDN and execution-mode probes. Native execution requires the historical ROCm/vLLM 0.28 source and ABI. |
| [Flash-Next !37](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/37) | Historical live fidelity, projection replay and state tracing with tiered runtime bindings. Reviewed source at `ed891fb21a1003262da9b51537da2fb4be616e87`. |
| [Numerical corrections](../NUMERICAL_CORRECTIONS.md) | Prior sampling and GDN mechanisms, with applicability and regression links. |

Run from the checkout root:

```sh
python tools/radiance.py test conformance
uv sync --project benchmarks/conformance --group dev
uv run --project benchmarks/conformance pytest benchmarks/conformance/tests -q
```

Before extending the harness, review historical evidence for the failure
mechanism and verify which model and dispatch paths the relevant gate exercises.
Use the existing comparator and witness format when their contracts apply.
For a new witness, record image and source hashes, checkpoint identity, exact
input tokens and logical state, rank, dtype, shape, stride and dispatch. Include
a matched reference, a known failing control, and the first differing boundary.
Separate absent or ambiguous observations from compared values. Run raw capture
and hardware replay only in a suitable qualification window. Register the
cheapest permanent reproducer under the [testing policy](../maintenance/TESTING_POLICY.md)
and keep expensive investigation runs independently selectable.

Use the [Phase II diagnostics audit](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/f52b5c884e1404470fc85174b9c0d0b77ae36ac3/docs/maintenance/QWEN4_PHASE_II_DIAGNOSTICS_AUDIT.md)
and [batch-shape issue RAD-NUM-001](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/f5da24a903f3d5b4b336f82af787ace645bc40c1/docs/known-issues/RAD-NUM-001.md)
for the paused Qwen4 investigation. Its scratch overlays are diagnostic controls.

The Qwen4 historical HC-up importer and replay are available as
`python -m qwen_r9700_lab.qwen4_hc_frames --help` and
`python -m qwen_r9700_lab.qwen4_hc_replay --help`, with the package
on the Python path. Import requires trusted local tensor captures and
PyTorch. Run native replay inside the same pinned ROCm image, supply
the image SHA-256, and mount the private frames read-only. The
[historical FP8 receipt](../../benchmarks/results/20261206-ie-003/historical-hc-up-sealed-replay.json)
checks both stock outputs before substituting the reference target
span into the other batch's actual peer geometry. Original target
operands differed. The isolated geometry comparison uses identical
injected operands and cannot establish forced-token or AMD MXFP4
serving parity.

For an opt-in checkpoint-backed geometry regression, add
`--expect-stock different` to the sealed HC replay command on the
original AMD 1,418/8 or official FP8 1,737/1,738 negative controls.
The gate requires exact stock agreement with each captured output,
the expected stock geometry mismatch, and exact invariant-geometry
and single-row controls. Use `--expect-stock exact` for a known
stock-positive fixture. See the
[AMD receipt](../../benchmarks/results/20261206-ie-003/amd-hc-down-sealed-replay.json)
for rank and frame digests. The gate requires explicit private frame
paths, the recorded image and one R9700. It is not an ordinary CPU CI
test or a full-model serving gate.

See [Qwen4 native forced history](QWEN4_FORCED_HISTORY.md) for bounded
native probing and checkpoint-backed vocabulary/GDN examples.
Select the hardware-only HC and GDN witness gates with
`python tools/radiance.py test qwen4-numerical-diagnostics --dry-run`.
These entries require private input frames and a pinned image. They
are excluded from automatic CPU CI and release profiles.

## Stock contradictions and canonical references

Start with the [numerical known-issue index](../known-issues/README.md) for
previously authenticated failure signatures and their scope boundaries.

Use the [invariance screen](../../benchmarks/conformance/src/qwen_r9700_lab/invariance_screen.py)
to classify stock evidence within a pinned operation descriptor and rank. A change
between two geometries is a stock contradiction only when the compared operand
fingerprints match. Missing comparison cells, unmatched operands, and consistent
observed stock each have different implications. Retain both stock outputs and
the historical oracle before introducing a descriptor-scoped canonical reference.

For a concrete witness, use the [IE-025 layer-15 seal and receipts](../../benchmarks/results/20261207-ie-025/README.md).
BF16 QSA indexer Q and K were separately classified stock-inconsistent at M2846
and M2853 with matching focal operands on both R9700 ranks. The direct-reference
intervention restored the measured selector boundary and downstream layer-16
state. The full verifier still diverged at layer 20, and the canonical baseline
logits changed relative to stock. Keep these scope boundaries when reviewing a
candidate. Operation-level candidate timings, residual serving behavior, and
reference policy remain separate evidence. The
[exact policy registry](../../benchmarks/conformance/src/qwen_r9700_lab/numerical_policy_registry.py)
still requires target-preserving evidence and matching observed dispatch before
it admits a replay contract.

For a packed QSA fixture, retain the rank-local operands in private scratch
and use the [projection seal](../../benchmarks/conformance/native/stock_order/seal_qsa_projection_panel.py)
to authenticate checkpoint weights, logical placement, the two packed
geometries and the frozen full-verifier control. Publish only the seal, digests
and sanitized results. The
[operation panel](../../benchmarks/conformance/native/stock_order/qsa_exact_operation_panel.py)
replays the pinned weights and authentic packed inputs on one physical GPU at
a time, comparing stock against its captured outputs and the candidate against
directly rounded FP64. Count errors for full input and reversal before recording
timing. Require changed and restored graph replay at M8 and record memory and
latency separately. Repeat on a different layer or workload before claiming
transfer. A second layer within a shared request provides distinct operands and
weights while leaving independent serving-request coverage open.

The [IE-025 review](../maintenance/IE025_NUMERICAL_ASSURANCE_REVIEW.md)
maps the independent canonical reference, repaired graph, live cutoff,
performance evidence, and outstanding transfer boundaries.

### Reusing the IE-025 workflow

1. Freeze the installed stack, dispatch, weights, inputs, one-row oracle
   and stock outputs. Use [historical tools](QWEN4_FORCED_HISTORY.md) for
   authenticated histories and private state capture.
2. Run the shared [stock classifier and reference comparison](../../benchmarks/conformance/src/qwen_r9700_lab/invariance_screen.py)
   per descriptor and rank. Verify the operands exactly before comparing
   batch shapes. Keep coverage failure and unmatched history visible.
3. Use the [independent arithmetic routines](../../benchmarks/conformance/src/qwen_r9700_lab/linear_policy_evidence.py)
   only for their admitted formats and exponent bounds. Compare with
   historical one-row stock separately. A direct BF16 rounding certificate
   can coexist with a contradictory stock result.
4. For a causal experiment, repeat under the same image and overlays,
   flip one intervention, and compare the captured owner range and all
   requested workload identities. The [QSA matched-toggle assessor](../../benchmarks/conformance/native/stock_order/assess_qsa_peer_geometry_toggle.py)
   applies these rules to the QSA fixture. Reuse the verifier comparison
   for other architectures and adapt their own capture and owner checks.
5. Validate held-out operand values independently from held-out geometry.
   Keep selector decisions, GDN state, full verifier digests, output
   tokens, timing and operational scope explicit. Use the exact dispatch
   registry for target-preserving contracts. Keep independent canonical
   contracts in the research workflow pending review. Register the
   cheapest stable regressions and preserve expensive receipts for
   qualification.
