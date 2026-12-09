# Diagnostic harness

Radiance Conformance owns the evidence contracts. Native workers under
`benchmarks/conformance/native` instrument a pinned runtime or replay
authenticated operands. Keep architecture-specific capture and injection
at those entry points. Reuse the shared package for custody, comparison
and report generation.

| Boundary | Maintained implementation |
| --- | --- |
| Evidence custody | [Diagnostic contracts](../../benchmarks/conformance/src/qwen_r9700_lab/diagnostic_contract.py) bind manifests and private files. [State frames](../../benchmarks/conformance/src/qwen_r9700_lab/conformance_state.py) carry bounded native state. |
| Request history | [Native forced history](../diagnostics/QWEN4_FORCED_HISTORY.md) describes causal target replay. [Natural telemetry](../../benchmarks/conformance/src/qwen_r9700_lab/natural_telemetry.py) binds observations to emitted token IDs. |
| Arithmetic and dispatch | [Invariance screening](../../benchmarks/conformance/src/qwen_r9700_lab/invariance_screen.py) distinguishes stock contradictions, exact invariance and independent accuracy. [Linear policy evidence](../../benchmarks/conformance/src/qwen_r9700_lab/linear_policy_evidence.py) includes direct-rounding BF16 references. |
| Controlled intervention | [Ownership helpers](../../benchmarks/conformance/src/qwen_r9700_lab/projection_ownership.py) bind live positions to scheduled requests. [Reference bundles](../../benchmarks/conformance/src/qwen_r9700_lab/qsa_reference_bundle.py) require authenticated geometry, rank, operand and result evidence. |

The [sealed projection row helper](../../benchmarks/conformance/src/qwen_r9700_lab/sealed_projection_rows.py)
supports the repeated GDN QKVZ and main QKV causal tests. Keep scheduler
ownership, graph admission, rank and fixture file authentication in the
caller. The helper checks native stock output, BF16 operands and the
loaded checkpoint digest before substituting only certified rows. Use
`python tools/radiance.py test qwen4-numerical-diagnostics` with the
conformance CPU test environment. The synthetic test checks that rejected
admissions leave the entire output intact.

Run from the checkout root:

```sh
env PYTHONPATH=benchmarks/conformance/src python -m unittest discover \
  -s benchmarks/conformance/tests -p test_qsa_reference_bundle.py
python tools/radiance.py test qwen4-numerical-diagnostics --dry-run
```

Reassess the held PIECEWISE QSA comparison from retained guarded runs.
Use the original read-only scratch directories and the same revision of the
assessor. The arguments are the substitution-off and sealed-on run
directories. Each run must have its target manifests and private wire
receipts. Publish the aggregate only.

```sh
env PYTHONPATH=benchmarks/conformance/src python \
  benchmarks/conformance/native/stock_order/assess_qsa_peer_geometry_toggle.py \
  "$QSA_SUBSTITUTION_OFF_RUN" "$QSA_SEALED_RUN"
```

The [receipt](../../benchmarks/results/20261207-ie-025/qsa-peer-geometry-matched-toggle.json)
identifies the frozen image and manifest hashes. It is sufficient to
inspect results without scratch access. Replaying hardware requires
the original workload fixture and exact bound model and image. Check the
[regression suite](REGRESSION_SUITE.md) for selecting lighter CI coverage.

The [shared helper packaged replay](../../benchmarks/results/20261208-ie-026/packaged-shared-projection-rows.json)
replaces the duplicate admission and copy code for the main QKV and GDN
QKVZ interventions. In the pinned TP2 diagnostic image it reproduces
all four frozen canonical response receipts and all 22 rank/site
receipts, plus the attention substage comparison. The supported claim
is equivalence to the individually verified interventions on their
recorded descriptors. Untested projection sites still require an
authenticated fixture and exact stock and independent references.

## Recoverable BetterBench evidence

The pinned BetterBench launcher records completed requests and stage
results under `betterbench/receipts` in the run directory. The original
CLI still selects, runs and scores the workload. Treat the receipt
directory as private run evidence. Stage records can include the same
diagnostics as the original result. A resumed experiment uses a fresh
run directory and fresh cache controls.

Inspect receipts without a Python environment containing BetterBench.

```sh
python benchmarks/bin/run_betterbench_receipted.py RUN_DIR/betterbench/receipts summarize
```

The index verifies receipt digests and distinguishes a complete run
from a failed or interrupted run. Request counts include warmups.
An interrupted suite has no final performance score. A completed suite
with failed requests must still be reviewed against its acceptance
criteria. SHA-256 checks detect corruption and do not authenticate
adversarial rewrites of the evidence store.

[A10 synthetic transport demonstration](../../benchmarks/results/20261208-ie-026/a10-betterbench-receipt-demo.json)
compared the pinned CLI with and without receipts. Both finished the
four measured requests, and SIGTERM preserved three completed requests
in an otherwise incomplete run. This was a CPU loopback test.
