# Failure families

Classify the first observed difference before selecting an intervention.
Use the [known-issue registry](../known-issues/README.md) for exact
descriptors, revisions and limits.

| Signature | First discriminator | Retained witness |
| --- | --- | --- |
| Arithmetic changes with physical rows or packing | Freeze weights and focal operands; independently vary total rows, owner slot and peer values while recording actual dispatch. | [GDN projection](../known-issues/GDN-PROJECTION-STOCK-001.md), [HC-up](../known-issues/HC-UP-PLACEMENT-001.md), [MoE shared expert](../known-issues/MOE-SHARED-PLACEMENT-001.md). |
| Gate operands differ after exact decoder boundaries | Bind pre-normalization operands to the previous boundary and compare the normalized and returned residual outputs separately. Verify weight offset and cast order. | [GemmaRMSNorm shape dependence](../known-issues/RMSNORM-BATCH-SHAPE-001.md). |
| Reference differs even though the runtime is repeatable | Compare historical bits, high-precision accumulation and direct rounding separately. Check the rounding midpoint, product exponent bounds and whether an intermediate cast changes ties. | [Packed QSA certificate](../../benchmarks/results/20261207-ie-025/qsa-packed-rounding-certificate.json). |
| Captured execution fails where eager succeeds | Freeze input shapes and separate capture, replay and eager callback stages. Observe live query spans and slot mapping at the callback. Distinguish graph faults from profiling or graph admission failures. | [Engram PIECEWISE](../known-issues/ENGRAM-PIECEWISE-001.md), [QSA PIECEWISE width](../known-issues/QSA-PIECEWISE-WIDTH-001.md). |
| Selector or recurrent state changes downstream | Compare raw Q/K, cutoff and selected indices before recurrence. At the recurrent boundary compare carried state/cached slots and the inputs produced before restoration. | [QSA K placement](../known-issues/QSA-K-PLACEMENT-001.md), [layer 15 to layer 16 propagation](../../benchmarks/results/20261207-ie-025/qsa15-gdn16-propagation.json). |
| Outputs change only across ranks or with restored state | Verify each rank's local operands and pre-reduction output. Compare post-reduction output separately. For restore, retain the transfer receipt, source cache contents and clean device-only reference. | [Shared-down collective](../../benchmarks/results/20261207-ie-025/shared-down-tp2-live-collective.json), [restoration backlog](../maintenance/QWEN4_PHASE_II_BACKLOG.md). |
| Greedy tokens agree while full logits differ | Compare each committed token's predecessor history and compare head and logits on each surface. Exclude divergent histories from exact comparisons and report them explicitly. | [GDN TP1 live factorial](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-factorial.json). |
| GPU memory-aperture fault | Record the earliest failing stage and queue error. Restore the guard endpoint, reproduce on the exact unmodified base, and vary one launch condition before proposing kernel fixes. | [IE-026 matched base](../../benchmarks/results/20261208-ie-026/base-startup-control.json). |

A kernel symbol or host operator name can narrow a suspected path. Use
matched native dispatch and operand evidence to attribute the arithmetic.
Treat absent layer or stage observations as gaps in the trace.
