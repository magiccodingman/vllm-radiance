# Investigation playbook

1. Pin the image, runtime, model and exact request. Save logical positions,
   physical rows, rank, strides, dtype, dispatch and the consumed state.
   Keep raw captures in authorized private scratch. Publish digests and
   aggregate receipts.
2. Reproduce without probes. Introduce the smallest observer and require the
   same committed history and output before trusting intermediate values.
3. Find the first differing boundary on matched history. A later recurrent,
   selector, cache or collective difference may be propagated. Compare
   producer and restored state separately, and rank-local tensors before and
   after a collective. Record unmatched generated histories separately.
4. Hold operands fixed and vary one dimension at a time. Use peer/order and
   physical owner controls, then test separately held-out operands and
   geometries. Compare graph replay with eager using actual live metadata at
   callback boundaries.
5. Replay the isolated operation with the historical oracle and independent
   arithmetic. Test direct rounding where staged rounding could differ.
6. Test a minimal causal intervention with an unchanged control, a no-op
   substitution and a wrong scope or wrong row negative control. Measure
   downstream states, full logits and committed wire. Record first divergence
   and the boundary beyond which the evidence does not generalize.
7. Measure paired cost after correctness. Archive rejected approaches with
   the observed failure and pivot when the results rule out a hypothesis.

Start with `python tools/radiance.py test pr`. Inspect selectable diagnostics
with `python tools/radiance.py test qwen4-numerical-diagnostics --dry-run`.
Use the [conformance runbook](../../benchmarks/conformance/README.md) and
[diagnostic guide](../diagnostics/README.md) for historical workers and native
capture. Only run the hardware checks in a guarded lease with the bound
fixture, image and expected negative control.

## Adaptive research review

At each decision milestone, record the hypothesis, exact numerical
contract, cheapest useful falsifier, valid results, and unknowns.
Operation exactness, installed admission and serving qualification
require separate evidence. If local passes repeatedly fail to transfer,
review the missing interface or shared mechanism before testing
another individual layer. Review observed dispatch, request ownership,
state lineage and observer wire fidelity before attributing a
difference to arithmetic.

Record timing separately for startup, load, compile, graph capture,
request execution, offline analysis, waits, and recovery. Only compare
per-phase timings with matching boundaries. Record how many attempts
produced usable decision evidence. Keep cold and resident-instance
controls separate and preserve negative results and original inputs.

Reuse pinned workers or build artifacts when image, checkpoint,
runtime options and device identity match. Require fresh request
ownership and observed cache behavior. An unchanged process does
not by itself prove that two requests have independent state.
Prefer compact deterministic receipts and CPU or rank-local checks
before reserving a full tensor-parallel window.

Reassess the strategy at unexplained performance regressions, observer
fidelity failures and repeated low-yield tests. Escalate proposed
changes to numerical contracts, hardware, scope or release behavior
with measured alternatives and the smallest next discriminator.
