# New model and hardware onboarding

1. Record checkpoint provenance, verify every indexed shard and compare the
   model config against the installed architecture registry. Record runtime,
   compiler, driver, GPU PCI identities, and actual quantization backend.
2. Inventory arithmetic and stateful operators that can share a qualified
   descriptor. Keep candidate coverage explicit for architecture, dtype,
   layout, graph, TP, placement and dispatch. When a dimension changes,
   replay the matching historical witness before transferring the contract.
3. Start with native eager, device-only cache and a bounded natural workload.
   Add graph, speculative verification and paged or recurrent restoration
   one at a time with authentic operands and matched histories. Confirm
   which requests actually executed simultaneously. Verify structured
   outputs and tools on the normal serving entry point.
4. For a changed reference, carry both stock outputs and the historical
   one-row oracle into the review. Validate mathematical fidelity, exact
   invariance and bounded model quality separately. Document cost and
   preserve passing unrelated gates.
5. Register the stable lightweight reproducer, preserve protected GPU
   fixtures, and update the [qualification matrix](MODEL_QUALIFICATION.md)
   and [known-issue registry](../known-issues/README.md). Request release
   review only with evidence for the installed target profile and rollback.

Use [the regression suite](REGRESSION_SUITE.md) when checking a driver,
compiler or kernel upgrade. Test future architectural seams with the
same evidence format even when their model-specific hooks differ.
