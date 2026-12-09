# Generalized numerical assurance continuation

[IE-026-A11](https://docs.google.com/document/d/1is2cs1kCfRejqum9Z9mqqIggKJPkKliZx40TsD_7N1U/edit)
continues from the checkpoint merged by [!109](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/109).
This draft restores the exact opt-in Docker recipes, implementation and
installer checks from [!106 at R48](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/tree/01f9a5af3852516a1112d3fda46dd74002d95a00)
for research. Production Dockerfiles, registered overlays and default
flags retain the checkpoint settings.

1. Observe the runtime width-three DFlash2 verifier with stock arithmetic.
   Correlate scheduler request identities, logical token positions,
   physical row/slot mappings, graph and rank, and state producers.
   Compare frozen observer-off/observer-on wires and test rejection of
   wrong-owner and stale producer evidence before changing admission.
2. Reproduce the historical and current AMD stock timings on the exact
   pinned profiles. Use A/B/B/A, equal warmup and disjoint receipts,
   and isolate target verification, draft acceptance and host waits
   before selecting any optimization.
3. Apply independently validated operation-family controls, including
   the retained Qwen3.8 all-layer checkpoint when appropriate. Leave
   Flash-Next and broader Phase II scoped to their existing review gates.

The [A08 inventory](IE026_A08_INTEGRATION.md) gives the current admission
limits. Four grouped verifier rows remain unsupported by the existing
certificate. Archive compatibility, independent arithmetic, speculative
parity and task quality have separate acceptance gates.
