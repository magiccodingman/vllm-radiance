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

## First observation boundary

In AMD stock image
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`,
the installed `vllm/v1/worker/gpu/model_runner.py` has SHA-256
`b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57`.
Its `prepare_inputs` emits worker-order request IDs and CPU query
offsets. The logits gather takes a suffix of each query span, using
draft counts plus the model's bonus-token count. Record proposed
and admitted drafts separately. The padded tail sits outside those
spans. Use the [row validator](../../benchmarks/conformance/src/qwen_r9700_lab/verifier_row_ownership.py)
to reject a foreign owner, padded row or prompt-only row before
interpreting a capture.

`prepare_attn` derives per-group slot mappings from request indices,
query offsets and positions. It does not identify the arithmetic that
produced the selected states. Trace the cache-manager allocation and
reuse plus the Mamba block copy path independently. The installed
`vllm/v1/worker/mamba_utils.py` has SHA-256
`5817fa9505704a781dc487b1cf13626898519c1abc4ff4c1737932a939ff17c2`.
Capture producer identity and a block generation or equivalent
lifetime proof before interpreting a matching physical slot as matching
state. The CPU row checks do not admit grouped execution or establish
state lineage.
