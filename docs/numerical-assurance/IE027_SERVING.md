# IE-027 practical serving candidate

A12 is suspended at 7df0c1c932b43e7a853fbee6d86491c599d3209d.
The two-line worker edit stays in its original worktree. No replay outputs
are inputs to this candidate.

## First package

The [R46 inventory](IE026_A08_INTEGRATION.md) still applies to the base.
The added operation is the R52 competitive block selection and traversal
order. The previous observer, indexer mount and position-specific replay
are excluded. The package leaves the switch off by default. Set
`RADIANCE_QWEN4_QSA_ORDER=1` before worker import for the corrected arm.
Only the AMD 2048-token / compression-4 selection path is eligible.
Prefill ranks visible scores with stable ties. Decode retains membership.
Both visit competitive blocks in logical order. No grouped projection
certificate is enabled. Grouped state ownership and projection corrections
remain separate integration questions.

Use a local base tag resolving to
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`.
From the repository root with BASE set to that verified tag:

```bash
p=upstream/vllm-qwen4-engram
docker build --network none --build-arg RADIANCE_NUMERICAL_BASE_IMAGE="$BASE" \
  -f "$p/Dockerfile.ie027" -t radiance-local:ie027-order .
docker run --rm --network none -v "$PWD/$p:/case:ro" --entrypoint python3 \
  radiance-local:ie027-order /case/test_qsa_order.py
```

Initial ai-deploy image ID
`sha256:bc04b1d0947b9bb6ef72669a1e45245ae98dc6725fddbe7db446f979a23447da`.
The installer and four CPU fixtures passed against the base. Actual graph
dispatch, correctness and serving performance await live comparison.
