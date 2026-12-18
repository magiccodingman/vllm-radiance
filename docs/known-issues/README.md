# Numerical known issues

| Issue | Scope | Status |
| --- | --- | --- |
| [RAD-NUM-001, batch-shape-dependent verifier divergence](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/f5da24a903f3d5b4b336f82af787ace645bc40c1/docs/known-issues/RAD-NUM-001.md) | Historical Qwen4 Phase II prefill and verification | Historical cross-family investigation |
| [QSA-K-PLACEMENT-001](QSA-K-PLACEMENT-001.md) | Qwen4 BF16 selector projections with AMD MXFP4 weights on gfx1201 | Stock geometry dependence reproduced. Canonical results and cost bounded to their fixtures. |
| [PREFIX-PRODUCER-ARITHMETIC-001](PREFIX-PRODUCER-ARITHMETIC-001.md) | Qwen4 device prefix reuse after certified eager prefill | Producer arithmetic changes cached state and first-token logprobs on the matched fixture. Strict parity is open. |
| [QSA-PIECEWISE-WIDTH-001](QSA-PIECEWISE-WIDTH-001.md) | Qwen4 long cached PIECEWISE prefill on TP2 gfx1201 | A live-metadata callback restores exact selector and committed outputs on the sealed panel. |
| [GDN-PROJECTION-STOCK-001](GDN-PROJECTION-STOCK-001.md) | BF16 GDN output projection under authenticated small TP2 verifier geometry | Exact experimental M8 serving-graph substitution on the sealed verifier panel. Wider serving coverage remains open. |
| [GDN-QKVZ-PLACEMENT-001](GDN-QKVZ-PLACEMENT-001.md) | BF16 GDN input projection under matched solo and grouped prefill | Native disagreement reproduced from exact focal inputs. Tiled exact replay passed at the tested shapes. |
| [MOE-SHARED-PLACEMENT-001](MOE-SHARED-PLACEMENT-001.md) | Layer-zero shared expert, eager Qwen4 TP1 M256 | Equal expert inputs and routed outputs. Shared output differs with owner placement. |
| [HC-UP-PLACEMENT-001](HC-UP-PLACEMENT-001.md) | Layer-1 Qwen4 BF16 HyperConnection up projection, packed M1737/M1738, gfx1201 | Equal-input stock drift reproduced. Offline exact comparator verified on both devices. |
| [HC-DOWN-PADDING-001](HC-DOWN-PADDING-001.md) | Qwen4 TP2 BF16 HC down projection at eager M1 and padded M20 | One-word causal witness and exact owned-row diagnostic. Wider parity open. |
| [ATTENTION-PAGED-FIDELITY-001](ATTENTION-PAGED-FIDELITY-001.md) | Qwen3.8 FP8 TP2 serial and grouped attention | Passive serial taps preserve full-logit fidelity. The scoped paged replacement matches the held-out attention output. |
| [GDN-CONVOLUTION-DISPATCH-001](GDN-CONVOLUTION-DISPATCH-001.md) | Qwen3.8 FP8 TP2 serial and native verifier split convolution | Single-row R4D reproduces the verifier at matched sites with exact logical state. |
| [GDN-RECURRENCE-BETA-001](GDN-RECURRENCE-BETA-001.md) | Qwen3.8 FP8 TP2 eager serial and native verifier recurrence | Matched-state replay isolates the dominant sigmoid beta precision difference. |
| [VOCAB-HEAD-PLACEMENT-001](VOCAB-HEAD-PLACEMENT-001.md) | Qwen4 AMD MXFP4 TP2 BF16 vocabulary projection in eager serial and speculative verification | Equal head input diverges before gather. Focal canonical replay is established on a separate witness. |
| [RMSNORM-BATCH-SHAPE-001](RMSNORM-BATCH-SHAPE-001.md) | Qwen3.8 TP2 GemmaRMSNorm at committed serial and verifier geometries | Exact diagnostic operation and live focal gate output. Wider parity is open. |
| [ENGRAM-PIECEWISE-001](ENGRAM-PIECEWISE-001.md) | Qwen4 FP8 TP2 AMD Engram short convolution in breakable PIECEWISE graphs | Scoped boundary candidate restores short-chat raw parity. Broader qualification is open. |

Use the [diagnostic workflow](../diagnostics/README.md) to bind the model,
runtime, dispatch, operands and native sequence ownership before applying a
historical diagnosis. The [IE-025 coverage ledger](../../benchmarks/results/20261207-ie-025/README.md)
tracks related HC, MoE and KV observations and their qualification gaps.
