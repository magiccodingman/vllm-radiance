# IE-015 gfx1201 batch-invariance coverage

The installed vLLM pin is
[937ab3837e9b](https://github.com/vllm-project/vllm/tree/937ab3837e9b19af5e79681c800e3c2edd3920e5).
The inspected upstream head is
[2e609948d806](https://github.com/vllm-project/vllm/tree/2e609948d8067cefeacab6217863c9a608d8719c).
The two revisions have identical bytes in the inspected invariant linear/collective Python implementation,
CUDA-namespace device communicator and core offline/online determinism tests.
ROCm platform and top-level configuration files differ. The published hardware
scope lists AMD Instinct gfx90a, gfx942 and gfx950. Qwen4 on gfx1201 is outside
the listed validation scope. An importable primitive establishes no guarantee
about operator routing through another backend.

| Family | Source and contract | gfx1201 Qwen4 evidence and next discriminator |
|---|---|---|
| BF16 GEMM | vLLM determinism linear API uses explicit accumulation ordering, also registers some ATen dispatches | Independently tested real rank-local QSA QKV [4608,2048] and output [2048,2048], focal row at M1/2/8/1418/2834 with owner swaps. Isolated pass with stock rounding changes. Keep independent oracle and add tile boundaries before widening coverage. |
| Quantized GEMM | Upstream MX linear tests probe alternate owners and dispatch edges. Current tests include AITER MXFP4 and Humming MXFP8. | Test the original Quark W4A16 weights and scales under the actual routed expert descriptor. Dynamic MX dense linear does not cover Quark BF16 activation MoE or FP8 QSA KV. |
| Sparse attention | Backend selection, selector top-k, FP8 stores and Triton reducer are separate call sites. | Retained IE-011 reproduces selector, packed bytes and both native reductions on two shards. A single profile applied to both arms still failed the combined IE-013 live gate. Compare on common selector/cache inputs before proposing another reduction policy. |
| HC | Separate native projection and mixing kernels bypass generic linear in some paths. | Historical controls cover individual seams only. Capture input, mixing coefficients and output for the same owned token and actual peers. |
| GDN | Convolution cache, recurrent transition and gated output projection have independent state and precision contracts. | Isolated BF16 output route is reusable. Match rank-local state before interpreting recurrence, compare cache owner and accepted slots and preserve wrong-position and stale-state negatives. |
| Router and experts | Quantization and fused routing are specialized registered kernels. | Retain selected IDs and scale semantics. Hold input and router ordering fixed before judging shared/routed expert and reduction changes. |
| TP collectives | Inspect the fixed-order upstream path and supported alignment. AITER, QuickReduce and FlashInfer alternatives are gated in upstream invariant mode. | Validate both actual input rank shards first. Fixed reduction cannot mask divergent rank inputs or schedule-dependent chunking. |
| Cache and scheduler | General vLLM sampled batch-size tests do not exercise this accepted-history Qwen4 hybrid cache boundary. | IE-013 real Key peer used [1,1417] versus [4,1417] prefill rows, with six identical committed tokens and a pre-vocabulary mismatch. Preserve both native peer traces. Pair state substitutions only after a probe-off control matches. |
| Graph and sampling | Current top-level config can select breakable graph mode under the flag. The fixed eager trace does not demonstrate graph replay. | Graph execution, attention backend, speculation, and sampled RNG state need independent descriptors and gates. Keep greedy exactness separate from sampled quality. |

Sources for the dispatch audit include the upstream
[determinism helpers](https://github.com/vllm-project/vllm/blob/2e609948d8067cefeacab6217863c9a608d8719c/vllm/model_executor/determinism/batch_invariant.py),
[ROCm platform](https://github.com/vllm-project/vllm/blob/2e609948d8067cefeacab6217863c9a608d8719c/vllm/platforms/rocm.py),
[device communicator](https://github.com/vllm-project/vllm/blob/2e609948d8067cefeacab6217863c9a608d8719c/vllm/distributed/device_communicators/cuda_communicator.py)
and [MX tests](https://github.com/vllm-project/vllm/blob/2e609948d8067cefeacab6217863c9a608d8719c/tests/v1/determinism/test_mx_linear_batch_invariant.py).
MX tests deliberately exercise nonzero owner positions and large scale
spread to expose reduction-order effects.

## Other ownership boundaries

- [r9700-stack / libr9k at 23c3665](https://github.com/bkvargyas/r9700-stack/tree/23c3665aa4b85da6da74b0aa74bb21d22d92af3c)
  is Apache-2.0 and registers platform, model, attention and quantization
  entry points. Its HIP sources include QSA, GDN, HC, routing and P2P
  collectives. Its README lists other checkpoints. Converted weights,
  compressed reductions and different native arithmetic each require their
  own exactness and provenance checks.
- [AITER at ea758a4](https://github.com/ROCm/aiter/tree/ea758a4cb44549d0c24b5cf90dbf9ea6cbb87acc)
  is MIT and describes gfx1201 as experimental. Its kernels and tuned
  descriptors are relevant for negative and positive controls, with a
  distinct dispatch contract for each operation.
- [hipBLASLt at 3a609b0](https://github.com/ROCm/hipBLASLt/tree/3a609b06926c8227e753b62087555e1f435bf2d4)
  is MIT. Split-K tuning and kernel dispatch are ROCm concerns. Require exact
  operand layouts and an observed kernel before assigning ownership of
  a shape-triggered arithmetic change. Package availability and target
  architecture in public builds are separate from numerical verification.

## Validation order

Freeze criteria in CONTRACT.md. Screen the already captured real rank-local
operands with the maintained harness and retain generated controls.
Then replay the Key witness with unchanged peers and accepted history,
and bracket the pre-vocabulary difference at a small set of operation-family
boundaries. Inject a retained state only after its native uninjected
control matches the original. A matched first differing boundary can
justify a narrowly scoped policy. An operator pass alone cannot justify a
new combined live trial or a scheduler/backend override. Dense D7 live
replay remains dependent on exact historical inputs and compatible runtime.
