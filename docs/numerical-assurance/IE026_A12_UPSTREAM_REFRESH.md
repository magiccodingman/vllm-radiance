# IE-026 A12 targeted upstream refresh

Reviewed December 12, 2026. [A12](https://docs.google.com/document/d/1qAxa5jAPGFs_roaV_8vkcqmVVdXpdMc1fw_yqytyI4o/edit)
prioritizes generalized numerical assurance, performance attribution, and
concurrent Qwen4 qualification. Flash-Next stays deferred pending a
management review of its value. The full Phase II reconciliation remains
in the [backlog](../maintenance/QWEN4_PHASE_II_BACKLOG.md).

The following revisions identify the reviewed changes. An open PR's head
is a research reference. Applicability depends on the installed code,
the actual device dispatch, and the measured request or kernel geometry.

| Upstream | Reviewed revision | Radiance relevance and disposition |
| --- | --- | --- |
| [vLLM Qwen GDN batch invariance #69488](https://github.com/vllm-project/vllm/pull/69488) | Open, `aea1ccb8e280c70814b4779c3ddb955f1fee7460` | Reuse the ragged chunk partition, isolated-versus-mixed, and cache boundary checks when designing tests. The published validation is on H100 and excludes some resume cases. Verify gfx1201 and speculative state ownership independently. |
| [vLLM shared recurrence #60033](https://github.com/vllm-project/vllm/pull/60033) | Open, `1cdaeab8372549e1687a8debb5d5c6e0ffb9128c` | Supports investigating one recurrent arithmetic policy across execution geometries. Its validation is non-speculative on H100. The held-out Radiance witness includes both convolution and recurrence, so recurrence alone leaves a measured difference. |
| [vLLM Flash-Next MTP verify #63124](https://github.com/vllm-project/vllm/pull/63124) | Open, `4d981b571095ff011b99afcd36453441e55eb2d0` | The change is stacked on the monokernel work and its reported hardware is MI355X. Preserve it as a possible Flash-Next comparison. The draft gives no evidence about the earlier dual-R9700 hardware exception. |
| [vLLM draft KV alignment #72096](https://github.com/vllm-project/vllm/pull/72096) | Open, `e24e1a58efdd1f11439b91dd55f1091239d8056e` | When comparing Qwen4 DFlash2 and target-only profiles, confirm target and draft KV descriptors independently and record effective block sizes. The reported NVFP4-target/BF16-draft failure differs from the current FP8 target configuration. Check the pinned alignment inputs before considering an import. |
| [vLLM deferred GDN stores RFC #71747](https://github.com/vllm-project/vllm/issues/71747) | Open RFC, initial CUDA scope | Defer adoption. The producer and consumer proof needs effective entry state, accepted rows, and restoration under cache hits. The RFC leaves ROCm/DFlash2 validation open. |
| [AITER strided GDN L2 normalization #9486](https://github.com/ROCm/aiter/pull/9486) | Open, `880aebbc996d9bb828775fbfe6f0e5cf022ecc45` | Add strided/offset fixtures when certifying the AITER path. Confirm the actual invoked wrapper before attributing a mismatch. The current held-out Qwen3.8 witness first differs in native convolution and recurrence. |
| [Triton MXFP4 upcast #13183](https://github.com/triton-lang/triton/pull/13183) | Open, `db4c7c738a39f03bc1103a62884ed440785d434b` | This is a precision change for CDNA3's FNUZ software conversion. Keep it outside the gfx1201 baseline. Continue to check any FP4 lowering against the independent packed oracle at the actual dtype and target. |
| [ROCm hipBLASLt gfx1201 BF16 routing #17355](https://github.com/ROCm/rocm-libraries/pull/17355) | Open, `b1d1dad2e78dd4de25cb789fad745e993fcb642a` | Candidate for the Qwen4 performance investigation only if a measured slow session selects one of the affected NN/TN shapes. Capture actual GEMM solution, layout, clocks and latency before assigning causality. A routing change requires a separate numerical check. |
| [Transformers Qwen4 MTP reference #51805](https://github.com/huggingface/transformers/pull/51805) | Merged as `88595e6d40b57e518bc51ba1cc19949b7ae0b482` | The reference fixes MTP Engram handling and checkpoint-key mapping. Use it to audit loader ownership if the pinned vLLM MTP path shows missing keys or incorrect lookup residency. The change does not exercise DFlash2 or gfx1201 kernels. |

The most relevant Qwen4 follow-up is to record the real target and
drafter KV allocation and row ownership under mixed request geometry,
then pair correctness and timing at the same image, shape, dispatch and
clock conditions. A documented upstream speedup alone cannot explain
the historical stock session difference. The current local evidence is
tracked in the [IE-026 ledger](IE026_REVIEW_LEDGER.md).

### December 14 · packed BF16 decode dispatch discriminator

Layer 29 of the pinned image has authenticated contiguous BF16
`[6144,2048]` rank-local weights and M4/M8 focal operands. The
installed `model_executor/layers/utils.py` SHA-256 is
`73de70b9397383a1ae16bf9dd89fae230acad5a0eeae56007232e04f4e7b73f2`.
The container sets `VLLM_ROCM_USE_AITER=1` and leaves the skinny
switch at its installed true default. The specific BF16 descriptor
is outside the AITER Triton heuristic allowlist read in that source.
If the installed unquantized dispatcher owns this call, its source
selects separate skinny families at M4 and M8, subject to operand and
bias conditions. A passive device trace or isolated pinned replay has
not yet verified those launch symbols. Treat dispatch as a
source-backed hypothesis.

Upstream's separate RDNA4 SWMMAC path was introduced with the
5–8-row route. The current utility still contains a distinct
small-row wvSplitK branch. The published global batch-invariance
hardware list does not include gfx1201. No upstream flag establishes
parity for this pinned descriptor. Keep the independent reference
and measure launch dispatch before proposing a kernel or configuration
change. [SWMMAC change](https://github.com/vllm-project/vllm/pull/45559)
· [Current vLLM source](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/utils.py)
· [Batch-invariance hardware scope](https://docs.vllm.ai/en/latest/features/batch_invariance/)
