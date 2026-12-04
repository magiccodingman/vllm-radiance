# Qwen4 FP8 qualification

This campaign targets two Radeon AI PRO R9700 cards (gfx1201) on ai-deploy.
The current v0.34 production configuration remains the comparison and rollback
reference. Use the qualification gates in TESTING_POLICY.md and RELEASE_POLICY.md.

## Revisions

| Input | Initial identity |
| --- | --- |
| Radiance base | `6bc98ed78541db19d394fe9cd73fd4d910c1a7a3` |
| Native vLLM control | `937ab3837e9b19af5e79681c800e3c2edd3920e5` ([Qwen4 MoE PR](https://github.com/vllm-project/vllm/pull/71659)) |
| Engram disk candidate | `7bbf3d4b5aee9e80137d476d15889114828e7420` ([ROCm disk PR](https://github.com/vllm-project/vllm/pull/69479)) |
| Official Qwen FP8 checkpoint | `Qwen/Qwen4-35B-A3B-FP8` at `4d35041fcd017a5608bd83bb65388757919d029c` |

The control builds public vLLM from its pinned ROCm recipe, with vLLM, AITER
and FlashAttention targeting gfx1201. The upstream recipe declares ROCm 10.1,
PyTorch 2.14.0, Triton 3.8 from `669b31ac`, and AITER v0.1.29.post1. Record
actual installed versions and build inputs before relying on the image.
The Qwen4 launch image published for MI355X uses a separate runtime fork and
gfx950 kernel payload. It is a reference only.

The merged vLLM source declares XGrammar 0.2.9 and retains its
Qwen4Exp config adapter. The ROCm test requirements pin Transformers 5.25.1.
The released model's native encoder and its chat and parser interfaces are
part of the smoke tests.

## Qualification order

1. Verify all weights and checkpoint code by published hashes. Boot the
   isolated upstream control with FP8 KV, TP2, no general weight offload,
   and RAM Engram. Verify native chat, tools and reasoning plus basic QSA and
   GDN execution and collect a short decode sample.
2. Build the Radiance candidate while retaining applicable shared regressions.
   Compare dispatch, graph and collective modes, and native MTP in small
   matched trials before integrated qualification. Record rejected variants.
3. Test disk Engram separately against the RAM reference and compare exact
   lookup rows, output, memory use, IO, startup and long/concurrent behavior.
4. Run applicable release gates and establish the supported context and
   concurrency envelope with actual workloads before requesting promotion.

The per-request XGrammar overlay remains necessary on the control source.
The manager now passes the request-selected backend into a static compiler.
Keep both source layouts covered by the installed-image request-isolation
and live KORMo regressions while migrating.
