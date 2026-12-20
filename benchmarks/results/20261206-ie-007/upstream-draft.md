# Draft for review — RDNA4 BF16 projection geometry and native dispatch

Suggested destination is the vLLM forward-pass batch-invariance discussion
([#54506](https://github.com/vllm-project/vllm/issues/54506)) or the existing
RDNA4 GEMM dispatch change ([#72063](https://github.com/vllm-project/vllm/pull/72063)).
Post only if approved. Do not attach Radiance checkpoints or private tensors.

Proposed problem statement. On gfx1201, the stock BF16 projection at
M2 and M8 can select different native kernels. For a policy that
advertises batch invariance, retain a fixed-row operand and verify
geometry invariance, stock-target preservation and accuracy independently.

Candidate command on the pinned ROCm execution image. This run used vLLM
0.34.1rc1.dev0+g937ab3837, PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385,
and one Radeon AI PRO R9700 (gfx1201). Image ID
sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5.

    PYTHONPATH=benchmarks/conformance/src VLLM_ROCM_USE_SKINNY_GEMM=1 python -m qwen_r9700_lab.synthetic_projection_control --backend vllm-rocm --n 2048 --k 2048 --baseline-rows 2 --rows 8 --seed 20 --profile

The fixture uses generated operand values. It records raw HIP and PyTorch
versions, actual native kernel symbols, the fixed row, and comparison counts.
Seed 20 differs by one output element between M2 and M8.
M2's wvSplitK matches FP64 rounded to BF16. M8's SWMMAC differs in that
element. Seed 17 uses the same distinct dispatch paths and has no
difference. Both fixtures also include identity and wrong-value controls.
This is evidence for a geometry-sensitive numerical result on the pinned
configuration. Confirm on a clean public vLLM build before filing against
stock or proposing any kernel replacement.

For the observed model state, both original lanes use the same Triton
convolution producer and write the expected logical cache window from their
own differing inputs. A state-corruption issue is unwarranted on that
evidence. If the upstream source is a model-specific attention or
routing adapter, start with the corresponding vLLM owner. If the same
fixed operator and descriptor reproduce incorrect arithmetic on an AMD
library path, narrow the report to that ROCm component. Neither path
requires publishing private model evidence.
