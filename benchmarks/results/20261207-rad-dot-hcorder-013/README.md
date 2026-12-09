# Native stock dispatch for the two HyperConnection rounding differences

RAD-DOT-HCORDER-013 used one guarded ai-deploy lease and !89 at
1adf2dc9b44d033c6c439f607b4e1c675e5f63e7. It used the prior stock
diagnostic runtime, with the rejected WMMA candidate excluded.
Installed PyTorch 2.14 ROCm Kineto profiled only the authenticated
native layer-3 MLP HC down-projection call. Four probe-off cases and
the two profiled arms matched their own frozen wire, raw logits and
head-input digests, forced histories, cache, and native geometry.
The loaded weights and isolated row matched the prior replay.

| Shape | Observed host operator on both ranks | Observed HIP launch on both ranks | Resolved GPU symbol |
| --- | --- | --- | --- |
| M=1 | _rocm_C::wvSplitK | hipLaunchKernel, grid (32,1,1), block (32,16,1) | Rank 0 wvSplitK_hf_sml_ BF16, template 32,2,16,8,2,1 |
| M=1418 | aten::linear → aten::matmul → aten::mm | hipExtModuleLaunchKernel, grid (7680,1,1), block (128,1,1) | Unresolved |

The rank-0 solo symbol correlated to the HIP launch inside the marked
projection scope. Rank 1 supplied the same host operator and launch
shape but no GPU kernel record. The mixed profiles supplied CPU
operators and HIP launch data on both ranks, with no kernel records.
The two shapes therefore take different observed dispatch routes.
Their precise machine-level reduction order remains unresolved.
The prior candidate's emitted WMMA instruction is separate evidence,
not a substitute for stock kernel inspection.

| Output index | Stock solo | Stock mixed | FP64 over the original BF16 operands |
| --- | --- | --- | --- |
| 213 | 0.023193359375 | 0.0230712890625 | 0.023138586177083198 |
| 236 | -0.91796875 | -0.921875 | -0.919807855039835 |

Both ranks matched these values. The exact activation and two checkpoint
weight rows were retained as BF16 bytes. The existing stock layer replay
reproduced both output digests. It does not reconstruct the instruction
order, so an observed-order arithmetic emulator was not attempted.
The next useful discriminator would be an isolated, ROCTx-scoped installed
rocprofv3 capture with independently resolved kernel dispatch per rank,
followed by code-object identification and disassembly of the exact symbols.
Parallel capture must establish complete kernel coverage before using it to
explain the mixed accumulation. No additional physical attempt was made.

The full Chrome traces, raw operand bytes, and native receipts remain in
scratch leaf qwen4-phase2-9hTy70hW/rad-dot-hcorder-013-FTGZs1GI.
The committed assessment records the trace hashes, operator/launch
paths, symbol coverage, and exact two-index mapping. Reanalysis uses
assess_order.py, the shared conformance source and the original Timestamp
factorial receipt. CPU suite passed 265/265 and control-plane validation passed.

The lease exited 0 and released its lock. The watchdog stayed clear.
The original experimental endpoint returned HTTP 200 and passed chat,
reasoning and tool checks. Smoke receipt SHA-256
8403a2dc1c591f147eeec9a7129b4aa784e8b1a50a2ca22ee559175f94f348bc.
