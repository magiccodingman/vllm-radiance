# Exact stock ROCm dispatch and skinny-order replay

RAD-DOT-HCTRACE-014 used one guarded ai-deploy lease and !90 at
cdfc0f41c064d323a21fc04748c1646885bdc11a. The installed rocprofv3 used
selected-region capture only. Each TP worker marked the authenticated
native stock projection at Timestamp position 12298, and only then
enabled kernel/HIP tracing. All six frozen responses matched, including
raw full logits, head inputs, cache and history. Range, HIP launch,
kernel dispatch and device code-object registration correlated on both
ranks. The exact focal input, packed weights and two-index operand
digests match their replay receipts.

| Shape | Observed device kernel on both ranks | Runtime code object |
| --- | --- | --- |
| M=1 | wvSplitK_hf_sml_ BF16 specialization 32,2,16,8,2,1 | ID 166, 8,483,976 bytes |
| M=1418 | Tensile BF16 MT64x128x64, MI16x16x1 | ID 32, 59,081,992 bytes |

Both registrations were memory URIs. Offline analysis in the same
diagnostic image extracted the gfx1201 packaged objects with the exact
symbols and matching registration sizes. The skinny object was the
unique CCOB slice starting at 270336 in the vLLM extension .hip_fatbin.
The mixed object came from the packaged gfx1201 Tensile BF16 BB/BB
Alik/Bljk library. The extracted ELF and disassembly hashes are in
objects.json. These establish packaged symbol/size correspondence;
the profiler did not dump the mapped runtime byte arrays.

The skinny ISA uses v_dot2_f32_bf16, DPP row shifts 8/4/2/1 and a
cross-half permute/add. A CPU replay modeled the corresponding 32-lane,
8-element-strided K schedule, dot2 accumulation, reduction and BF16
rounding. It reproduced both stock solo values on both ranks at
indices 213 and 236. This is a two-index check of the observed schedule,
not a proof of equivalence for all inputs. The mixed ISA includes
v_wmma_f32_16x16x16_bf16. Its complete lane/reduction schedule was
not independently emulated. No new candidate, expanded test or
hardware attempt was made.

During teardown rocprofv3 PID 1 waited for its children. After all six
requests completed, the two verified diagnostic worker PIDs received
TERM and wrote their final buffers within the same lease. The original
experimental endpoint returned HTTP 200 and passed chat, reasoning and
tool checks. Lease exit 0, lock released, watchdog clear. Smoke SHA-256
4dc8abea3cc1a2cad3d43d08a90f740887af486d5f0d1fb4b0d700c911de3423.

The exact run leaf qwen4-phase2-9hTy70hW/rad-dot-hctrace-014-lltEGCXA
contains the two raw SDK traces, exact operands, ELF extraction and
disassembly. Reanalysis uses assess_roctx.py under the conformance
PYTHONPATH with this run and the frozen Timestamp factorial receipt.
replay_skinny_order.py validates the raw operand digests before using
them. CPU suite passed 266/266 and control-plane validation passed.
