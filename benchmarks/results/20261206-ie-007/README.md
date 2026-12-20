# IE-007 state-producer and portability audit

## External kernel scope

- [r9700-stack](https://github.com/bkvargyas/r9700-stack/tree/23c3665aa4b85da6da74b0aa74bb21d22d92af3c)
  identifies libr9k as its integrated gfx1201 HIP/Triton suite. Its Python
  plugin is r9700-vllm 0.4.3 and registers vLLM general and platform entry
  points. The GDN adapter merges same-format QKVZ and BA weights, contains a
  separate MTP decode core, and limits the short-prefill route to its stated
  bound by default. The stock toggle and GDN decode/prefill tests are useful
  controls. These are source contracts, with no established Qwen4 parity.
  The pinned [NOTICE](https://github.com/bkvargyas/r9700-stack/blob/23c3665aa4b85da6da74b0aa74bb21d22d92af3c/NOTICE)
  supersedes an older license-request note for the GEMM. It records Apache-2.0
  for audited kernels and excludes the copied GGZ14 chat template. A
  repository-level license does not cover those exclusions.
- [AITER](https://github.com/ROCm/aiter/tree/c5aed8d4951362b713d24b4ee7fb0e13e94f2951)
  is MIT at the reviewed head. Its gfx1201 configuration for single-token
  causal convolution has BLOCK_N 512 and two warps. Its GDN tests and
  packages are the relevant target if the same correct inputs, ownership
  and offsets reach an incorrect AITER kernel result. A per-architecture
  configuration is narrower evidence than general batch-invariance support.
- [ROCm libraries](https://github.com/ROCm/rocm-libraries/tree/1d2a7a0040b650eee40b011a6c00263f662ab6be)
  contain hipBLASLt and rocBLAS. rocBLAS has an MIT primary license with
  third-party notices. A problem reproduced from a fixed library algorithm
  and valid descriptors belongs in the selected library's component tracker.
  Batch-size-dependent framework dispatch, supported geometry, and
  prefix/acceptance state ownership belong in vLLM.
- StillDeadcode's [libr4d](https://codeberg.org/StillDeadcode/libr4d) and
  [GGZ14's fork](https://github.com/GGZ14/vllm-mxfp4) are distinct projects
  from libr9k. Keep their research provenance separate. No code or runtime
  dependency was imported. [vLLM's batch-invariance docs](https://docs.vllm.ai/en/stable/features/batch_invariance/)
  list Instinct architectures and use separate ROCm controls. Treat reported
  gfx1201 support at each operator as an explicit local qualification.
  [RDNA4 skinny GEMM #72063](https://github.com/vllm-project/vllm/pull/72063)
  is relevant to dispatch and does not establish target-preserving
  arithmetic across the tested GEMM shapes.

## Portable contract and old-model check

The existing sealed frame, native history, state ownership and operator
replay layers remain the shared tools. The diagnostic registry keys on
model architecture, operator, exact execution identity, dtype, TP, rows
and operand shapes. It rejects unknown geometry, different observed native
dispatch, ambiguous evidence, or changed stock target output. No serving
route consumes it. Store exact operand semantics and layout in each
adapter's frame contract. Never infer an admitted shape or kernel route
from model family alone.

Dense D7 historical software is commit cc789bdc8e22f26ee913b8940b1e3d658334e260,
merged as b6a039949cddea30141ada16790baf427eea0556. Its pinned vLLM 0.28
corpus driver and fixtures' importer are retained in benchmarks/d7-repair.
The historical report documents 10,000 forced positions and 23 prefills.
The modern CPU test covers fixture integrity, boundaries and injected
failure detection using generated data. A serving rerun requires the old
pinned image, original saved histories, compiler and gfx1201 identity,
and later approval to load the older 27B model. Run historical fixes off,
historical fixes on, and shared-policy controls only on exactly the same
frozen histories. Reject stale build identity and report compiled-vs-eager
and cross-mode results separately. Flash-Next R6/R7 evidence and role
boundaries remain in the IE-006 receipts.

## Candidate issue packet

The synthetic projection command generates bounded inputs and checks an
independent FP64-to-BF16 oracle. The identity and wrong-value controls
verify the comparator. The CPU receipt measures the comparator and
portable fixture only. An upstream-ready GPU report would add an observed
native kernel symbol, exact pinned stack and launch geometry, both
original dispatch paths, and matched outputs. Include actual recurrence
ownership and acceptance offsets for a state-bookkeeping report. Keep
private model traces and weights outside any packet.

## State producer results

The sealed natural trace shows equal recurrent entry state at the beginning
of resumed prefill (10880), unequal native writes after position 12296, and
correct reads of those same writes in the owner slots at 12297. This places
the observed discrepancy before speculative acceptance.

The second trace compared actual logical convolution state, excluding the
extra speculative storage columns. Entry was byte-identical on both
ranks. Both lanes selected Triton causal_conv1d_fn. Both logical write-backs
matched the expected final three projected inputs exactly. The storage
layouts were [4096,3] and [4096,6], explaining why full-slot hashes were an
invalid entry comparison. The incoming projected operands differed in
1064/1417 rows on each rank, beginning at position 10880. At the terminal
token, only one of the four contributing rows differed, in 2021 and 1949
elements respectively. An independent fixed-weight FP64 dot changed that
same number of channels. The terminal window is longer than the
convolution's initial-history contribution, so independently changing
the initial cache window cannot explain those terminal differences.

These results identify propagation into layer-8 convolution and explain
its logical write-back. They do not establish what first diverged upstream
of the projected input or certify isolated prefill recurrence arithmetic.

The generated BF16 M2/M8 projection was also run on one R9700 with the
pinned ROCm 10.1 / PyTorch 2.14 image. Torch profiler recorded
wvSplitK_hf_sml at M2 and swmmacGemmRegular at M8. This particular seed was
exact across both geometries and against the FP64-rounded oracle, with
the negative control detecting its one deliberately changed value.
This is a public-safe dispatch discriminator and an example where
different dispatch does not imply an error. It is not a reproduction of
the private checkpoint's two-element discrepancy.

The first-token whole-model probe at 10880 changed target behavior under
instrumentation even though its probe-off run reproduced the original
witness and scheduler geometry matched between probe modes. The broad
probe is rejected as a natural reproduction. Its first observed difference,
layer-7 attention output, is a localization lead only. A focused capture
at layer 7 batches tensor snapshots into one CPU transfer per rank to test
that lead with less instrumentation overhead.

The focused layer-7 QSA probe also failed natural fidelity. Both probe-off
runs reproduced the original target and verifier. Both probe-on runs
changed at least one complete response and the native decision. Target
scheduler geometry matched across modes, while verifier scheduler geometry
also changed. The narrower probe is rejected. Its rank-0 projected QKV
difference and rank-1 output-projection difference do not establish
causality in the original failure, so there is no qualified repair to
combine at this review gate.

The next discriminator is a native replay at position 10880 with frozen
peer geometries M1418 and M2834. Capture activation slices into bounded
device storage and transfer them outside the measured forward, or adapt
the validated forced-history harness to reproduce the prefill geometry.
Require exact probe-off/on serving or identify a separately bounded
hardware witness. Measure QKV inputs, loaded weight and actual dispatch
before deciding whether a projection or an earlier operation needs a
change. Continue to preserve the original target baseline.

Separately, the generated ROCm search reproduced one BF16 difference
with seed 20. M2 launched wvSplitK and matched FP64 rounded to BF16.
M8 launched SWMMAC and differed in one of 2048 outputs. The same-geometry
seed-17 fixture was exact on both paths. This is an independent projection
dispatch case and does not prove that SWMMAC caused the model's prefill
failure at M1418/M2834.
