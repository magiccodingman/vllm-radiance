# IE-019 GDN projection arithmetic

Research from !95 at `4effa5b5e0bff152070153cd0c8855e3b6e69707`.
The frozen AMD Qwen4 Quark MXFP4 checkpoint is
`3a6923b99623cdad0d42ad68935a7fbc7d85cce5`. Both physical gfx1201 ranks
used the pinned IE-018 image and focal history. The instrumented projection
returned stock output. No GDN candidate was put into inference.

## Arithmetic screen

The serial oracle follows Flash-Next !37 `db37cd482dab89ee03019c1c7ef058fc2131f781`:
run the current unquantized library path one row at a time. Its focused
result matched the frozen stock M1 digest in solo and within the actual
M1418 batch, on both ranks. Both loaded weight digests matched independent
rank slices of the checkpoint. Frozen stock logits, earlier positions and
candidate-history repeats preserved the IE-018 witness.

The shared IE-017 HIP implementation was instantiated for BF16
`[M,2048] × [2048,2048]`. It matched its own row-permuted output but
failed the stock-solo oracle by one element per focal row on both ranks.
Both focal candidate hashes equaled the frozen mixed outputs. Other peers
also differed somewhere from their serial comparator. The current screen
used BF16 equality for bulk comparisons and SHA256 for focal bit identity.
The independent CPU dot2/DPP reconstruction also failed exactly at rank 0
index 1833 (3c83 expected, 3c84 replay) and rank 1 index 824 (bade expected,
badd replay). The isolated gate failed, so no integrated GDN activation ran.

At M1418, warmed GPU-event medians ranged 0.194–0.202 ms for stock,
1.257–1.261 ms for the rejected batched kernel and 27.535–28.063 ms for
the serial oracle. The candidate launches once and writes 5,808,128 output
bytes with no additional kernel workspace. These are operation timings.

## Observed device dispatch

Live scoped profiling preserved the focal outcome. Both M1 ranks launched
the same gfx1201 library `MT64x64x64 / MI16x16x1` kernel. Its exact
symbol matched the pinned packaged library object already extracted in
HCTRACE-014. A bounded disassembly window contains BF16 WMMA instructions.
The full runtime reduction schedule was not reconstructed. At M1418,
rank 1 recorded `matmul_kernel_persistent.kd`; rank 0 recorded the host
launch but the device symbol was absent in its trace. The selected-region
ROCTx run produced no usable profiler JSON after shutdown. Native profiling
then collected the live results in `dispatch.json`.

## WMMA feasibility

A separate guarded checkpoint-slice run reproduced the original library M1
bytes on both ranks. Three Triton tilings (K=16/32/64) emitted BF16 WMMA
and still missed exactly the same stock element on each rank. They were
rejected before measuring throughput or staging the full model. An
instruction-family match is insufficient. The next useful discriminator
is the observed library kernel's effective K traversal and lane mapping,
including the operand ordering inside its WMMA instructions. Use the
two frozen margin cases before constructing another candidate.

## Reproduction

Start from the authenticated !95 focal deployment. Build the native library
with `benchmarks/conformance/native/stock_order/build.sh` in the pinned
image. Stage the unchanged focal history and original layer-5 observer.
Use `install_gdn_stock_screen.py LINEAR_PY` to install the stock-preserving
operation screen into a copied source module. Preserve the original
solo/mixed stock and repeat arms and the guarded HC intervention. Run
`assess_gdn_stock_screen.py RUN FROZEN_JSON FOCAL_JSON IE018_PROJECTION_JSON`.
For the live trace, pass `gdn_live_dispatch` as the second installer
argument in a separate guarded replay, then run
`assess_gdn_live.py RUN FROZEN_JSON FOCAL_JSON`.
Run `gdn_wmma_feasibility.py CHECKPOINT CAPTURES` in the pinned image with
both gfx1201 devices acquired under the sequential experimental lease.
Only capped diagnostics ran. Raw inputs and traces stay in scratch.
