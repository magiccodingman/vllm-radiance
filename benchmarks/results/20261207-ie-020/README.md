# IE-020 stock WMMA arithmetic reconstruction

The pinned !96 M1 library trace on both gfx1201 devices selected the
MT64x64x64 kernel at ELF address 0x503000. The packaged Tensile index
contains two solution entries for the observed symbol. Their relevant
size mappings agree: depth U 64, StaggerU 32, mapping 0, stride shift 1,
local/global split 1, no Stream-K. The observed symbol uses wave32
16x16x16 BF16 WMMA with FP32 accumulators initialized to zero at 0x5045a4–0x504620. The disassembly at
0x50418c–0x5042c8 applies the stagger mapping and sets the wrapped
address increment. The FP32 epilogue contains BF16 round-to-nearest-even
bit operations. Full symbol window SHA256
`eca832af9c69ec359769ea932be4af2bb143a95b3e50c1fa2285fc49e0e8b3ac`.

K=2048 provides 32 depth-U steps. The kernel halves the requested stagger
count to 16 to fit the stride of two depth-U blocks. For this M1 mapping,
tile t starts at `2 * (t % 16)` depth-U blocks and wraps at 32. Each
64-column tile follows the same 16-wide WMMA stream after its start.
The 1833 and 824 witnesses lie in tiles 28 and 12 and both start at
depth-U block 24. The bounded GPU probe reconstructed both disputed values
and all 2048 elements on both ranks. With rotation disabled each rank
missed its disputed element. Reversing WMMA operand orientation in the
small replay yielded the same BF16 results for these finite operands.
The receipts do not claim the exact physical register-to-lane map or
general parity for other descriptors or epilogues.

The packaged symbol and index are evidence from the existing image.
No AMD binary or source is redistributed here. The independent FP64
values from IE-018 remain numerical controls. Exact stock M1 remains
the parity oracle. The library metadata allows strided batching in
generated code, but the public batched call can select another
algorithm or workgroup mapping. It was not used to infer parity.

## Reproduction

Run `wmma_library_descriptor.py TENSILE_INDEX SYMBOL_FILE` in the pinned
image and `wmma_order_probe.py CHECKPOINT CAPTURES` on the guarded dual
gfx1201 devices using the raw IE-018 focal tensors. Run
`assess_wmma_order.py DESCRIPTOR_JSON PROBE_JSON` to check every tile.
For the timed peer-preserving screen, apply
`install_gdn_stock_screen.py LINEAR_PY wmma_stock_screen` in a copied
focal launch tree, retaining the frozen IE-017/018 plans, capture
boundaries and existing resource safeguards. Use
`assess_wmma_stock_screen.py RUN FROZEN_JSON FOCAL_JSON IE018_PROJECTION_JSON`
before enabling any intervention. Only when that gate passes, install
`wmma_focal` in the copied launch tree, run `wmma_focal_matrix.sh`
under the same guards and assess with `assess_wmma_focal.py RUN FOCAL_JSON FROZEN_JSON`.

## Isolated parallel screen

On both ranks the Triton implementation matched serial library M1 for
every element of the real M1418 batch. Reversal, M1/2/31/32/33 and the
held-out panel passed bitwise. Disabling stagger reproduced a failure
on the focal row. Frozen stock logits and candidate-history repeats
remained exact under the screen, which returned stock inference output.

Warmed M1418 GPU-event medians were 0.188–0.195 ms stock,
0.950–0.980 ms candidate, and 24.59–25.20 ms for the serial oracle.
The project launches once, writes 5,808,128 BF16 output bytes, and has
no additional allocated kernel workspace. This is operation-level timing.
At M1, stock measured 0.044–0.045 ms and candidate 0.057–0.059 ms.

## Focused serving replay

Compared stock, HC-only, GDN-only, and combined with repeated combined
solo/mixed arms. Strict frozen stock and Key controls passed. The
GDN-only intervention did not resolve the preceding stock layer-3
difference. Combining the existing HC intervention and the new focal
layer-5 WMMA route made the layer-5 projection, TP collective result,
and attention output exact. On both ranks the first remaining observed
boundary was layer-6 attention output. Combined repeats were exact and
the Key peer matched the HC-only control across all six positions.
Timestamp positions 12296 and 12297 remained exact. Positions
12298–12301 still differed against stock solo and between combined solo
and mixed. This is a qualified isolated primitive, with serving parity
still gated. Defaults stay stock.

For the follow-on layer observation, add
`install_followon_gdn.py STAGED_TARGET 6` to the guarded focal tree
and rerun stock, HC-only, and combined solo/mixed arms. This adds
observation only. Use `assess_followon_gdn.py RUN ORIGINAL_FOCAL_RUN`
to require identical Timestamp and Key wire/head/logit digests before
interpreting the added boundaries.

All six follow-on arms reproduced the exact original focal and peer
receipts. Layer 6 matched through its projected operands, convolution
and recurrent state, recurrence, gated norm, and projection input.
Both rank-local output projections differed before the collective.
This is a second site in the same operation family with independent
local divergence. It was observed without changing layer-6 arithmetic.
