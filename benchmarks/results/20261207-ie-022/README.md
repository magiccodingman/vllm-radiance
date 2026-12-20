# IE-022 shared expert projection and routed MoE split

Pinned parent !98 `5edd7a0667969107c30f02fb5ddbf4c7423535b0`.
The matching rank-local shared gate/up descriptor is packed BF16
[512,2048], two 256-row output partitions, with the exact AMD Quark
checkpoint slices on each rank. The stock single-row projection launches
`wvSplitK_hf_sml_<BF16,32,2,16,8,2,1>`. At M1418 the observed original
launch is a 128x32x128 WMMA library family. Float64 direct matrix products
from the original BF16 checkpoint provide a separate accuracy reference.

At layer 7 both rank-local projection inputs were bit-identical between
solo and mixed. Rank 0's focal output matched. Rank 1 differed only at
element 309, stock BF16 words 15512 and 15513. The direct observed solo
oracle agreed with the M1 invocation on the focal row embedded in the
actual mixed input. There were 143 and 159 stock-versus-serial differences
across the entire physical projection output.

The IE-017 dot2/DPP HIP primitive was specialized for K2048/N512 with
its lane order retained. Both ranks matched the original M1 reference
bit-for-bit for all captured M1418 rows. Reversal, M1/2/31/32/33 and
held-out probes passed. The initial operation medians were 0.062–0.064 ms
stock batched, 0.331–0.337 ms candidate, and 15.88–15.98 ms serial.
No changes were made to the IE-020 GDN WMMA schedule.

## Whole shared gate/up family

All 40 checkpoint sites and both ranks matched their rank-local packed
weights and stock M1 dispatch, exact serial results for all real peers,
row permutations, boundary cases and held-out probes. Summed warmed
M1418 operation medians across 40 sites were 2.70–2.71 ms stock batched,
13.48–14.04 ms proposed batched stock order, and 654–661 ms for serial
exact. These exclude full inference and the observer. The exactness
alternative adds cost relative to stock batched.

Combined HC, previously qualified GDN and shared gate/up focal
interventions passed exact full logits at all six frozen Timestamp
positions 12296–12301, including against the prior frozen solo panel.
The repeated combined comparison matched exactly, with no remaining
difference among the captured model boundaries. The Key peer remained
bit-identical to the prior HC/GDN Key control. All 40 live shared
projections passed the serial spot check in both repeats on both ranks.
The measured added candidate kernels totaled 13.01–15.34 ms per mixed
rank for these 40 sites. The observer branch still evaluates the stock
projection and spot oracle, so that is not end-to-end overhead. A module
forward hook records the original projection before the focal replacement.
The exact active spot check, downstream shared output and full logits
provide the intervention evidence.

## Historical reconciliation

Flash-Next !37 `b5208d32b8c024181a182b7e8fbdf5dff368bcf2` repaired an
earlier routing divergence using a canonical single-row library router.
Here both router logits were already bit-identical and the first
difference was the rank-1 shared gate/up result. The established
single-row oracle remains useful. The old router patch is physically
irrelevant to this observed failure and was not imported. The BF16
packed projection, rather than a change to routed precision, is the
only new arithmetic intervention.

## Evidence and reproduction

Use the pinned IE-021 two-arm focal matrix, guarded sequential ai-deploy
lease, unchanged checkpoint and runtime image. Stage the copied installed
`qwen3_moe.py` and runner with
`install_moe_site_trace.py TARGET` for the initial shared observer.
Compare the original checkpoint rank slices and frozen witness with
`assess_moe_site.py RUN PRIOR CHECKPOINT --shared-only`. Build the
descriptor-scoped HIP library with the existing `build.sh`, then run
`shared_gate_screen.py CAPTURES LIBRARY` with dual gfx1201 device access
under the existing guard. For family qualification stage
`install_shared_gate_family.py TARGET` and use the existing HC/GDN
manifest plus the shared screen marker. Gate intervention on
`assess_shared_gate_family.py RUN PRIOR INITIAL_CAPTURES CHECKPOINT`.
Use `assess_shared_focal.py RUN` for the exact combined and repeat panel.
Source and receipts are draft research. Default inference stays stock.

## Routed output and actual routing

The monolithic AITER backend was observed at the sort-result boundary.
The first runner-only modular observer did not expose internal routes.
The final trace uses the real gather/scatter inverse and reads the
backend's sorted gammas in the focal token's top-k order. Observer
wire, logits and Key matched the original failed HC/GDN-only replay.
Both ranks matched the BF16 routed input, all eight expert IDs and
weights, and the 2048-element routed output before combination. This
held while the selected experts' physical assignment counts ranged from
1 to 343 in the mixed batch, versus 1 each in solo, and block M changed
from 16 to 64. Live packed weights/scales for the selected experts
matched by rank across arms. Original checkpoint BF16-activation MXFP4
with E8M0 scale decoding had FP64-relative L2 errors of 0.291% and
0.273% on the two ranks in either arm. The FP64 reference reuses the
nibble and TP shard conventions from the Radiance checkpoint diagnostic
at 97679a760a2f285b83f62d0aba3d764063b1b5e9.
That accuracy comparison is distinct from the exact routed parity gate.

Reproduce with `install_native_route_receipt.py TARGET` and
`assess_native_route.py RUN ORIGINAL_HC_GDN_RUN CHECKPOINT`.
The receipt includes native selected-expert scale/packing hashes,
expert-local assignment counts and original checkpoint scale hashes.
No routed kernel arithmetic was changed. The exact result applies to
the frozen focal panel. Natural serving, wider checkpoints, graph
execution, speculative verification and capacity remain unqualified by
this assignment.
