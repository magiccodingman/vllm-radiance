# IE-021 GDN projection family qualification

Pinned parent !97 `dff4377bf43eca23a72fcbff69fd19da619a5b7c`.
The AMD Quark MXFP4 checkpoint
`3a6923b99623cdad0d42ad68935a7fbc7d85cce5` has 30 GDN output
projection tensors. Each is BF16 [2048,4096] with a two-way
column split. The ten full-attention layers are outside this GDN
inventory. The inventory includes original shard identities and exact
rank-slice fingerprints.

The research gate requires each rank's live descriptor and weight
fingerprint, the same observed stock M1 device symbol, full serial-stock
equality on the matched physical inputs, equivalent collective outputs,
reversed rows and held-out/boundary cases. One rank failing excludes
the site. The layer-6 capture is matched against the IE-020 follow-on
operand and stock local output hashes before any family intervention.
The serial stock operation supplies the parity oracle. The separate
FP64 evidence from IE-018 serves as an accuracy reference and does not
select the activation manifest.

The experiment retains the frozen stock, HC-only and IE-020 combined
controls. The manifest only activates authorized focal rows. It binds
each observed rank and weight fingerprint to its qualified descriptor
and rechecks the candidate against the library M1 at the current focal
input. Peer rows remain stock in the intervention. The combined repeat
is assessed by exact full logits, not token equality alone.

## Family result

All 30 sites were qualified on both ranks under one authenticated
descriptor and observed stock-M1 symbol. The initial single-pass profiler
missed 12 device symbols, so the activation gate stayed closed. A
sequential target-only retry recovered all 12. The assessor required
the repeated focal activation, stock output, checkpoint weight hash
and descriptor to match the original numerical receipt. The original
M1418 peer and collective comparisons were retained.

All 60 rank/site pairs matched serial stock at M1418, including every
peer row. The actual row-parallel reducer agreed for the serial and
candidate outputs. Reversed rows, M1/2/31/32/33 and held-outs passed.
The zero-stagger control changed the layer-6 witness and 28 of the 60
M1418 focal rank/site cases overall.

Warmed median per-site stock was 0.170–0.195 ms, candidate was
0.913–1.024 ms, and serial was 23.425–25.413 ms. Summed over all 30 sites,
stock ranged 5.26–5.28 ms per rank, candidate 27.91–27.98 ms, and serial
714.05–716.37 ms. These are sums of isolated operation medians and
exclude observation, reduction and general inference costs. The
candidate uses one launch and a 5,808,128-byte output per M1418
projection with no added kernel workspace.

## Focused model replay

All 30 independently qualified sites fired per rank at the guarded
Timestamp position in the original and repeated combined arms. Every
application matched the serial M1 result at its live focal operand.
The candidate-only device-event sum over the 30 projections was
28.59–29.40 ms per mixed rank and 1.15–1.26 ms per solo rank. These
measure only candidate launches, excluding the stock operation and
guards in the research hook.

Stock, HC-only, prior layer-5 combined, GDN-only and full-family combined
arms preserved positions 12296–12297. Full-family Timestamp and Key
repeats matched exactly. The Key peer matched the HC-only control at
all six logit positions. Timestamp positions 12298–12301 still differed
between combined solo and mixed and against the frozen stock-solo
baseline. On both ranks the first model tap difference advanced to
layer 7 MLP output.

## Reproduction

Start from the frozen IE-020 follow-on target and exact image, checkpoint,
synthetic histories and sequential lease guards. Stage the existing
wheel modules and target sources. Run `gdn_family_inventory.py CHECKPOINT`
with the designated benchmark Python. Use `install_gdn_family.py LINEAR_PY`
to inject the opt-in observer into a copied module, stage the adjacent
stock-order probe and helpers, and execute the panels in
`gdn_family_matrix.sh` using the existing forced-attempt driver.
Run `assess_gdn_family.py RUN IE020_FOCAL_RUN IE020_FOLLOWON_RUN DESCRIPTOR_JSON`
before moving the generated manifest into the experimental capture path.
An optional dispatch retry uses the original screen directory in
`RUN/prior-screen.txt` and the per-site rank map in
`TARGET/captures/ie021-dispatch-retry.json`. The assessor joins new
symbols only when the original operand and result digests agree.
Analyze active arms with `assess_family_focal.py RUN`.

## Next MoE boundary

The passive layer-7 trace reproduced the original family Timestamp and
Key receipts exactly. Both ranks had identical MLP input and router
inputs/logits. The rank-0 shared expert matched at every observed stage.
Rank 1 first differed at the shared expert's packed gate/up projection,
then differed at its down projection and shared output. The final fused
expert output differed on both ranks. The shared and routed branches ran
in different orders in the two geometries, so the observer joined by
unique named operation. The trace does not establish whether the routed
expert branch also differs independently or the exact device kernel used
by the shared gate/up projection.

For reproduction, stage `install_moe_boundary_probe.py MODEL_PY 7` and
its observer in a separate guarded focal target. Reuse the authenticated
manifest and run only the combined solo and mixed arms. Confirm exact
observer fidelity with `assess_moe_boundary_probe.py RUN FAMILY_RUN`.
The next discriminator is a rank-1 exact shared-expert gate/up replay
with packed weight and actual solo/mixed dispatch, plus a routed-only
capture to test whether an independent routed difference remains.
