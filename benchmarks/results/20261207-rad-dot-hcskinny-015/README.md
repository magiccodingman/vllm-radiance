# Full-row CPU prerequisite for the skinny-order diagnostic

RAD-DOT-HCSKINNY-015 started from !91 at
ab0a50c239b3f1f3f93533d9b07f3644b56d69e2. No GPU lease was opened.
The required exact CPU reference covered layer-3 MLP, layer-4 attention,
and the held-out Key activation. Each result had to agree with the
recorded stock one-row BF16 output on both ranks.

The retained 8,192-element layer-3 normalized activation matched the
live digest. CPU loaded the actual 256×8192 BF16 checkpoint slice by
its safetensors offset, verified the complete weight hash and checked
indices 213 and 236 against the retained raw weight rows. The modeled
skinny schedule reproduced the full 256-value stock row bit-for-bit
on both ranks. It also matched rounded FP64 for this particular input.
Both ranks had the same activation and weights, so this is one
numerical witness repeated across ranks.

The prerequisite is incomplete at layer 4 and the held-out Key row.
The HC4 observer prefixes layer-4 stage names before hashing. Its raw
write allowlist contains only unprefixed layer-3 residual, attention and
injection. HCFAMILY verified the normalized layer-4 activation in memory
and wrote digests. HCCAND saved digests for the held-out Key input and
stock result. HCTRACE retained raw bytes for the layer-3 activation
and selected indices only. The corresponding capture directories
contained no exact layer-4 or held-out activation bytes. The inventory
of expected digests is in prerequisite.json.

This is missing input custody, with no observed numerical failure at
either missing witness. The CPU gate could not authorize the candidate
lease, so M=1/1418 GPU validation and timing remain open. A future
separately authorized capture should write just the two missing
normalized BF16 rows per rank and verify them against these exact
historical digests. Then the full CPU gate can run before any candidate
is launched. Existing stock-solo output hashes are sufficient as the
primary exactness oracle for that run.

The prior experimental endpoint remained on image d08e2271326f.
Scratch rad-dot-hcskinny-015-312nXpXy contains the reconstructed BF16
layer-3 outputs and CPU receipt. The raw stock activation was read from
the HCTRACE capture. Reproduce with full_row.py and the original
checkpoint path, retained captures directory, and an isolated output
directory on ai-deploy.

All 267 CPU tests and control-plane validation passed. The existing
experimental service returned HTTP 200 at the end of this CPU-only run.
