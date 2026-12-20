# HC-up combine shadow

The Tier 2 research adapter reuses the K16/N64 partitioned implementation in
`replay_qwen4_attention_hc_up.partitioned_hc_up`. The initial weight allowlist
comes from [the two-rank offline screen](a12-hcup-certified-family-screen.json).
One site is selected per experimental container. Graph capture and other devices,
models and layouts are outside the contract.

In a fresh diagnostic scratch directory, stage the previously instrumented
`hyperconnection.py` through
`stage_hc_up_partitioned_shadow.py INPUT NEW_OUTPUT`. Bind the new hook and
`hc_up_partitioned_shadow.py` read-only alongside the previous hooks. The
worker Python import path must include the existing replay, exact-policy and
device helpers used by the offline campaign. Retain the existing
`RADIANCE_GROUPED_OBSERVER_DIR` and rank-specific sealed plans. Include all
inputs and mounted scripts in the run manifest. Set
`RADIANCE_DIAGNOSTIC_HC_UP_SHADOW=layer2-attention` (or `layer2-mlp` or
`layer1-mlp`) only on the experimental instance. Unset is the control.

Run the unchanged three solo and three grouped requests with the usual
guards. The hook verifies the full packed input and pre-intervention focal
stock gate, then projects the full pack and the focal-only 2164 rows in
separate calls. The hash includes the final partial tile. A second stock gate
hash covers all peers. CPU copies support hashing and exponent checks. Receipts retain digests. Historical
sparse-repair agreement is an independent observation. A difference needs
word-level adjudication before any replacement research. Device headroom is a
preflight floor of 512 MiB; 32 MiB is the backend's individual partial-buffer
limit. Neither is a measured total incremental memory figure.

Use `assess_hc_up_partitioned_shadow.py OBSERVATIONS SITE` after the run.
Require separate ordinary wire and downstream state fidelity to the frozen
no-op control, native hardware observer-off equivalence, exact focal inputs
and cross-geometry outputs, stale-history and altered-weight rejection, and
peak device/headroom measurements. The shadow itself incurs synchronization,
two projection passes and hashing. Shadow elapsed time cannot be used as a
serving cost estimate. Release and numerical contract promotion remain separate.

For the layer-two attention historical mismatch, mount
`hc_up_witness_words.py` and the adjacent `a12-hcup-stock-consensus-witness.json`
read-only beside the diagnostic module. Set `RADIANCE_DIAGNOSTIC_HC_UP_WITNESS=1`.
The shadow reads 16 words from the already allocated full-pack and focal-only
results, binds them to the previous full digest, and records stock, candidate,
and exact integer reference. Use `--require-words` on the assessor. An
incorrect candidate word remains visible in the report for adjudication.

The smaller offline trial invokes `replay_hc_up_witness_tile.py CAPTURE
CHECKPOINT PLAN --rank R --device D` in the existing isolated
diagnostic environment with the same operator imports. Use historical
capture `ie026-a12-layer2-hc-operands-sdB6PfR2` and the corresponding
rank-specific plan. All witness rows fall in the first two aligned M64
tiles of the focal request; their full operands, historical stock words
and checkpoint weights are authenticated before device work. Device
evaluation runs only those tiles. Its result establishes coordinate
evidence in the isolated geometry. The live digest requires the shadow run.
