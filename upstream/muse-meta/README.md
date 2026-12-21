# Meta Muse Glimmer 1.5 on gfx1201

Isolated research for the two official 30B checkpoints. No plugin is installed
by default. The adapter reuses vLLM 0.35 text Muse, TP and attention. It
preserves 16-element ModelOpt FP4 block scales and fractional INT4 offsets.
Shared vocabulary input and the output projection expand to BF16.
The initial weight-only reference uses BF16 activations and KV. It differs
from both original training recipes. Treat the separate MXFP4 W4A8 route as
lossy and experimental.

Use the original model directories read-only. Keep derived assistants and
runtime configurations separate. Keep the GPU lease, health and restoration
checks in the host launch workflow. Standalone IQ8R results and this plugin
use different backends.
