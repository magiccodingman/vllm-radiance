# ENGRAM-PIECEWISE-001 · AMD Engram short convolution under breakable replay

On the pinned Qwen4 FP8 image, stock breakable PIECEWISE replay made
the 37-token chat repeat text to its length limit. The fault
reproduced at exact unpadded input geometry on both gfx1201 ranks.
LM-head inputs and full logits diverged before the first sample.
The [finiteness census](../../benchmarks/results/20261207-ie-025/stock-piecewise-engram-conv-nonfinite.json)
located the first sampled nonfinite values after short convolution.
The upstream grouped RMSNorm then propagated the already nonfinite
inputs across each normalization group.

The installed AMD callback reads Python attention metadata, but its
custom-op registration does not make it a breakable-graph boundary.
The opt-in diagnostic installer
`install_shared_tp2_serving_trace.py PATH --engram-breakable-candidate`
applies the runtime's existing eager-break decorator only to that
callback. The [matched candidate receipt](../../benchmarks/results/20261207-ie-025/piecewise-engram-conv-break-candidate.json)
pins the exact image and overlay. The candidate preserved all sampled
finiteness, matched the frozen eager-prefill/FULL-decode head outputs
and logits at the first two positions, and passed the chat, reasoning,
tool and streaming smoke checks. The candidate's stock use outside
breakable capture follows from the decorator implementation. The
current test does not qualify longer recurrent-state reuse or establish
performance and compatibility across other graphs, models or modes.

To reproduce, use the original stock negative and FULL_DECODE_ONLY
control with the same 37-token chat, then run the scoped candidate
with exact PIECEWISE sizes 37, 44 and 177 and the established TP2
guard. Preserve pre-sampler hashes and actual graph geometry from
both ranks. The 256-token paired geometry, prefix state restoration,
both orderings, and a held-out short-convolution regression remain
open review gates.

The [paired follow-up](../../benchmarks/results/20261207-ie-025/piecewise-engram-conv-break-paired.json)
covers one 256-token PIECEWISE prefill step with two simultaneous
128-token requests and FULL decode, in both admission orders. All
measured raw and wire fields matched each matching stock eager order.
This qualifies the tested pair for the Engram boundary only. Prefix
state restoration and held-out short-convolution coverage remain open.
