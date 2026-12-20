# Case studies

## Batch shape changed a BF16 projection

Flash-Next's layer-0 GDN output projection received matching BF16 inputs
from the same gated recurrent operation. The projection differed with
batch shape. A single-row implementation matched the forensic oracle,
but later traces exposed separate HyperConnection and routing differences.
This makes a whole-model output mismatch a poor diagnosis by itself.
Start with matched operands and the observed kernel dispatch. Locate
each independent difference before testing the combined repair.
[Historical draft !37](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/37)
and [GDN registration](../known-issues/GDN-PROJECTION-STOCK-001.md).

## A sparse selector changed the subsequent recurrent computation

In Qwen4, identical focal rows produced different stock QSA Q/K values
in packed peer geometries. Near competitive cutoffs, selector membership
changed and propagated to GDN. An independent direct-rounding oracle and
the preserved stock outputs answer different questions. A same-overlay
toggle showed that the bounded canonical nine-site chain eliminated the
placement-dependent committed verifier differences for its sealed
descriptor. It changed verifier outputs relative to stock and carried a
material cost. Use the [matched toggle](../../benchmarks/results/20261207-ie-025/qsa-peer-geometry-matched-toggle.json)
and [reference cost](../../benchmarks/results/20261207-ie-025/qsa-bundle-stock-cost.json)
as separate receipts.

## A failure attributed to the package also occurred on its base

The first IE-026 GPU tool-call gate failed with both canonical substitution
and live observers disabled. The same failure reproduced on the pinned
base image with identical launch and workload settings. The original
endpoint's clean restoration used a different profile, so it cannot
identify which graph, cache or speculation choice triggered the fault.
Preserve the failed baseline and vary one setting at a time.
[Matched base control](../../benchmarks/results/20261208-ie-026/base-startup-control.json).

## A marked target and an ordinary target gave different answers

On a 48-token Qwen3.8 fixture, the all-layer attention intervention
recovered every ordinary target token. Selected-token scores still differed
at 47 positions. Against the separately recorded instrumented target, the
first two selected scores and top-five score maps matched, and the first
score difference occurred at output index 2 (logical position 15). The
instrumented target itself first differed from the ordinary target in token
identity at index 39.

Keep the ordinary target response, the instrumented target response, and
the candidate response as separate artifacts. When comparing logits, align
the logical position and consumed token history, accounting for rejected
speculative rows. When comparing serving behavior, retain the whole wire
response, including scores. The focal full-logit match at position 14
established neither later-position parity nor equivalence to ordinary serving.
[All-layer control](../../benchmarks/results/20261208-ie-026/qwen38-mtp-all-layer-paged.json)
and [position-aligned comparison](../../benchmarks/results/20261208-ie-026/qwen38-mtp-all-layer-tail.json).

## A recurrent divergence had two independent causes

On the marked Qwen3.8 verifier row at position 15, the target's layer-0
convolution first differed despite identical logical operands. The verifier
matched the independently rounded FP64 result on all 10,240 words across
two ranks. Correcting only the convolution left a recurrent-core difference.
A second replay reconstructed the effective verifier entry from the genuine
preceding row. It matched the target entry, and the serial kernel still
produced a different output and next state.

The combined live intervention recovered the layer-0 output and decoder
boundary on the marked row. Layer 1 then exposed the same convolution
signature on equal operands, while its effective recurrent entry also
matched. Use this sequence to distinguish effects of upstream inputs,
state ownership and independent arithmetic before widening activation.
[Convolution reference](../../benchmarks/results/20261208-ie-026/qwen38-pos15-raw-arithmetic.json),
[recurrent replay](../../benchmarks/results/20261208-ie-026/qwen38-pos15-recurrent-packet-native.json),
[joint live controls](../../benchmarks/results/20261208-ie-026/qwen38-pos15-joint-live.json)
and [layer-1 trace](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer1-probe.json).

## Repeated requests used different physical slots

The layer-2 R4D serving experiment repeated the same request and
produced identical captured recurrent tensors on both ranks. The allocator
used slot 3 for the first request and slot 2 for the repeat. The first
assessor required the two physical IDs to match and rejected the capture.

The [corrected assessor](../../benchmarks/results/20261208-ie-026/assess_qwen38_layer2_conv.py)
first binds each capture to its own runtime slot receipt. It then compares
the logical operands and state across requests without requiring equal
allocator IDs. All tensor and historical control checks still apply.
[Retained layer-2 result](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-conv-live.json).

The checkpoint-backed layer-2 replay reproduced the full four-row verifier
packet, its prefixes, and the original one-row serial execution on both R9700
ranks. The effective entry states matched. Substituting the verifier entry
into the serial route still differed from the verifier in both output and next
state. That rules out a mismatched entry state for this witness and supports
testing the already-used compact verifier update at layer 2. It does not
establish live parity through that layer.
[Layer-2 replay result](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-recurrent-replay.json).

The same compact update subsequently matched the layer-2 verifier output
and next state live, twice per rank, with all retained controls unchanged.
The full-model trace agreed through layer 3 on both ranks. Layer 4 was the
first remaining unequal layer at the same marked position. The resulting
wire still differed from the frozen verifier, leaving end-to-end parity open.
[Layer-2 live result](../../benchmarks/results/20261208-ie-026/qwen38-pos15-layer2-joint-live.json).
