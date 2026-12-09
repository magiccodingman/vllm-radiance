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
