# IE-008 causal localization and portable qualification

## Bounds and observation contract

The deferred observation arena is allocated during warm-up, separately per
worker rank. Measured forwards copy selected tensor rows into bounded
device storage using the active stream. Position and ownership are
selected from CPU request metadata and the actual device position is
captured as data, with validation deferred. The full natural request
finishes before the driver issues a distinct drained flush request. Both
the original peer wires and the original scheduler and verifier receipts
must match before treating a trace as causal evidence. This lease uses
the known-good restoration flow and the same model, checkpoint and image
as IE-007.

## Dense D7 cross-model admission

The source-bound old Qwen3.8 Dense D7 corpus driver and CPU auditor are
in benchmarks/d7-repair. The combined historical report measured 10,000
forced positions and 23 prefills with the installed vLLM 0.28 runtime. For
a future authorized A/B/C check, freeze checkpoint revision, the original
sealed corpus, gfx1201 kernel binaries, and compiler flags, and validate
the existing sealed public and private run manifests with:

    python benchmarks/d7-repair/audit_crossmode_d7_corpus.py       --public PUBLIC --private PRIVATE --corpus CORPUS --output NEW_RECEIPT       --corpus-sha256 SHA256 --positions 10000 --prefix RUN_PREFIX

A must keep historical repairs off. B enables exactly the source-bound
historical repairs, including compiled intermediate rounding and the
separately qualified RoPE intervention. C admits only shared numerical
policies with exact runtime, rank, geometry, observed dispatch and stock
target preservation in the portable registry. Measure eager and compiled
lanes separately and require exact geometry, logits, tokens and state.
The CPU auditor can validate historical receipts independently of the old
model. Full old-model serving remains outside this assignment.

## Qualified deferred trace

The two-rank trace retained original peer output, schedule, and native
verifier decisions in both probe modes. It independently observed the
logical token position 10880 from the device position tensor. All
captured boundaries through the layer-7 attention input agreed. At
M1418/M2834, rank 0 first differed at layer-7 QKV. Rank 1 matched through
the layer-7 output-projection input. The layer-8 drift seen in IE-007 is
therefore downstream of layer 7 in this witness. An output-projection
difference after reduction alone does not establish a separate error on
rank 1. Full-matrix replay freezes the real peers next.

## Public stock image attempt

The cached public vllm/vllm-openai-rocm image
sha256:f0b1907a237ba8c7b62e537297ed8944944cb94c97496500107182318c57ad5a
(version label 0.34.1rc1.dev173+g5aea30579) was run with no network, no
model mounts and one physical gfx1201 device. The operation failed with
hipErrorInvalidImage before either synthetic comparison could qualify.
The asynchronous Python traceback reached the first tensor clone after
the GEMMs; the specific failing device image was not localized.
This public attempt establishes neither parity nor divergence. The seed-17
negative and seed-20 one-element positive stay qualified only on the
previous pinned Radiance environment. No package, image or dependency
was modified for this check.

## Frozen peer replay and repair decision

The full-matrix capture again passed probe fidelity on both ranks. The
separate arena retained both exact M1418/M2834 peer matrices, with a
32 MiB bound and warm-up allocation below it. Each rank's raw output
artifact from serving was below 64 MiB. Isolated replay matched the
original live QKV hashes in both lanes and reproduced both live
post-TP output projections by combining the captured rank-local products.

With the actual target owner row fixed, rank-0 QKV still differed in two
elements. The independently rounded FP64 reference differed from each
stock geometry in one element. Stock M1, library M1, invariant and R7
strided all removed the geometry dependence but changed one captured
stock-target value. There is no admitted target-preserving QKV repair
from these controls. Across output projection neither rank differed
with the owner row fixed. Rank 0 had a different original output
projection input, and rank 1's matching local contribution does not
imply its reduced tensor must agree. The output-projection difference
for this witness is propagation through TP, not an independent reduction
or output-projection defect.

For rank-0 QKV the isolated stock timings were 0.251 ms at M1418 and
0.444 ms at M2834. The invariant timings were 0.391 and 0.683 ms.
These are warmed GPU operator measurements from actual frozen peers,
not serving throughput or latency. The original natural strict gate
remains 4/8. There is no newly qualified combined candidate to run.

Preserve the stock baseline and test a geometry-pinned equivalent path
as a separate candidate, including peer shape and original scheduler
controls. Alternatively, a future numerical contract could specify a
new invariant reference and require independent qualification. That is a
baseline decision outside this assignment's authority.

A focused rocprofv3 pass confirmed actual hipBLASLt/Tensile kernels for
rank-0 QKV. M1418 selected MT96x128x64 and M2834 selected MT128x128x32.
Both separately profiled rank-local outputs matched the corresponding
live QKV fingerprints. The full native names and trace digests are in
qkv-rocprof.json. This large-prefill kernel difference is distinct from
the M2/M8 wvSplitK/SWMMAC control.
