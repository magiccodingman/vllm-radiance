# IE-011 Timestamp witness

This draft starts from [IE-010 !72](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/72)
at `f73410cc7ef88f8960d2edbf72d4a7efb7ed6697`. It retains the original
target and the narrowly admitted layer-7 QKV-only verifier candidate.
Layer-3 output M1 and vocabulary M1 were disabled throughout the witness
captures.

The sealed request is device-b repeat 1, owner Timestamp, logical
position 12298. Both probes reproduced the original target and verifier
wires, accepted history, peer scheduler records and raw decisions before
and after the deferred taps. Target margin was 0.75 and verifier margin
was 0. The target processed one owner decode row alongside a 1,417-row
peer prefill. The verifier processed 8 rows, split across the two peers'
four positions each. This witness requires comparing M1418 against M8.

The first captured differing boundary on both ranks is layer-3 attention
output. The layer-3 drill-down found exact QKV, query and selector and
different BF16 output from sparse attention before the gate/output
projection. The projection consumed different inputs. On both ranks its
frozen equal-input replay matched the stock target with the actual peer
groups, and output-geometry padding with the original differing inputs
did not recover the target. These controls exclude an output-projection
override as the repair for this witness.

## Sparse reduction replay

The query, valid mask, sorted selector indices and selected FP8 K/V bytes
were identical between the two live arms on each rank. Raw K and V used
separate bounded arenas so each stayed below the existing 2 MiB cap.
The initial capture ran out of its arena and was recovered.

The compacted replay preserved the exact BF16 sparse attention result
for both native geometries on both TP shards. The target dispatch uses
BLOCK_N 64, two warps and one reduction split. The M8 verifier uses BLOCK_N
16, four warps and 64 splits, followed by a merge. With either cached
operand set fixed, the small profile differed from the target in 37 and
25 BF16 elements. Selecting the exact target profile recovered every
element on both shards at M8 and for the single owner. Changed unused peer
mapping preserved equality and zeroed V changed all 2,048 owner values
on each rank. The profiler inventory and source digests are in
`sparse-replay.json`. This establishes a dispatch-dependent numerical
difference for the witnessed operator, independent of the projection and
selected cache bytes.

The warmed single-owner replay cost about 1.43–1.45 ms and the stock M8
replay 0.18–0.19 ms in the measured isolated environment. No serving
throughput was measured by this replay.

## Guarded serving decision

Both fresh target runs preserved all eight original outputs and 4/4
within-block repeatability. The same loaded verifier used B, P, P, B
order. B was QKV-only. P included the sparse reference profile for the
one admitted owner and native decode geometry. Each P block logged two
profile calls, one per TP rank. The full four-wave native schedules
matched across B/P in both comparisons. Both modes stayed at 7/8 exact
against the unchanged target and 3/4 within-block repeatability. Both
modes reproduced all eight of their own outputs across blocks.

At position 12298 the untouched target chose token 13 with a top-two
margin of 0.75. B chose 198 with a tie, and P still chose 198 with a
0.125 margin. The isolated attention correction reached the intended
serving path and changed the raw score, without recovering the original
target decision. The gated expanded device-only screen did not launch.

Retain this as local operator evidence and reject P as a strict serving
repair. A targeted verification fallback is the next architectural option
to evaluate. It needs to replay the same accepted history and match the
original target scheduling geometry before it can claim target parity.
No evidence supports broadening the sparse reference override or changing
the declared numerical baseline.
