# IE-013 independent canonical reference

This is a bounded experimental reference on top of IE-012
[!74](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/74).
The [frozen contract](CONTRACT.md) predates live candidate outcomes.

## Role and evidence screen

| Role | Evidence and bounded choice |
| --- | --- |
| QSA QKV and output | Rerun installed invariant linear against independent FP64 on both real shards and reused frozen peer matrices, including owner permutation and negative input. Keep geometry-dependent stock comparisons for both roles. |
| Sparse attention | IE-011 exactly reproduced both native outputs and independently verified FP8 cache bytes, validity mask, selector order, and wide-profile reduction on both shards. Use that reduction symmetrically. The prior verifier-only sparse substitution did not improve strict parity. |
| GDN output | Prior IE-006 native witness cleared the local shape difference with the same invariant primitive while changing some stock rounding. Adopt as an experimental numerical choice. GDN state and recurrence stay native and still require live qualification. |
| Vocabulary | Prior post-TP full-logit and rank-local replay proves stock geometry dependence. Earlier stock-M1 control had narrow compatibility with the stock acceptance reference. Use installed invariant linear in both experimental arms and check full forced logits. |
| HC | Saved native HC-down and historical HC-up controls show invariance on independently scoped operands. The prior strided candidate is role and descriptor limited. Preserve installed HC until its live arithmetic and layout are covered by a specific candidate. |
| Router/shared experts | Earlier resumed-prefill controls apply to a different pinned image and request geometry. Existing phase II evidence remains informative, with quantized weight and routing semantics held constant. Keep these paths native. |

The role matrix draws from [IE-004 forced evidence](../20261206-ie-004/native-forced-history-full-depth.json),
[IE-006 retained role/state evidence](../20261206-ie-006/README.md),
[IE-008 frozen peer packets](../20261206-ie-008/README.md),
[IE-010 controlled comparison](../20261206-ie-010/README.md),
and [IE-011 sparse reduction](../20261206-ie-011/README.md).
Do not infer whole-engine invariance or a fresh hardware result from retained
component evidence. Old Dense D7 live compatibility remains deferred.

## Operator accuracy and cost

On each real captured QKV and output rank shard, the sampled owner
was exact across M1, M2, M8, M1418, M2834, and the actual M2834 peer
permutation. Zeroing the owner input changed the output. The maximum
relative L2 against FP64-accumulated and BF16-rounded reference was
0.0001721 (0.01721%) across these sampled roles. Neither result extends
the claim to all model operators. At M2834, canonical QKV took about
0.68–0.70 ms compared with stock 0.43–0.44 ms; output took about
0.33 ms compared with stock 0.22 ms. These are warmed isolated GPU
events, with the TP rank shards replayed sequentially on one R9700.

## Original natural gate

| Arm | Exact parity against corresponding reference | Within-mode repeatability |
| --- | --- | --- |
| Canonical target versus stock target | 4/8 in both blocks | 3/4 in both blocks |
| Canonical verifier versus QKV-only verifier | 1/8 in both blocks | 3/4 in both blocks |
| Canonical target versus canonical verifier | 1/8 in both blocks | 3/4 per arm |

The full change list and actual prefill geometries are preserved in
`natural-canonical.json`. Canonical verifier committed 74 of 144
observed draft proposals per block. No gate was relaxed. The
independent component pass is insufficient to promote the combined
reference, and the held-out quality, wider context/concurrency, and
production qualification stages remain gated.

## Matching forced histories

The two original peers used independently sealed stock token histories
and native forced-prefix execution. Both canonical workers committed
all six forced tokens per peer. Post-reduction full-logit hashes agreed
at 0/6 positions for Key and 2/6 for Timestamp. The input to vocabulary
projection had the same 0/6 and 2/6 pattern on each rank. The downstream
difference is already present before vocabulary. The measured mixed
prefill schedules were [1, 1417] and [4, 1417] for Key, while Timestamp
saw [1417] in both runs. The identical committed token histories and
per-request cache hits do not make these workloads numerically equivalent.

The first forced target attempt rejected an input owned by another user
under its root-run file policy. The first concurrent verifier attempt
hit a legacy local head-dump filename keyed only by position and rank.
The rerun authenticated the immutable history inputs and disabled that
optional local dump, preserving full-logit and vocabulary-input traces
on both workers. The original failure logs remain on ai-deploy.

Preserve the numerical oracle and component evidence as diagnostic tools.
The next discriminator is a native two-peer forced replay bound to one
of the Key mismatches, comparing a matched reference/candidate hidden
trajectory before the vocabulary head and measuring the earliest
unexplained state or operation boundary. Do not approve this canonical
reference, relax its acceptance, or generalize operator scope from the
current receipts. No held-out sampled quality claim, serving acceptance
recommendation or production baseline change was made.
