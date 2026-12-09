# IE-016 — Layer 35 QSA selector replay

## Result and scope

The first independently reproduced arithmetic difference for the sealed
witness is the replicated BF16 indexer Q projection at layer 35. The
target and width-three lanes matched the layer input and weight shard,
but stock raw Q differed on both ranks. Stock raw K was equal. Replaying
the native projection on each retained input matrix exactly reproduced
the originally captured result.

The existing upstream invariant linear primitive matched across both
real peer matrices at M1418 and M1421, the single-row reference and the
permuted owner row. The zero-owner negative changed the result. The
BF16 output was within 0.0423% relative L2 of the independent
FP64-accumulated, BF16-rounded reference. It preserved the sampled stock
target output and differed from stock width-three by one raw value on
each rank. This is a primitive qualification for one retained input and
descriptor. No runtime repair or release profile is included.

## Selector and state checks

Native geometry was [1,1417] versus [4,1417], logical position 12156,
10,880 device-cached tokens and six forced tokens per peer. Per arm,
the two capture-on runs matched both capture-off runs in scheduled
rows, forced tokens, wire output, full logits and vocabulary input
for both peers. The fixed target oracle and QKV-only verifier remained
distinct. The original combined forced-logit equality test still fails.

Both selector paths used Triton scoring with stable score/index ordering,
a compressed-key page size of 544, 512 selected blocks and a compression
ratio of four. The physical owner was row 1277 versus row 1280; the
request-local owner was 1 in both arms. Scored width was 3075 versus
3077, with exactly 3039 visible blocks in both arms. The live runs
included their native key compression and cache updates. All visible logical
compressed key bytes matched after those updates. A separate compression
substitution would not distinguish this query-only mismatch.

Three normalized-query values changed on each rank, 2224 visible
scores differed and one compressed block was exchanged. The selected
token sets differed by eight entries in symmetric difference. Stable
CPU ranking of the native scores and independent FP64 scoring against
the same visible keys reproduced each arm's selected block order.
Independent logical token expansion reproduced both native selections.
The ranking and expansion handoff did not introduce a new discrepancy.
The cutoff had a positive score margin in both arms. Exact-tie,
stale-key and wrong-position tests are retained.

The replay used the installed UnquantizedLinearMethod for the native
replicated [640,2048] projection and the pinned vLLM invariant linear
for the candidate. Isolated warmed event timings were approximately
0.078–0.096 ms stock and 0.084–0.101 ms invariant, including both
ranks and shapes. A particular native HIP kernel symbol was not
captured. No end-to-end TPS or wider batch claim follows.

## Reproduction and custody

The immutable scratch pointers are ie016-selector and ie016-projector
in the phase directory identified by:

    scratch=/nvme/lexar-1/workspace/scratch/qwen4-qualification
    phase=$(cat "$scratch/latest-qwen4-phase2.txt")
    worktrees=$(cat "$phase/verified-recovered-worktrees.txt")
    cd "$worktrees/ie-016"
    d=benchmarks/results/20261206-ie-016
    selector=$(cat "$phase/ie016-selector.txt")
    projector=$(cat "$phase/ie016-projector.txt")
    review=benchmarks/results/20261206-ie-015/assess_deferred.py
    sudo -n env PYTHONPATH="$PWD/benchmarks/conformance/src" \
      python3 "$review" "$selector" 12156
    sudo -n env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /nvme/lexar-1/workspace/venv/vllm-bench-env/bin/python \
      "$d/assess_selector.py" "$selector" "$d/fidelity.json"
    sudo -n env PYTHONPATH="$PWD/benchmarks/conformance/src" \
      python3 "$review" "$projector" 12156
    sudo -n python3 "$d/assess_projector.py" "$projector" "$d/projector-fidelity.json"

Both leases use the existing flock, memory/pressure watchdog, image
checks and recovery script. The original projector assembly omitted
a retained linear reference helper. It was corrected after the prior
endpoint recovery and repeated under a fresh guarded lease. Private
tensor bundles stay on ai-deploy. The selector snapshot uses at most
the existing 2 MiB deferred arena and caps gathered key bytes at
1 MiB. The projector borrows read-only prefill input under a 16 MiB
ceiling and drains after the original execution. Neither probe changes
selector state or parent release behavior.

An authorized follow-up can integrate the smallest descriptor-qualified
indexer projection candidate in the preserved experimental reference.
Require exact normalized-query, score and selector replay first, followed
by full logits, state and peer integrity, and the original strict natural
gates. There is no justification to replace stable top-k or layer-36 GDN
for this witness.
