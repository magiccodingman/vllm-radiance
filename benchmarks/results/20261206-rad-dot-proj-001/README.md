# RAD-DOT-PROJ-001 — Descriptor-gated indexer projection trial

One sequential guarded GPU lease tested the pinned IE-016 two-peer
witness, on isolated ai-deploy TP2 gfx1201 only. The stock target and
QKV-only verifier are preserved in IE-016 and !75, and the release
evidence remains in !76. The separately staged overlay uses the
existing upstream invariant BF16 linear helper only for the measured
layer-35 replicated [640,2048] Q/K projection with M1418/M1421.
Unsupported inputs or disabled selection use the installed stock route.

## Review outcome

- The candidate dispatch marker was present on both ranks and both
  modes. Native peer geometry was [1,1417] and [4,1417], with logical
  token 12156, 10,880 device prefix tokens and six forced tokens per
  peer. All four cross-mode probe pairings passed within-mode
  probe-on/off wire, schedule, head-input and logits fidelity.
- The sampled selector's normalized query, logical compressed keys,
  all 3,039 visible score bit patterns, selected block order and
  expanded token order matched across candidate modes on both ranks.
- Key full logits and vocabulary input matched at all six positions.
  Timestamp still differed at absolute positions 12298 through
  12301 in full logits and in both rank-local vocabulary inputs.
  Total full-logit agreement was 8/12. This failed the frozen gate.
- The candidate target retained the original target's focal query
  and selected-token order. Its fused Q/K projection changed seven
  visible compressed keys and seven scores on each rank relative to
  the archived stock target. The whole projection is therefore not
  a functionally transparent Q-only substitution.
- The natural 8/8 and 4/4 repeatability checks were not admitted.
  There is no new performance or production qualification.

The next research decision is to preserve the stock K output while
testing the measured invariant Q path. Verify the normalized query,
key bytes and scores against stock before integrated trials. The
Timestamp decode divergence requires its own history-bound witness
and must remain separate from the repaired Key prefill selector.

## Reproduction

The existing phase directory points to the retained guarded lease.

    scratch=/nvme/lexar-1/workspace/scratch/qwen4-qualification
    phase=$(cat "$scratch/latest-qwen4-phase2.txt")
    worktrees=$(cat "$phase/verified-recovered-worktrees.txt")
    run=$(cat "$phase/rad-dot-proj-001.txt")
    cd "$worktrees/rad-dot-proj-001"
    bash benchmarks/results/20261206-rad-dot-proj-001/gates.sh "$run" "$worktrees"

The scratch run records the exact launcher, selector overlays, source
fingerprints, host watch, selector frames and restore receipt.
Original hardware guards did not trip. Minimum MemAvailable was
36,988,712 KiB and maximum full-memory PSI avg10 was 0.65%.
