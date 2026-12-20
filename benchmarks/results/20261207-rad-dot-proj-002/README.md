# RAD-DOT-PROJ-002 — Q-only projection with stock K

One guarded ai-deploy lease ran both lanes with the original AMD
checkpoint, exact forced histories and [1,1417] versus [4,1417]
schedule. The opt-in gfx1201 TP2 layer-35 descriptor computes stock
Q/K and the invariant projection, then concatenates only invariant Q
with the stock K bytes. The extra projection and copy were not
benchmarked. Previous !75–!78 controls remain unchanged.

Both native modes proved dispatch and matched their probe-off controls.
At Key position 12156, all 3,039 visible compressed keys matched their
own archived stock lane in both repetitions and ranks. The candidate
target retained stock normalized query, scores and order. Across
candidate modes the normalized query, visible score bits and final
selector order matched exactly. Compared with the original width-three
arm, the candidate changed three normalized Q values and 2,224 scores,
as expected from IE-016. See selector.json and stock-k-both-modes.json.

Key logits matched 6/6. Timestamp matched 2/6, for 8/12 overall. The
timestamp.json trace binds both peers and locates the first mismatch
at 12298 in both rank-local vocabulary inputs. Target processed the
one-row Timestamp decode beside Key's 1,417-token prefill. The verifier
processed that decision within the prefill-free [4] width-three step,
started at 12297. The trace establishes an earlier-than-vocab difference.
It cannot distinguish a peer-mixing effect from verification width or
state transition. The strict full-logit gate prevented natural and
performance trials. No serving promotion is supported.

The next independent check should control peer arrival and verification
width separately for Timestamp at 12298, preserving the cache and
accepted history. A target-only solo decode control distinguishes the
mixed peer effect before any operation-specific repair.

## Reproduction

    scratch=/nvme/lexar-1/workspace/scratch/qwen4-qualification
    phase=$(cat "$scratch/latest-qwen4-phase2.txt")
    worktrees=$(cat "$phase/verified-recovered-worktrees.txt")
    run=$(cat "$phase/rad-dot-proj-002.txt")
    cd "$worktrees/rad-dot-proj-002"
    d=benchmarks/results/20261207-rad-dot-proj-002
    bash "$d/gates.sh" "$run" "$worktrees"
    sudo -n env PYTHONPATH="$PWD/benchmarks/conformance/src" \
      python3 "$d/trace_timestamp.py" "$run" "$d/fidelity.json"

Private tensor frames, exact launcher hashes and guard evidence remain
in the scratch lease directory on ai-deploy.
