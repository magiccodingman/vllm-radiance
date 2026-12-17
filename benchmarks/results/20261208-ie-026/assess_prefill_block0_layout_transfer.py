"""Check whether an authenticated Block 0 certificate transfers across mixed layouts."""

import argparse
import json
from pathlib import Path

from assess_heldout_dictionary_attn_hc1_candidate import certify_prefill_projection
from assess_independent_prefill_census import STEPS, assess, read


def assess_transfer(run, stock, prior_trace, checkpoint, prior_plan, plan):
    result = assess(run, stock, block0=True, orthogonal=True)
    current, prior = (root / "observer/panel-1" for root in (run, prior_trace))
    old_reference = read(prior_plan, "prefill-gdn0-reference.json")
    projections, comparisons = {}, {}
    for rank in (0, 1):
        admission = f"prefill-producer-rank-{rank}.json"
        a, b = (read(path, admission) for path in (current, prior))
        if ([row["input_hmac"] for row in a] != [row["input_hmac"] for row in b]
                or tuple(row["step"] for row in a) != STEPS
                or tuple(row["step"] for row in b) != STEPS):
            raise ValueError("cross-layout focal prompt did not match")
        layout = [(row["slot"], row["query_starts"]) for row in a]
        previous_layout = [(row["slot"], row["query_starts"]) for row in b]
        if any(layout[index][0] == previous_layout[index][0]
               or layout[index][1][-1] == previous_layout[index][1][-1] for index in (1, 2)):
            raise ValueError("mixed placement or total row count did not change")
        name = f"gdn1-prefill-operands-rank-{rank}.json"
        first, second = ([row for row in read(path, name) if row.get("phase") == "layer0.out_projection"]
                         for path in (current, prior))
        if any(tuple(row["next_step"] for row in group) != STEPS for group in (first, second)):
            raise ValueError("missing Block 0 projection placements")
        comparisons[rank] = dict(
            prior_geometry=previous_layout,
            alternate_geometry=layout,
            normalized_matches_prior=[x["fingerprints"]["normalized"] == y["fingerprints"]["normalized"]
                                      for x, y in zip(first, second, strict=True)],
            local_matches_prior=[x["fingerprints"]["local"] == y["fingerprints"]["local"]
                                 for x, y in zip(first, second, strict=True)],
        )
        projections[rank] = first

    reference = certify_prefill_projection(run, projections, checkpoint, plan)
    for rank, cell in reference.items():
        previous = old_reference[str(rank)]
        matches = all(cell[key] == previous[key] for key in ("input_sha256", "weight_sha256", "exact_sha256"))
        comparisons[rank]["certificate_matches_prior"] = matches
    result.update(layout_transfer=comparisons, checkpoint_reference=reference)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "stock", "prior_trace", "checkpoint", "prior_plan", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess_transfer(args.run, args.stock, args.prior_trace, args.checkpoint,
                                    args.prior_plan, args.plan), indent=2))
