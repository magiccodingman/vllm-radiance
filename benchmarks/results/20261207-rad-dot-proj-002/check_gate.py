"""Gate later checks against admitted shapes, selector parity and forced logits."""
import json
from pathlib import Path
import sys


def check(selector, fidelity):
    selectors = json.loads(selector.read_text())
    comparisons = json.loads(fidelity.read_text())["fidelity_verified_cross_mode_comparisons"]
    if len(selectors) != 4 or len(comparisons) != 4:
        raise ValueError("expected two exact repetitions in each lane")
    details = [rank for record in selectors for rank in record["ranks"]]
    dispatch = all(
        arm["metadata"].get("projection_candidate") is True
        for rank in details for arm in rank["arms"]
    )
    selector_gate = dispatch and all(
        r["query_changed_values"] == 0 and r["compressed_keys_changed_rows"] == 0
        and r["arms"][0]["n"] == r["arms"][1]["n"] == 3039
        and r["scores_changed"] == 0 and r["blocks_order_exact"]
        and r["selected_tokens_order_exact"]
        and all(x["native_blocks_exact"] and x["native_expansion_exact"] for x in r["arms"])
        for r in details
    )
    full_logits = selector_gate and all(
        not any(c["full_logit_differing_positions_by_peer"]) for c in comparisons
    )
    return {"dispatch_proven": dispatch, "selector_exact": selector_gate,
            "forced_full_logits_exact": full_logits}


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), indent=2))
