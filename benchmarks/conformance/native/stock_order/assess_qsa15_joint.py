"""Verify layer-15 joint Q/K and diagnose any remaining matched-history failures."""

import argparse
import json
from pathlib import Path

from assess_qsa11_joint import waves_by_owner
from assess_qsa15_gdn16_span import attest
from assess_qsa_coupled import by_wave, first_changed_token, span_differences, stable_projection
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, assess as across_placement


def compare(candidate, prior):
    stable_projection(candidate, prior)
    if span_differences(candidate) != span_differences(prior):
        raise ValueError("layer-15 trial disturbed the upstream QSA span")
    k_seal = json.loads((candidate / "target/qsa-layer15-owned-seal.json").read_text())
    q_seal = json.loads((candidate / "target/qsa-layer15-query-seal.json").read_text())
    ranks = {}
    for rank in (0, 1):
        previous = by_wave(prior, rank, "qsa-piecewise-owned-key", 11)
        current = by_wave(candidate, rank, "qsa-piecewise-owned-key", 11)
        for wave in PLACEMENTS:
            if {k: v for k, v in previous[wave].items() if k != "owner"} != {
                k: v for k, v in current[wave].items() if k != "owner"
            }:
                raise ValueError("layer-15 trial changed the earlier joint projection")
        cert_k = by_wave(candidate, rank, "qsa-piecewise-owned-key", 15)
        cert_q = waves_by_owner(candidate, rows(candidate, f"captures/qsa15-query-applied-rank{rank}.jsonl"))
        scores = waves_by_owner(candidate, rows(candidate, f"captures/qsa15-residual-selector-rank{rank}.jsonl"))
        panel = ranks[str(rank)] = {}
        for wave in PLACEMENTS:
            k, q = cert_k[wave], cert_q[wave]
            geometry = str(k["packed"])
            expected_k, expected_q = [seal["ranks"][str(rank)][geometry] for seal in (k_seal, q_seal)]
            if (k["reference_key_sha256"] != expected_k["focal_k_reference"]
                    or q["reference_sha256"] != expected_q["focal_q_reference"]
                    or k["physical"] != expected_k["first_row"] or q["physical"] != expected_q["first_row"]
                    or not k["peer_key_stock"] or not q["peer_query_stock"]):
                raise ValueError("layer-15 candidate failed reference or ownership")
            panel[wave] = dict(changed_query_rows=q["changed_query_rows"], changed_key_rows=k["changed_key_rows"],
                               selector_operand_exact={pos: item["hashes"] == scores["baseline"]["reports"][pos]["hashes"]
                                                       for pos, item in scores[wave]["reports"].items()})
    return dict(projection=ranks, placements=across_placement(candidate, require_wire_exact=False),
                propagation=attest(candidate), first_changed_token=first_changed_token(candidate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("prior", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
