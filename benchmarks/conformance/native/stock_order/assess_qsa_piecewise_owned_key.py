"""Qualify the live K intervention against the existing exact references."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_metadata_repair import check


def compare(eager, candidate, passive_eager, prior_k):
    downstream = check(eager, candidate, passive_eager)
    prior = json.loads(prior_k.read_text())
    requests = rows(candidate, "held-width3.json")
    seal = json.loads((candidate / "target/qsa-layer11-owned-seal.json").read_text())
    results = {}
    for rank in (0, 1):
        evidence = rows(candidate, f"captures/qsa-piecewise-owned-key-rank{rank}.jsonl")
        if len(evidence) != len(requests):
            raise ValueError("live K does not cover the frozen request waves")
        cells = {}
        for wave in requests:
            owner, = [item["owner"] for item in wave["outputs"] if item["case"] == "timestamp"]
            event, = [row for row in evidence if row["owner"] == owner]
            reference = seal["ranks"][str(rank)][str(event["packed"])]
            label = wave["label"]
            if (not event["raw_query_stock"] or not event["peer_key_stock"]
                    or (event["mode"], event["calls"], event["owned"]) != ("PIECEWISE", 1, 1424)
                    or event["physical"] != reference["first_row"]
                    or event["reference_key_sha256"] != reference["focal_k_reference"]
                    or event["changed_key_rows"] != prior["ranks"][str(rank)][label]["changed_key_rows"]):
                raise ValueError("live K differs from the independently qualified ownership and projection evidence")
            cells[label] = {key: value for key, value in event.items() if key != "owner"}
        results[str(rank)] = cells
    return dict(owned_key=results, downstream=downstream, passed=downstream["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eager", "candidate", "passive_eager", "prior_k"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
