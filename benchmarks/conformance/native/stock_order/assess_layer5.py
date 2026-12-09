"""Compare the layer-5 probe and ensure the IE-017 causal witness survives."""
import json
from pathlib import Path
import sys

from assess_focal import main


def assess(run, frozen, prior):
    result = json.loads(json.dumps(main(run, frozen)))
    for key in ("stock_fidelity", "candidate_repeatability",
                "timestamp_candidate_vs_stock_solo",
                "timestamp_candidate_solo_vs_mixed", "key_mixed_positions"):
        if result[key] != prior[key]:
            raise ValueError(f"observer changed the frozen focal witness: {key}")
    for rank, record in result["ranks"].items():
        if record["model"] != prior["ranks"][rank]["model"]:
            raise ValueError(f"observer changed model boundaries on rank {rank}")
        record["layer5_gdn"] = record.pop("gdn")
        record["layer5_stock_vs_candidate_solo"] = record.pop("gdn_stock_vs_candidate_solo")
        record["layer5_stock_vs_candidate_mixed"] = record.pop("gdn_stock_vs_candidate_mixed")
        if record["layer5_gdn"] is None:
            raise ValueError(f"missing layer 5 probe on rank {rank}")
    return result


if __name__ == "__main__":
    run, frozen, prior = map(Path, sys.argv[1:])
    print(json.dumps(assess(run, frozen, json.loads(prior.read_text())), indent=2))
