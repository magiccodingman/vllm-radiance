"""Localize the first residual late-layer QSA difference in one frozen serving panel."""
import argparse
import json
from pathlib import Path

from assess_qsa_coupled import by_wave, first_changed_token, span_differences
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, assess as peer_assessment, verify_probe

LAYERS = (19, 23, 27, 31, 35, 39)
SITES = tuple(f"qsa{layer}-sparse-output" for layer in LAYERS) + (
    "qsa19-index-input", "qsa19-index-raw-q", "qsa19-index-raw-k",
)


def assess(run, prior, *, require_frozen=True):
    if require_frozen:
        verify_probe(run, prior)
    if span_differences(run) != span_differences(prior):
        raise ValueError("census perturbed frozen layer-11 sparse outputs")
    ranks = {}
    for rank in (0, 1):
        for layer in (7, 11, 15):
            actual, frozen = [by_wave(arm, rank, "qsa-piecewise-owned-key", layer) for arm in (run, prior)]
            for placement in PLACEMENTS:
                if {k: v for k, v in actual[placement].items() if k != "owner"} != {
                    k: v for k, v in frozen[placement].items() if k != "owner"
                }:
                    raise ValueError("late census disturbed a previous QSA intervention")
        traces = rows(run, f"captures/qsa-late-span-rank{rank}.jsonl")
        waves = rows(run, "held-width3.json")
        if len(traces) != 3 or tuple(w["label"] for w in waves) != PLACEMENTS:
            raise ValueError("incomplete late census placement coverage")
        arms = {}
        for wave in waves:
            focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
            trace, = [item for item in traces if item["owner"] == focal["owner"]]
            focal_segment = trace["logical"].index("timestamp")
            if trace["positions"][focal_segment] != 12303 or set(trace["spans"]) != set(SITES):
                raise ValueError("late QSA census does not cover the authenticated suffix")
            arms[wave["label"]] = trace["spans"]
        baseline = arms["baseline"]
        result = ranks[str(rank)] = {}
        for placement in PLACEMENTS[1:]:
            candidate = arms[placement]
            sites = result[placement] = {}
            for name in SITES:
                a, b = baseline[name], candidate[name]
                if a["dtype"] != b["dtype"] or a["shape"] != b["shape"] or len(a["rows"]) != 1424:
                    raise ValueError("late census has inconsistent span descriptors")
                changed = [10880+i for i, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True)) if x != y]
                sites[name] = dict(count=len(changed), first=changed[0] if changed else None,
                                   positions=changed if len(changed) <= 32 else changed[:32],
                                   positions_truncated=len(changed) > 32)
    report = peer_assessment(run, require_wire_exact=False)
    return dict(spans=ranks, first_changed_token=first_changed_token(run),
                tail_boundaries={r:{p:v["first_measured_boundary"] for p,v in placements.items()}
                                 for r,placements in report["ranks"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("prior", type=Path)
    print(json.dumps(assess(**vars(p.parse_args())), indent=2))
