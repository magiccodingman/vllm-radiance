"""Compare the prompt-tail cutoff and sparse output on the independent pair."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_independent import compare
from assess_qsa_piecewise_owned_cutoff import cutoff_panel
from qsa_long_boundary_trace import QSA_BOUNDARIES


def trace_panel(root, rank):
    wire = rows(root, "held-width3.json")
    traces = rows(root, f"captures/qsa-long-hidden-rank{rank}.jsonl")
    if len(wire) != len(traces) or len(traces) != 3:
        raise ValueError("prompt-tail trace does not cover its three placements")
    report = {}
    for wave in wire:
        focal, = [row["owner"] for row in wave["outputs"] if row["case"] == "timestamp"]
        trace, = [event for event in traces if event["owner"] == focal]
        if trace["mode"] != "PIECEWISE" or not set(QSA_BOUNDARIES).issubset(trace["boundaries"]):
            raise ValueError("missing layer-11 attention outputs or runner mode")
        report[wave["label"]] = dict(
            positions=dict(zip(trace["logical"], trace["positions"], strict=True)),
            cases={case: {site: trace["boundaries"][site][case] for site in (*QSA_BOUNDARIES, "final-carry")}
                   for case in trace["logical"]},
        )
    return report


def assess(stock, candidate, seal_path, prior):
    result = compare(stock, candidate, seal_path, cutoff_position=12303)
    frozen = json.loads(prior.read_text())
    for field in ("wire", "fidelity"):
        if json.loads(json.dumps(result[field])) != frozen[field]:
            raise ValueError("prompt-tail instrumentation changed the original wire or verifier outcomes")
    refs = [cutoff_panel(run, position=12303) for run in (stock, candidate)]
    for rank, cases in result["ranks"].items():
        a, b = [trace_panel(run, rank) for run in (stock, candidate)]
        for arm, receipt in cases.items():
            if a[arm]["positions"] != b[arm]["positions"] or a[arm]["positions"]["timestamp"] != 12303:
                raise ValueError("tail trace does not match the focal verifier decision")
            rows_for_cutoff = [ref[rank][arm] for ref in refs]
            for name in ("blocks", "selected"):
                field = name + "_membership"
                receipt[field + "_exact"] = rows_for_cutoff[0][field] == rows_for_cutoff[1][field]
                receipt[name + "_valid"] = [row[name + "_valid"] for row in rows_for_cutoff]
            receipt["tail_attention_exact"] = {
                case: {site: a[arm]["cases"][case][site] == b[arm]["cases"][case][site]
                       for site in (*QSA_BOUNDARIES, "final-carry")}
                for case in ("timestamp", "key")
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "candidate", "seal_path", "prior"):
        parser.add_argument(name, type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
