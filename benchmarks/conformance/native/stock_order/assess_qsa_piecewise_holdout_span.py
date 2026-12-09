"""Locate the earliest changed measured row and prompt-tail stage."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_holdout_tail import assess as assess_tail
from qsa_long_boundary_trace import PROPAGATION_TAPS, SPAN_TAPS
from qwen_r9700_lab.diagnostic_contract import require_sha


def capture_panel(run, rank):
    wire = rows(run, "held-width3.json")
    traces = [rows(run, f"captures/qsa-long-{stream}-rank{rank}.jsonl")
              for stream in ("hidden", "span")]
    if len(wire) != 3 or any(len(trace) != len(wire) for trace in traces):
        raise ValueError("packed propagation capture does not cover all placements")
    panel = {}
    for wave in wire:
        focal, = [item["owner"] for item in wave["outputs"] if item["case"] == "timestamp"]
        tail, span = [next(row for row in trace if row["owner"] == focal) for trace in traces]
        if (tail["mode"], span["mode"]) != ("PIECEWISE", "PIECEWISE") or any(
            tail[key] != span[key] for key in ("size", "logical", "positions")
        ):
            raise ValueError("full-span capture lacks matching tail ownership")
        panel[wave["label"]] = (tail, span)
    return panel


def compare(stock, candidate, seal_path, prior_holdout, prior_tail):
    observed = assess_tail(stock, candidate, seal_path, prior_holdout)
    observed = json.loads(json.dumps(observed))
    prior = json.loads(prior_tail.read_text())
    if any(observed[key] != prior[key] for key in ("wire", "fidelity", "ranks")):
        raise ValueError("span probe changed the frozen prompt-tail comparison")
    result = {}
    for rank in (0, 1):
        a, b = [capture_panel(run, rank) for run in (stock, candidate)]
        ranks = result[str(rank)] = {}
        for label, (left, left_span) in a.items():
            right, right_span = b[label]
            logical = dict(zip(left["logical"], left["positions"], strict=True))
            if logical != dict(zip(right["logical"], right["positions"], strict=True)):
                raise ValueError("packed probe changed logical positions")
            cases = ranks[label] = {}
            for case, last in logical.items():
                spans = {}
                for site in SPAN_TAPS:
                    l, r = [entry["spans"][site][case] for entry in (left_span, right_span)]
                    if len(l) != len(r) or not l:
                        raise ValueError("packed span sizes differ")
                    first = last - len(l) + 1
                    differences = [first + index for index, pair in enumerate(zip(l, r, strict=True))
                                   if require_sha(pair[0]) != require_sha(pair[1])]
                    spans[site] = dict(rows=len(l), first=first, last=last,
                                       differing_rows=len(differences), differing_positions=differences)
                stages = [site for site in PROPAGATION_TAPS
                          if left["boundaries"][site][case] != right["boundaries"][site][case]]
                cases[case] = dict(spans=spans, differing_tail_stages=stages,
                                   first_measured_tail_difference=stages[0] if stages else None)
    return dict(preserves_prior_tail_evidence=True, ranks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "candidate", "seal_path", "prior_holdout", "prior_tail"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
