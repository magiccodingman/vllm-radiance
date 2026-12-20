"""Check a PIECEWISE live-metadata candidate against the exact eager control."""
import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_long_selector_trace import compare_selectors
from assess_qsa_piecewise_control import assess
from qwen_r9700_lab.invariance_screen import assess_target_fidelity


def check(eager, candidate, passive_eager):
    wire = assess(candidate, eager)
    original, stock_types = verifier_observations(eager, passive_eager, selector_required=False)
    repaired, candidate_types = verifier_observations(candidate, candidate, selector_required=False)
    if stock_types != candidate_types:
        raise ValueError("live-metadata verifier descriptor changed")
    fidelity = assess_target_fidelity([(row.case, row.surface) for row in original], original, repaired)
    selectors = compare_selectors(eager, candidate)
    widths = []
    for cases in selectors.values():
        for row in cases.values():
            stock, test = row["eager"], row["piecewise"]
            cap = test["max_seq_len"]
            matched = all(stock[key] == test[key] for key in
                          ("position", "scheduled_position", "sequence_length", "visible", "columns", "backend"))
            width = min(test["table_capacity"], (cap + 3) // 4) if cap is not None else test["table_capacity"]
            widths.append(matched and test["columns"] >= test["visible"] and test["columns"] == width
                          and test["finite_visible_scores"] == test["visible"]
                          and test["invalid_visible_pages"] == 0
                          and all(row[name]["compared"] == test["visible"] and not row[name]["differing"]
                                  for name in ("key_groups", "score_groups")))
    wire_exact = all(wave["mode"] == "PIECEWISE" and all(all(case.values()) for case in wave["cases"].values())
                     for wave in wire["waves"].values())
    return dict(wire=wire, selector_ranks=selectors, fidelity=fidelity,
                full_selector_exact=bool(widths) and all(widths),
                passed=wire_exact and bool(widths) and all(widths) and fidelity["preserves_target"] is True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("eager", "candidate", "passive_eager"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
