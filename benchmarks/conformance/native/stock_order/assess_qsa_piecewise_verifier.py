"""Localize prefill differences only over identical committed prefixes."""
import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_piecewise_control import assess
from qwen_r9700_lab.invariance_screen import assess_target_fidelity


def compare(eager, piecewise, passive_eager, passive_piecewise):
    wire = assess(piecewise, eager)
    if wire != assess(passive_piecewise, passive_eager):
        raise ValueError("verifier observer changed the frozen graph comparison")
    original, left_descriptors = verifier_observations(eager, passive_eager, selector_required=False)
    captured, right_descriptors = verifier_observations(piecewise, passive_piecewise, selector_required=False)
    if left_descriptors != right_descriptors:
        raise ValueError("graph mode changes the verifier dtype panel")
    fidelity = assess_target_fidelity([(row.case, row.surface) for row in original], original, captured)
    cases = {}
    for row in original:
        case, position = row.case.rsplit(":position", 1)
        cases.setdefault(case, int(position))
        cases[case] = min(cases[case], int(position))
    first = {}
    for case, position in cases.items():
        row_id = f"{case}:position{position}"
        paired = [surface for name, surface in fidelity["compared"] if name == row_id]
        if set(paired) != {"logits-rank0", "head-rank0", "head-rank1"}:
            raise ValueError("first committed verifier does not share the sealed prompt")
        first[case] = dict(position=position, changed=[surface for name, surface in fidelity["mismatches"]
                                                       if name == row_id])
    return dict(wire=wire, observer_preserved_wire=True, first_decisions=first, full_history_fidelity=fidelity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("eager", "piecewise", "passive_eager", "passive_piecewise"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
