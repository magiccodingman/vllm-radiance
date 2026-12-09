"""Localize the first measured mismatch in the matched long-prefill pair."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_verifier import compare
from qsa_long_boundary_trace import BOUNDARIES, QSA_BOUNDARIES


def assess(eager, piecewise, passive_eager, passive_piecewise, expected_verifier):
    verifier = compare(eager, piecewise, passive_eager, passive_piecewise)
    verifier = json.loads(json.dumps(verifier))
    if any(expected_verifier.get(key) != value for key, value in verifier.items()):
        raise ValueError("hidden-state tracing changed the frozen verifier comparison")
    arms = [(eager, "NONE"), (piecewise, "PIECEWISE")]
    reports = {}
    for rank in (0, 1):
        by_arm = []
        for root, mode in arms:
            output = {}
            wires = rows(root, "held-width3.json")
            trace = rows(root, f"captures/qsa-long-hidden-rank{rank}.jsonl")
            if len(trace) != len(wires) or len(wires) != 3:
                raise ValueError("hidden-state trace requires the full frozen three-wave panel")
            for wave in wires:
                owner, = [case["owner"] for case in wave["outputs"] if case["case"] == "timestamp"]
                record, = [entry for entry in trace if entry["owner"] == owner]
                if record["mode"] != mode or tuple(site for site in record["boundaries"] if site in BOUNDARIES) != BOUNDARIES:
                    raise ValueError("hidden trace changed the declared mode or stage panel")
                for case, pos in zip(record["logical"], record["positions"], strict=True):
                    key = f"{wave['label']}:{case}"
                    if key in output or pos != verifier["first_decisions"][key]["position"]:
                        raise ValueError("hidden row lacks committed prompt-tail custody")
                    output[key] = {site: values[case] for site, values in record["boundaries"].items()}
            by_arm.append(output)
        left, right = by_arm
        if left.keys() != right.keys():
            raise ValueError("hidden rows differ in ownership")
        reports[str(rank)] = {}
        for key in left:
            changed = [site for site in BOUNDARIES if left[key][site] != right[key][site]]
            qsa_sites = [site for site in QSA_BOUNDARIES if site in left[key] and site in right[key]]
            reports[str(rank)][key] = dict(
                qsa_exact={site: left[key][site] == right[key][site] for site in qsa_sites},
                qsa_unobserved={arm: [site for site in QSA_BOUNDARIES if site not in data[key]]
                                for arm, data in (("eager", left), ("piecewise", right))},
                first_measured_change=changed[0] if changed else None, changed=changed,
                nonfinite={arm: {site: val["nonfinite"] for site, val in data[key].items()
                                 if val["nonfinite"]} for arm, data in (("eager", left), ("piecewise", right))},
            )
    return dict(frozen_verifier=True, ordered_boundaries=BOUNDARIES, ranks=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("eager", "piecewise", "passive_eager", "passive_piecewise"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("expected_verifier", type=Path)
    args = parser.parse_args()
    args.expected_verifier = json.loads(args.expected_verifier.read_text())
    print(json.dumps(assess(**vars(args)), indent=2))
