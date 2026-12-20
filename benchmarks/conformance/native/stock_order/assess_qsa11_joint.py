"""Seal and assess descriptor-scoped layer-11 joint Q/K under the layer-7 K route."""

import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_coupled import by_wave, first_changed_token, span_differences, stable_projection
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, assess as across_placement, verify_probe
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.invariance_screen import assess_target_fidelity


def waves_by_owner(run, records):
    waves = rows(run, "held-width3.json")
    if len(records) != 3 or tuple(wave["label"] for wave in waves) != PLACEMENTS:
        raise ValueError("incomplete Q reference placement panel")
    result = {}
    for wave in waves:
        owner, = [item["owner"] for item in wave["outputs"] if item["case"] == "timestamp"]
        result[wave["label"]], = [item for item in records if item["owner"] == owner]
    return result


def seal(run, prior):
    verify_probe(run, prior)
    stable_projection(run, prior)
    k_seal = json.loads((run / "target/qsa-layer11-owned-seal.json").read_text())
    ranks = {}
    for rank in (0, 1):
        cells = ranks[str(rank)] = {}
        wave = waves_by_owner(run, rows(run, f"captures/qsa11-query-reference-rank{rank}.jsonl"))
        for item in wave.values():
            packed = str(item["packed"])
            frozen = k_seal["ranks"][str(rank)][packed]
            if (item["first_row"] != frozen["first_row"] or item["rows"] != frozen["rows"]
                    or item["weight"] != k_seal["weight"]):
                raise ValueError("Q calibration failed to reproduce sealed layer-11 K operands")
            require_sha(item["focal_q_reference"])
            current = {key: item[key] for key in ("first_row", "rows", "focal_q_reference")}
            if packed in cells and cells[packed] != current:
                raise ValueError("identical query geometry has multiple reference results")
            cells[packed] = current
        if cells.keys() != {"2846", "2853"}:
            raise ValueError("query calibration is missing a geometry")
        a, b = (cells[shape] for shape in ("2846", "2853"))
        if (a["rows"]["input"] != b["rows"]["input"]
                or a["focal_q_reference"] != b["focal_q_reference"]
                or a["rows"]["raw-q"] == b["rows"]["raw-q"]):
            raise ValueError("query witnesses no longer show stock inconsistency with a stable reference")
    return dict(layer=11, span=1424, weight=k_seal["weight"], ranks=ranks)


def compare(control, trial):
    stable_projection(trial, control)
    q_seal = json.loads((trial / "target/qsa-layer11-query-seal.json").read_text())
    projection = {}
    for rank in (0, 1):
        q = waves_by_owner(trial, rows(trial, f"captures/qsa11-query-applied-rank{rank}.jsonl"))
        k = by_wave(trial, rank, "qsa-piecewise-owned-key", 11)
        prior_k = by_wave(control, rank, "qsa-piecewise-owned-key", 11)
        cells = projection[str(rank)] = {}
        for wave in PLACEMENTS:
            arm = q[wave]
            ref = q_seal["ranks"][str(rank)][str(arm["packed"])]
            if (arm["physical"] != ref["first_row"] or arm["span"] != 1424
                    or not arm["peer_query_stock"] or arm["reference_sha256"] != ref["focal_q_reference"]):
                raise ValueError("trial did not realize the exact owned Q")
            if (k[wave]["raw_query_stock"] or not k[wave]["peer_key_stock"] or any(
                    value != prior_k[wave][key] for key, value in k[wave].items()
                    if key not in ("owner", "raw_query_stock"))):
                raise ValueError("joint projection changed previously qualified K evidence")
            cells[wave] = {key: value for key, value in arm.items() if key != "owner"}
    a, da = verifier_observations(control, control)
    b, db = verifier_observations(trial, trial)
    if da != db:
        raise ValueError("verifier descriptors changed")
    return dict(
        projection=projection, first_changed_token=first_changed_token(trial),
        control_spans=span_differences(control), candidate_spans=span_differences(trial),
        placement=across_placement(trial, require_wire_exact=False),
        same_placement=assess_target_fidelity([(row.case, row.surface) for row in a], a, b),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("seal", "compare"))
    parser.add_argument("run", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    print(json.dumps((seal if args.arm == "seal" else compare)(args.run, args.other), indent=2))
