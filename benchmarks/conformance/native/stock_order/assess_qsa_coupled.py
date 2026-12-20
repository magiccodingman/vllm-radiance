"""Certify and adjudicate a two-layer owned-K intervention."""
import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, assess as across_placement, verify_probe
from assess_qsa_piecewise_holdout_span import capture_panel
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.invariance_screen import assess_target_fidelity


def by_wave(run, rank, stream, layer):
    traces = [row for row in rows(run, f"captures/{stream}-rank{rank}.jsonl") if row["layer"] == layer]
    waves = rows(run, "held-width3.json")
    if len(traces) != 3 or tuple(wave["label"] for wave in waves) != PLACEMENTS:
        raise ValueError("layer does not cover the complete placement panel")
    result = {}
    for wave in waves:
        focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
        item, = [row for row in traces if row["owner"] == focal["owner"]]
        result[wave["label"]] = item
    return result


def stable_projection(run, prior):
    for rank in (0, 1):
        actual, frozen = [by_wave(arm, rank, "qsa-piecewise-owned-key", 7) for arm in (run, prior)]
        for label in PLACEMENTS:
            if {k: v for k, v in actual[label].items() if k != "owner"} != {
                k: v for k, v in frozen[label].items() if k != "owner"
            }:
                raise ValueError("layer-7 intervention changed between coupled arms")


def seal(calibrate, prior):
    verify_probe(calibrate, prior)
    stable_projection(calibrate, prior)
    weights, ranks = set(), {}
    for rank in (0, 1):
        cells = ranks[str(rank)] = {}
        for item in by_wave(calibrate, rank, "qsa-piecewise-key-reference", 11).values():
            packed = item["packed"]
            if item["first_row"] != {2846: 1422, 2853: 0}.get(packed):
                raise ValueError("wrong layer-11 reference placement")
            weights.add(require_sha(item["weight"]))
            for name in ("input", "raw-q", "raw-k"):
                require_sha(item["rows"][name])
            require_sha(item["focal_k_reference"])
            cell = {k: item[k] for k in ("first_row", "rows", "focal_k_reference")}
            if str(packed) in cells and cells[str(packed)] != cell:
                raise ValueError("duplicate layer-11 geometry differs under stock calibration")
            cells[str(packed)] = cell
        if cells.keys() != {"2846", "2853"}:
            raise ValueError("incomplete layer-11 geometry panel")
    weight, = weights
    return dict(layer=11, span=1424, weight=weight, ranks=ranks)


def first_changed_token(run):
    trajectories = {}
    for wave in rows(run, "held-width3.json"):
        focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
        payload = run / "target/evidence" / f"wire-{focal['owner']}.json"
        trajectories[wave["label"]] = json.loads(payload.read_text())["tokens"]
    first = trajectories["baseline"]
    return {
        label: next((i + 1 for i, (a, b) in enumerate(zip(first, other, strict=True)) if a != b), None)
        for label, other in trajectories.items() if label != "baseline"
    }


def span_differences(run):
    result = {}
    for rank in (0, 1):
        panel = capture_panel(run, rank)
        base = panel["baseline"][1]["spans"]
        result[str(rank)] = {}
        for placement in PLACEMENTS[1:]:
            other = panel[placement][1]["spans"]
            result[str(rank)][placement] = {
                site: [10880+i for i, (a, b) in enumerate(
                    zip(hashes["timestamp"], other[site]["timestamp"], strict=True)) if a != b]
                for site, hashes in base.items()
            }
    return result


def compare(calibrate, candidate):
    stable_projection(candidate, calibrate)
    reference = json.loads((candidate / "target/qsa-layer11-owned-seal.json").read_text())
    projection = {}
    for rank in (0, 1):
        cells = projection[str(rank)] = {}
        for label, event in by_wave(candidate, rank, "qsa-piecewise-owned-key", 11).items():
            expected = reference["ranks"][str(rank)][str(event["packed"])]
            if ((event["calls"], event["owned"], event["mode"]) != (1, 1424, "PIECEWISE")
                    or event["physical"] != expected["first_row"]
                    or event["reference_key_sha256"] != expected["focal_k_reference"]
                    or not event["raw_query_stock"] or not event["peer_key_stock"]):
                raise ValueError("coupled layer 11 escaped the independently sealed descriptor")
            cells[label] = {k: event[k] for k in ("physical", "packed", "changed_key_rows", "reference_key_sha256")}

    a, da = verifier_observations(calibrate, calibrate)
    b, db = verifier_observations(candidate, candidate)
    if da != db:
        raise ValueError("coupled verifier descriptors differ")
    return dict(projection=projection, layer11_span_differences={
                    "layer7_only": span_differences(calibrate), "coupled": span_differences(candidate)},
                first_changed_candidate_token=first_changed_token(candidate),
                layer7_only=across_placement(calibrate, require_wire_exact=False),
                coupled=across_placement(candidate, require_wire_exact=False),
                same_placement=assess_target_fidelity([(row.case, row.surface) for row in a], a, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("seal", "compare"))
    parser.add_argument("calibrate", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    print(json.dumps((seal if args.arm == "seal" else compare)(args.calibrate, args.other), indent=2))
