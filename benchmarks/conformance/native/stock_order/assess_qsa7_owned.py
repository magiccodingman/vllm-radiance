"""Seal independent layer-7 K references and compare the guarded candidate."""
import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import assess as across_placement, PLACEMENTS, verify_probe
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.invariance_screen import assess_target_fidelity


def index_waves(run, rank, stream):
    traces = rows(run, f"captures/{stream}-rank{rank}.jsonl")
    waves = rows(run, "held-width3.json")
    if tuple(wave["label"] for wave in waves) != PLACEMENTS or len(traces) != len(waves):
        raise ValueError("owned-K fixture omitted a placement")
    result = {}
    for wave in waves:
        focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
        item, = [item for item in traces if item["owner"] == focal["owner"]]
        result[wave["label"]] = item
    return result


def seal(stock, frozen_stock):
    verify_probe(stock, frozen_stock)
    by_rank, weights = {}, set()
    for rank in (0, 1):
        cells = by_rank[str(rank)] = {}
        for item in index_waves(stock, rank, "qsa-piecewise-key-reference").values():
            if item["layer"] != 7 or item["first_row"] != {2846: 1422, 2853: 0}.get(item["packed"]):
                raise ValueError("wrong layer-7 projection calibration")
            for name in ("input", "raw-q", "raw-k"):
                require_sha(item["rows"][name])
            require_sha(item["focal_k_reference"])
            weights.add(require_sha(item["weight"]))
            descriptor = {k: item[k] for k in ("first_row", "rows", "focal_k_reference")}
            packed = str(item["packed"])
            if packed in cells and cells[packed] != descriptor:
                raise ValueError("repeated stock calibration differs at identical packed geometry")
            cells[packed] = descriptor
        if cells.keys() != {"2846", "2853"}:
            raise ValueError("both packed geometries require independent calibration")
        reference, peer = (cells[geometry] for geometry in ("2846", "2853"))
        if (reference["rows"]["input"] != peer["rows"]["input"]
                or reference["focal_k_reference"] != peer["focal_k_reference"]):
            raise ValueError("independent focal K does not reproduce across identical operands")
    weight, = weights
    return dict(layer=7, span=1424, weight=weight, ranks=by_rank)


def compare(stock, candidate):
    calibrated = json.loads((candidate / "target/qsa-layer7-owned-seal.json").read_text())
    baseline_obs, baseline_descriptors = verifier_observations(stock, stock)
    candidate_obs, candidate_descriptors = verifier_observations(candidate, candidate)
    if baseline_descriptors != candidate_descriptors:
        raise ValueError("candidate changed verifier descriptors")
    panel = {}
    for rank in (0, 1):
        projection = index_waves(candidate, rank, "qsa-piecewise-owned-key")
        a = index_waves(stock, rank, "qsa7-cutoff")
        b = index_waves(candidate, rank, "qsa7-cutoff")
        cells = panel[str(rank)] = {}
        base_keys, base_scores = b["baseline"]["hashes"]["keys"], b["baseline"]["hashes"]["scores"]
        hidden = index_waves(candidate, rank, "qsa-producer-12146")
        for label, event in projection.items():
            reference = calibrated["ranks"][str(rank)][str(event["packed"])]
            if ((event["layer"], event["mode"], event["calls"], event["owned"]) != (7, "PIECEWISE", 1, 1424)
                    or event["physical"] != reference["first_row"]
                    or event["reference_key_sha256"] != reference["focal_k_reference"]
                    or not event["raw_query_stock"] or not event["peer_key_stock"]):
                raise ValueError("layer 7 candidate failed ownership or independent reference")
            if a[label]["hashes"]["query"] != b[label]["hashes"]["query"]:
                raise ValueError("candidate changed layer-7 focal query")
            selection = hidden[label]["boundaries"]["qsa7-selected"]["selected"]
            baseline_selection = hidden["baseline"]["boundaries"]["qsa7-selected"]["selected"]
            cells[label] = dict(
                layer7_selection_exact=selection == baseline_selection,
                changed_key_rows=event["changed_key_rows"],
                exact_projection_sha256=event["reference_key_sha256"],
                layer7_cached_keys_invariant=b[label]["hashes"]["keys"] == base_keys,
                layer7_cached_scores_invariant=b[label]["hashes"]["scores"] == base_scores,
            )
    return dict(projection=panel, stock_placement=across_placement(stock),
                candidate_placement=across_placement(candidate, require_wire_exact=False),
                stock_candidate=assess_target_fidelity(
                    [(item.case, item.surface) for item in baseline_obs], baseline_obs, candidate_obs
                ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("seal", "compare"))
    parser.add_argument("stock", type=Path)
    parser.add_argument("other", type=Path)
    args = parser.parse_args()
    print(json.dumps((seal if args.arm == "seal" else compare)(args.stock, args.other), indent=2))
