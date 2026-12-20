"""Build a new immutable QSA bundle only after bounded independent calibration."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_peer_geometry import assess as peer_geometry_assess
from assess_qsa11_joint import waves_by_owner
from assess_qsa_coupled import by_wave, first_changed_token
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, assess as across_placement, verify_probe
from qwen_r9700_lab.qsa_reference_bundle import (
    LAYERS, PEER_GEOMETRY_PLACEMENT, PLACEMENT, encode, load_bundle, validate,
)


def certify(run, prior, *, geometry_stock=None):
    placement = PLACEMENT if geometry_stock is None else PEER_GEOMETRY_PLACEMENT
    sites = {layer: dict(weight=site["weight"], pieces=site["pieces"], ranks={})
             for layer, site in prior["sites"].items()}
    results = {}
    for rank in (0, 1):
        outcome = results[str(rank)] = {}
        records = rows(run, f"captures/qsa-fresh-reference-rank{rank}.jsonl")
        if len(records) != len(LAYERS) * len(PLACEMENTS):
            raise ValueError("fresh calibration omitted a rank, layer, or placement")
        for layer in LAYERS:
            site = sites[str(layer)]
            ranks = site["ranks"][str(rank)] = {}
            events = by_wave(run, rank, "qsa-piecewise-owned-key", layer)
            wave = waves_by_owner(run, [item for item in records if item["layer"] == layer])
            for name, item in wave.items():
                event = events[name]
                if (item["weight"] != site["weight"]
                        or event["reference_key_sha256"] != item["reference"]["k"]
                        or event["physical"] != item["first_row"] or not event["peer_key_stock"]):
                    raise ValueError("fresh projection output failed its independent K reference")
                if "q" in site["pieces"]:
                    q = waves_by_owner(run, rows(run, f"captures/qsa{layer}-query-applied-rank{rank}.jsonl"))[name]
                    if q["reference_sha256"] != item["reference"]["q"] or not q["peer_query_stock"]:
                        raise ValueError("fresh projection output failed its independent Q reference")
                packed = str(item["packed"])
                cell = {key: item[key] for key in ("first_row", "rows", "reference")}
                if packed in ranks and ranks[packed] != cell:
                    raise ValueError("fresh calibration changed under the identical geometry repeat")
                ranks[packed] = cell
            a, b = (ranks[packed] for packed in placement)
            outcome[str(layer)] = dict(
                hidden_exact=a["rows"]["input"] == b["rows"]["input"],
                canonical_exact=a["reference"] == b["reference"],
                raw_stock_q_differs=a["rows"]["raw-q"] != b["rows"]["raw-q"],
                raw_stock_k_differs=a["rows"]["raw-k"] != b["rows"]["raw-k"],
                new_focal_input=a["rows"]["input"] != prior["sites"][str(layer)]["ranks"][str(rank)]["2846"]["rows"]["input"],
            )
    if geometry_stock is None and not all(rank["7"]["new_focal_input"] for rank in results.values()):
        raise ValueError("fresh calibration did not change the initial owned projection input")
    bundle = {**prior, "sites": sites}
    if geometry_stock is None:
        panel = across_placement(run, require_wire_exact=False)
    else:
        bundle["version"] = 2
        panel = peer_geometry_assess(run, geometry_stock)
    report = dict(ranks=results, placement=panel,
                  first_changed_token=first_changed_token(run))
    return bundle, report


def verify_replay(run, calibrated, *, geometry_stock=None):
    if geometry_stock is None:
        verify_probe(run, calibrated)
        panel = across_placement(run, require_wire_exact=False)
    else:
        if verifier_observations(run, calibrated, selector_required=False) != verifier_observations(
                calibrated, calibrated, selector_required=False):
            raise ValueError("sealed geometry replay changed a committed verifier surface")
        panel = peer_geometry_assess(run, geometry_stock)
    for rank in (0, 1):
        for layer in LAYERS:
            streams = ("qsa-piecewise-owned-key",) if layer == 7 else (
                "qsa-piecewise-owned-key", f"qsa{layer}-query-applied")
            for stream in streams:
                arms = []
                for arm in (run, calibrated):
                    cells = (by_wave(arm, rank, stream, layer) if stream == "qsa-piecewise-owned-key"
                             else waves_by_owner(arm, rows(arm, f"captures/{stream}-rank{rank}.jsonl")))
                    arms.append({wave: {k: v for k, v in cell.items() if k != "owner"}
                                 for wave, cell in cells.items()})
                if arms[0] != arms[1]:
                    raise ValueError("sealed fresh-history replay changed an owned projection receipt")
    return dict(reproduced=True, placement=panel,
                first_changed_token=first_changed_token(run))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("prior_sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--geometry-stock", type=Path)
    args = parser.parse_args()
    bundle, report = certify(args.run, load_bundle(args.prior, args.prior_sha256),
                             geometry_stock=args.geometry_stock)
    if args.output is not None:
        if args.geometry_stock is not None and not all(
                item["preserves_target"] for item in report["placement"]["focal_verifier_fidelity"].values()):
            raise ValueError("geometry calibration has not preserved focal verifier parity")
        payload = encode(validate(bundle))
        with args.output.open("xb") as out:
            out.write(payload)
        report["bundle_sha256"] = sha256(payload).hexdigest()
    print(json.dumps(report, indent=2))
