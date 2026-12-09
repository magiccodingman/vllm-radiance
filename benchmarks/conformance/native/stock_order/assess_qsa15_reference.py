"""Classify all three layer-15 disagreements with independently sealed operands."""
import argparse
import json
from pathlib import Path

from assess_qsa11_residual import assess
from assess_qsa15_gdn16_span import attest
from assess_qsa_coupled import by_wave
from qwen_r9700_lab.diagnostic_contract import require_sha

POSITIONS = (11456, 11622, 11666)


def certify(run, prior, earlier):
    if attest(run, prior) != attest(prior, earlier):
        raise ValueError("layer-15 calibration perturbed the frozen GDN propagation")
    ranks, weights = {}, set()
    for rank in (0, 1):
        cells = ranks[str(rank)] = {}
        for item in by_wave(run, rank, "qsa-piecewise-key-reference", 15).values():
            packed = item["packed"]
            if item["first_row"] != {2846: 1422, 2853: 0}.get(packed):
                raise ValueError("unexpected layer-15 projection reference scope")
            fields = ("first_row", "rows", "focal_q_reference", "focal_k_reference")
            payload = {k: item[k] for k in fields}
            for digest in (*payload["rows"].values(), payload["focal_q_reference"], payload["focal_k_reference"]):
                require_sha(digest)
            weights.add(require_sha(item["weight"]))
            if str(packed) in cells and cells[str(packed)] != payload:
                raise ValueError("repeated layer-15 geometry changed the reference")
            cells[str(packed)] = payload
        if cells.keys() != {"2846", "2853"}:
            raise ValueError("layer-15 projection lacks a matched geometry")
    weight, = weights
    return dict(layer=15, span=1424, weight=weight, ranks=ranks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("seal", "assess"))
    for name in ("run", "prior", "earlier"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    certificate = certify(args.run, args.prior, args.earlier)
    result = certificate if args.mode == "seal" else assess(args.run, args.prior, layer=15, positions=POSITIONS)
    print(json.dumps(result, indent=2))
