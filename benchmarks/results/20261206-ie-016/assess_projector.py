"""Assess the isolated query producer after same-arm wire and trace fidelity."""
import json
from pathlib import Path
import sys


def main(root, fidelity):
    comparisons = []
    for control in json.loads(fidelity.read_text())["fidelity_verified_cross_mode_comparisons"]:
        tags = (control["target"], control["width_three"])
        comparisons.append({"tags": tags, "ranks": []})
        for rank in (0, 1):
            left, right = [
                json.loads((root / lane / "captures" / f"{tag}-projector-rank-{rank}.json").read_text())
                for lane, tag in zip(("target", "width-three"), tags, strict=True)
            ]
            metrics = {
                "ranks": [left, right],
                "input_exact": left["input_sha256"] == right["input_sha256"],
                "weight_exact": left["weight_sha256"] == right["weight_sha256"],
                "stock_raw_q_exact": left["captured_q_sha256"] == right["captured_q_sha256"],
                "stock_raw_k_exact": left["captured_k_sha256"] == right["captured_k_sha256"],
                "candidate_cross_geometry_exact": left["canonical_sha256"] == right["canonical_sha256"],
                "native_replay_exact": all(v["stock_replay_exact"] for v in (left, right)),
                "candidate_local_controls_exact": all(
                    v["canonical_serial_exact"] and v["canonical_permuted_owner_exact"]
                    and v["wrong_owner_control_detected"] and v["canonical_independent_rel_l2"] <= 0.005
                    for v in (left, right)),
            }
            comparisons[-1]["ranks"].append(metrics)
    if not comparisons:
        raise ValueError("no fidelity-qualified producer replay")
    return comparisons


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
