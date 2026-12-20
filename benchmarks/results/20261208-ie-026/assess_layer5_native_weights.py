"""Verify the native-weight arm and distinguish full histories from sampled decoder rows."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from assess_layer5_moe_intervention import assess as assess_projection
from dense_layer2_moe_capture import ROWS
from stage_layer5_native_weights import PLAN_SHA, digest


def assess(run, native, shared, *, layer=5):
    checksum, words = {
        5: (PLAN_SHA, 23),
        6: ("d96493e688b9b58ae6dc3f4424bdeb5ffffd12cbb7b49aac133e5334ee9d0e7e", 2),
    }[layer]
    obs = run / "observations"
    plan_path = obs / f"layer{layer}-consumed-weight-plan.json"
    if digest(plan_path) != checksum:
        raise ValueError("native weight plan identity changed")
    plan = json.loads(plan_path.read_bytes())
    proof = assess_projection(run, native, "shared-down_proj", layer=layer)
    for arm, repeat in (("solo", 0), ("solo", 1), ("solo", 2), ("grouped", 0)):
        leaf = Path(arm) / f"{repeat}.json"
        if (run / leaf).read_bytes() != (shared / leaf).read_bytes():
            raise ValueError(f"untreated response changed at {leaf}")
    for rank, result in enumerate(proof["ranks"]):
        expected_names = {f"layer{layer}-weight-substitution-rank{rank}-wave{wave}.json" for wave in (4, 5)}
        if {leaf.name for leaf in obs.glob(f"layer{layer}-weight-substitution-rank{rank}-wave*.json")} != expected_names:
            raise ValueError("native weight readback wave coverage differs")
        for wave in range(len(ROWS)):
            route_name = f"native-layer{layer}-route-rank{rank}-wave{wave}.json"
            leaf = obs / route_name
            stock = native / "observations" / route_name
            if leaf.read_bytes() != stock.read_bytes():
                raise ValueError("pre-substitution native routing changed")
            if wave in (4, 5):
                stock_route = json.loads(stock.read_bytes())
                actual = json.loads((obs / f"layer{layer}-weight-substitution-rank{rank}-wave{wave}.json").read_bytes())
                expected = {"rank": rank, "wave": wave, "plan": checksum, "words": words,
                            "focal_sha256": plan["solo_focal_weights_sha256"],
                            "peer_sha256": stock_route["weights"]["peer"]}
                if actual != expected:
                    raise ValueError("consumed weights differ from the sealed full-buffer readback")
        trace = f"mixed-boundary-rank-{rank}.jsonl"
        live, baseline = (groups(read_lines(root, trace), 280) for root in (run, shared))
        for wave, (current, prior) in enumerate(zip(live, baseline, strict=True)):
            if wave < 4 and current != prior:
                raise ValueError("untreated decoder trace changed")
            if wave >= 4:
                if any(a != b for a, b in zip(prior, current, strict=True)
                       if a["layer"] <= layer and (a["layer"], a["stage"]) != (layer, "mlp-output")):
                    raise ValueError("the shared-down arm changed upstream of the focal substitution")
        for detail in result["waves"]:
            wave = detail["wave"]
            if layer == 6:
                histories = {
                    f'{a["layer"]}:{a["stage"]}': len(compare_history(a, b, span=2164))
                    for a, b in zip(live[0], live[wave], strict=True)
                    if a["layer"] in (6, 7) and "history" in a
                }
                detail["downstream_complete_history_changed_blocks"] = histories
                detail["first_complete_history_difference"] = next(
                    (site for site, count in histories.items() if count), None
                )
            detail["first_different_sampled_decoder_rows"] = next(
                ({"layer": a["layer"], "stage": a["stage"]}
                 for a, b in zip(live[0], live[wave], strict=True) if a["row_sha256"] != b["row_sha256"]),
                None,
            )
        result["native_weight_readbacks"] = 2
    proof["native_weight_plan_sha256"] = checksum
    proof["shared_down_control"] = shared.name
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("shared", type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 6), default=5)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.native, args.shared, layer=args.layer), indent=2))
