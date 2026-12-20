"""Compare the passive route arm to its immediate projection-only predecessor."""
import argparse
import json
from pathlib import Path
from assess_dense_layer2_moe_capture import ROWS, digest, require, verify


def compare(route, projection, stock):
    if route.resolve() == projection.resolve():
        raise ValueError("route arm and predecessor are identical")
    a = verify(route, stock)
    b = verify(projection, stock)
    require(a["control_inventory_sha256"] == b["control_inventory_sha256"],"changed predecessor")
    frames = 0
    for rank in (0, 1):
        for wave in range(len(ROWS)):
            for stage in ("router","shared-down_proj"):
                name = f"dense-layer2-{stage}-rank{rank}-wave{wave}.json"
                left,right = [d/"observations" for d in (projection,route)]
                original = json.loads((left/name).read_bytes())
                require(original == json.loads((right/name).read_bytes()),"native MoE matrix receipt changed")
                for label in ("input","output"):
                    raw = original[label]["file"]
                    require(digest(left/raw) == digest(right/raw) == original[label]["sha256"],"native MoE packed bytes changed")
                    frames += 1
    return dict(route=route.name,projection=projection.name,matched_projection_frames=frames,control=a)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("route","projection","stock"):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    print(json.dumps(compare(a.route,a.projection,a.stock),indent=2))
