"""Reconcile a measured K traversal with the pinned library metadata."""
import json
from pathlib import Path
import sys


def starts(mapping, k=2048):
    depth = mapping["depthU"]
    stride = 1 << mapping["staggerStrideShift"]
    count = mapping["staggerU"]
    if k % depth or mapping["staggerUMapping"] != 0 or any(
        mapping[key] != value for key, value in
        (("globalSplitU", 1), ("LocalSplitU", 1), ("streamK", 0))
    ):
        raise ValueError("unsupported single-reduction descriptor")
    while count * stride > k // depth:
        count //= 2
    return [(tile & max(0, count - 1)) * stride for tile in range(2048 // mapping["macroTile"][0])]


def assess(descriptor, observed):
    offsets = starts(descriptor["solutions"][0])
    if any(starts(s) != offsets for s in descriptor["solutions"]):
        raise ValueError("ambiguous traversal in matching packaged solutions")
    checks = {}
    for rank, receipt in observed.items():
        witness_tile = receipt["witness"] // 64
        per_mode = {}
        for mode, data in receipt["modes"].items():
            covered = [data["matching_tiles"][offset][tile] for tile, offset in enumerate(offsets)]
            matching = data["witness_bits"][offsets[witness_tile]]
            per_mode[mode] = dict(all_tiles=all(covered), witness=matching,
                                  witness_exact=matching == receipt["stock"],
                                  zero_offset_differences=data["failing_elements"][0])
        checks[rank] = per_mode
    return {"offsets_in_depth_u_blocks": offsets, "ranks": checks}


if __name__ == "__main__":
    inputs = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
    print(json.dumps(assess(*inputs), indent=2))
