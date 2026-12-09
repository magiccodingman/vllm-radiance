"""Bind full focal QKVZ output to loaded weights and convolution inputs."""
import argparse
import json
from pathlib import Path

from assess_layer2_gdn_boundary import capture, compare, wire
from assess_layer2_conv_boundary import varying


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    previous, current = (run / "target" for run in (args.previous, args.current))
    if wire(previous) != wire(current):
        raise ValueError("observer changed matched wire")
    expected = json.loads((args.current / "checkpoint-qkvz.json").read_text())
    results = {}
    for rank in (0, 1):
        compare(previous, current, rank)
        for name in ("gdn-conv", "gdn-recurrence"):
            earlier, newer = (capture(root, name, rank) for root in (previous, current))
            if name == "gdn-conv":
                for row in earlier + newer:
                    row.pop("observer_allocated_bytes")
            if earlier != newer:
                raise ValueError(f"observer changed the retained {name} proof")
        left, right = capture(current, "qkvz-layer2", rank)
        if not left["weight_sha256"] == right["weight_sha256"] == expected[str(rank)]:
            raise ValueError("checkpoint-derived TP shard does not match loaded weight")
        if left["descriptor"] != right["descriptor"]:
            raise ValueError("run did not hold producer descriptor constant")
        conv = capture(current, "gdn-conv", rank)
        if any(row["parts"]["qkv"] != stage["input_hashes"]
               for row, stage in zip((left, right), conv, strict=True)):
            raise ValueError("raw native QKVZ output does not match contiguous QKV entering conv")
        exact_hidden = left["logical_input_sha256"] == right["logical_input_sha256"]
        if not exact_hidden:
            raise ValueError("focal projection operands differ before QKVZ")
        results[rank] = dict(weight_sha256=left["weight_sha256"], descriptor=left["descriptor"],
                             identical_focal_inputs=exact_hidden, qkv_matches_conv=True,
                             differing_offsets={part:varying(left["parts"][part], right["parts"][part])
                                                for part in ("qkv", "z")})
    print(json.dumps({"observer_fidelity": True, "ranks": results}, indent=2))


if __name__ == "__main__":
    main()
