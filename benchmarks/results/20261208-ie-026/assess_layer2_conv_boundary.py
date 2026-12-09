"""Identify pre-convolution, convolution-state and output changes."""
import argparse
import json
from pathlib import Path

from assess_layer2_gdn_boundary import capture
from assess_layer2_recurrence_state import assess_rank, wire


def varying(left, right):
    if len(left) != 1424 or len(right) != 1424:
        raise ValueError("focal span is incomplete")
    return [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    previous, current = (run / "target" for run in (args.previous, args.current))
    if wire(previous) != wire(current):
        raise ValueError("convolution observer changed matched wire")
    results = {}
    for rank in (0, 1):
        recurrent = assess_rank(previous, current, rank)
        if capture(previous, "gdn-recurrence", rank) != capture(current, "gdn-recurrence", rank):
            raise ValueError("convolution observer changed the recurrence operands or ownership")
        a, b = capture(current, "gdn-conv", rank)
        if a["materialized_post_conv"] != b["materialized_post_conv"]:
            raise ValueError("convolution placements selected different output paths")
        result = {"pre_conv_differing_offsets": varying(a["input_hashes"], b["input_hashes"]),
                  "initial_conv_state_exact": a["state_sha256"] == b["state_sha256"],
                  "materialized_post_conv": a["materialized_post_conv"],
                  "observer_bytes": [a["observer_allocated_bytes"], b["observer_allocated_bytes"]],
                  "recurrence": recurrent["operands"]}
        if a["materialized_post_conv"]:
            c, d = (row["spans"]["2:actual-post-conv"] for row in capture(current, "producer-spans", rank))
            result["post_conv_differing_offsets"] = varying(c, d)
        results[rank] = result
    print(json.dumps({"observer_fidelity": True, "ranks": results}, indent=2))


if __name__ == "__main__":
    main()
