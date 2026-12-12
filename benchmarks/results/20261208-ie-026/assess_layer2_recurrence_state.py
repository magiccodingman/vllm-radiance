"""Compare native recurrence operands only after preserving the prior capture."""

import argparse
import json
import re
from pathlib import Path

from assess_layer2_gdn_boundary import capture, compare, wire


OPERANDS = ("q", "k", "v", "g", "beta")


def compare_history(left, right, span=2049):
    """Compare stock fingerprints only after validating complete span coverage."""
    if (left["stage"], left["dtype"], left["row_shape"]) != (
        right["stage"], right["dtype"], right["row_shape"]
    ):
        raise ValueError("causal history descriptors differ")
    expected = [(start, min(start + 64, span)) for start in range(0, span, 64)]
    for record in (left, right):
        actual = [(block["start"], block["stop"]) for block in record["history"]]
        if not expected or actual != expected:
            raise ValueError("incomplete causal history")
        for block in record["history"]:
            digest = block.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid causal history fingerprint")
    return [(a["start"], a["stop"])
            for a, b in zip(left["history"], right["history"], strict=True)
            if a["sha256"] != b["sha256"]]


def admit_fresh_state(receipt, *, owner_start, owner_span):
    """Validate the mapped owner span and the state consumed by native prefill."""
    offsets = receipt["query_offsets"]
    focal = receipt["focal_index"]
    if (owner_start < 0 or owner_span <= 0 or len(offsets) < 2 or offsets[0] != 0
            or offsets[-1] != receipt["packed"] or not 0 <= focal < len(offsets) - 1
            or any(left > right for left, right in zip(offsets, offsets[1:]))):
        raise ValueError("invalid native recurrence query bounds")
    bounds = (offsets[focal], offsets[focal + 1])
    if bounds != (owner_start, owner_start + owner_span):
        raise ValueError("native recurrence span differs from the verified owner")
    if receipt["has_initial_state"] is not False or receipt["effective_initial_nonzero"] != 0:
        raise ValueError("fresh recurrence consumed prior state")
    return bounds


def compare_operands(left, right, span):
    """Find the first changed logical row in each complete recurrent operand."""
    if type(span) is not int or span <= 0:
        raise ValueError("invalid focal operand span")
    differences = {}
    for name in OPERANDS:
        shape_l, stride_l, dtype_l = left["signature"][name]
        shape_r, stride_r, dtype_r = right["signature"][name]
        hashes_l, hashes_r = left["row_hashes"][name], right["row_hashes"][name]
        if shape_l != shape_r or dtype_l != dtype_r or len(hashes_l) != span or len(hashes_r) != span:
            raise ValueError(f"invalid focal operand shape, dtype or length: {name}")
        offsets = [i for i, (a, b) in enumerate(zip(hashes_l, hashes_r, strict=True)) if a != b]
        differences[name] = dict(differing_rows=len(offsets), first_offsets=offsets[:16],
                                 strides=[stride_l, stride_r], dtype=dtype_l)
    return differences


def assess_rank(baseline, observed, rank):
    prior = compare(baseline, observed, rank)
    left, right = capture(observed, "gdn-recurrence", rank)
    if left["path"] != right["path"]:
        raise ValueError(f"rank {rank} changed recurrence backend path")
    state = []
    for row in (left, right):
        focal = row["focal_index"]
        if not 0 <= focal < len(row["query_offsets"]) - 1:
            raise ValueError("invalid focal prefill sequence")
        if row["query_offsets"][-1] != row["packed"]:
            raise ValueError("recurrence sequence boundaries do not tile the executed batch")
        start = row["query_offsets"][focal]
        end = row["query_offsets"][focal + 1]
        if end - start != 1424 or not row["has_initial_state"] or row["focal_state_slot"] <= 0:
            raise ValueError("incomplete focal prefill state binding")
        state.append(
            {"query_start": start, "query_stop": end, "query_offsets": row["query_offsets"],
             "slot": row["focal_state_slot"], "state_sha256": row["initial_state_sha256"]}
        )
    return dict(path=left["path"], state=state,
                initial_state_exact=state[0]["state_sha256"] == state[1]["state_sha256"],
                operands=compare_operands(left, right, 1424),
                earlier_stage_differences=prior["sampled_differing_offsets"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("observed", type=Path)
    args = parser.parse_args()
    baseline, observed = (root / "target" for root in (args.baseline, args.observed))
    if wire(baseline) != wire(observed):
        raise ValueError("observer changed the matched wire")
    results = {rank: assess_rank(baseline, observed, rank) for rank in (0, 1)}
    print(json.dumps({"observer_fidelity": True, "ranks": results}, indent=2))


if __name__ == "__main__":
    main()
