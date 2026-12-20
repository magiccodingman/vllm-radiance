"""Check matched focal rows along the packaged layer-three attention path."""
import json
from pathlib import Path
import sys

from assess_qsa3_causal import PACKED, capture

STAGES = ("qkv", "selection", "query", "sparse-output", "projection-input", "projection-output")


def compare(left, right, span_left, span_right, affected):
    if left["offsets"] != right["offsets"] or not set(affected) < set(left["offsets"]):
        raise ValueError("focal and unchanged control offsets must match")
    offsets = left["offsets"]
    if set(left["stages"]) != set(STAGES) or set(right["stages"]) != set(STAGES):
        raise ValueError("missing live QSA attention boundary")
    for actual, span in zip((left, right), (span_left, span_right), strict=True):
        if actual["stages"]["projection-output"]["rows"] != [span[i] for i in offsets]:
            raise ValueError("layer output hashes do not match the independent outer observer")
    counts = {}
    for site in STAGES:
        a, b = (candidate["stages"][site] for candidate in (left, right))
        if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
            raise ValueError(f"placement descriptor mismatch at {site}")
        if len(a["rows"]) != len(offsets) or len(b["rows"]) != len(offsets):
            raise ValueError(f"invalid sampled span at {site}")
        counts[site] = [i for i, x, y in zip(offsets, a["rows"], b["rows"], strict=True) if x != y]
    if counts["projection-output"] != affected:
        raise ValueError("the frozen first divergence did not reproduce")
    return counts


def read_attention(root, rank):
    # The original observer encodes torch.distributed.get_rank() in the
    # filename. Check any in-band rank when it is present too.
    base = root / "captures" if (root / "captures").is_dir() else root
    path = base / f"qsa3-attention-rank{rank}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if tuple(row["packed"] for row in rows) != PACKED or any(
        row.get("rank", rank) != rank for row in rows
    ):
        raise ValueError(f"attention receipt placement or rank differs for {rank}")
    return rows


def main():
    root, prior = map(Path, sys.argv[1:])
    original = json.loads((prior / "chain.json").read_text())
    if json.loads((root / "chain.json").read_text()) != original:
        raise ValueError("observer changed the previous full-span witness")
    result = {}
    for rank in (0, 1):
        left, right = capture(root / "target", "producer-spans", rank)
        result[rank] = compare(
            *read_attention(root / "target", rank),
            left["spans"]["3:attention-output"], right["spans"]["3:attention-output"],
            original["ranks"][str(rank)]["first_offsets"],
        )
    print(json.dumps({"fidelity": True, "difference_offsets": result}, indent=2))


if __name__ == "__main__":
    main()
