"""Compare runtime norm writes with the separately recorded native ownership."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rank_receipt(root, rank):
    owners = [
        row for row in read_rows(root / f"ie023-natural-rank{rank}.jsonl")
        if row["selected"] and row["batch"] <= 16
    ]
    runtime = read_rows(root / f"ie024-graph-norm-rank{rank}.jsonl")
    if not owners or len(owners) != len(runtime):
        raise ValueError(f"rank {rank}: ownership/dispatch frame count mismatch")
    sites_per_mode = Counter()
    empty_frames = Counter()
    for owner, dispatch in zip(owners, runtime, strict=True):
        natural = sorted(row for _, row, pos, start, end in owner["rows"] if start <= pos <= end)
        if (owner["batch"] != dispatch["batch"] or owner["graph_mode"] != dispatch["graph_mode"]
                or owner["selected"] != len(natural) or natural != dispatch["selected"]):
            raise ValueError(f"rank {rank}: runtime frame and owner frame differ")
        for site, rows in dispatch["sites"].items():
            if not site.endswith(".linear_attn") or rows != natural:
                raise ValueError(f"rank {rank}: graph norm escaped its owner mask at {site}")
        mode = dispatch["graph_mode"]
        if dispatch["sites"]:
            sites_per_mode[mode, len(dispatch["sites"])] += 1
        else:
            empty_frames[mode] += 1
    return runtime, dict(
        frames=len(runtime),
        sites_per_mode=[dict(mode=mode, sites=sites, frames=count)
                        for (mode, sites), count in sorted(sites_per_mode.items())],
        frames_without_dispatch=dict(empty_frames),
    )


def assess(root):
    left, first = rank_receipt(root, 0)
    right, second = rank_receipt(root, 1)
    return dict(rank_receipts=[first, second], identical_ranks=left == right,
                full_dispatch_observed=any(
                    row["graph_mode"] == "FULL" and bool(row["sites"]) for row in left
                ) and any(row["graph_mode"] == "FULL" and bool(row["sites"]) for row in right))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.captures), indent=2))
