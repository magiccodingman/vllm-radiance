"""Compare retained stock BF16 words directly against a Decimal RMSNorm reference."""

import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_layer5 import norm
from rmsnorm_reference import norm_word_distances


def resolve(root):
    report = []
    for rank in (0, 1):
        (serial, _), (verifier, _) = (norm(root, role, rank) for role in ("control", "mtp"))
        left, right = serial["operands"], verifier["operands"]
        a, b = (v["normalized"][0] for v in (left, right))
        indices = (a != b).nonzero().flatten().tolist()
        distances = norm_word_distances(
            left["hidden"][0], left["residual"][0], left["weight"], serial["eps"],
            {i: (a[i], b[i]) for i in indices},
        )
        report.append({
            "rank": rank,
            "words": [
                {"index": i, "serial_distance": str(u), "verifier_distance": str(v),
                 "nearest": "serial" if u < v else "verifier" if v < u else "tie"}
                for i, (u, v) in distances.items()
            ],
        })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(resolve(parser.parse_args().root), indent=2))
