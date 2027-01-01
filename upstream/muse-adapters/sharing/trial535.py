"""Bind one Trial 535 payload or check the exact pair before launching Radiance."""

import argparse
import json
import re
from pathlib import Path

from sidecar import bind, digest, require

REGISTRY = Path(__file__).with_name("trial535.json")


def verify(base, weights, registry, output=None):
    with base.open("rb") as f:
        sha = digest(f)
    matches = [(name, r) for name, r in registry["bases"].items() if r["sha256"] == sha]
    require(len(matches) == 1, "unknown or ambiguous base digest")
    name, record = matches[0]
    expected = record["sidecar_sha256"]
    require(
        isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected),
        "missing or invalid binding digest",
    )
    if output is None:
        with weights.open("rb") as f:
            require(digest(f) == expected, "wrong sidecar for this base")
        return name, expected
    result = bind(
        base, weights, output, sha, registry["payload_sha256"], expected=expected
    )
    return name, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument(
        "adapter",
        type=Path,
        help="bound file to verify, or universal payload with --bind",
    )
    p.add_argument("--bind", type=Path, metavar="NEW_FILE")
    a = p.parse_args()
    print(*verify(a.base, a.adapter, json.loads(REGISTRY.read_text()), a.bind))
