"""Compare graded resident panels to the exact separate-lifecycle replay."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def compare_files(previous, current, pattern, variable_fields):
    expected = sorted(previous.glob(pattern))
    actual = sorted(current.glob(pattern))
    if not expected or [path.name for path in expected] != [path.name for path in actual]:
        raise ValueError(f"invalid matched capture coverage for {pattern}")
    variations = {field: 0 for field in variable_fields}
    for prior, live in zip(expected, actual, strict=True):
        old, new = read(prior), read(live)
        for field in variable_fields:
            if field == "sampled_ids":
                variations[field] += old["hashes"].pop(field) != new["hashes"].pop(field)
            else:
                variations[field] += old.pop(field) != new.pop(field)
        if old != new:
            raise ValueError(f"changed semantic capture in {live.name}")
    return {"files": len(actual), "variation_counts": variations}


def compare(previous, panel, graded):
    baseline = previous / "observer"
    actual = panel / "observer"
    checks = graded["target_layers"]
    if not (checks.get("tail_predecessor_off_wire_and_upstream_boundaries_exact")
            or checks.get("tail_predecessor_wire_and_common_boundaries_exact")):
        raise ValueError("panel did not pass the upstream boundary assessor")
    for wave in ("off-before", "on", "off-after"):
        if (previous / f"{wave}.json").read_bytes() != (panel / f"{wave}.json").read_bytes():
            raise ValueError(f"changed frozen wire at {wave}")
    return {
        "panel": panel.name,
        "frozen_wires_exact": True,
        "packet": compare_files(baseline, actual, "packet-rank-*.json", ("owners", "cache_slots")),
        "layers": compare_files(baseline, actual, "target-layer-rank-*.json", ("owner",)),
        "verifier": compare_files(baseline, actual, "target-verifier-rank-*.json",
                                  ("owner", "sampled_ids")),
        "projection": compare_files(baseline, actual, "family-rank-*.json", ("owner",)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("assessment", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.panel, read(args.assessment)), indent=2))


if __name__ == "__main__":
    main()
