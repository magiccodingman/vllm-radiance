"""Collect a guarded verifier projection panel and check frozen serving receipts."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


def assess(frozen, run, label, filename_pattern, sites):
    def receipt(root):
        rows = json.loads((root / f"{label}.json").read_text())
        return [{k: v for k, v in row.items() if k != "key"} for row in rows]

    reference = receipt(frozen)
    if not reference or reference != receipt(run):
        raise ValueError("frozen serving receipt changed")
    observations = []
    for site in sites:
        for rank in (0, 1):
            name = filename_pattern.format(site=site, rank=rank, label=label)
            raw = (run / "captures" / name).read_bytes()
            evidence = json.loads(raw)
            if [cell["rows"] for cell in evidence["cells"]] != [4, 8]:
                raise ValueError("expected both verifier batch sizes")
            for cell in evidence["cells"]:
                cell["median_ms"] = {
                    mode: median(samples) for mode, samples in cell["timing"].items()
                }
                captured = cell.get("reduced_graph_timing")
                if captured is not None:
                    if (set(captured) != {"stock", "candidate"}
                            or any(len(samples) != 20 or any(not isfinite(value) or value <= 0 for value in samples)
                                   for samples in captured.values())):
                        raise ValueError("incomplete matched collective graph timings")
                    cell["reduced_graph_median_ms"] = {mode: median(samples)
                                                       for mode, samples in captured.items()}
            observations.append(dict(site=site, rank=rank, capture_sha256=sha256(raw).hexdigest(),
                                     **evidence))
    return dict(frozen_exact=True, observations=observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("label")
    parser.add_argument("filename_pattern")
    parser.add_argument("sites", nargs="+", type=int)
    args = parser.parse_args()
    print(json.dumps(assess(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
