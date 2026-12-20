"""Reconcile frozen stock, authenticated stock replay, and exact HC replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_followup_decoder import grade


def compare(stock, replay):
    roots = (stock, replay / "panel-2", replay / "panel-3")
    for panel in roots[1:]:
        for name in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                filename = name + suffix
                if (stock / filename).read_bytes() != (panel / filename).read_bytes():
                    raise ValueError(f"frozen probe-off evidence changed: {filename}")
    for filename in ("on.json", "on-positions.json"):
        if (stock / filename).read_bytes() != (roots[1] / filename).read_bytes():
            raise ValueError(f"no-op changed frozen evidence: {filename}")

    stock_rows, noop_rows, exact_rows = (grade(trial)["comparisons"] for trial in roots)
    if not all(len(rows) == 8 for rows in (stock_rows, noop_rows, exact_rows)):
        raise ValueError("expected eight matched rank/placement comparisons")
    comparisons = []
    for original, noop, exact in zip(stock_rows, noop_rows, exact_rows, strict=True):
        keys = ("rank", "paired_step", "solo_step")
        if any(len({row[key] for row in (original, noop, exact)}) != 1 for key in keys):
            raise ValueError("pairing changed")
        baseline = set(original["different_exits"])
        if set(noop["different_exits"]) - {"attn_hc8.down_replayed"} != baseline:
            raise ValueError("no-op changed the stock failure signature")
        for field in ("verifier_exact", "entry_state_exact"):
            if noop[field] != original[field]:
                raise ValueError(f"no-op changed {field}")
        candidate = set(exact["different_exits"])
        if "attn_hc8.down_replayed" in candidate or "attn_hc8.down" not in candidate:
            raise ValueError("reference did not isolate the stock discrepancy")
        comparisons.append({
            **{key: exact[key] for key in keys},
            "restored_sites": sorted(baseline - candidate),
            "remaining_sites": sorted(candidate),
            "new_sites": sorted(candidate - baseline),
            "verifier_exact": exact["verifier_exact"],
            "entry_state_exact": exact["entry_state_exact"],
        })
    evidence_hashes = {
        label: {name: sha256((panel / name).read_bytes()).hexdigest()
                for name in ("on.json", "on-positions.json")}
        for label, panel in zip(("stock", "noop", "canonical"), roots, strict=True)
    }
    return {"checkpoint": 53, "evidence_sha256": evidence_hashes, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.stock, args.replay), indent=2, sort_keys=True))
