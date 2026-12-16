"""Authenticate the two-arm QKV intervention and locate its next numerical boundary."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed, reference):
    ranks = {}
    for rank in (0, 1):
        accepted, initial = [], []
        cell, = [c for c in reference["cells"] if c["kind"] == "qkv" and c["rank"] == rank]
        rows = [r for r in cell["matched_input_evidence"] if r["stock_solo_vs_mixed"]]
        for name, trial, control, step in (
            ("solo", solo, frozen_solo, 5), ("mixed", mixed, frozen_mixed, 8),
        ):
            observed, frozen = capture(trial, rank, step), capture(control, rank, step)
            receipt = read(trial / "panel-3/observer", f"successor-qsa3-qkv-intervention-rank-{rank}.json")
            if receipt != {
                "rank": rank, "step": step, "placement": name,
                "positions": [r["position"] for r in rows],
                "canonical_sha256": [r["canonical_sha256"] for r in rows],
                "other_rows_exact": True,
            }:
                raise ValueError("QKV reference receipt differs from the independent plan")
            if observed[2] != frozen[2]:
                raise ValueError("focal scheduled input changed")
            for site in ("qsa.input", "qsa.raw-qkv", *(f"exit.{layer:02d}.block" for layer in range(3))):
                if observed[0][site] != frozen[0][site]:
                    raise ValueError(f"intervention changed upstream site {site}")
            accepted.append(observed)
            initial.append(frozen)
        before = compare(initial[0][0], initial[1][0])
        after = compare(accepted[0][0], accepted[1][0])
        if not before["qsa.raw-qkv"] or after["qsa.effective-qkv"]:
            raise ValueError("QKV intervention did not restore the effective projection")
        ranks[rank] = {
            "baseline": {site: rows for site, rows in before.items() if site.startswith(("qsa.", "exit."))},
            "canonical_qkv": {site: rows for site, rows in after.items() if site.startswith(("qsa.", "exit."))},
            "raw_target_logits_equal": (
                accepted[0][1]["hashes"]["target_logits"] == accepted[1][1]["hashes"]["target_logits"]
            ),
        }
    for trial, frozen in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (trial / rel).read_bytes() != (frozen / rel).read_bytes():
                    raise ValueError("observer-off control changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
        raise ValueError("missing experimental stream restoration")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "frozen_solo", "frozen_mixed", "reference"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed,
                            json.loads(args.reference.read_text())), indent=2))
