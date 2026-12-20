"""Grade shared gate/up correction and the full measured successor exit frontier."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed, reference):
    cells = reference["cells"]
    row, = [x for c in cells if c["kind"] == "gate-up" and c["rank"] == 0
            for x in c["matched_input_evidence"] if x["stock_solo_vs_mixed"]]
    receipt = read(mixed / "panel-3/observer", "successor-shared3-intervention-rank-0.json")
    if receipt != {"rank": 0, "step": 8, "position": 53, "other_rows_exact": True,
                   "canonical_sha256": row["canonical_sha256"]}:
        raise ValueError("missing authenticated rank-zero shared substitution")
    for lane, rank in ((solo, 0), (solo, 1), (mixed, 1)):
        if (lane / "panel-3/observer" / f"successor-shared3-intervention-rank-{rank}.json").exists():
            raise ValueError("intervention escaped its arm or rank")
    ranks = {}
    for rank in range(2):
        current = capture(solo, rank, 5), capture(mixed, rank, 8)
        controls = capture(frozen_solo, rank, 5), capture(frozen_mixed, rank, 8)
        if any(a[2] != b[2] for a, b in zip(current, controls, strict=True)):
            raise ValueError("focal input or proposal changed")
        for arm, control in zip(current, controls, strict=True):
            for key in ("qsa.effective-qkv", "layer3.attention_result", "layer3.mlp_input",
                        "successor.layer3.shared.gate-up.output", "successor.layer3.moe.routed"):
                if arm[0][key] != control[0][key]:
                    raise ValueError(f"shared intervention changed upstream site {key}")
        expected = {f"exit.{layer:02d}.block" for layer in range(16)}
        available = {key for key in current[1][0] if key.startswith("exit.")}
        if available != expected or not available.issubset(current[0][0]):
            raise ValueError("missing bounded mixed exit frontier")
        paired_solo = {key: value for key, value in current[0][0].items()
                       if not key.startswith("exit.") or key in available}
        d = compare(paired_solo, current[1][0])
        stages = {key: rows for key, rows in d.items() if key.startswith((
            "successor.layer3.shared.", "successor.layer3.moe.",
        ))}
        exits = {layer: d[f"exit.{layer:02d}.block"] for layer in range(16)}
        ranks[rank] = {
            "shared_and_moe_differences": stages,
            "block_exit_differences": exits,
            "first_differing_exit": next((layer for layer, rows in exits.items() if rows), None),
            "raw_target_logits_equal": (
                current[0][1]["hashes"]["target_logits"] == current[1][1]["hashes"]["target_logits"]
            ),
        }
    for arm, control in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (arm / rel).read_bytes() != (control / rel).read_bytes():
                    raise ValueError("frozen observer-off wire changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
        raise ValueError("missing endpoint stream restoration")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed", "reference"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed,
                            json.loads(args.reference.read_text())), indent=2))
