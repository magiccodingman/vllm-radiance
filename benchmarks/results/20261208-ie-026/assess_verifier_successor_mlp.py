"""Locate the remaining block-zero divergence after the certified attention correction."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read


ORDER = ("attention_injection", "residual_in", "pre_combine", "residual_out",
         "norm", "down", "silu", "up", "input", "injection")


def assess(solo, mixed, solo_control, mixed_control):
    rank_records = {}
    for rank in (0, 1):
        captures = []
        for run, control, step in ((solo, solo_control, 5), (mixed, mixed_control, 8)):
            frame_path = f"panel-3/observer/target-layer-rank-{rank}-step-{step:03}.json"
            verifier_path = f"panel-3/observer/target-verifier-rank-{rank}-step-{step:03}.json"
            frame, previous = read(run, frame_path), read(control, frame_path)
            verifier, frozen = read(run, verifier_path), read(control, verifier_path)
            if (frame["owner"] != verifier["owner"] or frame["slot"] != verifier["slot"]
                    or any(verifier["hashes"][key] != frozen["hashes"][key] for key in ("hidden", "target_logits"))
                    or verifier["emitted_token_sha256"] != frozen["emitted_token_sha256"]
                    or any(frame["sites"].get(site) != rows for site, rows in previous["sites"].items())):
                raise ValueError("post-attention trace changed the established replay")
            for wave in ("off-before", "off-after"):
                for suffix in (".json", "-positions.json"):
                    rel = f"panel-3/{wave}{suffix}"
                    if (run / rel).read_bytes() != (control / rel).read_bytes():
                        raise ValueError("frozen observer-off wire changed")
            captures.append(frame["sites"])
        differences = compare(*captures)
        mlp = {key: differences[f"successor.layer0.mlp.{key}"] for key in ORDER}
        rank_records[rank] = {
            "differing_device_positions": mlp,
            "first_differing_boundary": next((name for name in ORDER if mlp[name]), None),
            "attention_result_differing_positions": differences["successor.layer0.attention_result"],
            "block0_exit_differing_positions": differences["exit.00.block"],
        }
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(value["done"] and value["content_chunks"] and value["finish_events"]
               for value in restored.values()):
        raise ValueError("missing restored stream evidence")
    return {"ranks": rank_records, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "solo_control", "mixed_control"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.solo_control, args.mixed_control), indent=2))
