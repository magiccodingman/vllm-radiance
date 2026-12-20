"""Compare block-three QSA boundaries while preserving the established causal replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, solo_control, mixed_control):
    ranks = {}
    required = {"layer3.input", "successor.layer3.carried_block", "successor.layer3.carried_injection",
                "layer3.attention_input", "qsa.raw-qkv", "qsa.selected",
                "layer3.attention_result", "layer3.mlp_input", "layer3.mlp_result"}
    for rank in (0, 1):
        trace = []
        for run, control, step in ((solo, solo_control, 5), (mixed, mixed_control, 8)):
            observed, verifier, ids = capture(run, rank, step)
            frozen, stock, stock_ids = capture(control, rank, step)
            if (ids != stock_ids or any(observed.get(site) != rows for site, rows in frozen.items())
                    or any(verifier["hashes"][field] != stock["hashes"][field]
                           for field in ("hidden", "target_logits"))
                    or verifier["emitted_token_sha256"] != stock["emitted_token_sha256"]):
                raise ValueError("QSA observation changed the established successor replay")
            trace.append(observed)
        deltas = compare(*trace)
        if (not required.issubset(deltas)
                or any(deltas[f"exit.{layer:02d}.block"] for layer in range(3))
                or deltas["exit.03.block"] != [53, 54]):
            raise ValueError("block-three trace lost its coverage or changed the frozen exit frontier")
        ranks[rank] = {name: positions for name, positions in deltas.items()
                       if name.startswith(("layer3.", "qsa.", "successor.layer3.")) or name == "exit.03.block"}
    for run, control in ((solo, solo_control), (mixed, mixed_control)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (run / rel).read_bytes() != (control / rel).read_bytes():
                    raise ValueError("frozen observer-off wire changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(value["done"] and value["content_chunks"] and value["finish_events"] for value in restored.values()):
        raise ValueError("missing restored stream evidence")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "solo_control", "mixed_control"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.solo_control, args.mixed_control), indent=2))
