"""Locate a successor GDN frontier without changing its frozen replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_layer2 import state
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed, layer):
    ranks = {}
    prefixes = (f"layer{layer}.", f"gdn{layer}.", f"successor.layer{layer}.")
    expected = {f"gdn{layer}.{name}" for name in ("qkv", "conv", "recurrent", "z", "normalized", "out_local")}
    expected |= {f"layer{layer}.{name}" for name in ("attention_input", "attention_result", "mlp_input", "mlp_result")}
    for rank in (0, 1):
        arms = []
        for run, control, step in ((solo, frozen_solo, 5), (mixed, frozen_mixed, 8)):
            observed, actual, ids = capture(run, rank, step)
            frozen, previous, stock_ids = capture(control, rank, step)
            core = {key: hashes for key, hashes in frozen.items() if not key.startswith("exit.")}
            if (ids != stock_ids or any(observed[key] != core[key] for key in observed.keys() & core.keys())
                    or any(actual["hashes"][key] != previous["hashes"][key] for key in ("hidden", "target_logits"))
                    or actual["emitted_token_sha256"] != previous["emitted_token_sha256"]):
                raise ValueError("frontier observation changed the frozen numerical replay")
            for index in range(layer + 1):
                key = f"exit.{index:02d}.block"
                if observed[key] != frozen[key]:
                    raise ValueError("measured decoder exit changed in the same arm")
            if not expected.issubset(observed):
                raise ValueError(f"missing frontier sites {sorted(expected - observed.keys())}")
            arms.append({key: hashes for key, hashes in observed.items()
                         if key.startswith(prefixes) or key.startswith("exit.")})
        delta = compare(*arms)
        if any(delta[f"exit.{i:02d}.block"] for i in range(layer)) or not delta[f"exit.{layer:02d}.block"]:
            raise ValueError("the first differing decoder exit moved")
        a, b = state(solo, rank, 5, layer=layer), state(mixed, rank, 8, layer=layer)
        ranks[rank] = {
            "incoming_state_equal": {key: a[key] == b[key] for key in (
                "accepted_tokens", "history_window", "convolution_sha256", "recurrent_sha256",
            )},
            "differing_device_positions": {key: rows for key, rows in delta.items()
                                           if key.startswith(prefixes) or key.startswith("exit.")},
        }
    for run, control in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (run / rel).read_bytes() != (control / rel).read_bytes():
                    raise ValueError("frozen observer-off wire changed")
    restored = {name: read(run, "restored-stream.json") for name, run in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
        raise ValueError("endpoint stream restoration evidence is missing")
    return {"layer": layer, "ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed, args.layer), indent=2))
