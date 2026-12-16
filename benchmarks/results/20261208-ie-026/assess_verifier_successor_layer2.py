"""Qualify the successor layer-two trace against the composed HC replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def state(root, rank, step, *, layer=2):
    observer = root / "panel-3/observer"
    packet = read(observer, f"packet-rank-{rank}-step-{step:03}.json")
    record = read(observer, f"gdn-rank-{rank}-step-{step:03}.json")
    if (record["layer"] != layer or record["step"] != step or record["rank"] != rank
            or record["owner_slots"] != [packet["successor_slot"]]
            or record["query_starts"] != packet["query_starts"] or len(record["states"]) != 1):
        raise ValueError(f"native GDN entry lost the layer-{layer} successor geometry")
    return record["states"][0]


def assess(solo, mixed, solo_control, mixed_control):
    ranks = {}
    for rank in (0, 1):
        traces = []
        for run, control, step in ((solo, solo_control, 5), (mixed, mixed_control, 8)):
            observed, verifier, ids = capture(run, rank, step)
            frozen, stock, stock_ids = capture(control, rank, step)
            if (ids != stock_ids or any(observed.get(site) != rows for site, rows in frozen.items())
                    or any(verifier["hashes"][field] != stock["hashes"][field]
                           for field in ("hidden", "target_logits"))
                    or verifier["emitted_token_sha256"] != stock["emitted_token_sha256"]):
                raise ValueError("layer-two observation changed the established replay")
            traces.append(observed)
        a, b = state(solo, rank, 5), state(mixed, rank, 8)
        diffs = compare(*traces)
        if diffs["exit.00.block"] or diffs["exit.01.block"] or diffs["exit.02.block"] != [55]:
            raise ValueError("the measured exit frontier moved")
        required = {"input", "prior_block", "prior_injection", "attention_input",
                    "attention_result", "mlp_input", "mlp_result", "gdn.qkv",
                    "gdn.a", "gdn.b", "gdn.conv", "gdn.recurrent", "gdn.normalized"}
        if not required.issubset(diffs):
            raise ValueError(f"incomplete layer-two operation coverage: {sorted(required - diffs.keys())}")
        ranks[rank] = {
            "state_equal": {field: a[field] == b[field]
                            for field in ("accepted_tokens", "history_window",
                                          "convolution_sha256", "recurrent_sha256")},
            "differing_device_positions": {
                name: rows for name, rows in diffs.items()
                if not name.startswith("successor.layer0.")
            },
        }
    for run, control in ((solo, solo_control), (mixed, mixed_control)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (run / rel).read_bytes() != (control / rel).read_bytes():
                    raise ValueError("frozen observer-off wire changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(data["done"] and data["content_chunks"] and data["finish_events"] for data in restored.values()):
        raise ValueError("missing restored stream smoke")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "solo_control", "mixed_control"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.solo_control, args.mixed_control), indent=2))
