"""Verify the successor exit trace against the already qualified capture."""
import json
import sys
from pathlib import Path


def read(root, name):
    return json.loads((root / name).read_text())


solo, mixed, solo_control, mixed_control = map(Path, sys.argv[1:])
results = {}
for rank in range(2):
    fields = []
    for trial, control, step in ((solo, solo_control, 5), (mixed, mixed_control, 8)):
        verifier_name = f"panel-3/observer/target-verifier-rank-{rank}-step-{step:03}.json"
        verifier = read(trial, verifier_name)
        baseline = read(control, verifier_name)
        # Owner HMACs bind an individual request within a run. A fresh HTTP
        # request gets a different identity, even when the payload is identical.
        if {k: v for k, v in verifier.items() if k != "owner"} != {
            k: v for k, v in baseline.items() if k != "owner"
        }:
            raise ValueError(f"exit trace changed the established verifier frame for rank {rank}, step {step}")
        packet_name = f"panel-3/observer/packet-rank-{rank}-step-{step:03}.json"
        for capture, frame in ((trial, verifier), (control, baseline)):
            packet = read(capture, packet_name)
            if packet["owners"][frame["slot"]] != frame["owner"]:
                raise ValueError("verifier frame lost within-run owner identity")
        trace = read(trial, f"panel-3/observer/target-layer-rank-{rank}-step-{step:03}.json")
        if trace["owner"] != verifier["owner"] or trace["slot"] != verifier["slot"]:
            raise ValueError("exit trace lost focal ownership")
        if set(trace["sites"]) != {f"exit.{layer:02d}.block" for layer in range(4)}:
            raise ValueError("exit trace missed its declared four-block panel")
        fields.append(trace["sites"])
    left, right = fields
    results[rank] = {
        site: [position for position, (a, b) in zip(range(53, 57), zip(left[site], right[site], strict=True))
               if a != b]
        for site in sorted(left)
    }
restored = {lane: read(trial, "restored-stream.json") for lane, trial in (("solo", solo), ("mixed", mixed))}
if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
    raise ValueError("missing restored stream smoke")
print(json.dumps({
    "verifier_frames_equal_to_untraced_controls": True,
    "different_device_positions_by_rank_and_exit": results,
    "restored_streams": restored,
    "trial_directories": [solo.name, mixed.name],
}, indent=2))
