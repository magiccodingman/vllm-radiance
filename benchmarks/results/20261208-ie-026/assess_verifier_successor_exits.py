"""Verify the successor exit trace against the already qualified capture."""
import argparse
import json
from pathlib import Path


def read(root, name):
    return json.loads((root / name).read_text())


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("solo", type=Path)
parser.add_argument("mixed", type=Path)
parser.add_argument("solo_control", type=Path)
parser.add_argument("mixed_control", type=Path)
parser.add_argument("--gdn-entry", action="store_true")
parser.add_argument("--attention", action="store_true")
parser.add_argument("--hyperconnection", action="store_true")
args = parser.parse_args()
if args.attention and not args.gdn_entry:
    parser.error("--attention requires --gdn-entry")
if args.hyperconnection and not args.attention:
    parser.error("--hyperconnection requires --attention")
hc_sites = {f"successor.layer0.{part}"
            for part in ("layer_input", "mix_input", "hc_norm", "hc_down", "hc_silu", "hc_up")}
exit_sites = {f"exit.{layer:02d}.block" for layer in range(4)}
attention_sites = {"successor.layer0.attention_input", "successor.layer0.attention_result"}
solo, mixed, solo_control, mixed_control = (
    args.solo, args.mixed, args.solo_control, args.mixed_control,
)
results = {}
state_results = {}
for rank in range(2):
    fields = []
    states = []
    for trial, control, step in ((solo, solo_control, 5), (mixed, mixed_control, 8)):
        verifier_name = f"panel-3/observer/target-verifier-rank-{rank}-step-{step:03}.json"
        verifier = read(trial, verifier_name)
        baseline = read(control, verifier_name)
        # Owner HMACs bind an individual request within a run. A fresh HTTP
        # request gets a different identity, even when the payload is identical.
        # sampled_ids hashes the entire backing row, including the rejected
        # suffix. The accepted IDs are independently committed by the emitted
        # token digests, accepted wire HMAC, and actual sampled count.
        def comparable(frame):
            stable = {key: value for key, value in frame.items() if key != "owner"}
            if frame["sampled_count"] < len(frame["query_positions"]):
                stable["hashes"] = {key: value for key, value in frame["hashes"].items()
                                    if key != "sampled_ids"}
            return stable

        if comparable(verifier) != comparable(baseline):
            raise ValueError(f"exit trace changed the established verifier frame for rank {rank}, step {step}")
        packet_name = f"panel-3/observer/packet-rank-{rank}-step-{step:03}.json"
        for capture, frame in ((trial, verifier), (control, baseline)):
            packet = read(capture, packet_name)
            if packet["owners"][frame["slot"]] != frame["owner"]:
                raise ValueError("verifier frame lost within-run owner identity")
        trace = read(trial, f"panel-3/observer/target-layer-rank-{rank}-step-{step:03}.json")
        if trace["owner"] != verifier["owner"] or trace["slot"] != verifier["slot"]:
            raise ValueError("exit trace lost focal ownership")
        expected = exit_sites | (attention_sites if args.attention else set())
        if args.hyperconnection:
            expected |= hc_sites
        if set(trace["sites"]) != expected:
            raise ValueError("exit trace missed its declared four-block panel")
        fields.append(trace["sites"])
        if args.gdn_entry:
            previous_trace = read(control, f"panel-3/observer/target-layer-rank-{rank}-step-{step:03}.json")
            baseline_sites = exit_sites | (attention_sites if args.hyperconnection else set())
            if (not baseline_sites.issubset(previous_trace["sites"])
                    or any(trace["sites"].get(site) != hashes
                           for site, hashes in previous_trace["sites"].items())):
                raise ValueError("GDN entry observer changed the decoder exit fingerprints")
            entry = read(trial, f"panel-3/observer/gdn-rank-{rank}-step-{step:03}.json")
            packet = read(trial, packet_name)
            if (entry["rank"] != rank or entry["step"] != step or entry["layer"] != 0
                    or entry["owner_slots"] != [verifier["slot"]] or len(entry["states"]) != 1
                    or entry["query_starts"] != packet["query_starts"]):
                raise ValueError("GDN state rows do not match the authenticated verifier packet")
            if args.attention:
                old_entry = read(control, f"panel-3/observer/gdn-rank-{rank}-step-{step:03}.json")
                for field in ("history_window", "accepted_tokens", "convolution_sha256", "recurrent_sha256"):
                    if entry["states"][0][field] != old_entry["states"][0][field]:
                        raise ValueError("attention trace changed the native GDN entry state")
            states.append(entry["states"][0])
    if args.gdn_entry:
        a, b = states
        state_results[rank] = {
            "convolution_matches": a["convolution_sha256"] == b["convolution_sha256"],
            "recurrent_matches": a["recurrent_sha256"] == b["recurrent_sha256"],
            "solo": {key: value for key, value in a.items() if key != "indices"},
            "mixed": {key: value for key, value in b.items() if key != "indices"},
        }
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
    **({"native_layer_zero_gdn_entries": state_results} if args.gdn_entry else {}),
    "restored_streams": restored,
    "trial_directories": [solo.name, mixed.name],
}, indent=2))
