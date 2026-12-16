"""Check late exit fingerprints without changing a sealed successor replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture

TAIL = (16, 17, 19, 23, 27, 31, 35, 39)
TAIL_SITES = {f"exit.{layer:02d}.block" for layer in TAIL}
GEOMETRY = (
    "computed_tokens_host", "graph_mode", "logit_offsets", "padded_rows",
    "input_hmac", "proposal_hmac", "seed_hmac", "positions", "proposed_drafts",
    "query_starts", "real_rows", "successor_slot",
)


def verify_arm(trial, frozen, step):
    observer = trial / "panel-3/observer"
    control = frozen / "panel-3/observer"
    receipts = {path.name for path in control.glob("successor-*-intervention-rank-*.json")}
    if not receipts or receipts != {path.name for path in observer.glob("successor-*-intervention-rank-*.json")}:
        raise ValueError("sealed intervention receipt scope changed")
    for receipt in receipts:
        if read(observer, receipt) != read(control, receipt):
            raise ValueError(f"sealed intervention changed: {receipt}")
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            relative = f"panel-3/{wave}{suffix}"
            if (trial / relative).read_bytes() != (frozen / relative).read_bytes():
                raise ValueError(f"frozen observer-off wire changed: {relative}")
    ranks = {}
    for rank in (0, 1):
        observed, old = capture(trial, rank, step), capture(frozen, rank, step)
        packet = f"packet-rank-{rank}-step-{step:03}.json"
        new_packet, old_packet = read(observer, packet), read(control, packet)
        if any(new_packet[key] != old_packet[key] for key in GEOMETRY):
            raise ValueError(f"rank {rank} scheduled geometry changed")
        # capture() authenticates each run-local owner against its scheduled packet.
        verifier = {key: value for key, value in observed[1].items() if key != "owner"}
        frozen_verifier = {key: value for key, value in old[1].items() if key != "owner"}
        if (observed[0].keys() - old[0].keys() != TAIL_SITES
                or any(observed[0].get(key) != rows for key, rows in old[0].items())
                or verifier != frozen_verifier or observed[2] != old[2]):
            raise ValueError(f"rank {rank} replay fidelity or late exit coverage changed")
        ranks[rank] = observed
    restored = read(trial, "restored-stream.json")
    if not (restored["done"] and restored["content_chunks"] and restored["finish_events"]):
        raise ValueError("missing restored stream smoke")
    return ranks, restored


def assess(solo, mixed, frozen_solo, frozen_mixed):
    left, restored_solo = verify_arm(solo, frozen_solo, 5)
    right, restored_mixed = verify_arm(mixed, frozen_mixed, 8)
    return {
        "sampled_late_exits": TAIL,
        "ranks": {
            rank: {
                "sampled_exit_differences": compare(
                    {site: left[rank][0][site] for site in TAIL_SITES},
                    {site: right[rank][0][site] for site in TAIL_SITES},
                ),
                "raw_target_logits_equal": (
                    left[rank][1]["hashes"]["target_logits"] == right[rank][1]["hashes"]["target_logits"]
                ),
            }
            for rank in (0, 1)
        },
        "restored_streams": {"solo": restored_solo, "mixed": restored_mixed},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed), indent=2))
