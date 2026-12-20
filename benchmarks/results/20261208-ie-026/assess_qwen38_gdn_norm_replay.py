"""Grade the single-token gated norm replay against the frozen paired seam."""

import argparse
import json
from pathlib import Path

from assess_qwen38_committed_gdn_seam import grade
from assess_qwen38_packet_rollover import check


def compare(campaign, frozen, serial_reference, verifier_reference):
    grade(campaign, serial_reference, verifier_reference)
    results = []
    for rank in (0, 1):
        lanes = []
        for role, tokens in (("control", 1), ("mtp", 4)):
            path = Path(f"capture/{role}/gdn-seam-24-layer38-rank{rank}.json")
            live, reference = (
                json.loads(root.with_name(f"{root.name}-{role}").joinpath(path).read_bytes())
                for root in (campaign, frozen)
            )
            replay = live.pop("norm_replay")
            check(live == reference, "gated norm replay changed the frozen layer trace")
            check(replay["geometry"] == [tokens * 24, 128], "unexpected gated norm geometry")
            for key, stage in (("core", "core"), ("gate", "z"), ("live", "norm")):
                check([replay[key]] == reference["gdn"][stage], f"wrong {key} replay operand")
            lanes.append(replay)
        serial, grouped = lanes
        check(all(serial[key] == grouped[key] for key in ("core", "gate", "weight")),
              "serial and verifier replay operands differ")
        check(serial["solo"] == serial["live"], "serial replay failed its own control")
        results.append({
            "rank": rank,
            "live_equal": serial["live"] == grouped["live"],
            "grouped_solo_matches_serial": grouped["solo"] == serial["live"],
            "serial": serial,
            "verifier": grouped,
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("campaign", "frozen", "serial_reference", "verifier_reference"):
        parser.add_argument(path, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
