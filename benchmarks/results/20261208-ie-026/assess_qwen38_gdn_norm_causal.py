"""Grade the rank-one norm substitution against prior committed controls."""

import argparse
import json
from pathlib import Path

from assess_qwen38_packet_rollover import bind, check, checksum, partition, read


def grade(root, frozen, control):
    manifest = root / "target/inputs.sha256"
    for entry in manifest.read_text().splitlines():
        expected, path = entry.split("  ", 1)
        check(checksum(Path(path)) == expected, "sealed input changed")
    stream = json.loads((root / "restored-stream.json").read_text())
    check((root / "exit-status.txt").read_text().strip() == "0"
          and not (root / "watchdog-stop").exists()
          and stream["done"] and stream["finish_events"] == 1
          and stream["content_chunks"] > 0, "watchdog or restoration failure")

    def rows(directory, rank):
        capture = directory / "capture/mtp"
        (marked,) = partition(read(capture / f"rank{rank}.jsonl"))
        committed, _, transitions = bind(read(capture / f"rollover-rank{rank}.jsonl"),
                                         marked, rank, "mtp", (17, 23))
        check(all(t["matched_state"] for t in transitions), "verified packet custody")
        return committed

    results = []
    for rank in (0, 1):
        current, previous = (rows(directory, rank) for directory in (root, frozen))
        check(all(current[p] == previous[p] for p in range(16, 24)),
              "a prior committed row changed")
        path = Path(f"gdn-seam-24-layer38-rank{rank}.json")
        new, old, serial = (
            json.loads((directory / "capture" / role / path).read_text())
            for directory, role in ((root, "mtp"), (frozen, "mtp"), (control, "control"))
        )
        for key in ("rank", "role", "position", "layer", "packet", "offset", "norm_replay"):
            check(new[key] == old[key], f"changed focal witness {key}")
        check(new.get("norm_substitution") == (old["norm_replay"]["solo"] if rank == 1 else None),
              "missing or mis-scoped intervention")
        check(new["gdn"]["norm"] == serial["gdn"]["norm"], "effective norm did not match serial")
        rejected = json.loads((control / "capture/control" /
                               f"rejected-band-rank{rank}.json").read_text())
        check((rejected["position"], rejected["layer"], rejected["rank"]) == (24, 40, rank),
              "wrong serial rejection")
        differences = [
            layer for layer in range(40)
            if current[24]["layers"][layer] !=
            [values[0] for values in rejected["completed_layers"][str(layer)]]
        ]
        results.append({
            "rank": rank,
            "projection_matches_serial": new["gdn"]["output"] == serial["gdn"]["output"],
            "differing_decoder_layers_through_39": differences,
            "focal_logits_match_stock_verifier": (
                current[24]["wire"]["logits_sha256"] == previous[24]["wire"]["logits_sha256"]
            ),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "control"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
