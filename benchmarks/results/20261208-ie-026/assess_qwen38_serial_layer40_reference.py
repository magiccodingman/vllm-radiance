"""Compare the conditioned serial trace with the retained verifier witness."""

import argparse
import json
from pathlib import Path

from assess_qwen38_packet_rollover import bind, check, checksum, partition, read


def grade(root, frozen, verifier):
    for line in (root / "target/inputs.sha256").read_text().splitlines():
        expected, path = line.split("  ", 1)
        check(checksum(Path(path)) == expected, "sealed serial input changed")
    stream = json.loads((root / "restored-stream.json").read_text())
    status = (root / "exit-status.txt").read_text().strip()
    check(status in {"0", "1"} and not (root / "watchdog-stop").exists()
          and stream["done"] and stream["finish_events"] == 1
          and stream["content_chunks"] > 0, "guard or restoration failure")
    old_wire, new_wire = (read(path / "control.json") for path in (frozen, root))
    check(new_wire[:len(old_wire)] == old_wire and all(row["exact"] for row in new_wire),
          "frozen API prefix changed")
    reports = []
    for rank in (0, 1):
        capture = Path("capture/control")
        for prefix in ("rank", "rollover-rank"):
            old, new = (read(path / capture / f"{prefix}{rank}.jsonl") for path in (frozen, root))
            check(new[:len(old)] == old, "prior serial history or control changed")

        filename = f"gdn-seam-24-layer38-rank{rank}.json"
        check(checksum(root / capture / filename) == checksum(frozen / capture / filename),
              "conditioned path changed layer-38 witness")
        group = verifier / "capture/mtp"
        (marked,) = partition(read(group / f"rank{rank}.jsonl"))
        rows, _, transitions = bind(read(group / f"rollover-rank{rank}.jsonl"),
                                     marked, rank, "mtp", (17, 23))
        check(all(t["matched_state"] for t in transitions), "verifier custody")
        target = rows[24]
        rejection_path = root / capture / f"rejected-band-rank{rank}.json"
        if rejection_path.exists():
            rejection = json.loads(rejection_path.read_bytes())
            depth = rejection["layer"]
            check(status == "1" and (rejection["rank"], rejection["position"]) == (rank, 24)
                  and set(rejection["completed_layers"]) == {str(i) for i in range(depth)},
                  "unbound next serial rejection")
            layers = [[v[0] for v in rejection["completed_layers"][str(i)]] for i in range(depth)]
            logits = None
        else:
            (focal,) = [wire for event in read(root / capture / f"rank{rank}.jsonl")
                        for wire in event["rows"] if wire["position"] == 24]
            (frame,) = [frame for frame in read(root / capture / f"rollover-rank{rank}.jsonl")
                        if frame["packet"] == [24]]
            depth = 64
            check(frame["rank"] == rank and frame["indices"] == [0], "wrong serial focal frame")
            layers = [[v[0] for v in frame["layers"][str(i)]] for i in range(depth)]
            logits = focal["logits_sha256"] == target["wire"]["logits_sha256"]
        reports.append({
            "rank": rank,
            "first_unequal_completed_layer": next((i for i, layer in enumerate(layers)
                                                   if layer != target["layers"][i]), None),
            "completed_layers": depth,
            "rejection": {"layer": depth, "mismatch": rejection["mismatch"]} if logits is None else None,
            "logits_match_verifier": logits,
        })
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "verifier"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
