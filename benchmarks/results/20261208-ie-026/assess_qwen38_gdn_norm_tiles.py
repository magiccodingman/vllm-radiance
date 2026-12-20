"""Grade the fixed-tile SiLU screen without substituting model outputs."""

import argparse
import json
from pathlib import Path

from assess_qwen38_packet_rollover import check, checksum


def grade(root, frozen):
    for line in (root / "target/inputs.sha256").read_text().splitlines():
        expected, path = line.split("  ", 1)
        check(checksum(Path(path)) == expected, "sealed tile inputs changed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check((root / "exit-status.txt").read_text().strip() == "0"
          and not (root / "watchdog-stop").exists()
          and stream["done"] and stream["finish_events"] == 1
          and stream["content_chunks"] > 0, "guard or restoration failed")
    report = []
    for rank in (0, 1):
        for name in ("mtp.json", f"capture/mtp/rank{rank}.jsonl",
                     f"capture/mtp/rollover-rank{rank}.jsonl"):
            check(checksum(root / name) == checksum(frozen / name),
                  f"tile screen changed frozen {name}")
        name = f"capture/mtp/gdn-seam-24-layer38-rank{rank}.json"
        live, reference = (json.loads((d / name).read_bytes()) for d in (root, frozen))
        tiles = live.pop("norm_fixed_tiles")
        check(live == reference and live["rank"] == rank, "tile screen changed witness")
        check(set(tiles) == {"1", "2", "4"}, "missing fixed tile")
        replay = live["norm_replay"]
        report.append({
            "rank": rank,
            "stock_matches_single_token": replay["live"] == replay["solo"],
            "tile_matches_single_token": {tile: result == replay["solo"]
                                          for tile, result in tiles.items()},
            "tiles": tiles,
        })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frozen", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
