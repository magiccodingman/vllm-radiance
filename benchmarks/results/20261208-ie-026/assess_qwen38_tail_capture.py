"""Authenticate the complete later-layer capture against the frozen causal run."""

import argparse
import ast
import json
from pathlib import Path

import torch

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_packet_rollover import check, checksum
from qwen38_layer40_tail_observer import TAIL


def grade(root, frozen, serial_observer):
    for line in (root / "target/inputs.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        check(checksum(Path(name)) == expected, "sealed tail input changed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check((root / "exit-status.txt").read_text().strip() == "0"
          and not (root / "watchdog-stop").exists()
          and stream["done"] and stream["finish_events"] == 1
          and stream["content_chunks"] > 0, "guard or restoration failed")
    folder = Path("capture/mtp")
    for name in ("mtp.json", *(str(folder / f"{stem}{rank}.jsonl")
                                for rank in (0, 1) for stem in ("rank", "rollover-rank")),
                 *(str(folder / f"gdn-seam-24-layer38-rank{rank}.json") for rank in (0, 1))):
        check(checksum(root / name) == checksum(frozen / name), f"frozen causal {name} changed")
    assignment = next(line for line in serial_observer.read_text().splitlines()
                      if line.startswith("BAND_REFS="))
    references = ast.literal_eval(assignment.split("=", 1)[1])[24]
    expected = {f"tail24-layer{layer}-rank{rank}.pt" for rank in (0, 1) for layer in TAIL}
    check({p.name for p in (root / folder).glob("tail24-*.pt")} == expected, "tail inventory")
    reports = []
    for rank in (0, 1):
        for layer in TAIL:
            path = root / folder / f"tail24-layer{layer}-rank{rank}.pt"
            mode = path.stat()
            check(0 < mode.st_size <= 4 * 1024**2 + 65536 and mode.st_mode & 0o077 == 0,
                  "tail capture exceeded its bounds")
            values = torch.load(path, weights_only=True, map_location="cpu")
            old = references[str(layer)][rank]
            expected_shapes = {
                "history": (5120, 3), "current": (5120,), "weight": (5120, 4),
                "a": (24,), "b": (24,), "A_log": (24,), "dt_bias": (24,),
                "entry_state": (24, 128, 128), "next_state": (24, 128, 128),
                "output": (24, 128), "q": (8, 128), "k": (8, 128), "v": (24, 128),
            }
            check({name: tuple(v.shape) for name, v in values.items()} == expected_shapes,
                  "tail capture tensor geometry")
            digests = {name: digest(value) for name, value in values.items()}
            for key in ("history", "weight"):
                check(digests[key] == old["conv"][key], f"layer {layer} {key} changed")
            for key in ("entry_state", "A_log", "dt_bias"):
                check(digests[key] == old["rec"][key], f"layer {layer} {key} changed")
            reports.append({"rank": rank, "layer": layer, "sha256": checksum(path), "values": digests})
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "serial_observer"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
