"""Report full historical fidelity for independent marked, observer-off requests."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_qwen38_position15 import ROOTS, partition, read


def differences(before, after, path=()):
    if before == after:
        return []
    if type(before) is type(after):
        if isinstance(before, dict) and before.keys() == after.keys():
            return [
                d
                for key in sorted(before)
                for d in differences(before[key], after[key], (*path, key))
            ]
        if isinstance(before, list) and len(before) == len(after):
            return [
                d
                for i, pair in enumerate(zip(before, after))
                for d in differences(*pair, (*path, i))
            ]
    return [".".join(map(str, path))]


def assess(root):
    archive = root.parent / ROOTS["mtp"][0] / "capture/mtp"
    capture = root / "capture/mtp"
    wire = read(root / "mtp.json")
    stock = "823e27f31b8682b8e12c28f9ca8f16f73c488046f0c13abef6724a29ece52752"
    marked = "b00b67042204e5d3c99d6e39ed4b533c2a9c76ccfa03095ce020fb47e756d703"
    restore = json.loads((root / "restored-stream.json").read_bytes())
    if (
        (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or restore["done"] is not True
        or restore["content_chunks"] < 1
        or restore["finish_events"] != 1
    ):
        raise ValueError("terminal receipt incomplete")
    if (
        hashlib.sha256(
            (root / "target/ie026_native_layers.py").read_bytes()
        ).hexdigest()
        != "473e87be58a654f3e51114271284cf9615473b9628b3aa8d1abdbe5349ce01bf"
        or (capture / "position15-enabled").exists()
    ):
        raise ValueError("probe custody changed")
    if [row["arm"] for row in wire] != ["before", *(["off"] * 4), "after"] or not all(
        row["sha256"] == row["expected"] == expected
        and row["mode"] == "mtp"
        and row["exact"] is True
        for row, expected in zip(
            wire, [stock, marked, marked, marked, marked, stock], strict=True
        )
    ):
        raise ValueError("wire gate rejected")
    rank_records = []
    for rank in (0, 1):
        report = {}
        for name in ("rank", "layers-rank", "gdn0-rank"):
            file = f"{name}{rank}.jsonl"
            groups = partition(read(capture / file))
            old = read(archive / file)
            if len(groups) != 4 or any(
                len(g) != len(old) or any(e["rank"] != rank for e in g) for g in groups
            ):
                raise ValueError("capture custody mismatch")
            report[name] = {
                "archive_differences": [differences(old, g) for g in groups],
                "second_to_later_differences": [
                    differences(groups[1], g) for g in groups[2:]
                ],
            }
        rank_records.append(report)
    return {
        "run": root.name,
        "exact_historical_repeats": all(
            not paths
            for rank in rank_records
            for report in rank.values()
            for paths in report["archive_differences"]
        ),
        "ranks": rank_records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(assess(parser.parse_args().run), indent=2))
