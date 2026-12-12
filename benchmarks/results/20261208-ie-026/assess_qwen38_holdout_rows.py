"""Check retained stock wires and compare held-out top-five scores by position."""

import argparse
import json
from pathlib import Path

from qwen38_mtp_wire_capture import STATS


def grade(root, reference):
    if (root / "exit-status.txt").read_text().strip() != "0" or (root / "watchdog-stop").exists():
        raise ValueError("guarded run did not exit cleanly")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if not (stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0):
        raise ValueError("experimental streaming endpoint did not restore")
    frozen = json.loads(reference.read_bytes())
    control, mtp = [json.loads((root / f"{arm}.json").read_bytes()) for arm in ("control", "mtp")]
    for arm, old in zip((control, mtp), frozen["arms"], strict=True):
        if (arm.keys() != old.keys() or arm["cases"].keys() != old["cases"].keys()
                or any(arm[key] != old[key] for key in old.keys() - {"cases"})):
            raise ValueError("archived arm identity or natural counters changed")
        for geometry, case in arm["cases"].items():
            width = int(geometry.split("/")[1])
            prior = old["cases"][geometry]
            if ({key: case[key] for key in prior} != prior or len(case["score_rows"]) != width
                    or len(case["request_metrics"]) != 2):
                raise ValueError(f"{geometry} frozen wire or repeat inventory changed")
            for counters in case["request_metrics"]:
                if (counters.keys() != set(STATS) or min(counters.values()) < 0
                        or counters[STATS[2]] > counters[STATS[1]]
                        or (arm["mode"] == "control" and any(counters.values()))):
                    raise ValueError(f"{geometry} invalid request-scoped metric delta")
    comparison = {}
    for geometry, left in control["cases"].items():
        right = mtp["cases"][geometry]
        if (left["prefix"], left["ids"]) != (right["prefix"], right["ids"]):
            raise ValueError(f"{geometry} diverged history or generated IDs")
        offset = int(geometry.split("/")[0])
        differences = [offset + i for i, (a, b) in enumerate(
            zip(left["score_rows"], right["score_rows"], strict=True)) if a != b]
        comparison[geometry] = {
            "differing_output_positions_zero_based": differences,
            "mtp_request_metrics": right["request_metrics"],
        }
    return {"run": root.name, "reference_run": frozen["run"],
            "restored_stream": stream, "comparison": comparison, "arms": [control, mtp]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
