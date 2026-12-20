"""Check retained stock wires and compare held-out top-five scores by position."""

import argparse
import json
from pathlib import Path

from qwen38_mtp_wire_capture import STATS


def compare_scored_panel(reference, candidate, required_geometries):
    """Compare exact wire digests on every declared forced-prefix window."""
    required = set(required_geometries)
    if not required or set(reference) != required or set(candidate) != required:
        raise ValueError("forced-prefix geometry inventory differs from qualification panel")
    windows = {}
    for geometry in sorted(required):
        offset, width = map(int, geometry.split("/"))
        if offset < 0 or width < 1:
            raise ValueError(f"{geometry} invalid forced-prefix geometry")
        left, right = reference[geometry], candidate[geometry]
        if left["prefix"] != right["prefix"]:
            raise ValueError(f"{geometry} forced history changed")
        if any(len(case["score_rows"]) != width for case in (left, right)):
            raise ValueError(f"{geometry} incomplete score window")
        differences = [
            offset + index for index, (expected, observed) in enumerate(
                zip(left["score_rows"], right["score_rows"], strict=True)
            ) if expected != observed
        ]
        windows[geometry] = {
            "token_ids_exact": left["ids"] == right["ids"],
            "score_stream_exact": left["scores"] == right["scores"],
            "differing_output_positions_zero_based": differences,
        }
    exact = all(result["token_ids_exact"] and result["score_stream_exact"]
                and not result["differing_output_positions_zero_based"]
                for result in windows.values())
    return {"exact": exact, "windows": windows}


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
    comparison = compare_scored_panel(
        control["cases"], mtp["cases"], frozen["arms"][0]["cases"],
    )
    for geometry, result in comparison["windows"].items():
        if not result["token_ids_exact"]:
            raise ValueError(f"{geometry} diverged generated IDs")
        result["mtp_request_metrics"] = mtp["cases"][geometry]["request_metrics"]
    return {"run": root.name, "reference_run": frozen["run"],
            "restored_stream": stream, "comparison": comparison["windows"],
            "scored_panel_exact": comparison["exact"], "arms": [control, mtp]}



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
