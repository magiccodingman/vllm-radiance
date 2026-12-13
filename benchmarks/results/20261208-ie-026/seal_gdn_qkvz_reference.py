"""Bind live GDN QKVZ plans to a passing checkpoint replay and exact screen."""
import argparse
import json
from pathlib import Path


def seal(capture, screen, destination, layer):
    root = capture / "observations"
    for rank in (0, 1):
        result = screen[str(rank)]
        candidate = result["certified_tiled"]
        canonical = candidate["focal_sha256"]
        if ((result["layer"], result["rank"]) != (layer, rank)
                or not candidate["exact_cross_shape"]
                or set(canonical) != {"2164", "2292"} or len(set(canonical.values())) != 1
                or candidate["independent_checked_words"] < 64
                or candidate["independent_mismatches"] != {"2164": 0, "2292": 0}):
            raise ValueError("certified QKVZ screen did not pass")
        stem = f"layer{layer}-gdn"
        weight = json.loads((root / f"{stem}-weight-qkvz-rank-{rank}.json").read_text())
        if weight["sha256"] != result["weight_sha256"]:
            raise ValueError("QKVZ checkpoint identity changed")
        trace = root / f"layer{layer}-mixed-gdn-rank-{rank}.jsonl"
        events = [row for row in map(json.loads, trace.read_text().splitlines())
                  if row["stage"] in ("input", "qkvz")]
        if len(events) != 12:
            raise ValueError("QKVZ capture lacks six input/output pairs")
        geometry = {}
        if layer in (5, 6, 8, 9, 10, 12):
            from assess_layer5_staged_live import SCHEDULE

            observed = [(item["sample"], item["rows"], item["focal_start"])
                        for item in result["observations"]]
            if observed != [(wave, *placement) for wave, placement in enumerate(SCHEDULE)]:
                raise ValueError("late-layer plan requires the complete frozen replay")
        for item in result["observations"]:
            if not item["exact_stock_replay"]:
                raise ValueError("QKVZ stock replay failed")
            start = 2 * item["sample"]
            operand, stock = events[start:start + 2]
            rows = item["rows"]
            if (operand["stage"], stock["stage"]) != ("input", "qkvz") or any(
                    row["rank"] != rank or row["rows"] != rows for row in (operand, stock)):
                raise ValueError("QKVZ replay and captured operation disagree")
            arm = dict(rows=rows, start=operand["focal_start"],
                       packed_input_sha256=operand["operand"]["sha256"], stock_history=stock["history"])
            if arm["start"] != item["focal_start"]:
                raise ValueError("QKVZ focal placement differs from replay")
            if layer in (5, 6, 8, 9, 10, 12) and rows == 2168:
                continue  # Preserve replay proof without adding a bypass geometry to the live plan.
            if geometry.setdefault(rows, arm) != arm:
                raise ValueError("QKVZ packed input or stock output differs within geometry")
        if set(geometry) != {2164, 2292}:
            raise ValueError("QKVZ plan lacks a matched geometry")
        plan = dict(rank=rank, weight_sha256=weight["sha256"], weight_stride=weight["stride"],
                    canonical_focal_sha256=canonical["2164"], geometries=list(geometry.values()))
        with (destination / f"{stem}-qkvz-plan-rank-{rank}.json").open("x") as output:
            json.dump(plan, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8, 9, 10, 12), required=True)
    args = parser.parse_args()
    seal(args.capture, json.loads(args.screen.read_text()), args.destination, args.layer)
