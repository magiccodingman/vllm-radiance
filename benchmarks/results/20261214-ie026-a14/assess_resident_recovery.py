"""Verify the intentional wire rejection and restoration receipt."""

import argparse
import json
from pathlib import Path


EXPECTED_FAILURE = "ValueError: resident panel 2 changed its frozen off-before wire"


def read_json(path):
    return json.loads(path.read_text())


def assess(root, first, second):
    status = (root / "exit-status.txt").read_text().strip()
    if status != "1" or EXPECTED_FAILURE not in (root / "worker.log").read_text().splitlines():
        raise ValueError("run did not terminate on the intended independent wire gate")

    records = [json.loads(line) for line in (root / "panel-timing.jsonl").read_text().splitlines()]
    observed = [(row["panel"], row["stage"], row["completed"]) for row in records]
    expected = [(1, stage, True) for stage in ("transition", "off-before", "on", "off-after", "drain")]
    expected += [(2, "transition", True), (2, "off-before", False)]
    if observed != expected:
        raise ValueError("unexpected control panel or post-rejection activity")
    for panel, matching, waves in (
        ("panel-1", first, ("off-before", "on", "off-after")),
        ("panel-2", second, ("off-before",)),
    ):
        for wave in waves:
            name = f"{wave}.json"
            if (root / panel / name).read_bytes() != (matching / name).read_bytes():
                raise ValueError(f"actual {panel} {wave} wire differed from its clean archive")
    tampered = read_json(root / "negative-control/off-before.json")
    stock = read_json(second / "off-before.json")
    if stock.get("stable_solo") is not True or tampered != {**stock, "stable_solo": False}:
        raise ValueError("the negative fixture changed more than its acceptance bit")
    probe = root / "observer/panel-2"
    if any((probe / marker).exists() for marker in ("packet-enabled", "packet-drain")):
        raise ValueError("rejected panel still has a capture marker")
    if list(probe.glob("packet-rank-*.json")):
        raise ValueError("rejected panel published capture packets")
    restored = read_json(root / "restored-stream.json")
    if not (restored["done"] is True and restored["content_chunks"] > 0 and restored["finish_events"] == 1):
        raise ValueError("restoration did not produce a complete streaming response")
    clock = {name: float(stamp) for stamp, name in
             (line.split() for line in (root / "session-timing.tsv").read_text().splitlines())}
    if clock["restore_end"] <= clock["restore_begin"]:
        raise ValueError("missing a completed restoration span")
    return {
        "run": root.name,
        "intentional_failure": EXPECTED_FAILURE,
        "exit_code": int(status),
        "first_panel_frozen_wires_passed": True,
        "second_panel_clean_actual_wire_preserved": True,
        "second_panel_rejected_before_capture": True,
        "restored_stream": restored,
        "restoration_s": round(clock["restore_end"] - clock["restore_begin"], 2),
        "stages": [{"panel": panel, "name": name, "completed": completed}
                   for panel, name, completed in observed],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "first", "second"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.first, args.second), indent=2))


if __name__ == "__main__":
    main()
