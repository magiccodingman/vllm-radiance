"""Associate an authenticated projection span with selected prefill boundaries."""

import argparse
import json
from pathlib import Path

from assess_graph_norm_dispatch import read_rows
from assess_prefill_state_receipt import assess as assess_boundary
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def assess(run, control, *, verifier_position, prefill_last_layer, layer, positions, selector_position):
    if not 1 <= len(positions) <= 8 or len(set(positions)) != len(positions):
        raise ValueError("expected one to eight distinct boundary positions")
    if selector_position is not None and selector_position not in positions:
        raise ValueError("selector position must also be a boundary position")
    boundaries = {}
    for position in positions:
        evidence = assess_boundary(
            run, control, verifier_position, boundary_position=position,
            prefill_last_layer=prefill_last_layer,
            selected_qsa_layer=layer if position == selector_position else None,
        )
        if not evidence["observer_exact"]:
            raise ValueError("projection observer changed the frozen verifier receipt")
        boundaries[position] = evidence["arms"]

    arms = read_rows(run / "held-width3.json")
    first, last = 10880, 12303
    fields = {"input", "raw-q", "raw-k"}
    result = []
    for rank in (0, 1):
        records = read_rows(run / "captures" / f"qsa-projection-panel-rank{rank}.jsonl")
        baseline = None
        for arm in arms:
            timestamp, = [row for row in arm["outputs"] if row["case"] == "timestamp"]
            owner = "ie004-" + timestamp["owner"]
            entry, = [row for row in records if exact_native_id(row["owner"], owner)]
            if (entry["rank"], entry["layer"], entry["first"], entry["last"]) != (rank, layer, first, last):
                raise ValueError("projection receipt differs from the declared span")
            values = entry["fingerprints"]
            if set(values) != fields or any(len(rows) != last - first + 1 for rows in values.values()):
                raise ValueError("projection fingerprints are incomplete")
            checked = {name: [require_sha(value) for value in rows] for name, rows in values.items()}
            if baseline is None:
                baseline = checked
            changes = {
                name: [first + i for i, (a, b) in enumerate(zip(baseline[name], rows, strict=True)) if a != b]
                for name, rows in checked.items()
            }
            result.append(dict(rank=rank, label=arm["label"], first_row=entry["first_row"], changes=changes))
    return dict(observer_exact=True, layer=layer, boundaries=boundaries, projection=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--prefill-last-layer", type=int, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--positions", nargs="+", type=int, required=True)
    parser.add_argument("--selector-position", type=int)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
