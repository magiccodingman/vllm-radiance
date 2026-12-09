"""Validate full-span selector reference custody and its downstream effects."""

import argparse
import json
from pathlib import Path

from assess_graph_layer_receipt import compare
from assess_graph_norm_dispatch import read_rows
from assess_prefill_state_receipt import assess as assess_prefill
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.invariance_screen import Case, StockObservation, classify_stock
from qwen_r9700_lab.natural_telemetry import exact_native_id


def classify_span_stock(sealed):
    """Classify Q and K separately from the frozen same-operand stock arms."""
    return {
        rank: {
            name: classify_stock(
                StockObservation(Case(int(size), entry["first_row"]), entry["rows"]["input"], entry["rows"][name])
                for size, entry in geometries.items()
            )
            for name in ("raw-q", "raw-k")
        }
        for rank, geometries in sealed["ranks"].items()
    }


def assess(run, control, *, manifest, verifier_position, positions, selector_position, last_layer):
    sealed = json.loads(manifest.read_text())
    if selector_position not in positions or len(set(positions)) != len(positions) or not 1 <= len(positions) <= 8:
        raise ValueError("expected a bounded distinct position list including the selector position")
    graph = compare(run, control, verifier_position, require_gdn=True, require_state=True, candidate=True)
    trials = read_rows(run / "held-width3.json")
    reference_by_rank = {}
    receipts = []
    for rank in (0, 1):
        records = read_rows(run / "captures" / f"qsa-layer15-span-rank{rank}.jsonl")
        if len(records) != len(trials):
            raise ValueError("full-span receipts do not cover every trial")
        for trial in trials:
            focal, = [item for item in trial["outputs"] if item["case"] == "timestamp"]
            owner = "ie004-" + focal["owner"]
            row, = [item for item in records if exact_native_id(item["owner"], owner)]
            expected = sealed["ranks"][str(rank)][str(row["packed"])]
            reference = require_sha(row["reference"])
            if (row["rank"] != rank or (row["first"], row["span"]) != (sealed["first"], sealed["span"])
                    or row["stock"] != expected["rows"] or not row["wrong_row_rejected"]
                    or row["independently_checked"] < 6):
                raise ValueError("full-span receipt does not match the operand seal or controls")
            if reference_by_rank.setdefault(rank, reference) != reference:
                raise ValueError("canonical reference differs across execution geometries")
            receipts.append({k: v for k, v in row.items() if k != "owner"} | {"label": trial["label"]})

    boundaries = {
        pos: assess_prefill(
            run, control, verifier_position, require_operands=True, require_activations=True,
            boundary_position=pos, prefill_last_layer=last_layer,
            selected_qsa_layer=sealed["layer"] if pos == selector_position else None,
            allow_verifier_change=True,
        )
        for pos in positions
    }
    return dict(layer=sealed["layer"], reference_by_rank=reference_by_rank, receipts=receipts,
                stock_contracts=classify_span_stock(sealed), graph=graph, boundaries=boundaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--positions", type=int, nargs="+", required=True)
    parser.add_argument("--selector-position", type=int, required=True)
    parser.add_argument("--last-layer", type=int, required=True)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
