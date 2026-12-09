"""Join observed runner masks to frozen QSA owners and packed cutoffs."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import assess, rows
from seal_qsa_key_owner_panel import without_owner


def check(run, control, stock, *, mode):
    result = assess(stock, run, full_span=True, natural=True)
    if result != assess(stock, control, full_span=True, natural=True):
        raise ValueError("scheduler observer altered the cutoff comparison")
    wire = rows(run, "held-width3.json")
    control_wire = rows(control, "held-width3.json")
    for observed, original in zip(wire, control_wire, strict=True):
        if (observed["label"] != original["label"]
                or without_owner(observed["outputs"]) != without_owner(original["outputs"])):
            raise ValueError("scheduler observer altered the frozen wire panel")
    manifest = json.loads((run / "target/qsa-selector-span-manifest.json").read_text())
    ranks = {}
    for rank in (0, 1):
        mask = rows(run, f"captures/qsa-prefill-owner-rank{rank}.jsonl")
        margin = f"captures/qsa-cutoff-margin-rank{rank}.jsonl"
        if without_owner(rows(run, margin)) != without_owner(rows(control, margin)):
            raise ValueError("scheduler observer altered frozen selector tensors")
        cases = []
        for wave in wire:
            focal, = [row for row in wave["outputs"] if row["case"] == "timestamp"]
            record, = [row for row in mask if row["owner"] == focal["owner"]]
            geometry = result[str(rank)][wave["label"]]["selector_rows"]
            physical = manifest[str(rank)][str(geometry)]["first_row"]
            if (record["packed"], record["physical"], record["mode"], record["owned"]) != (
                    geometry, physical, mode, 1424):
                raise ValueError("runner mask lacks matching geometry, ownership, or mode")
            cases.append(dict(arm=wave["label"], **{k: v for k, v in record.items() if k != "owner"}))
        if len(mask) != len(cases):
            raise ValueError("unexpected scheduler owner mask receipt")
        ranks[str(rank)] = cases
    if ranks["0"] != ranks["1"]:
        raise ValueError("scheduler owner mask differs between ranks")
    return dict(frozen_wire=True, frozen_selector=True, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "control", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mode", required=True, choices=("NONE", "PIECEWISE"))
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
