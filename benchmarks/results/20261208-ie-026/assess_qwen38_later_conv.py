"""Authenticate layer-four replay operands and independently label the held-out layer five."""

import argparse
import json
from pathlib import Path

from assess_qwen38_family_conv import row_record
from assess_qwen38_next_probe import qualify as predecessor
from assess_qwen38_position15 import read

SCOPES = {
    "control": (
        "ie026-q38-l4-control-3hCwVYpF",
        "d6dfca47d220861d167bbbf426ad7f99d83fa364398e984acc67079323b37000",
    ),
    "mtp": (
        "ie026-q38-l4-mtp-3hCwVYpF",
        "26ab659a051c0b068f3877fdcd274459c9e3617714be7eb4ce41325aaf5339b5",
    ),
}


def qualify(root, role, contract):
    predecessor(root, role, contract, scopes=SCOPES)
    cap = root / "capture" / role
    old = root.resolve().parent / SCOPES[role][0] / "capture" / role
    outputs = []
    for rank in (0, 1):
        stream = f"layer4-rank{rank}.jsonl"
        records = read(cap / stream)
        if records != read(old / stream):
            raise ValueError("passive layer-four transcript drifted")
        for layer in (4, 5):
            outputs.append(
                row_record(
                    root, role, layer, rank, records[0]["rows"] if layer == 4 else None
                )
            )
    for layer in (4, 5):
        if len(list(cap.glob(f"conv-l{layer}-*.pt"))) != (
            4 if role == "control" else 2
        ):
            raise ValueError("unexpected new raw record inventory")
    return outputs


def compare(target, verifier, contract):
    left = qualify(target, "control", contract)
    right = qualify(verifier, "mtp", contract)
    for a, b in zip(left, right, strict=True):
        equal = all(a[k] == b[k] for k in ("current", "weight", "history"))
        same_output = a["output_parts"] == b["output_parts"]
        if a["layer"] == 4 and (not equal or same_output):
            raise ValueError("primary same-input divergent-output witness lost")
        a.update(live_operands_equal=equal, live_outputs_equal=same_output)
    return left


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("contract", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("mtp", nargs="?", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.control, a.mtp, a.contract)
            if a.mtp
            else qualify(a.control, "control", a.contract),
            indent=2,
        )
    )
