"""Bind only independently replayed references for the committed Qwen3.8 tail."""

import argparse
import ast
import json
from pathlib import Path

from qwen38_layer40_tail_observer import TAIL


def stage(observer, capture, native):
    frozen = json.loads(capture.read_bytes())
    results = [json.loads(line) for line in native.read_text().splitlines()]
    inventory = [(rank, layer) for rank in (0, 1) for layer in TAIL]
    for rows in (frozen, results):
        if [(row["rank"], row["layer"]) for row in rows] != inventory:
            raise ValueError("incomplete tail replay inventory")
    text = observer.read_text()
    tree = ast.parse(text)
    (assignment,) = (
        node for node in tree.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "BAND_REFS"
    )
    baseline = ast.literal_eval(assignment.value)[24]
    updated = {}
    for capture_row, replay in zip(frozen, results, strict=True):
        rank, layer = capture_row["rank"], str(capture_row["layer"])
        old, values = baseline[layer][rank], capture_row["values"]
        if not (replay["exact_repeats"] == 2 and replay["verifier_convolution_exact"]
                and replay["verifier_recurrence_exact"]):
            raise ValueError(f"layer {layer} rank {rank} failed exact native/verifier matching")
        for section, preserved in (("conv", ("history", "weight")),
                                   ("rec", ("entry_state", "A_log", "dt_bias"))):
            if any(values[key] != old[section][key] for key in preserved):
                raise ValueError(f"layer {layer} rank {rank} historical predecessor changed")
        expected = {name: values[name] for name in ("output", "next_state")}
        if replay["r4d_recurrence"] != expected:
            raise ValueError(f"layer {layer} rank {rank} has conflicting exact receipts")
        updated.setdefault(layer, {})[rank] = {
            "conv": old["conv"] | {
                "current": values["current"], "stock_output": replay["stock_convolution"],
                "verifier_output": replay["r4d_convolution"], "serial_next": replay["next_conv"],
            },
            "rec": old["rec"] | {"a": values["a"], "b": values["b"]} | expected,
        }
    lines = text.splitlines(keepends=True)
    lines.insert(assignment.end_lineno, f"BAND_REFS[24].update({updated!r})\n")
    staged = "".join(lines)
    compile(staged, str(observer), "exec")
    observer.write_text(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observer", "capture", "native"):
        parser.add_argument(name, type=Path)
    stage(**vars(parser.parse_args()))
