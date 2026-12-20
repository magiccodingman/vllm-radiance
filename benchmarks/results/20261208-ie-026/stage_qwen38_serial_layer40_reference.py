"""Bind the independently replayed layer-40 operands and native outputs."""

import argparse
import ast
import json
from pathlib import Path


def stage(observer, operands, native, repeated):
    inputs, first, repeat = (json.loads(path.read_bytes()) for path in (operands, native, repeated))
    if not all([row["rank"] for row in rows] == [0, 1] for rows in (inputs, first, repeat)):
        raise ValueError("wrong layer-40 rank inventory")
    source = observer.read_text()
    tree = ast.parse(source)
    (assignment,) = (
        node for node in tree.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "BAND_REFS"
    )
    original = ast.literal_eval(assignment.value)[24]["40"]
    selected = {}
    for inp, stock, trial in zip(inputs, first, repeat, strict=True):
        rank = inp["rank"]
        if (inp["position"], inp["layer"]) != (24, 40):
            raise ValueError("wrong layer-40 operand witness")
        if {k: trial[k] for k in stock} != stock or trial["exact_repeats"] != 2:
            raise ValueError("native replay did not reproduce earlier evidence")
        if not trial["cpu_conv_matches"] or not trial["cpu_recurrence_errors"]["wide_beta"]["output"]["exact"]:
            raise ValueError("native output missed independent arithmetic")
        old = original[rank]
        changes = {k for block in ("conv", "rec") for k, v in inp[block].items()
                   if v != old[block][k]}
        if changes != {"current", "a", "b"}:
            raise ValueError("unexpected serial operand transition")
        selected[rank] = dict(
            conv=old["conv"] | inp["conv"] | {
                "stock_output": trial["stock_convolution"],
                "verifier_output": trial["r4d_convolution"],
                "serial_next": trial["next_conv"],
            },
            rec=old["rec"] | inp["rec"] | trial["r4d_recurrence"],
        )
    lines = source.splitlines(keepends=True)
    lines.insert(assignment.end_lineno, f'BAND_REFS[24]["40"] = {selected!r}\n')
    staged = "".join(lines)
    compile(staged, str(observer), "exec")
    observer.write_text(staged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observer", "operands", "native", "repeated"):
        parser.add_argument(name, type=Path)
    stage(**vars(parser.parse_args()))
