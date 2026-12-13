"""Extend the live joint recurrence guard to the authenticated held-out site."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_holdout_recurrent import load
from stage_qwen38_holdout_recurrent import replace


SOURCES = {
    2: ("44b0b6858ed03324df63f45d7c579cfdfb20580d30bc6def51f6b1c8a2ebc918", (0, 1)),
    4: ("4503ecf06a5f48850530ac8edcf6815e398e95f546edd1e4009d1bdcc1a7e299", (0, 1, 2)),
}


def stage(source, verifier, frozen, native, layer=2, *, serial=None):
    if layer not in SOURCES:
        raise ValueError("unsupported held-out recurrence layer")
    pin, prior = SOURCES[layer]
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("held-out convolution source drifted")
    receipt = json.loads((native / "native.json").read_bytes())
    if layer == 4 and serial is None:
        raise ValueError("layer four requires the authenticated serial run")
    state_path = (serial / "layer4-grade.json" if layer == 4
                  else verifier / "state-assessment.json").resolve()
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    if layer == 4:
        captured_rows = json.loads((verifier / "layer4-assessment.json").read_text())["rows"]
        if state["reused_verifier"] != verifier.name or frozen.resolve() != verifier.resolve():
            raise ValueError("wrong retained layer-four verifier")
        captures = {
            row["rank"]: row["verifier_recurrence_capture"] for row in captured_rows
        }
        operands = [row["recurrence_comparison"]["operands_exact"] for row in state["ranks"]]
    else:
        if state["verifier"] != verifier.name:
            raise ValueError("wrong layer-two verifier")
        captures = {row["rank"]: row["verifier_capture"] for row in state["ranks"]}
        operands = [row["operands_exact"] for row in state["ranks"]]
    pinned_state = f"{sha256(state_bytes).hexdigest()}  {state_path}"
    manifest = (native / "target" / "inputs.sha256").read_text().splitlines()
    if ((native / "exit-status.txt").read_text().strip() != "0"
            or receipt["capture"] != "private" or receipt["layer"] != layer
            or pinned_state not in manifest
            or state["layer"] != layer or [row["rank"] for row in receipt["ranks"]] != [0, 1]
            or [row["rank"] for row in state["ranks"]] != [0, 1]):
        raise ValueError("wrong or unrestored native recurrence replay")
    layer_refs = {}
    for row, exact in zip(receipt["ranks"], operands, strict=True):
        rank = row["rank"]
        if (not all(row[key] for key in ("native_grouped_exact", "first_grouped_row_isolation_exact",
                                         "effective_entry_exact"))
                or not all(exact.values())
                or not all(cell["exact"] for cell in row["grouped_with_serial_entry"].values())
                or not all(cell["exact"] for cell in row["serial_and_r4d"]["serial_replay"].values())):
            raise ValueError("incomplete native recurrence qualification")
        path = verifier / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
        if sha256(path.read_bytes()).hexdigest() != captures[rank]:
            raise ValueError("verifier inputs changed after CPU validation")
        values = load(verifier, frozen, "mtp", rank, layer=layer)
        layer_refs[rank] = {key: digest(values[key])
                            for key in ("A_log", "dt_bias", "entry_state", "next_state")}
        layer_refs[rank].update({key: digest(values[key][0]) for key in ("a", "b", "native_output")})
    text = raw.decode()
    prefix = "            ref = "
    suffix = '[frame["layer"]][rank]'
    old, = (line for line in text.splitlines() if line.startswith(prefix + "{") and line.endswith(suffix))
    refs = ast.literal_eval(old.removeprefix(prefix).removesuffix(suffix))
    if set(refs) != set(prior):
        raise ValueError("old recurrence scopes changed")
    refs[layer] = layer_refs
    text = replace(text, old, prefix + repr(refs) + suffix)
    scope = 'if (frame is not None and frame["layer"] in {}\n'
    text = replace(text, scope.format(prior), scope.format((*prior, layer)))
    ast.parse(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "verifier", "frozen", "native"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=tuple(SOURCES), default=2)
    parser.add_argument("--serial", type=Path)
    print(stage(**vars(parser.parse_args())), end="")
