"""Extend the live joint recurrence guard to the authenticated layer-two site."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_holdout_recurrent import load
from stage_qwen38_holdout_recurrent import replace


SOURCE = "44b0b6858ed03324df63f45d7c579cfdfb20580d30bc6def51f6b1c8a2ebc918"


def stage(source, verifier, frozen, native):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("held-out layer-two convolution source drifted")
    receipt = json.loads((native / "native.json").read_bytes())
    state_path = verifier.resolve() / "state-assessment.json"
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    pinned_state = f"{sha256(state_bytes).hexdigest()}  {state_path}"
    manifest = (native / "target" / "inputs.sha256").read_text().splitlines()
    if ((native / "exit-status.txt").read_text().strip() != "0"
            or receipt["capture"] != "private" or receipt["layer"] != 2
            or pinned_state not in manifest or state["verifier"] != verifier.name
            or state["layer"] != 2 or [row["rank"] for row in receipt["ranks"]] != [0, 1]
            or [row["rank"] for row in state["ranks"]] != [0, 1]):
        raise ValueError("wrong or unrestored native recurrence replay")
    layer_refs = {}
    for row, captured in zip(receipt["ranks"], state["ranks"], strict=True):
        rank = row["rank"]
        if (not all(row[key] for key in ("native_grouped_exact", "first_grouped_row_isolation_exact",
                                         "effective_entry_exact"))
                or not all(captured["operands_exact"].values())
                or not all(cell["exact"] for cell in row["grouped_with_serial_entry"].values())
                or not all(cell["exact"] for cell in row["serial_and_r4d"]["serial_replay"].values())):
            raise ValueError("incomplete native recurrence qualification")
        path = verifier / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
        if sha256(path.read_bytes()).hexdigest() != captured["verifier_capture"]:
            raise ValueError("verifier inputs changed after CPU validation")
        values = load(verifier, frozen, "mtp", rank, layer=2)
        layer_refs[rank] = {key: digest(values[key])
                            for key in ("A_log", "dt_bias", "entry_state", "next_state")}
        layer_refs[rank].update({key: digest(values[key][0]) for key in ("a", "b", "native_output")})
    text = raw.decode()
    prefix = "            ref = "
    suffix = '[frame["layer"]][rank]'
    old, = (line for line in text.splitlines() if line.startswith(prefix + "{") and line.endswith(suffix))
    refs = ast.literal_eval(old.removeprefix(prefix).removesuffix(suffix))
    if set(refs) != {0, 1}:
        raise ValueError("old recurrence scopes changed")
    refs[2] = layer_refs
    text = replace(text, old, prefix + repr(refs) + suffix)
    text = replace(text, 'if (frame is not None and frame["layer"] in (0, 1)\n',
                   'if (frame is not None and frame["layer"] in (0, 1, 2)\n')
    ast.parse(text)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "verifier", "frozen", "native"):
        parser.add_argument(name, type=Path)
    print(stage(**vars(parser.parse_args())), end="")
