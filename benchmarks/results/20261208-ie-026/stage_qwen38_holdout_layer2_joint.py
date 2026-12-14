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
    17: ("61d608078b2785ce893e386fc2342b6c499e006d488fe624fd91b39154e6fc6f",
         (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17)),
    16: ("0d9d369320938407bac9bc09964e74ea2d4daeffe516691639947bc7f34874ba",
         (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)),
    14: ("e347a454962f98734ad9781744d5b26badf14b5b33083085b9e0aa88eaef2760",
         (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13)),
    13: ("91aba47cfe245c63280b1816fa04f23c613c500a40fdc023ebbf3502e2b9e892", (0, 1, 2, 4, 5, 6, 8, 9, 10, 12)),
    12: ("2c9b1f6e8320b00594382d15ea70f3e4df8cb4fff1b12570d3b740a2885da71d", (0, 1, 2, 4, 5, 6, 8, 9, 10)),
    10: ("6a37ecbec88c4599dd61478ae0934621d230451026224e7285b2bc70ed7c025d", (0, 1, 2, 4, 5, 6, 8, 9)),
    9: ("2ae006f56d406d7dc0cc8b47353ef613767a9a8df4d652a8e00bc99f394cf73b", (0, 1, 2, 4, 5, 6, 8)),
    2: ("44b0b6858ed03324df63f45d7c579cfdfb20580d30bc6def51f6b1c8a2ebc918", (0, 1)),
    8: ("a074e7673225e301d81c22ba7ed2f2064059e384eabc6774bfbbfaf6324b91f3", (0, 1, 2, 4, 5, 6)),
    6: ("4141bd49be497fcbc3bd78d45629223d0e1fcf1ef6934e1b1531e12fafa05799", (0, 1, 2, 4, 5)),
    5: ("239f87cb965f74ff3c241336364eeea5513d7279262436bcc9fc8e423bb76b83", (0, 1, 2, 4)),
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
    if layer != 2 and serial is None:
        raise ValueError("this layer requires the authenticated serial run")
    state_path = {
        2: verifier / "state-assessment.json",
        4: serial / "layer4-grade.json" if serial else None,
        5: serial / "layer5-live-grade.json" if serial else None,
        6: serial / "layer6-live-grade.json" if serial else None,
        8: serial / "layer8-live-grade.json" if serial else None,
        9: serial / "layer9-live-grade.json" if serial else None,
        10: serial / "layer10-live-grade.json" if serial else None,
        12: serial / "layer12-live-grade.json" if serial else None,
        13: serial / "layer13-live-grade.json" if serial else None,
        14: serial / "layer14-live-grade.json" if serial else None,
        16: serial / "layer16-live-grade.json" if serial else None,
        17: serial / "layer17-live-grade.json" if serial else None,
    }[layer].resolve()
    state_bytes = state_path.read_bytes()
    state = json.loads(state_bytes)
    if layer in (9, 10, 12, 13, 14, 16, 17):
        frozen_name = state["stock_run"] if layer in (9, 12, 16, 17) else state["verifier_reference"]
        if verifier.resolve() != serial.resolve() or frozen_name != frozen.name:
            raise ValueError("wrong paired verifier")
        captures = {row["rank"]: row["verifier_recurrence_capture_sha256"] for row in state["ranks"]}
        operands = [row["recurrence_comparison"]["operands_exact"] for row in state["ranks"]]
    elif layer in (4, 5, 6, 8):
        name, rows_key = {
            4: ("layer4-assessment.json", "rows"),
            5: ("layer5-grade.json", "ranks"),
            6: ("layer6-assessment.json", "rows"),
            8: ("layer8-grade.json", "ranks"),
        }[layer]
        captured_rows = json.loads((verifier / name).read_text())[rows_key]
        if state["reused_verifier"] != verifier.name or frozen.resolve() != verifier.resolve():
            raise ValueError("wrong retained verifier")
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
