"""Stage the authenticated live layer-zero joint repair at context position 12."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_holdout_recurrent import load
from stage_qwen38_holdout_recurrent import PINS, replace


def references(capture, native, verifier, *, layer=0):
    receipt = json.loads((native / "native.json").read_bytes())
    grade = capture.resolve() / ("recurrence.json" if layer else "grade-v2.json")
    manifest = (native / "target/inputs.sha256").read_text().splitlines()
    if ((native / "exit-status.txt").read_text().strip() != "0"
            or receipt["capture"] != "private"
            or receipt.get("layer", 0) != layer
            or f"{sha256(grade.read_bytes()).hexdigest()}  {grade}" not in manifest
            or [row["rank"] for row in receipt["ranks"]] != [0, 1]):
        raise ValueError("wrong or unrestored native recurrence replay")
    refs = {}
    for row in receipt["ranks"]:
        if (not all(row[key] for key in ("native_grouped_exact", "first_grouped_row_isolation_exact",
                                        "effective_entry_exact"))
                or not all(v["exact"] for v in row["grouped_with_serial_entry"].values())
                or not all(v["exact"] for v in row["serial_and_r4d"]["serial_replay"].values())):
            raise ValueError("native recurrence qualification is incomplete")
        values = load(capture, verifier, "mtp", row["rank"], layer=layer)
        refs[row["rank"]] = {key: digest(values[key]) for key in ("A_log", "dt_bias", "entry_state", "next_state")}
        refs[row["rank"]].update({key: digest(values[key][0]) for key in ("a", "b", "native_output")})
    return refs


def stage(source, capture, native, verifier, layer=0):
    pin = ("7453456cbb640a7b8f15ac0eca55bb71c5ccc8a629e120a5f8a6e30b3f333945"
           if layer else PINS[source.name])
    if sha256(source.read_bytes()).hexdigest() != pin:
        raise ValueError("held-out joint source drift")
    text = source.read_text()
    if layer == 1:
        old, = [line for line in text.splitlines() if line.startswith("            ref = {")
                and line.endswith("}[rank]")]
        refs = {0: ast.literal_eval(old.removeprefix("            ref = ").removesuffix("[rank]")),
                1: references(capture, native, verifier, layer=1)}
        text = replace(text, old, f'            ref = {refs!r}[frame["layer"]][rank]')
        text = replace(text, '        if (frame is not None and frame["layer"] == 0\n',
                       '        if (frame is not None and frame["layer"] in (0, 1)\n')
        compile(text, str(source), "exec")
        source.write_text(text)
        return
    start = text.index("        fused_recurrent_gated_delta_rule_packed_decode(",
                       text.index('frame["states"]["heldout_conv_applied"] = True'))
    end = text.index("        return\n", start)
    stock = text[start:end]
    repair = '''        if frame is not None and frame["states"].get("heldout_conv_applied") is True:
            from radiance_gdn import _gate_params, recurrent_update

            ref = CONTRACT[rank]
            live_state = ssm_state[slot]
            params = _gate_params(self)
            if (live_state.shape != (24, 128, 128) or live_state.dtype != torch.float32
                    or digest(live_state) != ref["entry_state"] or digest(a[0]) != ref["a"]
                    or digest(b[0]) != ref["b"] or digest(params[0]) != ref["A_log"]
                    or digest(params[1]) != ref["dt_bias"]):
                raise ValueError("held-out joint recurrent operands changed")
            pool = torch.zeros((2, 24, 128, 128), dtype=live_state.dtype, device=live_state.device)
            pool[1].copy_(live_state)
            result = torch.empty((1, 24, 128), dtype=out_buf.dtype, device=out_buf.device)
            slot_one = torch.ones((1, 1), dtype=torch.int32, device=live_state.device)
            q, k, v = (part.reshape(1, -1, 128).contiguous() for part in parts)
            recurrent_update(q, k, v, a, b, *params, pool, result, starts, slot_one,
                             accepted, 1, 24, 8, 128**-0.5)
            if (torch.count_nonzero(pool[0]).item() or digest(live_state) != ref["entry_state"]
                    or digest(pool[1]) != ref["next_state"] or digest(result) != ref["native_output"]):
                raise ValueError("held-out recurrent candidate missed its guarded native oracle")
            live_state.copy_(pool[1])
            out_buf.copy_(result.view_as(out_buf))
            frame["states"]["heldout_recurrent_applied"] = True
        else:
'''
    merged = text[:start] + repair.replace("CONTRACT", repr(references(capture, native, verifier)))
    merged += indent(stock, "    ") + text[end:]
    compile(merged, str(source), "exec")
    source.write_text(merged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "native", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(0, 1), default=0)
    stage(**vars(parser.parse_args()))
