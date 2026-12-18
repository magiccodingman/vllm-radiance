"""Authenticate first-wave GDN convolution packets and compare their CPU references."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_qwen38_conv_arithmetic import arithmetic, digest, round_finite_bf16
from screen_gdn30_convolution import convolution_weight


def read(path):
    return json.loads(private_bytes(path, 128 * 1024))


def mismatch(left, right):
    return int((left.view(torch.int16) != right.view(torch.int16)).sum())


def capture(root, layer, rank, arm, weight):
    prefix, rows = ("solo-", 4) if arm == "solo" else ("", 8)
    name = f"{prefix}first-decode-panel-gdn-conv-operands-layer-{layer}-position-49-rank-{rank}.pt"
    frame = torch.load(BytesIO(private_bytes(root / name, 512 * 1024)), weights_only=True)
    if ((frame["position"], frame["rank"], frame["layer"], frame["focal_slot"], frame["activation"])
            != (49, rank, layer, 0, "silu")
            or frame["starts"] != list(range(0, rows + 1, 4))
            or len(frame["accepted"]) != rows // 4 or any(not 1 <= n <= 4 for n in frame["accepted"])
            or frame["input"].shape != (rows, 4096) or frame["output"].shape != (rows, 4096)
            or frame["state"].shape != (rows // 4, 4096, 6)
            or frame["written_state"].shape != frame["state"].shape
            or any(frame[key].dtype != torch.bfloat16 for key in ("input", "output", "state", "written_state"))
            or digest(frame["weight"]) != digest(weight)):
        raise ValueError(f"Invalid private first-wave packet for layer {layer} {arm} rank {rank}")
    positions = range(49, 53)
    site = "gdn" if layer == 2 else "gdn14"
    for slot, pos in enumerate(positions):
        row = read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")
        if ((row["position"], row["rank"], row["index"], row["native_rows"]) != (pos, rank, slot, rows)
                or any(digest(frame[key][slot]) != row["boundaries"][f"{site}.{tap}"]["sha256"]
                       for key, tap in (("input", "qkv"), ("output", "conv")))):
            raise ValueError(f"QKV or convolution capture lost position {pos} on rank {rank}")
    state_file = "gdn-state" if layer == 2 else "gdn14-state"
    receipt = read(root / f"{prefix}first-decode-panel-{state_file}-position-49-rank-{rank}.json")
    state = receipt["layers"]["2"] if layer == 2 else receipt["state"]
    first, stop = state["history_window"]
    history = frame["state"][0, :, first:stop]
    if (stop - first != 3 or first != frame["accepted"][0] - 1
            or state["conv_slot"] != frame["physical_slots"][0]
            or digest(history) != state["convolution"]["sha256"]):
        raise ValueError("Convolution capture does not match the sealed native history read")
    packets = [torch.cat((history.T, frame["input"][:4]))]
    if rows == 8:
        offset = frame["accepted"][1] - 1
        packets.append(torch.cat((frame["state"][1, :, offset:offset + 3].T, frame["input"][4:])))
    expected = torch.stack([packet[-6:].T for packet in packets])
    return packets[0], frame["output"][:4], mismatch(expected, frame["written_state"])


def certify(run, trace, checkpoint):
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["stock_bracket_exact"]
            or not trace["gdn14_entry_state"]):
        raise ValueError("Convolution operands require the graded frozen state panel")
    root = run / "observer/forced-mode"
    results = []
    for layer in (2, 14):
        for rank in (0, 1):
            weight = convolution_weight(checkpoint, rank, layer)
            a, b = [capture(root, layer, rank, arm, weight) for arm in ("solo", "grouped")]
            solo, solo_out, solo_state_delta = a
            grouped, grouped_out, grouped_state_delta = b
            if mismatch(solo[:3], grouped[:3]):
                raise ValueError("First-wave control does not have matching entry history")

            def model(window):
                values, weights = window.double().numpy(), weight.double().numpy()
                result = arithmetic(values, weights, np.zeros(values.shape[0]))
                preactivation = round_finite_bf16((values * weights).sum(axis=1)).float().numpy()
                result["bf16_preactivation_fp32_silu"] = round_finite_bf16(
                    preactivation / (np.float32(1) + np.exp(-preactivation))
                )
                return result

            rows = []
            for row in range(4):
                left, right = solo[row:row + 4].T, grouped[row:row + 4].T
                left_ref, right_ref = model(left), model(right)
                history_only = model(torch.cat((right[:, :-1], left[:, -1:]), dim=1))
                current_only = model(torch.cat((left[:, :-1], right[:, -1:]), dim=1))
                exact_key = "fp64_division"
                rows.append(dict(
                    position=49 + row,
                    different_current_words=mismatch(left[:, -1], right[:, -1]),
                    different_history_words=mismatch(left[:, :-1], right[:, :-1]),
                    stock_output_words=mismatch(solo_out[row], grouped_out[row]),
                    cpu_output_words=mismatch(left_ref[exact_key], right_ref[exact_key]),
                    history_only_output_words=mismatch(left_ref[exact_key], history_only[exact_key]),
                    current_only_output_words=mismatch(left_ref[exact_key], current_only[exact_key]),
                    stock_vs_cpu={
                        "solo": {name: mismatch(solo_out[row], out) for name, out in left_ref.items()},
                        "grouped": {name: mismatch(grouped_out[row], out) for name, out in right_ref.items()},
                    },
                ))
            results.append(dict(layer=layer, rank=rank, weight_sha256=digest(weight), rows=rows,
                                written_state_mismatch_words=dict(solo=solo_state_delta, grouped=grouped_state_delta)))
    return dict(run=run.name, reference="Bounded CPU arithmetic models", results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("run", "trace", "checkpoint"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(certify(args.run, json.loads(args.trace.read_text()), args.checkpoint), indent=2))
