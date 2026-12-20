"""Replay the installed causal convolution kernels on private verified operands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assess_qwen38_conv_arithmetic import (
    CAPTURED_LAYERS,
    capture_path,
    digest,
    load,
    load_frame,
    round_finite_bf16,
)


def bounded_storage(shape, strides, *, dtype, device):
    if len(shape) != len(strides) or any(n < 1 for n in shape) or any(x < 1 for x in strides):
        raise ValueError("invalid compact replay layout")
    span = 1
    for stride, count in sorted(zip(strides, shape, strict=True)):
        if count > 1 and stride < span:
            raise ValueError("compact replay layout would alias logical elements")
        span += (count - 1) * stride
    if span * torch.empty((), dtype=dtype).element_size() > 16 * 1024**2:
        raise ValueError("compact replay allocation exceeds 16 MiB")
    return torch.empty_strided(shape, strides, dtype=dtype, device=device).zero_()


def place_history(state_window, projs, history, current, offset):
    """Materialize only those predecessor values still consumed by the focal row."""
    if not 0 <= offset < len(projs) or offset > history.shape[1]:
        raise ValueError("focal replay offset outside the recorded convolution window")
    keep = history.shape[1] - offset
    state_window[:, offset:].copy_(history[:, :keep])
    projs[:offset].copy_(history[:, keep:].T)
    projs[offset].copy_(current)


def replay(entry, expected_parts, mode, *, activation="silu", separate_output=False,
           single_row_r4d=False, capture_state=False):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    device = torch.device("cuda", torch.cuda.current_device())
    current, history = entry["current"], entry["history"]
    weight = entry["weight"].to(device)
    bias = entry["bias"]
    if bias is not None:
        bias = bias.to(device)
    _, channels, depth = entry["storage_shape"]
    accepted = entry["accepted"]
    if mode == "control" and (depth != 3 or accepted != 1):
        raise ValueError("serial replay requires the checked width-four layout")
    if mode == "mtp" and (depth != 6 or not 1 <= accepted <= 4):
        raise ValueError("verifier replay requires a checked width-four partition")
    state = bounded_storage((2, channels, depth), entry["storage_strides"],
                            dtype=history.dtype, device=device)
    m = 1 if mode == "control" else 4
    projs = bounded_storage((m, channels), entry["mixed_strides"],
                            dtype=current.dtype, device=device)
    offset = entry["verifier_offset"]
    place_history(state[1, :, accepted-1:accepted+2], projs, history, current, offset)
    slots = torch.tensor([1], dtype=torch.int32, device=device)
    if mode == "control" and not single_row_r4d:
        target = bounded_storage(projs.shape, projs.stride(), dtype=projs.dtype,
                                 device=device) if separate_output else None
        result = causal_conv1d_update(projs, state, weight, bias, activation,
                                      conv_state_indices=slots, validate_data=False, out=target)[0]
    else:
        from radiance_gdn import conv_update

        head = 128
        q, k, v = expected_parts
        if q.numel() != k.numel() or q.numel() % head or v.numel() % head:
            raise ValueError("unsupported split head geometry")
        selected = torch.tensor([accepted], dtype=torch.int32, device=device)
        starts = torch.tensor([0, m], dtype=torch.int32, device=device)
        actual = conv_update(projs, weight, bias, state, depth, slots, selected,
                             starts, 1, m, v.numel() // head, q.numel() // head, m)
        result = torch.cat([part[offset].reshape(-1) for part in actual])
    result = result.detach().cpu().contiguous()
    if capture_state:
        return result, state[1].detach().cpu().contiguous()
    return result


def serial_controls(entry, parts, expected):
    separated = replay(entry, parts, "control", separate_output=True)
    linear = replay(entry, parts, "control", activation=None, separate_output=True)
    window = torch.cat((entry["history"], entry["current"][:, None]), dim=-1).double().numpy()
    bias = 0.0 if entry["bias"] is None else entry["bias"].double().numpy()
    wide = bias + np.sum(window * entry["weight"].double().numpy(), axis=1)
    rounded_linear = round_finite_bf16(wide)
    from_native_linear = linear.double().numpy()

    def different(a, b):
        return int((a.view(torch.int16) != b.view(torch.int16)).sum())

    return {
        "separate_output_vs_captured": different(separated, expected),
        "no_activation_vs_rounded_fp64_sum": different(linear, rounded_linear),
        "silu_from_rounded_native_sum_vs_captured": different(
            round_finite_bf16(from_native_linear / (1 + np.exp(-from_native_linear))), expected,
        ),
    }


def single_row_experiment(verifier_root, entry, parts, rank, pos, *, layer=0):
    _, verifier = load(verifier_root, "mtp", rank, pos, layer=layer)
    stock, stock_state = replay(entry, parts, "control", capture_state=True)
    candidate, candidate_state = replay(
        entry, parts, "control", single_row_r4d=True, capture_state=True,
    )
    logical_next = torch.cat((entry["history"][:, 1:], entry["current"][:, None]), dim=-1)
    return {
        "candidate_vs_verifier_different": int((candidate.view(torch.int16) != verifier.view(torch.int16)).sum()),
        "candidate_vs_stock_different": int((candidate.view(torch.int16) != stock.view(torch.int16)).sum()),
        "stock_state_equals_logical_next": digest(stock_state) == digest(logical_next),
        "candidate_state_equals_stock": digest(candidate_state) == digest(stock_state),
    }


def position15_replay(control_root, verifier_root, rank):
    from assess_qwen38_pos15_raw import assess
    from assess_qwen38_position15 import read

    outputs = {}
    for mode, root in (("control", control_root), ("mtp", verifier_root)):
        assess(mode, root)
        capture = root / "capture" / mode
        frame = next(
            frame for frame in read(capture / f"gdn0-rank{rank}.jsonl")
            if 15 in frame["positions"]
        )
        path = capture / f"conv-rank{rank}-pos15.pt"
        entry, expected = load_frame(path, frame, rank, 15, frame["positions"].index(15))
        parts = torch.load(path, map_location="cpu", weights_only=True)["qkv"]
        stock, state = replay(entry, parts, mode, capture_state=True)
        if digest(stock) != digest(expected):
            raise ValueError(f"native {mode} replay differs for rank {rank}")
        outputs[mode] = (entry, parts, stock, state)

    entry, parts, serial, state = outputs["control"]
    verifier_entry, _, verifier, _ = outputs["mtp"]
    for key in ("history", "current", "weight", "bias"):
        left, right = entry[key], verifier_entry[key]
        if (left is None) != (right is None) or (left is not None and digest(left) != digest(right)):
            raise ValueError(f"position-15 operand differs: {key}")
    candidate, candidate_state = replay(
        entry, parts, "control", single_row_r4d=True, capture_state=True,
    )
    expected_state = torch.cat((entry["history"][:, 1:], entry["current"][:, None]), dim=-1)
    return {
        "rank": rank,
        "position": 15,
        "native_replays_exact": True,
        "candidate_vs_verifier_different": int((candidate.view(torch.int16) != verifier.view(torch.int16)).sum()),
        "candidate_vs_serial_different": int((candidate.view(torch.int16) != serial.view(torch.int16)).sum()),
        "serial_state_exact": digest(state) == digest(expected_state),
        "candidate_state_exact": digest(candidate_state) == digest(expected_state),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--position", type=int, action="append",
                        help="Captured context position to replay, repeatable (default 14 and 26)")
    parser.add_argument("--layer", type=int, choices=CAPTURED_LAYERS, default=0)
    parser.add_argument("--verifier-root", type=Path)
    parser.add_argument("--serial-controls", action="store_true")
    parser.add_argument("--single-row-r4d", action="store_true")
    args = parser.parse_args()
    positions = args.position or (14, 26)
    if len(positions) != len(set(positions)) or any(pos < 0 for pos in positions):
        parser.error("captured positions must be nonnegative and unique")
    verifier_root = args.verifier_root or args.run_root
    output = []
    for rank in (0, 1):
        torch.cuda.set_device(rank)
        if torch.cuda.get_device_properties(rank).gcnArchName.split(":")[0] != "gfx1201":
            raise ValueError("native convolution replay requires gfx1201")
        for pos in positions:
            for mode, root in (("control", args.run_root), ("mtp", verifier_root)):
                entry, expected = load(root, mode, rank, pos, layer=args.layer)
                path = capture_path(root / "capture" / mode, args.layer, rank, pos)
                parts = torch.load(path, map_location="cpu", weights_only=True)["qkv"]
                actual = replay(entry, parts, mode)
                row = dict(rank=rank, position=pos, mode=mode,
                           cells=actual.numel(), exact=digest(actual) == digest(expected),
                           different_words=int((actual.view(torch.int16)
                                                != expected.view(torch.int16)).sum()))
                if args.serial_controls and mode == "control":
                    if not row["exact"]:
                        raise ValueError("cannot compare controls against an inexact native replay")
                    row["serial_controls"] = serial_controls(entry, parts, expected)
                if args.single_row_r4d and mode == "control":
                    if not row["exact"]:
                        raise ValueError("single-row experiment requires an exact serial replay")
                    row["single_row_r4d"] = single_row_experiment(
                        verifier_root, entry, parts, rank, pos, layer=args.layer,
                    )
                output.append(row)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
