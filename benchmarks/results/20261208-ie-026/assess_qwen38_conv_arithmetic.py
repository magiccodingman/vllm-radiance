"""Compare authenticated convolution outputs with bounded CPU arithmetic models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


LAYER_NAMED_CAPTURES = (9, 10, 12, 13, 14, 16, 17)
CAPTURED_LAYERS = (0, 1, 2, 4, 5, 6, 8, *LAYER_NAMED_CAPTURES)


def digest(value):
    return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def round_finite_bf16(value):
    """Round finite values directly to BF16's grid, retaining signed zero."""
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("nonfinite CPU intermediate")
    _, exponent = np.frexp(value)
    quantum = np.ldexp(1.0, np.maximum(exponent - 8, -133))
    rounded = np.rint(value / quantum) * quantum
    rounded = np.where(np.abs(rounded) >= 2.0**128, np.copysign(np.inf, value), rounded)
    return torch.from_numpy(rounded.astype(np.float32)).to(torch.bfloat16)


def arithmetic(window, weight, bias):
    products = window * weight
    wide = bias + np.sum(products, axis=1)
    serial = bias.astype(np.float32)
    fused = serial.copy()
    for tap in range(weight.shape[1]):
        serial = serial + products[:, tap].astype(np.float32)
        fused = (fused.astype(np.float64) + products[:, tap]).astype(np.float32)
    reduced_products = round_finite_bf16(products).float().numpy()
    rounded_products = bias.astype(np.float32)
    for tap in range(weight.shape[1]):
        rounded_products = rounded_products + reduced_products[:, tap]
    denom_products = np.float32(1) + np.exp(-rounded_products)
    denom_serial = np.float32(1) + np.exp(-serial)
    denom_fused = np.float32(1) + np.exp(-fused)
    return {
        "bf16_products_fp32_division": round_finite_bf16(rounded_products / denom_products),
        "fp64_division": round_finite_bf16(wide / (1 + np.exp(-wide))),
        "fp32_steps_division": round_finite_bf16(serial / denom_serial),
        "fp32_steps_reciprocal": round_finite_bf16(serial * (np.float32(1) / denom_serial)),
        "one_round_per_tap_division": round_finite_bf16(fused / denom_fused),
    }


def capture_path(folder, layer, rank, position):
    prefix = f"conv-layer{layer}" if layer in LAYER_NAMED_CAPTURES else "conv"
    return folder / f"{prefix}-rank{rank}-pos{position}.pt"


def load(root, mode, rank, position, *, layer=0):
    folder = root / "capture" / mode
    frames = [json.loads(line) for line in (folder / f"gdn{layer}-rank{rank}.jsonl").read_text().splitlines()]
    hit, = [(frame, frame["positions"].index(position)) for frame in frames if position in frame["positions"]]
    frame, index = hit
    path = capture_path(folder, layer, rank, position)
    return load_frame(path, frame, rank, position, index)


def load_frame(path, frame, rank, position, index):
    if frame["positions"][index] != position or path.is_symlink():
        raise ValueError("private frame binding mismatch")
    if path.stat().st_size > 1024**2 or path.stat().st_mode & 0o077:
        raise ValueError("private convolution data outside the size or permission bound")
    sample = torch.load(path, map_location="cpu", weights_only=True)
    if sample["rank"] != rank or sample["position"] != position or frame["rank"] != rank:
        raise ValueError("private convolution data identity mismatch")
    e = sample["entry"]
    prior = [digest(e[key]) if e[key] is not None else None for key in ("history", "weight", "bias")]
    observed = frame["rows"]
    if prior != [plane[index] for plane in observed["convolution_operands"]]:
        raise ValueError("consumed convolution operands changed")
    if [digest(part) for part in sample["qkv"]] != [plane[index] for plane in observed["convolution_split"]]:
        raise ValueError("private convolution outputs changed")
    return e, torch.cat(sample["qkv"])


def compare(root, rank, position, *, layer=0):
    control, serial = load(root, "control", rank, position, layer=layer)
    verify, verifier = load(root, "mtp", rank, position, layer=layer)
    return compare_operands(control, serial, verify, verifier, rank, position)


def compare_operands(control, serial, verify, verifier, rank, position):
    for key in ("current", "history", "weight", "bias"):
        a, b = control[key], verify[key]
        if (a is None) != (b is None) or (a is not None and digest(a) != digest(b)):
            raise ValueError(f"CPU comparison requires identical consumed {key}")
    n = serial.numel()
    if not 0 < n <= 16384 or control["weight"].shape != (n, 4) or control["history"].shape != (n, 3):
        raise ValueError("unexpected bounded convolution descriptor")
    weight = control["weight"].double().numpy()
    window = torch.cat((control["history"], control["current"][:, None]), dim=1).double().numpy()
    bias = np.zeros(n) if control["bias"] is None else control["bias"].double().numpy()

    def different(a, b):
        return int((a.view(torch.int16) != b.view(torch.int16)).sum())

    return {
        "rank": rank,
        "position": position,
        "channels": n,
        "native_different_words": different(serial, verifier),
        "cpu_model_different_words": {
            name: {"serial": different(serial, output), "verifier": different(verifier, output)}
            for name, output in arithmetic(window, weight, bias).items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--position", type=int, action="append",
                        help="Captured context position to replay, repeatable (default 14 and 26)")
    parser.add_argument("--layer", type=int, choices=CAPTURED_LAYERS, default=0)
    args = parser.parse_args()
    positions = args.position or (14, 26)
    if len(positions) != len(set(positions)) or any(pos < 0 for pos in positions):
        parser.error("captured positions must be nonnegative and unique")
    print(json.dumps({"rows": [compare(args.run_root, rank, pos, layer=args.layer)
                               for rank in (0, 1) for pos in positions],
                      "scope": "CPU arithmetic models, not device SiLU instruction reproduction"}, indent=2))


if __name__ == "__main__":
    main()
