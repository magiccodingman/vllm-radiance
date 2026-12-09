"""CPU reconstruction of every output in the retained skinny projection row."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def checkpoint_tensor(model, key):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with (model / index[key]).open("rb") as f:
        span = int.from_bytes(f.read(8), "little")
        if not 0 < span <= 100_000_000:
            raise ValueError("invalid safetensors header")
        metadata = json.loads(f.read(span))[key]
        if metadata["dtype"] != "BF16" or metadata["shape"] != [256, 8192]:
            raise ValueError("checkpoint descriptor changed")
        start, end = metadata["data_offsets"]
        if end - start != 256 * 8192 * 2:
            raise ValueError("checkpoint tensor span changed")
        f.seek(8 + span + start)
        return f.read(end - start)


def bf16_decode(data):
    return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def bf16_round(x):
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite value needs separate rounding policy")
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype("<u2")


def schedule(a, weight):
    if a.shape != (8192,) or weight.shape != (256, 8192):
        raise ValueError("wrong witness geometry")
    acc = np.zeros((256, 32), dtype=np.float32)
    lanes = 8 * np.arange(32)
    # Float64 represents the two BF16 products and the FP32 running sum
    # accurately for this witness, before rounding each dot2 to FP32.
    products = weight.astype(np.float64) * a.astype(np.float64)
    for start in range(0, 8192, 256):
        for pair in range(0, 8, 2):
            k = start + lanes + pair
            acc = (acc.astype(np.float64) + products[:, k] + products[:, k + 1]).astype(np.float32)
    halves = acc.reshape(256, 2, 16)
    for shift in (8, 4, 2, 1):
        halves[:, :, shift:] = halves[:, :, shift:] + halves[:, :, :-shift]
    return halves[:, 0, 15] + halves[:, 1, 15]


def main(model, captures, scratch):
    key = "model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down.weight"
    raw_weight = checkpoint_tensor(model, key)
    weight = bf16_decode(raw_weight).reshape(256, 8192)
    out = {}
    for rank in range(2):
        stem = f"indices-solo-trace-rank{rank}"
        context = json.loads((captures / f"{stem}.json").read_text())
        replay = json.loads((captures / f"solo-trace-replay-rank{rank}.json").read_text())
        activation = (captures / f"{stem}-activation.bin").read_bytes()
        weight_sha = sha256(raw_weight).hexdigest()
        act_sha = sha256(activation).hexdigest()
        if weight_sha != replay["checkpoint"][key] or act_sha != replay["normalized_sha256"]:
            raise ValueError("input or checkpoint fingerprint mismatch")
        for index in context["indices"]:
            offset = index * 8192 * 2
            if sha256(raw_weight[offset:offset + 8192 * 2]).hexdigest() != context["operands"][f"weight-{index}"]:
                raise ValueError("checkpoint row custody mismatch")
        a = bf16_decode(activation)
        reconstructed = bf16_round(schedule(a, weight))
        values = bf16_decode(reconstructed.tobytes())[context["indices"]]
        expected = replay["native"]["sha256"]
        found = sha256(reconstructed.tobytes()).hexdigest()
        stable = bf16_round(np.sum(weight.astype(np.float64) * a.astype(np.float64), axis=1))
        (scratch / f"layer3-rank{rank}-cpu.bf16").write_bytes(reconstructed.tobytes())
        out[str(rank)] = {
            "site": "layer3-mlp", "activation_sha256": act_sha, "checkpoint_sha256": weight_sha,
            "reference_stock_sha256": expected, "cpu_sha256": found, "full_row_exact": expected == found,
            "reference_indices": context["indices"], "known_elements_exact": values.tolist() == context["solo"],
            "cpu_vs_fp64_differing_indices": np.flatnonzero(reconstructed != stable).tolist(),
            "fp64_sha256": sha256(stable.tobytes()).hexdigest(),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
