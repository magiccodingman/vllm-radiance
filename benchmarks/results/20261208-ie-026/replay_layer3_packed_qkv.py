"""Reconstruct and replay QSA's rank-local projection at observed batch sizes."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from replay_qsa3_qkv import checkpoint_qkv, digest


GEOMETRIES = (2164, 2292)


def load(root, rank, rows, weight):
    stem = root / f"layer3-qkv-rank{rank}-m{rows}"
    meta = json.loads(stem.with_suffix(".json").read_text())
    start = rows - 2164
    if ([meta[key] for key in ("rank", "rows", "focal_start")] != [rank, rows, start]
            or meta["weight_sha256"] != digest(weight)
            or meta["weight_strides"] != [2048, 1]):
        raise ValueError("checkpoint, layout or owner differs from live QKV")
    payload = []
    for name, shape in (("operand", (rows, 2048)), ("output", (64, 4608))):
        path = stem.with_name(f"{stem.name}-{name}.raw")
        info = path.stat()
        if (path.is_symlink() or info.st_mode & 0o077
                or info.st_size != shape[0] * shape[1] * 2):
            raise ValueError(f"unsafe or invalid {name} payload")
        data = path.read_bytes()
        if (meta[name]["shape"] != list(shape)
                or hashlib.sha256(data).hexdigest() != meta[name]["sha256"]):
            raise ValueError(f"invalid {name} receipt")
        payload.append(torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape))
    trace = root / f"qsa-family-layer3-rank-{rank}.jsonl"
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    for name, tensor in (("input", payload[0][start:start + 64]), ("raw-qkv", payload[1])):
        matching = [record for record in records if record["rows"] == rows and record["stage"] == name]
        if not matching or any(record["history"][0]["sha256"] != digest(tensor) for record in matching):
            raise ValueError(f"{name} payload differs from frozen stage history")
    return (*payload, start)


def replay(root, model, rank, native):
    weight = checkpoint_qkv(model, rank)
    panels = [load(root, rank, rows, weight) for rows in GEOMETRIES]
    left, right = (packed[start:start + 64].view(torch.uint16) for packed, _, start in panels)
    if not torch.equal(left, right):
        raise ValueError("focal operands differ")
    if native:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        torch.cuda.set_device(rank)
        gpu_weight = weight.cuda()
        for packed, output, start in panels:
            observed = rocm_unquantized_gemm_impl(packed.cuda(), gpu_weight, None)
            if digest(observed[start:start + 64].cpu()) != digest(output):
                raise ValueError("isolated stock QKV does not reproduce the frozen result")
    solo, mixed = (out.view(torch.uint16) for _, out, _ in panels)
    disputed = (solo != mixed).nonzero().tolist()
    if not 0 < len(disputed) <= 2048:
        raise ValueError("disputed coordinate count outside the exact replay bound")
    counts = {"solo": 0, "mixed": 0, "neither": 0}
    rhs = weight.view(torch.uint16)
    for row, col in disputed:
        expected = exact_dot_bf16(left[row].tolist(), rhs[col].tolist())
        choice = "solo" if int(solo[row, col]) == expected else (
            "mixed" if int(mixed[row, col]) == expected else "neither")
        counts[choice] += 1
    return dict(rank=rank, geometries=GEOMETRIES, focal_rows=64,
                weight_sha256=digest(weight), native_stock_replayed=native,
                disputed_words=len(disputed), exact_reference_agreement=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(replay(args.capture, args.checkpoint, args.rank, args.native), indent=2))
