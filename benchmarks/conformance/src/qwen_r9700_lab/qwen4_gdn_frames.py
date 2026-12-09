"""Seal captured row-parallel Qwen4 GDN output projection operands."""

import argparse
import hashlib
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError, digest
from .operator_witness import Operand, write_operator_witness


def import_capture(capture, checkpoint, destination, *, rank, execution):
    import torch
    from safetensors import safe_open

    if rank not in (0, 1):
        raise DiagnosticError("this GDN witness uses the pinned TP2 layout")
    record = torch.load(capture, map_location="cpu", weights_only=True)
    x, observed = record["inputs"], record["before_reduce"]
    key = "model.language_model.layers.0.linear_attn.out_proj.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as fp:
        matrix = fp.get_slice(key)
        rows, columns = matrix.get_shape()
        if columns != 4096 or x.shape != (2048,) or observed.shape != (rows,):
            raise DiagnosticError("checkpoint GDN geometry differs from TP2 capture")
        weight = matrix[:, rank * 2048:(rank + 1) * 2048].contiguous()

    def operand(tensor):
        if tensor.dtype != torch.bfloat16:
            raise DiagnosticError("GDN projection requires captured BF16 operands")
        return Operand(tensor.contiguous().view(torch.uint8).numpy().tobytes(),
                       "bf16", tuple(tensor.shape), tuple(tensor.stride()))

    operands = {k: operand(v) for k, v in (("input", x), ("weight", weight), ("observed", observed))}
    return write_operator_witness(
        destination,
        contract=digest({"operator": "qwen4-gdn-out", "layer": 0, "tp": 2}),
        execution=execution,
        adapter=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_digest=hashlib.sha256(operands["input"].raw).hexdigest(),
        position=record["position"],
        rank=rank,
        boundary="gdn-out-before-tp-reduction",
        dispatch="installed-rocm-unquantized-gemm",
        operands=operands,
        max_bytes=64 * 1024 * 1024,
        provenance={
            "checkpoint": checkpoint.name,
            "checkpoint_tensor": key,
            "checkpoint_shard": index[key],
            "capture_sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
            "token_id": str(record["token"]),
            "observed_batch_rows": str(record["batch_rows"]),
            "observed_row": str(record["row"]),
            "coverage": "rank-local row only; peer rows unavailable",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "checkpoint", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--execution", required=True)
    args = parser.parse_args()
    result = import_capture(args.capture, args.checkpoint, args.destination,
                            rank=args.rank, execution=args.execution)
    print(result["sha256"])


if __name__ == "__main__":
    main()
