"""Import trusted Qwen4 HC tensor captures as operator-only witnesses."""

import argparse
import hashlib
from pathlib import Path

from .diagnostic_contract import DiagnosticError, digest
from .operator_witness import Operand, write_operator_witness


def _payload(tensor):
    import torch
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_merged_down_capture(capture, weight, destination, *, rank, execution, max_bytes):
    import torch
    from .diagnostic_contract import integer

    record = torch.load(capture, map_location="cpu", weights_only=True)
    weights = torch.load(weight, map_location="cpu", weights_only=True)
    x, out = record["input"], record["observed"]
    for tensor in (x, out, weights):
        if tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
            raise DiagnosticError("merged HC-down requires BF16 matrices")
    if tuple(x.shape) != tuple(record["shape"]) or (
        x.shape[1] != weights.shape[1] or out.shape != (len(x), len(weights))
    ):
        raise DiagnosticError("merged HC-down geometry differs from the capture")
    row = integer(record["row"])
    layer = integer(record["layer"])
    token = integer(record["token"])
    if row >= len(x) or record["rank"] != rank or record["operation"] != "hc-down-merged":
        raise DiagnosticError("unexpected merged HC-down witness identity")
    return write_operator_witness(
        destination,
        contract=digest({"operator": "qwen4-hc-down-merged", "layer": layer, "schema": 1}),
        execution=execution,
        adapter=_file_hash(Path(__file__)),
        input_digest=hashlib.sha256(_payload(x[row])).hexdigest(),
        position=record["position"],
        rank=rank,
        boundary="hc-down-merged",
        dispatch="serving-merged-linear; kernel identification requires replay",
        operands={
            name: Operand(_payload(tensor), "bf16", tuple(tensor.shape), tuple(record[stride]))
            for name, tensor, stride in (
                ("input", x, "stride"), ("observed", out, "output_stride"),
                ("weight", weights, "weight_stride"),
            )
        },
        max_bytes=max_bytes,
        provenance={
            "capture_sha256": _file_hash(capture), "weight_sha256": _file_hash(weight),
            "target_span": f"{row}:{row + 1}", "token_id": str(token),
            "coverage": "rank-local operator; serving prefix parity must be established separately",
        },
    )


def import_capture(capture, weight, destination, *, rank, execution, max_bytes):
    import torch

    record = torch.load(capture, map_location="cpu", weights_only=True)
    if set(record) != {"lowrank", "gate", "spans"} or len(record["spans"]) != 1:
        raise DiagnosticError("expected one declared target span")
    inputs, outputs = record["lowrank"], record["gate"]
    weights = torch.load(weight, map_location="cpu", weights_only=True)
    for tensor in (inputs, outputs, weights):
        if tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
            raise DiagnosticError("historical operator requires BF16 matrices")
    start, end = record["spans"][0]
    if not 0 <= start < end <= len(inputs):
        raise DiagnosticError("target span falls outside the capture")
    if (len(inputs), weights.shape[0]) != outputs.shape or inputs.shape[1] != weights.shape[1]:
        raise DiagnosticError("incompatible input, output and weight geometry")

    return write_operator_witness(
        destination,
        contract=digest({"operator": "qwen4-hc-up", "schema": 1}),
        execution=execution,
        adapter=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_digest=hashlib.sha256(_payload(inputs[start:end])).hexdigest(),
        position=0,
        rank=rank,
        boundary="hc-up",
        dispatch="historical.rocm-unquantized-gemm",
        operands={
            name: Operand(_payload(tensor), "bf16", tuple(tensor.shape), tuple(tensor.stride()))
            for name, tensor in (("input", inputs), ("weight", weights), ("observed", outputs))
        },
        max_bytes=max_bytes,
        provenance={
            "capture_sha256": _file_hash(capture),
            "weight_sha256": _file_hash(weight),
            "target_span": f"{start}:{end}",
            "coverage": "operator-only; original token history and pre-copy strides unavailable",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "weight", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--merged-down", action="store_true")
    args = parser.parse_args()
    importer = import_merged_down_capture if args.merged_down else import_capture
    result = importer(args.capture, args.weight, args.destination,
                            rank=args.rank, execution=args.execution, max_bytes=args.max_bytes)
    print(result["sha256"])


if __name__ == "__main__":
    main()
