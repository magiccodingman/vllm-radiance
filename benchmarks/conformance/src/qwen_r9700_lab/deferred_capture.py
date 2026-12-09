"""A bounded device arena that does not inspect tensor values until drained."""

import hashlib
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError


class DeferredCapture:
    def __init__(self, device, byte_budget=2 * 1024**2):
        import torch

        if not 0 < byte_budget <= 2 * 1024**2:
            raise DiagnosticError("invalid bounded device capture budget")
        self.arena = torch.empty(byte_budget, device=device, dtype=torch.uint8)
        self.entries = []
        self.offset = 0
        self.request = None
        self.flushed = False

    def record(self, request, stage, tensor, **metadata):
        import torch

        if self.flushed or (self.request is not None and self.request != request):
            raise DiagnosticError("deferred capture is bound to one request")
        if tensor.device != self.arena.device or not tensor.is_contiguous():
            raise DiagnosticError("unsupported native capture device or stride")
        count = tensor.numel() * tensor.element_size()
        if self.offset + count > self.arena.numel() or len(self.entries) >= 64:
            raise DiagnosticError("deferred snapshot would exceed its budget")
        if any(entry["stage"] == stage for entry in self.entries):
            raise DiagnosticError("duplicate deferred capture stage")
        self.request = request
        snapshot = tensor.detach()
        # A length-one native cache-slot view can be logically contiguous
        # while retaining the stride of the underlying allocator table.
        if snapshot.ndim and snapshot.stride(-1) != 1:
            snapshot = snapshot.clone(memory_format=torch.contiguous_format)
        self.arena[self.offset:self.offset + count].copy_(snapshot.view(torch.uint8).flatten())
        self.entries.append({"stage": stage, "shape": list(tensor.shape), "bytes": count, **metadata})
        self.offset += count

    def flush(self, output: Path):
        if self.flushed or not self.entries:
            raise DiagnosticError("no pending deferred snapshots")
        data = self.arena[:self.offset].cpu().numpy().tobytes()
        offset = 0
        with output.open("x") as stream:
            for entry in self.entries:
                finish = offset + entry["bytes"]
                raw = data[offset:finish]
                row = {**entry, "request": self.request, "sha256": hashlib.sha256(raw).hexdigest()}
                if entry["stage"] == "logical-position":
                    row["observed_position"] = int.from_bytes(raw, "little", signed=True)
                print(json.dumps(row), file=stream)
                offset = finish
        self.flushed = True


class FrozenProjectionOperands:
    """Freeze two full peer matrices and retain immutable loaded shard views."""

    ROLES = ("qkv", "output")
    MAX_ROWS = 2834
    COLUMNS = 2048
    INPUT_CAP_BYTES = 32 * 1024**2
    FILE_CAP_BYTES = 64 * 1024**2

    def __init__(self, device):
        import torch

        columns = self.COLUMNS
        if len(self.ROLES) * self.MAX_ROWS * columns * 2 > self.INPUT_CAP_BYTES:
            raise DiagnosticError("frozen peer arena exceeds the bounded allocation")
        self.values = torch.empty(
            (len(self.ROLES), self.MAX_ROWS, columns), device=device, dtype=torch.bfloat16
        )
        self.entries = {}

    def record(self, role, request, row, inputs, linear):
        import torch

        if (role not in self.ROLES or role in self.entries
                or inputs.ndim != 2 or not inputs.is_contiguous()
                or inputs.dtype != torch.bfloat16 or inputs.shape[1] != self.COLUMNS
                or inputs.device != self.values.device
                or not 0 <= row < len(inputs) <= self.MAX_ROWS
                or linear.bias is not None or linear.weight.dtype != torch.bfloat16
                or not linear.weight.is_contiguous() or linear.weight.shape[1] != self.COLUMNS
                or type(linear.quant_method).__name__ != "UnquantizedLinearMethod"):
            raise DiagnosticError("projection witness does not match the frozen shape and dispatch contract")
        self.values[self.ROLES.index(role), :len(inputs)].copy_(inputs.detach())
        self.entries[role] = (request, row, len(inputs), linear.weight.detach())

    def flush(self, output):
        import torch

        if set(self.entries) != set(self.ROLES):
            raise DiagnosticError("incomplete frozen projection operands")
        total = sum((rows * self.COLUMNS + weight.numel()) * self.values.element_size()
                    for _, _, rows, weight in self.entries.values())
        if total > self.FILE_CAP_BYTES:
            raise DiagnosticError("frozen projection output exceeds budget")
        data = {role: {"request": request, "row": row,
                       "input": self.values[self.ROLES.index(role), :rows].cpu(),
                       "weight": weight.cpu()}
                for role, (request, row, rows, weight) in self.entries.items()}
        with output.open("xb") as stream:
            torch.save(data, stream)
