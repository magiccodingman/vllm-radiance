"""Bounded operator frames for isolated replay and reference injection."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .conformance_state import FrameWriter, load_arrays
from .diagnostic_contract import DiagnosticError, digest, integer


@dataclass(frozen=True)
class Operand:
    raw: bytes
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def write_operator_witness(
    root: Path, *, contract: str, execution: str, adapter: str,
    input_digest: str, position: int, rank: int, boundary: str,
    dispatch: str, operands: Mapping[str, Operand], max_bytes: int,
    provenance: Mapping[str, str],
):
    """Record contiguous logical values and original strides separately."""
    integer(max_bytes, minimum=1)
    integer(rank)
    if not operands or sum(len(item.raw) for item in operands.values()) > max_bytes:
        raise DiagnosticError("operator witness is empty or exceeds capture budget")
    if not boundary or not dispatch or not provenance:
        raise DiagnosticError("operator witness provenance is incomplete")
    for item in operands.values():
        if len(item.shape) != len(item.stride):
            raise DiagnosticError("operator stride rank differs from shape")
        for stride in item.stride:
            integer(stride)
    writer = FrameWriter(
        root, contract=contract, execution=execution, adapter=adapter,
        input_digest=input_digest, phase="operator", consumed=position,
        pending=None, expected=operands,
        logical={
            "rank": rank, "boundary": boundary, "dispatch": dispatch,
            "provenance": dict(provenance),
            "strides": {name: list(item.stride) for name, item in operands.items()},
        },
    )
    for name, item in operands.items():
        writer.add(name, item.raw, dtype=item.dtype, shape=item.shape)
    return writer.finish()


def load_replay_operands(root: Path, *, reference: Path | None = None, replace=()):
    """Replace named operands only after validating both frames and ABI."""
    manifest, arrays = load_arrays(root)
    if manifest["phase"] != "operator":
        raise DiagnosticError("replay requires an operator frame")
    if reference is None and not replace:
        return manifest, arrays, None
    if reference is None or not replace or len(set(replace)) != len(replace):
        raise DiagnosticError("reference injection requires unique operand names")
    other, reference_arrays = load_arrays(reference)
    keys = ("phase", "contract", "input_digest", "consumed")
    if any(manifest[key] != other[key] for key in keys):
        raise DiagnosticError("reference frame disagrees on the logical input")
    for key in ("rank", "boundary"):
        if manifest["logical"][key] != other["logical"][key]:
            raise DiagnosticError("reference frame disagrees on operator identity")
    for name in replace:
        if name not in arrays or name not in reference_arrays:
            raise DiagnosticError("missing injected operand")
        if (
            arrays[name].shape != reference_arrays[name].shape
            or manifest["components"][name]["dtype"] != other["components"][name]["dtype"]
        ):
            raise DiagnosticError("injected operand has a different shape or dtype")
        arrays[name] = reference_arrays[name]
    return manifest, arrays, digest(other)
