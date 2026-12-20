"""Select exact, evidence-backed contracts for offline numerical replay."""

from dataclasses import dataclass

from .diagnostic_contract import DiagnosticError, require_sha

POLICIES = frozenset({"stock-m1", "library-m1", "batch-invariant", "strided-library", "native-state"})


@dataclass(frozen=True)
class Geometry:
    architecture: str
    operator: str
    execution_sha256: str
    policy: str
    dtype: str
    tensor_parallel: int
    rows: int
    operand_shapes: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Qualification:
    geometry: Geometry
    native_dispatch: str
    receipt_sha256: str
    geometry_invariant: bool
    preserves_target: bool


class PolicyRegistry:
    def __init__(self, entries):
        self._entries = {}
        for entry in entries:
            key = entry.geometry
            require_sha(key.execution_sha256)
            require_sha(entry.receipt_sha256)
            if (key.policy not in POLICIES or not entry.native_dispatch
                    or not key.architecture or not key.operator or not key.dtype
                    or not key.operand_shapes
                    or any(type(n) is not int or n <= 0 for n in (
                        key.tensor_parallel, key.rows, *(n for shape in key.operand_shapes for n in shape)))
                    or any(not shape for shape in key.operand_shapes)):
                raise DiagnosticError("incomplete numerical policy contract")
            if key in self._entries:
                raise DiagnosticError("ambiguous numerical policy qualification")
            self._entries[key] = entry

    def require(self, geometry, observed_dispatch):
        """Require an exact qualified geometry and the observed native dispatch."""
        entry = self._entries.get(geometry)
        if (entry is None or observed_dispatch != entry.native_dispatch
                or entry.geometry_invariant is not True or entry.preserves_target is not True):
            raise DiagnosticError("numerical policy lacks matching dispatch and target-preserving evidence")
        return entry
