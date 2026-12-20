"""Descriptor validation for the experimental gfx1201 BF16 backend."""

from dataclasses import dataclass
from enum import Enum


class Arithmetic(str, Enum):
    EXACT_TILED = "exact-two-limb-k128"
    EXACT_FUSED = "exact-fused-span63"
    DUAL = "approx-dual-contiguous-halves-n128"
    GROUP2 = "approx-neumaier-k128-n64"


class CertifiedArithmetic(str, Enum):
    STAGED = "exact-certified-nine-k128"
    SPARSE = "exact-certified-eight-corrected-k128"
    COMPACT = "exact-certified-adaptive-int32-k128"


class Schedule(str, Enum):
    ESTABLISHED = "established"
    HC_K128_ALIGNED = "hc-k128-aligned"


@dataclass(frozen=True)
class Descriptor:
    arithmetic: Arithmetic | CertifiedArithmetic
    n: int
    k: int
    fallback_capacity: int | None = None
    extend_fallback: bool = False

    def __post_init__(self):
        if not isinstance(self.arithmetic, (Arithmetic, CertifiedArithmetic)):
            raise ValueError("select an explicit arithmetic policy")
        if type(self.extend_fallback) is not bool:
            raise ValueError("expected a boolean extended fallback setting")
        if self.certified:
            if (type(self.n) is not int or type(self.k) is not int or self.k != 2048
                    or not 64 <= self.n <= 6144 or self.n % 64):
                raise ValueError("unsupported certified BF16 projection dimensions")
            if self.fallback_capacity is not None and (type(self.fallback_capacity) is not int
                                                       or self.fallback_capacity < 1):
                raise ValueError("invalid certified fallback capacity")
            return
        if self.fallback_capacity is not None or self.extend_fallback:
            raise ValueError("fallback settings require certified arithmetic")
        if self.k not in (2048, 4096, 8192) or self.n not in (128, 256, 512, 640, 2048):
            raise ValueError("unsupported BF16 projection dimensions")

    @property
    def certified(self):
        return isinstance(self.arithmetic, CertifiedArithmetic)

    def validate_schedule(self, schedule):
        if schedule is Schedule.ESTABLISHED:
            return
        if (schedule is not Schedule.HC_K128_ALIGNED or self.arithmetic is not Arithmetic.GROUP2
                or (self.n, self.k) != (256, 8192)):
            raise ValueError("schedule outside the qualified HC group-two descriptor")

    @property
    def rejection_word(self):
        if self.certified or self.arithmetic in (Arithmetic.EXACT_TILED, Arithmetic.EXACT_FUSED):
            return 0x7FC0
        return None

    def certified_capacity(self, rows):
        if not self.certified or type(rows) is not int or not 1 <= rows <= 1424:
            raise ValueError("M outside the certified experimental range 1–1424")
        cells = rows * self.n
        capacity = self.fallback_capacity if self.fallback_capacity is not None else min(
            cells, max(32, (cells + 15) // 16)
        )
        if capacity > cells:
            raise ValueError("invalid certified fallback capacity for geometry")
        return capacity

    def workspace_bytes(self, rows):
        if self.certified:
            capacity = self.certified_capacity(rows)
            row_metadata = 32 if self.arithmetic is CertifiedArithmetic.SPARSE else 24
            center = 8 * rows * self.n
            if self.arithmetic is CertifiedArithmetic.COMPACT:
                center = 4 * rows * self.n + ((rows + 31) // 32) * (self.n // 64)
            return (rows + self.n) * (3 * self.k + row_metadata) + center + 4 * capacity + 4
        if type(rows) is not int or not 1 <= rows <= 1418:
            raise ValueError("M outside the experimental range 1–1418")
        size = rows * self.n * (self.k // 128) * 20 if self.arithmetic is Arithmetic.EXACT_TILED else 0
        if size > 512 * 1024**2:
            raise ValueError("explicit workspace exceeds 512 MiB")
        return size
