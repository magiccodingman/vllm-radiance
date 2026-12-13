"""Compare state producer and consumer evidence for one verifier row."""

from dataclasses import dataclass

from .verifier_row_ownership import require_logit_owner


@dataclass(frozen=True)
class StateLifetime:
    image: str
    checkpoint: str
    rank: int
    cache_group: int
    block: int
    generation: int

    def __post_init__(self):
        if not self.image or not self.checkpoint:
            raise ValueError("missing image or checkpoint identity")
        if min(self.rank, self.cache_group, self.block) < 0 or self.generation <= 0:
            raise ValueError("invalid state lifetime identity")


@dataclass(frozen=True)
class StateVersion:
    lifetime: StateLifetime
    kind: str
    history: str
    position: int
    accepted_offset: int
    arithmetic: str

    def __post_init__(self):
        if self.kind not in {"kv", "recurrent", "convolution"}:
            raise ValueError("unknown cache state kind")
        if not self.history or not self.arithmetic or min(self.position, self.accepted_offset) < 0:
            raise ValueError("incomplete state version")


@dataclass(frozen=True)
class StateObservation:
    """Fingerprint the state at a witnessed producer write or consumer read."""

    layer: int
    version: StateVersion
    tensors: dict


def require_state_lineage(spans, owner, row, produced, consumed, expected):
    """Confirm a trusted, witnessed state version and its intended consumer.

    The producer may be another request after an authenticated prefix hit.
    The caller must obtain generation, policy and kernel-use evidence
    independently. An allocator lookup or a host-only row receipt does
    not supply those fields.
    """
    require_logit_owner(spans, owner, row)
    if consumed != expected:
        raise ValueError("consumer does not match the expected state contract")
    if produced != consumed:
        raise ValueError("producer and consumer state versions differ")
    return consumed
