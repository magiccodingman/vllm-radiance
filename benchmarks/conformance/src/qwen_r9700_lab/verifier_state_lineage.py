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


@dataclass(frozen=True)
class GDNVerifierEntry:
    convolution_slot: int
    convolution_token_start: int
    convolution_token_stop: int
    recurrent_slot: int


def gdn_verifier_entry(state_indices, accepted_tokens, *, slots, kernel_width, history_tokens):
    """Resolve the stock speculative GDN kernel's two entry-state reads.

    The convolution reads the first state slot at accepted_tokens - 1.
    The recurrent kernel reads that column of the state index row instead.
    A caller must independently bind the metadata row to the live owner.
    """
    if not 1 <= accepted_tokens <= len(state_indices) or kernel_width < 2:
        raise ValueError("invalid speculative GDN history geometry")
    offset = accepted_tokens - 1
    stop = offset + kernel_width - 1
    if stop > history_tokens:
        raise ValueError("convolution read would exceed the stored history")
    convolution_slot = state_indices[0]
    recurrent_slot = state_indices[offset]
    if not (0 < convolution_slot < slots and 0 < recurrent_slot < slots):
        raise ValueError("speculative GDN source state is null or out of bounds")
    return GDNVerifierEntry(convolution_slot, offset, stop, recurrent_slot)
