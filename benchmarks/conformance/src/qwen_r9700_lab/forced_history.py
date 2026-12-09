"""Resolve native sampler rows against an explicit canonical request history."""

from dataclasses import dataclass
from collections.abc import Iterable

from .diagnostic_contract import DiagnosticError, digest, integer


@dataclass(frozen=True)
class ForcedHistory:
    prefix: tuple[int, ...]
    suffix: tuple[int, ...]

    def __post_init__(self):
        if not self.prefix or not self.suffix:
            raise DiagnosticError("forced history needs a nonempty prefix and suffix")
        for token in (*self.prefix, *self.suffix):
            integer(token)

    @property
    def sha256(self):
        return digest({"prefix": self.prefix, "forced_suffix": self.suffix})

    def decision(self, position: int, consumed: int, vocabulary_size: int) -> int:
        """The model consumes at position p and predicts the token at p+1."""
        integer(position)
        integer(consumed)
        integer(vocabulary_size, minimum=1)
        history = self.prefix + self.suffix
        if not len(self.prefix) - 1 <= position < len(history) - 1:
            raise DiagnosticError("sampler row falls outside the forced decision window")
        if history[position] != consumed:
            raise DiagnosticError("native sampler consumed a different history token")
        forced = history[position + 1]
        if forced >= vocabulary_size:
            raise DiagnosticError("forced token is outside the model vocabulary")
        return forced

    def decisions(self, positions: Iterable[int], consumed_ids: Iterable[int], vocabulary_size: int):
        try:
            aligned = list(zip(positions, consumed_ids, strict=True))
        except ValueError as exc:
            raise DiagnosticError("sampler row positions and token IDs differ in length") from exc
        actual = [position for position, _ in aligned]
        if not actual or actual != list(range(actual[0], actual[0] + len(actual))):
            raise DiagnosticError("sampler rows must be nonempty, unique and contiguous")
        return [self.decision(position, consumed, vocabulary_size) for position, consumed in aligned]


def force_sampler_logits(logits, positions, consumed_ids, spans, histories):
    """Apply forced next-token decisions to explicit native request slices.

    Resolve all rows before mutating logits. Callers must capture raw logits
    first and ensure the runtime's draft input follows the same history.
    """
    decisions = []
    previous_end = 0
    seen = set()
    for request, start, end in spans:
        if request in seen or not previous_end <= start < end <= len(logits):
            raise DiagnosticError("overlapping, duplicate or invalid sampler ownership")
        seen.add(request)
        previous_end = end
        history = histories.get(request)
        if history is None:
            continue
        forced = history.decisions(positions[start:end], consumed_ids[start:end], logits.shape[-1])
        decisions.append((start, end, forced))
    if histories.keys() - seen:
        raise DiagnosticError("forced request does not own sampler rows")
    for start, end, forced in decisions:
        import torch

        target = torch.as_tensor(forced, dtype=torch.long, device=logits.device).unsqueeze(1)
        logits[start:end].fill_(float("-inf")).scatter_(1, target, 0.0)
    return sum(end - start for start, end, _ in decisions)


def forced_draft_row(
    history: ForcedHistory,
    first_position: int,
    consumed: int,
    committed: Iterable[int],
    width: int,
    vocabulary_size: int,
) -> list[int]:
    """Build next verifier inputs from the confirmed native sampler commit."""
    integer(width)
    tokens = tuple(committed)
    if not tokens:
        return [-1] * width
    history.decision(first_position, consumed, vocabulary_size)
    canonical = history.prefix + history.suffix
    start = first_position + 1
    end = start + len(tokens)
    if canonical[start:end] != tokens:
        raise DiagnosticError("native sampler did not commit the forced token prefix")
    draft = list(canonical[end:end + width])
    if any(token >= vocabulary_size for token in draft):
        raise DiagnosticError("forced draft is outside the model vocabulary")
    return draft + [-1] * (width - len(draft))
