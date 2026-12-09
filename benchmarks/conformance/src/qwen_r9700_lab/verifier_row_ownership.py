"""Validate host-side query row ownership for a bounded verifier observation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QuerySpan:
    owner: str
    first_row: int
    end_row: int
    first_logit_row: int

    def contains(self, row: int) -> bool:
        return self.first_row <= row < self.end_row


def query_spans(owners, query_starts, logit_counts, actual_rows):
    """Build unpadded request spans in the worker's observed order.

    Logits use the suffix of each request's query span. A caller must
    supply counts from the observed runner branch, including its bonus
    token count. This does not infer an admitted draft from a scheduler
    proposal or authenticate the KV or recurrent state behind a row.
    """
    if len(owners) != len(logit_counts) or len(query_starts) != len(owners) + 1:
        raise ValueError("inconsistent request metadata lengths")
    if not owners or len(set(owners)) != len(owners) or any(not owner for owner in owners):
        raise ValueError("missing or duplicate request owner")
    if query_starts[0] != 0 or query_starts[-1] != actual_rows:
        raise ValueError("query boundaries must cover only real rows")
    spans = {}
    for owner, start, end, logits in zip(owners, query_starts, query_starts[1:], logit_counts):
        if not 0 <= start < end <= actual_rows or not 1 <= logits <= end - start:
            raise ValueError("invalid query or logit span")
        spans[owner] = QuerySpan(owner, start, end, end - logits)
    return spans


def require_logit_owner(spans, owner, row):
    """Reject wrong owner, a prompt-only row, padding or an unknown request."""
    span = spans.get(owner)
    if span is None or not span.contains(row) or row < span.first_logit_row:
        raise ValueError("row is not an owned logit row")
    return span
