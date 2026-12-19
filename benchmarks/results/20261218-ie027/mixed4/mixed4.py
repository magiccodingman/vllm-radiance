"""R14 + norm4. Keep verified four-row work distinct from a prefill tail."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_ENABLED = os.getenv("RADIANCE_MIXED4") == "1"
_rows = ContextVar("radiance_mixed4_rows", default=(0, 0))


def eligible(batch, mode):
    n = batch.num_tokens
    width = batch.num_draft_tokens + 1
    return (
        mode == "NONE" and batch.num_reqs == batch.num_reqs_after_padding == 2
        and n == batch.num_tokens_after_padding and n > 8
        and width in (1, 4) and batch.has_prefill
        and list(batch.is_prefilling_np) == [False, True]
        and list(batch.query_start_loc_np) == [0, width, n]
        and list(batch.cu_num_logits_np) == [0, width, width + 1]
        and len(set(batch.req_ids)) == 2
    )


@contextmanager
def scope(batch, mode):
    pair = (0, 0)
    if _ENABLED and eligible(batch, mode):
        pair = (batch.num_tokens, batch.num_draft_tokens + 1)
    token = _rows.set(pair)
    try:
        yield
    finally:
        _rows.reset(token)


def active(n):
    total, width = _rows.get()
    return width if n > 8 and n == total else 0
