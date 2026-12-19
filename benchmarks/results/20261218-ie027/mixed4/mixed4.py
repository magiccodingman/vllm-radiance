"""R14 + norm4. Keep verified four-row work distinct from a prefill tail."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_ENABLED = os.getenv("RADIANCE_MIXED4") == "1"
_rows = ContextVar("radiance_mixed4_rows", default=0)


def eligible(batch, mode):
    n = batch.num_tokens
    return (
        mode == "NONE" and batch.num_reqs == batch.num_reqs_after_padding == 2
        and n == batch.num_tokens_after_padding and n > 8
        and batch.num_draft_tokens == 3 and batch.has_prefill
        and list(batch.is_prefilling_np) == [False, True]
        and list(batch.query_start_loc_np) == [0, 4, n]
        and list(batch.cu_num_logits_np) == [0, 4, 5]
        and len(set(batch.req_ids)) == 2
    )


@contextmanager
def scope(batch, mode):
    token = _rows.set(batch.num_tokens if _ENABLED and eligible(batch, mode) else 0)
    try:
        yield
    finally:
        _rows.reset(token)


def active(n):
    return n > 8 and n == _rows.get()
