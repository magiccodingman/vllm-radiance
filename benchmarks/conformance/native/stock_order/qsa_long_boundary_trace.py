"""Retain two scheduler-bound hidden rows across eager and captured prefill."""
from hashlib import sha256
import json
import os

from qsa_prefill_owner_audit import FIRST, MARKER, ROOT, SPAN
from qwen_r9700_lab.projection_ownership import sealed_prefill_bounds


# Physical last rows of the two authenticated requests, in scheduler order.
LAST_ROWS = {2846: (1421, 2845), 2853: (1423, 2852)}
BOUNDARIES = ("embedding", *(f"layer{layer}-{stage}" for layer in range(4)
                             for stage in ("post-ple", "attention-input", "attention-output",
                                           "mlp-input", "mlp-output")), "final-carry")
QSA_BOUNDARIES = ("qsa-main-qkv", "qsa-index-raw-q", "qsa-index-raw-k",
                  "qsa-index-prepared-q", "qsa-main-slots", "qsa-token-to-req",
                  "qsa-selected", "qsa-main-query", "qsa-sparse-output", "qsa-projection-input")
PROPAGATION_LAYERS = (*range(11, 20), 23, 27, 31, 35, 39)
PROPAGATION_TAPS = tuple(f"layer{layer}-{stage}" for layer in PROPAGATION_LAYERS
                        for stage in ("post-ple", "attention-input", "attention-output",
                                      "mlp-input", "mlp-output"))
SPAN_TAPS = ("qsa-sparse-output", "qsa-output")
PROPAGATION = os.getenv("RADIANCE_QSA_SPAN_PROPAGATION") == "1"
_BUFFERS = {}
_SPANS = {}


def begin(batch, mode):
    if (batch.num_tokens not in LAST_ROWS or batch.num_tokens != batch.num_tokens_after_padding
            or not MARKER.is_file()):
        return None
    plan = json.loads(MARKER.read_text())
    positions, starts = batch.positions.tolist(), batch.query_start_loc.tolist()
    size = batch.num_tokens
    owner = sealed_prefill_bounds(batch.req_ids, positions, starts, plan,
                                  first=FIRST, span=SPAN, packed_sizes=LAST_ROWS)
    if owner is None:
        return None
    if len(batch.req_ids) != 2 or tuple(end - 1 for end in starts[1:3]) != LAST_ROWS[size]:
        raise ValueError("long prefill taps do not land on the two real request tails")
    for buffer, hits in _BUFFERS.get(size, {}).values():
        buffer.zero_()
        hits.zero_()
    for buffer, hits in _SPANS.get(size, {}).values():
        buffer.zero_()
        hits.zero_()
    logical = ("timestamp", "key") if owner[1] == 0 else ("key", "timestamp")
    return dict(owner=next(iter(plan)), mode=mode.name, size=size, logical=logical,
                positions=[positions[row] for row in LAST_ROWS[size]])


def tap(site, value):
    size = value.shape[0]
    if size not in LAST_ROWS:
        return
    if PROPAGATION and site in SPAN_TAPS:
        span_tap(site, value)
        if site == "qsa-output":
            return
    if (site not in (*BOUNDARIES, *QSA_BOUNDARIES, *PROPAGATION_TAPS) or value.ndim < 1
            or value.numel() // size > 32768):
        raise ValueError("unexpected long-prefill boundary descriptor")
    stages = _BUFFERS.setdefault(size, {})
    if site not in stages:
        stages[site] = (value.new_empty((2, *value.shape[1:])), value.new_zeros((), dtype=__import__("torch").int32))
    buffer, hits = stages[site]
    for output, input_row in enumerate(LAST_ROWS[size]):
        buffer[output].copy_(value[input_row])
    hits.add_(1)


def finish(scope):
    if scope is None:
        return
    import torch

    stages = _BUFFERS.get(scope["size"], {})
    expected = (*BOUNDARIES, *PROPAGATION_TAPS) if PROPAGATION else BOUNDARIES
    if not set(expected).issubset(stages):
        raise ValueError(f"long-prefill trace did not reach all sites: {sorted(stages)}")
    evidence = {}
    for site in (*expected, *QSA_BOUNDARIES):
        if site not in stages:
            continue
        values, hits = stages[site]
        count = hits.item()
        if site in QSA_BOUNDARIES and count == 0:
            continue
        if count != 1:
            raise ValueError(f"long-prefill boundary did not run exactly once: {site}")
        host = values.detach().cpu()
        evidence[site] = {
            case: dict(sha256=sha256(row.reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                       nonfinite=int((~row.float().isfinite()).sum()))
            for case, row in zip(scope["logical"], host, strict=True)
        }
    rank = torch.distributed.get_rank()
    if PROPAGATION:
        save_spans(scope, rank)
    with (ROOT / f"qsa-long-hidden-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(scope, boundaries=evidence)), file=out)


def span_tap(site, value):
    import torch

    size = value.shape[0]
    stages = _SPANS.setdefault(size, {})
    if site not in stages:
        allocated = sum(buffer.numel() * buffer.element_size()
                        for group in _SPANS.values() for buffer, _ in group.values())
        if allocated + value.numel() * value.element_size() > 128 * 1024**2:
            raise ValueError("packed QSA output witness exceeds its device allocation bound")
        stages[site] = (torch.empty_like(value), value.new_zeros((), dtype=torch.int32))
    buffer, hits = stages[site]
    if buffer.shape != value.shape or buffer.dtype != value.dtype:
        raise ValueError("packed QSA replay output changed its descriptor")
    buffer.copy_(value)
    hits.add_(1)


def save_spans(scope, rank):
    import torch

    spans = _SPANS.get(scope["size"], {})
    if set(spans) != set(SPAN_TAPS):
        raise ValueError("packed QSA output witness is incomplete")
    split = LAST_ROWS[scope["size"]][0] + 1
    receipts = {}
    for site in SPAN_TAPS:
        values, hits = spans[site]
        if hits.item() != 1:
            raise ValueError("packed QSA output did not execute exactly once")
        host = values.detach().contiguous().view(torch.uint8).cpu().numpy()
        by_row = [sha256(row.tobytes()).hexdigest() for row in host]
        receipts[site] = dict(zip(scope["logical"], (by_row[:split], by_row[split:]), strict=True))
    with (ROOT / f"qsa-long-span-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(scope, spans=receipts)), file=out)
