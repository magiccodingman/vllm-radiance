"""Observe attention under two retained orders of identical selected blocks."""

import hashlib
import json
import os
from pathlib import Path

_LAYER = "language_model.model.layers.3.self_attn.attn"
_ROWS = 2056
_RATIO = 4
_BLOCKS = 512
_RAN = False


def focal_attention_fp64(query, keys, values, block_table, selected):
    """Evaluate one GQA row in ascending logical order with FP64 CPU math."""
    import torch

    heads, dim = query.shape
    pages, page_size, kv_heads, _ = keys.shape
    if not selected or len(set(selected)) != len(selected) or heads % kv_heads:
        raise ValueError("invalid grouped-query reference geometry")
    if min(selected) < 0 or max(selected) // page_size >= block_table.numel():
        raise ValueError("reference token outside owner page table")
    if (2 * len(selected) * dim + heads * (dim + len(selected))) * 8 > 16 * 1024**2:
        raise ValueError("reference working tensors exceed focal scratch limit")
    logical = torch.tensor(sorted(selected), dtype=torch.long, device=block_table.device)
    physical = block_table.index_select(0, logical // page_size).long()
    if bool(((physical < 0) | (physical >= pages)).any()):
        raise ValueError("reference token maps to an invalid physical page")
    offset = logical % page_size
    groups = query.detach().to(device="cpu", dtype=torch.float64).reshape(kv_heads, -1, dim)
    outputs = []
    for head, group in enumerate(groups):
        # Index bytes for FP8, whose advanced indexing support varies by device.
        key = keys.view(torch.uint8)[physical, offset, head].contiguous().view(keys.dtype)
        value = values.view(torch.uint8)[physical, offset, head].contiguous().view(values.dtype)
        key = key.to(device="cpu", dtype=torch.float64)
        value = value.to(device="cpu", dtype=torch.float64)
        probabilities = torch.softmax((group @ key.T) * dim**-0.5, dim=-1)
        outputs.append(probabilities @ value)
    result = torch.cat(outputs)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("nonfinite focal attention reference")
    return result


def replay(layer, operation, q, k, v, indices, block_table, owners, stock):
    global _RAN
    path = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if (_RAN or not path or q.shape[0] != _ROWS or getattr(layer, "layer_name", None) != _LAYER
            or not (Path(path) / "qsa-order-replay-enabled").is_file()):
        return
    import torch
    import torch.distributed as dist

    if torch.cuda.is_current_stream_capturing() or block_table.shape[0] != 1:
        raise ValueError("QSA replay requires an isolated eager prefill")
    rank = dist.get_rank()
    root = Path(path)
    payload = (root / f"order-plan-{rank}.json").read_bytes()
    plan = json.loads(payload)
    a, b = plan["orders"]
    if a == b or not len(a) == len(b) == len(set(a)) == _BLOCKS or sorted(a) != sorted(b):
        raise ValueError("QSA replay requires different orders of the same set")
    if not all(type(x) is int and 0 <= x < _ROWS // _RATIO for x in a):
        raise ValueError("QSA replay block outside visible range")
    n = _BLOCKS * _RATIO
    live = indices[-1, :n].tolist()
    tail = indices[-1, n:].tolist()

    def expand(order):
        return [i * _RATIO + j for i in order for j in range(_RATIO)]

    expanded = [expand(a), expand(b)]
    if sorted(live) != sorted(expanded[0]) or any(i != -1 for i in tail):
        raise ValueError("current focal selection or tail differs from sealed witness")
    span_bytes = indices.numel() * indices.element_size() + stock.numel() * stock.element_size()
    if span_bytes > 32 * 1024**2:
        raise ValueError("QSA replay scratch exceeds its declared bound")
    variant = indices.clone()
    out = torch.empty_like(stock)
    snapshots = []
    for order in (expanded[0], expanded[1], expanded[0]):
        variant[-1, :n].copy_(torch.tensor(order, dtype=indices.dtype, device=indices.device))
        operation(q, k, v, variant, block_table, owners, out)
        snapshots.append(out[-1].detach().cpu().clone())
    first, second, repeated = snapshots

    def sha(tensor):
        return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    left_words = first.contiguous().view(torch.int16)
    right_words = second.contiguous().view(torch.int16)
    record = {
        "rank": rank, "rows": _ROWS, "selection_width": n, "scratch_span_bytes": span_bytes,
        "plan_sha256": hashlib.sha256(payload).hexdigest(), "q_row_sha256": sha(q[-1]),
        "stock_row_sha256": sha(stock[-1]), "first_sha256": sha(first), "second_sha256": sha(second),
        "repeated_sha256": sha(repeated), "different_output_words": int((left_words != right_words).sum().item()),
        "max_abs_delta": float((first.float() - second.float()).abs().max().item()),
        "first_order_repeats_exactly": sha(first) == sha(repeated),
    }
    if (root / "qsa-order-fp64-enabled").is_file():
        if int(owners[-1].item()) != 0:
            raise ValueError("FP64 reference requires focal ownership by the sole request")
        reference = focal_attention_fp64(q[-1], k, v, block_table[0], expanded[0])
        rounded = reference.to(dtype=stock.dtype).contiguous().view(torch.int16)
        record["fp64_reference_sha256"] = sha(reference)
        record["fp64_error"] = {
            label: {
                "max_abs": float((sample.double() - reference).abs().max()),
                "l2": float(torch.linalg.vector_norm(sample.double() - reference)),
                "different_rounded_words": int((sample.contiguous().view(torch.int16) != rounded).sum()),
            }
            for label, sample in (("first", first), ("second", second), ("stock", stock[-1].detach().cpu()))
        }
    with (root / f"order-replay-rank-{rank}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _RAN = True
