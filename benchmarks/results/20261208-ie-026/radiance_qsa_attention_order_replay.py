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
_PASSIVE_COUNT = 0
_PASSIVE_ROWS = {2056: (2050, 2051, 2055), 2164: (2050, 2051, 2064, 2163)}
_DECODE_COUNT = 0
_DECODE_POSITIONS = {2056, 2057, 2164, 2165}


def sha(tensor):
    import torch

    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def resolve_pages(block_table, selected, page_size, pages):
    import torch

    if not selected or min(selected) < 0 or max(selected) // page_size >= block_table.numel():
        raise ValueError("reference token outside owner page table")
    logical = torch.tensor(sorted(selected), dtype=torch.long, device=block_table.device)
    physical = block_table.index_select(0, logical // page_size).long()
    if bool(((physical < 0) | (physical >= pages)).any()):
        raise ValueError("reference token maps to an invalid physical page")
    return physical, logical % page_size


def focal_attention_fp64(query, keys, values, block_table, selected):
    """Evaluate one GQA row in ascending logical order with FP64 CPU math."""
    import torch

    heads, dim = query.shape
    pages, page_size, kv_heads, _ = keys.shape
    if not selected or len(set(selected)) != len(selected) or heads % kv_heads:
        raise ValueError("invalid grouped-query reference geometry")
    if (2 * len(selected) * dim + heads * (dim + len(selected))) * 8 > 16 * 1024**2:
        raise ValueError("reference working tensors exceed focal scratch limit")
    physical, offset = resolve_pages(block_table, selected, page_size, pages)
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


def observe_sparse_inputs(q, k, v, indices, block_table, owners, stock, root):
    global _PASSIVE_COUNT
    import torch
    import torch.distributed as dist

    rows = q.shape[0]
    if torch.cuda.is_current_stream_capturing() or block_table.shape[0] != 1 or _PASSIVE_COUNT >= 12:
        raise ValueError("sparse witness requires bounded eager single-owner prefills")
    pages, page_size, heads, dim = k.shape
    record = {"rank": dist.get_rank(), "rows": rows, "positions": {},
              "selection": "canonical_ties" if (root / "qsa-tie-break-enabled").is_file() else "stock"}
    for position in _PASSIVE_ROWS[rows]:
        selected = [item for item in indices[position].tolist() if item >= 0]
        if (int(owners[position].item()) != 0 or len(set(selected)) != len(selected)
                or len(selected) * heads * dim * (k.element_size() + v.element_size()) > 16 * 1024**2):
            raise ValueError("sparse witness selection or scratch bound rejected")
        physical, offset = resolve_pages(block_table[0], selected, page_size, pages)
        record["positions"][str(position)] = {
            "q_sha256": sha(q[position]),
            "ordered_indices_sha256": sha(indices[position]),
            "membership_sha256": hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest(),
            "k_sha256": sha(k.view(torch.uint8)[physical, offset]),
            "v_sha256": sha(v.view(torch.uint8)[physical, offset]),
            "output_sha256": sha(stock[position]),
        }
    with (root / f"sparse-rank-{record['rank']}-step-{_PASSIVE_COUNT:03}.json").open("x") as out:
        json.dump(record, out, sort_keys=True)
        out.write("\n")
    _PASSIVE_COUNT += 1


def observe_decode_sparse(q, k, v, indices, table, owners, stock, slots, root):
    global _DECODE_COUNT
    import torch
    import torch.distributed as dist

    if q.shape[0] != 1 or table.shape[0] != 1 or slots is None or slots.numel() != 1:
        return
    pages, page_size, heads, dim = k.shape
    slot = int(slots.item())
    if slot < 0 or slot >= pages * page_size:
        return
    physical_page, offset = divmod(slot, page_size)
    logical_pages = (table[0] == physical_page).nonzero().flatten().tolist()
    if len(logical_pages) != 1:
        return
    position = logical_pages[0] * page_size + offset
    if position not in _DECODE_POSITIONS:
        return
    selected = [item for item in indices[0].tolist() if item >= 0]
    if (torch.cuda.is_current_stream_capturing() or int(owners[0].item()) != 0
            or not selected or max(selected) > position or len(selected) != len(set(selected))
            or len(selected) * heads * dim * (k.element_size() + v.element_size()) > 16 * 1024**2
            or _DECODE_COUNT >= 12):
        raise ValueError("invalid or oversized decode sparse witness")
    physical, offsets = resolve_pages(table[0], selected, page_size, pages)
    rank = dist.get_rank()
    record = {
        "rank": rank, "position": position, "q_sha256": sha(q[0]),
        "ordered_indices_sha256": sha(indices[0]),
        "membership_sha256": hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest(),
        "k_sha256": sha(k.view(torch.uint8)[physical, offsets]),
        "v_sha256": sha(v.view(torch.uint8)[physical, offsets]),
        "output_sha256": sha(stock[0]),
    }
    with (root / f"decode-sparse-rank-{rank}-step-{_DECODE_COUNT:03}.json").open("x") as out:
        json.dump(record, out, sort_keys=True)
    _DECODE_COUNT += 1


def replay(layer, operation, q, k, v, indices, block_table, owners, stock, slots=None):
    global _RAN
    path = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if (path and q.shape[0] == 1 and getattr(layer, "layer_name", None) == _LAYER
            and (Path(path) / "qsa-decode-sparse-enabled").is_file()):
        observe_decode_sparse(q, k, v, indices, block_table, owners, stock, slots, Path(path))
    if (path and q.shape[0] in _PASSIVE_ROWS and getattr(layer, "layer_name", None) == _LAYER
            and (Path(path) / "qsa-sparse-inputs-enabled").is_file()):
        observe_sparse_inputs(q, k, v, indices, block_table, owners, stock, Path(path))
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
