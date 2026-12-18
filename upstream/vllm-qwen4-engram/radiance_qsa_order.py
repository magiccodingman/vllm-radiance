"""Live AMD Qwen4 block ordering from IE-026 A11, without observer hooks.

Source: benchmarks/results/20261208-ie-026/radiance_qsa_canonical_order.py.
"""


import triton
import triton.language as tl


@triton.jit
def _sort_decode(blocks, visible, row_stride, count_stride):
    row = tl.program_id(0)
    # Read the live count on every replay, including padded graph rows.
    if tl.load(visible + row * count_stride) > 512:
        addresses = blocks + row * row_stride + tl.arange(0, 512)
        ids = tl.load(addresses)
        tl.store(addresses, tl.sort(ids))


def fused_decode(blocks, visible):
    import torch

    if (blocks.ndim != 2 or blocks.shape[1] != 512 or blocks.stride(1) != 1
            or blocks.stride(0) < 512 or blocks.dtype != torch.int32
            or visible.shape != (blocks.shape[0],) or visible.device != blocks.device
            or visible.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Unexpected AMD QSA decode descriptor")
    if blocks.shape[0]:
        _sort_decode[(blocks.shape[0],)](
            blocks, visible, blocks.stride(0), visible.stride(0), num_warps=1
        )


def ordered_competitive_blocks(blocks, visible):
    """Device-only traversal control for grouped rows and graph replay."""
    import torch

    if blocks.ndim != 2 or visible.shape != (blocks.shape[0],):
        raise ValueError("QSA traversal requires one visible count per selection row")
    ordered = torch.sort(blocks, dim=-1).values
    return torch.where(visible[:, None] > blocks.shape[1], ordered, blocks)


def canonical_competitive_prefill(blocks, visible, scores):
    """Use exact score ranking, then logical order, on competitive rows."""
    import torch

    if (blocks.ndim != 2 or visible.shape != (blocks.shape[0],)
            or scores.ndim != 2 or scores.shape[0] != blocks.shape[0]):
        raise ValueError("QSA prefill tensors have incompatible row geometry")
    if scores.shape[1] <= blocks.shape[1]:
        return blocks
    columns = torch.arange(scores.shape[1], device=scores.device)
    valid = columns[None, :] < visible[:, None]
    # Stable descending rank uses increasing block ID at a score tie.
    # Visible columns form a prefix, so they also win valid -inf ties.
    ranked = torch.argsort(scores.masked_fill(~valid, float("-inf")), dim=-1,
                           descending=True, stable=True)
    selected = torch.sort(ranked[:, :blocks.shape[1]], dim=-1).values.to(blocks.dtype)
    return torch.where(visible[:, None] > blocks.shape[1], selected, blocks)


def order_selection(blocks, visible, scores, has_prefill, token_topk, compress_ratio, *, fused=False):
    if (token_topk, compress_ratio) != (2048, 4):
        return
    if fused and not has_prefill:
        return fused_decode(blocks, visible)
    if has_prefill:
        ordered = canonical_competitive_prefill(blocks, visible, scores)
    else:
        ordered = ordered_competitive_blocks(blocks, visible)
    blocks.copy_(ordered)
