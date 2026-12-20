@triton.jit
def _stable_membership(blocks, visible, scores, out, row_stride, count_stride,
                       score_stride, columns, TILE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 512)
    src = tl.load(blocks + row * row_stride + lane)
    dest = out + row * 512
    count = tl.load(visible + row * count_stride)
    malformed = (tl.min(src, axis=0) < 0) | (tl.max(src, axis=0) >= count)
    if (count <= 512) | (count > columns) | malformed:
        tl.store(dest + lane, src)
    else:
        # Native top-k supplies a valid set, including every score above
        # the cutoff. Only the equal-score members can be ambiguous.
        base = scores + row * score_stride
        values = tl.load(base + src)
        if tl.max((values != values).to(tl.int32), axis=0) != 0:
            tl.store(dest + lane, src)
            return
        cutoff = tl.min(values, axis=0)
        keep = values > cutoff
        prefix = tl.cumsum(keep.to(tl.int32), axis=0)
        tl.store(dest + prefix - 1, src, mask=keep)
        filled = tl.sum(keep.to(tl.int32), axis=0)
        # The largest native tied ID is an inclusive upper bound on
        # the last tie needed in ascending logical order.
        last = tl.max(tl.where(keep, -1, src), axis=0)
        start = 0
        while (start <= last) & (filled < 512):
            cols = start + tl.arange(0, TILE)
            valid = cols <= last
            equal = valid & (tl.load(base + cols, mask=valid, other=0.) == cutoff)
            index = filled + tl.cumsum(equal.to(tl.int32), axis=0) - 1
            tl.store(dest + index, cols, mask=equal & (index < 512))
            filled += tl.sum(equal.to(tl.int32), axis=0)
            start += TILE


def stable_membership(blocks, visible, scores):
    import torch

    if (blocks.ndim != 2 or blocks.shape[1] != 512 or blocks.stride(1) != 1
            or blocks.dtype != torch.int32 or blocks.stride(0) < 512
            or visible.shape != (len(blocks),) or visible.dtype not in (torch.int32, torch.int64)
            or scores.ndim != 2 or scores.shape[0] != len(blocks) or scores.stride(1) != 1
            or scores.dtype != torch.float32 or visible.device != blocks.device
            or scores.device != blocks.device):
        raise ValueError("Unexpected competitive QSA descriptor")
    result = torch.empty(blocks.shape, device=blocks.device, dtype=blocks.dtype)
    if len(blocks):
        _stable_membership[(len(blocks),)](
            blocks, visible, scores, result, blocks.stride(0), visible.stride(0),
            scores.stride(0), scores.shape[1], TILE=512, num_warps=4)
    return result
