"""Diagnostic fused GPU recomputation for interval-selected BF16 dot products."""

import torch
import triton
import triton.language as tl


@triton.jit
def _direct_bf16(value):
    encoded = value.to(tl.uint64, bitcast=True)
    sign = (encoded >> 48) & 0x8000
    exponent = ((encoded >> 52) & 0x7FF).to(tl.int32)
    fraction = encoded & 0xFFFFFFFFFFFFF
    retained = (fraction >> 45).to(tl.int32)
    remainder = fraction & 0x1FFFFFFFFFFF
    up = (remainder > 0x100000000000) | ((remainder == 0x100000000000) & ((retained & 1) != 0))
    normal = ((exponent - 896) << 7) + retained + up.to(tl.int32)
    scaled = tl.minimum(tl.abs(value), 2.0**-126) * 2.0**133
    integer = tl.floor(scaled).to(tl.int32)
    tail = scaled - integer.to(tl.float64)
    sub = integer + ((tail > 0.5) | ((tail == 0.5) & ((integer & 1) != 0))).to(tl.int32)
    payload = tl.where(exponent >= 897, tl.minimum(normal, 0x7F80), sub)
    return (payload.to(tl.uint16) | sign.to(tl.uint16)).to(tl.bfloat16, bitcast=True)


@triton.jit
def _reround(rows, weight, uncertain, output, inner: tl.constexpr,
             channels: tl.constexpr, extent: tl.constexpr):
    pair = tl.program_id(0)
    row = tl.load(uncertain + 2 * pair)
    column = tl.load(uncertain + 2 * pair + 1)
    k = tl.arange(0, extent)
    left = tl.load(rows + row * inner + k, k < inner, other=0).to(tl.float64)
    right = tl.load(weight + column * inner + k, k < inner, other=0).to(tl.float64)
    rounded = tl.sum(left * right, axis=0)
    tl.store(output + row * channels + column, _direct_bf16(rounded))


def reround(rows, weight, uncertain, output):
    if (rows.ndim != 2 or weight.ndim != 2 or rows.shape[1] != weight.shape[1]
            or rows.shape[1] not in (2048, 4096)
            or output.shape != (rows.shape[0], weight.shape[0])
            or any(x.dtype != torch.bfloat16 or not x.is_contiguous()
                   for x in (rows, weight, output))
            or uncertain.ndim != 2 or uncertain.shape[1] != 2 or not uncertain.is_contiguous()
            or uncertain.dtype != torch.int64
            or not rows.is_cuda or any(x.device != rows.device for x in (weight, uncertain, output))):
        raise ValueError("unsupported fused selective BF16 descriptor")
    if len(uncertain):
        inner = rows.shape[1]
        _reround[(len(uncertain),)](
            rows, weight, uncertain, output, inner, weight.shape[0], inner,
            num_warps=4, enable_fp_fusion=False,
        )
    return output


def verify_midpoint(device):
    """Show that the device store distinguishes the two sides of a BF16 tie."""
    rows = torch.zeros((3, 2048), device=device, dtype=torch.bfloat16)
    rows[:, 0] = 1.0
    rows[:, 1] = 2.0**-8
    rows[0, 2] = -2.0**-30
    rows[2, 2] = 2.0**-30
    weight = torch.ones((1, 2048), device=device, dtype=torch.bfloat16)
    pairs = torch.tensor([[0, 0], [1, 0], [2, 0]], device=device, dtype=torch.int64)
    result = reround(rows, weight, pairs, torch.empty((3, 1), device=device, dtype=torch.bfloat16))
    bits = result.view(torch.int16).flatten().tolist()
    if bits != [0x3F80, 0x3F80, 0x3F81]:
        raise ValueError(f"device BF16 midpoint contract failed: {bits}")
    return bits


@triton.jit
def _adjacent(value, upward: tl.constexpr):
    bits = value.to(tl.uint64, bitcast=True)
    if upward:
        moved = tl.where(value > 0.0, bits + 1, bits - 1)
        moved = tl.where(value == 0.0, 1, moved)
    else:
        moved = tl.where(value > 0.0, bits - 1, bits + 1)
        moved = tl.where(value == 0.0, 0x8000000000000001, moved)
    return moved.to(tl.float64, bitcast=True)


@triton.jit
def _round_certified(center, result, size: tl.constexpr, block: tl.constexpr):
    indices = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(center + indices, indices < size, other=0)
    tl.store(result + indices, _direct_bf16(value), indices < size)


def round_certified(center):
    """Round a finite, independently checked FP64 center directly to BF16."""
    if not center.is_cuda or center.dtype != torch.float64 or not center.is_contiguous() or not center.numel():
        raise ValueError("invalid certified BF16 rounding input")
    result = torch.empty_like(center, dtype=torch.bfloat16)
    block = 256
    _round_certified[(triton.cdiv(center.numel(), block),)](
        center, result, center.numel(), block, num_warps=4, enable_fp_fusion=False,
    )
    return result


@triton.jit
def _round_interval(center, error, result, differing, size: tl.constexpr, block: tl.constexpr):
    indices = tl.program_id(0) * block + tl.arange(0, block)
    valid = indices < size
    estimate = tl.load(center + indices, valid, other=0)
    radius = tl.load(error + indices, valid, other=0)
    low = _direct_bf16(_adjacent(estimate - radius, False))
    high = _direct_bf16(_adjacent(estimate + radius, True))
    tl.store(result + indices, _direct_bf16(estimate), valid)
    tl.store(differing + indices, low.to(tl.uint16, bitcast=True) != high.to(tl.uint16, bitcast=True), valid)


def round_interval(center, error):
    """Classify safe and uncertain BF16 intervals without host scalar reads."""
    if (center.shape != error.shape or not center.is_cuda or center.device != error.device
            or any(x.dtype != torch.float64 or not x.is_contiguous() for x in (center, error))):
        raise ValueError("invalid fused BF16 interval layout")
    output = torch.empty_like(center, dtype=torch.bfloat16)
    differing = torch.empty_like(center, dtype=torch.bool)
    block = 256
    _round_interval[(triton.cdiv(center.numel(), block),)](
        center, error, output, differing, center.numel(), block, num_warps=4,
        enable_fp_fusion=False,
    )
    return output, differing


def verify_interval(device):
    """Check outward rounding and midpoint classification against the CPU implementation."""
    from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16

    midpoint = 1.0 + 2**-8
    center = torch.tensor([midpoint, midpoint - 2**-30, midpoint + 2**-30,
                           -midpoint, -0.0, 0.0, 2.0**-134], dtype=torch.float64)
    radius = torch.tensor([0.0, 2.0**-31, 2.0**-31, 0.0, 0.0, 0.0, 2.0**-150], dtype=torch.float64)
    low = torch.nextafter(center - radius, torch.full_like(center, -torch.inf))
    high = torch.nextafter(center + radius, torch.full_like(center, torch.inf))
    expected = round_fp64_to_bf16(center).view(torch.int16)
    uncertain = round_fp64_to_bf16(low).view(torch.int16) != round_fp64_to_bf16(high).view(torch.int16)
    actual, differing = round_interval(center.to(device), radius.to(device))
    if not torch.equal(actual.cpu().view(torch.int16), expected) or not torch.equal(differing.cpu(), uncertain):
        raise ValueError("fused BF16 interval differs from CPU outward-rounding oracle")
    return uncertain.tolist()


@triton.jit
def _reround_masked(rows, weight, differing, output, size: tl.constexpr,
                    inner: tl.constexpr, channels: tl.constexpr, items: tl.constexpr, extent: tl.constexpr):
    start = tl.program_id(0) * items
    k = tl.arange(0, extent)
    for offset in tl.static_range(items):
        logical = start + offset
        needs_work = tl.load(differing + logical, logical < size, other=False)
        if needs_work:
            row = logical // channels
            column = logical % channels
            left = tl.load(rows + row * inner + k, k < inner, other=0).to(tl.float64)
            right = tl.load(weight + column * inner + k, k < inner, other=0).to(tl.float64)
            reduced = tl.sum(left * right, axis=0)
            tl.store(output + logical, _direct_bf16(reduced))


def _validate_masked(rows, weight, differing, output, *, hc_up_wide=False):
    # K256 rank-local shared-down can handle a single full M256 panel.
    large_shard = (rows.ndim == 2 and weight.shape == (2048, 256)
                   and rows.shape[1] == 256 and len(rows) <= 256)
    hc_up_shard = (hc_up_wide and rows.ndim == 2 and weight.shape == (8192, 256)
                   and rows.shape[1] == 256 and len(rows) <= 64)
    output_limit = (256 if large_shard or hc_up_shard else 32) * 2048
    if (rows.ndim != 2 or weight.ndim != 2 or rows.shape[1] != weight.shape[1]
            or rows.shape[1] not in (256, 512, 2048, 3072, 4096)
            or output.shape != (rows.shape[0], weight.shape[0])
            or any(x.dtype != torch.bfloat16 or not x.is_contiguous()
                   for x in (rows, weight, output))
            or differing.shape != output.shape or not differing.is_contiguous()
            or differing.dtype != torch.bool or output.numel() > output_limit
            or not rows.is_cuda or any(x.device != rows.device for x in (weight, differing, output))):
        raise ValueError("unsupported static selective BF16 descriptor")


def reround_masked(rows, weight, differing, output, *, items=4):
    """Run a bounded static dispatch over output positions on the device."""
    _validate_masked(rows, weight, differing, output)
    if items not in (1, 2, 4, 8):
        raise ValueError("unsupported masked fallback items per program")
    _reround_masked[(triton.cdiv(output.numel(), items),)](
        rows, weight, differing, output, output.numel(), rows.shape[1], weight.shape[0],
        items, triton.next_power_of_2(rows.shape[1]), num_warps=4, enable_fp_fusion=False,
    )
    return output


@triton.jit
def _compact_mask(differing, indices, counts, size: tl.constexpr, group_size: tl.constexpr):
    group = tl.program_id(0)
    logical = group * group_size + tl.arange(0, group_size)
    needs_work = tl.load(differing + logical, logical < size, other=False)
    location = tl.cumsum(needs_work.to(tl.int32)) - 1
    tl.store(indices + group * group_size + tl.maximum(location, 0), logical, needs_work)
    tl.store(counts + group, tl.sum(needs_work.to(tl.int32), axis=0))


@triton.jit
def _reround_compact(rows, weight, indices, counts, output, inner: tl.constexpr,
                     channels: tl.constexpr, group_size: tl.constexpr,
                     shards: tl.constexpr, extent: tl.constexpr):
    group = tl.program_id(0) // shards
    shard = tl.program_id(0) % shards
    count = tl.load(counts + group)
    k = tl.arange(0, extent)
    for i in range(shard, count, shards):
        logical = tl.load(indices + group * group_size + i)
        row = logical // channels
        column = logical % channels
        left = tl.load(rows + row * inner + k, k < inner, other=0).to(tl.float64)
        right = tl.load(weight + column * inner + k, k < inner, other=0).to(tl.float64)
        reduced = tl.sum(left * right, axis=0)
        tl.store(output + logical, _direct_bf16(reduced))


def reround_compact(rows, weight, differing, output, *, hc_up_wide=False):
    """Dispatch compacted exact work without copying the count to the host."""
    _validate_masked(rows, weight, differing, output, hc_up_wide=hc_up_wide)
    group_size, shards = 128, 4
    groups = triton.cdiv(output.numel(), group_size)
    indices = torch.empty((groups, group_size), device=rows.device, dtype=torch.int32)
    counts = torch.empty(groups, device=rows.device, dtype=torch.int32)
    _compact_mask[(groups,)](differing, indices, counts, output.numel(), group_size, num_warps=4)
    _reround_compact[(groups * shards,)](
        rows, weight, indices, counts, output, rows.shape[1], weight.shape[0],
        group_size, shards, triton.next_power_of_2(rows.shape[1]), num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _sum_partitions(partial, center, outputs: tl.constexpr, blocks: tl.constexpr,
                    extent: tl.constexpr, tile: tl.constexpr):
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    partition = tl.arange(0, extent)
    offsets = partition[:, None] * outputs + col[None, :]
    values = tl.load(partial + offsets, (partition[:, None] < blocks) & (col[None, :] < outputs), other=0)
    summed = tl.sum(values.to(tl.float64), axis=0)
    tl.store(center + col, summed, col < outputs)


def sum_partitions(partial):
    """Convert and sum FP32 partials in one device pass."""
    if (partial.ndim != 3 or partial.dtype != torch.float32 or not partial.is_cuda
            or not partial.is_contiguous() or not 0 < partial.shape[0] <= 256
            or partial.numel() * partial.element_size() > 32 * 1024**2):
        raise ValueError("unsupported fused partition buffer")
    blocks, rows, channels = partial.shape
    output = torch.empty((rows, channels), dtype=torch.float64, device=partial.device)
    tile = 16
    _sum_partitions[(triton.cdiv(output.numel(), tile),)](
        partial, output, output.numel(), blocks, triton.next_power_of_2(blocks),
        tile, num_warps=4,
    )
    return output


@triton.jit
def _sum_partition_interval(partial, error, result, differing, outputs: tl.constexpr,
                            blocks: tl.constexpr, extent: tl.constexpr, tile: tl.constexpr):
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    partition = tl.arange(0, extent)
    valid = col < outputs
    values = tl.load(partial + partition[:, None] * outputs + col[None, :],
                     (partition[:, None] < blocks) & valid[None, :], other=0)
    center = tl.sum(values.to(tl.float64), axis=0)
    radius = tl.load(error + col, valid, other=0)
    low = _direct_bf16(_adjacent(center - radius, False))
    high = _direct_bf16(_adjacent(center + radius, True))
    tl.store(result + col, _direct_bf16(center), valid)
    tl.store(differing + col, low.to(tl.uint16, bitcast=True) != high.to(tl.uint16, bitcast=True), valid)


def sum_partition_interval(partial, error):
    """Reduce in the existing FP64 order and immediately classify the interval."""
    if (partial.ndim != 3 or partial.dtype != torch.float32 or not partial.is_cuda
            or not partial.is_contiguous() or not 0 < partial.shape[0] <= 256
            or partial.numel() * partial.element_size() > 32 * 1024**2
            or error.shape != partial.shape[1:] or error.dtype != torch.float64
            or error.device != partial.device or not error.is_contiguous()):
        raise ValueError("invalid fused partition interval layout")
    blocks, rows, channels = partial.shape
    result = torch.empty_like(error, dtype=torch.bfloat16)
    differing = torch.empty_like(error, dtype=torch.bool)
    tile = 16
    _sum_partition_interval[(triton.cdiv(rows * channels, tile),)](
        partial, error, result, differing, rows * channels, blocks,
        triton.next_power_of_2(blocks), tile, num_warps=4, enable_fp_fusion=False,
    )
    return result, differing


@triton.jit
def _scalar_projection(rows, weight, out, width: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, width)
    left = tl.load(rows + row * width + column).to(tl.float64)
    right = tl.load(weight + column).to(tl.float64)
    value = tl.sum(left * right, axis=0)
    tl.store(out + row, _direct_bf16(value))


def scalar_projection(rows, weight):
    """Bounded exact-reference candidate for one BF16 output column."""
    if (rows.ndim != 2 or rows.shape[1] != 2048 or not 1 <= len(rows) <= 256
            or weight.shape != (1, 2048)
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (rows, weight))
            or not rows.is_cuda or rows.device != weight.device):
        raise ValueError("unsupported scalar projection descriptor")
    output = torch.empty((len(rows), 1), dtype=rows.dtype, device=rows.device)
    _scalar_projection[(len(rows),)](rows, weight, output, rows.shape[1],
                                    num_warps=4, enable_fp_fusion=False)
    return output
