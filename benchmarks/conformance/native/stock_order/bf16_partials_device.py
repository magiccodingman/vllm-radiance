"""Bounded BF16-input, FP32-output partial product diagnostic."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial_products(rows, weights, output, row_count: tl.constexpr, channels: tl.constexpr,
                      stride_partition: tl.constexpr, stride_row: tl.constexpr,
                      stride_inner: tl.constexpr, partition_width: tl.constexpr,
                      tile_m: tl.constexpr, tile_n: tl.constexpr):
    partition = tl.program_id(0)
    m = tl.program_id(1) * tile_m + tl.arange(0, tile_m)
    n = tl.program_id(2) * tile_n + tl.arange(0, tile_n)
    value = tl.full((tile_m, tile_n), 0, tl.float32)
    for sub in tl.static_range(partition_width // 16):
        k = sub * 16 + tl.arange(0, 16)
        left = tl.load(rows + partition * stride_partition + m[:, None] * stride_row
                       + k[None, :] * stride_inner, m[:, None] < row_count, other=0)
        right = tl.load(weights + (partition * partition_width + k[:, None]) * channels + n[None, :],
                        n[None, :] < channels, other=0)
        value = tl.dot(left, right, value, out_dtype=tl.float32)
    offsets = (partition * row_count + m[:, None]) * channels + n[None, :]
    tl.store(output + offsets, value, (m[:, None] < row_count) & (n[None, :] < channels))


def partial_products(rows, weights, *, tile=(16, 32)):
    if (rows.ndim != 3 or weights.ndim != 3 or rows.shape[0] != weights.shape[0]
            or rows.shape[2] not in (16, 32, 64, 128) or weights.shape[1] != rows.shape[2]
            or not weights.is_contiguous() or not rows.is_cuda or weights.device != rows.device
            or rows.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16):
        raise ValueError("unsupported BF16 partial-product descriptor")
    blocks, count, _ = rows.shape
    channels = weights.shape[2]
    if not 0 < blocks * count * channels * 4 <= 32 * 1024**2:
        raise ValueError("BF16 partial output exceeds the diagnostic allocation bound")
    if tile not in ((16, 32), (32, 32), (32, 64)):
        raise ValueError("unsupported partial-product diagnostic tile")
    output = torch.empty((blocks, count, channels), device=rows.device, dtype=torch.float32)
    tile_m, tile_n = tile
    _partial_products[(blocks, triton.cdiv(count, tile_m), triton.cdiv(channels, tile_n))](
        rows, weights, output, count, channels, *rows.stride(), rows.shape[2], tile_m, tile_n,
        num_warps=4,
    )
    return output



@triton.jit
def _fused_center(rows, weights, output, row_count: tl.constexpr, channels: tl.constexpr,
                  blocks: tl.constexpr, stride_partition: tl.constexpr,
                  stride_row: tl.constexpr, stride_inner: tl.constexpr,
                  tile_m: tl.constexpr, tile_n: tl.constexpr):
    m = tl.program_id(0) * tile_m + tl.arange(0, tile_m)
    n = tl.program_id(1) * tile_n + tl.arange(0, tile_n)
    k = tl.arange(0, 16)
    center = tl.full((tile_m, tile_n), 0, tl.float64)
    for partition in range(blocks):
        left = tl.load(rows + partition * stride_partition + m[:, None] * stride_row
                       + k[None, :] * stride_inner, m[:, None] < row_count, other=0)
        right = tl.load(weights + (partition * 16 + k[:, None]) * channels + n[None, :],
                        n[None, :] < channels, other=0)
        partial = tl.dot(left, right, tl.full((tile_m, tile_n), 0, tl.float32), out_dtype=tl.float32)
        center += partial.to(tl.float64)
    tl.store(output + m[:, None] * channels + n[None, :], center,
             (m[:, None] < row_count) & (n[None, :] < channels))


def fused_partition_center(rows, weights, *, hc_up_wide=False, output_tile=32):
    """Keep width-16 partials and their FP64 center inside each output tile."""
    if (rows.ndim != 3 or weights.ndim != 3 or rows.shape[0] != weights.shape[0]
            or rows.shape[2] != 16 or weights.shape[1] != 16
            or not weights.is_contiguous() or not rows.is_cuda or weights.device != rows.device
            or rows.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16):
        raise ValueError("unsupported fused BF16 center descriptor")
    blocks, count, _ = rows.shape
    channels = weights.shape[2]
    wide_descriptor = hc_up_wide and blocks == 16 and channels == 8192
    if output_tile != 32 and not (output_tile in (64, 128) and wide_descriptor):
        raise ValueError("unsupported fused center output tile")
    output_limit = 64 * 8192 if wide_descriptor else 32 * 2048
    if not 0 < blocks <= 256 or not 0 < count * channels <= output_limit:
        raise ValueError("fused BF16 center exceeds its diagnostic bounds")
    output = torch.empty((count, channels), device=rows.device, dtype=torch.float64)
    tile_m, tile_n = 16, output_tile
    _fused_center[(triton.cdiv(count, tile_m), triton.cdiv(channels, tile_n))](
        rows, weights, output, count, channels, blocks, *rows.stride(),
        tile_m, tile_n, num_warps=4, enable_fp_fusion=False,
    )
    return output
