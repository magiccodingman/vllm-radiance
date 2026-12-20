"""Experimental gfx1201 HC-up diagnostic. The native research kernels must be installed separately."""


def prepare(weight, *, rows, workspace_bytes, backend, tile_rows=None):
    import torch
    import triton

    if backend != "experimental-mhm-staged":
        raise ValueError("explicit experimental backend selection required")
    if (
        type(rows) is not int
        or not 1 <= rows <= 2292
        or weight.shape != (8192, 256)
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
        != "gfx1201"
    ):
        raise ValueError("unexpected HC-up descriptor, storage, or architecture")
    if tile_rows is not None and (
        type(tile_rows) is not int or not 1 <= tile_rows <= rows
    ):
        raise ValueError("invalid tile_rows")
    if type(workspace_bytes) is not int or workspace_bytes < 1:
        raise ValueError("workspace_bytes must be a positive integer")
    # Packed weight including six int32 metadata words per output channel,
    # one repair counter, and per-row input, digits, metadata, center and IDs.
    fixed = 8192 * (3 * 256 + 24) + 4
    per_row = 256 * 5 + 24 + 8192 * (8 + 4 + 2)
    block = min(tile_rows or rows, (workspace_bytes - fixed) // per_row)
    if block < 1:
        raise ValueError("workspace too small for one complete output row")
    from bf16_certified_digit_pipeline import (
        pack_alloc,
        run_pack,
        eval_certificate,
        sparse_exact,
    )
    from bf16_digit_center import gpu_dot

    w_digits, w_meta = pack_alloc(8192, 256, weight.device)
    run_pack(weight, w_digits, w_meta)
    x_digits, x_meta = pack_alloc(block, 256, weight.device)

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=weight.device)

    x_stage = empty((block, 256), torch.bfloat16)
    y_stage = empty((block, 8192), torch.bfloat16)
    center = empty((block, 8192), torch.int64)
    cells = block * 8192
    ids = empty(cells, torch.int32)
    count = empty((), torch.int32)

    def run(x, out):
        if (
            x.shape != (rows, 256)
            or out.shape != (rows, 8192)
            or any(
                t.device != weight.device
                or t.dtype != torch.bfloat16
                or not t.is_contiguous()
                for t in (x, out)
            )
            or len({t.untyped_storage().data_ptr() for t in (x, out, weight)}) != 3
        ):
            raise ValueError("unexpected operands or aliased storage")
        for start in range(0, rows, block):
            size = min(block, rows - start)
            x_stage[:size].copy_(x[start : start + size])
            if size < block:
                x_stage[size:].zero_()
            count.zero_()
            run_pack(x_stage, x_digits, x_meta)
            gpu_dot(x_digits, w_digits, center, (32, 64), block_k=128)
            eval_certificate[(triton.cdiv(cells, 128),)](
                center,
                x_meta,
                w_meta,
                y_stage.view(torch.int16),
                ids,
                count,
                8192,
                cells,
                cells,
                128,
                0,
                num_warps=4,
            )
            sparse_exact[(min(4096, cells),)](
                x_stage.view(torch.int16),
                weight.view(torch.int16),
                y_stage.view(torch.int16),
                ids,
                count,
                8192,
                256,
                cells,
                True,
                True,
                num_warps=4,
            )
            out[start : start + size].copy_(y_stage[:size])
        return out

    run.tile_rows = block
    run.workspace_bytes = fixed + block * per_row
    return run
