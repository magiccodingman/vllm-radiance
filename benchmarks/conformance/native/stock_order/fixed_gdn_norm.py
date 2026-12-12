"""Fixed row tiling for explicitly selected GDN norm descriptors."""


def supports_fixed_norm(norm, core, gate, *, qwen38_probe=False):
    import torch

    heads, activation = (24, "silu") if qwen38_probe else (16, "sigmoid")
    return (
        core.ndim == 3 and tuple(core.shape[1:]) == (heads, 128) and gate.shape == core.shape
        and (not qwen38_probe or core.shape[0] in (1, 4))
        and core.dtype == gate.dtype == norm.weight.dtype == torch.bfloat16
        and core.stride(-1) == gate.stride(-1) == 1
        and norm.group_size is None and norm.weight.shape == (128,)
        and norm.weight.is_contiguous() and norm.bias is None and norm.norm_before_gate
        and norm.activation == activation
    )


def replay_fixed_norm_tile(norm, core, gate, *, rows_per_block, qwen38_probe=False):
    """Use the installed FLA kernel with the one-token row tiling."""
    import torch
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd_kernel

    if (not supports_fixed_norm(norm, core, gate, qwen38_probe=qwen38_probe)
            or rows_per_block not in (1, 2, 4)):
        raise ValueError(
            "unsupported GDN norm replay descriptor: "
            f"core={tuple(core.shape)} {core.dtype}, gate={tuple(gate.shape)} {gate.dtype}, "
            f"weight={tuple(norm.weight.shape)} {norm.weight.dtype}, bias={norm.bias is not None}, "
            f"group_size={norm.group_size}, norm_before_gate={norm.norm_before_gate}, "
            f"activation={norm.activation}, rows_per_block={rows_per_block}"
        )
    x = core.reshape(-1, 128)
    z = gate.reshape(-1, 128)
    if x.stride(-1) != 1 or z.stride(-1) != 1 or not norm.weight.is_contiguous():
        raise ValueError("unsupported GDN norm replay strides")
    out = torch.empty_like(x)
    rows = x.shape[0]
    rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
    grid = ((rows + rows_per_block - 1) // rows_per_block, 1)
    # The pinned Qwen3.8 kernel takes M then N. Qwen4 also takes group width.
    dimensions = (rows, 128) if qwen38_probe else (128, rows, 128)
    layer_norm_fwd_kernel[grid](
        x, out, norm.weight, None, z, None, rstd,
        x.stride(0), out.stride(0), z.stride(0), *dimensions, norm.eps,
        BLOCK_N=128, ROWS_PER_BLOCK=rows_per_block, HAS_BIAS=False, HAS_Z=True,
        NORM_BEFORE_GATE=True, IS_RMS_NORM=True, ACTIVATION=norm.activation, num_warps=1,
    )
    return out.reshape(core.shape)



def graph_owned_norm(module, core, gate):
    """Route owned verifier rows through the candidate without moving the mask to CPU."""
    from graph_projection_runtime import choose, graph_mask

    stock = module.norm(core, gate)
    mask = graph_mask(module, core)
    if mask is None or core.shape[0] not in (4, 8) or not supports_fixed_norm(module.norm, core, gate):
        return stock
    candidate = replay_fixed_norm_tile(module.norm, core, gate, rows_per_block=1)
    seen = getattr(module, "radiance_norm_seen", None)
    if seen is not None:
        seen[:core.shape[0]].copy_(mask[:, 0])
    return choose(mask.unsqueeze(-1), stock, candidate)
