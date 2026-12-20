"""Research-only policy for the two measured gfx1201 indexer GEMMs."""

def admitted(*, enabled, architecture, tp, prefix, method, bias, input_shape,
             weight_shape, input_dtype, weight_dtype, input_contiguous, weight_contiguous):
    return (enabled is True and architecture == "gfx1201" and tp == 2
            and prefix.endswith(".layers.35.self_attn.indexer")
            and method == "UnquantizedLinearMethod" and bias is None
            and input_shape in ((1418, 2048), (1421, 2048))
            and weight_shape == (640, 2048) and input_dtype == weight_dtype == "torch.bfloat16"
            and input_contiguous and weight_contiguous)


def project(indexer, rows, *, enabled):
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    layer = indexer.index_qk_proj
    architecture = ""
    if enabled and rows.is_cuda and torch.version.hip:
        architecture = torch.cuda.get_device_properties(rows.device).gcnArchName.split(":")[0]
    if admitted(
        enabled=enabled, architecture=architecture, tp=get_tensor_model_parallel_world_size(),
        prefix=indexer.prefix, method=type(layer.quant_method).__name__, bias=layer.bias,
        input_shape=tuple(rows.shape), weight_shape=tuple(layer.weight.shape),
        input_dtype=str(rows.dtype), weight_dtype=str(layer.weight.dtype),
        input_contiguous=rows.is_contiguous(), weight_contiguous=layer.weight.is_contiguous(),
    ):
        from vllm.forward_context import get_forward_context

        context = get_forward_context()
        if getattr(context, "ie015_capture", None) is not None:
            context.rad_dot_projection_admitted = True
        return linear_batch_invariant(rows, layer.weight), None
    return layer(rows)
