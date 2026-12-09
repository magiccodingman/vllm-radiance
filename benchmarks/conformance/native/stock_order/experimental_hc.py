"""Research-only regular HC down replacement and passive boundary custody."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("/width-layer-captures")
ENABLE = ROOT / "ie017-enabled"
TRACE = ROOT / "ie017-trace"


def routing_token():
    # Read the research switch once per forward context; the normal path is
    # gated by an explicit launch environment before calling this helper.
    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    if not hasattr(ctx, "ie017_armed"):
        ctx.ie017_armed = ENABLE.is_file()
    return ctx.ie017_armed


@lru_cache
def dispatch_path(rank):
    return ROOT / f"ie017-dispatch-rank{rank}.jsonl"


def substitute(module, x, lowrank):
    if not routing_token() or len(x) == 1:
        return lowrank
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    import torch

    layer = module.input_mix_weight_down_block_inject
    w = layer.weight
    if (not isinstance(layer.quant_method, UnquantizedLinearMethod)
            or layer.bias is not None or tuple(w.shape) != (272, 8192)
            or x.ndim != 2 or x.shape[1] != 8192 or len(x) > 4352
            or w.dtype != torch.bfloat16 or x.dtype != w.dtype
            or x.device != w.device or x.stride() != (8192, 1)
            or w.stride() != (8192, 1) or x.data_ptr() % 16 or w.data_ptr() % 16
            or module.hc_lowrank != 256):
        return lowrank
    from projection import project

    out = project(x, w[:256])
    if TRACE.is_file():
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        tally = getattr(ctx, "ie017_dispatch_rows", None)
        if tally is None:
            tally = ctx.ie017_dispatch_rows = {}
        tally[len(x)] = tally.get(len(x), 0) + 1
    return out


def trace(layer, boundary, value, positions):
    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    if not hasattr(ctx, "ie017_coordinate"):
        ctx.ie017_coordinate = None
        if TRACE.is_file():
            label, owner = TRACE.read_text().split()
            from qwen_r9700_lab.natural_telemetry import exact_native_id

            rows = getattr(ctx, "radiance_trace_requests", {})
            pos = positions.reshape(-1, positions.shape[-1])[0]
            for i in (pos == 12298).nonzero().flatten().tolist():
                if i in rows and exact_native_id(rows[i], owner):
                    ctx.ie017_coordinate = (label, rows[i], i)
                    break
    coordinate = ctx.ie017_coordinate
    if coordinate is None:
        return
    import torch

    label, owner, row = coordinate
    rank = torch.distributed.get_rank()
    raw = value[row].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    with dispatch_path(rank).open("a") as f:
        print(json.dumps(dict(label=label, request=owner, layer=layer, boundary=boundary,
                              position=12298, sha256=sha256(raw).hexdigest(),
                              dispatch=getattr(ctx, "ie017_dispatch_rows", {}))), file=f)
