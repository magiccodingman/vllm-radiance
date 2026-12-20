"""Position-15 layer-one substage capture shared by the target and verifier."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json, os
import torch
from ie026_native_trace import digest

L1 = ContextVar("ie026_layer1", default=None)


def layer1(prefix):
    return L1.get() if ".layers.1." in "." + prefix else None


@contextmanager
def observe_layer1(modules, frame, role):
    positions = frame["positions"]
    if 15 not in positions or (
        role == "control" and not Path("/ie026-capture/pos15-recurrent-apply").exists()
    ):
        yield
        return
    from contextlib import ExitStack

    layer = modules[1]
    gdn = layer.linear_attn
    if (
        type(layer).__name__ != "Qwen3_5DecoderLayer"
        or layer.layer_type != "linear_attention"
        or type(gdn).__name__ != "QwenGatedDeltaNetAttention"
        or type(layer.mlp).__name__ != "Qwen2MoeMLP"
        or positions != ([15] if role == "control" else [14, 15])
        or torch.distributed.get_world_size() != 2
    ):
        raise ValueError("wrong pinned layer-one role or geometry")
    idx = frame["indices"][positions.index(15)]
    if idx != (0 if role == "control" else 1):
        raise ValueError("wrong row index")
    aux = {"indices": [idx], "positions": [15], "rows": {}, "states": {}, "modules": {}}
    token = L1.set(aux)

    def shape_word(v):
        if v is None:
            return None
        if isinstance(v, (tuple, list)):
            return [shape_word(x) for x in v]
        if not isinstance(v, torch.Tensor) or v.ndim < 2 or v.shape[0] <= idx:
            raise ValueError("invalid row")
        return digest(v[idx])

    def hook(name):
        def observe(mod, args, kwargs, out):
            if name in aux["modules"]:
                raise ValueError("duplicate layer-one module")
            # Model metadata passed as kwargs must not be interpreted as a hidden row.
            aux["modules"][name] = {
                "args": shape_word(args),
                "kwargs": {
                    k: shape_word(v)
                    for k, v in kwargs.items()
                    if k in ("hidden_states", "residual", "x")
                },
                "out": shape_word(out),
            }

        return observe

    try:
        with ExitStack() as stack:
            for name, mod in (
                ("input_norm", layer.input_layernorm),
                ("post_norm", layer.post_attention_layernorm),
                ("mlp", layer.mlp),
                ("mlp_gate_up", layer.mlp.gate_up_proj),
                ("mlp_down", layer.mlp.down_proj),
            ):
                stack.callback(
                    mod.register_forward_hook(hook(name), with_kwargs=True).remove
                )
            yield
    finally:
        L1.reset(token)
    rank = torch.distributed.get_rank()
    if rank not in (0, 1) or len(aux["modules"]) != 5:
        raise ValueError("incomplete layer-one scope")
    required = {
        "input",
        "qkvz",
        "ba",
        "convolution_operands",
        "convolution_split",
        "core",
        "norm",
        "z",
        "output",
    }
    if not required.issubset(aux["rows"]):
        raise ValueError(
            "missing GDN observation: " + str(required - aux["rows"].keys())
        )
    path = Path(f"/ie026-capture/layer1-rank{rank}.jsonl")
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a"
    ) as out:
        print(
            json.dumps(
                dict(
                    rank=rank,
                    role=role,
                    index=idx,
                    position=15,
                    rows=aux["rows"],
                    modules=aux["modules"],
                    states=aux["states"],
                )
            ),
            file=out,
        )
