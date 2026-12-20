"""Capture the held-out layer-five input norm using the established norm receipt."""

import argparse
from hashlib import sha256
from pathlib import Path

from stage_qwen38_holdout_recurrent import replace


PINS = {
    "control": "5444152feb9ab550d3dda86a729bf9bead31c1ee9d466bb6763ff949fdac44d3",
    "mtp": "52e45c5b586068e220c35b114df073032bf60e7bbcad10075a53e22dd290344f",
}
SUCCESSOR_PINS = {
    "control": "bf4ada27969dee2e5c52b069b9e5a9744eb2e06b2c69506a8d8fc50e832519ca",
    "mtp": "1a3d4c16c3325ae0bbf6b47255c252df1a2b66554757c5ec35ba15f32a3c9b74",
}
HOOK = '''
            if step == 1:
                packet = [pos for _, pos in targets]
                role = "control" if packet == [12] else "mtp"
                if packet != ([12] if role == "control" else [12, 13, 14, 15]):
                    raise ValueError("held-out input norm packet changed")

                def capture_layer_five(module, args, kwargs, result):
                    inputs = args + tuple(kwargs.values())
                    if (type(module).__name__ != "GemmaRMSNorm" or len(inputs) != 2
                            or not isinstance(result, tuple) or len(result) != 2):
                        raise ValueError("held-out fused input norm descriptor changed")
                    weight = module.weight
                    shape = (len(packet), weight.numel())
                    if (weight.ndim != 1 or not 0 < weight.numel() <= 16384
                            or weight.dtype != torch.bfloat16
                            or any(value.dtype != torch.bfloat16 or value.shape != shape
                                   for value in (*inputs, *result))):
                        raise ValueError("held-out input norm tensor span changed")
                    names = ("hidden", "residual", "normalized", "added", "weight")
                    values = {name: value.detach().cpu().clone() for name, value in
                              zip(names, (*inputs, *result, weight), strict=True)}
                    rank = torch.distributed.get_rank()
                    path = Path(f"/ie026-capture/norm12-l5-rank{rank}.pt")
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        torch.save(dict(rank=rank, role=role, packet=packet,
                                        eps=float(module.variance_epsilon), operands=values), stream)

                stack.callback(modules[5].input_layernorm.register_forward_hook(
                    capture_layer_five, with_kwargs=True,
                ).remove)
'''


def stage(source, role, layer=5):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != (PINS if layer == 5 else SUCCESSOR_PINS)[role]:
        raise ValueError("held-out layer-five observer source drifted")
    anchor = "            for index,module in modules.items():\n"
    text = raw.decode()
    hook = HOOK
    if layer == 8:
        hook = hook.replace("layer_five", "layer_eight").replace("modules[5]", "modules[8]").replace("norm12-l5", "norm12-l8")
        if role == "mtp":
            text = replace(text, "observed_layers = (0, *(1, 2, 4, 5))",
                           "observed_layers = (0, 1, 2, 4, 5, 8)")
    text = replace(text, anchor, hook + anchor)
    compile(text, str(source), "exec")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("role", choices=tuple(PINS))
    parser.add_argument("--layer", type=int, choices=(5, 8), default=5)
    print(stage(**vars(parser.parse_args())), end="")
