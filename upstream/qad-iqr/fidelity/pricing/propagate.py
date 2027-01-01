"""Compare individual and simultaneous swaps after zero and two teacher layers."""

import torch


def relative(y, target):
    value = (
        (y.float() - target.float()).square().sum(-1)
        / target.float().square().sum(-1).clamp_min(1e-12)
    ).mean(-1)
    if not torch.isfinite(value).all():
        raise ValueError("nonfinite block error")
    return value


def record(report, start, depth, outputs, target, selected):
    errors = {key: relative(y, target) for key, y in outputs.items()}
    original = errors.pop("control")
    gains = {key: original - v for key, v in errors.items()}
    joint = gains.pop("joint")
    predicted = sum((gains[k] for k in selected), torch.zeros_like(original))
    report.setdefault("blocks", {}).setdefault(start, {})[depth] = {
        "keys": selected,
        "control": original.tolist(),
        "joint_gain": joint.tolist(),
        "interaction": (joint - predicted).tolist(),
        "solo": {k: v.tolist() for k, v in gains.items()},
    }


def advance(pending, layer, args, target, index, forward, report):
    for start in list(pending):
        outputs, selected = pending[start]
        for k, y in outputs.items():
            outputs[k] = forward(layer, y, *args)
        if index - start == 2 or index == 51:
            record(report, start, index - start, outputs, target, selected)
            del pending[start]
