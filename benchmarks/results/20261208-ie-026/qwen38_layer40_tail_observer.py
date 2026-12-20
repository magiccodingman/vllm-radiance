"""Read the position-24 verifier GDN tail without changing its live state."""

import os
from pathlib import Path

TAIL = (41, 42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62)
TAIL_PACKET = [21, 22, 23, 24]


def tail_conv_inputs(frame, layer_module, mixed, a, b, weight, conv_state, A, dt, slots, cu,
                     accepted):
    if frame is None or frame["role"] != "mtp" or frame["packet"] != TAIL_PACKET:
        return None
    _, index, kind = layer_module.prefix.split(".")[-3:]
    layer = int(index)
    if kind != "linear_attn" or layer not in TAIL:
        return None
    if (frame["rank"] != layer_module.tp_rank or layer_module.tp_size != 2
            or frame["rank"] not in (0, 1) or layer_module.conv1d.bias is not None
            or tuple(mixed.shape) != (4, 5120)
            or tuple(a.shape) != (4, 24) or tuple(b.shape) != (4, 24)
            or tuple(weight.shape) != (5120, 4) or tuple(conv_state.shape[1:]) != (5120, 6)
            or tuple(slots.shape) != (1, 4) or cu.tolist() != [0, 4]
            or accepted.reshape(-1).tolist() != [4]):
        raise ValueError("unbound later-layer verifier convolution")
    # At offset three the preceding packet rows supply all three convolution taps.
    return layer, dict(history=mixed[:3].T.contiguous().clone(), current=mixed[3].clone(),
                       weight=weight, a=a[3].clone(), b=b[3].clone(), A_log=A, dt_bias=dt)


def tail_recurrent_output(frame, observation, ssm_state, slots, output, q, k, v, fused):
    if observation is None:
        return
    layer, values = observation
    own = slots[0].tolist()
    if (fused or len(own) != 4 or len(set(own)) != 4
            or not all(0 < i < len(ssm_state) for i in own)
            or tuple(ssm_state.shape[1:]) != (24, 128, 128)
            or tuple(output.shape) != (4, 24, 128)):
        raise ValueError("unbound later-layer verifier recurrence")
    values.update(
        entry_state=ssm_state[own[2]],
        next_state=ssm_state[own[3]],
        output=output[3],
        q=q[3], k=k[3], v=v[3],
    )
    # Two compact recurrent states dominate the bounded per-layer payload.
    if sum(t.numel() * t.element_size() for t in values.values()) > 4 * 1024**2:
        raise ValueError("later-layer verifier capture exceeds four MiB")
    import torch

    path = Path(f"/ie026-capture/tail24-layer{layer}-rank{frame['rank']}.pt")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as sink:
        torch.save({key: t.detach().cpu().contiguous().clone() for key, t in values.items()}, sink)
