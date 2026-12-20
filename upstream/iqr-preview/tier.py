"""Offline TP1 routing observability. Only synthetic workloads are traced."""
import json
import os

import torch

_traces = {}


class Trace:
    def __init__(self, layer, device):
        if layer in _traces:
            raise ValueError("duplicate layer")
        _traces[layer] = self
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.ids = torch.zeros(512, 256, dtype=torch.uint8, device=device)
        self.width = torch.zeros(512, dtype=torch.int32, device=device)
        self.prefill = torch.zeros(256, dtype=torch.int32, device=device)

    def record(self, ids):
        flat = ids.flatten()
        if flat.numel() > 256:
            self.prefill.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int32))
        else:
            idx = self.step % 512
            self.ids[:, :flat.numel()].index_copy_(0, idx, flat.byte().view(1, -1))
            self.width.index_fill_(0, idx, flat.numel())
            self.step.add_(1)


def reset():
    for t in _traces.values():
        t.step.zero_()
        t.prefill.zero_()


def dump(name):
    import numpy as np

    if sorted(_traces) != list(range(40)):
        raise ValueError("incomplete layer capture")
    traces = list(map(_traces.get, range(40)))
    steps = [int(t.step.item()) for t in traces]
    n = steps[0]
    if n > 512 or n == 0 or len(set(steps)) != 1:
        raise ValueError(steps)
    widths = torch.stack([t.width[:n] for t in traces]).cpu().numpy()
    assert (widths == widths[0]).all() and (widths > 0).all()
    dest = "/tier/" + name + ".npz"
    np.savez_compressed(dest, widths=widths[0],
                        ids=torch.stack([t.ids[:n] for t in traces]).cpu().numpy(),
                        prefill=torch.stack([t.prefill for t in traces]).cpu().numpy())
    print("IQTRACE", name, n, os.stat(dest).st_size, flush=True)


def ledger(layer, tensors, protected):
    if not layer:
        print("IQBANK", json.dumps({k: t[1].numel() for k, t in tensors[0].items()}), flush=True)
    print("IQKEEP", layer, sorted(protected), flush=True)
