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
            self.prefill.scatter_add_(
                0, flat.long(), torch.ones_like(flat, dtype=torch.int32)
            )
        else:
            idx = self.step % 512
            self.ids[:, : flat.numel()].index_copy_(0, idx, flat.byte().view(1, -1))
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
    np.savez_compressed(
        dest,
        widths=widths[0],
        ids=torch.stack([t.ids[:n] for t in traces]).cpu().numpy(),
        prefill=torch.stack([t.prefill for t in traces]).cpu().numpy(),
    )
    print("IQTRACE", name, n, os.stat(dest).st_size, flush=True)


def ledger(layer, tensors, protected):
    if not layer:
        print(
            "IQBANK",
            json.dumps({k: t[1].numel() for k, t in tensors[0].items()}),
            flush=True,
        )
    print("IQKEEP", layer, sorted(protected), flush=True)


def split_bank(rows, cold, keep, device, storage, migration=None, stages=None):
    """Preserve the kernel's original ID mapping including odd/even parity."""
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    if not cold or cold & keep or not cold < set(range(len(rows))):
        raise ValueError("invalid cold set")
    hot = sorted(set(range(len(rows))) - cold - keep)
    if not hot:
        raise ValueError("at least one packed resident expert required")
    if migration:
        if not migration.optional <= set(hot):
            raise ValueError("invalid backup pool")
        hot.sort(key=lambda i: i in migration.optional)
    cold = sorted(cold)
    host_ids = cold + (sorted(migration.optional) if migration else [])
    gpu = torch.stack([rows[i] for i in hot]).to(device)
    host = torch.empty(
        (len(host_ids), *rows[0].shape),
        dtype=rows[0].dtype,
        device="cpu",
        pin_memory=True,
    )
    torch.stack([rows[i] for i in host_ids], out=host)
    mapped = get_accelerator_view_from_cpu_tensor(host)
    if not host.is_pinned() or mapped.device != device or mapped.shape != host.shape:
        raise RuntimeError("expected mapped pinned storage")
    storage.extend([gpu, host, mapped])
    if migration:
        migration.add(host_ids, mapped)
        mapped = mapped[: len(cold)]
    # Protected experts replace their dummy result after the grouped kernel.
    pointers = [gpu.data_ptr()] * len(rows)
    for group, bank in [(hot, gpu), (cold, mapped)]:
        for i, row in zip(group, bank, strict=True):
            pointers[i] = row.data_ptr()
    if stages is not None:
        stages.append((host, host_ids, pointers))
    return pointers


def selection(layer, weights):
    """One frozen plan for both projections. Verify protected checkpoint rows."""
    from pathlib import Path

    count = int(os.getenv("IQR_HOST_ROWS", "0"))
    if not count:
        return None
    if count not in (1024, 1536, 2048, 2304, 3072, 3328, 4096, 6144):
        raise ValueError("unapproved host budget")
    plan = json.loads(Path("/tier/plan.json").read_text())
    order = plan["cold_first"]
    if (
        len(order) < count
        or len(set(order)) != len(order)
        or not all(type(i) is int and 0 <= i < 10240 for i in order)
    ):
        raise ValueError("bad tier plan")
    keep = [
        i
        for i in range(256)
        if weights[f"blk.{layer}.ffn_gate_up_exps.{i}.weight"].encoding == 0
    ]
    if plan["protected"][str(layer)] != keep:
        raise ValueError("protected layout changed")
    return {i % 256 for i in order[:count] if i // 256 == layer}


_movers = []


def start_mover(layer, cold, device, tp=1):
    from pathlib import Path

    from migration import Migration

    if os.getenv("IQR_MIGRATE") == "check":
        extra = set(range(108, 140))
    else:
        order = json.loads(Path("/tier/plan.json").read_text())["cold_first"]
        extra = set(
            [i % 256 for i in order if i // 256 == layer and i % 256 not in cold][:32]
        )
    mover = Migration(cold, extra, device, tp)
    _movers.append(mover)
    return mover


def stats(name):
    if _movers:
        summary = torch.stack([m.stats for m in _movers]).sum(0).tolist()
        print("IQMOVES", name, *summary, flush=True)
        for m in _movers:
            m.stats.zero_()
