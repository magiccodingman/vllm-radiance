"""Probe only the authenticated GDN focal row on the frozen model replay."""
from functools import partial
import json
from pathlib import Path

from focal_gdn import coordinate
from wmma_project import project

ROOT = Path("/width-layer-captures")


def eq(left, right):
    import torch
    return torch.equal(left.view(torch.int16), right.view(torch.int16))


def measure(fn):
    import torch
    fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(5):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def observe(layer, x, bias, apply):
    import torch
    from vllm.model_executor.layers.linear import apply_flattened
    from hashlib import sha256

    coord = coordinate()
    if coord is None or coord[0] not in ("solo-candidate0-trace", "mixed-candidate0-trace"):
        return apply_flattened(apply, x)
    label, _, row = coord
    rank = torch.distributed.get_rank()
    rows = 1 if label.startswith("solo") else 1418
    if tuple(x.shape) != (rows, 2048) or not 0 <= row < rows or bias is not None:
        raise ValueError("unexpected GDN projection geometry")
    if type(layer.quant_method).__name__ != "UnquantizedLinearMethod":
        raise ValueError("unexpected GDN projection method")
    if tuple(layer.weight.shape) != (2048, 2048):
        raise ValueError("unexpected GDN weight descriptor")
    stock = apply_flattened(apply, x)
    serial = partial(serial_reference, apply, x)
    candidate = partial(project, x, layer.weight)
    expected, got = serial(), candidate()
    reverse = torch.arange(rows - 1, -1, -1, device=x.device)
    order = eq(got, project(x[reverse], layer.weight)[reverse])
    shape_checks = {}
    for size in (1, 2, 31, 32, 33):
        if size <= rows:
            shape_checks[size] = eq(project(x[:size], layer.weight), expected[:size])
    digest = lambda t: sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
    if rows == 1418:
        held = torch.stack([x[19], x[511], x[-1], -x[row]])
        shape_checks["held_out"] = eq(project(held, layer.weight), serial_reference(apply, held))
    exact = eq(expected, got) and order and all(shape_checks.values())
    timing = ({key: measure(fn) for key, fn in
                (("stock", partial(apply_flattened, apply, x)),
                 ("candidate", candidate), ("serial", serial))}
              if exact else {})
    report = dict(rank=rank, label=label, rows=rows, row=row, activation=digest(x[row]),
                  peers=digest(x), weight=digest(layer.weight), stock=digest(stock[row]),
                  expected=digest(expected[row]), got=digest(got[row]),
                  exact=eq(expected, got), wrong_order_rejected=not eq(project(x[row:row+1], layer.weight, stagger=False)[0], expected[row]), permutation=order,
                  stock_differing_elements=(stock[row] != expected[row]).sum().item(),
                  candidate_differing_elements=(got[row] != expected[row]).sum().item(),
                  peer_exact=eq(expected[:row], got[:row]) and eq(expected[row+1:], got[row+1:]),
                  shapes=shape_checks, bytes=got.numel()*got.element_size(),
                  time_ms=timing)
    with (ROOT / f"ie019-{label}-rank{rank}.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    return stock


def serial_reference(apply, x):
    import torch

    return torch.cat([apply(row) for row in x.split(1)], dim=0)
