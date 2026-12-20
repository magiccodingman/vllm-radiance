"""Probe only the authenticated GDN focal row on the frozen model replay."""
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path

from focal_gdn import coordinate
from projection import project_gdn
from roctx_trace import roctx

ROOT = Path("/width-layer-captures")


@contextmanager
def trace(label, rank, rows):
    if not (ROOT / "ie019-trace").is_file():
        yield
        return
    lib = roctx()
    if lib.roctxProfilerResume(0) != 0:
        raise RuntimeError("cannot resume selected ROCm region")
    lib.roctxRangePushA(f"ie019_{label}_rank{rank}_m{rows}".encode())
    try:
        yield
        import torch
        torch.cuda.synchronize()
    finally:
        lib.roctxRangePop()
        if lib.roctxProfilerPause(0) != 0:
            raise RuntimeError("cannot pause selected ROCm region")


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
    with trace(label, rank, rows):
        stock = apply_flattened(apply, x)
    serial = partial(serial_reference, apply, x)
    candidate = partial(project_gdn, x, layer.weight)
    expected, got = serial(), candidate()
    reverse = torch.arange(rows - 1, -1, -1, device=x.device)
    order = (got == project_gdn(x[reverse], layer.weight)[reverse]).all().item()
    shape_checks = {}
    for size in (1, 2, 31, 32, 33):
        if size <= rows:
            shape_checks[size] = torch.equal(project_gdn(x[:size], layer.weight), expected[:size])
    digest = lambda t: sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
    report = dict(rank=rank, label=label, rows=rows, row=row, activation=digest(x[row]),
                  peers=digest(x), weight=digest(layer.weight), stock=digest(stock[row]),
                  expected=digest(expected[row]), got=digest(got[row]),
                  exact=torch.equal(expected, got), permutation=order,
                  stock_differing_elements=(stock[row] != expected[row]).sum().item(),
                  candidate_differing_elements=(got[row] != expected[row]).sum().item(),
                  peer_exact=torch.equal(expected[:row], got[:row]) and torch.equal(expected[row+1:], got[row+1:]),
                  shapes=shape_checks, bytes=got.numel()*got.element_size(),
                  time_ms={key: measure(fn) for key, fn in
                           (("stock", partial(apply_flattened, apply, x)),
                            ("candidate", candidate), ("serial", serial))})
    with (ROOT / f"ie019-{label}-rank{rank}.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    return stock


def serial_reference(apply, x):
    import torch

    return torch.cat([apply(row) for row in x.split(1)], dim=0)
