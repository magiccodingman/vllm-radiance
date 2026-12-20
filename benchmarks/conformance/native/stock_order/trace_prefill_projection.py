"""Correlate the authenticated block-7 packed stock projection with ROCm dispatch."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path


@contextmanager
def trace(indexer, hidden):
    if indexer.layer_id != 7 or os.getenv("RADIANCE_IE024_BLOCK7_ROCTX") != "1":
        yield
        return

    from prefill_selector_receipt import capture

    scope = capture()
    if scope is None:
        yield
        return

    import torch
    from roctx_trace import roctx

    _, owner, row, _ = scope
    weight = indexer.index_qk_proj.weight
    if tuple(hidden.shape) not in ((2846, 2048), (2853, 2048)) or tuple(weight.shape) != (640, 2048):
        raise ValueError("unexpected stock projection trace descriptor")
    rank = torch.distributed.get_rank()
    marker = f"radiance_qsa7_{owner}_rank{rank}_m{hidden.shape[0]}"

    def digest(value):
        raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return sha256(raw).hexdigest()

    metadata = dict(marker=marker, rank=rank, pid=os.getpid(), owner=owner, position=10974,
                    shape=list(hidden.shape), stride=list(hidden.stride()),
                    activation=digest(hidden[row]), weight=digest(weight))
    lib = roctx()
    torch.cuda.synchronize(hidden.device)
    if lib.roctxProfilerResume(0) != 0:
        raise RuntimeError("ROCTx profiler resume failed")
    try:
        lib.roctxRangePushA(marker.encode())
        try:
            yield
            torch.cuda.synchronize(hidden.device)
        finally:
            lib.roctxRangePop()
    finally:
        if lib.roctxProfilerPause(0) != 0:
            raise RuntimeError("ROCTx profiler pause failed")
    path = Path(f"/width-layer-captures/ie024-selector-roctx-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(metadata), file=out)
