"""Collect selected projection launch events before worker shutdown."""
import json
from pathlib import Path

from focal_gdn import coordinate

ROOT = Path("/width-layer-captures")


def observe(layer, x, bias, apply):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    from vllm.model_executor.layers.linear import apply_flattened

    coord = coordinate()
    if coord is None or coord[0] not in ("solo-candidate0-trace", "mixed-candidate0-trace"):
        return apply_flattened(apply, x)
    label, _, row = coord
    rank = torch.distributed.get_rank()
    if x.shape != (1 if label.startswith("solo") else 1418, 2048) or bias is not None:
        raise ValueError("unexpected projection input descriptor")
    torch.cuda.synchronize(x.device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        with record_function(f"ie019-gdn-projection-{len(x)}-rank-{rank}"):
            stock = apply_flattened(apply, x)
            torch.cuda.synchronize(x.device)
    dest = ROOT / f"ie019-live-{label}-rank{rank}"
    profiler.export_chrome_trace(str(dest.with_suffix(".trace")))
    with dest.with_suffix(".json").open("x") as file:
        events = [{"name": event.name, "device_type": str(event.device_type)}
                  for event in profiler.events()]
        json.dump(dict(rank=rank, label=label, row=row, events=events), file)
    return stock
