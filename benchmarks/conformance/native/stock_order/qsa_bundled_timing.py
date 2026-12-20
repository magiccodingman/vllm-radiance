"""Matched CUDA event timing for one authenticated QSA prefill wave."""

import json
from pathlib import Path

from qwen_r9700_lab.qsa_reference_bundle import LAYERS

ROOT = Path("/width-layer-captures")
_SCOPE = None


def begin(receipt):
    global _SCOPE
    if _SCOPE is not None:
        raise ValueError("previous QSA timing interval has not cleared")
    if receipt is None:
        return
    import torch

    start = torch.cuda.Event(enable_timing=True)
    start.record()
    _SCOPE = dict(receipt=receipt, start=start, operators={})


def start_operator(layer, name):
    if _SCOPE is None or layer not in LAYERS:
        return
    import torch

    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return layer, name, event


def finish_operator(interval):
    if interval is None:
        return
    import torch

    layer, name, begin_event = interval
    key = layer, name
    if key in _SCOPE["operators"]:
        raise ValueError("duplicate QSA operator timing interval")
    end_event = torch.cuda.Event(enable_timing=True)
    end_event.record()
    _SCOPE["operators"][key] = begin_event, end_event


def finish():
    global _SCOPE
    scope, _SCOPE = _SCOPE, None
    if scope is None:
        return
    import torch

    end = torch.cuda.Event(enable_timing=True)
    end.record()
    end.synchronize()
    operators = {}
    for (layer, name), (start, stop) in scope["operators"].items():
        operators.setdefault(name, {})[layer] = start.elapsed_time(stop)
    rank = torch.distributed.get_rank()
    with (ROOT / f"qsa-bundle-timing-rank{rank}.jsonl").open("a") as out:
        print(json.dumps(dict(scope["receipt"], forward_ms=scope["start"].elapsed_time(end),
                              operators_ms=operators)), file=out)
