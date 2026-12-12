"""Collect bounded host operator dispatch for the archived Flash-Next request."""
from contextlib import nullcontext
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import re

REQUEST = re.compile(r"cmpl-ie026-flash-next-n9-control-0(?:-[0-9a-f]{8})?")
MAX_STEPS = 3
MAX_EVENTS = 16_384
ARCHIVED_GEOMETRY = (65, 1, 1)
PATH_FRAME = ContextVar("flashnext_path_frame", default=None)


def note_path(phase, mode, unpadded, padded, ubatched):
    frame = PATH_FRAME.get()
    if frame is None:
        return
    rank, step, scheduled = frame
    if phase not in {"entered", "returned"} or mode not in {"NONE", "PIECEWISE", "FULL"}:
        raise ValueError("Unknown Flash-Next forward path")
    if not 0 < unpadded == scheduled <= padded:
        raise ValueError("Flash-Next path geometry differs from the admitted request")
    row = dict(rank=rank, step=step, phase=phase, mode=mode, unpadded=int(unpadded),
               padded=int(padded), ubatched=ubatched)
    path = Path("/trace") / f"path-rank{rank}-step{step}-{phase}.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(row, stream)



def trace_focal(function):
    @wraps(function)
    def execute(self, scheduler_output, *args, **kwargs):
        if os.environ.get("RADIANCE_FLASHNEXT_TRACE") != "1":
            return function(self, scheduler_output, *args, **kwargs)
        ids = scheduler_output.num_scheduled_tokens
        selected = [key for key in ids if REQUEST.fullmatch(key)]
        step = getattr(self, "_radiance_flashnext_host_trace_steps", 0)
        if not selected or step >= MAX_STEPS:
            return function(self, scheduler_output, *args, **kwargs)
        if len(ids) != 1 or len(selected) != 1:
            raise ValueError("Flash-Next host tracing requires a single isolated owner")
        slots = ids[selected[0]]
        if slots != ARCHIVED_GEOMETRY[step]:
            raise ValueError("Flash-Next archived dispatch geometry exceeded its bound")
        self._radiance_flashnext_host_trace_steps = step + 1
        prefill_only = os.environ.get("RADIANCE_FLASHNEXT_FIRST_PREFILL") == "1"
        decode_only = os.environ.get("RADIANCE_FLASHNEXT_FIRST_DECODE") == "1"
        if prefill_only and decode_only:
            raise ValueError("Flash-Next observer requires one trace phase")
        if (prefill_only and step != 0) or (decode_only and step != 1):
            return function(self, scheduler_output, *args, **kwargs)

        import torch

        if torch.distributed.get_world_size() != 2:
            raise ValueError("Flash-Next archived dispatch expects TP2")
        rank = torch.distributed.get_rank()
        if os.environ.get("RADIANCE_FLASHNEXT_PATH_ONLY") == "1":
            handle = PATH_FRAME.set((rank, step, slots))
            try:
                marker = nullcontext()
                if os.environ.get("RADIANCE_FLASHNEXT_PATH_ROCTX") == "1":
                    from flashnext_roctx import selected_range

                    marker = selected_range(f"flashnext-archived-rank-{rank}-step-{step}-tokens-{slots}")
                with marker:
                    return function(self, scheduler_output, *args, **kwargs)
            finally:
                PATH_FRAME.reset(handle)
        legacy = os.environ.get("RADIANCE_FLASHNEXT_LEGACY_CPU") == "1"
        if legacy:
            from torch.autograd.profiler_legacy import profile

            observer = profile(use_cuda=False)
            if observer.profiler_kind != torch.autograd.ProfilerState.CPU:
                raise ValueError("Flash-Next legacy observer must select the CPU profiler state")
        else:
            observer = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
        with observer as trace:
            result = function(self, scheduler_output, *args, **kwargs)
        events = trace.function_events if legacy else trace.events()
        if not 1 <= len(events) <= MAX_EVENTS:
            raise ValueError(f"Flash-Next host event count outside limit: {len(events)} at step {step}")
        # Preserve ordered top-level calls, without raw tensors or model input.
        calls = [event.name for event in events if event.cpu_parent is None]
        if not calls:
            raise ValueError("Flash-Next host trace retained no top-level calls")
        record = dict(rank=rank, step=step, scheduled_tokens=slots,
                      host_events=len(events), top_level=calls, scope="CPU operators",
                      observer="legacy-cpu" if legacy else "kineto-cpu")
        path = Path("/trace") / f"host-rank{rank}-step{step}.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as out:
            json.dump(record, out)
        return result

    return execute
