"""Isolate one warmed target graph replay during an ordinary decode step."""

import json
from collections import defaultdict
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def capture_target(runner):
    import torch

    manager = runner.cudagraph_manager
    replay = manager.run_fullgraph
    calls = 0

    def observe(desc):
        nonlocal calls
        calls += 1
        if calls != 5:
            return replay(desc)
        torch.cuda.synchronize()
        activities = [
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        with torch.profiler.profile(activities=activities) as trace:
            result = replay(desc)
            torch.cuda.synchronize()
        times = defaultdict(list)
        for event in trace.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                times[event.name].append(event.time_range.elapsed_us())
        ranked = sorted(times, key=lambda k: sum(times[k]), reverse=True)
        report = {
            "descriptor": str(desc),
            "kernels": len(ranked),
            "events": sum(map(len, times.values())),
            "sum_device_us": sum(map(sum, times.values())),
            "top": [
                [name[:220], len(times[name]), sum(times[name])] for name in ranked[:40]
            ],
        }
        print("IQPROFILE", json.dumps(report), flush=True)
        return result

    with patch.object(manager, "run_fullgraph", observe):
        yield
    if calls < 5:
        raise RuntimeError("insufficient target replays for profiling")
