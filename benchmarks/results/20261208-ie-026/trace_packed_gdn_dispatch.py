"""Trace archived M4/M8 packed BF16 operands through the installed ROCm wrapper."""

import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

from assess_gdn29_packed_reference import PLACEMENTS, load_frame
from replay_qkvz_family import checkpoint_weight, sha


def trace_rank(observer, checkpoint, rank):
    weight_cpu = checkpoint_weight(checkpoint, rank, 29)
    weight = weight_cpu.to("cuda")
    apply = dispatch_unquantized_gemm()
    layer = torch.nn.Module()
    results = []
    for rows, start in PLACEMENTS:
        meta, _, _ = load_frame(observer, rank, rows, start, weight_cpu)
        filename = f"gdn29-qkvz-rank-{rank}-m{rows}-start{start}.pt"
        frame = torch.load(observer / filename, map_location="cpu", weights_only=True)
        x = frame["input"].to("cuda")
        if (list(x.stride()) != meta["input_stride"]
                or list(weight.stride()) != meta["weight_stride"]):
            raise ValueError("isolated replay changed installed operand layout")
        baseline = apply(layer, x, weight)
        torch.cuda.synchronize()
        if sha(baseline.cpu()) != meta["stock_sha256"]:
            raise ValueError(f"trace-off result differs from archived stock for {filename}")
        with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as observer_profile:
            with record_function(f"gdn29-rank{rank}-m{rows}-start{start}"):
                traced = apply(layer, x, weight)
                torch.cuda.synchronize()
        final = apply(layer, x, weight)
        torch.cuda.synchronize()
        if any(sha(result.cpu()) != meta["stock_sha256"] for result in (traced, final)):
            raise ValueError(f"tracing perturbed the archived result for {filename}")
        kernels = sorted({event.name for event in observer_profile.events()
                          if str(event.device_type) == "DeviceType.CUDA"})
        if not kernels:
            raise ValueError(f"no device trace for {filename}")
        results.append({**meta, "kernel_symbols": kernels})
    return {"rank": rank, "device": torch.cuda.get_device_name(), "observations": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        print(json.dumps(trace_rank(args.observer, args.checkpoint, args.rank), indent=2))


if __name__ == "__main__":
    main()
