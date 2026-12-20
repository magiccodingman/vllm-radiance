"""Replay native packed and one-row PLE projections over authenticated captures."""

import argparse
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

from assess_ple_kv_reference import (
    OFFSETS, assess_verifier, checkpoint_weight, indices, load_frames, tensor_digest,
)
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection


def trace_projection(value, weight):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        result = rocm_unquantized_gemm_impl(value, weight, None)
        torch.cuda.synchronize()
    kernels = sorted({event.name for event in trace.events()
                      if event.device_type == torch.autograd.DeviceType.CUDA})
    if not kernels:
        raise ValueError("no device events recorded for native projection")
    return result, kernels


def replay(root, checkpoint, *, profile=None, profile_rows=None):
    weights = [checkpoint_weight(checkpoint, piece, width) for piece, width in (
        ("key", 8192), ("value", 2048))]
    merged = torch.cat(weights).cuda()
    results = {}
    for rank in (0, 1):
        reports = {}
        for frame in load_frames(root, rank):
            owned = [frame["physical"] + row for row in OFFSETS]
            packed = frame["embeddings"].cuda()
            rows = packed[owned]
            actual = rocm_unquantized_gemm_impl(packed, merged, None)[owned].cpu()
            single = torch.cat([rocm_unquantized_gemm_impl(row, merged, None)
                                for row in rows.split(1)]).cpu()
            reference = torch.cat([certify_tiled_fp64_bf16_projection(rows.cpu(), w)[0]
                                   for w in weights], dim=1)
            captured = torch.cat([frame["key"], frame["value"]], dim=1)
            reports[str(frame["packed"])] = dict(
                packed_vs_captured=indices(actual, captured),
                single_vs_captured=indices(single, captured),
                single_vs_reference=indices(single, reference),
            )
            if profile and rank == 0 and frame["packed"] == profile_rows:
                operand = packed if profile == "packed" else rows[:1].contiguous()
                traced, kernels = trace_projection(operand, merged)
                observed = traced[owned].cpu() if profile == "packed" else traced.cpu()
                control = actual if profile == "packed" else single[:1]
                if any(indices(observed, control)):
                    raise ValueError("projection trace changed the replay output")
                reports[str(frame["packed"])]["device_events"] = {profile: kernels}
        results[str(rank)] = reports
    return results


def replay_verifier(panel, frozen, checkpoint):
    """Reproduce the entire stock packed result on the original TP devices."""
    from statistics import median

    reference = assess_verifier(panel, frozen, checkpoint)
    weights = [checkpoint_weight(checkpoint, piece, width)
               for piece, width in (("key", 8192), ("value", 2048))]
    merged = torch.cat(weights)
    if torch.cuda.device_count() != 2 or tensor_digest(merged) != reference["weight_sha256"]:
        raise ValueError("unexpected verifier device count or packed weight identity")
    report = {}
    for rank in (0, 1):
        torch.cuda.set_device(rank)
        weight = merged.cuda()
        report[str(rank)] = {}
        for rows, start in ((4, 0), (8, 0), (8, 4)):
            case = f"M{rows}@{start}"
            name = f"ple1-kv-rank-{rank}-m{rows}-start{start}"
            frame = torch.load(panel / "observer" / f"{name}.pt", map_location="cpu", weights_only=True)
            packed = frame["input"].cuda()
            actual = rocm_unquantized_gemm_impl(packed, weight, None)
            if tensor_digest(actual.cpu()) != tensor_digest(frame["stock"]):
                raise ValueError(f"rank {rank} {case} does not reproduce the complete stock output")
            focal = packed[start:start + 4]
            single = torch.cat([rocm_unquantized_gemm_impl(row, weight, None)
                                for row in focal.split(1)]).cpu()
            oracle = torch.cat([certify_tiled_fp64_bf16_projection(focal.cpu(), piece)[0]
                                for piece in weights], dim=1)
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(41)]
            for begin, end in events:
                begin.record()
                rocm_unquantized_gemm_impl(packed, weight, None)
                end.record()
            events[-1][1].synchronize()
            timings = [begin.elapsed_time(end) * 1000 for begin, end in events[10:]]
            halves = {}
            for piece, columns in (("key", slice(0, 8192)), ("value", slice(8192, 10240))):
                halves[piece] = {
                    "single_vs_reference": indices(single[:, columns], oracle[:, columns]),
                    "single_vs_stock": indices(single[:, columns], frame["stock"][start:start + 4, columns]),
                }
            report[str(rank)][case] = {
                "full_stock_exact": True, "stock_sha256": tensor_digest(frame["stock"]),
                "stock_gpu_event_us": {"median": median(timings), "min": min(timings),
                                       "max": max(timings), "samples": len(timings)},
                **halves,
            }
    return {"checkpoint": 53, "weight_sha256": reference["weight_sha256"], "ranks": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--profile", choices=("packed", "one-row"))
    parser.add_argument("--profile-rows", type=int, choices=(2718, 2725))
    parser.add_argument("--frozen-verifier-panel", type=Path)
    args = parser.parse_args()
    if bool(args.profile) != bool(args.profile_rows):
        parser.error("--profile and --profile-rows must be supplied together")
    if args.frozen_verifier_panel and args.profile:
        parser.error("historical profiler options apply only to prefill replay")
    result = (replay_verifier(args.capture_dir, args.frozen_verifier_panel, args.checkpoint)
              if args.frozen_verifier_panel else
              replay(args.capture_dir, args.checkpoint, profile=args.profile, profile_rows=args.profile_rows))
    print(json.dumps(result, indent=2))
