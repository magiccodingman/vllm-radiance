"""Replay actual peers through pinned ROCm projections after serving drains."""

import argparse
import hashlib
import json
import os
import stat
from pathlib import Path

from .diagnostic_contract import DiagnosticError
from .linear_policy_evidence import compare_linear_policies, fp64_bf16_reference, strided_library_rows, warm_gpu_median_ms


def load_capture(path):
    import torch

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or not 0 < info.st_size <= 64 * 1024**2):
            raise DiagnosticError("untrusted or oversized frozen projection file")
        return torch.load(stream, map_location="cpu", weights_only=True)


def fingerprint(tensor):
    import torch

    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def profiled(operation, rows, weight, row):
    import torch

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        output = operation(rows, weight)[row].clone()
        torch.cuda.synchronize()
    names = sorted({event.name for event in trace.events() if event.device_type.name == "CUDA"})
    return output, names


def replay(target_path, candidate_path, output):
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as stock

    left, right = map(load_capture, (target_path, candidate_path))
    result, packets = {}, {}
    for role in ("qkv", "output"):
        a, b = left[role], right[role]
        if (not torch.equal(a["weight"], b["weight"])
                or (a["input"].shape, b["input"].shape) != ((1418, 2048), (2834, 2048))
                or not all(item["input"].is_contiguous() for item in (a, b))):
            raise DiagnosticError("frozen native shape, weight, or layout differs")
        inputs, peers, weight = a["input"].cuda(), b["input"].cuda(), a["weight"].cuda()
        j, k = a["row"], b["row"]
        native_target, native_a = profiled(stock, inputs, weight, j)
        native_candidate, native_b = profiled(stock, peers, weight, k)
        fixed_peers = peers.clone()
        fixed_peers[k].copy_(inputs[j])
        native_fixed = stock(fixed_peers, weight)[k].clone()
        row = inputs[j:j+1]
        native_single = stock(row, weight)[0]
        library_single = torch.nn.functional.linear(row, weight)[0]
        invariant_target = linear_batch_invariant(inputs, weight)[j].clone()
        invariant_fixed = linear_batch_invariant(fixed_peers, weight)[k].clone()
        strided_target = strided_library_rows(inputs, weight)[j].clone()
        strided_fixed = strided_library_rows(fixed_peers, weight)[k].clone()
        f64 = fp64_bf16_reference(row[0], weight)
        result[role] = {
            "observed_dispatch": [native_a, native_b],
            "native_sha256": [fingerprint(native_target), fingerprint(native_candidate)],
            "active_inputs_equal": torch.equal(inputs[j], peers[k]),
            "policy": compare_linear_policies(reference=f64, stock_target=native_target, policies={
                "stock": (native_target, native_fixed),
                "stock_m1": (native_single, native_single),
                "library_m1": (library_single, library_single),
                "invariant": (invariant_target, invariant_fixed),
                "strided": (strided_target, strided_fixed),
            }),
            "stock_warm_gpu_ms": [warm_gpu_median_ms(lambda: stock(x, weight)) for x in (inputs, peers)],
            "invariant_warm_gpu_ms": [warm_gpu_median_ms(lambda: linear_batch_invariant(x, weight))
                                      for x in (inputs, fixed_peers)],
        }
        packets[role] = {"target": native_target.cpu(), "candidate": native_candidate.cpu(),
                         "candidate_fixed": native_fixed.cpu()}
    with output.open("xb") as stream:
        torch.save(packets, stream)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "verifier", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.target, args.verifier, args.output), indent=2))


if __name__ == "__main__":
    main()
