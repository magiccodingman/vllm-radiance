"""Replay exact integer HC-up on sealed layer-1 operands using a pinned MHM overlay."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from bf16_fused_exact_prefill import controls, run_fused
from mhm_live_hc_up import bits, read_capture
from qwen_r9700_lab.linear_policy_evidence import (
    certify_tiled_fp64_bf16_projection,
    warm_gpu_median_ms,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


@torch.inference_mode()
def screen(root, receipt):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected one isolated gfx1201 device")
    negative_controls = controls()
    manifest = json.loads(receipt.read_text())
    results = []
    for rank in (0, 1):
        weight = read_capture(root, manifest, f"hc-gemm-weight-rank{rank}.pt")
        gpu_weight = weight.contiguous().cuda()
        captures = [read_capture(root, manifest, f"hc-gemm-1-device-a-resume-rank{rank}-m{m}.pt")
                    for m in (1737, 1738)]
        panels = []
        for offset, capture in enumerate(captures):
            m = 1737 + offset
            x = capture["lowrank"]
            frozen = capture["gate"]
            if (weight.shape != (8192, 256) or x.shape != (m, 256)
                    or frozen.shape != (m, 8192) or capture["spans"] != [(offset, m)]
                    or any(value.dtype != torch.bfloat16 for value in (x, weight, frozen))):
                raise ValueError("HC descriptor or ownership changed")
            gpu_x = x.contiguous().cuda()
            y = torch.empty((m, 8192), device="cuda", dtype=torch.bfloat16)
            run_fused(gpu_x, gpu_weight, y)
            candidate = bits(y)
            stock = bits(rocm_unquantized_gemm_impl(gpu_x, gpu_weight))
            stock_diffs = int((stock[offset:] != bits(frozen[offset:])).sum())
            if stock_diffs:
                raise ValueError(f"frozen packed stock changed: {stock_diffs}")
            mismatches = 0
            certificates = []
            for start in range(0, m, 128):
                ref, cert = certify_tiled_fp64_bf16_projection(x[start:start + 128], weight, output_tile=2048)
                mismatches += int((candidate[start:start + len(ref)] != bits(ref)).sum())
                certificates.extend(cert)
            rev_y = torch.empty_like(y)
            run_fused(gpu_x.flip(0), gpu_weight, rev_y)
            reversed_diffs = int((candidate != bits(rev_y.flip(0))).sum())
            result = dict(m=m, words=candidate.numel(), reference_mismatches=mismatches,
                          reversed_mismatches=reversed_diffs, stock_frozen_mismatches=stock_diffs,
                          oracle_chunks=len(certificates), output_sha256=sha256(candidate.numpy().tobytes()).hexdigest())
            if not mismatches and not reversed_diffs:
                result["fused_ms"] = warm_gpu_median_ms(lambda: run_fused(gpu_x, gpu_weight, y), repetitions=3)
                result["stock_ms"] = warm_gpu_median_ms(lambda: rocm_unquantized_gemm_impl(gpu_x, gpu_weight),
                                                         repetitions=3)
            panels.append(result)
        results.append(dict(rank=rank, placements=panels))
    return dict(negative_controls=negative_controls, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.captures, args.manifest), indent=2))
