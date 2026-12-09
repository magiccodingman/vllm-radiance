"""Bounded profiler fixture for prepared BF16 research arithmetic."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import load_checkpoint_weights
from bf16_experimental_backend import PreparedProjection
from bf16_invariance_propagation import fingerprint
from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--mode", choices=tuple(mode.name.lower() for mode in CertifiedArithmetic), required=True)
    parser.add_argument("--family", choices=("gdn", "main"), required=True)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")

    cpu_weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout)
    weights = cpu_weights.cuda()
    rows, k = 1424, weights.shape[1]
    n = weights.shape[0]
    inputs = torch.randn((rows, k), generator=torch.Generator().manual_seed(5120),
                         dtype=torch.bfloat16).cuda()
    descriptor = Descriptor(CertifiedArithmetic[args.mode.upper()], n, k, fallback_capacity=rows*n // 8)
    plan = PreparedProjection(descriptor, weights, rows)
    plan.run(inputs)
    torch.cuda.synchronize()
    expected = fingerprint(plan.output)
    for _ in range(8):
        plan.run(inputs)
    torch.cuda.synchronize()
    if fingerprint(plan.output) != expected or not torch.isfinite(plan.output).all():
        raise RuntimeError("trace fixture did not retain its exact ordinary output")
    print(json.dumps(dict(mode=args.mode, family=args.family, holdout=args.holdout,
                          rows=rows, n=n, k=k, repeat_count=8, sha256=expected,
                          weight_sha256=fingerprint(cpu_weights))), flush=True)


if __name__ == "__main__":
    main()
