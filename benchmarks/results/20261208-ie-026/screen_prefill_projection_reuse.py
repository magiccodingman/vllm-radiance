"""Measure exact GDN and QSA output projection with live shared workspace reuse."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from replay_qsa3_qkv import digest
from screen_prefill_projection_geometry import load_operands

SAMPLES = 12


def screen(args):
    from radiance_grouped_observer import compute_prefill_gdn_output

    if torch.cuda.device_count() != 1 or torch.version.hip is None:
        raise RuntimeError("reuse screen requires one isolated ROCm GPU")
    cases = {}
    for block, family, archive, plan in ((0, "gdn", args.gdn, args.gdn_plan), (3, "qsa", args.qsa, args.qsa_plan)):
        focal, weight, _, _, manifest = load_operands(archive, args.checkpoint, plan, block, args.rank, family)
        cases[block] = focal.cuda(), weight.cuda(), manifest["exact_sha256"]

    def measure(block, sample, label):
        focal, weight, expected_hash = cases[block]
        torch.cuda.synchronize()
        start = perf_counter()
        output, first, last, workspace, created, repaired = compute_prefill_gdn_output(weight, focal)
        last.synchronize()
        wall_us = (perf_counter() - start) * 1e6
        actual_hash = digest(output.cpu())
        if actual_hash != expected_hash or workspace > 16 * 1024**2:
            raise ValueError(f"rank {args.rank}, Block {block}, {label} sample {sample} failed certification")
        return dict(block=block, sample=sample, sha256=actual_hash, math_gpu_us=first.elapsed_time(last) * 1000,
                    synchronized_wall_us=wall_us, workspace_bytes=workspace, created_workspace=created,
                    full_range_repaired_cells=repaired)

    cold = measure(0, 0, "first")
    warm = [measure(0, n, "same weight") for n in range(SAMPLES)]
    repacks = [measure(3 if n % 2 == 0 else 0, n, "alternating weight") for n in range(2*SAMPLES)]
    if not cold["created_workspace"] or any(row["created_workspace"] for row in warm + repacks):
        raise ValueError("the live projector did not preserve one shared workspace")
    def summary(rows):
        return dict(samples=len(rows), median_gpu_us=median(row["math_gpu_us"] for row in rows),
                    median_wall_us=median(row["synchronized_wall_us"] for row in rows))
    return dict(rank=args.rank, cold=cold, same_weight=warm, alternating_weights=repacks,
                timing=dict(same_gdn=summary(warm),
                            repack_gdn=summary(repacks[1::2]), repack_qsa=summary(repacks[::2])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gdn", "qsa", "checkpoint", "gdn_plan", "qsa_plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(screen(args), indent=2))
