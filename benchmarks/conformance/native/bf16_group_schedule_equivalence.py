"""Compare whole K128 WMMA groups with the existing 2×K64 contract."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from bf16_experimental_backend import PreparedProjection, launch_k128
from bf16_invariance_propagation import fingerprint, mismatches
from bf16_wmma_prefill_qualification import ROWS, offset_copy
from invariant_bf16_screen import timing, words
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor, Schedule
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def panel(weight):
    n, k = weight.shape
    rng = torch.Generator().manual_seed(990281)
    focals = torch.randn((2, k), generator=rng).bfloat16()
    focals[1, 1::2] *= 2**-11
    w_words = words(weight)
    reference = [[exact_dot_bf16(row, col) for col in w_words] for row in words(focals)]
    exact = torch.tensor(reference, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    w = weight.cuda()
    descriptor = Descriptor(Arithmetic.GROUP2, n, k)
    results = []
    for offset, sizes in ((0, ROWS), (1, (8, 512, 1418))):
        if offset:
            w = offset_copy(weight, offset)
        for m in sizes:
            peers = torch.Generator().manual_seed(990281 + m)
            x = offset_copy(torch.randn((m, k), generator=peers).bfloat16(), offset)
            plan = PreparedProjection(descriptor, w, m)
            scheduled = (PreparedProjection(descriptor, w, m, schedule=Schedule.HC_K128_ALIGNED)
                         if not offset and (n, k) == (256, 8192) else None)
            out = scheduled.output if scheduled is not None else torch.empty_like(plan.output)
            stock = torch.empty_like(out)

            def baseline():
                plan.run(x)

            def candidate():
                if scheduled is not None:
                    scheduled.run(x)
                else:
                    launch_k128(x, w, out)

            def library():
                torch.mm(x, w.T, out=stock)

            baseline()
            candidate()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                candidate()
            checks = []
            for index in (0, 1, 0):
                pos = 0 if index == 0 else m - 1
                x[pos].copy_(focals[index])
                baseline()
                candidate()
                eager = out.clone()
                graph.replay()
                checks.append({
                    "position": pos,
                    "baseline_mismatches": mismatches(out, plan.output),
                    "graph_mismatches": mismatches(out, eager),
                    "oracle_mismatches": mismatches(out[pos], exact[index]),
                    "baseline_oracle_mismatches": mismatches(plan.output[pos], exact[index]),
                })
            results.append({"m": m, "offset": offset, "checks": checks,
                            "baseline_us": timing(baseline), "candidate_us": timing(candidate),
                            "stock_us": timing(library)})
    return results


def controls():
    x = torch.zeros((4, 2048), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((128, 2048), dtype=torch.bfloat16, device="cuda")
    for row, pos in enumerate(((0, 1, 2), (0, 64, 128), (0, 192, 384), (0, 255, 2047))):
        x[row, list(pos)] = torch.tensor([2**30, 1, -(2**30)], dtype=x.dtype, device=x.device)
    plan = PreparedProjection(Descriptor(Arithmetic.GROUP2, 128, 2048), w, len(x))
    out = torch.empty_like(plan.output)
    launch_k128(x, w, out)
    return {"baseline": words(plan.run(x)[:, 0].contiguous()), "candidate": words(out[:, 0].contiguous()),
            "exact": [0x3F80] * len(x)}


def stress():
    rng = torch.Generator().manual_seed(19481)
    n = 256
    records = []

    def wide_values(shape):
        exponent = torch.randint(-35, 36, shape, generator=rng)
        values = torch.randn(shape, generator=rng)
        return torch.ldexp(values, exponent).bfloat16()

    for k in (2048, 4096, 8192):
        for offset in (0, 1):
            weights = offset_copy(wide_values((n, k)), offset)
            descriptor = Descriptor(Arithmetic.GROUP2, n, k)
            for m in (1, 8, 129, 1418):
                x = offset_copy(wide_values((m, k)), offset)
                old = PreparedProjection(descriptor, weights, m)
                new = torch.empty_like(old.output)
                baseline = old.run(x)
                launch_k128(x, weights, new)
                order = torch.randperm(m, generator=rng).cuda()
                original = new.clone()
                x.copy_(x[order])
                launch_k128(x, weights, new)
                records.append({
                    "m": m, "k": k, "n": n, "offset": offset,
                    "baseline_mismatches": mismatches(original, baseline),
                    "permutation_mismatches": mismatches(new[torch.argsort(order)], original),
                })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--stress-only", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if args.stress_only:
        print(json.dumps({"controls": controls(), "stress": stress()}, indent=2))
        return
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    experiment = {"controls": controls(), "panels": {}}
    for suffix, lo, hi in (
        ("4.attn_hyper_connection.input_mix_weight_down.weight", 0, 256),
        ("3.mlp_hyper_connection.input_mix_weight_down.weight", 0, 256),
        ("0.linear_attn.out_proj.weight", 0, 2048),
        ("3.self_attn.indexer.index_qk_proj.weight", 0, 640),
        ("3.mlp.shared_expert.gate_proj.weight", 0, 512),
    ):
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            w = shard.get_slice(name)[lo:hi].contiguous()
        experiment["panels"][suffix] = {"shape": list(w.shape), "weight_sha256": fingerprint(w),
                                          "records": panel(w)}
    print(json.dumps(experiment, indent=2))


if __name__ == "__main__":
    main()
