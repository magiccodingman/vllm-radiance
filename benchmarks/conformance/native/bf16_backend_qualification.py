"""Qualify prepared BF16 projection policies against shared checkpoint fixtures."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from bf16_experimental_backend import PreparedProjection
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint, mismatches
from bf16_wmma_prefill_qualification import ROWS, offset_copy
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor, Schedule
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def controls():
    n, k = 128, 2048
    x = torch.zeros((5, k), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((n, k), dtype=x.dtype, device=x.device)
    x[0, [0, 1, 2]] = torch.tensor([2**30, 1, -(2**30)], dtype=x.dtype, device=x.device)
    x[1, [0, 128, 256]] = torch.tensor([2**80, 1, -(2**80)], dtype=x.dtype, device=x.device)
    x[2, :2] = torch.tensor([1, 2**-8], dtype=x.dtype, device=x.device)
    x[3, :2] = torch.tensor([1, 3 * 2**-8], dtype=x.dtype, device=x.device)
    x[4, 0] = float("nan")
    result = {}
    for mode in Arithmetic:
        plan = PreparedProjection(Descriptor(mode, n, k), w, len(x))
        if plan.descriptor.rejection_word is None:
            valid = x[:4].contiguous()
            plan = PreparedProjection(plan.descriptor, w, len(valid))
        else:
            valid = x
        result[mode.value] = words(plan.run(valid)[:, 0].contiguous())
    expected = {
        Arithmetic.EXACT_TILED.value: [0x3F80, 0x3F80, 0x3F80, 0x3F82, 0x7FC0],
        Arithmetic.EXACT_FUSED.value: [0x3F80, 0x7FC0, 0x3F80, 0x3F82, 0x7FC0],
    }
    for mode, truth in expected.items():
        if result[mode] != truth:
            raise AssertionError(f"wrong exact or rejected control: {mode} {result[mode]}")
    return result


def check_panel(weight, phase, index):
    n, k = weight.shape
    rng = torch.Generator().manual_seed(120703 + index)
    focal = torch.randn((2, k), generator=rng).bfloat16()
    focal[1, 1::2] *= 2**-10
    weight_words = words(weight)
    oracle = [[exact_dot_bf16(row, col) for col in weight_words] for row in words(focal)]
    results = []
    policies = tuple(Arithmetic) if phase == "all" else (
        (Arithmetic.EXACT_TILED, Arithmetic.EXACT_FUSED) if phase == "exact"
        else (Arithmetic.DUAL, Arithmetic.GROUP2)
    )
    schedules = [(policy, Schedule.ESTABLISHED) for policy in policies]
    if Arithmetic.GROUP2 in policies and (n, k) == (256, 8192):
        schedules.append((Arithmetic.GROUP2, Schedule.HC_K128_ALIGNED))
    focal_gpu = focal.cuda()
    for policy, schedule in schedules:
        descriptor = Descriptor(policy, n, k)
        for offset, sizes in ((0, ROWS), (1, (8, 512, 1418))):
            if offset and schedule is Schedule.HC_K128_ALIGNED:
                continue
            weights = offset_copy(weight, offset)
            solo = PreparedProjection(descriptor, weights, 1, schedule=schedule)
            base = [words(solo.run(row[None])[0]) for row in focal_gpu]
            for m in sizes:
                try:
                    descriptor.workspace_bytes(m)
                except ValueError as error:
                    results.append({"policy": policy.value, "schedule": schedule.value,
                                    "m": m, "offset": offset, "not_admitted": str(error)})
                    continue
                peer_rng = torch.Generator().manual_seed(790002 + m)
                cpu_inputs = torch.randn((m, k), generator=peer_rng).bfloat16()
                x = offset_copy(cpu_inputs, offset)
                plan = PreparedProjection(descriptor, weights, m, schedule=schedule)
                stock_output = torch.empty_like(plan.output)

                def run():
                    plan.run(x)

                def stock():
                    torch.mm(x, weights.T, out=stock_output)

                run()
                stock()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run()
                stock_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(stock_graph):
                    stock()
                order = torch.randperm(m, generator=peer_rng).cuda()
                inverse = torch.argsort(order)
                checks = []
                for index_, row in enumerate(focal):
                    pos = 0 if index_ == 0 else m - 1
                    cpu_inputs[pos].copy_(row)
                    x.copy_(cpu_inputs)
                    run()
                    initial = plan.output.clone()
                    row_words = words(initial[pos])
                    stock()
                    stock_words = words(stock_output[pos])
                    x.copy_(x[order])
                    graph.replay()
                    permutation = mismatches(plan.output[inverse], initial)
                    x.copy_(cpu_inputs)
                    graph.replay()
                    replay = mismatches(plan.output, initial)
                    rejected = descriptor.rejection_word
                    differences = sum(a != b and a != rejected for a, b in zip(row_words, oracle[index_], strict=True))
                    checks.append({
                        "case": index_, "position": pos, "oracle_errors": differences,
                        "focal_rejected": row_words.count(rejected),
                        "all_rejected": int((initial.view(torch.int16) == rejected).sum()) if rejected is not None else 0,
                        "stock_errors": sum(a != b for a, b in zip(stock_words, oracle[index_], strict=True)),
                        "batch_errors": sum(a != b for a, b in zip(row_words, base[index_], strict=True)),
                        "permutation_errors": permutation, "replay_errors": replay,
                    })
                results.append({
                    "policy": policy.value, "schedule": schedule.value, "m": m, "offset": offset,
                    "explicit_workspace_bytes": plan.workspace_bytes,
                    "eager_ms": ms(run), "stock_eager_ms": ms(stock),
                    "graph_ms": ms(graph.replay), "stock_graph_ms": ms(stock_graph.replay),
                    "checks": checks,
                })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--phase", choices=("all", "exact", "approximate"), default="all")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    payload = {"phase": args.phase, "controls": controls(), "panels": {}}
    for idx, suffix in enumerate((
        "4.attn_hyper_connection.input_mix_weight_down.weight",
        "0.linear_attn.out_proj.weight",
        "3.self_attn.indexer.index_qk_proj.weight",
        "3.mlp.shared_expert.gate_proj.weight",
    )):
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            weights = shard.get_tensor(name)
        payload["panels"][suffix] = {"shape": list(weights.shape), "weight_sha256": fingerprint(weights),
                                     "records": check_panel(weights, args.phase, idx)}
    print(json.dumps(payload, indent=2))
    if any(c["batch_errors"] or c["permutation_errors"] or c["replay_errors"]
           or (r["policy"].startswith("exact") and c["oracle_errors"])
           for p in payload["panels"].values() for r in p["records"] for c in r.get("checks", ())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
