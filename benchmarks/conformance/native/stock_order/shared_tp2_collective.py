"""Replay canonical shared-down shards through a real two-R9700 collective."""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.functional import linear

from qsa_exact_operation_panel import digest
from selective_fp64_device import round_interval, scalar_projection
from shared_down_replay import load_operand
from tp1_projection_screen import read_projection_weight
from verifier_projection_panel import capture_projection_graph
from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms


def certify(rows, weight):
    result, audit = certify_fp64_bf16_projection(rows, weight)
    if audit["failed_coordinates"]:
        raise ValueError("uncertified shared collective reference")
    return result


def swap(rows):
    return torch.cat((rows[128:], rows[:128]))


def differences(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def run_rank(rank, model, captures, receipt, output):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    if torch.cuda.device_count() != 2 or not torch.cuda.get_device_properties(rank).gcnArchName.startswith("gfx1201"):
        raise ValueError("expected two visible gfx1201 devices")
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=(output / "rendezvous").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=45), device_id=device)
    try:
        index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        hashes = json.loads(receipt.read_text())["fixture_sha256"]
        inputs, activation = (load_operand(captures, hashes, "focal-first", stage, layer=18)
                              for stage in ("input", "activation"))
        other = load_operand(captures, hashes, "focal-last", "activation", layer=18)
        if activation.shape != (256, 512) or inputs.shape != (256, 2048) or digest(activation) != digest(swap(other)):
            raise ValueError("collective operands failed owner custody")
        operands = [value.contiguous() for value in activation.split(256, dim=1)]
        rows = operands[rank].to(device)
        results = []
        for layer in (0, 4, 18, 39):
            prefix = f"model.language_model.layers.{layer}.mlp"
            weight = read_projection_weight(model, index, prefix + ".shared_expert.down_proj.weight")
            gate = read_projection_weight(model, index, prefix + ".shared_expert_gate.weight")
            if weight.shape != (2048, 512) or gate.shape != (1, 2048):
                raise ValueError("collective checkpoint descriptor changed")
            shards = [value.contiguous() for value in weight.split(256, dim=1)]
            w = shards[rank].to(device)
            w64 = w.double()
            gate_cpu = certify(inputs, gate)
            gate_exact = scalar_projection(inputs.to(device), gate.to(device))
            if digest(gate_exact) != digest(gate_cpu):
                raise ValueError("replicated gate changed against independent reference")
            gate_value = torch.sigmoid(gate_exact)
            gate_ref = torch.sigmoid(gate_cpu.to(device))
            local = [certify(x, y).to(device) for x, y in zip(operands, shards, strict=True)]
            # Build the BF16 sum on each rank without calling the measured collective.
            expected = local[0] * gate_ref + local[1] * gate_ref

            def exact(x):
                center = linear(x.double(), w64)
                return round_interval(center, torch.zeros_like(center))[0]

            def stock(x):
                return rocm_unquantized_gemm_impl(x, w, None)

            def reduced(project, x, scalar):
                value = project(x) * scalar
                dist.all_reduce(value)
                return value

            orig = reduced(exact, rows, gate_value)
            reversed_result = swap(reduced(exact, swap(rows), swap(gate_value)))
            stock_orig = reduced(stock, rows, gate_value)
            stock_reversed = swap(reduced(stock, swap(rows), swap(gate_value)))
            local_errors = differences(exact(rows), local[rank])
            if local_errors or differences(orig, expected) or differences(reversed_result, expected):
                raise ValueError("live collective candidate differs from independent BF16 composition")

            static_gate = gate_value.clone()
            graph, static, graph_output = capture_projection_graph(
                rows.clone(), lambda x: reduced(exact, x, static_gate), None)
            graph.replay()
            initial = differences(graph_output, expected)
            static.copy_(swap(rows))
            static_gate.copy_(swap(gate_value))
            graph.replay()
            changed = differences(graph_output, swap(expected))
            static.copy_(rows)
            static_gate.copy_(gate_value)
            graph.replay()
            restored = differences(graph_output, expected)
            if initial or changed or restored:
                raise ValueError("live collective graph replay failed")
            results.append(dict(layer=layer, rank=rank, local_errors=local_errors,
                                reduced_reference_sha256=digest(expected), actual_sha256=digest(orig),
                                stock_order_differences=differences(stock_orig, stock_reversed),
                                graph_errors=[initial, changed, restored],
                                eager_exact_ms=warm_gpu_median_ms(lambda: reduced(exact, rows, gate_value)),
                                eager_stock_ms=warm_gpu_median_ms(lambda: reduced(stock, rows, gate_value)),
                                graph_exact_ms=warm_gpu_median_ms(graph.replay)))
            # Release captured collective work on both ranks before process group teardown.
            torch.cuda.synchronize(device)
            dist.barrier()
            graph.reset()
            dist.barrier()
            print(f"rank {rank}: released layer {layer} collective graph", flush=True)
        (output / f"rank{rank}.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        print(f"rank {rank}: destroying process group", flush=True)
        dist.destroy_process_group()
        print(f"rank {rank}: destroyed process group", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "captures", "receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    mp.spawn(run_rank, args=(args.model, args.captures, args.receipt, args.output), nprocs=2)
