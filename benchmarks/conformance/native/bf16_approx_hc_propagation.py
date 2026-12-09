"""Trace approximate WMMA projection differences through a controlled BF16 HC subgraph."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_dual_wmma_prefill import launch
from bf16_experimental_backend import PreparedProjection
from bf16_invariance_propagation import deltas, fingerprint, read_weight
from invariant_bf16_screen import words
from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor, Schedule
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


def panel(down_cpu, up_cpu, *, prepared=False):
    down, up = down_cpu.cuda(), up_cpu.cuda()
    n, k = down.shape
    rng = torch.Generator().manual_seed(582379)
    focals = torch.randn((12, k), generator=rng).bfloat16()
    focals[0].abs_()
    focals[1, 1::2] *= 2**-11
    focals[2, :k // 2] = 0
    operands = words(down_cpu)
    truth = [[exact_dot_bf16(row, col) for col in operands] for row in words(focals)]
    exact = torch.tensor(truth, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    peer_batch = torch.randn((1418, k), generator=rng).bfloat16().cuda()
    focus_pos = torch.linspace(0, 1417, len(focals)).long().cuda()
    peer_batch[focus_pos] = focals.cuda()
    candidate = torch.empty((1418, n), device="cuda", dtype=torch.bfloat16)

    def propagate(values):
        # Keep the downstream dispatch fixed at M1 for all alternatives.
        return torch.stack([torch.nn.functional.linear(torch.nn.functional.silu(v[None]), up)[0]
                            for v in values])

    exact_up = propagate(exact)
    stock_values = torch.mm(peer_batch, down.T)[focus_pos]
    report = {"stock_projection": deltas(stock_values, exact),
              "stock_downstream": deltas(propagate(stock_values), exact_up), "candidates": {}}
    if prepared:
        report["private_stock_conflicts"] = [
            {"row": row, "column": col, "stock": got, "exact": wanted}
            for row, (observed, reference) in enumerate(zip(words(stock_values), truth, strict=True))
            for col, (got, wanted) in enumerate(zip(observed, reference, strict=True))
            if got != wanted
        ]
        for policy, schedule in (
            *((policy, Schedule.ESTABLISHED) for policy in Arithmetic),
            (Arithmetic.GROUP2, Schedule.HC_K128_ALIGNED),
        ):
            descriptor = Descriptor(policy, n, k)
            solo = PreparedProjection(descriptor, down, 1, schedule=schedule)
            plan = PreparedProjection(descriptor, down, len(peer_batch), schedule=schedule)
            eager = plan.run(peer_batch)[focus_pos]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.run(peer_batch)
            graph.replay()
            mixed = plan.output[focus_pos]
            singles = torch.cat([solo.run(row[None]).clone() for row in focals.cuda()])
            report["candidates"][policy.value + "/" + schedule.value] = {
                "projection_vs_exact": deltas(mixed, exact),
                "downstream_vs_exact": deltas(propagate(mixed), exact_up),
                "projection_solo_vs_mixed": deltas(singles, mixed),
                "projection_graph_vs_eager": deltas(mixed, eager),
                "projection_sha256": fingerprint(mixed),
            }
        return report
    for mode in ("dual", "neumaier", "group2", "group4", "group8"):
        launch(mode, peer_batch, down, candidate, 128)
        mixed = candidate[focus_pos]
        solo = torch.empty((1, n), device="cuda", dtype=torch.bfloat16)
        solo_results = []
        for focal in focals.cuda():
            launch(mode, focal[None], down, solo, 128)
            solo_results.append(solo[0].clone())
        report["candidates"][mode] = {
            "projection_vs_exact": deltas(mixed, exact),
            "downstream_vs_exact": deltas(propagate(mixed), exact_up),
            "projection_solo_vs_mixed": deltas(torch.stack(solo_results), mixed),
            "projection_sha256": fingerprint(mixed),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid:
        raise SystemExit("expected physical GPU UUID mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    result = {}
    for prefix in ("3.mlp_hyper_connection", "4.attn_hyper_connection"):
        name = "model.language_model.layers." + prefix
        down = read_weight(root, index, name + ".input_mix_weight_down.weight")
        up = read_weight(root, index, name + ".input_mix_weight_up.weight")
        if down.shape != (256, 8192) or up.shape != (8192, 256):
            raise ValueError("unsupported HC descriptor")
        result[prefix] = {"down_sha256": fingerprint(down), "up_sha256": fingerprint(up),
                          **panel(down, up, prepared=args.prepared)}
    print(json.dumps(result, indent=2))
    if any(c["projection_solo_vs_mixed"]["changed_words"]
           or c.get("projection_graph_vs_eager", {}).get("changed_words", 0)
           for r in result.values() for c in r["candidates"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
