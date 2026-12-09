"""Repeatability and matched timing for fixed approximate WMMA descriptors."""

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from bf16_dual_wmma_prefill import launch
from bf16_invariance_propagation import fingerprint, mismatches
from invariant_bf16_screen import timing, words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


ROWS = (1, 2, 4, 8, 32, 128, 256, 512, 1418)
CANDIDATES = (("dual", 128), ("group2", 64))


def offset_copy(source, offset):
    destination = torch.empty(source.numel() + offset, device="cuda", dtype=source.dtype)
    view = destination[offset:].view(source.shape)
    view.copy_(source)
    return view


def panel(weights, aligned):
    n, k = weights.shape
    seed = 736759
    rng = torch.Generator().manual_seed(seed)
    focal = torch.randn((3, k), generator=rng).bfloat16()
    focal[1, 1::2] *= 2**-11
    focal[2, :k // 2] = 0
    weights_words = words(weights)
    exact = [[exact_dot_bf16(row, col) for col in weights_words] for row in words(focal)]
    exact_gpu = torch.tensor(exact, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    out = []
    for mode, width in CANDIDATES:
        weights_gpu = offset_copy(weights, 0 if aligned else 1)
        solo = torch.empty((1, n), device="cuda", dtype=weights.dtype)
        baseline = []
        for row in focal.cuda():
            launch(mode, row[None], weights_gpu, solo, width)
            baseline.append(solo[0].clone())
        baseline = torch.stack(baseline)
        for m in ((512, 1418) if aligned else ROWS):
            # Use identical initial peer bytes and permutation across alternatives.
            peers = torch.Generator().manual_seed(seed + m)
            cpu = torch.randn((m, k), generator=peers).bfloat16()
            x = offset_copy(cpu, 0 if aligned else (m % 16) + 1)
            y = torch.empty((m, n), device=x.device, dtype=x.dtype)
            stock_y = torch.empty_like(y)

            def candidate():
                launch(mode, x, weights_gpu, y, width)

            def stock():
                torch.mm(x, weights_gpu.T, out=stock_y)

            candidate()
            stock()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                candidate()
            library_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(library_graph):
                stock()
            order = torch.randperm(m, generator=peers)
            inverse = torch.argsort(order).cuda()
            checks = []
            for case, row in enumerate(focal):
                pos = (0, m // 2, m - 1)[case]
                cpu[pos].copy_(row)
                x.copy_(cpu)
                candidate()
                original = y.clone()
                stock()
                initial_exact = mismatches(y[pos], exact_gpu[case])
                stock_exact = mismatches(stock_y[pos], exact_gpu[case])
                displacement = mismatches(y[pos], baseline[case])
                x.copy_(cpu[order])
                graph.replay()
                permutation = mismatches(y[inverse], original)
                x.copy_(cpu)
                graph_errors = 0
                for _ in range(4):
                    graph.replay()
                    graph_errors += mismatches(y, original)
                checks.append({"case": case, "position": pos, "oracle_errors": initial_exact,
                               "stock_errors": stock_exact, "batch_errors": displacement,
                               "permutation_errors": permutation, "repeat_graph_errors": graph_errors})
            out.append({"mode": mode, "width": width, "m": m, "checks": checks,
                        "eager_us": timing(candidate), "stock_eager_us": timing(stock),
                        "graph_us": timing(graph.replay), "stock_graph_us": timing(library_graph.replay),
                        "explicit_candidate_workspace_bytes": 0})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--scope", choices=("small", "wide"), required=True)
    parser.add_argument("--aligned", action="store_true", help="repeat only the large-M panels at aligned addresses")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid:
        raise SystemExit("expected physical GPU UUID mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    groups = {
        "small": (
            ("4.attn_hyper_connection.input_mix_weight_down.weight", 0, 256),
            ("3.mlp_hyper_connection.input_mix_weight_down.weight", 0, 256),
            ("3.self_attn.indexer.index_qk_proj.weight", 512, 640),
            ("3.mlp.shared_expert.gate_proj.weight", 0, 512),
        ),
        "wide": (
            ("0.linear_attn.out_proj.weight", 0, 2048),
            ("3.self_attn.indexer.index_qk_proj.weight", 0, 640),
        ),
    }
    payload = {"scope": args.scope, "aligned": args.aligned, "panels": {}}
    for suffix, begin, end in groups[args.scope]:
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            weight = shard.get_slice(name)[begin:end].contiguous()
        if weight.dtype != torch.bfloat16 or weight.shape[1] not in (2048, 4096, 8192):
            raise ValueError("unsupported checkpoint weight")
        payload["panels"][f"{suffix}[{begin}:{end}]"] = {
            "shape": list(weight.shape), "weight_sha256": fingerprint(weight), "records": panel(weight, args.aligned),
        }
    print(json.dumps(payload, indent=2))
    if any(c["batch_errors"] or c["permutation_errors"] or c["repeat_graph_errors"]
           for p in payload["panels"].values() for r in p["records"] for c in r["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
