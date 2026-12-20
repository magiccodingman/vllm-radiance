"""Screen a fixed two-accumulator BF16 WMMA prefill contract."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from bf16_integer_tiles import ms
from invariant_bf16_screen import project, words
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


@triton.jit
def dual_project(x, w, y, m, n: tl.constexpr, k: tl.constexpr, bm: tl.constexpr,
                 bn: tl.constexpr, bk: tl.constexpr):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    lanes = tl.arange(0, bk)
    first = tl.full((bm, bn), 0, tl.float32)
    second = tl.full((bm, bn), 0, tl.float32)
    for start in range(k // (2 * bk)):
        a0 = start * bk + lanes
        a1 = a0 + k // 2
        left0 = tl.load(x + rows[:, None] * k + a0[None, :], rows[:, None] < m, other=0)
        left1 = tl.load(x + rows[:, None] * k + a1[None, :], rows[:, None] < m, other=0)
        right0 = tl.load(w + cols[None, :] * k + a0[:, None])
        right1 = tl.load(w + cols[None, :] * k + a1[:, None])
        first = tl.dot(left0, right0, first)
        second = tl.dot(left1, right1, second)
    tl.store(y + rows[:, None] * n + cols[None, :], first + second, rows[:, None] < m)


@triton.jit
def grouped_project(x, w, y, m, n: tl.constexpr, k: tl.constexpr, bn: tl.constexpr,
                    group: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    lanes = tl.arange(0, 64)
    total = tl.full((64, bn), 0, tl.float32)
    correction = tl.full((64, bn), 0, tl.float32)
    for block in range(k // (64 * group)):
        subtotal = tl.full((64, bn), 0, tl.float32)
        for inner in tl.range(0, group, loop_unroll_factor=1):
            indices = (block * group + inner) * 64 + lanes
            left = tl.load(x + rows[:, None] * k + indices[None, :], rows[:, None] < m, other=0)
            right = tl.load(w + cols[None, :] * k + indices[:, None])
            subtotal = tl.dot(left, right, subtotal)
        updated = total + subtotal
        correction += tl.where(tl.abs(total) >= tl.abs(subtotal),
                               (total - updated) + subtotal, (subtotal - updated) + total)
        total = updated
    tl.store(y + rows[:, None] * n + cols[None, :], total + correction, rows[:, None] < m)


def launch(mode, x, w, y, width):
    m, k = x.shape
    n = w.shape[0]
    grid = (triton.cdiv(m, 64), n // width)
    warps = 4 if width == 64 else 8
    options = {"num_warps": warps, "enable_fp_fusion": False}
    if mode == "dual":
        dual_project[grid](x, w, y, m, n, k, 64, width, 64, **options)
    elif mode.startswith("group"):
        group = int(mode.removeprefix("group"))
        if k % (64 * group):
            raise ValueError("K must be divisible by the fixed compensation group")
        grouped_project[grid](x, w, y, m, n, k, width, group, num_stages=1, **options)
    else:
        project[grid](x, w, y, m, n, k, width, 64, 2 if mode == "neumaier" else 0, 64, **options)


def differences(actual, expected):
    return sum(a != b for a, b in zip(actual, expected, strict=True))


def controls(modes):
    x = torch.zeros((3, 512), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((64, 512), device="cuda", dtype=x.dtype)
    x[0, [0, 1, 2]] = torch.tensor([2**30, 1, -(2**30)], device="cuda", dtype=x.dtype)
    x[1, [0, 64, 128]] = x[0, :3]
    x[2, [0, 192, 384]] = x[0, :3]
    result = torch.empty((3, 64), device="cuda", dtype=x.dtype)
    out = {}
    for mode in modes:
        launch(mode, x, w, result, 64)
        out[mode] = [value[0] for value in words(result)]
    return {"exact": [0x3F80] * 3, "observed": out}


def panel(weight, rows, modes, seed):
    weight_gpu = weight.cuda()
    n, k = weight.shape
    rng = torch.Generator().manual_seed(seed)
    focal_rows = torch.randn((4, k), generator=rng).bfloat16()
    focal_rows[1].abs_()
    focal_rows[2, 1::2] *= 2**-9
    focal_rows[3, :k // 2] = 0
    weight_words = words(weight)
    exact = [[exact_dot_bf16(row, col) for col in weight_words] for row in words(focal_rows)]
    focal_gpu = focal_rows.cuda()
    result = []
    for width in (64, 128):
        for mode in modes:
            solo = torch.empty((1, n), device="cuda", dtype=weight.dtype)
            base = []
            for focal in focal_gpu:
                launch(mode, focal[None], weight_gpu, solo, width)
                base.append(words(solo[0]))
            for m in rows:
                peers = torch.Generator().manual_seed(seed + m)
                x = torch.randn((m, k), generator=peers).to(device="cuda", dtype=weight.dtype)
                out = torch.empty((m, n), device=x.device, dtype=x.dtype)
                stock = torch.empty_like(out)

                def work():
                    launch(mode, x, weight_gpu, out, width)

                def library():
                    torch.mm(x, weight_gpu.T, out=stock)

                work()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    work()
                checks = []
                for chosen in sorted({0, m // 2, m - 1}):
                    for i, focal in enumerate(focal_gpu):
                        x[chosen].copy_(focal)
                        graph.replay()
                        graph_words = words(out[chosen])
                        work()
                        sample = words(out[chosen])
                        library()
                        checks.append({
                            "position": chosen, "case": i,
                            "oracle_errors": differences(sample, exact[i]),
                            "stock_errors": differences(words(stock[chosen]), exact[i]),
                            "invariance_errors": differences(sample, base[i]),
                            "graph_errors": differences(sample, graph_words),
                        })
                result.append({"width": width, "mode": mode, "m": m,
                               "seconds_per_batch": [v / 1000 for v in ms(work)],
                               "stock_seconds_per_batch": [v / 1000 for v in ms(library)],
                               "checks": checks})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--grouped", action="store_true")
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid:
        raise SystemExit("expected physical GPU UUID mask")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected exactly one gfx1201 device")
    root = args.checkpoint_root
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    descriptors = {
        "4.attn_hyper_connection.input_mix_weight_down.weight": (0, 256, (1, 32, 128, 512, 1418)),
        "0.linear_attn.out_proj.weight": (0, 256, (1, 128, 512, 1418)),
        "3.self_attn.indexer.index_qk_proj.weight": (512, 640, (1, 128, 512, 1418)),
        "3.mlp.shared_expert.gate_proj.weight": (0, 256, (1, 128, 512, 1418)),
    }
    modes = ("dual", "neumaier", "group2", "group4", "group8") if args.grouped else ("linear", "dual", "neumaier")
    seed = 492841 if args.grouped else 84182
    result = {"controls": controls(modes), "seed": seed, "panels": {}}
    for suffix, (lo, hi, sizes) in descriptors.items():
        name = "model.language_model.layers." + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            w = shard.get_slice(name)[lo:hi].contiguous()
        if w.dtype != torch.bfloat16 or w.shape[1] not in (2048, 4096, 8192):
            raise ValueError("unsupported checkpoint projection")
        result["panels"][suffix] = {
            "shape": list(w.shape), "sha256": hashlib.sha256(w.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "cases": panel(w, sizes, modes, seed),
        }
    print(json.dumps(result, indent=2))
    if any(c["invariance_errors"] or c["graph_errors"]
           for p in result["panels"].values() for r in p["cases"] for c in r["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
