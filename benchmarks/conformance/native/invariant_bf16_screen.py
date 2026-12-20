"""Single-device synthetic screen for two fixed-order BF16 GEMM candidates."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


@triton.jit
def project(x, w, y, m, n: tl.constexpr, k: tl.constexpr, tile_n: tl.constexpr, tile_k: tl.constexpr,
            compensated: tl.constexpr, tile_m: tl.constexpr):
    rows = tl.program_id(0) * tile_m + tl.arange(0, tile_m)
    cols = tl.program_id(1) * tile_n + tl.arange(0, tile_n)
    acc = tl.full((tile_m, tile_n), 0, tl.float32)
    correction = tl.full((tile_m, tile_n), 0, tl.float32)
    for block in range(k // tile_k):
        inner = block * tile_k + tl.arange(0, tile_k)
        a = tl.load(x + rows[:, None] * k + inner[None, :], rows[:, None] < m, other=0)
        b = tl.load(w + cols[None, :] * k + inner[:, None])
        if compensated == 2:
            partial = tl.dot(a, b)
            updated = acc + partial
            correction += tl.where(tl.abs(acc) >= tl.abs(partial),
                                   (acc - updated) + partial, (partial - updated) + acc)
            acc = updated
        elif compensated == 1:
            partial = tl.dot(a, b)
            adjusted = partial - correction
            updated = acc + adjusted
            correction = (updated - acc) - adjusted
            acc = updated
        else:
            acc = tl.dot(a, b, acc)
    if compensated == 2:
        acc += correction
    tl.store(y + rows[:, None] * n + cols[None, :], acc, rows[:, None] < m)


@triton.jit
def split_project(x, w, partial, m, n: tl.constexpr, k: tl.constexpr, splits: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    split = tl.program_id(2)
    acc = tl.full((16, 16), 0, tl.float32)
    for block in range(k // (splits * 32)):
        indices = split * (k // splits) + block * 32 + tl.arange(0, 32)
        a = tl.load(x + rows[:, None] * k + indices[None, :], rows[:, None] < m, other=0)
        b = tl.load(w + cols[None, :] * k + indices[:, None])
        acc = tl.dot(a, b, acc)
    destination = (split * m + rows[:, None]) * n + cols[None, :]
    tl.store(partial + destination, acc, rows[:, None] < m)


@triton.jit
def merge_splits(partial, output, count, splits: tl.constexpr):
    offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0, tl.float32)
    for split in tl.static_range(splits):
        acc += tl.load(partial + split * count + offsets, offsets < count, other=0)
    tl.store(output + offsets, acc, offsets < count)


def launch(x, w, y, compensated, tile_n=16, workspace=None):
    m, k = x.shape
    n = w.shape[0]
    if workspace is not None:
        splits = workspace.shape[0]
        split_project[(triton.cdiv(m, 16), n // 16, splits)](
            x, w, workspace, m, n, k, splits, num_warps=1,
        )
        merge_splits[(triton.cdiv(m * n, 256),)](workspace, y, m * n, splits)
        return
    project[(triton.cdiv(m, 16), n // tile_n)](
        x, w, y, m, n, k, tile_n, 32, compensated, 16, num_warps=tile_n // 16, enable_fp_fusion=False,
    )


def timing(operation):
    for _ in range(8):
        operation()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(30):
            operation()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / 30)
    return sorted(samples)


def words(tensor):
    return (tensor.cpu().view(torch.int16).to(torch.int32) & 65535).tolist()


def screen(k, n, tile_n, splits=0):
    generator = torch.Generator().manual_seed(778)
    row = torch.randn(k, generator=generator).to(torch.bfloat16)
    held = torch.randn(k, generator=generator).to(torch.bfloat16)
    weights = torch.randn((n, k), generator=generator).to(torch.bfloat16)
    row_words = words(row)
    exact = [exact_dot_bf16(row_words, column) for column in words(weights)]
    weight = weights.to("cuda")
    results = []
    stock_solo = words(torch.nn.functional.linear(row[None].to("cuda"), weight)[0])
    for compensated in ((0,) if splits else (0, 1, 2)):
        solo = torch.empty((1, n), device="cuda", dtype=torch.bfloat16)
        solo_workspace = torch.empty((splits, 1, n), device="cuda") if splits else None
        launch(row[None].to("cuda"), weight, solo, compensated, tile_n, solo_workspace)
        solo_words = words(solo[0])
        for m in (1, 2, 4, 8, 32, 1418):
            x = torch.randn((m, k), generator=generator).to(device="cuda", dtype=torch.bfloat16)
            output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            stock = torch.empty_like(output)
            workspace = torch.empty((splits, m, n), device="cuda") if splits else None
            def linear():
                torch.mm(x, weight.T, out=stock)

            launch(x, weight, output, compensated, tile_n, workspace)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(x, weight, output, compensated, tile_n, workspace)

            for pos in sorted({0, m // 2, m - 1}):
                x[pos].copy_(row)
                launch(x, weight, output, compensated, tile_n, workspace)
                eager = words(output[pos])
                x[pos].copy_(held)
                graph.replay()
                if words(output[pos]) == eager:
                    raise AssertionError("changed-input negative control failed")
                x[pos].copy_(row)
                graph.replay()
                replay = words(output[pos])
                linear()
                results.append({
                    "compensated": compensated, "m": m, "position": pos,
                    "batch_differences": sum(a != b for a, b in zip(eager, solo_words, strict=True)),
                    "exact_ref_differences": sum(a != b for a, b in zip(eager, exact, strict=True)),
                    "graph_differences": sum(a != b for a, b in zip(replay, eager, strict=True)),
                    "stock_geometry_differences": sum(
                        a != b for a, b in zip(words(stock[pos]), stock_solo, strict=True)
                    ),
                })
                if pos == 0:
                    results[-1]["candidate_us"] = timing(lambda: launch(x, weight, output, compensated, tile_n, workspace))
                    results[-1]["stock_us"] = timing(linear)
    return {"k": k, "n": n, "tile_n": tile_n, "splits": splits, "comparisons": results}


def cancellation_control():
    """Place small and opposing large products in separate K tiles."""
    weight = torch.ones((16, 128), dtype=torch.bfloat16)
    x = torch.zeros((1, 128), dtype=torch.bfloat16)
    x[0, 0] = 2**30
    x[0, 32] = 1
    x[0, 64] = -(2**30)
    exact = exact_dot_bf16(words(x[0]), words(weight[0]))
    x, weight = x.cuda(), weight.cuda()
    output = torch.empty((1, 16), device="cuda", dtype=torch.bfloat16)
    actual = {}
    for compensated in (0, 1, 2):
        launch(x, weight, output, compensated)
        actual[str(compensated)] = words(output[0])[0]
    return {"exact_bf16_word": exact, "candidate_bf16_words": actual}


def checkpoint_control(root):
    """Use real checkpoint weights and synthetic activations; preserve weight identity."""
    from safetensors import safe_open

    prefix = "model.language_model.layers."
    names = [
        "3.mlp_hyper_connection.input_mix_weight_down.weight",
        "4.attn_hyper_connection.input_mix_weight_down.weight",
        "0.linear_attn.out_proj.weight",
        "3.self_attn.q_proj.weight",
        "3.mlp.shared_expert.gate_proj.weight",
    ]
    index_file = root / "model.safetensors.index.json"
    index_bytes = index_file.read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    generator = torch.Generator().manual_seed(1847)
    rows = []
    for suffix in names:
        name = prefix + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as safe:
            # Bound the panel to the first 256 output channels of each matrix.
            weights = safe.get_slice(name)[:256, :].contiguous()
        if weights.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 weights for {name}")
        weight_hash = hashlib.sha256(weights.view(torch.uint8).numpy().tobytes()).hexdigest()
        weight = weights.cuda()
        n, k = weights.shape
        x = torch.randn((1418, k), generator=generator).to(device="cuda", dtype=torch.bfloat16)
        peers = (0, 31, 700, 1417)
        mixed_stock = torch.nn.functional.linear(x, weight)
        candidate_y = torch.empty_like(mixed_stock)
        candidate_solo = torch.empty_like(mixed_stock[:1])
        weight_words = words(weights)
        exact = {}
        for pos in peers:
            raw = words(x[pos])
            exact[pos] = [exact_dot_bf16(raw, column) for column in weight_words]
        for mode in (0, 2):
            launch(x, weight, candidate_y, mode)
            for pos in peers:
                activation = x[pos:pos + 1]
                solo_stock = words(torch.nn.functional.linear(activation, weight)[0])
                frozen_stock = words(mixed_stock[pos])
                launch(activation, weight, candidate_solo, mode)
                solo = words(candidate_solo[0])
                mixed = words(candidate_y[pos])
                rows.append({
                    "tensor": name, "weight_sha256": weight_hash, "mode": mode,
                    "n": n, "k": k, "position": pos,
                    "stock_geometry_differences": sum(a != b for a, b in zip(solo_stock, frozen_stock, strict=True)),
                    "stock_geometry_witnesses": [
                        {"index": i, "solo": a, "mixed": b, "exact": exact[pos][i]}
                        for i, (a, b) in enumerate(zip(solo_stock, frozen_stock, strict=True)) if a != b
                    ],
                    "batch_differences": sum(a != b for a, b in zip(solo, mixed, strict=True)),
                    "exact_ref_differences": sum(a != b for a, b in zip(mixed, exact[pos], strict=True)),
                    "exact_stock_solo_differences": sum(a != b for a, b in zip(solo_stock, exact[pos], strict=True)),
                    "exact_stock_mixed_differences": sum(a != b for a, b in zip(frozen_stock, exact[pos], strict=True)),
                })
    return {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "comparisons": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path)
    args = parser.parse_args()
    expected_uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not expected_uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != expected_uuid:
        raise SystemExit("physical GPU 1 UUID mask required")
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise SystemExit("expected exactly one RDNA4 GPU")
    result = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
              "panels": [screen(k, n, tile) for k, n in ((8192, 256), (2048, 512)) for tile in (16, 64)]
              + [screen(k, n, 16, splits=8) for k, n in ((8192, 256), (2048, 512))],
              "cancellation_control": cancellation_control()}
    if args.checkpoint_root:
        result["checkpoint"] = checkpoint_control(args.checkpoint_root)
    print(json.dumps(result, indent=2))
    synthetic = (case for panel in result["panels"] for case in panel["comparisons"])
    checkpoint = result.get("checkpoint", {}).get("comparisons", [])
    cancellation = result["cancellation_control"]
    if (any(case["batch_differences"] or case["graph_differences"] for case in synthetic)
            or any(case["batch_differences"] for case in checkpoint)
            or cancellation["candidate_bf16_words"]["2"] != cancellation["exact_bf16_word"]):
        sys.exit(1)
