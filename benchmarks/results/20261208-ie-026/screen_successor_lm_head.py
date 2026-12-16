"""Compare live-computable vocabulary routes against the sealed successor head."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from assess_grouped_hc_down_exact import private_bytes
from assess_successor_lm_head import ROWS, VOCAB, WIDTH, operands
from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor
from replay_qsa3_qkv import digest
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

TILE = 6144


def timed(operation, repeat=10):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeat):
        result = operation()
    stop.record()
    stop.synchronize()
    return result, start.elapsed_time(stop) * 1000 / repeat


def differing(a, b):
    return int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())


def screen_rank(model, solo, mixed, plan, reference, rank):
    a, b = operands(solo, rank, 5), operands(mixed, rank, 8)
    cell = reference["ranks"][str(rank)]
    if any(digest(frame["hidden"]) != cell["input_sha256"] for frame in (a, b)):
        raise ValueError("LM-head input differs from its seal")
    key = "lm_head.weight"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        weight = shard.get_slice(key)[rank * VOCAB:(rank + 1) * VOCAB, :].contiguous()
    if digest(weight) != cell["weight_sha256"]:
        raise ValueError("LM-head weight differs from its seal")
    raw = private_bytes(plan / f"rank-{rank}.raw", ROWS * VOCAB * 2, size=ROWS * VOCAB * 2)
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(ROWS, VOCAB)
    if digest(exact) != cell["reference_sha256"]:
        raise ValueError("LM-head result differs from its seal")
    with torch.cuda.device(rank):
        weight = weight.to(f"cuda:{rank}")
        focal = a["hidden"].to(weight.device)
        exact = exact.to(weight.device)
        pack = torch.cat((focal.flip(0), focal))
        routes = {}
        for name, op in (("native", rocm_unquantized_gemm_impl), ("batch_invariant", linear_batch_invariant)):
            records, values = [], []
            for inputs, start in ((focal, 0), (pack, ROWS)):
                op(inputs, weight)
                output, us = timed(lambda: op(inputs, weight))
                selected = output[start:start + ROWS]
                records.append({"rows": len(inputs), "gpu_us": us, "exact_differences": differing(selected, exact)})
                values.append(selected.clone())
            routes[name] = {"placements": records, "cross_shape_differences": differing(*values)}
        timings = 0
        workspace = 0
        exact_differences = 0
        for start in range(0, VOCAB, TILE):
            stop = min(start + TILE, VOCAB)
            section = weight[start:stop, :]
            width = stop - start
            desc = Descriptor(CertifiedArithmetic.STAGED, width, WIDTH, fallback_capacity=ROWS * width // 8)
            workspace = max(workspace, desc.workspace_bytes(ROWS))
            if workspace > 64 * 1024**2:
                raise ValueError("vocabulary tile exceeds the isolated workspace cap")
            projection = PreparedProjection(desc, section, ROWS)
            result = projection.run(focal)
            if not torch.isfinite(result).all().item():
                raise ValueError("vocabulary tile failed exact certification")
            exact_differences += differing(result, exact[:, start:stop])
            _, us = timed(lambda: projection.run(focal))
            timings += us
            del projection, result
        routes["staged_tiled"] = {
            "rows": ROWS, "max_tile_columns": TILE, "exact_differences": exact_differences,
            "sum_of_warm_tile_gpu_us": timings, "max_declared_tile_workspace_bytes": workspace,
        }
    return routes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "solo", "mixed", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    envelope = json.loads((args.plan / "receipt.json").read_text())
    if torch.cuda.device_count() != 2:
        raise ValueError("expected the two authorized physical gfx1201 devices")
    with torch.inference_mode():
        result = {rank: screen_rank(args.checkpoint, args.solo, args.mixed, args.plan, envelope, rank)
                  for rank in (0, 1)}
    print(json.dumps({"ranks": result, "m8_peer_source": "synthetic reversed focal rows",
                      "staged_timing_excludes": ["plan construction", "tile copies", "scheduling"]}, indent=2))
