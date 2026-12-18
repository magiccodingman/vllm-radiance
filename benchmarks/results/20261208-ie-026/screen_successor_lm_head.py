"""Compare live-computable vocabulary routes against the sealed successor head."""

import argparse
from io import BytesIO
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


def fixed_four_row_head(inputs, weight):
    padded_rows = (-len(inputs)) % 4
    padded = torch.nn.functional.pad(inputs, (0, 0, 0, padded_rows)) if padded_rows else inputs
    outputs = [rocm_unquantized_gemm_impl(chunk, weight) for chunk in padded.split(4)]
    return torch.cat(outputs)[:len(inputs)]


def screen_rank(model, solo, mixed, plan, reference, rank, *, next_wire=False, forced_mode=False):
    if next_wire or forced_mode:
        if forced_mode:
            capture_name = f"observer/forced-mode/first-decode-operands-rank-{rank}.pt"
        else:
            capture_name = f"panel-3/observer/next-wire-vocabulary-rank-{rank}.pt"

        def capture(root):
            return torch.load(BytesIO(private_bytes(root / capture_name, 512 * 1024)),
                              weights_only=True, map_location="cpu")

        a, b = capture(solo), capture(mixed)
        rows = 1
    else:
        a, b = operands(solo, rank, 5), operands(mixed, rank, 8)
        rows = ROWS
    cell = reference["ranks"][str(rank)]
    for arm, frame in (("solo", a), ("mixed", b)):
        stock_hash = cell[arm]["stock_sha256"] if next_wire or forced_mode else cell[f"{arm}_stock_sha256"]
        if (frame["hidden"].shape != (rows, WIDTH) or frame["local"].shape != (rows, VOCAB)
                or any(frame[k].dtype != torch.bfloat16 for k in ("hidden", "local"))
                or digest(frame["local"]) != stock_hash or frame["weight_sha256"] != cell["weight_sha256"]):
            raise ValueError("LM-head stock capture differs from its seal")
    if any(digest(frame["hidden"]) != cell["input_sha256"] for frame in (a, b)):
        raise ValueError("LM-head input differs from its seal")
    key = "lm_head.weight"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(model / index[key], framework="pt", device="cpu") as shard:
        weight = shard.get_slice(key)[rank * VOCAB:(rank + 1) * VOCAB, :].contiguous()
    if digest(weight) != cell["weight_sha256"]:
        raise ValueError("LM-head weight differs from its seal")
    raw = private_bytes(plan / f"rank-{rank}.raw", rows * VOCAB * 2, size=rows * VOCAB * 2)
    exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(rows, VOCAB)
    if digest(exact) != cell["reference_sha256"]:
        raise ValueError("LM-head result differs from its seal")
    with torch.cuda.device(rank):
        weight = weight.to(f"cuda:{rank}")
        focal = a["hidden"].to(weight.device)
        exact = exact.to(weight.device)
        if forced_mode:
            peers = focal.flip(1).neg().repeat(15, 1)
            placements = tuple(
                (torch.cat((peers[:slot], focal, peers[slot:count - 1])), slot)
                for count, slot in ((1, 0), (2, 0), (4, 0), (4, 3), (8, 4), (16, 15))
            )
        elif next_wire:
            peers = focal.flip(1).neg().repeat(7, 1)
            placements = ((focal, 0),
                          (torch.cat((peers[:3], focal)), 3),
                          (torch.cat((peers[:4], focal, peers[4:])), 4),
                          (torch.cat((focal, peers)), 0))
        else:
            placements = ((focal, 0), (torch.cat((focal.flip(0), focal)), rows))
        routes = {}
        candidates = [("native", rocm_unquantized_gemm_impl), ("batch_invariant", linear_batch_invariant)]
        if forced_mode:
            candidates.append(("fixed_four_rows", fixed_four_row_head))
        for name, op in candidates:
            records, values = [], []
            for inputs, start in placements:
                op(inputs, weight)
                output, us = timed(lambda: op(inputs, weight))
                selected = output[start:start + rows]
                receipt = {"rows": len(inputs), "focal_start": start, "gpu_us": us,
                           "exact_differences": differing(selected, exact)}
                if forced_mode and (len(inputs), start) in ((1, 0), (4, 0)):
                    original = (a if len(inputs) == 1 else b)["local"].to(weight.device)
                    receipt["focal_differences_from_live_stock"] = differing(selected, original)
                records.append(receipt)
                values.append(selected.clone())
            routes[name] = {"placements": records, "cross_shape_differences": max(differing(values[0], value) for value in values[1:])}
        timings = 0
        workspace = 0
        exact_differences = 0
        for start in range(0, VOCAB, TILE):
            stop = min(start + TILE, VOCAB)
            section = weight[start:stop, :]
            width = stop - start
            desc = Descriptor(CertifiedArithmetic.STAGED, width, WIDTH, fallback_capacity=rows * width // 8)
            workspace = max(workspace, desc.workspace_bytes(rows))
            if workspace > 64 * 1024**2:
                raise ValueError("vocabulary tile exceeds the isolated workspace cap")
            projection = PreparedProjection(desc, section, rows)
            result = projection.run(focal)
            if not torch.isfinite(result).all().item():
                raise ValueError("vocabulary tile failed exact certification")
            exact_differences += differing(result, exact[:, start:stop])
            _, us = timed(lambda: projection.run(focal))
            timings += us
            del projection, result
        routes["staged_tiled"] = {
            "rows": rows, "max_tile_columns": TILE, "exact_differences": exact_differences,
            "sum_of_warm_tile_gpu_us": timings, "max_declared_tile_workspace_bytes": workspace,
        }
    return routes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "solo", "mixed", "plan"):
        parser.add_argument(name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--next-wire", action="store_true")
    modes.add_argument("--forced-mode", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    envelope = json.loads((args.plan / "receipt.json").read_text())
    if torch.cuda.device_count() != 2:
        raise ValueError("expected the two authorized physical gfx1201 devices")
    with torch.inference_mode():
        result = {rank: screen_rank(args.checkpoint, args.solo, args.mixed, args.plan, envelope, rank, next_wire=args.next_wire, forced_mode=args.forced_mode)
                  for rank in (0, 1)}
    print(json.dumps({"ranks": result, "peer_source": ("synthetic flipped and negated focal row" if args.next_wire or args.forced_mode
                                      else "synthetic reversed focal rows"),
                      "staged_timing_excludes": ["plan construction", "tile copies", "scheduling"]}, indent=2))
