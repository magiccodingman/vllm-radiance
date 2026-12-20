"""Reconstruct and replay QSA's rank-local projection at observed batch sizes."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from replay_qsa3_qkv import checkpoint_qkv, digest


GEOMETRIES = (2164, 2292)


def load(root, rank, rows, weight, *, layer=3):
    stem = root / f"layer{layer}-qkv-rank{rank}-m{rows}"
    metadata = stem.with_suffix(".json")
    if metadata.is_symlink() or not 0 < metadata.stat().st_size <= 8192:
        raise ValueError("invalid packed QKV metadata custody")
    meta = json.loads(metadata.read_bytes())
    start = rows - 2164
    if ([meta[key] for key in ("rank", "rows", "focal_start")] != [rank, rows, start]
            or meta["weight_sha256"] != digest(weight)
            or meta["weight_strides"] != [2048, 1]):
        raise ValueError("checkpoint, layout or owner differs from live QKV")
    payload = []
    for name, shape in (("operand", (rows, 2048)), ("output", (64, 4608))):
        path = stem.with_name(f"{stem.name}-{name}.raw")
        info = path.stat()
        if (path.is_symlink() or info.st_mode & 0o077
                or info.st_size != shape[0] * shape[1] * 2):
            raise ValueError(f"unsafe or invalid {name} payload")
        data = path.read_bytes()
        if (meta[name]["shape"] != list(shape)
                or hashlib.sha256(data).hexdigest() != meta[name]["sha256"]):
            raise ValueError(f"invalid {name} receipt")
        payload.append(torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape))
    trace = root / f"qsa-family-layer{layer}-rank-{rank}.jsonl"
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    expected = [(offset, min(offset + 64, 2164)) for offset in range(0, 2164, 64)]
    inputs = [record["history"] for record in records
              if record["rows"] == rows and record["stage"] == "input"]
    focal = payload[0][start:start + 2164]
    if not inputs or any(
        [(block["start"], block["stop"]) for block in history] != expected
        or any(digest(focal[block["start"]:block["stop"]]) != block["sha256"]
               for block in history)
        for history in inputs
    ):
        raise ValueError("packed operand differs from the full frozen input history")
    histories = [record["history"] for record in records
                 if record["rows"] == rows and record["stage"] == "raw-qkv"]
    if not histories:
        raise ValueError("missing raw-QKV history")
    history = histories[0]
    if (any(other != history for other in histories)
            or [(block["start"], block["stop"]) for block in history]
            != expected or history[0]["sha256"] != digest(payload[1])):
        raise ValueError("raw-QKV history is incomplete or nonrepeatable")
    return (*payload, start, history)


def screen_certified(panels, weight, *, compare_row_tiles=False):
    """Screen the installed backend on both packed layouts in 128-row tiles."""
    from vllm.radiance_certified_prefill import exact_check
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    tile_rows = 128
    width, inner = weight.shape
    descriptor = Descriptor(CertifiedArithmetic.STAGED, width, inner,
                            fallback_capacity=tile_rows * width // 8)
    plan = PreparedProjection(descriptor, weight, tile_rows)
    focal_outputs = []
    timings = []
    stock_timings = []
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    for packed, _, start, _ in panels:
        gpu = packed.cuda()
        padding = (-len(gpu)) % tile_rows
        tiled = torch.nn.functional.pad(gpu, (0, 0, 0, padding))
        result = torch.empty((len(gpu), width), dtype=gpu.dtype, device=gpu.device)
        elapsed = []
        stock_elapsed = []
        for _ in range(3):
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            first.record()
            for row in range(0, len(gpu), tile_rows):
                stop = min(row + tile_rows, len(gpu))
                exact = plan.run(tiled[row:row + tile_rows])
                result[row:stop].copy_(exact[:stop - row])
            last.record()
            last.synchronize()
            elapsed.append(first.elapsed_time(last))
            first.record()
            stock = rocm_unquantized_gemm_impl(gpu, weight, None)
            last.record()
            last.synchronize()
            stock_elapsed.append(first.elapsed_time(last))
            del stock
        if not torch.isfinite(result).all().item():
            raise ValueError("certified packed output contains nonfinite values")
        focal = result[start:start + 2164]
        exact_check(gpu[start:start + 2164], weight, focal)
        focal_outputs.append(focal.cpu())
        timings.append(elapsed)
        stock_timings.append(stock_elapsed)
    if digest(focal_outputs[0]) != digest(focal_outputs[1]):
        raise ValueError("certified output differs across packed placements")
    report = dict(tile_rows=tile_rows, independently_checked_rows=2164,
                  focal_sha256=digest(focal_outputs[0]), isolated_gpu_event_ms=timings,
                  stock_gpu_event_ms=stock_timings, workspace_bytes=plan.workspace_bytes)
    if compare_row_tiles:
        from vllm.radiance_certified_prefill import prepared_rows, prepared_tile

        if os.getenv("RADIANCE_CERTIFIED_PREFILL_ROW_TILES") != "1":
            raise ValueError("paired row tile check requires the installed opt-in")
        packed, _, start, _ = panels[0]
        inputs = packed[start:start + 257].cuda()
        untiled, untiled_ms, untiled_bytes = prepared_tile(inputs, weight)
        tiled, tiled_ms, tiled_bytes = prepared_rows(inputs, weight, untiled)
        if not torch.equal(tiled.view(torch.uint16), untiled.view(torch.uint16)):
            raise ValueError("row tiling changed the certified result")
        exact_check(inputs, weight, tiled)
        report["paired_row_tiles"] = dict(
            rows=len(inputs), width=width, inner=inner, output_sha256=digest(tiled.cpu()),
            untiled_gpu_ms=untiled_ms, tiled_kernel_gpu_ms=tiled_ms,
            untiled_workspace_bytes=untiled_bytes, tiled_workspace_bytes=tiled_bytes,
        )
    return report


def replay(root, model, rank, native, certified=False, *, layer=3, compare_row_tiles=False):
    weight = checkpoint_qkv(model, rank, layer=layer)
    panels = [load(root, rank, rows, weight, layer=layer) for rows in GEOMETRIES]
    left, right = (packed[start:start + 2164].view(torch.uint16) for packed, _, start, _ in panels)
    if not torch.equal(left, right):
        raise ValueError("focal operands differ")
    if native:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        torch.cuda.set_device(rank)
        gpu_weight = weight.cuda()
        for packed, output, start, history in panels:
            observed = rocm_unquantized_gemm_impl(packed.cuda(), gpu_weight, None)
            if digest(observed[start:start + 64].cpu()) != digest(output):
                raise ValueError("isolated stock QKV does not reproduce the frozen result")
            focal = observed[start:start + 2164].cpu()
            if any(digest(focal[block["start"]:block["stop"]]) != block["sha256"]
                   for block in history):
                raise ValueError("isolated stock QKV differs from the full frozen history")
    solo, mixed = (out.view(torch.uint16) for _, out, _, _ in panels)
    disputed = (solo != mixed).nonzero().tolist()
    if not 0 < len(disputed) <= 2048:
        raise ValueError("disputed coordinate count outside the exact replay bound")
    counts = {"solo": 0, "mixed": 0, "neither": 0}
    rhs = weight.view(torch.uint16)
    for row, col in disputed:
        expected = exact_dot_bf16(left[row].tolist(), rhs[col].tolist())
        choice = "solo" if int(solo[row, col]) == expected else (
            "mixed" if int(mixed[row, col]) == expected else "neither")
        counts[choice] += 1
    report = dict(rank=rank, layer=layer, geometries=GEOMETRIES, focal_rows=64,
                weight_sha256=digest(weight), native_stock_replayed=native,
                disputed_words=len(disputed), exact_reference_agreement=counts)
    if certified:
        report["certified_screen"] = screen_certified(
            panels, gpu_weight, compare_row_tiles=compare_row_tiles,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--screen-certified", action="store_true")
    parser.add_argument("--compare-row-tiles", action="store_true")
    parser.add_argument("--layer", type=int, choices=(3, 7, 11), default=3)
    args = parser.parse_args()
    if args.screen_certified and not args.native:
        parser.error("--screen-certified requires --native")
    if args.compare_row_tiles and not args.screen_certified:
        parser.error("--compare-row-tiles requires --screen-certified")
    torch.set_num_threads(1)
    print(json.dumps(replay(
        args.capture, args.checkpoint, args.rank, args.native, args.screen_certified,
        layer=args.layer, compare_row_tiles=args.compare_row_tiles,
    ), indent=2))
