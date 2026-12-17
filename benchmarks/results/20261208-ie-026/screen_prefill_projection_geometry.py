"""Screen AMD BF16 projection dispatch with authenticated focal prefill rows."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import linear

from assess_grouped_hc_down_exact import private_bytes
from assess_verifier_successor_qsa3_reference import out_weight
from replay_qsa3_qkv import digest


WIDTH = 2048
FOCAL_ROWS = 32
LAYOUTS = ((32, 0), (63, 31), (64, 0), (64, 32), (65, 0),
           (66, 0), (66, 34), (72, 0))


def load_operands(archive, checkpoint, plan, block, rank, family):
    prefix = f"prefill-{family}{block}"
    manifest = json.loads((plan / f"{prefix}-reference.json").read_text())[str(rank)]
    projection = "self_attn.o_proj" if family == "qsa" else "linear_attn.out_proj"
    capture = archive / f"{family}{block}-prefill-proj-rank-{rank}-step-003.pt"
    frame = torch.load(BytesIO(private_bytes(capture, 320 * 1024)),
                       map_location="cpu", weights_only=True)
    focal, stock = frame["normalized"], frame["local"]
    weight = out_weight(checkpoint, rank, layer=block, projection=projection)
    exact_bytes = private_bytes(plan / f"rank-{rank}.raw", FOCAL_ROWS * WIDTH * 2,
                                size=FOCAL_ROWS * WIDTH * 2)
    exact = torch.frombuffer(bytearray(exact_bytes), dtype=torch.bfloat16).view(FOCAL_ROWS, WIDTH)
    for value, shape, wanted in (
        (focal, (FOCAL_ROWS, WIDTH), manifest["input_sha256"]),
        (stock, (FOCAL_ROWS, WIDTH), manifest["placements"][0]["stock_sha256"]),
        (weight, (WIDTH, WIDTH), manifest["weight_sha256"]),
        (exact, (FOCAL_ROWS, WIDTH), manifest["exact_sha256"]),
    ):
        if value.shape != shape or value.dtype != torch.bfloat16 or digest(value) != wanted:
            raise ValueError("geometry screen failed focal operand authentication")
    if frame["weight_sha256"] != manifest["weight_sha256"]:
        raise ValueError("captured live weight digest disagrees with the checkpoint")
    if [cell["step"] for cell in manifest["placements"]] != [3, 6, 12, 21]:
        raise ValueError("reference does not cover the four frozen placements")
    return focal, weight, stock, exact, manifest


def elapsed_us(operation):
    operation()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 50


def collate(focal, rows, start):
    if rows == FOCAL_ROWS:
        return focal
    peer = -focal.flip(0).repeat(2, 1)[:rows - FOCAL_ROWS]
    return torch.cat((peer[:start], focal, peer[start:]))


def screen(operands):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or torch.version.hip is None:
        raise RuntimeError("geometry screen requires one isolated ROCm GPU")

    focal, weight, solo, exact, manifest = operands
    focal, weight = focal.cuda(), weight.cuda()
    expected_by_geometry = {
        (32, 0): {manifest["placements"][0]["stock_sha256"]},
        (66, 0): {cell["stock_sha256"] for cell in manifest["placements"] if cell["step"] in (6, 12)},
    }
    report = []
    for rows, start in LAYOUTS:
        pack = collate(focal, rows, start)
        padded = torch.nn.functional.pad(pack, (0, 0, 0, 72 - rows))
        operators = {
            "runtime_native": lambda: rocm_unquantized_gemm_impl(pack, weight),
            "dense_actual_m": lambda: linear(pack, weight),
            "dense_fixed_m72": lambda: linear(padded, weight),
        }
        paths = {}
        for name, operator in operators.items():
            output = operator()[start:start + FOCAL_ROWS].cpu().contiguous()
            hashed = digest(output)
            if hashed != digest(operator()[start:start + FOCAL_ROWS].cpu().contiguous()):
                raise ValueError(f"nonrepeatable result for {name}, M={rows}, first row={start}")
            if not torch.isfinite(output).all():
                raise ValueError(f"nonfinite result for {name}, M={rows}, first row={start}")
            paths[name] = dict(
                sha256=hashed,
                words_different_from_stock_solo=int((output.view(torch.int16) != solo.view(torch.int16)).sum()),
                words_different_from_exact=int((output.view(torch.int16) != exact.view(torch.int16)).sum()),
                matches_frozen_stock=(hashed in expected_by_geometry[(rows, start)]
                                      if (rows, start) in expected_by_geometry else None),
                warm_us=median(elapsed_us(operator) for _ in range(3)),
            )
        report.append(dict(rows=rows, focal_row=start, synthetic_peers=rows > FOCAL_ROWS, paths=paths))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--block", type=int, choices=(0, 3), required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    family = "qsa" if args.block == 3 else "gdn"
    torch.set_num_threads(2)
    inputs = load_operands(args.archive, args.checkpoint, args.plan, args.block, args.rank, family)
    result = dict(block=args.block, rank=args.rank, reference=inputs[-1]["exact_sha256"],
                  geometry_screen=None if args.verify_only else screen(inputs))
    print(json.dumps(result, indent=2))
