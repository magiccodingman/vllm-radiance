"""Check bounded FP8 partial products on gfx1201 against the integer lattice."""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
import triton
import triton.language as tl

from fp8_lattice_checkpoint_screen import COMPONENTS, e4m3_integer, exact_partial


@triton.jit
def partial_dot(a, b, result, k: tl.constexpr, block: tl.constexpr):
    row = tl.arange(0, 16)
    col = tl.arange(0, 16)
    groups = k // block
    group = tl.program_id(0)
    inner = group * block + tl.arange(0, block)
    x = tl.load(a + row[:, None] * k + inner[None, :])
    w = tl.load(b + col[None, :] * k + inner[:, None])
    partial = tl.dot(x, w, out_dtype=tl.float32)
    tl.store(result + (row[:, None] * 16 + col[None, :]) * groups + group, partial)


def compare(a8, w8, block):
    k = a8.shape[-1]
    a, w = a8.cuda(), w8.cuda()
    result = torch.empty((16, 16, k // block), device=a.device, dtype=torch.float32)
    compiled = partial_dot[(k // block,)](a, w, result, k, block, num_warps=4)
    assembly = compiled.asm.get("amdgcn", "")
    code = [line.strip().split()[0] for line in assembly.splitlines() if "wmma" in line and line.strip().startswith("v_wmma")]
    observed = result.cpu().tolist()
    ints_a = [[e4m3_integer(code) for code in row] for row in a8.view(torch.uint8).tolist()]
    ints_w = [[e4m3_integer(code) for code in row] for row in w8.view(torch.uint8).tolist()]
    certified = uncertain = uncertain_mismatch = 0
    for row, x in enumerate(ints_a):
        for col, w_row in enumerate(ints_w):
            for g, actual in enumerate(observed[row][col]):
                start = g * block
                end = start + block
                total, shift, bound, _ = exact_partial(x[start:end], w_row[start:end])
                expected = total * Fraction(2) ** shift
                same = Fraction(actual) == expected
                if bound <= 2**24:
                    certified += 1
                    if not same:
                        raise RuntimeError(f"certified FP8 partial differs at ({row}, {col}, {g})")
                else:
                    uncertain += 1
                    uncertain_mismatch += not same
    return dict(k_partial=block, certified=certified, uncertain=uncertain,
                uncertain_mismatch=uncertain_mismatch, observed_wmma=sorted(set(code)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    idx = json.loads((args.checkpoint_root / "model.safetensors.index.json").read_bytes())["weight_map"]
    generator = torch.Generator().manual_seed(7605)
    for key in (COMPONENTS[0], COMPONENTS[-1]):
        name = key + ".weight"
        with safe_open(args.checkpoint_root / idx[name], framework="pt", device="cpu") as file:
            w = file.get_slice(name)[:16, :512].contiguous()
        x = torch.randn((16, 4, 128), generator=generator)
        a = (x * (448 / x.abs().amax(dim=-1, keepdim=True))).flatten(1).to(torch.float8_e4m3fn)
        for block in (16, 32, 64):
            print(json.dumps(dict(weight=key, **compare(a, w, block))), flush=True)


if __name__ == "__main__":
    main()
