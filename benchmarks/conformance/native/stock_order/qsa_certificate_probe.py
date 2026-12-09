"""Screen tighter exact-rounding error bounds on sealed QSA operands, on CPU."""

import argparse
import json
from pathlib import Path

import torch

from qsa_exact_operation_panel import bits, load_panel, load_weight
from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, validate_bf16_certificate_range


def uncertain(center, radius):
    low = torch.nextafter(center - radius, torch.full_like(center, -torch.inf))
    high = torch.nextafter(center + radius, torch.full_like(center, torch.inf))
    return bits(round_fp64_to_bf16(low)) != bits(round_fp64_to_bf16(high))


def screen(model, captures, manifest_path):
    torch.set_float32_matmul_precision("highest")
    manifest = json.loads(manifest_path.read_text())
    weight = load_weight(model, manifest)
    w64 = weight.double()
    channels, inner = weight.shape
    width = 16
    blocks = inner // width
    weights = weight.float().reshape(channels, blocks, width).permute(1, 2, 0).contiguous()
    eps32, eps64 = 2.0**-24, 2.0**-53
    existing_budget = width * eps32 / (1 - width * eps32) + 4 * inner * eps64 / (1 - inner * eps64)
    gamma = inner * eps32 / (1 - inner * eps32)

    validate_bf16_certificate_range(weight)
    reports = []
    for rank in (0, 1):
        for size in (2846, 2853):
            packed, _, focal = load_panel(captures, manifest, rank, size)
            for offset in (0, 420, 1024):
                rows = packed[focal][offset:offset + 102]
                validate_bf16_certificate_range(rows)
                r64 = rows.double()
                inputs = rows.float().reshape(len(rows), blocks, width).transpose(0, 1)
                center = torch.bmm(inputs, weights).sum(dim=0, dtype=torch.float64)
                reference = round_fp64_to_bf16(r64 @ w64.T)
                exact_abs = r64.abs() @ w64.abs().T
                abs32 = rows.float().abs() @ weight.float().abs().T
                abs_upper = torch.nextafter(abs32.double() / (1 - gamma),
                                            torch.full_like(exact_abs, torch.inf))
                if not bool((abs_upper >= exact_abs).all()):
                    raise ValueError("FP32 absolute-product upper bound failed independent control")
                old_radius = r64.norm(dim=1)[:, None] * w64.norm(dim=1)[None, :] * existing_budget
                alternatives = {"norm": old_radius, "absolute_product_upper": abs_upper * existing_budget}
                wrong = bits(round_fp64_to_bf16(center)) != bits(reference)
                counts = {}
                for name, radius in alternatives.items():
                    mask = uncertain(center, radius)
                    if bool((wrong & ~mask).any()):
                        raise ValueError(f"{name} bound certified an incorrect BF16 word")
                    counts[name] = int(mask.sum())
                reports.append(dict(rank=rank, packed_rows=size, offset=offset, words=center.numel(),
                                    center_errors=int(wrong.sum()), uncertain=counts))
    return dict(scope="CPU feasibility only; no device dispatch, timing, or adoption claim", reports=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("manifest_path", metavar="manifest", type=Path)
    print(json.dumps(screen(**vars(parser.parse_args())), indent=2))
