"""Screen two packed BF16 routes on the three archived focal placements."""

import argparse
import json
from pathlib import Path

import torch
from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

from assess_gdn29_packed_reference import PLACEMENTS, error_envelope, load_frame
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def median_device_us(run, repeats=11, batch=32):
    samples = []
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    for _ in range(repeats):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(batch):
            run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / batch)
    return sorted(samples)[len(samples) // 2]


def heldout_screen(focal, peer, weight, stock, layer):
    novel = torch.flip(peer, dims=(0, 1)).contiguous()
    if torch.equal(novel, peer):
        raise ValueError("held-out peer transform did not change the operand")
    focal_reference = torch.nn.functional.linear(focal, weight)
    heldout = []
    for label, x, start in (
        ("changed-first", torch.cat((focal, novel)), 0),
        ("changed-second", torch.cat((novel, focal)), 4),
        ("mixed-m6", torch.cat((novel[:2], focal)), 2),
    ):
        candidate = torch.nn.functional.linear(x, weight)[start:start + 4]
        heldout.append({"placement": label, "rows": len(x),
                        "input_sha256": sha(x.cpu()),
                        "words_different_from_solo": differing(candidate.cpu(), focal_reference.cpu())})
    changed = focal.clone()
    changed[0].zero_()
    control = differing(torch.nn.functional.linear(changed, weight).cpu(), focal_reference.cpu())
    if control == 0:
        raise ValueError("negative control failed to recognize a changed focal operand")
    timings = {}
    for x in (focal, torch.cat((focal, novel))):
        timings[str(len(x))] = {
            "direct_linear_us": median_device_us(lambda: torch.nn.functional.linear(x, weight)),
            "stock_us": median_device_us(lambda: stock(layer, x, weight)),
        }
    return {"heldout": heldout, "changed_focal_words": control,
            "isolated_median_device_us": timings}


def screen(observer, checkpoint, rank, heldout=False):
    weight_cpu = checkpoint_weight(checkpoint, rank, 29)
    weight = weight_cpu.to("cuda")
    layer = torch.nn.Module()
    stock = dispatch_unquantized_gemm()
    placements = []
    references = []
    candidates = {"torch_linear": [], "stock_m8": []}
    for rows, start in PLACEMENTS:
        metadata, focal, _ = load_frame(observer, rank, rows, start, weight_cpu)
        if references and sha(focal) != references[0]:
            raise ValueError("archived focal operand changed across placements")
        references.append(sha(focal))
        filename = f"gdn29-qkvz-rank-{rank}-m{rows}-start{start}.pt"
        frame = torch.load(observer / filename, map_location="cpu", weights_only=True)
        x = frame["input"].to("cuda")
        baseline = stock(layer, x, weight)
        if sha(baseline.cpu()) != metadata["stock_sha256"]:
            raise ValueError(f"stock dispatch failed archived parity for {filename}")
        fixed_input = x if rows == 8 else torch.cat((x, torch.zeros_like(x)), dim=0)
        for name, full in (
            ("torch_linear", torch.nn.functional.linear(x, weight)),
            ("stock_m8", stock(layer, fixed_input, weight)),
        ):
            candidates[name].append(full[start:start + 4].cpu().contiguous())
        placements.append({"rows": rows, "focal_start": start,
                           "stock_sha256": metadata["stock_sha256"]})
    reference, certificate = certify_tiled_fp64_bf16_projection(focal, weight_cpu)
    extra = heldout_screen(x[4:], x[:4], weight, stock, layer) if heldout else {}
    return {
        "rank": rank,
        "weight_sha256": sha(weight_cpu),
        "focal_input_sha256": references[0],
        "reference_sha256": sha(reference),
        "certified_words": sum(row["words"] for row in certificate),
        **extra,
        "routes": {
            name: [
                {**placement, "result_sha256": sha(result),
                 "words_different_from_own_solo": differing(result, results[0]),
                 "words_different_from_reference": differing(result, reference),
                 **error_envelope(result, reference)}
                for placement, result in zip(placements, results, strict=True)
            ]
            for name, results in candidates.items()
        },
    }


def screen_family(observer, checkpoint, rank, *, ba=False):
    historical_weight = checkpoint_weight(checkpoint, rank, 29)
    operands = []
    for rows, start in PLACEMENTS:
        _, focal, _ = load_frame(observer, rank, rows, start, historical_weight)
        name = f"gdn29-qkvz-rank-{rank}-m{rows}-start{start}.pt"
        full = torch.load(observer / name, map_location="cpu", weights_only=True)["input"]
        operands.append((rows, start, full.to("cuda"), focal))
    if len({sha(focal) for _, _, _, focal in operands}) != 1:
        raise ValueError("family witness focal operands differ")
    stock = dispatch_unquantized_gemm()
    module = torch.nn.Module()
    receipt = {}
    for layer in (0, 18, 30, 38):
        if ba:
            weight_cpu = checkpoint_weight(
                checkpoint, rank, layer, sections=(("in_proj_b", 0, 32), ("in_proj_a", 0, 32)),
            )
        else:
            weight_cpu = checkpoint_weight(checkpoint, rank, layer)
        weight = weight_cpu.to("cuda")
        refs, certificate = certify_tiled_fp64_bf16_projection(operands[0][3], weight_cpu)
        routes = {"stock": [], "direct_linear": []}
        for _, start, x, _ in operands:
            for label, full in (
                ("stock", stock(module, x, weight)),
                ("direct_linear", torch.nn.functional.linear(x, weight)),
            ):
                routes[label].append(full[start:start + 4].cpu().contiguous())
        receipt[layer] = {
            "weight_sha256": sha(weight_cpu),
            "reference_sha256": sha(refs),
            "certified_words": sum(row["words"] for row in certificate),
            "routes": {
                label: [
                    {"rows": rows, "focal_start": start,
                     "result_sha256": sha(result),
                     "words_different_from_own_solo": differing(result, results[0]),
                     "words_different_from_reference": differing(result, refs),
                     **error_envelope(result, refs)}
                    for (rows, start, _, _), result in zip(operands, results, strict=True)
                ]
                for label, results in routes.items()
            },
        }
    return {"rank": rank, "projection": "B/A" if ba else "QKVZ", "activation_origin_layer": 29,
            "focal_input_sha256": sha(operands[0][3]), "layers": receipt}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--heldout", action="store_true")
    mode.add_argument("--family", action="store_true")
    mode.add_argument("--ba-family", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        if args.family or args.ba_family:
            result = screen_family(args.observer, args.checkpoint, args.rank, ba=args.ba_family)
        else:
            result = screen(args.observer, args.checkpoint, args.rank, args.heldout)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
