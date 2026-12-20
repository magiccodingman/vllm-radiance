"""Compare exact-center schedules with matched eager and replay controls."""

import argparse
import json
import os
from pathlib import Path

import torch

from bf16_certified_digit_pipeline import Pipeline, load_checkpoint_weights, same_bits
from bf16_digit_center import gpu_dot
from bf16_integer_tiles import ms
from bf16_invariance_propagation import fingerprint

BASELINE = ((32, 64), 32, 4, 1)
SYNTHETIC_SCHEDULES = [
    BASELINE, ((32, 64), 64, 4, 1), ((32, 64), 128, 4, 1),
    ((32, 64), 64, 4, 2), ((32, 32), 64, 4, 1),
    ((64, 32), 64, 4, 1), ((64, 64), 64, 4, 1), ((32, 64), 64, 8, 1),
]
CHECKPOINT_SCHEDULES = [BASELINE, ((32, 64), 128, 4, 1), ((32, 64), 64, 4, 2), BASELINE]


def screen(m, weights, schedules, graph_check, omit_low_product=False, tile_order_screen=False, fallback_screen=False, rectangular_screen=False, unroll_screen=False, weight_layout_screen=False):
    generator = torch.Generator().manual_seed(5120)
    x = torch.randn((m, 2048), generator=generator, dtype=torch.bfloat16).cuda()
    if weights is None:
        weights = torch.randn((6144, 2048), generator=generator, dtype=torch.bfloat16)
    w = weights.cuda()
    pipeline = Pipeline(x, w, fallback_capacity=m * w.shape[0] // 8)
    pipeline.run()
    centers, output = pipeline.center.clone(), pipeline.output.clone()
    if not torch.isfinite(output).all():
        raise RuntimeError("baseline rejected")
    stock = torch.empty_like(output)

    def stock_operation():
        torch.mm(x, w.T, out=stock)

    # Each omitted signed radix-128 digit product has magnitude at most 127².
    # Combining this with the original residual bound uses the triangle inequality.
    extra_radius = x.shape[1] * 127**2 if omit_low_product else 0
    cases = [(*schedule, 0) for schedule in schedules]
    if tile_order_screen:
        cases = [((32, 64), 128, 4, 1, group) for group in (0, 1, 4, 8, 16, 0)]
    fallback_modes = (False, True, False) if fallback_screen else (False,)
    if fallback_screen:
        cases = [((32, 64), 128, 4, 1, 0)]
    rect_tiles = (None, (1, 128), (2, 64), (4, 64), (4, 128), None) if rectangular_screen else (None,)
    if rectangular_screen:
        cases = [((32, 64), 128, 4, 1, 0)]
    arms = [(*case, narrow, rect) for case in cases for narrow in fallback_modes for rect in rect_tiles]
    if rectangular_screen and fallback_screen:
        arms = [(*cases[0], narrow, rect)
                for narrow, rect in ((False, None), (True, (4, 128)), (False, None))]
    loop_arms = [(*arm, 1) for arm in arms]
    if unroll_screen:
        loop_arms = [((32, 64), block, 4, stages, 0, False, None, unroll)
                     for block, stages, unroll in (
                         (128, 1, 1), (256, 1, 1), (128, 1, 2), (128, 1, 4),
                         (64, 2, 2), (128, 2, 1), (128, 1, 1),
                     )]
    weight_digits_transposed = None
    layout_arms = [(*arm, False) for arm in loop_arms]
    if weight_layout_screen:
        weight_digits_transposed = pipeline.weight_digits.transpose(1, 2).contiguous()
        layout_arms = [((32, 64), block, 4, stages, 0, False, None, 1, transposed)
                       for block, stages, transposed in (
                           (128, 1, False), (128, 1, True), (64, 2, True), (128, 1, False),
                       )]
    for tile, block, warps, stages, group, narrow, rect, unroll, transposed in layout_arms:
        weight_digits = weight_digits_transposed if transposed else pipeline.weight_digits
        def center():
            gpu_dot(pipeline.digits, weight_digits, pipeline.center, tile,
                    block_k=block, warps=warps, stages=stages,
                    omit_low_product=omit_low_product, group_m=group, loop_unroll=unroll,
                    transposed_weight=transposed)

        def fallback():
            pipeline.fallback(narrow_first=narrow)

        def certificate():
            if rect is None:
                pipeline.certification(extra_coarse_radius=extra_radius)
            else:
                pipeline.certification_rect(rect)

        def operation():
            pipeline.packing()
            center()
            certificate()
            fallback()

        operation()
        if extra_radius:
            if int((centers - pipeline.center).abs().max()) > extra_radius:
                raise RuntimeError("omitted product exceeded its declared bound")
        elif not torch.equal(centers, pipeline.center):
            raise RuntimeError("exact center mismatch")
        if not same_bits(output, pipeline.output):
            raise RuntimeError(f"nonidentical center or BF16 output at {tile, block, warps, stages}")
        graph_ms = None
        if graph_check:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                operation()
            original = x[0].clone()
            x[0].neg_()
            graph.replay()
            if same_bits(output[0], pipeline.output[0]):
                raise RuntimeError("changed graph input did not affect the output")
            x[0].copy_(original)
            graph.replay()
            if not same_bits(output, pipeline.output):
                raise RuntimeError("restored-input graph mismatch")
            graph_ms = ms(graph.replay)
        yield dict(m=m, n=w.shape[0], tile=tile, block_k=block, warps=warps,
                   stages=stages, group_m=group, loop_unroll=unroll, transposed_weight=transposed,
                   narrow_fallback=narrow, certificate_tile=rect,
                   compared_words=output.numel(),
                   fallback_cells=int(pipeline.count),
                   center_ms=[ms(center) for _ in range(3)],
                   full_ms=[ms(operation) for _ in range(3)], fallback_ms=ms(fallback),
                   certificate_ms=ms(certificate),
                   stock_ms=ms(stock_operation), graph_ms=graph_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--family", choices=("gdn", "main"), default="gdn")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--omit-low-product", action="store_true")
    parser.add_argument("--tile-order-screen", action="store_true")
    parser.add_argument("--fallback-screen", action="store_true")
    parser.add_argument("--rectangular-screen", action="store_true")
    parser.add_argument("--unroll-screen", action="store_true")
    parser.add_argument("--weight-layout-screen", action="store_true")
    args = parser.parse_args()
    if args.weight_layout_screen and any((args.omit_low_product, args.fallback_screen,
                                          args.rectangular_screen, args.tile_order_screen, args.unroll_screen)):
        parser.error("weight layout screen requires the unchanged K128 staged control")
    if args.unroll_screen and any((args.omit_low_product, args.fallback_screen,
                                   args.rectangular_screen, args.tile_order_screen)):
        parser.error("unroll screen requires the unchanged K128 staged control")
    if args.rectangular_screen and (args.omit_low_product or args.tile_order_screen):
        parser.error("rectangular certification requires the unchanged nine-product staged path")
    uuid = os.environ.get("RADIANCE_RESEARCH_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("ROCR_VISIBLE_DEVICES") != uuid or torch.cuda.device_count() != 1:
        raise SystemExit("expected one explicitly masked physical GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise SystemExit("expected gfx1201")
    weights = load_checkpoint_weights(args.checkpoint_root, args.family, args.holdout) if args.checkpoint_root else None
    schedules = CHECKPOINT_SCHEDULES if weights is not None else SYNTHETIC_SCHEDULES
    if args.omit_low_product:
        schedules = [((32, 64), 128, 4, 1)]
    print(json.dumps(dict(omit_low_product=args.omit_low_product, family=args.family, holdout=args.holdout, seed=5120,
                          weight_sha256=fingerprint(weights) if weights is not None else None)), flush=True)
    for m in ((8, 1424) if weights is not None else (1424,)):
        for result in screen(m, weights, schedules, graph_check=weights is not None,
                             omit_low_product=args.omit_low_product, tile_order_screen=args.tile_order_screen,
                             fallback_screen=args.fallback_screen, rectangular_screen=args.rectangular_screen,
                             unroll_screen=args.unroll_screen, weight_layout_screen=args.weight_layout_screen):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
