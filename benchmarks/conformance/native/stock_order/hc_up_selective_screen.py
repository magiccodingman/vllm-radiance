"""Screen compacted exact rounding on sealed HC-up operands."""

import argparse
from functools import partial
import json
from hashlib import sha256
from pathlib import Path

import torch
from qsa_exact_operation_panel import build_gemm_center_projection, build_partitioned_exact_projection
from selective_fp64_device import reround_compact, round_interval, verify_interval, verify_midpoint
from verifier_projection_panel import assess_projection_replay_witness, capture_projection_graph
from bf16_partials_device import fused_partition_center
from gdn_static_arithmetic import measure_stages, measure_variants
from mhm_live_hc_up import bits, read_capture
from qwen_r9700_lab.linear_policy_evidence import (
    certify_tiled_fp64_bf16_projection,
    validate_bf16_certificate_range,
    warm_gpu_median_ms,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


def build_partitioned_candidate(weight, *, wide_tiles=False, fused_center=False, output_tile=32):
    """Measure exact fallback work outside timed and captured calls."""
    fallback_counts = None

    def observe(chunk, matrix, mask, output):
        if fallback_counts is not None:
            fallback_counts.append(int(mask.sum()))
        return reround_compact(chunk, matrix, mask, output, hc_up_wide=wide_tiles)

    expected_rows = 64 if wide_tiles else 8
    center = partial(fused_partition_center, hc_up_wide=wide_tiles, output_tile=output_tile) if fused_center else None
    project, selective, tile_rows = build_partitioned_exact_projection(
        weight, width=16, interval_round=round_interval, masked_recompute=observe,
        max_tile_rows=expected_rows if wide_tiles else None, fused_center=center)
    if tile_rows != expected_rows:
        raise ValueError("HC-up partitioned scratch span changed")

    def selected_words(rows, candidate):
        nonlocal fallback_counts
        fallback_counts = []
        try:
            if not torch.equal(bits(project(rows)), candidate):
                raise ValueError("mask accounting changed the projection output")
            return sum(fallback_counts)
        finally:
            fallback_counts = None

    def profile(value, reference):
        stages = ("input_pack", "batched_product", "error_bound", "interval", "masked_fallback")
        if not fused_center:
            stages = (*stages[:2], "fp64_sum", *stages[2:])

        def instrument(chunk, mark=None):
            def record(stage):
                if mark is not None and (not fused_center or stage != "fp64_sum"):
                    mark(stage)
            return selective(chunk, record)

        starts = (0, (len(value) // tile_rows // 2) * tile_rows, ((len(value) - 1) // tile_rows) * tile_rows)
        return [
            dict(start=start, rows=len(value[start:start + tile_rows]),
                 stage_ms=measure_stages(instrument, value[start:start + tile_rows],
                                         reference[start:start + tile_rows].view(torch.bfloat16),
                                         stages=stages))
            for start in starts
        ]

    return project, selected_words, profile


def load_checkpoint_weight(manifest):
    raw_path = manifest.with_suffix(".bin")
    expected_bytes = 8192 * 256 * 2
    if raw_path.stat().st_size != expected_bytes:
        raise ValueError("wrong held-out checkpoint tensor span")
    raw = raw_path.read_bytes()
    if sha256(raw).hexdigest() != json.loads(manifest.read_text())["raw_sha256"]:
        raise ValueError("held-out checkpoint tensor custody failed")
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(8192, 256)


def measure_graph_latency(rows, weight, candidate_project, reference):
    """Time verified operator-only graphs without the diagnostic recorder."""
    def stock_project(values):
        return rocm_unquantized_gemm_impl(values, weight)

    stock_reference = bits(stock_project(rows))
    candidate_graph, candidate_input, candidate_output = capture_projection_graph(
        rows.clone(), candidate_project, None)
    stock_graph, stock_input, stock_output = capture_projection_graph(
        rows.clone(), stock_project, None)

    def verify():
        candidate_graph.replay()
        stock_graph.replay()
        if not torch.equal(bits(candidate_input), bits(rows)) or not torch.equal(bits(stock_input), bits(rows)):
            raise ValueError("timing changed the captured input")
        if not torch.equal(bits(candidate_output), reference) or not torch.equal(bits(stock_output), stock_reference):
            raise ValueError("operator-only graph changed the qualified output")

    verify()
    times = measure_variants({
        "candidate_eager": candidate_project,
        "candidate_graph": lambda _: candidate_graph.replay(),
        "stock_eager": stock_project,
        "stock_graph": lambda _: stock_graph.replay(),
    }, rows)
    verify()
    return times


@torch.inference_mode()
def screen(root, receipt, *, partitioned=False, wide_tiles=False, fused_center=False, profile_stages=False, heldout_device_b=False, checkpoint_weight=None, output_tile=32, packed_graph=False, graph_timing=False):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected one isolated gfx1201 device")
    if (wide_tiles or fused_center) and not partitioned:
        raise ValueError("wide tiles and fused centers require the K16 partitioned candidate")
    if profile_stages and not partitioned:
        raise ValueError("stage profiling requires a partitioned candidate")
    if output_tile != 32 and not (partitioned and wide_tiles and fused_center):
        raise ValueError("nondefault output tile requires fused wide HC-up")
    if graph_timing and not packed_graph:
        raise ValueError("graph timing requires packed replay qualification")
    if packed_graph:
        if not (partitioned and wide_tiles and fused_center and output_tile == 64):
            raise ValueError("packed graph screen is restricted to fused HC-up N64")
        free, total = torch.cuda.mem_get_info()
        if free < 4 * 1024**3:
            raise ValueError("packed graph screen requires 4 GiB free VRAM")
        torch.cuda.set_per_process_memory_fraction(2 * 1024**3 / total)
    verify_midpoint('cuda')
    verify_interval('cuda')
    manifest = json.loads(receipt.read_text())
    holdout = load_checkpoint_weight(checkpoint_weight) if checkpoint_weight else None
    results = []
    device = "b" if heldout_device_b else "a"
    for rank in (0, 1):
        captured_weight = read_capture(root, manifest, f"hc-gemm-weight-rank{rank}.pt")
        if holdout is not None and torch.equal(bits(holdout), bits(captured_weight)):
            raise ValueError("held-out checkpoint weights must differ")
        weight = holdout if holdout is not None else captured_weight
        validate_bf16_certificate_range(weight)
        gpu_weight = weight.contiguous().cuda()
        if partitioned:
            project, count_selected, profile = build_partitioned_candidate(
                gpu_weight, wide_tiles=wide_tiles, fused_center=fused_center, output_tile=output_tile)
        else:
            project, selected_words = build_gemm_center_projection(
                gpu_weight, bf16_center=True, max_tile_rows=8, masked_recompute=reround_compact)

            def count_selected(values, _candidate):
                return selected_words(values)
        captures = [read_capture(root, manifest, f"hc-gemm-1-device-{device}-resume-rank{rank}-m{m}.pt")
                    for m in (1737, 1738)]
        panels = []
        for offset, capture in enumerate(captures):
            m = 1737 + offset
            x = capture["lowrank"]
            frozen = capture["gate"]
            if (weight.shape != (8192, 256) or x.shape != (m, 256)
                    or frozen.shape != (m, 8192) or capture["spans"] != [(offset, m)]
                    or any(value.dtype != torch.bfloat16 for value in (x, weight, frozen))):
                raise ValueError("HC descriptor or ownership changed")
            validate_bf16_certificate_range(x)
            gpu_x = x.contiguous().cuda()
            candidate = bits(project(gpu_x))
            stock = bits(rocm_unquantized_gemm_impl(
                gpu_x, captured_weight.cuda() if holdout is not None else gpu_weight))
            stock_diffs = int((stock[offset:] != bits(frozen[offset:])).sum())
            if stock_diffs:
                raise ValueError(f"frozen packed stock changed: {stock_diffs}")
            mismatches = 0
            certificates = []
            for start in range(0, m, 128):
                ref, cert = certify_tiled_fp64_bf16_projection(x[start:start + 128], weight, output_tile=2048)
                mismatches += int((candidate[start:start + len(ref)] != bits(ref)).sum())
                certificates.extend(cert)
            reversed_diffs = int((candidate != bits(project(gpu_x.flip(0)).flip(0))).sum())
            result = dict(m=m, words=candidate.numel(), reference_mismatches=mismatches,
                          reversed_mismatches=reversed_diffs, stock_frozen_mismatches=stock_diffs,
                          oracle_chunks=len(certificates), output_sha256=sha256(candidate.numpy().tobytes()).hexdigest())
            if heldout_device_b:
                prior = read_capture(root, manifest, f"hc-gemm-1-device-a-resume-rank{rank}-m{m}.pt")
                actual_words, prior_words = bits(x), bits(prior["lowrank"])
                result["rows_different_from_device_a"] = int((actual_words != prior_words).any(dim=1).sum())
                result["input_digest"] = sha256(actual_words.numpy().tobytes()).hexdigest()
            if not mismatches and not reversed_diffs:
                result["candidate_ms"] = warm_gpu_median_ms(lambda: project(gpu_x), repetitions=5)
                result["selected_words"] = count_selected(gpu_x, candidate)
                if profile_stages:
                    result["stage_profile"] = profile(gpu_x, candidate)
                focal = x[offset:offset + 8].contiguous()
                changed = x[-8:].contiguous()
                oracle, _ = certify_tiled_fp64_bf16_projection(focal, weight, output_tile=2048)
                changed_oracle, _ = certify_tiled_fp64_bf16_projection(changed, weight, output_tile=2048)
                result["m8_graph"] = assess_projection_replay_witness(
                    focal.cuda(), oracle.cuda(), project, changed=changed.cuda(), changed_oracle=changed_oracle.cuda())
                if packed_graph:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    output = candidate.view(torch.bfloat16).cuda()
                    result["packed_graph"] = assess_projection_replay_witness(
                        gpu_x, output, project, changed=gpu_x.flip(0), changed_oracle=output.flip(0))
                    result["graph_memory"] = dict(
                        allocated_before_bytes=before,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        allocator_cap_bytes=2 * 1024**3)
                if graph_timing:
                    result["graph_timing_ms"] = measure_graph_latency(gpu_x, gpu_weight, project, candidate)
                result["stock_ms"] = warm_gpu_median_ms(lambda: rocm_unquantized_gemm_impl(gpu_x, gpu_weight),
                                                         repetitions=3)
            panels.append(result)
        results.append(dict(rank=rank, placements=panels))
    return dict(midpoint_interval_controls=True, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--partitioned", action="store_true")
    parser.add_argument('--wide-tiles', action='store_true')
    parser.add_argument("--fused-center", action="store_true")
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--heldout-device-b", action="store_true")
    parser.add_argument("--checkpoint-weight", type=Path)
    parser.add_argument("--output-tile", choices=(32, 64, 128), type=int, default=32)
    parser.add_argument("--packed-graph", action="store_true")
    parser.add_argument("--graph-timing", action="store_true")
    args = parser.parse_args()
    print(json.dumps(screen(args.captures, args.manifest, partitioned=args.partitioned, wide_tiles=args.wide_tiles, fused_center=args.fused_center,
                            profile_stages=args.profile_stages, heldout_device_b=args.heldout_device_b,
                            checkpoint_weight=args.checkpoint_weight, output_tile=args.output_tile, packed_graph=args.packed_graph, graph_timing=args.graph_timing), indent=2))
