"""Measure a bounded parallel exact candidate on authenticated packed QSA operands."""

import argparse
from functools import partial
from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open

from bf16_partials_device import fused_partition_center, partial_products
from qwen_r9700_lab.invariance_screen import Case, StockObservation, assess_exact_reference
from qwen_r9700_lab.linear_policy_evidence import (
    certify_fp64_bf16_projection, partitioned_projection, round_fp64_to_bf16, validate_bf16_certificate_range, warm_gpu_median_ms,
)
from selective_fp64_device import reround_compact, reround_masked, round_interval, sum_partitions, sum_partition_interval
from verifier_projection_panel import assess_graph


def bits(value):
    return value.detach().cpu().contiguous().view(torch.int16)


def digest(value):
    data = bits(value).view(torch.uint8).numpy()
    return sha256(data.tobytes()).hexdigest()


def row_digest(value):
    data = bits(value).view(torch.uint8).numpy()
    return sha256("".join(sha256(row.tobytes()).hexdigest() for row in data).encode("ascii")).hexdigest()


def load_weight(model, manifest):
    name = f"model.language_model.layers.{manifest['layer']}.self_attn.indexer.index_qk_proj.weight"
    path = model / json.loads((model / "model.safetensors.index.json").read_text())["weight_map"][name]
    with safe_open(path, framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(name)
    if (weight.shape != (640, 2048) or weight.dtype != torch.bfloat16
            or digest(weight) != manifest["weight"]):
        raise ValueError("checkpoint weight does not match the authenticated BF16 descriptor")
    return weight


def load_panel(captures, manifest, rank, size):
    path = captures / f"qsa-private-panel-rank{rank}-m{size}.pt"
    if path.stat().st_mode & 0o077 or path.stat().st_size > 16 * 1024**2:
        raise ValueError("retained projection fixture exceeds its private capture bounds")
    if "private_fixtures" in manifest:
        sealed_file, = [item for item in manifest["private_fixtures"]
                        if item["rank"] == rank and item["packed"] == size]
        with path.open("rb") as stream:
            actual_digest = file_digest(stream, "sha256").hexdigest()
        if sealed_file["size"] != path.stat().st_size or sealed_file["file_sha256"] != actual_digest:
            raise ValueError("private projection fixture changed after sealing")
    data = torch.load(path, weights_only=True, map_location="cpu")
    expected = manifest["ranks"][str(rank)][str(size)]
    start = expected["first_row"]
    span = manifest["span"]
    if (set(data) != {"hidden", "raw_q", "raw_k"} or not 0 <= start <= size - span
            or any(value.dtype != torch.bfloat16 for value in data.values())
            or data["hidden"].shape != (size, 2048)
            or data["raw_q"].shape != (span, 512) or data["raw_k"].shape != (span, 128)):
        raise ValueError("packed fixture does not match the sealed layout")
    focal = slice(start, start + span)
    actual = {"input": row_digest(data["hidden"][focal]),
              "raw-q": row_digest(data["raw_q"]), "raw-k": row_digest(data["raw_k"])}
    if actual != expected["rows"]:
        raise ValueError("retained projection operands or stock output differ from the seal")
    return data["hidden"], torch.cat((data["raw_q"], data["raw_k"]), dim=1), focal


def certify_packed_reference(model, captures, manifest_path):
    """Independently certify all rows, including peers, with bounded host allocations."""
    manifest = json.loads(manifest_path.read_text())
    if manifest["span"] != 1424 or len(manifest.get("private_fixtures", [])) != 4:
        raise ValueError("expected all four sealed packed QSA fixtures")
    weight = load_weight(model, manifest)
    reports = []
    for rank in (0, 1):
        for size in (2846, 2853):
            inputs, stock, focal = load_panel(captures, manifest, rank, size)
            reference = torch.empty((size, len(weight)), dtype=torch.bfloat16)
            disputed = []
            for offset in range(0, size, 512):
                tile = inputs[offset:offset + 512]
                output, proof = certify_fp64_bf16_projection(tile, weight)
                if proof["failed_coordinates"]:
                    raise ValueError(f"independent packed BF16 rounding failed at {rank=}, {size=}, {offset=}")
                reference[offset:offset + len(tile)].copy_(output)
                disputed.extend([offset + row, col] for row, col in proof["rational_coordinates"])
                if len(disputed) > 256:
                    raise ValueError("packed reference exceeded the rational adjudication budget")
            reports.append(dict(rank=rank, packed_rows=size, words=reference.numel(),
                                rational_coordinates=disputed, full_reference=digest(reference),
                                focal_reference=digest(reference[focal]),
                                stock_focal_differences=int((bits(stock) != bits(reference[focal])).sum())))
    return dict(layer=manifest["layer"], weight_sha256=manifest["weight"], reports=reports)


def build_gemm_center_projection(weight, *, bf16_center=False, max_tile_rows=None,
                                 masked_recompute=reround_masked):
    """Screen a conventional FP32 center with an FP64 norm bound and exact fallback."""
    if torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 GEMM certificate requires highest matmul precision")
    channels, inner = weight.shape
    weight32 = weight.float() if not bf16_center else None
    weight_norm = weight.double().norm(dim=1)
    eps32, eps64 = 2.0**-24, 2.0**-53
    budget = inner * eps32 / (1 - inner * eps32) + 4 * inner * eps64 / (1 - inner * eps64)
    tile_rows = max_tile_rows or (32 * 2048) // channels

    def classify(chunk):
        estimate = (torch.mm(chunk, weight.T, out_dtype=torch.float32) if bf16_center
                    else chunk.float() @ weight32.T).double()
        radius = chunk.double().norm(dim=1)[:, None] * weight_norm[None, :] * budget
        return round_interval(estimate, radius)

    def project(value):
        result = torch.empty((len(value), channels), device=value.device, dtype=value.dtype)
        for offset in range(0, len(value), tile_rows):
            chunk = value[offset:offset + tile_rows]
            rounded, mask = classify(chunk)
            result[offset:offset + len(chunk)].copy_(masked_recompute(chunk, weight, mask, rounded))
        return result

    def selected_words(value):
        return sum(int(classify(chunk)[1].sum()) for chunk in value.split(tile_rows))

    return project, selected_words


def compare_certified_paths(model, captures, manifest_path, certificate_path):
    """Measure independent GPU implementations against the certified full panels."""
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise ValueError("path comparison requires one isolated gfx1201")
    manifest = json.loads(manifest_path.read_text())
    layer = manifest["layer"]
    proof = json.loads(certificate_path.read_text())["layers"][str(layer)]
    if sha256(manifest_path.read_bytes()).hexdigest() != proof["manifest_sha256"]:
        raise ValueError("scope differs from the certified packed reference")
    weight_cpu = load_weight(model, manifest)
    weight = weight_cpu.cuda()
    weight64 = weight.double()
    staged, _, _ = build_partitioned_exact_projection(weight)
    validate_bf16_certificate_range(weight_cpu)
    gemm_center, selected_words = build_gemm_center_projection(weight)

    def direct(value):
        center = value.double() @ weight64.T
        return round_interval(center, torch.zeros_like(center))[0]

    def stock(value):
        return rocm_unquantized_gemm_impl(value, weight, None)

    def exact(value):
        result, evidence = certify_fp64_bf16_projection(value.cpu(), weight_cpu)
        if evidence["failed_coordinates"]:
            raise ValueError("independent graph input rounding failed")
        return result.to(value.device)

    reports = []
    for row in proof["reports"]:
        rank, size = row["rank"], row["packed_rows"]
        inputs, frozen, focal = load_panel(captures, manifest, rank, size)
        validate_bf16_certificate_range(inputs)
        values = inputs.cuda()
        if digest(stock(values)[focal]) != digest(frozen):
            raise ValueError("packed stock changed against frozen focal witness")
        measurements = {}
        for name, run in (("staged", staged), ("direct_fp64", direct), ("fp32_center", gemm_center)):
            actual = digest(run(values))
            flipped = digest(run(values.flip(0)).flip(0))
            sample = values[focal][:8]
            graph = assess_graph(sample, exact(sample), exact, run)
            measurements[name] = dict(full_output=actual, reversed_output=flipped, graph=graph,
                                      operation_ms=warm_gpu_median_ms(lambda: run(values)))
        reports.append(dict(rank=rank, packed_rows=size, certified=row["full_reference"],
                            stock_ms=warm_gpu_median_ms(lambda: stock(values)), paths=measurements,
                            fp32_selected_words=selected_words(values), total_words=len(values) * len(weight)))
    return dict(layer=layer, reports=reports)


def verify_compact_masks():
    """Check empty, mixed, dense and tail masks with a fixed graph replay."""
    rows = (torch.arange(3 * 2048, device="cuda").reshape(3, 2048) % 11 - 5).to(torch.bfloat16)
    weight = (torch.arange(47 * 2048, device="cuda").reshape(47, 2048) % 7 - 3).to(torch.bfloat16)
    expected = round_fp64_to_bf16(rows.cpu().double() @ weight.cpu().double().T).cuda()
    positions = torch.arange(expected.numel(), device="cuda").reshape_as(expected)
    static_mask = torch.zeros_like(expected, dtype=torch.bool)
    output = torch.empty_like(expected)
    sentinel = -7.0

    def apply():
        output.fill_(sentinel)
        reround_compact(rows, weight, static_mask, output)

    current = torch.cuda.current_stream()
    warm = torch.cuda.Stream()
    warm.wait_stream(current)
    with torch.cuda.stream(warm):
        apply()
    current.wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply()

    cases = {"empty": positions < 0, "mixed": positions % 7 == 0,
             "dense": positions >= 0, "tail": positions >= 128}
    for mask in cases.values():
        static_mask.copy_(mask)
        graph.replay()
        if not torch.equal(bits(output), bits(torch.where(mask, expected, sentinel))):
            raise ValueError("compact fallback graph failed a bounded mask control")
    return list(cases)


def build_partitioned_exact_projection(weight, *, width=16, interval_round=round_interval,
                          masked_recompute=reround_masked, max_tile_rows=None, partial_tile=(16,32), **options):
    """Build a bounded exact BF16 projection with the shared interval policy."""
    storage_limit = 32 * 1024**2
    channels, inner = weight.shape
    byte_row = (inner // width) * channels * 4
    if max_tile_rows is None:
        max_tile_rows = (32 * 2048) // channels
    elif not (((channels, inner) == (2048, 256) and 1 <= max_tile_rows <= 256)
              or ((channels, inner, width) == (8192, 256, 16) and 1 <= max_tile_rows <= 64)):
        raise ValueError("custom diagnostic tile limit requires a bounded K256 shard")
    tile_rows = min(storage_limit // byte_row, max_tile_rows)
    _, selective = partitioned_projection(
        weight, direct=True, interval_round=interval_round, masked_recompute=masked_recompute,
        sum_partials=sum_partitions, bf16_products=True,
        partial_product=partial(partial_products, tile=partial_tile),
        width=width, temporary_limit=storage_limit, **options,
    )

    def candidate(value):
        output = torch.empty((len(value), channels), device=value.device, dtype=value.dtype)
        for offset in range(0, len(value), tile_rows):
            chunk = value[offset:offset + tile_rows]
            output[offset:offset + len(chunk)].copy_(selective(chunk)[0])
        return output

    return candidate, selective, tile_rows


def screen(model, captures, manifest_path, partition_width=16, profile_stages=False, fallback="masked", center="staged", certificate="norm", fuse_interval=False, partial_tile="16x32", profile_packed=False, masked_items=4, mhm_fused=False):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1:
        raise ValueError("operation panel requires one isolated physical GPU")
    architecture = torch.cuda.get_device_properties(0).gcnArchName
    if not architecture.startswith("gfx1201"):
        raise ValueError("operation panel requires gfx1201")
    if mhm_fused and (partition_width, profile_stages, fallback, center, certificate,
                      fuse_interval, partial_tile, profile_packed, masked_items) != (
                          16, False, "masked", "staged", "norm", False, "16x32", False, 4):
        raise ValueError("MHM fused screen requires the default interval options")
    if profile_packed and not profile_stages:
        raise ValueError("packed profiling requires --profile-stages")
    mask_controls = verify_compact_masks() if fallback == "compact" else []
    manifest = json.loads(manifest_path.read_text())
    if manifest["span"] != 1424 or set(manifest["ranks"]) != {"0", "1"}:
        raise ValueError("unexpected sealed operation span")
    weight_cpu = load_weight(model, manifest)
    weight = weight_cpu.cuda()
    cpu_weight_fp64 = weight_cpu.double()
    storage_limit = 32 * 1024**2
    byte_row = (weight.shape[1] // partition_width) * weight.shape[0] * 4
    interval_masks = None

    def observed_interval(center, error):
        result, mask = round_interval(center, error)
        if interval_masks is not None:
            interval_masks.append(mask)
        return result, mask

    if fallback != "masked" and masked_items != 4:
        raise ValueError("masked items apply only to the masked fallback")
    reround = partial(reround_masked, items=masked_items) if fallback == "masked" else reround_compact
    abs_weight = grouped_weight = None
    if certificate != "norm":
        validate_bf16_certificate_range(weight_cpu)
    if certificate == "absolute":
        abs_weight = weight.float().abs().T.contiguous()
    eps32 = 2.0**-24
    inner = weight.shape[1]
    group_width = 128
    reduction_length = inner if certificate == "absolute" else inner // group_width
    gamma = reduction_length * eps32 / (1 - reduction_length * eps32)

    def grouped_norms(values):
        norms = values.reshape(len(values), -1, group_width).double().norm(dim=-1).float()
        # An FP32 step also covers the preceding FP64 norm's rounding error.
        return torch.nextafter(norms, torch.full_like(norms, torch.inf))

    if certificate == "block-norm":
        if inner % group_width:
            raise ValueError("block certificate requires complete 128-element groups")
        grouped_weight = grouped_norms(weight).T.contiguous()

    def magnitude_upper(rows):
        if certificate == "absolute":
            center = rows.float().abs() @ abs_weight
        else:
            center = grouped_norms(rows) @ grouped_weight
        inflated = center.double() / (1 - gamma)
        return torch.nextafter(inflated, torch.full_like(inflated, torch.inf))

    def fused_round(partial, radius):
        result, mask = sum_partition_interval(partial, radius)
        if interval_masks is not None:
            interval_masks.append(mask)
        return result, mask

    if fuse_interval:
        # Include a cancellation control and both sides of a BF16 tie at a non-power-of-two output size.
        control_partials = torch.tensor([[[1.0, -1.0, 2.0**15]],
                                [[2.0**-8, -2.0**-8, -2.0**15]],
                                [[2.0**-30, -2.0**-30, 0.0]]], device="cuda")
        error = torch.tensor([[2.0**-29, 0.0, 0.0]], dtype=torch.float64, device="cuda")
        expected, expected_mask = round_interval(sum_partitions(control_partials), error)
        actual, mask = sum_partition_interval(control_partials, error)
        if not torch.equal(bits(actual), bits(expected)) or not torch.equal(mask, expected_mask):
            raise ValueError("fused partition interval disagrees with staged controls")

    start = perf_counter()
    candidate, selective, tile_rows = build_partitioned_exact_projection(
        weight, width=partition_width, interval_round=observed_interval if profile_stages else round_interval,
        masked_recompute=reround,
        fused_center=fused_partition_center if center == "fused" else None,
        magnitude_bound=magnitude_upper if certificate != "norm" else None,
        partition_interval=fused_round if fuse_interval else None,
        partial_tile=tuple(map(int, partial_tile.split("x"))),
    )
    if mhm_fused:
        from bf16_fused_exact_prefill import controls, run_fused

        if weight.shape != (640, 2048) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("MHM fused screen requires the sealed QSA descriptor")
        controls()

        def candidate(value):
            if (value.ndim != 2 or value.shape[1] != 2048 or not 1 <= len(value) <= 2853
                    or value.dtype != torch.bfloat16 or not value.is_contiguous()
                    or value.device != weight.device):
                raise ValueError("MHM fused screen received unsupported QSA activation geometry")
            output = torch.empty((len(value), 640), dtype=value.dtype, device=value.device)
            run_fused(value, weight, output)
            return output

    torch.cuda.synchronize()
    setup_seconds = perf_counter() - start

    def exact(value):
        return round_fp64_to_bf16(value.detach().cpu().double() @ cpu_weight_fp64.T)

    def stock(value):
        return rocm_unquantized_gemm_impl(value, weight, None)

    rows = []
    focal_references = {}
    adjudication = {}
    for rank in (0, 1):
        stock_arms, candidate_arms, independent_arms = [], [], []
        for size in (2846, 2853):
            cpu_input, frozen_stock, focal = load_panel(captures, manifest, rank, size)
            if certificate != "norm":
                validate_bf16_certificate_range(cpu_input)
            inputs = cpu_input.cuda()
            oracle = exact(cpu_input)
            actual = bits(candidate(inputs))
            reverse = bits(candidate(inputs.flip(0).contiguous()).flip(0))
            isolated = bits(stock(inputs))[focal]
            reference_sha = digest(oracle[focal])
            case = Case(size, focal.start)
            operand_sha = sha256((digest(cpu_input[focal]) + manifest["weight"]).encode("ascii")).hexdigest()
            stock_arms.append(StockObservation(case, operand_sha, digest(frozen_stock)))
            candidate_arms.append(StockObservation(case, operand_sha, digest(actual[focal])))
            independent_arms.append(StockObservation(case, operand_sha, reference_sha))
            if focal_references.setdefault(rank, reference_sha) != reference_sha:
                raise ValueError("authenticated focal reference changed between packed geometries")
            sample = inputs[focal][:8]
            graph = assess_graph(sample, exact(sample).to(sample.device),
                                 lambda x: exact(x).to(x.device), candidate)
            geometry_exact = int((actual != bits(oracle)).sum())
            reverse_exact = int((actual != reverse).sum())
            report = dict(
                rank=rank, packed_rows=size, first_row=focal.start, focal_reference=reference_sha,
                candidate_errors=geometry_exact, reversed_errors=reverse_exact,
                frozen_stock_errors=int((bits(frozen_stock) != bits(oracle[focal])).sum()),
                isolated_stock_errors_to_frozen=int((isolated != bits(frozen_stock)).sum()),
                graph_m8=graph, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            )
            if not geometry_exact and not reverse_exact and all(graph.values()):
                report["isolated_candidate_ms"] = warm_gpu_median_ms(lambda: candidate(inputs))
                report["isolated_stock_ms"] = warm_gpu_median_ms(lambda: stock(inputs))
            if profile_stages:
                from gdn_static_arithmetic import measure_stages

                sample = inputs[focal][:tile_rows]
                sample_oracle = exact(sample)
                if certificate != "norm":
                    independent_abs = sample.detach().cpu().double().abs() @ cpu_weight_fp64.abs().T
                    if not bool((magnitude_upper(sample).cpu() >= independent_abs).all()):
                        raise ValueError("device magnitude bound undershot the independent control")
                interval_masks = []
                profiled, _ = selective(sample)
                if len(interval_masks) != 1 or not torch.equal(bits(profiled), bits(sample_oracle)):
                    raise ValueError("stage profile failed exact output control")
                selected = int(interval_masks[0].sum())
                interval_masks_bytes = interval_masks[0].detach().cpu().contiguous().numpy().tobytes()
                interval_masks = None
                report["profile"] = dict(rows=len(sample), selected_words=selected,
                                         total_words=profiled.numel(),
                                         selection_sha256=sha256(interval_masks_bytes).hexdigest(),
                                         stage_ms=measure_stages(
                                             selective, sample, sample_oracle,
                                             stages=("error_bound", "input_pack", "batched_product",
                                                     "sum_interval", "masked_fallback") if fuse_interval else None))
                if profile_packed:
                    chunks = []
                    for offset in range(0, len(inputs), tile_rows):
                        chunk = inputs[offset:offset + tile_rows]
                        expected = oracle[offset:offset + len(chunk)]
                        interval_masks = []
                        profiled, _ = selective(chunk)
                        if len(interval_masks) != 1 or not torch.equal(bits(profiled), bits(expected)):
                            raise ValueError(f"packed stage profile changed output at row {offset}")
                        mask = interval_masks[0].detach().cpu().contiguous()
                        interval_masks = None
                        chunks.append(dict(
                            start_row=offset, rows=len(chunk), selected_words=int(mask.sum()),
                            total_words=mask.numel(), selection_sha256=sha256(mask.numpy().tobytes()).hexdigest(),
                            stage_ms=measure_stages(
                                selective, chunk, expected,
                                stages=("error_bound", "input_pack", "batched_product",
                                        "sum_interval", "masked_fallback") if fuse_interval else None,
                            ),
                        ))
                    report["packed_profile"] = chunks
            rows.append(report)
        adjudication[rank] = assess_exact_reference(stock_arms, candidate_arms, independent_arms)
    return dict(reference_adjudication=adjudication, mhm_fused=mhm_fused, fuse_interval=fuse_interval, architecture=architecture, tile_rows=tile_rows, partition_width=partition_width, fallback=fallback, center=center, certificate=certificate,
                partial_buffer_bytes=tile_rows * byte_row if center == "staged" and not mhm_fused else 0,
                partial_buffer_limit=storage_limit, masked_items=masked_items,
                mask_graph_controls=mask_controls,
                setup_seconds=setup_seconds, reports=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("manifest_path", metavar="manifest", type=Path)
    parser.add_argument("--partition-width", type=int, choices=(16, 32, 64, 128), default=16)
    parser.add_argument("--mhm-fused", action="store_true",
                        help="screen the pinned raw MHM fused exact kernel on the sealed QSA descriptor")
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--profile-packed", action="store_true",
                        help="profile every bounded chunk against the packed reference")
    parser.add_argument("--masked-items", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--fallback", choices=("masked", "compact"), default="masked")
    parser.add_argument("--center", choices=("staged", "fused"), default="staged")
    parser.add_argument("--certificate", choices=("norm", "absolute", "block-norm"), default="norm")
    parser.add_argument("--fuse-interval", action="store_true")
    parser.add_argument("--partial-tile", choices=("16x32", "32x32", "32x64"), default="16x32")
    parser.add_argument("--certify-packed-reference", action="store_true")
    parser.add_argument("--compare-certified-paths", type=Path, metavar="CERTIFICATE")
    args = vars(parser.parse_args())
    comparison = args.pop("compare_certified_paths")
    reference_only = args.pop("certify_packed_reference")
    if comparison is not None:
        result = compare_certified_paths(*(args[key] for key in ("model", "captures", "manifest_path")), comparison)
    elif reference_only:
        result = certify_packed_reference(*(args[key] for key in ("model", "captures", "manifest_path")))
    else:
        result = screen(**args)
    print(json.dumps(result, indent=2, allow_nan=False))
