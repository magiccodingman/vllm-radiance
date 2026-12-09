"""Screen exact shared-expert routes on the frozen owner-order pair."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from qsa_exact_operation_panel import build_gemm_center_projection, build_partitioned_exact_projection, digest
from tp1_projection_screen import read_projection_weight


def load_operand(captures, hashes, order, stage, *, layer=None):
    import torch

    prefix = f"qsa-pair-{order}" if layer is None else f"qsa-pair-{order}-layer{layer}"
    filename = f"{prefix}-shared-{stage}.pt"
    path = captures / filename
    if (path.stat().st_mode & 0o077 or not 0 < path.stat().st_size < 2 * 1024**2
            or sha256(path.read_bytes()).hexdigest() != hashes[filename]):
        raise ValueError("frozen shared expert operands failed custody")
    return torch.load(path, map_location="cpu", weights_only=True)


def screen(model, captures, receipt):
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms
    from selective_fp64_device import round_interval, scalar_projection
    from verifier_projection_panel import assess_graph
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected exactly one physical gfx1201")
    torch.set_float32_matmul_precision("highest")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    evidence = json.loads(receipt.read_text())
    result = {}
    for name, input_stage in (("down", "activation"), ("shared-gate", "input")):
        saved = evidence["independent"][name]
        weight = read_projection_weight(model, index, saved["weight_key"])
        if digest(weight) != saved["weight_sha256"]:
            raise ValueError("checkpoint weight disagrees with the frozen trace")
        w = weight.cuda()
        f32, f64 = w.float(), w.double()

        def load(order, stage):
            return load_operand(captures, evidence["fixture_sha256"], order, stage)

        orders = ("focal-first", "focal-last")
        inputs = [load(order, input_stage) for order in orders]
        outputs = [load(order, name) for order in orders]
        expected, certificate = certify_fp64_bf16_projection(inputs[0], weight)
        swap = lambda tensor: torch.cat(tuple(reversed(tensor.split(128))))
        if digest(inputs[0]) != digest(swap(inputs[1])) or certificate["failed_coordinates"]:
            raise ValueError("shared expert owner inputs or reference failed authentication")
        native = lambda value: rocm_unquantized_gemm_impl(value, w, None)
        gpu_inputs = [rows.cuda() for rows in inputs]
        for rows, target in zip(gpu_inputs, outputs, strict=True):
            if digest(native(rows)) != digest(target):
                raise ValueError(f"offline stock {name} did not reproduce the frozen projection")

        def fp64(rows):
            out = F.linear(rows.double(), f64)
            return round_interval(out, torch.zeros_like(out))[0]

        policies = {
            "stock": native,
            "batch-invariant": lambda rows: linear_batch_invariant(rows, w),
            "fp32": lambda rows: F.linear(rows.float(), f32).to(torch.bfloat16),
            "direct-fp64": fp64,
        }
        if name == "shared-gate":
            policies["direct-fp64-scalar"] = lambda rows: scalar_projection(rows, w)
        else:
            for width in (16, 64, 128):
                candidate, _, _ = build_partitioned_exact_projection(w, width=width)
                policies[f"selective-width-{width}"] = candidate

        def different(a, b):
            return int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())

        for policy, run in policies.items():
            # Each policy gets the same order, layout, and timing envelope.
            a, b = [run(rows) for rows in gpu_inputs]
            mismatches = [different(a, expected), different(swap(b), expected)]
            entry = dict(fp64_mismatches=mismatches, order_mismatches=different(a, swap(b)),
                         operation_ms=[warm_gpu_median_ms(lambda: run(rows)) for rows in gpu_inputs])
            if not any(mismatches):
                entry["graph"] = assess_graph(gpu_inputs[0], expected.cuda(), fp64, run, changed=gpu_inputs[1])
            result.setdefault(name, {})[policy] = entry
    return result


def screen_heldout(model, captures, receipt, *, mhm=False, layers=(1, 5)):
    """Repack each exact live activation tensor to isolate placement from upstream drift."""
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms
    from selective_fp64_device import round_interval
    from verifier_projection_panel import assess_graph
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected exactly one physical gfx1201")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    evidence = json.loads(receipt.read_text())["layers"]
    if (not layers or len(layers) > 4 or len(set(layers)) != len(layers)
            or any(str(layer) not in evidence for layer in layers)):
        raise ValueError("expected up to four distinct sealed layers")
    matrix = []
    for layer in layers:
        key = f"model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight"
        weight = read_projection_weight(model, index, key)
        if weight.shape != (2048, 512):
            raise ValueError("held-out shared down descriptor changed")
        w, f64 = weight.cuda(), weight.cuda().double()

        def stock(value):
            return rocm_unquantized_gemm_impl(value, w, None)

        def canonical(value):
            output = F.linear(value.double(), f64)
            return round_interval(output, torch.zeros_like(output))[0]

        def swap(value):
            return torch.cat((value[128:], value[:128]))

        def differences(a, b):
            return [int((x.view(torch.int16) != y.view(torch.int16)).sum())
                    for x, y in zip(a.cpu().split(128), b.cpu().split(128), strict=True)]

        hashes = evidence[str(layer)]["fixture_sha256"]
        for order in ("focal-first", "focal-last"):
            operand = load_operand(captures, hashes, order, "activation", layer=layer)
            capture = load_operand(captures, hashes, order, "down", layer=layer)
            if operand.shape != (256, 512) or capture.shape != (256, 2048):
                raise ValueError("invalid held-out shared down operands")
            expected, certificate = certify_fp64_bf16_projection(operand, weight)
            rows = operand.cuda()
            live = stock(rows)
            if digest(live) != digest(capture) or certificate["failed_coordinates"]:
                raise ValueError("held-out replay changed frozen stock or independent output")
            reversed_rows = swap(rows)
            a, b = canonical(rows), swap(canonical(reversed_rows))
            matches = digest(a) == digest(b) == digest(expected)
            graph = assess_graph(rows, expected.cuda(), canonical, canonical, changed=reversed_rows) if matches else {}
            variants = {}
            if mhm:
                from bf16_dual_wmma_prefill import launch

                for mode in ("dual", "group2"):
                    def project(value):
                        out = torch.empty_like(live[:len(value)])
                        launch(mode, value, w, out, 64)
                        return out

                    packed = project(rows)
                    swapped = swap(project(reversed_rows))
                    variants[mode] = dict(
                        reference_differences=differences(packed, a),
                        swapped_reference_differences=differences(swapped, a),
                        placement_differences=differences(packed, swapped),
                        single_row_exact=digest(project(rows[:1])) == digest(a[:1]),
                        graph=assess_graph(rows, packed, project, project, changed=reversed_rows),
                        operation_ms=warm_gpu_median_ms(lambda: project(rows)),
                    )
            matrix.append(dict(layer=layer, order=order, weight_sha256=digest(weight),
                               input_sha256=digest(operand), reference_sha256=digest(expected),
                               frozen_stock_sha256=digest(capture), repacked_stock_sha256=digest(swap(stock(reversed_rows))),
                               stock_placement_differences=differences(live, swap(stock(reversed_rows))),
                               candidate_independent_exact=matches, graph=graph, variants=variants,
                               stock_ms=warm_gpu_median_ms(lambda: stock(rows)),
                               exact_ms=warm_gpu_median_ms(lambda: canonical(rows))))
    return matrix


def screen_checkpoint_family(model, captures, receipt, *, scalar=False, tp2_rank=None):
    """Transfer one authenticated activation batch across all checkpoint weights."""
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms
    from selective_fp64_device import round_interval, scalar_projection
    from verifier_projection_panel import assess_graph
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise ValueError("expected exactly one physical gfx1201")
    index_bytes = (model / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    evidence = json.loads(receipt.read_text())
    control_layer, input_stage, output_stage, shape = (
        (18, "input", "shared-gate", (1, 2048)) if scalar else (2, "activation", "down", (2048, 512))
    )
    if tp2_rank is None:
        hashes = evidence["fixture_sha256"] if scalar else evidence["layers"]["2"]["fixture_sha256"]
        source = load_operand(captures, hashes, "focal-first", input_stage, layer=control_layer)
        frozen = load_operand(captures, hashes, "focal-first", output_stage, layer=control_layer)
    else:
        control_layer = 1
        control = evidence["layer1_rank_local_reference"][str(tp2_rank)]["orders"]["focal-first"]

        def load(stage, field):
            path = captures / f"shared-tp2-focal-first-rank{tp2_rank}-layer1-{stage}.pt"
            if (path.stat().st_mode & 0o077 or not 0 < path.stat().st_size < 2 * 1024**2
                    or sha256(path.read_bytes()).hexdigest() != control["fixture_sha256"][stage]):
                raise ValueError("TP2 family input or output failed custody")
            value = torch.load(path, map_location="cpu", weights_only=True)
            if digest(value) != control[field]:
                raise ValueError("TP2 family frozen digest changed")
            return value

        source = load("down-input", "input_sha256")
        frozen = load("down-stock", "stock_sha256")
    input_width = shape[1] if tp2_rank is None else shape[1] // 2
    if source.shape != (256, input_width) or frozen.shape != (256, shape[0]):
        raise ValueError("unexpected authenticated family input or output")
    rows = source.cuda()

    def swap(value):
        return torch.cat((value[128:], value[:128]))

    changed = swap(rows)
    frozen_other = None
    if scalar:
        other = load_operand(captures, hashes, "focal-last", input_stage, layer=control_layer)
        if digest(changed) != digest(other):
            raise ValueError("frozen scalar gate inputs did not match after reordering")
        frozen_other = swap(load_operand(captures, hashes, "focal-last", output_stage, layer=control_layer))
    sites = []
    for layer in range(40):
        suffix = "shared_expert_gate.weight" if scalar else "shared_expert.down_proj.weight"
        key = f"model.language_model.layers.{layer}.mlp.{suffix}"
        weight = read_projection_weight(model, index, key)
        if weight.shape != shape:
            raise ValueError("checkpoint shared-expert descriptor changed")
        if tp2_rank is not None:
            weight = weight.split(input_width, dim=1)[tp2_rank].contiguous()
        expected, audit = certify_fp64_bf16_projection(source, weight)
        if audit["failed_coordinates"]:
            raise ValueError(f"checkpoint family reference failed at layer {layer}")
        w = weight.cuda()
        w64 = w.double()

        def stock(value):
            return rocm_unquantized_gemm_impl(value, w, None)

        def exact(value):
            if scalar:
                return scalar_projection(value, w)
            center = F.linear(value.double(), w64)
            return round_interval(center, torch.zeros_like(center))[0]

        stock_a, stock_b = stock(rows), swap(stock(changed))
        if layer == control_layer:
            if tp2_rank is not None and (digest(weight) != evidence["layer1_rank_local_reference"][str(tp2_rank)]["weight_sha256"]
                                         or digest(expected) != control["reference_sha256"]):
                raise ValueError("live TP2 layer-one rank-local oracle changed")
            if digest(stock_a) != digest(frozen) or (
                frozen_other is not None and digest(stock_b) != digest(frozen_other)
            ):
                raise ValueError("live stock family control changed")
        candidate_a, candidate_b = exact(rows), swap(exact(changed))
        canonical = digest(expected)
        graph = {}
        timings = {}
        graph_layers = (0, 18, 24, 39) if scalar else (4, 12, 24, 39)
        if layer in graph_layers:
            graph = assess_graph(rows, expected.cuda(), exact, exact, changed=changed)
            timings = dict(stock_ms=warm_gpu_median_ms(lambda: stock(rows)),
                           exact_ms=warm_gpu_median_ms(lambda: exact(rows)))
        sites.append(dict(layer=layer, weight_sha256=digest(weight), canonical_sha256=canonical,
                          original_stock_sha256=digest(stock_a), repacked_stock_sha256=digest(stock_b),
                          stock_differences=int((stock_a.view(torch.int16) != stock_b.view(torch.int16)).sum()),
                          reference_exact=digest(candidate_a) == digest(candidate_b) == canonical,
                          rational_checks=audit["exact_rational_checks"], graph=graph, timings=timings))
    return dict(index_sha256=sha256(index_bytes).hexdigest(), input_sha256=digest(source), sites=sites)


def screen_tp2_shards(model, captures, receipt):
    """Model the shared branch's sharded arithmetic before its live TP collective."""
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, warm_gpu_median_ms
    from selective_fp64_device import round_interval, scalar_projection
    from verifier_projection_panel import assess_graph
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise ValueError("expected one isolated gfx1201")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    hashes = json.loads(receipt.read_text())["fixture_sha256"]
    inputs, activation = (load_operand(captures, hashes, "focal-first", name, layer=18)
                          for name in ("input", "activation"))
    other_inputs, other_activation = (load_operand(captures, hashes, "focal-last", name, layer=18)
                                       for name in ("input", "activation"))

    def swap(value):
        return torch.cat((value[128:], value[:128]))

    def certify(rows, weight):
        output, audit = certify_fp64_bf16_projection(rows, weight)
        if audit["failed_coordinates"]:
            raise ValueError("independent TP2 shard rounding did not certify")
        return output

    def count(a, b):
        return int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())

    if (inputs.shape != (256, 2048) or activation.shape != (256, 512)
            or digest(inputs) != digest(swap(other_inputs)) or digest(activation) != digest(swap(other_activation))):
        raise ValueError("expected authenticated equal owner operands")
    input_gpu = inputs.cuda()
    reports = []
    for layer in (0, 4, 18, 39):
        prefix = f"model.language_model.layers.{layer}.mlp"
        down = read_projection_weight(model, index, prefix + ".shared_expert.down_proj.weight")
        gate = read_projection_weight(model, index, prefix + ".shared_expert_gate.weight")
        if down.shape != (2048, 512) or gate.shape != (1, 2048):
            raise ValueError("unexpected shared branch shard geometry")
        gate_ref = certify(inputs, gate)
        gate_gpu = gate.cuda()
        gate_value = scalar_projection(input_gpu, gate_gpu)
        if count(gate_value, gate_ref) or count(swap(scalar_projection(swap(input_gpu), gate_gpu)), gate_ref):
            raise ValueError("replicated scalar gate reference changed")
        amplitude = torch.sigmoid(gate_value)
        amplitude_ref = torch.sigmoid(gate_ref.cuda())
        shards, replaced, expected, stock_a, stock_b = [], [], [], [], []
        for row_cpu, weight_cpu in zip(activation.split(256, dim=1), down.split(256, dim=1), strict=True):
            row_cpu, weight_cpu = row_cpu.contiguous(), weight_cpu.contiguous()
            reference = certify(row_cpu, weight_cpu).cuda()
            rows, w = row_cpu.cuda(), weight_cpu.cuda()
            w64 = w.double()

            def exact(value):
                center = F.linear(value.double(), w64)
                return round_interval(center, torch.zeros_like(center))[0]

            def stock(value):
                return rocm_unquantized_gemm_impl(value, w, None)

            a, b = stock(rows), swap(stock(swap(rows)))
            out, changed = exact(rows), swap(exact(swap(rows)))
            shards.append(dict(weight_sha256=digest(weight_cpu), stock_placement_differences=count(a, b),
                               candidate_reference_differences=count(out, reference),
                               candidate_repacked_differences=count(changed, reference),
                               graph=assess_graph(rows, reference, exact, exact, changed=swap(rows)),
                               stock_ms=warm_gpu_median_ms(lambda: stock(rows)),
                               exact_ms=warm_gpu_median_ms(lambda: exact(rows))))
            replaced.append(out * amplitude)
            expected.append(reference * amplitude_ref)
            stock_a.append(a * amplitude)
            stock_b.append(b * amplitude)
        reduced_ref = expected[0] + expected[1]
        single_projection = certify(activation, down).cuda() * amplitude_ref
        reports.append(dict(layer=layer, gate_weight_sha256=digest(gate), shards=shards,
                            modeled_reduced_reference_sha256=digest(reduced_ref),
                            modeled_reduced_candidate_differences=count(replaced[0] + replaced[1], reduced_ref),
                            modeled_reduced_stock_placement_differences=count(stock_a[0]+stock_a[1], stock_b[0]+stock_b[1]),
                            modeled_tp2_vs_tp1_differences=count(reduced_ref, single_projection)))
    return dict(source_layer=18, input_sha256=digest(inputs), activation_sha256=digest(activation),
                scope="two rank shards evaluated independently on one GPU; shared branch BF16 composition only",
                reports=reports)


def screen_tp2_serving(model, captures, receipt, *, schedule=False, integer_comparison=False, gemm_center=False):
    """Repack live TP2 inputs and reproduce each frozen rank-local stock output."""
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection, validate_bf16_certificate_range, warm_gpu_median_ms
    from selective_fp64_device import (
        reround_compact, reround_masked, round_certified, round_interval,
        scalar_projection, sum_partition_interval,
    )
    from verifier_projection_panel import assess_graph, assess_projection_replay_witness
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1201"):
        raise ValueError("expected one isolated gfx1201")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model.layers.18.mlp"
    down = read_projection_weight(model, index, prefix + ".shared_expert.down_proj.weight")
    gate = read_projection_weight(model, index, prefix + ".shared_expert_gate.weight")
    evidence = json.loads(receipt.read_text())
    if not evidence["observer_fidelity"] or down.shape != (2048, 512) or gate.shape != (1, 2048):
        raise ValueError("TP2 serving capture or checkpoint did not authenticate")

    def swap(value):
        return torch.cat((value[128:], value[:128]))

    def differences(a, b):
        return int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())

    results = []
    for order, panel in evidence["orders"].items():
        for record in panel["ranks"]:
            rank = record["rank"]
            stem = f"shared-tp2-{order}-rank{rank}"

            def load(stage):
                path = captures / f"{stem}-{stage}.pt"
                if (path.stat().st_mode & 0o077 or not 0 < path.stat().st_size < 2 * 1024**2
                        or sha256(path.read_bytes()).hexdigest() != record["fixture_hashes"][stage]):
                    raise ValueError("live TP2 operand custody failed")
                tensor = torch.load(path, weights_only=True, map_location="cpu")
                if digest(tensor) != record["traces"][stage]["digest"]:
                    raise ValueError("live TP2 tensor digest changed")
                return tensor

            operations = {}
            for name, weight in (("down", down.split(256, dim=1)[rank].contiguous()), ("gate", gate)):
                saved = record["reference"][name]
                rows, original = load(name + "-input"), load(name + "-stock")
                oracle, certificate = certify_fp64_bf16_projection(rows, weight)
                if (certificate["failed_coordinates"] or digest(weight) != saved["weight_sha256"]
                        or digest(oracle) != saved["reference_sha256"]):
                    raise ValueError("live TP2 independent oracle changed")
                w = weight.cuda()
                w64 = w.double()
                gpu = rows.cuda()

                def stock(value):
                    return rocm_unquantized_gemm_impl(value, w, None)

                def exact(value):
                    if name == "gate":
                        return scalar_projection(value, w)
                    center = F.linear(value.double(), w64)
                    return round_interval(center, torch.zeros_like(center))[0]

                stock_actual = stock(gpu)
                if digest(stock_actual) != digest(original):
                    raise ValueError(f"live TP2 stock replay changed at {order=} {rank=} {name=}")
                candidate, changed = exact(gpu), swap(exact(swap(gpu)))
                operations[name] = dict(
                    input_sha256=digest(rows), stock_sha256=digest(original), reference_sha256=digest(oracle),
                    weight_sha256=digest(weight), stock_placement_differences=differences(stock_actual, swap(stock(swap(gpu)))),
                    exact_candidate_differences=differences(candidate, oracle),
                    exact_repacked_differences=differences(changed, oracle),
                    graph=assess_graph(gpu, oracle.cuda(), exact, exact, changed=swap(gpu)),
                    stock_ms=warm_gpu_median_ms(lambda: stock(gpu)),
                    candidate_ms=warm_gpu_median_ms(lambda: exact(gpu)))
                if name == "down":
                    def round_only(value):
                        return round_certified(F.linear(value.double(), w64))

                    tested = round_only(gpu)
                    repacked = swap(round_only(swap(gpu)))
                    operations[name]["round_only"] = dict(
                        reference_differences=differences(tested, oracle),
                        repacked_differences=differences(repacked, oracle),
                        graph=assess_graph(gpu, oracle.cuda(), round_only, round_only, changed=swap(gpu)),
                        replay_witness=assess_projection_replay_witness(
                            gpu, oracle.cuda(), round_only, changed=swap(gpu),
                            changed_oracle=swap(oracle).cuda(),
                        ),
                        operation_ms=warm_gpu_median_ms(lambda: round_only(gpu)))
                    if integer_comparison:
                        operations[name]["mhm_exact"] = screen_integer_k256(gpu, w, oracle)
                    elif gemm_center:
                        validate_bf16_certificate_range(rows)
                        validate_bf16_certificate_range(weight)
                        project, selected = build_gemm_center_projection(
                            w, bf16_center=True, max_tile_rows=256,
                            masked_recompute=reround_compact,
                        )
                        operations[name]["bf16_gemm_center"] = dict(
                            selected_words=selected(gpu),
                            reference_differences=differences(project(gpu), oracle),
                            repacked_differences=differences(swap(project(swap(gpu))), oracle),
                            graph=assess_graph(gpu, oracle.cuda(), project, project, changed=swap(gpu)),
                            operation_ms=warm_gpu_median_ms(lambda: project(gpu)),
                        )
                    else:
                        validate_bf16_certificate_range(rows)
                        validate_bf16_certificate_range(weight)
                        variants = {}
                        parameters = (
                            [("staged-masked", 16, 256, False, False), ("staged-compact", 16, 256, False, True),
                             ("fused-masked", 16, 256, True, False), ("fused-compact", 16, 256, True, True)]
                            if schedule else
                            [(f"width{width}-tile{limit}", width, limit, False, False)
                             for width, limit in ((16, 32), (16, 256), (32, 256))]
                        )
                        for variant, width, limit, fused, compact in parameters:
                            masks = []

                            def tracked(center, radius):
                                interval = sum_partition_interval if fused else round_interval
                                output, mask = interval(center, radius)
                                if capture_mask:
                                    masks.append(mask)
                                return output, mask

                            partial, _, tile = build_partitioned_exact_projection(
                                w, width=width, max_tile_rows=limit,
                                interval_round=round_interval if fused else tracked,
                                partition_interval=tracked if fused else None,
                                masked_recompute=reround_compact if compact else reround_masked,
                            )
                            capture_mask = True
                            candidate = partial(gpu)
                            capture_mask = False
                            selected_words = sum(int(mask.sum()) for mask in masks)
                            masks.clear()
                            reverse = swap(partial(swap(gpu)))
                            variants[variant] = dict(
                                tile_rows=tile, selected_words=selected_words,
                                reference_differences=differences(candidate, oracle),
                                repacked_differences=differences(reverse, oracle),
                                graph=assess_graph(gpu, oracle.cuda(), partial, partial, changed=swap(gpu)),
                                operation_ms=warm_gpu_median_ms(lambda: partial(gpu)))
                        operations[name]["partitioned"] = variants
            results.append(dict(order=order, rank=rank, operations=operations))
    return results


def screen_integer_k256(rows, weight, oracle):
    """Test original MHM exact kernels outside their prepared API allowlist."""
    import torch

    from bf16_fused_exact_prefill import controls, run_fused
    from bf16_integer_decode import merge
    from bf16_integer_tiles import allocations, launch
    from qwen_r9700_lab.linear_policy_evidence import warm_gpu_median_ms
    from verifier_projection_panel import capture_projection_graph

    if (rows.shape != (256, 256) or weight.shape != (2048, 256)
            or any(value.dtype != torch.bfloat16 or not value.is_contiguous()
                   for value in (rows, weight))):
        raise ValueError("MHM K256 diagnostic requires the authenticated TP2 panel")
    controls()
    output = torch.empty((256, 2048), device=rows.device, dtype=torch.bfloat16)
    partial, exponents = allocations(256, 2048, 256, 128, wide=True)

    def fused(value):
        run_fused(value, weight, output)
        return output

    def tiled(value):
        launch(value, weight, partial, exponents, 128, wide=True)
        merge(partial, exponents, output, wide=True)
        return output

    def swap(value):
        return torch.cat((value[128:], value[:128]))

    def mismatch(value):
        return int((value.cpu().view(torch.int16) != oracle.view(torch.int16)).sum())

    evidence = {}
    for name, project in (("exact_fused", fused), ("exact_tiled", tiled)):
        original = project(rows).clone()
        reverse = swap(project(swap(rows)))
        error = mismatch(original)
        repacked_error = mismatch(reverse)
        rejected = int((original.view(torch.int16) == 0x7FC0).sum())
        graph = {}
        if not (error or repacked_error or rejected):
            graph_state, static, result = capture_projection_graph(
                rows.clone(), lambda x: project(x).clone(), None)
            graph_state.replay()
            first = mismatch(result)
            static.copy_(swap(rows))
            graph_state.replay()
            changed = mismatch(swap(result))
            static.copy_(rows)
            graph_state.replay()
            restored = mismatch(result)
            graph = dict(initial_exact=first == 0, changed_exact=changed == 0,
                         restored_exact=restored == 0)
            torch.cuda.synchronize(rows.device)
            graph_state.reset()
        evidence[name] = dict(reference_differences=error, repacked_differences=repacked_error,
                              rejected=rejected, graph=graph,
                              operation_ms=warm_gpu_median_ms(lambda: project(rows)))
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("receipt", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--heldout", action="store_true")
    modes.add_argument("--checkpoint-family", action="store_true")
    modes.add_argument("--scalar-family", action="store_true")
    modes.add_argument("--tp2-shards", action="store_true")
    modes.add_argument("--tp2-serving", action="store_true")
    modes.add_argument("--tp2-schedule", action="store_true")
    modes.add_argument("--tp2-mhm-exact", action="store_true")
    modes.add_argument("--tp2-gemm-center", action="store_true")
    modes.add_argument("--tp2-checkpoint-family", action="store_true")
    parser.add_argument("--mhm", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int)
    args = parser.parse_args()
    operands = args.model, args.captures, args.receipt
    if args.heldout:
        result = screen_heldout(*operands, mhm=args.mhm, layers=args.layers or (1, 5))
    else:
        if args.mhm or args.layers:
            parser.error("--mhm and --layers require --heldout")
        if args.tp2_checkpoint_family:
            result = {rank: screen_checkpoint_family(*operands, tp2_rank=rank) for rank in (0, 1)}
        elif args.tp2_serving or args.tp2_schedule or args.tp2_mhm_exact or args.tp2_gemm_center:
            result = screen_tp2_serving(*operands, schedule=args.tp2_schedule, integer_comparison=args.tp2_mhm_exact,
                                        gemm_center=args.tp2_gemm_center)
        elif args.tp2_shards:
            result = screen_tp2_shards(*operands)
        elif args.checkpoint_family or args.scalar_family:
            result = screen_checkpoint_family(*operands, scalar=args.scalar_family)
        else:
            result = screen(*operands)
    print(json.dumps(result, indent=2, allow_nan=False))
