"""Replay certified dense descriptors on authenticated verifier rows."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import linear

from assess_grouped_hc_down_exact import private_bytes
from assess_verifier_successor_qsa3_reference import out_weight, read
from bf16_experimental_backend import PreparedProjection
from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor
from replay_qkvz_family import checkpoint_weight
from replay_qsa3_qkv import checkpoint_qkv, digest


def elapsed_us(operation):
    operation()
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(20):
        operation()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 50


def compare_dispatch(focal, weight, exact_hash):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    # Preserve the real M8 placements and use explicit zero rows for M4 padding.
    repeat = focal.flip(0).contiguous()
    packs = (
        (4, 0, focal),
        (8, 0, torch.cat((focal, -repeat))),
        (8, 4, torch.cat((repeat, focal))),
    )
    result = []
    for rows, start, pack in packs:
        padded = torch.cat((pack, torch.zeros_like(pack))) if rows == 4 else pack
        operations = {
            "runtime_native": lambda: rocm_unquantized_gemm_impl(pack, weight),
            "dense_actual_m": lambda: linear(pack, weight),
            "dense_fixed_m8": lambda: linear(padded, weight),
        }
        paths = {}
        for name, operation in operations.items():
            output = operation()[start:start + 4]
            fingerprint = digest(output.cpu())
            repeated_hash = digest(operation()[start:start + 4].cpu())
            if fingerprint != repeated_hash:
                raise ValueError(f"{name} is not repeatable at M={rows}, start={start}")
            paths[name] = dict(
                focal_sha256=fingerprint,
                exact_reference=fingerprint == exact_hash,
                warm_us=median(elapsed_us(operation) for _ in range(3)),
            )
        result.append(dict(rows=rows, focal_start=start, paths=paths))
    return result


def load_case(case, checkpoint):
    layer, rank, kind = (case[key] for key in ("layer", "rank", "kind"))
    if kind == "gate-up":
        from assess_verifier_successor_shared3_reference import checkpoint_weight as shared_weight

        weight = shared_weight(checkpoint, rank, kind, layer=layer)
        family = f"shared{layer}"
    elif kind == "qkv":
        weight = checkpoint_qkv(checkpoint, rank, layer=layer)
        family = f"qsa{layer}"
    else:
        weight = (checkpoint_weight(checkpoint, rank, layer=layer) if kind == "qkvz" else
                  out_weight(checkpoint, rank, layer=layer, projection="linear_attn.out_proj"))
        family = f"gdn{layer}"
    fingerprint = digest(weight)
    if fingerprint != case["weight_sha256"]:
        raise ValueError("checkpoint weight differs from the independent reference")
    if "next_wire_frames" in case:
        frames = [
            torch.load(BytesIO(private_bytes(Path(path), 64 * 1024)), weights_only=True, map_location="cpu")
            for path in case["next_wire_frames"]
        ]
        solo, mixed = (frame["inputs"].view(torch.uint16).numpy() for frame in frames)
    elif "observer" in case:
        from assess_heldout_qsa7 import capture

        frames = [
            capture(Path(case["observer"]), rank, *placement, fingerprint, family=family, kind=kind)
            for placement in case["placements"]
        ]
        if any(identity != frames[0][0] for identity, _ in frames):
            raise ValueError("held-out projection history differs by placement")
        solo, mixed = (frame["input"].view(torch.uint16).numpy() for _, frame in frames)
    else:
        solo, _ = read(Path(case["solo"]), rank, kind, False, fingerprint, family=family)
        mixed, _ = read(Path(case["mixed"]), rank, kind, True, fingerprint, family=family)
    if not np.array_equal(solo, mixed) or digest(torch.from_numpy(solo)) != case["input_sha256"]:
        raise ValueError("focal operand differs from the independent reference")
    return weight, torch.from_numpy(solo.copy()).view(torch.bfloat16)


def screen(case, checkpoint, *, dispatch_only=False, compare_certified=False, challenge=False):
    layer, rank, kind = (case[key] for key in ("layer", "rank", "kind"))
    weight, focal_cpu = load_case(case, checkpoint)
    width, inner = weight.shape
    if "next_wire_frames" in case:
        try:
            load_case({**case, "rank": 1 - rank}, checkpoint)
        except ValueError as exc:
            if str(exc) != "checkpoint weight differs from the independent reference":
                raise
        else:
            raise ValueError("Wrong rank weight passed the checkpoint guard")
    with torch.cuda.device(rank):
        weight = weight.to(f"cuda:{rank}")
        focal = focal_cpu.to(weight.device)
        if dispatch_only:
            return {**{key: case[key] for key in ("layer", "rank", "kind", "words", "exact_sha256")},
                    "geometries": compare_dispatch(focal, weight, case["exact_sha256"])}
        results = []
        geometry = ((4, 0), (8, 4), (8, 0))
        if challenge:
            geometry += ((6, 2), (6, 0))
        count = len(focal)
        if count == 1:
            geometry = ((1, 0), (4, 3), (8, 4), (8, 0))
            if challenge:
                geometry += ((6, 2), (6, 0))
        for rows, start in geometry:
            # Synthetic peers differ in value and placement from the owned rows.
            peers = (focal.flip((0, 1)) if challenge else focal.flip(0)).repeat(rows, 1)[:rows - count]
            pack = (torch.cat((peers[:start], focal, -peers[start:])) if count == 1
                    else focal if rows == count else torch.cat((peers, focal) if start else (focal, -peers)))
            policies = tuple(CertifiedArithmetic) if compare_certified else (CertifiedArithmetic.STAGED,)
            plans = {}
            for policy in policies:
                descriptor = Descriptor(policy, width, inner, fallback_capacity=rows * width // 8)
                if descriptor.workspace_bytes(rows) > 64 * 1024**2:
                    raise ValueError("descriptor would exceed the isolated workspace cap")
                plan = PreparedProjection(descriptor, weight, rows)
                result = plan.run(pack)
                if not torch.isfinite(result).all().item():
                    raise ValueError(f"{policy.value} rejected at least one output")
                exact_hash = digest(result[start:start + count].cpu())
                if exact_hash != case["exact_sha256"]:
                    raise ValueError(
                        f"{policy.value} differs from reference: {layer}/{kind}/{rank}, M={rows}, start={start}")
                plans[policy] = plan
            timings = {policy: [] for policy in policies}
            dense_us = []
            for repeat in range(3):
                dense_us.append(elapsed_us(lambda: linear(pack, weight)))
                order = policies if repeat % 2 == 0 else policies[::-1]
                for policy in order:
                    timings[policy].append(elapsed_us(lambda: plans[policy].run(pack)))
            row = {
                "rows": rows,
                "focal_start": start,
                "focal_sha256": exact_hash,
                "workspace_bytes": plans[CertifiedArithmetic.STAGED].workspace_bytes,
                "prepared_candidate_us": median(timings[CertifiedArithmetic.STAGED]),
                "torch_linear_us": median(dense_us),
            }
            if compare_certified:
                row["certified_paths"] = {
                    policy.value: {
                        "warm_us": median(timings[policy]),
                        "workspace_bytes": plans[policy].workspace_bytes,
                    }
                    for policy in policies
                }
            if challenge:
                plan = plans[CertifiedArithmetic.STAGED]
                changed = pack.clone()
                changed[start].zero_()
                control = plan.run(changed)[start:start + count].cpu()
                if not torch.equal(control[0], torch.zeros_like(control[0])) or digest(control) == exact_hash:
                    raise ValueError("changed-focal negative control did not change the output")
                original = plan.run(pack)[start:start + count].cpu()
                canonical = original.view(torch.int16)
                if not torch.equal(control[1:].view(torch.int16), canonical[1:]) or digest(original) != exact_hash:
                    raise ValueError("changed-focal negative control affected other rows or replay")
                row["changed_focal_zero_and_other_rows_exact"] = True
            results.append(row)
            del plans, plan, result
    return {**{key: case[key] for key in ("layer", "rank", "kind", "words", "exact_sha256")},
            "wrong_rank_weight_rejected": "next_wire_frames" in case, "geometries": results}



def compare_repacked_weights(reference, checkpoint):
    from torch.cuda import device as cuda_device

    results = []
    for rank in (0, 1):
        with cuda_device(rank):
            cells = sorted((c for c in reference["cells"] if c["rank"] == rank), key=lambda c: c["layer"])
            sources = []
            for case in cells:
                weight, input_row = load_case(case, checkpoint)
                sources.append((weight.to(f"cuda:{rank}"), input_row.to(f"cuda:{rank}")))
            width, inner = sources[0][0].shape
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, inner, fallback_capacity=4 * width // 8)
            scratch = descriptor.workspace_bytes(4)
            if 2 * scratch > 128 * 1024**2:
                raise ValueError("two comparison workspaces exceed the budget")
            left, right = sources
            shared = PreparedProjection(descriptor, left[0], 4)
            dedicated = PreparedProjection(descriptor, right[0], 4)
            right_reference = cells[1]["exact_sha256"]
            if digest(dedicated.run(right[1]).cpu()) != right_reference:
                raise ValueError("dedicated comparison differs from the independent certificate")
            if digest(shared.run(right[1]).cpu()) == right_reference:
                raise ValueError("stale projection weight negative control did not change the output")
            pointer = shared.output.data_ptr()
            for index in (0, 1, 0, 1, 0):
                weight, focal = sources[index]
                shared.repack_weights(weight)
                if (shared.output.data_ptr() != pointer
                        or digest(shared.run(focal).cpu()) != cells[index]["exact_sha256"]):
                    raise ValueError("shared workspace retained stale weights or changed storage")

            def repacked_pair():
                for weight, focal in sources:
                    shared.repack_weights(weight)
                    shared.run(focal)

            def dedicated_pair():
                shared.run(left[1])
                dedicated.run(right[1])

            timings = [[], []]
            for repeat in range(4):
                for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                    if index == 0:
                        shared.repack_weights(left[0])
                    timings[index].append(elapsed_us((dedicated_pair, repacked_pair)[index]))
            results.append(dict(rank=rank, layers=[c["layer"] for c in cells],
                                exact_sha256=[c["exact_sha256"] for c in cells],
                                reviewed_switches=5, stale_weight_rejected_by_reference=True,
                                workspace_bytes_per_layer=scratch,
                                shared_workspace_bytes=scratch,
                                dedicated_workspace_bytes=2 * scratch,
                                dedicated_pair_us=timings[0], repacked_pair_us=timings[1]))
    return results



def compare_repacked_graph(reference, checkpoint):
    results = []
    for rank in (0, 1):
        with torch.cuda.device(rank):
            cells = sorted((c for c in reference["cells"] if c["rank"] == rank), key=lambda c: c["layer"])
            device = torch.device(f"cuda:{rank}")
            sources = [(weight.to(device), focal.to(device))
                       for weight, focal in (load_case(cell, checkpoint) for cell in cells)]
            width, inner = sources[0][0].shape
            descriptor = Descriptor(CertifiedArithmetic.STAGED, width, inner, fallback_capacity=4 * width // 8)
            scratch = descriptor.workspace_bytes(4)
            if 3 * scratch > 128 * 1024**2:
                raise ValueError("combined isolated workspaces exceed the budget")
            shared = PreparedProjection(descriptor, sources[0][0], 4, repack_each_run=True)
            dedicated = [PreparedProjection(descriptor, weight, 4) for weight, _ in sources]
            outputs = [torch.empty_like(shared.output) for _ in sources]

            def run_shared():
                for (weight, focal), output in zip(sources, outputs, strict=True):
                    output.copy_(shared.run(focal, weights=weight))

            def run_dedicated():
                for plan, (_, focal), output in zip(dedicated, sources, outputs, strict=True):
                    output.copy_(plan.run(focal))

            expected = [cell["exact_sha256"] for cell in cells]

            def check_exact():
                if [digest(output.cpu()) for output in outputs] != expected:
                    raise ValueError("graph or eager output differs from the independent checkpoint certificate")

            graphs = []
            for run in (run_dedicated, run_shared):
                warm = torch.cuda.Stream(device=device)
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    run()
                torch.cuda.current_stream().wait_stream(warm)
                check_exact()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=warm):
                    run()
                graphs.append(graph)
                graph.replay()
                check_exact()
            for _ in range(3):
                for graph in reversed(graphs):
                    graph.replay()
                    check_exact()
            focal = sources[0][1]
            saved = focal[0].clone()
            focal[0].zero_()
            graphs[0].replay()
            changed = [output.clone() for output in outputs]
            graphs[1].replay()
            if (not torch.equal(outputs[0][0], torch.zeros_like(outputs[0][0]))
                    or not all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                               for a, b in zip(outputs, changed, strict=True))
                    or digest(outputs[1].cpu()) != expected[1]):
                raise ValueError("changed-row graph control altered the other layer or diverged")
            focal[0].copy_(saved)
            graphs[1].replay()
            check_exact()
            timings = [[], []]
            for repeat in range(4):
                for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                    for output in outputs:
                        output.zero_()
                    torch.cuda.synchronize(device)
                    begin = perf_counter()
                    for _ in range(64):
                        graphs[index].replay()
                    torch.cuda.synchronize(device)
                    timings[index].append((perf_counter() - begin) * 1e6 / 64)
                    check_exact()
            results.append(dict(rank=rank, layers=[c["layer"] for c in cells],
                                exact_sha256=expected, changed_row_and_restore_exact=True,
                                workspace_bytes_shared=scratch, workspace_bytes_dedicated=2*scratch,
                                dedicated_graph_pair_wall_us=timings[0], shared_graph_pair_wall_us=timings[1]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shared37", action="store_true")
    mode.add_argument("--late-qkvz", action="store_true")
    mode.add_argument("--late-qsa", action="store_true")
    mode.add_argument("--next-wire", action="store_true")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--dispatch-only", action="store_true")
    comparison.add_argument("--compare-certified", action="store_true")
    comparison.add_argument("--challenge", action="store_true")
    comparison.add_argument("--compare-repacked", action="store_true")
    comparison.add_argument("--compare-repacked-graph", action="store_true")
    args = parser.parse_args()
    if args.dispatch_only and not (args.late_qkvz or args.late_qsa):
        parser.error("--dispatch-only requires a late held-out panel")
    if ((args.challenge and not (args.late_qkvz or args.next_wire))
            or ((args.compare_repacked or args.compare_repacked_graph) and not args.late_qkvz)):
        parser.error("the selected comparison requires the late GDN QKVZ panel")
    torch.set_num_threads(1)
    ref = json.loads(args.reference.read_text())
    if torch.cuda.device_count() != 2:
        raise ValueError("expected both physical GPUs")
    if args.next_wire:
        cells = {(c["layer"], c["rank"], c["kind"]) for c in ref["cells"]}
        if len(ref["cells"]) != 3 or cells != {(29, 0, "out"), (29, 1, "out"), (38, 0, "qkvz")}:
            raise ValueError("Unexpected position-56 GDN descriptor set")
    elif args.shared37:
        cells = {(c["layer"], c["rank"], c["kind"]) for c in ref["cells"]}
        if len(ref["cells"]) != 2 or cells != {(37, 0, "gate-up"), (37, 1, "gate-up")}:
            raise ValueError("expected both sealed block-37 checkpoint shards")
    elif args.late_qkvz or args.late_qsa:
        layers, kind = ((35, 39), "qkv") if args.late_qsa else ((37, 38), "qkvz")
        cells = {(c["layer"], c["rank"], c["kind"]) for c in ref["cells"]}
        if len(ref["cells"]) != 4 or cells != {
            (layer, rank, kind) for layer in layers for rank in (0, 1)
        }:
            raise ValueError("expected both ranks of the selected late held-out panel")
    elif len(ref["cells"]) != 12 or any(c["kind"] not in ("qkvz", "out") for c in ref["cells"]):
        raise ValueError("expected twelve sealed GDN descriptor cells")
    if args.compare_repacked or args.compare_repacked_graph:
        compare = compare_repacked_graph if args.compare_repacked_graph else compare_repacked_weights
        print(json.dumps({"checkpoint": ref["checkpoint"], "cells": compare(ref, args.checkpoint)}, indent=2))
        raise SystemExit(0)
    print(json.dumps({"peer_source": "synthetic relocation controls",
                      "timing_control": "paired eager torch linear, excluding plan construction",
                      "cells": [screen(case, args.checkpoint, dispatch_only=args.dispatch_only,
                                       compare_certified=args.compare_certified, challenge=args.challenge) for case in ref["cells"]]}, indent=2))
