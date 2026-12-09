"""Frozen focal observation and descriptor-gated GDN family research route."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from focal_gdn import coordinate
from wmma_focal import observe as layer5_intervention
from wmma_stock_screen import eq, measure, serial_reference
from wmma_project import project

ROOT = Path("/width-layer-captures")
SITE = re.compile(r"(?:^|\.)layers\.(\d+)\.linear_attn\.out_proj$")
LABELS = {"solo-combined0-trace", "mixed-combined0-trace"}


def site_id(prefix):
    match = SITE.search(prefix)
    return int(match[1]) if match else None


def digest(tensor):
    import torch

    return sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def family_descriptor(layer, x, bias):
    return dict(shape=list(layer.weight.shape), strides=list(layer.weight.stride()),
                dtype=str(x.dtype), weight_dtype=str(layer.weight.dtype),
                input_width=x.shape[-1], input_stride=x.stride(-1),
                method=type(layer.quant_method).__name__, bias=bias is not None,
                parallel=layer.input_is_parallel, reduce=layer.reduce_results, tp=layer.tp_size)


def supported(d):
    return d == dict(shape=[2048, 2048], strides=[2048, 1],
                     dtype="torch.bfloat16", weight_dtype="torch.bfloat16",
                     input_width=2048, input_stride=1, method="UnquantizedLinearMethod",
                     bias=False, parallel=True, reduce=True, tp=2)


def stock_symbol(fn, device):
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        result = fn()
        torch.cuda.synchronize(device)
    events = [event.name for event in profiler.events()
              if event.device_type == torch.autograd.DeviceType.CUDA]
    return result, [event for event in events if event.startswith("Cijk_")]


def write(identifier, label, rank, phase, result):
    path = ROOT / f"family-{phase}-{identifier}-{label}-{rank}.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)


def observe(layer, x, bias, apply):
    import torch
    from vllm.model_executor.layers.linear import apply_flattened

    if getattr(layer, "radiance_gdn_verifier_seen", None) is not None:
        from graph_projection_runtime import try_gdn_verifier_graph

        trial = try_gdn_verifier_graph(layer, x, bias)
        if trial is not None:
            return trial
    identifier = site_id(layer.prefix)
    stock = lambda: apply_flattened(apply, x)
    if os.getenv("RADIANCE_GDN_FULL_WIDTH_CAPTURE") == "1":
        from gdn_full_width_capture import observe as capture_full_width

        return capture_full_width(layer, x, bias, stock, identifier)
    coord = coordinate()
    if identifier is None or coord is None:
        return stock()
    label, _, row = coord
    rank = torch.distributed.get_rank()
    desc = family_descriptor(layer, x, bias)
    expected_rows = 1 if label.startswith("solo") else 1418
    verifier_config = Path(__file__).with_name("gdn-verifier-sites.json")
    if ((ROOT / "ie025-gdn-small").is_file() and verifier_config.is_file()
            and label == "mixed-combined0-trace"):
        sites = json.loads(verifier_config.read_text())
        if (not 1 <= len(sites) <= 8 or any(type(site) is not int or site < 0 for site in sites)
                or len(set(sites)) != len(sites)):
            raise ValueError("invalid bounded GDN verifier sites")
        if identifier in sites:
            from gdn_verifier_geometry import screen

            path = Path(__file__).with_name(f"family-screen-{identifier}-{label}-{rank}.json")
            frozen = json.loads(path.read_text())
            if (not supported(desc) or desc != frozen["descriptor"]
                    or digest(layer.weight) != frozen["weight"] or row != frozen["row"]
                    or digest(x[row]) != frozen["input"] or digest(x) != frozen["peers"]
                    or digest(stock()[row]) != frozen["stock"]):
                raise ValueError("GDN verifier panel did not reproduce authenticated packed inputs")
            write(identifier, label, rank, "ie025-small", {
                "descriptor": desc, "weight": frozen["weight"], "input": frozen["input"],
                "cells": screen(
                    x, row, layer.weight, apply, project, graph=True,
                    collective_graph=os.getenv("RADIANCE_GDN_DIAGNOSTIC_COLLECTIVE_GRAPH") == "1",
                    collective_timing=os.getenv("RADIANCE_GDN_DIAGNOSTIC_COLLECTIVE_TIMING") == "1",
                ),
            })
    manifest_path = ROOT / "ie021-qualified.json"
    if manifest_path.is_file() and label in LABELS | {"solo-combined1-trace", "mixed-combined1-trace", "solo-family-trace", "mixed-family-trace", "solo-family-repeat-trace", "mixed-family-repeat-trace"}:
        manifest = json.loads(manifest_path.read_text())
        site = manifest.get(str(identifier), {}).get(str(rank))
        if site is not None:
            if desc != site["descriptor"] or digest(layer.weight) != site["weight"]:
                raise ValueError("qualified family fingerprint changed")
            if len(x) != expected_rows or not 0 <= row < len(x):
                raise ValueError("unexpected intervention geometry")
            result = stock()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            candidate = project(x, layer.weight)
            end.record()
            exact = eq(candidate[row:row+1], apply(x[row:row+1]))
            write(identifier, label, rank, "active", dict(exact=exact, descriptor=desc,
                  input=digest(x[row]), row=row, rows=len(x),
                  output=digest(candidate[row]), candidate_ms=start.elapsed_time(end)))
            if exact:
                result[row].copy_(candidate[row])
            return result
    if not (ROOT / "ie021-screen").is_file() or label not in LABELS:
        return layer5_intervention(layer, x, bias, apply) if identifier == 5 else stock()

    retry_path = ROOT / "ie021-dispatch-retry.json"
    if retry_path.is_file():
        targets = json.loads(retry_path.read_text())
        if len(x) == 1 and rank in targets.get(str(identifier), []):
            result = None
            symbols = []
            for _ in range(6):
                observed, symbols = stock_symbol(stock, x.device)
                if result is not None and not eq(observed, result):
                    raise ValueError("profiling retry changed stock output")
                result = observed
                if symbols:
                    break
            write(identifier, label, rank, "retry", dict(symbols=symbols,
                  input=digest(x[row]), stock=digest(result[row]),
                  weight=digest(layer.weight), descriptor=desc))
        return layer5_intervention(layer, x, bias, apply) if identifier == 5 else stock()

    report = dict(descriptor=desc, weight=digest(layer.weight), rows=len(x), row=row,
                  input=digest(x[row]), peers=digest(x))
    if not supported(desc) or len(x) != expected_rows or not 0 <= row < len(x):
        write(identifier, label, rank, "screen", dict(report, excluded=True))
        return stock()

    result, symbols = stock_symbol(stock, x.device) if len(x) == 1 else (stock(), [])
    serial = serial_reference(apply, x)
    candidate = project(x, layer.weight)
    reverse = torch.arange(len(x)-1, -1, -1, device=x.device)
    sizes = {length: eq(project(x[:length], layer.weight), serial[:length])
             for length in (1, 2, 31, 32, 33) if length <= len(x)}
    if len(x) == 1418:
        held = torch.stack([x[19], x[511], x[-1], -x[row]])
        sizes["held_out"] = eq(project(held, layer.weight), serial_reference(apply, held))
    exact = eq(candidate, serial)
    from vllm.distributed import tensor_model_parallel_all_reduce
    reduced = tensor_model_parallel_all_reduce(serial.clone())
    candidate_reduced = tensor_model_parallel_all_reduce(candidate.clone())
    report.update(reduced_exact=eq(reduced, candidate_reduced), reduced=digest(reduced[row]))
    report.update(symbols=symbols, stock=digest(result[row]), candidate=digest(candidate[row]),
                  serial=digest(serial[row]), exact=exact, boundaries=sizes,
                  permutation=eq(candidate, project(x[reverse], layer.weight)[reverse]),
                  zero_order_rejected=not eq(project(x[row:row+1], layer.weight, stagger=False), serial[row:row+1]))
    if len(x) == 1418 and exact and report['reduced_exact']:
        report["timing"] = dict(stock=measure(stock), candidate=measure(lambda: project(x, layer.weight)),
                                serial=measure(lambda: serial_reference(apply, x)))
    write(identifier, label, rank, "screen", report)
    if identifier == 5:
        return layer5_intervention(layer, x, bias, apply)
    return result
