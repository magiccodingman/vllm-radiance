"""Screen full-width checkpoint projections on one gfx1201, without loading a model."""

import argparse
import json
from pathlib import Path

from verifier_projection_panel import screen

PREFIX = "model.language_model.layers."


def read_projection_weight(model, index, key):
    import torch
    from safetensors import safe_open

    with safe_open(model / index[key], framework="pt", device="cpu") as handle:
        weight = handle.get_tensor(key)
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.numel() > 16 * 1024**2:
        raise ValueError("checkpoint projection exceeded the bounded descriptor")
    return weight.contiguous()


def checkpoint_projections(model):
    import torch

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    family = {
        "gdn_output": [PREFIX + "0.linear_attn.out_proj.weight"],
        "shared_gate_up": [PREFIX + f"7.mlp.shared_expert.{side}_proj.weight" for side in ("gate", "up")],
        "qsa_packed_qk": [PREFIX + "7.self_attn.indexer.index_qk_proj.weight"],
    }
    rng = torch.Generator(device="cpu").manual_seed(2507)
    for name, keys in family.items():
        parts = [read_projection_weight(model, index, key) for key in keys]
        weight = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if name == "qsa_packed_qk":
            weight = weight[:512].contiguous()
        width = weight.shape[1]
        inputs = torch.randn(8, width, generator=rng).to(torch.bfloat16)
        yield name, inputs, weight


def run(model):
    import torch
    import torch.nn.functional as F
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("expected exactly one visible ROCm device")
    properties = torch.cuda.get_device_properties(0)
    if properties.gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected gfx1201")
    torch.set_float32_matmul_precision("highest")
    report = {}
    for name, inputs, weight in checkpoint_projections(model):
        reference = (inputs.double() @ weight.double().T).to(torch.bfloat16)
        x, w = inputs.cuda(), weight.cuda()
        stock = lambda rows: F.linear(rows, w)
        parallel = lambda rows: linear_batch_invariant(rows, w)
        cells = screen(x, list(range(8)), stock, parallel, graph=True)
        one = torch.cat([stock(row) for row in x.split(1)], dim=0).cpu()
        parallel8 = parallel(x).cpu()

        def different(left, right):
            return int((left.view(torch.int16) != right.view(torch.int16)).sum())

        for cell in cells:
            size = cell["rows"]
            shape = x[:size]
            oracle = reference[:size]
            batched = parallel(shape).cpu()
            cell["parallel_different_from_fp64"] = different(batched, oracle)
            cell["stock_one_different_from_fp64"] = different(one[:size], oracle)
            cell["stock_batched_different_from_fp64"] = different(stock(shape).cpu(), oracle)
            cell["parallel_same_prefix_different_at_m8"] = different(batched, parallel8[:size])
            if name != "shared_gate_up":
                from wmma_stock_screen import measure

                precision = {}
                for dtype in (torch.float32, torch.float64):
                    converted_weight = w.to(dtype)

                    def multiply(rows):
                        return F.linear(rows.to(dtype), converted_weight).to(torch.bfloat16)

                    result = multiply(shape).cpu()
                    reversed_rows = multiply(shape.flip(0)).flip(0).cpu()
                    larger = multiply(x).cpu()[:size]
                    precision[str(dtype)] = dict(
                        different_from_fp64=different(result, oracle),
                        different_from_stock_one=different(result, one[:size]),
                        reordered_different=different(result, reversed_rows),
                        same_prefix_different_at_m8=different(result, larger),
                        cached_weight_bytes=converted_weight.numel() * converted_weight.element_size(),
                        warmed_ms=measure(lambda: multiply(shape)),
                    )
                from qwen_r9700_lab.linear_policy_evidence import partitioned_projection

                estimate, selective = partitioned_projection(w, weight_limit=64 * 1024**2)
                channels, inner = w.shape

                def partitioned(rows):
                    return estimate(rows).to(torch.bfloat16)

                result = partitioned(shape).cpu()
                precision["fp32_width16_fp64_sum"] = dict(
                    different_from_fp64=different(result, oracle),
                    different_from_stock_one=different(result, one[:size]),
                    reordered_different=different(result, partitioned(shape.flip(0)).flip(0).cpu()),
                    same_prefix_different_at_m8=different(result, partitioned(x).cpu()[:size]),
                    cached_weight_bytes=channels * inner * 4,
                    partial_bytes=(inner // 16) * size * channels * 4,
                    warmed_ms=measure(lambda: partitioned(shape)),
                )
                selected, count = selective(shape)
                result = selected.cpu()
                precision["selective_fp64"] = dict(
                    different_from_fp64=different(result, oracle),
                    different_from_stock_one=different(result, one[:size]),
                    reordered_different=different(result, selective(shape.flip(0))[0].flip(0).cpu()),
                    same_prefix_different_at_m8=different(result, selective(x)[0].cpu()[:size]),
                    fallback_outputs=count,
                    total_outputs=selected.numel(),
                    warmed_ms=measure(lambda: selective(shape)),
                )
                cell["precision_probe"] = precision

        report[name] = dict(weight_shape=list(weight.shape), cells=cells)
    return dict(architecture=properties.gcnArchName, visible_devices=1, synthetic_inputs=True,
                serving_model_loaded=False, families=report)


def trace_gdn_dispatch(model, trace_directory):
    """Trace stock GDN on the same full-width checkpoint panel as the numerical screen."""
    import hashlib

    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("expected exactly one visible ROCm device")
    architecture = torch.cuda.get_device_properties(0).gcnArchName
    if architecture.split(":")[0] != "gfx1201":
        raise ValueError("expected gfx1201")
    torch.set_float32_matmul_precision("highest")
    name, inputs, weight = next(checkpoint_projections(model))
    if name != "gdn_output" or tuple(weight.shape) != (2048, 4096):
        raise ValueError("unexpected full-width GDN checkpoint descriptor")
    trace_directory.mkdir(exist_ok=False)
    x, w = inputs.cuda(), weight.cuda()

    def bits(tensor):
        return tensor.view(torch.int16).cpu().contiguous().numpy().tobytes()

    def fingerprint(tensor):
        return hashlib.sha256(bits(tensor)).hexdigest()

    observations = []
    for size in (1, 4, 8):
        rows = x[:size]
        for _ in range(3):
            control = F.linear(rows, w)
        torch.cuda.synchronize()
        with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as observer:
            traced = F.linear(rows, w)
            torch.cuda.synchronize()
        traced_bits = bits(traced)
        if traced_bits != bits(control) or traced_bits != bits(F.linear(rows, w)):
            raise ValueError(f"observer changed stock GDN output at M={size}")
        trace_path = trace_directory / f"stock-m{size}.json"
        observer.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text())["traceEvents"]
        kernels = sorted({e["name"] for e in events if e.get("cat") == "kernel"})
        observations.append(dict(rows=size, input_sha256=fingerprint(rows),
                                 output_sha256=hashlib.sha256(traced_bits).hexdigest(),
                                 kernel_symbols=kernels, device_trace_present=bool(kernels),
                                 trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest()))
    return dict(architecture=architecture, checkpoint_key=PREFIX + "0.linear_attn.out_proj.weight",
                weight_sha256=fingerprint(w), shape=list(w.shape), strides=list(w.stride()),
                dtype=str(w.dtype), synthetic_inputs=True, observations=observations)


def stock_gdn_solution(log_text):
    """Match each logged heuristic choice to the immediately following GEMM."""
    import re

    solutions = {1: [], 4: [], 8: []}
    pending = None
    for line in log_text.splitlines():
        if "[Info][getBestSolutions]" in line and (match := re.search(r"sol-idx = (\d+),", line)):
            if pending is not None:
                raise ValueError("heuristic solution log cannot be paired with a launch")
            pending = int(match[1])
        elif "[Trace][rocblaslt_matmul]" in line:
            shape = re.search(r"Bdesc=\[type=R_16BF rows=4096 cols=(1|4|8) ld=4096\]", line)
            if (shape is None or pending is None
                    or "Adesc=[type=R_16BF rows=4096 cols=2048 ld=4096]" not in line
                    or "computeType=COMPUTE_32F scaleType=R_32F transA=OP_T transB=OP_N" not in line):
                raise ValueError("unexpected logged full-width GDN launch")
            solutions[int(shape[1])].append(pending)
            pending = None
    if pending is not None or any(len(indices) != 5 or len(set(indices)) != 1
                                  for indices in solutions.values()):
        raise ValueError("incomplete or unstable stock GDN solution log")
    return {size: indices[0] for size, indices in solutions.items()}


def check_gdn_pinned_graph(native, symbol, solution, rows, changed, weight, expected):
    """Replay a prepared, zero-workspace algorithm with changed graph inputs."""
    import ctypes

    import torch
    import torch.nn.functional as F

    from verifier_projection_panel import assess_graph, measure_collective_graphs

    prepare = native.radiance_full_width_gdn_plan
    prepare.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    prepare.restype = ctypes.c_void_p
    launch = native.radiance_full_width_gdn_launch
    launch.argtypes = [ctypes.c_void_p] * 5
    launch.restype = ctypes.c_int
    destroy = native.radiance_full_width_gdn_destroy
    destroy.argtypes = [ctypes.c_void_p]
    destroy.restype = None
    plan = prepare(len(rows), symbol, solution)
    if not plan:
        raise ValueError("cannot initialize zero-workspace GDN diagnostic plan")

    def stock(value):
        return F.linear(value, weight)

    def candidate(value):
        out = torch.empty_like(expected)
        stream = torch.cuda.current_stream().cuda_stream
        status = launch(plan, value.data_ptr(), weight.data_ptr(), out.data_ptr(), stream)
        if status:
            raise RuntimeError(f"pinned GDN graph launch returned {status}")
        return out

    try:
        result = assess_graph(rows, expected, stock, candidate, changed=changed)
        if all(result.values()):
            # Each graph must reproduce its own declared reference before timing.
            result["matched_graph_timing_ms"] = measure_collective_graphs(
                rows, expected, {"stock": stock, "candidate": candidate}, None,
                matched_references={"stock": stock(rows), "candidate": expected})
        return result
    finally:
        torch.cuda.synchronize()
        destroy(plan)


def probe_gdn_algorithm(model, library, dispatch, stock_log=None, *, heldout=False, heldout_graph=False, captures=None):
    """Test whether the exact observed M1 algorithm supports larger batches."""
    import ctypes
    import hashlib

    import torch
    import torch.nn.functional as F

    recorded = json.loads(dispatch.read_text())
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise ValueError("expected exactly one visible ROCm device")
    architecture = torch.cuda.get_device_properties(0).gcnArchName
    if architecture.split(":")[0] != "gfx1201" or architecture != recorded["architecture"]:
        raise ValueError("device architecture disagrees with the stock trace")
    torch.set_float32_matmul_precision("highest")
    name, inputs, weight = next(checkpoint_projections(model))
    if name != "gdn_output" or tuple(weight.shape) != (2048, 4096):
        raise ValueError("unexpected full-width GDN checkpoint descriptor")

    def words(tensor):
        return tensor.view(torch.int16).cpu().contiguous().numpy()

    def fingerprint(tensor):
        return hashlib.sha256(words(tensor).tobytes()).hexdigest()

    if fingerprint(weight) != recorded["weight_sha256"]:
        raise ValueError("checkpoint fingerprint disagrees with the stock trace")
    trace = {row["rows"]: row for row in recorded["observations"]}
    symbol, = trace[1]["kernel_symbols"]
    symbol = symbol.removesuffix(".kd").encode()
    x, w = inputs.cuda(), weight.cuda()
    serial = torch.cat([F.linear(row, w) for row in x.split(1)]).cpu()
    native = ctypes.CDLL(str(library))
    call = native.radiance_pin_full_width_gdn
    call.restype = ctypes.c_int
    call.argtypes = ([ctypes.c_int, ctypes.c_char_p, ctypes.c_int] + [ctypes.c_void_p] * 4
                     + [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_int)])
    def execute(rows, weights, expected, selected):
        output = torch.empty_like(expected, device=x.device)
        index, workspace, version = ctypes.c_int(-1), ctypes.c_size_t(), ctypes.c_int()
        stream = torch.cuda.current_stream().cuda_stream
        status = call(len(rows), symbol, selected, rows.data_ptr(), weights.data_ptr(), output.data_ptr(),
                      stream, ctypes.byref(index), ctypes.byref(workspace), ctypes.byref(version))
        mismatches = None if status else int((words(output) != words(expected)).sum())
        return dict(rows=len(rows), status=status, algorithm=index.value, version=version.value,
                    workspace_bytes=workspace.value, stock_m1_mismatches=mismatches)

    result = []
    selected = stock_gdn_solution(stock_log.read_text())[1] if stock_log else -1
    for size in (1, 4, 8):
        rows = x[:size]
        if (fingerprint(rows) != trace[size]["input_sha256"]
                or fingerprint(F.linear(rows, w)) != trace[size]["output_sha256"]):
            raise ValueError(f"stock control disagrees with the frozen trace at M={size}")
        row = execute(rows, w, serial[:size], selected)
        result.append(row)
        if size == 1:
            if row["status"] or row["stock_m1_mismatches"] or row["algorithm"] < 0:
                break
            selected = row["algorithm"]
    holdouts = []
    if heldout and len(result) == 3 and all(
            row["status"] == row["stock_m1_mismatches"] == 0 for row in result):
        from verifier_projection_panel import remap_peers

        index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        for layer in (12, 16, 20):
            key = PREFIX + f"{layer}.linear_attn.out_proj.weight"
            weight = read_projection_weight(model, index, key)
            if tuple(weight.shape) != (2048, 4096):
                raise ValueError(f"unexpected full-width descriptor at layer {layer}")
            w = weight.cuda()
            capture = None
            if captures is None:
                rng = torch.Generator(device="cpu").manual_seed(2507 + layer)
                x = torch.randn(16, 4096, generator=rng).to(torch.bfloat16).cuda()
            else:
                from gdn_full_width_capture import load_fixture

                activations, packed, capture = load_fixture(captures, layer, fingerprint(weight))
                x = activations.cuda()
                if fingerprint(F.linear(x, w)) != fingerprint(packed):
                    raise ValueError(f"stock packed replay diverged from live TP1 capture at layer {layer}")
            serial = torch.cat([F.linear(row, w) for row in x.split(1)]).cpu()
            panel = []
            pool = list(range(8))
            for size in (4, 8):
                remapped = remap_peers(pool, len(x), size)
                for placement, ids in (("original", pool[:size]), ("changed-peers", remapped)):
                    rows = x[ids]
                    expected = serial[ids]
                    measurement = execute(rows, w, expected, selected)
                    measurement.update(placement=placement, source_rows=ids, input_sha256=fingerprint(rows),
                                       stock_batch_mismatches=int((words(F.linear(rows, w)) != words(expected)).sum()))
                    if (heldout_graph and placement == "original"
                            and measurement["status"] == measurement["stock_m1_mismatches"] == 0):
                        measurement["graph"] = check_gdn_pinned_graph(
                            native, symbol, selected, rows, x[remapped], w, expected.cuda())
                    panel.append(measurement)
            holdouts.append(dict(layer=layer, weight_sha256=fingerprint(weight), cells=panel, capture=capture))
    return dict(symbol=symbol.decode(), observations=result, heldout=holdouts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--trace-gdn", type=Path, metavar="TRACE_DIRECTORY")
    modes.add_argument("--probe-gdn-algorithm", nargs=2, type=Path, metavar=("LIBRARY", "TRACE_RECEIPT"))
    parser.add_argument("--stock-algorithm-log", type=Path)
    parser.add_argument("--gdn-heldout", action="store_true")
    parser.add_argument("--gdn-heldout-graph", action="store_true")
    parser.add_argument("--gdn-captures", type=Path)
    args = parser.parse_args()
    if args.trace_gdn:
        result = trace_gdn_dispatch(args.model, args.trace_gdn)
    elif args.probe_gdn_algorithm:
        result = probe_gdn_algorithm(args.model, *args.probe_gdn_algorithm, args.stock_algorithm_log,
                                     heldout=args.gdn_heldout or args.gdn_heldout_graph or args.gdn_captures is not None,
                                     heldout_graph=args.gdn_heldout_graph, captures=args.gdn_captures)
    else:
        result = run(args.model)
    print(json.dumps(result, indent=2, allow_nan=False))
