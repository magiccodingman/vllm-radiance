"""Stock versus FP32 GDN normalization using a private synthetic verifier fixture."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.hip import libdevice
from vllm.model_executor.layers.layernorm import RMSNormGated


@triton.jit
def _gated_norm128(x_ptr, z_ptr, w_ptr, y_ptr, x_rows: tl.constexpr, z_rows: tl.constexpr,
                   heads: tl.constexpr, epsilon: tl.constexpr, math: tl.constexpr):
    row = tl.program_id(0)
    token, head = row // heads, row % heads
    offset = tl.arange(0, 128)
    x = tl.load(x_ptr + token * x_rows + head * 128 + offset)
    z = tl.load(z_ptr + token * z_rows + head * 128 + offset)
    w = tl.load(w_ptr + offset)
    if math == "fp64":
        x, z, w = x.to(tl.float64), z.to(tl.float64), w.to(tl.float64)
    else:
        x, z, w = x.to(tl.float32), z.to(tl.float32), w.to(tl.float32)
    variance = tl.sum(x * x, axis=0) * (1.0 / 128.0)
    if math == "fp64":
        rms = 1.0 / libdevice.sqrt(variance + epsilon)
        sigmoid = 1.0 / (1.0 + libdevice.exp(-z))
    else:
        rms = tl.rsqrt(variance + epsilon)
        if math == "precise_sigmoid":
            sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-z))
        else:
            sigmoid = 1.0 / (1.0 + tl.exp(-z))
    tl.store(y_ptr + row * 128 + offset, ((x * rms) * w) * sigmoid)


def fused_norm(x, z, weight, epsilon, math="fast", output_dtype=torch.bfloat16):
    if (x.dtype != torch.bfloat16 or z.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or x.shape != z.shape or x.ndim != 3 or x.shape[-1] != 128
            or x.stride()[-2:] != (128, 1) or z.stride()[-2:] != (128, 1)
            or weight.shape != (128,) or not weight.is_contiguous()
            or not x.is_cuda or x.device != z.device or x.device != weight.device
            or x.stride(0) < x.shape[1] * 128 or z.stride(0) < z.shape[1] * 128):
        raise ValueError("Unsupported fused GDN normalization geometry")
    out = torch.empty(x.shape, device=x.device, dtype=output_dtype)
    _gated_norm128[(x.shape[0] * x.shape[1],)](
        x, z, weight, out, x.stride(0), z.stride(0), x.shape[1], epsilon, math,
        num_warps=4, enable_fp_fusion=False,
    )
    return out


def strided_operand(tensor, strides):
    result = torch.empty_strided(tensor.shape, strides, device="cuda", dtype=tensor.dtype)
    result.copy_(tensor)
    return result


def fp64_reference(x, z, w, epsilon):
    a, b, c = x.double().cpu(), z.double().cpu(), w.double().cpu()
    result = (a * (a.square().mean(-1, keepdim=True) + epsilon).rsqrt()) * c * b.sigmoid()
    return result


def count_differences(left, right):
    return int((left.cpu().view(torch.int16) != right.cpu().view(torch.int16)).sum())


def capture(function):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            function()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        value = function()
    return graph, value


def latency(function):
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(64):
            function()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / 64)
    return {"median_us": statistics.median(samples), "samples_us": samples}


@torch.inference_mode()
def main(path):
    if torch.cuda.mem_get_info()[0] < 128 * 1024**2:
        raise SystemExit("Insufficient GPU 1 headroom for bounded graph scratch")
    with path.open("rb") as stream:
        fixtures = torch.load(stream, map_location="cpu", weights_only=True)
    rows = []
    for count, (record, inputs) in sorted(fixtures.items()):
        if record["rank"] != 1 or record["activation"] != "sigmoid" or count not in (4, 8):
            raise ValueError("Unexpected GDN benchmark descriptor")
        x = strided_operand(inputs["x"], record["input_strides"])
        z = strided_operand(inputs["z"], record["gate_strides"])
        weight = inputs["weight"].to(x.device)
        epsilon = record["epsilon"]

        def stock():
            return torch.ops.vllm.fla_rms_norm_gated(x, z, weight, epsilon, None, True, "sigmoid")

        def native():
            return RMSNormGated.forward_static(x, z, weight, epsilon, x.dtype, activation="sigmoid")

        def fused():
            return fused_norm(x, z, weight, epsilon)

        precise = lambda: fused_norm(x, z, weight, epsilon, "precise_sigmoid")
        wide = lambda: fused_norm(x, z, weight, epsilon, "fp64")
        reference = fp64_reference(x, z, weight, epsilon)
        expected = reference.to(x.dtype)
        old, new, candidate = stock(), native(), fused()
        if count_differences(old, inputs["stock"]):
            raise ValueError("Isolated stock did not reproduce the captured live result")
        stock_graph, stock_graph_out = capture(stock)
        native_graph, native_graph_out = capture(native)
        fused_graph, fused_graph_out = capture(fused)
        stock_graph.replay()
        native_graph.replay()
        fused_graph.replay()
        stock_graph_diff = count_differences(stock_graph_out, old)
        native_graph_diff = count_differences(native_graph_out, new)
        fused_graph_diff = count_differences(fused_graph_out, candidate)

        # Relocate all rows without changing either input layout. The M8 peers
        # are held-out activations from the synthetic C# comparison.
        permutation = torch.arange(count - 1, -1, -1, device=x.device)
        x.copy_(x.index_select(0, permutation))
        z.copy_(z.index_select(0, permutation))
        native_graph.replay()
        relocated = count_differences(native_graph_out, new.flip(0))
        fused_graph.replay()
        fused_relocated = count_differences(fused_graph_out, candidate.flip(0))
        x.copy_(inputs["x"])
        z.copy_(inputs["z"])
        native_graph.replay()
        restored = count_differences(native_graph_out, new)
        fused_graph.replay()
        fused_restored = count_differences(fused_graph_out, candidate)
        peer_slice = slice(4 - 4 * record["slot"], 8 - 4 * record["slot"])

        compared = {}
        for name, function in (("precise_sigmoid", precise), ("fp64", wide)):
            value = function()
            graph, captured = capture(function)
            graph.replay()
            graph_diff = count_differences(captured, value)
            x.copy_(x.index_select(0, permutation))
            z.copy_(z.index_select(0, permutation))
            graph.replay()
            relocated_diff = count_differences(captured, value.flip(0))
            x.copy_(inputs["x"])
            z.copy_(inputs["z"])
            graph.replay()
            compared[name] = dict(
                fp64_differences=count_differences(value, expected),
                peer_fp64_differences=count_differences(value[peer_slice], expected[peer_slice]) if count == 8 else None,
                graph_differences=graph_diff,
                relocated_differences=relocated_diff,
                restored_differences=count_differences(captured, value),
                eager_us=latency(function),
                graph_us=latency(graph.replay),
            )

        candidate_cpu = candidate.cpu()
        mismatches = (candidate_cpu.view(torch.int16) != expected.view(torch.int16)).nonzero().tolist()
        if len(mismatches) > 8:
            raise ValueError("Fused candidate exceeds bounded mismatch investigation")
        unrounded = fused_norm(x, z, weight, epsilon, output_dtype=torch.float32).cpu()
        failures = []
        for index in mismatches:
            coord = tuple(index)
            midpoint = (float(candidate_cpu[coord]) + float(expected[coord])) / 2
            failures.append(dict(index=index, reference=float(reference[coord]),
                                 fused_fp32=float(unrounded[coord]), bfloat16_midpoint=midpoint,
                                 reference_minus_midpoint=float(reference[coord]) - midpoint,
                                 fused_minus_midpoint=float(unrounded[coord]) - midpoint))
        rows.append(dict(
            precision_variants=compared, fused_mismatches=failures,
            tokens=count, input_strides=list(x.stride()), gate_strides=list(z.stride()),
            stock_fp64_differences=count_differences(old, expected),
            native_fp64_differences=count_differences(new, expected),
            native_peer_fp64_differences=(
                count_differences(new[peer_slice], expected[peer_slice])
                if count == 8 else None
            ),
            stock_eager_graph_differences=stock_graph_diff,
            native_eager_graph_differences=native_graph_diff,
            native_graph_relocated_differences=relocated,
            native_graph_restored_differences=restored,
            fused_fp64_differences=count_differences(candidate, expected),
            fused_peer_fp64_differences=(
                count_differences(candidate[peer_slice], expected[peer_slice]) if count == 8 else None
            ),
            fused_eager_graph_differences=fused_graph_diff,
            fused_graph_relocated_differences=fused_relocated,
            fused_graph_restored_differences=fused_restored,
            timings={"stock_eager": latency(stock), "native_eager": latency(native),
                     "stock_graph": latency(stock_graph.replay), "native_graph": latency(native_graph.replay),
                     "fused_eager": latency(fused), "fused_graph": latency(fused_graph.replay)},
        ))
    print(json.dumps(dict(fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=rows),
                     indent=2, allow_nan=False))


main(Path(sys.argv[1]))
