"""Stock versus FP32 GDN normalization using a private synthetic verifier fixture."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch
from vllm.model_executor.layers.layernorm import RMSNormGated


def strided_operand(tensor, strides):
    result = torch.empty_strided(tensor.shape, strides, device="cuda", dtype=tensor.dtype)
    result.copy_(tensor)
    return result


def fp64_reference(x, z, w, epsilon):
    a, b, c = x.double().cpu(), z.double().cpu(), w.double().cpu()
    result = (a * (a.square().mean(-1, keepdim=True) + epsilon).rsqrt()) * c * b.sigmoid()
    return result.to(x.dtype)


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

        expected = fp64_reference(x, z, weight, epsilon)
        old, new = stock(), native()
        if count_differences(old, inputs["stock"]):
            raise ValueError("Isolated stock did not reproduce the captured live result")
        stock_graph, stock_graph_out = capture(stock)
        native_graph, native_graph_out = capture(native)
        stock_graph.replay()
        native_graph.replay()
        stock_graph_diff = count_differences(stock_graph_out, old)
        native_graph_diff = count_differences(native_graph_out, new)

        # Relocate all rows without changing either input layout. The M8 peers
        # are held-out activations from the synthetic C# comparison.
        permutation = torch.arange(count - 1, -1, -1, device=x.device)
        x.copy_(x.index_select(0, permutation))
        z.copy_(z.index_select(0, permutation))
        native_graph.replay()
        relocated = count_differences(native_graph_out, new.flip(0))
        x.copy_(inputs["x"])
        z.copy_(inputs["z"])
        native_graph.replay()
        restored = count_differences(native_graph_out, new)

        rows.append(dict(
            tokens=count, input_strides=list(x.stride()), gate_strides=list(z.stride()),
            stock_fp64_differences=count_differences(old, expected),
            native_fp64_differences=count_differences(new, expected),
            native_peer_fp64_differences=(
                count_differences(new[4 - 4 * record["slot"]:8 - 4 * record["slot"]],
                                  expected[4 - 4 * record["slot"]:8 - 4 * record["slot"]])
                if count == 8 else None
            ),
            stock_eager_graph_differences=stock_graph_diff,
            native_eager_graph_differences=native_graph_diff,
            native_graph_relocated_differences=relocated,
            native_graph_restored_differences=restored,
            timings={"stock_eager": latency(stock), "native_eager": latency(native),
                     "stock_graph": latency(stock_graph.replay), "native_graph": latency(native_graph.replay)},
        ))
    print(json.dumps(dict(fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=rows),
                     indent=2, allow_nan=False))


main(Path(sys.argv[1]))
