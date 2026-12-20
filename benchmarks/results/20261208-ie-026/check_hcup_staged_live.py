"""Compare staged HC-up to the sealed layer-five full-output reference."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from qwen_r9700_lab.hc_up_staged import prepare
from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range
from replay_qwen4_attention_hc_up import digest, frames, load_weight, partitioned_hc_up
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    torch.cuda.set_device(args.rank)
    receipt = json.loads(args.receipt.read_text())
    reference = next(row for row in receipt["ranks"] if row["rank"] == args.rank)
    weight = load_weight(args.model, "layer5-attention")
    if digest(weight) != reference["weight_sha256"]:
        raise ValueError("checkpoint weight differs from the sealed reference")
    validate_bf16_certificate_range(weight)
    canonical = partitioned_hc_up(weight, "cuda")
    weight = weight.cuda()
    groups = frames(args.capture, args.rank, "layer5-attention")
    plans = {row["rows"]: row for row in reference["plans"]}
    checks = {row["rows"]: row for row in reference["screen"]["comparisons"]}
    results = []
    for rows, start, raw, _ in groups:
        if rows in plans:
            plan = plans[rows]
            if sha256(raw).hexdigest() != plan["input_sha256"] or start != plan["start"]:
                raise ValueError("capture differs from the sealed operand")
        elif (rows, start) != (2168, 4):
            raise ValueError("unexpected held-out geometry or focal placement")
        if any(result["rows"] == rows for result in results):
            continue
        host = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(rows, 256)
        validate_bf16_certificate_range(host)
        original = host.cuda()
        x = original.clone()
        y = torch.empty((rows, 8192), device=x.device, dtype=x.dtype)
        operation = prepare(weight, rows=rows, workspace_bytes=48 << 20,
                            backend="experimental-mhm-staged")
        expected = digest(canonical(original, weight))
        if rows in checks and expected != checks[rows]["packed_candidate_sha256"]:
            raise ValueError("live partitioned reference differs from its sealed output")
        operation(x, y)
        if digest(y) != expected:
            raise ValueError(f"staged eager mismatch at M={rows}")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            operation(x, y)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            operation(x, y)
        hashes = []
        for reverse in (False, True, False):
            x.copy_(original.flip((0,)) if reverse else original)
            y.fill_(float("nan"))
            graph.replay()
            hashes.append(digest(y.flip((0,)) if reverse else y))
            if hashes[-1] != expected:
                raise ValueError(f"staged graph reversal/restoration mismatch at M={rows}")
        calls = {
            "stock_eager": lambda: rocm_unquantized_gemm_impl(x, weight, None),
            "staged_eager": lambda: operation(x, y),
            "staged_graph": graph.replay,
            "partitioned_eager": lambda: canonical(x, weight),
        }
        samples = {name: [] for name in calls}
        for _ in range(3):
            for call in calls.values():
                call()
        for iteration in range(8):
            for name in calls if iteration % 2 == 0 else reversed(calls):
                first = torch.cuda.Event(enable_timing=True)
                last = torch.cuda.Event(enable_timing=True)
                first.record()
                calls[name]()
                last.record()
                last.synchronize()
                samples[name].append(first.elapsed_time(last))
        results.append({"rows": rows, "tile_rows": operation.tile_rows,
                        "graph_output_sha256": hashes, "isolated_gpu_event_ms": samples,
                        "reference": "sealed" if rows in checks else "fresh-partitioned"})
    if {result["rows"] for result in results} != {2164, 2168, 2292}:
        raise ValueError("missing matched geometry")
    print(json.dumps({"rank": args.rank, "geometries": results}, indent=2))


if __name__ == "__main__":
    main()
