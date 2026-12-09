"""Redistributable projection discriminator using generated BF16 operands."""

import argparse
import json

from .linear_policy_evidence import compare_linear_policies, fp64_bf16_reference


def run(backend, n, k, rows, seed, baseline_rows=1, profile=False):
    import torch

    device = "cpu"
    if backend == "vllm-rocm":
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("the requested backend needs a ROCm GPU")
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
        operation = rocm_unquantized_gemm_impl
        device = "cuda"
    else:
        operation = torch.nn.functional.linear

    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn((n, k), generator=generator).to(torch.bfloat16).to(device)
    inputs = torch.randn((rows, k), generator=generator).to(torch.bfloat16).to(device)
    reference = fp64_bf16_reference(inputs[0], weight)
    with torch.inference_mode():
        single = operation(inputs[:baseline_rows], weight)[0]
        batched = operation(inputs, weight)[0]
    # A simple arithmetically independent wrong-value control validates the detector.
    altered = single.clone()
    altered[0] = 1000 if float(single[0]) != 1000 else -1000
    measures = compare_linear_policies(
        reference=reference, stock_target=single,
        policies={"stock": (single, batched), "identity_control": (single, single),
                  "wrong_value_control": (single, altered)},
    )
    if (measures["identity_control"]["geometry_differences"] != 0
            or measures["wrong_value_control"]["geometry_differences"] != 1):
        raise RuntimeError("projection comparator controls failed")
    dispatch = {}
    if profile:
        if device != "cuda":
            raise RuntimeError("native dispatch profiling requires the ROCm backend")
        for count in (baseline_rows, rows):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as trace:
                operation(inputs[:count], weight)
                torch.cuda.synchronize()
            dispatch[str(count)] = sorted({event.name for event in trace.events()
                                           if event.device_type.name == "CUDA"})
    return {"backend": backend, "seed": seed, "shape": [rows, n, k], "baseline_rows": baseline_rows,
            "dtype": "bf16", "native_gpu_events": dispatch,
            "torch": torch.__version__, "hip": torch.version.hip,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "evidence": measures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "vllm-rocm"), default="cpu")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--baseline-rows", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if not (1 <= args.n <= 8192 and 1 <= args.k <= 8192 and 2 <= args.rows <= 32
            and args.n * args.k <= 8 * 1024**2 and 1 <= args.baseline_rows < args.rows):
        parser.error("requested shape exceeds the isolated operand bounds")
    print(json.dumps(run(args.backend, args.n, args.k, args.rows, args.seed, args.baseline_rows, args.profile), indent=2))


if __name__ == "__main__":
    main()
