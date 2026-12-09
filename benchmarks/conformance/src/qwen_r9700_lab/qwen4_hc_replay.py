"""Replay sealed Qwen4 HC operands using the installed ROCm operators."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .diagnostic_contract import DiagnosticError
from .operator_witness import load_replay_operands
from .linear_policy_evidence import (
    compare_linear_policies, fp64_bf16_reference, strided_library_rows, warm_gpu_median_ms,
)


def replay(left, right, execution):
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    def read(root):
        manifest, arrays, _ = load_replay_operands(root)
        if manifest["execution"] != execution or manifest["logical"]["boundary"] not in {
            "hc-up", "hc-down-merged"
        }:
            raise DiagnosticError("replay image or operator differs from the capture")
        if set(arrays) != {"input", "weight", "observed"} or any(
            value["dtype"] != "bf16" for value in manifest["components"].values()
        ):
            raise DiagnosticError("expected the three BF16 HC operands")
        start, end = map(int, manifest["logical"]["provenance"]["target_span"].split(":"))
        if not 0 <= start < end <= len(arrays["input"]):
            raise DiagnosticError("invalid target span")
        tensors = {}
        for key, value in arrays.items():
            tensor = torch.from_numpy(value).view(torch.bfloat16).cuda()
            stride = tuple(manifest["logical"]["strides"][key])
            if tensor.stride() != stride:
                raise DiagnosticError(f"unsupported noncanonical stride for {key}: {stride}")
            tensors[key] = tensor
        return manifest, tensors, slice(start, end)

    def metrics(a, b):
        delta = a.float() - b.float()
        return {"exact": bool(torch.equal(a, b)),
                "different_elements": int(torch.count_nonzero(delta)),
                "maximum_absolute": float(delta.abs().max())}

    start = perf_counter()
    a, x, u = read(left)
    b, y, v = read(right)
    if a["contract"] != b["contract"] or (
        a["logical"]["rank"] != b["logical"]["rank"]
        or a["logical"]["boundary"] != b["logical"]["boundary"]
        or x["input"][u].shape != y["input"][v].shape
        or not torch.equal(x["weight"], y["weight"])
    ):
        raise DiagnosticError("captures do not share target geometry, weights and rank")
    with torch.inference_mode():
        stock_a = rocm_unquantized_gemm_impl(x["input"], x["weight"])
        stock_b = rocm_unquantized_gemm_impl(y["input"], y["weight"])
        original_targets_equal = torch.equal(x["input"][u], y["input"][v])
        mixed = y["input"].clone()
        mixed[v] = x["input"][u]
        matched_b = rocm_unquantized_gemm_impl(mixed, y["weight"])
        invariant_a = linear_batch_invariant(x["input"], x["weight"])
        invariant_b = linear_batch_invariant(mixed, y["weight"])
        canonical_a = torch.nn.functional.linear(x["input"][u][:1], x["weight"])
        canonical_b = torch.nn.functional.linear(mixed[v][:1], y["weight"])
        strided_a = strided_library_rows(x["input"], x["weight"])
        strided_b = strided_library_rows(mixed, y["weight"])
        result = {
            "frame_sha256": [a["sha256"], b["sha256"]],
            "operator": a["logical"]["boundary"],
            "rows": [len(x["input"]), len(y["input"])],
            "stock_capture_left": metrics(stock_a[u], x["observed"][u]),
            "stock_capture_right": metrics(stock_b[v], y["observed"][v]),
            "original_targets_equal": bool(original_targets_equal),
            "reference_target_injected": True,
            "stock_geometry": metrics(stock_a[u], matched_b[v]),
            "invariant_geometry": metrics(invariant_a[u], invariant_b[v]),
            "single_row_positive_control": metrics(canonical_a, canonical_b),
            "linear_policy": compare_linear_policies(
                reference=fp64_bf16_reference(x["input"][u][0], x["weight"]),
                stock_target=stock_a[u][0],
                policies={
                    "stock": (stock_a[u][0], matched_b[v][0]),
                    "single_library_row": (canonical_a[0], canonical_b[0]),
                    "installed_invariant": (invariant_a[u][0], invariant_b[v][0]),
                    "flash_next_r7_strided": (strided_a[u][0], strided_b[v][0]),
                },
            ),
            "verifier_full_batch_warm_gpu_ms": {
                "stock": warm_gpu_median_ms(lambda: rocm_unquantized_gemm_impl(mixed, y["weight"])),
                "invariant": warm_gpu_median_ms(lambda: linear_batch_invariant(mixed, y["weight"])),
                "r7_strided": warm_gpu_median_ms(lambda: strided_library_rows(mixed, y["weight"])),
            },
            "elapsed_seconds": perf_counter() - start,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
    return result



def check_geometry_receipt(receipt, expected_stock):
    """Require exact observed-route replay before accepting precision controls."""
    for key in (
        "stock_capture_left", "stock_capture_right",
        "invariant_geometry", "single_row_positive_control",
    ):
        if receipt[key]["exact"] is not True:
            raise DiagnosticError(f"operator geometry gate failed: {key}")
    if receipt["stock_geometry"]["exact"] is not (expected_stock == "exact"):
        raise DiagnosticError("stock geometry control did not reproduce its expected status")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--execution", required=True)
    parser.add_argument("--expect-stock", choices=("exact", "different"),
                        help="Enforce the opt-in checkpoint-backed geometry gate")
    args = parser.parse_args()
    receipt = replay(args.left, args.right, args.execution)
    print(json.dumps(receipt, indent=2))
    if args.expect_stock is not None:
        check_geometry_receipt(receipt, args.expect_stock)


if __name__ == "__main__":
    main()
