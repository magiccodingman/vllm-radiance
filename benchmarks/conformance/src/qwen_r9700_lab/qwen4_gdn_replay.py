"""Replay a sealed pre-reduction GDN output row across explicit GEMM shapes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .diagnostic_contract import DiagnosticError
from .operator_witness import load_replay_operands
from .linear_policy_evidence import compare_linear_policies, fp64_bf16_reference, strided_library_rows


def replay(frame, execution):
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    before = perf_counter()
    manifest, arrays, _ = load_replay_operands(frame)
    logical = manifest["logical"]
    if (manifest["execution"] != execution
            or logical["boundary"] != "gdn-out-before-tp-reduction"
            or set(arrays) != {"input", "weight", "observed"}
            or any(entry["dtype"] != "bf16" for entry in manifest["components"].values())):
        raise DiagnosticError("GDN frame does not bind the selected BF16 operator and image")
    row, weight, observed = (
        torch.from_numpy(arrays[name]).view(torch.bfloat16).cuda()
        for name in ("input", "weight", "observed")
    )
    provenance = logical["provenance"]
    captured_m = int(provenance["observed_batch_rows"])
    captured_row = int(provenance["observed_row"])
    if not 0 <= captured_row < captured_m <= 16:
        raise DiagnosticError("captured shape is outside the bounded decode replay")
    with torch.inference_mode():
        canonical = torch.nn.functional.linear(row[None], weight)[0]
        reference = fp64_bf16_reference(row, weight)
        stock_single = rocm_unquantized_gemm_impl(row[None], weight)[0]
        invariant_single = linear_batch_invariant(row[None], weight)[0]
        variants = []
        for width in sorted({1, 2, 4, 5, 8, 9, captured_m}):
            inputs = row.expand(width, -1).contiguous()
            target = captured_row if width == captured_m else 0
            stock = rocm_unquantized_gemm_impl(inputs, weight)[target]
            per_row = torch.nn.functional.linear(inputs[target:target + 1], weight)[0]
            variants.append({
                "rows": width, "target_row": target,
                "stock_vs_captured_different": int(torch.count_nonzero(stock != observed)),
                "canonical_vs_m1_different": int(torch.count_nonzero(per_row != canonical)),
                "linear_policy": compare_linear_policies(
                    reference=reference,
                    stock_target=observed,
                    policies={
                        "stock": (stock_single, stock),
                        "single_library_row": (canonical, per_row),
                        "installed_invariant": (invariant_single, linear_batch_invariant(inputs, weight)[target]),
                        "flash_next_r7_strided": (canonical, strided_library_rows(inputs, weight)[target]),
                    },
                ),
            })
    return {
        "frame_sha256": manifest["sha256"], "rank": logical["rank"],
        "captured_rows": captured_m, "peer_policy": "repeat captured row",
        "variants": variants, "elapsed_seconds": perf_counter() - before,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("--execution", required=True)
    args = parser.parse_args()
    result = replay(args.frame, args.execution)
    print(json.dumps(result, indent=2))
    if any(row["canonical_vs_m1_different"] for row in result["variants"]):
        raise DiagnosticError("single-row projection is shape dependent")
    if any(row["stock_vs_captured_different"] for row in result["variants"]
           if row["rows"] == result["captured_rows"]):
        raise DiagnosticError("captured stock projection did not reproduce")


if __name__ == "__main__":
    main()
