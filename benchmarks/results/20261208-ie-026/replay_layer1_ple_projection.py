"""Verify and replay the complete focal, merged PLE K/V projection."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import assess_ple_operations, read_lines
from replay_layer0_moe_projections import matches_frozen
from replay_qwen4_hc_projection import digest
from verify_layer0_moe_operands import MATCHED, verify_operand


def verify_capture(frozen, root, rank):
    stages = ("token-ids", "lookup", "dequantized", "kv-projection", "gate",
              "conv-input", "conv-residual-output")
    leaf = f"layer1-ple-internal-rank-{rank}.jsonl"
    old = read_lines(frozen, leaf)
    new = read_lines(root, leaf)
    size = len(stages)
    if len(old) != 6 * size or len(new) != len(old):
        raise ValueError("incomplete PLE projection receipts")
    groups = []
    for sample in MATCHED:
        start = sample * size
        group = new[start:start + size]
        stripped = [{k: v for k, v in item.items() if k not in {"operand", "focal_start"}}
                    for item in group]
        if stripped != old[start:start + size] or tuple(item["stage"] for item in group) != stages:
            raise ValueError("frozen PLE operation fingerprints changed")
        operand = verify_operand(root, rank, sample, group[2], prefix="ple", name="kv-input")
        groups.append((sample, group[2]["rows"], operand, group[2]["operand"]["file"],
                       group[3]["history"]))
    weight = root / "observations" / f"ple-kv-weight-rank-{rank}.json"
    if weight.is_symlink() or weight.stat().st_mode & 0o077 or weight.stat().st_size > 8192:
        raise ValueError("invalid PLE live weight receipt")
    return groups, json.loads(weight.read_bytes())


def time_projection(call, batch, weight):
    """Measure matched isolated launches without transfer or receipt hashing."""
    from statistics import median
    import torch

    for _ in range(3):
        call(batch, weight, None)
    torch.cuda.synchronize(batch.device)
    samples = []
    for _ in range(9):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        call(batch, weight, None)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return {"median_ms": median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "samples": len(samples)}


def replay(root, model, frames, weight_receipt, rank, device, *, time_stock=False, exact_plan=None):
    import torch
    from assess_ple_kv_reference import checkpoint_weight
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    weight = torch.cat([checkpoint_weight(model, part, n)
                        for part, n in (("key", 8192), ("value", 2048))])
    if (weight_receipt["rank"] != rank or list(weight.shape) != weight_receipt["shape"]
            or str(weight.dtype) != weight_receipt["dtype"]
            or list(weight.stride()) != weight_receipt["stride"]
            or digest(weight) != weight_receipt["sha256"]):
        raise ValueError("merged PLE checkpoint weights differ from the live tensors")
    torch.cuda.set_device(device)
    target = f"cuda:{device}"
    dev_weight = weight.to(target)
    base_in = None
    base_out = None
    report = []
    timed_geometries = set()
    exact_arms = []
    for sample, rows, operand, filename, history in frames:
        source = (root / "observations" / filename).read_bytes()
        batch = torch.frombuffer(bytearray(source), dtype=torch.bfloat16).reshape(rows, 2048)
        start = operand["focal_start"]
        focal = batch[start:start + 2164]
        device_batch = batch.to(target)
        output = rocm_unquantized_gemm_impl(device_batch, dev_weight, None)
        if not matches_frozen(output, start, history):
            raise ValueError(f"isolated PLE stock output differs at M={rows}")
        out = output[start:start + 2164].view(torch.int16)
        if base_in is None:
            base_in, base_out = focal.clone(), out.clone()
        if not torch.equal(focal, base_in):
            raise ValueError("PLE focal inputs vary across geometries")
        unequal = out != base_out
        receipt = {"sample": sample, "rows": rows, "focal_start": start,
                   "changed_key_words": int(unequal[:, :8192].count_nonzero()),
                   "changed_value_words": int(unequal[:, 8192:].count_nonzero()),
                   "exact_stock_projection": True}
        if time_stock and rows not in timed_geometries:
            receipt["isolated_stock_timing"] = time_projection(
                rocm_unquantized_gemm_impl, device_batch, dev_weight)
            timed_geometries.add(rows)
        report.append(receipt)
        if exact_plan is not None:
            exact_arms.append((rows, start, batch, output[start:start + 2164].clone()))
    if exact_plan is not None:
        from replay_qwen4_attention_hc_up import make_full_plan

        exact_plan.extend(make_full_plan(exact_arms, weight, matched_pair=True, max_coordinates=8192))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", type=int, choices=(0, 1))
    parser.add_argument("--time-stock", action="store_true")
    parser.add_argument("--exact-plan", action="store_true")
    args = parser.parse_args()
    if args.exact_plan and args.device is None:
        parser.error("--exact-plan requires --device and --model")
    assess_ple_operations(args.frozen, args.capture)
    frames, weight = verify_capture(args.frozen, args.capture, args.rank)
    result = {"rank": args.rank, "live_weight": weight,
              "matched_packed_inputs": [case[:3] for case in frames]}
    if args.device is not None:
        if args.model is None:
            parser.error("--model is required with --device")
        plan = [] if args.exact_plan else None
        result["cases"] = replay(args.capture, args.model, frames, weight, args.rank, args.device,
                                 time_stock=args.time_stock, exact_plan=plan)
        if plan is not None:
            result["full_intervention_plan"] = plan
    print(json.dumps(result, indent=2))
