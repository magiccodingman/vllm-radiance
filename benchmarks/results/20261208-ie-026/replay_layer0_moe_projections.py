"""Test frozen MoE projection outputs with captured packed inputs and checkpoint weights."""

import argparse
import json
from pathlib import Path

from replay_qwen4_hc_projection import digest
from verify_layer0_moe_operands import MATCHED, PROJECTIONS, groups, verify_operand


TENSOR_KEYS = {
    "router": "gate.weight",
    "shared-down_proj": "shared_expert.down_proj.weight",
    "shared-gate": "shared_expert_gate.weight",
}


def load_weight(checkpoint, receipt, site, rank, *, layer=0):
    import torch
    from safetensors import safe_open

    if (rank not in (0, 1) or receipt["rank"] != rank or receipt["stage"] != site):
        raise ValueError("MoE checkpoint rank or projection receipt mismatch")
    key = f"model.language_model.layers.{layer}.mlp." + TENSOR_KEYS[site]
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as file:
        weight = file.get_tensor(key)
    layout = "unsharded"
    target = tuple(receipt["shape"])
    if layer in (4, 5, 6, 7, 8, 9, 10, 11, 12):
        expected = {"router": (256, 2048), "shared-gate": (1, 2048), "shared-down_proj": (2048, 256)}[site]
        full = (2048, 512) if site == "shared-down_proj" else expected
        if target != expected or tuple(weight.shape) != full:
            raise ValueError(f"layer-{layer} checkpoint source or loaded shard shape mismatch")
    if (site == "shared-down_proj" and weight.shape[0] == target[0]
            and weight.shape[1] == 2 * target[1]):
        weight = weight[:, rank * target[1]:(rank + 1) * target[1]].contiguous()
        layout = "tp2-input-columns"
    if (str(weight.dtype) != receipt["dtype"] or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != target or list(weight.stride()) != receipt["stride"]
            or digest(weight) != receipt["sha256"]):
        raise ValueError(f"checkpoint does not reproduce loaded {site} weight on rank {rank}")
    return weight, layout


def matches_frozen(out, start, history):
    return all(digest(out[start + block["start"]:start + block["stop"]]) == block["sha256"]
               for block in history)


def replay(root, checkpoint, rank, device, *, exact_plan=False, layer=0, inventory=False):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.cuda.set_device(device)
    records = groups(root, rank, layer=layer)
    report = []
    for site in PROJECTIONS:
        leaf = root / "observations" / f"layer{layer}-moe-weight-{site}-rank-{rank}.json"
        receipt = json.loads(leaf.read_text())
        weight, layout = load_weight(checkpoint, receipt, site, rank, layer=layer)
        device_weight = weight.to(device=f"cuda:{device}")
        cases = []
        arms = []
        focal_inputs = set()
        for sample in MATCHED:
            group = records[sample]
            source_name = "shared-down_proj-input" if site == "shared-down_proj" else "router-input"
            source = group[source_name]
            operand = verify_operand(root, rank, sample, source, prefix="moe" if layer == 0 else f"layer{layer}-moe")
            if site == "shared-gate" and group["shared-gate-input"]["packed_sha256"] != operand["sha256"]:
                raise ValueError("shared scalar input differs from the retained router input")
            src = root / "observations" / source["operand"]["file"]
            batch = torch.frombuffer(bytearray(src.read_bytes()), dtype=torch.bfloat16)
            cpu_batch = batch.reshape(*operand["shape"])
            batch = cpu_batch.to(f"cuda:{device}")
            start = operand["focal_start"]
            if layer in (5, 6, 7, 8, 9, 10, 11, 12):
                focal_inputs.add(digest(cpu_batch[start:start + 2164]))
            frozen = group[site]["history"]
            routes = {}
            for name, call in (("rocm-unquantized", rocm_unquantized_gemm_impl),
                               ("aten-linear", torch.nn.functional.linear)):
                output = call(batch, device_weight, None)
                routes[name] = matches_frozen(output, start, frozen)
                if exact_plan and name == "rocm-unquantized":
                    if routes[name]:
                        arms.append((source["rows"], start, cpu_batch, output[start:start + 2164].clone()))
                    elif not inventory:
                        raise ValueError(f"{site} exact plan requires full frozen stock output")
            cases.append({"sample": sample, "rows": source["rows"], "focal_start": start,
                          "stock_routes_matching": routes})
        result = {"site": site, "weight_sha256": receipt["sha256"], "weight_layout": layout,
                  "cases": cases}
        if layer in (5, 6, 7, 8, 9, 10, 11, 12):
            result["matched_focal_input_exact"] = len(focal_inputs) == 1
        if inventory and len(arms) != len(MATCHED):
            result["plan_status"] = "stock-replay-mismatch"
        elif inventory and layer in (5, 6, 7, 8, 9, 10, 11, 12) and len(focal_inputs) != 1:
            result["plan_status"] = "focal-inputs-differ"
        elif inventory:
            baseline = arms[0][3].view(torch.int16)
            differences = torch.zeros_like(baseline, dtype=torch.bool)
            for _, _, _, output in arms:
                differences |= output.view(torch.int16) != baseline
            count = int(differences.count_nonzero())
            result["disputed_coordinates"] = count
            if count == 0:
                result["plan_status"] = "stock-invariant"
            elif count > 2048:
                result["plan_status"] = "exceeds-coordinate-bound"
            else:
                result["plan_status"] = "within-coordinate-bound"
        if exact_plan and (not inventory or result["plan_status"] == "within-coordinate-bound"):
            from replay_qwen4_attention_hc_up import make_full_plan

            result["full_intervention_plan"] = make_full_plan(arms, weight, matched_pair=True)
        report.append(result)
    return {"rank": rank, "sites": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--device", type=int, choices=(0, 1), required=True)
    parser.add_argument("--exact-plan", action="store_true")
    parser.add_argument("--layer", type=int, choices=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), default=0)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    if args.layer in (5, 6, 7, 8, 9, 10, 11, 12) and not args.inventory:
        parser.error("late-layer replay requires inventory and equal-input admission")
    if args.inventory and not args.exact_plan:
        parser.error("--inventory requires --exact-plan")
    print(json.dumps(replay(args.capture, args.checkpoint, args.rank, args.device,
                            exact_plan=args.exact_plan, layer=args.layer, inventory=args.inventory), indent=2))
