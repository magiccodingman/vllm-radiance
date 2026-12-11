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


def load_weight(checkpoint, receipt, site, rank):
    import torch
    from safetensors import safe_open

    key = "model.language_model.layers.0.mlp." + TENSOR_KEYS[site]
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as file:
        weight = file.get_tensor(key)
    layout = "unsharded"
    target = tuple(receipt["shape"])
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


def replay(root, checkpoint, rank, device):
    import torch
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    torch.cuda.set_device(device)
    records = groups(root, rank)
    report = []
    for site in PROJECTIONS:
        leaf = root / "observations" / f"layer0-moe-weight-{site}-rank-{rank}.json"
        receipt = json.loads(leaf.read_text())
        weight, layout = load_weight(checkpoint, receipt, site, rank)
        device_weight = weight.to(device=f"cuda:{device}")
        cases = []
        for sample in MATCHED:
            group = records[sample]
            source_name = "shared-down_proj-input" if site == "shared-down_proj" else "router-input"
            source = group[source_name]
            operand = verify_operand(root, rank, sample, source)
            if site == "shared-gate" and group["shared-gate-input"]["packed_sha256"] != operand["sha256"]:
                raise ValueError("shared scalar input differs from the retained router input")
            src = root / "observations" / source["operand"]["file"]
            batch = torch.frombuffer(bytearray(src.read_bytes()), dtype=torch.bfloat16)
            batch = batch.reshape(*operand["shape"]).to(f"cuda:{device}")
            start = operand["focal_start"]
            frozen = group[site]["history"]
            routes = {}
            for name, call in (("rocm-unquantized", rocm_unquantized_gemm_impl),
                               ("aten-linear", torch.nn.functional.linear)):
                output = call(batch, device_weight, None)
                routes[name] = matches_frozen(output, start, frozen)
            cases.append({"sample": sample, "rows": source["rows"], "focal_start": start,
                          "stock_routes_matching": routes})
        report.append({"site": site, "weight_sha256": receipt["sha256"], "weight_layout": layout,
                       "cases": cases})
    return {"rank": rank, "sites": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--device", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.capture, args.checkpoint, args.rank, args.device), indent=2))
