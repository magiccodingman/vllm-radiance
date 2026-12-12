"""Compare independently rounded layer-four BF16 MoE projections to captured history."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_hc_up_sparse_consensus import checkpoint_bf16_words
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_layer0_moe_projections import TENSOR_KEYS
from verify_layer0_moe_operands import MATCHED, PROJECTIONS, groups, verify_operand


def compare_reference(capture, model, rank, site):
    records = groups(capture, rank, layer=4)
    receipt = json.loads((capture / "observations" / f"layer4-moe-weight-{site}-rank-{rank}.json").read_bytes())
    shape = {"router": (256, 2048), "shared-down_proj": (2048, 512), "shared-gate": (1, 2048)}[site]
    weight = checkpoint_bf16_words(model, "model.language_model.layers.4.mlp." + TENSOR_KEYS[site], shape)
    if site == "shared-down_proj":
        weight = np.ascontiguousarray(weight[:, 256*rank:256*(rank+1)])
    if (receipt["rank"] != rank or receipt["stage"] != site or receipt["dtype"] != "torch.bfloat16"
            or receipt["shape"] != list(weight.shape) or sha256(weight.tobytes()).hexdigest() != receipt["sha256"]):
        raise ValueError("BF16 reference weight disagrees with live checkpoint shard")

    source = "shared-down_proj-input" if site == "shared-down_proj" else "router-input"
    histories = []
    lhs = None
    for i in MATCHED:
        record = records[i][source]
        operand = verify_operand(capture, rank, i, record, prefix="layer4-moe")
        raw = (capture / "observations" / record["operand"]["file"]).read_bytes()
        packed = np.frombuffer(raw, "<u2").reshape(operand["shape"])
        start = operand["focal_start"]
        focal = packed[start:start+2164]
        if lhs is None:
            lhs = focal.copy()
        if not np.array_equal(lhs, focal):
            raise ValueError("different focal operand histories")
        if site == "shared-gate" and records[i]["shared-gate-input"]["packed_sha256"] != operand["sha256"]:
            raise ValueError("scalar gate input differs from router input")
        histories.append(records[i][site]["history"])
    block_digests = []
    dense = sha256()
    fallbacks = 0
    for start, out, count in certified_tiles(lhs, weight, tile_rows=64):
        data = out.tobytes()
        dense.update(data)
        block_digests.append((start, start+len(out), sha256(data).hexdigest()))
        fallbacks += count
    stock_differences = []
    for history in histories:
        if [(x["start"], x["stop"]) for x in history] != [(a,b) for a,b,_ in block_digests]:
            raise ValueError("invalid stock output history span")
        stock_differences.append(sum(x["sha256"] != digest for x, (_,_,digest) in zip(history,block_digests,strict=True)))
    return dict(rank=rank, site=site, weight_sha256=receipt["sha256"], focal_input_sha256=sha256(lhs.tobytes()).hexdigest(),
                output_shape=[len(lhs),len(weight)], dense_output_sha256=dense.hexdigest(),
                exact_integer_fallbacks=fallbacks, stock_samples=MATCHED, differing_stock_blocks=stock_differences,
                total_blocks=len(block_digests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps([compare_reference(args.capture,args.model,rank,site)
                      for rank in (0,1) for site in PROJECTIONS],indent=2))
