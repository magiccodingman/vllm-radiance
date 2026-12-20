"""Replay only the two authentic M64 projection tiles covering 16 consensus witnesses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from hc_up_partitioned_shadow import select_plan
from hc_up_witness_words import MANIFEST_DIGEST, authenticated_words, classify, read_words, verify_operands
from replay_qwen4_attention_hc_up import frames, load_weight, partitioned_hc_up
from replay_qwen4_hc_projection import digest


def replay(capture, checkpoint, plan_path, rank, device):
    import torch
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range

    plan_bytes = plan_path.read_bytes()
    witnesses = authenticated_words(rank, plan_bytes)
    receipt = json.loads(plan_bytes)
    weight = load_weight(checkpoint, "layer2-attention")
    if digest(weight) != receipt["weight_sha256"]:
        raise ValueError("HC-up tile weight provenance mismatch")
    validate_bf16_certificate_range(weight)
    tile = None
    stock = None
    geometries = set()
    for rows, start, packed, original in frames(capture / "observations", rank, "layer2-attention"):
        if rows not in (2164, 2292):
            continue
        plan = select_plan(receipt, "layer2-attention", rank, rows, start)
        if start % 64 or sha256(packed).hexdigest() != plan["input_sha256"]:
            raise ValueError("original HC-up packed data or tile alignment changed")
        candidate_input = torch.frombuffer(bytearray(packed), dtype=torch.bfloat16).reshape(rows, 256)[start:start+128]
        gate = torch.frombuffer(bytearray(original), dtype=torch.bfloat16).reshape(128, 8192)
        candidate_stock = read_words(gate, witnesses)
        if tile is None:
            tile, stock = candidate_input.clone(), candidate_stock
        if not torch.equal(tile.view(torch.int16), candidate_input.view(torch.int16)) or stock != candidate_stock:
            raise ValueError("M2164/M2292 CPU tile or original stock witness differs")
        geometries.add(rows)
    if geometries != {2164, 2292}:
        raise ValueError("HC-up replay requires both matched original layouts")
    verify_operands(witnesses, tile, weight, digest)
    validate_bf16_certificate_range(tile)
    gpu = torch.device("cuda", device)
    torch.cuda.set_device(gpu)
    if (torch.cuda.get_device_properties(gpu).gcnArchName.split(":")[0] != "gfx1201"
            or torch.cuda.mem_get_info(gpu)[0] < 512*1024**2):
        raise ValueError("HC-up tile replay outside screened GPU/headroom")
    with torch.inference_mode():
        project = partitioned_hc_up(weight, gpu)
        result = project(tile.to(gpu), weight)
        values = read_words(result, witnesses)
    return dict(site="layer2-attention", rank=rank, scope="isolated two M64 tiles",
                covered_focal_rows=[0,128], weight_sha256=receipt["weight_sha256"],
                input_tile_sha256=digest(tile), candidate_tile_sha256=digest(result),
                witness_manifest_sha256=MANIFEST_DIGEST, candidate_words=classify(witnesses, stock, values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rank", type=int, choices=(0,1), required=True)
    parser.add_argument("--device", type=int, choices=(0,1), required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.capture, args.checkpoint, args.plan, args.rank, args.device), indent=2))
