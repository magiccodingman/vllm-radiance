"""Certify every rank-local vocabulary word on the matched successor packet."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from assess_grouped_hc_down_exact import private_bytes
from assess_verifier_successor_hc_causal import read
from assess_verifier_successor_mlp_causal import capture
from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection
from replay_qsa3_qkv import digest

ROWS, VOCAB, WIDTH = 4, 124160, 2048


def operands(root, rank, step):
    p = root / "panel-3/observer"
    capture(root, rank, step)
    frame = torch.load(BytesIO(private_bytes(p / f"successor-lm-head-rank-{rank}-step-{step:03}.pt",
                                            3 * 1024**2)), weights_only=True, map_location="cpu")
    if (set(frame) != {"hidden", "local", "weight_sha256"}
            or frame["hidden"].shape != (ROWS, WIDTH) or frame["local"].shape != (ROWS, VOCAB)
            or any(frame[key].dtype != torch.bfloat16 for key in ("hidden", "local"))):
        raise ValueError("unexpected successor vocabulary evidence shape or output precision")
    for field in ("hidden", "local"):
        site = f"lm-head.{field}"
        receipt = read(p, f"successor-tail-{site}-rank-{rank}.json")
        if receipt != {"rank": rank, "step": step, "site": site,
                       "sha256": [digest(row) for row in frame[field]]}:
            raise ValueError("captured head operand does not match the frozen trace")
    return frame


def assess(solo, mixed, model, plan):
    torch.set_num_threads(2)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    result, references = {"ranks": {}}, []
    with safe_open(model / index["lm_head.weight"], framework="pt", device="cpu") as shard:
        full = shard.get_slice("lm_head.weight")
        if full.get_shape() != [2 * VOCAB, WIDTH]:
            raise ValueError("unexpected checkpoint vocabulary layout")
        for rank in (0, 1):
            a, b = operands(solo, rank, 5), operands(mixed, rank, 8)
            if digest(a["hidden"]) != digest(b["hidden"]):
                raise ValueError("LM-head inputs differ between placements")
            reference = torch.empty((ROWS, VOCAB), dtype=torch.bfloat16)
            weight_digest = sha256()
            fallback = 0
            for start in range(0, VOCAB, 512):
                stop = min(start + 512, VOCAB)
                tile = full[rank * VOCAB + start:rank * VOCAB + stop].contiguous()
                if tile.dtype != torch.bfloat16:
                    raise ValueError("expected BF16 LM-head checkpoint")
                weight_digest.update(tile.view(torch.uint8).numpy())
                exact, proof = certify_fp64_bf16_projection(a["hidden"], tile)
                if proof["failed_coordinates"]:
                    raise ValueError("independent LM-head rounding could not certify every coordinate")
                reference[:, start:stop].copy_(exact)
                fallback += proof["exact_rational_checks"]
            if weight_digest.hexdigest() != a["weight_sha256"] or a["weight_sha256"] != b["weight_sha256"]:
                raise ValueError("loaded vocabulary shards differ from checkpoint")
            words = [tensor.view(torch.int16) for tensor in (a["local"], b["local"], reference)]
            counts = lambda left, right: (left != right).count_nonzero(dim=1).tolist()
            result["ranks"][rank] = {
                "weight_sha256": weight_digest.hexdigest(), "input_sha256": digest(a["hidden"]),
                "solo_stock_sha256": digest(a["local"]), "mixed_stock_sha256": digest(b["local"]),
                "reference_sha256": digest(reference), "certified_words": ROWS * VOCAB,
                "exact_rational_checks": fallback,
                "stock_solo_vs_mixed": counts(words[0], words[1]),
                "exact_vs_solo_stock": counts(words[2], words[0]),
                "exact_vs_mixed_stock": counts(words[2], words[1]),
            }
            references.append(reference)
    plan.mkdir(mode=0o700)
    for rank, exact in enumerate(references):
        fd = os.open(plan / f"rank-{rank}.raw", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(exact.view(torch.uint8).numpy().tobytes())
    fd = os.open(plan / "receipt.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.checkpoint, args.plan), indent=2))
