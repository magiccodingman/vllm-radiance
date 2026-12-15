"""Certify the captured rank-local vocabulary projection on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection
from replay_qkvz_family import differing, sha


def evaluate(archive, checkpoint):
    name = "lm_head.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    output = []
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as source:
        weight = source.get_slice(name)
        if weight.get_shape() != [248320, 2048]:
            raise ValueError("unexpected rank-local vocabulary layout")
        for rank in (0, 1):
            descriptor = json.loads((archive / f"lm-head-weight-rank-{rank}.json").read_text())
            frames = []
            for path in sorted(archive.glob(f"lm-head-rank-{rank}-step-*.pt")):
                if path.stat().st_size > 2 * 1024**2:
                    raise ValueError("head frame exceeds its bounded capture")
                frame = torch.load(path, weights_only=True, map_location="cpu")
                step = int(path.stem.rsplit("-", 1)[1])
                layer = json.loads((archive / f"target-layer-rank-{rank}-step-{step:03}.json").read_text())
                verifier = json.loads((archive / f"target-verifier-rank-{rank}-step-{step:03}.json").read_text())
                packet = json.loads((archive / f"packet-rank-{rank}-step-{step:03}.json").read_text())
                slot = layer["slot"]
                start, stop = packet["query_starts"][slot:slot + 2]
                if (layer["owner"] != verifier["owner"] or layer["owner"] != packet["owners"][slot]
                        or packet["positions"][start:stop] != [49, 50, 51, 52]
                        or sha(frame["hidden"]) != verifier["hashes"]["hidden"]
                        or not all([sha(row) for row in frame[kind]] == layer["sites"][f"lm-head.{kind}"]
                                   for kind in ("hidden", "local"))):
                    raise ValueError("captured tensors differ from the authenticated witness")
                if (frame["hidden"].shape != (4, 2048) or frame["local"].shape != (4, 124160)
                        or any(t.dtype != torch.bfloat16 for t in frame.values())):
                    raise ValueError("unexpected head evidence shape or precision")
                frames.append((step, packet["real_rows"], start, frame))
            if sorted((rows, start) for _, rows, start, _ in frames) != [(4, 0), (4, 0), (8, 0), (8, 4)]:
                raise ValueError("missing frozen solo/paired vocabulary projection coverage")
            solo = next(frame for _, rows, _, frame in frames if rows == 4)
            if any(sha(frame["hidden"]) != sha(solo["hidden"]) for _, _, _, frame in frames):
                raise ValueError("focal hidden bytes changed across placements")
            digest = hashlib.sha256()
            reference_digest = hashlib.sha256()
            counts = [0] * len(frames)
            exact_checks = 0
            for start in range(0, 124160, 512):
                end = min(start + 512, 124160)
                tile = weight[rank * 124160 + start:rank * 124160 + end, :].contiguous()
                if tile.dtype != torch.bfloat16:
                    raise ValueError("checkpoint head weight is not BF16")
                digest.update(tile.view(torch.uint8).numpy())
                reference, proof = certify_fp64_bf16_projection(solo["hidden"], tile)
                if proof["failed_coordinates"]:
                    raise ValueError("head reference FP64 rounding could not be certified")
                reference_digest.update(reference.contiguous().view(torch.uint8).numpy())
                exact_checks += proof["exact_rational_checks"]
                for index, (_, _, _, frame) in enumerate(frames):
                    counts[index] += differing(reference, frame["local"][:, start:end])
            if descriptor != {"dtype": "torch.bfloat16", "shape": [124160, 2048], "sha256": digest.hexdigest()}:
                raise ValueError("runtime head shard disagrees with the checkpoint")
            output.append({
                "rank": rank, "weight_sha256": digest.hexdigest(),
                "reference_sha256_tile_order": reference_digest.hexdigest(),
                "certified_words": 4 * 124160, "exact_rational_checks": exact_checks,
                "frames": [
                    {"step": step, "rows": rows, "focal_start": start,
                     "words_different_from_reference": count,
                     "stock_words_different_from_solo": differing(frame["local"], solo["local"])}
                    for (step, rows, start, frame), count in zip(frames, counts, strict=True)
                ],
            })
    return {"rank_shards": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(evaluate(args.archive, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
