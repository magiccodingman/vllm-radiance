"""Certify the first grouped QKV mismatch against the pinned checkpoint."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_first_decode_boundaries import read
from assess_grouped_first_decode import grade
from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qsa3_qkv import checkpoint_qkv, differing, digest


def certify(run, solo, mixed, decoder, block3, checkpoint, payload=None):
    replay = grade(run, solo, mixed, decoder)
    root = run / "observer/forced-mode"
    results = {}
    for rank in (0, 1):
        key = str(rank)
        weight = checkpoint_qkv(checkpoint, rank)
        weight_hash = digest(weight)
        frames = {}
        for placement, prefix in (("solo", "solo-"), ("grouped", "")):
            capture = replay["rank_results"][key]["captures"][placement]
            frozen = block3["rank_results"][key]["captures"][placement]
            if any(capture[site] != record for site, record in frozen.items()):
                raise ValueError(f"Rank {rank} {placement} changed a frozen Block 3 boundary")
            path = root / f"{prefix}first-decode-qkv-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(path, 64 * 1024)), weights_only=True)
            if (frame["input"].shape != (2048,) or frame["output"].shape != (4608,)
                    or frame["input"].dtype != torch.bfloat16 or frame["output"].dtype != torch.bfloat16
                    or digest(frame["input"]) != capture["layer3.attention_input"]["sha256"]
                    or digest(frame["output"]) != capture["qsa.raw-qkv"]["sha256"]
                    or frame["weight_sha256"] != weight_hash):
                raise ValueError(f"Rank {rank} {placement} QKV operand or checkpoint authentication failed")
            frames[placement] = frame
        a, b = frames["solo"], frames["grouped"]
        if differing(a["input"], b["input"]):
            raise ValueError(f"Rank {rank} did not reproduce identical QKV operands")
        oracle, proof = certify_tiled_fp64_bf16_projection(a["input"].unsqueeze(0), weight)
        oracle = oracle.squeeze(0)
        certified = sum(tile["fp64_interval_certified"] + tile["exact_rational_checks"] for tile in proof)
        if certified != oracle.numel():
            raise ValueError(f"Rank {rank} certificate did not cover its full output shard")
        if rank == 0 and payload is not None:
            fd = os.open(payload, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as out:
                out.write(oracle.contiguous().view(torch.uint8).numpy().tobytes())
        results[key] = dict(
            weight_sha256=weight_hash, input_sha256=digest(a["input"]),
            reference_sha256=digest(oracle), certified_words=certified,
            stock_sha256={placement: digest(frame["output"]) for placement, frame in frames.items()},
            stock_to_reference={placement: differing(frame["output"], oracle)
                                for placement, frame in frames.items()},
            stock_solo_to_grouped=differing(a["output"], b["output"]),
            stock_changes_by_section={
                section: differing(a["output"][start:end], b["output"][start:end])
                for section, start, end in (("q", 0, 4096), ("k", 4096, 4352), ("v", 4352, 4608))
            },
        )
    return dict(run=run.name, position=replay["position"], frozen_stock_exact=True,
                restored_stream=replay["restored_stream"], ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "solo", "mixed", "decoder", "block3", "checkpoint"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--payload", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(certify(args.run, read(args.solo), read(args.mixed), read(args.decoder),
                            read(args.block3), args.checkpoint, args.payload), indent=2))
