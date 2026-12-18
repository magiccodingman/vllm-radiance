"""Certify the first grouped QKV mismatch against the pinned checkpoint."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_first_decode_boundaries import read
from assess_grouped_first_decode import grade
from assess_grouped_first_qkv_intervention import assess as assess_intervention
from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qsa3_qkv import checkpoint_qkv, differing, digest
from replay_qkvz_family import checkpoint_weight


def certify(run, solo, mixed, decoder, block3, checkpoint, payload=None, *, causal=None, block4=None, qkv=None, payload_dir=None, frontier=None, gdn4=None):
    if block4 is None:
        replay = grade(run, solo, mixed, decoder)
        weight_reader = checkpoint_qkv
        kind, input_site, output_site = "qkv", "layer3.attention_input", "qsa.raw-qkv"
        sections = (("q", 0, 4096), ("k", 4096, 4352), ("v", 4352, 4608))
    else:
        if causal is None or qkv is None or payload is not None:
            raise ValueError("GDN certification requires frozen predecessor receipts")
        layer = 10 if frontier is not None else 4
        replay = assess_intervention(run, mixed, decoder, block3, qkv, previous=causal,
                                     gdn4=gdn4, frontier=frontier)

        def weight_reader(source, rank):
            return checkpoint_weight(source, rank, layer=layer)

        kind, input_site, output_site = "qkvz", "layer4.attention_input", "gdn4.qkvz_raw"
        if layer == 10:
            kind, input_site, output_site = "qkvz10", "successor.layer10.qkvz_input", "successor.layer10.qkvz_raw"
        sections = (("q", 0, 1024), ("k", 1024, 2048), ("v", 2048, 4096), ("z", 4096, 6144))
    root = run / "observer/forced-mode"
    results = {}
    for rank in (0, 1):
        key = str(rank)
        weight = weight_reader(checkpoint, rank)
        weight_hash = digest(weight)
        frames = {}
        for placement, prefix in (("solo", "solo-"), ("grouped", "")):
            if block4 is None:
                capture = replay["rank_results"][key]["captures"][placement]
                frozen = block3["rank_results"][key]["captures"][placement]
                if any(capture[site] != record for site, record in frozen.items()):
                    raise ValueError(f"Rank {rank} {placement} changed a frozen Block 3 boundary")
            else:
                frozen = block4["block4_boundaries"][placement][key]
                if frontier is not None:
                    frozen = frontier["block4_boundaries"][placement][key]
                if replay["block4_boundaries"][placement][key] != frozen:
                    raise ValueError(f"Rank {rank} {placement} changed a frozen Block 4 boundary")
                capture = replay[f"block{layer}_boundaries"][placement][key]
            path = root / f"{prefix}first-decode-{kind}-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(path, 64 * 1024)), weights_only=True)
            if (frame["input"].shape != (2048,) or frame["output"].shape != (weight.shape[0],)
                    or frame["input"].dtype != torch.bfloat16 or frame["output"].dtype != torch.bfloat16
                    or digest(frame["input"]) != capture[input_site]["sha256"]
                    or digest(frame["output"]) != capture[output_site]["sha256"]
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
        output = payload if rank == 0 and block4 is None else None
        if block4 is not None and payload_dir is not None:
            output = payload_dir / f"{kind}-rank-{rank}.bf16"
        if output is not None:
            fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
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
                for section, start, end in sections
            },
        )
        if block4 is not None:
            results[key]["reference_changed_indices"] = {
                arm: (frame["output"].view(torch.int16) != oracle.view(torch.int16)).nonzero().flatten().tolist()
                for arm, frame in frames.items()
            }
    return dict(run=run.name, position=replay["position"], frozen_stock_exact=True,
                restored_stream=replay["restored_stream"], ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "solo", "mixed", "decoder", "block3", "checkpoint"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--payload", type=Path)
    for arg in ("causal", "block4", "qkv", "frontier", "gdn4"):
        parser.add_argument(f"--{arg}", type=Path)
    parser.add_argument("--payload-dir", type=Path)
    args = parser.parse_args()
    receipts = {arg: read(getattr(args, arg)) for arg in ("causal", "block4", "qkv", "frontier", "gdn4") if getattr(args, arg)}
    torch.set_num_threads(2)
    print(json.dumps(certify(args.run, read(args.solo), read(args.mixed), read(args.decoder),
                            read(args.block3), args.checkpoint, args.payload, payload_dir=args.payload_dir, **receipts), indent=2))
