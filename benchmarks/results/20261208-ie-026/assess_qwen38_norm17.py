"""Localize the layer-14 input normalization difference on the committed row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from assess_qwen38_committed_attention import json_lines, require
from assess_qwen38_gate17 import grade as grade_gate, load_lane


def word_differences(left, right):
    return (left.view(torch.int16) != right.view(torch.int16)).nonzero().flatten().tolist()


def fingerprint(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def norm_capture(campaign, role, rank):
    root = campaign.with_name(f"{campaign.name}-{role}")
    folder = root / f"capture/{role}"
    path = folder / f"norm17-l14-rank{rank}.pt"
    stat = path.stat()
    require(0 < stat.st_size <= 262144 + 65536 and stat.st_mode & 0o077 == 0,
            "RMSNorm capture size or permissions")
    record = torch.load(path, map_location="cpu", weights_only=True)
    gate = load_lane(campaign, role, rank)
    require((record["rank"], record["role"], record["packet"])
            == (rank, role, gate["packet"]), "norm position differs from gate")
    data = {k: v if k == "weight" else v[0] for k, v in record["operands"].items()}
    require(not word_differences(data["normalized"], gate["input"][0]),
            "norm output differs from the gate input")
    if role == "control":
        rejection = json.loads((folder / f"rejected-band-rank{rank}.json").read_bytes())
        expected = [stream[0] for stream in rejection["completed_layers"]["13"]]
    else:
        frame, = (row for row in json_lines(folder / f"rollover-rank{rank}.jsonl")
                  if row["packet"] == [17, 18, 19, 20])
        expected = [stream[0] for stream in frame["layers"]["13"]]
    require(
        [fingerprint(data[key]) for key in ("hidden", "residual")] == expected,
        f"{role} rank {rank}: captured operands do not bind to the retained layer-13 output",
    )
    return data, record["eps"]


def grade(campaign):
    gate = grade_gate(campaign)
    result = []
    for rank in (0, 1):
        (serial, eps), (verifier, peer_eps) = (
            norm_capture(campaign, role, rank) for role in ("control", "mtp")
        )
        require(eps == peer_eps and 0 < eps < 1, "normalization epsilon changed")
        deltas = {
            k: word_differences(serial[k], verifier[k])
            for k in ("hidden", "residual", "weight", "added", "normalized")
        }
        require(
            deltas["normalized"] == gate[rank]["input_differing_indices"],
            "gate and norm discrepancy disagree",
        )
        effective = serial["hidden"].double() + serial["residual"].double()
        rounded = effective.to(torch.bfloat16).double()
        refs = {}
        for name, summed in (("unrounded_sum", effective), ("bf16_rounded_sum", rounded)):
            value = (summed * (summed.square().mean() + eps).rsqrt()
                     * (1.0 + serial["weight"].double())).to(torch.bfloat16)
            refs[name] = {role: len(word_differences(data["normalized"], value))
                          for role, data in (("serial", serial), ("verifier", verifier))}
        result.append(dict(rank=rank, differences=deltas, fp64_reference_differing_words=refs))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    print(json.dumps(grade(parser.parse_args().campaign), indent=2))
