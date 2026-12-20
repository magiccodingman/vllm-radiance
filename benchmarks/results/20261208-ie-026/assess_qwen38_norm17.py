"""Localize the layer-14 input normalization difference on the committed row."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from assess_qwen38_committed_attention import json_lines, require
from assess_qwen38_gate17 import grade as grade_gate, load_lane
from rmsnorm_reference import norm_word_distances


def word_differences(left, right):
    return (left.view(torch.int16) != right.view(torch.int16)).nonzero().flatten().tolist()


def fingerprint(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def norm_capture(campaign, role, rank, position=17, layer=14):
    root = campaign.with_name(f"{campaign.name}-{role}")
    folder = root / f"capture/{role}"
    path = folder / f"norm{position}-l{layer}-rank{rank}.pt"
    stat = path.stat()
    require(0 < stat.st_size <= 262144 + 65536 and stat.st_mode & 0o077 == 0,
            "RMSNorm capture size or permissions")
    record = torch.load(path, map_location="cpu", weights_only=True)
    gate = load_lane(campaign, role, rank, position, layer)
    focal = gate["packet"].index(position)
    require((record["rank"], record["role"], record["packet"])
            == (rank, role, gate["packet"]), "norm position differs from gate")
    data = {k: v if k == "weight" else v[focal] for k, v in record["operands"].items()}
    require(not word_differences(data["normalized"], gate["input"][focal]),
            "norm output differs from the gate input")
    if role == "control":
        rejection = json.loads((folder / f"rejected-band-rank{rank}.json").read_bytes())
        expected = [stream[0] for stream in rejection["completed_layers"][str(layer - 1)]]
    else:
        frame, = (row for row in json_lines(folder / f"rollover-rank{rank}.jsonl")
                  if row["packet"] == gate["packet"])
        observed = frame["indices"].index(focal)
        expected = [stream[observed] for stream in frame["layers"][str(layer - 1)]]
    require(
        [fingerprint(data[key]) for key in ("hidden", "residual")] == expected,
        f"{role} rank {rank}: captured operands do not bind to the retained predecessor output",
    )
    return data, record["eps"]


def grade(campaign, position=17, layer=14, control_reference=None, verifier_reference=None):
    gate = grade_gate(campaign, position, layer, control_reference, verifier_reference)
    result = []
    for rank in (0, 1):
        (serial, eps), (verifier, peer_eps) = (
            norm_capture(campaign, role, rank, position, layer) for role in ("control", "mtp")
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
        refs = {"unrounded_sum": {}, "bf16_rounded_sum": {}}
        direct = {}
        for role, data in (("serial", serial), ("verifier", verifier)):
            effective = data["hidden"].double() + data["residual"].double()
            rounded = effective.to(torch.bfloat16).double()
            for name, summed in (("unrounded_sum", effective), ("bf16_rounded_sum", rounded)):
                value = (summed * (summed.square().mean() + eps).rsqrt()
                         * (1.0 + data["weight"].double())).to(torch.bfloat16)
                mismatches = word_differences(data["normalized"], value)
                refs[name][role] = len(mismatches)
                if name == "unrounded_sum":
                    distances = norm_word_distances(
                        data["hidden"], data["residual"], data["weight"], eps,
                        {i: (data["normalized"][i], value[i]) for i in mismatches},
                    ) if mismatches else {}
                    direct[role] = [
                        dict(index=i, stock_distance=str(stock), tensor_cast_distance=str(cast))
                        for i, (stock, cast) in distances.items()
                    ]
        result.append(dict(rank=rank, differences=deltas, fp64_reference_differing_words=refs,
                           direct_unrounded_reference=direct))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--position", type=int, default=17)
    parser.add_argument("--layer", type=int, default=14)
    parser.add_argument("--control-reference")
    parser.add_argument("--verifier-reference")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
