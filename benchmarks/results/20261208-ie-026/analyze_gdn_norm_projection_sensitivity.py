"""Propagate the archived layer-13 norm delta through checkpoint projections on CPU."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha


FIXTURE_SHA256 = "37c18408f2ad53eb25e35f20742f80bdea4bb9f7eb8f6aa5253b40b7dc35ea04"


def fixture_panels(blob):
    if len(blob) > 1024**2 or sha256(blob).hexdigest() != FIXTURE_SHA256:
        raise ValueError("unexpected archived normalization fixture")
    fixture = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    solo_record, solo = fixture[4]
    mixed_record, mixed = fixture[8]
    start = mixed_record["slot"] * 4
    focal = slice(start, start + 4)
    if any(record["rank"] != 1 or record["activation"] != "sigmoid"
           for record in (solo_record, mixed_record)):
        raise ValueError("unexpected normalization fixture descriptor")
    if any(sha(solo[key]) != sha(mixed[key][focal]) for key in ("x", "z")):
        raise ValueError("archived focal operands differ")
    if sha(solo["weight"]) != sha(mixed["weight"]) or solo_record["epsilon"] != mixed_record["epsilon"]:
        raise ValueError("archived normalization parameters differ")
    x, z, norm_weight = (solo[key].double() for key in ("x", "z", "weight"))
    independent = (x * (x.square().mean(-1, keepdim=True) + solo_record["epsilon"]).rsqrt()
                   * norm_weight * z.sigmoid()).to(torch.bfloat16)
    if sha(independent) != sha(solo["stock"]):
        raise ValueError("archived solo result failed the independent norm reference")
    panels = [solo["stock"].flatten(1), mixed["stock"][focal].flatten(1)]
    changed = differing(*panels)
    if changed != 1:
        raise ValueError("expected the authenticated one-word norm difference")
    return panels, mixed["stock"].flatten(1), start


def projection_weight(checkpoint, layer, rank):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    key = f"model.language_model.layers.{layer}.linear_attn.out_proj.weight"
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as source:
        view = source.get_slice(key)
        if view.get_shape() != [2048, 4096]:
            raise ValueError("unexpected output projection shape")
        weight = view[:, rank*2048:(rank+1)*2048].contiguous()
    if weight.dtype != torch.bfloat16:
        raise ValueError("unexpected output projection precision")
    return weight


def evaluate(blob, checkpoint):
    panels, _, _ = fixture_panels(blob)
    responses = {}
    for layer in (0, 13, 30, 38):
        weight = projection_weight(checkpoint, layer, 1)
        values, proofs = certify_tiled_fp64_bf16_projection(torch.cat(panels), weight)
        solo_output, mixed_output = values.split(4)
        # A controlled sum with a fixed other-rank contribution. The archived
        # activation belongs to rank 1, so reuse on rank 0 is synthetic.
        other_weight = projection_weight(checkpoint, layer, 0)
        other, other_proofs = certify_tiled_fp64_bf16_projection(panels[0], other_weight)
        solo_sum = (other.float() + solo_output.float()).to(torch.bfloat16)
        mixed_sum = (other.float() + mixed_output.float()).to(torch.bfloat16)
        responses[layer] = {
            "rank": 1, "weight_sha256": sha(weight),
            "reference_words": sum(row["words"] for row in proofs),
            "differing_words_by_row": [differing(a, b) for a, b in zip(solo_output, mixed_output, strict=True)],
            "max_abs_delta": float((solo_output.double() - mixed_output.double()).abs().max()),
            "synthetic_other_rank": {
                "weight_sha256": sha(other_weight),
                "certified_words": sum(row["words"] for row in other_proofs),
                "reduced_differing_words_by_row": [
                    differing(a, b) for a, b in zip(solo_sum, mixed_sum, strict=True)
                ],
                "max_abs_delta": float((solo_sum.double() - mixed_sum.double()).abs().max()),
            },
        }
    return {"fixture_sha256": FIXTURE_SHA256, "checkpoint": checkpoint.name,
            "source_activation_layer": 13, "normalized_differing_words": differing(*panels),
            "hypothetical_rank_local_output_projection": responses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(evaluate(sys.stdin.buffer.read(1024**2 + 1), args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
