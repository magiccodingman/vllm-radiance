"""Reuse installed native convolution replay and compare both paths on each authentic operand."""

import argparse, json
from pathlib import Path
import torch
from assess_qwen38_family_conv import load, qualify
from replay_qwen38_conv_native import replay


def run(target, verifier, rank, layer4_contract=None):
    layers = (1, 2)
    if layer4_contract is not None:
        from assess_qwen38_later_conv import compare

        compare(target, verifier, layer4_contract)
        layers = (4, 5)
    else:
        for root, role in ((target, "control"), (verifier, "mtp")):
            qualify(root, role)
    torch.cuda.set_device(rank)
    result = []
    for layer in layers:
        a, q = load(target, "control", layer, rank)
        b, v = load(verifier, "mtp", layer, rank)
        left, right = torch.cat(q), torch.cat(v)
        if not torch.equal(replay(a, q, "control"), left) or not torch.equal(
            replay(b, v, "mtp"), right
        ):
            raise ValueError("native replay missed captured output")
        same = all(torch.equal(a[k], b[k]) for k in ("current", "history", "weight"))
        # Retain the observed native layout for each call, substituting only operand values.
        for origin, x, parts in (("target", a, q), ("verifier", b, v)):
            operands = {k: x[k] for k in ("current", "history", "weight", "bias")}
            serial = replay(dict(a, **operands), parts, "control")
            batched = replay(dict(b, **operands), parts, "mtp")
            narrow = replay(dict(a, **operands), parts, "control", single_row_r4d=True)
            result.append(
                {
                    "layer": layer,
                    "rank": rank,
                    "operand_source": origin,
                    "native_cross_role_inputs_equal": same,
                    "stock_vs_verifier_differing_words": int(
                        (serial.view(torch.int16) != batched.view(torch.int16)).sum()
                    ),
                    "single_row_r4d_vs_verifier_differing_words": int(
                        (narrow.view(torch.int16) != batched.view(torch.int16)).sum()
                    ),
                }
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("mtp", type=Path)
    p.add_argument("rank", choices=(0, 1), type=int)
    p.add_argument("--layer4-contract", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.control, a.mtp, a.rank, a.layer4_contract), indent=2))
