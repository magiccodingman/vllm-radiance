"""Qualify captured QSA rank-local projection products with FP64 accumulation."""

import argparse
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError
from .operator_witness import load_replay_operands
from .linear_policy_evidence import fp64_bf16_reference


def compare(target, verifier):
    import torch

    left, serial, _ = load_replay_operands(target)
    right, batched, _ = load_replay_operands(verifier)
    names = {"input", "weight", "stock_rank", "single_rank"}
    for frame, operands in ((left, serial), (right, batched)):
        if (frame["logical"]["boundary"] != "qsa-o-proj-before-tp-reduction"
                or set(operands) != names
                or any(frame["components"][name]["dtype"] != "bf16" for name in names)):
            raise DiagnosticError("expected a QSA BF16 rank-local projection witness")
    if (any(left[key] != right[key] for key in ("contract", "adapter", "input_digest", "consumed"))
            or left["logical"]["rank"] != right["logical"]["rank"]):
        raise DiagnosticError("rank-local witnesses disagree on logical input or operator identity")

    def as_tensor(operands, name):
        return torch.from_numpy(operands[name].copy()).view(torch.bfloat16)

    for name in ("input", "weight"):
        if (serial[name].shape != batched[name].shape
                or serial[name].tobytes() != batched[name].tobytes()):
            raise DiagnosticError(f"native arms differ in captured {name}")
    weight, row = (as_tensor(serial, name) for name in ("weight", "input"))
    if weight.ndim != 2 or row.shape != (weight.shape[1],):
        raise DiagnosticError("invalid projection operands")
    reference = fp64_bf16_reference(row, weight)

    def differences(a, b):
        if a.shape != b.shape:
            raise DiagnosticError("projection products have different shapes")
        return int(torch.count_nonzero(a != b))

    products = {}
    for name in ("stock_rank", "single_rank"):
        a, b = (as_tensor(operands, name) for operands in (serial, batched))
        products[name] = {
            "between_arms": differences(a, b),
            "target_vs_fp64": differences(a, reference),
            "verifier_vs_fp64": differences(b, reference),
        }
    return {
        "rank": left["logical"]["rank"], "position": left["consumed"],
        "frames": [left["sha256"], right["sha256"]], "products": products,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("verifier", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.target, args.verifier), indent=2))


if __name__ == "__main__":
    main()
