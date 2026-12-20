"""CPU-screen short FP32 partial sums followed by an FP64 reduction."""

import argparse
import json
from pathlib import Path

from tp1_projection_screen import checkpoint_projections


def assess(model):
    import torch

    torch.set_num_threads(1)
    results = []
    for name, inputs, weight in checkpoint_projections(model):
        if name == "shared_gate_up":
            continue
        reference = (inputs.double() @ weight.double().T).to(torch.bfloat16)
        x, w = inputs.float(), weight.float()
        cells = {}
        certificates = {}
        absolute_sum = inputs.double().abs() @ weight.double().abs().T
        norm_bound = inputs.double().norm(dim=1)[:, None] * weight.double().norm(dim=1)[None, :]
        for width in (16, 32, 64, 128, 256):
            partials = [a @ b.T for a, b in zip(x.split(width, 1), w.split(width, 1), strict=True)]
            estimate = torch.stack(partials).sum(dim=0, dtype=torch.float64)
            value = estimate.to(torch.bfloat16)
            # Conservative diagnostic model for finite, non-underflowing BF16
            # products and FP32 partials. FP64 endpoints are expanded outward.
            eps32, eps64 = 2.0**-24, 2.0**-53
            inner = inputs.shape[1]
            partial_budget = width * eps32 / (1 - width * eps32)
            final_budget = inner * eps64 / (1 - inner * eps64)
            def stable_rounding(bound):
                error = bound * (partial_budget + 4 * final_budget)
                low = torch.nextafter(estimate - error, torch.full_like(estimate, -torch.inf))
                high = torch.nextafter(estimate + error, torch.full_like(estimate, torch.inf))
                return low.to(torch.bfloat16).view(torch.int16) == high.to(torch.bfloat16).view(torch.int16)

            stable = stable_rounding(absolute_sum)
            separable = stable_rounding(norm_bound)
            if (separable & ~stable).any():
                raise ValueError("norm bound unexpectedly tighter than absolute products")
            different = value.view(torch.int16) != reference.view(torch.int16)
            certificates[width] = dict(
                total=value.numel(), rounded_interval_exact=int(stable.sum()),
                observed_incorrect_among_certified=int((different & stable).sum()),
                separable_interval_exact=int(separable.sum()),
                separable_incorrect_among_certified=int((different & separable).sum()),
            )
            cells[width] = int((value.view(torch.int16) != reference.view(torch.int16)).sum())
            repaired = value.clone()
            uncertain = (~stable).nonzero()
            for pairs in uncertain.split(32):
                rows, columns = pairs.T
                products = inputs[rows].double() * weight[columns].double()
                repaired[rows, columns] = products.sum(dim=1).to(torch.bfloat16)
            certificates[width]["recomputed_fp64"] = len(uncertain)
            certificates[width]["different_after_recompute"] = int(
                (repaired.view(torch.int16) != reference.view(torch.int16)).sum()
            )

        results.append(dict(operator=name, shape=list(weight.shape), differing=cells,
                            rounding_intervals=certificates))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(json.dumps(assess(parser.parse_args().model), indent=2))
