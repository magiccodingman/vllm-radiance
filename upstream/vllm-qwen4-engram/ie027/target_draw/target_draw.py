"""Experimental width-three verification with the target sampler's own draws."""
import torch


def pack(draws, proposed, offsets):
    # A row predicts the next input. Emit through the first mismatch,
    # or all proposals and the final bonus if every proposal matched.
    draws = draws.reshape(-1)
    proposed = proposed.reshape(-1)
    if not draws.numel() or draws.shape != proposed.shape or offsets.ndim != 1:
        raise ValueError("invalid verification layout")
    col = torch.arange(4, device=draws.device)
    starts = offsets[:-1, None]
    lengths = offsets[1:, None] - starts
    indices = (starts + col).clamp_max(draws.numel() - 1)
    tokens = draws[indices]
    matches = (col[:3] + 1 < lengths) & (tokens[:, :3] == proposed[indices[:, 1:]])
    a, b, c = matches.unbind(1)
    count = 1 + a.int() + (a & b).int() + (a & b & c).int()
    return tokens.masked_fill(col >= count[:, None], -1).long(), count
