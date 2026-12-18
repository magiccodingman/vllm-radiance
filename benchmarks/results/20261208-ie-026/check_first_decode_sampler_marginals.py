"""Qualify the pinned ordinary and one-hot rejection samplers on equal logits."""

import hashlib
import importlib
import json
from pathlib import Path

import torch

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

SAMPLES = 32768
MAX_ABSOLUTE_ERROR = 0.018


def screen(device):
    request = torch.arange(SAMPLES, device=device, dtype=torch.int32)
    expanded = request.repeat_interleave(2)
    offsets = torch.arange(0, 2 * SAMPLES + 1, 2, device=device, dtype=torch.int32)
    seed = request.to(torch.int64) * 636413629 + 125
    wave_position = torch.full_like(request, 58, dtype=torch.int64)
    positions = wave_position.repeat_interleave(2) + torch.arange(2, device=device).repeat(SAMPLES)
    local_positions = torch.arange(2, device=device, dtype=torch.int32).repeat(SAMPLES)
    temperature = torch.full((SAMPLES,), 0.6, device=device, dtype=torch.float32)
    # Rejection and direct Gumbel both receive logits after temperature scaling.
    row = torch.tensor([0.0, -0.5, -1.25, -2.25], device=device) / 0.6
    probabilities = row.cpu().double().softmax(dim=0)
    target = row.repeat(SAMPLES, 1)
    packed = row.repeat(2 * SAMPLES, 1)

    def ordinary():
        return gumbel_sample(target, request, temperature, seed, wave_position,
                             apply_temperature=False, is_drafting=False)

    def frequencies(tokens):
        if tokens.numel() != SAMPLES or not bool(((tokens >= 0) & (tokens < len(row))).all()):
            raise ValueError("Sampler produced an invalid vocabulary index")
        p = torch.bincount(tokens.long().cpu(), minlength=len(row)).double() / SAMPLES
        error = float((p - probabilities).abs().max())
        if error > MAX_ABSOLUTE_ERROR:
            raise ValueError(f"Empirical distribution exceeded the declared bound: {error}")
        return dict(frequencies=p.tolist(), max_error=error)

    direct = ordinary()
    if not torch.equal(direct, ordinary()):
        raise ValueError("Ordinary sampling did not repeat with frozen seeds and positions")
    evidence = {"ordinary": frequencies(direct), "proposals": []}
    for proposal in (0, 2):
        draft = torch.zeros((SAMPLES, 2), dtype=torch.int64, device=device)
        draft[:, 1] = proposal

        def speculative():
            return rejection_sample(packed, None, draft.flatten(), offsets, positions, request,
                                    expanded, local_positions, temperature, seed, 1)

        tokens, counts = speculative()
        repeated, repeated_counts = speculative()
        if not torch.equal(counts, repeated_counts):
            raise ValueError("Speculative acceptance counts did not repeat")
        committed = torch.arange(tokens.shape[1], device=device)[None, :] < counts[:, None]
        if not torch.equal(tokens[committed], repeated[committed]):
            raise ValueError("Speculative committed tokens did not repeat with frozen seeds and positions")
        first = tokens[:, 0]
        if not bool((((counts == 2) & (first == proposal)) | ((counts == 1) & (first != proposal))).all()):
            raise ValueError("One-hot rejection did not respect the accept/residual partition")
        acceptance = float((counts == 2).float().mean())
        if abs(acceptance - float(probabilities[proposal])) > MAX_ABSOLUTE_ERROR:
            raise ValueError("Observed acceptance differs from target proposal probability")
        same_seed_differences = int(torch.count_nonzero(first != direct))
        if same_seed_differences == 0:
            raise ValueError("Equal-seed coupling control did not distinguish the two samplers")
        evidence["proposals"].append(dict(
            token=proposal, acceptance=acceptance,
            same_seed_first_token_differences=same_seed_differences,
            second_token_is_bonus_count=int((counts == 2).sum()),
            **frequencies(first),
        ))
    return dict(samples=SAMPLES, temperature=0.6, expected=probabilities.tolist(),
                max_absolute_error_bound=MAX_ABSOLUTE_ERROR, **evidence)


if __name__ == "__main__":
    sources = {}
    for name in ("sample.gumbel", "spec_decode.rejection_sampler_utils"):
        module = importlib.import_module(f"vllm.v1.worker.gpu.{name}")
        sources[name] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    with torch.inference_mode():
        result = screen(torch.device("cuda:0"))
    print(json.dumps(dict(source_sha256=sources, **result), indent=2))
