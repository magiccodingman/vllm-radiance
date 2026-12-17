"""Bounded eager prefill candidate awaiting independent post-run certification."""

import hashlib
import json
import os
from pathlib import Path

import torch


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def apply_window(root, layer, block, family, inputs, weight, output, metadata, producer, compute):
    root = Path(root)
    raw = (root / "prefill-window.manifest").read_bytes()
    if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != (root / "prefill-window.seal").read_text():
        raise ValueError("prefill projection window seal mismatch")
    settings = json.loads(raw)
    cell = settings["blocks"][str(block)]
    step, rank = producer["step"], layer.tp_rank
    expected = [0, 32] if step in (3, 21) else [0, 32, 66]
    if (step not in (3, 6, 12, 21) or rank not in (0, 1) or family != cell["family"]
            or producer["input_hmac"] != settings["focal_hmac"]
            or producer["slot"] != 0 or producer["query_starts"] != expected
            or metadata.prefill_query_start_loc.tolist() != expected
            or inputs.shape != (expected[-1], 2048) or output.shape != inputs.shape
            or weight.shape != (2048, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise ValueError("prefill window geometry or owner changed")
    focal = inputs[:32]
    input_sha = digest(focal)
    weight_sha = digest(weight)
    if weight_sha != cell["weight_sha256"][str(rank)]:
        raise ValueError("prefill window weight differs from independently authenticated checkpoint")
    first_name = root / f"prefill-window-block-{block}-rank-{rank}-step-003.json"
    if step != 3 and json.loads(first_name.read_text())["input_sha256"] != input_sha:
        raise ValueError(f"prefill window inherited different input at Block {block}, rank {rank}, step {step}")
    result, first, last, workspace, created, repaired = compute(weight, focal)
    if workspace > 16 * 1024**2 or not torch.isfinite(result).all().item():
        raise ValueError("prefill window projection rejected an output word or exceeded workspace")
    effective = output.clone()
    effective[:32].copy_(result)
    if not torch.equal(effective[32:].view(torch.int16), output[32:].view(torch.int16)):
        raise ValueError("prefill window projection changed a peer row")
    if step == 3:
        # Keep one 32x2048 BF16 input per attested layer, at most 4.125 MiB per rank.
        if len(settings["blocks"]) * 32 * 2048 * 2 > 33 * 32 * 2048 * 2:
            raise ValueError("prefill input capture exceeds its fixed byte budget")
        path = root / f"prefill-window-input-block-{block}-rank-{rank}.pt"
        with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            torch.save(focal.detach().cpu().contiguous(), stream)
    name = root / f"prefill-window-block-{block}-rank-{rank}-step-{step:03}.json"
    with name.open("x") as stream:
        json.dump(dict(block=block, rank=rank, step=step, family=family,
                       input_sha256=input_sha, weight_sha256=weight_sha,
                       stock_sha256=digest(output[:32]), candidate_sha256=digest(result),
                       peers_exact=True, workspace_bytes=workspace,
                       created_workspace=created, repaired=repaired, gpu_ms=first.elapsed_time(last)), stream)
    return effective
