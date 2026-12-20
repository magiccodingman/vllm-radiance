"""Bounded eager prefill candidate awaiting independent post-run certification."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from weakref import ref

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
        if "retain_input_mismatch" not in settings:
            raise ValueError(f"prefill window inherited different input at Block {block}, rank {rank}, step {step}")
        name = root / f"prefill-window-block-{block}-rank-{rank}-step-{step:03}.json"
        with name.open("x") as stream:
            json.dump(dict(block=block, rank=rank, step=step, family=family, input_sha256=input_sha,
                           weight_sha256=weight_sha, peers_exact=True, skipped_input_mismatch=True), stream)
        return output
    result, first, last, workspace, created, repaired = compute(weight, focal)
    if workspace > 16 * 1024**2 or not torch.isfinite(result).all().item():
        raise ValueError("prefill window projection rejected an output word or exceeded workspace")
    effective = output.clone()
    effective[:32].copy_(result)
    if not torch.equal(effective[32:].view(torch.int16), output[32:].view(torch.int16)):
        raise ValueError("prefill window projection changed a peer row")
    if step == 3:
        # Keep one 32x2048 BF16 input per attested layer, at most 5 MiB per rank.
        if len(settings["blocks"]) * 32 * 2048 * 2 > 5 * 1024**2:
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


def apply_final_down(root, producer, rank, inputs, weight, stock):
    """Run the exact tiled candidate on the authenticated final mixer focal rows."""
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import Arithmetic, Descriptor

    raw = (root / "final-down.manifest").read_bytes()
    if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != (root / "final-down.seal").read_text():
        raise ValueError("final mixer reference seal mismatch")
    manifest = json.loads(raw)
    step = producer["step"]
    boundaries = [0, 32] if step in (3, 21) else [0, 32, 66]
    if (step not in (3, 6, 12, 21) or rank not in (0, 1) or producer["slot"] != 0
            or producer["graph_mode"] != "NONE" or producer["query_starts"] != boundaries
            or producer["input_hmac"] != manifest["focal_hmac"]
            or inputs.shape != (boundaries[-1], 8192) or stock.shape != (boundaries[-1], 256)
            or weight.shape != (256, 8192)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, stock))):
        raise ValueError("final mixer descriptor, placement or witness changed")
    cell = manifest["independent_arithmetic"][str(rank)]
    focal = inputs[:32]
    stock_sha = digest(stock[:32])
    if (digest(focal) != cell["normalized_sha256"] or digest(weight) != cell["weight_sha256"]
            or stock_sha != cell["differences"][str(step)]["stock_sha256"]):
        raise ValueError("final mixer live operands or frozen stock output changed")
    descriptor = Descriptor(Arithmetic.EXACT_TILED, 256, 8192)
    if descriptor.workspace_bytes(32) > 16 * 1024**2:
        raise ValueError("final mixer workspace exceeds bounded span")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    plan = PreparedProjection(descriptor, weight, 32)
    exact = plan.run(focal.contiguous())
    end.record()
    candidate_sha = digest(exact)
    if candidate_sha != cell["reference_sha256"]:
        raise ValueError("final mixer live candidate missed independent CPU reference")
    output = stock.clone()
    output[:32].copy_(exact)
    if not torch.equal(output[32:].view(torch.int16), stock[32:].view(torch.int16)):
        raise ValueError("final mixer replay modified a peer")
    receipt = dict(rank=rank, step=step, stock_sha256=stock_sha, candidate_sha256=candidate_sha,
                   peers_exact=True, workspace_bytes=descriptor.workspace_bytes(32),
                   setup_and_projection_gpu_ms=start.elapsed_time(end))
    with (root / f"final-down-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(receipt, stream)
    return output


_HEAD_WEIGHT_BRACKETS = {}
_HEAD_STEPS = (3, 6, 12, 21)


def hash_head_weight(weight):
    fingerprint = hashlib.sha256()
    for tile in weight.split(4096):
        fingerprint.update(tile.detach().cpu().contiguous().view(torch.uint8).numpy())
    return fingerprint.hexdigest()


def verify_head_weight(root, rank, step, weight, expected, *, bracket):
    if not bracket:
        if hash_head_weight(weight) != expected:
            raise ValueError("final head weight differs from the checkpoint reference")
        return True
    key = (root, rank)
    try:
        version = weight._version
    except RuntimeError:
        # Inference tensors have no version counter. A full closing hash
        # and all four independent output checks remain mandatory.
        version = None
    identity = (weight.data_ptr(), tuple(weight.stride()), str(weight.device), version, expected)
    if step == _HEAD_STEPS[0]:
        if key in _HEAD_WEIGHT_BRACKETS or hash_head_weight(weight) != expected:
            raise ValueError("final head bracket opening weight authentication failed")
        _HEAD_WEIGHT_BRACKETS[key] = (ref(weight), identity, step)
        return True
    prior = _HEAD_WEIGHT_BRACKETS.get(key)
    if (prior is None or prior[0]() is not weight or prior[1] != identity
            or step != _HEAD_STEPS[_HEAD_STEPS.index(prior[2]) + 1]):
        raise ValueError("final head bracket weight identity or placement changed")
    if step == _HEAD_STEPS[-1]:
        del _HEAD_WEIGHT_BRACKETS[key]
        if hash_head_weight(weight) != expected:
            raise ValueError("final head bracket closing weight authentication failed")
        return True
    _HEAD_WEIGHT_BRACKETS[key] = (prior[0], identity, step)
    return False


def apply_final_head(root, producer, rank, hidden, weight, stock):
    """Certify the single admitted focal head row before TP concatenation."""
    from successor_vocabulary_staged import project_focal

    entered = perf_counter()
    raw = (root / "final-head.manifest").read_bytes()
    if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != (root / "final-head.seal").read_text():
        raise ValueError("final head reference seal mismatch")
    settings = json.loads(raw)
    step = producer["step"]
    boundaries = [0, 32] if step in (3, 21) else [0, 32, 66]
    rows = len(boundaries) - 1
    if (step not in (3, 6, 12, 21) or rank not in (0, 1) or producer["slot"] != 0
            or producer["graph_mode"] != "NONE" or producer["query_starts"] != boundaries
            or producer["input_hmac"] != settings["focal_hmac"]
            or hidden.shape != (rows, 2048) or stock.shape != (rows, 124160)
            or weight.shape != (124160, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != hidden.device for t in (hidden, weight, stock))):
        raise ValueError("final head descriptor, placement or witness changed")
    cell = settings["ranks"][str(rank)]
    hash_begin = perf_counter()
    hashed = verify_head_weight(root, rank, step, weight, cell["checkpoint_weight_sha256"],
                                bracket=settings.get("bracket_weight_guard", False))
    hash_end = perf_counter()
    stock_sha = digest(stock[:1])
    if (digest(hidden[:1]) != settings["hidden_sha256"]
            or stock_sha != cell["differences"][str(step)]["stock_sha256"]):
        raise ValueError("final head operands or frozen stock output changed")
    projection_begin = perf_counter()
    exact, timing = project_focal(hidden[:1], weight)
    projection_end = perf_counter()
    candidate_sha = digest(exact)
    if candidate_sha != cell["reference_sha256"]:
        raise ValueError("final head candidate missed independent CPU reference")
    output = stock.clone()
    output[:1].copy_(exact)
    if not torch.equal(output[1:].view(torch.int16), stock[1:].view(torch.int16)):
        raise ValueError("final head replay modified a peer")
    receipt = dict(rank=rank, step=step, stock_sha256=stock_sha, candidate_sha256=candidate_sha,
                   peers_exact=True, weight_hash_performed=hashed, **timing,
                   input_guard_wall_ms=(projection_begin - entered - (hash_end - hash_begin)) * 1000,
                   weight_hash_wall_ms=(hash_end - hash_begin) * 1000,
                   projection_wall_ms=(projection_end - projection_begin) * 1000,
                   output_check_wall_ms=(perf_counter() - projection_end) * 1000)
    with (root / f"final-head-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
        json.dump(receipt, stream)
    return output
