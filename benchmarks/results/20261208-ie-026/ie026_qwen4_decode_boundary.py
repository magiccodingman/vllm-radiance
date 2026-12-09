"""Graph-owned device snapshots with host readback outside replay."""
from hashlib import sha256
import json
import os
from pathlib import Path

from ie026_qwen4_prefill_logit_probe import REQUEST

ROOT = os.getenv("RADIANCE_IE026_DECODE_BOUNDARY")
LAYERS = (0, 1, 2, 3)
STAGES = ("entry", "attention-input", "attention-output", "mlp-output")
MLP_INTERVAL = ("mlp-hc-residual", "mlp-hc-injection", "mlp-input")


HC_INTERNAL = ("hc-combined", "hc-normalized", "hc-down", "hc-silu", "hc-up")


def stages(layer, internal=False):
    if layer != 0:
        return STAGES
    return (*STAGES[:-1], *MLP_INTERVAL[:2], *(HC_INTERNAL if internal else ()),
            *MLP_INTERVAL[2:], STAGES[-1])
BUFFERS = {}
MAX_PADDED_ROWS = 32
INTERNAL = os.getenv("RADIANCE_IE026_HC_INTERNAL") == "1"
RAW = os.getenv("RADIANCE_IE026_HC_RAW") == "1"
RAW_STAGES = ("hc-normalized", "hc-down")
WORD_CONTROL = None


def init_word_control(device):
    global WORD_CONTROL
    action = os.getenv("RADIANCE_IE026_HC_WORD")
    if action is None:
        return
    import torch
    from hc_word_control import WordControl

    if not ROOT or not INTERNAL or RAW or WORD_CONTROL is not None:
        raise ValueError("invalid HC word diagnostic configuration")
    WORD_CONTROL = WordControl("/private-hc-words", device, torch.distributed.get_rank(), action)


def apply_word_control(normalized, down):
    if WORD_CONTROL is not None:
        WORD_CONTROL.update(normalized, down)


def observe(layer, stage, value, positions, sequence_parallel):
    if not ROOT or layer not in LAYERS or not 1 <= positions.shape[-1] <= MAX_PADDED_ROWS:
        return
    if value.ndim != 2 or value.shape[0] != positions.shape[-1] or not value.is_floating_point():
        raise ValueError("unsupported Qwen4 decoder snapshot layout")
    if sequence_parallel:
        raise ValueError("Qwen4 observer needs an unsharded token axis")
    sample = value if RAW and stage in RAW_STAGES else value[0]
    if sample.numel() * sample.element_size() > 512 * 1024:
        raise ValueError("Qwen4 decoder snapshot exceeds its stage bound")
    if stage not in stages(layer, INTERNAL):
        return
    key = (layer, stage, tuple(value.shape))
    if key not in BUFFERS:
        if len(BUFFERS) >= 4 * sum(len(stages(layer, INTERNAL)) for layer in LAYERS):
            raise ValueError("Qwen4 decoder snapshot exceeds its buffer count")
        BUFFERS[key] = sample.new_empty(sample.shape)
    BUFFERS[key].copy_(sample)


def before_forward(batch, mode):
    if not ROOT:
        return None
    match = REQUEST.fullmatch(batch.req_ids[0]) if len(batch.req_ids) == 1 else None
    if match is None or match.groups() != ("stock", "201") or batch.num_tokens != 1:
        return None
    if not 1 <= batch.num_tokens_after_padding <= MAX_PADDED_ROWS:
        raise ValueError(f"unsupported Qwen4 decode padding: {batch.num_tokens_after_padding}")
    position = int(batch.positions[0])
    if position != 20:
        return None
    if len(batch.logits_indices) != 1 or int(batch.logits_indices[0]) != 0:
        raise ValueError("focal Qwen4 decode token does not own row zero")
    if WORD_CONTROL is not None:
        if mode != "PIECEWISE" or batch.num_tokens_after_padding != 20:
            raise ValueError("HC word diagnostic requires the frozen PIECEWISE M20 row")
        WORD_CONTROL.armed.fill_(True)
        WORD_CONTROL.applied.zero_()
    for value in BUFFERS.values():
        value.fill_(float("nan"))
    return mode, position, int(batch.input_ids[0]), batch.num_tokens_after_padding


def after_forward(witness):
    if witness is None:
        return
    import torch

    applied = None
    if WORD_CONTROL is not None:
        WORD_CONTROL.armed.zero_()
        applied = bool(WORD_CONTROL.applied.item())
        if not applied:
            raise ValueError("HC word diagnostic did not match the exact frozen operands")
    mode, position, consumed, padded = witness
    if torch.distributed.get_world_size() != 2:
        raise ValueError("Qwen4 decode snapshot requires TP2")
    records = []
    rank = torch.distributed.get_rank()
    for layer in LAYERS:
        for stage in stages(layer, INTERNAL):
            live = []
            for (owner, site, shape), value in BUFFERS.items():
                if (owner, site) != (layer, stage):
                    continue
                snapshot = value.detach().contiguous().cpu()
                if not snapshot.isnan().all():
                    live.append((shape, snapshot))
            if len(live) != 1 or not live[0][1].isfinite().all():
                raise ValueError(f"missing, stale or invalid Qwen4 snapshot: {layer}/{stage}")
            shape, snapshot = live[0]
            row = snapshot
            if RAW and stage in RAW_STAGES:
                path = Path(ROOT) / f"rank{rank}-{stage}.raw"
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as out:
                    out.write(snapshot.view(torch.uint8).numpy().tobytes())
                row = snapshot[0]
            if shape[0] != padded:
                raise ValueError(f"decode row extent does not match worker padding: {shape[0]} != {padded}")
            records.append(dict(layer=layer, stage=stage, shape=list(shape),
                                dtype=str(row.dtype),
                                row_sha256=sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest()))
    destination = Path(ROOT) / f"decode-rank{rank}.json"
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump(dict(rank=rank, mode=mode, position=position, consumed=consumed,
                       padded=padded, intervention_matched=applied, records=records), out)
