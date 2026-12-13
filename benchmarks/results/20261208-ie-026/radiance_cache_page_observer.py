"""Capture rank-local prefix page fingerprints for one eager synthetic fixture."""

from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import re

_REQUEST = re.compile(r"cmpl-ie026-cache-(stock|cert)-(primer|resume)-0(?:-[0-9a-f]{8})?")
_CERT_PRIMER = re.compile(r"cmpl-ie026-mhm-cert-1401-0(?:-[0-9a-f]{8})?")
_BLOCK = 2176
_BYTE_LIMIT = 16 * 1024 * 1024
_LAYERS = {2, 4, 24, 38}
_LAYER = re.compile(r"\.layers\.(\d+)\.")


def arm_for_batch(batch, phase):
    if len(batch.req_ids) != 1 or not batch.has_prefill:
        return None
    req = batch.req_ids[0]
    match = _REQUEST.fullmatch(req)
    if _CERT_PRIMER.fullmatch(req):
        arm, role = "cert", "primer"
    elif match:
        arm, role = match.groups()
    else:
        return None
    computed = int(batch.num_computed_prefill_tokens_np[0])
    scheduled = int(batch.num_scheduled_tokens[0])
    if (role, phase, computed, scheduled) not in {
        ("primer", "after", 0, _BLOCK + 1), ("resume", "before", _BLOCK, 1),
    }:
        return None
    return req, arm, role


def observe(runner, batch, block_tables, metadata, scheduler_output, phase):
    root = os.getenv("RADIANCE_CACHE_PAGE_OBSERVER_DIR")
    if not root or not (Path(root) / "enabled").is_file():
        return
    owner = arm_for_batch(batch, phase)
    if owner is None:
        return

    import torch
    import torch.distributed as dist

    req, arm, role = owner
    selected = {}
    copied_bytes = 0
    for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        for name in group.layer_names:
            match = _LAYER.search(name)
            if match is None or int(match[1]) not in _LAYERS or name not in metadata:
                continue
            number = int(match[1])
            layer = runner.compilation_config.static_forward_context[name]
            pages = layer.kv_cache
            if not isinstance(pages, (list, tuple)) or len(pages) != 2:
                continue
            table = block_tables[group_id]
            if role == "primer":
                boundary, block = scheduler_output.mamba_prefill_checkpoints[group_id][req]
                if boundary != _BLOCK:
                    raise ValueError("Unexpected recurrent checkpoint position")
                selector = "scheduled_mamba_checkpoint"
            else:
                batch_slot = int(batch.idx_mapping_np[0])
                column = int(runner.model_state._mamba_src_col_gpu[batch_slot].item())
                if not 0 <= column < table.shape[1]:
                    raise ValueError("Prefix restore source column is outside the live table")
                block = int(table[0, column].item())
                selector = "mamba_precopy_source"
            if block <= 0 or any(block >= tensor.shape[0] for tensor in pages):
                raise ValueError("Prefix state page is outside the observed pool")
            copied_bytes += sum(tensor[block].numel() * tensor.element_size() for tensor in pages)
            if copied_bytes > _BYTE_LIMIT:
                raise ValueError("Prefix observation exceeds bounded capture size")
            fingerprints = {}
            for kind, tensor in zip(("convolution", "recurrent"), pages, strict=True):
                view = tensor[block].detach().contiguous()
                raw = view.view(torch.uint8).cpu().numpy()
                fingerprints[kind] = dict(shape=list(view.shape), dtype=str(view.dtype),
                                          sha256=hashlib.sha256(raw).hexdigest())
            if number in selected:
                raise ValueError("Duplicate recurrent prefix layer")
            selected[number] = dict(group=group_id, layer=name, block=block,
                                    selector=selector, tensors=fingerprints)
    if selected.keys() != _LAYERS:
        raise ValueError("Recurrent prefix observation is missing planned layers")
    rank = dist.get_rank()
    with (Path(root) / f"{arm}-{role}-rank{rank}.json").open("x") as out:
        json.dump(dict(request=req, rank=rank, phase=phase, prefix_tokens=_BLOCK,
                       pages=[selected[number] for number in sorted(selected)]), out, sort_keys=True)
        out.write("\n")


_ATTENTION_SCOPE = ContextVar("cache_attention_probe", default=None)
_ATTENTION_ROWS = (0, 1, 107, 875, 1423, 2174, 2175, 2176)


def mark_attention_scope(batch, phase):
    _ATTENTION_SCOPE.set(None)
    root = os.getenv("RADIANCE_CACHE_PAGE_OBSERVER_DIR")
    if phase == "before" and root and (Path(root) / "attention-enabled").is_file():
        owner = arm_for_batch(batch, "after")
        if owner is not None and owner[2] == "primer":
            _ATTENTION_SCOPE.set((Path(root), owner))


def attention_tap(name, site, value):
    scope = _ATTENTION_SCOPE.get()
    if scope is None or ".layers.3." not in name:
        return
    if value.ndim < 2 or value.shape[0] != _BLOCK + 1:
        raise ValueError(f"Unexpected layer-3 attention witness shape at {site}")
    import torch
    import torch.distributed as dist

    root, (request, arm, _) = scope
    rank = dist.get_rank()
    rows = value.detach()[list(_ATTENTION_ROWS)].contiguous()
    if rows.numel() * rows.element_size() > _BYTE_LIMIT:
        raise ValueError("Attention observation exceeds its byte bound")
    raw = rows.view(torch.uint8).cpu().numpy()
    with (root / f"attention-{arm}-{site}-rank{rank}.json").open("x") as out:
        json.dump(dict(request=request, rank=rank, site=site, shape=list(value.shape),
                       dtype=str(value.dtype), rows={pos: hashlib.sha256(row).hexdigest()
                                                     for pos, row in zip(_ATTENTION_ROWS, raw, strict=True)}), out)
        out.write("\n")
