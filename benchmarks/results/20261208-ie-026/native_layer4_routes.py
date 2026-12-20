"""Observe expert-major AITER route data in token/slot order without reselecting."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


SCOPE = ContextVar("ie026_layer4_route_scope", default=None)
MARKER = "qsa-layer4-native-routes-enabled"
STOCK = {
    2164: "8207e45d96aaae298630737885a353da5b9a8f021a3ffb88e273b068f2c0e921",
    2292: "cef1da911a6c2d8de87a2b78f8ed88a2cd4e5c46a85f64304363d17de8e8f4f1",
}
EXACT = "6ea11ef0ac1502f792d04889b82240e8466eb5d3d47e438f5dac3e4759816dbc"
COORDS = ((158,125),(346,33),(643,94),(654,163),(842,165),(1050,55),(1054,0),
          (1441,168),(1594,228),(1603,197),(1834,15),(1860,15),(2036,82),(2038,105),(2143,2))


def digest(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def token_slot_weights(ids, sorted_weights, gather, scatter, hist):
    """Invert the consumed gate layout and validate it against the native expert histogram."""
    rows, k = ids.shape
    size = rows * k
    if (k != 8 or ids.dtype != np.int16 or sorted_weights.dtype != np.uint16
            or sorted_weights.shape != (size,) or gather.shape != (size,) or scatter.shape != (size,)
            or gather.dtype != np.uint16 or scatter.dtype != np.uint16 or hist.dtype != np.int32
            or hist.shape != (256,) or size >= 65536 or (hist < 0).any() or int(hist.sum()) != size):
        raise ValueError("unexpected AITER native routing ABI")
    if (ids.min() < 0 or ids.max() >= 256 or np.any(np.diff(np.sort(ids, axis=1)) == 0)
            or gather.max() >= size or scatter.max() >= size
            or not np.array_equal(gather[scatter], np.arange(size))
            or not np.array_equal(ids.reshape(-1)[gather], np.repeat(np.arange(256), hist))):
        raise ValueError("gather/scatter inversion or expert ownership mismatch")
    if (np.any(sorted_weights & 0x8000) or np.any(sorted_weights > 0x3f80)):
        raise ValueError("invalid positive BF16 post-softmax weights")
    return sorted_weights[scatter].reshape(rows, k)


def audit_route(logits, routing_data, gather, scatter, start, *, expected=STOCK):
    import torch

    rows = len(logits)
    if (rows not in STOCK or start != rows - 2164 or logits.shape != (rows,256)
            or logits.dtype != torch.bfloat16 or routing_data.topk_ids.shape != (rows,8)
            or routing_data.gate_scal.dtype != torch.bfloat16
            or (routing_data.n_expts_tot, routing_data.n_expts_act) != (256,8)):
        raise ValueError("native router input or output ABI changed")
    def host(t):
        return t.detach().contiguous().cpu().numpy()
    words = host(logits.view(torch.uint16))
    if digest(words[start:]) != expected[rows]:
        raise ValueError("focal logits do not match the archived geometry")
    ids = host(routing_data.topk_ids)
    weights = token_slot_weights(ids, host(routing_data.gate_scal.view(torch.uint16)),
                                 host(gather), host(scatter), host(routing_data.expt_hist))
    focal_ids, focal_weights = ids[start:], weights[start:]
    return {"rows":rows, "focal_start":start, "logits_sha256":digest(words[start:]),
            "focal_ids_sha256":digest(focal_ids), "focal_weights_sha256":digest(focal_weights),
            "peer_ids_sha256":digest(ids[:start]), "peer_weights_sha256":digest(weights[:start]),
            "peer_logits_sha256":digest(words[:start]), "id_dtype":str(ids.dtype),
            "weight_dtype":"bfloat16", "sorted_weight_order":"expert-major",
            "witnesses":[{"row":r, "column":c, "logit_word":int(words[start+r,c]),
                          "native_ids":focal_ids[r].tolist(), "native_weight_words":focal_weights[r].tolist()}
                         for r,c in COORDS]}


@contextmanager
def route_scope(layer, positions):
    state = None
    root = os.environ.get("RADIANCE_GROUPED_OBSERVER_DIR")
    if layer == 4 and positions is not None and positions.shape[-1] in STOCK and root and (Path(root)/MARKER).is_file():
        import torch
        from ie026_qwen4_prefill_boundary import focal_prefill_start
        if torch.cuda.is_current_stream_capturing() or torch.distributed.get_world_size() != 2:
            raise ValueError("native route capture requires eager TP2")
        state = {"root":Path(root), "rank":torch.distributed.get_rank(), "seen":False,
                 "start":focal_prefill_start(positions, positions.shape[-1])}
    previous = SCOPE.set(state)
    try:
        yield
        if state is not None and not state["seen"]:
            raise ValueError("native W4A16 route missing at observed layer")
    finally:
        SCOPE.reset(previous)


def observe_native_route(logits, data, gather, scatter, *, topk, renormalize, expert_map,
                         score_mode, hash_table, on_input, scale, group_count, topk_group):
    state = SCOPE.get()
    if state is None:
        return
    if (topk != 8 or renormalize is not True or expert_map is not None or score_mode is not None
            or hash_table is not None or state["seen"] or scale != 1.0 or group_count not in (None,1)
            or topk_group is not None):
        raise ValueError("unexpected native Qwen4 expert route policy")
    record = audit_route(logits, data, gather, scatter, state["start"])
    record.update(rank=state["rank"], apply_router_weight_on_input=on_input)
    target = state["root"] / f"layer4-native-routes-rank-{state['rank']}.jsonl"
    if target.exists() and target.stat().st_size > 40000:
        raise ValueError("native route capture exceeds bounded witness panel")
    fd = os.open(target, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    with os.fdopen(fd,"a") as out:
        print(json.dumps(record),file=out)
    state["seen"] = True
