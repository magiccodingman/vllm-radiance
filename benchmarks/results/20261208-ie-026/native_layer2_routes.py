"""Observe both rank-local native top-eight decisions for each complete packed frame."""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from dense_layer2_moe_capture import ROWS
from native_layer4_routes import digest, token_slot_weights

SCOPE=ContextVar("layer2_route_capture",default=None)
MARKER="dense-layer2-native-routes-enabled"
_waves = {2: 0, 5: 0, 6: 0}
MARKERS = {2: MARKER, 5: "layer5-native-routes-enabled", 6: "layer6-native-routes-enabled"}


@contextmanager
def route_scope(layer,positions):
    folder=os.environ.get("RADIANCE_GROUPED_OBSERVER_DIR")
    state=None
    if (layer in MARKERS and folder and positions is not None and positions.shape[-1] in ROWS
            and (Path(folder) / MARKERS[layer]).is_file()):
        import torch
        from ie026_qwen4_prefill_boundary import focal_prefill_start
        rows=positions.shape[-1]
        rank=torch.distributed.get_rank()
        wave = _waves[layer]
        if (wave>=6 or rows!=ROWS[wave] or rank not in (0,1) or torch.distributed.get_world_size()!=2
                or torch.cuda.is_current_stream_capturing() or focal_prefill_start(positions,rows)!=rows-2164):
            raise ValueError("native routing observation requires exact six-wave TP2 placement")
        state=dict(root=Path(folder),wave=wave,rows=rows,rank=rank,layer=layer,seen=False)
    token=SCOPE.set(state)
    try:
        yield
        if state is not None:
            if not state["seen"]:
                raise ValueError("expected native monolithic W4A16 route missing")
            _waves[layer] += 1
    finally:
        SCOPE.reset(token)


def observed(root,rows,rank,wave,word_hash,ids,weights,on_input):
    if (type(rank) is not int or rank not in (0,1) or type(wave) is not int
            or wave not in range(len(ROWS)) or rows!=ROWS[wave] or on_input is not False
            or ids.shape!=(rows,8) or weights.shape!=(rows,8)
            or str(ids.dtype)!="int16" or str(weights.dtype)!="uint16"):
        raise ValueError("invalid route placement, weights or token-slot layout")
    cert=root/"layer2-route-projection-certificate.json"
    checksum=os.environ.get("RADIANCE_LAYER2_ROUTE_CERT_SHA256","")
    if not re.fullmatch("[0-9a-f]{64}",checksum) or cert.is_symlink() or cert.stat().st_size>65536:
        raise ValueError("unsealed native route projection certificate")
    raw=cert.read_bytes()
    if sha256(raw).hexdigest()!=checksum:
        raise ValueError("native route projection certificate differs")
    plan=json.loads(raw)["sites"]["router"][str(rank)]
    if word_hash!=plan["packed"][wave][1] or plan["site"]!="router" or plan["rank"]!=rank:
        raise ValueError("packed native router logits differ from authenticated projection")
    write_receipt(root, 2, rows, rank, wave, word_hash, ids, weights, on_input)


def observe_late_layer(root, rows, rank, wave, logits, ids, weights, on_input, *, layer=5):
    if (rank not in (0, 1) or wave not in range(len(ROWS)) or rows != ROWS[wave]
            or logits.shape != (rows, 256) or str(logits.dtype) != "uint16"):
        raise ValueError("invalid layer-five native routing frame")
    path = root / f"layer{layer}-native-router-history.json"
    expected = os.environ.get(f"RADIANCE_LAYER{layer}_ROUTE_SHA256", "")
    if not re.fullmatch("[0-9a-f]{64}", expected) or path.is_symlink() or path.stat().st_size > 128 * 1024:
        raise ValueError("unsealed layer-five native router history")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("layer-five native router history identity changed")
    row = json.loads(raw)["ranks"][rank][wave]
    focal = logits[rows - 2164:]
    blocks = [{"start": start, "stop": min(start + 64, 2164),
               "sha256": digest(focal[start:start + 64])} for start in range(0, 2164, 64)]
    if row != {"rank": rank, "wave": wave, "rows": rows, "history": blocks} or on_input is not False:
        raise ValueError("consumed layer-five router logits differ from frozen capture")
    write_receipt(root, layer, rows, rank, wave, digest(logits), ids, weights, on_input,
                  focal_logits_sha256=digest(focal), router_history_sha256=expected)


def write_receipt(root, layer, rows, rank, wave, word_hash, ids, weights, on_input, **extra):
    stem = f"native-layer{layer}-route-rank{rank}-wave{wave}"
    rec = dict(rank=rank, wave=wave, rows=rows, packed_logits=word_hash, weight_on_input=on_input,
               token_slots=8, peer_rows=rows-2164, **extra)
    for key,data in (("ids",ids),("weights",weights)):
        name=f"{stem}-{key}.raw"
        with os.fdopen(os.open(root/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb") as stream:
            stream.write(data.tobytes(order="C"))
        rec[key]=dict(file=name,sha256=digest(data),focal=digest(data[-2164:]),peer=digest(data[:-2164]))
    with os.fdopen(os.open(root/(stem+".json"),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w") as stream:
        json.dump(rec,stream)


def weight_substitution(plan, ids, weights, scatter, *, layer=5):
    """Return expert-major indices and words for the sealed mixed focal rows."""
    import numpy as np

    witness_rows, word_count = {5: ({470, 1157, 1610}, 23), 6: ({2046}, 2)}[layer]
    if (ids.shape != (2292, 8) or weights.shape != ids.shape
            or ids.dtype != np.int16 or weights.dtype != np.uint16
            or scatter.shape != (ids.size,) or scatter.dtype != np.uint16
            or (plan["rows"], plan["start"]) != (2292, 128)
            or digest(ids) != plan["ids_sha256"]
            or digest(weights) != plan["stock_weights_sha256"]):
        raise ValueError("native mixed route does not match the weight plan")
    expected = weights.copy()
    indices, replacement = [], []
    coordinates = set()
    for row, slot, expert, before, after in plan["updates"]:
        key = row, slot
        if (row not in witness_rows or not 0 <= slot < 8 or key in coordinates
                or not 0 <= after <= 0x3f80 or before == after
                or ids[128 + row, slot] != expert or weights[128 + row, slot] != before):
            raise ValueError("native weight update differs from the frozen route")
        coordinates.add(key)
        expected[128 + row, slot] = after
        indices.append(int(scatter[(128 + row) * 8 + slot]))
        replacement.append(after)
    if (len(indices) != word_count or len(set(indices)) != word_count
            or {row for row, _ in coordinates} != witness_rows
            or digest(expected[128:]) != plan["solo_focal_weights_sha256"]):
        raise ValueError("native weight plan does not reproduce the complete solo vector")
    return indices, replacement, expected


def substitute_native_weights(state, ids, weights, data, gather, scatter, checksum):
    import torch

    root, wave, rank, layer = (state[key] for key in ("root", "wave", "rank", "layer"))
    path = root / f"layer{layer}-consumed-weight-plan.json"
    if (not re.fullmatch("[0-9a-f]{64}", checksum) or path.is_symlink()
            or not 0 < path.stat().st_size <= 8192):
        raise ValueError("unsealed native weight substitution")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("native weight substitution plan identity changed")
    plan = json.loads(raw)
    if plan["reference_sha256"] != os.environ.get(f"RADIANCE_LAYER{layer}_ROUTE_SHA256"):
        raise ValueError("native weight plan is detached from the frozen router history")
    scatter_cpu = scatter.detach().contiguous().cpu().numpy()
    indices, replacement, expected = weight_substitution(plan, ids, weights, scatter_cpu, layer=layer)
    if not data.gate_scal.is_contiguous() or data.gate_scal.ndim != 1:
        raise ValueError("native weight buffer is not a contiguous view")
    index = torch.tensor(indices, dtype=torch.int64, device=data.gate_scal.device)
    words = data.gate_scal.view(torch.int16)
    words[index] = torch.tensor(replacement, dtype=torch.int16, device=words.device)
    actual = token_slot_weights(ids, words.view(torch.uint16).cpu().numpy(),
                                gather.cpu().numpy(), scatter_cpu, data.expt_hist.cpu().numpy())
    if digest(actual) != digest(expected):
        raise ValueError("native weight substitution failed full buffer readback")
    leaf = root / f"layer{layer}-weight-substitution-rank{rank}-wave{wave}.json"
    with leaf.open("x") as stream:
        json.dump({"rank": rank, "wave": wave, "plan": checksum, "words": len(indices),
                   "focal_sha256": digest(actual[128:]), "peer_sha256": digest(actual[:128])}, stream)


def observe_native_route(logits,data,gather,scatter,*,topk,renormalize,expert_map,
                         score_mode,hash_table,on_input,scale,group_count,topk_group):
    state=SCOPE.get()
    if state is None:
        return
    import torch
    rows=state["rows"]
    if (state["seen"] or topk!=8 or renormalize is not True or expert_map is not None or score_mode is not None
            or hash_table is not None or scale!=1.0 or group_count not in (None,1) or topk_group is not None
            or logits.shape!=(rows,256) or logits.dtype!=torch.bfloat16 or data.topk_ids.shape!=(rows,8)
            or data.gate_scal.dtype!=torch.bfloat16 or (data.n_expts_tot,data.n_expts_act)!=(256,8)):
        raise ValueError("unsupported native routing semantics or duplicated invocation")
    def cpu(t):
        return t.detach().contiguous().cpu().numpy()
    ids=cpu(data.topk_ids)
    weights=token_slot_weights(ids,cpu(data.gate_scal.view(torch.uint16)),cpu(gather),cpu(scatter),cpu(data.expt_hist))
    words = cpu(logits.view(torch.uint16))
    if state["layer"] in (5, 6):
        observe_late_layer(state["root"], rows, state["rank"], state["wave"],
                           words, ids, weights, on_input, layer=state["layer"])
        checksum = os.environ.get(f'RADIANCE_LAYER{state["layer"]}_WEIGHT_PLAN_SHA256')
        if checksum and state["wave"] in (4, 5):
            substitute_native_weights(state, ids, weights, data, gather, scatter, checksum)
    else:
        observed(state["root"],rows,state["rank"],state["wave"],digest(words),ids,weights,on_input)
    state["seen"]=True
