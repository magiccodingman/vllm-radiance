"""Replay installed AITER TP-rank routes from frozen stock logits and an independent dense focal control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from native_layer4_routes import audit_route, COORDS, EXACT, digest, token_slot_weights
from replay_layer0_moe_projections import load_weight, matches_frozen
from verify_layer0_moe_operands import groups, verify_operand


def canonical_ranks(exact_words):
    """Bound mathematical rank across ties, independently of the native selector."""
    from qwen_r9700_lab.dense_bf16_certificate import expand
    ranks = []
    for r, c in COORDS:
        values = expand(exact_words[r:r+1])[0]
        value = values[c]
        ranks.append({"row": r, "column": c, "strictly_higher": int(np.sum(values > value)),
                      "ties_including_self": int(np.sum(values == value)), "bf16_word": int(exact_words[r,c])})
    return ranks


def route_difference(a, b):
    if [(x["row"],x["column"]) for x in a["witnesses"]] != list(COORDS) or [
            (x["row"],x["column"]) for x in b["witnesses"]] != list(COORDS):
        raise ValueError("native route comparison lost its fixed witness coordinates")
    delta = []
    for x,y in zip(a["witnesses"],b["witnesses"],strict=True):
        left = dict(zip(x["native_ids"],x["native_weight_words"],strict=True))
        right = dict(zip(y["native_ids"],y["native_weight_words"],strict=True))
        if len(left) != 8 or len(right) != 8:
            raise ValueError("incomplete eight-expert native witness")
        delta.append({"row":x["row"], "column":x["column"], "logit_changed":x["logit_word"] != y["logit_word"],
                      "selected_left":x["column"] in left, "selected_right":y["column"] in right,
                      "ordered_ids_changed":x["native_ids"] != y["native_ids"],
                      "expert_set_changed":left.keys() != right.keys(), "by_expert_weights_changed":left != right})
    return {"ordered_focal_ids_equal":a["focal_ids_sha256"]==b["focal_ids_sha256"],
            "ordered_focal_weights_equal":a["focal_weights_sha256"]==b["focal_weights_sha256"], "witnesses":delta}


def focal_arrays(native, start, receipt):
    """Authenticate the offline row matrices against the existing live receipt fields."""
    import torch
    data, gather, scatter = native
    def host(t):
        return t.detach().contiguous().cpu().numpy()
    ids = host(data.topk_ids)
    weights = token_slot_weights(ids, host(data.gate_scal.view(torch.uint16)),
                                 host(gather), host(scatter), host(data.expt_hist))
    ids, weights = ids[start:], weights[start:]
    if (ids.shape != (2164, 8) or digest(ids) != receipt["focal_ids_sha256"]
            or digest(weights) != receipt["focal_weights_sha256"]):
        raise ValueError("native focal custody mismatch")
    return ids, weights


def compare_rows(left, right):
    """All indices are relative to the first focal row; compare BF16 words by expert ID."""
    li, lw = left
    ri, rw = right
    if (li.ndim != 2 or li.shape[1] != 8 or not len(li)
            or any(a.shape != li.shape for a in (lw, ri, rw))
            or any(a.dtype != np.int16 for a in (li, ri))
            or any(a.dtype != np.uint16 for a in (lw, rw))):
        raise ValueError("invalid route matrix")
    def aligned(ids, words):
        order = np.argsort(ids, axis=1)
        experts = np.take_along_axis(ids, order, axis=1)
        if experts.min() < 0 or experts.max() >= 256 or np.any(np.diff(experts, axis=1) == 0):
            raise ValueError("invalid expert membership")
        return experts, np.take_along_axis(words, order, axis=1)
    le, lv = aligned(li, lw)
    re, rv = aligned(ri, rw)
    order = np.any(li != ri, axis=1)
    members = np.any(le != re, axis=1)
    shared = np.any((le[:, :, None] == re[:, None, :]) & (lv[:, :, None] != rv[:, None, :]), axis=(1, 2))
    masks = dict(ordered_ids=order, membership=members, order_only_ids=order & ~members,
                 slot_weights=np.any(lw != rw, axis=1), shared_expert_weights=shared,
                 expert_weight_map=members | shared)
    return {"rows": len(li), "changed_focal_rows": {k: np.flatnonzero(v).tolist() for k,v in masks.items()},
            "digests": {name: {"sorted_membership": digest(ids), "weights_in_expert_order": digest(words)}
                        for name,ids,words in (("left",le,lv),("right",re,rv))}}


def replay(capture, checkpoint, rank, device, live=None):
    import torch
    from aiter.ops.triton.moe.moe_routing import routing, topk
    from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    for module, expected in [(routing,"0e94eadd0c47a1c7cc0879538c86b11a6b4047a58cae889afaddcd9ac7f65254"),
                             (topk,"66759bb06e6bd03a4655d9ec054cec9a0306bdadd232e0e73ce75ba9813fe504")]:
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError("installed AITER routing source differs from frozen image")
    torch.cuda.set_device(device)
    records = groups(capture,rank,layer=4)
    leaf = capture/"observations"/f"layer4-moe-weight-router-rank-{rank}.json"
    weight,_ = load_weight(checkpoint,json.loads(leaf.read_bytes()),"router",rank,layer=4)
    if sha256(weight.view(torch.uint16).numpy().tobytes()).hexdigest() != "15415ee3dfd9b4f89d5cbae8f62f0fe89d2d3b038a93f72fc7375374c5470bbb":
        raise ValueError("unrecognized layer-four router weight")
    gpu_weight = weight.to(device=f"cuda:{device}")
    live_rows = []
    if live is not None:
        path = live / "observations" / f"layer4-native-routes-rank-{rank}.jsonl"
        if path.stat().st_size > 65536:
            raise ValueError("oversized live control")
        live_rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (len(live_rows) not in (5,6) or any(r["rank"] != rank for r in live_rows)
                or sum(r["rows"]==2292 for r in live_rows)<2):
            raise ValueError("incomplete live native routing controls")
    reports = {}
    full = {}
    for index in (0,4):
        group = records[index]
        source = group["router-input"]
        operand = verify_operand(capture,rank,index,source,prefix="layer4-moe")
        leaf = capture/"observations"/source["operand"]["file"]
        data = np.frombuffer(leaf.read_bytes(),"<u2").reshape(operand["shape"])
        start = operand["focal_start"]
        if len(data) != (2164 if index==0 else 2292) or start != len(data)-2164:
            raise ValueError("prior matched input placement changed")
        batch = torch.from_numpy(data.copy()).view(torch.bfloat16).to(device=f"cuda:{device}")
        gate = rocm_unquantized_gemm_impl(batch,gpu_weight,None)
        if not matches_frozen(gate,start,group["router"]["history"]):
            raise ValueError("stock gate replay did not match every frozen block")
        native = routing.routing(gate,8,sm_first=False)
        stock = audit_route(gate,*native,start)
        full[len(data), 'stock'] = focal_arrays(native, start, stock)
        if live is not None:
            matches = [row for row in live_rows if row["rows"] == len(gate)]
            if (not matches or any(any(row[key] != value for key,value in stock.items()) for row in matches)):
                raise ValueError("offline routing differs from actual consumed live route")
        exact_words = np.concatenate([out for _,out,_ in certified_tiles(data[start:],weight.view(torch.uint16).numpy())])
        if sha256(exact_words.tobytes()).hexdigest() != EXACT:
            raise ValueError("independent canonical focal digest changed")
        canonical = gate.clone()
        canonical[start:] = torch.from_numpy(exact_words).view(torch.bfloat16).to(gate.device)
        native = routing.routing(canonical,8,sm_first=False)
        computed = audit_route(canonical,*native,start,
                               expected={len(data):EXACT})
        full[len(data), 'canonical'] = focal_arrays(native, start, computed)
        if any(stock[key] != computed[key] for key in ("peer_logits_sha256","peer_ids_sha256","peer_weights_sha256")):
            raise ValueError("canonical focal substitution changed peer route")
        reports[len(data)] = {"stock":stock,"canonical":computed,"stock_vs_canonical":route_difference(stock,computed),
                              "full_focal_stock_vs_canonical":compare_rows(full[len(data), "stock"], full[len(data), "canonical"])}
    return {"rank":rank,"canonical_rank_bounds":canonical_ranks(exact_words), "source":capture.name,"live_corroborated":live is not None,"arms":reports,
            "full_focal_solo_vs_mixed":{arm: compare_rows(full[2164,arm], full[2292,arm]) for arm in ("stock","canonical")},
            "stock_solo_vs_mixed":route_difference(reports[2164]["stock"],reports[2292]["stock"]),
            "canonical_solo_vs_mixed":route_difference(reports[2164]["canonical"],reports[2292]["canonical"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--rank",type=int,choices=(0,1),required=True)
    parser.add_argument("--device",type=int,choices=(0,1),required=True)
    parser.add_argument("--live",type=Path)
    args=parser.parse_args()
    print(json.dumps(replay(args.capture,args.checkpoint,args.rank,args.device,args.live),indent=2))
