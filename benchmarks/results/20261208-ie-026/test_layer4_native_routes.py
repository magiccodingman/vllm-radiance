"""Validate the original AITER slot ordering, exact BF16 weights and fail-closed controls on CPU."""
from copy import deepcopy

import numpy as np
import pytest

from native_layer4_routes import COORDS, token_slot_weights
from replay_layer4_native_routes import route_difference


def arrays():
    ids = np.array([[7,1,33,2,5,0,4,3],[2,19,4,1,37,9,0,3]],dtype=np.int16)
    weights = np.arange(16,dtype=np.uint16).reshape(2,8) + 0x3c00
    gather = np.argsort(ids.ravel(),kind="stable").astype(np.uint16)
    scatter = np.argsort(gather).astype(np.uint16)
    hist = np.bincount(ids.ravel(),minlength=256).astype(np.int32)
    return ids,weights,gather,scatter,hist


def test_recovers_exact_token_slots():
    ids,weights,gather,scatter,hist = arrays()
    actual = token_slot_weights(ids,weights.ravel()[gather],gather,scatter,hist)
    assert np.array_equal(actual,weights)


@pytest.mark.parametrize("fault", ["inverted","duplicate","wrong-expert","weight-dtype","hist","width","bad-weight"])
def test_bad_receipts_fail(fault):
    ids,w,g,s,h = arrays()
    w = w.ravel()[g]
    if fault == "inverted": g,s=s,g
    if fault == "duplicate": ids[0,0]=ids[0,1]
    if fault == "wrong-expert": ids.flat[0]=255
    if fault == "weight-dtype": w=w.astype(np.float32)
    if fault == "hist": h[0]+=1
    if fault == "width": g=g.astype(np.int32)
    if fault == "bad-weight": w[0]=0xffaa
    with pytest.raises(ValueError):
        token_slot_weights(ids,w,g,s,h)


def test_differentiates_slot_permutation_from_changed_expert_weight():
    def witness(row,col):
        return dict(row=row,column=col,native_ids=list(range(8)),native_weight_words=list(range(8)),logit_word=1)
    left=dict(witnesses=[witness(r,c) for r,c in COORDS],focal_ids_sha256="a",focal_weights_sha256="b")
    right=deepcopy(left)
    right["witnesses"][0]["native_ids"].reverse()
    right["witnesses"][0]["native_weight_words"].reverse()
    right["witnesses"][1]["native_weight_words"][2] += 1
    d=route_difference(left,right)["witnesses"]
    assert d[0]["ordered_ids_changed"] and not d[0]["expert_set_changed"] and not d[0]["by_expert_weights_changed"]
    assert d[1]["by_expert_weights_changed"] and not d[1]["expert_set_changed"]


def test_assessor_requires_both_ranks_and_repeatable_native_words(tmp_path):
    import json
    from assess_layer4_native_routes import assess
    from native_layer4_routes import STOCK
    obs=tmp_path/"observations"
    obs.mkdir()
    base=[dict(row=r,column=c,native_ids=list(range(8)),native_weight_words=list(range(8)),logit_word=1)
          for r,c in COORDS]
    for rank in (0,1):
        rows = [dict(rank=rank,rows=m,focal_start=m-2164,logits_sha256=STOCK[m],id_dtype="int16",
                     weight_dtype="bfloat16",apply_router_weight_on_input=False,focal_ids_sha256="a",
                     focal_weights_sha256="b",witnesses=base) for m in (2164,2164,2164,2292,2292)]
        leaf=obs/f"layer4-native-routes-rank-{rank}.jsonl"
        leaf.write_text("\n".join(map(json.dumps, rows)))
    assert assess(tmp_path)["rank_payloads_equal"]
    rows[-1]["focal_weights_sha256"]="unknown"
    leaf.write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError,match="within a matched geometry"):
        assess(tmp_path)
