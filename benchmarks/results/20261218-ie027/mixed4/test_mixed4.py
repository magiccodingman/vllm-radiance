from types import SimpleNamespace
import mixed4 as m

m._ENABLED = True
args = dict(num_tokens=18, num_tokens_after_padding=18, num_reqs=2,
            num_reqs_after_padding=2, num_draft_tokens=3, has_prefill=True,
            is_prefilling_np=[False, True], query_start_loc_np=[0,4,18],
            cu_num_logits_np=[0,4,5], req_ids=["a","b"])
b = SimpleNamespace(**args)
for k,v in dict(req_ids=["a","a"], num_tokens_after_padding=20, num_draft_tokens=2,
                is_prefilling_np=[True,False], query_start_loc_np=[0,14,18],
                cu_num_logits_np=[0,1,5]).items():
    assert not m.eligible(SimpleNamespace(**(args|{k:v})), "NONE")
try:
    with m.scope(b, "NONE"):
        assert m.active(18) and not m.active(14)
        with m.scope(b, "FULL"):
            assert not m.active(18)
        assert m.active(18)
        raise ValueError
except ValueError:
    pass
assert not m.active(18)
print("mixed4 ownership and reset passed")
single = SimpleNamespace(**(args | dict(num_draft_tokens=0, query_start_loc_np=[0,1,18],
                                         cu_num_logits_np=[0,1,2])))
with m.scope(single, "NONE"):
    assert m.active(18) == 1 and not m.active(17)
    with m.scope(b, "NONE"):
        assert m.active(18) == 4
    assert m.active(18) == 1
assert not m.active(18)
