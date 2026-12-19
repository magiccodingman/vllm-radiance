"""Run inside the R61 derivative with CPU only."""
from types import SimpleNamespace
from vllm import radiance_mixed4 as mixed


def check():
    valid = dict(num_tokens=151, num_tokens_after_padding=151, num_reqs=2,
                 num_reqs_after_padding=2, num_draft_tokens=0, has_prefill=True,
                 is_prefilling_np=[True, True], query_start_loc_np=[0, 57, 151],
                 cu_num_logits_np=[0, 1, 2], req_ids=["peer", "target"],
                 prefill_len_np=[57, 94])
    mixed._ENABLED = True
    for left, right in ((57, 94), (94, 57), (88, 100), (57, 95)):
        n = left + right
        b = SimpleNamespace(**(valid | dict(num_tokens=n, num_tokens_after_padding=n,
                            prefill_len_np=[left, right], query_start_loc_np=[0, left, n])))
        with mixed.scope(b, "NONE"):
            assert mixed.active(n) == left and not mixed.active(left)
            with mixed.scope(b, "FULL"):
                assert not mixed.active(n)
            assert mixed.active(n) == left
        assert not mixed.active(n)
    for override in (dict(num_tokens_after_padding=152), dict(req_ids=["x", "x"]),
                     dict(cu_num_logits_np=[0, 1, 5]), dict(prefill_len_np=[57, 96]),
                     dict(query_start_loc_np=[0, 56, 151]),
                     dict(prefill_len_np=[8, 143], query_start_loc_np=[0, 8, 151])):
        with mixed.scope(SimpleNamespace(**(valid | override)), "NONE"):
            assert not mixed.active(151)
    mixed._ENABLED = False
    with mixed.scope(SimpleNamespace(**valid), "NONE"):
        assert not mixed.active(151)


if __name__ == "__main__":
    check()
    print("joint ownership and fallback checks passed")
