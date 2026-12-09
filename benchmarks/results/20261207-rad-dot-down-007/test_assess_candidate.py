from copy import deepcopy

from assess_candidate import gate


def test_candidate_must_match_stock_solo_and_both_shapes_on_each_rank():
    arm = {"candidate": {"matches_fixed_one": True, "fixed": {"sha256": "oracle"}},
           "native": {"sha256": "oracle"}}
    rank = {"reproduced_delta": True, "arms": [deepcopy(arm), deepcopy(arm)]}
    report = {"fidelity": {"controls": True}, "ranks": {"0": rank, "1": deepcopy(rank)}}
    assert gate(report)
    report["ranks"]["1"]["arms"][1]["candidate"]["fixed"]["sha256"] = "wrong"
    assert not gate(report)
    report["ranks"].pop("1")
    assert not gate(report)
