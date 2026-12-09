from assess_hccand import gate


def test_pass_requires_every_rank_and_held_out_match():
    rows = []
    for s in ("layer3-mlp", "layer4-attention"):
        for m in (1, 1418):
            for r in (0, 1):
                rows.append({"site": s, "m": m, "rank": r, "passed": True,
                             "focal": {"changed": 0, "candidate_sha256": "a"},
                             "held_out": {"batched_vs_stock": {"changed": 0},
                                          "candidate_solo_vs_stock": {"changed": 0}}})
    assert gate(rows)
    assert not gate(rows[:-1])
    rows[-1]["held_out"]["batched_vs_stock"]["changed"] = 1
    assert not gate(rows)
