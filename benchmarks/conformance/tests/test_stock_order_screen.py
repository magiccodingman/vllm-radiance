from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/stock_order"))
from assess_screen import gate, LABELS, SITES


def test_matrix_requires_exact_solo_and_mixed_at_both_sites():
    rows = [
        {"site": site, "label": label, "rank": rank, "passed": True,
         "shape": [1 if label == "solo-trace" else 1418, 8192],
         "focal_misses": [], "stock_sha256": site, "trial_sha256": site}
        for site in SITES for label in LABELS for rank in (0, 1)
    ]
    assert gate(rows)
    assert not gate(rows[:-1])
    rows[-1]["stock_sha256"] = rows[-1]["trial_sha256"] = "changed-reference"
    assert not gate(rows)


def test_peer_remap_replaces_all_peers_and_moves_focal():
    from verifier_projection_panel import remap_peers

    pool = [11, 19, 17, 5, 3, 4, 6, 7]
    assert remap_peers(pool, 20, 4) == [18, 16, 15, 11]
    changed = remap_peers(pool, 20, 8)
    assert len(set(changed)) == 8
    assert set(changed) & set(pool) == {11}


def test_peer_remap_rejects_incomplete_controls():
    import pytest
    from verifier_projection_panel import remap_peers

    with pytest.raises(ValueError, match="disjoint"):
        remap_peers(list(range(8)), 9, 4)
    with pytest.raises(ValueError, match="focal"):
        remap_peers(list(range(8)), 20, 1)


def test_stock_gdn_solution_matches_each_width_and_rejects_ambiguity():
    import pytest
    from tp1_projection_screen import stock_gdn_solution

    def dispatch(rows, index):
        return (
            f"[Info][getBestSolutions] sol-idx = {index},\n"
            "[Trace][rocblaslt_matmul] "
            "Adesc=[type=R_16BF rows=4096 cols=2048 ld=4096] "
            f"Bdesc=[type=R_16BF rows=4096 cols={rows} ld=4096] "
            "computeType=COMPUTE_32F scaleType=R_32F transA=OP_T transB=OP_N\n"
        )

    log = "".join(dispatch(rows, solution) * 5 for rows, solution in ((1, 42), (4, 77), (8, 77)))
    assert stock_gdn_solution(log) == {1: 42, 4: 77, 8: 77}
    with pytest.raises(ValueError, match="unstable"):
        stock_gdn_solution(log.replace("sol-idx = 42", "sol-idx = 55", 1))
    with pytest.raises(ValueError, match="unstable"):
        stock_gdn_solution(log.removesuffix(dispatch(8, 77)))
    with pytest.raises(ValueError, match="cannot be paired"):
        stock_gdn_solution("[Info][getBestSolutions] sol-idx = 1,\n" + log)


def test_pair_boundary_finds_first_unequal_span_in_owner_order(tmp_path):
    import json

    import pytest

    from qsa_fresh_witness import PAIR_BOUNDARIES, first_pair_boundary

    captures = tmp_path / "captures"
    captures.mkdir()
    for label, pair in (("focal-first", ["a", "b"]), ("focal-last", ["b", "a"])):
        rows = [dict(layer=layer, stage=stage, spans=pair.copy(), shape=[256, 2048], dtype="bf16")
                for layer in range(20) for stage in PAIR_BOUNDARIES]
        if label == "focal-last":
            rows[3]["spans"][1] = "changed"
            rows[5]["spans"][0] = "changed"
        (captures / f"qsa-pair-{label}-boundaries.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows))
    result = first_pair_boundary(tmp_path)
    assert result["boundaries"] == 160
    assert result["first_differences"]["focal"]["stage"] == "attn-injection"
    assert result["first_differences"]["peer"]["stage"] == "mlp-input"
    with (captures / "qsa-pair-focal-last-boundaries.jsonl").open("a") as stream:
        stream.write("\n" + json.dumps(rows[0]))
    with pytest.raises(ValueError):
        first_pair_boundary(tmp_path)
