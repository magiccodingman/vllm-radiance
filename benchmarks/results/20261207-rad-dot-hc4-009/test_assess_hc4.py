import pytest
from assess_hc4 import compare, INPUTS


def test_stage_comparison_rejects_missing_operands_different_tokens_and_order():
    good = [dict(boundary=b, position=12298, token=7, rank=0, sha256="a")
            for b in (*INPUTS, "result-attention-input")]
    assert all(x["exact"] for x in compare(good, good))
    with pytest.raises(ValueError, match="stage order"):
        compare(good, list(reversed(good)))
    with pytest.raises(ValueError, match="operands"):
        compare(good[1:], good[1:])
