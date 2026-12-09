import pytest
from assess_oracle import compare_boundaries


def test_requires_matching_order_and_token():
    observed = dict(layer=3, boundary="mlp-output", token=7, sha256="abc")
    assert compare_boundaries([observed], [dict(observed, sha256="def")])[0]["exact"] is False
    with pytest.raises(ValueError, match="coverage"):
        compare_boundaries([observed], [dict(observed, token=9)])
