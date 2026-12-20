import pytest
from assess_trace import boundaries


def test_order_and_token_are_required_before_comparison():
    a = {"layer": 0, "boundary": "input", "token": 4, "sha256": "a"}
    b = dict(a, sha256="b")
    assert boundaries([a], [b])[0]["exact"] is False
    with pytest.raises(ValueError, match="order or token"):
        boundaries([a], [dict(b, token=5)])
