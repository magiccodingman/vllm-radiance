import pytest
from assess_fp32 import timings


def test_timing_comparison_requires_same_stock_fingerprint():
    a = {"site": "hc", "m": 1, "rank": 0, "focal": {"stock_sha256": "a"},
         "stock_ms": [1], "candidate_ms": [2]}
    assert timings([a], [dict(a, candidate_ms=[4])])[0]["prior_fp64_ms"] == 4
    with pytest.raises(ValueError, match="fingerprint"):
        timings([a], [dict(a, focal={"stock_sha256": "b"})])
