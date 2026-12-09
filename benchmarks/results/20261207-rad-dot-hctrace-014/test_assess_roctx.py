import pytest
from assess_roctx import correlate


def test_unscoped_launch_is_rejected():
    p = {"metadata": {"pid": 2}, "strings": {"marker_api": [{"key": 1, "value": "hc"}]},
         "buffer_records": {"marker_api": [{"correlation_id": {"internal": 1}, "thread_id": 2}],
                            "hip_api": [], "kernel_dispatch": []}}
    with pytest.raises(ValueError):
        correlate(p, "hc")
