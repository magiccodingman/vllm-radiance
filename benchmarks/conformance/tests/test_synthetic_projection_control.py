import pytest

from qwen_r9700_lab.synthetic_projection_control import run


def test_synthetic_m2_m8_comparator_controls():
    pytest.importorskip("torch")
    doc = run("cpu", n=12, k=16, rows=8, seed=17, baseline_rows=2)
    assert doc["shape"] == [8, 12, 16]
    assert doc["baseline_rows"] == 2
    assert doc["evidence"]["identity_control"]["geometry_differences"] == 0
    assert doc["evidence"]["wrong_value_control"]["geometry_differences"] == 1
