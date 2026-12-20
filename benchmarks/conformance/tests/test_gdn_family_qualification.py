from pathlib import Path

import pytest


@pytest.fixture
def payload(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from assess_gdn_family import qualify

    common = dict(descriptor={"dtype": "torch.bfloat16"}, weight="pinned",
                  exact=True, reduced_exact=True, permutation=True, boundaries={"held": True})
    return qualify, dict(common, rows=1, symbols=["stock.kd"]), dict(common, rows=1418)


def test_same_shape_requires_matching_dispatch(payload):
    qualify, solo, mixed = payload
    assert qualify((solo, mixed), "pinned", "stock") is None
    assert qualify((dict(solo, symbols=[]), mixed), "pinned", "stock") is not None
    assert qualify((dict(solo, symbols=["other.kd"]), mixed), "pinned", "stock") is not None


def test_independent_reduction_and_weight_gates(payload):
    qualify, solo, mixed = payload
    assert qualify((solo, dict(mixed, reduced_exact=False)), "pinned", "stock") is not None
    assert qualify((solo, dict(mixed, weight="drift")), "pinned", "stock") is not None
