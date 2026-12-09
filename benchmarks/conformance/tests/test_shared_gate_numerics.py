from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def stock_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))


def test_checkpoint_mxfp4_nibble_order_and_e8m0(stock_order):
    from assess_native_route import decode

    raw = np.array([[0xA2] * 16], dtype=np.uint8)
    scale = np.array([[128]], dtype=np.uint8)
    result = decode(raw, scale)
    np.testing.assert_array_equal(result[0], [2.0, -2.0] * 16)
    with pytest.raises(ValueError, match="packing"):
        decode(raw[:, :-1], scale)


def test_shared_gate_requires_observed_single_row_dispatch(stock_order):
    from assess_shared_gate_family import KERNEL, qualified

    base = dict(descriptor={"shape": [512, 2048]}, weight="pinned",
                exact=True, permute=True, bounds={"held": True})
    solo, mixed = dict(base, symbols=[KERNEL]), dict(base, symbols=[])
    assert qualified((solo, mixed), "pinned") is None
    assert qualified((dict(solo, symbols=["generic GEMM"]), mixed), "pinned")
    assert qualified((solo, dict(mixed, exact=False)), "pinned")
