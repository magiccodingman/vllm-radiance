from pathlib import Path

import pytest


@pytest.fixture
def mapping():
    return dict(depthU=64, staggerStrideShift=1, staggerU=32,
                staggerUMapping=0, macroTile=[64, 64, 1],
                globalSplitU=1, LocalSplitU=1, streamK=0)


def test_stock_stagger_wrap_and_known_focal_tiles(mapping, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from assess_wmma_order import starts

    offsets = starts(mapping)
    assert offsets == list(range(0, 32, 2)) * 2
    assert offsets[1833 // 64] == offsets[824 // 64] == 24


def test_unsupported_split_order_fails_closed(mapping, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from assess_wmma_order import starts

    mapping["globalSplitU"] = 2
    with pytest.raises(ValueError, match="unsupported"):
        starts(mapping)
