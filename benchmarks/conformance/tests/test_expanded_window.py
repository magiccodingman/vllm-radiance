import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def module(tmp_path):
    source = Path(__file__).parents[1] / "native" / "stock_order" / "expanded_window.py"
    spec = importlib.util.spec_from_file_location("expanded_window", source)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    instance.ROOT = tmp_path
    return instance


def test_default_preserves_original_coordinate_and_geometry(module):
    assert module.window() == (12298, 12298)
    assert module.forward_size(1418, 1418)
    assert not module.forward_size(2, 1418)
    assert not module.clean()


def test_guarded_expansion_is_bounded(module):
    marker = module.ROOT / "ie023-window.json"
    marker.write_text("[12298, 12301]")
    assert module.window() == (12298, 12301)
    assert module.forward_size(2, 1418)
    assert not module.forward_size(4353, 1418)
    for invalid in ("[12298, true]", "[12301, 12298]", "[0, 33]"):
        marker.write_text(invalid)
        with pytest.raises(ValueError, match="invalid expanded"):
            module.window()
