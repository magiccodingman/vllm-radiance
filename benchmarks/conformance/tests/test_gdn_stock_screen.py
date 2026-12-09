"""Keep the diagnostic dispatch scoped to layer-five output projection."""
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1] / "native" / "stock_order"


def test_instrumentation_preserves_default_branch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from install_gdn_stock_screen import install

    file = tmp_path / "linear.py"
    stock = ("class RowParallelLinear(object):\n"
             "    def forward(self, input_parallel, bias_, apply):\n"
             "        output_parallel = apply_flattened(apply, input_parallel)\n"
             "        return output_parallel\n")
    file.write_text(stock)
    with pytest.raises(ValueError, match="invalid GDN observer"):
        install(file, "unscoped")
    assert file.read_text() == stock
    install(file)
    result = file.read_text()
    assert '".layers.5." in self.prefix' in result
    assert 'self.prefix.endswith(".out_proj")' in result
    assert "else:\n            output_parallel = apply_flattened(apply, input_parallel)" in result
