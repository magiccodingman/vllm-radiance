"""Regression tests for the staged focal observer."""
import runpy
from pathlib import Path

import pytest

INSTALL = runpy.run_path(str(Path(__file__).parents[1] / "native" / "stock_order" / "install_layer5.py"))["install"]


def test_observer_selects_layer_five_without_changing_legacy_probe(tmp_path):
    path = tmp_path / "qwen_gdn_linear_attn.py"
    path.write_text(
        'if ".layers.2." in self.prefix:\n'
        '    legacy()\n'
        'if ".layers.2." in self.prefix:\n'
        '            from focal_gdn import component\n'
        'if ".layers.2." in self.prefix:\n'
        '            from focal_gdn import entry\n'
    )
    INSTALL(tmp_path)
    assert path.read_text().count('".layers.5."') == 2
    assert 'if ".layers.2." in self.prefix:\n    legacy()' in path.read_text()
    with pytest.raises(ValueError, match="ambiguous"):
        INSTALL(tmp_path)


def test_bf16_diff_preserves_indices_and_bits():
    import sys
    source = Path(__file__).parents[1] / "native" / "stock_order"
    sys.path.insert(0, str(source))
    try:
        from assess_layer5_projection import diff
        assert diff(bytes.fromhex("803f8040"), bytes.fromhex("803f8140")) == {
            "elements": 2, "different": 1,
            "first_indices_and_bits": [(1, "4080", "4081")],
        }
        with pytest.raises(ValueError, match="invalid paired"):
            diff(b"x", b"x")
    finally:
        sys.path.remove(str(source))


def test_projection_observer_captures_local_before_collective(tmp_path):
    path = tmp_path / "linear.py"
    path.write_text(
        "class RowParallelLinear(object):\n"
        "    def forward(self, input_parallel):\n"
        "        output_parallel = apply_flattened(apply, input_parallel)\n"
        "        output = all_reduce(output_parallel)\n"
        "        if not self.return_bias:\n"
        "            return output\n"
    )
    runpy.run_path(str(Path(__file__).parents[1] / "native" / "stock_order" /
                       "install_layer5.py"))["install_projection"](path)
    text = path.read_text()
    assert text.index('"projection-local"') < text.index("all_reduce(output_parallel)")
    assert text.index("all_reduce(output_parallel)") < text.index('"projection-return"')
