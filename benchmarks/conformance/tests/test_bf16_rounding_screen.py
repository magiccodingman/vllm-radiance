import math

from qwen_r9700_lab.bf16_rounding_screen import fp32_radius, inside_rounding_cell


def test_power_of_two_cell_is_asymmetric():
    assert inside_rounding_cell(1.0, 0.001, 0x3F80)
    assert not inside_rounding_cell(1.0, 1 / 512, 0x3F80)
    assert inside_rounding_cell(-1.0, 0.001, 0xBF80)
    assert not inside_rounding_cell(-1.0, 1 / 512, 0xBF80)
    assert not inside_rounding_cell(1 + 1 / 256, 0, 0x3F80)


def test_unsupported_cells_and_ranges_are_ambiguous():
    for word in (0, 1, 0x8000, 0x7F7F, 0x7F80, 0x7FC0):
        assert not inside_rounding_cell(0, 0, word)
    assert not inside_rounding_cell(1, math.inf, 0x3F80)
    assert math.isinf(fp32_radius(2.0**128, 2, 4))


def test_cancellation_large_relative_bound():
    radius = fp32_radius(2.0**31 + 1, 3, 6)
    assert radius > 1
    assert not inside_rounding_cell(1.0, radius, 0x3F80)
