import pytest

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16


@pytest.mark.parametrize(
    ("lhs", "rhs", "expected"),
    [
        ([0x3F80], [0x4000], 0x4000),
        ([0x3F80, 0x3B80], [0x3F80] * 2, 0x3F80),
        ([0x3F81, 0x3B80], [0x3F80] * 2, 0x3F82),
        ([0x7F7F, 0x3F80, 0xFF7F], [0x3F80] * 3, 0x3F80),
        ([0x7F7F, 0xFF7F], [0x7F7F] * 2, 0),
        ([0x0001], [0x3F80], 0x0001),
        ([0x0080, 0x8001], [0x3F80, 0x3F00], 0x0080),
        ([0x8001], [0x3F00], 0x8000),
        ([0x7F7F], [0x4000], 0x7F80),
        ([0x7F7F, 0x7B00], [0x3F80] * 2, 0x7F80),
    ],
)
def test_exact_dot(lhs, rhs, expected):
    assert exact_dot_bf16(lhs, rhs) == expected
    assert exact_dot_bf16(reversed(lhs), reversed(rhs)) == expected


def test_invalid_operands():
    with pytest.raises(ValueError, match="nonfinite"):
        exact_dot_bf16([0x7FC0], [0x3F80])
    with pytest.raises(ValueError, match="zip"):
        exact_dot_bf16([0x3F80], [])


def test_scaled_exact_rounding_independent_of_integer_base():
    from qwen_r9700_lab.bf16_dot_reference import round_scaled_bf16

    assert round_scaled_bf16(257, -8) == 0x3F80
    assert round_scaled_bf16(257 << 340, -348) == 0x3F80
    assert round_scaled_bf16(3, -134) == 0x0002
    assert round_scaled_bf16(-1, -134) == 0x8000
    assert round_scaled_bf16(1, 128) == 0x7F80
