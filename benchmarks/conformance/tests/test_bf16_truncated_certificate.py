import random

import pytest

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.bf16_truncated_certificate import certified_word, truncate


@pytest.mark.parametrize("lhs,rhs", [
    ([0x3F80, 0x3B80], [0x3F80, 0x3F80]),  # Tie.
    ([0x7F7F, 0xFF7F, 0x0001], [0x3F80] * 3),  # Cancellation.
    ([0x0001], [0x3F00]),  # Positive subnormal underflow.
    ([0x8001], [0x3F00]),  # Negative subnormal underflow.
    ([0x7F7F], [0x4000]),  # Overflow.
    ([0x8000, 0], [0x3F80] * 2),  # Exact zero.
])
def test_adversarial_results_are_exact_or_rejected(lhs, rhs):
    oracle = exact_dot_bf16(lhs, rhs)
    for bits in (7, 14, 21):
        assert certified_word(truncate(lhs, bits), truncate(rhs, bits)) in (None, oracle)


def test_seeded_finite_words_are_exact_or_rejected():
    rng = random.Random(882)
    accepted = 0
    for _ in range(100):
        lhs = [rng.randrange(0x10000) for _ in range(16)]
        rhs = [rng.randrange(0x10000) for _ in range(16)]
        lhs = [x if x & 0x7F80 != 0x7F80 else 0 for x in lhs]
        rhs = [x if x & 0x7F80 != 0x7F80 else 0 for x in rhs]
        approved = certified_word(truncate(lhs, 14), truncate(rhs, 21))
        if approved is not None:
            assert approved == exact_dot_bf16(lhs, rhs)
            accepted += 1
    assert accepted > 0


def test_reject_nonfinite_and_check_ambiguous_control():
    with pytest.raises(ValueError, match="nonfinite"):
        truncate([0x7FC0], 14)
    assert certified_word(truncate([0x7F7F, 0xFF7F, 1], 14),
                          truncate([0x3F80] * 3, 14)) is None


def test_balanced_truncation_adjusts_extreme_row_scale():
    row = [0x3FFF, 0x3F00, 0x3600, 0xBF82]
    standard = truncate(row, 20)
    adjusted = truncate(row, 20, balanced=True)
    assert standard.coarse != adjusted.coarse
    assert all(abs(new) <= abs(old) for old, new in zip(standard.coarse, adjusted.coarse, strict=True))
    result = certified_word(adjusted, adjusted)
    assert result in (None, exact_dot_bf16(row, row))
