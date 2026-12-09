from qwen_r9700_lab.bf16_lattice_certificate import (
    ProductLattice,
    decode_operands,
    product_lattice,
)


def test_trailing_zero_normalization_and_bound():
    values = decode_operands([0x3F80, 0x3F00, 0x4000, 0])
    weights = decode_operands([0x3F80, 0x3F80, 0xBF80, 0x3F80])
    lattice = product_lattice(values, weights)
    assert lattice == ProductLattice(-1, 7)
    assert lattice.exact_for_normal_accumulation(24, -126, 127)


def test_cancellation_needs_absolute_headroom():
    lattice = ProductLattice(-32, (1 << 30) + 1)
    assert not lattice.exact_for_normal_accumulation(24, -126, 127)
    assert lattice.exact_for_normal_accumulation(53, -1022, 1023)


def test_underflow_overflow_and_exact_edge():
    assert ProductLattice(0, 1 << 24).exact_for_normal_accumulation(24, -126, 127)
    assert not ProductLattice(-127, 1).exact_for_normal_accumulation(24, -126, 127)
    assert not ProductLattice(127, 2).exact_for_normal_accumulation(24, -126, 127)
