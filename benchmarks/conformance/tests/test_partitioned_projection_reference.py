"""A partition-local rounding witness for the numerical coverage ledger."""


def test_fp64_sum_cannot_recover_a_value_lost_in_an_fp32_partial():
    import torch

    # Each input is exactly representable in BF16. The first reduction can
    # lose the unit before the opposite large product cancels.
    products = torch.tensor([2**25, 1, -(2**25)] + [0] * 29, dtype=torch.bfloat16)
    ordered = torch.zeros(2, dtype=torch.float32)
    for column in products.reshape(2, 16).T:
        ordered += column.float()
    staged = ordered.sum(dtype=torch.float64).to(torch.bfloat16)
    reference = products.sum(dtype=torch.float64).to(torch.bfloat16)
    assert staged.item() == 0
    assert reference.item() == 1


def test_selective_recomputes_rounding_uncertain_partition():
    import torch

    from qwen_r9700_lab.linear_policy_evidence import fp64_bf16_reference, partitioned_projection

    weight = torch.tensor([[2**25, 1, -(2**25)] + [0] * 13], dtype=torch.bfloat16)
    rows = torch.ones((2, 16), dtype=torch.bfloat16)
    _, selective = partitioned_projection(weight)
    actual, recomputed = selective(rows)

    expected = fp64_bf16_reference(rows[0], weight).expand_as(actual)
    assert recomputed == 2
    assert torch.equal(actual, expected)
    assert actual[0, 0].item() == 1


def test_partitioned_partials_refuse_excess_span():
    import pytest
    import torch

    from qwen_r9700_lab.diagnostic_contract import DiagnosticError
    from qwen_r9700_lab.linear_policy_evidence import partitioned_projection

    weight = torch.ones((16, 16), dtype=torch.bfloat16)
    estimate, _ = partitioned_projection(weight, temporary_limit=2048)
    assert estimate(torch.ones((32, 16), dtype=torch.bfloat16)).shape == (32, 16)
    with pytest.raises(DiagnosticError, match="memory bound"):
        estimate(torch.ones((33, 16), dtype=torch.bfloat16))


def test_exact_bf16_dot_adjudicates_a_midpoint_by_even_output():
    import torch

    from qwen_r9700_lab.linear_policy_evidence import exact_dot_rounds_to_bf16

    row = torch.tensor([1.0, 2**-8], dtype=torch.bfloat16)
    weight = torch.ones_like(row)
    even = torch.tensor(1.0, dtype=torch.bfloat16)
    odd = torch.tensor(1.0 + 2**-7, dtype=torch.bfloat16)
    assert exact_dot_rounds_to_bf16(row, weight, even)
    assert not exact_dot_rounds_to_bf16(row, weight, odd)


def test_direct_bf16_rounding_distinguishes_values_around_a_double_rounding_midpoint():
    import torch

    from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16

    midpoint = 1.0 + 2**-8
    values = torch.tensor([midpoint - 2**-30, midpoint, midpoint + 2**-30,
                           -midpoint - 2**-30, 2.0**-134, 2.0**-134 + 2.0**-150, -0.0],
                          dtype=torch.float64)
    expected_bits = [0x3F80, 0x3F80, 0x3F81, -0x407F, 0, 1, -0x8000]
    assert round_fp64_to_bf16(values).view(torch.int16).tolist() == expected_bits


def test_direct_selective_rounding_recovers_a_product_above_the_midpoint():
    import torch

    from qwen_r9700_lab.linear_policy_evidence import partitioned_projection

    weights = torch.ones((1, 16), dtype=torch.bfloat16)
    rows = torch.tensor([[1.0, 2**-8, 2**-30] + [0] * 13], dtype=torch.bfloat16)
    _, selective = partitioned_projection(weights, direct=True)
    value, uncertain = selective(rows)

    assert uncertain == 1
    assert value.view(torch.int16).item() == 0x3F81


def test_absolute_certificate_exponent_envelope():
    import pytest
    import torch

    from qwen_r9700_lab.diagnostic_contract import DiagnosticError
    from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range

    operands = torch.tensor([0.0, -(2.0**-55), 2.0**40], dtype=torch.bfloat16)
    validate_bf16_certificate_range(operands)

    for bad in (2.0**-56, -(2.0**41), float("inf"), float("nan")):
        with pytest.raises(DiagnosticError, match="screened FP32 exponent envelope"):
            validate_bf16_certificate_range(torch.tensor([1, bad], dtype=torch.bfloat16))


def test_independent_absolute_bound_preserves_midpoint_fallback():
    import torch

    from qwen_r9700_lab.linear_policy_evidence import partitioned_projection, validate_bf16_certificate_range

    weights = torch.ones((1, 16), dtype=torch.bfloat16)
    rows = torch.tensor([[1.0, 2**-8, 2**-30] + [0] * 13], dtype=torch.bfloat16)
    validate_bf16_certificate_range(rows)
    validate_bf16_certificate_range(weights)

    def absolute_product_bound(values):
        return values.double().abs() @ weights.double().abs().T

    _, selective = partitioned_projection(weights, direct=True, magnitude_bound=absolute_product_bound)
    output, uncertain = selective(rows)
    assert uncertain == 1
    assert output.view(torch.int16).item() == 0x3F81


def test_complete_fp64_certificate_routes_midpoint_to_exact_rational_check():
    import torch

    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

    rows = torch.tensor([[1.0, 2**-8], [1.0, 2**-9]], dtype=torch.bfloat16)
    weight = torch.ones((1, 2), dtype=torch.bfloat16)
    rounded, evidence = certify_fp64_bf16_projection(rows, weight)
    assert rounded.flatten().tolist() == [1.0, 1.0]
    assert evidence == dict(words=2, fp64_interval_certified=1,
                            exact_rational_checks=1, rational_coordinates=[[0, 0]], failed_coordinates=[])
