import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.qwen4_hc_replay import check_geometry_receipt


@pytest.fixture
def receipt():
    keys = ("stock_capture_left", "stock_capture_right", "invariant_geometry",
            "single_row_positive_control")
    return {**{key: {"exact": True} for key in keys}, "stock_geometry": {"exact": False}}


def test_geometry_gate_requires_observed_negative_and_repaired_positive(receipt):
    check_geometry_receipt(receipt, "different")
    with pytest.raises(DiagnosticError, match="expected status"):
        check_geometry_receipt(receipt, "exact")


@pytest.mark.parametrize("boundary", ["stock_capture_left", "stock_capture_right",
                                      "invariant_geometry", "single_row_positive_control"])
def test_geometry_gate_fails_if_any_comparison_goes_missing_or_changes(receipt, boundary):
    receipt[boundary]["exact"] = False
    with pytest.raises(DiagnosticError, match=boundary):
        check_geometry_receipt(receipt, "different")
