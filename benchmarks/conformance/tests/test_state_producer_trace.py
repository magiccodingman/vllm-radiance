import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.state_producer_trace import align_producer_rows


def test_producer_alignment_ignores_physical_slot_numbers_but_requires_logical_identity():
    left = {"request": "cmpl-left-0-abcdef01", "layer": 8, "slot": 8, "stage": "after",
            "first_position": 11, "position": 15, "token": 13, "tokens": 5, "state_sha256": "a"}
    right = {**left, "request": "cmpl-right-0-abcdef02", "slot": 16, "state_sha256": "b"}
    assert align_producer_rows([left], [right], "left", "right", 8)[0]["compared"] == {"state_sha256": False}
    with pytest.raises(DiagnosticError, match="ambiguous"):
        align_producer_rows([left, left], [right], "left", "right", 8)
    with pytest.raises(DiagnosticError, match="intervals"):
        align_producer_rows([left], [{**right, "first_position": 12, "tokens": 4}], "left", "right", 8)


def test_tensor_fingerprint_comparison_checks_required_evidence():
    from copy import deepcopy

    from qwen_r9700_lab.state_producer_trace import compare_tensor_fingerprints

    left = {
        "recurrent": {"shape": [1, 16, 128, 128], "dtype": "torch.float32", "sha256": "a" * 64},
        "convolution": {"shape": [1, 4096, 3], "dtype": "torch.bfloat16", "sha256": "b" * 64},
    }
    candidate = deepcopy(left)
    candidate["recurrent"]["sha256"] = "c" * 64
    compared = compare_tensor_fingerprints(left, candidate, required={"recurrent"})
    assert not compared["recurrent"]["equal"]
    assert compared["convolution"]["equal"]

    candidate.pop("convolution")
    with pytest.raises(DiagnosticError, match="coverage"):
        compare_tensor_fingerprints(left, candidate, required={"recurrent"})
    with pytest.raises(DiagnosticError, match="coverage"):
        compare_tensor_fingerprints(candidate, candidate, required={"convolution"})

    for field, invalid, message in (
        ("shape", [True, 16, 128, 128], "descriptor"),
        ("shape", [1, 16, 128, 127], "descriptor"),
        ("dtype", "torch.bfloat16", "descriptor"),
        ("sha256", "unsealed", "content identity"),
    ):
        candidate = deepcopy(left)
        candidate["recurrent"][field] = invalid
        with pytest.raises(DiagnosticError, match=message):
            compare_tensor_fingerprints(left, candidate, required={"recurrent"})
