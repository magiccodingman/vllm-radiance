import pytest

from qwen_r9700_lab.diagnostic_contract import Boundary, DiagnosticError, Observation
from qwen_r9700_lab.serving_observations import ServingObservation, compare_partial


def row(label, digest="a" * 64, nonfinite=None):
    return ServingObservation(label, Observation(8, Boundary(2, "input"), digest, nonfinite))


def test_partial_coverage_keeps_missing_and_ambiguous():
    left = [row("exact"), row("ambiguous"), row("ambiguous", "b" * 64), row("left")]
    right = [row("exact"), row("exact"), row("ambiguous"), row("right")]
    assert {x.witness: x.status for x in compare_partial(left, right)} == {
        "exact": "exact_digest", "ambiguous": "ambiguous",
        "left": "left_only", "right": "right_only",
    }


def test_different_and_nonfinite_are_distinct():
    assert [x.status for x in compare_partial(
        [row("different"), row("nonfinite", nonfinite=1)],
        [row("different", "b" * 64), row("nonfinite")],
    )] == ["different", "nonfinite"]


def test_invalid_digest_is_rejected():
    with pytest.raises(DiagnosticError):
        compare_partial([row("corrupt", "bad")], [])
