import json
from pathlib import Path

from qwen_r9700_lab.invariance_screen import Case, StockObservation, classify_stock


def test_qsa_frozen_permutation_contains_a_stock_contradiction():
    fixture = (Path(__file__).resolve().parents[2] / "results" / "20261207-ie-024"
               / "fixed-norm-cache-native-prefill-q-permutation.json")
    evidence = json.loads(fixture.read_text())
    for arm in evidence["arms"]:
        # Within an arm the intervention copies the same row and reuses the weight.
        rows = arm["selector"]["geometry"]["rows"]
        observations = [
            StockObservation(Case(rows, move["row"]), "a" * 64, move["q_sha256"])
            for move in arm["q_permutation"]
        ]
        assert classify_stock(observations) == "stock-inconsistent"


def test_different_operands_do_not_establish_stock_contradiction():
    observations = [
        StockObservation(Case(8, 1), "a" * 64, "c" * 64),
        StockObservation(Case(8, 2), "b" * 64, "d" * 64),
    ]
    assert classify_stock(observations) == "unmatched-operands"


def test_equal_outputs_are_bounded_to_observed_geometries():
    observations = [
        StockObservation(Case(1, 0), "a" * 64, "c" * 64),
        StockObservation(Case(8, 2), "a" * 64, "c" * 64),
    ]
    assert classify_stock(observations[:1]) == "insufficient-evidence"
    assert classify_stock(observations) == "stock-consistent-in-observed-cases"


def test_held_out_operands_do_not_mask_a_contradiction():
    observations = [
        StockObservation(Case(8, 1), "a" * 64, "c" * 64),
        StockObservation(Case(8, 2), "a" * 64, "d" * 64),
        StockObservation(Case(8, 1), "b" * 64, "d" * 64),
    ]
    assert classify_stock(observations) == "stock-inconsistent"


def test_exact_reference_preserves_stock_contradiction_and_independent_result():
    import pytest

    from qwen_r9700_lab.diagnostic_contract import DiagnosticError
    from qwen_r9700_lab.invariance_screen import assess_exact_reference

    cases = [Case(4, 0), Case(8, 7)]
    stock = [StockObservation(case, "a" * 64, output * 64)
             for case, output in zip(cases, ("b", "c"), strict=True)]
    candidate = [StockObservation(case, "a" * 64, "b" * 64) for case in cases]
    evidence = assess_exact_reference(stock, candidate, candidate)
    assert evidence["stock_class"] == "stock-inconsistent"
    assert evidence["canonical_geometry_exact"]
    assert evidence["canonical_versus_independent_differing_cases"] == 0
    assert evidence["canonical_versus_stock_differing_cases"] == 1
    assert assess_exact_reference(stock, candidate, stock)["canonical_versus_independent_differing_cases"] == 1
    with pytest.raises(DiagnosticError, match="same cases"):
        assess_exact_reference(stock, candidate, candidate[:1])
    with pytest.raises(DiagnosticError, match="incomplete"):
        assess_exact_reference(stock, candidate, candidate, min_cases=3)
