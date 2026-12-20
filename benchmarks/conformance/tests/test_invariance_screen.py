import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.invariance_screen import Case, assess_geometry


CASES = (Case(1, 0), Case(8, 0), Case(8, 7))


def trials():
    return [
        {"rows": case.rows, "owner": case.owner, "canonical_exact": True,
         "canonical_vs_fp64_rel_l2": 0.001, "stock_changed_values": int(case.rows != 1)}
        for case in CASES
    ]


def test_independent_accuracy_and_exactness_are_separate():
    rows = trials()
    result = assess_geometry(CASES, rows, rel_l2_limit=0.005)
    assert result["exact_geometry_invariance"] and result["independent_accuracy"]
    assert result["canonical_differs_from_stock_cases"] == 2
    rows[1]["canonical_exact"] = False
    assert not assess_geometry(CASES, rows, rel_l2_limit=0.005)["exact_geometry_invariance"]
    rows[1].update(canonical_exact=True, canonical_vs_fp64_rel_l2=0.006)
    assert not assess_geometry(CASES, rows, rel_l2_limit=0.005)["independent_accuracy"]


@pytest.mark.parametrize("alter", [
    lambda rows: rows.pop(),
    lambda rows: rows.append(rows[0]),
    lambda rows: rows[1].update(owner=3),
    lambda rows: rows[1].update(canonical_vs_fp64_rel_l2=float("nan")),
    lambda rows: rows[1].update(canonical_exact=1),
])
def test_unverifiable_receipts_are_rejected(alter):
    rows = trials()
    alter(rows)
    with pytest.raises(DiagnosticError):
        assess_geometry(CASES, rows, rel_l2_limit=0.005)


def test_logit_comparison_distinguishes_argmax_from_distribution_parity():
    import math

    import pytest

    pytest.importorskip("numpy")
    from qwen_r9700_lab.linear_policy_evidence import compare_logit_rows

    masked = float("-inf")
    original = [math.log(3), math.log(1), masked]
    altered = [math.log(2), math.log(1), masked]
    measured = compare_logit_rows(original, altered, 0)
    assert measured["same_top_token"]
    assert measured["finite_tokens"] == 2
    assert measured["changed_values"] == 1
    assert measured["kl_from_first"] == pytest.approx(
        0.75 * math.log(0.75 / (2 / 3)) + 0.25 * math.log(0.25 / (1 / 3)))
    assert measured["chosen_logprob_delta"] == pytest.approx(math.log((2 / 3) / 0.75))
    shifted = compare_logit_rows(original, [original[0] + 10, 10, masked], 0)
    assert shifted["changed_values"] == 2
    assert shifted["kl_from_first"] == pytest.approx(0, abs=1e-12)
    assert shifted["chosen_logprob_delta"] == pytest.approx(0, abs=1e-12)

    with pytest.raises(ValueError, match="finite token support"):
        compare_logit_rows(original, [altered[0], altered[1], 0], 0)
    with pytest.raises(ValueError, match="finite token support"):
        compare_logit_rows(original, altered, 2)
    with pytest.raises(ValueError, match="invalid logits"):
        compare_logit_rows(original, [float("nan"), 0, masked], 0)


def test_target_fidelity_keeps_missing_histories_distinct_from_observed_drift():
    from dataclasses import replace

    from qwen_r9700_lab.invariance_screen import TargetObservation, assess_target_fidelity

    logits = TargetObservation("owner:step0", "logits", "a" * 64, "b" * 64)
    state = TargetObservation("owner:step0", "recurrent", "a" * 64, "c" * 64)
    required = [(row.case, row.surface) for row in (logits, state)]
    stock = [logits, state]
    assert assess_target_fidelity(required, stock, stock)["preserves_target"] is True

    partial = assess_target_fidelity(required, stock, [replace(logits, history_sha256="d" * 64)])
    assert partial["preserves_target"] is None
    assert partial["missing"] == [required[1]]
    assert partial["unmatched_history"] == [required[0]]

    drift = assess_target_fidelity(required, stock, [replace(logits, output_sha256="e" * 64)])
    assert drift["preserves_target"] is False
    assert drift["mismatches"] == [required[0]]
    assert drift["missing"] == [required[1]]

    with pytest.raises(DiagnosticError, match="duplicate"):
        assess_target_fidelity(required, stock, [logits, logits])
    with pytest.raises(DiagnosticError, match="content identity"):
        assess_target_fidelity(required, stock, [replace(logits, output_sha256="unsealed")])


def test_selector_budget_counts_only_rows_with_an_actual_selection_cutoff():
    from qwen_r9700_lab.invariance_screen import selector_budget_coverage

    result = selector_budget_coverage([0, 32, 511, 512, 513], token_budget=2048, compression_ratio=4)
    assert result["group_budget"] == 512
    assert result["covered_rows"] == 5 and result["competitive_rows"] == 1
    with pytest.raises(DiagnosticError, match="budget"):
        selector_budget_coverage([32], token_budget=2049, compression_ratio=4)
    with pytest.raises(DiagnosticError, match="counts"):
        selector_budget_coverage([True], token_budget=2048, compression_ratio=4)


def test_selector_cutoff_margin_handles_ties_and_rejects_invalid_membership():
    from qwen_r9700_lab.invariance_screen import selector_cutoff_margin

    assert selector_cutoff_margin([1.0, 3.0], [0, 1], group_budget=2)["margin"] is None
    assert selector_cutoff_margin([2.0, 3.0, 1.0], [1, 0], group_budget=2)["margin"] == 1.0
    assert selector_cutoff_margin([2.0, 2.0, 1.0], [1], group_budget=1)["margin"] == 0.0
    with pytest.raises(DiagnosticError, match="ranking"):
        selector_cutoff_margin([3.0, 2.0, 1.0], [1], group_budget=1)
    with pytest.raises(DiagnosticError, match="membership"):
        selector_cutoff_margin([3.0, 2.0, 1.0], [0, 0], group_budget=2)
