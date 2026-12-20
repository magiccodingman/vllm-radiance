"""Fail-closed exact geometry and independent-oracle screening."""

from dataclasses import dataclass
from math import isfinite

from .diagnostic_contract import DiagnosticError, require_sha


@dataclass(frozen=True)
class Case:
    rows: int
    owner: int


def assess_geometry(cases, observations, *, rel_l2_limit):
    """Separate independent accuracy, exact invariance and stock comparison."""
    if type(rel_l2_limit) not in (int, float) or not isfinite(rel_l2_limit) or rel_l2_limit < 0:
        raise DiagnosticError("invalid oracle bound")
    required = set(cases)
    if (
        Case(1, 0) not in required
        or len({case.rows for case in required}) < 2
        or not any(case.owner > 0 for case in required)
        or any(type(case.rows) is not int or type(case.owner) is not int
               or not 0 <= case.owner < case.rows for case in required)
    ):
        raise DiagnosticError("geometry screen requires a reference, mixed rows and an alternate owner")
    seen = set()
    exact = accurate = True
    worst = 0.0
    stock_difference_cases = 0
    for row in observations:
        case = Case(row["rows"], row["owner"])
        if type(case.rows) is not int or type(case.owner) is not int or case not in required or case in seen:
            raise DiagnosticError("unexpected or duplicate geometry observation")
        seen.add(case)
        error = row["canonical_vs_fp64_rel_l2"]
        if type(error) not in (int, float) or not isfinite(error) or error < 0:
            raise DiagnosticError("invalid independent relative L2 evidence")
        stock = row["stock_changed_values"]
        if type(stock) is not int or stock < 0 or type(row["canonical_exact"]) is not bool:
            raise DiagnosticError("invalid exactness evidence")
        worst = max(worst, error)
        accurate &= error <= rel_l2_limit
        exact &= row["canonical_exact"]
        stock_difference_cases += stock > 0
    if seen != required:
        raise DiagnosticError("required geometry observations are missing")
    return {
        "cases": len(seen),
        "exact_geometry_invariance": exact,
        "independent_accuracy": accurate,
        "worst_rel_l2": worst,
        "canonical_differs_from_stock_cases": stock_difference_cases,
    }


@dataclass(frozen=True)
class StockObservation:
    case: Case
    operands_sha256: str
    output_sha256: str


def classify_stock(observations):
    """Classify observed stock agreement within one pinned descriptor and rank."""
    observations = tuple(observations)
    cases_by_operand = {}
    for item in observations:
        require_sha(item.operands_sha256)
        require_sha(item.output_sha256)
        if (type(item.case.rows) is not int or type(item.case.owner) is not int
                or not 0 <= item.case.owner < item.case.rows):
            raise DiagnosticError("invalid stock geometry")
        cases = cases_by_operand.setdefault(item.operands_sha256, {})
        if item.case in cases:
            raise DiagnosticError("duplicate stock geometry for the same operands")
        cases[item.case] = item.output_sha256
    if len(observations) < 2:
        return "insufficient-evidence"
    if any(len(set(cases.values())) > 1 for cases in cases_by_operand.values()):
        return "stock-inconsistent"
    if len(cases_by_operand) != 1:
        return "unmatched-operands"
    return "stock-consistent-in-observed-cases"


def assess_exact_reference(stock, canonical, independent, *, min_cases=2):
    """Check matched exact evidence without changing the stock target contract.

    All arms are keyed by the same physical case and focal operand fingerprint.
    Independent output hashes must use the same byte encoding as the candidate.
    """
    if type(min_cases) is not int or min_cases < 2:
        raise DiagnosticError("exact reference needs at least two geometries")

    def index(observations):
        by_case = {}
        for entry in observations:
            key = (entry.case, entry.operands_sha256)
            if key in by_case:
                raise DiagnosticError("duplicate exact reference case")
            by_case[key] = entry.output_sha256
        return by_case

    stock, canonical, independent = tuple(stock), tuple(canonical), tuple(independent)
    stock_class = classify_stock(stock)
    candidate_class = classify_stock(canonical)
    independent_class = classify_stock(independent)
    stock_by_case, candidate_by_case, independent_by_case = map(index, (stock, canonical, independent))
    if stock_by_case.keys() != candidate_by_case.keys() or stock_by_case.keys() != independent_by_case.keys():
        raise DiagnosticError("reference arms did not compare the same cases and operands")
    counts = {}
    for _, operand in stock_by_case:
        counts[operand] = counts.get(operand, 0) + 1
    if not counts or min(counts.values()) < min_cases:
        raise DiagnosticError("incomplete exact reference panel")
    return {
        "cases": len(stock_by_case),
        "distinct_operands": len(counts),
        "stock_class": stock_class,
        "canonical_geometry_exact": candidate_class != "stock-inconsistent",
        "independent_geometry_exact": independent_class != "stock-inconsistent",
        "canonical_versus_independent_differing_cases": sum(
            candidate_by_case[key] != independent_by_case[key] for key in stock_by_case),
        "canonical_versus_stock_differing_cases": sum(
            candidate_by_case[key] != stock_by_case[key] for key in stock_by_case),
    }


@dataclass(frozen=True)
class TargetObservation:
    case: str
    surface: str
    history_sha256: str
    output_sha256: str


def assess_target_fidelity(required, stock, candidate):
    """Compare stock and candidate on declared downstream surfaces and histories.

    This reports observed evidence. Dispatch, observer fidelity and applicability
    still need their own controls before a policy can be qualified.
    """
    required = tuple(required)

    def valid_key(key):
        return (isinstance(key, tuple) and len(key) == 2
                and all(isinstance(part, str) and part for part in key))

    if not required or not all(valid_key(key) for key in required) or len(set(required)) != len(required):
        raise DiagnosticError("invalid target coverage declaration")
    required = set(required)

    def index(observations):
        result = {}
        for row in observations:
            key = row.case, row.surface
            if not valid_key(key) or key not in required or key in result:
                raise DiagnosticError("unexpected or duplicate target observation")
            require_sha(row.history_sha256)
            require_sha(row.output_sha256)
            result[key] = row
        return result

    a, b = index(stock), index(candidate)
    compared, mismatches, missing, unmatched = [], [], [], []
    for key in sorted(required):
        if key not in a or key not in b:
            missing.append(key)
        elif a[key].history_sha256 != b[key].history_sha256:
            unmatched.append(key)
        else:
            compared.append(key)
            if a[key].output_sha256 != b[key].output_sha256:
                mismatches.append(key)
    return dict(compared=compared, mismatches=mismatches, missing=missing, unmatched_history=unmatched,
                preserves_target=False if mismatches else None if missing or unmatched else True)


def selector_budget_coverage(visible_counts, *, token_budget, compression_ratio):
    """Count rows where visible groups exceed the native selector budget."""
    if (type(token_budget) is not int or type(compression_ratio) is not int
            or min(token_budget, compression_ratio) <= 0 or token_budget % compression_ratio):
        raise DiagnosticError("invalid compressed selector budget")
    counts = tuple(visible_counts)
    if not counts or any(type(count) is not int or count < 0 for count in counts):
        raise DiagnosticError("invalid selector visibility counts")
    group_budget = token_budget // compression_ratio
    return dict(token_budget=token_budget, compression_ratio=compression_ratio,
                group_budget=group_budget, largest_visible_groups=max(counts),
                covered_rows=len(counts), competitive_rows=sum(count > group_budget for count in counts))


def selector_cutoff_margin(scores, selected, *, group_budget):
    """Measure the weakest selected score against the strongest rejected score."""
    scores, selected = tuple(scores), tuple(selected)
    if (type(group_budget) is not int or group_budget <= 0 or not 0 < len(scores) <= 32768
            or any(type(score) not in (float, int) or not isfinite(score) for score in scores)):
        raise DiagnosticError("invalid selector cutoff scores or budget")
    if (len(selected) != min(group_budget, len(scores))
            or any(type(index) is not int or not 0 <= index < len(scores) for index in selected)
            or len(set(selected)) != len(selected)):
        raise DiagnosticError("invalid selector cutoff membership")
    if len(scores) <= group_budget:
        return dict(competitive=False, margin=None)
    selected_set = set(selected)
    weakest = min(scores[index] for index in selected_set)
    strongest = max(score for index, score in enumerate(scores) if index not in selected_set)
    if weakest < strongest:
        raise DiagnosticError("native membership is inconsistent with score ranking")
    return dict(competitive=True, margin=weakest - strongest,
                weakest_selected=weakest, strongest_rejected=strongest)
