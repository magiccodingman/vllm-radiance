from pathlib import Path
import runpy

from qwen_r9700_lab.invariance_screen import TargetObservation


SOURCE = Path(__file__).parents[1] / "native/stock_order/assess_qsa_piecewise_verifier.py"


def test_first_decision_compares_identical_history_only(monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    compare = runpy.run_path(str(SOURCE))["compare"]
    surfaces = ("head-rank0", "head-rank1", "logits-rank0")

    def observations(root, passive, *, selector_required):
        captured = root == Path("piecewise")
        rows = [TargetObservation(f"case:position{pos}", surface,
                                  ("b" if captured and pos == 101 else "a") * 64,
                                  ("d" if captured else "c") * 64)
                for pos in (100, 101) for surface in surfaces]
        return rows, {(row.case, row.surface): "torch.float32" for row in rows}

    monkeypatch.setitem(compare.__globals__, "verifier_observations", observations)
    monkeypatch.setitem(compare.__globals__, "assess", lambda *args: {"matched": True})
    result = compare(Path("eager"), Path("piecewise"), Path("old-eager"), Path("old-piecewise"))
    assert result["first_decisions"]["case"] == dict(position=100, changed=list(surfaces))
    assert len(result["full_history_fidelity"]["mismatches"]) == 3
    assert len(result["full_history_fidelity"]["unmatched_history"]) == 3
