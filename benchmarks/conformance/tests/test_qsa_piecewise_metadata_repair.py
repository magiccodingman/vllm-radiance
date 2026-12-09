from pathlib import Path
import runpy

import pytest

from qwen_r9700_lab.invariance_screen import TargetObservation


SOURCE = Path(__file__).parents[1] / "native/stock_order/assess_qsa_piecewise_metadata_repair.py"


@pytest.mark.parametrize(("fault", "expected"), [(None, True), ("width", False), ("scores", False), ("mode", False)])
def test_qsa_piecewise_metadata_repair_requires_exact_candidate_domain(monkeypatch, fault, expected):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    check = runpy.run_path(str(SOURCE))["check"]
    geometry = dict(position=12303, scheduled_position=12303, sequence_length=12304,
                    visible=3076, columns=3076, backend="triton", max_seq_len=12304,
                    table_capacity=4096, finite_visible_scores=3076, invalid_visible_pages=0)
    candidate = dict(geometry)
    if fault == "width":
        candidate.update(columns=45, max_seq_len=177)
    row = dict(eager=geometry, piecewise=candidate,
               key_groups=dict(compared=3076, differing=0),
               score_groups=dict(compared=3076, differing=int(fault == "scores")))
    receipt = {"waves": {"baseline": {"mode": "NONE" if fault == "mode" else "PIECEWISE",
                                      "cases": {"timestamp": {"token": True}}}}}
    observations = [TargetObservation("timestamp", "logits", "a" * 64, "b" * 64)]
    monkeypatch.setitem(check.__globals__, "assess", lambda *args: receipt)
    monkeypatch.setitem(check.__globals__, "compare_selectors", lambda *args: {"0": {"timestamp": row}})
    monkeypatch.setitem(check.__globals__, "verifier_observations", lambda *a, **k: (observations, {}))
    assert check(Path("eager"), Path("piecewise"), Path("passive"))["passed"] is expected
