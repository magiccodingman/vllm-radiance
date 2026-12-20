from pathlib import Path
import runpy

import pytest


SOURCE = Path(__file__).parents[1] / "native/stock_order/assess_cached_qsa_graph_coverage.py"


@pytest.mark.parametrize("fault", (None, "rank", "mode", "missing"))
def test_cached_qsa_graph_audit_requires_rank_and_committed_mode(monkeypatch, fault):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    assess = runpy.run_path(str(SOURCE))["assess"]

    def rows(root, name):
        if name == "held-width3.json":
            return [dict(label="swap", outputs=[dict(case="key", owner="key-id", committed=3)])]
        mode = "NONE" if fault == "mode" or (fault == "rank" and "rank1" in name) else "FULL"
        positions = [100] if fault == "missing" else [100, 101, 102]
        return [dict(graph_mode=mode, batch=len(positions), selected=len(positions),
                     rows=[["key-id", slot, pos, 100, 104] for slot, pos in enumerate(positions)])]

    monkeypatch.setitem(assess.__globals__, "rows", rows)
    verifier = {"fidelity": {"compared": [[f"swap:key:position{pos}", "logits-rank0"]
                                          for pos in range(99, 102)]}}
    if fault:
        with pytest.raises(ValueError, match="differ between ranks|exclusive FULL"):
            assess(Path("run"), verifier)
    else:
        result = assess(Path("run"), verifier)
        assert result["cases"]["swap:key"]["full_decode_decisions"] == 2
        assert result["cases"]["swap:key"]["extra_decode_positions"] == 1
