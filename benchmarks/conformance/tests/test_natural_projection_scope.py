import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("late_rank_mismatch", [False, True])
def test_fixed_scope_survives_responses_and_rank_gate(tmp_path, monkeypatch, late_rank_mismatch):
    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "bin"))
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    import run_natural_panel as panel

    captures = tmp_path / "captures"
    captures.mkdir()
    marker = captures / "ie023-natural.json"
    seen = []
    marker_versions = []

    def request(_method, _url, body, *, timeout):
        scopes = json.loads(marker.read_text())
        marker_versions.append(scopes)
        owner = body["request_id"]
        seen.append(owner)
        assert scopes[owner] == [len(body["prompt"]), len(body["prompt"]) + 35]
        for rank in range(2):
            with (captures / f"ie023-natural-rank{rank}.jsonl").open("a") as stream:
                rows = [[owner, 0, len(body["prompt"]) + (late_rank_mismatch and rank == 1)]]
                print(json.dumps(dict(batch=4, selected=4, rows=rows)), file=stream)
        return {}

    monkeypatch.setattr(panel, "PROMPTS", {"one": [7], "two": [8, 9]})
    monkeypatch.setattr(panel, "TRIALS", range(1))
    monkeypatch.setattr(panel, "request_json", request)
    monkeypatch.setattr(panel, "drained_sizes", lambda paths: None)
    monkeypatch.setattr(panel, "compare", lambda args: 0)
    if late_rank_mismatch:
        with pytest.raises(ValueError, match="unequal across ranks"):
            panel.capture(tmp_path, "width3")
    else:
        assert panel.capture(tmp_path, "width3") == 0

    assert len(seen) == 2
    assert marker_versions[0] == marker_versions[1] == json.loads(marker.read_text())
    assert set(marker_versions[0]) == set(seen)
