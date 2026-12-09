import json
from pathlib import Path

import pytest


def test_graph_cache_scope_requires_full_replay_for_every_owner(tmp_path, monkeypatch):
    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "bin"))
    from run_qwen4_hostkv_repeatability import build_graph_scope, graph_scope_gate

    owners, plan = build_graph_scope([[1, 2], [3]], ("device-a", "host-a"), 1, 17)
    assert len(owners) == len(plan) == 4
    rows = [[owner, index, start, start, end]
            for index, (owner, (start, end)) in enumerate(plan.items())]
    frame = dict(rows=rows, selected=4, graph_mode="FULL")

    def write(rank, event):
        (tmp_path / f"ie023-natural-rank{rank}.jsonl").write_text(json.dumps(event) + "\n")

    write(0, frame)
    write(1, frame)
    assert graph_scope_gate(tmp_path, owners.values())["passed"]
    write(1, dict(frame, graph_mode="NONE"))
    assert not graph_scope_gate(tmp_path, owners.values())["passed"]
    write(0, dict(frame, selected=3))
    with pytest.raises(ValueError, match="mask count"):
        graph_scope_gate(tmp_path, owners.values())
