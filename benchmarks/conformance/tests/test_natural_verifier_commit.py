import json
from pathlib import Path
import runpy
from types import SimpleNamespace


SOURCE = Path(__file__).parents[1] / "native/stock_order/capture_natural_verifier.py"


def test_committed_verifier_receipt_excludes_losing_draft_rows(monkeypatch, tmp_path):
    write_committed = runpy.run_path(str(SOURCE))["write_committed"]
    monkeypatch.setitem(write_committed.__globals__, "DESTINATION", tmp_path)

    def tensor_list(value):
        return SimpleNamespace(tolist=lambda: value)

    sampler = SimpleNamespace(num_sampled=tensor_list([1, 2]),
                              sampled_token_ids=tensor_list([[15, -1], [21, 22]]))
    pending = [
        ("logits", 0, 0, 0, dict(position=10, owner="first")),
        ("logits", 0, 0, 1, dict(position=11, owner="first")),
        ("logits", 0, 1, 1, dict(position=11, owner="second")),
        ("head", 1, 1, 1, dict(position=11, owner="second")),
    ]
    write_committed(pending, sampler)
    assert [json.loads(row) for row in (tmp_path / "gdn-natural-logits-rank0.jsonl").open()] == [
        dict(position=10, owner="first", emitted=15),
        dict(position=11, owner="second", emitted=22),
    ]
    assert json.loads((tmp_path / "gdn-natural-head-rank1.jsonl").read_text()) == dict(
        position=11, owner="second", emitted=22)
