import json
from pathlib import Path

from qwen_r9700_lab.natural_telemetry import SCHEDULE


def test_arrival_sweep_rejects_prefill_with_same_row_count(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from assess_passive_moe import ARRIVAL_SWEEP, select_arrival_case

    row = {"request": "cmpl-ie004-focal-001122aa", "before": 18, "scheduled": 4, "drafts": 3}
    companion = dict(row, request="cmpl-ie004-peer-00abcdef")
    for label, drafted in zip(ARRIVAL_SWEEP, (0, 3, 3), strict=True):
        (tmp_path / f"{label}.json").write_text(json.dumps([{"key": "focal"}]))
        (tmp_path / f"{label}.log").write_text(SCHEDULE + repr([row, dict(companion, drafts=drafted)]))
    selected, receipts = select_arrival_case(tmp_path, 19)
    assert selected == ARRIVAL_SWEEP[1]
    assert receipts[ARRIVAL_SWEEP[0]]["total_rows"] == 8
    assert receipts[ARRIVAL_SWEEP[0]]["width3_owners"] == 1
