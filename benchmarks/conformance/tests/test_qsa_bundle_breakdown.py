"""Timing receipts must account for the full operation before attribution."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native" / "stock_order"))
from assess_qsa_bundle_breakdown import summarize


def test_joint_projection_rejects_missing_and_invalid_counters():
    digests = ("input-input", "input-raw-q", "input-raw-k", "weight", "output-k", "output-q")
    phases = {
        f"{name}_{part}_ms": 1.0
        for name in digests
        for part in ("host_snapshot", "hash")
    }
    phases.update(lookup_ms=1, projection_host_ms=1, **{"peer-k_ms": 1, "peer-q_ms": 1},
                  key_receipt_ms=1, query_receipt_ms=1, total_ms=18)
    assert summarize(phases, joint=True)["output_hash"] == 2
    with pytest.raises(ValueError, match="do not match"):
        summarize(phases, joint=False)
    broken = phases.copy()
    del broken["output-q_hash_ms"]
    with pytest.raises(ValueError, match="do not match"):
        summarize(broken, joint=True)
    with pytest.raises(ValueError, match="invalid timing"):
        summarize(dict(phases, lookup_ms=float("nan")), joint=True)
    with pytest.raises(ValueError, match="overlap"):
        summarize(dict(phases, total_ms=17), joint=True)
