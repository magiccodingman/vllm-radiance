"""Fail closed when a candidate HC-up run loses custody of the observed operand."""
from copy import deepcopy
from pathlib import Path

import pytest


EVIDENCE_TOOLS = Path(__file__).resolve().parents[2] / "results" / "20261208-ie-026"


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(EVIDENCE_TOOLS))
    from assess_layer3_hc_readback import check_frozen_inputs

    stages = ("combined", "normalized", "down", "silu", "up", "output")
    frozen = [{"stage": "combine-" + stage, "rank": 0, "history": ["digest"]} for stage in stages]
    frozen[3]["replay"] = {"sha256": "operand", "shape": [2292, 256], "focal_start": 128}
    return check_frozen_inputs, deepcopy(frozen), frozen


def test_readback_accepts_hash_only_control_and_measures_changed_output(panel):
    check, candidate, frozen = panel
    del candidate[3]["replay"]
    candidate[-1]["history"] = ["intervened"]
    check("layer4-mlp", candidate, frozen)


@pytest.mark.parametrize("defect", ["position", "shape", "digest", "missing-stage", "history", "rank"])
def test_rejects_broken_operand_chain(panel, defect):
    check, candidate, frozen = panel
    if defect == "missing-stage":
        del candidate[1]
    elif defect == "history":
        candidate[1]["history"] = ["wrong"]
    elif defect == "rank":
        candidate[1]["rank"] = 1
    else:
        field = {"position": "focal_start", "shape": "shape", "digest": "sha256"}[defect]
        candidate[3]["replay"][field] = None
    with pytest.raises(ValueError):
        check("layer4-mlp", candidate, frozen)
