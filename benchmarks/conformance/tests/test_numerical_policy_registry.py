from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.numerical_policy_registry import Geometry, PolicyRegistry, Qualification


def test_policy_registry_rejects_unqualified_shapes_and_baseline_changes():
    geometry = Geometry("qwen4-moe", "gdn-out", "a" * 64, "stock-m1", "bf16", 2, 8, ((8, 32), (48, 32)))
    passed = Qualification(geometry, "measured-kernel-symbol", "b" * 64, True, True)
    registry = PolicyRegistry([passed])
    assert registry.require(geometry, passed.native_dispatch) == passed
    for change in ({"rows": 9}, {"tensor_parallel": 1}, {"architecture": "qwen3.8-dense"},
                   {"execution_sha256": "c" * 64}, {"policy": "library-m1"}):
        with pytest.raises(DiagnosticError):
            registry.require(replace(geometry, **change), passed.native_dispatch)
    with pytest.raises(DiagnosticError, match="dispatch"):
        registry.require(geometry, "different-kernel")
    with pytest.raises(DiagnosticError, match="target-preserving"):
        PolicyRegistry([replace(passed, preserves_target=False)]).require(geometry, passed.native_dispatch)
    with pytest.raises(DiagnosticError, match="ambiguous"):
        PolicyRegistry([passed, passed])


def test_live_tp1_gdn_projection_contract_does_not_imply_target_preservation():
    evidence = Path(__file__).parents[2] / "results" / "20261207-ie-025"
    replay = json.loads((evidence / "gdn-full-width-authentic-replay.json").read_text())
    path = evidence / "gdn-full-width-live-m8-holdout.json"
    raw = path.read_bytes()
    serving = json.loads(raw)
    devices = replay["devices"]
    assert len(devices) == 2
    dispatches = {device["symbol"] for device in devices}
    assert len(dispatches) == 1
    dispatch, = dispatches
    cells = [cell for device in devices for layer in device["heldout"]
             for cell in layer["cells"] if cell["rows"] == 8]
    assert len(cells) == 12 and all(cell["stock_m1_mismatches"] == 0 for cell in cells)
    assert serving["image"] == replay["image"]
    assert len(serving["results"]) == 2
    logits = [result["raw"]["logits"] for result in serving["results"].values()]
    assert all(x["stock_repeat_exact"] and x["candidate_repeat_exact"] for x in logits)
    assert all(x["changed_positions"] == list(range(7, 15)) for x in logits)
    geometry = Geometry("qwen4-moe", "gdn-out", serving["image"].removeprefix("sha256:"),
                        "stock-m1", "bf16", 1, 8, ((8, 4096), (2048, 4096)))
    entry = Qualification(geometry, dispatch, sha256(raw).hexdigest(),
                          geometry_invariant=True, preserves_target=False)
    with pytest.raises(DiagnosticError, match="target-preserving"):
        PolicyRegistry([entry]).require(geometry, dispatch)
