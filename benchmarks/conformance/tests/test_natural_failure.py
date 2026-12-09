import json

import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError, authenticate
from qwen_r9700_lab.natural_failure import build_witness


def receipt(path, *, duplicate=False, missing=False, changed=False):
    waves = []
    for arm in ("device-a", "device-b"):
        waves.append({
            "arm": arm, "repeat": 0, "peak_request_count": 2,
            "preemptions": 0, "external_hits": 0, "load_bytes": 0,
            "sample_errors": [], "primer_ids": [[1], [2]], "outputs": [
                {"ids": [3, 5 if changed and arm == "device-a" else 4],
                 "text": "fixture", "finish": "length", "cached": 8},
                {"ids": [7], "text": "peer", "finish": "length", "cached": 8},
            ],
        })
    rows = waves[:1] if missing else waves
    path.write_text("\n".join(map(json.dumps, rows + rows[:1] if duplicate else rows)))
    return path


def test_seal_selects_first_failure_and_preserves_peer(tmp_path):
    a = receipt(tmp_path / "a")
    b = receipt(tmp_path / "b", changed=True)
    result = build_witness(a, b, "a" * 64)
    authenticate(result)
    first = result["failures"][0]
    assert first["first_differing_committed_index"] == 1
    assert first["common_generated_prefix"] == [3]
    assert first["right_peer_completions"] == [[3, 5], [7]]
    assert {x["comparison"] for x in result["failures"]} == {"target_vs_verifier", "verifier_repeatability"}
    result["failures"][0]["common_generated_prefix"] = [0]
    with pytest.raises(DiagnosticError):
        authenticate(result)


@pytest.mark.parametrize("kwargs", [{"duplicate": True}, {"missing": True}])
def test_reject_missing_or_duplicate_waves(tmp_path, kwargs):
    a = receipt(tmp_path / "a")
    b = receipt(tmp_path / "b", **kwargs)
    with pytest.raises(DiagnosticError):
        build_witness(a, b, "a" * 64)
