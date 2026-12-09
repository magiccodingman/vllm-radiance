"""Protect held-out receipt custody and guard against false exact passes."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "native/stock_order/assess_projection_placement.py"
EVIDENCE = ROOT.parent / "results/20261207-ie-025"
BASELINE = EVIDENCE / "shared-family-heldout-repacked.json"
TRIAL = EVIDENCE / "shared-family-mhm-repacked.json"


def check(trial, *flags):
    return subprocess.run([sys.executable, str(GATE), str(BASELINE), str(trial), *flags],
                          capture_output=True, text=True)


def test_exact_gate_rejects_placement_stable_candidate():
    result = check(TRIAL, "--require-exact", "group2")
    assert result.returncode == 1
    assert json.loads(result.stdout)["verdict"]["group2"] == {
        "invariant": True, "reference_exact": False, "graph_exact": True,
        "single_row_exact": True, "passed": False,
    }


def test_gate_rejects_mismatched_operand(tmp_path):
    raw = json.loads(TRIAL.read_text())
    next(iter(raw["devices"].values()))[0]["input_sha256"] = "0" * 64
    tampered = tmp_path / "changed.json"
    tampered.write_text(json.dumps(raw))
    result = check(tampered)
    assert result.returncode == 1
    assert "operand, reference or stock drift" in result.stderr


def test_gate_rejects_duplicate_observation(tmp_path):
    raw = json.loads(TRIAL.read_text())
    rows = next(iter(raw["devices"].values()))
    rows.append(rows[0])
    tampered = tmp_path / "duplicated.json"
    tampered.write_text(json.dumps(raw))
    result = check(tampered)
    assert result.returncode == 1
    assert "incomplete or duplicate cells" in result.stderr


def test_gate_rejects_owner_drift_at_unchanged_total(tmp_path):
    raw = json.loads(TRIAL.read_text())
    row = next(iter(raw["devices"].values()))[0]
    first, second = row["stock_placement_differences"]
    row["stock_placement_differences"] = [first - 1, second + 1]
    mutated = tmp_path / "owner-drift.json"
    mutated.write_text(json.dumps(raw))
    result = check(mutated)
    assert result.returncode == 1
    assert "frozen placement contradiction missing" in result.stderr


def test_gate_can_accept_exact_candidate_and_reject_broken_graph(tmp_path):
    raw = json.loads(TRIAL.read_text())
    for rows in raw["devices"].values():
        for row in rows:
            candidate = row["variants"]["group2"]
            candidate["reference_differences"] = [0, 0]
            candidate["swapped_reference_differences"] = [0, 0]
    modified = tmp_path / "synthetic-control.json"
    modified.write_text(json.dumps(raw))
    assert check(modified, "--require-exact", "group2").returncode == 0

    next(iter(raw["devices"].values()))[0]["variants"]["group2"]["graph"]["changed_exact"] = False
    modified.write_text(json.dumps(raw))
    result = check(modified, "--require-exact", "group2")
    assert result.returncode == 1
    verdict = json.loads(result.stdout)["verdict"]["group2"]
    assert verdict["reference_exact"] is True
    assert verdict["graph_exact"] is False
