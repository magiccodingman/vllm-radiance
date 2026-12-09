"""Exercise the scheduler's paired diagnostic owner contract on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_corrected_natural_pair_is_admitted_in_manifest_order(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    import paired_admission

    owners = ["ie023-" + "a" * 32, "ie023-" + "b" * 32]
    plan = tmp_path / "admission.json"
    plan.write_text(json.dumps(owners))
    monkeypatch.setattr(paired_admission, "PLAN", plan)
    scheduler = SimpleNamespace(requests={})
    requests = [SimpleNamespace(request_id=f"cmpl-{owner}-001122aa", resumable=False)
                for owner in owners]
    received = []
    paired_admission.admit(scheduler, requests[1], received.append)
    assert received == []
    paired_admission.admit(scheduler, requests[0], received.append)
    assert received == requests


def test_truncated_natural_pair_fails_before_admission(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from paired_admission import validate_pair

    with pytest.raises(ValueError, match="invalid diagnostic admission pair"):
        validate_pair(["ie023-" + "a" * 24, "ie023-" + "b" * 32])
