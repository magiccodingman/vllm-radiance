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


def test_grouped_projection_admission_requires_one_marked_and_one_matching_peer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from paired_admission import validate_pair

    marked = "ie026-mhm-check-7"
    peer = "grouped-peer-7"
    validate_pair([marked, peer])
    validate_pair([peer, marked])
    for invalid in ([marked, "grouped-peer-8"], [marked, "ie026-mhm-stock-7"],
                    [peer, "grouped-peer-8"], [marked, "ie023-" + "a" * 32]):
        with pytest.raises(ValueError, match="invalid diagnostic admission pair"):
            validate_pair(invalid)


def test_grouped_forced_history_admits_only_sibling_prompt_indices(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from paired_admission import validate_pair

    owner = "ie004-pair-" + "a" * 16
    validate_pair([owner + "-0", owner + "-1"])
    with pytest.raises(ValueError, match="invalid diagnostic admission pair"):
        validate_pair([owner + "-0", "ie004-pair-" + "b" * 16 + "-1"])
