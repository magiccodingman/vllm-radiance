"""Exercise the causal substitution's logical ownership guards on CPU."""

import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("row,owner,position", [
    (24, "request-a", 10903),
    (23, "request-b", 10903),
    (23, "request-a", 10904),
])
def test_k_substitution_rejects_unmatched_logical_row(monkeypatch, row, owner, position):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from qsa_k_causal import authenticate_row

    mapping = {23: ("request-a", 10903), 24: ("request-a", 10904)}
    authenticate_row(mapping, "request-a", 23, 10903)
    with pytest.raises(ValueError, match="logical custody"):
        authenticate_row(mapping, owner, row, position)


@pytest.mark.parametrize("expected_position", [10994, 11049, 11300, 11487, 11513])
def test_selector_reference_rejects_other_positions(monkeypatch, expected_position):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from qsa_k_causal import authenticate_row

    other_position = 11513 if expected_position == 11487 else 11487
    mapping = {23: ("request-a", expected_position), 49: ("request-a", other_position)}
    authenticate_row(mapping, "request-a", 23, expected_position, expected_position=expected_position)
    with pytest.raises(ValueError, match="logical custody"):
        authenticate_row(mapping, "request-a", 49, other_position, expected_position=expected_position)


@pytest.mark.parametrize("value", ["", "-1", "11428,11428", "0,1,2,3,4,5,6,7,8"])
def test_prefill_boundary_position_scope_is_bounded(monkeypatch, value):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from graph_layer_receipt import prefill_focus_positions

    assert prefill_focus_positions("11428") == (11428,)
    assert prefill_focus_positions("11428,11431,11463,11585,12200") == (
        11428, 11431, 11463, 11585, 12200,
    )
    with pytest.raises(ValueError):
        prefill_focus_positions(value)


@pytest.fixture
def sealed_k_serving_pair(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from qsa_fresh_witness import compare_serving

    wire = json.dumps({"choice": {"token_ids": [17, 29]}, "usage": {"prompt_tokens": 128}})
    frozen = tmp_path / "frozen.json"
    frozen.write_text(wire)
    contract = {"input": "input", "weight": "weight", "stock": "stock",
                "canonical": "qk-reference", "canonical_k": "k-reference"}
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps(contract))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    captures = tmp_path / "captures"
    captures.mkdir()
    journal = []
    for arm in ("off", "on"):
        (tmp_path / f"{arm}.json").write_text(wire)
        (tmp_path / f"{arm}.owner").write_text(arm)
        journal.extend([{"owner": arm, "position": 127, "consumed": 3},
                        {"owner": arm, "position": 128, "consumed": 17}])
    for kind in ("head", "logits"):
        (evidence / f"gdn-natural-{kind}-rank0.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in journal)
        )
    receipt = captures / "qsa-fresh-canonical-result.json"
    receipt.write_text(json.dumps({
        "verified": contract, "mode": "k-only", "changed_q": 0, "changed_k": 3,
        "stock_q_sha256": "stock-q", "applied_q_sha256": "stock-q",
        "applied_k_sha256": "k-reference",
    }))
    return lambda: compare_serving(tmp_path, frozen, seal), receipt


def test_k_only_serving_assessment_accepts_exact_owned_controls(sealed_k_serving_pair):
    assess, _ = sealed_k_serving_pair
    result = assess()
    assert result["exact_visible_response"]
    assert all(stream["exact"] and stream["emitted_coverage"] == [2, 2]
               for stream in result["streams"].values())


@pytest.mark.parametrize("field,value", [
    ("mode", "qk"),
    ("changed_q", 1),
    ("changed_k", 0),
    ("applied_q_sha256", "different-q"),
    ("applied_k_sha256", "different-k"),
])
def test_k_only_serving_assessment_rejects_invalid_substitution(sealed_k_serving_pair, field, value):
    assess, receipt = sealed_k_serving_pair
    operation = json.loads(receipt.read_text())
    operation[field] = value
    receipt.write_text(json.dumps(operation))
    with pytest.raises(ValueError, match="isolated K change"):
        assess()


@pytest.fixture
def sealed_tp2_selector_pair(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from qsa_fresh_witness import compare_tp2_selector_pair

    contracts = {}
    orderings = {"focal-first": ("focal", "peer"), "focal-last": ("peer", "focal")}
    stock_hash, canonical_hash, query_hash = "a" * 64, "b" * 64, "c" * 64
    for arm in ("off", "stock", "active"):
        root = tmp_path / arm
        (root / "captures").mkdir(parents=True)
        (root / "evidence").mkdir()
        journal = []
        for order, names in orderings.items():
            stem = root / "captures" / f"qsa-pair-{order}-rank1"
            fixture = stem.with_suffix(".pt")
            fixture.touch(mode=0o600)
            wires, captures, spans = {}, [], {}
            for offset, name in enumerate(names):
                owner = f"{arm}-{order}-{name}"
                first = offset * 128
                wires[name] = dict(owner=owner, usage={"prompt_tokens": 128},
                                   choice={"token_ids": list(range(8)), "text": "example",
                                           "logprobs": None, "finish_reason": "length"})
                journal.extend(dict(owner=owner, position=127 + step, consumed=step - 1)
                               for step in range(8))
                captures.append(dict(start=first, stop=first + 128,
                                     input_sha256=stock_hash, stock_sha256=stock_hash))
                groups = [stock_hash] * 32
                if arm == "active" and name == "focal" and order == "focal-last":
                    groups[21] = canonical_hash
                spans[owner] = dict(start=first, stop=first + 128, query_sha256=query_hash,
                                    selected_sha256=stock_hash, compressed_groups_sha256=groups)
            (root / f"{order}-wire.json").write_text(json.dumps(wires))
            stem.with_suffix(".json").write_text(json.dumps(dict(
                label=order, rows=256, layer=19, rank=1, weight_sha256=stock_hash, spans=captures)))
            stem.with_name(stem.name + "-selector.json").write_text(json.dumps(dict(
                label=order, rank=1, ratio=4, cache_dtype="torch.bfloat16", spans=spans)))
            if arm == "active":
                stem.with_name(stem.name + "-intervention.json").write_text(json.dumps(dict(
                    label=order, rows=256, rank=1, mode="k-only", canonical_sha256=canonical_hash,
                    stock_sha256=stock_hash, applied_q_sha256=query_hash,
                    applied_k_sha256=canonical_hash, changed_k=1)))
                contracts[order] = dict(canonical_sha256=canonical_hash, stock_sha256=stock_hash,
                                        stock_q_sha256=query_hash, canonical_k_sha256=canonical_hash,
                                        spans=[{"changed_k": 1}])
        raw = "".join(json.dumps(row) + "\n" for row in journal)
        for kind in ("head-rank1", "logits-rank0"):
            (root / "evidence" / f"gdn-natural-{kind}.jsonl").write_text(raw)
    return (
        lambda: compare_tp2_selector_pair(tmp_path / "stock", tmp_path / "active",
                                          tmp_path / "off", contracts, rank=1),
        tmp_path,
    )


def test_tp2_selector_assessment_localizes_page_group(sealed_tp2_selector_pair):
    assess, _ = sealed_tp2_selector_pair
    cases = assess()
    assert cases["focal-first"]["selector"]["focal"]["changed_groups"] == []
    focal_last = cases["focal-last"]["selector"]["focal"]
    assert focal_last["changed_groups"] == [21]
    assert focal_last["selected_exact"]


@pytest.mark.parametrize("field,value,error", [
    ("query_sha256", "d" * 64, "changed the normalized query"),
    ("compressed_groups_sha256", ["a" * 64] * 31, "incomplete compressed groups"),
    ("start", 64, "span moved"),
])
def test_tp2_selector_assessment_rejects_invalid_scope(sealed_tp2_selector_pair, field, value, error):
    assess, root = sealed_tp2_selector_pair
    path = root / "active/captures/qsa-pair-focal-last-rank1-selector.json"
    trace = json.loads(path.read_text())
    trace["spans"]["active-focal-last-focal"][field] = value
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match=error):
        assess()


def test_tp2_selector_assessment_rejects_observer_stock_wire_drift(sealed_tp2_selector_pair):
    assess, root = sealed_tp2_selector_pair
    path = root / "stock/focal-last-wire.json"
    wire = json.loads(path.read_text())
    wire["focal"]["choice"]["text"] = "observer changed this"
    path.write_text(json.dumps(wire))
    with pytest.raises(ValueError, match="observer changed frozen stock wire"):
        assess()


def test_tp2_score_assessment_preserves_previous_selector_contract(sealed_tp2_selector_pair):
    from qsa_fresh_witness import compare_tp2_score_pair

    assess, root = sealed_tp2_selector_pair
    previous = assess()
    for arm in ("stock", "active"):
        for order in ("focal-first", "focal-last"):
            captures = root / arm / "captures"
            trace = json.loads((captures / f"qsa-pair-{order}-rank1-selector.json").read_text())
            spans = {}
            for owner in trace["spans"]:
                hashes = ["a" * 64] * 128
                if owner == "active-focal-last-focal":
                    hashes[87] = "b" * 64
                spans[owner] = dict(visible=[(pos + 1) // 4 for pos in range(128)],
                                    scores_sha256=hashes)
            (captures / f"qsa-pair-{order}-rank1-scores.json").write_text(json.dumps(
                dict(rank=1, label=order, spans=spans)))
    contracts = {order: dict(canonical_sha256="b" * 64, stock_sha256="a" * 64,
                             stock_q_sha256="c" * 64, canonical_k_sha256="b" * 64,
                             spans=[{"changed_k": 1}]) for order in previous}
    args = (root / "stock", root / "active", root / "off", contracts)
    result = compare_tp2_score_pair(*args, previous, rank=1)
    assert result["focal-last"]["scores"]["focal"]["changed_positions"] == [87]
    assert result["focal-last"]["selector"]["focal"]["selected_exact"]
    with pytest.raises(ValueError, match="changed earlier selector"):
        compare_tp2_score_pair(*args, {}, rank=1)
    path = root / "active/captures/qsa-pair-focal-last-rank1-scores.json"
    trace = json.loads(path.read_text())
    trace["spans"]["active-focal-last-focal"]["visible"][87] -= 1
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="visible-column coverage"):
        compare_tp2_score_pair(*args, previous, rank=1)
