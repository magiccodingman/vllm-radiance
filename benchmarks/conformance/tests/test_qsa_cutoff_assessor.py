import runpy
from pathlib import Path

import pytest


ASSESSOR = Path(__file__).parents[1] / "native/stock_order/assess_qsa_cutoff_key_only.py"


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("empty", "nonempty uniquely identified outputs"),
        ("duplicate", "nonempty uniquely identified outputs"),
        ("missing-fingerprint", "fingerprint panel"),
        ("nan-margin", "margin is invalid"),
        ("owner", "logical owner custody"),
        ("query", "normalized query changed"),
        (None, None),
    ],
)
def test_qsa_cutoff_assessor(monkeypatch, fault, message):
    assess = runpy.run_path(str(ASSESSOR))["assess"]
    labels = ("baseline", "swap", "later-peer")
    output = dict(case="focal", history_sha256="history", cached=32,
                  window_start=32, committed=[7], exact=True)
    outputs = {"empty": [], "duplicate": [output, output]}.get(fault, [output])
    stock = dict(position=11976, visible=2994, budget=512, competitive=True,
                 margin=0.001, owner="stock-instance",
                 fingerprints={key: "stock" for key in
                               ("query", "key-bytes", "scores", "blocks", "selected")})
    candidate = dict(stock, owner="candidate-instance", fingerprints=dict(stock["fingerprints"]))
    candidate["fingerprints"]["scores"] = "changed"
    operation = dict(owner="candidate-instance", first=10880, span=1424, key_only=True,
                     query_preserved=True, key_sha256="ref", reference_key_sha256="ref",
                     implementation="cpu_direct_round", changes={"key": [11487]})
    if fault == "missing-fingerprint":
        del candidate["fingerprints"]["selected"]
    elif fault == "nan-margin":
        candidate["margin"] = float("nan")
    elif fault == "owner":
        operation["owner"] = "different-owner"
    elif fault == "query":
        candidate["fingerprints"]["query"] = "changed"

    def receipt_rows(root, name):
        if name == "held-width3.json":
            return [dict(label=label, outputs=outputs) for label in labels]
        if "span-causal" in name:
            return [operation] * len(labels)
        return [stock if root == Path("stock") else candidate] * len(labels)

    monkeypatch.setitem(assess.__globals__, "rows", receipt_rows)
    if message:
        with pytest.raises(ValueError, match=message):
            assess(Path("stock"), Path("candidate"), full_span=True)
    else:
        result = assess(Path("stock"), Path("candidate"), full_span=True)
        for cells in result.values():
            for cell in cells.values():
                assert not cell["exact"]["scores"]
                assert cell["exact"]["selected"]
                assert cell["observed_cached"]["focal"]["committed_exact"]


@pytest.mark.parametrize("fault", (None, "owner", "sampling"))
def test_natural_qsa_cutoff_binds_wire_to_selector(monkeypatch, fault):
    assess = runpy.run_path(str(ASSESSOR))["assess"]

    def receipt_rows(root, name):
        owner = f"natural-{root.name}"
        native_owner = f"{owner}-1234abcd"
        if name == "held-width3.json":
            outputs = [
                dict(case=case, owner=owner if case == "timestamp" else f"{owner}-peer",
                     prompt_sha256="prompt", cached=10880, committed=8,
                     token_sha256=root.name, text_sha256="text", finish="length",
                     sampling=dict(temperature=0.7, top_p=0.9,
                                   seed=7 if fault == "sampling" and root.name == "stock" else 8))
                for case in ("timestamp", "key")
            ]
            return [dict(label=label, outputs=outputs)
                    for label in ("baseline", "swap", "later-peer")]
        if "span-causal" in name:
            operation = dict(owner=native_owner, first=10880, span=1424, key_only=True,
                             query_preserved=True, key_sha256="ref", reference_key_sha256="ref",
                             implementation="cpu_direct_round", changes={"key": [11487]})
            return [operation] * 3
        if fault == "owner" and root.name == "stock":
            native_owner = "unrelated-request-1234abcd"
        observation = dict(owner=native_owner, position=11976, visible=2994,
                           budget=512, competitive=True, margin=0.001,
                           fingerprints={key: "same" for key in
                                         ("query", "key-bytes", "scores", "blocks", "selected")})
        if "selector-prefill" in name:
            return [dict(observation, shapes={"rows": rows}) for rows in (2846, 2846, 2853)]
        return [observation] * 3

    monkeypatch.setitem(assess.__globals__, "rows", receipt_rows)
    if fault:
        message = {"owner": "natural focal request", "sampling": "sampling configuration changed"}
        with pytest.raises(ValueError, match=message[fault]):
            assess(Path("stock"), Path("candidate"), full_span=True, natural=True)
    else:
        result = assess(Path("stock"), Path("candidate"), full_span=True, natural=True)
        wire = result["0"]["baseline"]["observed_cached"]["timestamp"]
        assert not wire["token_exact"]
        assert wire["text_exact"]
