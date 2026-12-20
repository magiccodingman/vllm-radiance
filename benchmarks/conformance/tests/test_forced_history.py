import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError, digest
from qwen_r9700_lab.forced_history import ForcedHistory


def test_serial_and_batched_verification_align_to_one_history():
    h = ForcedHistory((2, 3), (4, 5, 6))
    assert h.sha256 == digest({"prefix": (2, 3), "forced_suffix": (4, 5, 6)})
    assert h.decisions([1, 2, 3], [3, 4, 5], 10) == [4, 5, 6]
    assert [h.decision(p, t, 10) for p, t in ((1, 3), (2, 4), (3, 5))] == [4, 5, 6]


@pytest.mark.parametrize(("positions", "ids"), [
    ([1, 2], [3]),
    ([1, 1], [3, 3]),
    ([1, 3], [3, 5]),
    ([1, 2], [3, 9]),
    ([4], [6]),
])
def test_missing_ambiguous_or_divergent_rows_fail_closed(positions, ids):
    with pytest.raises(DiagnosticError):
        ForcedHistory((2, 3), (4, 5, 6)).decisions(positions, ids, 10)


def test_out_of_vocabulary_decision_fails_closed():
    with pytest.raises(DiagnosticError):
        ForcedHistory((2, 3), (10,)).decision(1, 3, 10)


def test_native_sampler_mask_preserves_unrelated_requests():
    torch = pytest.importorskip("torch")
    from qwen_r9700_lab.forced_history import force_sampler_logits

    logits = torch.ones((4, 10))
    selected = force_sampler_logits(
        logits, [1, 2, 3, 4], [3, 4, 5, 6],
        [("forced", 0, 3), ("other", 3, 4)],
        {"forced": ForcedHistory((2, 3), (4, 5, 6))},
    )
    assert selected == 3
    assert logits[:3].argmax(dim=1).tolist() == [4, 5, 6]
    assert torch.isneginf(logits[:3]).sum() == 27
    assert torch.equal(logits[3], torch.ones(10))


def test_aligned_rows_validate_before_mutating():
    torch = pytest.importorskip("torch")
    from qwen_r9700_lab.forced_history import force_sampler_logits

    logits = torch.ones((2, 10))
    h = ForcedHistory((2, 3), (4, 5))
    with pytest.raises(DiagnosticError):
        force_sampler_logits(logits, [1, 2], [3, 9], [("a", 0, 1), ("b", 1, 2)], {"a": h, "b": h})
    assert torch.equal(logits, torch.ones_like(logits))


def test_forced_draft_starts_after_last_confirmed_native_commit():
    from qwen_r9700_lab.forced_history import forced_draft_row

    history = ForcedHistory((2, 3), (4, 5, 6, 7, 8))
    assert forced_draft_row(history, 1, 3, [4], 3, 10) == [5, 6, 7]
    assert forced_draft_row(history, 2, 4, [5, 6, 7], 3, 10) == [8, -1, -1]
    assert forced_draft_row(history, 5, 7, [8], 3, 10) == [-1, -1, -1]
    assert forced_draft_row(history, 0, 2, [], 3, 10) == [-1, -1, -1]


def test_rejected_or_wrong_commit_cannot_advance_history():
    from qwen_r9700_lab.forced_history import forced_draft_row

    with pytest.raises(DiagnosticError, match="did not commit"):
        forced_draft_row(ForcedHistory((2, 3), (4, 5, 6)), 1, 3, [4, 6], 2, 10)


def test_native_draft_bridge_replaces_only_the_forced_requests():
    torch = pytest.importorskip("torch")
    from qwen_r9700_lab.qwen4_forced_worker import NativeRows, replace_native_drafts

    rows = NativeRows(("a", "b"), (0, 3, 4), (1, 2, 3, 1), (3, 4, 5, 3))
    drafts = torch.full((2, 3), 9)
    sampled = torch.tensor([[4, 5, 6], [7, -1, -1]])
    count = replace_native_drafts(
        drafts, rows, {"a": ForcedHistory((2, 3), (4, 5, 6, 7, 8))},
        sampled, [3, 1], 10,
    )
    assert count == 1
    assert drafts.tolist() == [[7, 8, -1], [9, 9, 9]]


def test_native_request_id_uses_completion_index_and_engine_suffix():
    from qwen_r9700_lab.qwen4_forced_worker import diagnostic_request_key

    assert diagnostic_request_key("cmpl-ie004-0123456789abcdef-0-abcdef34") == "0123456789abcdef"
    assert diagnostic_request_key("cmpl-normal-0-abcdef34") is None
    with pytest.raises(DiagnosticError):
        diagnostic_request_key("cmpl-ie004-0123456789abcdef-1-abcdef34")


def test_native_trace_rejects_missing_and_ambiguous_committed_rows():
    from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations

    h = ForcedHistory((2, 3), (4, 5, 6))
    rows = [
        {"history_sha256": h.sha256, "position": p, "consumed": t, "sha256": "a" * 64}
        for p, t in ((1, 3), (2, 4), (3, 5))
    ]
    assert [row.position for row in native_logit_observations(rows, h, 2)] == [1, 2]
    with pytest.raises(DiagnosticError, match="incomplete"):
        native_logit_observations(rows[:1], h, 2)
    with pytest.raises(DiagnosticError, match="multiple"):
        native_logit_observations([rows[0], *rows], h, 2)


def test_chunked_prefill_placeholder_logits_are_not_forced():
    torch = pytest.importorskip("torch")
    from qwen_r9700_lab.qwen4_forced_worker import NativeRows, apply_native_history

    h = ForcedHistory((2, 3, 4, 5), (6, 7, 8))
    logits = torch.ones((1, 10))
    assert apply_native_history(logits, NativeRows(("a",), (0, 1), (1,), (3,)), {"a": h}) == 0
    assert torch.equal(logits, torch.ones_like(logits))
    with pytest.raises(DiagnosticError, match="prefill"):
        apply_native_history(logits, NativeRows(("a",), (0, 1), (1,), (9,)), {"a": h})
    assert apply_native_history(logits, NativeRows(("a",), (0, 1), (3,), (5,)), {"a": h}) == 1
    assert logits.argmax().item() == 6


def test_first_decode_trace_inactive_without_marker(tmp_path, monkeypatch):
    from qwen_r9700_lab import qwen4_forced_worker as worker

    def lookup(*args):
        pytest.fail("ordinary requests must not read diagnostic history")

    monkeypatch.setattr(worker, "diagnostic_batch", lookup)
    with worker.first_decode_trace(None, "FULL", tmp_path, tmp_path):
        worker.observe_first_decode("embedding", None)


@pytest.mark.parametrize(
    ("graph_mode", "padded", "physical_row", "consumed", "message"),
    [
        ("FULL", 1, 0, 4, "exact eager row"),
        ("NONE", 4, 0, 4, "exact eager row"),
        ("NONE", 1, 1, 4, "outside the physical geometry"),
        ("NONE", 1, 0, 7, "history"),
    ],
)
def test_first_decode_trace_rejects_untrusted_rows(
    tmp_path, monkeypatch, graph_mode, padded, physical_row, consumed, message
):
    from types import SimpleNamespace

    from qwen_r9700_lab import qwen4_forced_worker as worker

    (tmp_path / "first-decode-enabled").touch()
    rows = worker.NativeRows(("forced",), (0, 1), (2,), (consumed,))
    history = ForcedHistory((2, 3), (4, 5, 6))
    monkeypatch.setattr(worker, "diagnostic_batch", lambda *_: (rows, {"forced": history}))
    batch = SimpleNamespace(num_tokens=1, num_tokens_after_padding=padded, logits_indices=(physical_row,))
    with pytest.raises(DiagnosticError, match=message):
        with worker.first_decode_trace(batch, graph_mode, tmp_path, tmp_path):
            pytest.fail("invalid focal row reached the model")


def test_first_decode_trace_selects_the_sealed_focal_owner(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from qwen_r9700_lab import qwen4_forced_worker as worker

    focal = ForcedHistory((2, 3), (4, 5, 6))
    peer = ForcedHistory((7, 8), (9, 10, 11))
    rows = worker.NativeRows(("peer", "focal"), (0, 1, 2), (2, 2), (9, 4))
    batch = SimpleNamespace(num_tokens=2, num_tokens_after_padding=2, logits_indices=(0, 2))
    monkeypatch.setattr(worker, "diagnostic_batch", lambda *_: (rows, {"focal": focal, "peer": peer}))
    (tmp_path / "first-decode-enabled").touch()
    selector = tmp_path / "first-decode-history"
    selector.write_text(focal.sha256)
    with pytest.raises(DiagnosticError, match="outside the physical geometry"):
        with worker.first_decode_trace(batch, "NONE", tmp_path, tmp_path):
            pytest.fail("The trace selected the peer row")
    # The peer can continue after the focal request has finished.
    selector.write_text("0" * 64)
    with worker.first_decode_trace(batch, "NONE", tmp_path, tmp_path):
        worker.observe_first_decode("embedding", None)
    assert not list(tmp_path.glob("*rank-*.json"))


def test_prepared_head_is_inactive_for_ordinary_requests(tmp_path, monkeypatch):
    from qwen_r9700_lab import qwen4_prepared_vocabulary as prepared

    def lookup(*args):
        pytest.fail("ordinary requests must not attempt to load prepared-head history")

    monkeypatch.setattr(prepared, "diagnostic_batch", lookup)
    with prepared.prepared_head_scope(None, tmp_path / "missing", tmp_path, tmp_path):
        assert prepared.maybe_project_prepared_head(None, None, None) is None


@pytest.mark.parametrize("positions,history_matches", [((2, 4), True), ((2,), False), ((2, 3, 4, 5, 6), True)])
def test_prepared_head_rejects_unadmitted_rows(tmp_path, monkeypatch, positions, history_matches):
    import json

    from qwen_r9700_lab import qwen4_prepared_vocabulary as prepared
    from qwen_r9700_lab.qwen4_forced_worker import NativeRows

    (tmp_path / "prepared-head-enabled").touch()
    plan = tmp_path / "plan.json"
    history = ForcedHistory((2, 3), (4, 5, 6, 7, 8, 9))
    plan.write_text(json.dumps(dict(history_sha256=history.sha256 if history_matches else "foreign")))
    rows = NativeRows(("forced",), (0, len(positions)), positions, tuple(3 + p for p in positions))
    monkeypatch.setattr(prepared, "diagnostic_batch", lambda *_: (rows, {"forced": history}))
    with pytest.raises(DiagnosticError, match="sealed history or native row geometry"):
        with prepared.prepared_head_scope(None, plan, tmp_path, tmp_path):
            pytest.fail("invalid history reached the prepared head")


def test_prepared_head_ignores_wholly_uncommitted_wave(tmp_path, monkeypatch):
    from qwen_r9700_lab import qwen4_prepared_vocabulary as prepared
    from qwen_r9700_lab.qwen4_forced_worker import NativeRows

    (tmp_path / "prepared-head-enabled").touch()
    history = ForcedHistory((2, 3), tuple(range(4, 28)))
    rows = NativeRows(("forced",), (0, 4), (18, 19, 20, 21), (20, 21, 22, 23))
    monkeypatch.setattr(prepared, "diagnostic_batch", lambda *_: (rows, {"forced": history}))
    with prepared.prepared_head_scope(None, tmp_path / "missing", tmp_path, tmp_path):
        assert prepared.maybe_project_prepared_head(None, None, None) is None


def test_prepared_head_selects_only_the_sealed_focal_span(tmp_path, monkeypatch):
    import json

    from qwen_r9700_lab import qwen4_prepared_vocabulary as prepared
    from qwen_r9700_lab.qwen4_forced_worker import NativeRows

    (tmp_path / "prepared-head-enabled").touch()
    peer = ForcedHistory((1, 2), (3, 4, 5))
    focal = ForcedHistory((6, 7), (8, 9, 10))
    plan = tmp_path / "marked-peer-plan.json"
    plan.write_text(json.dumps(dict(history_sha256=focal.sha256, peer_history_sha256=peer.sha256)))
    rows = NativeRows(("peer", "focal"), (0, 2, 4), (2, 3, 2, 3), (3, 4, 8, 9))
    monkeypatch.setattr(prepared, "diagnostic_batch", lambda *_: (rows, {"peer": peer, "focal": focal}))
    with prepared.prepared_head_scope(None, plan, tmp_path, tmp_path):
        scope = prepared._scope
        assert scope["positions"] == (2, 3)
        assert (scope["start"], scope["stop"]) == (2, 4)
        assert scope["peer"] == (0, 2)
    assert prepared._scope is None

    plan.write_text(json.dumps(dict(history_sha256=focal.sha256, peer_history_sha256="foreign")))
    with pytest.raises(DiagnosticError, match="sealed history"):
        with prepared.prepared_head_scope(None, plan, tmp_path, tmp_path):
            pytest.fail("unsealed peer entered focal prepared scope")


def test_explicit_pair_keeps_two_prompt_indices_in_separate_sealed_plans():
    from qwen_r9700_lab.qwen4_forced_worker import diagnostic_request_key

    for index in (0, 1):
        assert diagnostic_request_key(f"cmpl-ie004-pair-0c19a607b1f247a2-{index}-deadbeef") == (
            f"pair-0c19a607b1f247a2-{index}"
        )
    with pytest.raises(DiagnosticError):
        diagnostic_request_key("cmpl-ie004-pair-0c19a607b1f247a2-2-deadbeef")
    with pytest.raises(DiagnosticError):
        diagnostic_request_key("cmpl-ie004-0c19a607b1f247a2-1-deadbeef")


@pytest.mark.parametrize(
    ("layer", "marker", "position", "wave", "width", "indices"),
    [
        (2, "gdn2-producer", 51, 49, 2048, (0, 1, 2, 3)),
        ("shared1-pos61-r1", "shared1-gate-up-pos61-rank1", 61, 61, 512, (0, 1, 2)),
        ("qsa3-packed59-r1", "qsa3-packed-pos59-rank1", 59, 57, 4608, (0, 1, 2, 3)),
    ],
)
def test_projection_replay_preserves_numeric_and_named_descriptors(
    tmp_path, monkeypatch, layer, marker, position, wave, width, indices,
):
    import hashlib
    import json

    torch = pytest.importorskip("torch")
    from qwen_r9700_lab import qwen4_forced_worker as worker

    def payload(tensor):
        return tensor.contiguous().view(torch.uint8).numpy().tobytes()

    def sha(tensor):
        return hashlib.sha256(payload(tensor)).hexdigest()

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(worker, "_qsa7_panel_root", tmp_path)
    monkeypatch.setattr(worker, "_decode_panel", (8, indices, (), {}, (2, 0, wave, 0, 4), {}))
    inputs = torch.zeros((8, 2048), dtype=torch.bfloat16)
    weights = torch.zeros((width, 2048), dtype=torch.bfloat16)
    stock = torch.zeros((8, width), dtype=torch.bfloat16)
    reference = torch.zeros(width, dtype=torch.bfloat16)
    reference[1] = 1
    index = position - wave
    raw = tmp_path / "reference.bf16"
    raw.write_bytes(payload(reference))
    (tmp_path / f"first-decode-panel-{marker}").touch()
    (tmp_path / f"{marker}-certificate.json").write_text(json.dumps({
        "weight_sha256": sha(weights),
        "payload": {"name": raw.name, "input_sha256": sha(inputs[index]), "reference_sha256": sha(reference),
                    "stock_sha256": {"grouped": sha(stock[index])}},
        "stock_vs_reference_indices": {"grouped": [1]},
    }))

    corrected = worker.intervene_panel_gdn2_producer(inputs, weights, stock, layer=layer)

    assert torch.equal(corrected[index], reference)
    assert torch.equal(corrected[:index], stock[:index])
    assert torch.equal(corrected[index + 1:], stock[index + 1:])
    assert not torch.count_nonzero(stock)
    receipt = json.loads((tmp_path / f"first-decode-panel-{marker}-position-{position}-rank-1.json").read_text())
    assert receipt["coordinates"] == [1]
    assert receipt["unchanged_rows"]
