import pytest

from qwen_r9700_lab.projection_ownership import DISABLED, projection_bounds


def test_graph_slots_follow_request_identity_after_reorder_and_retirement():
    plan = {"scope-a": (8, 12), "scope-b": (17, 22)}
    a = "cmpl-scope-a-001122aa"
    b = "cmpl-scope-b-0-8800eeff"
    other = "cmpl-scope-ax-001122aa"
    assert projection_bounds([a, b, other], plan, padded_requests=4) == (
        (8, 12), (17, 22), DISABLED, DISABLED,
    )
    assert projection_bounds([b, other], plan, padded_requests=4) == (
        (17, 22), DISABLED, DISABLED, DISABLED,
    )
    assert projection_bounds([], plan, padded_requests=4) == (DISABLED,) * 4


def test_graph_slots_reject_ambiguous_ownership_and_invalid_padding():
    with pytest.raises(ValueError, match="ambiguous"):
        projection_bounds(["cmpl-scope-a-0-001122aa"], {"scope-a": (0, 1), "scope-a-0": (2, 3)},
                          padded_requests=1)
    with pytest.raises(ValueError, match="invalid scheduled"):
        projection_bounds(["request"], {}, padded_requests=0)


def test_device_spans_clear_old_owner_rows_and_keep_mask_storage():
    torch = pytest.importorskip("torch")
    from qwen_r9700_lab.projection_ownership import ProjectionMask

    mask = ProjectionMask(8, "cpu")
    captured_view = mask.active[:6]
    address = captured_view.data_ptr()
    mask.refresh(torch.tensor([7, 8, 9, 11, 12, 4]), torch.tensor([0, 3, 5, 5]),
                 torch.tensor([(8, 9), DISABLED, DISABLED]))
    assert captured_view.tolist() == [False, True, True, False, False, False]

    # Same graph geometry with different owners and an empty middle request.
    mask.refresh(torch.tensor([0, 1, 8, 9]), torch.tensor([0, 1, 1, 4]),
                 torch.tensor([DISABLED, DISABLED, (8, 9)]))
    assert captured_view.data_ptr() == address
    assert captured_view.tolist() == [False, False, True, True, False, False]


def test_chat_scope_requires_an_explicit_owner_and_native_chat_envelope():
    plan = {"ie024-chat-panel": (11, 13), "scope-a": (8, 12)}
    assert projection_bounds([
        "chatcmpl-ie024-chat-panel-0-001122aa",
        "cmpl-ie024-chat-panel-0-001122aa",
        "chatcmpl-scope-a-0-001122aa",
        "chatcmpl-ie024-chat-panelx-0-001122aa",
    ], plan, padded_requests=4) == ((11, 13), DISABLED, DISABLED, DISABLED)


def test_graph_norm_routes_only_active_rows_and_preserves_stock_fallback(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import pytest

    torch = pytest.importorskip("torch")
    root = Path(__file__).parents[1] / "native" / "stock_order"
    monkeypatch.syspath_prepend(str(root))
    import fixed_gdn_norm

    observed = []
    stock = torch.zeros(4, 16, 128)
    trial = torch.ones_like(stock)
    module = SimpleNamespace(norm=lambda core, gate: stock,
                             radiance_projection_mask=torch.tensor([True, False, True, False]))
    monkeypatch.setattr(fixed_gdn_norm, "supports_fixed_norm", lambda *args: True)

    def candidate(norm, core, gate, *, rows_per_block):
        observed.append(rows_per_block)
        return trial

    monkeypatch.setattr(fixed_gdn_norm, "replay_fixed_norm_tile", candidate)
    result = fixed_gdn_norm.graph_owned_norm(module, stock, stock)
    assert torch.equal(result[:, 0, 0], torch.tensor([1., 0., 1., 0.]))
    assert observed == [1]
    monkeypatch.setattr(fixed_gdn_norm, "supports_fixed_norm", lambda *args: False)
    assert fixed_gdn_norm.graph_owned_norm(module, stock, stock) is stock
    assert observed == [1]


def test_gdn_graph_audit_records_only_fully_owned_graphs(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    root = Path(__file__).parents[1] / "native" / "stock_order"
    monkeypatch.syspath_prepend(str(root))
    import graph_projection_runtime as runtime

    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    trial = runtime.GraphProjectionRuntime(8, "cpu")
    trial.plan = {"scope": (0, 8)}
    trial.gdn_verifier_seen = torch.tensor([True, True, True])
    trial.gdn_verifier_sites = (12, 16, 20)
    trial.mask.active.fill_(True)

    batch = SimpleNamespace(num_tokens_after_padding=8)
    trial.record_norm_dispatch(batch, SimpleNamespace(name="EAGER"))
    result = tmp_path / "gdn-verifier-graph-trial-rank0.jsonl"
    assert not result.exists()

    trial.mask.active[-1] = False
    graph = SimpleNamespace(name="FULL")
    trial.record_norm_dispatch(batch, graph)
    assert not result.exists()

    trial.mask.active[-1] = True
    trial.record_norm_dispatch(batch, graph)
    assert json.loads(result.read_text()) == {"batch": 8, "graph_mode": "FULL", "sites": [12, 16, 20]}


def test_sealed_prefill_requires_complete_focal_span_and_excludes_peer():
    from qwen_r9700_lab.projection_ownership import sealed_prefill_bounds

    focal = "cmpl-ie023-focal-001122aa"
    peer = "cmpl-ie023-peer-001122aa"
    plan = {"ie023-focal": (10880, 12303)}
    owner = list(range(10880, 12304))
    other = list(range(10880, 12302))
    policy = dict(first=10880, span=1424, packed_sizes=(2846, 2853))
    assert sealed_prefill_bounds([peer, focal], other + owner, [0, 1422, 2846], plan, **policy) == (
        (DISABLED, (10880, 12303)), 1422,
    )
    assert sealed_prefill_bounds([focal, peer], owner + other, [0, 1424, 2846], plan, **policy) == (
        ((10880, 12303), DISABLED), 0,
    )
    assert sealed_prefill_bounds([peer], other, [0, 1422], plan, **policy) is None
    assert sealed_prefill_bounds([peer], owner + other, [0, 2846], plan, **policy) is None
    with pytest.raises(ValueError, match="complete sealed owner span"):
        sealed_prefill_bounds([focal, peer], owner[:-1] + [12304] + other, [0, 1424, 2846], plan, **policy)
    with pytest.raises(ValueError, match="query spans"):
        sealed_prefill_bounds([focal, peer], owner + other, [0, 2847, 2846], plan, **policy)


def test_fixed_norm_qwen38_probe_admits_only_measured_geometry(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native/stock_order"))
    from fixed_gdn_norm import supports_fixed_norm

    norm = SimpleNamespace(weight=torch.empty(128, dtype=torch.bfloat16),
                           group_size=None, bias=None, norm_before_gate=True,
                           activation="silu")
    for tokens in (1, 4):
        sample = torch.empty(tokens, 24, 128, dtype=torch.bfloat16)
        assert not supports_fixed_norm(norm, sample, sample)
        assert supports_fixed_norm(norm, sample, sample, qwen38_probe=True)

    unmeasured = torch.empty(2, 24, 128, dtype=torch.bfloat16)
    assert not supports_fixed_norm(norm, unmeasured, unmeasured, qwen38_probe=True)
    norm.activation = "sigmoid"
    assert not supports_fixed_norm(norm, sample, sample, qwen38_probe=True)
    qwen4 = torch.empty(4, 16, 128, dtype=torch.bfloat16)
    assert supports_fixed_norm(norm, qwen4, qwen4)
    assert not supports_fixed_norm(norm, qwen4, qwen4, qwen38_probe=True)


def test_fixed_norm_qwen38_launch_matches_ungrouped_kernel(monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native/stock_order"))
    from fixed_gdn_norm import replay_fixed_norm_tile

    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(x, out, weight, bias, gate, mean, rstd, sx, sy, sz, rows,
                       channels, eps, *, BLOCK_N, ROWS_PER_BLOCK, HAS_BIAS,
                       HAS_Z, NORM_BEFORE_GATE, IS_RMS_NORM, ACTIVATION, num_warps):
                calls.append((grid, rows, channels, BLOCK_N, ROWS_PER_BLOCK, ACTIVATION))
            return launch

    mod = "vllm.third_party.flash_linear_attention.ops.layernorm_guard"
    monkeypatch.setitem(sys.modules, mod, SimpleNamespace(layer_norm_fwd_kernel=Kernel()))
    norm = SimpleNamespace(weight=torch.empty(128, dtype=torch.bfloat16), eps=1e-6,
                           group_size=None, bias=None, norm_before_gate=True,
                           activation="silu")
    sample = torch.empty(4, 24, 128, dtype=torch.bfloat16)
    assert replay_fixed_norm_tile(norm, sample, sample, rows_per_block=2,
                                  qwen38_probe=True).shape == sample.shape
    assert calls == [((48, 1), 96, 128, 128, 2, "silu")]
