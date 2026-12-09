import hashlib
import json

import pytest

from qwen_r9700_lab.deferred_capture import DeferredCapture
from qwen_r9700_lab.diagnostic_contract import DiagnosticError


def test_deferred_arena_freezes_input_and_rejects_unbound_rows(tmp_path):
    torch = pytest.importorskip("torch")
    buf = DeferredCapture("cpu", byte_budget=32)
    value = torch.tensor([10880], dtype=torch.int64)
    original = value.numpy().tobytes()
    buf.record("right", "logical-position", value)
    value.zero_()
    with pytest.raises(DiagnosticError):
        buf.record("peer", "attention", value)
    with pytest.raises(DiagnosticError):
        buf.record("right", "too-large", torch.zeros(40))
    output = tmp_path / "capture.jsonl"
    buf.flush(output)
    row = json.loads(output.read_text())
    assert row["observed_position"] == 10880
    assert row["sha256"] == hashlib.sha256(original).hexdigest()


def test_frozen_peer_copy_and_shape_contract(tmp_path):
    from types import SimpleNamespace
    from qwen_r9700_lab.deferred_capture import FrozenProjectionOperands
    from qwen_r9700_lab.frozen_projection_replay import load_capture

    torch = pytest.importorskip("torch")

    class UnquantizedLinearMethod:
        pass

    class FixtureArena(FrozenProjectionOperands):
        MAX_ROWS = 8
        COLUMNS = 4

    weight = torch.ones((6, 4), dtype=torch.bfloat16)
    linear = SimpleNamespace(bias=None, weight=weight, quant_method=UnquantizedLinearMethod())
    arena = FixtureArena("cpu")
    active = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
    preserved = active.clone()
    arena.record("qkv", "owner", 2, active, linear)
    with pytest.raises(DiagnosticError):
        arena.record("output", "owner", 2, active[:, ::2], linear)
    arena.record("output", "owner", 2, active, linear)
    active.zero_()
    path = tmp_path / "frozen.pt"
    arena.flush(path)
    path.chmod(0o600)
    restored = load_capture(path)
    assert torch.equal(restored["qkv"]["input"], preserved)
    assert restored["output"]["row"] == 2


def test_deferred_capture_serializes_singleton_strided_slot(tmp_path):
    torch = pytest.importorskip("torch")
    indices = torch.tensor([4, 0, 0, 0, 9, 0, 0, 0], dtype=torch.long)
    slot = indices[::4][1:2]
    assert slot.is_contiguous() and slot.stride() == (4,)
    buf = DeferredCapture("cpu", byte_budget=8)
    buf.record("owner", "logical-position", slot)
    slot.zero_()
    output = tmp_path / "slot.jsonl"
    buf.flush(output)
    assert json.loads(output.read_text())["observed_position"] == 9
