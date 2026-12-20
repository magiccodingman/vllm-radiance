import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.native_slot_replay import compact_slot_layout


def test_slot_compaction_keeps_inner_layout_and_preflights_span():
    args = ((500, 4096, 6), (32 * 1024**2, 1, 4096), 3, 2)
    shape, stride, size = compact_slot_layout(*args, 16 * 1024**2)
    assert shape == (3, 4096, 6)
    assert stride == (24576, 1, 4096)
    assert size == 147456
    with pytest.raises(DiagnosticError, match="byte limit"):
        compact_slot_layout(*args, size - 1)


def test_overlapping_source_slots_and_inner_rows_are_rejected():
    with pytest.raises(DiagnosticError, match="source slots overlap"):
        compact_slot_layout((4, 3, 2), (5, 1, 3), 2, 2, 100)
    with pytest.raises(DiagnosticError, match="inner layout"):
        compact_slot_layout((4, 3, 2), (6, 1, 2), 2, 2, 100)


def test_state_replay_rejects_false_controls_and_cross_request_effects():
    torch = pytest.importorskip("torch")
    from qwen_r9700_lab.native_slot_replay import compare_native_state_outputs

    observed = torch.zeros(1, 4, 2, dtype=torch.bfloat16)
    outputs = {name: observed.clone() for name in ("stock", "reference", "wrong_position", "stale")}
    outputs["wrong_position"][:, 1:3] = 2
    outputs["stale"][:, 1:3] = 1
    result = compare_native_state_outputs(observed, outputs, token_axis=1, first=1, end=3)
    assert result["qualified"] and result["reference"]["owner_rows_changed"] == 0
    outputs["stale"][:, 3] = 1
    assert not compare_native_state_outputs(observed, outputs, token_axis=1, first=1, end=3)["qualified"]
    outputs["stale"].zero_()
    assert not compare_native_state_outputs(observed, outputs, token_axis=1, first=1, end=3)["qualified"]
    outputs["stock"][:, 1] = 3
    assert not compare_native_state_outputs(observed, outputs, token_axis=1, first=1, end=3)["uninjected_matches_live"]
