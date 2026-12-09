import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.operator_witness import Operand, load_replay_operands, write_operator_witness


def frame(path, value, *, rank=0, max_bytes=8):
    return write_operator_witness(
        path, contract="a" * 64, execution="b" * 64, adapter="c" * 64,
        input_digest="d" * 64, position=8, rank=rank, boundary="hc-down",
        dispatch="synthetic", provenance={"fixture": "two-operands"},
        operands={"x": Operand(bytes((value, 0)), "bf16", (1,), (1,)),
                  "state": Operand(bytes((value + 1, 0)), "bf16", (1,), (1,))},
        max_bytes=max_bytes,
    )


def test_substitute_each_reference_operand_independently(tmp_path):
    native, reference = tmp_path / "native", tmp_path / "reference"
    frame(native, 1)
    frame(reference, 3)
    _, actual, source = load_replay_operands(native, reference=reference, replace=("x",))
    assert actual["x"].tolist() == [3]
    assert actual["state"].tolist() == [2]
    assert source
    _, actual, _ = load_replay_operands(native, reference=reference, replace=("state",))
    assert actual["x"].tolist() == [1]
    assert actual["state"].tolist() == [4]


def test_reject_cross_rank_injection_and_oversized_capture(tmp_path):
    native, reference = tmp_path / "native", tmp_path / "reference"
    frame(native, 1)
    frame(reference, 3, rank=1)
    with pytest.raises(DiagnosticError, match="operator identity"):
        load_replay_operands(native, reference=reference, replace=("x",))
    oversized = tmp_path / "oversized"
    with pytest.raises(DiagnosticError, match="capture budget"):
        frame(oversized, 1, max_bytes=2)
    assert not oversized.exists()
