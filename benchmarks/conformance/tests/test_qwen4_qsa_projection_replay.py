import numpy as np
import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError, digest
from qwen_r9700_lab.operator_witness import Operand, write_operator_witness
from qwen_r9700_lab.qwen4_qsa_projection_replay import compare


def _frame(path, *, rank=0, stock=0x4040):
    def bf16(values):
        array = np.array(values, dtype="<u2")
        return Operand(array.tobytes(), "bf16", array.shape, tuple(s // 2 for s in array.strides))

    write_operator_witness(
        path, contract=digest("contract"), execution=digest(path.name), adapter=digest("adapter"),
        input_digest=digest("input"), position=3, rank=rank,
        boundary="qsa-o-proj-before-tp-reduction", dispatch=path.name,
        operands={
            "input": bf16([0x3f80, 0x4000]),
            "weight": bf16([[0x3f80, 0x3f80]]),
            "stock_rank": bf16([stock]),
            "single_rank": bf16([0x4040]),
        },
        max_bytes=64, provenance={"fixture": "synthetic"},
    )


def test_projection_replay_detects_bad_product_and_mismatched_rank(tmp_path):
    pytest.importorskip("torch")
    left, right, wrong = (tmp_path / name for name in ("left", "right", "wrong"))
    _frame(left)
    _frame(right, stock=0x4080)
    _frame(wrong, rank=1)
    result = compare(left, right)
    assert result["products"]["stock_rank"] == {
        "between_arms": 1, "target_vs_fp64": 0, "verifier_vs_fp64": 1,
    }
    assert result["products"]["single_rank"]["between_arms"] == 0
    with pytest.raises(DiagnosticError, match="operator identity"):
        compare(left, wrong)
