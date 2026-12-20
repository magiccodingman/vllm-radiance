from copy import deepcopy

import pytest

from assess_replay import verify_rank


def arm(rows, native):
    return dict(rank=0, position=12298, batch_shape=[rows, 8192], normalized_sha256="a",
                weight_sha256="z", weight_dtype="bf16", weight_shape=[64, 8192],
                weight_stride=[8192, 1], checkpoint={"down": "a"}, linear_method="method",
                native={"sha256": native}, solo={"sha256": "x"}, native_match=True)


def test_gate_detects_match_and_weight_drift():
    a, b = arm(1, "x"), arm(1418, "y")
    assert verify_rank(a, b, 0)["reproduced_delta"]
    changed = deepcopy(b)
    changed["weight_stride"] = [1, 64]
    with pytest.raises(ValueError, match="custody"):
        verify_rank(a, changed, 0)


def test_different_shape_alone_does_not_prove_replay():
    a, b = arm(1, "x"), arm(1418, "y")
    assert not verify_rank(a, dict(b, native_match=False), 0)["reproduced_delta"]
    with pytest.raises(ValueError, match="geometry"):
        verify_rank(a, arm(1417, "y"), 0)
