import pytest

from assess_hc import compare


def arm():
    names = ["residual", "attention", "injection", "dispatch", "result-mlp-input"]
    return [dict(rank=0, position=12298, token=7, boundary=name, sha256="a") for name in names]


def test_refuse_wrong_history_coordinate():
    rows = arm()
    rows[0]["token"] = 9
    with pytest.raises(ValueError, match="forced token"):
        compare(arm(), rows)


def test_refuse_duplicate_operand_capture():
    rows = arm()
    with pytest.raises(ValueError, match="duplicate"):
        compare(rows, rows + [rows[0]])


def test_report_first_projection_change_without_losing_inputs():
    rows = arm()
    rows[-1]["sha256"] = "b"
    assert [x["exact"] for x in compare(arm(), rows)["measurements"]] == [True] * 4 + [False]
