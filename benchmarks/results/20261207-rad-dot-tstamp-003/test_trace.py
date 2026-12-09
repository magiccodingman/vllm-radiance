import pytest

from assess_timestamp import controls


def make(history="sealed", position=12298, logit="a"):
    return {"history": history, "rows": [{"position": position, "logit": logit, "head": ["x", "y"]}]}


def test_detect_changed_logit_separately_from_hidden_state():
    assert controls(make(), make(logit="other")) == [
        {"position": 12298, "logit_exact": False, "head_exact": [True,True]}
    ]


def test_reject_wrong_position_or_history():
    with pytest.raises(ValueError, match="history"):
        controls(make(), make(history="stale"))
    with pytest.raises(ValueError, match="positions"):
        controls(make(), make(position=12299))
