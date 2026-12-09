import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.forced_peer_geometry import ScheduledPeer, owned_prefill_row


PLAN = dict(focal="ie004-key", peer="ie004-clock", computed=10880,
            focal_rows=1417, peer_rows=4, position=12296)


def test_owner_moves_with_real_peer_order():
    assert owned_prefill_row([
        ScheduledPeer("ie004-clock-0-eabc1234", 0, 4, 12297),
        ScheduledPeer("ie004-key-0-0123abcd", 4, 1417, 10880),
    ], **PLAN) == 1420
    assert owned_prefill_row([
        ScheduledPeer("ie004-key-0-0123abcd", 0, 1417, 10880),
        ScheduledPeer("ie004-clock-0-eabc1234", 1417, 4, 12297),
    ], **PLAN) == 1416


def test_wrong_peer_or_shape_cannot_arm_probe():
    focal = ScheduledPeer("ie004-key-0-0123abcd", 0, 1417, 10880)
    assert owned_prefill_row([focal], **PLAN) is None
    assert owned_prefill_row([focal, ScheduledPeer("other", 1417, 4, 12297)], **PLAN) is None
    assert owned_prefill_row([focal, ScheduledPeer("ie004-clock-0-eabc1234", 1417, 1, 12297)], **PLAN) is None
    assert owned_prefill_row([ScheduledPeer("ie004-key-0-0123abcd", 0, 1417, 0),
                              ScheduledPeer("ie004-clock-0-eabc1234", 1417, 4, 12297)], **PLAN) is None
    with pytest.raises(DiagnosticError):
        owned_prefill_row([focal, ScheduledPeer("ie004-clock-0-eabc1234", 1416, 4, 12297)], **PLAN)
