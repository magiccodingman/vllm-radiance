from pathlib import Path

import pytest


@pytest.fixture
def locate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from spec_state_boundary import locate_state

    return locate_state


def test_actual_partition_and_accepted_column(locate):
    assert locate(6, [0, 2, 4], [[11, 12], [21, 22]], indices=[1, 3, 6, 8],
                  accepted=[1, 2]) == (21, 22, 0, 1)
    assert locate(8, [0, 2, 4], [[11, 12], [21, 22]], indices=[1, 3, 6, 8],
                  accepted=[1, 2]) == (21, 22, 1, 1)
    assert locate(5, [0, 4], [[11, 12, 13, 14]], indices=[1, 3, 6, 8],
                  accepted=[1]) is None
    assert locate(4, [0, 3, 5], [11, 21]) == (21, 21, 1, 0)


def test_invalid_acceptance_never_indexes_another_state(locate):
    with pytest.raises(ValueError, match="invalid accepted"):
        locate(0, [0, 2], [[11, 12]], accepted=[0])

def test_committed_window_excludes_speculative_staging(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "native" / "stock_order"))
    from spec_state_boundary import convolution_window

    storage = torch.tensor([[11, 12, 13, 14, 999], [21, 22, 23, 24, 999]])
    expected = torch.tensor([[12, 13, 14], [22, 23, 24]])
    for layout, flag in ((storage, True), (storage.T, False)):
        assert torch.equal(convolution_window(layout, 4, 1, dim_first=flag), expected)
    with pytest.raises(ValueError, match="invalid committed"):
        convolution_window(storage, 4, 3, dim_first=True)


def test_later_row_convolution_uses_matching_history(locate):
    torch = pytest.importorskip("torch")
    from spec_state_boundary import logical_convolution_window

    storage = torch.tensor([[0, 11, 12, 13, 99], [0, 21, 22, 23, 99]])
    prior = torch.tensor([[14, 24], [15, 25], [16, 26], [17, 27]])
    for layout, dim_first in ((storage, True), (storage.T, False)):
        for offset in range(4):
            window = logical_convolution_window(layout, prior[:offset], 4, 1, dim_first=dim_first)
            expected = torch.tensor([[11, 12, 13, 14, 15, 16], [21, 22, 23, 24, 25, 26]])
            assert torch.equal(window, expected[:, offset:offset + 3])


def test_recurrent_predecessor_rejects_padding_and_aliased_writes(locate):
    from spec_state_boundary import recurrent_predecessor_slot

    assert recurrent_predecessor_slot([11, 12, 13, 14], 3) == 13
    with pytest.raises(ValueError, match="no in-partition predecessor"):
        recurrent_predecessor_slot([11, 12, 13, 14], 0)
    for slots in ([11, 12, 0, 14], [11, 12, 13, 13]):
        with pytest.raises(ValueError, match="invalid or aliased"):
            recurrent_predecessor_slot(slots, 3)
