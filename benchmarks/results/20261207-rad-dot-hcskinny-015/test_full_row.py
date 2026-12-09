import numpy as np
import pytest

from full_row import bf16_round, schedule


def test_scheduled_dot_covers_all_lanes_and_rounds_ties_to_even():
    a = np.ones(8192, dtype=np.float32)
    w = np.repeat(np.arange(256, dtype=np.float32)[:, None], 8192, axis=1)
    assert np.array_equal(schedule(a, w), np.arange(256, dtype=np.float32) * 8192)
    assert bf16_round(np.array([1.00390625, 1.01171875], dtype=np.float32)).tolist() == [0x3f80, 0x3f82]
    with pytest.raises(ValueError, match="geometry"):
        schedule(a[:-1], w)
