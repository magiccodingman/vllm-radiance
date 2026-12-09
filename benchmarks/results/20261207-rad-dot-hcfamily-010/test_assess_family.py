import pytest
from assess_family import verify_site


def test_reject_drift_and_wrong_geometry():
    a = dict(rank=0, position=12298, batch_shape=[1, 8192], batch_stride=[8192, 1],
             weight_dtype="bf16", weight_shape=[272, 8192], weight_stride=[8192, 1],
             weight_sha256="w", normalized_sha256="n", linear_method="linear",
             checkpoint={"down": "k"}, matched={"sha256": "a"}, solo={"sha256": "a"},
             differing_elements=0)
    b = dict(a, batch_shape=[1418, 8192], matched={"sha256": "b"}, differing_elements=1)
    assert verify_site(a, b, 0) == [a, b]
    with pytest.raises(ValueError, match="fingerprint"):
        verify_site(a, dict(b, normalized_sha256="wrong"), 0)
    with pytest.raises(ValueError, match="geometry"):
        verify_site(a, dict(b, batch_shape=[1417, 8192]), 0)
