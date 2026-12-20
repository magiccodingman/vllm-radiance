from hashlib import sha256

import pytest

from assess_capture import verify_bytes


def test_exact_digest_and_length_both_required():
    verify_bytes(b"ab", sha256(b"ab").hexdigest(), 2)
    with pytest.raises(ValueError, match="custody"):
        verify_bytes(b"ac", sha256(b"ab").hexdigest(), 2)
    with pytest.raises(ValueError, match="custody"):
        verify_bytes(b"ab", sha256(b"ab").hexdigest(), 1)
