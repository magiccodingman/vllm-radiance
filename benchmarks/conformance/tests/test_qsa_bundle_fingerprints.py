"""Check that grouped snapshots retain all pre-existing digest conventions."""

from hashlib import sha256

import pytest

from qwen_r9700_lab.qsa_bundle_fingerprints import bundle_fingerprints


def test_grouped_bf16_snapshot_matches_separate_contiguous_hashes():
    torch = pytest.importorskip("torch")
    base = torch.arange(63).reshape(7, 9).to(torch.bfloat16)
    q = base[:, :5]
    k = base[:, 5:]
    weight = base.T.contiguous()
    merged = bundle_fingerprints((("q", q, True), ("k", k, False), ("weight", weight, False)))
    row_view = q.contiguous().view(torch.uint8).numpy()
    expected_q = sha256("".join(sha256(row.tobytes()).hexdigest() for row in row_view).encode("ascii")).hexdigest()
    assert merged == {
        "q": expected_q,
        "k": sha256(k.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        "weight": sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }
    with pytest.raises(ValueError, match="duplicate"):
        bundle_fingerprints((("q", q, True), ("q", k, False)))
