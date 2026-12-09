import math

import pytest

from qwen_r9700_lab.qsa_score_reference import qsa_fp64_scores, qsa_fsum_score


def test_compressed_key_change_crosses_cutoff():
    torch = pytest.importorskip("torch")
    query = torch.tensor([[1, 1], [1, -1]], dtype=torch.bfloat16)
    stock = torch.tensor([[1, 2], [1, -1.984375]], dtype=torch.bfloat16)
    candidate = stock.clone()
    candidate[1, 1] = -2.015625

    for keys, winner in ((stock, 0), (candidate, 1)):
        scores = qsa_fp64_scores(query, keys).tolist()
        assert scores == [qsa_fsum_score(query.tolist(), key) for key in keys.tolist()]
        assert scores[0] == 3 / math.sqrt(2)
        assert max(range(len(scores)), key=scores.__getitem__) == winner

    with pytest.raises(ValueError, match="dimensions differ"):
        qsa_fp64_scores(query, stock[:, :1])
