import pytest
import torch

from assess_selector import expand, stable_topk, unpack


def test_exact_ties_and_open_group():
    assert stable_topk([2.0, 2.0, 3.0, 2.0], 3) == [2, 0, 1]
    assert expand([2, 0, 1], 12156, 12297, 4) == [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12156]


def fixture():
    keys = torch.tensor([[1, 0], [1, 0], [0, 1]], dtype=torch.bfloat16)
    scores = torch.tensor([2**-0.5, 2**-0.5, 0])
    return {
        "metadata": dict(columns=3, pages=1, stable_sort=True, key_dtype="torch.bfloat16",
                         block_topk=2, compress_ratio=4),
        "tensors": dict(visible=torch.tensor([3]), **{
            "logical-pages": torch.zeros(3, dtype=torch.long),
            "key-bytes": keys.view(torch.uint8),
            "query": torch.tensor([[1, 0]], dtype=torch.bfloat16),
            "scores": scores, "blocks": torch.tensor([0, 1]),
            "selected": torch.tensor(expand([0, 1], 12156, 12297, 4)),
            "position": torch.tensor([12156]), "sequence-length": torch.tensor([12297]),
            "owner": torch.tensor([0]),
        }),
    }


def test_reject_wrong_position_and_detect_stale_keys():
    f = fixture()
    result = unpack(f)
    assert result["native_blocks_exact"] and result["native_expansion_exact"]
    assert result["fp64_blocks_exact"]
    f["tensors"]["key-bytes"][2] = torch.tensor([4, 0], dtype=torch.bfloat16).view(torch.uint8)
    assert not unpack(f)["fp64_blocks_exact"]
    f["tensors"]["position"] = torch.tensor([12155])
    with pytest.raises(ValueError, match="position"):
        unpack(f)


def test_different_tie_order_is_detected():
    f = fixture()
    f["tensors"]["blocks"] = torch.tensor([1, 0])
    assert not unpack(f)["native_blocks_exact"]
