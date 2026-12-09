import pytest
from projection_policy import admitted

BASE = dict(enabled=True, architecture="gfx1201", tp=2,
            prefix="model.layers.35.self_attn.indexer",
            method="UnquantizedLinearMethod", bias=None,
            input_shape=(1418,2048), weight_shape=(640,2048),
            input_dtype="torch.bfloat16", weight_dtype="torch.bfloat16",
            input_contiguous=True, weight_contiguous=True)

@pytest.mark.parametrize("rows", [1418, 1421])
def test_recorded_shapes(rows):
    assert admitted(**(BASE | {"input_shape": (rows, 2048)}))

@pytest.mark.parametrize("change", [
    {"enabled": False}, {"architecture": "gfx950"}, {"tp": 1},
    {"prefix": "model.layers.3.self_attn.indexer"}, {"method": "Other"},
    {"bias": 0}, {"input_shape": (1419, 2048)}, {"weight_shape": (512, 2048)},
    {"input_dtype": "torch.float16"}, {"weight_dtype": "torch.float16"},
    {"input_contiguous": False}, {"weight_contiguous": False},
])
def test_unsupported_dispatch_stays_stock(change):
    assert not admitted(**(BASE | change))


def test_q_only_uses_exact_native_key_bytes():
    import torch
    from projection_policy import combine_query

    stock = torch.arange(640).reshape(1, 640).to(torch.bfloat16)
    invariant = torch.zeros_like(stock)
    combined = combine_query(stock, invariant, 512)
    assert torch.equal(combined[:, :512], invariant[:, :512])
    assert torch.equal(combined[:, 512:].view(torch.int16), stock[:, 512:].view(torch.int16))
    assert not torch.equal(combined[:, 512:], invariant[:, 512:])


@pytest.mark.parametrize("width", [0, 640, -1])
def test_reject_invalid_query_slice(width):
    import torch
    from projection_policy import combine_query
    fused = torch.zeros((1, 640))
    with pytest.raises(ValueError):
        combine_query(fused, fused, width)
