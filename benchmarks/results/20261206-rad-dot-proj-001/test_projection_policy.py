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
