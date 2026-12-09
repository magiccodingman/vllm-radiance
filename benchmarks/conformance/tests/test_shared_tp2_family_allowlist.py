"""Check that the live TP2 diagnostic accepts only complete shard manifests."""
import importlib.util
import json
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "native/stock_order/shared_tp2_serving_trace.py"
SPEC = importlib.util.spec_from_file_location("shared_tp2_serving_trace", SOURCE)
TRACE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRACE)


def weights():
    return {str(rank): {str(layer): str(rank) * 64 for layer in range(40)} for rank in range(2)}


def test_absent_marker_leaves_family_disabled(tmp_path):
    assert TRACE.family_weights(tmp_path) == {}


def test_full_checkpoint_manifest_keeps_rank_identity(tmp_path):
    manifest = weights()
    (tmp_path / TRACE.TP2_FAMILY).write_text(json.dumps(manifest))
    assert TRACE.family_weights(tmp_path) == manifest


@pytest.mark.parametrize("missing", [(0, 0), (1, 39)])
def test_partial_checkpoint_manifest_cannot_enable_family(tmp_path, missing):
    manifest = weights()
    rank, layer = map(str, missing)
    del manifest[rank][layer]
    (tmp_path / TRACE.TP2_FAMILY).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete pinned shard allowlist"):
        TRACE.family_weights(tmp_path)
