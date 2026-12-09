"""Apply the qualified projection only to the authenticated focal row."""
from pathlib import Path

from focal_gdn import component, coordinate
from wmma_project import project

ENABLE = Path("/width-layer-captures/ie020-wmma-enabled")


def observe(layer, x, bias, apply):
    from vllm.model_executor.layers.linear import apply_flattened

    result = apply_flattened(apply, x)
    coord = coordinate()
    if coord is None or not ENABLE.is_file():
        return result
    _, _, row = coord
    if not 0 <= row < len(x) or len(x) not in (1, 1418) or bias is not None:
        raise ValueError("unexpected focal WMMA geometry")
    if type(layer.quant_method).__name__ != "UnquantizedLinearMethod":
        raise ValueError("unexpected focal WMMA linear method")
    candidate = project(x, layer.weight)
    result[row].copy_(candidate[row])
    component("ie020-wmma-applied", result, None)
    return result
