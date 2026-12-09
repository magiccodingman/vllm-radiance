"""Descriptor-gated, opt-in IE-013 projections in the guarded TP2 lab."""
from functools import partial
import logging

_SEEN = set()

def linear(role, layer, rows, bias=None):
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    w=layer.weight
    if (type(layer.quant_method).__name__ not in ("UnquantizedLinearMethod","UnquantizedEmbeddingMethod")
            or rows.dtype!=torch.bfloat16 or w.dtype!=rows.dtype or not rows.is_cuda
            or w.device!=rows.device or rows.ndim!=2 or w.ndim!=2
            or not rows.is_contiguous() or not w.is_contiguous()
            or rows.size(1)!=w.size(1) or w.size(1)%128 or w.size(0)%128
            or bias is not None):
        raise RuntimeError(f"IE013 unsupported {role}: rows={rows.shape}, weight={w.shape}, dtype={rows.dtype}")
    if role not in _SEEN:
        logging.getLogger(__name__).info("IE013 canonical role %s weight=%s dtype=%s",role,tuple(w.shape),w.dtype)
        _SEEN.add(role)
    return linear_batch_invariant(rows,w,None)

def install(role, layer):
    layer.quant_method.apply=partial(linear,role)
