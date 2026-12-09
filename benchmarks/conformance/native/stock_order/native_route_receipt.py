"""Record actual sorted monolithic routes and their checkpoint packing context."""
from contextlib import contextmanager
from contextvars import ContextVar

from focal_gdn import coordinate
from moe_site_trace import ARMS, record, capture
from hashlib import sha256

SITE = ContextVar("ie022_moe_layer", default=None)


@contextmanager
def route_scope(layer):
    token = SITE.set(layer)
    try:
        yield
    finally:
        SITE.reset(token)


def observe(routing, gather, scatter, x, output, w1, w2, s1, s2, intermediate, scale_swizzle, weighted_input):
    import torch
    coord = coordinate()
    if SITE.get() != 7 or coord is None or coord[0] not in ARMS:
        return
    arm, _, row = coord
    rank = torch.distributed.get_rank()
    ids = routing.topk_ids
    if ids is None or ids.ndim != 2 or not 0 <= row < len(ids):
        raise ValueError("missing observed monolithic top-k")
    top_k = ids.shape[1]
    slots = torch.arange(row * top_k, (row + 1) * top_k, device=ids.device)
    positions = scatter.flatten().to(torch.int64)[slots]
    if (positions < 0).any() or (positions >= len(gather)).any():
        raise ValueError("invalid routed inverse map")
    if not torch.equal(gather.flatten().to(torch.int64)[positions], slots):
        raise ValueError("observed expert sort maps are not inverses on the witness")
    gammas = routing.gate_scal[positions]
    expert_ids = ids[row].tolist()
    tensors = dict(ids=ids[row], gammas=gammas, hist=routing.expt_hist, sorted_positions=positions,
                   x=x[row], output=output[row])
    layouts = {}
    for name, packed in (("w1", w1), ("w2", w2), ("s1", s1), ("s2", s2)):
        shape = list(packed.shape)
        digests = {}
        if len(shape) >= 2 and shape[0] == routing.n_expts_tot:
            digests = {int(expert): sha256(capture(packed[expert])).hexdigest() for expert in expert_ids}
        layouts[name] = dict(shape=shape, stride=list(packed.stride()), dtype=str(packed.dtype),
                             selected_expert_sha256=digests)
    record(arm, rank, "native-route", tensors, dict(row=row, block_m=routing.block_m,
           intermediate_shape=list(intermediate.shape), intermediate_dtype=str(intermediate.dtype),
           external_scale_swizzle=scale_swizzle, applies_weights_on_input=weighted_input,
           packing=layouts))
