"""Passive layer-2 probe. It does not set legacy GDN or HC witness flags."""
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
import json

ROOT = Path("/width-layer-captures")


def coordinate():
    from vllm.forward_context import get_forward_context
    return getattr(get_forward_context(), "ie017_coordinate", None)


def observe(coord, name, value, **meta):
    import torch

    label, owner, row = coord
    rank = torch.distributed.get_rank()
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    with (ROOT / f"ie017-gdn-rank{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(label=label, request=owner, row=row, boundary=name,
                              sha256=sha256(raw).hexdigest(), **meta)), file=f)


def component(stage, value, indices):
    coord = coordinate()
    if coord is None or value is None:
        return
    row = coord[2]
    if indices is not None:
        members = indices.tolist()
        if row not in members:
            return
        row = members.index(row)
    if row < len(value):
        observe(coord, stage, value[row])


def entry(module, metadata, qkvz, ba):
    coord = coordinate()
    if coord is None or metadata.spec_sequence_masks is not None:
        return
    row = coord[2]
    starts = metadata.non_spec_query_start_loc.tolist()
    slot = int(metadata.non_spec_state_indices_tensor[bisect_right(starts, row) - 1])
    if slot <= 0:
        raise ValueError("invalid GDN focal state slot")
    geometry = dict(prefills=metadata.num_prefills, decodes=metadata.num_decodes)
    observe(coord, "entry-qkvz", qkvz[row], **geometry)
    observe(coord, "entry-ba", ba[row])
    observe(coord, "entry-convolution-state", module.kv_cache[0][slot])
    observe(coord, "entry-recurrent-state", module.kv_cache[1][slot])
