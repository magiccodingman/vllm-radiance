"""Observe the focal recurrent and convolution pre-state without mutation."""
from bisect import bisect_right

from focal_gdn import coordinate, observe


def entry(module, metadata, qkvz, ba):
    coord = coordinate()
    if coord is None or metadata.spec_sequence_masks is not None:
        return
    row = coord[2]
    slots = metadata.non_spec_query_start_loc.tolist()
    slot = int(metadata.non_spec_state_indices_tensor[bisect_right(slots, row) - 1])
    if slot <= 0:
        raise ValueError("invalid follow-on GDN slot")
    observe(coord, "followon-entry-qkvz", qkvz[row])
    observe(coord, "followon-entry-ba", ba[row])
    observe(coord, "followon-entry-convolution-state", module.kv_cache[0][slot])
    observe(coord, "followon-entry-recurrent-state", module.kv_cache[1][slot])
