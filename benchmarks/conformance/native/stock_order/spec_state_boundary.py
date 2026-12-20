"""Resolve the checked focal state slots using the actual GDN query partition."""

from bisect import bisect_right

from fixed_gdn_norm import replay_fixed_norm_tile


def locate_state(
    row, starts, slots, *, indices=None, accepted=None,
):
    """Return convolution slot, recurrent slot, verifier offset and convolution start."""
    if indices is not None:
        try:
            row = indices.index(row)
        except ValueError:
            return None
    if not starts or not 0 <= row < starts[-1]:
        return None
    sequence = bisect_right(starts, row) - 1
    offset = row - starts[sequence]
    if accepted is None:
        conv = recurrent = slots[sequence]
        column = 0
    else:
        column = accepted[sequence] - 1
        if not 0 <= column < len(slots[sequence]):
            raise ValueError("invalid accepted state column")
        conv, recurrent = slots[sequence][0], slots[sequence][column]
    if conv <= 0 or recurrent <= 0:
        raise ValueError("invalid focal state slot")
    return conv, recurrent, offset, column


def convolution_window(storage, width, start, *, dim_first):
    """Select the committed logical window read by the pinned GDN kernel."""
    values = storage if dim_first else storage.transpose(-1, -2)
    end = start + width - 1
    if width < 2 or start < 0 or end > values.shape[-1]:
        raise ValueError("invalid committed convolution window")
    return values[..., start:end]


def logical_convolution_window(storage, prior_rows, width, start, *, dim_first):
    """Reconstruct the focal window from entry storage and preceding raw QKV rows."""
    import torch

    entry = convolution_window(storage, width, start, dim_first=dim_first)
    if prior_rows.ndim != 2 or prior_rows.shape[1] != entry.shape[0]:
        raise ValueError("preceding convolution rows do not match the channel layout")
    if prior_rows.device != entry.device or prior_rows.dtype != entry.dtype:
        raise ValueError("preceding convolution rows do not match entry storage")
    keep = width - 1
    if prior_rows.shape[0] >= keep:
        return prior_rows[-keep:].transpose(0, 1)
    return torch.cat((entry[:, prior_rows.shape[0]:], prior_rows.transpose(0, 1)), dim=-1)


def recurrent_predecessor_slot(slots, verifier_offset):
    """Identify the preceding materialized write in the same verifier sequence."""
    if not 0 < verifier_offset < len(slots):
        raise ValueError("focal verifier row has no in-partition predecessor")
    predecessor = slots[verifier_offset - 1]
    if predecessor <= 0 or slots.count(predecessor) != 1:
        raise ValueError("predecessor state slot is invalid or aliased")
    return predecessor


def capture(module, metadata, qkvz, ba, role):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    from focal_gdn import coordinate, observe

    coord = coordinate()
    if coord is None:
        return
    row = coord[2]
    spec = metadata.spec_sequence_masks is not None
    if spec and metadata.spec_token_indx is not None:
        indices = metadata.spec_token_indx.tolist()
    else:
        indices = None
    args = (
        metadata.spec_query_start_loc, metadata.spec_state_indices_tensor,
        metadata.num_accepted_tokens, indices,
    ) if spec else (
        metadata.non_spec_query_start_loc, metadata.non_spec_state_indices_tensor, None, None,
    )
    starts, slots, accepted, indices = args
    if spec and indices is not None and row not in indices:
        starts = metadata.non_spec_query_start_loc
        slots = metadata.non_spec_state_indices_tensor
        accepted = None
        indices = metadata.non_spec_token_indx.tolist()
    if starts is None or slots is None:
        return
    accepted_values = accepted.tolist() if accepted is not None else None
    state = locate_state(row, starts.tolist(), slots.tolist(), indices=indices,
                         accepted=accepted_values)
    if state is None:
        return
    conv, recurrent, offset, window_start = state
    meta = dict(position=get_forward_context().ie023_position, speculative=accepted is not None,
                verifier_offset=offset)
    observe(coord, role + "-qkvz", qkvz[row], **meta)
    observe(coord, role + "-ba", ba[row], **meta)
    storage = module.kv_cache[0][conv]
    observe(coord, role + "-conv-storage", storage, **meta)
    observe(coord, role + "-conv-window", convolution_window(
        storage, module.conv1d.weight.shape[-1], window_start,
        dim_first=is_conv_state_dim_first()), **meta)
    if role in ("layer2-entry", "layer22-entry", "layer25-entry"):
        # The raw QKVZ projection is interleaved on some checkpoints. Reuse
        # the actual unpacker before reconstructing the convolution history.
        local_row = row if indices is None else indices.index(row)
        prior = list(range(row - offset, row)) if indices is None else indices[local_row - offset:local_row]
        if prior:
            mixed_qkv, _, _, _ = module.prepare_gdn_attention_core_inputs(qkvz[prior], ba[prior], len(prior))
        else:
            channels = storage.shape[0 if is_conv_state_dim_first() else 1]
            mixed_qkv = storage.new_empty((0, channels))
        window = logical_convolution_window(
            storage, mixed_qkv, module.conv1d.weight.shape[-1], window_start,
            dim_first=is_conv_state_dim_first(),
        )
        observe(coord, role + "-conv-logical-focal", window, **meta)
    observe(coord, role + "-recurrent-entry", module.kv_cache[1][recurrent], **meta)


def capture_recurrent_predecessor(module, metadata, layer=2):
    """Observe the verifier's materialized write immediately preceding the focal row."""
    from vllm.forward_context import get_forward_context

    from focal_gdn import coordinate, observe

    coord = coordinate()
    if coord is None or metadata.spec_sequence_masks is None:
        return
    row = coord[2]
    indices = metadata.spec_token_indx
    if indices is not None:
        members = indices.tolist()
        if row not in members:
            return
        row = members.index(row)
    starts = metadata.spec_query_start_loc.tolist()
    if not starts or not 0 <= row < starts[-1]:
        return
    sequence = bisect_right(starts, row) - 1
    offset = row - starts[sequence]
    if offset == 0:
        return
    slots = metadata.spec_state_indices_tensor.tolist()
    predecessor = recurrent_predecessor_slot(slots[sequence], offset)
    if sum(slot == predecessor for peers in slots for slot in peers) != 1:
        raise ValueError("predecessor state slot is shared by verifier sequences")
    state = module.kv_cache[1]
    if predecessor >= state.shape[0]:
        raise ValueError("predecessor state slot exceeds the recurrent pool")
    position = get_forward_context().ie023_position
    observe(coord, f"layer{layer}-entry-recurrent-predecessor-write", state[predecessor],
            position=position, speculative=True, verifier_offset=offset)


def capture_focal_component(stage, value, indices=None, *, layer=2):
    """Hash an actual GDN intermediate row without legacy witness flags."""
    from vllm.forward_context import get_forward_context

    from focal_gdn import coordinate, observe

    if value is None or stage not in (
        "post-convolution", "recurrent-output", "core-before-norm",
        "gate-z", "gated-norm", "output-projection",
    ):
        return
    coord = coordinate()
    if coord is None:
        return
    row = coord[2]
    if indices is not None:
        members = indices.tolist()
        if row not in members:
            return
        row = members.index(row)
    if row >= len(value):
        raise ValueError("GDN component did not contain the authenticated focal row")
    observe(coord, f"layer{layer}-component-{stage}", value[row],
            position=get_forward_context().ie023_position)


def replay_focal_norm(norm, core, gate, result, *, substitute=False, fixed_candidate=False, layer=25):
    """Evaluate the authenticated Layer 25 row alone using the loaded norm."""
    from vllm.forward_context import get_forward_context

    from focal_gdn import ROOT, coordinate, observe

    coord = coordinate()
    if coord is None:
        return result
    row = coord[2]
    if not 0 <= row < len(core) or core.shape[0] not in (2, 8) or len(gate) != len(core):
        raise ValueError("unexpected layer-25 norm replay geometry")
    if layer not in (22, 25):
        raise ValueError("unrecognized guarded norm layer")
    focal_position = {22: 27, 25: 25}[layer]
    solo = norm(core[row:row + 1].clone(), gate[row:row + 1].clone())
    position = get_forward_context().ie023_position
    observe(coord, f"layer{layer}-component-norm-weight", norm.weight, position=position,
            shape=list(norm.weight.shape), dtype=str(norm.weight.dtype))
    observe(coord, f"layer{layer}-component-norm-single-row", solo[0], position=position,
            shape=list(core.shape), core_strides=list(core.stride()),
            gate_strides=list(gate.stride()), dtype=str(core.dtype))
    observe(coord, f"layer{layer}-component-norm-live-row", result[row], position=position)


    if not substitute or coord[0] != "held-width3" or position != focal_position:
        return result

    import hashlib
    import json
    import torch

    if torch.distributed.get_rank() != 0:
        return result
    filename = "ie024-norm-focal-control.json" if layer == 25 else "ie024-norm-layer22-control.json"
    expected = json.loads((ROOT / filename).read_text())
    if core.shape[0] != 8 or expected["position"] != position:
        raise ValueError("unexpected geometry for the focal causal norm intervention")
    operands = dict(core=core[row], gate=gate[row], weight=norm.weight,
                    stock=result[row], single=solo[0])
    actual = {name: hashlib.sha256(
        value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        for name, value in operands.items()}
    if actual != expected["sha256"] or actual["stock"] == actual["single"]:
        raise ValueError("focal normalization operands or replay differ from the frozen witness")
    selected = solo[0]
    if fixed_candidate:
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import calc_rows_per_block

        rows_per_block = calc_rows_per_block(core.shape[1], core.device)
        selected = replay_fixed_norm_tile(norm, core, gate, rows_per_block=rows_per_block)[row]
        if not torch.equal(selected.view(torch.uint8), solo[0].view(torch.uint8)):
            raise ValueError("fixed-tile batch did not reproduce the frozen single-row result")
    candidate = result.clone()
    candidate[row].copy_(selected)
    observe(coord, f"layer{layer}-component-norm-effective-row", candidate[row], position=position,
            fixed_candidate=fixed_candidate)
    return candidate

def capture_projection_before_reduce(layer, operand, result):
    """Record the native matrix result before any tensor-parallel collective."""
    from vllm.forward_context import get_forward_context

    from focal_gdn import coordinate, observe

    coord = coordinate()
    if coord is None:
        return
    row = coord[2]
    if not 0 <= row < len(operand) or len(operand) != len(result):
        raise ValueError("unexpected layer-25 rank-local projection geometry")
    meta = dict(position=get_forward_context().ie023_position,
                reduce_results=layer.reduce_results,
                backend=type(layer.quant_method).__name__,
                shape=list(operand.shape), strides=list(operand.stride()))
    observe(coord, "layer25-component-projection-operand", operand[row], **meta)
    observe(coord, "layer25-component-projection-rank-local", result[row], **meta)



def observe_fixed_norm_tile(norm, core, gate):
    """Compare a fixed-tiling batched launch with the stock focal oracle."""
    from vllm.forward_context import get_forward_context
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import calc_rows_per_block

    from focal_gdn import coordinate, observe

    coord = coordinate()
    if coord is None:
        return
    row = coord[2]
    if not 0 <= row < len(core) or core.shape[0] not in (2, 8):
        raise ValueError("unexpected fixed-tile norm replay geometry")
    fixed = calc_rows_per_block(core.shape[1], core.device)
    stock = calc_rows_per_block(core.shape[0] * core.shape[1], core.device)
    result = replay_fixed_norm_tile(norm, core, gate, rows_per_block=fixed)
    observe(coord, "layer25-component-norm-fixed-tile", result[row],
            position=get_forward_context().ie023_position, rows_per_block=fixed,
            stock_rows_per_block=stock)

    # Hold the focal bytes and observed layouts constant across live batch
    # widths. This is a shadow diagnostic; the model still consumes stock.
    import torch

    for width in (1, 2, 4, 8):
        shape = (width, *core.shape[1:])
        same_core = torch.empty_strided(shape, core.stride(), dtype=core.dtype, device=core.device)
        same_gate = torch.empty_strided(shape, gate.stride(), dtype=gate.dtype, device=gate.device)
        same_core.copy_(core[row:row + 1].expand(shape))
        same_gate.copy_(gate[row:row + 1].expand(shape))
        stock_batch = norm(same_core, same_gate)
        fixed_batch = replay_fixed_norm_tile(norm, same_core, same_gate, rows_per_block=fixed)
        for mode, output in (("stock", stock_batch), ("fixed", fixed_batch)):
            observe(coord, f"layer25-component-norm-same-input-{mode}-{width}", output[-1],
                    position=get_forward_context().ie023_position, width=width,
                    shape=list(shape), core_strides=list(same_core.stride()),
                    gate_strides=list(same_gate.stride()))
