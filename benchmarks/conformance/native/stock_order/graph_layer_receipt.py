"""Diagnostic-only device snapshots of decoder outputs during FULL graph replay."""
from hashlib import sha256
import json

STAGES = ("attention-output", "mlp-output")
GDN_STAGES = ("attention-input", "projected-qkvz", "projected-ba", "post-convolution",
              "recurrent-output", "core-before-norm", "gate-z", "gated-norm")


def capture_prefill_activation(module, stage, value):
    from vllm.forward_context import get_forward_context

    rows = getattr(get_forward_context(), "radiance_gdn_prefill_rows", None)
    if not rows or value is None or value.ndim < 2:
        return
    import torch

    # The matrix always resumes a 1424-token focal span. The other owner's
    # matched arms use 1422 or 1429 tokens.
    grouped = {}
    for index, (owner, position) in rows.items():
        grouped.setdefault(owner, []).append((index, position))
    for owner, pairs in grouped.items():
        if len(pairs) != 1424:
            continue
        first, position = pairs[0]
        expected = [(first + i, position + i) for i in range(len(pairs))]
        if pairs != expected or first + len(pairs) > value.shape[0]:
            raise ValueError("prefill activation span has invalid row custody")
        span = value[first:first + len(pairs)]
        limit = 16 * 1024 * 1024
        row_bytes = span[0].numel() * span.element_size()
        if not 0 < row_bytes <= limit:
            raise ValueError("prefill activation row exceeds the capture bound")
        batch_rows = min(64, limit // row_bytes)
        hashes = []
        for chunk in span.split(batch_rows, dim=0):
            data = chunk.detach().contiguous().view(torch.uint8).cpu().numpy()
            hashes.extend(sha256(row.tobytes()).hexdigest() for row in data)
        rank = torch.distributed.get_rank()
        with (module.radiance_graph_prefill_root / f"ie024-prefill-activations-rank{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(owner=owner, first=position, stage=stage, rows=hashes)), file=out)


def capture_gdn(module, stage, value, indices=None):
    buffers = getattr(module, "radiance_graph_gdn_buffers", None)
    if (buffers is not None and value is not None and value.shape[0] > 8
            and stage in ("attention-input", "projected-qkvz", "projected-ba")):
        capture_prefill_activation(module, stage, value)
    if (buffers is None or stage not in GDN_STAGES or value is None
            or value.ndim < 2 or value.shape[0] != 8):
        return
    if indices is not None and (indices.ndim != 1 or indices.numel() != 8):
        return
    if stage not in buffers:
        buffers[stage] = value.new_empty(value.shape)
    if indices is None:
        buffers[stage].copy_(value)
    else:
        buffers[stage].index_copy_(0, indices.to(dtype=module.radiance_graph_gdn_index_dtype), value)



def capture_gdn_entry(module, pool, slots, starts, *, accepted, after):
    state = getattr(module, "radiance_graph_gdn_entry", None)
    if (state is None or after or accepted is None or tuple(accepted.shape) != (2,)
            or slots.ndim != 2 or slots.shape[0] != 2 or starts.shape[0] != 3):
        return
    import torch

    column = (accepted - 1).to(torch.long)
    safe_column = column.clamp(0, slots.shape[1] - 1)
    selected = slots.gather(1, safe_column[:, None]).squeeze(1).to(torch.long)
    if not state:
        state["state"] = pool.new_empty((2, *pool.shape[1:]))
        state["slots"] = selected.new_empty(2)
        state["accepted"] = accepted.new_empty(2)
        state["starts"] = starts.new_empty(3)
    state["state"].copy_(pool.index_select(0, selected.clamp(0, pool.shape[0] - 1)))
    state["slots"].copy_(selected)
    state["accepted"].copy_(accepted)
    state["starts"].copy_(starts)



def capture_gdn_prefill(module, pool, slots, starts, has_initial, token_indices,
                        decode_tokens, context, *, after, operands=None):
    rows = getattr(context, "radiance_gdn_prefill_rows", None)
    if not rows:
        return
    import torch

    offsets = starts.tolist()
    source = token_indices.tolist() if token_indices is not None else None
    for seq, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if end <= start:
            continue
        first, last = decode_tokens + start, decode_tokens + end - 1
        if source is not None:
            first, last = source[first], source[last]
        if first not in rows or last not in rows:
            continue
        owner, first_pos = rows[first]
        final_owner, last_pos = rows[last]
        state_slot = int(slots[seq])
        initial = bool(has_initial[seq])
        if owner != final_owner or last_pos - first_pos + 1 != end - start or state_slot <= 0:
            raise ValueError("layer-eight prefill trace failed request/state custody")
        fingerprint = None
        if after or initial:
            value = pool[state_slot].detach().cpu().contiguous().view(torch.uint8)
            fingerprint = sha256(value.numpy().tobytes()).hexdigest()
        operand_hashes = {}
        if not after and operands is not None:
            for name, tensor in operands.items():
                if tensor.ndim < 3 or tensor.shape[0] != 1 or tensor.shape[1] != offsets[-1]:
                    raise ValueError(f"unexpected packed prefill operand for {name}")
                span = tensor[0, start:end]
                if span.numel() * span.element_size() > 16 * 1024 * 1024:
                    raise ValueError(f"prefill operand receipt exceeds 16 MiB for {name}")
                packed = span.detach().contiguous().view(torch.uint8).cpu()
                operand_hashes[name] = sha256(packed.numpy().tobytes()).hexdigest()
        rank = torch.distributed.get_rank()
        with (module.radiance_graph_prefill_root / f"ie024-prefill-state-rank{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(owner=owner, first=first_pos, last=last_pos, slot=state_slot,
                                  initial=initial, phase="write" if after else "read",
                                  backend=module.gdn_prefill_backend, sha256=fingerprint,
                                  operands=operand_hashes)), file=out)


def prefill_focus_positions(value):
    positions = tuple(map(int, value.split(",")))
    if not 1 <= len(positions) <= 8 or len(set(positions)) != len(positions) or min(positions) < 0:
        raise ValueError("invalid bounded prefill observer positions")
    return positions


def capture_qsa_prefill_boundary(layer, stage, value):
    import os
    from pathlib import Path

    selected = os.getenv("RADIANCE_GRAPH_RECEIPT_QSA_LAYER")
    if selected is not None and f".layers.{int(selected)}." in layer.layer_name:
        capture_prefill_boundary(
            int(selected), stage, value, Path("/width-layer-captures"), "qsa-selected-prefill",
            focal_position=prefill_focus_positions(os.getenv("RADIANCE_GRAPH_RECEIPT_PREFILL_POSITION", "10974")),
        )
    if ".layers.7." in layer.layer_name:
        capture_prefill_boundary(7, stage, value, Path("/width-layer-captures"), "qsa-prefill")


def capture_prefill_boundary(layer_index, stage, value, root, receipt, *, focal_position=10974):
    from collections import Counter

    import torch
    from vllm.forward_context import get_forward_context

    rows = getattr(get_forward_context(), "radiance_gdn_prefill_rows", None)
    if not rows:
        return
    counts = Counter(owner for owner, _ in rows.values())
    positions = (focal_position,) if isinstance(focal_position, int) else focal_position
    for row, (owner, position) in rows.items():
        if position not in positions or counts[owner] != 1424:
            continue
        if value.ndim < 2 or value.shape[0] != len(rows):
            raise ValueError("prefill boundary is not aligned with its token owners")
        data = value[row].detach().contiguous().view(torch.uint8).cpu()
        fingerprint = sha256(data.numpy().tobytes()).hexdigest()
        rank = torch.distributed.get_rank()
        with (root / f"ie024-{receipt}-rank{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(owner=owner, position=position, layer=layer_index,
                                  stage=stage, sha256=fingerprint)), file=out)


def capture(layer, stage, value):
    if (layer.layer_idx <= getattr(layer, "radiance_graph_prefill_last_layer", 8)
            and value.shape[0] > 8
            and stage in ("input", "attention-input", "attention-output", "mlp-output")):
        capture_prefill_boundary(layer.layer_idx, stage, value,
                                 layer.radiance_graph_boundary_root, "prefill-boundary",
                                 focal_position=layer.radiance_graph_prefill_position)
    if stage == "attention-input" and getattr(layer, "radiance_graph_observe_gdn", False):
        capture_gdn(layer.linear_attn, stage, value)
    buffers = getattr(layer, "radiance_graph_layer_buffers", None)
    if buffers is None or stage not in STAGES or value.ndim != 2 or value.shape[0] != 8:
        return
    if stage not in buffers:
        buffers[stage] = value.new_empty(value.shape)
    buffers[stage].copy_(value)


class GraphLayerReceipt:
    def __init__(self, root, modules):
        import torch

        self.root = root
        self.layers = sorted(
            (module for module in modules if type(module).__name__ == "Qwen4ExpDecoderLayer"),
            key=lambda module: module.layer_idx,
        )
        if [layer.layer_idx for layer in self.layers] != list(range(len(self.layers))) or not self.layers:
            raise ValueError("unexpected Qwen4 decoder inventory for graph layer receipts")
        import os

        selected_gdn = int(os.getenv("RADIANCE_GRAPH_RECEIPT_GDN_LAYER", "8"))
        if not 0 <= selected_gdn < len(self.layers) or not hasattr(self.layers[selected_gdn], "linear_attn"):
            raise ValueError("expected a linear-attention layer for graph GDN receipts")
        focal_position = prefill_focus_positions(os.getenv("RADIANCE_GRAPH_RECEIPT_PREFILL_POSITION", "10974"))
        for layer in self.layers:
            layer.radiance_graph_prefill_position = focal_position
            layer.radiance_graph_prefill_last_layer = selected_gdn
            layer.radiance_graph_observe_gdn = layer.layer_idx == selected_gdn
            layer.radiance_graph_layer_buffers = {}
            layer.radiance_graph_boundary_root = self.root
        self.gdn = self.layers[selected_gdn].linear_attn
        self.gdn.radiance_graph_gdn_buffers = {}
        self.gdn.radiance_graph_gdn_index_dtype = torch.long
        self.gdn.radiance_graph_gdn_entry = {}
        self.gdn.radiance_graph_prefill_root = self.root

    def record(self, batch, graph_mode, mask):
        if graph_mode.name != "FULL" or batch.num_tokens_after_padding != 8:
            return
        import torch

        positions = batch.positions.tolist()
        owned = mask[:8].tolist()
        focused = [index for index, pos in enumerate(positions) if pos == 12305 and owned[index]]
        if not focused:
            return
        slots = batch.query_start_loc.tolist()
        if (len(batch.req_ids) != 2 or slots[:3] != [0, 4, 8] or not all(owned)
                or any(set(layer.radiance_graph_layer_buffers) != set(STAGES) for layer in self.layers)):
            raise ValueError("graph receipt does not cover the expected owned M8 decoder window")
        snapshots = torch.stack([
            layer.radiance_graph_layer_buffers[stage][focused]
            for layer in self.layers for stage in STAGES
        ]).detach().cpu().contiguous().view(torch.uint8)
        gdn_snapshots = {
            stage: tensor.detach().cpu().contiguous().view(torch.uint8)
            for stage, tensor in self.gdn.radiance_graph_gdn_buffers.items()
        }
        entry = self.gdn.radiance_graph_gdn_entry
        state_bytes = None
        if entry:
            accepted = entry["accepted"].tolist()
            state_slots = entry["slots"].tolist()
            if (entry["starts"].tolist() != [0, 4, 8]
                    or any(count < 1 or count > 4 for count in accepted)
                    or any(index <= 0 for index in state_slots)):
                raise ValueError("invalid recurrent entry metadata for FULL M8")
            state_bytes = entry["state"].detach().cpu().contiguous().view(torch.uint8)
        for index, row in enumerate(focused):
            slot = row // 4
            records = [
                [layer.layer_idx, stage, sha256(snapshots[offset, index].numpy().tobytes()).hexdigest()]
                for offset, (layer, stage) in enumerate(
                    (layer, stage) for layer in self.layers for stage in STAGES)
            ]
            rank = torch.distributed.get_rank()
            with (self.root / f"ie024-graph-layer-rank{rank}.jsonl").open("a") as out:
                print(json.dumps(dict(owner=batch.req_ids[slot], row=row, position=positions[row],
                                      records=records,
                                      gdn={stage: sha256(value[row].numpy().tobytes()).hexdigest()
                                           for stage, value in gdn_snapshots.items()},
                                      gdn_span={stage: [
                                          sha256(value[index].numpy().tobytes()).hexdigest()
                                          for index in range(4 * slot, 4 * slot + 4)]
                                          for stage, value in gdn_snapshots.items()},
                                      gdn_entry=(
                                          dict(accepted=accepted[slot], slot=state_slots[slot],
                                               sha256=sha256(state_bytes[slot].numpy().tobytes()).hexdigest())
                                          if state_bytes is not None else None))), file=out)
