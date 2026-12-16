"""Bounded host-metadata capture for a fixed-width diagnostic run."""

import hashlib
import hmac
import json
import os
import time
from contextvars import ContextVar
from pathlib import Path

_COUNTER = 0
_LIMIT = 32


def make_record(batch, proposed, graph_mode, adaptive, key):
    owners = list(batch.req_ids)
    n = len(owners)
    record = {
        "graph_mode": graph_mode,
        "real_rows": int(batch.num_tokens),
        "padded_rows": int(batch.num_tokens_after_padding),
        "owners": [hmac.new(key, owner.encode(), hashlib.sha256).hexdigest() for owner in owners],
        "proposed_drafts": [len(proposed.get(owner, ())) for owner in owners],
        "computed_tokens_host": [int(x) for x in batch.num_computed_tokens_np[:n]],
    }
    if adaptive or batch.num_admitted_draft_tokens is not None:
        record["status"] = "unsupported_device_reallocation"
        return record
    record["status"] = "host_fixed_width"
    record["query_starts"] = [int(x) for x in batch.query_start_loc_np[:n + 1]]
    record["logit_offsets"] = [int(x) for x in batch.cu_num_logits_np[:n + 1]]
    return record


def observe(batch, proposed, graph_mode, adaptive):
    global _COUNTER
    root = _observer_directory()
    if not root or not proposed or _COUNTER >= _LIMIT:
        return
    if not (Path(root) / "enabled").is_file():
        return
    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    rank = dist.get_rank()
    record = make_record(batch, proposed, graph_mode, adaptive, key)
    record.update(rank=rank, step=_COUNTER)
    with (Path(root) / f"rank-{rank}-step-{_COUNTER:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _COUNTER += 1


_STATE_COUNTER = 0
_STATE_LIMIT = 8


def observe_state(model_state, batch, proposed, graph_mode, adaptive, block_tables):
    """Record actual pre-copy indices. Synchronizes only under a private marker."""
    global _STATE_COUNTER
    root = _observer_directory()
    if (not root or not proposed or _STATE_COUNTER >= _STATE_LIMIT
            or not (Path(root) / "state-enabled").is_file()):
        return
    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    record = make_record(batch, proposed, graph_mode, adaptive, key)
    record.update(rank=dist.get_rank(), step=_STATE_COUNTER, clock_ns=time.monotonic_ns())
    if not getattr(model_state, "prefix_caching", False):
        record["state_status"] = "prefix_caching_inactive"
    elif record["status"] != "host_fixed_width" or not 1 <= batch.num_reqs <= 2:
        record["state_status"] = "unsupported_descriptor"
    else:
        idx = batch.idx_mapping[:batch.num_reqs]
        source = model_state._mamba_src_col_gpu.index_select(0, idx).tolist()
        destination = model_state._mamba_state_idx_gpu.index_select(0, idx).tolist()
        offset = model_state._mamba_src_off_gpu.index_select(0, idx).tolist()
        accepted = model_state.num_accepted_tokens_gpu.index_select(0, idx).tolist()
        slots = idx.tolist()
        rows = []
        for group in model_state._mamba_ctx.mamba_group_ids:
            table = block_tables.block_tables[group].gpu
            for slot, src, dst in zip(slots, source, destination):
                if not 0 <= slot < table.shape[0] or not (
                    -1 <= src < table.shape[1] and 0 <= dst < table.shape[1]
                ):
                    raise ValueError("state pre-copy index outside the recorded table")
            for slot, src, dst in zip(slots, source, destination):
                rows.append({
                    "group": int(group),
                    "source_block": None if src < 0 else int(table[slot, src].item()),
                    "destination_block": int(table[slot, dst].item()),
                })
        record.update(
            state_status="synchronized_precopy_indices",
            source_columns=source, destination_columns=destination,
            source_token_offsets=offset, accepted_after_precopy=accepted,
            blocks=rows,
        )
    with (Path(root) / f"state-rank-{record['rank']}-step-{_STATE_COUNTER:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _STATE_COUNTER += 1


_PREFILL_COUNTER = 0
_PREFILL_LIMIT = 32


def observe_prefill(batch, graph_mode):
    """Save host-known prompt chunks before dispatch, with no tensor copy."""
    global _PREFILL_COUNTER
    root = _observer_directory()
    if (not root or not batch.has_prefill or _PREFILL_COUNTER >= _PREFILL_LIMIT
            or not (Path(root) / "prefill-enabled").is_file()):
        return
    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("prefill observation requires a run-local 32-byte key")
    record = make_record(batch, {}, graph_mode, batch.num_admitted_draft_tokens is not None, key)
    n = len(batch.req_ids)
    record.update(
        rank=dist.get_rank(), step=_PREFILL_COUNTER,
        is_prefilling_host=[bool(x) for x in batch.is_prefilling_np[:n]],
        prefill_lengths_host=[int(x) for x in batch.prefill_len_np[:n]],
        computed_prefill_host=[int(x) for x in batch.num_computed_prefill_tokens_np[:n]],
    )
    with (Path(root) / f"prefill-rank-{record['rank']}-step-{_PREFILL_COUNTER:03}.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
        f.write("\n")
    _PREFILL_COUNTER += 1


_PACKET_LIMIT = 32
_PACKET_MAX_ROWS = 8
_PACKET_MAX_GROUPS = 16
_PACKET_COUNTS = {}
_PACKET_RECORDS = []
_PACKET_ARENA = None
_PACKET_DRAINED = False
_ACTIVE_PACKET = None
_SUCCESSOR_PACKET = None
_SUCCESSOR_LAYER2_MODEL_SITES = frozenset({
    "input", "prior_block", "prior_injection", "after_ple", "pre_mix_block",
    "pre_mix_injection", "attention_residual", "attention_input", "attention_injection",
    "attention_result", "mlp_input", "mlp_injection", "mlp_residual", "mlp_result",
})
_SUCCESSOR_HC_SITES = frozenset(
    f"successor.layer0.{part}"
    for part in ("layer_input", "mix_input", "hc_norm", "hc_down", "hc_silu", "hc_up")
)
_SUCCESSOR_EXIT_SITES = tuple(f"exit.{layer:02d}.block" for layer in range(40))


def _successor_exit_limit(root):
    if not (root / "target-verifier-successor-exits").is_file():
        return 0
    sweep = root / "target-verifier-successor-exit-sweep"
    if not sweep.is_file():
        return 4
    scope = sweep.read_text().strip()
    if scope not in ("", "5", "8", "16"):
        raise ValueError("unsupported successor exit sweep length")
    return int(scope) if scope else 40
_STATE_ARENA = None
_STATE_ENTRIES = []
_GDN_ENTRY_LIMIT = 8
_GDN_FOCAL_COMPUTED_TOKENS = 49
_GDN_FOCAL_ALLOWED = {49, 58}
_GDN_ENTRY_BUDGET = 32 * 1024**2


def _prepare_packet_capture(device):
    import torch

    # Two row vectors plus one row vector per cache group, all int64.
    shape = (_PACKET_LIMIT, 2 + _PACKET_MAX_GROUPS, _PACKET_MAX_ROWS)
    if shape[0] * shape[1] * shape[2] * 8 > 64 * 1024:
        raise ValueError("verifier packet arena exceeds its fixed budget")
    return torch.empty(shape, dtype=torch.int64, device=device)


def _drain_packet_capture(root):
    global _PACKET_DRAINED
    if not _PACKET_RECORDS:
        return
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    limit = _diagnostic_prefix(root)
    successor = (root / "target-verifier-successor").is_file()
    if successor and limit is None:
        raise ValueError("verifier successor requires a sealed focal prefix")
    if limit is not None and len(_PACKET_RECORDS) != limit["step"] + 1 + int(successor):
        raise ValueError("diagnostic verifier prefix did not reach its focal packet")
    snapshots = _PACKET_ARENA[:len(_PACKET_RECORDS)].cpu()
    for record, snapshot in zip(_PACKET_RECORDS, snapshots, strict=True):
        rows = record["real_rows"]
        ids = snapshot[0, :rows].tolist()
        starts = record["query_starts"]
        spans = list(zip(starts, starts[1:]))
        record["input_hmac"] = [_token_hmac(key, ids[start:end]) for start, end in spans]
        record["seed_hmac"] = [_token_hmac(key, ids[start:start + 1]) for start, _ in spans]
        record["draft_input_hmac"] = [_token_hmac(key, ids[start + 1:end]) for start, end in spans]
        record["positions"] = snapshot[1, :rows].tolist()
        record["cache_slots"] = snapshot[2:2 + record.pop("cache_groups"), :rows].tolist()
        with (root / f"packet-rank-{record['rank']}-step-{record['step']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")
    if successor:
        previous, following = _PACKET_RECORDS[-2:]
        prev_record, prev_values = _TARGET_VERIFIER_FRAMES[previous["step"]]
        next_record, next_values = _TARGET_VERIFIER_FRAMES[following["step"]]
        slot = next_record["slot"]
        start = following["query_starts"][slot]
        token = prev_values["sampled_ids"][0].cpu().item()
        if (prev_record["owner"] != next_record["owner"]
                or prev_values["sampled_count"].cpu().item() != 1
                or prev_values["rejected_count"].cpu().item() != 3
                or "sampled_ids" not in next_values
                or following["positions"][start] != 53
                or following["seed_hmac"][slot] != _token_hmac(key, [token])):
            raise ValueError("verifier successor did not continue the sealed emission")
    _drain_gdn_entries(root)
    drain_target_layers(root)
    drain_projection_family(root)
    if limit is None:
        drain_gdn_operands(root)
    drain_gdn_norm(root)
    drain_draft_features(root, key)
    drain_draft_queries(root)
    drain_draft_context(root)
    drain_draft_cache(root)
    drain_draft_layers(root)
    drain_draft_scaled_mm(root)
    drain_draft_scaled_mm_replays(root)
    drain_draft_coefficient_substitutions(root, key)
    drain_target_verifier(root, key)
    _drain_successor_layer2_qkvz(root)
    _drain_successor_qsa3(root)
    _PACKET_DRAINED = True


def _token_hmac(key, tokens):
    return hmac.new(key, json.dumps(tokens).encode(), hashlib.sha256).hexdigest()


def _diagnostic_prefix(root):
    limit_file = root / "packet-diagnostic-prefix"
    if not limit_file.is_file():
        return None
    limit = json.loads(limit_file.read_text())
    if (set(limit) != {"step", "query_starts", "computed_tokens_host", "proposal_hmac"}
            or type(limit["step"]) is not int or not 0 <= limit["step"] < _PACKET_LIMIT):
        raise ValueError("invalid diagnostic verifier prefix")
    return limit


def _retain_packet_in_diagnostic_prefix(root, packet):
    """Keep the history through one declared verifier witness."""
    limit = _diagnostic_prefix(root)
    if limit is None:
        return True
    if packet["step"] > limit["step"]:
        return False
    if packet["step"] == limit["step"] and any(packet[key] != value for key, value in limit.items()):
        raise ValueError("diagnostic verifier prefix reached the wrong focal packet")
    return True


def _successor_slot(previous, following):
    previous_slot = previous["computed_tokens_host"].index(53)
    owner = previous["owners"][previous_slot]
    if owner not in following["owners"]:
        return None
    slot = following["owners"].index(owner)
    # The scheduler's host count may still include rejected draft rows.
    # Device position and the previously sampled seed are verified at drain.
    return slot


def observe_packet(batch, proposed, graph_mode, adaptive, slot_mappings):
    """Keep device row snapshots on-device until an out-of-wave drain."""
    global _PACKET_ARENA, _ACTIVE_PACKET, _SUCCESSOR_PACKET
    _ACTIVE_PACKET = _SUCCESSOR_PACKET = None
    if os.getenv("RADIANCE_GROUPED_OBSERVER_RESIDENT") == "1":
        import torch.distributed as dist

        if dist.get_world_size() != 2:
            raise ValueError("resident observer requires exactly two workers")
        _activate_resident_panel(graph_mode, dist.get_rank())
    directory = _observer_directory()
    if not directory:
        return
    root = Path(directory)
    enabled = (root / "packet-enabled").is_file()
    if not enabled:
        if _PACKET_ARENA is None and (root / "packet-prepare").is_file():
            _PACKET_ARENA = _prepare_packet_capture(slot_mappings.device)
        if _PACKET_ARENA is not None and not _PACKET_DRAINED and (root / "packet-drain").is_file():
            _drain_packet_capture(root)
        return
    if _PACKET_ARENA is None or _PACKET_DRAINED:
        raise ValueError("verifier packet capture requires fresh preallocated storage")
    step = len(_PACKET_RECORDS)
    if not proposed or step >= _PACKET_LIMIT:
        return
    owners = tuple(batch.req_ids)
    if (graph_mode != "NONE" or adaptive or batch.num_admitted_draft_tokens is not None
            or len(owners) not in (1, 2) or len(owners) != len(set(owners))
            or not 2 <= batch.num_tokens == batch.num_tokens_after_padding <= _PACKET_MAX_ROWS
            or any(batch.is_prefilling_np[:len(owners)])):
        return
    limit = _diagnostic_prefix(root)
    successor = (root / "target-verifier-successor").is_file()
    if successor and limit is None:
        raise ValueError("verifier successor requires a sealed focal prefix")
    awaiting_successor = successor and step == limit["step"] + 1
    if not awaiting_successor and _PACKET_COUNTS.get(owners, 0) >= 3:
        return

    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    record = make_record(batch, proposed, graph_mode, adaptive, key)
    starts = record["query_starts"]
    rows = record["real_rows"]
    if starts[0] != 0 or starts[-1] != rows or any(
        end - start != drafts + 1 or not 0 <= drafts <= 3
        for start, end, drafts in zip(starts, starts[1:], record["proposed_drafts"])
    ):
        return
    if (slot_mappings.ndim != 2 or not 1 <= slot_mappings.shape[0] <= _PACKET_MAX_GROUPS
            or slot_mappings.shape[1] < rows
            or batch.input_ids.ndim != 1 or len(batch.input_ids) < rows
            or batch.positions.ndim != 1 or len(batch.positions) < rows):
        raise ValueError("device packet capture did not cover the observed rows")
    groups = slot_mappings.shape[0]
    proposal_hmac = [_token_hmac(key, [int(token) for token in proposed.get(owner, ())])
                     for owner in owners]
    packet = dict(record, rank=dist.get_rank(), step=step, cache_groups=groups,
                  proposal_hmac=proposal_hmac)
    if awaiting_successor:
        slot = _successor_slot(_PACKET_RECORDS[-1], packet)
        if slot is None:
            return
        packet["successor_slot"] = slot
    elif not _retain_packet_in_diagnostic_prefix(root, packet):
        return
    snapshot = _PACKET_ARENA[step]
    snapshot[0, :rows].copy_(batch.input_ids[:rows])
    snapshot[1, :rows].copy_(batch.positions[:rows])
    snapshot[2:2 + groups, :rows].copy_(slot_mappings[:, :rows])
    if awaiting_successor:
        _SUCCESSOR_PACKET = packet
    else:
        _ACTIVE_PACKET = packet
    _PACKET_RECORDS.append(packet)
    _PACKET_COUNTS[owners] = _PACKET_COUNTS.get(owners, 0) + 1


def _prepare_gdn_entries(conv, recurrent):
    import torch

    states = (conv, recurrent)
    sizes = [tensor[0].numel() * tensor.element_size() for tensor in states]
    if not 0 < sum(sizes) * _GDN_ENTRY_LIMIT <= _GDN_ENTRY_BUDGET:
        raise ValueError("GDN entry arena exceeds its fixed byte budget")
    return tuple(torch.empty((_GDN_ENTRY_LIMIT, 1, *t.shape[1:]), dtype=t.dtype, device=t.device)
                 for t in states)


def observe_gdn_entry(layer, metadata, conv, recurrent):
    """Snapshot one selected layer’s stock Triton reads for a recorded pure packet."""
    global _STATE_ARENA
    directory = _observer_directory()
    if not directory:
        return
    root = Path(directory)
    successor_only = (_SUCCESSOR_PACKET is not None
                      and (root / "target-verifier-successor-gdn-entry").is_file())
    layer_index = 0
    followup_layer1 = (root / "target-gdn1-followup").is_file()
    followup_layer2 = (root / "target-gdn2-followup").is_file()
    followup_layer5 = (root / "target-gdn5-followup").is_file()
    followup_layer6 = (root / "target-gdn6-followup").is_file()
    followup_layer8 = (root / "target-gdn8-followup").is_file()
    followup_layer10 = (root / "target-gdn10-operands").is_file()
    followup_layer12 = (root / "target-gdn12-operands").is_file()
    followup_layer13 = (root / "target-gdn13-operands").is_file()
    followup_layer14 = (root / "target-gdn14-operands").is_file()
    if followup_layer14:
        layer_index = 14
    elif followup_layer13:
        layer_index = 13
    elif followup_layer12:
        layer_index = 12
    elif followup_layer10:
        layer_index = 10
    elif followup_layer8:
        layer_index = 8
    elif followup_layer6:
        layer_index = 6
    elif followup_layer5:
        layer_index = 5
    elif followup_layer2:
        layer_index = 2
    elif followup_layer1:
        layer_index = 1
    elif (root / "target-gdn30-entry").is_file():
        layer_index = 30
    elif (root / "target-gdn-thirteen").is_file():
        layer_index = 13
    elif (root / "target-gdn-four").is_file():
        layer_index = 4
    elif (root / "target-gdn-two").is_file():
        layer_index = 2
    if successor_only:
        if (root / "target-verifier-successor-layers14-15").is_file():
            layer_index = 14
        elif (root / "target-verifier-successor-layer13").is_file():
            layer_index = 13
        elif (root / "target-verifier-successor-layer12").is_file():
            layer_index = 12
        elif (root / "target-verifier-successor-layer10").is_file():
            layer_index = 10
        elif (root / "target-verifier-successor-layer9").is_file():
            layer_index = 9
        elif (root / "target-verifier-successor-layer5").is_file():
            layer_index = 5
        elif (root / "target-verifier-successor-layer4").is_file():
            layer_index = 4
        else:
            layer_index = 2 if (root / "target-verifier-successor-layer2").is_file() else 0
    if not layer.prefix.endswith(f".layers.{layer_index}.linear_attn"):
        return
    if not (root / "gdn-entry-enabled").is_file():
        return
    if layer.gdn_decode_kernel != "triton":
        raise ValueError("GDN entry capture requires the pinned Triton route")
    if _STATE_ARENA is None and (root / "packet-prepare").is_file():
        _STATE_ARENA = _prepare_gdn_entries(conv, recurrent)
    packet = _SUCCESSOR_PACKET if successor_only else _ACTIVE_PACKET
    if packet is None or len(_STATE_ENTRIES) >= _GDN_ENTRY_LIMIT:
        return
    owners = len(packet["owners"])
    if successor_only:
        focal = packet["successor_slot"]
        focal_computed = packet["computed_tokens_host"][focal]
    else:
        focal_computed = int(os.getenv("RADIANCE_GROUPED_GDN_FOCAL", str(_GDN_FOCAL_COMPUTED_TOKENS)))
        checkpoint53 = any((followup_layer1, followup_layer2, followup_layer5, followup_layer6,
                            followup_layer8, followup_layer10, followup_layer12, followup_layer13,
                            followup_layer14))
        if checkpoint53:
            focal_computed = 53
        if focal_computed not in _GDN_FOCAL_ALLOWED and not checkpoint53:
            raise ValueError("GDN entry capture must use an archived focal position")
        focus = [slot for slot, computed in enumerate(packet["computed_tokens_host"])
                 if computed == focal_computed]
        if len(focus) != 1:
            return
        focal, = focus
    if metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes != owners:
        return
    if _STATE_ARENA is None:
        raise ValueError("GDN entry capture was not prepared before the measured wave")
    if successor_only and any(
        arena.shape[2:] != tensor.shape[1:] or arena.dtype != tensor.dtype or arena.device != tensor.device
        for arena, tensor in zip(_STATE_ARENA, (conv, recurrent), strict=True)
    ):
        raise ValueError("successor GDN state layout differs from the prepared arena")
    indices = metadata.spec_state_indices_tensor
    accepted = metadata.num_accepted_tokens
    starts = metadata.spec_query_start_loc
    if (indices is None or indices.ndim != 2 or indices.shape[0] < owners
            or indices.shape[1] != 4 or accepted is None or accepted.numel() < owners
            or starts is None or starts.numel() < owners + 1):
        raise ValueError("unsupported live GDN verifier metadata")
    if _STATE_ENTRIES and _STATE_ENTRIES[-1][0]["step"] == packet["step"]:
        raise ValueError("Selected GDN entry reached twice in one verifier packet")

    import torch

    ordinal = len(_STATE_ENTRIES)
    indices = indices[focal:focal + 1]
    accepted = accepted[focal:focal + 1]
    columns = (accepted.long() - 1).clamp(0, indices.shape[1] - 1)
    conv_slots = indices[:, 0].long()
    recurrent_slots = indices.gather(1, columns[:, None]).flatten().long()
    # Invalid metadata is retained and rejected at drain. Clamp diagnostic
    # gathers so a bad identifier cannot issue an out-of-bounds device read.
    torch.index_select(conv, 0, conv_slots.clamp(0, conv.shape[0] - 1),
                       out=_STATE_ARENA[0][ordinal])
    torch.index_select(recurrent, 0, recurrent_slots.clamp(0, recurrent.shape[0] - 1),
                       out=_STATE_ARENA[1][ordinal])
    _STATE_ENTRIES.append((
        dict(step=packet["step"], rank=packet["rank"], owners=owners, owner_slots=[focal],
             focal_computed=focal_computed, layer=layer_index,
             kernel_width=layer.conv1d.weight.size(-1), conv_slots=conv.shape[0],
             recurrent_slots=recurrent.shape[0]),
        indices.clone(), accepted.clone(), starts[:owners + 1].clone(),
    ))


def _open_private_capture(path, flags):
    import os

    return os.open(path, flags, 0o600)


def _drain_gdn_entries(root):
    if not _STATE_ENTRIES:
        return
    import torch

    conv, recurrent = (arena[:len(_STATE_ENTRIES)].cpu() for arena in _STATE_ARENA)
    for ordinal, (record, indices, accepted, starts) in enumerate(_STATE_ENTRIES):
        rows = []
        for owner, (slots, count) in enumerate(zip(indices.tolist(), accepted.tolist(), strict=True)):
            offset = count - 1
            end = offset + record["kernel_width"] - 1
            if (not 0 <= offset < len(slots) or end > conv.shape[-1]
                    or not 0 < slots[0] < record["conv_slots"]
                    or not 0 < slots[offset] < record["recurrent_slots"]):
                raise ValueError("captured GDN state read failed entry bounds")
            history = conv[ordinal, owner, ..., offset:end]
            state = recurrent[ordinal, owner]
            rows.append(dict(indices=slots, accepted_tokens=count, history_window=[offset, end],
                             convolution_sha256=hashlib.sha256(history.contiguous().view(
                                 torch.uint8).numpy()).hexdigest(),
                             recurrent_sha256=hashlib.sha256(state.contiguous().view(
                                 torch.uint8).numpy()).hexdigest()))
        record.update(query_starts=starts.tolist(), states=rows, history_tokens=conv.shape[-1])
        layer = record["layer"]
        if layer in (2, 5, 6, 8, 10, 12, 13, 14) and (root / f"target-gdn{layer}-operands").is_file():
            # Retain the same native slot already charged to the bounded entry arena.
            path = root / f"gdn{layer}-history-rank-{record['rank']}-step-{record['step']:03}.pt"
            with open(path, "xb", opener=_open_private_capture) as stream:
                torch.save(conv[ordinal, 0].clone(), stream)
        with (root / f"gdn-rank-{record['rank']}-step-{record['step']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_DRAFT_FEATURE_LIMIT = 8
_DRAFT_FEATURE_ROWS = 58
_DRAFT_FEATURE_BUDGET = 32 * 1024**2
_DRAFT_FEATURE_ARENA = None
_DRAFT_FEATURE_RECORDS = []


def observe_draft_features(batch, speculator, auxiliary, drafts):
    """Defer the first draft's full prompt features and emitted IDs."""
    global _DRAFT_FEATURE_ARENA
    directory = _observer_directory()
    if not directory or type(speculator).__name__ != "DFlash2Speculator":
        return
    root = Path(directory)
    if not (root / "draft-features-enabled").is_file():
        return
    if not auxiliary or not batch.has_prefill:
        return
    num = len(batch.req_ids)
    starts = batch.query_start_loc_np[:num + 1].tolist()
    if (not 1 <= num <= 2 or batch.num_tokens != batch.num_tokens_after_padding
            or starts[0] != 0 or starts[-1] != batch.num_tokens):
        return
    sources = (*auxiliary, speculator.hidden_states)
    if any(t.ndim != 2 or len(t) < starts[-1] or t.device != drafts.device for t in sources):
        raise ValueError("unsupported DFlash2 feature storage")
    if _DRAFT_FEATURE_ARENA is None and (root / "packet-prepare").is_file():
        import torch

        size = _DRAFT_FEATURE_ROWS * sum(t.shape[1] * t.element_size() for t in sources)
        if _DRAFT_FEATURE_LIMIT * (size + 3 * 8) > _DRAFT_FEATURE_BUDGET:
            raise ValueError("DFlash2 feature snapshots exceed the allocation cap")
        _DRAFT_FEATURE_ARENA = (
            tuple(torch.empty((_DRAFT_FEATURE_LIMIT, _DRAFT_FEATURE_ROWS, t.shape[1]),
                              device=t.device, dtype=t.dtype) for t in sources),
            torch.empty((_DRAFT_FEATURE_LIMIT, 3), device=drafts.device, dtype=drafts.dtype),
        )
    if not (root / "packet-enabled").is_file() or _PACKET_DRAINED:
        return
    if _DRAFT_FEATURE_ARENA is None or drafts.ndim != 2 or drafts.shape != (num, 3):
        raise ValueError("missing prepared DFlash2 feature arena or unexpected draft geometry")
    features, tokens = _DRAFT_FEATURE_ARENA
    if len(features) != len(sources) or any(a.dtype != t.dtype or a.shape[-1] != t.shape[1]
                                           for a, t in zip(features, sources)):
        raise ValueError("DFlash2 feature layout changed after preparation")
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")

    import torch.distributed as dist

    for slot, (start, end) in enumerate(zip(starts, starts[1:])):
        rows = end - start
        if (rows not in (49, 58) or int(batch.num_computed_prefill_tokens_np[slot]) != 0
                or not bool(batch.is_prefilling_np[slot])
                or int(batch.prefill_len_np[slot]) != rows):
            continue
        index = len(_DRAFT_FEATURE_RECORDS)
        if index >= _DRAFT_FEATURE_LIMIT:
            raise ValueError("too many first-draft feature snapshots")
        for arena, source in zip(features, sources, strict=True):
            arena[index, :rows].copy_(source[start:end])
        tokens[index].copy_(drafts[slot])
        _DRAFT_FEATURE_RECORDS.append(dict(
            rank=dist.get_rank(), index=index, rows=rows, slot=slot, owners=num,
            owner=hmac.new(key, batch.req_ids[slot].encode(), hashlib.sha256).hexdigest(),
        ))


def drain_draft_features(root, key):
    if not _DRAFT_FEATURE_RECORDS:
        return
    import torch

    features, tokens = _DRAFT_FEATURE_ARENA
    for record in _DRAFT_FEATURE_RECORDS:
        index, rows = record["index"], record["rows"]
        record["features"] = [
            hashlib.sha256(arena[index, :rows].cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            for arena in features
        ]
        record["proposal_hmac"] = _token_hmac(key, tokens[index].tolist())
        with (root / f"draft-feature-rank-{record['rank']}-{index:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_DRAFT_QUERY_BATCH = None
_DRAFT_QUERY_ENTRIES = []
_DRAFT_QUERY_BUDGET = 4 * 1024**2
_DRAFT_QUERY_BYTES = 0


def select_draft_query_rows(batch):
    global _DRAFT_QUERY_BATCH
    _DRAFT_QUERY_BATCH = None
    directory = _observer_directory()
    if not directory or not batch.has_prefill:
        return
    root = Path(directory)
    if not (root / "draft-query-enabled").is_file() or not (root / "packet-enabled").is_file():
        return
    owners = len(batch.req_ids)
    if not 1 <= owners <= 2 or batch.num_tokens != batch.num_tokens_after_padding:
        return
    selected = [
        (slot, int(batch.prefill_len_np[slot]), int(batch.query_start_loc_np[slot]))
        for slot in range(owners)
        if (batch.is_prefilling_np[slot] and batch.num_computed_prefill_tokens_np[slot] == 0
            and batch.prefill_len_np[slot] in (49, 58)
            and int(batch.num_scheduled_tokens[slot]) == int(batch.prefill_len_np[slot]))
    ]
    if selected:
        _DRAFT_QUERY_BATCH = (tuple(batch.req_ids), selected)


def observe_draft_query(speculator, mode, model_output, candidate_ids, scores):
    """Retain per-request query operands and outputs for a separate drain."""
    global _DRAFT_QUERY_BYTES
    if _DRAFT_QUERY_BATCH is None:
        return
    owners, selected = _DRAFT_QUERY_BATCH
    width = speculator.num_query_per_req
    if (mode != "NONE" or not 1 <= width <= 8 or len(model_output) != len(owners) * width
            or candidate_ids.ndim != 3 or candidate_ids.shape[:2] != (len(owners), 3)
            or scores.shape != (*candidate_ids.shape, candidate_ids.shape[-1])):
        raise ValueError(
            f"unexpected first-draft query geometry: {mode=}, {width=}, "
            f"output={model_output.shape}, candidates={candidate_ids.shape}, scores={scores.shape}"
        )
    from torch.distributed import get_rank

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    for slot, prompt_tokens, _ in selected:
        start, end = slot * width, (slot + 1) * width
        views = dict(input_ids=speculator.input_buffers.input_ids[start:end],
                     positions=speculator.input_buffers.positions[start:end],
                     output=model_output[start:end], candidate_ids=candidate_ids[slot],
                     scores=scores[slot])
        size = sum(t.numel() * t.element_size() for t in views.values())
        if (len(_DRAFT_QUERY_ENTRIES) >= _DRAFT_FEATURE_LIMIT
                or _DRAFT_QUERY_BYTES + size > _DRAFT_QUERY_BUDGET):
            raise ValueError("first-draft query snapshots exceed their bound")
        _DRAFT_QUERY_BYTES += size
        record = dict(rank=get_rank(), index=len(_DRAFT_QUERY_ENTRIES), prompt_tokens=prompt_tokens,
                      owners=len(owners), slot=slot,
                      owner=hmac.new(key, owners[slot].encode(), hashlib.sha256).hexdigest())
        _DRAFT_QUERY_ENTRIES.append((record, {k: v.clone() for k, v in views.items()}))


def drain_draft_queries(root):
    if not _DRAFT_QUERY_ENTRIES:
        return
    import torch

    for record, views in _DRAFT_QUERY_ENTRIES:
        record["hashes"] = {
            name: hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            for name, tensor in views.items()
        }
        with (root / f"draft-query-rank-{record['rank']}-{record['index']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_DRAFT_CONTEXT_ENTRIES = []
_DRAFT_CONTEXT_BYTES = 0
_DRAFT_CONTEXT_BUDGET = 16 * 1024**2


def observe_draft_context(positions, keys, values, slot_mapping):
    """Snapshot final K/V operands before cache insertion for full prefills."""
    global _DRAFT_CONTEXT_BYTES
    if _DRAFT_QUERY_BATCH is None:
        return
    owners, selected = _DRAFT_QUERY_BATCH
    if (positions.ndim != 1 or keys.shape != values.shape or keys.ndim != 4
            or keys.shape[1] != len(positions) or len(positions) > 107):
        raise ValueError("unexpected first-draft context K/V geometry")

    import torch.distributed as dist

    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    from collections.abc import Sequence

    write_slots = list(slot_mapping) if isinstance(slot_mapping, Sequence) else [slot_mapping] * len(keys)
    if len(write_slots) != len(keys) or any(t is None or t.shape != positions.shape for t in write_slots):
        raise ValueError("unexpected draft context cache write mapping")
    for slot, rows, start in selected:
        stop = start + rows
        if stop > len(positions):
            raise ValueError("draft context write did not span the entire focal prompt")
        views = dict(positions=positions[start:stop], keys=keys[:, start:stop],
                     values=values[:, start:stop])
        views.update({f"write_slots_{i}": mapping[start:stop] for i, mapping in enumerate(write_slots)})
        size = sum(t.numel() * t.element_size() for t in views.values())
        if (len(_DRAFT_CONTEXT_ENTRIES) >= _DRAFT_FEATURE_LIMIT
                or _DRAFT_CONTEXT_BYTES + size > _DRAFT_CONTEXT_BUDGET):
            raise ValueError("first-draft context snapshots exceed their bound")
        _DRAFT_CONTEXT_BYTES += size
        record = dict(rank=dist.get_rank(), index=len(_DRAFT_CONTEXT_ENTRIES),
                      prompt_tokens=rows, owners=len(owners), slot=slot,
                      owner=hmac.new(key, owners[slot].encode(), hashlib.sha256).hexdigest())
        _DRAFT_CONTEXT_ENTRIES.append((record, {name: value.clone() for name, value in views.items()}))


def drain_draft_context(root):
    if not _DRAFT_CONTEXT_ENTRIES:
        return
    import torch

    for record, views in _DRAFT_CONTEXT_ENTRIES:
        record["positions"] = views["positions"].cpu().tolist()
        record["write_slots"] = [value.cpu().tolist() for name, value in views.items()
                                 if name.startswith("write_slots_")]
        record["hashes"] = {
            name: [hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                   for t in views[name]]
            for name in ("keys", "values")
        }
        with (root / f"draft-context-rank-{record['rank']}-{record['index']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_DRAFT_CACHE_ENTRIES = []
_DRAFT_CACHE_BUDGET = 8 * 1024**2
_DRAFT_CACHE_BYTES = 0


def observe_draft_cache(speculator, mode, metadata):
    """Snapshot logical rows addressed by the installed Triton draft reader."""
    global _DRAFT_CACHE_BYTES
    directory = _observer_directory()
    if (_DRAFT_QUERY_BATCH is None or not directory
            or not (Path(directory) / "draft-cache-enabled").is_file()):
        return
    if mode != "NONE" or not isinstance(metadata, dict):
        raise ValueError("draft cache observer requires eager per-layer metadata")

    import torch
    import torch.distributed as dist

    owners, selected = _DRAFT_QUERY_BATCH
    layers = speculator.model.model._attn_layers
    if len(layers) != 5:
        raise ValueError("draft cache layer count changed")
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")
    for slot, rows, _ in selected:
        size = sum(rows * layer.kv_cache.shape[1] * layer.kv_cache.shape[3]
                   for layer in layers)
        if (len(_DRAFT_CACHE_ENTRIES) >= _DRAFT_FEATURE_LIMIT
                or _DRAFT_CACHE_BYTES + size + len(layers) * (rows + 1) * 8 > _DRAFT_CACHE_BUDGET):
            raise ValueError("draft cache snapshot exceeds the allocation bound")
        _DRAFT_CACHE_BYTES += size + len(layers) * (rows + 1) * 8
        cache_rows = []
        for layer in layers:
            cache = layer.kv_cache
            if (cache.ndim != 4 or cache.element_size() != 1
                    or cache.shape[3] != 2 * layer.impl.head_size
                    or type(layer.impl).__name__ != "TritonAttentionImpl"):
                raise ValueError("unexpected Triton FP8 cache layout")
            table = metadata[layer.layer_name].block_table
            block_size = cache.shape[2]
            required = (rows + block_size - 1) // block_size
            if slot >= table.shape[0] or required > table.shape[1]:
                raise ValueError("draft query block table does not cover the focal prompt")
            logical = torch.arange(rows, device=cache.device)
            offset = logical % block_size
            block = table[slot, :required].long()[logical // block_size]
            physical = block * block_size + offset
            raw = cache.view(torch.uint8).transpose(1, 2)
            contents = raw[block.clamp(0, cache.shape[0] - 1), offset]
            cache_rows.append((cache.shape[0] * block_size, physical, contents,
                               metadata[layer.layer_name].seq_lens[slot:slot + 1].clone()))
        index = len(_DRAFT_CACHE_ENTRIES)
        record = dict(rank=dist.get_rank(), index=index, prompt_tokens=rows, slot=slot, owners=len(owners),
                      owner=hmac.new(key, owners[slot].encode(), hashlib.sha256).hexdigest())
        _DRAFT_CACHE_ENTRIES.append((record, cache_rows))


def drain_draft_cache(root):
    for record, layers in _DRAFT_CACHE_ENTRIES:
        record["layers"] = []
        for limit, physical, contents, seq_len in layers:
            slots = physical.cpu().tolist()
            visible = int(seq_len.cpu().item())
            if any(not 0 <= slot < limit for slot in slots) or visible < record["prompt_tokens"]:
                raise ValueError("captured cache read does not cover valid prompt slots")
            record["layers"].append(dict(slots=slots, visible=visible, sha256=hashlib.sha256(
                contents.cpu().contiguous().numpy()).hexdigest()))
        with (root / f"draft-cache-rank-{record['rank']}-{record['index']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_DRAFT_LAYER_BUDGET = 16 * 1024**2
_DRAFT_LAYER_BYTES = 0
_DRAFT_LAYER_FRAMES = {}


def observe_draft_layer(layer_name, stage, *tensors):
    """Defer bounded query rows at one installed draft layer boundary."""
    global _DRAFT_LAYER_BYTES
    directory = _observer_directory()
    if (_DRAFT_QUERY_BATCH is None or not directory
            or not (Path(directory) / "draft-layer-enabled").is_file()):
        return
    owners, selected = _DRAFT_QUERY_BATCH
    if not tensors or any(t.ndim not in (2, 3) for t in tensors):
        raise ValueError("draft layer observation requires query tensors with a leading row axis")
    width, remainder = divmod(len(tensors[0]), len(owners))
    if remainder or not 1 <= width <= 8 or any(len(t) != width * len(owners) for t in tensors):
        raise ValueError("draft layer rows do not match the observed query geometry")
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32:
        raise ValueError("grouped observation requires a run-local 32-byte key")

    import torch.distributed as dist

    for slot, prompt_tokens, _ in selected:
        owner = hmac.new(key, owners[slot].encode(), hashlib.sha256).hexdigest()
        if owner not in _DRAFT_LAYER_FRAMES:
            if len(_DRAFT_LAYER_FRAMES) >= _DRAFT_FEATURE_LIMIT:
                raise ValueError("too many first-draft layer owners")
            _DRAFT_LAYER_FRAMES[owner] = (
                dict(rank=dist.get_rank(), owner=owner, slot=slot, owners=len(owners),
                     prompt_tokens=prompt_tokens),
                {},
            )
        _, frames = _DRAFT_LAYER_FRAMES[owner]
        site = f"{layer_name}/{stage}"
        views = [tensor[slot * width:(slot + 1) * width] for tensor in tensors]
        size = sum(t.numel() * t.element_size() for t in views)
        if site in frames or _DRAFT_LAYER_BYTES + size > _DRAFT_LAYER_BUDGET:
            raise ValueError("duplicate or over-budget draft layer capture")
        _DRAFT_LAYER_BYTES += size
        frames[site] = [t.clone() for t in views]


def drain_draft_layers(root):
    if not _DRAFT_LAYER_FRAMES:
        return
    import torch

    for index, (record, frames) in enumerate(_DRAFT_LAYER_FRAMES.values()):
        record["hashes"] = {
            site: [hashlib.sha256(t.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                   for t in tensors]
            for site, tensors in frames.items()
        }
        with (root / f"draft-layer-rank-{record['rank']}-{index:03}.json").open("x") as f:
            json.dump(record, f)
            f.write("\n")


_DRAFT_SCALED_MM_LAYER = None
_DRAFT_SCALED_MM = []


def project_draft_coefficients(projection, inputs, layer):
    global _DRAFT_SCALED_MM_LAYER
    directory = _observer_directory()
    if (_DRAFT_QUERY_BATCH is None or not directory
            or not (Path(directory) / "draft-scaled-mm-enabled").is_file()):
        output = projection(inputs)
    else:
        _DRAFT_SCALED_MM_LAYER = layer
        try:
            output = projection(inputs)
        finally:
            _DRAFT_SCALED_MM_LAYER = None
    observe_draft_layer(layer, "coefficient_projection", output)
    if (directory and _DRAFT_QUERY_BATCH is not None
            and (Path(directory) / "draft-coefficient-substitution-enabled").is_file()):
        return substitute_draft_coefficients(inputs, output)
    return output


def observe_draft_scaled_mm(activation, weight, activation_scale, weight_scale, dispatch):
    """Record the exact coefficient projection call before its stock kernel."""
    if _DRAFT_SCALED_MM_LAYER is None:
        return
    if (activation.element_size() != 1 or weight.element_size() != 1
            or activation_scale.numel() != 1 or weight_scale.numel() != 1
            or len(_DRAFT_SCALED_MM) >= _DRAFT_FEATURE_LIMIT):
        raise ValueError("unsupported draft FP8 projection observer geometry")
    observe_draft_layer(_DRAFT_SCALED_MM_LAYER, "quantized_coefficient_input", activation)
    owners, selected = _DRAFT_QUERY_BATCH
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    identities = [hmac.new(key, owners[slot].encode(), hashlib.sha256).hexdigest()
                  for slot, _, _ in selected]
    metadata = dict(dispatch=dispatch, activation_shape=list(activation.shape),
                    weight_shape=list(weight.shape), weight_stride=list(weight.stride()),
                    weight_storage_address=weight.data_ptr(),
                    weight_scale_storage_address=weight_scale.data_ptr())
    _DRAFT_SCALED_MM.append((identities, metadata, activation_scale.clone(), weight_scale.clone()))


def drain_draft_scaled_mm(root):
    if not _DRAFT_SCALED_MM:
        return
    import torch.distributed as dist

    addresses = {}
    for index, (owners, metadata, activation_scale, weight_scale) in enumerate(_DRAFT_SCALED_MM):
        # Publish a run-local ordinal to verify operand identity without addresses.
        raw = (metadata.pop("weight_storage_address"), metadata.pop("weight_scale_storage_address"))
        metadata.update(rank=dist.get_rank(), owners=owners,
                        weight_binding=addresses.setdefault(raw, len(addresses)),
                        activation_scale=activation_scale.cpu().item(),
                        weight_scale=weight_scale.cpu().item())
        with (root / f"draft-scaled-mm-rank-{metadata['rank']}-{index:03}.json").open("x") as f:
            json.dump(metadata, f, sort_keys=True)
            f.write("\n")


_DRAFT_SCALED_MM_REPLAYS = []
_DRAFT_SCALED_MM_REPLAY_BUDGET = 2 * 1024**2
_DRAFT_SCALED_MM_REPLAY_BYTES = 0


def replay_draft_scaled_mm(a, b, scale_a, scale_b, bias, dtype, stock, ops, compute_units):
    """Run both installed kernels at fixed M=4 without replacing live output."""
    global _DRAFT_SCALED_MM_REPLAY_BYTES
    if _DRAFT_SCALED_MM_LAYER is None:
        return
    root = Path(_observer_directory())
    if not (root / "draft-scaled-mm-replay-enabled").is_file():
        return
    import torch
    import torch.distributed as dist

    owners, selected = _DRAFT_QUERY_BATCH
    if (a.shape[0] != 4 * len(owners) or stock.shape[0] != a.shape[0]
            or bias is not None or b.shape[0] % 16 or b.shape[1] % 16
            or scale_a.numel() != 1 or scale_b.numel() != 1):
        raise ValueError("fixed-M coefficient replay rejected live operands")
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    for slot, prompt_tokens, _ in selected:
        start = slot * 4
        focal = a[start:start + 4]
        size = 3 * stock[start:start + 4].numel() * stock.element_size()
        if (len(_DRAFT_SCALED_MM_REPLAYS) >= _DRAFT_FEATURE_LIMIT
                or _DRAFT_SCALED_MM_REPLAY_BYTES + size > _DRAFT_SCALED_MM_REPLAY_BUDGET):
            raise ValueError("fixed-M coefficient replay exceeds its allocation bound")
        _DRAFT_SCALED_MM_REPLAY_BYTES += size
        outputs = dict(
            stock=stock[start:start + 4].clone(),
            wv=ops.wvSplitKQ(b.t(), focal, dtype, scale_a, scale_b, compute_units(), None),
            torch=torch._scaled_mm(focal, b, out_dtype=dtype, scale_a=scale_a, scale_b=scale_b, bias=None),
        )
        row = dict(rank=dist.get_rank(), index=len(_DRAFT_SCALED_MM_REPLAYS), slot=slot,
                   owners=len(owners), prompt_tokens=prompt_tokens,
                   owner=hmac.new(key, owners[slot].encode(), hashlib.sha256).hexdigest())
        _DRAFT_SCALED_MM_REPLAYS.append((row, outputs))


def drain_draft_scaled_mm_replays(root):
    if not _DRAFT_SCALED_MM_REPLAYS:
        return
    import torch

    for row, outputs in _DRAFT_SCALED_MM_REPLAYS:
        cpu = {name: tensor.detach().cpu().contiguous() for name, tensor in outputs.items()}
        row["outputs"] = {name: hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()
                          for name, tensor in cpu.items()}
        row["max_abs_errors"] = {
            f"{left}_vs_{right}": (cpu[left].float() - cpu[right].float()).abs().max().item()
            for left, right in (("stock", "wv"), ("stock", "torch"), ("wv", "torch"))
        }
        with (root / f"draft-replay-rank-{row['rank']}-{row['index']:03}.json").open("x") as f:
            json.dump(row, f, sort_keys=True)
            f.write("\n")


_DRAFT_COEFFICIENT_REFERENCE = None
_DRAFT_COEFFICIENT_SUBSTITUTIONS = []


def substitute_draft_coefficients(inputs, output):
    """On the approved synthetic fixture, substitute only exact-matched focal rows."""
    global _DRAFT_COEFFICIENT_REFERENCE
    import torch

    owners, selected = _DRAFT_QUERY_BATCH
    focal = [slot for slot, prompt_tokens, _ in selected if prompt_tokens == 49]
    if not focal:
        return output
    if (len(focal) != 1 or not 1 <= len(owners) <= 2 or inputs.ndim != 2 or output.ndim != 2
            or len(inputs) != 4 * len(owners) or len(output) != len(inputs)
            or inputs.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
            or 4 * (inputs.shape[1] + 2 * output.shape[1]) * 2 > 128 * 1024):
        raise ValueError("coefficient substitution rejected its focal geometry")
    slot, = focal
    start = 4 * slot
    observed_input = inputs[start:start + 4]
    observed_output = output[start:start + 4]
    if len(owners) == 1:
        if _DRAFT_COEFFICIENT_REFERENCE is None:
            _DRAFT_COEFFICIENT_REFERENCE = (observed_input.clone(), observed_output.clone())
        return output
    if _DRAFT_COEFFICIENT_REFERENCE is None or len(_DRAFT_COEFFICIENT_SUBSTITUTIONS) >= 2:
        raise ValueError("coefficient substitution lacks a fresh same-wave solo reference")
    reference_input, reference_output = _DRAFT_COEFFICIENT_REFERENCE
    if reference_input.shape != observed_input.shape or reference_output.shape != observed_output.shape:
        raise ValueError("coefficient substitution reference geometry changed")
    exact = (reference_input.view(torch.uint8) == observed_input.view(torch.uint8)).all()
    replacement = torch.where(exact, reference_output, observed_output)
    result = output.clone()
    result[start:start + 4].copy_(replacement)
    _DRAFT_COEFFICIENT_SUBSTITUTIONS.append((
        owners[slot], slot, exact, observed_input.clone(), observed_output.clone(),
        replacement.clone(), output[4 - start:8 - start].clone(),
        result[4 - start:8 - start].clone(),
    ))
    return result


def drain_draft_coefficient_substitutions(root, key):
    if not _DRAFT_COEFFICIENT_SUBSTITUTIONS:
        return
    import torch
    import torch.distributed as dist

    def digest(tensor):
        return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    rank = dist.get_rank()
    reference_input, reference_output = _DRAFT_COEFFICIENT_REFERENCE
    for index, (owner, slot, exact, inp, stock, replaced, peer_stock, peer_replaced) in enumerate(
        _DRAFT_COEFFICIENT_SUBSTITUTIONS
    ):
        record = dict(
            rank=rank, index=index, slot=slot, matches_reference_input=bool(exact.cpu().item()),
            owner=hmac.new(key, owner.encode(), hashlib.sha256).hexdigest(),
            reference_input_sha256=digest(reference_input), reference_output_sha256=digest(reference_output),
            focal_input_sha256=digest(inp), stock_output_sha256=digest(stock),
            substituted_output_sha256=digest(replaced),
            peer_output_unchanged=digest(peer_stock) == digest(peer_replaced),
        )
        with (root / f"draft-substitution-rank-{rank}-{index:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_TARGET_VERIFIER_LIMIT = 8
_TARGET_VERIFIER_BYTE_LIMIT = 32 * 1024**2
_TARGET_VERIFIER_FRAMES = {}
_TARGET_VERIFIER_BYTES = 0


def observe_target_verifier(batch, hidden=None, logits=None, draft_logits=None, sampler=None):
    """Capture one synthetic owner's raw verifier input and sampler result."""
    global _TARGET_VERIFIER_BYTES
    packet = _ACTIVE_PACKET or _SUCCESSOR_PACKET
    directory = _observer_directory()
    if packet is None or not directory or not (Path(directory) / "verifier-logits-enabled").is_file():
        return
    followup = (Path(directory) / "target-verifier-followup").is_file()
    checkpoints = {49, 53} if followup else {49}
    focus = [slot for slot, position in enumerate(packet["computed_tokens_host"])
             if position in checkpoints]
    if "successor_slot" in packet:
        focus = [packet["successor_slot"]]
    if not focus:
        return
    if len(focus) != 1 or packet["graph_mode"] != "NONE":
        raise ValueError("verifier score observer requires one eager focal owner")
    slot, = focus
    step = packet["step"]
    if sampler is not None:
        record, values = _TARGET_VERIFIER_FRAMES[step]
        if "sampled_ids" in values:
            raise ValueError("duplicate sampler observation for the focal packet")
        values.update(
            sampled_ids=sampler.sampled_token_ids[slot].clone(),
            sampled_count=sampler.num_sampled[slot:slot + 1].clone(),
            rejected_count=sampler.num_rejected[slot:slot + 1].clone(),
        )
        return
    start, stop = packet["logit_offsets"][slot:slot + 2]
    width = 1 + packet["proposed_drafts"][slot] if "successor_slot" in packet else 4
    if (stop - start != width or logits.ndim != 2 or hidden.ndim != 2
            or len(logits) != len(hidden) or stop > len(logits)
            or len(batch.req_ids) != len(packet["owners"])):
        raise ValueError("unsupported first target verifier score geometry")
    views = dict(hidden=hidden[start:stop], target_logits=logits[start:stop])
    if draft_logits is not None:
        if draft_logits.row_mapping is not None:
            raise ValueError("target verifier observer does not cover sharded draft logits")
        state_slot = int(batch.idx_mapping_np[slot])
        if not 0 <= state_slot < len(draft_logits.values):
            raise ValueError("request state slot is outside the draft logits cache")
        views["draft_logits"] = draft_logits.values[state_slot]
    size = sum(t.numel() * t.element_size() for t in views.values())
    if (step in _TARGET_VERIFIER_FRAMES or len(_TARGET_VERIFIER_FRAMES) >= _TARGET_VERIFIER_LIMIT
            or _TARGET_VERIFIER_BYTES + size > _TARGET_VERIFIER_BYTE_LIMIT):
        raise ValueError("target verifier capture exceeds its declared scope")
    _TARGET_VERIFIER_BYTES += size
    _TARGET_VERIFIER_FRAMES[step] = (
        dict(rank=packet["rank"], step=step, slot=slot, owner=packet["owners"][slot],
             **({"include_emission_positions": True} if followup else {})),
        {key: tensor.clone() for key, tensor in views.items()},
    )


def drain_target_verifier(root, key):
    if not _TARGET_VERIFIER_FRAMES:
        return
    import torch

    for record, values in _TARGET_VERIFIER_FRAMES.values():
        record["hashes"] = {name: hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                            for name, value in values.items()}
        record["sampled_count"] = values["sampled_count"].cpu().item()
        record["rejected_count"] = values["rejected_count"].cpu().item()
        sampled = values["sampled_ids"].cpu().tolist()[:record["sampled_count"]]
        record["accepted_wire_hmac"] = _token_hmac(key, sampled)
        if record.pop("include_emission_positions", False):
            packet = _PACKET_RECORDS[record["step"]]
            slot = record["slot"]
            if packet["owners"][slot] != record["owner"]:
                raise ValueError("verifier emission owner changed before drain")
            start, stop = packet["query_starts"][slot:slot + 2]
            record["query_positions"] = packet["positions"][start:stop]
            record["emitted_token_sha256"] = [
                hashlib.sha256(json.dumps(token).encode()).hexdigest() for token in sampled
            ]
        logits = values["target_logits"].cpu().float()
        top = logits.topk(2, dim=-1).values
        record["target_top2_margin"] = (top[:, 0] - top[:, 1]).tolist()
        with (root / f"target-verifier-rank-{record['rank']}-step-{record['step']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False)
            f.write("\n")



_TARGET_LM_HEAD = ContextVar("target_lm_head_observer", default=False)
_LM_HEAD_WEIGHT = None


def trace_target_logits(processor, head, hidden):
    """Scope the installed processor tap to the target model call."""
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if (packet is None or not directory
            or not (Path(directory) / "target-lm-head-frontier").is_file()
            or 49 not in packet["computed_tokens_host"]):
        return processor(head, hidden)
    if (packet["query_starts"] != packet["logit_offsets"]
            or hidden.ndim != 2 or hidden.shape[0] != packet["real_rows"]):
        raise ValueError("verifier projection rows differ from the sealed focal selection")
    token = _TARGET_LM_HEAD.set(True)
    try:
        return processor(head, hidden)
    finally:
        _TARGET_LM_HEAD.reset(token)


def observe_local_target_logits(hidden, logits, weight):
    global _LM_HEAD_WEIGHT
    if not _TARGET_LM_HEAD.get():
        return logits
    directory = Path(_observer_directory())
    if (directory / "target-lm-head-operands").is_file():
        if weight.ndim != 2 or weight.shape != (logits.shape[1], hidden.shape[1]) or weight.dtype != hidden.dtype:
            raise ValueError("unexpected vocabulary projection weight descriptor")
        if _LM_HEAD_WEIGHT is not None and _LM_HEAD_WEIGHT.data_ptr() != weight.data_ptr():
            raise ValueError("vocabulary projection weight changed within the panel")
        _LM_HEAD_WEIGHT = weight.detach()
        observe_target_layer("lm-head.hidden", hidden)
    observe_target_layer("lm-head.local", logits)
    return substitute_target_projection(
        hidden, logits, site="lm-head.local", rank=_ACTIVE_PACKET["rank"],
        marker="target-lm-head-replay", compact=True,
    )

_TARGET_LAYER_FRAMES = {}
_TARGET_LAYER_BYTES = 0
_GDN_NORM_ARENA = None


def observe_target_layer(site, tensor, *, owner_override=None):
    """Fingerprint focal target decoder rows after the measured waves."""
    global _TARGET_LAYER_BYTES, _GDN_NORM_ARENA
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if not directory or not (Path(directory) / "target-layer-enabled").is_file():
        return
    root = Path(directory)
    if _SUCCESSOR_PACKET is None and site.startswith(("layer9.", "gdn9.")):
        return
    if _SUCCESSOR_PACKET is not None:
        exits = site in _SUCCESSOR_EXIT_SITES[:_successor_exit_limit(root)]
        attention = (site in {"successor.layer0.attention_input", "successor.layer0.attention_result"}
                     and (root / "target-verifier-successor-attention").is_file())
        hyperconnection = (site in _SUCCESSOR_HC_SITES
                           and (root / "target-verifier-successor-hc").is_file())
        mlp = (site.startswith("successor.layer0.mlp.")
               and (root / "target-verifier-successor-mlp").is_file())
        layer2 = ((root / "target-verifier-successor-layer2").is_file()
                  and (site.startswith("gdn.") or site in _SUCCESSOR_LAYER2_MODEL_SITES))
        layer3 = ((root / "target-verifier-successor-layer3").is_file()
                  and site.startswith(("layer3.", "qsa.", "successor.layer3.")))
        layer3_mlp = (site.startswith("successor.layer3.mlp.")
                      and (root / "target-verifier-successor-layer3-mlp").is_file())
        moe3 = (site.startswith("successor.layer3.moe.")
                and (root / "target-verifier-successor-layer3-moe").is_file())
        shared3 = (site.startswith("successor.layer3.shared.")
                   and (root / "target-verifier-successor-shared3").is_file())
        if (root / "target-verifier-successor-layers14-15").is_file():
            capture_site = exits or site.startswith(
                ("layer14.", "gdn14.", "successor.layer14.", "layer15.", "qsa15.", "successor.layer15."),
            )
        elif (root / "target-verifier-successor-layer13").is_file():
            capture_site = exits or site.startswith(("layer13.", "gdn13.", "successor.layer13."))
        elif (root / "target-verifier-successor-layer12").is_file():
            capture_site = exits or site.startswith(("layer12.", "gdn12.", "successor.layer12."))
        elif (root / "target-verifier-successor-layer10").is_file():
            capture_site = exits or site.startswith(("layer10.", "gdn10.", "successor.layer10."))
        elif (root / "target-verifier-successor-layer9").is_file():
            capture_site = exits or site.startswith(("layer9.", "gdn9.", "successor.layer9."))
        elif (root / "target-verifier-successor-layer7").is_file():
            capture_site = exits or site.startswith(("layer7.", "qsa7.", "successor.layer7."))
        elif (root / "target-verifier-successor-layer5").is_file():
            capture_site = exits or site.startswith(("layer5.", "gdn5.", "successor.layer5."))
        elif (root / "target-verifier-successor-layer4").is_file():
            capture_site = exits or site.startswith(("layer4.", "gdn4.", "successor.layer4."))
        else:
            capture_site = exits or attention or hyperconnection or mlp or layer2 or layer3 or layer3_mlp or moe3 or shared3
        if capture_site:
            packet = _SUCCESSOR_PACKET
            _snapshot_target_layer(site, tensor, packet, packet["successor_slot"],
                                   owner_override=owner_override, prepared_norm=False)
        return
    if site.startswith("successor."):
        return
    followup = (root / "target-decoder-followup").is_file()
    late_exit_sweep = (root / "target-checkpoint53-late-exits").is_file()
    if late_exit_sweep and not (site.startswith("exit.") and site.endswith(".block")):
        return
    gdn1 = (root / "target-gdn1-operations").is_file()
    hc1 = (root / "target-hc1-followup-replay").is_file()
    attn_hc1 = (root / "target-attn-hc1-followup").is_file()
    ple1 = (root / "target-ple1-followup").is_file()
    for layer in (5, 6, 8):
        if site.startswith((f"gdn{layer}.", f"layer{layer}.")) and not (
            root / f"target-gdn{layer}-followup"
        ).is_file():
            return
    layer10_boundaries = (root / "target-layer10-boundaries").is_file()
    gdn10_operands = (root / "target-gdn10-operands").is_file()
    gdn12_operands = (root / "target-gdn12-operands").is_file()
    gdn13_operands = (root / "target-gdn13-operands").is_file()
    gdn14_operands = (root / "target-gdn14-operands").is_file()
    if site.startswith(("layer14.", "gdn14.")) and not gdn14_operands:
        return
    if gdn14_operands and site.startswith(("gdn13.", "layer13.")):
        return
    if gdn13_operands and site.startswith(("gdn12.", "layer12.")):
        return
    if site.startswith("layer13.") and not gdn13_operands:
        return
    if site.startswith(("layer12.", "gdn12.")) and not gdn12_operands:
        return
    if gdn12_operands and site.startswith(("gdn10.", "layer10.")):
        return
    if gdn10_operands and site.startswith(("gdn8.", "layer8.")):
        return
    if ((site.startswith("layer10.") and not layer10_boundaries)
            or (site.startswith("gdn10.") and not gdn10_operands)):
        return
    qsa11 = (root / "target-qsa11-followup").is_file()
    if site.startswith(("qsa11.", "layer11.")) and not qsa11:
        return
    qsa7 = (root / "target-qsa7-followup").is_file()
    if site.startswith(("qsa7.", "layer7.")) and not qsa7:
        return
    if site.startswith("ple1.") and not ple1:
        return
    attn_hc8 = (root / "target-attn-hc8-followup").is_file()
    if site.startswith("attn_hc8.") and not attn_hc8:
        return
    if site.startswith("attn_hc1.") and not attn_hc1:
        return
    if site.startswith("hc1.") and not hc1:
        return
    if site.startswith("gdn1.") and not gdn1:
        return
    if followup:
        late_exit = (late_exit_sweep
                     and site.startswith("exit.") and site.endswith(".block")
                     and "exit.11.block" <= site <= "exit.39.block")
        if (root / "target-decoder-followup-early").is_file():
            early_sites = site.startswith(("exit.00.", "exit.01.", "layer1."))
            if (root / "target-ple1-decoder-tail").is_file() and site.startswith("exit."):
                early_sites = early_sites or site.endswith(".block") or site.startswith(
                    ("exit.02.", "exit.03.", "exit.04.")
                )
            gdn_sites = gdn1 and site.startswith("gdn1.") and site != "gdn1.out_reduced"
            layer2_sites = (root / "target-gdn2-followup").is_file() and site.startswith(("gdn.", "layer2.", "exit.02."))
            layer3_sites = (root / "target-qsa3-followup").is_file() and (
                site.startswith(("layer3.", "exit.03.")) or site in {
                    "qsa.input", "qsa.raw-qkv", "qsa.effective-qkv", "qsa.selected", "qsa.main-query",
                    "qsa.attention-result", "qsa.projection-input", "qsa.out_local",
                    "qsa.out_replayed", "qsa.out_reduced", "qsa.projection-output",
                }
            )
            layer5_sites = (root / "target-gdn5-followup").is_file() and site.startswith(
                ("gdn5.", "layer5.", "exit.04.", "exit.05.")
            )
            layer5_tail = (root / "target-gdn5-early-tail").is_file() and site in {
                f"exit.{layer:02d}.block" for layer in range(6, 13)
            }
            layer6_sites = (root / "target-gdn6-followup").is_file() and site.startswith(
                ("gdn6.", "layer6.", "exit.04.", "exit.05.", "exit.06.")
            )
            layer7_sites = qsa7 and (
                site.startswith(("qsa7.", "layer7.", "exit.07."))
                or site in {f"exit.{layer:02d}.block" for layer in range(8, 13)}
            )
            layer8_sites = (root / "target-gdn8-followup").is_file() and (
                site.startswith(("gdn8.", "layer8.", "exit.08."))
                or site in {"exit.06.block", "exit.07.block", "exit.09.block", "exit.10.block"}
            )
            if not (early_sites or gdn_sites or layer2_sites or layer3_sites or layer5_sites
                    or layer5_tail or layer6_sites or layer7_sites or layer8_sites or late_exit
                    or (layer10_boundaries and site.startswith("layer10."))
                    or (gdn10_operands and site.startswith("gdn10."))
                    or (qsa11 and site.startswith(("layer11.", "qsa11.")))
                    or (gdn12_operands and (site.startswith(("layer12.", "gdn12."))
                                           or site in {"exit.11.block", "exit.12.block"}))
                    or (gdn13_operands and (site.startswith(("layer13.", "gdn13."))
                                           or site == "exit.13.block"))
                    or (gdn14_operands and (site.startswith(("layer14.", "gdn14."))
                                           or site == "exit.14.block"))
                    or (hc1 and site.startswith("hc1."))
                    or (attn_hc1 and site.startswith("attn_hc1."))
                    or (attn_hc8 and site.startswith("attn_hc8."))
                    or (ple1 and site.startswith("ple1."))):
                return
        elif not (site.startswith("exit.") and site.endswith(".block")):
            return
    if packet is None and followup:
        return
    prepared_norm = False
    if not followup:
        hc39 = (root / "target-hc39-frontier").is_file()
        if site.startswith("hc39.") and not hc39:
            return
        if (root / "target-hc39-replay").is_file() and site in {
            "hc39.residual_in", "hc39.block_in", "hc39.injection_in",
        }:
            return
        if hc39 and site.startswith("exit.38."):
            return
        tail_after33 = (root / "target-decoder-tail-after33").is_file()
        gdn33 = (root / "target-gdn33-frontier").is_file() and not tail_after33
        if site.startswith("gdn33.") and not gdn33:
            return
        if (root / "target-decoder-tail-frontier").is_file():
            boundary = site in {"layer30.attention_result", "layer31.attention_result"}
            if (root / "target-final-mixer-frontier").is_file():
                boundary = boundary or site.startswith("final.")
                if (root / "target-lm-head-frontier").is_file():
                    boundary = boundary or site.startswith("lm-head.")
            elif (root / "target-layer39-boundary").is_file():
                boundary = boundary or site.startswith(("exit.38.", "layer39.")) or site == "exit.39.block"
                if hc39:
                    boundary = boundary or site.startswith("hc39.")
            elif gdn33:
                boundary = boundary or site in {"layer33.attention_input", "layer33.attention_result"}
                boundary = boundary or (site.startswith("gdn33.") and site != "gdn33.out_reduced")
            elif not tail_after33 and (root / "target-layer33-boundary").is_file():
                boundary = boundary or site.startswith(("exit.31.", "exit.32.", "layer33.")) or site == "exit.33.block"
            else:
                boundary = boundary or (site.startswith("exit.") and site.endswith(".block"))
            if not boundary:
                return
        exit_frontier = (root / "target-gdn30-exit-frontier").is_file()
        downstream = (root / "target-gdn30-post-attention-frontier").is_file()
        qsa_frontier = (root / "target-qsa31-frontier").is_file()
        if site.startswith("qsa31.") and not qsa_frontier:
            return
        if qsa_frontier and site in {"exit.30.residual", "exit.30.injection", "layer31.mlp_input"}:
            return
        if downstream and site in {"gdn30.normalized", "gdn30.out_local"}:
            return
        marker = {
            "gdn29.normalized": "target-gdn29-norm-preallocated",
            "gdn30.normalized": "target-gdn30-norm-preallocated",
        }.get(site)
        prepared_norm = marker is not None and (Path(directory) / marker).is_file()
        if prepared_norm and packet is None and _GDN_NORM_ARENA is None:
            from math import prod

            shape = (8, 4, *tensor.shape[1:])
            size = prod(shape) * tensor.element_size()
            if not 0 < size <= 128 * 1024 or _TARGET_LAYER_BYTES + size > 16 * 1024**2:
                raise ValueError("prepared GDN norm exceeds its existing capture budget")
            _GDN_NORM_ARENA = tensor.new_empty(shape)
            _TARGET_LAYER_BYTES += size
        if packet is None:
            return
        if (root / "target-gdn30-norm-budget-focal").is_file():
            if not exit_frontier and site in {"exit.30.residual", "exit.30.injection"}:
                return
            if (not downstream or exit_frontier) and site in {"layer30.mlp_input", "exit.30.block"}:
                return
        if site.startswith("gdn29.") and not (Path(directory) / "target-gdn29-passive").is_file():
            return
        if site.startswith("gdn30."):
            if not (Path(directory) / "target-gdn30-passive").is_file():
                return
            root = Path(directory)
            if (root / "target-gdn30-projection-only").is_file() and site != "gdn30.qkv":
                raw_z = site == "gdn30.z" and (root / "target-gdn30-operands").is_file()
                frontier = site in {"gdn30.a", "gdn30.b", "gdn30.conv"} and (
                    root / "target-gdn30-conv-frontier"
                ).is_file()
                normalized = site == "gdn30.normalized" and (root / "target-gdn30-norm-frontier").is_file()
                local = site == "gdn30.out_local" and (root / "target-gdn30-local-frontier").is_file()
                if not (raw_z or frontier or normalized or local):
                    return
        if site.startswith("mlp21.") and (Path(directory) / "target-post-layer-twenty-one-tail").is_file():
            return
        if site.startswith("gdn26.") and site not in {"gdn26.out_local", "gdn26.out_reduced"} and (
            Path(directory) / "target-layer-26-mlp"
        ).is_file():
            return
        if (site.startswith("gdn18.") or site == "layer18.attention_input") and (
            Path(directory) / "target-omit-carried-gdn18-trace"
        ).is_file():
            return
    focus = [slot for slot, position in enumerate(packet["computed_tokens_host"]) if position == (53 if followup else 49)]
    if not focus:
        return
    if len(focus) != 1 or packet["graph_mode"] != "NONE":
        raise ValueError("target layer observer requires one eager focal owner")
    slot, = focus
    _snapshot_target_layer(site, tensor, packet, slot, owner_override=owner_override,
                           prepared_norm=prepared_norm)


def _snapshot_target_layer(site, tensor, packet, slot, *, owner_override, prepared_norm):
    global _TARGET_LAYER_BYTES
    start, stop = packet["query_starts"][slot:slot + 2]
    expected_rows = packet["real_rows"] if owner_override is None else 4
    if (stop - start != 4 or tensor.ndim < 2
            or tensor.shape[0] != expected_rows):
        raise ValueError(f"unsupported target row layout at {site}: {tuple(tensor.shape)}")
    step = packet["step"]
    if step not in _TARGET_LAYER_FRAMES:
        if len(_TARGET_LAYER_FRAMES) >= 8:
            raise ValueError("too many target layer packets")
        _TARGET_LAYER_FRAMES[step] = (
            dict(rank=packet["rank"], step=step, slot=slot, owner=packet["owners"][slot]), {}
        )
    _, values = _TARGET_LAYER_FRAMES[step]
    rows = tensor[start:stop] if owner_override is None else tensor
    size = rows.numel() * rows.element_size()
    charged = 0 if prepared_norm else size
    if site in values:
        raise ValueError(f"duplicate target layer capture at {site}")
    used = _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES
    if used + charged > 16 * 1024**2:
        raise ValueError(
            f"target layer capture exceeds its declared scope at {site}: "
            f"rank={packet['rank']} step={step} used={used} requested={charged}"
        )
    if prepared_norm:
        if _GDN_NORM_ARENA is None or step != next(reversed(_TARGET_LAYER_FRAMES)):
            raise ValueError("missing or out-of-order prepared GDN norm slot")
        destination = _GDN_NORM_ARENA[len(_TARGET_LAYER_FRAMES) - 1]
        if rows.shape != destination.shape or rows.dtype != destination.dtype or rows.device != destination.device:
            raise ValueError("prepared GDN norm layout changed")
        destination.copy_(rows.detach())
        values[site] = destination
    else:
        values[site] = rows.detach().clone()
    _TARGET_LAYER_BYTES += charged


_SUCCESSOR_HC_WEIGHT = None


def observe_successor_hc_packed(normalized, packed, weight, *, branch="attn"):
    """Keep the four authenticated rows and the loaded packed weight identity."""
    global _SUCCESSOR_HC_WEIGHT
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if packet is None or not directory:
        return
    root = Path(directory)
    selected = "mlp" if (root / "target-verifier-successor-mlp-packed").is_file() else "attn"
    if (root / "target-verifier-successor-layer3-mlp").is_file():
        selected = "mlp3"
    if branch != selected or not (root / "target-verifier-successor-hc-packed").is_file():
        return
    import torch

    rows = packet["real_rows"]
    if (packet["graph_mode"] != "NONE" or rows not in (4, 8)
            or normalized.shape != (rows, 8192) or packed.shape != (rows, 272)
            or weight.shape != (272, 8192) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != packed.device
                   for t in (normalized, packed, weight))):
        raise ValueError("unsupported successor packed HC descriptor")
    if _SUCCESSOR_HC_WEIGHT is not None:
        raise ValueError("duplicate successor packed HC capture")
    _SUCCESSOR_HC_WEIGHT = weight.detach()
    slot = packet["successor_slot"]
    for site, tensor in (("successor.hc.normalized", normalized), ("successor.hc.packed", packed)):
        _snapshot_target_layer(site, tensor, packet, slot, owner_override=None, prepared_norm=False)


def substitute_successor_hc_packed(normalized, packed, weight, *, branch="attn"):
    """Replace only the certified low-rank slice of mixed query position 53."""
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if packet is None or not directory:
        return packed
    root = Path(directory)
    suffix = "" if branch == "attn" else "-mlp"
    pin = root / f"target-verifier-successor-hc{suffix}-intervention"
    if not pin.is_file():
        return packed
    import torch

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    slot = packet["successor_slot"]
    start, end = packet["query_starts"][slot:slot + 2]
    positions = _PACKET_ARENA[packet["step"], 1, start:end].cpu().tolist()
    if (packet["graph_mode"] != "NONE" or packet["rank"] not in (0, 1)
            or packet["query_starts"] != [0, 4, 8] or slot != 1
            or positions != [53, 54, 55, 56]
            or normalized.shape != (8, 8192) or packed.shape != (8, 272)
            or weight.shape != (272, 8192) or not weight.is_contiguous()
            or any(t.dtype != torch.bfloat16 or t.device != packed.device
                   for t in (normalized, weight))):
        raise ValueError("successor HC intervention left the sealed descriptor")
    receipt = (root / f"successor-hc{suffix}-reference.seal").read_bytes()
    if len(receipt) > 8192 or hashlib.sha256(receipt).hexdigest() != pin.read_text().strip():
        raise ValueError("successor HC reference receipt failed authentication")
    plan = json.loads(receipt)
    if plan.get("branch", "attn") != branch:
        raise ValueError("successor HC reference belongs to a different branch")
    cell, = [cell for cell in plan["cells"] if cell["rank"] == packet["rank"]]
    if (digest(normalized[start:end]) != cell["normalized_rows_sha256"]
            or digest(packed[start:end]) != cell["packed_mixed_sha256"]
            or digest(weight) != plan["weight_sha256"]):
        raise ValueError("successor HC stock operands differ from the certified capture")
    reference = (root / f"successor-hc{suffix}-position53.raw").read_bytes()
    sha = plan["reference_low_rank_at_position_53_sha256"]
    if len(reference) != 512 or hashlib.sha256(reference).hexdigest() != sha:
        raise ValueError("successor HC reference payload failed authentication")
    candidate = packed.clone()
    candidate[start, :256].copy_(
        torch.frombuffer(bytearray(reference), dtype=torch.bfloat16).to(packed.device)
    )
    if (digest(candidate[start, :256]) != sha
            or not torch.equal(candidate[:start], packed[:start])
            or not torch.equal(candidate[start + 1:], packed[start + 1:])
            or not torch.equal(candidate[start, 256:], packed[start, 256:])):
        raise ValueError("successor HC substitution changed a peer or out-of-scope word")
    with (root / f"successor-hc{suffix}-intervention-rank-{packet['rank']}.json").open("x") as out:
        json.dump({"rank": packet["rank"], "step": packet["step"], "position": positions[0],
                   "reference_sha256": sha, "other_words_exact": True}, out)
    return candidate


def drain_target_layers(root):
    import torch

    if _LM_HEAD_WEIGHT is not None:
        digest = hashlib.sha256()
        for chunk in _LM_HEAD_WEIGHT.split(1024):
            digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
        with (root / f"lm-head-weight-rank-{next(iter(_TARGET_LAYER_FRAMES.values()))[0]['rank']}.json").open("x") as f:
            json.dump({"sha256": digest.hexdigest(), "shape": list(_LM_HEAD_WEIGHT.shape),
                       "dtype": str(_LM_HEAD_WEIGHT.dtype)}, f)
    for record, values in _TARGET_LAYER_FRAMES.values():
        if "successor.hc.packed" in values:
            payload = {
                "normalized": values.pop("successor.hc.normalized").cpu(),
                "packed": values.pop("successor.hc.packed").cpu(),
                "weight_sha256": hashlib.sha256(
                    _SUCCESSOR_HC_WEIGHT.cpu().view(torch.uint8).numpy()
                ).hexdigest(),
            }
            with open(root / f"successor-hc-rank-{record['rank']}-step-{record['step']:03}.pt",
                      "xb", opener=_open_private_capture) as stream:
                torch.save(payload, stream)
        if "lm-head.hidden" in values:
            frame = {name: values[f"lm-head.{name}"].cpu() for name in ("hidden", "local")}
            with (root / f"lm-head-rank-{record['rank']}-step-{record['step']:03}.pt").open("xb") as f:
                torch.save(frame, f)
        record["sites"] = {
            name: [hashlib.sha256(row.contiguous().view(torch.uint8).numpy()).hexdigest()
                   for row in tensor.cpu()]
            for name, tensor in values.items()
        }
        with (root / f"target-layer-rank-{record['rank']}-step-{record['step']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True)
            f.write("\n")


_TARGET_PROJECTION_REFERENCES = {}
_PROJECTION_REFERENCE_BYTES = 0
_FAMILY_PROJECTION_ROWS = []
_CHECKPOINT53_PROJECTION_ROWS = []
_CHECKPOINT53_PROJECTION_LIMIT = 144


def substitute_target_projection(inputs, output, *, site, rank, marker, compact=False, focal_computed=49):
    """Replay only the four synthetic focal rows from the stock solo M4 call."""
    global _PROJECTION_REFERENCE_BYTES
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if (packet is None or packet["rank"] != rank or not directory
            or not (Path(directory) / marker).is_file()):
        return output
    focus = [slot for slot, position in enumerate(packet["computed_tokens_host"]) if position == focal_computed]
    if not focus:
        return output

    import torch

    start, stop = packet["query_starts"][focus[0]:focus[0] + 2]
    count = len(packet["owners"])
    head = site == "lm-head.local"
    output_types = {torch.bfloat16, torch.float32} if head else {torch.bfloat16}
    focal_bytes = 4 * (inputs.shape[-1] * inputs.element_size() + output.shape[-1] * output.element_size())
    if (len(focus) != 1 or count not in (1, 2) or stop - start != 4
            or len(inputs) != len(output) or len(output) != 4 * count
            or inputs.ndim != 2 or output.ndim != 2
            or inputs.dtype != torch.bfloat16 or output.dtype not in output_types
            or focal_bytes > (2 * 1024**2 if head else 128 * 1024)):
        raise ValueError(f"Unexpected focal projection substitution geometry for {site}")
    focal_input, focal_output = inputs[start:stop], output[start:stop]
    if count == 1:
        if site not in _TARGET_PROJECTION_REFERENCES:
            size = focal_input.numel() * focal_input.element_size() + focal_output.numel() * focal_output.element_size()
            if _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES + size > 16 * 1024**2:
                raise ValueError("Target projection reference exceeds capture budget")
            _PROJECTION_REFERENCE_BYTES += size
            _TARGET_PROJECTION_REFERENCES[site] = focal_input.detach().clone(), focal_output.detach().clone()
        return output
    if site not in _TARGET_PROJECTION_REFERENCES:
        raise ValueError(f"Missing same-wave solo projection reference for {site}")
    reference_in, reference_out = _TARGET_PROJECTION_REFERENCES[site]
    if reference_in.shape != focal_input.shape or reference_out.shape != focal_output.shape:
        raise ValueError(f"Projection reference geometry changed for {site}")
    input_exact = (reference_in.view(torch.uint8) == focal_input.view(torch.uint8)).flatten(1).all(1)
    replacement = torch.where(input_exact.all(), reference_out, focal_output)
    result = output.clone()
    result[start:stop].copy_(replacement)
    peer_start = 4 - start
    if compact:
        root = Path(directory)
        tail = (root / "target-projection-family-tail").is_file()
        hc_tail = (root / "target-hc-projection-family-tail").is_file()
        if len(_FAMILY_PROJECTION_ROWS) >= (220 if tail else 96) + (24 if hc_tail else 0):
            raise ValueError("Projection-family receipt exceeds its packet limit")
        equal = lambda left, right: (left.view(torch.uint8) == right.view(torch.uint8)).flatten(1).all(1)
        _FAMILY_PROJECTION_ROWS.append((
            dict(rank=rank, step=packet["step"], slot=focus[0], owner=packet["owners"][focus[0]],
                 site=site, descriptor=[str(inputs.dtype), list(inputs.shape), list(output.shape)]),
            torch.stack((input_exact, equal(reference_out, focal_output),
                         equal(reference_out, replacement),
                         equal(output[peer_start:peer_start + 4], result[peer_start:peer_start + 4]))),
        ))
        return result
    observe_target_layer(site + "_peer_stock", output[peer_start:peer_start + 4],
                         owner_override=1 - focus[0])
    observe_target_layer(site + "_peer_replayed", result[peer_start:peer_start + 4],
                         owner_override=1 - focus[0])
    return result


def substitute_gdn_projection(inputs, output):
    return substitute_target_projection(
        inputs, output, site="gdn.out", rank=1, marker="target-gdn-substitution"
    )

def replay_shared_gate_up(layer, inputs, output):
    packet = _ACTIVE_PACKET
    if packet is None or layer not in (18, 21, 26):
        return output
    return substitute_target_projection(
        inputs, output, site=f"{layer}.mlp.shared_expert.gate_up", rank=packet["rank"],
        marker=f"target-layer{layer}-shared-gate-up-replay", compact=True,
    )


def replay_layer18_shared_gate_up(inputs, output):
    return replay_shared_gate_up(18, inputs, output)


_SCOPED_PROJECTION_REPLAYS = {
    ("18.linear_attn", "qkvz"): "target-gdn18-qkvz-replay",
    ("20.linear_attn.out_proj", "out"): "target-gdn20-out-replay",
    ("21.linear_attn", "qkvz"): "target-gdn21-qkvz-replay",
    ("21.linear_attn.out_proj", "out"): "target-gdn21-out-replay",
    ("22.attn_hyper_connection.input_mix_weight_up", "down"): "target-hc22-down-replay",
    ("22.linear_attn", "qkvz"): "target-gdn22-qkvz-replay",
    ("23.self_attn.attn", "qkv"): "target-qsa23-qkv-replay",
    ("23.self_attn.o_proj", "out"): "target-qsa23-out-replay",
    ("25.linear_attn", "qkvz"): "target-gdn25-qkvz-replay",
    ("26.linear_attn", "qkvz"): "target-gdn26-qkvz-replay",
    ("26.linear_attn.out_proj", "out"): "target-gdn26-out-replay",
    ("28.linear_attn", "qkvz"): "target-gdn28-qkvz-replay",
    ("29.linear_attn", "qkvz"): "target-gdn29-qkvz-replay",
    ("30.linear_attn.out_proj", "out"): "target-gdn30-out-solo-replay",
    ("30.linear_attn", "qkvz"): "target-gdn30-qkvz-replay",
    ("31.self_attn.attn", "qkv"): "target-qsa31-qkv-replay",
    ("31.self_attn.o_proj", "out"): "target-qsa31-out-replay",
    ("33.linear_attn", "qkvz"): "target-gdn33-qkvz-replay",
    ("33.linear_attn.out_proj", "out"): "target-gdn33-out-replay",
    ("39.mlp_hyper_connection.input_mix_weight_up", "down"): "target-hc39-replay",
    ("39.mlp_hyper_connection.input_mix_weight_up", "up"): "target-hc39-replay",
}


# Only verified layer types from the pinned 40-layer checkpoint.
_TAIL_PROJECTION_SITES = {
    (f"{layer}.{component}", kind)
    for layer in range(34, 40)
    for component, kind in (
        (("self_attn.attn", "qkv"), ("self_attn.o_proj", "out"))
        if layer in (35, 39) else
        (("linear_attn", "qkvz"), ("linear_attn.out_proj", "out"))
    )
}


def replay_projection_family(prefix, kind, inputs, output):
    """Carry only registered projection families on the synthetic witness."""
    packet = _ACTIVE_PACKET
    if packet is None:
        return output
    _, separator, suffix = prefix.partition(".layers.")
    layer, _, component = suffix.partition(".")
    if not separator or not layer.isdecimal():
        return output
    if suffix == "1.mlp_hyper_connection.input_mix_weight_up" and kind in ("down", "up"):
        return substitute_target_projection(
            inputs, output, site=f"hc1.{kind}.53", rank=packet["rank"],
            marker="target-hc1-followup-replay", compact=True, focal_computed=53,
        )
    if (suffix, kind) == ("1.linear_attn.out_proj", "out"):
        return substitute_target_projection(
            inputs, output, site="gdn1.out.53", rank=packet["rank"],
            marker="target-gdn1-output-replay", compact=True, focal_computed=53,
        )
    if not 5 <= int(layer) <= 8:
        directory = _observer_directory()
        if not directory:
            return output
        root = Path(directory)
        if (root / "target-post-norm-family-tail").is_file():
            tail_limit = 24
        else:
            tail_limit = 16 if (root / "target-gdn-thirteen").is_file() else 39
        attention_tail = (
            9 <= int(layer) <= tail_limit and component.startswith(("linear_attn", "self_attn"))
            and kind in {"qkvz", "qkv", "out"}
            and (root / "target-projection-family-tail").is_file()
        )
        hc_tail = (
            9 <= int(layer) <= 11 and component.startswith(("attn_hyper_connection", "mlp_hyper_connection"))
            and kind in {"down", "up"}
            and (root / "target-hc-projection-family-tail").is_file()
        )
        replay_marker = _SCOPED_PROJECTION_REPLAYS.get((suffix, kind))
        scoped_replay = replay_marker is not None and (root / replay_marker).is_file()
        tail_replay = ((suffix, kind) in _TAIL_PROJECTION_SITES
                       and (root / "target-late-projection-replay").is_file())
        if not (attention_tail or hc_tail or scoped_replay or tail_replay):
            return output
    return substitute_target_projection(
        inputs, output, site=f"{suffix}.{kind}", rank=packet["rank"],
        marker="target-projection-family", compact=True,
    )


def apply_gdn30_direct_linear(inputs, weight, bias, stock):
    """Apply the diagnostic candidate only to the acknowledged focal rows."""
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if packet is None or not directory or not (Path(directory) / "target-gdn30-direct-linear").is_file():
        return stock
    focus = [slot for slot, position in enumerate(packet["computed_tokens_host"]) if position == 49]
    if not focus:
        return stock
    import torch

    if len(focus) != 1 or not captures_layer30_boundary():
        raise ValueError("direct GDN projection requires a unique layer-30 focal owner")
    slot, = focus
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    if (packet["graph_mode"] != "NONE" or bias is not None
            or (rows, len(packet["owners"])) not in {(4, 1), (8, 2)}
            or start not in (0, 4) or stop - start != 4 or stop > rows
            or (tuple(inputs.shape), tuple(weight.shape), tuple(stock.shape))
            != ((rows, 2048), (6144, 2048), (rows, 6144))
            or any(tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                   for tensor in (inputs, weight, stock))):
        raise ValueError("direct GDN projection descriptor is outside the qualified screen")
    candidate = torch.nn.functional.linear(inputs, weight)
    # Keep stock peer rows when measuring focal causality.
    result = stock.clone()
    result[start:stop].copy_(candidate[start:stop])
    return result


_GDN_OPERANDS = {}


_SUCCESSOR_QKVZ_FRAME = None


def _capture_successor_layer2_qkvz(inputs, weight, output):
    global _SUCCESSOR_QKVZ_FRAME, _PROJECTION_REFERENCE_BYTES
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if (packet is None or not directory
            or not (Path(directory) / "target-verifier-successor-layer2-qkvz").is_file()):
        return
    import torch

    slot = packet["successor_slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    if (packet["graph_mode"] != "NONE" or (rows, start) not in {(4, 0), (8, 4)}
            or stop - start != 4 or inputs.shape != (rows, 2048)
            or weight.shape != (6144, 2048) or output.shape != (rows, 6144)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device
                   for t in (inputs, weight, output)) or _SUCCESSOR_QKVZ_FRAME is not None):
        raise ValueError("unexpected successor layer-two QKVZ descriptor")
    activation, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (activation, stock))
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("successor layer-two QKVZ exceeds the shared panel budget")
    _PROJECTION_REFERENCE_BYTES += size
    _SUCCESSOR_QKVZ_FRAME = (dict(rank=packet["rank"], step=packet["step"], rows=rows,
                                  focal_start=start, owner=packet["owners"][slot]),
                             activation.detach().clone(), stock.detach().clone(), weight.detach())


def substitute_successor_layer2_z(inputs, weight, output):
    """Replace only the certified Z slice of mixed query position 55."""
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if packet is None or not directory:
        return output
    root = Path(directory)
    pin = root / "target-verifier-successor-layer2-z-intervention"
    if not pin.is_file():
        return output
    import torch

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    if _SUCCESSOR_QKVZ_FRAME is None:
        raise ValueError("Z intervention requires the sealed live packed capture")
    meta, _, _, loaded = _SUCCESSOR_QKVZ_FRAME
    rank, step = packet["rank"], packet["step"]
    if (rank not in (0, 1) or packet["successor_slot"] != 1
            or (meta["rank"], meta["step"], meta["rows"], meta["focal_start"]) != (rank, step, 8, 4)
            or loaded.data_ptr() != weight.data_ptr()
            or _PACKET_ARENA[step, 1, 4:8].cpu().tolist() != [53, 54, 55, 56]):
        raise ValueError("Z intervention requires the original mixed owner and placement")
    receipt = (root / "successor-gdn2-z-reference.seal").read_bytes()
    if len(receipt) > 8192 or hashlib.sha256(receipt).hexdigest() != pin.read_text().strip():
        raise ValueError("Z reference receipt failed authentication")
    plan = json.loads(receipt)
    cell, = [cell for cell in plan["cells"] if cell["rank"] == rank]
    if (plan["layer"] != 2 or plan["position"] != 55
            or cell["exact_vs_stock_solo"]["z"]["55"] != 0
            or digest(inputs[4:8]) != cell["input_sha256"]
            or digest(output[4:8]) != cell["mixed_stock_sha256"]
            or digest(weight) != cell["weight_sha256"]):
        raise ValueError("Z intervention inputs differ from the independently certified witness")
    payload = (root / f"successor-gdn2-z-rank-{rank}.raw").read_bytes()
    sha = cell["z_position55_sha256"]
    if len(payload) != 4096 or hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError("Z reference payload failed authentication")
    candidate = output.clone()
    candidate[6, 4096:].copy_(torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).to(output.device))
    if (digest(candidate[6, 4096:]) != sha
            or not torch.equal(candidate[:, :4096], output[:, :4096])
            or not torch.equal(candidate[:6], output[:6])
            or not torch.equal(candidate[7:], output[7:])):
        raise ValueError("Z intervention modified a QKV or other-row word")
    with (root / f"successor-gdn2-z-intervention-rank-{rank}.json").open("x") as stream:
        json.dump({"rank": rank, "step": step, "position": 55,
                   "reference_sha256": sha, "other_words_exact": True}, stream)
    return candidate


def _drain_successor_layer2_qkvz(root):
    if not (root / "target-verifier-successor-layer2-qkvz").is_file():
        return
    if _SUCCESSOR_QKVZ_FRAME is None:
        raise ValueError("missing authenticated successor layer-two QKVZ capture")
    import torch

    meta, activation, stock, weight = _SUCCESSOR_QKVZ_FRAME
    digest = hashlib.sha256()
    for chunk in weight.split(128):
        digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
    meta["weight_sha256"] = digest.hexdigest()
    frame = {"input": activation.cpu(), "stock": stock.cpu()}
    for name, tensor in frame.items():
        meta[f"{name}_sha256"] = hashlib.sha256(
            tensor.contiguous().view(torch.uint8).numpy()
        ).hexdigest()
    name = (f"gdn2-qkvz-successor-rank-{meta['rank']}-m{meta['rows']}"
            f"-start{meta['focal_start']}")
    with open(root / f"{name}.pt", "xb", opener=_open_private_capture) as stream:
        torch.save(frame, stream)
    with (root / f"{name}.json").open("x") as stream:
        json.dump(meta, stream, sort_keys=True)


def capture_gdn29_operands(inputs, weight, output):
    capture_gdn_operands(29, inputs, weight, output)


def capture_gdn_operands(layer, inputs, weight, output, *, kind="qkvz"):
    if layer == 2 and kind == "qkvz":
        _capture_successor_layer2_qkvz(inputs, weight, output)
    if layer == 9:
        _capture_successor_dense(inputs, weight, output, kind, {"qkvz": 6144, "out": 2048}[kind],
                                 "gdn9", _SUCCESSOR_GDN9_FRAMES)
    if layer == 10:
        _capture_successor_dense(inputs, weight, output, kind, {"qkvz": 6144, "out": 2048}[kind],
                                 "gdn10", _SUCCESSOR_GDN10_FRAMES)
    if layer == 12:
        _capture_successor_dense(inputs, weight, output, kind, {"qkvz": 6144, "out": 2048}[kind],
                                 "gdn12", _SUCCESSOR_GDN12_FRAMES)
    if layer == 13:
        _capture_successor_dense(inputs, weight, output, kind, {"qkvz": 6144, "out": 2048}[kind],
                                 "gdn13", _SUCCESSOR_GDN13_FRAMES)
    if layer == 14:
        _capture_successor_dense(inputs, weight, output, kind, {"qkvz": 6144, "out": 2048}[kind],
                                 "gdn14", _SUCCESSOR_GDN14_FRAMES)
    _capture_packed_operands("gdn", layer, inputs, weight, output, kind=kind)


_SUCCESSOR_QSA3_FRAMES = {}
_SUCCESSOR_QSA7_FRAMES = {}
_SUCCESSOR_GDN4_FRAMES = {}
_SUCCESSOR_GDN9_FRAMES = {}
_SUCCESSOR_GDN10_FRAMES = {}
_SUCCESSOR_GDN12_FRAMES = {}
_SUCCESSOR_GDN13_FRAMES = {}
_SUCCESSOR_GDN14_FRAMES = {}
_SUCCESSOR_QSA15_FRAMES = {}


def capture_successor_qsa3(inputs, weight, output, *, kind):
    _capture_successor_dense(inputs, weight, output, kind, {"qkv": 4608, "out": 2048}[kind],
                             "qsa3", _SUCCESSOR_QSA3_FRAMES)


def capture_successor_qsa15(inputs, weight, output, *, kind):
    _capture_successor_dense(inputs, weight, output, kind, {"qkv": 4608, "out": 2048}[kind],
                             "qsa15", _SUCCESSOR_QSA15_FRAMES)


def capture_successor_gdn4_out(inputs, weight, output):
    _capture_successor_dense(inputs, weight, output, "out", 2048, "gdn4", _SUCCESSOR_GDN4_FRAMES)


def _capture_successor_dense(inputs, weight, output, kind, output_width, family, frames):
    global _PROJECTION_REFERENCE_BYTES
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if (packet is None or not directory
            or not (Path(directory) / f"target-verifier-successor-{family}-packed").is_file()):
        return
    import torch

    slot = packet["successor_slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    if (packet["graph_mode"] != "NONE" or (rows, start) not in {(4, 0), (8, 4)}
            or stop - start != 4 or inputs.shape != (rows, 2048)
            or weight.shape != (output_width, 2048) or output.shape != (rows, output_width)
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device
                   for t in (inputs, weight, output)) or kind in frames):
        raise ValueError(f"unexpected successor {family} descriptor")
    activation, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (activation, stock))
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError(f"successor {family} exceeds the shared panel budget")
    _PROJECTION_REFERENCE_BYTES += size
    frames[kind] = (dict(rank=packet["rank"], step=packet["step"], rows=rows,
                                  focal_start=start, owner=packet["owners"][slot]),
                             activation.detach().clone(), stock.detach().clone(), weight.detach())


_SUCCESSOR_SHARED_FRAMES = {}
_SUCCESSOR_SHARED37_FRAMES = {}


def capture_successor_shared37_gate_up(inputs, weight, output):
    _capture_successor_dense(inputs, weight, output, "gate-up", 512,
                             "shared37", _SUCCESSOR_SHARED37_FRAMES)


def capture_successor_shared3(inputs, weight, output, *, kind):
    global _PROJECTION_REFERENCE_BYTES
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if (packet is None or not directory
            or not (Path(directory) / "target-verifier-successor-shared3").is_file()):
        return
    import torch

    output_width, input_width = {"gate-up": (512, 2048), "down": (2048, 256),
                                 "gate": (1, 2048)}[kind]
    slot = packet["successor_slot"]
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    if (packet["graph_mode"] != "NONE" or (rows, start) not in {(4, 0), (8, 4)}
            or stop - start != 4 or inputs.shape != (rows, input_width)
            or weight.shape != (output_width, input_width) or output.shape != (rows, output_width)
            or kind in _SUCCESSOR_SHARED_FRAMES
            or any(t.dtype != torch.bfloat16 or t.device != inputs.device for t in (inputs, weight, output))):
        raise ValueError(f"unexpected successor shared-expert {kind} descriptor")
    activation, stock = inputs[start:stop], output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (activation, stock))
    if _PROJECTION_REFERENCE_BYTES + _TARGET_LAYER_BYTES + size > 16 * 1024**2:
        raise ValueError("successor shared-expert projection exceeds panel budget")
    _PROJECTION_REFERENCE_BYTES += size
    _SUCCESSOR_SHARED_FRAMES[kind] = (
        dict(rank=packet["rank"], step=packet["step"], rows=rows,
             focal_start=start, owner=packet["owners"][slot]),
        activation.detach().clone(), stock.detach().clone(), weight.detach(),
    )


def substitute_successor_shared3_gate_up(inputs, weight, output):
    return _substitute_successor_rank0_row(
        inputs, weight, output, "shared3", 3, "gate-up", _SUCCESSOR_SHARED_FRAMES, 512,
    )


def substitute_successor_gdn4_out(inputs, weight, output):
    return _substitute_successor_rank0_row(
        inputs, weight, output, "gdn4", 4, "out", _SUCCESSOR_GDN4_FRAMES, 2048,
    )


def _substitute_successor_rank0_row(inputs, weight, output, family, layer, kind, frames, width):
    """Replay only the certified rank-zero mixed row at query position 53."""
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if packet is None or not directory or packet["rank"] != 0:
        return output
    root = Path(directory)
    seal = root / f"target-verifier-successor-{family}-intervention"
    if not seal.is_file():
        return output
    import torch

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    if kind not in frames:
        raise ValueError(f"successor {family} {kind} intervention requires a live stock capture")
    meta, _, _, loaded = frames[kind]
    step = packet["step"]
    if ((meta["rank"], meta["step"], meta["rows"], meta["focal_start"]) != (0, step, 8, 4)
            or packet["successor_slot"] != 1 or loaded.data_ptr() != weight.data_ptr()
            or _PACKET_ARENA[step, 1, 4:8].cpu().tolist() != [53, 54, 55, 56]):
        raise ValueError(f"successor {family} {kind} intervention lost its original placement")
    receipt = (root / f"successor-{family}-reference.seal").read_bytes()
    if len(receipt) > 16384 or hashlib.sha256(receipt).hexdigest() != seal.read_text().strip():
        raise ValueError(f"successor {family} {kind} reference receipt failed authentication")
    plan = json.loads(receipt)
    cell, = [x for x in plan["cells"] if x["rank"] == 0 and x.get("kind", kind) == kind]
    row, = [x for x in cell["matched_input_evidence"] if x["position"] == 53 and x["stock_solo_vs_mixed"]]
    if (plan["layer"] != layer or row["position"] != 53 or row["stock_solo_vs_mixed"] != 1
            or row["exact_vs_solo"] or cell["weight_sha256"] != digest(weight)
            or digest(inputs[4]) != row["input_sha256"]
            or digest(output[4]) != row["mixed_stock_sha256"]):
        raise ValueError(f"successor {family} {kind} intervention left the certified witness")
    payload = (root / f"{family}-{kind}-rank0-position53.raw").read_bytes()
    sha = row["canonical_sha256"]
    if len(payload) != 2 * width or hashlib.sha256(payload).hexdigest() != sha:
        raise ValueError(f"successor {family} {kind} row payload failed authentication")
    candidate = output.clone()
    candidate[4].copy_(torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).to(output.device))
    if (digest(candidate[4]) != sha or not torch.equal(candidate[:4], output[:4])
            or not torch.equal(candidate[5:], output[5:])):
        raise ValueError(f"successor {family} {kind} substitution changed an out-of-scope row")
    with (root / f"successor-{family}-intervention-rank-0.json").open("x") as stream:
        json.dump({"rank": 0, "step": step, "position": 53,
                   "canonical_sha256": sha, "other_rows_exact": True}, stream)
    return candidate


def substitute_successor_qsa3_qkv(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 3, "qsa3", "qkv", _SUCCESSOR_QSA3_FRAMES, ([54], [53, 54, 55]),
    )


def substitute_successor_qsa7_qkv(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 7, "qsa7", "qkv", _SUCCESSOR_QSA7_FRAMES, ([53, 54, 55, 56], [53, 54, 56]),
    )


def substitute_successor_gdn9_qkvz(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 9, "gdn9", "qkvz", _SUCCESSOR_GDN9_FRAMES, ([53, 54], [53, 54, 56]),
    )


def substitute_successor_gdn10_qkvz(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 10, "gdn10", "qkvz", _SUCCESSOR_GDN10_FRAMES,
        ([53, 54, 55], [53, 54, 55, 56]),
    )


def substitute_successor_gdn12_qkvz(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 12, "gdn12", "qkvz", _SUCCESSOR_GDN12_FRAMES, ([54, 55], [53]),
    )


def substitute_successor_gdn12_out(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 12, "gdn12", "out", _SUCCESSOR_GDN12_FRAMES, ([56], [53]),
    )


def substitute_successor_gdn13_qkvz(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 13, "gdn13", "qkvz", _SUCCESSOR_GDN13_FRAMES, ([54, 56], [53, 54, 55]),
    )


def substitute_successor_gdn14_qkvz(inputs, weight, output):
    return _substitute_successor_packed_projection(
        inputs, weight, output, 14, "gdn14", "qkvz", _SUCCESSOR_GDN14_FRAMES, ([56], [53, 54, 55]),
    )


def _read_successor_projection_payload(root, family, kind, rank, position, expected_sha256):
    payload_root = root if family == "qsa3" else root / f"successor-{family}-payloads"
    payload = (payload_root / f"{kind}-rank-{rank}-position-{position}.raw").read_bytes()
    expected_bytes = {"qkv": 9216, "qkvz": 12288, "out": 4096}[kind]
    if len(payload) != expected_bytes or hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"{family} {kind.upper()} row payload failed authentication")
    return payload


def _substitute_successor_packed_projection(inputs, weight, output, layer, family, kind, frames, expected_positions):
    """Apply the common checkpoint reference only to the sealed divergent rows."""
    packet = _SUCCESSOR_PACKET
    directory = _observer_directory()
    if packet is None or not directory:
        return output
    root = Path(directory)
    seal = root / f"target-verifier-successor-{family}-{kind}-intervention"
    if not seal.is_file():
        return output
    import torch

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()

    if kind not in frames:
        raise ValueError(f"{family} intervention requires the original packed capture")
    meta, _, _, loaded = frames[kind]
    rank, step = packet["rank"], packet["step"]
    start = meta["focal_start"]
    placement = {(4, 0): "solo", (8, 4): "mixed"}.get((meta["rows"], start))
    if (placement is None or rank not in (0, 1) or loaded.data_ptr() != weight.data_ptr()
            or meta["rank"] != rank or meta["step"] != step
            or _PACKET_ARENA[step, 1, start:start + 4].cpu().tolist() != [53, 54, 55, 56]):
        raise ValueError(f"{family} {kind.upper()} intervention lost its original placement")
    certificate = f"{family}-out" if kind == "out" else family
    receipt = (root / f"successor-{certificate}-reference.seal").read_bytes()
    if len(receipt) > 16384 or hashlib.sha256(receipt).hexdigest() != seal.read_text().strip():
        raise ValueError(f"{family} {kind.upper()} plan receipt failed authentication")
    plan = json.loads(receipt)
    cell, = [c for c in plan["cells"] if c["kind"] == kind and c["rank"] == rank]
    if plan["layer"] != layer or cell["weight_sha256"] != digest(weight):
        raise ValueError(f"{family} {kind.upper()} loaded weight differs from the checkpoint certificate")
    rows = [r for r in cell["matched_input_evidence"] if r["stock_solo_vs_mixed"]]
    positions = [r["position"] for r in rows]
    if positions != expected_positions[rank]:
        raise ValueError(f"{family} {kind.upper()} plan changed the frozen row scope")
    candidate = output.clone()
    changed = set()
    for row in rows:
        position = row["position"]
        index = start + position - 53
        if (digest(inputs[index]) != row["input_sha256"]
                or digest(output[index]) != row[f"{placement}_stock_sha256"]):
            raise ValueError(f"{family} {kind.upper()} operand changed since certification")
        payload = _read_successor_projection_payload(
            root, family, kind, rank, position, row["canonical_sha256"],
        )
        candidate[index].copy_(torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).to(output.device))
        if digest(candidate[index]) != row["canonical_sha256"]:
            raise ValueError(f"{family} {kind.upper()} reference did not reach the target row")
        changed.add(index)
    for index in range(len(output)):
        if index not in changed and not torch.equal(candidate[index], output[index]):
            raise ValueError(f"{family} {kind.upper()} intervention changed another row")
    with (root / f"successor-{family}-{kind}-intervention-rank-{rank}.json").open("x") as stream:
        json.dump({"rank": rank, "step": step, "placement": placement, "positions": positions,
                   "canonical_sha256": [r["canonical_sha256"] for r in rows],
                   "other_rows_exact": True}, stream)
    return candidate


def _drain_successor_qsa3(root):
    if (root / "target-verifier-successor-qsa3-packed").is_file():
        _drain_successor_projection_frames(root, "qsa3", _SUCCESSOR_QSA3_FRAMES, {"qkv", "out"})
    if (root / "target-verifier-successor-qsa7-packed").is_file():
        _drain_successor_projection_frames(root, "qsa7", _SUCCESSOR_QSA7_FRAMES, {"qkv", "out"})
    if (root / "target-verifier-successor-gdn4-packed").is_file():
        _drain_successor_projection_frames(root, "gdn4", _SUCCESSOR_GDN4_FRAMES, {"out"})
    if (root / "target-verifier-successor-gdn9-packed").is_file():
        _drain_successor_projection_frames(root, "gdn9", _SUCCESSOR_GDN9_FRAMES, {"qkvz", "out"})
    if (root / "target-verifier-successor-gdn10-packed").is_file():
        _drain_successor_projection_frames(root, "gdn10", _SUCCESSOR_GDN10_FRAMES, {"qkvz", "out"})
    if (root / "target-verifier-successor-gdn12-packed").is_file():
        _drain_successor_projection_frames(root, "gdn12", _SUCCESSOR_GDN12_FRAMES, {"qkvz", "out"})
    if (root / "target-verifier-successor-gdn13-packed").is_file():
        _drain_successor_projection_frames(root, "gdn13", _SUCCESSOR_GDN13_FRAMES, {"qkvz", "out"})
    if (root / "target-verifier-successor-gdn14-packed").is_file():
        _drain_successor_projection_frames(root, "gdn14", _SUCCESSOR_GDN14_FRAMES, {"qkvz", "out"})
    if (root / "target-verifier-successor-qsa15-packed").is_file():
        _drain_successor_projection_frames(root, "qsa15", _SUCCESSOR_QSA15_FRAMES, {"qkv", "out"})
    if (root / "target-verifier-successor-shared37-packed").is_file():
        _drain_successor_projection_frames(root, "shared37", _SUCCESSOR_SHARED37_FRAMES, {"gate-up"})
    if (root / "target-verifier-successor-shared3").is_file():
        _drain_successor_projection_frames(root, "shared3", _SUCCESSOR_SHARED_FRAMES, {"gate-up", "down", "gate"})


def _drain_successor_projection_frames(root, family, frames, expected):
    if set(frames) != expected:
        raise ValueError(f"missing authenticated successor {family} projection capture")
    import torch

    for kind, (meta, activation, stock, weight) in frames.items():
        digest = hashlib.sha256()
        for chunk in weight.split(128):
            digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
        meta["weight_sha256"] = digest.hexdigest()
        frame = {"input": activation.cpu(), "stock": stock.cpu()}
        for name, tensor in frame.items():
            meta[f"{name}_sha256"] = hashlib.sha256(
                tensor.contiguous().view(torch.uint8).numpy()
            ).hexdigest()
        name = (f"{family}-{kind}-successor-rank-{meta['rank']}-m{meta['rows']}"
                f"-start{meta['focal_start']}")
        with open(root / f"{name}.pt", "xb", opener=_open_private_capture) as stream:
            torch.save(frame, stream)
        with (root / f"{name}.json").open("x") as stream:
            json.dump(meta, stream, sort_keys=True)


def capture_qsa3_operands(inputs, weight, output, *, kind):
    capture_qsa_operands(3, inputs, weight, output, kind=kind)


def capture_qsa_operands(layer, inputs, weight, output, *, kind):
    if layer == 7:
        _capture_successor_dense(inputs, weight, output, kind, {"qkv": 4608, "out": 2048}[kind],
                                 "qsa7", _SUCCESSOR_QSA7_FRAMES)
    _capture_packed_operands("qsa", layer, inputs, weight, output, kind=kind)


def capture_hc8_packed_down(inputs, weight, output):
    _capture_packed_operands("hc", 8, inputs, weight, output, kind="down")


def _capture_packed_operands(family, layer, inputs, weight, output, *, kind):
    """Retain one sealed raw frame per solo/paired focal placement."""
    global _PROJECTION_REFERENCE_BYTES
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if kind not in {"qkvz", "qkv", "out", "down"}:
        raise ValueError(f"unknown packed operand capture: {kind}")
    marker = f"target-{family}{layer}-" + ("out-operands" if kind == "out" else "operands")
    if (family == "gdn" and layer == 13 and directory
            and (Path(directory) / "target-gdn14-operands").is_file()):
        return
    if (family == "gdn" and layer == 12 and kind == "qkvz" and directory
            and (Path(directory) / "target-gdn12-norm-operands").is_file()):
        return

    if (family == "gdn" and layer == 10 and directory
            and any((Path(directory) / name).is_file() for name in (
                "target-checkpoint53-late-exits", "target-qsa11-followup", "target-gdn12-operands"))):
        return
    if packet is None or not directory or not (Path(directory) / marker).is_file():
        return
    checkpoint = 53 if layer in (2, 5, 6, 8, 10, 12, 13, 14) or family == "qsa" else 49
    focus = [i for i, tokens in enumerate(packet["computed_tokens_host"]) if tokens == checkpoint]
    if not focus:
        return
    import torch

    slot, = focus
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    peers = len(packet["owners"])
    if (packet["graph_mode"] != "NONE" or (rows, peers) not in {(4, 1), (8, 2)}
            or stop - start != 4 or start not in (0, 4)
            or any(t.ndim != 2 or t.dtype != torch.bfloat16 for t in (inputs, weight, output))
            or inputs.shape != (rows, weight.shape[1])
            or output.shape != (rows, weight.shape[0])):
        raise ValueError(f"unexpected layer-{layer} {kind} operand layout")
    stored_kind = kind if family == "gdn" else f"{family}-{kind}"
    key = (layer, stored_kind, rows, start)
    if key in _GDN_OPERANDS:
        return
    if layer == 30 and kind == "qkvz":
        inputs, output = inputs[start:stop], output[start:stop]
    if kind == "out":
        output = output[start:stop]
    size = sum(t.numel() * t.element_size() for t in (inputs, output))
    if _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES + size > 16 * 1024**2:
        raise ValueError(f"layer-{layer} operands exceed panel capture budget")
    _PROJECTION_REFERENCE_BYTES += size
    _GDN_OPERANDS[key] = (
        dict(rank=packet["rank"], step=packet["step"], rows=rows, focal_start=start,
             input_stride=list(inputs.stride()), weight_stride=list(weight.stride()),
             output_stride=list(output.stride())),
        inputs.detach().clone(), output.detach().clone(), weight.detach(), layer,
    )


def capture_ple1_operands(inputs, weight, output):
    """Retain packed checkpoint-53 PLE inputs and stock outputs by placement."""
    global _PROJECTION_REFERENCE_BYTES
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if (packet is None or not directory
            or not (Path(directory) / "target-ple1-operands").is_file()):
        return
    focus = [i for i, position in enumerate(packet["computed_tokens_host"]) if position == 53]
    if not focus:
        return

    import torch

    slot, = focus
    start, stop = packet["query_starts"][slot:slot + 2]
    rows = packet["real_rows"]
    if (packet["graph_mode"] != "NONE"
            or (rows, len(packet["owners"])) not in {(4, 1), (8, 2)}
            or start not in (0, 4) or stop - start != 4 or stop > rows
            or (tuple(inputs.shape), tuple(weight.shape), tuple(output.shape))
            != ((rows, 2048), (10240, 2048), (rows, 10240))
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous()
                   for t in (inputs, weight, output))):
        raise ValueError("unexpected checkpoint-53 PLE operand layout")
    key = (1, "ple-kv", rows, start)
    if key in _GDN_OPERANDS:
        return
    size = inputs.numel() * inputs.element_size() + output.numel() * output.element_size()
    if _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES + size > 16 * 1024**2:
        raise ValueError("PLE operands exceed panel capture budget")
    _PROJECTION_REFERENCE_BYTES += size
    _GDN_OPERANDS[key] = (
        dict(rank=packet["rank"], step=packet["step"], rows=rows, focal_start=start,
             input_stride=list(inputs.stride()), weight_stride=list(weight.stride()),
             output_stride=list(output.stride())),
        inputs.detach().clone(), output.detach().clone(), weight.detach(), 1,
    )


def replay_ple1_reference(inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name="target-ple1-canonical", fixture_name="ple1-oracle.pt",
        site="ple1.kv.53", output_width=10240,
    )


def replay_gdn2_output_reference(inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name="target-gdn2-out-canonical", fixture_name="gdn2-out-oracle.pt",
        site="gdn2.out.53", output_width=2048,
    )


def replay_qsa3_output_reference(inputs, stock):
    return replay_qsa_output_reference(3, inputs, stock)


def replay_qsa_output_reference(layer, inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name=f"target-qsa{layer}-out-canonical", fixture_name=f"qsa{layer}-out-oracle.pt",
        site=f"qsa{layer}.out.53", output_width=2048,
    )


def replay_gdn5_qkvz_reference(inputs, stock):
    return replay_gdn_qkvz_reference(5, inputs, stock)


def replay_gdn_qkvz_reference(layer, inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name=f"target-gdn{layer}-qkvz-canonical", fixture_name=f"gdn{layer}-qkvz-oracle.pt",
        site=f"gdn{layer}.qkvz.53", output_width=6144,
    )


def replay_gdn5_output_reference(inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name="target-gdn5-out-canonical", fixture_name="gdn5-out-oracle.pt",
        site="gdn5.out.53", output_width=2048,
    )


def replay_qsa11_q_gate_reference(inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name="target-qsa11-q-gate-canonical", fixture_name="qsa11-q-gate-oracle.pt",
        site="qsa11.q_gate.53", output_width=4608,
    )


def replay_gdn_output_reference(layer, inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name=f"target-gdn{layer}-out-canonical", fixture_name=f"gdn{layer}-out-oracle.pt",
        site=f"gdn{layer}.out.53", output_width=2048,
    )


def replay_hc8_down_reference(inputs, stock):
    return _replay_checkpoint53_projection(
        inputs, stock, marker_name="target-hc8-down-canonical", fixture_name="hc8-down-oracle.pt",
        site="attn_hc8.down.53", input_width=8192, output_width=256,
    )


def _replay_checkpoint53_projection(
    inputs, stock, *, marker_name, fixture_name, site, output_width, input_width=2048,
):
    """Apply sealed reference words only to the authenticated eager focal rows."""
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if packet is None or not directory:
        return stock
    root = Path(directory)
    marker = root / marker_name
    if not marker.is_file():
        return stock
    focus = [i for i, position in enumerate(packet["computed_tokens_host"]) if position == 53]
    if not focus:
        return stock

    import io
    import torch

    slot, = focus
    start, stop = packet["query_starts"][slot:slot + 2]
    rows, rank = packet["real_rows"], packet["rank"]
    capturing = torch.cuda.is_current_stream_capturing()
    if (packet["graph_mode"] != "NONE" or capturing
            or (rows, start, len(packet["owners"])) not in {(4, 0, 1), (8, 0, 2), (8, 4, 2)}
            or stop - start != 4 or len(_CHECKPOINT53_PROJECTION_ROWS) >= _CHECKPOINT53_PROJECTION_LIMIT
            or inputs.shape != (rows, input_width) or stock.shape != (rows, output_width)
            or inputs.dtype != torch.bfloat16 or stock.dtype != torch.bfloat16):
        raise ValueError(
            f"unexpected canonical verifier geometry: {site} rank={rank} step={packet['step']} "
            f"rows={rows} focal_range=({start}, {stop}) owners={len(packet['owners'])} "
            f"graph_mode={packet['graph_mode']} capturing={capturing} "
            f"receipts={len(_CHECKPOINT53_PROJECTION_ROWS)}/{_CHECKPOINT53_PROJECTION_LIMIT} "
            f"input={tuple(inputs.shape)}/{inputs.dtype} output={tuple(stock.shape)}/{stock.dtype}"
        )
    with (root / fixture_name).open("rb") as stream:
        raw = stream.read(2 * 1024**2 + 1)
    if len(raw) > 2 * 1024**2 or hashlib.sha256(raw).hexdigest() != marker.read_text().strip():
        raise ValueError(f"canonical verifier fixture failed its seal: {site}")
    expected_in, expected_out, canonical = torch.load(
        io.BytesIO(raw), map_location="cpu", weights_only=True
    )[(rank, rows, start)]

    def equal(left, right):
        return (left.view(torch.int16) == right.view(torch.int16)).all(dim=1)

    input_exact = equal(inputs[start:stop].cpu(), expected_in)
    stock_exact = equal(stock[start:stop].cpu(), expected_out)
    if not (input_exact.all() and stock_exact.all()):
        raise ValueError(
            f"canonical verifier operands or stock output changed: {site} "
            f"rank={rank} step={packet['step']} rows={rows} focal_start={start} "
            f"input_exact_by_row={input_exact.tolist()} stock_exact_by_row={stock_exact.tolist()}"
        )
    result = stock.clone()
    result[start:stop].copy_(canonical)
    peer = slice(4 - start, 8 - start)
    peer_exact = equal(result[peer], stock[peer]).cpu() if rows == 8 else torch.ones(4, dtype=torch.bool)
    _CHECKPOINT53_PROJECTION_ROWS.append((
        dict(rank=rank, step=packet["step"], slot=slot, owner=packet["owners"][slot],
             site=site, descriptor=[str(inputs.dtype), list(inputs.shape), list(stock.shape)]),
        torch.stack((input_exact, stock_exact, equal(result[start:stop].cpu(), canonical), peer_exact)),
    ))
    return result


def replay_gdn2_convolution(native, layer, inputs, state, weight, bias, activation, **kwargs):
    """Run a stock shadow and correct only the authenticated checkpoint-53 owner."""
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    if (packet is None or not directory or not layer.prefix.endswith(".layers.2.linear_attn")
            or not (Path(directory) / "target-gdn2-canonical").is_file()):
        return native(inputs, state, weight, bias, activation, **kwargs)
    focus = [i for i, position in enumerate(packet["computed_tokens_host"]) if position == 53]
    if not focus:
        return native(inputs, state, weight, bias, activation, **kwargs)

    import io
    import torch

    slot, = focus
    start, stop = packet["query_starts"][slot:slot + 2]
    rows, rank = packet["real_rows"], packet["rank"]
    owners = len(packet["owners"])
    indices = kwargs["conv_state_indices"]
    counts = kwargs["num_accepted_tokens"]
    starts = kwargs["query_start_loc"]
    if (packet["graph_mode"] != "NONE" or torch.cuda.is_current_stream_capturing()
            or (rows, start, owners) not in {(4, 0, 1), (8, 0, 2), (8, 4, 2)}
            or stop - start != 4 or kwargs["max_query_len"] != 4
            or inputs.shape != (rows, 4096) or inputs.stride() not in ((4096, 1), (6144, 1))
            or state.ndim != 3 or tuple(state.shape[1:]) != (4096, 6)
            or state.stride()[1:] not in ((6, 1), (1, 4096))
            or state.stride(0) not in (24576, 6266880)
            or inputs.dtype != torch.bfloat16 or state.dtype != torch.bfloat16
            or bias is not None or activation != "silu"
            or indices.numel() != owners or starts[:owners + 1].tolist() != packet["query_starts"]
            or counts[slot].item() != 3 or len(_CHECKPOINT53_PROJECTION_ROWS) >= _CHECKPOINT53_PROJECTION_LIMIT):
        raise ValueError(
            "unexpected live layer-2 convolution descriptor: "
            f"graph={packet['graph_mode']} rank={rank} rows={rows} owners={owners} "
            f"start={start} stop={stop} max_query_len={kwargs['max_query_len']} "
            f"inputs={tuple(inputs.shape)}/{inputs.stride()}/{inputs.dtype} "
            f"state={tuple(state.shape)}/{state.stride()}/{state.dtype} "
            f"bias={bias is not None} activation={activation} "
            f"indices={indices.numel()} starts={starts[:owners + 1].tolist()} "
            f"packet_starts={packet['query_starts']} accepted={counts[slot].item()} "
            f"receipts={len(_CHECKPOINT53_PROJECTION_ROWS)}"
        )
    slots = indices.tolist()
    if len(set(slots)) != owners or not all(0 < index < state.shape[0] for index in slots):
        raise ValueError("invalid compact convolution slot mapping")
    root = Path(directory)
    with (root / "gdn2-oracle.pt").open("rb") as stream:
        raw = stream.read(2 * 1024**2 + 1)
    if len(raw) > 2 * 1024**2 or hashlib.sha256(raw).hexdigest() != (
            root / "target-gdn2-canonical").read_text().strip():
        raise ValueError("invalid layer-2 convolution fixture seal")
    hmac, expected_qkv, expected_state, reference_qkv, reference_history, stock_hashes = torch.load(
        io.BytesIO(raw), map_location="cpu", weights_only=True
    )[(rank, rows, start)]
    # input_hmac is serialized only after drain. Authenticate the same
    # four rows against the live device snapshot before touching the slot.
    key = bytes.fromhex(os.environ["RADIANCE_GROUPED_OBSERVER_HMAC"])
    if len(key) != 32 or _PACKET_ARENA is None:
        raise ValueError("missing bounded live verifier packet snapshot")
    live_ids = _PACKET_ARENA[packet["step"], 0, start:stop].tolist()
    if (hmac != _token_hmac(key, live_ids)
            or not torch.equal(inputs[start:stop].cpu().view(torch.int16), expected_qkv.view(torch.int16))
            or not torch.equal(state[slots[slot]].cpu().view(torch.int16), expected_state.view(torch.int16))):
        raise ValueError("layer-2 convolution operand or history identity changed")

    shadow_input = torch.empty_strided(inputs.shape, inputs.stride(), dtype=inputs.dtype, device=inputs.device)
    shadow_input.copy_(inputs)
    # The live cache interleaves layers between slots. Its outer pitch is
    # not the compact allocation's pitch. Keep the native inner layout.
    slot_span = 1 + sum((length - 1) * stride
                        for length, stride in zip(state.shape[1:], state.stride()[1:], strict=True))
    shadow_bytes = (owners + 1) * slot_span * state.element_size()
    if slot_span != 24576 or not 0 < shadow_bytes <= 144 * 1024:
        raise ValueError("layer-2 compact convolution shadow exceeds its span")
    shadow_state = torch.empty_strided((owners + 1, 4096, 6), (slot_span, *state.stride()[1:]),
                                       dtype=state.dtype, device=state.device).zero_()
    shadow_state[1:].copy_(state.index_select(0, indices.long()))
    shadow_kwargs = {**kwargs, "conv_state_indices": torch.arange(
        1, owners + 1, dtype=indices.dtype, device=indices.device)}
    stock = native(shadow_input, shadow_state, weight, bias, activation, **shadow_kwargs)
    observed = [hashlib.sha256(row.contiguous().view(torch.uint8).numpy()).hexdigest()
                for row in stock[start:stop].cpu()]
    if observed != stock_hashes:
        raise ValueError("compact layer-2 stock shadow failed native fidelity")

    corrected = torch.empty_strided(inputs.shape, inputs.stride(), dtype=inputs.dtype, device=inputs.device)
    corrected.copy_(inputs)
    corrected[start:stop].copy_(reference_qkv)
    state[slots[slot], :, 2:5].copy_(reference_history)
    qkv_exact = (corrected[start:stop].cpu().view(torch.int16) == reference_qkv.view(torch.int16)).all(1)
    history_exact = torch.equal(state[slots[slot], :, 2:5].cpu().view(torch.int16),
                                reference_history.view(torch.int16))
    if not qkv_exact.all() or not history_exact:
        raise ValueError("layer-2 corrected input or history readback changed")
    result = native(corrected, state, weight, bias, activation, **kwargs)
    peer_exact = torch.ones(4, dtype=torch.bool, device=result.device)
    if owners == 2:
        peer = 1 - slot
        peer_rows = slice(peer * 4, peer * 4 + 4)
        peer_exact = (result[peer_rows].view(torch.int16) == stock[peer_rows].view(torch.int16)).all(1)
        peer_exact &= (state[slots[peer]].view(torch.int16) == shadow_state[peer + 1].view(torch.int16)).all()
    if not peer_exact.all().item():
        raise ValueError("layer-2 convolution intervention modified a live peer")
    exact = torch.ones_like(peer_exact)
    _CHECKPOINT53_PROJECTION_ROWS.append((
        dict(rank=rank, step=packet["step"], slot=slot, owner=packet["owners"][slot],
             site="gdn2.conv.53", descriptor=[str(inputs.dtype), list(inputs.shape), list(result.shape)]),
        torch.stack((exact, exact, qkv_exact.to(result.device), peer_exact)),
    ))
    return result


def drain_gdn_operands(root):
    if not _GDN_OPERANDS:
        return
    import torch

    placements = {(4, 0), (8, 0), (8, 4)}
    coverage = {}
    for layer, kind, rows, start in _GDN_OPERANDS:
        coverage.setdefault((layer, kind), set()).add((rows, start))
    for key, observed in coverage.items():
        if observed != placements:
            raise ValueError(f"incomplete GDN operand placement coverage for {key}")
    weights = {}
    for (layer, kind, _, _), (meta, activation, output, weight, _) in _GDN_OPERANDS.items():
        key = layer, kind
        if key not in weights:
            digest = hashlib.sha256()
            for chunk in weight.split(128):
                digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
            weights[key] = weight.data_ptr(), digest.hexdigest()
        pointer, weight_hash = weights[key]
        if weight.data_ptr() != pointer:
            raise ValueError(f"layer-{layer} runtime {kind} weight changed between placements")
        frame = {"input": activation.cpu(), "stock": output.cpu()}
        for key, tensor in frame.items():
            meta[f"{key}_sha256"] = hashlib.sha256(
                tensor.contiguous().view(torch.uint8).numpy()
            ).hexdigest()
        meta["weight_sha256"] = weight_hash
        meta["weight_shape"] = list(weight.shape)
        if layer == 30 and kind == "qkvz":
            meta["focal_only"] = True
        if kind in {"out", "qsa-out"}:
            meta["stock_focal_only"] = True
        name = f"gdn{layer}-{kind}-rank-{meta['rank']}-m{meta['rows']}-start{meta['focal_start']}"
        if kind == "ple-kv":
            name = name.replace("gdn1-ple-kv", "ple1-kv", 1)
        if kind.startswith(("qsa-", "hc-")):
            family, operation = kind.split("-", 1)
            name = name.replace(f"gdn{layer}-{kind}", f"{family}{layer}-{operation}", 1)
        private = kind == "ple-kv" or layer in (2, 5, 6, 8, 10, 12, 13, 14) or kind.startswith(("qsa-", "hc-"))
        opener = _open_private_capture if private else None
        with open(root / f"{name}.pt", "xb", opener=opener) as stream:
            torch.save(frame, stream)
        with (root / f"{name}.json").open("x") as stream:
            json.dump(meta, stream, sort_keys=True)
            stream.write("\n")


def drain_projection_family(root):
    for row, comparison in (*_FAMILY_PROJECTION_ROWS, *_CHECKPOINT53_PROJECTION_ROWS):
        row.update(zip(("input_exact", "stock_exact", "replay_exact", "peer_exact"),
                       comparison.cpu().tolist(), strict=True))
        name = f"family-rank-{row['rank']}-step-{row['step']:03}-{row['site']}.json"
        with (root / name).open("x") as stream:
            json.dump(row, stream, sort_keys=True)
            stream.write("\n")


_GDN_NORM_FRAMES = []
_GDN_NORM_BENCHMARK_FRAMES = {}


def replay_gdn_norm(norm, recurrent, z, output, *, layer=13):
    """Evaluate the layer-13 stock gated-norm witness against a CPU FP64 oracle."""
    global _PROJECTION_REFERENCE_BYTES
    packet = _ACTIVE_PACKET
    directory = _observer_directory()
    marker = "target-gdn12-norm-operands" if layer == 12 else "target-gdn-norm-replay"
    if (packet is None or (layer == 13 and packet["rank"] != 1) or not directory
            or not (Path(directory) / marker).is_file()):
        return output
    checkpoint = 53 if layer == 12 else 49
    focus = [slot for slot, position in enumerate(packet["computed_tokens_host"])
             if position == checkpoint]
    if not focus:
        return output
    import torch

    if (len(focus) != 1 or not norm.norm_before_gate or norm.group_size is not None
            or norm.activation not in {"silu", "swish", "sigmoid"}
            or recurrent.shape != z.shape or output.shape != recurrent.shape
            or recurrent.ndim != 3 or len(recurrent) != packet["real_rows"]
            or len(norm.weight) != recurrent.shape[-1]
            or sum(record.get("layer", 13) == layer for record, _ in _GDN_NORM_FRAMES) >= 4):
        raise ValueError("Unsupported GDN normalization reference descriptor")
    slot, = focus
    start, stop = packet["query_starts"][slot:slot + 2]
    if stop - start != 4:
        raise ValueError("Unexpected GDN normalization focal width")
    shadow_native = layer == 13 and (Path(directory) / "target-gdn-norm-native-shadow").is_file()
    shadow_fused = (Path(directory) / "target-gdn-norm-fused-apply").is_file()
    fused_math = "fp64" if (Path(directory) / "target-gdn-norm-fp64-apply").is_file() else "precise_sigmoid"
    installed_apply = (Path(directory) / "target-gdn-norm-installed-apply").is_file()
    operands = recurrent[start:stop], z[start:stop], output[start:stop], norm.weight
    if shadow_native:
        reserved = sum(value.numel() * value.element_size() for value in operands)
        # The shadow uses the whole real batch and preserves original operand strides.
        temporary = 8 * recurrent.numel() * torch.float32.itemsize
        if _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES + reserved + temporary > 16 * 1024**2:
            raise ValueError("GDN native shadow exceeds capture budget")
        if installed_apply:
            from vllm.radiance_gdn_norm_fp64 import gated_norm_fp64

            shadow = gated_norm_fp64(
                recurrent, z, norm.weight, epsilon=norm.eps, activation=norm.activation,
                norm_before_gate=norm.norm_before_gate, group_size=norm.group_size,
            )
        elif shadow_fused:
            from vllm.v1.worker.gpu.radiance_gdn_norm_candidate import fused_norm

            shadow = fused_norm(recurrent, z, norm.weight, norm.eps, fused_math)
        else:
            shadow = norm.forward_static(
                recurrent, z, norm.weight, norm.eps, recurrent.dtype,
                group_size=norm.group_size, norm_before_gate=norm.norm_before_gate,
                activation=norm.activation,
            )
        if shadow.dtype != output.dtype or shadow.shape != output.shape:
            raise ValueError("GDN native shadow changed its output descriptor")
        operands += (shadow[start:stop],)
    size = sum(value.numel() * value.element_size() for value in operands)
    if _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES + size > 16 * 1024**2:
        raise ValueError("GDN normalization reference exceeds capture budget")
    _PROJECTION_REFERENCE_BYTES += size
    record = dict(rank=packet["rank"], step=packet["step"], slot=slot,
                  owner=packet["owners"][slot], epsilon=norm.eps, activation=norm.activation,
                  input_dtype=str(recurrent.dtype), gate_dtype=str(z.dtype),
                  weight_dtype=str(norm.weight.dtype), output_dtype=str(output.dtype),
                  shape=list(recurrent.shape), input_strides=list(recurrent.stride()),
                  gate_strides=list(z.stride()),
                  forward_method=norm._forward_method.__name__,
                  shadow_backend=(
                      "installed_fp64" if installed_apply else
                      f"fused_{fused_math}" if shadow_fused else "packaged_fp32"
                  ) if shadow_native else None)
    if layer == 12:
        record["layer"] = layer
    _GDN_NORM_FRAMES.append((record, tuple(value.detach().clone() for value in operands)))
    if layer == 12:
        if not (Path(directory) / "target-gdn12-norm-canonical").is_file():
            return output
        paired_inputs = torch.cat((recurrent.flatten(1), z.flatten(1)), dim=-1)
        replayed = _replay_checkpoint53_projection(
            paired_inputs, output.flatten(1), marker_name="target-gdn12-norm-canonical",
            fixture_name="gdn12-norm-oracle.pt", site="gdn12.norm.53",
            input_width=4096, output_width=2048,
        )
        return replayed.reshape_as(output)

    if ((Path(directory) / "target-gdn-norm-benchmark").is_file()
            and len(recurrent) not in _GDN_NORM_BENCHMARK_FRAMES):
        tensors = dict(x=recurrent, z=z, stock=output, weight=norm.weight)
        size = sum(value.numel() * value.element_size() for value in tensors.values())
        if _TARGET_LAYER_BYTES + _PROJECTION_REFERENCE_BYTES + size > 16 * 1024**2:
            raise ValueError("GDN normalization benchmark fixture exceeds capture budget")
        _PROJECTION_REFERENCE_BYTES += size
        _GDN_NORM_BENCHMARK_FRAMES[len(recurrent)] = (
            record.copy(), {name: value.detach().clone() for name, value in tensors.items()}
        )
    if (Path(directory) / "target-gdn-norm-native-apply").is_file():
        # Bound the live intervention to the exact descriptor qualified in shadow.
        if (not shadow_native or norm.activation != "sigmoid" or norm.eps != 1e-6
                or recurrent.dtype != torch.bfloat16 or z.dtype != torch.bfloat16
                or norm.weight.dtype != torch.bfloat16
                or tuple(recurrent.shape) not in {(4, 16, 128), (8, 16, 128)}
                or tuple(recurrent.stride()) != (2048, 128, 1)
                or tuple(z.stride()) != (6144, 128, 1)):
            raise ValueError("GDN native apply has an unqualified descriptor")
        result = output.clone()
        result[start:stop].copy_(shadow[start:stop])
        if len(packet["owners"]) == 2:
            peer = slice(4 - start, 8 - start)
            observe_target_layer("gdn13.norm_peer_stock", output[peer], owner_override=1 - slot)
            observe_target_layer("gdn13.norm_peer_replayed", result[peer], owner_override=1 - slot)
        return result
    paired_inputs = torch.cat((recurrent.flatten(1), z.flatten(1)), dim=-1)
    replayed = substitute_target_projection(
        paired_inputs, output.flatten(1), site="gdn13.norm", rank=1,
        marker="target-gdn-norm-replay",
    )
    return replayed.reshape_as(output)


def drain_gdn_norm(root):
    import torch

    if _GDN_NORM_BENCHMARK_FRAMES:
        if set(_GDN_NORM_BENCHMARK_FRAMES) != {4, 8}:
            raise ValueError("Missing exact M4 or M8 normalization benchmark fixture")
        with (root / "gdn-norm-benchmark-private.pt").open("xb") as stream:
            torch.save({
                size: (record, {name: value.cpu() for name, value in tensors.items()})
                for size, (record, tensors) in _GDN_NORM_BENCHMARK_FRAMES.items()
            }, stream)

    for record, operands in _GDN_NORM_FRAMES:
        x, z, stock, weight, *shadows = (value.cpu() for value in operands)
        a, b, w = x.double(), z.double(), weight.double()
        gate = b.sigmoid() if record["activation"] == "sigmoid" else b * b.sigmoid()
        reference = a * (a.square().mean(dim=-1, keepdim=True) + record["epsilon"]).rsqrt()
        reference = (reference * w) * gate
        rounded = reference.to(stock.dtype)
        record["stock_vs_fp64_rounded_differences"] = (stock != rounded).flatten(1).sum(1).tolist()
        record["stock_vs_fp64_max_abs"] = (stock.double() - reference).abs().flatten(1).amax(1).tolist()
        if shadows:
            shadow, = shadows
            record["shadow_vs_fp64_rounded_differences"] = (shadow != rounded).flatten(1).sum(1).tolist()
            record["shadow_vs_stock_differences"] = (shadow != stock).flatten(1).sum(1).tolist()
            record["shadow_vs_fp64_max_abs"] = (shadow.double() - reference).abs().flatten(1).amax(1).tolist()
            record["shadow_row_sha256"] = [
                hashlib.sha256(row.contiguous().view(torch.uint8).numpy()).hexdigest() for row in shadow
            ]
        record["weight_sha256"] = hashlib.sha256(weight.contiguous().view(-1).view(
            torch.uint8).numpy()).hexdigest()
        if record.get("layer") == 12:
            name = f"gdn12-norm-rank-{record['rank']}-step-{record['step']:03}.pt"
            with open(root / name, "xb", opener=_open_private_capture) as stream:
                torch.save({"x": x, "z": z, "stock": stock}, stream)

        prefix = "gdn12-norm" if record.get("layer") == 12 else "gdn-norm"
        with (root / f"{prefix}-rank-{record['rank']}-step-{record['step']:03}.json").open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False)
            f.write("\n")



_RESIDENT_PANEL = 0
_RESIDENT_DIRECTORY = None
_RESIDENT_LATE_EXITS = False
_RESIDENT_LAYER29 = False
_RESIDENT_EXIT30 = False

# Capture state is owned by the worker and may contain VRAM tensors. A panel
# transition releases references only after the prior drain copied its evidence.
# Configuration and per-panel byte limits stay in effect across transitions.
_PANEL_STATE = (
    "_COUNTER", "_STATE_COUNTER", "_PREFILL_COUNTER",
    "_PACKET_COUNTS", "_PACKET_RECORDS", "_PACKET_ARENA", "_PACKET_DRAINED",
    "_ACTIVE_PACKET", "_SUCCESSOR_PACKET", "_SUCCESSOR_QKVZ_FRAME", "_SUCCESSOR_QSA3_FRAMES", "_SUCCESSOR_QSA7_FRAMES", "_SUCCESSOR_GDN4_FRAMES", "_SUCCESSOR_GDN9_FRAMES", "_SUCCESSOR_GDN10_FRAMES", "_SUCCESSOR_GDN12_FRAMES", "_SUCCESSOR_GDN13_FRAMES", "_SUCCESSOR_GDN14_FRAMES", "_SUCCESSOR_QSA15_FRAMES", "_SUCCESSOR_SHARED_FRAMES", "_SUCCESSOR_HC_WEIGHT", "_STATE_ARENA", "_STATE_ENTRIES",
    "_DRAFT_FEATURE_ARENA", "_DRAFT_FEATURE_RECORDS",
    "_DRAFT_QUERY_BATCH", "_DRAFT_QUERY_ENTRIES", "_DRAFT_QUERY_BYTES",
    "_DRAFT_CONTEXT_ENTRIES", "_DRAFT_CONTEXT_BYTES",
    "_DRAFT_CACHE_ENTRIES", "_DRAFT_CACHE_BYTES",
    "_DRAFT_LAYER_FRAMES", "_DRAFT_LAYER_BYTES", "_DRAFT_SCALED_MM_LAYER",
    "_DRAFT_SCALED_MM", "_DRAFT_SCALED_MM_REPLAYS", "_DRAFT_SCALED_MM_REPLAY_BYTES",
    "_DRAFT_COEFFICIENT_REFERENCE", "_DRAFT_COEFFICIENT_SUBSTITUTIONS",
    "_TARGET_VERIFIER_FRAMES", "_TARGET_VERIFIER_BYTES",
    "_TARGET_LAYER_FRAMES", "_TARGET_LAYER_BYTES", "_GDN_NORM_ARENA",
    "_TARGET_PROJECTION_REFERENCES", "_PROJECTION_REFERENCE_BYTES",
    "_FAMILY_PROJECTION_ROWS", "_CHECKPOINT53_PROJECTION_ROWS", "_GDN_NORM_FRAMES", "_GDN_NORM_BENCHMARK_FRAMES",
    "_GDN_OPERANDS", "_LM_HEAD_WEIGHT",
)
_PANEL_INITIAL = {name: globals()[name].__class__ for name in _PANEL_STATE}


def _observer_directory():
    if os.getenv("RADIANCE_GROUPED_OBSERVER_RESIDENT") == "1":
        return _RESIDENT_DIRECTORY
    return os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")


def captures_layer29_boundary():
    return _RESIDENT_LAYER29


def captures_layer30_boundary():
    directory = _observer_directory()
    return _RESIDENT_EXIT30 and (Path(directory) / "target-resident-layer30-boundary").is_file()


def captures_layer31_boundary():
    directory = _observer_directory()
    return bool(directory and (Path(directory) / "target-layer31-boundary").is_file())


def captures_layer33_boundary():
    directory = _observer_directory()
    return bool(directory and (Path(directory) / "target-layer33-boundary").is_file())


def captures_layer1_boundary():
    directory = _observer_directory()
    return bool(directory and (Path(directory) / "target-gdn1-followup").is_file())


def captures_layer2_boundary():
    directory = _observer_directory()
    return bool(directory and (Path(directory) / "target-gdn2-followup").is_file())


def captures_layer39_boundary():
    directory = _observer_directory()
    return bool(directory and (Path(directory) / "target-layer39-boundary").is_file())


def captures_final_mixer_boundary():
    directory = _observer_directory()
    return bool(directory and (Path(directory) / "target-final-mixer-frontier").is_file())


def captures_decoder_exit(layer):
    directory = _observer_directory()
    if _SUCCESSOR_PACKET is not None:
        return bool(directory and 0 <= layer < _successor_exit_limit(Path(directory)))
    if directory and (Path(directory) / "target-decoder-followup").is_file():
        root = Path(directory)
        early = (root / "target-decoder-followup-early").is_file()
        tail = (root / "target-ple1-decoder-tail").is_file()
        early_stop = 3 if (root / "target-gdn2-followup").is_file() else 2
        if (root / "target-qsa3-followup").is_file():
            early_stop = 4
        if (root / "target-gdn5-followup").is_file():
            early_stop = 13 if (root / "target-gdn5-early-tail").is_file() else 6
        if (root / "target-gdn6-followup").is_file():
            early_stop = 7
        if (root / "target-qsa7-followup").is_file():
            early_stop = 13
        if (root / "target-gdn8-followup").is_file():
            early_stop = 11
        if layer == 14 and (root / "target-gdn14-operands").is_file():
            return True
        if layer == 13 and (root / "target-gdn13-operands").is_file():
            return True
        if layer in (11, 12) and (root / "target-gdn12-operands").is_file():
            return True
        if 11 <= layer < 40 and (root / "target-checkpoint53-late-exits").is_file():
            return True
        return 0 <= layer < (early_stop if early and not tail else 40)
    if directory and (Path(directory) / "target-decoder-tail-frontier").is_file():
        if captures_final_mixer_boundary():
            return False
        if captures_layer39_boundary():
            return layer in (38, 39)
        narrow = captures_layer33_boundary() and not (Path(directory) / "target-decoder-tail-after33").is_file()
        return 31 <= layer <= (33 if narrow else 39)
    if directory and (Path(directory) / "target-gdn30-exit-frontier").is_file():
        return layer == 30 or (layer == 31 and not captures_layer31_boundary())
    if _RESIDENT_LAYER29:
        return 28 <= layer <= (30 if _RESIDENT_EXIT30 else 29)
    if _RESIDENT_LATE_EXITS:
        return 28 <= layer <= 30
    return 26 <= layer <= 28


def _activate_resident_panel(graph_mode, rank):
    """Select the next sealed directory before eager execution of an ack request.

    The lease owner publishes the index atomically and sends a dedicated
    unmarked request only after verifying the endpoint has no queued/in-flight
    work. The owner waits for both rank acknowledgments before enabling capture.
    """
    global _RESIDENT_PANEL, _RESIDENT_DIRECTORY, _RESIDENT_LATE_EXITS, _RESIDENT_LAYER29
    global _RESIDENT_EXIT30
    control = Path(os.environ["RADIANCE_GROUPED_OBSERVER_DIR"])
    request = control / "resident-panel"
    if not request.is_file():
        if _RESIDENT_PANEL:
            raise ValueError("resident panel identity disappeared")
        return
    identity = request.read_text().strip()
    limit = os.getenv("RADIANCE_GROUPED_OBSERVER_PANEL_LIMIT", "4")
    if limit not in {"4", "8", "16"}:
        raise ValueError("invalid resident panel limit")
    if not identity.isascii() or not identity.isdecimal() or len(identity) > 2:
        raise ValueError("invalid resident panel identity")
    if identity != str(int(identity)) or not 1 <= int(identity) <= int(limit):
        raise ValueError("invalid resident panel identity")
    panel = int(identity)
    if panel == _RESIDENT_PANEL:
        return
    if graph_mode != "NONE" or rank not in (0, 1) or panel != _RESIDENT_PANEL + 1:
        raise ValueError("resident observer transition requires ordered eager TP2")
    if _RESIDENT_PANEL and (not _PACKET_DRAINED or not _PACKET_RECORDS
                            or (Path(_RESIDENT_DIRECTORY) / "packet-enabled").exists()):
        raise ValueError("previous resident panel did not drain cleanly")
    directory = control / f"panel-{panel}"
    if (directory.is_symlink() or not directory.is_dir()
            or any((directory / marker).exists() for marker in ("packet-enabled", "packet-drain"))):
        raise ValueError("resident panel requires a prepared inactive directory")
    if any(path.suffix == ".json" and not (
        path.name == f"resident-rank-{1 - rank}.json"
    ) for path in directory.iterdir()):
        raise ValueError("resident panel directory contains stale evidence")

    for name, initial in _PANEL_INITIAL.items():
        globals()[name] = None if initial is type(None) else initial()
    _RESIDENT_PANEL, _RESIDENT_DIRECTORY = panel, str(directory)
    _RESIDENT_LATE_EXITS = (directory / "target-resident-exits-28-30").is_file()
    _RESIDENT_LAYER29 = (directory / "target-resident-layer29-boundary").is_file()
    _RESIDENT_EXIT30 = (directory / "target-resident-exit30-after-gdn29").is_file()
    if _RESIDENT_EXIT30 and not (_RESIDENT_LAYER29 and (directory / "target-gdn29-qkvz-replay").is_file()):
        raise ValueError("layer-30 exit requires the pinned layer-29 replay")
    if all((directory / marker).is_file() for marker in (
        "target-gdn29-norm-preallocated", "target-gdn30-norm-preallocated",
    )):
        raise ValueError("preallocated GDN norm capture requires one selected layer")
    if (directory / "target-lm-head-operands").is_file() and (
        not (directory / "target-lm-head-frontier").is_file()
        or (directory / "target-lm-head-replay").is_file()
    ):
        raise ValueError("LM-head operands require the unmodified pre-gather frontier")
    if (directory / "target-hc1-followup-replay").is_file() and not (
        directory / "target-gdn1-output-replay"
    ).is_file():
        raise ValueError("layer-1 HyperConnection replay requires the matched GDN return")
    if (directory / "target-gdn1-output-replay").is_file() and not all(
        (directory / marker).is_file()
        for marker in ("target-gdn1-operations", "target-gdn1-followup",
                       "target-decoder-followup-early")
    ):
        raise ValueError("checkpoint-53 GDN replay requires matched input and state controls")
    if (directory / "target-decoder-followup-early").is_file() and not (
        directory / "target-decoder-followup"
    ).is_file():
        raise ValueError("early exit capture requires the matched decoder follow-up")
    if (directory / "target-decoder-followup").is_file() and not all(
        (directory / marker).is_file()
        for marker in ("target-verifier-followup", "target-lm-head-replay")
    ):
        raise ValueError("decoder follow-up requires the matched verifier and head controls")
    if (directory / "target-lm-head-replay").is_file() and not (
        directory / "target-lm-head-frontier"
    ).is_file():
        raise ValueError("LM-head replay requires the matched pre-gather frontier")
    if (directory / "target-lm-head-frontier").is_file() and not (
        directory / "target-final-mixer-frontier"
    ).is_file():
        raise ValueError("LM-head capture requires the matched final mixer panel")
    if (directory / "target-final-mixer-frontier").is_file() and not (
        directory / "target-hc39-replay"
    ).is_file():
        raise ValueError("final mixer capture requires the matched decoder replay")
    if (directory / "target-hc39-replay").is_file() and not (
        (directory / "target-hc39-frontier").is_file()
        and (directory / "target-layer39-boundary").is_file()
    ):
        raise ValueError("layer-39 HyperConnection replay requires the matched frontier")
    if (directory / "target-layer39-boundary").is_file() and not (
        directory / "target-late-projection-replay"
    ).is_file():
        raise ValueError("the layer-39 boundary requires the matched late projection replay")
    if (directory / "target-late-projection-replay").is_file() and not (
        directory / "target-decoder-tail-after33"
    ).is_file():
        raise ValueError("late projection replay requires the matched decoder tail")
    if (directory / "target-decoder-tail-after33").is_file() and not (
        (directory / "target-decoder-tail-frontier").is_file()
        and (directory / "target-gdn33-out-replay").is_file()
    ):
        raise ValueError("the downstream decoder tail requires the matched layer-33 replay")
    if (directory / "target-gdn33-qkvz-replay").is_file() and not (
        (directory / "target-gdn33-frontier").is_file()
        and (directory / "target-qsa31-out-replay").is_file()
    ):
        raise ValueError("layer-33 QKVZ replay requires the matched GDN and layer-31 controls")
    if (directory / "target-gdn33-out-replay").is_file() and not (
        directory / "target-gdn33-qkvz-replay"
    ).is_file():
        raise ValueError("layer-33 output replay requires the layer-33 QKVZ control")
    if (directory / "target-layer33-boundary").is_file() and not (
        directory / "target-decoder-tail-frontier"
    ).is_file():
        raise ValueError("the layer-33 boundary requires the decoder tail frontier")
    if (directory / "target-decoder-tail-frontier").is_file() and not (
        directory / "target-qsa31-out-replay"
    ).is_file():
        raise ValueError("the decoder tail requires the combined layer-31 replay")
    if (directory / "target-qsa31-qkv-replay").is_file() and not (
        (directory / "target-qsa31-frontier").is_file()
        and (directory / "target-gdn30-out-solo-replay").is_file()
    ):
        raise ValueError("layer-31 QKV replay requires the matched QSA and layer-30 controls")
    if (directory / "target-qsa31-out-replay").is_file() and not (
        directory / "target-qsa31-qkv-replay"
    ).is_file():
        raise ValueError("layer-31 output replay requires matching projection inputs on both ranks")
    if (directory / "target-qsa31-frontier").is_file() and not (
        directory / "target-layer31-boundary"
    ).is_file():
        raise ValueError("the QSA frontier requires the matched layer-31 boundary")
    if (directory / "target-layer31-boundary").is_file() and not (
        directory / "target-gdn30-exit-frontier"
    ).is_file():
        raise ValueError("the layer-31 boundary requires the corrected layer-30 exit frontier")
    if (directory / "target-gdn30-exit-frontier").is_file() and not (
        directory / "target-gdn30-post-attention-frontier"
    ).is_file():
        raise ValueError("the layer exit frontier requires the bounded post-attention replay")
    if (directory / "target-gdn30-post-attention-frontier").is_file() and not (
        directory / "target-gdn30-out-solo-replay"
    ).is_file():
        raise ValueError("the post-attention frontier requires the matched projection replay")
    if (directory / "target-gdn30-out-solo-replay").is_file() and (
        not (directory / "target-gdn30-local-frontier").is_file()
        or (directory / "target-gdn30-out-operands").is_file()
    ):
        raise ValueError("GDN output replay requires the bounded local frontier without raw capture")
    if (directory / "target-gdn30-out-operands").is_file() and not (
        directory / "target-gdn30-local-frontier"
    ).is_file():
        raise ValueError("GDN output operands require the matched rank-local frontier")
    if (directory / "target-gdn30-local-frontier").is_file() and not (
        directory / "target-gdn30-norm-budget-focal"
    ).is_file():
        raise ValueError("rank-local GDN frontier requires the bounded normalization panel")
    if (directory / "target-gdn30-norm-budget-focal").is_file() and not all(
        (directory / marker).is_file() for marker in (
            "target-gdn30-qkvz-replay", "target-gdn30-norm-frontier",
            "target-gdn30-norm-preallocated",
        )
    ):
        raise ValueError("focal GDN norm budget requires the pinned preallocated layer-30 replay")
    if (directory / "target-gdn30-qkvz-replay").is_file():
        if (not captures_layer30_boundary()
                or not (directory / "target-gdn30-projection-only").is_file()
                or (directory / "target-gdn30-direct-linear").is_file()):
            raise ValueError("layer-30 stock replay requires its exclusive matched QKV panel")
    with (directory / f"resident-rank-{rank}.json").open("x") as stream:
        json.dump({"panel": panel, "rank": rank, "graph_mode": graph_mode}, stream, sort_keys=True)
        stream.write("\n")
