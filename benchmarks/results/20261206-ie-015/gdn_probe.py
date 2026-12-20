"""Bounded, deferred layer-36 GDN observations for the sealed IE-015 witness."""
import hashlib
import json

from vllm.forward_context import get_forward_context


RETAIN_PROJECTIONS = False


def active(layer):
    if ".layers.36." in layer.prefix:
        return getattr(get_forward_context(), "ie015_capture", None)
    return None


def record(capture, stage, value, **metadata):
    arena, request, row, geometry = capture
    arena.record(request, "gdn:" + stage, value.detach().contiguous(),
                 row=row, geometry=geometry, **metadata)


def component(layer, stage, value):
    capture = active(layer)
    if capture is not None:
        record(capture, stage, value[capture[2]])


def entry(layer, metadata, conv, recurrent, mixed, a, b):
    capture = active(layer)
    if capture is None:
        return
    _, _, row, geometry = capture
    if geometry not in ([1, 1417], [4, 1417]) or row != sum(geometry) - 1 or metadata.num_prefills != 1:
        raise ValueError("unexpected layer-36 focal prefill layout")
    # The qualified geometry has its sole prefill last in both the full
    # batch and non-specular token sequence. The slot ID itself is allocator
    # local. Preserve only the contents and evidence of ownership.
    slot = metadata.prefill_state_indices
    if slot is None or slot.numel() != 1:
        raise ValueError("native metadata did not identify a sole prefill slot")
    record(capture, "native-prefill-offsets", metadata.prefill_query_start_loc)
    record(capture, "has-initial-state", metadata.prefill_has_initial_state)
    record(capture, "projected-qkv", mixed[row])
    record(capture, "projected-a", a[row])
    record(capture, "projected-b", b[row])
    conv_entry = conv.index_select(0, slot).squeeze(0)
    record(capture, "conv-entry", conv_entry)
    if RETAIN_PROJECTIONS:
        history_width = layer.conv1d.weight.size(2) - 1
        record(capture, "conv-history-columns", conv_entry[..., :history_width])
        retain(capture[0], {"qkv": mixed[-1417:], "a": a[-1417:], "b": b[-1417:]})
    record(capture, "recurrent-entry", recurrent.index_select(0, slot).squeeze(0))


def prepared(layer, q, k, v, g, beta, *, route, backend, checkpoints):
    capture = active(layer)
    if capture is None:
        return
    if any(t is None or t.ndim < 2 or not t.shape[1] for t in (q, k, v, g, beta)):
        raise ValueError("missing native prefill operands")
    tensors = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
    rows = 1417
    if any(t.shape[0] != 1 or t.shape[1] < rows for t in tensors.values()):
        raise ValueError("complete focal chunk missing from native preparation")
    for name, value in tensors.items():
        record(capture, "prepared-" + name, value[0, -1], route=route,
               backend=backend, checkpoints=checkpoints)
    # Borrow already-produced inputs to recurrence without making another
    # device copy. Keep the existing 2 MiB arena and cap these borrowed
    # inputs separately at 16 MiB total.
    if not RETAIN_PROJECTIONS:
        retain(capture[0], {name: value[0, -rows:] for name, value in tensors.items()})


def retain(arena, tensors):
    retained = {name: value.detach() for name, value in tensors.items()}
    if sum(value.numel() * value.element_size() for value in retained.values()) > 16 * 1024**2:
        raise ValueError("retained prepared operands exceed the aggregate cap")
    if getattr(arena, "ie015_prepared", None) is not None:
        raise ValueError("unexpected second prepared chunk")
    arena.ie015_prepared = retained


def drain_prepared(arena, path):
    import torch

    retained = getattr(arena, "ie015_prepared", None)
    if retained is None:
        return
    summary = {}
    for name, tensor in retained.items():
        host = tensor.cpu().contiguous()
        payload = host.view(torch.uint8).numpy().tobytes()
        row_bytes = len(payload) // host.shape[0]
        summary[name] = {"shape": list(host.shape), "dtype": str(host.dtype),
                         "sha256": hashlib.sha256(payload).hexdigest(),
                         "row_sha256": [hashlib.sha256(payload[start:start + row_bytes]).hexdigest()
                                        for start in range(0, len(payload), row_bytes)]}
    with path.open("x") as stream:
        json.dump(summary, stream, indent=2)
    del arena.ie015_prepared
