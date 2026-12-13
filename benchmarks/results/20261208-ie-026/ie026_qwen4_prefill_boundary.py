"""Capture exact row fingerprints at the existing Qwen4 boundary taps."""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path


POSITIONS = {
    2056: (2048, 2050, 2051, 2054, 2055),
    2164: (2048, 2050, 2051, 2055, 2064, 2163),
}
_LIMIT = 168  # Four layers, seven taps, six requests per rank.
_count = 0
_decode_count = 0
DECODE_POSITIONS = (2056, 2057, 2164, 2165)
MIXED_ROWS = (2164, 2168, 2292)
FOCAL_PROMPT_SPAN = 2164
_gdn_scope = None
_gdn_count = dict.fromkeys((0, 1, 2, 4), 0)
_gdn_operand_cases = dict.fromkeys((2, 4), 0)
_mix_count = 0
_layer1_mix_count = 0
HC_UP_SITES = {
    "attention": ("qsa-attention-mix-full-intervene-enabled", "hc-up"),
    "mlp": ("qsa-mlp-mix-full-intervene-enabled", "hc-up-mlp"),
    "layer1-attention": ("qsa-layer1-attention-mix-intervene-enabled", "hc-up-layer1"),
    "layer1-mlp": ("qsa-layer1-mlp-mix-intervene-enabled", "hc-up-layer1-mlp"),
    "layer2-attention": ("qsa-layer2-attention-combine-intervene-enabled", "hc-up-layer2-attention"),
    "layer2-mlp": ("qsa-layer2-mlp-combine-intervene-enabled", "hc-up-layer2-mlp"),
    "layer3-attention": ("qsa-layer3-attention-combine-intervene-enabled", "hc-up-layer3-attention"),
    "layer4-attention": ("qsa-layer4-attention-combine-intervene-enabled", "hc-up-layer4-attention"),
    "layer4-mlp": ("qsa-layer4-mlp-combine-intervene-enabled", "hc-up-layer4-mlp"),
    "layer3-mlp": ("qsa-layer3-mlp-combine-intervene-enabled", "hc-up-layer3-mlp"),
}
_mix_interventions = dict.fromkeys(HC_UP_SITES, 0)
_ple_count = 0
_ple_internal_count = 0
_mlp_mix_count = 0
_layer1_mlp_mix_count = 0
_moe_history_count = dict.fromkeys((0, 1, 2, 3, 4), 0)


def observe(layer, stage, value, positions, sequence_parallel):
    global _count, _gdn_scope
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not root:
        return
    root = Path(root)
    if positions.shape[-1] == 1 and (root / "qsa-decode-boundary-enabled").is_file():
        observe_decode(root, layer, stage, value, positions, sequence_parallel)
        return
    mixed = (root / "qsa-mixed-boundary-enabled").is_file()
    full = (root / "qsa-full-boundary-enabled").is_file()
    if layer not in range(40 if full or mixed else 4) or not (
        full or mixed or (root / "qsa-early-boundary-enabled").is_file()
    ):
        return
    rows = positions.shape[-1]
    if rows not in (MIXED_ROWS if mixed else POSITIONS):
        return

    import torch

    coordinates = POSITIONS[2164 if mixed else rows]
    if (sequence_parallel or torch.cuda.is_current_stream_capturing()
            or value.shape[0] != rows or positions.ndim not in (1, 2)
            or value[0].numel() * value.element_size() * len(coordinates) > 512 * 1024
            or _count >= (_LIMIT * 10 if full or mixed else _LIMIT)):
        raise ValueError("invalid or oversized Qwen4 prefill boundary witness")
    logical_index = torch.tensor(coordinates, device=value.device)
    index = logical_index
    if mixed:
        start = focal_prefill_start(positions, rows)
        index = index + start
    logical = positions.reshape(-1, rows).index_select(1, index)
    if not bool((logical == logical_index[None, :]).all().item()):
        raise ValueError("prefill boundary rows differ from expected logical positions")
    layer_gdn = layer in (1, 2, 4) and (root / f"qsa-layer{layer}-gdn-history-enabled").is_file()
    if mixed and (layer == 0 or layer_gdn):
        if stage == "attention-input":
            _gdn_scope = root, rows, coordinates, index, start, layer
        elif stage == "attention-output":
            _gdn_scope = None
    raw = value.index_select(0, index).detach().contiguous().view(torch.uint8).cpu().numpy()
    hashes = {str(pos): hashlib.sha256(row.tobytes()).hexdigest() for pos, row in zip(coordinates, raw, strict=True)}
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "stage": stage, "rows": rows, "rank": rank,
              "dtype": str(value.dtype), "row_shape": list(value.shape[1:]), "row_sha256": hashes}
    producers = (root / "qsa-layer0-producer-history-enabled").is_file()
    if (mixed and layer == 0
            and (producers or stage in ("entry", "attention-input"))
            and (root / "qsa-layer0-history-enabled").is_file()):
        record["history"] = history_fingerprints(value, start, mix_history_span(root))
    handoff = layer in (3, 4) and (root / "qsa-layer3-4-full-handoff-enabled").is_file()
    if mixed and (handoff or (layer_gdn and stage in ("attention-input", "attention-output"))):
        record["history"] = history_fingerprints(value, start, mix_history_span(root))
    if mixed and (root / "qsa-layer1-mlp-mix-enabled").is_file() and (
        (layer == 1 and stage in ("mlp-hc-residual", "mlp-hc-injection", "mlp-input", "mlp-output"))
        or (layer == 2 and stage in ("entry", "attention-input", "attention-output"))
    ):
        record["history"] = history_fingerprints(value, start, FOCAL_PROMPT_SPAN)
    if mixed:
        path = root / f"mixed-boundary-rank-{rank}.jsonl"
    elif full:
        path = root / f"full-boundary-rank-{rank}.jsonl"
    else:
        path = root / f"early-rank-{rank}-event-{_count:03}.json"
    with path.open("a" if full or mixed else "x") as out:
        json.dump(record, out, sort_keys=True)
        out.write("\n")
    _count += 1



def observe_grouped_heldout(layer, stage, value, positions, sequence_parallel):
    """Reuse the bounded history digest on scheduler-owned held-out rows."""
    location = os.getenv("RADIANCE_GROUPED_HELDOUT_BOUNDARIES")
    if not location or layer not in range(4):
        return

    import torch
    from vllm.radiance_certified_prefill import SCOPE

    state = SCOPE.get()
    if state is None or state["mode"] != "check":
        return
    focal = state["focal"]
    if (state["graph_mode"] != "NONE" or sequence_parallel
            or torch.cuda.is_current_stream_capturing()
            or value.shape[0] != state["rows"] or positions.shape[-1] != state["rows"]
            or focal.stop - focal.start != 128 or state["rows"] not in (128, 256)):
        raise ValueError("unexpected held-out decoder boundary geometry")
    rank = torch.distributed.get_rank()
    record = dict(request=state["request"], rank=rank, layer=layer, stage=stage,
                  rows=state["rows"], focal_start=focal.start, dtype=str(value.dtype),
                  row_shape=list(value.shape[1:]),
                  history=history_fingerprints(value, focal.start, 128))
    path = Path(location) / f"heldout-boundary-rank{rank}.jsonl"
    with path.open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)


_HELDOUT_HC = ContextVar("heldout_hc", default=None)


@contextmanager
def heldout_hc_scope(layer, positions, sequence_parallel):
    if layer != 0 or not os.getenv("RADIANCE_GROUPED_HELDOUT_BOUNDARIES"):
        yield
        return
    token = _HELDOUT_HC.set((layer, positions, sequence_parallel))
    try:
        yield
    finally:
        _HELDOUT_HC.reset(token)


def observe_heldout_hc(stage, value):
    scope = _HELDOUT_HC.get()
    if scope is not None:
        layer, positions, sequence_parallel = scope
        observe_grouped_heldout(layer, stage, value, positions, sequence_parallel)
        if stage == "hc-combine-norm":
            retain_grouped_hc_down("normalized", value)


def retain_grouped_hc_down(field, value, *, weight=None):
    """Retain private packed operands for the single held-out HC-down site."""
    location = os.getenv("RADIANCE_GROUPED_HELDOUT_HC_DOWN_CAPTURE")
    if not location or _HELDOUT_HC.get() is None:
        return

    import re
    import torch
    from vllm.radiance_certified_prefill import SCOPE

    state = SCOPE.get()
    if state is None or state["mode"] != "check":
        return
    rows = state["rows"]
    focal = state["focal"]
    width = {"normalized": 8192, "packed_output": 272}[field]
    owner = state["request"]
    rank = torch.distributed.get_rank()
    if (not re.fullmatch(r"cmpl-ie026-mhm-check-(?:100|2|5)-0(?:-[0-9a-f]{8})?", owner)
            or rank not in (0, 1) or state["graph_mode"] != "NONE"
            or rows not in (128, 256) or focal.stop - focal.start != 128
            or value.shape != (rows, width) or value.dtype != torch.bfloat16
            or torch.cuda.is_current_stream_capturing()):
        raise ValueError("unexpected held-out packed HC-down descriptor")
    if field == "packed_output" and (
            weight is None or weight.shape != (272, 8192)
            or weight.dtype != torch.bfloat16 or not weight.is_contiguous()):
        raise ValueError("unexpected held-out packed HC-down weight")
    path = Path(location) / f"rank{rank}-{owner}-{field}"
    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    receipt = dict(rank=rank, request=owner, rows=rows, offset=focal.start, shape=[rows, width],
                   sha256=hashlib.sha256(raw).hexdigest())
    if weight is not None:
        receipt["weight_sha256"] = mix_digest(weight)
    for suffix, blob in ((".raw", raw), (".json", json.dumps(receipt).encode())):
        with os.fdopen(os.open(path.with_suffix(suffix), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
            out.write(blob)


def apply_grouped_hc_down_reference(normalized, packed, weight):
    """Apply sealed exact words as a diagnostic to the marked focal slice."""
    directory = os.getenv("RADIANCE_GROUPED_HELDOUT_HC_DOWN_PLAN")
    if not directory or _HELDOUT_HC.get() is None:
        return

    import torch
    from vllm.radiance_certified_prefill import SCOPE

    state = SCOPE.get()
    if state is None:
        return
    root = Path(directory)
    rows, focal = state["rows"], state["focal"]
    rank = torch.distributed.get_rank()
    if (state["graph_mode"] != "NONE" or rows not in (128, 256)
            or focal.stop - focal.start != 128 or rank not in (0, 1)
            or normalized.shape != (rows, 8192) or packed.shape != (rows, 272)
            or weight.shape != (272, 8192) or not weight.is_contiguous()
            or any(x.dtype != torch.bfloat16 or x.device != packed.device for x in (normalized, packed, weight))
            or torch.cuda.is_current_stream_capturing()):
        raise ValueError("held-out HC-down substitution descriptor changed")
    with (root / "plan.json").open("rb") as stream:
        payload = stream.read(8193)
    if len(payload) > 8192 or hashlib.sha256(payload).hexdigest() != os.environ.get(
        "RADIANCE_GROUPED_HELDOUT_HC_DOWN_PLAN_SHA256"
    ):
        raise ValueError("held-out HC-down plan authentication failed")
    plan = json.loads(payload)
    cells = [cell for cell in plan["cells"]
             if (cell["rank"], cell["rows"], cell["offset"]) == (rank, rows, focal.start)]
    if len(cells) != 1:
        raise ValueError("expected one held-out HC-down cell")
    cell, = cells
    if (mix_digest(normalized) != cell["normalized"] or mix_digest(packed) != cell["packed_output"]
            or mix_digest(weight) != plan["weight_sha256"]):
        raise ValueError("held-out HC-down operands differ from frozen control")
    with (root / "low-rank.raw").open("rb") as stream:
        payload = stream.read(128 * 256 * 2 + 1)
    expected = plan["exact_low_rank_sha256"]
    if len(payload) != 128 * 256 * 2 or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("held-out exact low-rank reference authentication failed")
    peer = (mix_digest(packed[:focal.start]), mix_digest(packed[focal.stop:]),
            mix_digest(packed[focal, 256:]))
    output = packed[focal, :256]
    replacement = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(128, 256)
    output.copy_(replacement.to(packed.device))
    if (mix_digest(output) != expected or
            peer != (mix_digest(packed[:focal.start]), mix_digest(packed[focal.stop:]),
                     mix_digest(packed[focal, 256:]))):
        raise ValueError("reference substitution changed a peer or injection word")
    location = Path(os.environ["RADIANCE_GROUPED_HELDOUT_BOUNDARIES"])
    with (location / f"heldout-hc-down-substitution-rank{rank}.jsonl").open("a") as file:
        print(json.dumps(dict(request=state["request"], rows=rows, offset=focal.start,
                              reference_sha256=expected, other_words_exact=True)), file=file)

def gdn_tap(prefix, stage, value, *, weight=None):
    """Fingerprint GDN tensors sharing the authenticated focal packing."""
    if _gdn_scope is None:
        return
    root, rows, coordinates, index, start, layer = _gdn_scope
    if f".layers.{layer}." not in "." + prefix:
        return
    import torch

    if not (root / "qsa-mixed-gdn-enabled").is_file() or value.shape[0] != rows:
        return
    count = _gdn_count[layer]
    if value[0].numel() * value.element_size() * len(coordinates) > 512 * 1024 or count >= 72:
        raise ValueError("GDN focal stage exceeds its scratch or event bound")
    raw = value.index_select(0, index).detach().contiguous().view(torch.uint8).cpu().numpy()
    rank = torch.distributed.get_rank()
    report = {"rank": rank, "rows": rows, "stage": stage, "dtype": str(value.dtype),
              "row_shape": list(value.shape[1:]),
              "row_sha256": {str(pos): hashlib.sha256(row.tobytes()).hexdigest()
                             for pos, row in zip(coordinates, raw, strict=True)}}
    producers = (root / "qsa-layer0-producer-history-enabled").is_file()
    if (layer != 0 or producers or stage in ("input", "qkvz", "ba", "post-conv")) and (
        root / "qsa-gdn-history-enabled"
    ).is_file():
        report["history"] = history_fingerprints(value, start, mix_history_span(root))
    if layer in _gdn_operand_cases and (root / f"qsa-layer{layer}-gdn-qkvz-operands-enabled").is_file():
        if stage == "input":
            if _gdn_operand_cases[layer] >= 6 or value.shape != (rows, 2048):
                raise ValueError("unexpected GDN packed operand layout")
            report["operand"] = retain_packed_bf16(root, value, rank, _gdn_operand_cases[layer],
                                                   stage, prefix=f"layer{layer}-gdn")
            report["focal_start"] = start
            _gdn_operand_cases[layer] += 1
        if stage == "qkvz" and _gdn_operand_cases[layer] == 1:
            if (weight is None or weight.shape != (6144, 2048) or weight.dtype != torch.bfloat16
                    or value.shape != (rows, 6144)):
                raise ValueError("unexpected sealed GDN QKVZ descriptor")
            descriptor = {"rank": rank, "layer": layer, "stage": stage,
                          "shape": list(weight.shape), "stride": list(weight.stride()),
                          "dtype": str(weight.dtype), "sha256": mix_digest(weight)}
            key = root / f"layer{layer}-gdn-weight-qkvz-rank-{rank}.json"
            with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
                print(json.dumps(descriptor, sort_keys=True), file=out)
    label = "mixed-gdn" if layer == 0 else f"layer{layer}-mixed-gdn"
    with (root / f"{label}-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(report, sort_keys=True), file=out)
    _gdn_count[layer] += 1


def intervene_gdn_qkvz(prefix, operand, output, weight):
    """Replace one authenticated focal QKVZ span using installed certified arithmetic."""
    if _gdn_scope is None:
        return
    root, rows, _, _, start, layer = _gdn_scope
    if (layer not in (2, 4) or f".layers.{layer}." not in "." + prefix or rows == 2168
            or not (root / f"qsa-layer{layer}-gdn-qkvz-intervene-enabled").is_file()):
        return
    import torch
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    rank = torch.distributed.get_rank()
    path = root / f"layer{layer}-gdn-qkvz-plan-rank-{rank}.json"
    if path.is_symlink() or path.stat().st_size > 64 * 1024:
        raise ValueError("GDN QKVZ intervention receipt outside its bounds")
    receipt = json.loads(path.read_bytes())
    planned = {p["rows"]: p for p in receipt["geometries"]}
    if (receipt["rank"] != rank or set(planned) != {2164, 2292}
            or torch.cuda.is_current_stream_capturing()
            or operand.shape != (rows, 2048) or output.shape != (rows, 6144) or weight.shape != (6144, 2048)
            or any(t.dtype != torch.bfloat16 or t.device != operand.device for t in (operand, output, weight))):
        raise ValueError("GDN QKVZ intervention outside its descriptor")
    authorized = planned[rows]
    if (authorized["start"] != start or authorized["packed_input_sha256"] != mix_digest(operand)
            or receipt["weight_sha256"] != mix_digest(weight)
            or receipt["weight_stride"] != list(weight.stride())
            or authorized["stock_history"] != history_fingerprints(output, start, FOCAL_PROMPT_SPAN)):
        raise ValueError("GDN QKVZ intervention operands differ from sealed replay")

    focal = operand[start:start + FOCAL_PROMPT_SPAN].contiguous()
    sizes = {len(tile) for tile in focal.split(512)}
    descriptors = {size: Descriptor(CertifiedArithmetic.STAGED, 6144, 2048, fallback_capacity=size * 6144 // 8)
                   for size in sizes}
    workspace = sum(desc.workspace_bytes(size) for size, desc in descriptors.items())
    if workspace > 128 * 1024**2 or _gdn_count[layer] > 72:
        raise ValueError("GDN QKVZ intervention exceeds its scratch or event bound")
    weight = weight.contiguous()
    plans = {size: PreparedProjection(desc, weight, size) for size, desc in descriptors.items()}
    canonical = torch.empty_like(output[start:start + FOCAL_PROMPT_SPAN])
    for i in range(0, FOCAL_PROMPT_SPAN, 512):
        stop = min(i + 512, FOCAL_PROMPT_SPAN)
        result = plans[stop - i].run(focal[i:stop])
        if not torch.isfinite(result).all().item():
            raise ValueError("GDN QKVZ intervention certificate rejected a focal output")
        canonical[i:stop].copy_(result)
    expected = receipt["canonical_focal_sha256"]
    if mix_digest(canonical) != expected:
        raise ValueError("GDN QKVZ intervention differs from certified offline output")
    peer = mix_digest(output[:start]) if start else None
    output[start:start + FOCAL_PROMPT_SPAN].copy_(canonical)
    if (mix_digest(output[start:start + FOCAL_PROMPT_SPAN]) != expected
            or (start and mix_digest(output[:start]) != peer)):
        raise ValueError("GDN QKVZ intervention readback failed")
    with (root / f"layer{layer}-gdn-qkvz-intervention-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps({"rank": rank, "rows": rows, "start": start,
                          "canonical_focal_sha256": expected, "planned_workspace_bytes": workspace}), file=out)


# Older staged GDN source overlays import the original entry point.
intervene_layer2_qkvz = intervene_gdn_qkvz


def history_fingerprints(value, start, span):
    """Hash bounded, contiguous logical row spans without retaining operands."""
    import torch

    if (start < 0 or not 0 < span <= FOCAL_PROMPT_SPAN or start + span > value.shape[0]
            or value[0].numel() * value.element_size() * min(span, 64) > 4 * 1024**2):
        raise ValueError("prefill history exceeds its authenticated span or scratch bound")
    blocks = []
    for offset in range(0, span, 64):
        stop = min(offset + 64, span)
        raw = (value[start + offset:start + stop].detach()
               .contiguous().view(torch.uint8).cpu().numpy())
        blocks.append({"start": offset, "stop": stop,
                       "sha256": hashlib.sha256(raw.tobytes()).hexdigest()})
    return blocks


def focal_prefill_start(positions, rows):
    import torch

    text_positions = positions.reshape(-1, rows)
    ends = (text_positions[0] == 2163).nonzero().flatten().tolist()
    if len(ends) != 1 or ends[0] < 2163:
        raise ValueError("mixed trace lacks the unique focal endpoint")
    start = ends[0] - 2163
    expected = torch.arange(2164, device=positions.device)
    if not bool((text_positions[:, start:start + 2164] == expected).all().item()):
        raise ValueError("mixed trace lacks the complete focal prefill")
    return start


def mix_history_span(root):
    if (Path(root) / "qsa-full-focal-prompt-enabled").is_file():
        return FOCAL_PROMPT_SPAN
    return 2049


def observe_mix_history(stage, value, positions, *, layer=0):
    """Record internal attention-mix boundaries separately from outer taps."""
    if layer in (2, 3):
        observe_attention_family(stage, value, positions, layer=layer)
        return
    global _mix_count, _layer1_mix_count
    root = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    marker = {0: "qsa-attention-mix-history-enabled", 1: "qsa-layer1-attention-mix-enabled"}[layer]
    if not root or not (Path(root) / marker).is_file():
        return
    rows = positions.shape[-1]
    if rows not in MIXED_ROWS:
        return
    import torch

    if torch.cuda.is_current_stream_capturing() or value.shape[0] != rows:
        raise ValueError("attention-mix history requires unpadded eager rows")
    count = _mix_count if layer == 0 else _layer1_mix_count
    if count >= 24:
        raise ValueError("attention-mix witness exceeds its event bound")
    start = focal_prefill_start(positions, rows)
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "stage": stage, "rows": rows, "rank": rank,
              "dtype": str(value.dtype), "row_shape": list(value.shape[1:]),
              "history": history_fingerprints(value, start, mix_history_span(root))}
    replay_marker = ("qsa-attention-mix-replay-enabled" if layer == 0
                     else "qsa-layer1-attention-mix-replay-enabled")
    if stage in ("hc-silu", "hc-up") and (Path(root) / replay_marker).is_file():
        prefix = "mix" if layer == 0 else "layer1-mix"
        record["replay"] = retain_mix_replay(Path(root), stage, value, rows, start, rank,
                                             event=count, prefix=prefix)
    label = "attention-mix" if layer == 0 else "layer1-attention-mix"
    with (Path(root) / f"{label}-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)
    if layer == 0:
        _mix_count += 1
    else:
        _layer1_mix_count += 1


def observe_attention_family(stage, value, positions, *, layer, site="attention"):
    """Hash bounded attention or MLP combine stages without changing dispatch."""
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory or layer not in (2, 3, 4) or site not in ("attention", "mlp", "qsa") or value is None:
        return
    if site == "qsa" and layer != 3:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in MIXED_ROWS or not (root / f"qsa-{site}-family-enabled").is_file():
        return
    import torch

    if torch.cuda.is_current_stream_capturing() or value.shape[0] != rows:
        raise ValueError("attention family trace requires packed eager rows")
    rank = torch.distributed.get_rank()
    start = focal_prefill_start(positions, rows)
    record = {"layer": layer, "rank": rank, "rows": rows, "stage": stage, "dtype": str(value.dtype),
              "row_shape": list(value.shape[1:]), "history": history_fingerprints(value, start, FOCAL_PROMPT_SPAN)}
    path = root / f"{site}-family-layer{layer}-rank-{rank}.jsonl"
    if path.exists() and path.stat().st_size >= 512 * 1024:
        raise ValueError("attention family trace exceeds receipt bound")
    if (site in ("attention", "mlp") and layer in (2, 3, 4)
            and stage in ("combine-silu", "combine-up")
            and (root / f"qsa-layer{layer}-{site}-combine-replay-enabled").is_file()):
        with path.open() as history:
            count = sum(1 for _ in history)
        record["replay"] = retain_mix_replay(root, "hc-" + stage.removeprefix("combine-"),
                                             value, rows, start, rank, event=count,
                                             prefix=f"layer{layer}-{site}-combine")
    with path.open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)


def intervene_layer3_qkv(operand, output, weight, positions):
    """Replace only the sealed focal rows with the exact packed QKV result."""
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in (2164, 2292) or not (root / "qsa-layer3-packed-intervene-enabled").is_file():
        return

    import torch
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    rank = torch.distributed.get_rank()
    start = focal_prefill_start(positions, rows)
    plan_path = root / f"layer3-qkv-plan-rank{rank}-m{rows}.json"
    if plan_path.stat().st_size > 8192 or torch.cuda.is_current_stream_capturing():
        raise ValueError("invalid layer-three QKV plan or graph state")
    plan = json.loads(plan_path.read_text())
    if (rank not in (0, 1) or (plan["rank"], plan["rows"], plan["focal_start"]) != (rank, rows, start)
            or start != rows - 2164 or any(t.dtype != torch.bfloat16 for t in (operand, output, weight))
            or operand.shape != (rows, 2048) or output.shape != (rows, 4608)
            or weight.shape != (4608, 2048) or not weight.is_contiguous()
            or mix_digest(weight) != plan["weight_sha256"]
            or mix_digest(operand) != plan["operand_sha256"]
            or history_fingerprints(output, start, 2164) != plan["stock_history"]):
        raise ValueError("layer-three QKV inputs or stock result differ from the sealed witness")

    tile_rows = 128
    descriptor = Descriptor(CertifiedArithmetic.STAGED, 4608, 2048,
                            fallback_capacity=tile_rows * 4608 // 8)
    projection = PreparedProjection(descriptor, weight, tile_rows)
    padded = torch.nn.functional.pad(operand, (0, 0, 0, (-rows) % tile_rows))
    candidate = torch.empty_like(output)
    for row in range(0, rows, tile_rows):
        stop = min(row + tile_rows, rows)
        exact = projection.run(padded[row:row + tile_rows])
        candidate[row:stop].copy_(exact[:stop - row])
    focal = candidate[start:start + 2164]
    if mix_digest(focal) != plan["canonical_sha256"]:
        raise ValueError("live QKV differs from the independently checked packed output")

    peer_sha256 = mix_digest(output[:start]) if start else None
    output[start:start + 2164].copy_(focal)
    if (mix_digest(output[start:start + 2164]) != plan["canonical_sha256"]
            or (start and mix_digest(output[:start]) != peer_sha256)):
        raise ValueError("layer-three QKV focal or peer readback differs")
    with (root / f"layer3-qkv-intervention-rank{rank}.jsonl").open("a") as stream:
        print(json.dumps({"rank": rank, "rows": rows, "start": start,
                          "canonical_sha256": plan["canonical_sha256"], "peer_sha256": peer_sha256}),
              file=stream)


def retain_layer3_qsa_replay(operand, output, weight, positions):
    """Retain one private, bounded stock QKV witness per rank and geometry."""
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in (2164, 2292) or not (root / "qsa-layer3-packed-replay-enabled").is_file():
        return

    import torch

    rank = torch.distributed.get_rank()
    stem = f"layer3-qkv-rank{rank}-m{rows}"
    manifest = root / f"{stem}.json"
    if manifest.exists():
        return
    start = focal_prefill_start(positions, rows)
    if (rank not in (0, 1) or start != rows - 2164
            or torch.cuda.is_current_stream_capturing()
            or any(t.dtype != torch.bfloat16 for t in (operand, output, weight))
            or operand.shape != (rows, 2048) or output.shape != (rows, 4608)
            or weight.shape != (4608, 2048)):
        raise ValueError("invalid layer-three packed QKV descriptor")
    receipt = {"rank": rank, "rows": rows, "focal_start": start,
               "weight_sha256": mix_digest(weight), "weight_strides": list(weight.stride())}
    for name, tensor in (("operand", operand), ("output", output[start:start + 64])):
        data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        if len(data) > 10 * 1024**2:
            raise ValueError("layer-three QKV payload exceeds the capture bound")
        path = root / f"{stem}-{name}.raw"
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(data)
        receipt[name] = {"sha256": hashlib.sha256(data).hexdigest(), "shape": list(tensor.shape)}
    with os.fdopen(os.open(manifest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
        json.dump(receipt, stream)


def retain_mix_replay(root, stage, value, rows, start, rank, *, event, prefix="mix"):
    """Retain only the packed inputs and first two focal output blocks."""
    import torch

    width = 256 if stage == "hc-silu" else 8192
    if (value.dtype != torch.bfloat16 or tuple(value.shape) != (rows, width)
            or not value.is_contiguous()):
        raise ValueError("unsupported attention HC replay operand descriptor")
    selected = value if stage == "hc-silu" else value[start:start + 128]
    if selected.numel() * selected.element_size() > 2 * 1024**2:
        raise ValueError("attention HC replay exceeds the per-operand bound")
    data = selected.detach().view(torch.uint8).cpu().numpy().tobytes()
    basename = f"{prefix}-rank{rank}-event{event:02}-{stage}.raw"
    path = root / basename
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(data)
    return {"file": basename, "sha256": hashlib.sha256(data).hexdigest(),
            "focal_start": start, "shape": list(selected.shape)}

def intervene_attention_mix(lowrank, gate, positions):
    intervene_hc_up("attention", lowrank, gate, positions)


def intervene_hc_up(site, lowrank, gate, positions, *, weight=None):
    """Apply exact BF16 words only to a sealed diagnostic witness."""
    if site not in _mix_interventions:
        raise ValueError("unknown HC-up intervention site")
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    marker, prefix = HC_UP_SITES[site]
    full = (root / marker).is_file()
    if site != "attention" and not full:
        return
    rows = positions.shape[-1]
    if full:
        if rows not in MIXED_ROWS:
            return
    elif rows != 2292 or not (root / "qsa-attention-mix-intervene-enabled").is_file():
        return
    import torch

    start = focal_prefill_start(positions, rows)
    rank = torch.distributed.get_rank()
    limit = 6 if full else 2
    if (_mix_interventions[site] >= limit or torch.cuda.is_current_stream_capturing()
            or lowrank.shape != (rows, 256) or gate.shape != (rows, 8192)
            or lowrank.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16):
        raise ValueError("invalid HC-up intervention descriptor or event count")
    plan_path = root / f"{prefix}-plan-rank-{rank}.json"
    if plan_path.stat().st_size > (128 if full else 16) * 1024:
        raise ValueError("oversized HC-up intervention plan")
    receipt = json.loads(plan_path.read_text())
    if full:
        plans = [item for item in receipt["full_intervention_plan"] if item["rows"] == rows]
        if (not plans and rows == 2168
                and (root / "qsa-layer1-ple-bridge-enabled").is_file()
                and {item["rows"] for item in receipt["full_intervention_plan"]} == {2164, 2292}):
            with (root / f"{prefix}-unplanned-rank-{rank}.jsonl").open("a") as out:
                print(json.dumps({"rank": rank, "rows": rows, "start": start,
                                  "status": "stock-unplanned"}), file=out)
            return
        plan, = plans
    else:
        plan, = receipt["intervention_plan"]
    if site != "attention" and (
        weight is None or weight.shape != (8192, 256) or weight.dtype != torch.bfloat16
        or mix_digest(weight) != receipt["weight_sha256"]
    ):
        raise ValueError("HC-up intervention weight differs from the sealed checkpoint")
    if receipt["rank"] != rank or (plan["rows"], plan["start"]) != (rows, start):
        raise ValueError("HC-up intervention ownership mismatch")
    span = mix_history_span(root) if full else 128
    if full and plan["span"] != span:
        raise ValueError("invalid HC-up intervention span")
    actual_digest = apply_sealed_projection(lowrank, gate, plan, start, span, full=full)
    _mix_interventions[site] += 1
    with (root / f"{prefix}-intervention-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps({"rank": rank, "rows": rows, "start": start,
                          "updated_words": len(plan["updates"]), "stock_gate_sha256": plan["gate_sha256"],
                          "canonical_gate_sha256": actual_digest}),
              file=out)

def apply_sealed_projection(operand, output, plan, start, span, *, full, max_updates=2048,
                            allow_noop=False):
    """Verify attested operands, replace exact words, and read them back."""
    import torch

    focal = output[start:start + span]
    for value, key in ((operand, "input_sha256"), (focal, "gate_sha256")):
        if mix_digest(value) != plan[key]:
            raise ValueError(f"projection intervention witness mismatch: {key}")
    updates = plan["updates"]
    if full and allow_noop and not updates:
        digest = mix_digest(focal)
        if digest != plan["expected_gate_sha256"]:
            raise ValueError("sealed projection no-op differs from the canonical digest")
        return digest
    valid_count = 0 < len(updates) <= max_updates if full else len(updates) == 23
    if not valid_count or len({(row, col) for row, col, _, _ in updates}) != len(updates):
        raise ValueError("unexpected projection intervention extent")
    for row, col, before, after in updates:
        if not (0 <= row < span and 0 <= col < output.shape[1] and 0 <= before <= 65535
                and 0 <= after <= 65535 and before != after):
            raise ValueError("invalid projection intervention word")
    row_ids, col_ids, before, after = zip(*updates, strict=True)
    index = (torch.tensor(row_ids, device=output.device), torch.tensor(col_ids, device=output.device))
    word_view = focal.view(torch.int16)
    actual = word_view[index].cpu().tolist()
    if [word & 65535 for word in actual] != list(before):
        raise ValueError("projection intervention site differs from frozen stock")
    signed = [word if word < 32768 else word - 65536 for word in after]
    word_view[index] = torch.tensor(signed, dtype=torch.int16, device=output.device)
    if word_view[index].cpu().tolist() != signed:
        raise ValueError("projection intervention failed word readback")
    actual_digest = mix_digest(focal) if full else None
    if full and actual_digest != plan["expected_gate_sha256"]:
        raise ValueError("projection intervention digest differs from exact plan")
    return actual_digest


MOE_PROJECTION_SHAPES = {"router": (256, 2048), "shared-down_proj": (2048, 256),
                         "shared-gate": (1, 2048)}


def intervene_moe_projection(root, stage, module, operand, output, rank, rows, start, *, layer=0):
    import torch

    prefix = "moe-projection" if layer == 0 else f"layer{layer}-moe-projection"
    path = root / f"{prefix}-plan-rank-{rank}.json"
    if path.stat().st_size > 128 * 1024:
        raise ValueError("oversized MoE projection plan")
    receipt = json.loads(path.read_bytes())
    allowed = set(MOE_PROJECTION_SHAPES) - ({"shared-gate"} if layer not in (0, 3) else set())
    if {item["site"] for item in receipt["sites"]} != allowed or stage not in allowed:
        raise ValueError("MoE projection plan has unexpected sites")
    site, = (item for item in receipt["sites"] if item["site"] == stage)
    plans = site["full_intervention_plan"]
    selected = [plan for plan in plans if plan["rows"] == rows]
    if receipt["rank"] != rank or {plan["rows"] for plan in plans} != {2164, 2292}:
        raise ValueError("invalid MoE projection plan scope")
    if rows == 2168 and not selected:
        return
    plan, = selected
    n, k = MOE_PROJECTION_SHAPES[stage]
    weight = module.weight
    if (weight.shape != (n, k) or operand.shape != (rows, k) or output.shape != (rows, n)
            or any(value.dtype != torch.bfloat16 for value in (weight, operand, output))
            or mix_digest(weight) != site["weight_sha256"]
            or plan["start"] != start or plan["span"] != FOCAL_PROMPT_SPAN):
        raise ValueError("MoE projection descriptor or weight differs from the sealed plan")
    actual = apply_sealed_projection(operand, output, plan, start, FOCAL_PROMPT_SPAN, full=True,
                                     allow_noop=(layer == 3 and stage == "shared-gate"))
    with (root / f"{prefix}-intervention-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps({"rank": rank, "rows": rows, "start": start, "stage": stage,
                          "updated_words": len(plan["updates"]), "weight_sha256": site["weight_sha256"],
                          "stock_output_sha256": plan["gate_sha256"], "canonical_output_sha256": actual}),
              file=out)


def mix_digest(value):
    """Hash CPU transfers in at most 64-row chunks."""
    import torch

    digest = hashlib.sha256()
    for offset in range(0, value.shape[0], 64):
        raw = value[offset:offset + 64].detach().contiguous().view(torch.uint8).cpu().numpy()
        digest.update(raw.tobytes())
    return digest.hexdigest()


def observe_ple_bridge(stage, value, positions, sequence_parallel):
    """Fingerprint the residual, PLE, and attention bridge after layer zero."""
    global _ple_count
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in MIXED_ROWS or not (root / "qsa-layer1-ple-bridge-enabled").is_file():
        return
    import torch

    if (sequence_parallel or torch.cuda.is_current_stream_capturing() or value is None
            or value.shape[0] != rows or _ple_count >= 42):
        raise ValueError("invalid layer-one PLE bridge witness")
    start = focal_prefill_start(positions, rows)
    rank = torch.distributed.get_rank()
    record = {"rank": rank, "rows": rows, "stage": stage, "dtype": str(value.dtype),
              "row_shape": list(value.shape[1:]),
              "history": history_fingerprints(value, start, FOCAL_PROMPT_SPAN)}
    with (root / f"layer1-ple-bridge-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)
    _ple_count += 1


def observe_mlp_mix_history(stage, value, positions, *, layer=0, site="attention"):
    if layer in (2, 3, 4):
        observe_attention_family("combine-" + stage, value, positions, layer=layer, site=site)
        return
    """Fingerprint layer-zero's MLP combine-and-mix without rerouting."""
    global _mlp_mix_count, _layer1_mlp_mix_count
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in MIXED_ROWS or not (root / f"qsa-layer{layer}-mlp-mix-enabled").is_file():
        return
    import torch

    count = _mlp_mix_count if layer == 0 else _layer1_mlp_mix_count
    if torch.cuda.is_current_stream_capturing() or value.shape[0] != rows or count >= 36:
        raise ValueError("invalid layer-zero MLP mix witness")
    start = focal_prefill_start(positions, rows)
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "rank": rank, "rows": rows, "stage": stage, "dtype": str(value.dtype),
              "row_shape": list(value.shape[1:]),
              "history": history_fingerprints(value, start, FOCAL_PROMPT_SPAN)}
    if stage in ("silu", "up") and (root / f"qsa-layer{layer}-mlp-mix-replay-enabled").is_file():
        record["replay"] = retain_mix_replay(root, f"hc-{stage}", value, rows, start, rank,
                                             event=count, prefix="mlp-mix" if layer == 0 else "layer1-mlp-mix")
    with (root / f"layer{layer}-mlp-mix-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)
    if layer == 0:
        _mlp_mix_count += 1
    else:
        _layer1_mlp_mix_count += 1


def observe_decode(root, layer, stage, value, positions, sequence_parallel):
    """Hash the exact M1 decode row at the first two post-prefill positions."""
    global _decode_count
    import torch

    if layer not in range(40) or torch.cuda.is_current_stream_capturing():
        return
    coordinates = positions.reshape(-1).tolist()
    position = coordinates[0]
    if position not in DECODE_POSITIONS:
        return
    if (sequence_parallel or value.shape[0] != 1 or any(pos != position for pos in coordinates)
            or value.numel() * value.element_size() > 512 * 1024 or _decode_count >= 3360):
        raise ValueError("invalid M1 decode boundary witness")
    raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    rank = torch.distributed.get_rank()
    record = {"layer": layer, "stage": stage, "position": position, "rank": rank,
              "dtype": str(value.dtype), "row_shape": list(value.shape[1:]),
              "sha256": hashlib.sha256(raw).hexdigest()}
    with (root / f"decode-boundary-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)
    _decode_count += 1


def moe_history_trace(block, positions, *, layer=0, heldout=False):
    """Observe native router and shared-expert modules when they execute."""
    from contextlib import contextmanager

    @contextmanager
    def trace():
        state = None
        if heldout:
            directory = os.getenv("RADIANCE_GROUPED_HELDOUT_MOE")
            if directory and layer == 0:
                from vllm.radiance_certified_prefill import SCOPE

                state = SCOPE.get()
            shared_plan = os.getenv("RADIANCE_GROUPED_HELDOUT_SHARED_PLAN")
            enabled = state is not None and (state["mode"] == "check" or shared_plan)
        else:
            shared_plan = None
            directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
            enabled = directory and positions is not None and layer in _moe_history_count
            enabled = enabled and positions.shape[-1] in MIXED_ROWS and (
                Path(directory) / f"qsa-layer{layer}-moe-history-enabled"
            ).is_file()
        if not enabled:
            yield lambda stage, value: None
            return
        root = Path(directory)
        rows = positions.shape[-1]
        import torch

        if block.is_sequence_parallel or torch.cuda.is_current_stream_capturing():
            raise ValueError("native MoE trace requires unsharded eager execution")
        if _moe_history_count[layer] >= (9 if shared_plan else 6):
            raise ValueError("native MoE witness exceeds its event bound")
        case = _moe_history_count[layer]
        _moe_history_count[layer] += 1
        capture = not heldout and (root / f"qsa-layer{layer}-moe-operands-enabled").is_file()
        intervene = not heldout and (root / f"qsa-layer{layer}-moe-projection-intervene-enabled").is_file()
        if layer == 4 and (intervene or torch.distributed.get_world_size() != 2
                           or torch.distributed.get_rank() not in (0, 1)):
            raise ValueError("layer-four MoE trace requires passive TP2")
        if capture and intervene:
            raise ValueError("MoE operand capture and substitution require separate runs")
        span = FOCAL_PROMPT_SPAN
        if heldout:
            focal = state["focal"]
            if state["graph_mode"] != "NONE" or rows != state["rows"] or focal.stop - focal.start != 128:
                raise ValueError("invalid held-out MoE geometry")
            start, span = focal.start, 128
        else:
            start = focal_prefill_start(positions, rows)
        rank = torch.distributed.get_rank()
        path = root / f"layer{layer}-moe-rank-{rank}.jsonl"
        seen = set()

        def tap(stage, value, *, operand=False, extra=None):
            if shared_plan and state["mode"] != "check":
                return
            if stage in seen or len(seen) >= 14 or value.shape[0] != rows:
                raise ValueError("invalid MoE trace event or row geometry")
            seen.add(stage)
            record = {"rank": rank, "rows": rows, "stage": stage, "dtype": str(value.dtype),
                      "row_shape": list(value.shape[1:]),
                      "history": history_fingerprints(value, start, span)}
            if heldout:
                record.update(request=state["request"], focal_start=start)
            if operand:
                record["operand"] = retain_packed_bf16(root, value, rank, case, stage,
                                                       prefix="moe" if layer == 0 else f"layer{layer}-moe")
                record["focal_start"] = start
            elif capture and stage == "shared-gate-input":
                record["packed_sha256"] = mix_digest(value)
            if extra is not None:
                record.update(extra)
            with path.open("a") as out:
                print(json.dumps(record, sort_keys=True), file=out)

        def hook(stage):
            def observe(module, args, kwargs, output):
                linear = output[0] if isinstance(output, tuple) else output
                substitute = intervene and stage in MOE_PROJECTION_SHAPES and not (
                    layer not in (0, 3) and stage == "shared-gate")
                if (capture and stage in MOE_PROJECTION_SHAPES) or substitute:
                    inputs = args[:1] or tuple(value for value in kwargs.values() if torch.is_tensor(value))
                    operand, = inputs
                if capture and stage in MOE_PROJECTION_SHAPES:
                    weight = module.weight
                    if layer == 4:
                        shape = MOE_PROJECTION_SHAPES[stage]
                        if (tuple(weight.shape) != shape or tuple(weight.stride()) != (shape[1], 1)
                                or weight.dtype != torch.bfloat16 or operand.dtype != torch.bfloat16
                                or tuple(operand.shape) != (rows, shape[1]) or not operand.is_contiguous()
                                or tuple(linear.shape) != (rows, shape[0]) or linear.dtype != torch.bfloat16):
                            raise ValueError("layer-four MoE projection layout mismatch")
                    tap(stage + "-input", operand, operand=stage != "shared-gate")
                    if case == 0:
                        key = root / f"layer{layer}-moe-weight-{stage}-rank-{rank}.json"
                        with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
                            print(json.dumps({"rank": rank, "stage": stage, "dtype": str(weight.dtype),
                                              "shape": list(weight.shape), "stride": list(weight.stride()),
                                              "sha256": mix_digest(weight)}, sort_keys=True), file=out)
                extra = None
                if (heldout and stage == "shared-gate_up_proj"
                        and os.getenv("RADIANCE_GROUPED_HELDOUT_SHARED_CAPTURE") == "1"):
                    operands = args[:1] or tuple(value for value in kwargs.values() if torch.is_tensor(value))
                    operand, = operands
                    weight = module.weight
                    if (operand.shape != (rows, 2048) or linear.shape != (rows, 512)
                            or weight.shape != (512, 2048) or weight.dtype != torch.bfloat16
                            or not weight.is_contiguous()):
                        raise ValueError("held-out shared gate/up descriptor differs")
                    extra = dict(
                        operand=retain_packed_bf16(root, operand, rank, case, "input", prefix="heldout-shared"),
                        projection=retain_packed_bf16(root, linear, rank, case, "output", prefix="heldout-shared"),
                        weight_sha256=mix_digest(weight),
                    )
                tap(stage, linear, extra=extra)
                if shared_plan and stage == "shared-gate_up_proj":
                    inputs = args[:1] or tuple(value for value in kwargs.values() if torch.is_tensor(value))
                    operand, = inputs
                    apply_grouped_shared_reference(Path(shared_plan), root, state, rank,
                                                   operand, linear, module.weight)
                if substitute:
                    intervene_moe_projection(root, stage, module, operand, linear, rank, rows, start, layer=layer)
            return observe

        handles = [block.gate.register_forward_hook(hook("router"), with_kwargs=True)]
        try:
            if block.shared_expert is not None:
                for attr in ("gate_up_proj", "down_proj"):
                    module = getattr(block.shared_expert, attr)
                    handles.append(module.register_forward_hook(hook("shared-" + attr), with_kwargs=True))
                handles.append(block.shared_expert.register_forward_hook(hook("shared-output"), with_kwargs=True))
                handles.append(block.shared_expert_gate.register_forward_hook(hook("shared-gate"), with_kwargs=True))
            yield tap
        finally:
            for handle in handles:
                handle.remove()

    return trace()




def apply_grouped_shared_reference(plan_root, receipt_root, state, rank, operand, projection, weight):
    """Substitute independently certified TP-local shared gate/up output words."""
    import torch

    rows, focal = state["rows"], state["focal"]
    if (rank not in (0, 1) or state["graph_mode"] != "NONE" or rows not in (128, 256)
            or focal.stop - focal.start != 128 or operand.shape != (rows, 2048)
            or projection.shape != (rows, 512) or weight.shape != (512, 2048)
            or not weight.is_contiguous() or torch.cuda.is_current_stream_capturing()
            or any(x.dtype != torch.bfloat16 or x.device != projection.device for x in (operand, projection, weight))):
        raise ValueError("held-out shared candidate descriptor changed")
    with (plan_root / f"rank{rank}.json").open("rb") as file:
        blob = file.read(4097)
    if (len(blob) > 4096 or hashlib.sha256(blob).hexdigest()
            != os.environ.get(f"RADIANCE_GROUPED_HELDOUT_SHARED_SHA256_{rank}")):
        raise ValueError("held-out shared candidate plan authentication failed")
    plan = json.loads(blob)
    cells = [x for x in plan["cells"] if (x["rows"], x["offset"]) == (rows, focal.start)]
    if plan["rank"] != rank or len(cells) != 1:
        raise ValueError("held-out shared candidate identity changed")
    cell, = cells
    if (mix_digest(operand) != cell["operand"] or mix_digest(projection) != cell["projection"]
            or mix_digest(weight) != plan["weight_sha256"]):
        raise ValueError("held-out shared candidate operands changed")
    with (plan_root / f"rank{rank}.raw").open("rb") as file:
        blob = file.read(128 * 512 * 2 + 1)
    if len(blob) != 128 * 512 * 2 or hashlib.sha256(blob).hexdigest() != plan["exact_sha256"]:
        raise ValueError("held-out shared candidate reference changed")
    copy_heldout_exact_projection(projection, focal, blob, plan["exact_sha256"])
    path = receipt_root / f"heldout-shared-substitution-rank{rank}.jsonl"
    with path.open("a") as out:
        print(json.dumps(dict(request=state["request"], rows=rows, offset=focal.start,
                              reference_sha256=plan["exact_sha256"], peer_exact=True)), file=out)


def copy_heldout_exact_projection(projection, focal, payload, expected):
    """Replace the marked rows and verify the untouched packed peers."""
    import torch

    before = mix_digest(projection[:focal.start]), mix_digest(projection[focal.stop:])
    exact = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(
        focal.stop - focal.start, projection.shape[1]
    )
    projection[focal].copy_(exact.to(projection.device))
    after = mix_digest(projection[:focal.start]), mix_digest(projection[focal.stop:])
    if after != before or mix_digest(projection[focal]) != expected:
        raise ValueError("held-out exact candidate or packed peer words changed")

def retain_packed_bf16(root, value, rank, case, stage, *, prefix="moe"):
    """Write bounded BF16 packed operands in small transfers to private scratch."""
    import torch

    if value.ndim != 2 or value.dtype != torch.bfloat16 or value.numel() * 2 > 10 * 1024**2:
        raise ValueError("unsupported packed MoE operand")
    name = f"{prefix}-rank{rank}-case{case}-{stage}.raw"
    digest = hashlib.sha256()
    with os.fdopen(os.open(root / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        for start in range(0, value.shape[0], 64):
            raw = value[start:start + 64].detach().contiguous().view(torch.uint8).cpu().numpy()
            digest.update(raw.tobytes())
            out.write(raw)
    return {"file": name, "sha256": digest.hexdigest(), "shape": list(value.shape)}


def observe_ple_operation(stage, value, positions, sequence_parallel, *, weight=None):
    """Distinguish Engram lookup, PLE projection, gate and convolution drift."""
    global _ple_internal_count
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in MIXED_ROWS or not (root / "qsa-layer1-ple-internal-enabled").is_file():
        return
    import torch

    if (sequence_parallel or torch.cuda.is_current_stream_capturing()
            or value.shape[0] != rows or _ple_internal_count >= 42):
        raise ValueError("invalid PLE internal witness")
    start = focal_prefill_start(positions, rows)
    rank = torch.distributed.get_rank()
    record = {"rank": rank, "rows": rows, "stage": stage, "dtype": str(value.dtype),
              "row_shape": list(value.shape[1:]),
              "history": history_fingerprints(value, start, FOCAL_PROMPT_SPAN)}
    if (root / "qsa-layer1-ple-operands-enabled").is_file():
        if stage == "dequantized":
            record["operand"] = retain_packed_bf16(root, value, rank, _ple_internal_count // 7,
                                                    "kv-input", prefix="ple")
            record["focal_start"] = start
        if stage == "kv-projection" and _ple_internal_count < 7:
            if weight is None or weight.dtype != torch.bfloat16 or weight.shape != (10240, 2048):
                raise ValueError("unexpected loaded PLE projection descriptor")
            key = root / f"ple-kv-weight-rank-{rank}.json"
            with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
                print(json.dumps({"rank": rank, "shape": list(weight.shape), "dtype": str(weight.dtype),
                                  "stride": list(weight.stride()), "sha256": mix_digest(weight)}),
                      file=out)
    with (root / f"layer1-ple-internal-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps(record, sort_keys=True), file=out)
    _ple_internal_count += 1



def retain_heldout_ple_projection(operand, projection, weight):
    """Seal packed PLE KV operands privately for the fixed held-out witness."""
    directory = os.getenv("RADIANCE_GROUPED_HELDOUT_PLE_CAPTURE")
    if not directory:
        return

    import re
    import torch
    from vllm.radiance_certified_prefill import SCOPE

    state = SCOPE.get()
    if state is None or state["mode"] != "check":
        return
    owner, rows, focal = state["request"], state["rows"], state["focal"]
    parsed = re.fullmatch(r"cmpl-ie026-mhm-check-(100|2|5)-0(?:-[0-9a-f]{8})?", owner)
    rank = torch.distributed.get_rank()
    if (parsed is None or rank not in (0, 1) or state["graph_mode"] != "NONE"
            or rows not in (128, 256) or focal.stop - focal.start != 128
            or operand.shape != (rows, 2048) or projection.shape != (rows, 10240)
            or weight.shape != (10240, 2048) or not weight.is_contiguous()
            or any(x.dtype != torch.bfloat16 for x in (operand, projection, weight))
            or torch.cuda.is_current_stream_capturing()):
        raise ValueError("held-out PLE KV projection descriptor changed")
    root = Path(directory)
    case = {"100": 0, "2": 1, "5": 2}[parsed[1]]
    record = dict(request=owner, rows=rows, focal_start=focal.start, rank=rank,
                  operand=retain_packed_bf16(root, operand, rank, case, "input", prefix="heldout-ple"),
                  projection=retain_packed_bf16(root, projection, rank, case, "output", prefix="heldout-ple"),
                  weight_sha256=mix_digest(weight))
    path = root / f"heldout-ple-rank{rank}-case{case}.json"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
        json.dump(record, out)


def apply_heldout_ple_reference(operand, projection, weight):
    """Test the sealed PLE reference only on the authorized eager focal rows."""
    directory = os.getenv("RADIANCE_GROUPED_HELDOUT_PLE_PLAN")
    if not directory:
        return

    import torch
    from vllm.radiance_certified_prefill import SCOPE

    state = SCOPE.get()
    if state is None:
        return
    rows, focal = state["rows"], state["focal"]
    rank = torch.distributed.get_rank()
    if (rank not in (0, 1) or state["graph_mode"] != "NONE" or rows not in (128, 256)
            or focal.stop - focal.start != 128 or operand.shape != (rows, 2048)
            or projection.shape != (rows, 10240) or weight.shape != (10240, 2048)
            or not weight.is_contiguous() or torch.cuda.is_current_stream_capturing()
            or any(x.dtype != torch.bfloat16 or x.device != projection.device for x in (operand, projection, weight))):
        raise ValueError("held-out PLE reference descriptor changed")
    root = Path(directory)
    with (root / "plan.json").open("rb") as file:
        payload = file.read(8193)
    if len(payload) > 8192 or hashlib.sha256(payload).hexdigest() != os.environ.get(
        "RADIANCE_GROUPED_HELDOUT_PLE_PLAN_SHA256"
    ):
        raise ValueError("held-out PLE reference plan authentication failed")
    plan = json.loads(payload)
    cells = [x for x in plan["cells"]
             if (x["rank"], x["rows"], x["offset"]) == (rank, rows, focal.start)]
    if len(cells) != 1:
        raise ValueError("unrecognized held-out PLE reference cell")
    cell, = cells
    if (mix_digest(operand) != cell["operand"] or mix_digest(projection) != cell["projection"]
            or mix_digest(weight) != plan["weight_sha256"]):
        raise ValueError("held-out PLE reference operands differ from the sealed control")
    size = 128 * 10240 * 2
    with (root / "kv.raw").open("rb") as file:
        payload = file.read(size + 1)
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != plan["exact_sha256"]:
        raise ValueError("held-out PLE reference payload changed")
    copy_heldout_exact_projection(projection, focal, payload, plan["exact_sha256"])
    receipt = Path(os.environ["RADIANCE_GROUPED_HELDOUT_BOUNDARIES"]) / f"heldout-ple-reference-rank{rank}.jsonl"
    with receipt.open("a") as out:
        print(json.dumps(dict(request=state["request"], rows=rows, offset=focal.start,
                              reference_sha256=plan["exact_sha256"], peer_exact=True)), file=out)

def intervene_ple_projection(operand, output, weight, positions):
    """Apply the independently rounded PLE plan to its sealed focal prompt."""
    directory = os.getenv("RADIANCE_GROUPED_OBSERVER_DIR")
    if not directory:
        return
    root = Path(directory)
    rows = positions.shape[-1]
    if rows not in (2164, 2292) or not (root / "qsa-layer1-ple-kv-intervene-enabled").is_file():
        return
    import torch

    rank = torch.distributed.get_rank()
    start = focal_prefill_start(positions, rows)
    path = root / f"ple-kv-plan-rank-{rank}.json"
    if path.stat().st_size > 256 * 1024:
        raise ValueError("oversized PLE projection plan")
    receipt = json.loads(path.read_bytes())
    plans = receipt["full_intervention_plan"]
    plan, = (item for item in plans if item["rows"] == rows)
    if (receipt["rank"] != rank or {item["rows"] for item in plans} != {2164, 2292}
            or plan["span"] != FOCAL_PROMPT_SPAN or plan["start"] != start
            or torch.cuda.is_current_stream_capturing() or weight.shape != (10240, 2048)
            or operand.shape != (rows, 2048) or output.shape != (rows, 10240)
            or any(value.dtype != torch.bfloat16 for value in (weight, operand, output))
            or mix_digest(weight) != receipt["weight_sha256"]):
        raise ValueError("PLE projection differs from the sealed descriptor or checkpoint")
    actual = apply_sealed_projection(operand, output, plan, start, FOCAL_PROMPT_SPAN,
                                     full=True, max_updates=8192)
    with (root / f"ple-kv-intervention-rank-{rank}.jsonl").open("a") as out:
        print(json.dumps({"rank": rank, "rows": rows, "start": start,
                          "updated_words": len(plan["updates"]),
                          "stock_output_sha256": plan["gate_sha256"],
                          "canonical_output_sha256": actual}), file=out)
