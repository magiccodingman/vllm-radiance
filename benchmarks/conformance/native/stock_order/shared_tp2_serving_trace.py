"""Passive rank-local trace of the live shared/routed reduction at layer 18."""
import json
import os
import re
from pathlib import Path

ROOT = Path("/width-layer-captures")


def tp2_pair_mode():
    return (ROOT / "shared-tp2-pair").is_file()


def shared_layer(prefix):
    match = re.fullmatch(r".*\.layers\.([0-9]+)\.mlp\.shared_expert\.gate_up_proj", prefix)
    return int(match[1]) if match else -1


def snapshot(stage, value, runner=None, *, layer=None, **metadata):
    if not (ROOT / "shared-tp2-capture").is_file():
        return
    if layer is None:
        layer = runner.layer_id
    early = (ROOT / "shared-tp2-early-census").is_file()
    if layer != 18 and (not early or layer not in (0, 1)):
        return
    from vllm.forward_context import get_forward_context
    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if plan is None:
        return

    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from qsa_exact_operation_panel import digest

    if get_tensor_model_parallel_world_size() != 2 or torch.cuda.is_current_stream_capturing():
        raise ValueError("TP2 serving probe requires an eager two-rank pair")
    if value is None or value.ndim != 2 or value.shape[0] != 256 or value.shape[1] not in (1, 256, 2048):
        raise ValueError(f"unexpected shared serving tensor for {stage}")
    if value.dtype != torch.bfloat16:
        raise ValueError(f"unexpected dtype at {stage}")
    rank = get_tensor_model_parallel_rank()
    label = plan["label"]
    cpu = value.detach().contiguous().cpu()
    name = f"shared-tp2-{label}-rank{rank}"
    if layer != 18:
        name += f"-layer{layer}"
    with (ROOT / f"{name}.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=stage, shape=list(cpu.shape), digest=digest(cpu),
                              spans=[digest(cpu[first:last]) for first, last in plan["spans"].values()],
                              **metadata)), file=stream)
    if stage in {"gate-input", "down-input", "down-stock", "gate-stock", "local-combined", "final"}:
        descriptor = os.open(ROOT / f"{name}-{stage}.pt", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(cpu, stream)


TP2_FAMILY = "shared-tp2-down-family.json"


def family_weights(root=ROOT):
    marker = root / TP2_FAMILY
    if not marker.is_file():
        return {}
    weights = json.loads(marker.read_text())
    if set(weights) != {"0", "1"} or any(
        set(sites) != {str(layer) for layer in range(40)}
        or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
               for digest in sites.values())
        for sites in weights.values()
    ):
        raise ValueError("TP2 shared-down expects the complete pinned shard allowlist")
    return weights


# Loaded before capture. The isolated serving probe enables this only for M256.
_CAPTURED_SHARED_DOWN = (ROOT / "shared-tp2-captured-down").is_file()
_CAPTURED_DOWN_TAPS = {}


def warm_captured_shared_down(entry, kwargs):
    """Resolve the FP64 BLAS handle and rounding kernel before stream capture."""
    if not _CAPTURED_SHARED_DOWN or entry.batch_descriptor.num_tokens != 256:
        return
    import torch
    from selective_fp64_device import round_certified

    if torch.cuda.is_current_stream_capturing():
        raise ValueError("shared-down BLAS warmup must precede capture")
    device = kwargs["input_ids"].device
    rows = torch.zeros((256, 256), dtype=torch.float64, device=device)
    weight = torch.zeros((2048, 256), dtype=torch.float64, device=device)
    round_certified(torch.nn.functional.linear(rows, weight))


def capture_shared_down(layer, activation, weight, stock):
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.forward_context import get_forward_context

    if (not torch.cuda.is_current_stream_capturing()
            or get_forward_context().cudagraph_runtime_mode.name != "PIECEWISE"):
        return stock
    if (not 0 <= layer < 40 or layer in _CAPTURED_DOWN_TAPS
            or get_tensor_model_parallel_world_size() != 2
            or (activation.shape, weight.shape, stock.shape) != ((256, 256), (2048, 256), (256, 2048))
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (activation, weight, stock))):
        raise ValueError("captured shared-down descriptor changed")
    from selective_fp64_device import round_certified

    canonical = round_certified(torch.nn.functional.linear(activation.double(), weight.double()))
    _CAPTURED_DOWN_TAPS[layer] = (activation.clone(), weight, canonical.clone())
    return canonical


def certify_captured_shared_down(label):
    from vllm.distributed import get_tensor_model_parallel_rank
    from qsa_exact_operation_panel import digest
    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

    rank = get_tensor_model_parallel_rank()
    sealed = family_weights()[str(rank)]
    if set(_CAPTURED_DOWN_TAPS) != set(range(40)):
        raise ValueError("captured shared-down did not cover the sealed layer family")
    records = []
    for layer, (inputs, weight, output) in sorted(_CAPTURED_DOWN_TAPS.items()):
        actual_input, actual_weight, actual_output = (t.detach().cpu() for t in (inputs, weight, output))
        weight_hash = digest(actual_weight)
        if weight_hash != sealed[str(layer)]:
            raise ValueError("captured shared-down weight failed authentication")
        oracle, proof = certify_fp64_bf16_projection(actual_input, actual_weight)
        output_hash = digest(actual_output)
        if proof["failed_coordinates"] or digest(oracle) != output_hash:
            raise ValueError(f"captured shared-down independent reference mismatch at {rank=} {layer=}")
        records.append(dict(layer=layer, input_sha256=digest(actual_input),
                            weight_sha256=weight_hash, reference_sha256=output_hash))
    with (ROOT / f"shared-tp2-{label}-rank{rank}-captured-down.json").open("x") as stream:
        json.dump(records, stream)


def replace_down(layer, activation, weight, stock):
    """Apply only a sealed rank-local TP2 projection."""
    if _CAPTURED_SHARED_DOWN and activation.shape[0] == 256:
        return capture_shared_down(layer, activation, weight, stock)
    marker = ROOT / f"shared-tp2-layer{layer}-canonical.json"
    family = family_weights()
    if not 0 <= layer < 40 or (not family and (layer not in (0, 18) or not marker.is_file())):
        return stock
    from vllm.forward_context import get_forward_context
    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if plan is None:
        return stock

    import torch
    from torch.nn.functional import linear
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from qsa_exact_operation_panel import digest
    from selective_fp64_device import round_interval

    if (not (ROOT / "shared-tp2-capture").is_file() or get_tensor_model_parallel_world_size() != 2
            or torch.cuda.is_current_stream_capturing()
            or (activation.shape, weight.shape, stock.shape) != ((256, 256), (2048, 256), (256, 2048))
            or any(x.dtype != torch.bfloat16 or not x.is_contiguous() for x in (activation, weight, stock))):
        raise ValueError("sealed TP2 replacement descriptor changed")
    rank = get_tensor_model_parallel_rank()
    label = plan["label"]
    actual = {f"{name}_sha256": digest(value)
              for name, value in (("input", activation), ("weight", weight), ("stock", stock))}
    if family and family[str(rank)][str(layer)] != actual["weight_sha256"]:
        raise ValueError("TP2 live weight differs from the checkpoint shard allowlist")
    if marker.is_file():
        contract = json.loads(marker.read_text())[label][str(rank)]
        if any(contract[key] != value for key, value in actual.items()):
            raise ValueError("sealed TP2 replacement operand changed")
    else:
        from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

        expected, proof = certify_fp64_bf16_projection(activation.detach().cpu(), weight.detach().cpu())
        if proof["failed_coordinates"] or proof["words"] != 256 * 2048:
            raise ValueError("uncertified live TP2 reference")
        contract = dict(actual, reference_sha256=digest(expected))
    center = linear(activation.double(), weight.double())
    canonical, _ = round_interval(center, torch.zeros_like(center))
    if digest(canonical) != contract["reference_sha256"]:
        raise ValueError("sealed live TP2 result disagrees with independent BF16 reference")
    suffix = "" if layer == 18 else f"-layer{layer}"
    with (ROOT / f"shared-tp2-{label}-rank{rank}{suffix}-intervention.json").open("x") as stream:
        json.dump(dict(label=label, rank=rank, checked=contract), stream)
    return canonical


def begin_owned_forward_timing():
    """Start a worker-stream measurement for a marked diagnostic pair."""
    if not (ROOT / "shared-tp2-forward-timing").is_file() or not (ROOT / "qsa-prefill-pair.json").is_file():
        return None
    import torch

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    return start, end


def record_owned_forward_timing(events, mode, label, rank, owned):
    if events is None:
        return
    start, end = events
    end.synchronize()
    with (ROOT / f"shared-tp2-{label}-rank{rank}-timing.jsonl").open("a") as stream:
        print(json.dumps(dict(mode=mode.name, tokens=sum(map(len, owned.values())),
                              milliseconds=start.elapsed_time(end))), file=stream)


def record_execution(batch, mode, events=None):
    """Tie executed eager or graph batches to the owned request positions."""
    marker = ROOT / "shared-tp2-decode-graph"
    pair = ROOT / "qsa-prefill-pair.json"
    if not marker.is_file() or not pair.is_file():
        return
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from qwen_r9700_lab.natural_telemetry import exact_native_id

    if get_tensor_model_parallel_world_size() != 2:
        raise ValueError("decode graph evidence requires TP2")
    plan = json.loads(pair.read_text())
    starts = batch.query_start_loc[:len(batch.req_ids) + 1].tolist()
    positions = batch.positions[:starts[-1]].tolist()
    names = ("focal", "peer") if plan["label"] == "focal-first" else ("peer", "focal")
    owned = {}
    for native, first, last in zip(batch.req_ids, starts[:-1], starts[1:], strict=True):
        matches = [name for name, owner in zip(names, plan["owners"], strict=True)
                   if exact_native_id(native, owner)]
        if len(matches) != 1 or matches[0] in owned:
            raise ValueError("unexpected request in marked graph batch")
        owned[matches[0]] = positions[first:last]
    rank = get_tensor_model_parallel_rank()
    record_owned_forward_timing(events, mode, plan["label"], rank, owned)
    if _CAPTURED_SHARED_DOWN and mode.name == "PIECEWISE":
        if owned != {"focal": list(range(128)), "peer": list(range(128))}:
            raise ValueError("captured shared-down requires the complete joint prefill")
        certify_captured_shared_down(plan["label"])
    with (ROOT / f"shared-tp2-{plan['label']}-rank{rank}-execution.jsonl").open("a") as stream:
        print(json.dumps(dict(mode=mode.name, positions=owned)), file=stream)



def record_smoke_geometry(batch, descriptor):
    """Keep selected runner geometry for unpaired serving smoke requests."""
    if not (ROOT / "shared-tp2-smoke-geometry").is_file() or (ROOT / "qsa-prefill-pair.json").is_file():
        return
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() != 2:
        raise ValueError("smoke geometry evidence requires TP2")
    rank = get_tensor_model_parallel_rank()
    with (ROOT / f"shared-tp2-smoke-rank{rank}-geometry.jsonl").open("a") as stream:
        print(json.dumps(dict(mode=descriptor.cg_mode.name, prompt_or_decode_tokens=batch.num_tokens,
                              input_rows=batch.num_tokens_after_padding, descriptor_rows=descriptor.num_tokens)),
              file=stream)


_PREFILL_TAPS = {}


def tap_prefill_rows(stage, value):
    """Copy two rows to persistent buffers as part of the captured segment."""
    if not (ROOT / "shared-tp2-prefill-taps").is_file() or value.shape[0] != 37:
        return
    import torch

    if not torch.cuda.is_current_stream_capturing():
        return
    if (value.ndim < 2 or value.dtype not in (torch.bfloat16, torch.float32)
            or value[0].numel() > 32768 or stage in _PREFILL_TAPS):
        raise ValueError(f"unexpected or duplicate prefill tap {stage}")
    rows = value.new_empty((2, *value.shape[1:]))
    rows[0].copy_(value[0])
    rows[1].copy_(value[36])
    _PREFILL_TAPS[stage] = rows


_PREFILL_NORM = {}


def tap_prefill_norm(inputs, weight, output, eps, groups):
    """Retain the entire bounded operand and result for an independent replay."""
    if not (ROOT / "shared-tp2-prefill-norm").is_file() or inputs.shape[0] != 37:
        return
    import torch

    if not torch.cuda.is_current_stream_capturing():
        return
    if (_PREFILL_NORM or inputs.ndim != 2 or inputs.shape != output.shape
            or any(value.dtype != torch.bfloat16 for value in (inputs, weight, output))
            or inputs.numel() > 37 * 32768 or weight.numel() > 32768):
        raise ValueError("unexpected bounded prefill normalization descriptor")
    _PREFILL_NORM.update(inputs=inputs.clone(), output=output.clone(), weight=weight.clone(),
                         eps=float(eps), groups=int(groups), input_stride=tuple(inputs.stride()))


def record_prefill_output(stage, entry, args, kwargs, output, addresses):
    """Read a bounded graph output witness after capture or replay has returned."""
    if not (ROOT / "shared-tp2-prefill-output").is_file() or entry.batch_descriptor.num_tokens != 37:
        return

    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from qsa_exact_operation_panel import digest

    if (torch.cuda.is_current_stream_capturing() or get_tensor_model_parallel_world_size() != 2
            or not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != 37):
        raise ValueError("unexpected breakable prefill output witness descriptor")
    rank = get_tensor_model_parallel_rank()
    tensors = {}
    for name, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            tensors[name] = dict(shape=list(value.shape), dtype=str(value.dtype))
            if name in {"input_ids", "positions"} and value.numel() == 37:
                tensors[name]["sha256"] = digest(value)
    if stage == "replay" and (ROOT / "shared-tp2-prefill-norm").is_file():
        if not _PREFILL_NORM:
            raise ValueError("missing captured prefill normalization witness")
        descriptor = os.open(ROOT / f"shared-tp2-prefill-norm-rank{rank}.pt",
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            torch.save({name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                        for name, value in _PREFILL_NORM.items()}, stream)
    with (ROOT / f"shared-tp2-prefill-output-rank{rank}.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=stage, capture_addresses_match=entry.input_addresses == addresses,
                              args_count=len(args), inputs=tensors, output_shape=list(output.shape),
                              output_rows={str(row): digest(output[row]) for row in (0, 36)},
                              layer_rows={name: [digest(value[0]), digest(value[1])]
                                          for name, value in _PREFILL_TAPS.items()},
                              layer_nonfinite={name: (~value.cpu().isfinite()).flatten(1).sum(-1).tolist()
                                               for name, value in _PREFILL_TAPS.items()})), file=stream)
