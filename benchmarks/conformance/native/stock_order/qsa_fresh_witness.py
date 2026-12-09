"""Retain a fresh eager QSA operand witness without changing its output."""
import json
import os
from pathlib import Path

ROOT = Path("/width-layer-captures")


def capture(indexer, rows, qk):
    from hashlib import sha256

    import torch

    if (indexer.layer_id != 19 or not (ROOT / "qsa-fresh-enabled").is_file()
            or not 64 <= len(rows) <= 256):
        return
    weight = indexer.index_qk_proj.weight
    if (torch.cuda.is_current_stream_capturing()
            or tuple(rows.shape) != (len(rows), 2048) or tuple(weight.shape) != (640, 2048)
            or tuple(qk.shape) != (len(rows), 640)
            or any(value.dtype != torch.bfloat16 for value in (rows, qk, weight))):
        raise ValueError("fresh QSA capture failed the projection descriptor")
    path = ROOT / "qsa-fresh-layer19.pt"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return
    with os.fdopen(descriptor, "wb") as stream:
        torch.save({"rows": rows.detach().contiguous().cpu(), "qk": qk.detach().contiguous().cpu()}, stream)
    weight_bytes = weight.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    with (ROOT / "qsa-fresh-layer19.json").open("x") as stream:
        json.dump(dict(layer=19, rows=len(rows), weight=sha256(weight_bytes).hexdigest()), stream)


def tag_prefill_pair(context, batch):
    """Retain worker ownership only for a marked two-request full prefill."""
    marker = ROOT / "qsa-prefill-pair.json"
    if not marker.is_file() or batch.num_tokens_after_padding != 256:
        return

    from qwen_r9700_lab.natural_telemetry import owned_prefill_pair

    plan = json.loads(marker.read_text())
    if plan["label"] not in ("focal-first", "focal-last"):
        raise ValueError("unknown bounded QSA pair label")
    spans = owned_prefill_pair(plan["owners"], batch.req_ids, batch.query_start_loc[:3].tolist(),
                               batch.positions[:256].tolist(), tokens=128)
    context.radiance_qsa_prefill_pair = dict(label=plan["label"], spans=spans)


PAIR_BOUNDARIES = (
    "entry", "post-ple", "attn-input", "attn-injection", "attn-output",
    "mlp-input", "mlp-injection", "mlp-output",
)


def trace_prefill_boundary(layer, stage, value):
    """Hash admitted per-owner spans without modifying their execution."""
    if (layer.layer_idx == 1 or (layer.layer_idx == 0 and stage == "mlp-injection")) and (
            ROOT / "shared-tp2-prefill-layer1").is_file():
        from shared_tp2_serving_trace import tap_prefill_rows

        tap_prefill_rows(f"layer{layer.layer_idx}-{stage}", value)
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    tp2 = (ROOT / "shared-tp2-pair").is_file()
    if (plan is None or not 0 <= layer.layer_idx <= 19
            or (tp2 and not (ROOT / "shared-tp2-early-census").is_file())):
        return

    from qsa_exact_operation_panel import digest

    if (stage not in PAIR_BOUNDARIES or len(value) != 256
            or value.numel() * value.element_size() > 16 * 1024**2):
        raise ValueError("paired prefill boundary exceeds sealed trace geometry")
    suffix = ""
    if tp2:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 2:
            raise ValueError("rank-aware boundary tracing requires TP2")
        suffix = f"-rank{get_tensor_model_parallel_rank()}"
    path = ROOT / f"qsa-pair-{plan['label']}-boundaries{suffix}.jsonl"
    spans = [digest(value[first:last]) for first, last in plan["spans"].values()]
    with path.open("a") as stream:
        print(json.dumps(dict(layer=layer.layer_idx, stage=stage, spans=spans,
                              shape=list(value.shape), dtype=str(value.dtype))), file=stream)


def observe_tp2_selector(indexer, query, metadata, selected):
    """Fingerprint request-relative compressed keys and actual selector output."""
    if indexer.layer_id != 19 or not (ROOT / "qsa-tp2-selector-observer").is_file():
        return

    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if plan is None:
        return

    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    from hashlib import sha256

    def digest(value):
        return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    cache = indexer.compressed_key_cache.kv_cache
    ratio = indexer.compress_ratio
    if (get_tensor_model_parallel_world_size() != 2 or torch.cuda.is_current_stream_capturing()
            or query.shape != (256, 4, 128) or selected.ndim != 2 or len(selected) != 256
            or cache.ndim != 4 or cache.shape[2:] != (1, 128) or not cache.shape[1]
            or metadata.block_table.ndim != 2 or ratio <= 0 or 128 % ratio):
        raise ValueError("natural TP2 selector observer requires the bounded QSA descriptor")
    spans = {}
    groups = 128 // ratio
    page_size = cache.shape[1]
    page_count = (groups + page_size - 1) // page_size
    for owner, (first, last) in plan["spans"].items():
        requests = metadata.token_to_req[first:last].tolist()
        positions = metadata.logical_positions[first:last].tolist()
        if (last - first != 128 or len(requests) != 128 or len(set(requests)) != 1
                or positions != list(range(128))
                or not 0 <= requests[0] < len(metadata.block_table)
                or int(metadata.seq_lens[requests[0]]) != 128):
            raise ValueError("natural TP2 selector observer lost request coordinates")
        pages = metadata.block_table[requests[0], :page_count].tolist()
        if len(pages) != page_count or any(not 0 <= page < len(cache) for page in pages):
            raise ValueError("natural TP2 selector observer found invalid cache pages")
        # Gather the cache in logical order and hash bytes before any dtype conversion.
        keys = torch.cat([cache[page].view(torch.uint8) for page in pages], dim=0)[:groups]
        spans[owner] = dict(start=first, stop=last, query_sha256=digest(query[first:last]),
                            selected_sha256=digest(selected[first:last]),
                            compressed_groups_sha256=[digest(key) for key in keys])

    rank = get_tensor_model_parallel_rank()
    label = plan["label"]
    with (ROOT / f"qsa-pair-{label}-rank{rank}-selector.json").open("x") as stream:
        json.dump(dict(rank=rank, label=label, ratio=ratio, cache_dtype=str(cache.dtype),
                       spans=spans), stream)


def observe_tp2_scores(scores, visible, *, row_start):
    """Hash only initialized, request-visible native scores before selection."""
    if not (ROOT / "qsa-tp2-score-observer").is_file():
        return
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if plan is None:
        return

    from hashlib import sha256

    import torch
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    if (get_tensor_model_parallel_world_size() != 2 or torch.cuda.is_current_stream_capturing()
            or row_start != 0 or scores.shape != (256, 32) or scores.dtype != torch.float32
            or visible.shape != (256,) or visible.dtype != torch.int32):
        raise ValueError("natural TP2 scores do not match the bounded selector descriptor")
    counts = visible.tolist()
    rows = scores.detach().cpu()
    spans = {}
    for owner, (first, last) in plan["spans"].items():
        lengths = counts[first:last]
        if (last - first != 128 or len(lengths) != 128 or lengths[-1] != scores.shape[1]
                or any(not 0 <= count <= scores.shape[1] for count in lengths)
                or lengths != sorted(lengths)):
            raise ValueError("natural TP2 scores have invalid visible-column coverage")
        fingerprints = [
            sha256(rows[row, :length].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for row, length in zip(range(first, last), lengths, strict=True)
        ]
        spans[owner] = dict(visible=lengths, scores_sha256=fingerprints)
    rank = get_tensor_model_parallel_rank()
    label = plan["label"]
    with (ROOT / f"qsa-pair-{label}-rank{rank}-scores.json").open("x") as stream:
        json.dump(dict(rank=rank, label=label, spans=spans), stream)


def shared_prefill_sites():
    if (ROOT / "shared-tp2-pair").is_file():
        return ()
    if (ROOT / "shared-prefill-layer18-census").is_file():
        return (0, 1, 2, 3, 5, 18)
    if (ROOT / "shared-prefill-layer2-census").is_file():
        return (0, 1, 2, 3, 5)
    return (0, 1, 5) if (ROOT / "shared-prefill-family").is_file() else (0,)


def trace_prefill_moe(runner, stage, value):
    """Fingerprint the actual layer-zero MoE operands and outputs by owner."""
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if plan is None or runner.layer_id not in shared_prefill_sites():
        return

    import torch

    from qsa_exact_operation_panel import digest

    if value is None:
        layout, spans = None, None
    else:
        if (not isinstance(value, torch.Tensor) or len(value) != 256
                or value.numel() * value.element_size() > 16 * 1024**2):
            raise ValueError("unsupported layer-zero MoE owner layout")
        layout = dict(shape=list(value.shape), dtype=str(value.dtype), strides=list(value.stride()))
        spans = [digest(value[first:last]) for first, last in plan["spans"].values()]
    suffix = "moe" if runner.layer_id == 0 else f"layer{runner.layer_id}-moe"
    with (ROOT / f"qsa-pair-{plan['label']}-{suffix}.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=stage, layout=layout, spans=spans,
                              method=type(runner.routed_experts.quant_method).__name__,
                              monolithic=runner.routed_experts.quant_method.is_monolithic)), file=stream)


SHARED_STAGES = ("input", "gate-up", "activation", "down", "shared-gate", "gated-output")


def trace_prefill_shared(module, stage, value):
    """Observe a bounded layer-zero shared expert without changing its values."""
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if plan is None:
        return
    matches = [item for item in shared_prefill_sites() if module.gate_up_proj.prefix.endswith(
        f".layers.{item}.mlp.shared_expert.gate_up_proj")]
    if not matches:
        return
    layer, = matches

    import torch

    from qsa_exact_operation_panel import digest

    if (stage not in SHARED_STAGES or not isinstance(value, torch.Tensor)
            or value.ndim != 2 or len(value) != 256
            or value.numel() * value.element_size() > 2 * 1024**2):
        raise ValueError("unexpected layer-zero shared expert tensor")
    label = plan["label"]
    stem = f"qsa-pair-{label}-shared" if layer == 0 else f"qsa-pair-{label}-layer{layer}-shared"
    path = ROOT / f"{stem}-{stage}.pt"
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    cpu = value.detach().contiguous().cpu()
    with os.fdopen(descriptor, "wb") as stream:
        torch.save(cpu, stream)
    with (ROOT / f"{stem}.jsonl").open("a") as stream:
        print(json.dumps(dict(stage=stage, shape=list(value.shape), dtype=str(value.dtype),
                              gate_up_method=type(module.gate_up_proj.quant_method).__name__,
                              down_method=type(module.down_proj.quant_method).__name__,
                              spans=[digest(cpu[first:last]) for first, last in plan["spans"].values()])),
              file=stream)


def capture_prefill_pair(indexer, rows, qk):
    """Capture the stock packed operation and exact owner ranges for both requests."""
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if indexer.layer_id != 19 or plan is None:
        return
    tp2_capture = (ROOT / "qsa-tp2-stock-pair").is_file()
    if not tp2_capture and (ROOT / "shared-tp2-pair").is_file():
        return

    import torch

    from qsa_exact_operation_panel import digest

    rank_fields = {}
    suffix = ""
    if tp2_capture:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() != 2:
            raise ValueError("rank-aware QSA capture requires TP2")
        rank = get_tensor_model_parallel_rank()
        if rank not in (0, 1):
            raise ValueError("unexpected QSA capture rank")
        suffix = f"-rank{rank}"
        rank_fields = {"rank": rank}

    weight = indexer.index_qk_proj.weight
    if (torch.cuda.is_current_stream_capturing()
            or (not tp2_capture and torch.cuda.device_count() != 1)
            or rows.shape != (256, 2048) or qk.shape != (256, 640) or weight.shape != (640, 2048)
            or any(value.dtype != torch.bfloat16 for value in (rows, qk, weight))):
        raise ValueError("stock QSA pair failed the sealed descriptor")
    label = plan["label"]
    stem = f"qsa-pair-{label}{suffix}"
    fixture = ROOT / f"{stem}.pt"
    descriptor = os.open(fixture, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        torch.save(dict(rows=rows.detach().contiguous().cpu(), qk=qk.detach().contiguous().cpu()), stream)
    with (ROOT / f"{stem}.json").open("x") as stream:
        json.dump(dict(label=label, layer=19, rows=len(rows), weight_sha256=digest(weight), **rank_fields,
                       spans=[dict(start=first, stop=last, input_sha256=digest(rows[first:last]),
                                   stock_sha256=digest(qk[first:last]))
                              for first, last in plan["spans"].values()]), stream)


def intervene_prefill_pair(indexer, rows, qk):
    """Apply the per-order exact reference only to the authenticated packed call."""
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    if indexer.layer_id != 19 or plan is None:
        return qk
    k_path = ROOT / "qsa-tp2-canonical-k.json"
    k_only = k_path.is_file()
    if not k_only and (ROOT / "shared-tp2-pair").is_file():
        return qk

    import torch

    from qsa_exact_operation_panel import build_partitioned_exact_projection, digest

    label = plan["label"]
    path = ROOT / "qsa-prefill-pair-canonical.json"
    from shared_prefill_intervention import fresh_reference

    suffix = ""
    fresh = None
    if k_only:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        rank = get_tensor_model_parallel_rank()
        if get_tensor_model_parallel_world_size() != 2 or rank not in (0, 1):
            raise ValueError("canonical K pair requires two authenticated TP ranks")
        contract = json.loads(k_path.read_text())[str(rank)][label]
        suffix = f"-rank{rank}"
    else:
        fresh = fresh_reference(ROOT)
        if not path.is_file() and not fresh:
            return qk
        contract = json.loads(path.read_text())[label] if not fresh else None
    weight = indexer.index_qk_proj.weight
    if (torch.cuda.is_current_stream_capturing() or (not k_only and torch.cuda.device_count() != 1)
            or rows.shape != (256, 2048) or qk.shape != (256, 640) or weight.shape != (640, 2048)
            or any(value.dtype != torch.bfloat16 or not value.is_contiguous() for value in (rows, qk, weight))):
        raise ValueError("canonical QSA pair failed the sealed descriptor")
    if fresh:
        from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

        weight_sha = digest(weight)
        if weight_sha != fresh["qsa19"]:
            raise ValueError("fresh QSA weight differs from the checkpoint allowlist")
        reference, audit = certify_fp64_bf16_projection(rows.detach().cpu(), weight.detach().cpu())
        if audit["failed_coordinates"]:
            raise ValueError("fresh QSA independent rounding failed")
        contract = dict(input_sha256=digest(rows), weight_sha256=weight_sha, stock_sha256=digest(qk),
                        canonical_sha256=digest(reference),
                        spans=[dict(start=first, stop=last, canonical_sha256=digest(reference[first:last]))
                               for first, last in plan["spans"].values()])
    for name, value in (("input", rows), ("weight", weight), ("stock", qk)):
        if digest(value) != contract[f"{name}_sha256"]:
            raise ValueError(f"canonical QSA pair {label} disagrees with the sealed {name}")
    candidate, _, _ = build_partitioned_exact_projection(weight)
    output = candidate(rows)
    if digest(output) != contract["canonical_sha256"]:
        raise ValueError("canonical QSA pair output disagrees with the independent exact reference")
    for bounds, span in zip(plan["spans"].values(), contract["spans"], strict=True):
        first, last = bounds
        if (first, last) != (span["start"], span["stop"]) or digest(output[first:last]) != span["canonical_sha256"]:
            raise ValueError("canonical QSA pair result did not match the sealed owner range")
    evidence = dict(label=label, rows=len(rows), canonical_sha256=digest(output),
                    stock_sha256=contract["stock_sha256"])
    if k_only:
        output = torch.cat((qk[:, :512], output[:, 512:]), dim=1)
        evidence.update(rank=rank, mode="k-only",
                        applied_q_sha256=digest(output[:, :512]),
                        applied_k_sha256=digest(output[:, 512:]),
                        changed_k=int((output[:, 512:].view(torch.int16)
                                       != qk[:, 512:].view(torch.int16)).sum()))
        if (evidence["applied_q_sha256"] != contract["stock_q_sha256"]
                or evidence["applied_k_sha256"] != contract["canonical_k_sha256"]
                or evidence["changed_k"] != sum(span["changed_k"] for span in contract["spans"])):
            raise ValueError("canonical K pair did not preserve stock Q and certified K")
    with (ROOT / f"qsa-pair-{label}{suffix}-intervention.json").open("x") as stream:
        json.dump(evidence, stream)
    return output


def intervene(indexer, rows, qk):
    """Substitute one exact sealed prefill operation under a scratch marker."""
    marker = ROOT / "qsa-fresh-canonical.json"
    if indexer.layer_id != 19 or len(rows) != 128 or not marker.is_file():
        return qk

    import torch

    from qsa_exact_operation_panel import build_partitioned_exact_projection, digest

    contract = json.loads(marker.read_text())
    key_only = "canonical_k" in contract
    expected_fields = {"input", "weight", "stock", "canonical"}
    if key_only:
        expected_fields.add("canonical_k")
    if set(contract) != expected_fields:
        raise ValueError("unexpected fresh QSA contract fields")
    weight = indexer.index_qk_proj.weight
    if (torch.cuda.is_current_stream_capturing() or torch.cuda.device_count() != 1
            or tuple(rows.shape) != (128, 2048) or tuple(weight.shape) != (640, 2048)
            or tuple(qk.shape) != (128, 640) or not rows.is_contiguous()
            or not weight.is_contiguous()
            or any(value.dtype != torch.bfloat16 for value in (rows, qk, weight))):
        raise ValueError("sealed fresh canonical serving descriptor changed")
    for name, actual in (("input", rows), ("weight", weight), ("stock", qk)):
        if digest(actual) != contract[name]:
            raise ValueError(f"sealed fresh canonical serving {name} disagrees with the offline witness")
    receipt = ROOT / "qsa-fresh-canonical-result.json"
    if receipt.exists():
        raise ValueError("sealed request attempted a duplicate QSA intervention")
    candidate, _, _ = build_partitioned_exact_projection(weight)
    output = candidate(rows)
    if digest(output) != contract["canonical"]:
        raise ValueError("live canonical QSA output did not reproduce the sealed reference")
    evidence = dict(layer=19, rows=len(rows), verified=contract)
    if key_only:
        canonical_k = output[:, 512:]
        if digest(canonical_k) != contract["canonical_k"]:
            raise ValueError("live canonical K disagrees with the sealed K reference")
        output = torch.cat((qk[:, :512], canonical_k), dim=1)
        evidence.update(mode="k-only", stock_q_sha256=digest(qk[:, :512]),
                        applied_q_sha256=digest(output[:, :512]),
                        applied_k_sha256=digest(output[:, 512:]))
        if evidence["stock_q_sha256"] != evidence["applied_q_sha256"]:
            raise ValueError("K-only intervention changed stock Q")
    evidence.update(changed_q=int((output[:, :512].view(torch.int16)
                                   != qk[:, :512].view(torch.int16)).sum()),
                    changed_k=int((output[:, 512:].view(torch.int16)
                                   != qk[:, 512:].view(torch.int16)).sum()))
    with receipt.open("x") as stream:
        json.dump(evidence, stream)
    return output


def inspect(model, captures):
    import torch

    from qsa_exact_operation_panel import build_partitioned_exact_projection, digest, load_weight
    from qwen_r9700_lab.linear_policy_evidence import (
        certify_fp64_bf16_projection, warm_gpu_median_ms,
    )
    from verifier_projection_panel import assess_graph
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    path = captures / "qsa-fresh-layer19.pt"
    if path.stat().st_mode & 0o077 or path.stat().st_size > 2 * 1024**2:
        raise ValueError("fresh QSA fixture violates custody bounds")
    scope = json.loads((captures / "qsa-fresh-layer19.json").read_text())
    if scope["layer"] != 19 or not 64 <= scope["rows"] <= 256:
        raise ValueError("fresh QSA fixture has the wrong capture scope")
    data = torch.load(path, weights_only=True, map_location="cpu")
    x, stock_capture = data["rows"], data["qk"]
    n = scope["rows"]
    if (x.shape != (n, 2048) or stock_capture.shape != (n, 640)
            or any(value.dtype != torch.bfloat16 for value in (x, stock_capture))):
        raise ValueError("fresh QSA fixture has the wrong layout")
    weight = load_weight(model, scope)
    reference, evidence = certify_fp64_bf16_projection(x, weight)
    if evidence["failed_coordinates"]:
        raise ValueError("fresh independent reference failed exact certification")
    torch.set_float32_matmul_precision("highest")
    w = weight.cuda()
    source = x.cuda()

    def stock(rows):
        return rocm_unquantized_gemm_impl(rows, w, None)

    if digest(stock(source)) != digest(stock_capture):
        raise ValueError("offline replay did not reproduce the live packed stock output")
    candidate, _, tile_rows = build_partitioned_exact_projection(w)

    def independent(rows):
        output, audit = certify_fp64_bf16_projection(rows.cpu(), weight)
        if audit["failed_coordinates"]:
            raise ValueError("graph independent reference failed exact certification")
        return output.to(source.device)

    graph = assess_graph(source[:8], reference[:8].cuda(), independent, candidate)
    # The guarded 640-output descriptor splits 512 query and 128 key channels.
    channel_slices = {"q": slice(0, 512), "k": slice(512, 640)}
    stock_one_row = torch.cat([stock(row) for row in source.split(1)]).cpu()

    def channel_evidence(actual, expected):
        return {
            name: {
                "actual_sha256": digest(actual[:, channels]),
                "reference_sha256": digest(expected[:, channels]),
                "changed_words": int((actual[:, channels].view(torch.int16)
                                      != expected[:, channels].view(torch.int16)).sum()),
            }
            for name, channels in channel_slices.items()
        }

    packed_stock = []
    observations = []
    for size, start in ((2846, 1422), (2853, 0)):
        ids = (torch.arange(size, device=source.device) * 17 + start + 1) % n
        inputs = source[ids]
        inputs[start:start + n] = source
        output = stock(inputs)[start:start + n].cpu()
        packed_stock.append(output)
        result = candidate(inputs)[start:start + n].cpu()
        reversed_start = size - start - n
        reversed_result = candidate(inputs.flip(0))[reversed_start:reversed_start + n].flip(0).cpu()
        candidate_sha = digest(result)
        reversed_sha = digest(reversed_result)
        exact = candidate_sha == reversed_sha == digest(reference) and all(graph.values())
        timing = (dict(stock=warm_gpu_median_ms(lambda: stock(inputs)),
                       canonical=warm_gpu_median_ms(lambda: candidate(inputs))) if exact else None)
        observations.append(dict(packed=size, start=start, input_sha256=digest(source),
                                 stock_sha256=digest(output), canonical_sha256=candidate_sha,
                                 reversed_sha256=reversed_sha, exact=exact, isolated_ms=timing,
                                 stock_channels=channel_evidence(output, reference),
                                 differences_from_reference=int(
                                     (output.view(torch.int16) != reference.view(torch.int16)).sum())))
    return dict(scope=scope, capture_stock_sha256=digest(stock_capture),
                reference_sha256=digest(reference), independent=evidence, graph_m8=graph,
                tile_rows=tile_rows, observations=observations,
                stock_one_row_channels=channel_evidence(stock_one_row, reference),
                stock_placement_channels=channel_evidence(*packed_stock))


def assess_stock_pair(root, *, rank=None):
    """Confirm stock placement evidence and full output coverage for each owner."""
    from hashlib import sha256

    from qwen_r9700_lab.invariance_screen import Case, StockObservation, classify_stock
    from qwen_r9700_lab.natural_telemetry import require_emitted_coverage

    suffix = "" if rank is None else f"-rank{rank}"
    # Final logits are emitted by the driver even when the projection is replicated.
    streams = {
        kind: [json.loads(line) for line in
               (root / f"evidence/gdn-natural-{kind}-rank{(rank or 0) if kind == 'head' else 0}.jsonl").read_text().splitlines()]
        for kind in ("head", "logits")
    }
    observations = {"focal": [], "peer": []}
    raw_fingerprints = {"focal": [], "peer": []}
    fixtures = {}
    for label, slots in (("focal-first", ("focal", "peer")), ("focal-last", ("peer", "focal"))):
        capture_root = root / "captures"
        p = capture_root / f"qsa-pair-{label}{suffix}.json"
        fixture = capture_root / f"qsa-pair-{label}{suffix}.pt"
        d = json.loads(p.read_text())
        if (d["label"] != label or d["rows"] != 256 or d["layer"] != 19
                or d.get("rank") != rank
                or [(span["start"], span["stop"]) for span in d["spans"]] != [(0, 128), (128, 256)]
                or fixture.stat().st_mode & 0o077 or fixture.stat().st_size > 2 * 1024**2):
            raise ValueError("invalid stock QSA prefill pair capture")
        fixtures[label] = dict(d, fixture_sha256=sha256(fixture.read_bytes()).hexdigest())
        pairs = json.loads((root / f"{label}-wire.json").read_text())
        if set(pairs) != set(slots):
            raise ValueError("missing or unexpected paired request output")
        for name, span in zip(slots, d["spans"], strict=True):
            reply = pairs[name]
            response = dict(usage=reply["usage"], tokens=reply["choice"]["token_ids"])
            if response["usage"]["prompt_tokens"] != 128 or len(response["tokens"]) != 8:
                raise ValueError("QSA pair did not generate the frozen response length")
            operand = sha256((span["input_sha256"] + d["weight_sha256"]).encode()).hexdigest()
            observations[name].append(StockObservation(Case(256, span["start"]), operand, span["stock_sha256"]))
            raw = {}
            for kind, rows in streams.items():
                owned = [{k: v for k, v in row.items() if k != "owner"} for row in rows
                         if row["owner"] == reply["owner"]]
                coverage = require_emitted_coverage(response, owned)
                if len(owned) != coverage or [row["position"] for row in owned] != list(range(127, 135)):
                    raise ValueError("mixed eager request has incomplete or ambiguous raw coverage")
                raw[kind] = dict(rows=coverage, digest=sha256(json.dumps(owned, sort_keys=True).encode()).hexdigest())
            raw_fingerprints[name].append(raw)
    return dict(fixtures=fixtures,
                stock_class={name: classify_stock(rows) for name, rows in observations.items()},
                raw_by_owner=raw_fingerprints)


def first_pair_boundary(root, *, rank=None):
    """Locate the first unequal observed boundary using frozen owner order."""
    suffix = "" if rank is None else f"-rank{rank}"
    paths = [root / "captures" / f"qsa-pair-{name}-boundaries{suffix}.jsonl"
             for name in ("focal-first", "focal-last")]
    arms = [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
    expected = [(layer, stage) for layer in range(20) for stage in PAIR_BOUNDARIES]
    entries = []
    for (layer, stage), a, b in zip(expected, *arms, strict=True):
        if any((row["layer"], row["stage"]) != (layer, stage)
               or len(row["spans"]) != 2 for row in (a, b)):
            raise ValueError("paired prefill trace has missing or reordered stages")
        if (a["shape"], a["dtype"]) != (b["shape"], b["dtype"]):
            raise ValueError("paired prefill trace changed the boundary descriptor")
        entries.append(dict(layer=layer, stage=stage, shape=a["shape"], dtype=a["dtype"],
                            focal_exact=a["spans"][0] == b["spans"][1],
                            peer_exact=a["spans"][1] == b["spans"][0]))
    first = {name: next((x for x in entries if not x[f"{name}_exact"]), None)
             for name in ("focal", "peer")}
    return dict(boundaries=len(entries), first_differences=first, comparisons=entries)


def compare_pair_moe(root, *, layer=0, require_equal_input=True):
    """Compare identical internal descriptors with owner order restored."""
    suffix = "moe" if layer == 0 else f"layer{layer}-moe"
    paths = [root / "captures" / f"qsa-pair-{name}-{suffix}.jsonl"
             for name in ("focal-first", "focal-last")]
    arms = [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
    stages = [a["stage"] for a in arms[0]]
    if not stages:
        raise ValueError("missing layer-zero MoE trace")
    modular = not arms[0][0]["monolithic"]
    wanted = ["expert-input", "router-logits"]
    if modular:
        wanted.extend(["topk-ids", "topk-weights"])
    wanted.extend(["shared-output", "routed-output"])
    if stages != wanted:
        raise ValueError("incomplete layer-zero MoE trace")
    comparisons = []
    for a, b in zip(*arms, strict=True):
        if any(a[key] != b[key] for key in ("stage", "layout", "method", "monolithic")):
            raise ValueError("layer-zero MoE trace descriptor changed across owners")
        x, y = a["spans"], b["spans"]
        if x is None or y is None:
            if x is not None or y is not None or a["stage"] != "shared-output":
                raise ValueError("incomplete MoE owner output")
            comparison = dict(focal_exact=None, peer_exact=None)
        else:
            if len(x) != 2 or len(y) != 2:
                raise ValueError("expected two owned MoE spans")
            comparison = dict(focal_exact=x[0] == y[1], peer_exact=x[1] == y[0])
        comparisons.append(dict(stage=a["stage"], layout=a["layout"], **comparison))
    if require_equal_input and not all(comparisons[0][key] for key in ("focal_exact", "peer_exact")):
        raise ValueError("MoE trace did not reproduce equal authenticated expert operands")
    return dict(method=arms[0][0]["method"], modular=modular, observations=comparisons)


def compare_pair_shared(root, *, layer=0, require_equal_input=True):
    """Require both source traces and compare the shared expert by owner."""
    suffix = "shared" if layer == 0 else f"layer{layer}-shared"
    paths = [root / "captures" / f"qsa-pair-{name}-{suffix}.jsonl"
             for name in ("focal-first", "focal-last")]
    arms = [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
    if any([row["stage"] for row in arm] != list(SHARED_STAGES) for arm in arms):
        raise ValueError("incomplete shared expert trace")
    comparisons = []
    for a, b in zip(*arms, strict=True):
        static = {key: value for key, value in a.items() if key != "spans"}
        if static != {key: value for key, value in b.items() if key != "spans"}:
            raise ValueError("shared expert descriptor changed across owner orders")
        x, y = a["spans"], b["spans"]
        if len(x) != 2 or len(y) != 2:
            raise ValueError("missing shared expert owner span")
        comparisons.append(dict(static, focal_exact=x[0] == y[1], peer_exact=x[1] == y[0]))
    if require_equal_input and not all(comparisons[0][f"{owner}_exact"] for owner in ("focal", "peer")):
        raise ValueError("shared expert trace did not start with equal owned operands")
    return dict(observations=comparisons, first_differences={
        owner: next((x["stage"] for x in comparisons if not x[f"{owner}_exact"]), None)
        for owner in ("focal", "peer")
    })


def certify_stock_pair(model, captures, evidence, *, rank=None):
    """Seal a separate exact reference for each independently observed packed order."""
    from hashlib import sha256

    import torch

    from qsa_exact_operation_panel import digest, load_weight
    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

    panels = evidence["fixtures"]
    if set(panels) != {"focal-first", "focal-last"}:
        raise ValueError("expected both authenticated stock owner orders")
    suffix = "" if rank is None else f"-rank{rank}"
    report = {}
    for label, panel in panels.items():
        fixture = captures / f"qsa-pair-{label}{suffix}.pt"
        if (panel.get("rank") != rank or fixture.stat().st_size > 2 * 1024**2 or fixture.stat().st_mode & 0o077
                or sha256(fixture.read_bytes()).hexdigest() != panel["fixture_sha256"]):
            raise ValueError("stock pair fixture differs from the sealed bytes")
        data = torch.load(fixture, weights_only=True, map_location="cpu")
        rows, stock = data["rows"], data["qk"]
        if (rows.shape != (256, 2048) or stock.shape != (256, 640)
                or rows.dtype != torch.bfloat16 or stock.dtype != rows.dtype):
            raise ValueError("stock pair fixture descriptor changed")
        weight = load_weight(model, dict(layer=19, weight=panel["weight_sha256"]))
        output, certificate = certify_fp64_bf16_projection(rows, weight)
        if certificate["failed_coordinates"]:
            raise ValueError("independent stock pair reference failed rational certification")
        spans = []
        for span in panel["spans"]:
            start, stop = span["start"], span["stop"]
            region = slice(start, stop)
            if digest(rows[region]) != span["input_sha256"] or digest(stock[region]) != span["stock_sha256"]:
                raise ValueError("stock pair owner bytes differ from the receipt")
            mismatch = output[region].view(torch.int16) != stock[region].view(torch.int16)
            spans.append(dict(span, canonical_sha256=digest(output[region]),
                              changed_q=int(mismatch[:, :512].sum()), changed_k=int(mismatch[:, 512:].sum())))
        report[label] = dict(stock_q_sha256=digest(stock[:, :512]),
                             stock_k_sha256=digest(stock[:, 512:]),
                             canonical_k_sha256=digest(output[:, 512:]),
                             input_sha256=digest(rows), stock_sha256=digest(stock),
                             weight_sha256=panel["weight_sha256"], canonical_sha256=digest(output),
                             certificate=certificate, spans=spans)
    return report


def compare_canonical_pair(stock, active, contracts, *, rank=None):
    """Compare each canonical arm to its own owner-proven stock control."""
    baseline, trial = assess_stock_pair(stock, rank=rank), assess_stock_pair(active, rank=rank)
    suffix = "" if rank is None else f"-rank{rank}"
    checks = {}
    for order in ("focal-first", "focal-last"):
        a, b = baseline["fixtures"][order], trial["fixtures"][order]
        keys = ("label", "layer", "rows", "weight_sha256", "spans")
        if any(a[key] != b[key] for key in keys):
            raise ValueError("canonical pair did not reproduce its frozen stock geometry and operands")
        applied = json.loads((active / f"captures/qsa-pair-{order}{suffix}-intervention.json").read_text())
        c = contracts[order]
        expected = dict(label=order, rows=256, canonical_sha256=c["canonical_sha256"],
                        stock_sha256=c["stock_sha256"])
        if rank is not None:
            expected.update(rank=rank, mode="k-only", applied_q_sha256=c["stock_q_sha256"],
                            applied_k_sha256=c["canonical_k_sha256"],
                            changed_k=sum(span["changed_k"] for span in c["spans"]))
        if applied != expected:
            raise ValueError("canonical pair did not execute the sealed intervention")
        owners = {}
        wires = [json.loads((root / f"{order}-wire.json").read_text()) for root in (stock, active)]
        for name in ("focal", "peer"):
            aa, bb = (wire[name] for wire in wires)
            exact_fields = {key: aa["choice"][key] == bb["choice"][key]
                            for key in ("token_ids", "text", "logprobs", "finish_reason")}
            raw_changes = {}
            for kind in ("head", "logits"):
                journal_rank = (rank or 0) if kind == "head" else 0
                filename = f"evidence/gdn-natural-{kind}-rank{journal_rank}.jsonl"
                arms = []
                for root, wire in zip((stock, active), (aa, bb), strict=True):
                    with (root / filename).open() as stream:
                        owned = [row for row in map(json.loads, stream) if row["owner"] == wire["owner"]]
                    arms.append([{k: v for k, v in row.items() if k != "owner"} for row in owned])
                raw_changes[kind] = [x["position"] for x, y in zip(*arms, strict=True) if x != y]
            owners[name] = dict(wire_exact=exact_fields, usage_exact=aa["usage"] == bb["usage"],
                                changed_raw_positions=raw_changes)
        checks[order] = dict(operation=applied, owners=owners)
    return checks


def compare_tp2_selector_pair(stock, active, observer_off, contracts, *, rank):
    """Reject an observer that changes stock behavior before comparing K effects."""
    from qwen_r9700_lab.diagnostic_contract import require_sha

    observed = assess_stock_pair(stock, rank=rank)
    frozen = assess_stock_pair(observer_off, rank=rank)
    if observed["raw_by_owner"] != frozen["raw_by_owner"]:
        raise ValueError("selector observer changed frozen stock raw outputs")
    result = compare_canonical_pair(stock, active, contracts, rank=rank)
    for order, checks in result.items():
        stock_fixture = observed["fixtures"][order]
        if any(value != frozen["fixtures"][order][key]
               for key, value in stock_fixture.items() if key != "fixture_sha256"):
            raise ValueError("selector observer changed frozen stock operands or geometry")
        wires = [json.loads((root / f"{order}-wire.json").read_text())
                 for root in (observer_off, stock, active)]
        if any({k: v for k, v in wires[0][name].items() if k != "owner"}
               != {k: v for k, v in wires[1][name].items() if k != "owner"}
               for name in ("focal", "peer")):
            raise ValueError("selector observer changed frozen stock wire")
        filename = f"captures/qsa-pair-{order}-rank{rank}-selector.json"
        pair = [json.loads((root / filename).read_text()) for root in (stock, active)]
        if (any(x["rank"] != rank or x["label"] != order for x in pair)
                or pair[0]["ratio"] != pair[1]["ratio"]
                or pair[0]["cache_dtype"] != pair[1]["cache_dtype"]):
            raise ValueError("selector observer descriptor changed between arms")
        for trace, wire in zip(pair, wires[1:], strict=True):
            if set(trace["spans"]) != {x["owner"] for x in wire.values()}:
                raise ValueError("selector observer has unexpected request ownership")
        checks["selector"] = {}
        order_names = ("focal", "peer") if order == "focal-first" else ("peer", "focal")
        for name, expected_start in zip(order_names, (0, 128), strict=True):
            left, right = [trace["spans"][wire[name]["owner"]]
                           for trace, wire in zip(pair, wires[1:], strict=True)]
            for span in (left, right):
                if (span["start"], span["stop"]) != (expected_start, expected_start + 128):
                    raise ValueError("selector observer span moved")
            if require_sha(left["query_sha256"]) != require_sha(right["query_sha256"]):
                raise ValueError("canonical K changed the normalized query")
            groups = [span["compressed_groups_sha256"] for span in (left, right)]
            if pair[0]["ratio"] <= 0 or any(len(g) * pair[0]["ratio"] != 128 for g in groups):
                raise ValueError("selector observer has incomplete compressed groups")
            checks["selector"][name] = dict(
                query_exact=True,
                selected_exact=require_sha(left["selected_sha256"]) == require_sha(right["selected_sha256"]),
                changed_groups=[i for i, (a, b) in enumerate(zip(*groups, strict=True))
                                if require_sha(a) != require_sha(b)],
                compressed_groups=len(groups[0]),
                cache_dtype=pair[0]["cache_dtype"],
            )
    return result


def compare_tp2_score_pair(stock, active, observer_off, contracts, previous, *, rank):
    """Compare initialized native score rows after all prior selector gates match."""
    from qwen_r9700_lab.diagnostic_contract import require_sha

    result = compare_tp2_selector_pair(stock, active, observer_off, contracts, rank=rank)
    if result != previous:
        raise ValueError("score trace changed earlier selector, projection or output evidence")
    for order, checks in result.items():
        filename = f"captures/qsa-pair-{order}-rank{rank}-scores.json"
        traces = [json.loads((root / filename).read_text()) for root in (stock, active)]
        wires = [json.loads((root / f"{order}-wire.json").read_text()) for root in (stock, active)]
        for trace, wire in zip(traces, wires, strict=True):
            if (trace["rank"] != rank or trace["label"] != order
                    or set(trace["spans"]) != {reply["owner"] for reply in wire.values()}):
                raise ValueError("score trace does not identify the sealed rank and owners")
        checks["scores"] = {}
        for name in ("focal", "peer"):
            left, right = [trace["spans"][wire[name]["owner"]]
                           for trace, wire in zip(traces, wires, strict=True)]
            visible = left["visible"]
            if (visible != right["visible"] or len(visible) != 128 or visible[-1] != 32
                    or any(type(v) is not int or not 0 <= v <= 32 for v in visible)
                    or visible != sorted(visible)
                    or any(len(span["scores_sha256"]) != len(visible) for span in (left, right))):
                raise ValueError("score trace visible-column coverage is incomplete or changed")
            changed = [i for i, (a, b) in enumerate(zip(left["scores_sha256"],
                                                       right["scores_sha256"], strict=True))
                       if require_sha(a) != require_sha(b)]
            if any(not visible[i] for i in changed):
                raise ValueError("score trace diverged on an empty row")
            checks["scores"][name] = dict(rows=len(visible), visible_cells=sum(visible),
                                          changed_positions=changed)
    return result


def assess_tp2_score_target_fidelity(stock, active, observer_off, contracts, previous, *, rank, token_budget):
    """Compare selector and emitted-logit surfaces at the retained request histories."""
    from hashlib import sha256

    from qwen_r9700_lab.invariance_screen import TargetObservation, assess_target_fidelity, selector_budget_coverage

    from qwen_r9700_lab.natural_telemetry import emitted_target_observations

    score_checks = compare_tp2_score_pair(stock, active, observer_off, contracts, previous, rank=rank)
    prompts = [json.loads((root.parent / "prompts.json").read_text()) for root in (observer_off, stock, active)]
    if (prompts[0] != prompts[1] or prompts[0] != prompts[2]
            or set(prompts[0]) != {"focal", "peer"} or any(len(p) != 128 for p in prompts[0].values())):
        raise ValueError("QSA fidelity audit requires matching sealed prompts")

    def fingerprint(value):
        return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()

    observations = {}
    visibility = []
    ratios = set()
    for root in (stock, active):
        emitted = {}
        if rank == 0:
            lines = (root / "evidence/gdn-natural-logits-rank0.jsonl").read_text().splitlines()
            for row in map(json.loads, lines):
                emitted.setdefault(row["owner"], []).append(row)
        by_surface = {"selector": [], "visible_scores": []}
        if rank == 0:
            by_surface["emitted_logits"] = []
        for order in score_checks:
            wire = json.loads((root / f"{order}-wire.json").read_text())
            def spans(kind):
                return json.loads((root / f"captures/qsa-pair-{order}-rank{rank}-{kind}.json").read_text())["spans"]
            selector, scores = spans("selector"), spans("scores")
            if root == stock:
                metadata = json.loads((root / f"captures/qsa-pair-{order}-rank{rank}-selector.json").read_text())
                ratios.add(metadata["ratio"])
                visibility.extend(count for span in scores.values() for count in span["visible"] if count)

            for name, reply in wire.items():
                owner = reply["owner"]
                prompt = prompts[0][name]
                case = f"{order}:{name}"
                by_surface["selector"].append(TargetObservation(
                    case, "selector", fingerprint(prompt), selector[owner]["selected_sha256"]))
                span = scores[owner]
                for i, (visible, digest) in enumerate(zip(span["visible"], span["scores_sha256"], strict=True)):
                    if visible:
                        by_surface["visible_scores"].append(TargetObservation(
                            f"{case}:position{i}", "visible_scores", fingerprint(prompt[:i + 1]), digest))
                if rank == 0:
                    response = dict(usage=reply["usage"], tokens=reply["choice"]["token_ids"])
                    by_surface["emitted_logits"].extend(
                        emitted_target_observations(case, "emitted_logits", prompt, response, emitted[owner]))
        observations[root] = by_surface
    if len(ratios) != 1:
        raise ValueError("selector audit has inconsistent compression ratios")
    ratio, = ratios
    budget = selector_budget_coverage(visibility, token_budget=token_budget, compression_ratio=ratio)
    return dict(score_checks=score_checks, selector_budget=budget, target_fidelity={
        surface: assess_target_fidelity([(r.case, r.surface) for r in left], left, observations[active][surface])
        for surface, left in observations[stock].items()
    })


def compare_serving(root, frozen_wire, sealed_operation):
    """Compare a single sealed TP1 request with complete raw causal coverage."""
    from hashlib import sha256

    from qwen_r9700_lab.natural_telemetry import require_emitted_coverage

    wire = [(root / f"{arm}.json").read_bytes() for arm in ("off", "on")]
    if wire[0] != frozen_wire.read_bytes():
        raise ValueError("instrumented stock response changed from the frozen request")
    owners = [(root / f"{arm}.owner").read_text().strip() for arm in ("off", "on")]
    if len(set(owners)) != 2 or any(not owner for owner in owners):
        raise ValueError("raw comparison requires distinct request owners")
    responses = []
    for body in wire:
        data = json.loads(body)
        responses.append(dict(tokens=data["choice"]["token_ids"], usage=data["usage"]))
    operation = json.loads((root / "captures/qsa-fresh-canonical-result.json").read_text())
    contract = json.loads(sealed_operation.read_text())
    if operation["verified"] != contract:
        raise ValueError("raw comparison did not observe the sealed QSA intervention")
    if "canonical_k" in contract:
        if (operation.get("mode") != "k-only" or operation["changed_q"] != 0
                or not operation["changed_k"]
                or operation["stock_q_sha256"] != operation["applied_q_sha256"]
                or operation["applied_k_sha256"] != contract["canonical_k"]):
            raise ValueError("raw comparison did not observe an isolated K change")
    streams = {}
    for kind in ("head", "logits"):
        journal = root / f"evidence/gdn-natural-{kind}-rank0.jsonl"
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        arms = [[{k: v for k, v in row.items() if k != "owner"} for row in rows
                 if row["owner"] == owner] for owner in owners]
        if sum(map(len, arms)) != len(rows):
            raise ValueError("unowned rows in the TP1 journal")
        comparison = []
        for response, arm in zip(responses, arms, strict=True):
            count = require_emitted_coverage(response, arm)
            first = response["usage"]["prompt_tokens"] - 1
            if [row["position"] for row in arm] != list(range(first, first + count)):
                raise ValueError("eager single-request journal has missing or duplicate positions")
            comparison.append(count)
        changes = [left["position"] for left, right in zip(*arms, strict=True) if left != right]
        streams[kind] = dict(emitted_coverage=comparison, exact=not changes, changed_positions=changes,
                             journal_sha256=sha256(journal.read_bytes()).hexdigest())
    return dict(exact_visible_response=wire[0] == wire[1], operation=operation, streams=streams,
                response_sha256=[sha256(body).hexdigest() for body in wire])


if __name__ == "__main__":
    import sys

    print(json.dumps(inspect(*map(Path, sys.argv[1:])), indent=2))
