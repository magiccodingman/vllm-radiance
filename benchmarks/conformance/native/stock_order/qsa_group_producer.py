"""Record only fingerprints around one authenticated compressed-key producer."""

from hashlib import sha256
import json
import os
from pathlib import Path


def record(indexer, stage, *tensors, metadata=None, first_positions=None):
    if os.getenv("RADIANCE_QSA_GROUP_PRODUCER") != "1":
        return
    layer = int(os.getenv("RADIANCE_QSA_GROUP_PRODUCER_LAYER", "7"))
    if indexer.layer_id != layer:
        return

    import torch
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture

    focal_position = int(os.getenv("RADIANCE_QSA_GROUP_PRODUCER_FOCAL", "10974"))
    group_start = int(os.getenv("RADIANCE_QSA_GROUP_PRODUCER_START", "10900"))
    if not 0 <= group_start <= focal_position - 3 or group_start % 4:
        raise ValueError("invalid QSA producer group coordinates")
    scope = capture(focal_position=focal_position)
    if scope is None:
        return
    _, owner, focal, _ = scope
    mapping = get_forward_context().radiance_gdn_prefill_rows
    start = focal - (focal_position - group_start)
    end = start + 3
    if start < 0 or any(mapping.get(start + i) != (owner, group_start + i) for i in range(4)):
        raise ValueError("compressed-key producer rows do not match the authenticated owner")
    if metadata is not None:
        raw, compressed = metadata
        if (raw.logical_positions[start:end + 1].tolist() != list(range(group_start, group_start + 4))
                or len(set(raw.token_to_req[start:end + 1].tolist())) != 1
                or int(compressed.slot_mapping[end]) < 0):
            raise ValueError("compressed-key producer metadata changed")
    indices = range(start, end + 1) if stage == "projection" else ((focal,) if stage == "query-projection" else (end,))
    hashes = []
    for tensor in tensors:
        hashes.append([
            sha256(tensor[i].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for i in indices
        ])
    rank = torch.distributed.get_rank()
    receipt = dict(owner=owner, rank=rank, stage=stage, hashes=hashes, start=start, end=end)
    if stage == "projection" and os.getenv("RADIANCE_QSA_K_REFERENCE") == "1":
        hidden, serving = tensors
        layer = indexer.index_qk_proj
        weight = layer.weight
        if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
                or tuple(weight.shape) != (640, 2048) or layer.bias is not None
                or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16):
            raise ValueError("unexpected QSA K reference descriptor")
        packed = layer(hidden)[0][end, 512:].detach().cpu()
        one = layer(hidden[end:end + 1])[0][0, 512:].detach().cpu()
        exact64 = hidden[end].detach().cpu().double() @ weight[512:].detach().cpu().double().T
        reference = exact64.to(torch.bfloat16)
        sliced = serving[end].detach().cpu()
        values = {"packed": packed, "one": one, "rounded_fp64": reference, "sliced": sliced}
        receipt["k_reference"] = {
            name: dict(sha256=sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                       different_from_fp64=int((value.view(torch.int16) != reference.view(torch.int16)).sum()))
            for name, value in values.items()
        }
    if stage in ("projection", "query-projection") and os.getenv("RADIANCE_QSA_PRODUCER_CANONICAL") == "1":
        receipt["canonical"] = compare_producer_projection(
            indexer, *tensors, row=focal if stage == "query-projection" else end,
            query=stage == "query-projection",
        )
    if first_positions is not None:
        receipt["first_positions"] = first_positions[end].tolist()
    path = Path(f"/width-layer-captures/qsa-group-producer-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(receipt), file=out)


def compare_producer_projection(indexer, hidden, serving, *, row, query):
    """Screen an isolated descriptor under stock and exact arithmetic controls."""
    import torch
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    from qwen_r9700_lab.linear_policy_evidence import compare_linear_policies, fp64_bf16_reference

    layer = indexer.index_qk_proj
    weight = layer.weight
    section = slice(0, 512) if query else slice(512, 640)
    width = section.stop - section.start
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or not weight.is_contiguous()
            or tuple(serving.shape) != (hidden.shape[0], width)
            or not 0 <= row < hidden.shape[0]):
        raise ValueError("unqualified QSA projection descriptor")

    focal = hidden[row:row + 1]
    shard = weight[section]
    stock_native = layer(focal)[0][0, section]
    canonical_one = linear_batch_invariant(focal, shard)[0]
    canonical_packed = linear_batch_invariant(hidden, shard)[row]
    reference = fp64_bf16_reference(focal[0], shard)
    metrics = compare_linear_policies(
        reference=reference, stock_target=stock_native,
        policies={"stock": (stock_native, serving[row]),
                  "canonical": (canonical_one, canonical_packed)},
    )
    fingerprints = {}
    for name, value in (("weight", shard), ("stock_one", stock_native),
                        ("stock_packed", serving[row]), ("reference", reference),
                        ("canonical_one", canonical_one), ("canonical_packed", canonical_packed)):
        data = value.detach().contiguous().view(torch.uint8).cpu()
        fingerprints[name] = sha256(data.numpy().tobytes()).hexdigest()
    return dict(row=row, geometry=list(hidden.shape), metrics=metrics, sha256=fingerprints)


def record_projection_panel(indexer, hidden, raw_q, raw_k):
    """Fingerprint projection inputs and outputs over the sealed synthetic request."""
    if os.getenv("RADIANCE_QSA_PROJECTION_PANEL") != "1":
        return
    selected_layer = int(os.getenv("RADIANCE_QSA_PROJECTION_PANEL_LAYER", "11"))
    if indexer.layer_id != selected_layer:
        return

    import torch
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture

    scope = capture(focal_position=11513)
    if scope is None:
        return
    _, owner, focal, _ = scope
    first_position, last_position = 10880, 12303
    span = last_position - first_position + 1
    first_row = focal - (11513 - first_position)
    mapping = get_forward_context().radiance_gdn_prefill_rows
    if not 0 <= first_row <= len(hidden) - span or any(
        mapping.get(first_row + offset) != (owner, first_position + offset)
        for offset in range(span)
    ):
        raise ValueError("projection panel is not aligned with the exact restored request")
    fingerprints = {}
    for name, value, width in (("input", hidden, 2048), ("raw-q", raw_q, 512), ("raw-k", raw_k, 128)):
        if (tuple(value.shape) != (len(hidden), width) or value.dtype != torch.bfloat16
                or span * width * value.element_size() > 8 * 1024 * 1024):
            raise ValueError(f"projection panel has unexpected {name} layout or size")
        host = value.narrow(0, first_row, span).detach().contiguous().view(torch.uint8).cpu().numpy()
        fingerprints[name] = [sha256(row.tobytes()).hexdigest() for row in host]

    if os.getenv("RADIANCE_QSA_PRIVATE_PROJECTION_PANEL") == "1":
        from qsa_k_causal import _retain_private_projection_panel

        rank = torch.distributed.get_rank()
        path = Path(f"/width-layer-captures/qsa-private-panel-rank{rank}-m{len(hidden)}.pt")
        _retain_private_projection_panel(path, hidden, raw_q[first_row:first_row + span],
                                         raw_k[first_row:first_row + span])

    if os.getenv("RADIANCE_QSA_PACKED_PRECISION_SCREEN") == "1":
        screen_projection_panel(indexer, hidden, raw_q, raw_k, first_row, span, owner)
    if os.getenv("RADIANCE_QSA_BF16_PRODUCTS_SCREEN") == "1":
        screen_bf16_products(indexer, hidden, first_row, span, owner)
    if os.getenv("RADIANCE_QSA_MHM_SCREEN") == "1":
        from mhm_live_qsa import screen_qsa

        screen_qsa(indexer, hidden, first_row, span, owner)
    if os.getenv("RADIANCE_QSA_SELECTIVE_PRECISION_SCREEN") == "1":
        screen_selective_projection(indexer, hidden, first_row, owner)

    rank = torch.distributed.get_rank()
    path = Path(f"/width-layer-captures/qsa-projection-panel-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, rank=rank, layer=selected_layer, first=first_position,
                              last=last_position, first_row=first_row, fingerprints=fingerprints)), file=out)


def screen_projection_panel(indexer, hidden, raw_q, raw_k, first, span, owner):
    """Compare ordinary FP32 and fixed Triton accumulation with independent FP64."""
    import torch
    import torch.nn.functional as F
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, warm_gpu_median_ms

    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or not weight.is_contiguous() or span != 1424):
        raise ValueError("packed numerical screen exceeded the qualified descriptor")

    # A single FP64 CPU reference on the restored request. It has no GPU scratch
    # and does not rerun the model or write to serving tensors.
    inputs = hidden[first:first + span].detach().cpu().double()
    fp64 = F.linear(inputs, weight.detach().cpu().double())
    reference = round_fp64_to_bf16(fp64)
    historical = fp64.to(torch.bfloat16)
    changed = reference.view(torch.int16) != historical.view(torch.int16)
    rounding_differences = {
        "query": int(changed[:, :512].sum()), "key": int(changed[:, 512:].sum()),
    }
    del fp64, historical, changed
    del inputs

    def stock():
        return layer(hidden)[0]

    def fp32():
        return F.linear(hidden.float(), weight.float()).to(torch.bfloat16)

    def invariant():
        return torch.cat((linear_batch_invariant(hidden, weight[:512]),
                          linear_batch_invariant(hidden, weight[512:])), dim=-1)

    results = {}
    native = torch.cat((raw_q[first:first + span], raw_k[first:first + span]), dim=-1).cpu()
    for name, operation in (("stock", stock), ("fp32", fp32), ("invariant", invariant)):
        result = operation()[first:first + span].detach().cpu().contiguous()
        if name == "stock" and not torch.equal(result.view(torch.int16), native.view(torch.int16)):
            raise ValueError("replayed packed stock differs from the serving projection")
        parts = {}
        for label, section in (("query", slice(0, 512)), ("key", slice(512, 640))):
            actual = result[:, section].contiguous()
            expected = reference[:, section].contiguous()
            bad = actual.view(torch.int16) != expected.view(torch.int16)
            parts[label] = dict(
                differing_values=int(bad.sum()),
                differing_positions=(bad.any(dim=1).nonzero().flatten() + 10880).tolist(),
                value_sha256=sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest(),
            )
        results[name] = dict(parts=parts, median_operation_ms=warm_gpu_median_ms(operation))

    rank = torch.distributed.get_rank()
    path = Path(f"/width-layer-captures/qsa-projection-precision-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, rank=rank, span=span, geometry=list(hidden.shape),
                              float32_mode=torch.get_float32_matmul_precision(),
                              direct_rounding_differences=rounding_differences,
                              reference_sha256=sha256(reference.view(torch.uint8).numpy().tobytes()).hexdigest(),
                              results=results), allow_nan=False), file=out)


def screen_selective_projection(indexer, hidden, first, owner):
    """Screen a small mixed set of known divergences and nearby comparison rows."""
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import partitioned_projection, warm_gpu_median_ms

    positions = (
        10880, 10888, 10889, 10907, 10911, 10912, 10983, 11005,
        11108, 11109, 11196, 11230, 11231, 11337, 11341, 11366,
        11444, 11486, 11487, 11488, 11512, 11513, 11514, 11700,
        11828, 11831, 11956, 11959, 11975, 11976, 11977, 12303,
    )
    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"):
        raise ValueError("unexpected selective projection descriptor")
    rows = hidden[[first + position - 10880 for position in positions]]
    reference = F.linear(rows.cpu().double(), weight.cpu().double()).to(torch.bfloat16)
    estimate, selective = partitioned_projection(weight, temporary_limit=16 * 1024**2)
    chosen, uncertain = selective(rows)
    reverse, reverse_uncertain = selective(rows.flip(0))
    half, half_uncertain = selective(rows[:16])

    def changes(value, expect):
        diff = value.cpu().contiguous().view(torch.int16) != expect.contiguous().view(torch.int16)
        return dict(query=int(diff[:, :512].sum()), key=int(diff[:, 512:].sum()))

    rank = torch.distributed.get_rank()
    result = dict(
        owner=owner, rank=rank, geometry=list(hidden.shape), positions=positions,
        partition_only=changes(estimate(rows).to(torch.bfloat16), reference),
        selective=changes(chosen, reference),
        reversed=changes(reverse.flip(0), reference),
        half=changes(half, reference[:16]),
        exact_reverse=changes(reverse.flip(0), chosen.cpu()),
        exact_half=changes(half, chosen[:16].cpu()),
        uncertain=[uncertain, reverse_uncertain, half_uncertain],
        timings_ms=dict(stock=warm_gpu_median_ms(lambda: layer(rows)[0]),
                        partitioned=warm_gpu_median_ms(lambda: estimate(rows).to(torch.bfloat16)),
                        selective=warm_gpu_median_ms(lambda: selective(rows))),
        candidate_sha256=sha256(chosen.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
        reference_sha256=sha256(reference.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
    )
    if os.getenv("RADIANCE_QSA_SELECTIVE_GATHER_AB") == "1":
        alternatives = {}
        for gather in (128, 512):
            _, candidate = partitioned_projection(
                weight, temporary_limit=16 * 1024**2, gather_rows=gather,
            )
            value, count = candidate(rows)
            reversed_value, _ = candidate(rows.flip(0))
            half_value, _ = candidate(rows[:16])
            alternatives[gather] = dict(
                exact=changes(value, reference),
                exact_reverse=changes(reversed_value.flip(0), reference),
                exact_half=changes(half_value, reference[:16]),
                exact_to_narrow=changes(value, chosen.cpu()),
                uncertain=count, warmed_ms=warm_gpu_median_ms(lambda: candidate(rows)),
            )
        result["gather_alternatives"] = alternatives
    path = Path(f"/width-layer-captures/qsa-projection-selective-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(result, allow_nan=False), file=out)


def screen_bf16_products(indexer, hidden, first, span, owner):
    """Evaluate the selected operator on the authenticated full QSA prefill span."""
    import torch
    import torch.nn.functional as F

    from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16, warm_gpu_median_ms
    from verifier_projection_panel import assess_graph

    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048)) or span != 1424
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("unexpected QSA BF16 partial-product descriptor")
    rows = hidden.narrow(0, first, span)
    cpu_weight = weight.detach().cpu().double()

    def exact(inputs):
        return round_fp64_to_bf16(F.linear(inputs.detach().cpu().double(), cpu_weight))

    def bits(value):
        return value.detach().cpu().contiguous().view(torch.int16)

    def fingerprint(value):
        return sha256(bits(value).numpy().tobytes()).hexdigest()

    reference = exact(rows)
    candidate = static_bf16_projection(weight)

    cells = []
    for width in (16, 32):
        result = torch.cat([candidate(chunk) for chunk in rows.split(width)])
        bad = bits(result) != bits(reference)
        cells.append(dict(width=width, value_sha256=fingerprint(result),
                          query_errors=int(bad[:, :512].sum()), key_errors=int(bad[:, 512:].sum())))
    def graph_reference(inputs):
        return exact(inputs).to(inputs.device)

    probe = rows[288:320]
    graph = assess_graph(probe, reference[288:320].to(probe.device), graph_reference, candidate)
    rank = torch.distributed.get_rank()
    path = Path(f"/width-layer-captures/qsa-bf16-products-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, rank=rank, span=span, geometry=list(hidden.shape),
                              reference_sha256=fingerprint(reference), cells=cells, graph=graph,
                              isolated_m32_ms=warm_gpu_median_ms(lambda: candidate(probe))),
                         allow_nan=False), file=out)



def static_bf16_projection(weight):
    """Build the bounded QSA diagnostic operator shared by the screen and replay."""
    from bf16_partials_device import partial_products
    from qwen_r9700_lab.linear_policy_evidence import partitioned_projection
    from selective_fp64_device import reround_masked, round_interval, sum_partitions

    _, static = partitioned_projection(
        weight, direct=True, interval_round=round_interval, masked_recompute=reround_masked,
        sum_partials=sum_partitions, bf16_products=True, partial_product=partial_products,
        temporary_limit=16 * 1024**2,
    )

    def candidate(inputs):
        return static(inputs)[0]

    return candidate
