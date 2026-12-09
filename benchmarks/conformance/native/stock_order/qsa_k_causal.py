"""Diagnostic-only one-row K substitution with frozen operand custody."""

from hashlib import sha256
import json
import os
from pathlib import Path


def authenticate_row(mapping, owner, row, position, *, expected_position=10903):
    if mapping.get(row) != (owner, position) or position != expected_position:
        raise ValueError("K oracle substitution row lacks logical custody")


def substitute(indexer, hidden, raw_k):
    if os.getenv("RADIANCE_QSA_K_CAUSAL") != "1" or indexer.layer_id != 7:
        return raw_k

    import torch
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture

    scope = capture()
    if scope is None:
        return raw_k
    _, owner, focal, _ = scope
    row = focal - 71
    authenticate_row(get_forward_context().radiance_gdn_prefill_rows, owner, row, 10903)
    if tuple(hidden.shape) not in ((2846, 2048), (2853, 2048)) or raw_k.shape != (len(hidden), 128):
        raise ValueError("unexpected K causal descriptor")
    rank = torch.distributed.get_rank()
    label = "later-peer" if len(hidden) == 2853 else "baseline"
    manifest = json.loads((Path(__file__).parent / "qsa-k-causal-manifest.json").read_text())
    frozen = manifest[str(rank)][label]

    def digest(value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return sha256(data).hexdigest()

    if digest(hidden[row]) != frozen["input"] or digest(raw_k[row]) != frozen["stock"]:
        raise ValueError("K causal input or unmodified stock output drifted")
    reference = indexer.index_qk_proj(hidden[row:row + 1])[0][0, 512:]
    if digest(reference) != frozen["reference"]:
        raise ValueError("one-row K differs from the retained independently rounded reference")
    result = raw_k.clone()
    result[row].copy_(reference)
    path = Path(f"/width-layer-captures/qsa-k-causal-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, row=row, position=10903, packed=len(hidden),
                              changed=frozen["stock"] != frozen["reference"])), file=out)
    return result


def substitute_selector_pair(indexer, hidden, raw_q, raw_k):
    """Use sealed one-row references at only the two authenticated layer-11 sites."""
    if os.getenv("RADIANCE_QSA_SELECTOR_PAIR_CAUSAL") != "1" or indexer.layer_id != 11:
        return raw_q, raw_k

    import torch
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture

    scope = capture(focal_position=11513)
    if scope is None:
        return raw_q, raw_k
    _, owner, focal, _ = scope
    layer = indexer.index_qk_proj
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or tuple(layer.weight.shape) != (640, 2048)
            or hidden.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16
            or not hidden.is_contiguous() or not layer.weight.is_contiguous()
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or layer.bias is not None
            or raw_q.shape != (len(hidden), 512) or raw_k.shape != (len(hidden), 128)):
        raise ValueError("unexpected paired QSA causal descriptor")

    def digest(value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return sha256(data).hexdigest()

    rank = torch.distributed.get_rank()
    manifest = json.loads((Path(__file__).parent / "qsa-selector-pair-manifest.json").read_text())
    frozen = manifest[str(rank)][str(len(hidden))]
    owners = get_forward_context().radiance_gdn_prefill_rows
    key_only = os.getenv("RADIANCE_QSA_SELECTOR_PAIR_KEY_ONLY") == "1"
    results = []
    records = []
    for name, position, output, shard in (
        ("query", 11513, raw_q, slice(0, 512)),
        ("key", 11487, raw_k, slice(512, 640)),
    ):
        row = focal - (11513 - position)
        authenticate_row(owners, owner, row, position, expected_position=position)
        expected = frozen[name]
        if (row != expected["row"] or digest(hidden[row]) != expected["input"]
                or digest(output[row]) != expected["stock"]
                or digest(layer.weight[shard]) != expected["weight"]):
            raise ValueError(f"QSA causal {name} operands or stock output drifted")
        reference = layer(hidden[row:row + 1])[0][0, shard]
        if digest(reference) != expected["reference"]:
            raise ValueError(f"QSA causal {name} disagrees with independently rounded reference")
        apply = not key_only or name == "key"
        if apply:
            result = output.clone()
            result[row].copy_(reference)
        else:
            result = output
        results.append(result)
        record = dict(target=name, row=row, position=position, packed=len(hidden),
                      changed=expected["stock"] != expected["reference"],
                      stock=expected["stock"], reference=expected["reference"])
        if key_only:
            record["applied"] = apply
            record["realized_sha256"] = digest(result[row])
        records.append(record)
    path = Path(f"/width-layer-captures/qsa-selector-pair-causal-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, records=records)), file=out)
    return tuple(results)


def substitute_selector_span(indexer, hidden, raw_q, raw_k):
    """Replay the frozen full-span reference for one sealed request."""
    if os.getenv("RADIANCE_QSA_SELECTOR_SPAN_CAUSAL") != "1" or indexer.layer_id != 11:
        return raw_q, raw_k

    import torch
    import torch.nn.functional as F
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture

    scope = capture(focal_position=11513)
    if scope is None:
        return raw_q, raw_k
    _, owner, focal, _ = scope
    first_position, span = 10880, 1424
    first = focal - (11513 - first_position)
    end = first + span
    layer = indexer.index_qk_proj
    weight = layer.weight
    if (tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or raw_q.shape != (len(hidden), 512) or raw_k.shape != (len(hidden), 128)
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not (0 <= first < end <= len(hidden))
            or span * hidden.shape[1] * 8 > 32 * 1024**2):
        raise ValueError("unexpected full-span selector causal descriptor")

    owners = get_forward_context().radiance_gdn_prefill_rows
    for offset in range(span):
        position = first_position + offset
        authenticate_row(owners, owner, first + offset, position, expected_position=position)

    def fingerprint(value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy()
        return sha256(data.tobytes()).hexdigest()

    def row_fingerprints(value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy()
        return [sha256(row.tobytes()).hexdigest() for row in data]

    rank = torch.distributed.get_rank()
    manifest = json.loads((Path(__file__).parent / "qsa-selector-span-manifest.json").read_text())
    expected = manifest[str(rank)][str(len(hidden))]
    operands = {name: row_fingerprints(value[first:end])
                for name, value in (("input", hidden), ("raw-q", raw_q), ("raw-k", raw_k))}
    if (expected["first_row"] != first or operands != expected["operands"]
            or fingerprint(weight[:512]) != expected["query_weight"]
            or fingerprint(weight[512:]) != expected["key_weight"]):
        raise ValueError("full-span selector operands drifted from the frozen stock receipt")

    if os.getenv("RADIANCE_QSA_SELECTOR_SPAN_RETAIN_PANEL") == "1":
        path = Path(f"/width-layer-captures/qsa-private-panel-rank{rank}-m{len(hidden)}.pt")
        _retain_private_projection_panel(path, hidden, raw_q[first:end], raw_k[first:end])

    direct = os.getenv("RADIANCE_QSA_SELECTOR_SPAN_DIRECT_ROUND") == "1"
    mhm_mode = os.getenv("RADIANCE_QSA_MHM_CAUSAL")
    key_only = os.getenv("RADIANCE_QSA_SELECTOR_SPAN_KEY_ONLY") == "1"
    if key_only and (not direct or mhm_mode is not None):
        raise ValueError("K-only span requires the independently rounded reference")
    digest = expected["reference"]
    wrong_row_rejected = None
    if mhm_mode is not None:
        from bf16_dual_wmma_prefill import launch

        if mhm_mode not in ("noop", "apply") or not direct or not weight.is_contiguous():
            raise ValueError("invalid sealed MHM diagnostic mode")
        try:
            authenticate_row(owners, owner, first + 1, first_position, expected_position=first_position)
        except ValueError:
            wrong_row_rejected = True
        else:
            raise ValueError("MHM wrong-row negative control unexpectedly passed")
        implementation = "mhm_group2"
        digest = expected["mhm_group2"]
        rows = hidden[first:end].contiguous()
        reference = torch.empty((span, weight.shape[0]), device=rows.device, dtype=rows.dtype)
        launch("group2", rows, weight, reference, 64)
    elif os.getenv("RADIANCE_QSA_SELECTOR_SPAN_BF16_PRODUCTS") == "1":
        from qsa_group_producer import static_bf16_projection

        if not direct or not hidden.is_contiguous() or not weight.is_contiguous():
            raise ValueError("native QSA substitution requires the sealed direct-rounding contract")
        implementation = "static_bf16_products"
        project = static_bf16_projection(weight)
        reference = torch.cat([project(chunk) for chunk in hidden[first:end].split(32)])
    else:
        implementation = "cpu_direct_round" if direct else "historical_cast"
        reference = F.linear(hidden[first:end].detach().cpu().double(), weight.detach().cpu().double())
        if direct:
            from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16

            reference = round_fp64_to_bf16(reference)
        else:
            reference = reference.to(torch.bfloat16)
    if fingerprint(reference) != digest:
        raise ValueError("full-span selector reference digest drifted")
    q_ref, k_ref = reference.split((512, 128), dim=-1)
    result = []
    changes = {}
    for name, value, corrected in (("query", raw_q, q_ref), ("key", raw_k, k_ref)):
        stock = value[first:end].detach().cpu().contiguous().view(torch.int16)
        differs = stock != corrected.detach().cpu().contiguous().view(torch.int16)
        changes[name] = (differs.any(dim=1).nonzero().flatten() + first_position).tolist()
        if mhm_mode != "noop":
            if key_only and name == "query":
                result.append(value)
            else:
                fixed = value.clone()
                fixed[first:end].copy_(corrected)
                result.append(fixed)
    path = Path(f"/width-layer-captures/qsa-selector-span-causal-rank{rank}.jsonl")
    evidence = dict(owner=owner, first=first_position, span=span,
                    reference=expected["reference"], output_digest=digest,
                    implementation=implementation, mhm_mode=mhm_mode,
                    wrong_row_rejected=wrong_row_rejected, changes=changes)
    if key_only:
        evidence.update(key_only=True, query_preserved=result[0] is raw_q,
                        query_sha256=fingerprint(raw_q[first:end]),
                        key_sha256=fingerprint(result[1][first:end]),
                        reference_key_sha256=fingerprint(k_ref))
    with path.open("a") as out:
        print(json.dumps(evidence), file=out)
    return (raw_q, raw_k) if mhm_mode == "noop" else tuple(result)


def substitute_selector_key_rows(indexer, hidden, raw_k):
    """Apply the directly rounded reference at three sealed layer-15 key rows."""
    mode = os.getenv("RADIANCE_QSA_SELECTOR_KEY_ROWS")
    if mode is None or indexer.layer_id != 15:
        return raw_k

    import torch
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture
    from qwen_r9700_lab.linear_policy_evidence import (
        exact_dot_rounds_to_bf16,
        fp64_bf16_reference,
    )

    focal_position = 11304
    scope = capture(focal_position=focal_position)
    if scope is None:
        return raw_k
    _, owner, focal, _ = scope
    layer = indexer.index_qk_proj
    weight = layer.weight
    if (mode not in ("noop", "apply")
            or tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or raw_k.shape != (len(hidden), 128) or tuple(weight.shape) != (640, 2048)
            or layer.bias is not None or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or any(t.dtype != torch.bfloat16 for t in (hidden, raw_k, weight))
            or not hidden.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("unexpected layer-15 K causal descriptor")

    def digest(value):
        data = value.detach().cpu().contiguous().view(torch.uint8).numpy()
        return sha256(data.tobytes()).hexdigest()

    rank = torch.distributed.get_rank()
    manifest = json.loads((Path(__file__).parent / "layer15-causal-inputs.json").read_text())
    shard = weight[512:].detach().cpu()
    expected = manifest["ranks"][str(rank)][str(len(hidden))]
    if (manifest["position"] != focal_position or digest(shard) != manifest["key_weight"]
            or set(expected) != {"10994", "11049", "11300"}):
        raise ValueError("sealed layer-15 K descriptor drifted")

    owners = get_forward_context().radiance_gdn_prefill_rows
    result = raw_k.clone() if mode == "apply" else raw_k
    receipts = []
    for key, hashes in expected.items():
        position = int(key)
        row = focal - (focal_position - position)
        if not 0 <= row < len(hidden):
            raise ValueError("sealed layer-15 K row is out of range")
        authenticate_row(owners, owner, row, position, expected_position=position)
        try:
            authenticate_row(owners, owner, row + 1, position, expected_position=position)
        except ValueError:
            pass
        else:
            raise ValueError("layer-15 K wrong-row control unexpectedly passed")
        cpu_input = hidden[row].detach().cpu()
        stock = raw_k[row].detach().cpu()
        if digest(cpu_input) != hashes["input"] or digest(stock) != hashes["stock"]:
            raise ValueError("layer-15 K operand or stock output drifted")

        reference = fp64_bf16_reference(cpu_input, shard, direct=True)
        differences = (stock.view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
        checked = sorted(set(differences).union((0, 31, 63, 127)))
        if not all(exact_dot_rounds_to_bf16(cpu_input, shard[i], reference[i]) for i in checked):
            raise ValueError("layer-15 K reference failed independent midpoint adjudication")
        if mode == "apply":
            result[row].copy_(reference)
        receipts.append(dict(position=position, physical_row=row, input=hashes["input"],
                             stock=hashes["stock"], reference=digest(reference),
                             changed_columns=differences, independently_checked=checked,
                             wrong_row_rejected=True))
    path = Path(f"/width-layer-captures/qsa-selector-key-rows-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, rank=rank, mode=mode, packed=len(hidden),
                              weight=manifest["key_weight"], rows=receipts)), file=out)
    return result


def substitute_layer15_selector_span(indexer, hidden, raw_q, raw_k):
    """Apply an independently checked, sealed full-span projection reference."""
    if os.getenv("RADIANCE_QSA_LAYER15_SPAN") != "1" or indexer.layer_id != 15:
        return raw_q, raw_k

    import torch
    from vllm.forward_context import get_forward_context

    from prefill_selector_receipt import capture
    from qwen_r9700_lab.linear_policy_evidence import exact_dot_rounds_to_bf16, round_fp64_to_bf16

    focal_position = 11428
    scope = capture(focal_position=focal_position)
    if scope is None:
        return raw_q, raw_k
    _, owner, focal, _ = scope
    layer = indexer.index_qk_proj
    weight = layer.weight
    rank = torch.distributed.get_rank()
    manifest = json.loads((Path(__file__).parent / "layer15-span-manifest.json").read_text())
    first_position, span = manifest["first"], manifest["span"]
    first = focal - (focal_position - first_position)
    end = first + span
    if (manifest["layer"] != 15 or (first_position, span) != (10880, 1424)
            or tuple(hidden.shape) not in ((2846, 2048), (2853, 2048))
            or raw_q.shape != (len(hidden), 512) or raw_k.shape != (len(hidden), 128)
            or tuple(weight.shape) != (640, 2048) or layer.bias is not None
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            or any(t.dtype != torch.bfloat16 for t in (hidden, raw_q, raw_k, weight))
            or not hidden.is_contiguous() or not weight.is_contiguous()
            or not 0 <= first < end <= len(hidden) or span * hidden.shape[1] * 8 > 32 * 1024**2):
        raise ValueError("unexpected layer-15 selector span descriptor")

    owners = get_forward_context().radiance_gdn_prefill_rows
    for offset in range(span):
        position = first_position + offset
        authenticate_row(owners, owner, first + offset, position, expected_position=position)
    try:
        authenticate_row(owners, owner, first + 1, first_position, expected_position=first_position)
    except ValueError:
        pass
    else:
        raise ValueError("layer-15 span wrong-row control unexpectedly passed")

    def bytes_view(value):
        return value.detach().cpu().contiguous().view(torch.uint8).numpy()

    def rows_digest(value):
        hashes = (sha256(row.tobytes()).hexdigest() for row in bytes_view(value))
        return sha256("".join(hashes).encode("ascii")).hexdigest()

    expected = manifest["ranks"][str(rank)][str(len(hidden))]
    stock = {"input": hidden[first:end], "raw-q": raw_q[first:end], "raw-k": raw_k[first:end]}
    actual = {name: rows_digest(value) for name, value in stock.items()}
    if (expected["first_row"] != first or expected["rows"] != actual
            or sha256(bytes_view(weight).tobytes()).hexdigest() != manifest["weight"]):
        raise ValueError("layer-15 projection differs from frozen stock operands")

    if os.getenv("RADIANCE_QSA_LAYER15_PRIVATE_PANEL") == "1":
        path = Path(f"/width-layer-captures/qsa-private-panel-rank{rank}-m{len(hidden)}.pt")
        _retain_private_projection_panel(path, hidden, stock["raw-q"], stock["raw-k"])

    cpu_input = stock["input"].detach().cpu()
    cpu_weight = weight.detach().cpu()
    reference = round_fp64_to_bf16(cpu_input.double() @ cpu_weight.double().T)
    corrected = reference.split((512, 128), dim=-1)
    result, changes = [], {}
    checked_count = 0
    for name, original, fixed, column_start in (
        ("raw-q", raw_q, corrected[0], 0), ("raw-k", raw_k, corrected[1], 512),
    ):
        differences = stock[name].detach().cpu().contiguous().view(torch.int16) != fixed.contiguous().view(torch.int16)
        changes[name] = dict(rows=int(differences.any(dim=1).sum()), words=int(differences.sum()))
        disputed = differences.nonzero().tolist()
        stride = max(1, len(disputed) // 8)
        checked = {(0, 0), (span // 2, fixed.shape[1] - 1), (span - 1, 0)}
        checked.update(tuple(pair) for pair in disputed[::stride][:8])
        for row, col in sorted(checked):
            if not exact_dot_rounds_to_bf16(cpu_input[row], cpu_weight[column_start + col], fixed[row, col]):
                raise ValueError("layer-15 span reference failed exact midpoint adjudication")
        checked_count += len(checked)
        updated = original.clone()
        updated[first:end].copy_(fixed)
        result.append(updated)

    path = Path(f"/width-layer-captures/qsa-layer15-span-rank{rank}.jsonl")
    with path.open("a") as out:
        print(json.dumps(dict(owner=owner, rank=rank, packed=len(hidden), first=first_position, span=span,
                              reference=sha256(bytes_view(reference).tobytes()).hexdigest(),
                              stock=actual, changes=changes, independently_checked=checked_count,
                              wrong_row_rejected=True)), file=out)
    return tuple(result)



def _retain_private_projection_panel(path, hidden, raw_q, raw_k):
    """Retain one size-bounded synthetic operand panel per rank and geometry."""
    import torch

    tensors = {"hidden": hidden, "raw_q": raw_q, "raw_k": raw_k}
    if sum(value.numel() * value.element_size() for value in tensors.values()) > 16 * 1024**2:
        raise ValueError("private projection operands exceed capture bound")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # The caller authenticated the focal inputs and stock outputs for this
        # geometry. The first packed peer arrangement remains the comparison.
        return
    try:
        with os.fdopen(fd, "wb") as out:
            torch.save({name: value.detach().cpu().contiguous().clone()
                        for name, value in tensors.items()}, out)
    except Exception:
        path.unlink(missing_ok=True)
        raise
