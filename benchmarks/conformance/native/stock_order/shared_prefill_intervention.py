"""Sealed causal replay of the shared-expert down projection and scalar gate."""
from hashlib import sha256
import json
import re
from pathlib import Path
import sys

ROOT = Path("/width-layer-captures")
SITES = {"down": ("activation", (2048, 512)), "shared-gate": ("input", (1, 2048))}


def seal(model, captures, evidence):
    import torch

    from qsa_exact_operation_panel import digest
    from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection
    from tp1_projection_screen import read_projection_weight

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    reference = json.loads(evidence.read_text())
    contracts = {}
    for order in ("focal-first", "focal-last"):
        operations = {}
        for name, (input_stage, shape) in SITES.items():
            expected = reference["independent"][name]
            weight = read_projection_weight(model, index, expected["weight_key"])
            if tuple(weight.shape) != shape or digest(weight) != expected["weight_sha256"]:
                raise ValueError("shared causal weight did not reproduce the frozen descriptor")

            def load(stage):
                filename = f"qsa-pair-{order}-shared-{stage}.pt"
                path = captures / filename
                if (not 0 < path.stat().st_size < 2 * 1024**2 or path.stat().st_mode & 0o077
                        or sha256(path.read_bytes()).hexdigest() != reference["fixture_sha256"][filename]):
                    raise ValueError("shared causal fixture failed custody")
                return torch.load(path, weights_only=True, map_location="cpu")

            x, stock = load(input_stage), load(name)
            output, audit = certify_fp64_bf16_projection(x, weight)
            if audit["failed_coordinates"]:
                raise ValueError("shared causal reference failed independent certification")
            operations[name] = dict(input_sha256=digest(x), stock_sha256=digest(stock),
                                    weight_sha256=digest(weight), output_sha256=digest(output),
                                    certified_words=audit["words"])
        contracts[order] = operations
    return contracts


SITE_PREFIX = re.compile(r".*\.layers\.([0-9]+)\.mlp\.shared_expert\.gate_up_proj")
FAMILY_MARKER = "shared-prefill-down-family.json"
FRESH_MARKER = "fresh-prefill-reference.json"


def fresh_reference(root):
    marker = root / FRESH_MARKER
    if not marker.is_file():
        return {}
    reference = json.loads(marker.read_text())
    if (not isinstance(reference, dict) or set(reference) != {"qsa19", "shared_gate0"}
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in reference.values())):
        raise ValueError("invalid fresh prefill checkpoint reference")
    return reference


def family_sites(root):
    marker = root / FAMILY_MARKER
    if not marker.is_file():
        return {}
    sites = json.loads(marker.read_text())
    fresh = bool(fresh_reference(root))
    full_checkpoint = {str(layer) for layer in range(0 if fresh else 2, 40)}
    allowed_site = r"[0-9]|[1-3][0-9]" if fresh else r"[2-9]|[1-3][0-9]"
    if (not isinstance(sites, dict)
            or not ((not fresh and 0 < len(sites) <= 4) or sites.keys() == full_checkpoint)
            or any(not re.fullmatch(allowed_site, key)
                   or not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for key, value in sites.items())):
        raise ValueError("invalid bounded shared-down family allowlist")
    return sites


def replace(module, name, x, stock):
    from vllm.forward_context import get_forward_context

    plan = getattr(get_forward_context(), "radiance_qsa_prefill_pair", None)
    marker = ROOT / "shared-prefill-canonical.json"
    if plan is None or not marker.is_file():
        return stock
    match = SITE_PREFIX.fullmatch(module.gate_up_proj.prefix)
    if match is None:
        return stock
    layer = match[1]
    fresh = fresh_reference(ROOT)
    family = None
    if fresh:
        if name == "down":
            family = family_sites(ROOT).get(layer)
            contract_key = f"layer{layer}-down"
        elif layer == "0":
            family = fresh["shared_gate0"]
            contract_key = "layer0-shared-gate"
        elif layer == "18" and name == "shared-gate":
            contract_key = "layer18-shared-gate"
        else:
            return stock
    elif layer == "0":
        contract_key = name
    elif name == "down":
        family = family_sites(ROOT).get(layer) if layer != "1" else None
        if layer != "1" and family is None:
            return stock
        contract_key = f"layer{layer}-down"
    else:
        return stock
    contracts = json.loads(marker.read_text())[plan["label"]]
    contract = contracts.get(contract_key)
    if contract is None and family is None:
        if layer == "0":
            raise ValueError("missing mandatory layer-zero shared causal contract")
        return stock

    import torch
    import torch.nn.functional as F

    from qsa_exact_operation_panel import digest
    from selective_fp64_device import round_interval, scalar_projection

    _, (channels, width) = SITES[name]
    linear = module.down_proj if name == "down" else module.expert_gate
    w = linear.weight
    if (torch.cuda.is_current_stream_capturing() or torch.cuda.device_count() != 1
            or x.shape != (256, width) or w.shape != (channels, width) or stock.shape != (256, channels)
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x, w, stock))):
        raise ValueError("live shared causal descriptor changed")
    observed = {f"{field}_sha256": digest(value)
                for field, value in (("input", x), ("stock", stock), ("weight", w))}
    if contract is None:
        from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection

        if observed["weight_sha256"] != family:
            raise ValueError("live shared-down family weight differs from checkpoint allowlist")
        reference, audit = certify_fp64_bf16_projection(x.cpu(), w.detach().cpu())
        if audit["failed_coordinates"]:
            raise ValueError("shared-down family has unresolved BF16 rounding")
        contract = dict(observed, output_sha256=digest(reference), certified_words=audit["words"])
    elif any(contract[field] != value for field, value in observed.items()):
        raise ValueError(f"live shared causal {contract_key} operand disagrees with the seal")
    if name == "down":
        center = F.linear(x.double(), w.double())
        output, _ = round_interval(center, torch.zeros_like(center))
    else:
        output = scalar_projection(x, w)
    actual = digest(output)
    if actual != contract["output_sha256"]:
        raise ValueError(f"live shared causal {name} output differs from the certified reference")
    with (ROOT / f"shared-prefill-{plan['label']}-{contract_key}.json").open("x") as stream:
        json.dump(dict(label=plan["label"], operation=contract_key, verified=contract), stream)
    return output


def assess(stock, active):
    """Compare both live owner orders and retain same-order stock effects."""
    from qsa_fresh_witness import assess_stock_pair, first_pair_boundary
    from qwen_r9700_lab.natural_telemetry import require_emitted_coverage

    contracts = json.loads((active / "captures/shared-prefill-canonical.json").read_text())
    assessed = assess_stock_pair(active)
    compares = {"cross_order": {}, "same_order": {}}
    for order, operations in contracts.items():
        for operation, contract in operations.items():
            applied = json.loads((active / f"captures/shared-prefill-{order}-{operation}.json").read_text())
            if applied != dict(label=order, operation=operation, verified=contract):
                raise ValueError("missing or altered shared causal intervention receipt")

    certified_family = {}
    fresh = fresh_reference(active / "captures")
    targets = {f"layer{layer}-down": (weight, 256 * 2048)
               for layer, weight in family_sites(active / "captures").items()}
    if fresh:
        targets["layer0-shared-gate"] = (fresh["shared_gate0"], 256)
    for order in contracts:
        certified_family[order] = {}
        for key, (weight, words) in targets.items():
            applied = json.loads((active / f"captures/shared-prefill-{order}-{key}.json").read_text())
            observed = applied["verified"]
            if (applied["label"] != order or applied["operation"] != key
                    or observed["weight_sha256"] != weight or observed["certified_words"] != words):
                raise ValueError("incomplete shared-down family evidence")
            certified_family[order][key] = observed

    def wire(root, order, request):
        return json.loads((root / f"{order}-wire.json").read_text())[request]

    def compare(a, b):
        root_a, _, _ = a
        root_b, _, _ = b
        first, second = wire(*a), wire(*b)
        raw = {}
        for kind in ("head", "logits"):
            def select(root, reply):
                with (root / f"evidence/gdn-natural-{kind}-rank0.jsonl").open() as stream:
                    rows = [row for row in map(json.loads, stream) if row["owner"] == reply["owner"]]
                response = dict(usage=reply["usage"], tokens=reply["choice"]["token_ids"])
                require_emitted_coverage(response, rows)
                if [row["position"] for row in rows] != list(range(127, 135)):
                    raise ValueError("shared causal trace lacks eight unique emitted predecessors")
                return [{k: v for k, v in row.items() if k != "owner"} for row in rows]
            raw[kind] = [a["position"] for a, b in
                         zip(select(root_a, first), select(root_b, second), strict=True) if a != b]
        a_ids, b_ids = (reply["choice"]["token_ids"] for reply in (first, second))
        first_token_change = next((index for index, (a_id, b_id) in
                                   enumerate(zip(a_ids, b_ids, strict=True)) if a_id != b_id), None)
        margins = None
        if first_token_change is not None:
            margins = []
            for reply in (first, second):
                alternatives = reply["choice"]["logprobs"]["top_logprobs"][first_token_change]
                best = sorted(alternatives.values(), reverse=True)
                margins.append(best[0] - best[1] if len(best) > 1 else None)
        return dict(wire={key: first["choice"][key] == second["choice"][key]
                          for key in ("token_ids", "text", "logprobs", "finish_reason")},
                    usage_exact=first["usage"] == second["usage"], changed_raw_positions=raw,
                    first_token_change=first_token_change, top_two_margins_at_change=margins)

    for request in ("focal", "peer"):
        compares["cross_order"][request] = compare((active, "focal-first", request),
                                                   (active, "focal-last", request))
    for order in ("focal-first", "focal-last"):
        compares["same_order"][order] = {
            request: compare((stock, order, request), (active, order, request))
            for request in ("focal", "peer")
        }
    result = first_pair_boundary(active)
    return dict(projection_input_class=assessed["stock_class"],
                first_differences=result["first_differences"], raw_and_wire=compares,
                operations=contracts, certified_family=certified_family)


if __name__ == "__main__":
    print(json.dumps(seal(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
