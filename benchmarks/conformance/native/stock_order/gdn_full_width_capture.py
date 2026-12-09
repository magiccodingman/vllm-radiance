"""Capture bounded BF16 GDN operands from an isolated eager TP1 request."""
from hashlib import sha256
import json
from pathlib import Path

SITES = (12, 16, 20)
ROOT = Path("/width-layer-captures")


def tag_mixed_width(context, batch, root=ROOT):
    """Prove the M8 prefill consists of two complete four-token requests."""
    marker = root / "full-width-gdn-owner-pair.json"
    if not marker.is_file() or batch.num_tokens_after_padding != 8:
        return
    from qwen_r9700_lab.natural_telemetry import owned_prefill_pair

    plan = json.loads(marker.read_text())
    spans = owned_prefill_pair(plan["owners"], batch.req_ids, batch.query_start_loc[:3].tolist(),
                               batch.positions[:8].tolist(), tokens=4)
    context.radiance_gdn_full_width_pair = plan["case"]
    with (root / f"full-width-gdn-pair-{plan['case']}.json").open("x") as stream:
        json.dump(dict(case=plan["case"], spans=spans, rows=8), stream)


def observe(layer, x, bias, stock, identifier, root=ROOT):
    import torch

    marker = root / "full-width-gdn-capture"
    trial = root / "full-width-gdn-pinned.json"
    if identifier not in SITES or not (marker.is_file() or trial.is_file()):
        return stock()
    contract = json.loads(trial.read_text()) if trial.is_file() else None
    if contract is not None:
        sites = contract.get("sites", SITES)
        if (not sites or any(type(site) is not int or site not in SITES for site in sites)
                or len(set(sites)) != len(sites) or type(contract.get("apply", True)) is not bool):
            raise ValueError("invalid pinned GDN trial sites or application mode")
        if identifier not in sites or len(x) not in (4, 8):
            return stock()
        if contract.get("owner_pair", False):
            from vllm.forward_context import get_forward_context

            if len(x) != 8 or getattr(get_forward_context(), "radiance_gdn_full_width_pair", None) != contract["case"]:
                raise ValueError("pinned GDN application did not observe its sealed M8 owners")
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("full-width operand capture is eager only")
    if (layer.tp_size != 1 or bias is not None
            or tuple(layer.weight.shape) != (2048, 4096)
            or tuple(layer.weight.stride()) != (4096, 1)
            or x.dtype != torch.bfloat16 or layer.weight.dtype != x.dtype
            or x.ndim != 2 or x.shape[1] != 4096 or not x.is_contiguous()
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"):
        raise ValueError("full-width capture did not match the sealed GDN descriptor")
    if contract is not None:
        policy = contract.get("reference", "serial-stock")
        if policy == "direct-bf16":
            return canonical_projection(layer, x, stock, identifier, root, contract)
        if policy != "serial-stock":
            raise ValueError("unknown GDN diagnostic reference")
        return pinned_projection(layer, x, stock, identifier, root, contract)
    output = stock()
    if not 16 <= len(x) <= 256:
        return output
    fixture = root / f"tp1-gdn-layer{identifier}"
    try:
        fixture.mkdir(mode=0o700)
    except FileExistsError:
        return output

    def save(name, tensor):
        data = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        with (fixture / name).open("xb") as stream:
            stream.write(data)
        return sha256(data).hexdigest()

    if tuple(output.shape) != (len(x), 2048) or output.dtype != x.dtype:
        raise ValueError("GDN stock output has an unexpected descriptor")
    receipt = {
        "layer": identifier,
        "dtype": "bfloat16",
        "tp": 1,
        "activation_shape": list(x.shape),
        "output_shape": list(output.shape),
        "input_sha256": save("input.bf16", x),
        "output_sha256": save("packed-stock.bf16", output),
    }
    weight_bytes = layer.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
    receipt["weight_sha256"] = sha256(weight_bytes).hexdigest()
    with (fixture / "receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    return output



def pinned_projection(layer, rows, stock, identifier, root, contract):
    """Evaluate a sealed eager TP1 projection against the live serial stock oracle."""
    import ctypes

    import torch
    import torch.nn.functional as F

    def digest(value):
        return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    weight = layer.weight
    library = Path(__file__).with_name("probe.so")
    if (torch.cuda.device_count() != 1
            or torch.cuda.get_device_properties(rows.device).gcnArchName.split(":")[0] != "gfx1201"
            or tuple(weight.shape) != (2048, 4096) or tuple(weight.stride()) != (4096, 1)
            or not 1 <= library.stat().st_size <= 2 * 1024**2
            or sha256(library.read_bytes()).hexdigest() != contract["library_sha256"]
            or digest(weight) != contract["weights"][str(identifier)]
            or contract["solution"] != 107373):
        raise ValueError("pinned GDN projection failed device or source custody")

    native = ctypes.CDLL(str(library))
    launch = native.radiance_pin_full_width_gdn
    launch.restype = ctypes.c_int
    launch.argtypes = ([ctypes.c_int, ctypes.c_char_p, ctypes.c_int] + [ctypes.c_void_p] * 4
                       + [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t),
                          ctypes.POINTER(ctypes.c_int)])
    output = rows.new_empty((len(rows), 2048))
    algorithm, workspace, version = ctypes.c_int(-1), ctypes.c_size_t(), ctypes.c_int()
    status = launch(len(rows), contract["symbol"].encode(), contract["solution"],
                    rows.data_ptr(), weight.data_ptr(), output.data_ptr(),
                    torch.cuda.current_stream(rows.device).cuda_stream, ctypes.byref(algorithm),
                    ctypes.byref(workspace), ctypes.byref(version))
    if status or algorithm.value != contract["solution"] or workspace.value or version.value != 100401:
        raise ValueError(f"pinned GDN solution did not reproduce its native contract: status={status}")
    serial = torch.cat([F.linear(row, weight) for row in rows.split(1)])
    reference_hash = digest(serial)
    if digest(output) != reference_hash:
        raise ValueError("pinned GDN live projection disagrees with serial stock")
    packed = stock()
    changes = int((packed.view(torch.int16) != serial.view(torch.int16)).sum())
    returned = output if contract.get("apply", True) else packed
    evidence = dict(layer=identifier, rows=len(rows), changed_from_packed_stock=changes,
                    algorithm=algorithm.value, version=version.value,
                    workspace=workspace.value, input_sha256=digest(rows),
                    stock_sha256=digest(packed), output_sha256=reference_hash)
    if "case" in contract:
        evidence.update(case=contract["case"], applied=contract.get("apply", True),
                        returned_sha256=digest(returned))
    with (root / "full-width-gdn-pinned.jsonl").open("a") as stream:
        print(json.dumps(evidence), file=stream)
    return returned


def load_fixture(root, identifier, expected_weight):
    """Authenticate captured bytes and bounds before materializing tensors."""
    import torch

    fixture = root / f"tp1-gdn-layer{identifier}"
    receipt = json.loads((fixture / "receipt.json").read_text())
    rows = receipt["activation_shape"][0]
    if (identifier not in SITES or receipt["layer"] != identifier or type(rows) is not int
            or not 16 <= rows <= 256 or receipt["activation_shape"] != [rows, 4096]
            or receipt["output_shape"] != [rows, 2048] or receipt["tp"] != 1
            or receipt["dtype"] != "bfloat16" or receipt["weight_sha256"] != expected_weight):
        raise ValueError("captured full-width fixture failed descriptor or checkpoint validation")

    def load(name, columns, key):
        path = fixture / name
        expected_bytes = rows * columns * 2
        with path.open("rb") as stream:
            data = stream.read(expected_bytes + 1)
        if len(data) != expected_bytes or sha256(data).hexdigest() != receipt[key]:
            raise ValueError(f"captured operand fingerprint mismatch: {name}")
        return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(rows, columns)

    return (load("input.bf16", 4096, "input_sha256"),
            load("packed-stock.bf16", 2048, "output_sha256"), receipt)


def assess_pinned_serving(root):
    """Verify the live projection inventory and compare the paired wire responses."""
    from qwen_r9700_lab.diagnostic_contract import require_sha

    path = root / "captures/full-width-gdn-pinned.jsonl"
    projections = [json.loads(line) for line in path.read_text().splitlines()]
    expected = [(rows, site) for rows in (4, 8) for site in SITES]
    if [(row["rows"], row["layer"]) for row in projections] != expected:
        raise ValueError("live GDN projection inventory differs from the sealed experiment")
    for row in projections:
        if (row["algorithm"] != 107373 or row["version"] != 100401 or row["workspace"] != 0
                or type(row["changed_from_packed_stock"]) is not int
                or not 0 <= row["changed_from_packed_stock"] <= row["rows"] * 2048):
            raise ValueError("live GDN projection receipt failed the native contract")
        for key in ("input_sha256", "stock_sha256", "output_sha256"):
            require_sha(row[key])
        if (row["stock_sha256"] == row["output_sha256"]) != (row["changed_from_packed_stock"] == 0):
            raise ValueError("GDN stock fingerprint disagrees with the changed-word count")
    responses = {}
    for rows in (4, 8):
        left, right = [(root / f"{mode}-{rows}.json").read_bytes() for mode in ("off", "on")]
        a, b = map(json.loads, (left, right))
        for wire in (a, b):
            if wire["usage"]["prompt_tokens"] != rows or len(wire["choice"]["token_ids"]) != 8:
                raise ValueError("live GDN request changed its prompt or output coverage")
        keys = ("token_ids", "text", "logprobs", "finish_reason")
        responses[str(rows)] = dict(
            exact={key: a["choice"][key] == b["choice"][key] for key in keys},
            usage_exact=a["usage"] == b["usage"],
            wire_sha256=[sha256(blob).hexdigest() for blob in (left, right)],
        )
    return dict(projections=projections, responses=responses)


def load_m8_paired_outputs(root, labels):
    wires = [json.loads((root / f"{label}.json").read_text()) for label in labels]
    owners = [(root / f"{label}.owner").read_text().strip() for label in labels]
    return wires, load_emitted_streams(root, owners, wires, prompt_tokens=8)


def load_emitted_streams(root, owners, wires, *, prompt_tokens):
    from qwen_r9700_lab.natural_telemetry import require_emitted_coverage

    if len(set(owners)) != len(wires) or any(not owner for owner in owners):
        raise ValueError("GDN comparison requires distinct request owners")
    streams = {}
    for kind in ("head", "logits"):
        path = root / f"evidence/gdn-natural-{kind}-rank0.jsonl"
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        if len(raw) != len(wires) * 8 or any(row["owner"] not in owners for row in raw):
            raise ValueError("GDN comparison has unowned or incomplete raw rows")
        arms = []
        for owner, wire in zip(owners, wires, strict=True):
            rows = [{k: v for k, v in row.items() if k != "owner"}
                    for row in raw if row["owner"] == owner]
            count = require_emitted_coverage(
                {"usage": wire["usage"], "tokens": wire["choice"]["token_ids"]}, rows)
            expected = list(range(prompt_tokens - 1, prompt_tokens + 7))
            if (wire["usage"]["prompt_tokens"] != prompt_tokens or count != 8
                    or len(rows) != 8 or [r["position"] for r in rows] != expected):
                raise ValueError("GDN comparison has ambiguous emitted positions")
            arms.append(rows)
        streams[kind] = arms
    return streams


def assess_pinned_m8_repeat(root):
    """Compare interleaved stock and candidate runs at each emitted raw row."""
    labels = ("off-1", "on-1", "off-2", "on-2")
    wires, streams = load_m8_paired_outputs(root, labels)
    projections = [json.loads(line) for line in
                   (root / "captures/full-width-gdn-pinned.jsonl").read_text().splitlines()]
    if ([(row["rows"], row["layer"]) for row in projections] != [(8, layer) for layer in SITES] * 2
            or projections[:len(SITES)] != projections[len(SITES):]):
        raise ValueError("GDN repeat did not reproduce its candidate projection inventory and bytes")
    return summarize_m8_repeat(projections, wires, streams)


def summarize_m8_repeat(projections, wires, streams):
    summaries = {
        kind: dict(stock_repeat_exact=arms[0] == arms[2], candidate_repeat_exact=arms[1] == arms[3],
                   changed_positions=[x["position"] for x, y in zip(*arms[:2], strict=True) if x != y])
        for kind, arms in streams.items()
    }
    return dict(projections=projections, raw=summaries,
                wire=dict(stock_repeat_exact=wires[0] == wires[2],
                          candidate_repeat_exact=wires[1] == wires[3],
                          stock_candidate_exact=wires[0] == wires[1],
                          stock_candidate_token_ids_exact=(
                              wires[0]["choice"]["token_ids"] == wires[1]["choice"]["token_ids"])))


def assess_pinned_m8_holdout(root):
    """Compare independently selected prompts with repeated stock and candidate arms."""
    prompts = ("focal", "peer")
    repeated = ("off-1", "on-1", "off-2", "on-2")
    labels = tuple(f"{prompt}-{arm}" for prompt in prompts for arm in repeated)
    wires, streams = load_m8_paired_outputs(root, labels)
    projections = [json.loads(line) for line in
                   (root / "captures/full-width-gdn-pinned.jsonl").read_text().splitlines()]
    expected = [(f"{prompt}-{arm}", site, 8, True)
                for prompt in prompts for arm in ("on-1", "on-2") for site in SITES]
    if [(p["case"], p["layer"], p["rows"], p["applied"]) for p in projections] != expected:
        raise ValueError("GDN holdout did not reproduce the pinned site inventory")
    summary = {}
    for index, prompt in enumerate(prompts):
        first = index * 4
        blocks = [p for p in projections if p["case"].startswith(f"{prompt}-")]
        normalized = [{k: v for k, v in p.items() if k != "case"} for p in blocks]
        if normalized[:len(SITES)] != normalized[len(SITES):]:
            raise ValueError("held-out GDN candidate projections did not repeat exactly")
        if any(p["returned_sha256"] != p["output_sha256"] for p in blocks):
            raise ValueError("held-out GDN request did not return the certified projection")
        summary[prompt] = summarize_m8_repeat(
            blocks, wires[first:first + 4],
            {kind: arms[first:first + 4] for kind, arms in streams.items()},
        )
    return summary


def assess_pinned_m8_sites(root, repeat, *, previous_sites=None):
    """Check stock-return fidelity and attribute changes to sealed site subsets."""
    single_labels = ("stock", "noop", "site12", "site16", "site20", "all")
    pairs = {"pair12-16": (12, 16), "pair12-20": (12, 20), "pair16-20": (16, 20)}
    labels = (*single_labels[:-1], *pairs, "all") if previous_sites is not None else single_labels
    wires, streams = load_m8_paired_outputs(root, labels)
    if previous_sites is not None:
        frozen_wires, frozen_streams = load_m8_paired_outputs(previous_sites, single_labels)
        indices = [labels.index(label) for label in single_labels]
        if ([wires[i] for i in indices] != frozen_wires
                or any([arms[i] for i in indices] != frozen_streams[kind]
                       for kind, arms in streams.items())):
            raise ValueError("GDN pair experiment did not reproduce every frozen single-site arm")
    repeat_wires, repeat_streams = load_m8_paired_outputs(repeat, ("off-1", "on-1", "off-2", "on-2"))
    if wires[:2] != repeat_wires[::2] or wires[-1] != repeat_wires[1]:
        raise ValueError("GDN site experiment did not reproduce frozen stock and combined wires")
    for kind, arms in streams.items():
        if arms[:2] != repeat_streams[kind][::2] or arms[-1] != repeat_streams[kind][1]:
            raise ValueError("GDN site experiment did not reproduce frozen stock and combined raw rows")
    projections = [json.loads(line) for line in
                   (root / "captures/full-width-gdn-pinned.jsonl").read_text().splitlines()]
    expected = ([("noop", site, False) for site in SITES]
                + [(f"site{site}", site, True) for site in SITES]
                + ([(name, site, True) for name, sites in pairs.items() for site in sites]
                   if previous_sites is not None else [])
                + [("all", site, True) for site in SITES])
    if [(p["case"], p["layer"], p["applied"]) for p in projections] != expected:
        raise ValueError("GDN site experiment did not execute its declared projections")
    for p in projections:
        if p["returned_sha256"] != p["output_sha256" if p["applied"] else "stock_sha256"]:
            raise ValueError("GDN site experiment returned a different projection")
    summaries = {}
    for index, name in enumerate(labels):
        summaries[name] = dict(
            wire_exact_to_stock=wires[index] == wires[0],
            wire_exact_to_combined=wires[index] == wires[-1],
            token_ids_exact_to_stock=wires[index]["choice"]["token_ids"] == wires[0]["choice"]["token_ids"],
            raw={kind: dict(exact_to_combined=arms[index] == arms[-1],
                            changed_positions_from_stock=[
                                a["position"] for a, b in zip(arms[0], arms[index], strict=True) if a != b
                            ]) for kind, arms in streams.items()},
        )
    return dict(projections=projections, arms=summaries)



def assess_pinned_m8_mixed(root):
    """Compare repeated packed M8 execution independently for both owners."""
    labels = ("off-1", "on-1", "off-2", "on-2")
    names = ("focal", "peer")
    wires, owners = [], []
    for label in labels:
        pair = json.loads((root / f"{label}.json").read_text())
        if set(pair) != set(names):
            raise ValueError("mixed GDN response did not contain both sealed owners")
        planned = [pair[name]["owner"] for name in names]
        receipt = json.loads((root / f"captures/full-width-gdn-pair-{label}.json").read_text())
        if receipt != dict(case=label, rows=8, spans=dict(zip(planned, ([0, 4], [4, 8]), strict=True))):
            raise ValueError("mixed GDN request did not reproduce its physical owner ranges")
        owners.extend(planned)
        wires.extend({k: v for k, v in pair[name].items() if k != "owner"} for name in names)
    streams = load_emitted_streams(root, owners, wires, prompt_tokens=4)
    projections = [json.loads(line) for line in
                   (root / "captures/full-width-gdn-pinned.jsonl").read_text().splitlines()]
    expected = [(label, site, 8, True) for label in ("on-1", "on-2") for site in SITES]
    if [(p["case"], p["layer"], p["rows"], p["applied"]) for p in projections] != expected:
        raise ValueError("mixed GDN projection inventory changed")
    normalized = [{k: v for k, v in p.items() if k != "case"} for p in projections]
    if (normalized[:len(SITES)] != normalized[len(SITES):]
            or any(p["returned_sha256"] != p["output_sha256"] for p in projections)):
        raise ValueError("mixed GDN candidate did not repeat its certified outputs")
    return dict(projections=projections, owners={
        name: summarize_m8_repeat([], wires[i::2], {kind: arms[i::2] for kind, arms in streams.items()})
        for i, name in enumerate(names)
    })


def canonical_projection(layer, rows, stock, identifier, root, contract):
    """Apply the independently rounded CPU oracle only in the sealed eager M8 trial."""
    import torch

    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
    import torch.nn.functional as F

    def digest(value):
        return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    weight = layer.weight
    if (len(rows) != 8 or not contract.get("case") or torch.cuda.device_count() != 1
            or torch.cuda.get_device_properties(rows.device).gcnArchName.split(":")[0] != "gfx1201"
            or digest(weight) != contract["weights"][str(identifier)]):
        raise ValueError("direct GDN reference did not match the sealed M8 trial")
    exact, certificate = certify_tiled_fp64_bf16_projection(rows.detach().cpu(), weight.detach().cpu())
    packed = stock()
    serial = torch.cat([F.linear(row, weight) for row in rows.split(1)]).cpu()
    output = exact.to(device=rows.device) if contract.get("apply", True) else packed
    evidence = dict(case=contract["case"], layer=identifier, rows=len(rows),
                    applied=contract.get("apply", True), reference="direct-bf16",
                    changed_from_packed_stock=int((packed.cpu().view(torch.int16)
                                                   != exact.view(torch.int16)).sum()),
                    changed_from_serial_stock=int((serial.view(torch.int16)
                                                   != exact.view(torch.int16)).sum()),
                    rational_checks=sum(tile["exact_rational_checks"] for tile in certificate),
                    input_sha256=digest(rows), stock_sha256=digest(packed),
                    serial_sha256=digest(serial), output_sha256=digest(exact),
                    returned_sha256=digest(output))
    with (root / "full-width-gdn-pinned.jsonl").open("a") as stream:
        print(json.dumps(evidence), file=stream)
    return output


def certify_captured_full_width(model, captures, frozen, *, compare_serial=False):
    """Certify the independent BF16 contract on the retained live TP1 operands."""
    import torch

    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

    from tp1_projection_screen import PREFIX, read_projection_weight

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    frozen_sites = {entry["layer"]: entry["capture"] for entry in frozen["devices"][0]["heldout"]}
    if compare_serial and (not torch.version.hip or torch.cuda.device_count() != 1
                           or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201"):
        raise ValueError("serial-stock census requires one physical gfx1201 device")
    if set(frozen_sites) != set(SITES):
        raise ValueError("full-width certification requires all retained checkpoint sites")

    def digest(value):
        return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    results = []
    for site in SITES:
        seal = frozen_sites[site]
        rows, stock, custody = load_fixture(captures, site, seal["weight_sha256"])
        key = PREFIX + f"{site}.linear_attn.out_proj.weight"
        weight = read_projection_weight(model, index, key)
        if custody != seal or digest(weight) != seal["weight_sha256"]:
            raise ValueError("full-width certification changed its frozen operands")
        reference, accounts = certify_tiled_fp64_bf16_projection(rows, weight)
        layouts = {}
        for size in (4, 8):
            regular, _ = certify_tiled_fp64_bf16_projection(rows[:size], weight)
            reverse, _ = certify_tiled_fp64_bf16_projection(rows[:size].flip(0).contiguous(), weight)
            if digest(regular) != digest(reference[:size]) or digest(reverse.flip(0)) != digest(regular):
                raise ValueError("full-width independent reference changed with row placement")
            layouts[str(size)] = {"reference_sha256": digest(regular), "full_and_reversed_exact": True}
        stock_changed = int((stock.view(torch.int16) != reference.view(torch.int16)).sum())
        report = dict(layer=site, custody=custody, stock_changed_words=stock_changed,
                      reference_sha256=digest(reference), layouts=layouts, certification=accounts)
        if compare_serial:
            import torch.nn.functional as F

            gpu_rows, gpu_weight = rows.cuda(), weight.cuda()
            packed = F.linear(gpu_rows, gpu_weight).cpu()
            if digest(packed) != seal["output_sha256"]:
                raise ValueError("serial census failed its frozen packed stock control")
            serial = torch.cat([F.linear(row, gpu_weight) for row in gpu_rows.split(1)]).cpu()
            reverse_serial = torch.cat([F.linear(row, gpu_weight)
                                        for row in gpu_rows.flip(0).split(1)]).cpu().flip(0)
            if digest(reverse_serial) != digest(serial):
                raise ValueError("serial stock changed under reversed row order")
            p, m1, exact = (value.view(torch.int16) for value in (packed, serial, reference))
            report["serial_stock"] = dict(
                sha256=digest(serial),
                packed_disagreements=int((p != m1).sum()),
                exact_disagreements=int((m1 != exact).sum()),
                serial_only_matches_exact=int(((m1 == exact) & (p != exact)).sum()),
                packed_only_matches_exact=int(((p == exact) & (m1 != exact)).sum()),
                both_differ_from_exact=int(((p != exact) & (m1 != exact)).sum()),
                reversed_exact=True,
            )
        results.append(report)
    return results


def assess_m8_reference_choice(root, serial_stock_trial):
    """Verify a common packed-stock control before comparing GDN reference choices."""
    labels = tuple(f"{prompt}-{arm}" for prompt in ("focal", "peer")
                   for arm in ("off-1", "on-1", "off-2", "on-2"))
    canonical = assess_pinned_m8_holdout(root)
    direct_wire, direct_raw = load_m8_paired_outputs(root, labels)
    serial_wire, serial_raw = load_m8_paired_outputs(serial_stock_trial, labels)
    if (direct_wire[::2] != serial_wire[::2]
            or any(rows[::2] != serial_raw[kind][::2] for kind, rows in direct_raw.items())):
        raise ValueError("GDN policy comparison changed the frozen packed-stock controls")
    for index, (prompt, result) in enumerate(canonical.items()):
        if any(row["reference"] != "direct-bf16" for row in result["projections"]):
            raise ValueError("GDN reference comparison did not apply certified arithmetic")
        position = index * 4 + 1
        result["direct_vs_serial"] = dict(
            wire_exact=direct_wire[position] == serial_wire[position],
            token_ids_exact=(direct_wire[position]["choice"]["token_ids"]
                             == serial_wire[position]["choice"]["token_ids"]),
            head_changed_positions=[a["position"] for a, b in zip(
                direct_raw["head"][position], serial_raw["head"][position], strict=True) if a != b],
            logit_changed_positions=[a["position"] for a, b in zip(
                direct_raw["logits"][position], serial_raw["logits"][position], strict=True) if a != b],
        )
    return canonical


def assess_gdn_logit_metrics(root, stock_serial_trial, direct_trial, *, include_target_fidelity=False):
    """Quantify frozen, same-history logit differences without exporting vectors."""
    import numpy as np

    from qwen_r9700_lab.invariance_screen import TargetObservation, assess_target_fidelity
    from qwen_r9700_lab.linear_policy_evidence import compare_logit_rows

    labels = ("focal-stock", "focal-serial", "focal-direct")
    wires, streams = load_m8_paired_outputs(root, labels)
    holdout_labels = tuple(f"{prompt}-{arm}" for prompt in ("focal", "peer")
                           for arm in ("off-1", "on-1", "off-2", "on-2"))
    serial_wires, serial_rows = load_m8_paired_outputs(stock_serial_trial, holdout_labels)
    direct_wires, direct_rows = load_m8_paired_outputs(direct_trial, holdout_labels)
    if (wires != [*serial_wires[:2], direct_wires[1]]
            or any(wire["choice"]["token_ids"] != wires[0]["choice"]["token_ids"] for wire in wires)):
        raise ValueError("logit metrics do not compare the same frozen token history")
    for kind, arms in streams.items():
        expected = [*serial_rows[kind][:2], direct_rows[kind][1]]
        if [[{k: v for k, v in row.items() if k != "raw_bytes"} for row in arm] for arm in arms] != expected:
            raise ValueError("raw logit metrics capture changed the frozen emitted outputs")

    owners = [(root / f"{label}.owner").read_text().strip() for label in labels]

    def read(owner, row):
        path = root / "evidence" / f"gdn-logits-{owner}-{row['position']}.raw"
        size = row["raw_bytes"]
        if (not 0 < size <= 2 * 1024**2 or path.stat().st_mode & 0o077
                or path.stat().st_size != size or row["dtype"] not in ("torch.bfloat16", "torch.float32")):
            raise ValueError("raw logit file violates its sealed dtype or custody bound")
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("raw logit capture digest mismatch")
        if row["dtype"] == "torch.bfloat16":
            return (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4").astype("float64")
        return np.frombuffer(data, dtype="<f4").astype("float64")

    if include_target_fidelity:
        prompts = [json.loads((trial.parent / "prompts.json").read_text())["focal"]
                   for trial in (root, stock_serial_trial, direct_trial)]
        if prompts[0] != prompts[1] or prompts[0] != prompts[2] or len(prompts[0]) != 8:
            raise ValueError("target fidelity replay changed the sealed focal prompt")
    result = []
    targets = {label: [] for label in labels}
    for index, rows in enumerate(zip(*streams["logits"], strict=True)):
        arrays = [read(owner, row) for owner, row in zip(owners, rows, strict=True)]
        token = wires[0]["choice"]["token_ids"][index]
        if include_target_fidelity:
            position = rows[0]["position"]
            if any(row["position"] != position or row["consumed"] != rows[0]["consumed"] for row in rows):
                raise ValueError("same-history GDN captures disagree on position or consumed token")
            prefix = [*prompts[0], *wires[0]["choice"]["token_ids"][:index]]
            if not prefix or rows[0]["consumed"] != prefix[-1]:
                raise ValueError("GDN raw-logit row does not consume the sealed prefix")
            history = sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
            for label, row in zip(labels, rows, strict=True):
                targets[label].append(TargetObservation(f"focal:position{position}", "logits", history, row["sha256"]))
        result.append(dict(position=rows[0]["position"], comparisons={
            "stock_to_serial": compare_logit_rows(arrays[0], arrays[1], token),
            "stock_to_direct": compare_logit_rows(arrays[0], arrays[2], token),
            "serial_to_direct": compare_logit_rows(arrays[1], arrays[2], token),
        }))
    if not include_target_fidelity:
        return result
    stock = targets["focal-stock"]
    required = [(row.case, row.surface) for row in stock]
    return dict(positions=result, target_fidelity={
        label.removeprefix("focal-"): assess_target_fidelity(required, stock, targets[label])
        for label in ("focal-serial", "focal-direct")
    })
