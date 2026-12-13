"""Replay frozen HC-up with original packed geometry."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from replay_qwen4_hc_projection import digest


WEIGHT_PREFIX = "model.language_model.layers"
SITES = {
    "attention": ("attention-mix", "mix", "attn_hyper_connection", "hc-", 0),
    "layer1-attention": ("layer1-attention-mix", "layer1-mix", "attn_hyper_connection", "hc-", 1),
    "layer1-mlp": ("layer1-mlp-mix", "layer1-mlp-mix", "mlp_hyper_connection", "", 1),
    "layer2-attention": ("attention-family-layer2", "layer2-attention-combine",
                         "attn_hyper_connection", "combine-", 2),
    "layer3-attention": ("attention-family-layer3", "layer3-attention-combine",
                         "attn_hyper_connection", "combine-", 3),
    "layer4-mlp": ("mlp-family-layer4", "layer4-mlp-combine",
                   "mlp_hyper_connection", "combine-", 4),
    "layer4-attention": ("attention-family-layer4", "layer4-attention-combine",
                         "attn_hyper_connection", "combine-", 4),
    "layer5-attention": ("attention-family-layer5", "layer5-attention-combine",
                         "attn_hyper_connection", "combine-", 5),
    "layer12-mlp": ("mlp-family-layer12", "layer12-mlp-combine",
                    "mlp_hyper_connection", "combine-", 12),
    "layer11-mlp": ("mlp-family-layer11", "layer11-mlp-combine",
                    "mlp_hyper_connection", "combine-", 11),
    "layer10-mlp": ("mlp-family-layer10", "layer10-mlp-combine",
                    "mlp_hyper_connection", "combine-", 10),
    "layer9-mlp": ("mlp-family-layer9", "layer9-mlp-combine",
                   "mlp_hyper_connection", "combine-", 9),
    "layer8-mlp": ("mlp-family-layer8", "layer8-mlp-combine",
                   "mlp_hyper_connection", "combine-", 8),
    "layer12-attention": ("attention-family-layer12", "layer12-attention-combine",
                          "attn_hyper_connection", "combine-", 12),
    "layer11-attention": ("attention-family-layer11", "layer11-attention-combine",
                          "attn_hyper_connection", "combine-", 11),
    "layer10-attention": ("attention-family-layer10", "layer10-attention-combine",
                          "attn_hyper_connection", "combine-", 10),
    "layer9-attention": ("attention-family-layer9", "layer9-attention-combine",
                         "attn_hyper_connection", "combine-", 9),
    "layer8-attention": ("attention-family-layer8", "layer8-attention-combine",
                         "attn_hyper_connection", "combine-", 8),
    "layer7-attention": ("attention-family-layer7", "layer7-attention-combine",
                         "attn_hyper_connection", "combine-", 7),
    "layer7-mlp": ("mlp-family-layer7", "layer7-mlp-combine",
                   "mlp_hyper_connection", "combine-", 7),
    "layer6-mlp": ("mlp-family-layer6", "layer6-mlp-combine",
                   "mlp_hyper_connection", "combine-", 6),
    "layer6-attention": ("attention-family-layer6", "layer6-attention-combine",
                         "attn_hyper_connection", "combine-", 6),
    "layer5-mlp": ("mlp-family-layer5", "layer5-mlp-combine",
                   "mlp_hyper_connection", "combine-", 5),
    "layer3-mlp": ("mlp-family-layer3", "layer3-mlp-combine",
                   "mlp_hyper_connection", "combine-", 3),
    "layer2-mlp": ("mlp-family-layer2", "layer2-mlp-combine",
                   "mlp_hyper_connection", "combine-", 2),
    "mlp": ("layer0-mlp-mix", "mlp-mix", "mlp_hyper_connection", "", 0),
}
GEOMETRIES = (2164, 2168, 2292)


def frames(root, rank, site="attention"):
    groups = []
    pending = None
    stem, prefix, _, stage_prefix, layer = SITES[site]
    receipt = root / f"{stem}-rank-{rank}.jsonl"
    if receipt.stat().st_size > 256 * 1024:
        raise ValueError("attention HC replay metadata exceeds bound")
    for line in receipt.read_text().splitlines():
        row = json.loads(line)
        stage = row["stage"]
        if stage not in (f"{stage_prefix}silu", f"{stage_prefix}up"):
            continue
        stage = "hc-" + stage.removeprefix(stage_prefix)
        rows = row["rows"]
        if row["rank"] != rank or row["layer"] != layer or rows not in GEOMETRIES:
            raise ValueError("attention HC replay rank, layer, or geometry mismatch")
        part = row["replay"]
        start = part["focal_start"]
        filename = part["file"]
        width = 256 if stage == "hc-silu" else 8192
        extent = rows if stage == "hc-silu" else 128
        if (not 0 <= start <= rows - 2164 or row["dtype"] != "torch.bfloat16"
                or part["shape"] != [extent, width] or row["row_shape"] != [width]
                or filename != Path(filename).name or not filename.startswith(f"{prefix}-rank{rank}-")
                or not filename.endswith(f"-{stage}.raw")):
            raise ValueError("invalid attention HC replay descriptor")
        path = root / filename
        info = path.stat()
        if path.is_symlink() or info.st_mode & 0o077 or info.st_size != extent * width * 2:
            raise ValueError("attention HC replay file mode or size mismatch")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != part["sha256"]:
            raise ValueError("attention HC replay operand digest mismatch")
        first = start if stage == "hc-silu" else 0
        blocks = row["history"][:2]
        if [(block["start"], block["stop"]) for block in blocks] != [(0, 64), (64, 128)]:
            raise ValueError("incomplete frozen focal block coverage")
        if stage == "hc-silu" and layer >= 6:
            blocks = row["history"]
            if [(block["start"], block["stop"]) for block in blocks] != [
                (offset, min(2164, offset + 64)) for offset in range(0, 2164, 64)
            ]:
                raise ValueError("incomplete layer-six focal operand history")
        for block in blocks:
            left, right = block["start"], block["stop"]
            if sha256(raw[(first + left) * width * 2:(first + right) * width * 2]).hexdigest() != block["sha256"]:
                raise ValueError("attention HC replay bytes differ from observed history")
        if stage == "hc-silu":
            if pending is not None:
                raise ValueError("missing paired HC-up output")
            pending = rows, start, raw
        else:
            if pending is None or pending[:2] != (rows, start):
                raise ValueError("unpaired HC-up output")
            groups.append((*pending, raw))
            pending = None
    if pending is not None or len(groups) != 6 or any(item[0] != 2164 for item in groups[:3]):
        raise ValueError("incomplete attention HC replay panel")
    return groups


def load_weight(model, site="attention"):
    import torch
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_bytes())["weight_map"]
    _, _, module, _, layer = SITES[site]
    key = f"{WEIGHT_PREFIX}.{layer}.{module}.input_mix_weight_up.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as source:
        weight = source.get_tensor(key)
    if weight.shape != (8192, 256) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("unexpected attention HC-up checkpoint descriptor")
    return weight


def replay(groups, weight, gemm, device, *, frozen_histories=None, full_plan=None, matched_pair=False, max_coordinates=2048):
    import torch

    device_weight = weight.to(device)
    reference_input = None
    reference_gate = None
    observations = []
    reference_history = None
    full_arms = []
    for index, (rows, start, activations, output) in enumerate(groups):
        batch = torch.frombuffer(bytearray(activations), dtype=torch.bfloat16).reshape(rows, 256)
        expected = torch.frombuffer(bytearray(output), dtype=torch.bfloat16).reshape(128, 8192)
        packed = gemm(batch.to(device), device_weight, None)
        actual = packed[start:start + 128].cpu()
        if digest(actual) != digest(expected):
            raise ValueError(f"isolated stock HC-up did not recover frozen output at M={rows}")
        focal = batch[start:start + 128]
        if reference_input is None:
            reference_input, reference_gate = focal, expected
        unplanned = matched_pair and index == 3 and rows == 2168
        if not unplanned and digest(focal) != digest(reference_input):
            raise ValueError("matched focal HC-up inputs differ")
        differences = (actual.view(torch.int16) != reference_gate.view(torch.int16)).nonzero()
        if index < 3 and len(differences):
            raise ValueError("solo stock HC-up failed repeatability")
        witnesses = []
        for row, col in ([] if unplanned else differences[:16].tolist()):
            fp64 = torch.dot(focal[row].double(), weight[col].double())
            witnesses.append({
                "row": row, "column": col,
                "solo_word": int(reference_gate[row, col].view(torch.int16)) & 0xffff,
                "stock_word": int(actual[row, col].view(torch.int16)) & 0xffff,
                "fp64_rounded_word": int(fp64.to(torch.bfloat16).view(torch.int16)) & 0xffff,
            })
        receipt = dict(rows=rows, focal_start=start, exact_stock_replay=True,
                       differing_words=len(differences), first_witnesses=witnesses)
        if frozen_histories is not None:
            frozen = frozen_histories[index]
            span = frozen[-1]["stop"]
            if span not in (2049, 2164):
                raise ValueError("unsupported frozen HC-up history span")
            history = packed[start:start + span]
            if reference_history is not None and reference_history.shape != history.shape:
                raise ValueError("frozen HC-up history span changed between geometries")
            expected = [(i, min(i + 64, span)) for i in range(0, span, 64)]
            if [(b["start"], b["stop"]) for b in frozen] != expected:
                raise ValueError("incomplete frozen full HC-up history")
            if reference_history is None:
                reference_history = history.clone()
            changed = []
            for block in frozen:
                first, stop = block["start"], block["stop"]
                value = history[first:stop]
                if digest(value) != block["sha256"]:
                    raise ValueError(f"full HC-up replay mismatch at M={rows}, position={first}")
                count = int((value.view(torch.int16) !=
                             reference_history[first:stop].view(torch.int16)).count_nonzero())
                if count > 0:
                    changed.append({"start": first, "stop": stop, "differing_words": count})
            receipt["full_history_changed_blocks"] = changed
            if full_plan is not None and not unplanned:
                full_arms.append((rows, start, batch, history.clone()))

        observations.append(receipt)
    if full_plan is not None:
        full_plan.extend(make_full_plan(full_arms, weight, matched_pair=matched_pair,
                                        max_coordinates=max_coordinates))
    return observations



def make_full_plan(arms, weight, *, matched_pair=False, max_coordinates=2048):
    """Canonicalize only disputed words across the three frozen stock geometries."""
    import torch
    from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16

    expected = (2164, 2164, 2164, 2164, 2292, 2292) if matched_pair else (
        2164, 2164, 2164, 2168, 2292, 2292)
    actual = tuple(arm[0] for arm in arms)
    valid = (expected, (2164, 2164, 2164, 2292, 2292)) if matched_pair else (expected,)
    if actual not in valid:
        raise ValueError("full HC-up plan does not match the declared stock cohort")
    _, base_start, base_batch, reference = arms[0]
    span = reference.shape[0]
    focal = base_batch[base_start:base_start + span].view(torch.uint16)
    mask = torch.zeros_like(reference, dtype=torch.bool)
    for rows, start, batch, history in arms:
        if not torch.equal(focal, batch[start:start + span].view(torch.uint16)):
            raise ValueError(f"matched full HC-up input differs at M={rows}")
        mask |= history.view(torch.int16) != reference.view(torch.int16)
    coordinate_count = int(mask.count_nonzero())
    if not 0 < coordinate_count <= max_coordinates:
        raise ValueError(f"full HC-up disputed coordinate count {coordinate_count} exceeds bound {max_coordinates}")
    indices = mask.nonzero()
    coords = indices.cpu().tolist()
    row_ids, col_ids = indices.unbind(1)
    rhs = weight.view(torch.uint16)
    exact = [exact_dot_bf16(focal[row].tolist(), rhs[col].tolist()) for row, col in coords]
    signed = torch.tensor([word if word < 32768 else word - 65536 for word in exact],
                          dtype=torch.int16, device=reference.device)
    final_digest = None
    plans = {}
    for rows, start, batch, history in arms:
        words = history.view(torch.int16)
        before = [word & 65535 for word in words[row_ids, col_ids].cpu().tolist()]
        if rows == 2164 and start != 0:
            raise ValueError("unexpected focal start for M2164")
        proposal = {"rows": rows, "start": start, "span": span, "input_sha256": digest(batch),
                    "gate_sha256": digest(history), "disputed_coordinates": len(coords),
                    "updates": [[row, col, old, new]
                                for (row, col), old, new in zip(coords, before, exact, strict=True)
                                if old != new]}
        words[row_ids, col_ids] = signed
        proposal["expected_gate_sha256"] = digest(history)
        if final_digest is None:
            final_digest = proposal["expected_gate_sha256"]
        if proposal["expected_gate_sha256"] != final_digest:
            raise ValueError("canonicalized full HC-up histories differ")
        if rows in plans and proposal != plans[rows]:
            raise ValueError(f"full HC-up plan changed across M={rows} repetitions")
        plans[rows] = proposal
    if set(plans) != set(expected):
        raise ValueError("full HC-up plan lacks a frozen stock geometry")
    return list(plans.values())


def exact_adjudication(groups, weight, *, plan=None, skip_unplanned=False):
    """Check all disputed words against direct integer-product BF16 rounding."""
    from collections import Counter
    import torch
    from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16

    def words(raw, width):
        return torch.frombuffer(bytearray(raw), dtype=torch.uint16).reshape(-1, width)

    _, start, raw, output = groups[0]
    lhs = words(raw, 256)[start:start + 128]
    solo = words(output, 8192)
    rhs = weight.view(torch.uint16)
    report = []
    for rows, start, raw, output in groups[3:]:
        if skip_unplanned and rows == 2168:
            continue
        changed_lhs = words(raw, 256)[start:start + 128]
        if not torch.equal(lhs, changed_lhs):
            raise ValueError("exact reference requires identical focal operands")
        mixed = words(output, 8192)
        changed = (solo != mixed).nonzero().tolist()
        counts = Counter()
        updates = []
        for row, col in changed:
            expected = exact_dot_bf16(lhs[row].tolist(), rhs[col].tolist())
            category = ("solo" if int(solo[row, col]) == expected
                        else "mixed" if int(mixed[row, col]) == expected else "neither")
            counts[category] += 1
            if int(mixed[row, col]) != expected:
                updates.append([row, col, int(mixed[row, col]), expected])
        report.append(dict(rows=rows, focal_start=start, differing_words=len(changed),
                           exact_reference_agreement=dict(counts)))
        if plan is not None and rows == 2292:
            proposal = {"rows": rows, "start": start, "input_sha256": sha256(raw).hexdigest(),
                        "gate_sha256": sha256(output).hexdigest(), "updates": updates}
            if proposal not in plan:
                plan.append(proposal)
    return report

def screen_batch_invariant(groups, weight, device, stock, invariant, plans, *, certified=False):
    """Screen a whole projection on authentic inputs without substituting in serving."""
    import torch
    from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16

    accepted = {plan["rows"]: plan for plan in plans}
    if set(accepted) != {2164, 2292}:
        raise ValueError("candidate screen requires both frozen matched geometry plans")

    coords = {}
    for plan in plans:
        for row, col, _, exact in plan["updates"]:
            if coords.setdefault((row, col), exact) != exact:
                raise ValueError("candidate screen received conflicting exact words")
    held_out = [(i * 31, (i * 127 + 17) % 8192) for i in range(64)]
    held_out = [coord for coord in held_out if coord not in coords]

    if certified:
        from qwen_r9700_lab.linear_policy_evidence import validate_bf16_certificate_range

        validate_bf16_certificate_range(weight)
    device_weight = weight.to(device)
    frozen = {}
    outputs = {}
    comparisons = []
    for rows, start, raw, _ in groups:
        if rows not in accepted:
            continue
        plan = accepted[rows]
        if sha256(raw).hexdigest() != plan["input_sha256"] or start != plan["start"]:
            raise ValueError("candidate screen packed operands differ from sealed plan")
        batch = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(rows, 256)
        if certified and rows not in frozen:
            validate_bf16_certificate_range(batch)
        packed = batch.to(device)
        target = invariant(packed, device_weight)
        if target.shape != (rows, 8192) or target.dtype != torch.bfloat16:
            raise ValueError("candidate projection changed its BF16 output descriptor")
        span = plan["span"]
        result = target[start:start + span].contiguous()
        if rows in outputs and not torch.equal(result.view(torch.int16), outputs[rows].view(torch.int16)):
            raise ValueError("batch-invariant candidate failed within-geometry repeatability")
        if rows not in outputs:
            flipped = invariant(packed.flip((0,)), device_weight).flip((0,))
            permutation_equal = torch.equal(target.view(torch.int16), flipped.view(torch.int16))
            ref_input = batch[start:start + span].view(torch.uint16)
            rhs = weight.view(torch.uint16)
            for row, col in held_out:
                exact = exact_dot_bf16(ref_input[row].tolist(), rhs[col].tolist())
                if coords.setdefault((row, col), exact) != exact:
                    raise ValueError("held-out input exact reference changed")
            all_coords = list(coords)
            row_ids, col_ids = torch.tensor(all_coords, device=device).unbind(1)
            expected = torch.tensor(list(coords.values()), dtype=torch.int32, device=device)
            stored = result.view(torch.int16)[row_ids, col_ids].to(torch.int32) & 65535
            errors = (stored != expected).cpu().tolist()
            comparisons.append({"rows": rows, "permutation_equal": permutation_equal,
                                "packed_candidate_sha256": digest(target),
                                "unpermuted_candidate_sha256": digest(flipped),
                                "focal_candidate_sha256": digest(result),
                                "checked_words": len(errors), "exact_word_mismatches": sum(errors),
                                "held_out_words": len(held_out),
                                "held_out_mismatches": sum(errors[-len(held_out):]) if held_out else 0})
            outputs[rows] = result
            frozen[rows] = packed

    if set(outputs) != set(accepted):
        raise ValueError("candidate screen lacks verified stock operands")
    cross_shape = torch.equal(outputs[2164].view(torch.int16), outputs[2292].view(torch.int16))
    eligible = cross_shape and all(o["permutation_equal"] and not o["exact_word_mismatches"] for o in comparisons)
    timings = {}
    if eligible:
        for rows, batch in frozen.items():
            calls = {"stock": lambda: stock(batch, device_weight, None),
                     "candidate": lambda: invariant(batch, device_weight)}
            samples = {name: [] for name in calls}
            for _ in range(3):
                for call in calls.values():
                    call()
            for iteration in range(8):
                order = tuple(calls) if iteration % 2 == 0 else tuple(reversed(calls))
                for name in order:
                    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    first.record()
                    calls[name]()
                    last.record()
                    last.synchronize()
                    samples[name].append(first.elapsed_time(last))
            timings[rows] = samples
    return {"matched_focal_output_exact": cross_shape, "comparisons": comparisons,
            "exact_sample_and_invariance_passed": eligible, "isolated_eager_gpu_event_ms": timings}


def partitioned_hc_up(weight, device):
    """Reuse the already screened K16/N64 exact interval backend."""
    from functools import partial
    from bf16_partials_device import fused_partition_center
    from qsa_exact_operation_panel import build_partitioned_exact_projection
    from selective_fp64_device import reround_compact, round_interval

    project, _, rows = build_partitioned_exact_projection(
        weight.to(device), width=16, interval_round=round_interval, max_tile_rows=64,
        masked_recompute=partial(reround_compact, hc_up_wide=True),
        fused_center=partial(fused_partition_center, hc_up_wide=True, output_tile=64))
    if rows != 64:
        raise ValueError("partitioned HC-up changed the screened scratch geometry")
    return lambda batch, _: project(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--site", choices=SITES, default="attention")
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--device", type=int)
    parser.add_argument("--exact-reference", action="store_true")
    parser.add_argument("--intervention-plan", action="store_true")
    parser.add_argument("--verify-full-history", action="store_true")
    parser.add_argument("--full-intervention-plan", action="store_true")
    parser.add_argument("--matched-pair", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--screen-batch-invariant", action="store_true")
    variants.add_argument("--screen-partitioned-exact", action="store_true")
    args = parser.parse_args()
    if ((args.screen_batch_invariant or args.screen_partitioned_exact)
            and not (args.full_intervention_plan and args.matched_pair)):
        parser.error("projection screens require sealed matched full intervention plans")
    if args.matched_pair and not args.full_intervention_plan:
        parser.error("--matched-pair requires --full-intervention-plan")
    if args.full_intervention_plan and not args.verify_full_history:
        parser.error("--full-intervention-plan requires --verify-full-history")
    if args.verify_full_history and args.device is None:
        parser.error("--verify-full-history requires --device")
    if args.intervention_plan and not args.exact_reference:
        parser.error("--intervention-plan requires --exact-reference")
    if args.exact_reference and (args.model is None or args.device is not None):
        parser.error("--exact-reference requires --model and executes on CPU")
    groups = frames(args.capture, args.rank, args.site)
    if args.matched_pair and groups[3][0] == 2168:
        if args.site == "layer3-mlp" or SITES[args.site][-1] >= 4:
            if groups[3][1] != 4:
                raise ValueError("unexpected focal placement for the unplanned M2168 wave")
            # M2168 bypasses the preceding sealed QKV correction. Its stock
            # output still has to replay exactly, but it cannot supply the
            # matched-input oracle for this downstream projection.
        else:
            leaf = args.capture / f"hc-up-unplanned-rank-{args.rank}.jsonl"
            rows = [json.loads(line) for line in leaf.read_text().splitlines()]
            if rows != [{"rank": args.rank, "rows": 2168, "start": groups[3][1],
                         "status": "stock-unplanned"}]:
                raise ValueError("M2168 was not sealed as an unplanned stock observation")
    report = {"rank": args.rank, "site": args.site, "geometry": [group[:2] for group in groups]}
    if args.device is not None:
        if args.model is None:
            parser.error("--model is required for replay")
        import torch
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        torch.cuda.set_device(args.device)
        weight = load_weight(args.model, args.site)
        frozen = None
        if args.verify_full_history:
            stem, _, _, stage_prefix, _ = SITES[args.site]
            path = args.capture / f"{stem}-rank-{args.rank}.jsonl"
            frozen = [row["history"] for row in map(json.loads, path.read_text().splitlines())
                      if row["stage"] == f"{stage_prefix}up"]
            if len(frozen) != len(groups):
                raise ValueError("full HC-up history set differs from captured executions")
        plan = [] if args.full_intervention_plan else None
        report.update(weight_sha256=digest(weight),
                      observations=replay(groups, weight, rocm_unquantized_gemm_impl,
                                          f"cuda:{args.device}", frozen_histories=frozen,
                                          full_plan=plan, matched_pair=args.matched_pair,
                                          max_coordinates=4096 if args.site == "layer11-mlp" else 2048))
        if plan is not None:
            report["full_intervention_plan"] = plan
        if args.screen_batch_invariant:
            from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

            report["batch_invariant_screen"] = screen_batch_invariant(
                groups, weight, f"cuda:{args.device}", rocm_unquantized_gemm_impl, linear_batch_invariant, plan)
        if args.screen_partitioned_exact:
            device = f"cuda:{args.device}"
            report["partitioned_exact_screen"] = screen_batch_invariant(
                groups, weight, device, rocm_unquantized_gemm_impl, partitioned_hc_up(weight, device),
                plan, certified=True)
    if args.exact_reference:
        weight = load_weight(args.model, args.site)
        plan = [] if args.intervention_plan else None
        report.update(weight_sha256=digest(weight),
                      exact_reference=exact_adjudication(
                          groups, weight, plan=plan, skip_unplanned=SITES[args.site][-1] >= 6))
        if args.intervention_plan:
            report["intervention_plan"] = plan
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
