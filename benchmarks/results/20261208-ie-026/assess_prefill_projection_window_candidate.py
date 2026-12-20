"""Independently certify every projection used by the alternate prefill window."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_qsa7 import certified_tiles
from assess_independent_prefill_census import STEPS, read
from assess_verifier_successor_qsa3_reference import out_weight
from replay_qsa3_qkv import digest


def assess(run, frozen, checkpoint):
    panels = [root / "panel-1" for root in (run, frozen)]
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            name = wave + suffix
            if (panels[0] / name).read_bytes() != (panels[1] / name).read_bytes():
                raise ValueError(f"observer-off control changed: {name}")
    obs, prior = (panel / "observer" for panel in panels)
    manifest = (obs / "prefill-window.manifest").read_bytes()
    if len(manifest) > 8192 or hashlib.sha256(manifest).hexdigest() != (obs / "prefill-window.seal").read_text():
        raise ValueError("window manifest failed authentication")
    settings = json.loads(manifest)
    blocks = tuple(sorted(int(block) for block in settings["blocks"]))
    if blocks not in (tuple(range(1, 7)), tuple(range(1, 40)), tuple(range(7, 12)), tuple(range(7, 40))):
        raise ValueError("unexpected diagnostic window")
    preserved = sorted(prior.glob("prefill-*-causal-rank-*-step-*.json"))
    early = blocks[0] == 1
    if len(preserved) != (8 if early else 48):
        raise ValueError("unexpected sealed prefix size")
    for path in preserved:
        a, b = (read(root, path.name) for root in (obs, prior))
        for cell in (a, b):
            cell.pop("gpu_ms", None)
        if a != b:
            raise ValueError(f"preserved intervention changed: {path.name}")

    checked, boundaries, score_changes = {}, {}, {}
    block6 = None if early else read(obs, "prefill-gdn6-reference.manifest")
    for rank in (0, 1):
        name = f"prefill-producer-rank-{rank}.json"
        admission = read(obs, name)
        if admission != read(prior, name) or tuple(row["step"] for row in admission) != STEPS:
            raise ValueError("frozen prefill schedule changed")
        if any(row["input_hmac"] != settings["focal_hmac"] for row in admission):
            raise ValueError("frozen request identity changed")
        for step in (() if early else STEPS):
            cell = read(obs, f"prefill-gdn6-causal-rank-{rank}-step-{step:03}.json")
            if (cell["rank"] != rank or cell["step"] != step or cell["rows"] != 32
                    or not cell["peers_exact"] or not cell["computed_from_live_operands"]
                    or cell["effective_sha256"] != block6[str(rank)]["exact_sha256"]):
                raise ValueError("Block 6 replay failed its independent certificate")
        name = f"prefill-decoder-census-rank-{rank}.json"
        census, earlier = (read(root, name) for root in (obs, prior))
        expected = [(step, block) for step in STEPS for block in range(40)]
        if any([(row["step"], row["layer"]) for row in data] != expected for data in (census, earlier)):
            raise ValueError("decoder census incomplete")
        if any(a != b for a, b in zip(census, earlier, strict=True) if a["layer"] < (1 if early else 6)):
            raise ValueError("pre-window decoder prefix changed")
        solo = {row["layer"]: row["row_sha256"] for row in census if row["step"] == 3}
        boundaries[rank] = {step: next((row["layer"] for row in census if row["step"] == step
                                       and row["row_sha256"] != solo[row["layer"]]), None) for step in STEPS}
        if boundaries[rank][21] is not None:
            raise ValueError("repeat solo changed decoder outputs")
        scores_file = obs / f"prefill-scores-rank-{rank}.pt"
        scores = torch.load(BytesIO(private_bytes(scores_file, 5 * 1024**2)),
                            map_location="cpu", weights_only=True)
        if set(scores) != set(STEPS):
            raise ValueError(f"missing score frames on rank {rank}")
        score_changes[rank] = {}
        for step in STEPS:
            cells = {}
            for name, size, value, reference in zip(("hidden", "logits"), (2048, 248320),
                                                    scores[step], scores[3], strict=True):
                if (value.shape != (size,) or value.dtype != torch.bfloat16
                        or not torch.isfinite(value).all()):
                    raise ValueError(f"unexpected {name} for rank {rank}, step {step}")
                cells[name] = dict(sha256=digest(value),
                                   different_words=int((value.view(torch.int16) != reference.view(torch.int16)).sum()))
            cells["argmax_agrees"] = int(scores[step][1].argmax()) == int(scores[3][1].argmax())
            score_changes[rank][step] = cells
        if any(score_changes[rank][21][key]["different_words"] for key in ("hidden", "logits")):
            raise ValueError(f"repeat solo score frame changed on rank {rank}")
        checked[rank] = {}
        for block in blocks:
            entry = settings["blocks"][str(block)]
            family, projection = ("qsa", "self_attn.o_proj") if block % 4 == 3 else ("gdn", "linear_attn.out_proj")
            if entry["family"] != family:
                raise ValueError("manifest changed the projection family")
            weight = out_weight(checkpoint, rank, layer=block, projection=projection)
            weight_sha = digest(weight)
            if weight_sha != entry["weight_sha256"][str(rank)]:
                raise ValueError(f"checkpoint weight differed at Block {block}, rank {rank}")
            file = obs / f"prefill-window-input-block-{block}-rank-{rank}.pt"
            focal = torch.load(BytesIO(private_bytes(file, 140 * 1024)), weights_only=True, map_location="cpu")
            if focal.shape != (32, 2048) or focal.dtype != torch.bfloat16:
                raise ValueError("unexpected retained focal projection input")
            pieces = list(certified_tiles(focal.view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()))
            expected = np.concatenate([part for _, part, _ in pieces])
            reference_sha = digest(torch.from_numpy(expected.copy()).view(torch.bfloat16))
            events = {}
            for step in STEPS:
                cell = read(obs, f"prefill-window-block-{block}-rank-{rank}-step-{step:03}.json")
                if cell.get("skipped_input_mismatch"):
                    if (not early or not settings.get("retain_input_mismatch")
                            or (cell["block"], cell["rank"], cell["step"], cell["family"]) != (block, rank, step, family)
                            or not cell["peers_exact"] or cell["weight_sha256"] != weight_sha
                            or cell["input_sha256"] == digest(focal)):
                        raise ValueError("Invalid skipped projection receipt")
                    events[step] = cell
                    continue
                if (cell["block"] != block or cell["rank"] != rank or cell["step"] != step
                        or cell["family"] != family or cell["input_sha256"] != digest(focal)
                        or cell["weight_sha256"] != weight_sha or not cell["peers_exact"]
                        or not 0 < cell["workspace_bytes"] <= 16 * 1024**2
                        or cell["candidate_sha256"] != reference_sha):
                    raise ValueError(f"independent certification failed for Block {block}, rank {rank}, step {step}")
                events[step] = cell
            checked[rank][block] = dict(certified_words=int(expected.size), reference_sha256=reference_sha,
                                        integer_fallbacks=sum(n for _, _, n in pieces), events=events)
    if score_changes[0] != score_changes[1]:
        raise ValueError("prefill score replicas differ across ranks")
    if early:
        reports = [read(panel, "on.json") for panel in panels]
        if not reports[0]["stable_solo"] or any(
            any(cell["counters"].values()) for report in reports for cell in report["cases"].values()
        ):
            raise ValueError("Early window violated the zero-draft or repeat-solo control")
        for wave, cell in reports[0]["cases"].items():
            if cell["fields"]["csharp-checked"] != reports[1]["cases"][wave]["fields"]["csharp-checked"]:
                raise ValueError("Early window changed the frozen C# peer")
    stream = read(run, "restored-stream.json")
    if not all(stream[key] for key in ("done", "content_chunks", "finish_events")):
        raise ValueError("Missing restored endpoint streaming evidence")
    skips = sum(bool(event.get("skipped_input_mismatch")) for rank in checked.values()
                for block in rank.values() for event in block["events"].values())
    return dict(run=run.name, frozen=frozen.name, observer_off_exact=True,
                prefix_projection_receipts_exact=len(preserved) + (0 if early else 8),
                certified_window_receipts=len(blocks) * 2 * len(STEPS) - skips,
                skipped_input_mismatch=skips, endpoint_restoration=stream,
                first_unequal_block=boundaries, score_changes=score_changes, ranks=checked, wire_comparisons=read(panels[0], "on.json")["comparisons"])


def assess_final_mixer(run, control, *, applied=False):
    """Verify frozen controls and trace the final mixer boundary."""
    obs, prior = (root / "panel-1" / "observer" for root in (run, control))
    waves = ("off-before", "off-after") if applied else ("off-before", "off-after", "on")
    for wave in waves:
        for suffix in (".json", "-positions.json"):
            name = wave + suffix
            if read(obs.parent, name) != read(prior.parent, name):
                raise ValueError(f"final mixer observer changed wire evidence: {name}")
    receipts = list(prior.glob("prefill-*-rank-*-step-*.json"))
    if len(receipts) != 320:
        raise ValueError(f"expected 320 frozen projection receipts, got {len(receipts)}")
    for path in receipts:
        a, b = (read(root, path.name) for root in (obs, prior))
        for event in (a, b):
            event.pop("gpu_ms", None)
        if a != b:
            raise ValueError(f"final mixer observer changed projection receipt: {path.name}")

    phases = ("entry", "combine_norm", "down", "silu", "up", "exit")
    if applied:
        phases = (*phases[:3], "down_effective", *phases[3:])
    evidence, first, raw_changes = {}, {}, {}
    for rank in (0, 1):
        for kind in ("producer", "decoder-census"):
            name = f"prefill-{kind}-rank-{rank}.json"
            if read(obs, name) != read(prior, name):
                raise ValueError(f"final mixer observer changed {name}")
        name = f"prefill-scores-rank-{rank}.pt"
        samples = [torch.load(BytesIO(private_bytes(root / name, 5 * 1024**2)),
                              map_location="cpu", weights_only=True) for root in (obs, prior)]
        if any(set(sample) != set(STEPS) for sample in samples) or any(
            not torch.equal(a.view(torch.int16), b.view(torch.int16))
            for step in ((3, 21) if applied else STEPS)
            for a, b in zip(samples[0][step], samples[1][step], strict=True)
        ):
            raise ValueError(f"final mixer observer changed raw score evidence on rank {rank}")
        if applied:
            raw_changes[rank] = {
                step: {name: int((a.view(torch.int16) != b.view(torch.int16)).sum())
                       for name, a, b in zip(("hidden", "logits"), samples[0][step], samples[1][3], strict=True)}
                for step in STEPS
            }
        rows = read(obs, f"gdn1-prefill-operands-rank-{rank}.json")
        if applied:
            frozen = read(prior, f"gdn1-prefill-operands-rank-{rank}.json")
            fixed = {f"frontier.final.{phase}" for phase in ("entry", "combine_norm", "down")}
            if [row for row in rows if row["phase"] in fixed] != [row for row in frozen if row["phase"] in fixed]:
                raise ValueError(f"final mixer replay changed pre-intervention evidence on rank {rank}")
        differences = {}
        for phase in phases:
            captured = [row for row in rows if row["phase"] == f"frontier.final.{phase}"]
            if tuple(row["next_step"] for row in captured) != STEPS:
                raise ValueError(f"incomplete final mixer {phase} capture on rank {rank}")
            baseline = captured[0]["fingerprints"]
            if not baseline or any(set(row["fingerprints"]) != set(baseline) for row in captured):
                raise ValueError(f"final mixer {phase} operand set changed on rank {rank}")
            differences[phase] = {
                row["next_step"]: sorted(key for key in baseline if baseline[key] != row["fingerprints"][key])
                for row in captured
            }
            if differences[phase][21]:
                raise ValueError(f"repeat solo final mixer {phase} changed on rank {rank}")
        evidence[rank] = differences
        first[rank] = {
            step: next((phase for phase in phases if differences[phase][step]), None)
            for step in (6, 12)
        }
    return dict(run=run.name, control=control.name, score_and_wire_exact_to_control=True if not applied else None,
                raw_differences_vs_stock_solo=raw_changes if applied else None,
                frozen_projection_receipts_exact=len(receipts), first_unequal_phase=first, ranks=evidence)


def assess_final_down(run, control, checkpoint):
    from safetensors import safe_open

    report = assess_final_mixer(run, control)
    key = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
    shard = read(checkpoint, "model.safetensors.index.json")["weight_map"][key]
    if Path(shard).name != shard:
        raise ValueError("invalid checkpoint shard")
    with safe_open(checkpoint / shard, framework="pt", device="cpu") as tensors:
        weight = tensors.get_tensor(key)
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.numel() * 2 > 16 * 1024**2:
        raise ValueError("unexpected final mixer checkpoint weight")
    obs = run / "panel-1" / "observer"
    weight_sha = digest(weight)
    ranks = {}
    for rank in (0, 1):
        traces = read(obs, f"gdn1-prefill-operands-rank-{rank}.json")
        frames = {}
        for step in STEPS:
            path = obs / f"final-mixer-down-rank-{rank}-step-{step:03}.pt"
            payload = torch.load(BytesIO(private_bytes(path, 1024**2)), weights_only=True, map_location="cpu")
            xn, stock = payload["normalized"], payload["lowrank"]
            trace, = (row for row in traces if row["next_step"] == step and row["phase"] == "frontier.final.down")
            if (payload["weight_sha256"] != weight_sha
                    or xn.shape != (32, weight.shape[1]) or stock.shape != (32, weight.shape[0])
                    or xn.dtype != torch.bfloat16 or stock.dtype != torch.bfloat16
                    or trace["fingerprints"] != {"normalized": digest(xn), "lowrank": digest(stock)}):
                raise ValueError(f"final mixer operand authentication failed on rank {rank}, step {step}")
            frames[step] = xn, stock
        xn, solo = frames[3]
        if any(digest(operands) != digest(xn) for operands, _ in frames.values()):
            raise ValueError("final mixer operand changed with placement")
        tiles = list(certified_tiles(xn.view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()))
        reference = torch.from_numpy(np.concatenate([part for _, part, _ in tiles]).copy())
        differences = {}
        for step, (_, stock) in frames.items():
            words = stock.view(torch.uint16)
            differences[step] = dict(vs_reference=int((words != reference).sum()),
                                     vs_solo=int((words != solo.view(torch.uint16)).sum()),
                                     stock_sha256=digest(stock))
        if differences[21]["vs_solo"] or not all(differences[step]["vs_solo"] for step in (6, 12)):
            raise ValueError(f"stock geometry witness did not reproduce on rank {rank}")
        ranks[rank] = dict(weight_sha256=weight_sha, normalized_sha256=digest(xn),
                           reference_sha256=digest(reference.view(torch.bfloat16)),
                           reference_words=reference.numel(),
                           integer_fallbacks=sum(count for _, _, count in tiles), differences=differences)
    report["independent_arithmetic"] = ranks
    return report


def assess_final_apply(run, control, certificate):
    report = assess_final_mixer(run, control, applied=True)
    obs = run / "panel-1" / "observer"
    expected = json.loads(certificate.read_text())["independent_arithmetic"]
    receipts = {}
    for rank in (0, 1):
        receipts[rank] = {}
        cell = expected[str(rank)]
        for step in STEPS:
            receipt = read(obs, f"final-down-apply-rank-{rank}-step-{step:03}.json")
            if (receipt["rank"] != rank or receipt["step"] != step or receipt["peers_exact"] is not True
                    or not 0 < receipt["workspace_bytes"] <= 16 * 1024**2
                    or receipt["stock_sha256"] != cell["differences"][str(step)]["stock_sha256"]
                    or receipt["candidate_sha256"] != cell["reference_sha256"]):
                raise ValueError(f"final mixer replay failed independent guard on rank {rank}, step {step}")
            receipts[rank][step] = receipt
    now, old = (read(root / "panel-1", "on-positions.json") for root in (run, control))
    for case in now:
        if now[case]["csharp-checked"] != old[case]["csharp-checked"]:
            raise ValueError("final mixer replay changed the C# peer positions")
    if any(now[case] != old[case] for case in ("solo_before", "solo_after")):
        raise ValueError("final mixer replay changed solo wire positions")
    report["apply_receipts"] = receipts
    report["peer_and_solo_wire_exact"] = True
    report["wire_comparisons"] = read(run / "panel-1", "on.json")["comparisons"]
    return report


def assess_final_head(run, checkpoint, applied_report):
    from safetensors import safe_open

    report = json.loads(applied_report.read_text())
    prior_mixer = (report.get("peer_and_solo_wire_exact") is True
                   and report.get("frozen_projection_receipts_exact") == 320)
    live_decoder = (report.get("observer_off_exact") is True
                    and report.get("prefix_projection_receipts_exact") == 8
                    and report.get("certified_window_receipts") == 312
                    and report.get("skipped_input_mismatch") == 0
                    and all(value is None for rank in report["first_unequal_block"].values() for value in rank.values())
                    and all(cell["hidden"]["different_words"] == 0
                            for rank in report["score_changes"].values() for cell in rank.values()))
    if report["run"] != run.name or not (prior_mixer or live_decoder):
        raise ValueError("matched-hidden receipt does not authenticate this run")
    obs = run / "panel-1" / "observer"
    samples = [torch.load(BytesIO(private_bytes(obs / f"prefill-scores-rank-{rank}.pt", 5 * 1024**2)),
                          map_location="cpu", weights_only=True) for rank in (0, 1)]
    hidden, solo_scores = samples[0][3]
    if (hidden.shape != (2048,) or solo_scores.shape != (248320,)
            or any(value.dtype != torch.bfloat16 for value in (hidden, solo_scores))
            or any(set(by_step) != set(STEPS) for by_step in samples)
            or any(digest(by_step[step][0]) != digest(hidden) for by_step in samples for step in STEPS)
            or any(digest(samples[0][step][1]) != digest(samples[1][step][1]) for step in STEPS)):
        raise ValueError("raw head witness differs in operands or combined rank output")
    key = "lm_head.weight"
    shard = read(checkpoint, "model.safetensors.index.json")["weight_map"][key]
    if Path(shard).name != shard:
        raise ValueError("invalid checkpoint shard")
    rank_cells = {}
    with safe_open(checkpoint / shard, framework="pt", device="cpu") as tensors:
        weight = tensors.get_slice(key)
        if weight.get_shape() != [248320, 2048]:
            raise ValueError("unexpected checkpoint vocabulary layout")
        for rank in (0, 1):
            start = rank * 124160
            tile_weights = weight[start:start + 124160]
            if tile_weights.dtype != torch.bfloat16:
                raise ValueError("unexpected vocabulary precision")
            tiles = list(certified_tiles(hidden.reshape(1, -1).view(torch.uint16).numpy(),
                                         tile_weights.view(torch.uint16).numpy()))
            reference = torch.from_numpy(np.concatenate([part for _, part, _ in tiles]).reshape(-1).copy())
            differences = {}
            for step in STEPS:
                stock = samples[0][step][1][start:start + 124160]
                baseline = solo_scores[start:start + 124160]
                differences[step] = dict(stock_sha256=digest(stock),
                                         vs_reference=int((stock.view(torch.uint16) != reference).sum()),
                                         vs_solo=int((stock.view(torch.uint16) != baseline.view(torch.uint16)).sum()))
            rank_cells[rank] = dict(checkpoint_weight_sha256=digest(tile_weights),
                                    reference_sha256=digest(reference.view(torch.bfloat16)),
                                    certified_words=reference.numel(),
                                    integer_fallbacks=sum(count for _, _, count in tiles), differences=differences)
    return dict(run=run.name, hidden_sha256=digest(hidden), ranks=rank_cells)


def assess_final_head_apply(run, control, certificate, *, fresh_prefill=False):
    obs, prior = (root / "panel-1" / "observer" for root in (run, control))
    reference = json.loads(certificate.read_text())
    if reference["run"] != control.name:
        raise ValueError("head certificate belongs to a different control")
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            if read(obs.parent, wave + suffix) != read(prior.parent, wave + suffix):
                raise ValueError("head candidate changed observer-off wire")
    upstream = [("prefill-*-rank-*-step-*.json", 320)]
    if not fresh_prefill:
        upstream.append(("final-down-apply-rank-*-step-*.json", 8))
    for pattern, count in upstream:
        paths = list(prior.glob(pattern))
        if len(paths) != count:
            raise ValueError(f"missing upstream {pattern} control evidence")
        for path in paths:
            a, b = (read(root, path.name) for root in (obs, prior))
            for frame in (a, b):
                frame.pop("gpu_ms", None)
                frame.pop("setup_and_projection_gpu_ms", None)
            if a != b:
                raise ValueError(f"head candidate changed upstream evidence in {path.name}")
    receipts = {}
    for rank in (0, 1):
        for kind in ("producer", "decoder-census"):
            name = f"prefill-{kind}-rank-{rank}.json"
            if read(obs, name) != read(prior, name):
                raise ValueError(f"head candidate changed {name}")
        name = f"prefill-scores-rank-{rank}.pt"
        frames = torch.load(BytesIO(private_bytes(obs / name, 5 * 1024**2)),
                            map_location="cpu", weights_only=True)
        if set(frames) != set(STEPS):
            raise ValueError("head candidate score matrix is incomplete")
        receipts[rank] = {}
        for step in STEPS:
            hidden, logits = frames[step]
            if (hidden.shape != (2048,) or logits.shape != (248320,)
                    or hidden.dtype != torch.bfloat16 or logits.dtype != torch.bfloat16
                    or digest(hidden) != reference["hidden_sha256"]):
                raise ValueError("head candidate changed the certified input")
            for shard in (0, 1):
                expect = reference["ranks"][str(shard)]["reference_sha256"]
                if digest(logits[shard * 124160:(shard + 1) * 124160]) != expect:
                    raise ValueError(f"combined head deviates from reference on rank {rank}, step {step}")
            name = f"final-head-apply-rank-{rank}-step-{step:03}.json"
            receipt = read(obs, name)
            cell = reference["ranks"][str(rank)]
            if (receipt["rank"] != rank or receipt["step"] != step or receipt["peers_exact"] is not True
                    or not 0 < receipt["max_declared_tile_workspace_bytes"] <= 64 * 1024**2
                    or receipt["stock_sha256"] != cell["differences"][str(step)]["stock_sha256"]
                    or receipt["candidate_sha256"] != cell["reference_sha256"]):
                raise ValueError(f"head candidate failed independent reference on rank {rank}, step {step}")
            receipts[rank][step] = receipt
    now, old = (read(root / "panel-1", "on-positions.json") for root in (run, control))
    if any(now[case]["csharp-checked"] != old[case]["csharp-checked"] for case in now):
        raise ValueError("head candidate changed C# positional wire control")
    comparisons = read(obs.parent, "on.json")["comparisons"]
    expected_fields = dict.fromkeys(("token_ids", "text", "finish_reason", "logprobs"), True)
    focal_task = "python-arithmetic-v2" if fresh_prefill else "python-arithmetic"
    expected_cases = dict.fromkeys(("csharp-checked", focal_task), expected_fields)
    if comparisons != dict.fromkeys(("paired_first", "paired_reversed"), expected_cases):
        raise ValueError("head candidate lost paired versus solo wire parity")
    stream = read(run, "restored-stream.json")
    if not all(stream[key] for key in ("done", "content_chunks", "finish_events")):
        raise ValueError("Head candidate did not restore the original stream")
    if fresh_prefill:
        reports = [read(root / "panel-1", "on.json") for root in (run, control)]
        if any(any(cell["counters"].values()) for report in reports for cell in report["cases"].values()):
            raise ValueError("Fresh prefill vocabulary panel issued drafts")
    return dict(run=run.name, control=control.name, frozen_projection_receipts_exact=sum(n for _, n in upstream),
                endpoint_restoration=stream,
                raw_all_steps_exact_to_reference=True, stock_observer_off_and_peer_wire_exact=True,
                wire_comparisons=comparisons, receipts=receipts)


def assess_final_head_effects(run, control, certificate):
    """Quantify the downstream effects of canonical scores without resampling."""
    verified = assess_final_head_apply(run, control, certificate)
    archive = []
    for root in (run, control):
        path = root / "panel-1/observer/prefill-scores-rank-0.pt"
        archive.append(torch.load(BytesIO(private_bytes(path, 5 * 1024**2)), map_location="cpu", weights_only=True))
    canonical, stock = archive
    effects = {}
    for step in STEPS:
        current = canonical[step][1].double()
        previous = stock[step][1].double()
        if not (torch.isfinite(current).all() and torch.isfinite(previous).all()):
            raise ValueError("nonfinite score in certified final head panel")
        canonical_top = current.topk(20).indices
        stock_top = previous.topk(20).indices
        log_current = current.log_softmax(dim=0)
        log_previous = previous.log_softmax(dim=0)
        effects[step] = dict(
            changed_bf16_words=int((canonical[step][1].view(torch.int16) != stock[step][1].view(torch.int16)).sum()),
            max_absolute_logit_delta=float((current - previous).abs().max()),
            top1_agrees=int(canonical_top[0]) == int(stock_top[0]),
            top5_order_agrees=torch.equal(canonical_top[:5], stock_top[:5]),
            top20_order_agrees=torch.equal(canonical_top, stock_top),
            stock_top1_margin=float(previous[stock_top[0]] - previous[stock_top[1]]),
            canonical_top1_margin=float(current[canonical_top[0]] - current[canonical_top[1]]),
            kl_canonical_to_stock=float((log_current.exp() * (log_current - log_previous)).sum()),
            total_variation=float((log_current.exp() - log_previous.exp()).abs().sum() / 2),
        )
    return dict(run=verified["run"], control=verified["control"], downstream_score_effects=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "checkpoint"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final-mixer", action="store_true")
    mode.add_argument("--final-down", action="store_true")
    mode.add_argument("--final-apply", action="store_true")
    mode.add_argument("--final-head", type=Path)
    mode.add_argument("--final-head-apply", action="store_true")
    mode.add_argument("--final-head-effects", action="store_true")
    parser.add_argument("--fresh-prefill", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.final_head_effects:
        result = assess_final_head_effects(args.run, args.frozen, args.checkpoint)
    elif args.final_head_apply:
        result = assess_final_head_apply(args.run, args.frozen, args.checkpoint, fresh_prefill=args.fresh_prefill)
    elif args.final_head:
        result = assess_final_head(args.run, args.checkpoint, args.final_head)
    elif args.final_apply:
        result = assess_final_apply(args.run, args.frozen, args.checkpoint)
    elif args.final_down:
        result = assess_final_down(args.run, args.frozen, args.checkpoint)
    elif args.final_mixer:
        result = assess_final_mixer(args.run, args.frozen)
    else:
        result = assess(args.run, args.frozen, args.checkpoint)
    print(json.dumps(result, indent=2))
