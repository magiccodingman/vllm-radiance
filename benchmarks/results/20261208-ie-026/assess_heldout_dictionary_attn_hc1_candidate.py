"""Grade block-one attention HC closure after the sealed low-rank substitution."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from assess_heldout_dictionary_gdn import COALESCING_PLACEMENTS
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assess as assess_ple, assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from replay_qsa3_qkv import digest


def assess(root, stock, gdn, hc, ple, frontier, predecessor, *, coalescing=False, state_layer=0):
    report = assess_ple(root, stock, gdn, hc, ple, frontier, coalescing=coalescing, state_layer=state_layer)
    observer = root / "panel-1/observer"
    placements = COALESCING_PLACEMENTS if coalescing else assessed_placements(observer)[0]
    baseline = read(predecessor)
    if not coalescing:
        for current, previous in zip(report["sealed_placements"], baseline["sealed_placements"], strict=True):
            if any(current[key] != previous[key] for key in ("control_step", "slot", "rows")):
                raise ValueError("attention HC intervention changed an authenticated placement")
    focal_row = 3 if coalescing else 2
    position = 35 if coalescing else 48
    report["attn_hc1"] = {}
    for rank in (0, 1):
        reference = baseline["ranks"][str(rank)]
        raw = (observer / f"attn-hc1-rank-{rank}.raw").read_bytes()
        if len(raw) != 4 * 272 * 2 or hashlib.sha256(raw).hexdigest() != reference["down"]["cases"][0]["exact_sha256"]:
            raise ValueError("attention HC reference rows failed authentication")
        cases = []
        solo_up = None
        for layout, down_control in zip(placements, reference["down"]["cases"], strict=True):
            step, slot, rows = layout
            _, down = capture(observer, rank, *layout, reference["down"]["weight_sha256"],
                              family="attn-hc1", kind="down")
            if (digest(down["input"]) != down_control["input_sha256"]
                    or digest(down["stock"]) != down_control["stock_sha256"]):
                raise ValueError("attention HC candidate changed stock projection or input")
            stock_bytes = down["stock"].view(torch.uint8).numpy().tobytes()
            row_bytes = 272 * 2
            start, stop = focal_row * row_bytes, focal_row * row_bytes + 256 * 2
            effective = stock_bytes[:start] + raw[start:stop] + stock_bytes[stop:]
            receipt = read(observer / f"dictionary-attn-hc1-causal-rank-{rank}-step-{step:03}.json")
            if receipt != dict(rank=rank, step=step, slot=slot, rows=rows, position=position,
                               exact_sha256=down_control["exact_sha256"], preserved_rows_and_injection=True,
                               effective_sha256=hashlib.sha256(effective).hexdigest()):
                raise ValueError("effective HC projection differs from independent masked reconstruction")
            exact = [hashlib.sha256(effective[i:i + row_bytes]).hexdigest()
                     for i in range(0, len(effective), row_bytes)]
            if fingerprint(observer, rank, step, slot, "attn_hc1.down_effective") != exact:
                raise ValueError("attention HC low-rank mask, peer, or injection identity changed")
            _, up = capture(observer, rank, *layout, reference["up"]["weight_sha256"], family="attn-hc1", kind="up")
            if solo_up is None:
                solo_up = up
            words = up["stock"].view(torch.uint16).numpy()
            reference_words = solo_up["stock"].view(torch.uint16).numpy()
            cases.append(dict(
                step=step, slot=slot, rows=rows, effective_sha256=receipt["effective_sha256"],
                up_input_rows_exact=[digest(a) == digest(b) for a, b in
                                     zip(up["input"], solo_up["input"], strict=True)],
                up_stock_vs_solo=np.count_nonzero(words != reference_words, axis=1).tolist(),
            ))
        report["attn_hc1"][rank] = cases
    return report


def assess_prefill_writer(root, report, baseline):
    reads = report.pop("native_state_reads")
    if json.loads(json.dumps(reads)) != baseline["state_reads"]:
        raise ValueError("writer observer changed the frozen GDN entry state")
    observer = root / "panel-1/observer"
    evidence = {}
    for rank, cases in reads.items():
        writers = read(observer / f"gdn1-prefill-writer-rank-{rank}.json")
        links = []
        for entry in cases:
            state = entry["state"]
            slot = state["indices"][state["accepted_tokens"] - 1]
            candidates = [writer for writer in writers
                          if writer["slot"] == slot and writer["next_step"] <= entry["step"]]
            if not candidates:
                raise ValueError("no preceding prefill writer for the consumed recurrent slot")
            writer = candidates[-1]
            links.append(dict(read_step=entry["step"], writer=writer,
                              produced_matches_stored=writer["produced_sha256"] == writer["stored_sha256"],
                              stored_matches_read=writer["stored_sha256"] == state["recurrent_sha256"]))
        evidence[rank] = links
    return evidence


def assess_prefill_operands(root, writers, baseline, *, phase="kernel"):
    if json.loads(json.dumps(writers)) != baseline["prefill_writer"]:
        raise ValueError("operand capture changed the frozen GDN prefill writer links")
    observer = root / "panel-1/observer"
    result = {}
    for rank, links in writers.items():
        records = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        linked = []
        # Cache slot numbers are local to a layer. The focal 32-row
        # sequence has a unique length at each of these prefill calls.
        keys = ("next_step", "query_rows") if phase.startswith("layer0.") else ("next_step", "slot", "query_rows")
        for link in links:
            writer = link["writer"]
            matches = [
                record for record in records
                if record.get("phase", "kernel") == phase
                and all(record[k] == writer[k] for k in keys)
            ]
            if len(matches) != 1:
                raise ValueError("prefill writer lacks unique authenticated kernel operands")
            linked.append(matches[0])
        solo = linked[0]
        result[rank] = []
        for record in linked:
            if record["backend"] != solo["backend"] or record["fingerprints"].keys() != solo["fingerprints"].keys():
                raise ValueError("prefill operand coverage or backend changed across placements")
            differs = [key for key, value in record["fingerprints"].items()
                       if value != solo["fingerprints"][key]]
            result[rank].append(dict(**record, changed_operands=differs))
    return result


def certify_prefill_projection(root, projections, checkpoint, plan, *, layer=0,
                              family="gdn", projection="linear_attn.out_proj"):
    """Authenticate rank-local prefill operands and compute the checkpoint-backed reference."""
    from io import BytesIO

    import numpy as np
    import torch

    from assess_grouped_hc_down_exact import private_bytes
    from assess_heldout_dictionary_hc import write_private
    from assess_heldout_qsa7 import certified_tiles
    from assess_verifier_successor_qsa3_reference import out_weight
    from replay_qsa3_qkv import digest

    if plan is not None:
        plan.mkdir(mode=0o700)
    report = {}
    observer = root / "panel-1/observer"
    for rank, placements in projections.items():
        weight = out_weight(checkpoint, int(rank), layer=layer, projection=projection)
        weight_hash = digest(weight)
        certified = None
        records = []
        for placement in placements:
            step = placement["next_step"]
            name = f"{family}{layer}-prefill-proj-rank-{rank}-step-{step:03}.pt"
            frame = torch.load(BytesIO(private_bytes(observer / name, 320 * 1024)),
                               map_location="cpu", weights_only=True)
            fingerprints = placement["fingerprints"]
            if (frame.keys() != {"normalized", "local", "weight_sha256"}
                    or frame["weight_sha256"] != weight_hash
                    or any(frame[field].shape != (32, 2048) or frame[field].dtype != torch.bfloat16
                           or digest(frame[field]) != fingerprints[field] for field in ("normalized", "local"))):
                raise ValueError("prefill projection failed checkpoint or operand authentication")
            stock = frame["local"].view(torch.uint16).numpy()
            if certified is None:
                input_hash = fingerprints["normalized"]
                solo = stock
                tiles = list(certified_tiles(frame["normalized"].view(torch.uint16).numpy(),
                                             weight.view(torch.uint16).numpy()))
                certified = np.concatenate([part for _, part, _ in tiles])
                exact_hash = digest(torch.from_numpy(certified.copy()).view(torch.bfloat16))
                fallbacks = sum(count for _, _, count in tiles)
            if input_hash != fingerprints["normalized"]:
                raise ValueError("prefill projection no longer has matched normalized inputs")
            records.append(dict(step=step, slot=placement["slot"], rows=placement["query_rows"],
                                stock_sha256=fingerprints["local"],
                                stock_vs_solo=np.count_nonzero(stock != solo, axis=1).tolist(),
                                stock_vs_exact=np.count_nonzero(stock != certified, axis=1).tolist()))
        report[rank] = dict(weight_sha256=weight_hash, input_sha256=input_hash, exact_sha256=exact_hash,
                            certified_words=certified.size, integer_fallbacks=fallbacks, placements=records)
        if plan is not None:
            write_private(plan / f"rank-{rank}.raw", certified.tobytes())
    if plan is not None:
        write_private(plan / f"prefill-{family}{layer}-reference.json", json.dumps(report, sort_keys=True).encode())
    return report


def assess_gdn0_prefill_causal(root, stock, certificate, predecessor, *, state_layer=1):
    from assess_heldout_dictionary_gdn import inspect_case

    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("original endpoint stream was not restored")
    for wave in ("off-before", "off-after"):
        for extension in (".json", "-positions.json"):
            suffix = f"panel-1/{wave}{extension}"
            if (root / suffix).read_bytes() != (stock / suffix).read_bytes():
                raise ValueError("causal prefill intervention changed observer-off evidence")
    observer = root / "panel-1/observer"
    previous = predecessor / "panel-1/observer"
    cases = {}
    for rank in (0, 1):
        arm = certificate["certificate"][str(rank)]
        results = []
        solo = None
        solo_prefill = None
        captures = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        for (step, slot, rows), placement in zip(COALESCING_PLACEMENTS, arm["placements"], strict=True):
            if placement["step"] != step:
                raise ValueError("prefill certificate placement order changed")
            applied = read(observer / f"prefill-gdn0-causal-rank-{rank}-step-{step:03}.json")
            expected = dict(rank=rank, step=step, slot=placement["slot"], rows=32,
                            peers_exact=True, effective_sha256=arm["exact_sha256"])
            if applied != expected:
                raise ValueError("effective prefill projection differs from the certificate")
            frame = inspect_case(observer, rank, step, slot, rows, state_layer=state_layer)
            control = inspect_case(previous, rank, step, slot, rows, state_layer=1)
            if frame["opening"] != control["opening"] or frame["state"] is None:
                raise ValueError("causal prefill altered the matched verifier history")
            logit = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            exits = [fingerprint(observer, rank, step, slot, f"exit.{i:02d}.block") for i in range(40)]
            if solo is None:
                solo = frame, logit, exits
            prior_frame, prior_logit, prior_exits = solo
            state = frame["state"]
            prior_state = control["state"] if state_layer != 1 else state
            prefill = {}
            for phase in ("layer0.attention_result", "projection", "kernel"):
                physical_slot = (placement["slot"] if phase.startswith("layer0.")
                                 else prior_state["indices"][prior_state["accepted_tokens"] - 1])
                record, = [capture for capture in captures
                           if capture["next_step"] == step and capture["query_rows"] == 32
                           and capture["slot"] == physical_slot and capture.get("phase", "kernel") == phase]
                prefill[phase] = record["fingerprints"]
            if solo_prefill is None:
                solo_prefill = prefill
            results.append(dict(
                step=step, projection=applied,
                prefill_exact={phase: fingerprints == solo_prefill[phase]
                               for phase, fingerprints in prefill.items()},
                recurrent_sha256=state["recurrent_sha256"],
                recurrent_state_exact=state["recurrent_sha256"] == prior_frame["state"]["recurrent_sha256"],
                convolution_state_exact=state["convolution_sha256"] == prior_frame["state"]["convolution_sha256"],
                first_unequal_exit=next((i for i, (a, b) in enumerate(zip(exits, prior_exits, strict=True)) if a != b), None),
                raw_target_logits_exact=logit["hashes"]["target_logits"] == prior_logit["hashes"]["target_logits"],
                accepted_wire_exact=all(logit[key] == prior_logit[key]
                                        for key in ("accepted_wire_hmac", "sampled_count", "rejected_count")),
            ))
        cases[rank] = results
    return dict(ranks=cases, observer_off_exact=True, restored_stream=stream)


def certify_coalescing_block2(root, checkpoint, plan=None, *, candidate=False):
    import numpy as np
    import torch

    from assess_heldout_dictionary_gdn import inspect_case
    from assess_heldout_qsa7 import capture, certified_tiles
    from assess_heldout_dictionary_hc import write_private
    from replay_qkvz_family import checkpoint_weight
    from replay_qsa3_qkv import digest

    observer = root / "panel-1/observer"
    result = {}
    if plan is not None:
        plan.mkdir(mode=0o700)
    manifest = {}
    for rank in (0, 1):
        weight = checkpoint_weight(checkpoint, rank, layer=2)
        weight_hash = digest(weight)
        frames = []
        for layout in COALESCING_PLACEMENTS:
            step, slot, _ = layout
            witness, frame = capture(observer, rank, *layout, weight_hash, family="gdn2", kind="qkvz")
            state = inspect_case(observer, rank, *layout, state_layer=2)["state"]
            if state is None:
                raise ValueError("Block 2 native state read was not captured")
            if not candidate:
                for site, tensor in (("gdn.qkv", frame["stock"][:, :4096]), ("gdn.z", frame["stock"][:, 4096:])):
                    if [digest(row) for row in tensor] != fingerprint(observer, rank, step, slot, site):
                        raise ValueError("packed projection does not reproduce the consumed QKV or Z")
            frames.append((witness, frame, state))
        identity, solo, solo_state = frames[0]
        if any(witness != identity or not torch.equal(frame["input"], solo["input"])
               for witness, frame, _ in frames):
            raise ValueError("Block 2 capture lost matched projection inputs")
        tiles = list(certified_tiles(solo["input"].view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()))
        exact = np.concatenate([part for _, part, _ in tiles])
        cases = []
        for (step, slot, rows), (_, frame, state) in zip(COALESCING_PLACEMENTS, frames, strict=True):
            stock = frame["stock"].view(torch.uint16).numpy()
            before = solo["stock"].view(torch.uint16).numpy()
            if candidate:
                exact_tensor = torch.from_numpy(exact.copy()).view(torch.bfloat16)
                for site, tensor in (("gdn.qkv", exact_tensor[:, :4096]), ("gdn.z", exact_tensor[:, 4096:])):
                    if [digest(row) for row in tensor] != fingerprint(observer, rank, step, slot, site):
                        raise ValueError("live QKV or Z does not match the independent reference")
                applied = read(observer / f"coalescing-gdn2-causal-rank-{rank}-step-{step:03}.json")
                if applied != dict(rank=rank, step=step, slot=slot, rows=rows, peers_exact=True,
                                   effective_sha256=digest(exact_tensor)):
                    raise ValueError("Block 2 substitution receipt failed authentication")
            counts = {}
            for part, columns in (("qkv", slice(0, 4096)), ("z", slice(4096, 6144))):
                counts[part] = dict(stock_vs_solo=np.count_nonzero(stock[:, columns] != before[:, columns], axis=1).tolist(),
                                    stock_vs_exact=np.count_nonzero(stock[:, columns] != exact[:, columns], axis=1).tolist())
            cases.append(dict(step=step, slot=slot, rows=rows, comparisons=counts, state=state,
                              changed_state_fields=[key for key in (
                                  "accepted_tokens", "history_window", "convolution_sha256", "recurrent_sha256")
                                  if state[key] != solo_state[key]]))
        result[rank] = dict(weight_sha256=weight_hash, input_sha256=digest(solo["input"]),
                            exact_sha256=digest(torch.from_numpy(exact.copy()).view(torch.bfloat16)),
                            certified_words=exact.size, cases=cases)
        if plan is not None:
            manifest[rank] = dict(weight_sha256=weight_hash, input_sha256=digest(solo["input"]),
                                  exact_sha256=result[rank]["exact_sha256"], witness=identity,
                                  stock_by_step={str(layout[0]): digest(frame["stock"])
                                                 for layout, (_, frame, _) in zip(COALESCING_PLACEMENTS, frames, strict=True)})
            write_private(plan / f"gdn2-reference-rank-{rank}.raw", exact.tobytes())
    if plan is not None:
        write_private(plan / "gdn2-reference.json", json.dumps(manifest, sort_keys=True).encode())
    return result


def assess_coalescing_block2_writer(root, certificate):
    observer = root / "panel-1/observer"
    result = {}
    for rank, arm in certificate.items():
        writers = read(observer / f"gdn2-prefill-writer-rank-{rank}.json")
        operands = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        rows = []
        solo = None
        for case in arm["cases"]:
            step, state = case["step"], case["state"]
            offset = state["accepted_tokens"] - 1
            slot = state["indices"][offset]
            writer, = [row for row in writers if row["next_step"] == step and row["slot"] == slot]
            if state["history_window"][0] != 0 or state["indices"][0] != slot:
                raise ValueError("Block 2 prefill writer history is not the consumed native slice")
            phases = {}
            for phase in ("layer2.projection", "layer2.kernel"):
                phase_record, = [
                    row for row in operands if row.get("phase") == phase
                    and row["next_step"] == step and row["slot"] == slot and row["query_rows"] == 32
                ]
                phases[phase] = phase_record["fingerprints"]
            if solo is None:
                solo = phases
            rows.append(dict(
                step=step, writer=writer, produced_matches_stored=writer["produced_sha256"] == writer["stored_sha256"],
                recurrent_matches_read=writer["stored_sha256"] == state["recurrent_sha256"],
                convolution_matches_read=writer["history_sha256"] == state["convolution_sha256"],
                operands=phases, changed_operands={
                    phase: [key for key, value in fields.items() if value != solo[phase][key]]
                    for phase, fields in phases.items()
                },
            ))
        result[rank] = rows
    return result


def assess_block2_writer_frontier(root, writer, baseline, *, expanded_baseline=None):
    if json.loads(json.dumps(writer)) != baseline["writer"]:
        raise ValueError("decoder frontier changed the frozen Block 2 prefill writer or operands")
    observer = root / "panel-1/observer"
    phases = (
        "layer0.mlp_input", "layer0.mlp_result", "layer1.before_ple", "layer1.after_ple",
        "layer1.attention_input", "layer1.attention_result", "layer1.mlp_input", "layer1.mlp_result",
    )
    optional = set() if expanded_baseline is not None else {
        "layer1.attention_input", "layer1.attention_result", "layer1.mlp_input"
    }
    result = {}
    for rank, cases in writer.items():
        records = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        arm = {}
        for phase in phases:
            cells = [cell for cell in records if cell.get("phase") == f"frontier.{phase}" and cell["query_rows"] == 32]
            if not cells and phase in optional:
                continue
            if [cell["next_step"] for cell in cells] != [case["step"] for case in cases]:
                if phase in optional:
                    continue
                raise ValueError(f"incomplete authenticated writer frontier at {phase}")
            solo = cells[0]["fingerprints"]
            arm[phase] = [dict(step=cell["next_step"], fingerprints=cell["fingerprints"],
                               exact=cell["fingerprints"] == solo) for cell in cells]
        if expanded_baseline is not None and any(arm[phase] != prior
                                                 for phase, prior in expanded_baseline[str(rank)].items()):
            raise ValueError("expanded Block 1 observation changed a frozen decoder boundary")
        result[rank] = arm
    return result


def assess_gdn1_prefill_causal(root, report, reference):
    observer = root / "panel-1/observer"
    by_rank = {}
    for rank, placement_reports in report["ranks"].items():
        rank_certificate = reference["certificate"][str(rank)]
        footprints = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        basis = {}
        results = []
        for screened, placement in zip(placement_reports, rank_certificate["placements"], strict=True):
            step = screened["step"]
            if placement["step"] != step:
                raise ValueError("Block 1 prefill certificate placement order changed")
            observed = read(observer / f"prefill-gdn1-causal-rank-{rank}-step-{step:03}.json")
            expected = dict(rank=rank, step=step, slot=placement["slot"], rows=32,
                            peers_exact=True, effective_sha256=rank_certificate["exact_sha256"])
            if observed != expected:
                raise ValueError("Block 1 applied rows did not match the independent certificate")
            measured = {}
            for phase in ("frontier.layer1.attention_result", "frontier.layer1.mlp_result", "layer2.projection",
                          "layer2.kernel"):
                cell, = [row for row in footprints if row.get("phase") == phase and row["query_rows"] == 32
                         and row["next_step"] == step]
                fingerprints = cell["fingerprints"]
                measured[phase] = [key for key, value in fingerprints.items()
                                   if value != basis.setdefault(phase, fingerprints)[key]]
            results.append(dict(placement=observed, changed_prefill_fields=measured, verifier=screened))
        by_rank[rank] = results
    return dict(ranks=by_rank, observer_off_exact=report["observer_off_exact"],
                restored_stream=report["restored_stream"])


def assess_prefill_producer_only(root, certificates, *, live=False):
    observer = root / "panel-1/observer"
    panel = root / "panel-1"
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("producer-only endpoint restoration is unverified")
    for suffix in (".json", "-positions.json"):
        if (panel / f"off-before{suffix}").read_bytes() != (panel / f"off-after{suffix}").read_bytes():
            raise ValueError("producer-only observer-off responses changed")
    for wave in ("off-before", "on", "off-after"):
        wire = read(panel / f"{wave}.json")
        if not wire["stable_solo"] or any(any(case["counters"].values()) for case in wire["cases"].values()):
            raise ValueError("producer-only bracket changed solo repeatability or issued drafts")
    result = {}
    admissions = [read(observer / f"prefill-producer-rank-{rank}.json") for rank in (0, 1)]
    if admissions[0] != admissions[1] or [row["step"] for row in admissions[0]] != [3, 6, 12, 21]:
        raise ValueError("producer-only ranks did not observe the same four placements")
    for rank, placement_rows in enumerate(admissions):
        operands = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        writers = read(observer / f"gdn2-prefill-writer-rank-{rank}.json")
        baseline = {}
        results = []
        for placement in placement_rows:
            step = placement["step"]
            applied = []
            for block, certificate in certificates.items():
                record = read(observer / f"prefill-gdn{block}-causal-rank-{rank}-step-{step:03}.json")
                comparison = {key: value for key, value in record.items()
                              if key not in {"computed_from_live_operands", "workspace_bytes", "created_workspace", "gpu_ms"}}
                if comparison != dict(rank=rank, step=step, slot=record["slot"], rows=32, peers_exact=True,
                                      effective_sha256=certificate["certificate"][str(rank)]["exact_sha256"]):
                    raise ValueError("producer-only application differs from the checkpoint certificate")
                if live:
                    import math

                    if (not record.get("computed_from_live_operands")
                            or not 0 < record.get("workspace_bytes", 0) <= 16 * 1024**2
                            or not math.isfinite(record.get("gpu_ms", float("nan"))) or record["gpu_ms"] <= 0
                            or record.get("created_workspace") != (step == 3 and block == 0)):
                        raise ValueError("shared live projection did not use one bounded workspace per rank")
                applied.append(record)
            writer, = [record for record in writers if record["next_step"] == step]
            if writer["produced_sha256"] != writer["stored_sha256"]:
                raise ValueError("producer-only native recurrent write changed during storage")
            stages = {}
            for phase in ("layer0.attention_result", "frontier.layer1.attention_result",
                          "frontier.layer1.mlp_result", "layer2.projection", "layer2.kernel"):
                row, = [row for row in operands if row["next_step"] == step
                        and row["query_rows"] == 32 and row.get("phase") == phase]
                if phase.startswith("layer2.") and row["slot"] != writer["slot"]:
                    raise ValueError("producer-only Block 2 writer did not consume the observed operands")
                stages[phase] = row["fingerprints"]
            stages["layer2.state_write"] = {name: writer[name] for name in ("history_sha256", "produced_sha256")}
            if not baseline:
                baseline = stages
            results.append(dict(step=step, projections=applied, writer=writer,
                                changed_fields={phase: [field for field, sha in values.items()
                                                        if sha != baseline[phase][field]]
                                                for phase, values in stages.items()}))
        result[rank] = results
    return dict(admission=admissions[0], ranks=result, observer_off_exact=True,
                token_wire=read(panel / "on.json")["comparisons"], restored_stream=stream)


def assess_prefill_decoder_census(root, producer, baseline, *, candidate=False):
    observed = json.loads(json.dumps(producer))
    evidence = ["admission", "ranks", "observer_off_exact"]
    if candidate:
        for arms in observed["ranks"].values():
            for arm in arms:
                arm["projections"] = [
                    {key: value for key, value in projection.items() if key not in {
                        "computed_from_live_operands", "workspace_bytes", "created_workspace", "gpu_ms"
                    }} for projection in arm["projections"][:2]
                ]
    else:
        evidence.append("token_wire")
    for key in evidence:
        if observed[key] != baseline[key]:
            raise ValueError(f"decoder census changed the frozen producer {key}")
    observer = root / "panel-1/observer"
    steps = [row["step"] for row in producer["admission"]]
    result = {}
    for rank in (0, 1):
        rows = read(observer / f"prefill-decoder-census-rank-{rank}.json")
        expected = [(step, layer) for step in steps for layer in range(40)]
        if ([(row["step"], row["layer"]) for row in rows] != expected
                or any(len(row["row_sha256"]) != 32 for row in rows)):
            raise ValueError("decoder census lost placement or token coverage")
        solo = [row["row_sha256"] for row in rows[:40]]
        arms = []
        for index, step in enumerate(steps):
            differences = {}
            for row, control in zip(rows[index * 40:(index + 1) * 40], solo, strict=True):
                changed = [pos for pos, (actual, prior) in enumerate(zip(row["row_sha256"], control, strict=True))
                           if actual != prior]
                if changed:
                    differences[row["layer"]] = changed
            arms.append(dict(step=step, first_unequal_layer=next(iter(differences), None),
                             differing_rows=differences))
        if arms[-1]["differing_rows"]:
            raise ValueError("decoder census lost the repeated solo control")
        result[rank] = arms
    return dict(layers_per_rank=40, rows_per_layer=32, ranks=result,
                frozen_producer_exact=True, restored_stream=producer["restored_stream"])


def assess_prefill_residual_trace(root, baseline, sites):
    """Verify the frozen four-placement panel and grade captured residual boundaries."""
    observer = root / "observer/panel-1"
    frozen = baseline / "observer/panel-1"
    steps = (3, 6, 12, 21)
    ranks = {}
    for rank in (0, 1):
        name = f"prefill-decoder-census-rank-{rank}.json"
        if read(observer / name) != read(frozen / name):
            raise ValueError(f"rank {rank} decoder census drifted")
        for block in (0, 1, 2, 4):
            for step in steps:
                name = f"prefill-gdn{block}-causal-rank-{rank}-step-{step:03}.json"
                current = read(observer / name)
                prior = read(frozen / name)
                for receipt in (current, prior):
                    del receipt["gpu_ms"]
                if current != prior:
                    raise ValueError(f"frozen projection receipt drifted: {name}")
        records = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
        phases = {}
        for phase in sites:
            rows = [row for row in records if row["phase"] == phase]
            if tuple(row["next_step"] for row in rows) != steps:
                raise ValueError(f"rank {rank} phase {phase} lost a placement")
            solo = rows[0]["fingerprints"]
            changes = []
            for row in rows:
                observed = row["fingerprints"]
                if observed.keys() != solo.keys():
                    raise ValueError(f"rank {rank} phase {phase} changed operand coverage")
                changes.append([name for name in solo if observed[name] != solo[name]])
            if changes[-1]:
                raise ValueError(f"rank {rank} phase {phase} lost repeat-solo parity")
            phases[phase] = dict(steps=steps, changes=changes)
        ranks[rank] = phases
    return dict(run=root.name, baseline=baseline.name, frozen_census_exact=True,
                prior_projection_receipts_exact=32, phases=ranks)


def assess_prefill_output(root, census, baseline, checkpoint, plan=None, *, layer=2):
    if json.loads(json.dumps(census)) != baseline:
        raise ValueError("Block 2 output observer changed the frozen decoder census")
    observer = root / "panel-1/observer"
    phases = ("attention_input", "recurrent", "out_projection", "attention_result", "mlp_input")
    result = {}
    for phase in phases:
        result[phase] = {}
        for rank, arms in census["ranks"].items():
            records = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
            cells = [record for record in records if record.get("phase") == f"frontier.layer{layer}.{phase}"]
            if [cell["next_step"] for cell in cells] != [arm["step"] for arm in arms]:
                raise ValueError(f"incomplete Block {layer} prefill output phase {phase}")
            solo = cells[0]["fingerprints"]
            result[phase][rank] = [dict(**cell, changed_fields=[
                key for key, value in cell["fingerprints"].items() if value != solo[key]
            ]) for cell in cells]
    report = dict(phases=result, census_exact=True, restored_stream=census["restored_stream"])
    projection = result["out_projection"]
    if all("normalized" not in cell["changed_fields"] for arm in projection.values() for cell in arm):
        report["certificate"] = certify_prefill_projection(root, projection, checkpoint, plan, layer=layer)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "ple", "frontier", "predecessor"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--coalescing", action="store_true",
                        help="Use the coalescing witness; pass - for hc")
    parser.add_argument("--gdn1-entry", action="store_true")
    parser.add_argument("--gdn1-writer-baseline", type=Path)
    parser.add_argument("--gdn1-operands-baseline", type=Path)
    parser.add_argument("--gdn1-projections-baseline", type=Path)
    parser.add_argument("--prefill-frontier-baseline", type=Path)
    parser.add_argument("--gdn0-prefill-operands", type=Path)
    parser.add_argument("--gdn0-prefill-output", type=Path)
    parser.add_argument("--gdn0-checkpoint", type=Path)
    parser.add_argument("--gdn0-reference-plan", type=Path)
    parser.add_argument("--gdn0-causal-certificate", type=Path)
    parser.add_argument("--block2-baseline", type=Path)
    parser.add_argument("--block2-checkpoint", type=Path)
    parser.add_argument("--block2-frontier-baseline", type=Path)
    parser.add_argument("--block2-reference-plan", type=Path)
    parser.add_argument("--block2-candidate-baseline", type=Path)
    parser.add_argument("--block2-writer-baseline", type=Path)
    parser.add_argument("--block2-writer-frontier", type=Path)
    parser.add_argument("--block2-writer-mid-baseline", type=Path)
    parser.add_argument("--gdn1-prefill-output-checkpoint", type=Path)
    parser.add_argument("--gdn1-prefill-output-plan", type=Path)
    parser.add_argument("--gdn1-prefill-causal-certificate", type=Path)
    parser.add_argument("--prefill-producer-only", action="store_true")
    parser.add_argument("--prefill-decoder-census-baseline", type=Path)
    parser.add_argument("--prefill-block2-output-baseline", type=Path)
    parser.add_argument("--prefill-block2-output-checkpoint", type=Path)
    parser.add_argument("--prefill-block2-output-plan", type=Path)
    parser.add_argument("--prefill-block2-causal-certificate", type=Path)
    parser.add_argument("--prefill-output-layer", type=int, choices=(2, 4), default=2)
    parser.add_argument("--prefill-block4-live-certificate", type=Path)
    args = parser.parse_args()
    if args.prefill_block4_live_certificate and not args.prefill_block2_causal_certificate:
        parser.error("the shared family arm requires all four pinned CPU certificates")
    if args.prefill_block2_causal_certificate and not args.prefill_decoder_census_baseline:
        parser.error("Block 2 prefill intervention requires a frozen producer baseline")
    if bool(args.prefill_block2_output_baseline) != bool(args.prefill_block2_output_checkpoint) or (
            args.prefill_block2_output_checkpoint and not args.prefill_decoder_census_baseline):
        parser.error("Block 2 prefill output grading requires the checkpoint and frozen census")
    if args.prefill_decoder_census_baseline and not args.prefill_producer_only:
        parser.error("prefill census requires the producer-only receipt")
    if args.prefill_producer_only:
        if not (args.gdn0_causal_certificate and args.gdn1_prefill_causal_certificate and args.coalescing):
            parser.error("producer-only grading needs both frozen coalescing prefill certificates")
        certificates = {0: read(args.gdn0_causal_certificate), 1: read(args.gdn1_prefill_causal_certificate)}
        if args.prefill_block2_causal_certificate:
            certificates[2] = read(args.prefill_block2_causal_certificate)
        if args.prefill_block4_live_certificate:
            certificates[4] = read(args.prefill_block4_live_certificate)
        producer = assess_prefill_producer_only(args.root, certificates, live=args.prefill_block4_live_certificate is not None)
        report = producer
        if args.prefill_decoder_census_baseline:
            report = assess_prefill_decoder_census(
                args.root, producer, read(args.prefill_decoder_census_baseline), candidate=len(certificates) >= 3)
        if args.prefill_block2_causal_certificate:
            report["projection_receipts"] = {
                rank: [dict(step=arm["step"], blocks=dict(zip(certificates, arm["projections"], strict=True)))
                       if args.prefill_block4_live_certificate else arm["projections"][-1] for arm in arms]
                for rank, arms in producer["ranks"].items()
            }
            report["token_wire"] = producer["token_wire"]
        if args.prefill_block2_output_checkpoint:
            report = assess_prefill_output(
                args.root, report, read(args.prefill_block2_output_baseline),
                args.prefill_block2_output_checkpoint, args.prefill_block2_output_plan,
                layer=args.prefill_output_layer)
        print(json.dumps(report, indent=2))
        raise SystemExit(0)
    if args.gdn1_prefill_causal_certificate and not args.gdn0_causal_certificate:
        parser.error("Block 1 causal grading requires the frozen Block 0 prefill certificate")
    if args.gdn1_prefill_output_checkpoint and not args.block2_writer_mid_baseline:
        parser.error("Block 1 output tracing requires the expanded prefill frontier baseline")
    if args.gdn1_prefill_output_plan and not args.gdn1_prefill_output_checkpoint:
        parser.error("Block 1 reference staging requires a pinned checkpoint")
    if args.block2_writer_mid_baseline and not args.block2_writer_frontier:
        parser.error("expanded Block 1 tracing requires the prior prefill writer frontier")
    if args.block2_writer_frontier and not args.block2_writer_baseline:
        parser.error("writer frontier grading requires a frozen writer and projection-only baseline")
    if args.block2_writer_baseline and not args.block2_candidate_baseline:
        parser.error("Block 2 writer tracing requires the frozen projection-only intervention")
    if args.block2_candidate_baseline and not args.block2_checkpoint:
        parser.error("the Block 2 causal candidate requires the checkpoint")
    if args.block2_reference_plan and not args.block2_checkpoint:
        parser.error("Block 2 reference staging requires a pinned checkpoint")
    if bool(args.block2_checkpoint) != bool(args.block2_frontier_baseline) or (
            args.block2_checkpoint and not args.block2_baseline):
        parser.error("Block 2 certification requires the checkpoint and both frozen controls")
    if args.block2_baseline and not args.gdn0_causal_certificate:
        parser.error("the Block 2 observer requires the frozen prefill causal certificate")
    if args.gdn0_causal_certificate:
        if not args.coalescing:
            parser.error("prefill causal grading requires the coalescing witness")
        report = assess_gdn0_prefill_causal(
            args.root, args.stock, read(args.gdn0_causal_certificate), args.predecessor,
            state_layer=2 if (args.block2_checkpoint or args.gdn1_prefill_causal_certificate) else 1)
        if args.gdn1_prefill_causal_certificate:
            print(json.dumps(assess_gdn1_prefill_causal(
                args.root, report, read(args.gdn1_prefill_causal_certificate)), indent=2))
            raise SystemExit(0)
        if args.block2_baseline:
            from assess_heldout_dictionary_block2 import trace_block_two

            baseline = read(args.block2_baseline)
            actual = json.loads(json.dumps(report))
            if args.block2_checkpoint:
                fields = ("recurrent_sha256", "recurrent_state_exact", "convolution_state_exact")
                for key, rows in actual["ranks"].items():
                    for row, old in zip(rows, baseline["ranks"][key], strict=True):
                        for field in fields:
                            row[field] = old[field]
            if args.block2_candidate_baseline:
                for key, arms in actual["ranks"].items():
                    for current, old in zip(arms, baseline["ranks"][key], strict=True):
                        for field in ("first_unequal_exit", "raw_target_logits_exact"):
                            current[field] = old[field]
            if actual != baseline:
                raise ValueError("Block 2 observer changed the frozen causal verifier receipt")
            report["block_two"] = trace_block_two(args.root, COALESCING_PLACEMENTS, first_position=32)
        if args.block2_checkpoint:
            frozen = read(args.block2_frontier_baseline)["block_two"]
            actual = json.loads(json.dumps(report["block_two"]))
            if args.block2_candidate_baseline:
                for rank, rows in actual.items():
                    for frame, prior in zip(rows, frozen[rank], strict=True):
                        for field in ("step", "slot", "rows"):
                            if frame[field] != prior[field]:
                                raise ValueError("Block 2 candidate altered placement")
                        for site in ("layer2.input", "layer2.prior_block", "layer2.prior_injection",
                                     "layer2.attention_input", "gdn.a", "gdn.b"):
                            if frame["sites"][site] != prior["sites"][site]:
                                raise ValueError(f"Block 2 candidate changed admitted {site}")
            elif actual != frozen:
                raise ValueError("packed projection and state capture changed the frozen Block 2 frontier")
            report["block2_certificate"] = certify_coalescing_block2(
                args.root, args.block2_checkpoint, args.block2_reference_plan,
                candidate=args.block2_candidate_baseline is not None)
            if (args.block2_candidate_baseline and json.loads(json.dumps(report["block2_certificate"]))
                    != read(args.block2_candidate_baseline)["certificate"]):
                raise ValueError("Block 2 candidate changed stock operands, arithmetic, or native entry reads")
        if args.block2_writer_baseline:
            prior = read(args.block2_writer_baseline)
            compact = {
                str(rank): [dict(step=case["step"], differences=case["differences"]) for case in cases]
                for rank, cases in report["block_two"].items()
            }
            if compact != prior["frontier"] or json.loads(json.dumps(report["ranks"])) != prior["verifier"]:
                raise ValueError("prefill writer capture changed the sealed projection-only result")
            report["block2_writer"] = assess_coalescing_block2_writer(root=args.root,
                                                                     certificate=report["block2_certificate"])
        if args.block2_writer_frontier:
            report["block2_writer_frontier"] = assess_block2_writer_frontier(
                args.root, report["block2_writer"], read(args.block2_writer_frontier),
                expanded_baseline=read(args.block2_writer_mid_baseline)["frontier"]
                if args.block2_writer_mid_baseline else None)
        if args.gdn1_prefill_output_checkpoint:
            phases = ("frontier.layer1.recurrent", "frontier.layer1.out_projection")
            records = {phase: {} for phase in phases}
            observer = args.root / "panel-1/observer"
            for rank, arms in report["block2_writer_frontier"].items():
                rows = read(observer / f"gdn1-prefill-operands-rank-{rank}.json")
                for phase in phases:
                    views = [row for row in rows if row.get("phase") == phase and row["query_rows"] == 32]
                    if [row["next_step"] for row in views] != [cell["step"] for cell in arms["layer1.attention_result"]]:
                        raise ValueError(f"incomplete Block 1 output coverage for {phase}")
                    solo = views[0]["fingerprints"]
                    records[phase][rank] = [dict(**row, changed_fields=[
                        field for field, value in row["fingerprints"].items() if value != solo[field]
                    ]) for row in views]
            report["block1_output"] = records
            projections = records["frontier.layer1.out_projection"]
            if all("normalized" not in row["changed_fields"] for arm in projections.values() for row in arm):
                report["block1_output_certificate"] = certify_prefill_projection(
                    args.root, projections, args.gdn1_prefill_output_checkpoint, args.gdn1_prefill_output_plan,
                    layer=1)
        print(json.dumps(report, indent=2))
        raise SystemExit(0)
    if args.gdn0_reference_plan and not args.gdn0_checkpoint:
        parser.error("staging a reference requires the pinned checkpoint")
    if args.gdn0_checkpoint and not args.gdn0_prefill_output:
        parser.error("Block 0 certification requires the frozen rank-local output trace")
    if args.gdn0_prefill_output and not args.gdn0_prefill_operands:
        parser.error("Block 0 output grading requires the frozen Block 0 operand trace")
    if args.gdn0_prefill_operands and not args.prefill_frontier_baseline:
        parser.error("Block 0 operands require the frozen decoder frontier")
    if args.prefill_frontier_baseline and not args.gdn1_projections_baseline:
        parser.error("the decoder frontier requires frozen projection inputs")
    if args.gdn1_projections_baseline and not args.gdn1_operands_baseline:
        parser.error("projection grading requires the frozen prefill kernel operands")
    if args.gdn1_operands_baseline and not args.gdn1_writer_baseline:
        parser.error("prefill operands require the frozen writer comparison")
    if args.gdn1_writer_baseline and not args.gdn1_entry:
        parser.error("the writer comparison requires native GDN entry receipts")
    if args.gdn1_entry and not args.coalescing:
        parser.error("the GDN state read check requires the coalescing witness")
    if args.coalescing and args.hc != Path("-"):
        parser.error("coalescing uses the two-rank GDN control")
    torch.set_num_threads(1)
    report = assess(args.root, args.stock, args.gdn, args.hc, args.ple,
                    args.frontier, args.predecessor, coalescing=args.coalescing,
                    state_layer=1 if args.gdn1_entry else 0)
    if args.gdn1_writer_baseline:
        report["prefill_writer"] = assess_prefill_writer(args.root, report, read(args.gdn1_writer_baseline))
    if args.gdn1_operands_baseline:
        report["prefill_operands"] = assess_prefill_operands(
            args.root, report["prefill_writer"], read(args.gdn1_operands_baseline))
    if args.gdn1_projections_baseline:
        observed = json.loads(json.dumps(report["prefill_operands"]))
        if observed != read(args.gdn1_projections_baseline)["prefill_operands"]:
            raise ValueError("projection observer changed the frozen prefill kernel operands")
        report["prefill_projections"] = assess_prefill_operands(
            args.root, report["prefill_writer"], read(args.gdn1_operands_baseline), phase="projection")
    if args.prefill_frontier_baseline:
        expected = read(args.prefill_frontier_baseline)["prefill_projections"]
        if json.loads(json.dumps(report["prefill_projections"])) != expected:
            raise ValueError("decoder observer changed frozen projection inputs")
        phases = (
            "layer0.input", "layer0.attention_input", "layer0.attention_result", "layer0.mlp_input",
        )
        if args.gdn0_prefill_operands:
            phases = ("layer0.attention_input", "layer0.attention_result", "layer0.projection", "layer0.kernel")
        if args.gdn0_prefill_output:
            phases = ("layer0.attention_input", "layer0.attention_result",
                      "layer0.recurrent", "layer0.out_projection")
        report["prefill_frontier"] = {
            phase: assess_prefill_operands(args.root, report["prefill_writer"],
                                           read(args.gdn1_operands_baseline), phase=phase)
            for phase in phases
        }
    if args.gdn0_prefill_operands:
        retained = read(args.gdn0_prefill_operands)["prefill_frontier"]
        for phase in ("layer0.attention_input", "layer0.attention_result"):
            if json.loads(json.dumps(report["prefill_frontier"][phase])) != retained[phase]:
                raise ValueError("Block 0 operand observer changed its frozen input or output")
    if args.gdn0_prefill_output:
        ordered = report["prefill_frontier"]
        reference = read(args.gdn0_prefill_output)["prefill_frontier"]
        for phase in ("layer0.attention_input", "layer0.attention_result"):
            if json.loads(json.dumps(ordered[phase])) != reference[phase]:
                raise ValueError(f"output observer changed frozen {phase}")
    if args.gdn0_checkpoint:
        output_phase = report["prefill_frontier"]["layer0.out_projection"]
        expected = read(args.gdn0_prefill_output)["prefill_frontier"]["layer0.out_projection"]
        if json.loads(json.dumps(output_phase)) != expected:
            raise ValueError("operand capture changed the frozen rank-local projection")
        report["prefill_gdn0_certificate"] = certify_prefill_projection(
            args.root, output_phase, args.gdn0_checkpoint, args.gdn0_reference_plan)
    print(json.dumps(report, indent=2))
