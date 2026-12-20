"""Grade stock prefill placement and score evidence without reusing intervention certificates."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes


STEPS = (3, 6, 12, 21)


def read(root, name):
    return json.loads((root / name).read_text())


def assess(run, previous, *, block0=False, orthogonal=False):
    if (run / "observer-key").read_bytes() != (previous / "observer-key").read_bytes():
        raise ValueError("cannot compare prompt authentication across these runs")
    panel = run / "panel-1"
    waves = ("off-before", "on", "off-after")
    scores = [read(panel, wave + ".json") for wave in waves]
    fields = [{case: cell["fields"] for case, cell in wave["cases"].items()} for wave in scores]
    if not fields[0] == fields[1] == fields[2]:
        raise ValueError("stock observer changed the wire fields")
    positions = [(panel / (wave + "-positions.json")).read_bytes() for wave in waves]
    if not positions[0] == positions[1] == positions[2]:
        raise ValueError("stock observer changed the positional wire")
    now, old = (root / "observer/panel-1" for root in (run, previous))
    ranks = {}
    details = {}
    restored = read(run, "restored-stream.json") if (run / "restored-stream.json").exists() else None
    for rank in (0, 1):
        name = f"prefill-producer-rank-{rank}.json"
        admitted, earlier = read(now, name), read(old, name)
        if block0:
            if admitted != earlier:
                raise ValueError("Block 0 observer changed the frozen independent admission")
        elif orthogonal:
            if {entry["input_hmac"] for entry in admitted} != {entry["input_hmac"] for entry in earlier}:
                raise ValueError("orthogonal schedule changed the focal prompt")
        elif {entry["input_hmac"] for entry in admitted} & {entry["input_hmac"] for entry in earlier}:
            raise ValueError("independent prompt reused the original focal history")
        layouts = []
        for step, row, prior in zip(STEPS, admitted, earlier, strict=True):
            bounds, slot = row["query_starts"], row["slot"]
            widths = [hi - lo for lo, hi in zip(bounds, bounds[1:])]
            prior_bounds = prior["query_starts"]
            expected_widths = sorted(hi - lo for lo, hi in zip(prior_bounds, prior_bounds[1:]))
            if orthogonal:
                expected_widths = [32] if step in (3, 21) else [32, 34]
            if (row["step"] != step or row["positions"] != list(range(32))
                    or row["graph_mode"] != "NONE" or widths[slot] != 32
                    or sorted(widths) != expected_widths):
                raise ValueError("independent prompt geometry changed")
            layouts.append(dict(step=step, slot=slot, query_starts=bounds))
        earlier_layouts = [{k: entry[k] for k in ("step", "slot", "query_starts")} for entry in earlier]
        if orthogonal and not block0:
            if layouts[0] != earlier_layouts[0] or layouts[-1] != earlier_layouts[-1] or any(
                left["query_starts"][-1] == right["query_starts"][-1]
                for left, right in zip(layouts[1:3], earlier_layouts[1:3], strict=True)
            ):
                raise ValueError("orthogonal schedule did not isolate mixed batch geometry")
        elif layouts != earlier_layouts:
            raise ValueError("independent prompt changed the physical placement schedule")
        rows = read(now, f"prefill-decoder-census-rank-{rank}.json")
        if [(row["step"], row["layer"]) for row in rows] != [
            (step, layer) for step in STEPS for layer in range(40)
        ]:
            raise ValueError("decoder census is incomplete")
        solo = {row["layer"]: row["row_sha256"] for row in rows if row["step"] == 3}
        first = {step: next((row["layer"] for row in rows
                             if row["step"] == step and row["row_sha256"] != solo[row["layer"]]), None)
                 for step in STEPS}
        frame_path = now / f"prefill-scores-rank-{rank}.pt"
        frames = torch.load(BytesIO(private_bytes(frame_path, 5 * 1024**2)),
                            map_location="cpu", weights_only=True)
        if set(frames) != set(STEPS):
            raise ValueError("raw-score placements are incomplete")
        score_changes = {}
        for step in STEPS:
            changes = {}
            for name, width, raw, base in zip(("hidden", "logits"), (2048, 248320), frames[step], frames[3], strict=True):
                if raw.shape != (width,) or raw.dtype != torch.bfloat16 or not torch.isfinite(raw).all():
                    raise ValueError("unexpected prefill score evidence geometry")
                changes[name] = int((raw.view(torch.int16) != base.view(torch.int16)).sum())
            changes["argmax_agrees"] = int(frames[step][1].argmax()) == int(frames[3][1].argmax())
            score_changes[step] = changes
        if first[21] is not None or any(score_changes[21][field] for field in ("hidden", "logits")):
            raise ValueError("repeat-solo numerical control changed")
        if orthogonal:
            baseline = torch.load(BytesIO(private_bytes(old / frame_path.name, 5 * 1024**2)),
                                  map_location="cpu", weights_only=True)
            equality = {
                step: {kind: x.dtype == y.dtype and torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                       for kind, x, y in zip(("hidden", "logits"), frames[step], baseline[step], strict=True)}
                for step in STEPS
            }
            if not all(all(equality[step].values()) for step in (3, 21)):
                raise ValueError("orthogonal schedule changed the solo raw scores")
            details[rank] = dict(census_equal=rows == read(old, f"prefill-decoder-census-rank-{rank}.json"),
                                 scores=equality)
        if block0:
            if rows != read(old, f"prefill-decoder-census-rank-{rank}.json"):
                raise ValueError("Block 0 observer changed independent decoder outputs")
            baseline = torch.load(BytesIO(private_bytes(old / frame_path.name, 5 * 1024**2)),
                                  map_location="cpu", weights_only=True)
            if not all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                       for step in STEPS for a, b in zip(frames[step], baseline[step], strict=True)):
                raise ValueError("Block 0 observer changed independent raw scores")
            phase_rows = read(now, f"gdn1-prefill-operands-rank-{rank}.json")
            by_phase = {}
            for phase in ("attention_input", "projection", "kernel", "recurrent",
                          "out_projection", "attention_result"):
                records = [row for row in phase_rows if row.get("phase") == f"layer0.{phase}"]
                if tuple(row["next_step"] for row in records) != STEPS:
                    raise ValueError(f"missing frozen capture for Block 0 {phase}")
                expected = records[0]["fingerprints"]
                by_phase[phase] = {row["next_step"]: sorted(key for key, value in row["fingerprints"].items()
                                                             if expected[key] != value) for row in records}
            if any(by_step[21] for by_step in by_phase.values()):
                raise ValueError("a Block 0 repeat-solo operand changed")
            details[rank] = by_phase
        ranks[rank] = dict(layouts=layouts, first_unequal_block=first, score_changes=score_changes)
    if ranks[0] != ranks[1]:
        raise ValueError("rank summaries disagree")
    return dict(run=run.name, independent_focal_prompt=not orthogonal, observer_preserved_wire=True,
                original_physical_geometry_preserved=block0 or not orthogonal, ranks=ranks,
                wire_comparisons=scores[1]["comparisons"], endpoint_restoration=restored,
                block0_operand_changes=details if block0 else {},
                cross_schedule_stock_evidence=details if orthogonal else {})


def assess_block0_replay(run, frozen, certificate, *, focal_task, peer_task):
    panel, stock = (root / "panel-1" for root in (run, frozen))
    observer, old = (p / "observer" for p in (panel, stock))
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            name = wave + suffix
            if (panel / name).read_bytes() != (stock / name).read_bytes():
                raise ValueError(f"Block 0 replay changed observer-off evidence: {name}")
    post, pre = (read(path, "on.json") for path in (panel, stock))
    if not post["stable_solo"] or any(
        any(row["counters"].values()) for report in (pre, post) for row in report["cases"].values()
    ):
        raise ValueError("Block 0 replay changed solo stability or zero-draft admission")
    for wave, row in post["cases"].items():
        if row["fields"][peer_task] != pre["cases"][wave]["fields"][peer_task]:
            raise ValueError("Block 0 replay changed the C# peer")
    stream = read(run, "restored-stream.json")
    if not all(stream[k] for k in ("done", "content_chunks", "finish_events")):
        raise ValueError("Block 0 streaming restoration failed")
    result = {}
    for rank in (0, 1):
        name = f"prefill-producer-rank-{rank}.json"
        admission = read(observer, name)
        if admission != read(old, name):
            raise ValueError(f"Block 0 replay changed rank {rank} admission")
        cell = certificate[str(rank)]
        receipts = []
        for step, placement, admitted in zip(STEPS, cell["placements"], admission, strict=True):
            receipt = read(observer, f"prefill-gdn0-causal-rank-{rank}-step-{step:03}.json")
            if (receipt["rank"], receipt["step"], receipt["slot"], receipt["rows"],
                receipt["peers_exact"], receipt["effective_sha256"]) != (
                    rank, step, placement["slot"], 32, True, cell["exact_sha256"]):
                raise ValueError(f"Block 0 replay disagreed with the checkpoint on rank {rank}")
            if placement["step"] != step or admitted["step"] != step:
                raise ValueError("Block 0 certificate placement changed")
            receipts.append(receipt)
        rows = read(observer, f"prefill-decoder-census-rank-{rank}.json")
        if [(row["step"], row["layer"]) for row in rows] != [(step, layer) for step in STEPS for layer in range(40)]:
            raise ValueError("Missing Block 0 replay decoder exit evidence")
        solo = {row["layer"]: row["row_sha256"] for row in rows if row["step"] == STEPS[0]}
        first = {step: next((row["layer"] for row in rows
                             if row["step"] == step and row["row_sha256"] != solo[row["layer"]]), None)
                 for step in STEPS}
        if first[21] is not None or any(first[step] == 0 for step in (6, 12)):
            raise ValueError("Block 0 replay failed to preserve solo or equalize Block 0")
        frame_path = observer / f"prefill-scores-rank-{rank}.pt"
        frames = torch.load(BytesIO(private_bytes(frame_path, 5 * 1024**2)), map_location="cpu", weights_only=True)
        if set(frames) != set(STEPS):
            raise ValueError("Missing Block 0 replay score placements")
        scores = {}
        for step in STEPS:
            row = {}
            for key, width, value, baseline in zip(("hidden", "logits"), (2048, 248320),
                                                  frames[step], frames[3], strict=True):
                if value.shape != (width,) or value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
                    raise ValueError("Malformed Block 0 replay score")
                row[key] = int((value.view(torch.int16) != baseline.view(torch.int16)).sum())
            scores[step] = row
        if any(scores[21].values()):
            raise ValueError("Block 0 replay changed repeat-solo scores")
        result[rank] = {"first_unequal_block": first, "score_changes": scores, "receipts": receipts}
    if any(result[0][key] != result[1][key] for key in ("first_unequal_block", "score_changes")):
        raise ValueError("Block 0 replay TP ranks disagree")
    return {"ranks": result, "zero_drafts": True, "peer_wire_exact": True,
            "focal_wire": {wave: tasks[focal_task] for wave, tasks in post["comparisons"].items()},
            "endpoint_restoration": stream}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("previous", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--block0", action="store_true")
    mode.add_argument("--orthogonal", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.previous, block0=args.block0, orthogonal=args.orthogonal), indent=2))
