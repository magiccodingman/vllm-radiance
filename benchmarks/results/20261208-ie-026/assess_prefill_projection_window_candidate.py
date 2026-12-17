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
    if blocks not in (tuple(range(7, 12)), tuple(range(7, 40))):
        raise ValueError("unexpected diagnostic window")
    preserved = sorted(prior.glob("prefill-*-causal-rank-*-step-*.json"))
    if len(preserved) != 48:
        raise ValueError("unexpected sealed prefix size")
    for path in preserved:
        a, b = (read(root, path.name) for root in (obs, prior))
        for cell in (a, b):
            cell.pop("gpu_ms")
        if a != b:
            raise ValueError(f"preserved intervention changed: {path.name}")

    checked, boundaries, score_changes = {}, {}, {}
    block6 = read(obs, "prefill-gdn6-reference.manifest")
    for rank in (0, 1):
        name = f"prefill-producer-rank-{rank}.json"
        admission = read(obs, name)
        if admission != read(prior, name) or tuple(row["step"] for row in admission) != STEPS:
            raise ValueError("frozen prefill schedule changed")
        if any(row["input_hmac"] != settings["focal_hmac"] for row in admission):
            raise ValueError("frozen request identity changed")
        for step in STEPS:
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
        if any(a != b for a, b in zip(census, earlier, strict=True) if a["layer"] < 6):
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
    return dict(run=run.name, frozen=frozen.name, observer_off_exact=True,
                prefix_projection_receipts_exact=len(preserved) + 8,
                certified_window_receipts=len(blocks) * 2 * len(STEPS),
                first_unequal_block=boundaries, score_changes=score_changes, ranks=checked, wire_comparisons=read(panels[0], "on.json")["comparisons"])


def assess_final_mixer(run, control):
    """Check that tracing preserved the frozen decoder and score results."""
    obs, prior = (root / "panel-1" / "observer" for root in (run, control))
    for wave in ("off-before", "off-after", "on"):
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
    evidence, first = {}, {}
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
            for step in STEPS for a, b in zip(samples[0][step], samples[1][step], strict=True)
        ):
            raise ValueError(f"final mixer observer changed raw score evidence on rank {rank}")
        rows = read(obs, f"gdn1-prefill-operands-rank-{rank}.json")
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
    return dict(run=run.name, control=control.name, score_and_wire_exact_to_control=True,
                frozen_projection_receipts_exact=len(receipts), first_unequal_phase=first, ranks=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--final-mixer", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = (assess_final_mixer(args.run, args.frozen) if args.final_mixer
              else assess(args.run, args.frozen, args.checkpoint))
    print(json.dumps(result, indent=2))
