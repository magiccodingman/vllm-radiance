"""Authenticate a bounded projection window and certify sites with matched inputs."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_attn_hc1_candidate import certify_prefill_projection
from assess_independent_prefill_census import STEPS, read


def assess(run, frozen, checkpoint, plan, blocks, *, applied=None):
    panels = [root / "panel-1" for root in (run, frozen)]
    if applied is not None and applied + 1 != min(blocks):
        raise ValueError("the next capture window must immediately follow the applied block")
    waves = ("off-before", "on", "off-after") if applied is None else ("off-before", "off-after")
    for wave in waves:
        for suffix in (".json", "-positions.json"):
            name = wave + suffix
            if (panels[0] / name).read_bytes() != (panels[1] / name).read_bytes():
                raise ValueError(f"projection observer changed the frozen wire: {name}")
    now, prior = (panel / "observer" for panel in panels)
    prior_receipts = sorted(prior.glob("prefill-*-causal-rank-*-step-*.json"))
    if len(prior_receipts) != (min(blocks) - (applied is not None)) * 2 * len(STEPS):
        raise ValueError("projection window does not follow the authenticated prefix")
    for path in prior_receipts:
        a, b = (read(root, path.name) for root in (now, prior))
        for cell in (a, b):
            cell.pop("gpu_ms", None)
        if a != b or not a["peers_exact"] or not a["computed_from_live_operands"]:
            raise ValueError(f"an earlier intervention changed: {path.name}")
    projections = {block: {} for block in blocks}
    evidence, receipts, first_unequal = {}, {}, {}
    for rank in (0, 1):
        name = f"prefill-producer-rank-{rank}.json"
        if read(now, name) != read(prior, name):
            raise ValueError(f"observer changed {name}")
        name = f"prefill-decoder-census-rank-{rank}.json"
        census, previous = (read(root, name) for root in (now, prior))
        order = [(step, block) for step in STEPS for block in range(40)]
        if any([(row["step"], row["layer"]) for row in data] != order for data in (census, previous)):
            raise ValueError(f"incomplete decoder census on rank {rank}")
        solo = {row["layer"]: row["row_sha256"] for row in census if row["step"] == 3}
        first_unequal[rank] = {
            step: next((row["layer"] for row in census if row["step"] == step
                        and row["row_sha256"] != solo[row["layer"]]), None) for step in STEPS
        }
        if first_unequal[rank][21] is not None:
            raise ValueError(f"repeat solo decoder output changed on rank {rank}")
        if applied is None:
            if census != previous:
                raise ValueError(f"observer changed {name}")
            name = f"prefill-scores-rank-{rank}.pt"
            a, b = (torch.load(BytesIO(private_bytes(root / name, 5 * 1024**2)),
                               map_location="cpu", weights_only=True) for root in (now, prior))
            if set(a) != set(STEPS) or set(b) != set(STEPS) or any(
                not torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for step in STEPS for x, y in zip(a[step], b[step], strict=True)
            ):
                raise ValueError(f"observer changed raw scores on rank {rank}")
        else:
            if any(a != b for a, b in zip(census, previous, strict=True) if a["layer"] < applied):
                raise ValueError(f"earlier corrected boundary changed on rank {rank}")
            expected = read(now, f"prefill-gdn{applied}-reference.manifest")[str(rank)]["exact_sha256"]
            receipts[rank] = {}
            for step in STEPS:
                name = f"prefill-gdn{applied}-causal-rank-{rank}-step-{step:03}.json"
                cell = read(now, name)
                if (cell["rank"] != rank or cell["step"] != step or cell["rows"] != 32
                        or not cell["peers_exact"] or not cell["computed_from_live_operands"]
                        or cell["effective_sha256"] != expected):
                    raise ValueError(f"invalid live receipt: {name}")
                receipts[rank][step] = cell
        rows = read(now, f"gdn1-prefill-operands-rank-{rank}.json")
        phases = {}
        prefixes = tuple(f"frontier.layer{block}." for block in blocks)
        for phase in sorted({row["phase"] for row in rows if row["phase"].startswith(prefixes)}):
            captured = [row for row in rows if row["phase"] == phase]
            if tuple(row["next_step"] for row in captured) != STEPS:
                raise ValueError(f"incomplete {phase} capture on rank {rank}")
            baseline = captured[0]["fingerprints"]
            phases[phase] = {row["next_step"]: sorted(key for key, value in row["fingerprints"].items()
                                                     if baseline[key] != value) for row in captured}
            if phases[phase][21]:
                raise ValueError(f"repeat solo {phase} changed on rank {rank}")
            if phase.endswith(".out_projection"):
                block = int(phase.split(".")[-2].removeprefix("layer"))
                projections[block][rank] = captured
        evidence[rank] = phases
    references, unequal_inputs = {}, []
    plan.mkdir(mode=0o700)
    for block, by_rank in projections.items():
        if set(by_rank) != {0, 1}:
            raise ValueError(f"incomplete output projection capture for Block {block}")
        if any(len({row["fingerprints"]["normalized"] for row in rows}) != 1 for rows in by_rank.values()):
            unequal_inputs.append(block)
            continue
        family, projection = ("qsa", "self_attn.o_proj") if block % 4 == 3 else ("gdn", "linear_attn.out_proj")
        references[block] = certify_prefill_projection(run, by_rank, checkpoint, plan / f"block-{block}",
                                                       layer=block, family=family, projection=projection)
    return dict(run=run.name, frozen=frozen.name, frozen_observer_off_exact=True,
                frozen_scores_exact=True if applied is None else None,
                frozen_wire_exact=True if applied is None else None,
                applied=applied, applied_receipts=receipts, first_unequal_block=first_unequal,
                prior_projection_receipts_exact=len(prior_receipts), ranks=evidence,
                checkpoint_references=references, unequal_normalized_inputs=unequal_inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    parser.add_argument("blocks", type=int, nargs="+")
    parser.add_argument("--applied", type=int)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.checkpoint, args.plan, tuple(args.blocks), applied=args.applied), indent=2))
