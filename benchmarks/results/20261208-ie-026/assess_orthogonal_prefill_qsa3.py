"""Verify the exact-layer QSA probe against the frozen GDN transfer."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_attn_hc1_candidate import certify_prefill_projection
from assess_grouped_hc_down_exact import private_bytes
from assess_independent_prefill_census import STEPS, read
from assess_prefill_gdn_transfer import assess as assess_gdn_transfer


def assess(run, frozen, block0_only, checkpoint, plan):
    previous = assess_gdn_transfer(frozen, block0_only)
    observed = assess_gdn_transfer(run, block0_only)
    reference_panels = [root / "panel-1" for root in (run, frozen)]
    for suffix in (".json", "-positions.json"):
        name = "on" + suffix
        if (reference_panels[0] / name).read_bytes() != (reference_panels[1] / name).read_bytes():
            raise ValueError(f"layer-bound QSA probe changed frozen response: {name}")
    now, old = (root / "observer" for root in reference_panels)
    projections, evidence = {}, {}
    for rank in (0, 1):
        name = f"prefill-decoder-census-rank-{rank}.json"
        if read(now, name) != read(old, name):
            raise ValueError(f"QSA probe changed decoder outputs on rank {rank}")
        for entry in (previous, observed):
            for receipt in entry["ranks"][rank]["receipts"].values():
                receipt.pop("gpu_ms")
        if previous["ranks"][rank] != observed["ranks"][rank]:
            raise ValueError(f"QSA probe changed GDN receipts on rank {rank}")
        a, b = (torch.load(BytesIO(private_bytes(root / f"prefill-scores-rank-{rank}.pt", 5 * 1024**2)),
                           map_location="cpu", weights_only=True) for root in (now, old))
        if not all(torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                   for step in STEPS for x, y in zip(a[step], b[step], strict=True)):
            raise ValueError(f"QSA probe changed raw scores on rank {rank}")
        rows = read(now, f"gdn1-prefill-operands-rank-{rank}.json")
        phases = {}
        for phase in ("input", "raw-qkv", "projection-input", "projection-output", "out_projection"):
            selected = [row for row in rows if row.get("phase") == f"frontier.layer3.{phase}"]
            if tuple(row["next_step"] for row in selected) != STEPS:
                raise ValueError(f"missing QSA {phase} capture on rank {rank}")
            solo = selected[0]["fingerprints"]
            phases[phase] = {row["next_step"]: sorted(key for key, value in row["fingerprints"].items()
                                                     if value != solo[key]) for row in selected}
            if phases[phase][21]:
                raise ValueError(f"repeat solo QSA {phase} changed on rank {rank}")
            if phase == "out_projection":
                projections[rank] = selected
        evidence[rank] = phases
    matched = all(len({row["fingerprints"]["normalized"] for row in phase}) == 1
                  for phase in projections.values())
    reference = certify_prefill_projection(run, projections, checkpoint, plan, layer=3, family="qsa",
                                            projection="self_attn.o_proj") if matched else None
    return dict(run=run.name, frozen=frozen.name, unchanged_gdn_checks=24, frozen_scores_exact=True,
                frozen_wire_exact=True, phases=evidence, checkpoint_reference=reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "block0_only", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.block0_only, args.checkpoint, args.plan), indent=2))
