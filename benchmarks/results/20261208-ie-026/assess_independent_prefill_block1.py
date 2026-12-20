"""Grade a Block 1 probe against the independent Block 0 intervention run."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_attn_hc1_candidate import certify_prefill_projection
from assess_independent_prefill_census import STEPS, read


def assess(run, frozen, checkpoint, plan):
    panels = [parent / "panel-1" for parent in (run, frozen)]
    for wave in ("off-before", "on", "off-after"):
        for suffix in (".json", "-positions.json"):
            name = wave + suffix
            if (panels[0] / name).read_bytes() != (panels[1] / name).read_bytes():
                raise ValueError(f"Block 1 observer changed frozen wire evidence: {name}")

    def read_scores(archive, rank):
        path = archive / f"prefill-scores-rank-{rank}.pt"
        return torch.load(BytesIO(private_bytes(path, 5 * 1024**2)),
                          map_location="cpu", weights_only=True)

    new, old = [panel / "observer" for panel in panels]
    evidence, projections = {}, {}
    for rank in (0, 1):
        for topic in ("prefill-producer", "prefill-decoder-census"):
            name = f"{topic}-rank-{rank}.json"
            if read(new, name) != read(old, name):
                raise ValueError(f"probe changed {topic} on rank {rank}")
        for step in STEPS:
            name = f"prefill-gdn0-causal-rank-{rank}-step-{step:03}.json"
            a, b = (read(archive, name) for archive in (new, old))
            for cell in (a, b):
                cell.pop("gpu_ms")
            if a != b:
                raise ValueError(f"Block 0 intervention changed on rank {rank}, step {step}")
        a, b = (read_scores(archive, rank) for archive in (new, old))
        if set(a) != set(b) or not all(
            x.dtype == y.dtype and torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for step in STEPS for x, y in zip(a[step], b[step], strict=True)
        ):
            raise ValueError(f"probe changed the focal raw scores on rank {rank}")
        operands = read(new, f"gdn1-prefill-operands-rank-{rank}.json")
        phases = {}
        for phase in sorted({record.get("phase", "kernel") for record in operands}):
            records = [record for record in operands if record.get("phase", "kernel") == phase]
            if tuple(record["next_step"] for record in records) != STEPS:
                raise ValueError(f"incomplete capture of rank {rank}, phase {phase}")
            solo = records[0]["fingerprints"]
            phases[phase] = {
                record["next_step"]: sorted(key for key, val in record["fingerprints"].items()
                                            if solo[key] != val)
                for record in records
            }
            if phases[phase][21]:
                raise ValueError(f"repeat solo operands changed on rank {rank}, phase {phase}")
            if phase == "frontier.layer1.out_projection":
                projections[rank] = records
        evidence[rank] = phases
    if set(projections) != {0, 1}:
        raise ValueError("missing Block 1 output projection capture")
    matched = all(len({record["fingerprints"]["normalized"] for record in rows}) == 1
                  for rows in projections.values())
    cert = certify_prefill_projection(run, projections, checkpoint, plan, layer=1) if matched else None
    return dict(run=run.name, frozen=frozen.name, frozen_trace_and_wire_exact=True,
                ranks=evidence, normalized_operands_match=matched, checkpoint_reference=cert)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "checkpoint", "plan"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.checkpoint, args.plan), indent=2))
