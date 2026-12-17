"""Grade live projection-family replay on the alternate frozen prefill layout."""

import argparse
import json
from pathlib import Path

from assess_independent_prefill_census import STEPS, read


def assess(run, predecessor, *, qsa3=False):
    current, previous = (root / "panel-1" for root in (run, predecessor))
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            name = wave + suffix
            if (current / name).read_bytes() != (previous / name).read_bytes():
                raise ValueError(f"observer-off result changed: {name}")
    obs, prior = (root / "observer" for root in (current, previous))
    blocks = {0: "gdn0", 1: "gdn1", 2: "gdn2"}
    if qsa3:
        blocks[3] = "qsa3"
    manifests = {block: read(obs, f"prefill-{prefix}-reference.manifest")
                 for block, prefix in blocks.items()}
    ranks = {}
    for rank in (0, 1):
        name = f"prefill-producer-rank-{rank}.json"
        admission = read(obs, name)
        if admission != read(prior, name) or tuple(record["step"] for record in admission) != STEPS:
            raise ValueError("admission changed")
        for record in admission:
            expected = [0, 32] if record["step"] in (3, 21) else [0, 32, 66]
            if record["slot"] != 0 or record["query_starts"] != expected:
                raise ValueError("alternate schedule lost exact placement")
        name = f"prefill-decoder-census-rank-{rank}.json"
        census, old = (read(archive, name) for archive in (obs, prior))
        expected = [(step, layer) for step in STEPS for layer in range(40)]
        if any([(row["step"], row["layer"]) for row in rows] != expected for rows in (census, old)):
            raise ValueError("decoder census is incomplete")
        preserved_through = 2 if qsa3 else 0
        if any(a != b for a, b in zip(census, old, strict=True) if a["layer"] <= preserved_through):
            raise ValueError("prior corrected decoder outputs changed")
        solo = {row["layer"]: row["row_sha256"] for row in census if row["step"] == 3}
        frontier = {step: next((row["layer"] for row in census if row["step"] == step
                                and row["row_sha256"] != solo[row["layer"]]), None) for step in STEPS}
        if frontier[21] is not None:
            raise ValueError("repeat solo decoder output changed")
        receipts = {}
        for block, prefix in blocks.items():
            attest = manifests[block][str(rank)]
            for step in STEPS:
                name = f"prefill-{prefix}-causal-rank-{rank}-step-{step:03}.json"
                cell = read(obs, name)
                if qsa3 and block < 3:
                    old_receipt = read(prior, name)
                    if {key: value for key, value in cell.items() if key != "gpu_ms"} != {
                        key: value for key, value in old_receipt.items() if key != "gpu_ms"
                    }:
                        raise ValueError(f"prior GDN replay changed: {name}")
                if (cell["rank"] != rank or cell["step"] != step or cell["rows"] != 32
                        or not cell["peers_exact"] or not cell["computed_from_live_operands"]
                        or cell["effective_sha256"] != attest["exact_sha256"]):
                    raise ValueError(f"invalid rank {rank}, Block {block}, step {step} live receipt")
                receipts[f"{block}.{step}"] = cell
        ranks[rank] = dict(first_unequal_block=frontier, receipts=receipts)
        if qsa3:
            name = f"gdn1-prefill-operands-rank-{rank}.json"
            preserved_phases = {"frontier.layer3." + phase for phase in
                                ("input", "raw-qkv", "projection-input", "out_projection")}
            new_inputs, old_inputs = ([row for row in read(root, name) if row.get("phase") in preserved_phases]
                                      for root in (obs, prior))
            if len(new_inputs) != len(STEPS) * len(preserved_phases) or new_inputs != old_inputs:
                raise ValueError(f"QSA projection inputs or stock local outputs changed on rank {rank}")
    return dict(run=run.name, prior=predecessor.name, observer_off_exact=True,
                frozen_placement_exact=True, ranks=ranks,
                wire_comparisons=read(current, "on.json")["comparisons"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("predecessor", type=Path)
    parser.add_argument("--qsa3", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.predecessor, qsa3=args.qsa3), indent=2))
