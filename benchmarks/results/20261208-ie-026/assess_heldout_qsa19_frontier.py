"""Grade the passive Block 19 observer against the sealed predecessor."""

import argparse
import json
from pathlib import Path

from assess_heldout_block8_frontier import assess
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_writer_projection_pair import boundary


def compare(values, start):
    return [[start + i for i, (left, right) in enumerate(zip(values[0], arm, strict=True))
             if left != right] for arm in values]


def grade(root, previous):
    controls = assess(root, previous)
    observer = root / "panel-1/observer"
    frozen = previous / "panel-1/observer"
    current, _ = assessed_placements(observer)
    old, _ = assessed_placements(frozen)
    sites = tuple(f"qsa19.{site}" for site in (
        "input", "raw-qkv", "main-query", "selected", "projection-input", "out_local", "out_reduced",
    ))
    result = {}
    for rank in (0, 1):
        reader = {site: [] for site in sites}
        writer = {site: [] for site in sites}
        for (step, slot, _), (old_step, old_slot, _) in zip(current, old, strict=True):
            for site in ("exit.18.block", "exit.19.block"):
                if fingerprint(observer, rank, step, slot, site) != fingerprint(
                        frozen, rank, old_step, old_slot, site):
                    raise ValueError(f"Passive Block 19 observer changed {site}")
            packet, prior = (json.loads((observer / f"packet-rank-{rank}-step-{n:03}.json").read_text())
                             for n in (step, step - 1))
            writer_slot = prior["owners"].index(packet["owners"][slot])
            start = prior["query_starts"][writer_slot]
            if prior["positions"][start:start + 4] != [44, 45, 46, 47]:
                raise ValueError("Writer trace changed the focal packet positions")
            for site in sites:
                reader[site].append(fingerprint(observer, rank, step, slot, site))
                writer[site].append(boundary(observer, rank, step - 1, writer_slot, site))
        result[rank] = dict(reader={site: compare(arms, 46) for site, arms in reader.items()},
                            writer={site: compare(arms, 44) for site, arms in writer.items()})
    return dict(controls=controls, changed_positions=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    print(json.dumps(grade(args.root, args.previous), indent=2))
