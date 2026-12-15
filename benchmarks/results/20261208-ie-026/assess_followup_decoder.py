"""Compare checkpoint-53 decoder block hashes under the focal replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_emissions import assess, read


def grade(panel):
    evidence = assess(panel)
    if not evidence["same_scheduled_input_by_checkpoint"][53]:
        raise ValueError("follow-up packet scheduled inputs changed")
    rows = [row for row in evidence["frames"] if row["computed_tokens_host"] == 53]
    observer = panel / "observer"
    by_rank = {}
    early = (observer / "target-decoder-followup-early").is_file()
    expected = (
        {f"exit.{layer:02d}.{part}" for layer in (0, 1)
         for part in ("residual", "block", "injection")} if early
        else {f"exit.{layer:02d}.block" for layer in range(40)}
    )
    for row in rows:
        rank, step = row["rank"], row["step"]
        suffix = f"rank-{rank}-step-{step:03}.json"
        layer = read(observer / f"target-layer-{suffix}")
        packet = read(observer / f"packet-{suffix}")
        sites = layer["sites"]
        if (layer["rank"] != rank or layer["step"] != step or layer["slot"] != row["slot"]
                or layer["owner"] != packet["owners"][row["slot"]] or sites.keys() != expected
                or any(len(values) != 4 for values in sites.values())):
            raise ValueError("incomplete or misaligned follow-up decoder capture")
        by_rank.setdefault(rank, []).append((row, sites))
    comparisons = []
    for rank, frames in sorted(by_rank.items()):
        solo = [(r, s) for r, s in frames if r["owners"] == 1]
        paired = [(r, s) for r, s in frames if r["owners"] == 2]
        for mixed, measured in paired:
            for control, baseline in solo:
                if early:
                    comparison = {"different_exits": [
                        site for site in sorted(expected) if measured[site] != baseline[site]
                    ]}
                else:
                    comparison = {"different_blocks": [
                        layer for layer in range(40)
                        if measured[f"exit.{layer:02d}.block"] != baseline[f"exit.{layer:02d}.block"]
                    ]}
                comparisons.append({
                    "rank": rank, "paired_step": mixed["step"], "solo_step": control["step"],
                    **comparison,
                })
    return {"checkpoint": 53, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.panel), indent=2))


if __name__ == "__main__":
    main()
