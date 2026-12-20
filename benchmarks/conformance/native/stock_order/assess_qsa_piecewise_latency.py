"""Compare paired long-prefill latencies only when the frozen wire matches."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from assess_qsa_cutoff_key_only import rows
from seal_qsa_key_owner_panel import without_owner


def timing_panel(run, control, expected_mode):
    waves = rows(run, "held-width3.json")
    frozen = {wave["label"]: without_owner(wave["outputs"]) for wave in rows(control, "held-width3.json")}
    timing = [rows(run, f"captures/qsa-prefill-timing-rank{rank}.jsonl") for rank in (0, 1)]
    result = {}
    for wave, rank0, rank1 in zip(waves, *timing, strict=True):
        label = wave["label"]
        key = wave["repeat"], label
        if key in result or without_owner(wave["outputs"]) != frozen[label]:
            raise ValueError("timing wave changed the protected wire outcome")
        focal, = [row["owner"] for row in wave["outputs"] if row["case"] == "timestamp"]
        if any((event["owner"], event["mode"], event["owned"]) != (focal, expected_mode, 1424)
               for event in (rank0, rank1)):
            raise ValueError("timing event lacks exact mode or owner")
        geometry = (2853, 0) if label == "later-peer" else (2846, 1422)
        if any((event["packed"], event["physical"]) != geometry for event in (rank0, rank1)):
            raise ValueError("timing event changed the frozen geometry")
        times = [rank0["forward_ms"], rank1["forward_ms"], wave["wall_seconds"]]
        if any(not math.isfinite(value) or value <= 0 for value in times):
            raise ValueError("invalid prefill timing")
        result[key] = dict(rank_forward_ms=times[:2], max_rank_forward_ms=max(times[:2]),
                           paired_wall_seconds=times[-1])
    if set(result) != {(repeat, label) for repeat in range(3) for label in frozen}:
        raise ValueError("timing panel is incomplete")
    return result


def compare(eager, piecewise, control):
    original = timing_panel(eager, control, "NONE")
    observed = timing_panel(piecewise, control, "PIECEWISE")
    if original.keys() != observed.keys():
        raise ValueError("timed graph and eager waves are not paired")
    by_arm = defaultdict(list)
    for repeat, arm in sorted(original):
        if repeat == 0:
            continue
        key = repeat, arm
        by_arm[arm].append(dict(repeat=repeat, eager=original[key], piecewise=observed[key]))
    return dict(
        warmup_repeat=0, compared=dict(by_arm),
        median_paired={
            metric: {
                arm: median(row["piecewise"][metric] / row["eager"][metric] for row in trials)
                for arm, trials in by_arm.items()
            }
            for metric in ("max_rank_forward_ms", "paired_wall_seconds")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eager", "piecewise", "control"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
