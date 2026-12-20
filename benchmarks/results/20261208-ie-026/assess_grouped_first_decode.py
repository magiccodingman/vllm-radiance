"""Locate the first focal boundary that changes in a frozen solo/grouped replay."""

import argparse
import json
from pathlib import Path

from assess_first_decode_boundaries import read


def grade(run, solo_control, mixed_control, previous=None):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("Trace did not close and restore its endpoint")
    stream = read(run / "restored-stream.json")
    if not stream["done"] or not stream["content_chunks"] or stream["finish_events"] != 1:
        raise ValueError("Restored endpoint did not complete the stream")
    root = run / "observer/forced-mode"
    solo = read(root / "solo-trace-score.json")
    if solo != solo_control["before"] or solo_control["after"] != solo:
        raise ValueError("Traced solo logits differ from the frozen stock bracket")
    pair = read(root / "peer-bracket.json")
    expected = {mixed_control[key]["history_sha256"]: mixed_control[key]
                for key in ("stock_focal", "stock_peer")}
    for phase in ("before", "prepared", "after"):
        if {arm["history_sha256"]: arm for arm in pair[phase].values()} != expected:
            raise ValueError(f"{phase} did not reproduce the certified mixed control")

    position = mixed_control["position"]
    geometry = mixed_control["paired_geometry"]
    decoder = ["embedding", *(f"exit.{layer:02d}" for layer in range(40)),
               "final.multistream", "final.sample"]
    block3 = (root / "first-decode-block3-enabled").is_file()
    if block3 != (previous is not None):
        raise ValueError("Block 3 tracing requires its frozen first-decode receipt")
    if block3:
        from qwen_r9700_lab.qwen4_forced_worker import BLOCK3_DECODE_SITES

        index = decoder.index("exit.03")
        decoder[index:index] = BLOCK3_DECODE_SITES
    head = ["head.input", "head.local"]
    ranks = {}
    for rank in (0, 1):
        captures = {}
        for placement, prefix, size, index in (
            ("solo", "solo-", len(geometry["focal_positions"]), 0),
            ("grouped", "", geometry["native_rows"], geometry["focal_start"]),
        ):
            boundaries = {}
            for kind, sites in (("first-decode", decoder), ("first-decode-head", head)):
                trace = read(root / f"{prefix}{kind}-rank-{rank}.json")
                if (trace["rank"], trace["history_sha256"], trace["position"],
                    trace["native_rows"], trace["index"]) != (
                    rank, solo["history_sha256"], position, size, index
                ) or set(trace["boundaries"]) != set(sites):
                    raise ValueError(f"{placement} rank {rank} trace lost shape, identity or coverage")
                boundaries.update(trace["boundaries"])
            if previous is not None:
                frozen = previous["rank_results"][str(rank)]["captures"][placement]
                if any(boundaries.get(site) != record for site, record in frozen.items()):
                    raise ValueError(f"{placement} rank {rank} changed a frozen first-decode boundary")
            captures[placement] = boundaries
        witness = mixed_control["ranks"][str(rank)]
        grouped = captures["grouped"]
        if (grouped["head.input"]["sha256"] != witness["input_sha256"]
                or grouped["head.local"]["sha256"] != witness["mixed"]["stock_sha256"]):
            raise ValueError("Traced head did not reproduce the certified mixed operand and stock result")
        alone = captures["solo"]
        unequal = [site for site in decoder + head if alone[site] != grouped[site]]
        ranks[str(rank)] = dict(first_unequal=next(iter(unequal), None), unequal=unequal,
                                captures=captures)
    return dict(run=run.name, position=position, restored_stream=stream, frozen_stock_exact=True,
                rank_results=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "solo_control", "mixed_control"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    previous = read(args.previous) if args.previous else None
    print(json.dumps(grade(args.run, read(args.solo_control), read(args.mixed_control), previous), indent=2))
