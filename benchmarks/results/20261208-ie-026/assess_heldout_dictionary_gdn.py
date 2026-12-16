"""Attribute the second natural verifier witness within block-zero GDN."""

import argparse
import json
from pathlib import Path

from assess_successor_stock_holdout import opening, read, trace

PLACEMENTS = ((1, 0, 4), (7, 0, 8), (11, 1, 8), (15, 0, 4))
SITES = ("qkvz_raw", "ba_raw", "qkv", "a", "b", "conv", "recurrent", "z",
         "norm_input", "normalized", "projection_out")


def inspect_case(observer, rank, step, slot, rows):
    packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
    if packet["rank"] != rank or packet["real_rows"] != rows:
        raise ValueError("GDN state receipt has no corresponding verifier packet")
    results = {}
    for name in SITES:
        site = f"gdn0.{name}"
        path = observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json"
        if not path.is_file():
            continue
        receipt = read(path)
        hashes = receipt["sha256"]
        if len(hashes) != 4 or receipt != dict(rank=rank, step=step, slot=slot, site=site, sha256=hashes):
            raise ValueError(f"invalid GDN arithmetic receipt at {path.name}")
        results[name] = hashes
    if not results.keys() >= {"qkvz_raw", "ba_raw"}:
        raise ValueError("missing the stock input projections")
    path = observer / f"gdn-rank-{rank}-step-{step:03}.json"
    state = None
    if path.is_file():
        receipt = read(path)
        coordinates = (receipt["rank"], receipt["step"], receipt["layer"], receipt["owners"], receipt["owner_slots"])
        if (coordinates != (rank, step, 0, rows // 4, [slot])
                or receipt["query_starts"] != packet["query_starts"]
                or receipt["focal_computed"] != packet["computed_tokens_host"][slot]
                or len(receipt["states"]) != 1):
            raise ValueError("native GDN reads disagree with focal verifier ownership")
        state, = receipt["states"]
        accepted = state["accepted_tokens"]
        indices = state["indices"]
        start, end = state["history_window"]
        if (len(indices) != 4 or not 1 <= accepted <= len(indices)
                or start != accepted - 1 or end - start != receipt["kernel_width"] - 1
                or not start < end <= receipt["history_tokens"]
                or not 0 < indices[0] < receipt["conv_slots"]
                or not 0 < indices[accepted - 1] < receipt["recurrent_slots"]):
            raise ValueError("native GDN read span is invalid")
    return dict(step=step, slot=slot, rows=rows, opening=opening(packet, slot), sites=results, state=state)


def assess(root, stock, predecessor, frontier):
    report = trace(root, stock, dictionary=True, frontier=predecessor)
    reference = read(frontier)["focused_dictionary_trace"]
    if json.loads(json.dumps(report["focused_dictionary_trace"])) != reference:
        raise ValueError("GDN probe changed the established block-zero frontier")
    observer = root / "panel-1/observer"
    for rank in (0, 1):
        cases = [inspect_case(observer, rank, *layout) for layout in PLACEMENTS]
        solo = cases[0]
        for other in cases[1:]:
            if (other["opening"] != solo["opening"] or other["sites"].keys() != solo["sites"].keys()
                    or (other["state"] is None) != (solo["state"] is None)):
                raise ValueError("GDN coverage differs across the matched placements")
            other["changed_positions"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(values, other["sites"][site], strict=True)) if a != b]
                for site, values in solo["sites"].items()
            }
            if solo["state"] is not None:
                other["changed_read_fields"] = [
                    field for field in ("accepted_tokens", "history_window", "convolution_sha256", "recurrent_sha256")
                    if other["state"][field] != solo["state"][field]
                ]
        report.setdefault("block_zero_gdn", {})[rank] = cases
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "predecessor", "frontier"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock, args.predecessor, args.frontier), indent=2))
