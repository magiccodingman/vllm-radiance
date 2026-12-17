"""Attribute the second natural verifier witness within block-zero GDN."""

import argparse
import json
from pathlib import Path

from assess_successor_stock_holdout import opening, read, trace

COALESCING_PLACEMENTS = ((3, 0, 4), (6, 1, 8), (12, 0, 8), (21, 0, 4))
PLACEMENTS = ((1, 0, 4), (7, 0, 8), (11, 1, 8), (15, 0, 4))
SITES = ("qkvz_raw", "ba_raw", "qkv", "a", "b", "conv", "recurrent", "z",
         "norm_input", "normalized", "projection_out")


def inspect_case(observer, rank, step, slot, rows, *, state_layer=0):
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
        if (coordinates != (rank, step, state_layer, rows // 4, [slot])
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


def assess(root, stock, predecessor, frontier, *, coalescing=False):
    report = trace(root, stock, dictionary=not coalescing, coalescing=coalescing, frontier=predecessor)
    key = "focused_coalescing_trace" if coalescing else "focused_dictionary_trace"
    reference = read(frontier)[key]
    if json.loads(json.dumps(report[key])) != reference:
        raise ValueError("GDN probe changed the established block-zero frontier")
    observer = root / "panel-1/observer"
    for rank in (0, 1):
        cases = [inspect_case(observer, rank, *layout) for layout in (COALESCING_PLACEMENTS if coalescing else PLACEMENTS)]
        solo = cases[0]
        for other in cases[1:]:
            if (other["opening"] != solo["opening"] or other["sites"].keys() != solo["sites"].keys()
                    or (other["state"] is None) != (solo["state"] is None)):
                raise ValueError("GDN coverage differs across the matched placements")
            other["changed_positions"] = {
                site: [solo["opening"]["positions"][i] for i, (a, b) in enumerate(zip(values, other["sites"][site], strict=True)) if a != b]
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
    parser.add_argument("--coalescing", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock, args.predecessor, args.frontier,
                            coalescing=args.coalescing), indent=2))
