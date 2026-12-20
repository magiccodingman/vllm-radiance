"""Compare the selector at the authenticated upstream row of the held-out witness."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from assess_qsa_cutoff_key_only import rows
from assess_qsa_holdout_row_causality import observed, single_wire
from assess_qsa_piecewise_holdout_span import capture_panel


CASE = "timestamp-producer"


def row_capture(run, prior, rank):
    wire, = rows(run, "held-width3.json")
    focal, = [item["owner"] for item in wire["outputs"] if item["case"] == "timestamp"]
    traces = [rows(run, f"captures/qsa-long-{stream}-rank{rank}.jsonl")
              for stream in ("hidden", "span", "selector")]
    (hidden,), (span,), (selector,) = traces
    for trace in (hidden, span, selector):
        if (trace["owner"], trace["mode"], trace["size"], trace["logical"],
            trace["positions"]) != (focal, "PIECEWISE", 2853, ["timestamp", "key"], [12303, 12308]):
            raise ValueError("producer trace does not own the frozen placement")
    previous_hidden, previous_span = capture_panel(prior, rank)["later-peer"]
    # Physical cache slots may relocate after restart; compare logical outputs.
    if span["spans"] != previous_span["spans"] or {
        site: {case: value for case, value in cases.items() if case != CASE}
        for site, cases in hidden["boundaries"].items() if site != "qsa-main-slots"
    } != {site: cases for site, cases in previous_hidden["boundaries"].items()
          if site != "qsa-main-slots"}:
        raise ValueError("producer trace perturbed the frozen propagation")
    site_values = {site: cases[CASE] for site, cases in hidden["boundaries"].items()}
    selection = [index for index in site_values["qsa-selected"]["indices"] if index >= 0]
    selector = selector["selectors"][CASE]
    if selector["position"] != 12095 or selector["invalid_visible_pages"]:
        raise ValueError("producer row selector metadata is invalid")
    return site_values, selection, selector


def changed_indices(left, right):
    return [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]


def scores(trace, index):
    return struct.unpack("<f", bytes.fromhex(trace["score_hex"][index]))[0]


def compare(stock, canonical, prior_stock, prior_canonical):
    if (observed(stock) != observed(prior_stock) or observed(canonical) != observed(prior_canonical)
            or single_wire(stock) != single_wire(canonical)):
        raise ValueError("producer probe changed the frozen verifier result")
    result = {}
    for rank in (0, 1):
        ls, li, lk = row_capture(stock, prior_stock, rank)
        rs, ri, rk = row_capture(canonical, prior_canonical, rank)
        if ls.keys() != rs.keys() or any(lk[k] != rk[k] for k in (
                "position", "sequence_length", "visible", "columns", "backend", "max_seq_len", "table_capacity")):
            raise ValueError("producer arms have different selector geometry")
        changed = changed_indices(lk["score_groups"], rk["score_groups"])
        dtypes = ("score_hex", "score_groups", "key_groups")
        if any(len(trace[key]) != trace["visible"] for trace in (lk, rk) for key in dtypes):
            raise ValueError("incomplete visible selector evidence")
        left, right = Counter(li), Counter(ri)
        # The sealed fixture expands each compressed block to four tokens.
        displaced_blocks = sorted({token // 4 for token in (*list(left - right), *list(right - left))})
        result[str(rank)] = dict(
            geom={k: lk[k] for k in ("position", "sequence_length", "visible", "columns", "backend")},
            changed_key_blocks=changed_indices(lk["key_groups"], rk["key_groups"]),
            changed_score_blocks=changed,
            score_examples=[dict(block=i, stock=scores(lk, i), canonical=scores(rk, i))
                            for i in changed[:8]],
            displaced_block_scores=[dict(block=i, stock=scores(lk, i), canonical=scores(rk, i))
                                    for i in displaced_blocks],
            selected_count=[len(li), len(ri)], order_exact=li == ri,
            membership_exact=left == right, stock_only=sorted((left-right).elements()),
            canonical_only=sorted((right-left).elements()),
            changed_boundaries=[site for site in ls if site != "qsa-main-slots" and ls[site] != rs[site]],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("stock", "canonical", "prior_stock", "prior_canonical"):
        parser.add_argument(argument, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, allow_nan=False))
