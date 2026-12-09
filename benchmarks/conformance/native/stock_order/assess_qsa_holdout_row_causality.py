"""Adjudicate the guarded one-row QSA stock-output replacement."""
import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_holdout_span import capture_panel
from qwen_r9700_lab.invariance_screen import assess_target_fidelity


def observed(run):
    result, _ = verifier_observations(run, run)
    return sorted((row for row in result if row.case.startswith("later-peer:")),
                  key=lambda row: (row.case, row.surface))


def single_wire(run):
    wave, = rows(run, "held-width3.json")
    if wave["label"] != "later-peer":
        raise ValueError("unexpected one-row causal wave")
    return [{key: value for key, value in row.items() if key != "owner"} for row in wave["outputs"]]


def compare(stock, noop, restore, prior_stock, prior_canonical):
    reference, unmodified, intervention = map(observed, (stock, noop, restore))
    if reference != observed(prior_stock) or unmodified != observed(prior_canonical) or reference == unmodified:
        raise ValueError("causal stock or no-op replay failed to reproduce the original disagreement")
    if single_wire(stock) != single_wire(noop) or single_wire(restore) != single_wire(stock):
        raise ValueError("row causality changed matching greedy wire receipts")
    required = [(row.case, row.surface) for row in reference]
    spans = {}
    for rank in (0, 1):
        traces = []
        for mode, run in (("stock", stock), ("noop", noop), ("restore", restore)):
            receipts = rows(run, f"captures/qsa-row-causal-rank{rank}.jsonl")
            witness, = receipts
            wire, = rows(run, "held-width3.json")
            focal, = [item["owner"] for item in wire["outputs"] if item["case"] == "timestamp"]
            if (witness["mode"], witness["owner"], witness["position"], witness["hits"]) != (
                    mode, focal, 12095, 1):
                raise ValueError("row intervention escaped its exact native ownership")
            # The general span comparator expects the three-wave panel.
            span, = rows(run, f"captures/qsa-long-span-rank{rank}.jsonl")
            tail, = rows(run, f"captures/qsa-long-hidden-rank{rank}.jsonl")
            if span["owner"] != focal or tail["owner"] != focal:
                raise ValueError("row results lack matching span ownership")
            traces.append((witness, span["spans"], tail["boundaries"]))

        (r, r_span, r_tail), (n, n_span, n_tail), (x, x_span, x_tail) = traces
        if (r["original"] == n["original"] or x["original"] != n["original"]
                or x["realized"] != r["realized"] or n["realized"] != n["original"]
                or r_span != capture_panel(prior_stock, rank)["later-peer"][1]["spans"]
                or n_span != capture_panel(prior_canonical, rank)["later-peer"][1]["spans"]
                or x_span["qsa-sparse-output"] != n_span["qsa-sparse-output"]
                or x_span["qsa-output"] != r_span["qsa-output"]):
            raise ValueError("row replacement did not isolate exactly the targeted projected output")
        site = "layer12-attention-output"
        spans[str(rank)] = dict(
            layer12_stock_exact=x_tail[site]["timestamp"] == r_tail[site]["timestamp"],
            layer12_noop_differs=n_tail[site]["timestamp"] != r_tail[site]["timestamp"],
            peer_layer12_exact=x_tail[site]["key"] == r_tail[site]["key"],
            stock_row=r["realized"], canonical_row=n["realized"],
        )
    return dict(ranks=spans, wire_exact=True,
                stock_noop=assess_target_fidelity(required, reference, unmodified),
                stock_restored=assess_target_fidelity(required, reference, intervention))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("stock", "noop", "restore", "prior_stock", "prior_canonical"):
        parser.add_argument(flag, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
