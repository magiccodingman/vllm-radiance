"""Compare competitive layer-11 cutoff contents in the matched PIECEWISE pair."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_metadata_repair import check
from assess_qsa_piecewise_owned_key import compare as certify_owned_key
from qwen_r9700_lab.natural_telemetry import exact_native_id


def cutoff_panel(root, *, position=11976):
    panel = {}
    waves = rows(root, "held-width3.json")
    for rank in (0, 1):
        margins = rows(root, f"captures/qsa-cutoff-margin-rank{rank}.jsonl")
        if len(margins) != len(waves) or len(waves) != 3:
            raise ValueError("expected one competitive cutoff per preserved wave")
        cases = panel[str(rank)] = {}
        for wave in waves:
            focal, = [row for row in wave["outputs"] if row["case"] == "timestamp"]
            entry, = [row for row in margins if exact_native_id(row["owner"], focal["owner"])]
            if ((entry["position"], entry["visible"], entry["budget"]) != (position, (position + 1) // 4, 512)
                    or entry["competitive"] is not True):
                raise ValueError("live layer-11 selector did not reach the frozen competitive cutoff")
            cases[wave["label"]] = {key: value for key, value in entry.items() if key != "owner"}
    return panel


def compare(eager, passive_eager, stock, candidate, prior_k, eager_stock_cutoff, eager_canonical_cutoff):
    stock_downstream = check(eager, stock, passive_eager)
    candidate_downstream = certify_owned_key(eager, candidate, passive_eager, prior_k)
    stock_receipt, candidate_receipt = cutoff_panel(stock), cutoff_panel(candidate)
    controls = cutoff_panel(eager_stock_cutoff), cutoff_panel(eager_canonical_cutoff)
    report = {}
    for rank in ("0", "1"):
        cases = report[rank] = {}
        for label in ("baseline", "swap", "later-peer"):
            a, b = stock_receipt[rank][label], candidate_receipt[rank][label]
            ea, eb = [control[rank][label] for control in controls]
            bits = {field: a["fingerprints"][field] == b["fingerprints"][field]
                    for field in ("query", "key-bytes", "scores", "blocks", "selected")}
            cases[label] = dict(
                exact=bits, stock_margin=a["margin"], canonical_margin=b["margin"],
                stock_matches_eager=a == ea, canonical_matches_eager=b == eb,
            )
    passed = (stock_downstream["passed"] and candidate_downstream["passed"]
              and all(row["exact"]["query"] and row["exact"]["blocks"] and row["exact"]["selected"]
                      and row["stock_matches_eager"] and row["canonical_matches_eager"]
                      and row["stock_margin"] == row["canonical_margin"]
                      and not row["exact"]["key-bytes"] and not row["exact"]["scores"]
                      for cells in report.values() for row in cells.values()))
    return dict(passed=passed, ranks=report, stock_downstream=stock_downstream["fidelity"],
                candidate_downstream=candidate_downstream["downstream"]["fidelity"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("eager", "passive_eager", "stock", "candidate", "prior_k",
                  "eager_stock_cutoff", "eager_canonical_cutoff"):
        parser.add_argument(field, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
