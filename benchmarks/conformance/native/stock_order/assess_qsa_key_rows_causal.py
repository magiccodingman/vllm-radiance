"""Assess a sealed key-row intervention against stock selector and verifier evidence."""

import argparse
import json
from pathlib import Path

from assess_cache_native_window_matrix import assess as assess_window
from assess_graph_layer_receipt import compare
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def owned(rows, owner):
    row, = [row for row in rows if exact_native_id(row["owner"], owner)]
    return row


def assess(run, control, *, verifier_position, manifest):
    sealed = json.loads(manifest.read_text())
    focal = sealed["position"]
    weight = require_sha(sealed["key_weight"])
    baseline = assess_window(control, verifier_position, include_fingerprints=True)
    candidate = assess_window(run, verifier_position, include_fingerprints=True)
    graph = compare(run, control, verifier_position, require_gdn=True, require_state=True, candidate=True)
    arms = []
    for rank in (0, 1):
        observed = read_rows(run / "captures" / f"qsa-selector-key-rows-rank{rank}.jsonl")
        selectors = [read_rows(path / "captures" / f"ie024-selector-prefill-rank{rank}.jsonl")
                     for path in (control, run)]
        groups = [read_rows(path / "captures" / f"qsa-compressed-groups-rank{rank}.jsonl")
                  for path in (control, run)]
        stock_and_trial = zip(*(read_rows(path / "held-width3.json") for path in (control, run)), strict=True)
        reference_by_position = {}
        for original, trial in stock_and_trial:
            if original["label"] != trial["label"]:
                raise ValueError("arm order changed")
            owners = ["ie004-" + next(x["owner"] for x in arm["outputs"] if x["case"] == "timestamp")
                      for arm in (original, trial)]
            receipt = owned(observed, owners[1])
            stock_sel, trial_sel = [owned(rows, owner) for rows, owner in zip(selectors, owners, strict=True)]
            stock_keys, trial_keys = [owned(rows, owner) for rows, owner in zip(groups, owners, strict=True)]
            if (stock_sel["position"] != focal or trial_sel["position"] != focal
                    or stock_sel["physical_row"] != trial_sel["physical_row"]
                    or stock_sel["shapes"] != trial_sel["shapes"]
                    or stock_keys["position"] != focal or trial_keys["position"] != focal
                    or receipt["packed"] != trial_sel["shapes"]["rows"]
                    or receipt["rank"] != rank or receipt["weight"] != weight or receipt["mode"] != "apply"):
                raise ValueError("candidate changed selector scope, custody, or descriptor")
            expected = sealed["ranks"][str(rank)][str(receipt["packed"])]
            if sorted(x["position"] for x in receipt["rows"]) != sorted(map(int, expected)):
                raise ValueError("candidate row inventory changed")
            for row in receipt["rows"]:
                pos = row["position"]
                reference = require_sha(row["reference"])
                if (row["input"] != expected[str(pos)]["input"] or row["stock"] != expected[str(pos)]["stock"]
                        or row["physical_row"] != trial_sel["physical_row"] - (focal - pos)
                        or reference_by_position.setdefault(pos, reference) != reference
                        or not row["wrong_row_rejected"]
                        or not set(row["changed_columns"]) <= set(row["independently_checked"])):
                    raise ValueError("candidate row operands, reference or controls changed")
            key_differences = [
                i for i, (left, right) in enumerate(zip(stock_keys["group_sha256"], trial_keys["group_sha256"], strict=True))
                if require_sha(left) != require_sha(right)
            ]
            if trial["label"] == "baseline":
                candidate_baseline = trial_sel["fingerprints"]
                stock_baseline = stock_sel["fingerprints"]
            fingerprints = trial_sel["fingerprints"]
            if require_sha(fingerprints["query"]) != require_sha(stock_sel["fingerprints"]["query"]):
                raise ValueError("K-only intervention changed the selector query")
            arms.append(dict(rank=rank, label=trial["label"], rows=receipt["rows"],
                             groups_changed_from_own_stock=key_differences,
                             selector_exact_to_own_stock={k: v == stock_sel["fingerprints"][k] for k, v in fingerprints.items()},
                             selector_exact_to_candidate_baseline={k: v == candidate_baseline[k] for k, v in fingerprints.items()},
                             selector_exact_to_stock_baseline={k: v == stock_baseline[k] for k, v in fingerprints.items()}))
    return dict(stock_verifier=baseline, candidate_verifier=candidate, graph=graph, arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
