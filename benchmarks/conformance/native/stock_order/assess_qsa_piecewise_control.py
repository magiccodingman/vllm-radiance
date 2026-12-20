"""Compare the long stock QSA request panel before enabling captured K."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows


def assess(run, control):
    baseline = rows(control, "held-width3.json")
    actual = rows(run, "held-width3.json")
    labels = ("baseline", "swap", "later-peer")
    rank_rows = [rows(run, f"captures/qsa-prefill-owner-rank{rank}.jsonl") for rank in (0, 1)]
    if len(rank_rows[0]) != len(labels) or rank_rows[0] != rank_rows[1]:
        raise ValueError("missing or unequal prefill owner receipts across ranks")
    report = {}
    for label, left, right in zip(labels, baseline, actual, strict=True):
        if left["label"] != label or right["label"] != label:
            raise ValueError("PIECEWISE stock comparison changed wave order")
        cases = {}
        for stock, tested in zip(left["outputs"], right["outputs"], strict=True):
            if any(stock[key] != tested[key] for key in ("case", "prompt_sha256", "cached")):
                raise ValueError("PIECEWISE stock comparison changed its wire fixture")
            cases[tested["case"]] = {
                key: stock[key] == tested[key]
                for key in ("token_sha256", "text_sha256", "finish", "committed")
            }
        if set(cases) != {"timestamp", "key"} or len(right["outputs"]) != 2:
            raise ValueError("PIECEWISE stock comparison lacks the prescribed pair")
        focal, = [row["owner"] for row in right["outputs"] if row["case"] == "timestamp"]
        mask, = [row for row in rank_rows[0] if row["owner"] == focal]
        expected = (2853, 0) if label == "later-peer" else (2846, 1422)
        if (mask["packed"], mask["physical"]) != expected or mask["owned"] != 1424:
            raise ValueError("PIECEWISE stock comparison changed scheduler ownership")
        report[label] = dict(mode=mask["mode"], cases=cases, packed=mask["packed"])
    return dict(rank_masks_match=True, waves=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
